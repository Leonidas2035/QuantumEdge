"""Standalone DynDCA session. Market data, execution and model transports are injected."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.dyn_dca_bot.execution.order_router import OrderRouter
from quantum_edge_core.dyn_dca_bot.market_data.l2_aggregator import L2Aggregator
from quantum_edge_core.dyn_dca_bot.strategy.volatility_oracle import EnterpriseVolatilityOracle
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.orchestrator.regime_director import RegimeDirector
from quantum_edge_core.ops.local_post_trade_reporter import LocalPostTradeReporter
from quantum_edge_core.strategies.microstructure_features import (
    compute_hurst_exponent,
    compute_ofi_and_cvd_absorption,
    detect_liquidation_sweep_and_oi_drop,
)
from quantum_edge_core.strategies.xrp_dca_hedge_engine import BasketState, XrpDcaHedgePlanner

logger = logging.getLogger(__name__)


@dataclass
class MarketTick:
    price: float
    bid: float
    ask: float
    positions: list[dict] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)
    book: dict = field(default_factory=dict)
    bars_1m: list[dict] = field(default_factory=list)
    bars_5m: list[dict] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)
    oi: list[float] = field(default_factory=list)
    funding_rate: float = 0.0
    btc_15m_bps: float = 0.0
    free_margin: float | None = None

    @property
    def spread_bps(self) -> float:
        if not 0 < self.bid <= self.ask or not math.isfinite(self.ask):
            return math.inf
        return 20000 * (self.ask - self.bid) / (self.ask + self.bid)


class DynDCAService:
    def __init__(self, planner: XrpDcaHedgePlanner, router: OrderRouter, director: RegimeDirector,
                 watcher: PositionProtectionWatcher, *, reporter: LocalPostTradeReporter | None = None,
                 tick_size: float = .0001, amount_step: float = 1.0) -> None:
        self.planner = planner
        self.config = planner.config
        self.router, self.director, self.watcher, self.reporter = router, director, watcher, reporter
        self.executor = router.bridge.executor
        self.fsm = self.executor.order_fsm
        self.aggregator = L2Aggregator()
        self.oracle = EnterpriseVolatilityOracle()
        self.planner.dca.tick_size = tick_size
        self.amount_step = amount_step
        self.actions: deque[str] = deque(maxlen=500)
        self.closed_cycle_pnl = 0.0
        self.last_watch = -math.inf
        self.last_features: dict = {}

    def _positions(self, tick: MarketTick) -> dict[str, dict]:
        return {str(pos.get("positionSide") or pos.get("side")).upper(): pos
                for pos in tick.positions if pos["symbol"] == self.config.symbol and pos["contracts"] > 0}

    def features(self, tick: MarketTick) -> dict:
        # Require recent public executions for absorption and calculate Hawkes in seconds.
        cutoff = time.time() - 10
        recent = sorted(
            (trade for trade in tick.trades if cutoff <= (trade.get("timestamp") or 0) / 1000 <= cutoff + 12),
            key=lambda trade: trade["timestamp"],
        )
        timestamps = [trade["timestamp"] / 1000 for trade in recent]
        vol = self.oracle.from_snapshot(tick.bars_1m, tick.bars_5m, timestamps, tick.spread_bps)
        flow = compute_ofi_and_cvd_absorption(recent, tick.book)
        sweep = detect_liquidation_sweep_and_oi_drop(tick.bars_1m[-20:], tick.oi, tick.funding_rate)
        absorption_id = None
        if recent:
            last = recent[-1]
            absorption_id = str(last.get("id") or last["timestamp"])
        return dict(
            hurst=compute_hurst_exponent([bar["close"] for bar in tick.bars_1m]),
            ofi=flow["ofi"], bullish_absorption=flow["bullish_absorption"],
            bearish_absorption=flow["bearish_absorption"], long_liq_sweep=sweep["long_liq_sweep"],
            short_liq_sweep=sweep["short_liq_sweep"], yang_zhang_bps=vol["yang_zhang_bps"],
            grid_spacing_mult=vol["grid_spacing_mult"], absorption_id=absorption_id,
        )

    def _cost(self, qty: float, price: float, funding: float) -> float:
        # Reserve one funding period and taker execution costs in estimates.
        return qty * price * (self.watcher.venue_profile.taker_fee_bps / 10000 + abs(funding))

    def _apply_fill(self, qty: float, price: float) -> None:
        state = self.planner.state
        pending = state.pending
        action, side = pending["action"], pending["side"]
        fee = self._cost(qty, price, pending["funding"])
        if action in ("OPEN_BASKET", "ADD_DCA"):
            new_qty = state.basket_qty + qty
            state.basket_avg_entry = (state.basket_qty * state.basket_avg_entry + qty * price) / new_qty
            state.basket_qty = new_qty
            state.basket_side = side
            state.basket_margin_used += qty * price / self.config.leverage
            state.dca_levels_filled += 1
            state.entry_costs_vst += fee
            state.last_entry = price
            state.last_absorption_id = pending["absorption_id"]
            state.trailing_peak_vst = None
        elif action == "OPEN_HEDGE":
            state.hedge_active, state.hedge_side = True, side
            state.hedge_entry, state.hedge_qty = price, qty
            state.hedge_margin_used = qty * price / self.config.leverage
            state.hedge_entry_costs_vst = fee
        else:
            hedge = action == "CLOSE_HEDGE"
            size = state.hedge_qty if hedge else state.basket_qty
            entry = state.hedge_entry if hedge else state.basket_avg_entry
            entry_cost = state.hedge_entry_costs_vst if hedge else state.entry_costs_vst
            fraction = min(1.0, qty / size)
            pnl = (1 if side == "LONG" else -1) * (price - entry) * qty - fee - entry_cost * fraction
            state.realized_cycle_pnl_vst += pnl
            if fraction == 1:
                self.fsm.release_dca_leg(self.config.symbol, side)
                if self.reporter:
                    self.reporter.submit({"action": action, "side": side, "estimated_net_vst": pnl})
            if hedge:
                state.hedge_qty *= 1 - fraction
                state.hedge_margin_used *= 1 - fraction
                state.hedge_entry_costs_vst *= 1 - fraction
                if fraction == 1:
                    state.hedge_active, state.hedge_side = False, None
            elif fraction == 1:
                self.closed_cycle_pnl += state.realized_cycle_pnl_vst
                self.planner.state = BasketState()
            else:
                state.basket_qty *= 1 - fraction
                state.basket_margin_used *= 1 - fraction
                state.entry_costs_vst *= 1 - fraction
        self.planner.state.pending = None
        self.planner.save_state()
        self.actions.append(action)

    async def _reconcile_pending(self, *, freeze_entries: bool = False) -> bool:
        pending = self.planner.state.pending
        if not pending:
            return False
        client_id = pending["client_id"]
        entry = self.fsm.dca_entry(client_id)
        ledger = self.executor.ledger.get(client_id)
        if entry and entry["status"] == "FILLED":
            self._apply_fill(entry["filled_qty"], entry["avg_price"])
            return True
        if not entry and ledger and ledger["status"] == "FILLED" and ledger.get("avg_price") and ledger.get("filled_qty"):
            self._apply_fill(ledger["filled_qty"], ledger["avg_price"])
            return True
        if (entry and entry["status"] == "REJECTED") or not ledger or ledger["status"] == "REJECTED":
            self.planner.state.pending = None
            self.planner.save_state()
            return True
        order_id = (entry or {}).get("order_id") or ledger.get("exchange_order_id")
        client = self.executor.exchange_client
        try:
            if order_id:
                order = await asyncio.to_thread(client.fetch_order, order_id, "XRP/USDT:USDT")
            elif callable(getattr(client, "fetch_orders", None)):
                since = int((pending.get("submitted_at", time.time()) - 60) * 1000)
                orders = await asyncio.to_thread(client.fetch_orders, "XRP/USDT:USDT", since, 100)
                order = next((row for row in orders if row.get("clientOrderId") == client_id), None)
                if not order or not order.get("id"):
                    return True
                order_id = str(order["id"])
                if entry:
                    self.fsm.settle_dca_entry(client_id, order_id=order_id)
                self.executor.ledger.update_status(client_id, "SUBMITTED", order_id)
            else:
                return True
        except Exception:
            logger.warning("Awaiting confirmation for order %s", order_id)
            return True
        status = str(order.get("status") or "").lower()
        if status not in ("closed", "filled", "canceled", "cancelled", "expired", "rejected"):
            if entry and pending["action"] in ("OPEN_BASKET", "ADD_DCA") and (
                freeze_entries or time.time() - pending.get("submitted_at", 0) > 30
            ):
                await asyncio.to_thread(self.executor.cancel_dca_entry, client_id)
            return True
        filled, avg = order.get("filled"), order.get("average")
        if filled is None or not math.isfinite(float(filled)) or filled < 0:
            return True
        if filled and (avg is None or not math.isfinite(float(avg)) or avg <= 0):
            return True
        if entry:
            self.fsm.settle_dca_entry(client_id, order_id=order_id, filled_qty=filled, avg_price=avg, terminal=True)
        self.executor.ledger.update_status(client_id, "FILLED" if filled else "REJECTED", order_id,
                                           filled_qty=filled, avg_price=avg)
        if filled:
            self._apply_fill(filled, avg)
        else:
            self.planner.state.pending = None
            self.planner.save_state()
        return True

    async def step(self, tick: MarketTick) -> str:
        if not math.isfinite(tick.price) or tick.price <= 0 or not math.isfinite(tick.spread_bps):
            return "INVALID_MARKET_DATA"
        features = self.features(tick)
        self.last_features = features
        context = {"symbol": self.config.symbol, "spread_bps": tick.spread_bps,
                   "btc_15m_bps": tick.btc_15m_bps, **features}
        self.director.maybe_schedule(context, btc_15m_bps=tick.btc_15m_bps)
        self.watcher.touch_feed_heartbeat()
        if time.monotonic() - self.last_watch >= self.watcher.interval_sec:
            self.last_watch = time.monotonic()
            protection = await self.watcher.check_once({"open_positions": tick.positions, "open_orders": tick.orders})
            if protection["actions"]:
                self.actions.extend(protection["actions"])
                return "POSITION_PROTECTION_ACTION"
        pending_action = (self.planner.state.pending or {}).get("action")
        if await self._reconcile_pending(freeze_entries=features["hurst"] > .55):
            if pending_action == "OPEN_HEDGE" and self.planner.state.hedge_active:
                self.director.maybe_schedule(context, hedge_opened=True)
            return "ORDER_RECONCILIATION"
        state = self.planner.state
        positions = self._positions(tick)
        expected = {side: qty for side, qty in ((state.basket_side, state.basket_qty),
                    (state.hedge_side, state.hedge_qty)) if side and qty > 0}
        if positions.keys() != expected.keys() or any(
            not math.isclose(float(positions[side]["contracts"]), qty, rel_tol=1e-8)
            for side, qty in expected.items()
        ):
            return "POSITION_RECONCILIATION_REQUIRED"
        basket = positions.get(state.basket_side, {})
        hedge = positions.get(state.hedge_side, {})
        if any(row.get("unrealized_pnl") is None for row in positions.values()):
            return "POSITION_PNL_UNAVAILABLE"
        proposal = self.planner.propose(
            price=tick.price, spread_bps=tick.spread_bps, **features, directive=self.director.directive,
            basket_unrealized_pnl=float(basket.get("unrealized_pnl", 0)),
            hedge_unrealized_pnl=float(hedge.get("unrealized_pnl", 0)),
            est_close_fees=self._cost(state.basket_qty, tick.price, tick.funding_rate),
            hedge_close_fees=self._cost(state.hedge_qty, tick.price, tick.funding_rate),
        )
        if proposal.side is None:
            self.actions.append(proposal.reason)
            return proposal.reason
        opening = proposal.action.startswith("OPEN") or proposal.action == "ADD_DCA"
        side = proposal.side
        buy = (side == "LONG") == opening
        price = tick.ask if buy else tick.bid
        quantity = proposal.qty
        passive = False
        if opening:
            if proposal.action == "OPEN_BASKET" and self.config.enable_magnet_effect and tick.book:
                walls = self.aggregator.analyze_orderbook(tick.book)
                quote, order_side = (tick.bid, "buy") if buy else (tick.ask, "sell")
                candidate = self.planner.dca.magnet_price(quote, walls, order_side)
                if candidate != self.planner.dca.magnet_price(quote, {}, order_side):
                    price = min(price, candidate) if buy else max(price, candidate)
                    passive = price < tick.ask if buy else price > tick.bid
            valuation = max(price, tick.ask)
            quantity = min(quantity, proposal.margin_vst * self.config.leverage / valuation)
            quantity = math.floor(quantity / self.amount_step) * self.amount_step
            open_notional = max(
                sum(float(row["contracts"]) * max(valuation, float(row["entry_price"]))
                    for row in positions.values()),
                (state.basket_margin_used + state.hedge_margin_used) * self.config.leverage,
            )
            pending_notional = 0.0
            for order in tick.orders:
                if order["symbol"] == self.config.symbol and str(order.get("reduceOnly")).lower() != "true":
                    if order.get("amount") is None or order.get("price") is None:
                        return "PAIR_NOTIONAL_DATA_UNAVAILABLE"
                    pending_notional += max(0, float(order["amount"]) - float(order.get("filled") or 0)) * float(order["price"])
            if open_notional + pending_notional + quantity * valuation > self.config.pair_margin_cap_vst * self.config.leverage:
                return "PAIR_NOTIONAL_CAP"
            if quantity <= 0 or (tick.free_margin is not None and tick.free_margin < proposal.margin_vst):
                return "INSUFFICIENT_FREE_MARGIN"
        else:
            entry = state.hedge_entry if proposal.action == "CLOSE_HEDGE" else state.basket_avg_entry
            sign = 1 if side == "LONG" else -1
            entry_cost = state.hedge_entry_costs_vst if proposal.action == "CLOSE_HEDGE" else state.entry_costs_vst
            realized = 0 if proposal.action == "CLOSE_HEDGE" else state.realized_cycle_pnl_vst
            target = 0 if proposal.action == "CLOSE_HEDGE" else self.config.target_net_tp_vst
            def estimate(quote: float) -> float:
                return sign * (quote - entry) * quantity - self._cost(quantity, quote, tick.funding_rate) - entry_cost
            if proposal.action == "CLOSE_BASKET":
                # Preserve the funding-compensated target when the market has reached it.
                # The executable quote can still qualify for a trailing exit below that target.
                target_price = self.planner.grid.take_profit_price(entry, side, self.planner.dca.tick_size)
                target_net = estimate(target_price)
                if sign * (price - target_price) >= 0 and target_net > 0 and target_net + realized >= target:
                    price = target_price
            leg_net = estimate(price)
            if leg_net <= 0 or leg_net + realized < target:
                return "NO_LOSS_TP_VIOLATION"
        action = ("OPEN_" if opening else "CLOSE_") + side
        # Stay inside the canonical liquidation buffer at both 20x and 50x.
        sl_distance = min(.038, .95 * self.executor.risk_guard.config.liquidation_safety_factor / self.config.leverage)
        dec = TradeDecision(
            decision_id=f"xrp-{uuid.uuid4().hex[:20]}", symbol=self.config.symbol, action=action,
            order_type="LIMIT", entry_price=price, qty=quantity, margin_vst=proposal.margin_vst,
            leverage=self.config.leverage, reason=proposal.reason,
            sl_price=price * (1 - sl_distance if side == "LONG" else 1 + sl_distance) if opening else None,
        )
        client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
        state.pending = dict(client_id=client_id, action=proposal.action, side=side,
                             funding=tick.funding_rate, absorption_id=features["absorption_id"],
                             submitted_at=time.time())
        self.planner.save_state()
        result = await asyncio.to_thread(
            self.router.submit, dec, price=tick.price, positions=tick.positions, orders=tick.orders,
            level_limit=1 if proposal.action == "OPEN_HEDGE" else None,
            immediate_or_cancel=not passive,
        )
        if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
            self._apply_fill(result.filled_qty, result.avg_price)
            if proposal.action == "OPEN_HEDGE":
                self.director.maybe_schedule(context, hedge_opened=True)
        elif result.status == "REJECTED":
            state.pending = None
            self.planner.save_state()
            self.actions.append(result.error or "REJECTED")
            return result.error or "REJECTED"
        return proposal.action


if __name__ == "__main__":
    from tools.run_xrp_dca_hedge import main

    raise SystemExit(main())
