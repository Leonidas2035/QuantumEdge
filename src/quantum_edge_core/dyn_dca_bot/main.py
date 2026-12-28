"""Standalone DynDCA session. Market data, execution and model transports are injected."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import tempfile
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from quantum_edge_core.strategies.xrp_dca_hedge_engine import BasketState, XrpDcaHedgePlanner, classify_cme_weekend_window
from quantum_edge_core.strategies.xrp_pingpong.reserve_ledger import ReserveLedger

logger = logging.getLogger(__name__)

TRANSIENT_BACKOFF_SCHEDULE_SEC: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0, 30.0)
FLATTEN_RETRY_BACKOFF_SEC: tuple[float, ...] = (1.5, 3.0, 5.0, 8.0)
_TRANSIENT_CCXT_CLASS_NAMES: frozenset[str] = frozenset({
    "NetworkError",
    "RequestTimeout",
    "ExchangeNotAvailable",
    "DDoSProtection",
})
_TRANSIENT_BINGX_MSG_TOKENS: tuple[str, ...] = (
    "109500",
    "109201",
    "system is busy",
    "network issue",
    "please retry later",
    "please try again later",
    "within 1 second",
    "too many requests",
    "rate limit",
    "502",
    "503",
    "504",
)


def is_transient_network_error(exc: BaseException) -> bool:
    """Return True for transient exchange/HTTP/socket/BingX 109500/109201 failures that must retry without crashing."""
    if isinstance(exc, (PermissionError, FileNotFoundError, IsADirectoryError, NotADirectoryError)):
        return False
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if mro_names & _TRANSIENT_CCXT_CLASS_NAMES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    msg_low = str(exc or "").lower()
    if msg_low and any(tok in msg_low for tok in _TRANSIENT_BINGX_MSG_TOKENS):
        return True
    return False


def compute_transient_backoff_sec(attempt: int) -> float:
    """Bounded exponential backoff schedule: 2s -> 5s -> 10s -> 20s -> 30s cap."""
    idx = min(max(0, int(attempt) - 1), len(TRANSIENT_BACKOFF_SCHEDULE_SEC) - 1)
    return float(TRANSIENT_BACKOFF_SCHEDULE_SEC[idx])


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".xrp_json_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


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
    bars_15m: list[dict] = field(default_factory=list)
    btc_4h_bps: float = 0.0

    @property
    def spread_bps(self) -> float:
        if not 0 < self.bid <= self.ask or not math.isfinite(self.ask):
            return math.inf
        return 20000 * (self.ask - self.bid) / (self.ask + self.bid)


class DynDCAService:
    def __init__(self, planner: XrpDcaHedgePlanner, router: OrderRouter, director: RegimeDirector,
                 watcher: PositionProtectionWatcher, *, reporter: LocalPostTradeReporter | None = None,
                 tick_size: float = .0001, amount_step: float = 1.0,
                 reserve_ledger: ReserveLedger | None = None,
                 reserve_ledger_path: Path | None = None,
                 run_dir: Path | None = None,
                 flatten_limit_sec: float = 0.0) -> None:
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
        self.exit_flatten_pnl_vst = 0.0
        self.exit_flatten_fees_vst = 0.0
        self.total_fees_vst = float(self.planner.state.session_fees_vst or 0.0)
        self.orphan_orders_swept = 0
        self.reconciliations_count = 0
        self.network_error_recoveries = 0
        self.flatten_limit_sec = max(0.0, float(flatten_limit_sec))
        self.cancel_debounce_sec: float = 1.2
        self._last_cancel_ts_by_oid: dict[str, float] = {}
        self._last_grid_reject_key: str | None = None
        self._last_grid_reject_ts: float = -math.inf
        self.run_dir = Path(run_dir) if run_dir is not None else self.planner.state_path.parent
        self.reserve_ledger_path = Path(reserve_ledger_path) if reserve_ledger_path is not None else (self.run_dir / "xrp_reserve_ledger.jsonl")
        self.reserve_ledger = reserve_ledger if reserve_ledger is not None else ReserveLedger()
        self.last_watch = -math.inf
        self.last_features: dict = {}
        self.last_v3_regime: str = "RANGE_CHOP"
        self.last_v3_atr_15m_bps: float = 35.0
        self.last_v3_step_bps: float = 61.6

    def _record_reserve_close(
        self,
        *,
        cycle_id: int,
        trade_ids: tuple[str, ...],
        net_pnl_vst: float,
        fees_vst: float,
        funding_vst: float = 0.0,
    ) -> bool:
        """Credit 100% of verified positive cycle profit into ReserveLedger (append-only JSONL)."""
        recorded = self.reserve_ledger.record_cycle_close(
            cycle_id=int(cycle_id),
            slot_id=self.config.symbol,
            trade_ids=trade_ids,
            realized_net_pnl=f"{float(net_pnl_vst):.8f}",
            fees_vst=f"{float(fees_vst):.8f}",
            funding_vst=f"{float(funding_vst):.8f}",
            ts_ms=int(time.time() * 1000),
        )
        if recorded:
            try:
                self.reserve_ledger_path.parent.mkdir(parents=True, exist_ok=True)
                rec = self.reserve_ledger.entries[-1]
                line = json.dumps({
                    "cycle_id": rec.cycle_id,
                    "slot_id": rec.slot_id,
                    "trade_ids": list(rec.trade_ids),
                    "realized_net_pnl": str(rec.realized_net_pnl),
                    "fees_vst": str(rec.fees_vst),
                    "funding_vst": str(rec.funding_vst),
                    "credited_vst": str(rec.credited_vst),
                    "reserve_balance_vst": str(self.reserve_ledger.reserve_balance_vst),
                    "ts_ms": rec.ts_ms,
                }, sort_keys=True)
                with self.reserve_ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as exc:
                logger.warning("Failed to append reserve ledger JSONL: %s", exc)
        return recorded

    def _reset_basket_preserving_session(
        self,
        *,
        sl_cooldown_until_ts: float | None = None,
        add_sl_hit_ts: float | None = None,
    ) -> None:
        old = self.planner.state
        sl_hist = list(old.consecutive_sl_timestamps)
        if add_sl_hit_ts is not None:
            cutoff = float(add_sl_hit_ts) - 86_400.0
            sl_hist = [t for t in sl_hist if t >= cutoff] + [float(add_sl_hit_ts)]
        self.planner.state = BasketState(
            sl_cooldown_until_ts=old.sl_cooldown_until_ts if sl_cooldown_until_ts is None else sl_cooldown_until_ts,
            cycle_id=int(old.cycle_id) + 1,
            crisis_frozen=old.crisis_frozen,
            crisis_reason=old.crisis_reason,
            crisis_triggered_ts=old.crisis_triggered_ts,
            session_realized_pnl_vst=old.session_realized_pnl_vst,
            session_fees_vst=old.session_fees_vst,
            consecutive_sl_timestamps=sl_hist,
            seen_trade_ids=list(old.seen_trade_ids[-200:]),
        )
        self.planner.save_state()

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

    def _maker_close_cost(self, qty: float, price: float, funding: float) -> float:
        """Maker execution fee + one funding period for passive LIMIT close fills."""
        return qty * price * (self.watcher.venue_profile.maker_fee_bps / 10000 + abs(funding))

    def _apply_fill(
        self,
        qty: float,
        price: float,
        *,
        action: str | None = None,
        side: str | None = None,
        funding: float | None = None,
        absorption_id: str | None = None,
        clear_pending: bool = True,
    ) -> None:
        state = self.planner.state
        pending = state.pending or {}
        action = action or pending["action"]
        side = side or pending["side"]
        fill_funding = float(pending.get("funding", 0.0) if funding is None else funding)
        fill_absorption_id = absorption_id if absorption_id is not None else pending.get("absorption_id")
        fee = self._cost(qty, price, fill_funding)
        if action in ("OPEN_BASKET", "ADD_DCA"):
            is_new_cycle = state.basket_qty <= 0.0
            new_qty = state.basket_qty + qty
            state.basket_avg_entry = (state.basket_qty * state.basket_avg_entry + qty * price) / new_qty
            state.basket_qty = new_qty
            state.basket_side = side
            state.basket_margin_used += qty * price / self.config.leverage
            state.dca_levels_filled += 1
            state.entry_costs_vst += fee
            state.last_entry = price
            if is_new_cycle:
                state.cycle_opened_ts = time.time()
                if self.config.enable_v3_regime_mirror:
                    state.v3_step_bps = float(self.last_v3_step_bps or 0.0)
            if fill_absorption_id is not None:
                state.last_absorption_id = fill_absorption_id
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
            fraction = min(1.0, qty / size) if size > 0 else 1.0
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
                cycle_net = state.realized_cycle_pnl_vst
                self.closed_cycle_pnl += cycle_net
                state.session_realized_pnl_vst += cycle_net
                state.session_fees_vst += fee
                self.total_fees_vst += fee
                self._record_reserve_close(
                    cycle_id=state.cycle_id,
                    trade_ids=(f"c{state.cycle_id}-{action}-{int(time.time() * 1000)}",),
                    net_pnl_vst=cycle_net,
                    fees_vst=state.entry_costs_vst + fee,
                    funding_vst=fill_funding,
                )
                self._reset_basket_preserving_session()
                if clear_pending:
                    self.planner.state.pending = None
                self.planner.save_state()
                self.actions.append(action)
                return
            else:
                state.basket_qty *= 1 - fraction
                state.basket_margin_used *= 1 - fraction
                state.entry_costs_vst *= 1 - fraction
        if action in ("OPEN_BASKET", "ADD_DCA", "OPEN_HEDGE"):
            state.session_fees_vst += fee
            self.total_fees_vst += fee
        if clear_pending:
            self.planner.state.pending = None
        self.planner.save_state()
        self.actions.append(action)

    def _is_cancel_debounced(self, order_id: Any) -> bool:
        """Return True if cancel_order(order_id) was already sent within cancel_debounce_sec (1.2s) to prevent BingX 109201."""
        if not order_id:
            return False
        oid = str(order_id).strip()
        if not oid:
            return False
        prev_ts = self._last_cancel_ts_by_oid.get(oid)
        now_m = time.monotonic()
        if prev_ts is not None and (now_m - prev_ts) < self.cancel_debounce_sec:
            logger.debug("Debounced duplicate cancel for oid=%s (%.2fs < %.1fs)", oid, now_m - prev_ts, self.cancel_debounce_sec)
            return True
        return False

    def _record_cancel_dispatched(self, order_id: Any) -> None:
        if not order_id:
            return
        oid = str(order_id).strip()
        if oid:
            self._last_cancel_ts_by_oid[oid] = time.monotonic()
            if len(self._last_cancel_ts_by_oid) > 256:
                cutoff = time.monotonic() - 30.0
                self._last_cancel_ts_by_oid = {k: v for k, v in self._last_cancel_ts_by_oid.items() if v >= cutoff}

    async def _call_exchange_with_flatten_retry(
        self,
        op_label: str,
        fn,
        *args,
        max_attempts: int = 5,
        retry_sleep_fn=None,
        **kwargs,
    ):
        """Execute exchange call with bounded transient retry (max_attempts=5, backoff 1.5s->3s->5s->8s)."""
        attempts = max(1, int(max_attempts))
        for att in range(1, attempts + 1):
            try:
                return await asyncio.to_thread(fn, *args, **kwargs)
            except Exception as exc:
                if is_transient_network_error(exc) and att < attempts:
                    self.network_error_recoveries += 1
                    delay_s = float(FLATTEN_RETRY_BACKOFF_SEC[min(att - 1, len(FLATTEN_RETRY_BACKOFF_SEC) - 1)])
                    logger.warning(
                        "[XRP] Transient error during %s (attempt %d/%d, backoff %.1fs): %s",
                        op_label, att, attempts, delay_s, exc,
                    )
                    if retry_sleep_fn is not None:
                        await retry_sleep_fn(delay_s)
                    else:
                        await asyncio.sleep(delay_s)
                    continue
                raise

    async def _cancel_resting_order(self, order_info: dict, *, is_dca: bool = False, retry_on_transient: bool = False, retry_sleep_fn=None) -> bool:
        client_id = order_info.get("client_id")
        order_id = order_info.get("order_id")
        if order_id and self._is_cancel_debounced(order_id):
            return True
        cancelled = False
        try:
            if is_dca and client_id and self.fsm.dca_entry(client_id) and not retry_on_transient:
                cancelled = bool(await asyncio.to_thread(self.executor.cancel_dca_entry, client_id))
                if cancelled and order_id:
                    self._record_cancel_dispatched(order_id)
            if not cancelled and order_id:
                if retry_on_transient:
                    await self._call_exchange_with_flatten_retry(
                        f"cancel_order({order_id})", self.executor.exchange_client.cancel_order, str(order_id), "XRP/USDT:USDT",
                        retry_sleep_fn=retry_sleep_fn,
                    )
                else:
                    await asyncio.to_thread(self.executor.exchange_client.cancel_order, str(order_id), "XRP/USDT:USDT")
                self._record_cancel_dispatched(order_id)
                cancelled = True
            elif not cancelled and is_dca and client_id and self.fsm.dca_entry(client_id):
                cancelled = bool(await self._call_exchange_with_flatten_retry(
                    f"cancel_dca_entry({client_id})", self.executor.cancel_dca_entry, client_id, retry_sleep_fn=retry_sleep_fn
                ))
        except Exception as exc:
            if "109201" in str(exc or "") or "within 1 second" in str(exc or "").lower():
                self._record_cancel_dispatched(order_id)
            logger.warning("Failed to cancel resting order id=%s cid=%s: %s", order_id, client_id, exc)
        if is_dca and client_id and cancelled:
            try:
                self.fsm.settle_dca_entry(client_id, order_id=str(order_id) if order_id else None, filled_qty=0, terminal=True)
            except Exception:
                pass
            try:
                self.executor.ledger.update_status(client_id, "REJECTED", str(order_id) if order_id else None, filled_qty=0)
            except Exception:
                pass
        return cancelled

    async def _cancel_all_resting_grid(self, *, retry_on_transient: bool = False, retry_sleep_fn=None) -> int:
        state = self.planner.state
        if not state.resting_grid_orders:
            return 0
        cancelled = 0
        for item in list(state.resting_grid_orders):
            await self._cancel_resting_order(item, is_dca=True, retry_on_transient=retry_on_transient, retry_sleep_fn=retry_sleep_fn)
            cancelled += 1
        state.resting_grid_orders = []
        self.planner.save_state()
        return cancelled

    async def _cancel_resting_tp(self, *, retry_on_transient: bool = False, retry_sleep_fn=None) -> bool:
        state = self.planner.state
        tp = state.resting_tp_order
        if not tp:
            return False
        await self._cancel_resting_order(tp, is_dca=False, retry_on_transient=retry_on_transient, retry_sleep_fn=retry_sleep_fn)
        state.resting_tp_order = None
        self.planner.save_state()
        return True

    def _open_order_keys(self, orders: list[dict]) -> tuple[set[str], set[str]]:
        ids: set[str] = set()
        coids: set[str] = set()
        for o in orders:
            if o.get("symbol") != self.config.symbol:
                continue
            if o.get("id") is not None:
                ids.add(str(o["id"]))
            info = o.get("info") if isinstance(o.get("info"), dict) else {}
            coid = o.get("clientOrderId") or info.get("clientOrderId") or info.get("clientOrderID")
            if coid:
                coids.add(str(coid))
        return ids, coids

    async def _reconcile_resting_grid(self, tick: MarketTick) -> bool:
        state = self.planner.state
        if not state.resting_grid_orders:
            return False
        open_ids, open_coids = self._open_order_keys(tick.orders)
        client = self.executor.exchange_client
        remaining: list[dict] = []
        any_filled = False
        changed = False
        for item in list(state.resting_grid_orders):
            oid = str(item["order_id"]) if item.get("order_id") is not None else None
            cid = str(item["client_id"]) if item.get("client_id") is not None else None
            if (oid and oid in open_ids) or (cid and cid in open_coids):
                remaining.append(item)
                continue
            # Disappeared from tick.orders -> confirm fill vs cancel via fetch_order
            if not oid:
                remaining.append(item)
                continue
            try:
                order = await asyncio.to_thread(client.fetch_order, oid, "XRP/USDT:USDT")
            except Exception as exc:
                logger.warning("Awaiting confirmation for resting grid order %s: %s", oid, exc)
                remaining.append(item)
                continue
            status = str(order.get("status") or "").lower()
            if status not in ("closed", "filled", "canceled", "cancelled", "expired", "rejected"):
                remaining.append(item)
                continue
            filled = float(order.get("filled") or 0.0)
            avg = order.get("average") or item.get("price")
            if not math.isfinite(filled) or filled < 0:
                remaining.append(item)
                continue
            if filled > 0 and (avg is None or not math.isfinite(float(avg)) or float(avg) <= 0):
                remaining.append(item)
                continue
            changed = True
            if cid and self.fsm.dca_entry(cid):
                self.fsm.settle_dca_entry(cid, order_id=oid, filled_qty=filled, avg_price=float(avg) if avg else None, terminal=True)
            if cid:
                self.executor.ledger.update_status(cid, "FILLED" if filled > 0 else "REJECTED", oid,
                                                   filled_qty=filled, avg_price=float(avg) if avg else None)
            if filled > 0:
                any_filled = True
                self._apply_fill(
                    filled,
                    float(avg),
                    action="ADD_DCA",
                    side=item.get("side") or state.basket_side,
                    funding=float(item.get("funding", tick.funding_rate)),
                    clear_pending=False,
                )
        if changed:
            self.planner.state.resting_grid_orders = remaining
            self.planner.save_state()
        return any_filled

    async def _reconcile_resting_tp(self, tick: MarketTick) -> bool:
        state = self.planner.state
        tp = state.resting_tp_order
        if not tp:
            return False
        open_ids, open_coids = self._open_order_keys(tick.orders)
        oid = str(tp["order_id"]) if tp.get("order_id") is not None else None
        cid = str(tp["client_id"]) if tp.get("client_id") is not None else None
        if (oid and oid in open_ids) or (cid and cid in open_coids):
            return False
        if not oid:
            return False
        try:
            order = await asyncio.to_thread(self.executor.exchange_client.fetch_order, oid, "XRP/USDT:USDT")
        except Exception as exc:
            logger.warning("Awaiting confirmation for resting TP order %s: %s", oid, exc)
            return False
        status = str(order.get("status") or "").lower()
        if status not in ("closed", "filled", "canceled", "cancelled", "expired", "rejected"):
            return False
        filled = float(order.get("filled") or 0.0)
        avg = order.get("average") or tp.get("price")
        if cid:
            self.executor.ledger.update_status(cid, "FILLED" if filled > 0 else "REJECTED", oid,
                                               filled_qty=filled, avg_price=float(avg) if avg else None)
        state.resting_tp_order = None
        if filled > 0 and avg is not None and math.isfinite(float(avg)) and float(avg) > 0 and state.basket_side:
            leftover_grid = list(state.resting_grid_orders)
            self._apply_fill(
                filled,
                float(avg),
                action="CLOSE_BASKET",
                side=state.basket_side,
                funding=tick.funding_rate,
                clear_pending=False,
            )
            for g_item in leftover_grid:
                await self._cancel_resting_order(g_item, is_dca=True)
            return True
        self.planner.save_state()
        return False

    async def _reconcile_exchange_closes(self, tick: MarketTick) -> str | None:
        state = self.planner.state
        positions = self._positions(tick)
        # Reconcile any resting orders that may have filled before comparing positions
        tp_filled = await self._reconcile_resting_tp(tick)
        await self._reconcile_resting_grid(tick)
        if tp_filled and self.planner.state.basket_side is None:
            await self._cancel_all_resting_grid()
            self.actions.append("EXCHANGE_TP_FILLED")
            return "EXCHANGE_TP_FILLED"
        state = self.planner.state
        # Unexpected open position on exchange not tracked locally -> keep strict safety lock
        expected_sides = {s for s, q in ((state.basket_side, state.basket_qty), (state.hedge_side, state.hedge_qty)) if s and q > 0}
        if any(side not in expected_sides for side in positions):
            return None
        # Basket closed externally (e.g., emergency SL or manual close on exchange)
        if state.basket_side and state.basket_qty > 0 and state.basket_side not in positions:
            closed_side = state.basket_side
            cd_until = state.sl_cooldown_until_ts
            if self.config.enable_v3_regime_mirror and self.config.v3_cooldown_after_sl_minutes > 0:
                cd_until = max(cd_until, time.time() + float(self.config.v3_cooldown_after_sl_minutes) * 60.0)
            await self._cancel_all_resting_grid()
            await self._cancel_resting_tp()
            self.fsm.release_dca_leg(self.config.symbol, closed_side)
            self.planner.state = BasketState(sl_cooldown_until_ts=cd_until)
            self.planner.save_state()
            self.actions.append("EXCHANGE_POSITION_CLOSED_RESET")
            return "EXCHANGE_POSITION_CLOSED_RESET"
        # Hedge closed externally
        if state.hedge_side and state.hedge_qty > 0 and state.hedge_side not in positions:
            closed_hedge = state.hedge_side
            self.fsm.release_dca_leg(self.config.symbol, closed_hedge)
            state.hedge_active = False
            state.hedge_side = None
            state.hedge_qty = 0.0
            state.hedge_entry = 0.0
            state.hedge_margin_used = 0.0
            state.hedge_entry_costs_vst = 0.0
            self.planner.save_state()
            self.actions.append("EXCHANGE_POSITION_CLOSED_RESET")
            return "EXCHANGE_POSITION_CLOSED_RESET"
        return None

    async def _ensure_resting_grid_orders(self, tick: MarketTick, features: dict, positions: dict[str, dict]) -> int:
        if not self.config.enable_resting_grid:
            return 0
        state = self.planner.state
        if not state.basket_side or state.basket_qty <= 0 or state.hedge_active:
            return 0
        if features["hurst"] > self.config.dca_freeze_hurst:
            return 0
        directive = self.director.directive
        if directive.regime in ("HEDGE_ONLY", "PAUSE_VOLATILITY"):
            return 0
        if (directive.regime == "LONG_DCA_ONLY" and state.basket_side != "LONG") or (
            directive.regime == "SHORT_DCA_ONLY" and state.basket_side != "SHORT"
        ):
            return 0
        walls = self.aggregator.analyze_orderbook(tick.book) if (self.config.enable_magnet_effect and tick.book) else None
        planned = self.planner.plan_resting_grid_levels(
            bid=tick.bid,
            ask=tick.ask,
            tick_size=self.planner.dca.tick_size,
            yang_zhang_bps=float(features.get("yang_zhang_bps", 0.0)),
            grid_spacing_mult=float(features.get("grid_spacing_mult", 1.0)),
            directive=directive,
            walls=walls,
        )
        placed_count = 0
        for level_plan in planned:
            qty = math.floor(level_plan["qty"] / self.amount_step) * self.amount_step
            if qty <= 0:
                continue
            side = level_plan["side"]
            px = float(level_plan["price"])
            sl_distance = min(.038, .95 * self.executor.risk_guard.config.liquidation_safety_factor / self.config.leverage)
            grid_sl_price = px * (1 - sl_distance if side == "LONG" else 1 + sl_distance)
            dec = TradeDecision(
                decision_id=f"xrp-l{level_plan['level']}-{uuid.uuid4().hex[:16]}",
                symbol=self.config.symbol,
                action=f"OPEN_{side}",
                order_type="LIMIT",
                entry_price=px,
                qty=qty,
                margin_vst=float(level_plan["margin_vst"]),
                leverage=self.config.leverage,
                reason=f"RESTING_GRID_L{level_plan['level']}",
                sl_price=grid_sl_price,  # Required by LeanRiskGuard; LeanExecutor omits params["stopLoss"] for L2-L4
            )
            client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
            result = await asyncio.to_thread(
                self.router.submit,
                dec,
                price=tick.price,
                positions=tick.positions,
                orders=tick.orders,
                immediate_or_cancel=False,
                allow_concurrent_dca_grid=True,
            )
            if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
                self._apply_fill(
                    result.filled_qty,
                    result.avg_price,
                    action="ADD_DCA",
                    side=side,
                    funding=tick.funding_rate,
                    clear_pending=False,
                )
                placed_count += 1
            elif result.status == "SUBMITTED" and result.exchange_order_id:
                state.resting_grid_orders.append({
                    "level": int(level_plan["level"]),
                    "side": side,
                    "client_id": result.client_order_id or client_id,
                    "order_id": str(result.exchange_order_id),
                    "price": px,
                    "qty": qty,
                    "margin_vst": float(level_plan["margin_vst"]),
                    "funding": tick.funding_rate,
                })
                self.planner.save_state()
                placed_count += 1
            else:
                logger.warning("Resting grid L%s rejected: %s", level_plan["level"], result.error)
                break
        return placed_count

    async def _ensure_resting_tp_order(self, tick: MarketTick) -> bool:
        if not self.config.enable_resting_grid:
            return False
        state = self.planner.state
        if not state.basket_side or state.basket_qty <= 0 or state.basket_avg_entry <= 0 or state.hedge_active:
            return False
        tick_size = self.planner.dca.tick_size
        side = state.basket_side
        qty = math.floor(state.basket_qty / self.amount_step) * self.amount_step
        if qty <= 0:
            return False
        try:
            new_tp = self.planner.grid.no_loss_take_profit_price(
                state.basket_avg_entry,
                qty,
                side,
                tick_size,
                entry_costs_vst=state.entry_costs_vst,
                close_fee_rate=self.watcher.venue_profile.taker_fee_bps / 10000.0,
                funding_rate=tick.funding_rate,
                realized_cycle_pnl_vst=state.realized_cycle_pnl_vst,
            )
        except ValueError:
            return False
        # Clamp passive when price hasn't yet passed TP; otherwise leave executable to harvest immediately
        if side == "LONG" and new_tp < tick.ask and new_tp < state.basket_avg_entry:
            return False
        if side == "SHORT" and new_tp > tick.bid and new_tp > state.basket_avg_entry:
            return False
        old_tp = state.resting_tp_order
        min_delta = self.config.tp_reprice_min_ticks * tick_size
        if old_tp is not None:
            price_same = abs(new_tp - float(old_tp.get("price", 0.0))) < min_delta
            qty_same = abs(qty - float(old_tp.get("qty", 0.0))) < self.amount_step
            if price_same and qty_same:
                return False
            await self._cancel_resting_tp()
        dec = TradeDecision(
            decision_id=f"xrp-tp-{uuid.uuid4().hex[:16]}",
            symbol=self.config.symbol,
            action=f"CLOSE_{side}",
            order_type="LIMIT",
            entry_price=new_tp,
            qty=qty,
            margin_vst=0.0,
            leverage=self.config.leverage,
            reason="RESTING_NO_LOSS_TP",
        )
        client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
        result = await asyncio.to_thread(
            self.router.submit,
            dec,
            price=tick.price,
            positions=self._symbol_positions(tick.positions),
            orders=self._symbol_open_orders(tick.orders),
            immediate_or_cancel=False,
            protective_close=True,
        )
        if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
            leftover_grid = list(state.resting_grid_orders)
            self._apply_fill(
                result.filled_qty,
                result.avg_price,
                action="CLOSE_BASKET",
                side=side,
                funding=tick.funding_rate,
                clear_pending=False,
            )
            for g_item in leftover_grid:
                await self._cancel_resting_order(g_item, is_dca=True)
            return True
        if result.status == "SUBMITTED" and result.exchange_order_id:
            state.resting_tp_order = {
                "client_id": result.client_order_id or client_id,
                "order_id": str(result.exchange_order_id),
                "price": float(new_tp),
                "qty": float(qty),
                "side": side,
            }
            self.planner.save_state()
            return True
        logger.warning("Resting NO-LOSS TP rejected: %s", result.error)
        return False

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
                freeze_entries or time.time() - pending.get("submitted_at", 0) > self.config.entry_order_ttl_sec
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

    def _compute_v3_regime_and_atr(self, tick: MarketTick) -> tuple[str, float]:
        """Compute strictly causal 4-way regime + 15m ATR (bps) for XRPUSDT DynDCA v3."""
        from quantum_edge_core.evaluation.indicator_arena import classify_4way_regime

        bars = tick.bars_15m if len(tick.bars_15m) >= 15 else (tick.bars_5m if len(tick.bars_5m) >= 15 else tick.bars_1m)
        if len(bars) < 5:
            reg = "TREND_DOWN" if float(tick.btc_4h_bps) <= -60.0 else "RANGE_CHOP"
            return reg, 35.0
        closes = [float(b.get("close") or 0.0) for b in bars]
        highs = [float(b.get("high") or c) for b, c in zip(bars, closes)]
        lows = [float(b.get("low") or c) for b, c in zip(bars, closes)]
        trs = [max(highs[0] - lows[0], 0.0)]
        for k in range(1, len(closes)):
            trs.append(max(highs[k] - lows[k], abs(highs[k] - closes[k - 1]), abs(lows[k] - closes[k - 1])))
        win = trs[-14:]
        atr_abs = sum(win) / max(len(win), 1)
        last_c = max(closes[-1], 1e-9)
        atr_bps = (atr_abs / last_c) * 10_000.0
        if bars is tick.bars_5m:
            atr_bps *= math.sqrt(3.0)
        elif bars is tick.bars_1m:
            atr_bps *= math.sqrt(15.0)
        reg_arr = classify_4way_regime(closes, highs, lows)
        reg = str(reg_arr[-1]).upper() if len(reg_arr) else "RANGE_CHOP"
        # Causal BTC 4h confirmation for TREND_DOWN mirror
        if reg != "VOL_SHOCK" and float(tick.btc_4h_bps) <= -60.0:
            slope_bps = ((closes[-1] / max(closes[max(0, len(closes) - 16)], 1e-9)) - 1.0) * 10_000.0
            if slope_bps <= -20.0:
                reg = "TREND_DOWN"
        return reg, round(max(atr_bps, 5.0), 2)

    def _symbol_positions(self, positions: list[dict]) -> list[dict]:
        """Strictly isolate XRPUSDT positions — NEVER leak BNB/LINK/AAVE margin into XRP budget."""
        sym = self.config.symbol.upper()
        out: list[dict] = []
        for p in positions:
            raw_sym = str(p.get("symbol") or "").upper().split(":")[0].replace("/", "").replace("-", "")
            if raw_sym == sym:
                out.append(p)
        return out

    @staticmethod
    def _is_closing_or_stop_order(order: dict) -> bool:
        """True for reduceOnly, STOP/TAKE_PROFIT, and BingX Hedge-Mode closing LIMIT orders."""
        if str(order.get("reduceOnly")).lower() == "true":
            return True
        raw_t = str(order.get("rawType") or order.get("type") or "").upper()
        if "STOP" in raw_t or "TAKE" in raw_t:
            return True
        side = str(order.get("side") or "").lower()
        ps = str(order.get("positionSide") or "").upper()
        if (side == "sell" and ps == "LONG") or (side == "buy" and ps == "SHORT"):
            return True
        return False

    @staticmethod
    def _order_trigger_price(order: dict) -> float:
        info = order.get("info") if isinstance(order.get("info"), dict) else {}
        for cand in (order.get("stopPrice"), order.get("triggerPrice"), info.get("stopPrice"), info.get("triggerPrice"), order.get("price")):
            if cand is not None:
                try:
                    val = float(cand)
                    if math.isfinite(val) and val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
        return 0.0

    def _find_matching_v3_stop_orders(self, open_orders: list[dict], symbol: str, position_side: str) -> list[dict]:
        """Find ALL open STOP_MARKET/STOP protective orders for `(symbol, position_side)`, including null clientOrderId."""
        sym_u = str(symbol).upper().split(":")[0].replace("/", "").replace("-", "")
        side_u = str(position_side).upper()
        found: list[dict] = []
        for o in open_orders:
            raw_sym = str(o.get("symbol") or "").upper().split(":")[0].replace("/", "").replace("-", "")
            if raw_sym != sym_u:
                continue
            raw_t = str(o.get("rawType") or o.get("type") or "").upper()
            if "STOP" not in raw_t or "TAKE" in raw_t:
                continue
            ps = str(o.get("positionSide") or "").upper()
            if ps and ps != side_u:
                continue
            found.append(o)
        return found

    async def _deduplicate_v3_stop_orders(
        self,
        open_orders: list[dict],
        *,
        side: str,
        target_qty: float,
        target_sl: float,
        tick_size: float,
    ) -> dict | None:
        """Keep at most ONE best STOP_MARKET for `(symbol, side)` and cancel any extra duplicate stops."""
        matches = self._find_matching_v3_stop_orders(open_orders, self.config.symbol, side)
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        # Rank: exact live qty first, closest target SL second, non-null clientOrderId third
        def _rank(o: dict) -> tuple[float, float, int]:
            qty_err = abs(float(o.get("amount") or o.get("contracts") or 0.0) - float(target_qty))
            px_err = abs(self._order_trigger_price(o) - float(target_sl)) if target_sl > 0 else 0.0
            has_coid = 0 if (o.get("clientOrderId") or o.get("client_id")) else 1
            return (qty_err, px_err, has_coid)

        matches_sorted = sorted(matches, key=_rank)
        keeper = matches_sorted[0]
        for dup in matches_sorted[1:]:
            logger.warning(
                "Sweeping duplicate XRPUSDT STOP_MARKET id=%s (keeping id=%s) side=%s",
                dup.get("id"), keeper.get("id"), side,
            )
            if await self._cancel_exchange_order_raw(dup):
                self.orphan_orders_swept += 1
        return keeper

    def compute_xrp_scoped_margin(self, tick: MarketTick) -> tuple[float, float, float]:
        """Return `(xrp_pos_margin_vst, xrp_pending_entry_margin_vst, xrp_adverse_upnl_vst)` strictly for XRPUSDT."""
        state = self.planner.state
        sym_pos = self._symbol_positions(tick.positions)
        if sym_pos:
            pos_margin = 0.0
            upnl_sum = 0.0
            for p in sym_pos:
                im = p.get("initialMargin") or p.get("margin")
                if im is not None:
                    try:
                        pos_margin += max(0.0, float(im))
                    except (TypeError, ValueError):
                        pos_margin += float(p.get("contracts") or 0.0) * float(p.get("entry_price") or tick.price) / max(self.config.leverage, 1)
                else:
                    pos_margin += float(p.get("contracts") or 0.0) * float(p.get("entry_price") or tick.price) / max(self.config.leverage, 1)
                upnl_sum += float(p.get("unrealized_pnl") or 0.0)
        else:
            pos_margin = float(state.basket_margin_used + state.hedge_margin_used)
            upnl_sum = 0.0

        pending_margin = 0.0
        for o in self._symbol_open_orders(tick.orders):
            if self._is_closing_or_stop_order(o):
                continue
            amt = float(o.get("amount") or 0.0) - float(o.get("filled") or 0.0)
            px = float(o.get("price") or tick.price)
            if amt > 0 and px > 0:
                pending_margin += (amt * px) / max(self.config.leverage, 1)

        adverse_upnl = abs(min(0.0, upnl_sum))
        return pos_margin, pending_margin, adverse_upnl

    def _log_grid_reject_rate_limited(self, level: int, error: str | None) -> None:
        key = f"L{level}:{error}"
        now_m = time.monotonic()
        if key != self._last_grid_reject_key or (now_m - self._last_grid_reject_ts) >= 60.0:
            logger.warning("V3 resting grid L%s rejected: %s", level, error)
            self._last_grid_reject_key = key
            self._last_grid_reject_ts = now_m

    async def _ensure_v3_protective_sl(self, tick: MarketTick, *, refresh_orders: bool = False) -> bool:
        """Strictly single protective STOP_MARKET per side: adopt matching exchange SL, deduplicate extras, replace cleanly."""
        state = self.planner.state
        if not state.basket_side or state.basket_qty <= 0 or state.basket_avg_entry <= 0:
            return False
        side = state.basket_side
        qty = math.floor(state.basket_qty / self.amount_step) * self.amount_step
        if qty <= 0:
            return False
        tick_size = self.planner.dca.tick_size
        max_safe_sl = 0.95 * self.executor.risk_guard.config.liquidation_safety_factor / max(self.config.leverage, 1)
        sl_frac = min(float(self.config.v3_hard_sl_bps) / 10_000.0, max_safe_sl)
        raw_sl = state.basket_avg_entry * (1.0 - sl_frac) if side == "LONG" else state.basket_avg_entry * (1.0 + sl_frac)
        sl_px = round(math.floor(raw_sl / tick_size) * tick_size, 8) if side == "LONG" else round(math.ceil(raw_sl / tick_size) * tick_size, 8)
        if sl_px <= 0:
            return False

        open_orders = tick.orders
        if refresh_orders and callable(getattr(self.executor.exchange_client, "fetch_open_orders", None)):
            try:
                fetched = await asyncio.to_thread(self.executor.exchange_client.fetch_open_orders, "XRP/USDT:USDT")
                if isinstance(fetched, list):
                    open_orders = fetched
            except Exception as exc:
                logger.warning("Fresh open_orders fetch before V3 SL sync failed: %s", exc)

        # Deduplicate any pre-existing multiple STOP_MARKET orders for (XRPUSDT, side) first
        keeper = await self._deduplicate_v3_stop_orders(
            open_orders, side=side, target_qty=qty, target_sl=sl_px, tick_size=tick_size
        )
        if keeper is not None:
            k_qty = float(keeper.get("amount") or keeper.get("contracts") or 0.0)
            k_px = self._order_trigger_price(keeper)
            k_id = str(keeper.get("id") or "")
            k_coid = keeper.get("clientOrderId") or keeper.get("client_id")
            qty_ok = abs(k_qty - qty) <= max(self.amount_step, 1e-6)
            px_ok = k_px > 0 and abs(k_px - sl_px) <= (2.0 * tick_size + 1e-9)
            if qty_ok and px_ok:
                changed = (
                    state.v3_sl_order_id != k_id
                    or abs(float(state.v3_sl_qty or 0.0) - k_qty) > 1e-6
                    or abs(float(state.v3_sl_price or 0.0) - k_px) > 1e-9
                )
                state.v3_sl_order_id = k_id or state.v3_sl_order_id
                state.v3_sl_client_id = str(k_coid) if k_coid else state.v3_sl_client_id
                state.v3_sl_qty = k_qty
                state.v3_sl_price = k_px
                if changed:
                    self.planner.save_state()
                return False

            # SL qty or trigger price must change -> cancel ALL existing XRPUSDT stops FIRST (no duplicate left!)
            for old_stop in self._find_matching_v3_stop_orders(open_orders, self.config.symbol, side):
                if await self._cancel_exchange_order_raw(old_stop):
                    self.orphan_orders_swept += 1
            open_orders = [
                o for o in open_orders
                if o not in self._find_matching_v3_stop_orders(open_orders, self.config.symbol, side)
            ]
        else:
            qty_same = abs(qty - float(state.v3_sl_qty or 0.0)) < self.amount_step
            px_same = abs(sl_px - float(state.v3_sl_price or 0.0)) < (self.config.tp_reprice_min_ticks * tick_size)
            if state.v3_sl_order_id and qty_same and px_same:
                return False

        self.watcher.register_planned_sl(self.config.symbol, side, sl_px)
        res = await asyncio.to_thread(
            self.watcher.sync_ladder_sl_create_first_cancel_second,
            symbol=self.config.symbol,
            side=side,
            live_qty=qty,
            mark_price=tick.price,
            open_orders=open_orders,
        )
        sl_res = res.get("sl_result") or {}
        new_id = sl_res.get("new_order_id") or sl_res.get("id")
        if new_id:
            state.v3_sl_order_id = str(new_id)
        state.v3_sl_qty = float(qty)
        state.v3_sl_price = float(sl_px)
        self.planner.save_state()
        return True

    async def _ensure_v3_resting_tp_order(self, tick: MarketTick) -> bool:
        """Place/reprice PostOnly Maker TP at max(130 bps, 1.05 * step_bps) from weighted avg entry."""
        state = self.planner.state
        if not state.basket_side or state.basket_qty <= 0 or state.basket_avg_entry <= 0:
            return False
        side = state.basket_side
        qty = math.floor(state.basket_qty / self.amount_step) * self.amount_step
        if qty <= 0:
            return False
        tick_size = self.planner.dca.tick_size
        eff_step = max(float(state.v3_step_bps or 0.0), float(self.last_v3_step_bps or 0.0), 20.0)
        tp_bps = max(float(self.config.v3_tp_min_bps), float(self.config.v3_tp_step_mult) * eff_step)
        raw_tp = state.basket_avg_entry * (1.0 + tp_bps / 10_000.0) if side == "LONG" else state.basket_avg_entry * (1.0 - tp_bps / 10_000.0)
        new_tp = round(math.ceil(raw_tp / tick_size) * tick_size, 8) if side == "LONG" else round(math.floor(raw_tp / tick_size) * tick_size, 8)
        # Keep strictly PostOnly maker (never cross top-of-book on placement)
        if side == "LONG":
            new_tp = max(new_tp, round(tick.ask + tick_size, 8))
        else:
            new_tp = min(new_tp, round(tick.bid - tick_size, 8))
        old_tp = state.resting_tp_order
        min_delta = self.config.tp_reprice_min_ticks * tick_size
        if old_tp is not None:
            price_same = abs(new_tp - float(old_tp.get("price", 0.0))) < min_delta
            qty_same = abs(qty - float(old_tp.get("qty", 0.0))) < self.amount_step
            if price_same and qty_same:
                return False
            await self._cancel_resting_tp()
        dec = TradeDecision(
            decision_id=f"xrp-v3tp-{uuid.uuid4().hex[:14]}",
            symbol=self.config.symbol,
            action=f"CLOSE_{side}",
            order_type="LIMIT",
            entry_price=new_tp,
            qty=qty,
            margin_vst=0.0,
            leverage=self.config.leverage,
            reason="V3_POSTONLY_MAKER_TP",
        )
        client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
        result = await asyncio.to_thread(
            self.router.submit,
            dec,
            price=tick.price,
            positions=self._symbol_positions(tick.positions),
            orders=self._symbol_open_orders(tick.orders),
            immediate_or_cancel=False,
            protective_close=True,
        )
        if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
            leftover_grid = list(state.resting_grid_orders)
            self._apply_fill(result.filled_qty, result.avg_price, action="CLOSE_BASKET", side=side, funding=tick.funding_rate, clear_pending=False)
            for g_item in leftover_grid:
                await self._cancel_resting_order(g_item, is_dca=True)
            return True
        if result.status == "SUBMITTED" and result.exchange_order_id:
            state.resting_tp_order = {
                "client_id": result.client_order_id or client_id,
                "order_id": str(result.exchange_order_id),
                "price": float(new_tp),
                "qty": float(qty),
                "side": side,
            }
            self.planner.save_state()
            return True
        return False

    async def _ensure_v3_resting_grid_orders(self, tick: MarketTick, step_bps: float) -> int:
        """Place resting PostOnly L2-L3 orders (1.25x / 1.50x) WITHOUT freezing on Hurst or VOL_SHOCK."""
        state = self.planner.state
        if not state.basket_side or state.basket_qty <= 0:
            return 0
        planned = self.planner.plan_v3_resting_grid_levels(
            bid=tick.bid,
            ask=tick.ask,
            tick_size=self.planner.dca.tick_size,
            step_bps=step_bps,
        )
        placed = 0
        # Strictly XRPUSDT-scoped positions & entry orders (NEVER leak BNB/LINK/AAVE margin or closing TP!)
        working_orders = [o for o in self._symbol_open_orders(tick.orders) if not self._is_closing_or_stop_order(o)]
        working_positions = list(self._symbol_positions(tick.positions))
        if not any(
            str(p.get("symbol") or "").upper() == self.config.symbol
            and str(p.get("positionSide") or p.get("side") or "").upper() == state.basket_side
            and float(p.get("contracts") or 0.0) > 0
            for p in working_positions
        ):
            working_positions.append({
                "symbol": self.config.symbol,
                "positionSide": state.basket_side,
                "contracts": float(state.basket_qty),
                "entry_price": float(state.basket_avg_entry),
                "mark_price": float(tick.price),
                "leverage": int(self.config.leverage),
            })
        for level_plan in planned:
            qty = math.floor(level_plan["qty"] / self.amount_step) * self.amount_step
            if qty <= 0:
                continue
            side = level_plan["side"]
            px = float(level_plan["price"])
            max_safe_sl = 0.95 * self.executor.risk_guard.config.liquidation_safety_factor / max(self.config.leverage, 1)
            sl_frac = min(float(self.config.v3_hard_sl_bps) / 10_000.0, max_safe_sl)
            grid_sl = px * (1.0 - sl_frac if side == "LONG" else 1.0 + sl_frac)
            dec = TradeDecision(
                decision_id=f"xrp-v3l{level_plan['level']}-{uuid.uuid4().hex[:14]}",
                symbol=self.config.symbol,
                action=f"OPEN_{side}",
                order_type="LIMIT",
                entry_price=px,
                qty=qty,
                margin_vst=float(level_plan["margin_vst"]),
                leverage=self.config.leverage,
                reason=f"V3_RESTING_GRID_L{level_plan['level']}",
                sl_price=grid_sl,
            )
            client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
            result = await asyncio.to_thread(
                self.router.submit,
                dec,
                price=tick.price,
                positions=working_positions,
                orders=working_orders,
                immediate_or_cancel=False,
                allow_concurrent_dca_grid=True,
            )
            if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
                self._apply_fill(result.filled_qty, result.avg_price, action="ADD_DCA", side=side, funding=tick.funding_rate, clear_pending=False)
                placed += 1
            elif result.status == "SUBMITTED" and result.exchange_order_id:
                rec_cid = result.client_order_id or client_id
                rec_oid = str(result.exchange_order_id)
                state.resting_grid_orders.append({
                    "level": int(level_plan["level"]),
                    "side": side,
                    "client_id": rec_cid,
                    "order_id": rec_oid,
                    "price": px,
                    "qty": qty,
                    "margin_vst": float(level_plan["margin_vst"]),
                    "funding": tick.funding_rate,
                })
                working_orders.append({
                    "id": rec_oid,
                    "clientOrderId": rec_cid,
                    "symbol": self.config.symbol,
                    "positionSide": side,
                    "type": "LIMIT",
                    "rawType": "LIMIT",
                    "price": px,
                    "amount": qty,
                    "reduceOnly": False,
                })
                self.planner.save_state()
                placed += 1
            else:
                self._log_grid_reject_rate_limited(int(level_plan["level"]), result.error)
                break
        return placed

    def _symbol_open_orders(self, orders: list[dict]) -> list[dict]:
        """Strictly isolate XRPUSDT open orders — NEVER touch BNB/LINK/AAVE orders."""
        sym = self.config.symbol.upper()
        out: list[dict] = []
        for o in orders:
            raw_sym = str(o.get("symbol") or "").upper().split(":")[0].replace("/", "").replace("-", "")
            if raw_sym == sym:
                out.append(o)
        return out

    async def _cancel_exchange_order_raw(self, order: dict, *, retry_on_transient: bool = False, retry_sleep_fn=None) -> bool:
        oid = order.get("id") or order.get("order_id")
        if not oid:
            return False
        if self._is_cancel_debounced(oid):
            return True
        cid = order.get("clientOrderId") or order.get("client_id")
        try:
            if cid and self.fsm.dca_entry(str(cid)) and not retry_on_transient:
                ok = bool(await asyncio.to_thread(self.executor.cancel_dca_entry, str(cid)))
                if ok:
                    self._record_cancel_dispatched(oid)
                    return True
            if retry_on_transient:
                await self._call_exchange_with_flatten_retry(
                    f"cancel_order({oid})", self.executor.exchange_client.cancel_order, str(oid), "XRP/USDT:USDT",
                    retry_sleep_fn=retry_sleep_fn,
                )
            else:
                await asyncio.to_thread(self.executor.exchange_client.cancel_order, str(oid), "XRP/USDT:USDT")
            self._record_cancel_dispatched(oid)
            if cid and self.fsm.dca_entry(str(cid)):
                try:
                    self.fsm.settle_dca_entry(str(cid), order_id=str(oid), filled_qty=0, terminal=True)
                except Exception:
                    pass
            return True
        except Exception as exc:
            if "109201" in str(exc or "") or "within 1 second" in str(exc or "").lower():
                self._record_cancel_dispatched(oid)
            logger.warning("Failed to cancel XRPUSDT order id=%s: %s", oid, exc)
            return False

    async def reconcile_on_startup_and_tick(self, tick: MarketTick, *, startup: bool = False) -> dict[str, Any]:
        """Deterministic SIGKILL, partial-fill, exchange-close, and orphan-order reconciler.

        Strictly scoped to XRPUSDT ONLY (never touches BNB/LINK/AAVE).
        """
        self.reconciliations_count += 1
        positions = self._positions(tick)
        sym_orders = self._symbol_open_orders(tick.orders)
        state = self.planner.state
        summary: dict[str, Any] = {
            "status": "OK",
            "orphans_swept": 0,
            "adopted_qty": 0.0,
            "closed_while_offline": False,
        }

        # Case 1: Exchange is FLAT for XRPUSDT
        if not positions:
            # 1a) Local state thought we were open -> TP or SL hit while process was dead/offline!
            if state.basket_side and state.basket_qty > 0:
                closed_side = state.basket_side
                realized_net = 0.0
                fees_total = 0.0
                was_sl = False
                seen_ids = set(state.seen_trade_ids)
                new_tids: list[str] = []
                client = self.executor.exchange_client
                if callable(getattr(client, "fetch_my_trades", None)):
                    try:
                        trades = await asyncio.to_thread(client.fetch_my_trades, "XRP/USDT:USDT", None, 50)
                        for tr in trades or []:
                            tid = str(tr.get("id") or "")
                            if not tid or tid in seen_ids:
                                continue
                            seen_ids.add(tid)
                            new_tids.append(tid)
                            fee_obj = tr.get("fee") if isinstance(tr.get("fee"), dict) else {}
                            fee_cost = float(fee_obj.get("cost") or 0.0)
                            t_qty = float(tr.get("amount") or 0.0)
                            t_px = float(tr.get("price") or 0.0)
                            if t_qty > 0 and t_px > 0:
                                sign = 1.0 if closed_side == "LONG" else -1.0
                                realized_net += sign * t_qty * (t_px - state.basket_avg_entry) - fee_cost
                                fees_total += fee_cost
                    except Exception as exc:
                        logger.warning("fetch_my_trades failed during offline close reconciliation: %s", exc)
                # Fallback to fetch_order on tracked TP if trades list unavailable
                if not new_tids and state.resting_tp_order and state.resting_tp_order.get("order_id"):
                    try:
                        ord_row = await asyncio.to_thread(
                            client.fetch_order, str(state.resting_tp_order["order_id"]), "XRP/USDT:USDT"
                        )
                        filled = float(ord_row.get("filled") or 0.0)
                        avg = float(ord_row.get("average") or 0.0)
                        if filled > 0 and avg > 0:
                            sign = 1.0 if closed_side == "LONG" else -1.0
                            fee_cost = self._cost(filled, avg, tick.funding_rate)
                            realized_net = sign * filled * (avg - state.basket_avg_entry) - fee_cost - state.entry_costs_vst
                            fees_total = fee_cost
                            new_tids.append(f"tp-{ord_row.get('id')}")
                    except Exception:
                        pass
                was_sl = (realized_net < 0.0) if new_tids else bool(self.config.enable_v3_regime_mirror)
                if new_tids:
                    dedup_key = tuple(sorted(new_tids))
                    # Record in ReserveLedger ONLY if positive net PnL (never deduct losses!)
                    self._record_reserve_close(
                        cycle_id=state.cycle_id,
                        trade_ids=dedup_key,
                        net_pnl_vst=realized_net,
                        fees_vst=fees_total + state.entry_costs_vst,
                    )
                    self.closed_cycle_pnl += realized_net
                    state.session_realized_pnl_vst += realized_net
                    state.session_fees_vst += fees_total
                    self.total_fees_vst += fees_total
                    state.seen_trade_ids = sorted(seen_ids)[-200:]
                # Sweep ALL leftover XRPUSDT bracket/grid orders (0 orphans!)
                for ord_row in sym_orders:
                    if await self._cancel_exchange_order_raw(ord_row):
                        summary["orphans_swept"] += 1
                        self.orphan_orders_swept += 1
                self.fsm.release_dca_leg(self.config.symbol, closed_side)
                cd_until = state.sl_cooldown_until_ts
                sl_ts = None
                if was_sl:
                    sl_ts = time.time()
                    if self.config.enable_v3_regime_mirror and self.config.v3_cooldown_after_sl_minutes > 0:
                        cd_until = max(cd_until, sl_ts + float(self.config.v3_cooldown_after_sl_minutes) * 60.0)
                self._reset_basket_preserving_session(sl_cooldown_until_ts=cd_until, add_sl_hit_ts=sl_ts)
                status_tag = "CLOSED_WHILE_OFFLINE_RECONCILED" if startup else "EXCHANGE_POSITION_CLOSED_RESET"
                summary["status"] = status_tag
                summary["closed_while_offline"] = True
                self.actions.append(status_tag)
                return summary

            # 1b) Both local and exchange are FLAT -> sweep any orphan XRPUSDT orders (leave other symbols untouched!)
            if sym_orders:
                for ord_row in sym_orders:
                    if await self._cancel_exchange_order_raw(ord_row):
                        summary["orphans_swept"] += 1
                        self.orphan_orders_swept += 1
                state.resting_grid_orders = []
                state.resting_tp_order = None
                state.v3_sl_order_id = None
                state.v3_sl_qty = 0.0
                state.v3_sl_price = 0.0
                self.planner.save_state()
                summary["status"] = "ORPHAN_ORDERS_SWEPT"
                self.actions.append("ORPHAN_ORDERS_SWEPT")
            return summary

        # Case 2: Exchange reports OPEN XRPUSDT position (partial fill / SIGKILL recovery!)
        pos_side, pos = next(iter(positions.items()))
        live_qty = float(pos.get("contracts") or 0.0)
        live_entry = float(pos.get("entry_price") or tick.price)
        qty_mismatch = (state.basket_side != pos_side) or (not math.isclose(state.basket_qty, live_qty, rel_tol=1e-6, abs_tol=1e-6))
        if startup or qty_mismatch or state.pending:
            state.basket_side = pos_side  # type: ignore[assignment]
            state.basket_qty = live_qty
            state.basket_avg_entry = live_entry
            state.basket_margin_used = live_qty * live_entry / max(self.config.leverage, 1)
            state.dca_levels_filled = max(1, state.dca_levels_filled)
            state.last_entry = live_entry
            if state.cycle_opened_ts <= 0.0:
                state.cycle_opened_ts = time.time()
            state.pending = None
            # Cancel duplicate / stale non-reduceOnly entry orders on XRPUSDT on recovery
            tracked_grid_ids = {str(g.get("order_id")) for g in state.resting_grid_orders if g.get("order_id")}
            for ord_row in sym_orders:
                is_reduce = str(ord_row.get("reduceOnly")).lower() == "true"
                oid = str(ord_row.get("id") or "")
                raw_t = str(ord_row.get("rawType") or ord_row.get("type") or "").upper()
                if (not is_reduce) and "STOP" not in raw_t and (startup or oid not in tracked_grid_ids):
                    if await self._cancel_exchange_order_raw(ord_row):
                        summary["orphans_swept"] += 1
                        self.orphan_orders_swept += 1
            if startup:
                state.resting_grid_orders = []
            # Invalidate SL/TP tracking when qty changed so they are cleanly replaced for exact live_qty
            if qty_mismatch:
                if state.resting_tp_order:
                    await self._cancel_resting_tp()
                state.v3_sl_order_id = None
                state.v3_sl_qty = 0.0
                state.v3_sl_price = 0.0
            self.planner.save_state()
            summary["adopted_qty"] = live_qty
            summary["status"] = "PARTIAL_OR_SIGKILL_RECOVERED"
            self.actions.append("PARTIAL_OR_SIGKILL_RECOVERED")

        # Always deduplicate & verify protective SL matches exact live_qty (XRPUSDT only!)
        if self.config.enable_v3_regime_mirror:
            await self._ensure_v3_resting_tp_order(tick)
            await self._ensure_v3_protective_sl(tick, refresh_orders=False)
        return summary

    def _write_crisis_handover_artifact(self, *, tick: MarketTick, reason: str, pair_pnl_vst: float) -> Path:
        out_path = self.run_dir / "xrp_crisis_handover.json"
        state = self.planner.state
        payload = {
            "symbol": self.config.symbol,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trigger_reason": reason,
            "crisis_frozen": True,
            "live_emergency_hedge_enabled": bool(self.config.live_emergency_hedge_enabled),
            "basket_side": state.basket_side,
            "basket_qty": float(state.basket_qty),
            "basket_avg_entry": float(state.basket_avg_entry),
            "mark_price": float(tick.price),
            "session_pair_pnl_vst": round(float(pair_pnl_vst), 4),
            "immutable_reserve_balance_vst": str(self.reserve_ledger.reserve_balance_vst),
            "consecutive_sl_24h": len(state.consecutive_sl_timestamps),
        }
        _atomic_write_json(out_path, payload)
        return out_path

    async def evaluate_crisis_handover(self, tick: MarketTick, *, atr_15m_bps: float) -> bool:
        """Deterministic HERMES_HANDOVER crisis freeze (NEVER submits live hedge when flag is False)."""
        state = self.planner.state
        if state.crisis_frozen:
            return True
        now_s = time.time()
        positions = self._positions(tick)
        open_upnl = sum(
            float(p.get("unrealized_pnl") or 0.0)
            for p in positions.values()
        )
        session_pair_pnl = float(state.session_realized_pnl_vst) + open_upnl
        dd_limit = abs(float(self.config.max_pair_drawdown_vst))
        recent_sl = [t for t in state.consecutive_sl_timestamps if t >= now_s - 86_400.0]
        state.consecutive_sl_timestamps = recent_sl

        reasons: list[str] = []
        if session_pair_pnl <= -dd_limit:
            reasons.append(f"PAIR_DD_BREACH({session_pair_pnl:.2f}<=-{dd_limit:.2f})")
        if len(recent_sl) >= int(self.config.crisis_consecutive_sl_limit):
            reasons.append(f"CONSECUTIVE_SL_24H({len(recent_sl)}>={self.config.crisis_consecutive_sl_limit})")
        if positions and float(atr_15m_bps) >= float(self.config.crisis_atr_shock_bps):
            reasons.append(f"ATR_SHOCK_WITH_INVENTORY({atr_15m_bps:.1f}>={self.config.crisis_atr_shock_bps:.1f})")

        if not reasons:
            return False

        reason = "|".join(reasons)
        state.crisis_frozen = True
        state.crisis_reason = reason
        state.crisis_triggered_ts = now_s
        # Cancel ALL unfilled non-reduceOnly resting XRPUSDT grid orders (preserve protective SL/TP!)
        await self._cancel_all_resting_grid()
        for ord_row in self._symbol_open_orders(tick.orders):
            is_reduce = str(ord_row.get("reduceOnly")).lower() == "true"
            raw_t = str(ord_row.get("rawType") or ord_row.get("type") or "").upper()
            if (not is_reduce) and "STOP" not in raw_t:
                if await self._cancel_exchange_order_raw(ord_row):
                    self.orphan_orders_swept += 1
        self.planner.save_state()
        self._write_crisis_handover_artifact(tick=tick, reason=reason, pair_pnl_vst=session_pair_pnl)
        self.actions.append("CRISIS_HANDOVER_FROZEN")
        return True

    def try_clear_crisis_freeze(self, auth_path: Path) -> bool:
        """Clear persisted crisis freeze ONLY if explicit HermesRestartAuthorization file has non-empty token."""
        if not self.planner.state.crisis_frozen:
            return True
        if not auth_path.is_file():
            return False
        try:
            obj = json.loads(auth_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not str(obj.get("token") or "").strip():
            return False
        self.planner.state.crisis_frozen = False
        self.planner.state.crisis_reason = None
        self.planner.state.crisis_triggered_ts = 0.0
        self.planner.state.consecutive_sl_timestamps = []
        self.planner.state.session_realized_pnl_vst = 0.0
        self.planner.save_state()
        return True

    async def _submit_close_with_flatten_retry(
        self,
        decision: TradeDecision,
        *,
        price: float,
        positions: list[dict],
        orders: list[dict],
        immediate_or_cancel: bool,
        retry_sleep_fn=None,
    ):
        """Submit reduceOnly close order during shutdown flatten with 5-attempt transient retry (incl. router REJECTED on 109500)."""
        attempts = 5
        last_res = None
        for att in range(1, attempts + 1):
            try:
                res = await asyncio.to_thread(
                    self.router.submit,
                    decision,
                    price=price,
                    positions=positions,
                    orders=orders,
                    immediate_or_cancel=immediate_or_cancel,
                    protective_close=True,
                )
            except Exception as exc:
                if is_transient_network_error(exc) and att < attempts:
                    self.network_error_recoveries += 1
                    delay_s = float(FLATTEN_RETRY_BACKOFF_SEC[min(att - 1, len(FLATTEN_RETRY_BACKOFF_SEC) - 1)])
                    logger.warning("[XRP] Flatten close submit transient error (attempt %d/%d, backoff %.1fs): %s", att, attempts, delay_s, exc)
                    if retry_sleep_fn is not None:
                        await retry_sleep_fn(delay_s)
                    else:
                        await asyncio.sleep(delay_s)
                    decision = TradeDecision.model_validate({**decision.model_dump(), "decision_id": f"xrp-flatr{att}-{uuid.uuid4().hex[:12]}"})
                    continue
                raise
            last_res = res
            err_txt = str(getattr(res, "error", "") or "")
            if getattr(res, "status", "") in ("REJECTED", "UNKNOWN", "FAILED") and err_txt and is_transient_network_error(RuntimeError(err_txt)) and att < attempts:
                self.network_error_recoveries += 1
                delay_s = float(FLATTEN_RETRY_BACKOFF_SEC[min(att - 1, len(FLATTEN_RETRY_BACKOFF_SEC) - 1)])
                logger.warning("[XRP] Flatten close router transient error (attempt %d/%d, backoff %.1fs): %s", att, attempts, delay_s, err_txt)
                if retry_sleep_fn is not None:
                    await retry_sleep_fn(delay_s)
                else:
                    await asyncio.sleep(delay_s)
                decision = TradeDecision.model_validate({**decision.model_dump(), "decision_id": f"xrp-flatr{att}-{uuid.uuid4().hex[:12]}"})
                continue
            return res
        return last_res

    async def close_all_and_flatten(
        self,
        tick: MarketTick,
        *,
        flatten_limit_sec: float | None = None,
        poll_interval_sec: float = 1.0,
        retry_sleep_fn=None,
    ) -> dict[str, Any]:
        """Clean exit to FLAT: cancel L2/L3 + TP first, work passive top-of-book LIMIT close (keeping SL alive), then MARKET fallback."""
        await self._cancel_all_resting_grid(retry_on_transient=True, retry_sleep_fn=retry_sleep_fn)
        await self._cancel_resting_tp(retry_on_transient=True, retry_sleep_fn=retry_sleep_fn)
        state = self.planner.state
        # Cancel any untracked non-STOP open XRPUSDT orders first while keeping protective SL alive
        for ord_row in self._symbol_open_orders(tick.orders):
            raw_t = str(ord_row.get("rawType") or ord_row.get("type") or "").upper()
            if "STOP" not in raw_t:
                await self._cancel_exchange_order_raw(ord_row, retry_on_transient=True, retry_sleep_fn=retry_sleep_fn)

        eff_limit_sec = max(0.0, float(self.flatten_limit_sec if flatten_limit_sec is None else flatten_limit_sec))
        poll_s = max(0.01, float(poll_interval_sec))
        client = self.executor.exchange_client

        positions = self._positions(tick)
        flatten_net = 0.0
        flatten_fees = 0.0
        limit_filled_any = False
        used_market_fallback = False

        for p_side, pos in positions.items():
            qty = math.floor(float(pos.get("contracts") or 0.0) / self.amount_step) * self.amount_step
            if qty <= 0:
                continue
            entry_px = float(pos.get("entry_price") or state.basket_avg_entry or tick.price)
            sign = 1.0 if p_side == "LONG" else -1.0
            rem_qty = qty
            leg_gross = 0.0
            leg_fees = 0.0

            # 1) Optional gentle passive top-of-book reduceOnly LIMIT close (protective SL remains alive while polling!)
            if eff_limit_sec > 0.0:
                tick_sz = max(float(self.planner.dca.tick_size or 0.0001), 1e-8)
                raw_quote = float(tick.ask if p_side == "LONG" else tick.bid)
                if not (math.isfinite(raw_quote) and raw_quote > 0.0):
                    raw_quote = float(tick.price)
                lim_px = (
                    round(math.ceil(raw_quote / tick_sz) * tick_sz, 8)
                    if p_side == "LONG"
                    else round(math.floor(raw_quote / tick_sz) * tick_sz, 8)
                )
                lim_dec = TradeDecision(
                    decision_id=f"xrp-flatlim-{uuid.uuid4().hex[:14]}",
                    symbol=self.config.symbol,
                    action=f"CLOSE_{p_side}",
                    order_type="LIMIT",
                    entry_price=lim_px,
                    qty=rem_qty,
                    margin_vst=0.0,
                    leverage=self.config.leverage,
                    reason="SESSION_END_PASSIVE_FLATTEN",
                )
                lim_res = await self._submit_close_with_flatten_retry(
                    lim_dec,
                    price=tick.price,
                    positions=self._symbol_positions(tick.positions),
                    orders=self._symbol_open_orders(tick.orders),
                    immediate_or_cancel=False,
                    retry_sleep_fn=retry_sleep_fn,
                )
                if lim_res is not None and lim_res.status == "FILLED" and float(lim_res.filled_qty or 0.0) > 0.0:
                    fq = min(rem_qty, float(lim_res.filled_qty))
                    fpx = float(lim_res.avg_price or lim_px)
                    fee_m = self._maker_close_cost(fq, fpx, tick.funding_rate)
                    leg_gross += sign * fq * (fpx - entry_px)
                    leg_fees += fee_m
                    rem_qty = max(0.0, math.floor((rem_qty - fq + 1e-9) / self.amount_step) * self.amount_step)
                    limit_filled_any = True
                elif lim_res is not None and lim_res.status == "SUBMITTED" and lim_res.exchange_order_id:
                    lim_oid = str(lim_res.exchange_order_id)
                    lim_cid = lim_res.client_order_id
                    wait_deadline = time.monotonic() + eff_limit_sec
                    accounted_filled = 0.0
                    last_avg = lim_px
                    while time.monotonic() < wait_deadline and rem_qty > 1e-8:
                        await asyncio.sleep(min(poll_s, max(0.005, wait_deadline - time.monotonic())))
                        try:
                            ord_st = await self._call_exchange_with_flatten_retry(
                                f"fetch_order({lim_oid})", client.fetch_order, lim_oid, "XRP/USDT:USDT",
                                max_attempts=3, retry_sleep_fn=retry_sleep_fn,
                            )
                        except Exception as exc:
                            logger.warning("Passive flatten poll fetch_order(%s) failed: %s", lim_oid, exc)
                            continue
                        f_now = float(ord_st.get("filled") or 0.0)
                        if ord_st.get("average") is not None and float(ord_st["average"]) > 0.0:
                            last_avg = float(ord_st["average"])
                        st_low = str(ord_st.get("status") or "").lower()
                        if f_now >= qty - 1e-8 or st_low in ("closed", "filled"):
                            accounted_filled = min(qty, f_now if f_now > 0.0 else qty)
                            break
                        if st_low in ("canceled", "cancelled", "expired", "rejected"):
                            accounted_filled = min(qty, max(0.0, f_now))
                            break
                    if accounted_filled < qty - 1e-8:
                        await self._cancel_resting_order(
                            {"order_id": lim_oid, "client_id": lim_cid},
                            is_dca=False, retry_on_transient=True, retry_sleep_fn=retry_sleep_fn,
                        )
                        try:
                            ord_after = await self._call_exchange_with_flatten_retry(
                                f"fetch_order({lim_oid})", client.fetch_order, lim_oid, "XRP/USDT:USDT",
                                max_attempts=3, retry_sleep_fn=retry_sleep_fn,
                            )
                            f_after = float(ord_after.get("filled") or 0.0)
                            if ord_after.get("average") is not None and float(ord_after["average"]) > 0.0:
                                last_avg = float(ord_after["average"])
                            accounted_filled = max(accounted_filled, min(qty, max(0.0, f_after)))
                        except Exception:
                            pass
                    if accounted_filled > 0.0:
                        fee_m = self._maker_close_cost(accounted_filled, last_avg, tick.funding_rate)
                        leg_gross += sign * accounted_filled * (last_avg - entry_px)
                        leg_fees += fee_m
                        rem_qty = max(0.0, math.floor((qty - accounted_filled + 1e-9) / self.amount_step) * self.amount_step)
                        limit_filled_any = True
                    if lim_cid:
                        try:
                            self.executor.ledger.update_status(
                                lim_cid,
                                "FILLED" if rem_qty <= 0.0 else "REJECTED",
                                lim_oid,
                                filled_qty=accounted_filled,
                                avg_price=last_avg if accounted_filled > 0.0 else None,
                            )
                        except Exception:
                            pass

            # 2) Cancel protective SL before MARKET fallback (or immediately after LIMIT fill)
            if state.v3_sl_order_id:
                await self._cancel_resting_order(
                    {"order_id": state.v3_sl_order_id},
                    is_dca=False, retry_on_transient=True, retry_sleep_fn=retry_sleep_fn,
                )
                state.v3_sl_order_id = None
                state.v3_sl_qty = 0.0
                state.v3_sl_price = 0.0
                self.planner.save_state()

            # 3) Immediate / timeout reduceOnly MARKET fallback for any remaining open contracts
            if rem_qty > 0.0:
                used_market_fallback = True
                live_orders_for_mkt = [o for o in self._symbol_open_orders(tick.orders) if "STOP" not in str(o.get("rawType") or o.get("type") or "").upper()]
                dec = TradeDecision(
                    decision_id=f"xrp-flat-{uuid.uuid4().hex[:14]}",
                    symbol=self.config.symbol,
                    action=f"CLOSE_{p_side}",
                    order_type="MARKET",
                    entry_price=tick.price,
                    qty=rem_qty,
                    margin_vst=0.0,
                    leverage=self.config.leverage,
                    reason="SESSION_END_FLATTEN",
                )
                res = await self._submit_close_with_flatten_retry(
                    dec,
                    price=tick.price,
                    positions=self._symbol_positions(tick.positions),
                    orders=live_orders_for_mkt,
                    immediate_or_cancel=True,
                    retry_sleep_fn=retry_sleep_fn,
                )
                fill_q = float(res.filled_qty) if (res is not None and getattr(res, "filled_qty", 0) > 0) else rem_qty
                fill_px = float(res.avg_price) if (res is not None and getattr(res, "avg_price", None)) else float(tick.price)
                exit_fee = self._cost(fill_q, fill_px, tick.funding_rate)
                leg_gross += sign * fill_q * (fill_px - entry_px)
                leg_fees += exit_fee

            entry_cost_share = state.entry_costs_vst if p_side == state.basket_side else 0.0
            flatten_net += (leg_gross - leg_fees - entry_cost_share)
            flatten_fees += leg_fees
            self.fsm.release_dca_leg(self.config.symbol, p_side)

        # 4) Final XRPUSDT-scoped orphan SL / working order sweep (0 orphans guaranteed!)
        if state.v3_sl_order_id:
            await self._cancel_resting_order(
                {"order_id": state.v3_sl_order_id},
                is_dca=False, retry_on_transient=True, retry_sleep_fn=retry_sleep_fn,
            )
            state.v3_sl_order_id = None
            state.v3_sl_qty = 0.0
            state.v3_sl_price = 0.0
            self.planner.save_state()
        live_open_after = tick.orders
        if callable(getattr(client, "fetch_open_orders", None)):
            try:
                live_open_after = await self._call_exchange_with_flatten_retry(
                    "fetch_open_orders", client.fetch_open_orders, max_attempts=5, retry_sleep_fn=retry_sleep_fn
                )
            except Exception:
                live_open_after = tick.orders
        for rem_ord in self._symbol_open_orders(list(live_open_after or [])):
            await self._cancel_exchange_order_raw(rem_ord, retry_on_transient=True, retry_sleep_fn=retry_sleep_fn)

        self.exit_flatten_pnl_vst += flatten_net
        self.exit_flatten_fees_vst += flatten_fees
        self.total_fees_vst += flatten_fees
        state.session_realized_pnl_vst += flatten_net
        state.session_fees_vst += flatten_fees
        if abs(flatten_net) > 0.0 or flatten_fees > 0.0:
            self._record_reserve_close(
                cycle_id=state.cycle_id,
                trade_ids=(f"flatten-{state.cycle_id}-{int(time.time() * 1000)}",),
                net_pnl_vst=flatten_net,
                fees_vst=flatten_fees,
            )
        self._reset_basket_preserving_session()
        self.actions.append("SESSION_FLATTENED")
        close_mode = "PASSIVE_LIMIT" if (limit_filled_any and not used_market_fallback) else ("PARTIAL_LIMIT_THEN_MARKET" if (limit_filled_any and used_market_fallback) else "MARKET")
        return {
            "status": "SESSION_FLATTENED",
            "close_mode": close_mode,
            "exit_flatten_pnl_vst": round(flatten_net, 6),
            "exit_flatten_fees_vst": round(flatten_fees, 6),
        }

    async def _step_v3_mirror(self, tick: MarketTick) -> str:
        """XRPUSDT DynDCA v3 Regime-Mirrored step loop (P4_sp22_tp130_sl420_cd120)."""
        regime, atr_15m_bps = self._compute_v3_regime_and_atr(tick)
        step_bps = self.planner.compute_v3_step_bps(atr_15m_bps=atr_15m_bps, spread_bps=tick.spread_bps)
        self.last_v3_regime = regime
        self.last_v3_atr_15m_bps = atr_15m_bps
        self.last_v3_step_bps = step_bps
        self.last_features = {"v3_regime": regime, "atr_15m_bps": atr_15m_bps, "v3_step_bps": step_bps, "btc_4h_bps": tick.btc_4h_bps}

        self.watcher.touch_feed_heartbeat()
        # Opt-in --weekend-only CME window gate (Fri 21:00 UTC -> Sun 21:00 UTC, flatten lead before open)
        if getattr(self.config, "weekend_only", False):
            wk_state = classify_cme_weekend_window(
                datetime.now(timezone.utc),
                flatten_lead_min=int(getattr(self.config, "weekend_flatten_lead_min", 15)),
            )
            if wk_state == "PRE_MONDAY_FLATTEN":
                if self.planner.state.basket_side or self._positions(tick) or self._symbol_open_orders(tick.orders):
                    await self.close_all_and_flatten(tick)
                    self.actions.append("WEEKEND_PRE_MONDAY_FLATTEN")
                    return "WEEKEND_PRE_MONDAY_FLATTEN"
                self.actions.append("WEEKEND_PRE_MONDAY_PAUSED")
                return "WEEKEND_PRE_MONDAY_PAUSED"
            if wk_state == "WEEKDAY_PAUSED" and not self.planner.state.basket_side and not self._positions(tick):
                self.actions.append("WEEKEND_WEEKDAY_PAUSED")
                return "WEEKEND_WEEKDAY_PAUSED"

        pending_action = (self.planner.state.pending or {}).get("action")
        if await self._reconcile_pending(freeze_entries=False):
            if pending_action in ("OPEN_BASKET", "ADD_DCA") and self.planner.state.basket_side:
                await self._ensure_v3_resting_grid_orders(tick, step_bps)
                await self._ensure_v3_resting_tp_order(tick)
                await self._ensure_v3_protective_sl(tick)
            return "ORDER_RECONCILIATION"

        grid_filled = await self._reconcile_resting_grid(tick)
        tp_filled = await self._reconcile_resting_tp(tick)
        if tp_filled and self.planner.state.basket_side is None:
            await self._cancel_all_resting_grid()
            if self.planner.state.v3_sl_order_id:
                await self._cancel_resting_order({"order_id": self.planner.state.v3_sl_order_id}, is_dca=False)
                self.planner.state.v3_sl_order_id = None
                self.planner.save_state()
            return "EXCHANGE_TP_FILLED"
        if grid_filled and self.planner.state.basket_side:
            await self._ensure_v3_resting_tp_order(tick)
            await self._ensure_v3_protective_sl(tick)

        state = self.planner.state
        # Deterministic HERMES_HANDOVER crisis freeze check (zero LLM dependency)
        if await self.evaluate_crisis_handover(tick, atr_15m_bps=atr_15m_bps):
            if state.basket_side and state.basket_qty > 0:
                await self._ensure_v3_protective_sl(tick)
            self.actions.append("V3_CRISIS_FROZEN")
            return "V3_CRISIS_FROZEN"

        positions = self._positions(tick)
        expected = {state.basket_side: state.basket_qty} if (state.basket_side and state.basket_qty > 0) else {}
        if positions.keys() != expected.keys() or any(
            not math.isclose(float(positions[s]["contracts"]), q, rel_tol=1e-8)
            for s, q in expected.items()
        ):
            rec = await self.reconcile_on_startup_and_tick(tick, startup=False)
            return str(rec["status"])

        # Active open cycle: NEVER freeze L2-L3 on VOL_SHOCK or Hurst! Maintain L2-L3, PostOnly TP & atomic SL
        if state.basket_side and state.basket_qty > 0:
            xrp_pos_m, xrp_pend_m, xrp_adv_upnl = self.compute_xrp_scoped_margin(tick)
            ok_bud, _ = self.planner.check_pair_budget_cap(
                used_margin_vst=xrp_pos_m,
                pending_order_margin_vst=xrp_pend_m,
                unrealized_pnl_vst=-xrp_adv_upnl,
            )
            if ok_bud:
                await self._ensure_v3_resting_grid_orders(tick, step_bps)
            await self._ensure_v3_resting_tp_order(tick)
            await self._ensure_v3_protective_sl(tick)

        proposal = self.planner.propose_v3_mirror(
            price=tick.price,
            spread_bps=tick.spread_bps,
            regime=regime,
            atr_15m_bps=atr_15m_bps,
            now_ts=time.time(),
        )
        if proposal.side is None:
            self.actions.append(proposal.reason)
            return proposal.reason

        if proposal.action == "CLOSE_BASKET":
            await self._cancel_all_resting_grid()
            await self._cancel_resting_tp()
            if state.v3_sl_order_id:
                await self._cancel_resting_order({"order_id": state.v3_sl_order_id}, is_dca=False)
                state.v3_sl_order_id = None
                self.planner.save_state()
            qty = math.floor(state.basket_qty / self.amount_step) * self.amount_step
            dec = TradeDecision(
                decision_id=f"xrp-v3ttl-{uuid.uuid4().hex[:14]}",
                symbol=self.config.symbol,
                action=f"CLOSE_{proposal.side}",
                order_type="MARKET",
                entry_price=tick.price,
                qty=qty,
                margin_vst=0.0,
                leverage=self.config.leverage,
                reason=proposal.reason,
            )
            res = await asyncio.to_thread(
                self.router.submit, dec, price=tick.price, positions=tick.positions, orders=tick.orders,
                immediate_or_cancel=True, protective_close=True,
            )
            if res.status == "FILLED" and res.filled_qty > 0 and res.avg_price:
                self._apply_fill(res.filled_qty, res.avg_price, action="CLOSE_BASKET", side=proposal.side, funding=tick.funding_rate, clear_pending=False)
            return proposal.reason

        # OPEN_BASKET immediate MARKET L1 (matches simulate_xrp_dyndca_grid_1m_v3 parity on wide VST spreads;
        # L2/L3 & TP remain strictly passive LIMIT PostOnly and SL is atomic STOP_MARKET)
        side = proposal.side
        buy = side == "LONG"
        price = tick.ask if buy else tick.bid
        valuation = max(price, tick.ask)
        quantity = math.floor(min(proposal.qty, proposal.margin_vst * self.config.leverage / valuation) / self.amount_step) * self.amount_step
        xrp_pos_m, xrp_pend_m, xrp_adv_upnl = self.compute_xrp_scoped_margin(tick)
        bud_ok, bud_reason = self.planner.check_pair_budget_cap(
            used_margin_vst=xrp_pos_m,
            pending_order_margin_vst=xrp_pend_m,
            unrealized_pnl_vst=-xrp_adv_upnl,
            additional_margin_vst=proposal.margin_vst,
        )
        if not bud_ok:
            self.actions.append(bud_reason)
            return bud_reason
        if quantity <= 0 or (tick.free_margin is not None and tick.free_margin < proposal.margin_vst):
            return "INSUFFICIENT_FREE_MARGIN"
        max_safe_sl = 0.95 * self.executor.risk_guard.config.liquidation_safety_factor / max(self.config.leverage, 1)
        sl_frac = min(float(self.config.v3_hard_sl_bps) / 10_000.0, max_safe_sl)
        sl_px = price * (1.0 - sl_frac if buy else 1.0 + sl_frac)
        dec = TradeDecision(
            decision_id=f"xrp-v3l1-{uuid.uuid4().hex[:14]}",
            symbol=self.config.symbol,
            action=f"OPEN_{side}",
            order_type="MARKET",
            entry_price=None,
            qty=quantity,
            margin_vst=proposal.margin_vst,
            leverage=self.config.leverage,
            reason=proposal.reason,
            sl_price=sl_px,
        )
        client_id = self.executor.ledger.make_client_order_id(dec.decision_id, dec.symbol, dec.action)
        state.pending = dict(client_id=client_id, action="OPEN_BASKET", side=side, funding=tick.funding_rate, submitted_at=time.time())
        self.planner.save_state()
        xrp_orders_open = [o for o in self._symbol_open_orders(tick.orders) if not self._is_closing_or_stop_order(o)]
        result = await asyncio.to_thread(
            self.router.submit, dec, price=price,
            positions=self._symbol_positions(tick.positions),
            orders=xrp_orders_open,
            immediate_or_cancel=True,
        )
        if result.status == "FILLED" and result.filled_qty > 0 and result.avg_price:
            self._apply_fill(result.filled_qty, result.avg_price)
            await self._ensure_v3_resting_grid_orders(tick, step_bps)
            await self._ensure_v3_resting_tp_order(tick)
            await self._ensure_v3_protective_sl(tick, refresh_orders=True)
        elif result.status == "REJECTED":
            state.pending = None
            self.planner.save_state()
            self.actions.append(result.error or "REJECTED")
            return result.error or "REJECTED"
        return proposal.action

    async def step(self, tick: MarketTick) -> str:
        if not math.isfinite(tick.price) or tick.price <= 0 or not math.isfinite(tick.spread_bps):
            return "INVALID_MARKET_DATA"
        if self.config.enable_v3_regime_mirror:
            return await self._step_v3_mirror(tick)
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
        if await self._reconcile_pending(freeze_entries=features["hurst"] > self.config.dca_freeze_hurst):
            if pending_action == "OPEN_HEDGE" and self.planner.state.hedge_active:
                await self._cancel_all_resting_grid()
                self.director.maybe_schedule(context, hedge_opened=True)
            if pending_action in ("OPEN_BASKET", "ADD_DCA") and self.planner.state.basket_side and self.config.enable_resting_grid:
                await self._ensure_resting_grid_orders(tick, features, self._positions(tick))
                await self._ensure_resting_tp_order(tick)
            return "ORDER_RECONCILIATION"
        grid_filled = await self._reconcile_resting_grid(tick)
        tp_filled = await self._reconcile_resting_tp(tick)
        if tp_filled and self.planner.state.basket_side is None:
            await self._cancel_all_resting_grid()
            return "EXCHANGE_TP_FILLED"
        if grid_filled and self.planner.state.basket_side:
            await self._ensure_resting_tp_order(tick)
        state = self.planner.state
        positions = self._positions(tick)
        expected = {side: qty for side, qty in ((state.basket_side, state.basket_qty),
                    (state.hedge_side, state.hedge_qty)) if side and qty > 0}
        if positions.keys() != expected.keys() or any(
            not math.isclose(float(positions[side]["contracts"]), qty, rel_tol=1e-8)
            for side, qty in expected.items()
        ):
            reconciled_action = await self._reconcile_exchange_closes(tick)
            if reconciled_action is not None:
                return reconciled_action
            return "POSITION_RECONCILIATION_REQUIRED"
        if state.basket_side and not state.hedge_active and features["hurst"] > self.config.dca_freeze_hurst:
            await self._cancel_all_resting_grid()
        elif self.config.enable_resting_grid and state.basket_side and state.basket_qty > 0 and not state.hedge_active:
            await self._ensure_resting_tp_order(tick)
            await self._ensure_resting_grid_orders(tick, features, positions)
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
            if proposal.action == "OPEN_BASKET":
                # Passive Maker L1 entry: bid for LONG / ask for SHORT, never crossing opposite quote
                price = tick.bid if buy else tick.ask
                if self.config.enable_magnet_effect and tick.book:
                    walls = self.aggregator.analyze_orderbook(tick.book)
                    quote, order_side = (tick.bid, "buy") if buy else (tick.ask, "sell")
                    candidate = self.planner.dca.magnet_price(quote, walls, order_side)
                    if candidate != self.planner.dca.magnet_price(quote, {}, order_side):
                        price = min(price, candidate) if buy else max(price, candidate)
                price = min(price, tick.bid) if buy else max(price, tick.ask)
                passive = True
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
            min_required = (
                max(1.0, target - self.config.trailing_pullback_vst)
                if proposal.action == "CLOSE_BASKET" and proposal.reason == "TRAILING_TAKE_PROFIT"
                else target
            )
            if leg_net <= 0 or leg_net + realized < min_required:
                return "NO_LOSS_TP_VIOLATION"
        if proposal.action == "OPEN_HEDGE":
            await self._cancel_all_resting_grid()
            await self._cancel_resting_tp()
        elif proposal.action == "CLOSE_BASKET":
            await self._cancel_all_resting_grid()
            await self._cancel_resting_tp()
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
            elif proposal.action in ("OPEN_BASKET", "ADD_DCA") and self.config.enable_resting_grid and self._positions(tick).get(side):
                await self._ensure_resting_grid_orders(tick, features, self._positions(tick))
                await self._ensure_resting_tp_order(tick)
        elif result.status == "REJECTED":
            state.pending = None
            self.planner.save_state()
            self.actions.append(result.error or "REJECTED")
            return result.error or "REJECTED"
        return proposal.action


if __name__ == "__main__":
    from tools.run_xrp_dca_hedge import main

    raise SystemExit(main())
