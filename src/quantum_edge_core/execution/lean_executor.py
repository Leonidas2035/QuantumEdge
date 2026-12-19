"""Lean Execution Engine combining RiskGuard, SQLite OrderLedger, and BingX Hedge Mode intents."""

from __future__ import annotations
from quantum_edge_core.execution.bingx_intent import _build_safe_bingx_wire_params

from decimal import Decimal, ROUND_FLOOR
from typing import Any, Literal
import logging
import math

from quantum_edge_core.contracts.lean import OrderResult, TradeDecision
from quantum_edge_core.execution.bingx_intent import build_bingx_order_params
from quantum_edge_core.execution.bingx_vst_adapter import (
    cancel_vst_order_by_id,
    ensure_isolated_margin_and_leverage,
    extract_instrument_specs,
    quantize_price_for_symbol,
)
from quantum_edge_core.execution.order_ledger import (
    OrderLedger,
    OrderThesisFSMStore,
    OrderThesisState,
)
from quantum_edge_core.execution.risk_guard import LeanRiskGuard
from quantum_edge_core.execution.venue_profile import VenueProfile


_ACTION_TO_INTENT = {
    "OPEN_LONG": "open_long",
    "OPEN_SHORT": "open_short",
    "CLOSE_LONG": "close_long",
    "CLOSE_SHORT": "close_short",
}


def _to_ccxt_swap_symbol(symbol: str) -> str:
    if "/" in symbol:
        return symbol
    if symbol.endswith("USDT") and len(symbol) > 4:
        return f"{symbol[:-4]}/USDT:USDT"
    return symbol


class LeanExecutor:
    """Practical, fail-safe BingX order executor without bureaucratic entry interlocks."""

    def __init__(
        self,
        exchange_client: Any,
        ledger: OrderLedger,
        risk_guard: LeanRiskGuard | None = None,
        *,
        order_fsm: OrderThesisFSMStore | None = None,
        limit_order_ttl_sec: float = 1200.0,
        allow_hedge: bool = False,
        no_llm_loss_close: bool = False,
        allow_same_side_dca: bool = False,
        max_dca_levels: int = 4,
        capital_budget_vst: float | None = None,
        margin_mode: Literal["ISOLATED", "CROSS"] = "ISOLATED",
    ) -> None:
        self.margin_mode = margin_mode
        self.last_executed_decision = None
        self._pending_v3_context = {}
        self.exchange_client = exchange_client
        self.ledger = ledger
        self.risk_guard = risk_guard or LeanRiskGuard()
        cfg = getattr(self.risk_guard, "config", None)
        if getattr(cfg, "trading_style", None) in ("shark-cross-hedge", "shark-lock-ddn") and (
            not cfg.shark_demo or margin_mode != "CROSS" or not allow_hedge or order_fsm is None
        ):
            raise ValueError("Shark requires demo CROSS execution with a side-aware FSM")
        self.order_fsm = order_fsm
        self.limit_order_ttl_sec = float(limit_order_ttl_sec)
        self.allow_hedge = allow_hedge
        self.no_llm_loss_close = bool(no_llm_loss_close)
        if allow_same_side_dca and (
            not allow_hedge or order_fsm is None or capital_budget_vst is None
            or not math.isfinite(capital_budget_vst) or capital_budget_vst <= 0
            or not 1 <= max_dca_levels <= 4
        ):
            raise ValueError("DCA requires hedge mode, a durable FSM, a positive budget and 1–4 levels")
        self.allow_same_side_dca = allow_same_side_dca
        self.max_dca_levels = max_dca_levels
        self.capital_budget_vst = capital_budget_vst

    def bind_next_execution_context(self, decision_id: str, **context) -> None:
        if len(self._pending_v3_context) > 64:
            self._pending_v3_context.clear()
        self._pending_v3_context[decision_id] = context

    def _clamp_decision_to_risk_budget(self, decision, *, current_price, venue_profile, live_spread_bps=None):
        """Defense at the writer boundary, including an explicitly supplied quantity."""
        if decision.action not in ("OPEN_LONG", "OPEN_SHORT") or not decision.sl_price:
            return decision
        cfg = self.risk_guard.config
        price = decision.entry_price or current_price
        if not price or price <= 0:
            return decision
        sl = abs(price - decision.sl_price) / price
        side = "LONG" if decision.action == "OPEN_LONG" else "SHORT"
        if self.margin_mode == "CROSS":
            lev = min(decision.leverage or 1, cfg.max_leverage)
        else:
            lev = min(decision.leverage or 1, venue_profile.max_safe_leverage_for_sl(decision.symbol, side, sl,
                        safety_factor=cfg.liquidation_safety_factor, max_leverage_cap=cfg.max_leverage))
        spread = max(float(live_spread_bps or 0), venue_profile.get_spec(decision.symbol).typical_spread_bps)
        out = .5 * spread + venue_profile.taker_fee_bps + (3 if venue_profile.is_sandbox else 2)
        cost = (out + (venue_profile.maker_fee_bps if decision.order_type == "LIMIT" else out)) / 10000
        eff_max_risk = float(cfg.max_risk_per_trade_vst)
        pair_budget = getattr(cfg, "pair_capital_budget_vst", None)
        eff_lev_cap = float(cfg.max_notional_per_pair_vst)
        if pair_budget is not None and float(pair_budget) > 0:
            eff_max_risk = min(eff_max_risk, float(pair_budget) * float(getattr(cfg, "risk_per_trade_r_pct", 0.02)))
            eff_lev_cap = min(eff_lev_cap, float(pair_budget) * float(getattr(cfg, "max_effective_leverage_per_pair", 4.0)))
        cap = min(eff_max_risk / max(sl + cost, 1e-4), eff_lev_cap, cfg.max_notional_per_pair_vst)
        margin = min(decision.margin_vst, cfg.max_margin_vst, cap / lev)
        margin = max(0.01, math.floor(margin * 100) / 100)
        qty = None if decision.qty is None else min(decision.qty, margin * lev / price)
        return decision.model_copy(update={"margin_vst": margin, "leverage": lev, "qty": qty})

    def execute(
        self,
        decision: TradeDecision,
        current_price: float,
        open_positions_count: int = 0,
        position_qty: float | None = None,
        *,
        open_positions: list[dict[str, Any]] | None = None,
        open_orders: list[dict[str, Any]] | None = None,
        protective_close: bool = False,
        dca_level_limit: int | None = None,
        immediate_or_cancel: bool = False,
        allow_concurrent_dca_grid: bool = False,
        post_only: bool = False,
        thesis_invalidated: bool = False,
        opposing_hedge_ev_bps: float | None = None,
        venue_profile: VenueProfile | None = None,
        live_spread_bps: float | None = None,
    ) -> OrderResult:
        context = self._pending_v3_context.pop(decision.decision_id, {})
        thesis_invalidated = context.get("thesis_invalidated", thesis_invalidated)
        adverse_decision_reached = bool(context.get("adverse_decision_reached", False))
        opposing_hedge_ev_bps = context.get("opposing_hedge_ev_bps", opposing_hedge_ev_bps)
        venue_profile = context.get("venue_profile", venue_profile)
        live_spread_bps = context.get("live_spread_bps", live_spread_bps)
        if venue_profile is not None and decision.action in ("OPEN_LONG", "OPEN_SHORT"):
            clamp = getattr(self.risk_guard, "clamp_decision_to_risk_budget", self._clamp_decision_to_risk_budget)
            decision = clamp(decision, current_price=current_price, venue_profile=venue_profile, live_spread_bps=live_spread_bps)
        self.last_executed_decision = decision
        coid = self.ledger.make_client_order_id(
            decision.decision_id, decision.symbol, decision.action
        )

        # 1. Fast-path HOLD
        if decision.action == "HOLD":
            return OrderResult(
                client_order_id=coid,
                symbol=decision.symbol,
                action=decision.action,
                status="SKIPPED_HOLD",
            )

        side = 'LONG' if decision.action.endswith('_LONG') else 'SHORT'
        def same_symbol(item: dict[str, Any]) -> bool:
            return str(item.get('symbol') or '').upper().replace('/', '').split(':')[0] == decision.symbol.upper()
        def leg(item: dict[str, Any]) -> str:
            return str(item.get('positionSide') or item.get('side') or '').upper()
        matched = [p for p in (open_positions or []) if same_symbol(p) and leg(p) == side and float(p.get('contracts') or 0) > 0]
        pnl = matched[0].get('unrealized_pnl') if matched else None
        is_open = decision.action in ('OPEN_LONG', 'OPEN_SHORT')
        dca = self.allow_same_side_dca and is_open

        def reject(reason: str) -> OrderResult:
            return OrderResult(client_order_id=coid, symbol=decision.symbol,
                               action=decision.action, status="REJECTED", error=reason)

        duplicate = any(same_symbol(p) and (not self.allow_hedge or leg(p) in (side, '')) and float(p.get('contracts') or 0) > 0 for p in (open_positions or []))
        duplicate |= any(same_symbol(o) and o.get('reduceOnly') is not True and (not self.allow_hedge or leg(o) in (side, '', 'BUY', 'SELL')) for o in (open_orders or []))
        if self.order_fsm and is_open:
            duplicate |= self.order_fsm.has_active_thesis(decision.symbol, side if self.allow_hedge else None)
        if is_open and duplicate and not dca and (self.allow_hedge or open_positions is not None):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='SAME_SIDE_LEG_ALREADY_OPEN')
        if self.allow_hedge and is_open and (open_positions is None or open_orders is None or self.order_fsm is None):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='HEDGE_STATE_UNAVAILABLE')
        if self.no_llm_loss_close and not protective_close and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT') and (not matched or pnl is None or not math.isfinite(float(pnl))):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='POSITION_PNL_UNAVAILABLE')
        if matched and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT'):
            position_qty = float(matched[0]['contracts'])
        dca_validation: dict[str, Any] = {}
        position_margins: dict[tuple[str, str], float] = {}
        open_entry_margin = 0.0
        entry_margin = decision.margin_vst
        if dca:
            assert self.order_fsm is not None
            record = self.order_fsm.get_record(decision.symbol, side)
            level = int(record["dca_level"]) if record and record["state"] != "FLAT" else 0
            limit = min(self.max_dca_levels, dca_level_limit if dca_level_limit is not None else self.max_dca_levels)
            if not 1 <= limit <= 4:
                return reject("INVALID_DCA_LEVEL_LIMIT")
            if matched and level == 0:
                return reject("UNTRACKED_DCA_POSITION")
            if matched and any(p.get("leverage") is None or float(p["leverage"]) != decision.leverage for p in matched):
                return reject("DCA_LEVERAGE_MISMATCH")
            if not (allow_concurrent_dca_grid and matched) and any(
                same_symbol(o) and o.get("reduceOnly") is not True
                and leg(o) in (side, "", "BUY", "SELL") for o in open_orders or []
            ):
                return reject("DCA_ENTRY_ORDER_ALREADY_OPEN")
            try:
                position_margins, open_entry_margin = self._snapshot_margin(open_positions or [], open_orders or [])
                price = decision.entry_price if decision.order_type == "LIMIT" else max(
                    current_price, decision.entry_price or 0
                )
                if price is None or not math.isfinite(price) or price <= 0:
                    return reject("INVALID_DCA_PRICE")
                if decision.qty is not None and decision.leverage:
                    entry_margin = max(entry_margin, decision.qty * price / decision.leverage)
                if not math.isfinite(entry_margin) or entry_margin <= 0:
                    return reject("INVALID_MARGIN")
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                return reject("CAPITAL_MARGIN_DATA_UNAVAILABLE")
            dca_validation = dict(allow_same_side_dca=True, current_dca_level=level, max_dca_levels=limit,
                capital_budget_vst=self.capital_budget_vst,
                projected_total_margin_vst=sum(position_margins.values()) + open_entry_margin + entry_margin)
            open_positions_count = max(open_positions_count, len(position_margins))
        if is_open and getattr(getattr(self.risk_guard, "config", None), "shark_demo", False):
            observed_legs = {(p.get("symbol"), leg(p)) for p in open_positions or []}
            observed_legs.update((o.get("symbol"), leg(o)) for o in open_orders or [] if not o.get("reduceOnly"))
            open_positions_count = max(open_positions_count, len(observed_legs))
            if decision.qty and decision.qty * current_price > self.risk_guard.config.max_notional_per_pair_vst:
                return reject("MAX_NOTIONAL_EXCEEDED")
        # 2. 4-rule Risk Guard validation
        allowed, reason = self.risk_guard.validate(
            decision=decision.model_copy(update={"margin_vst": entry_margin}) if dca else decision,
            open_positions_count=open_positions_count,
            current_price=current_price,
            **({'allow_hedge': self.allow_hedge,
                'no_llm_loss_close': self.no_llm_loss_close and not protective_close,
                'open_position_unrealized_pnl_vst': float(pnl) if pnl is not None else None,
                'same_side_position_exists': bool(matched) if dca else duplicate}
               if self.allow_hedge or self.no_llm_loss_close else {}),
            **dca_validation,
            **(
                dict(
                    thesis_invalidated=thesis_invalidated,
                    adverse_decision_reached=adverse_decision_reached,
                    opposing_hedge_ev_bps=opposing_hedge_ev_bps,
                    venue_profile=venue_profile,
                    live_spread_bps=live_spread_bps,
                )
                if (venue_profile is not None or thesis_invalidated or adverse_decision_reached)
                else {}
            ),
        )
        if not allowed:
            return OrderResult(
                client_order_id=coid,
                symbol=decision.symbol,
                action=decision.action,
                status="REJECTED",
                error=reason,
            )

        # 3. Idempotent SQLite reservation
        if not self.ledger.reserve(
            client_order_id=coid,
            decision_id=decision.decision_id,
            symbol=decision.symbol,
            action=decision.action,
        ):
            return OrderResult(
                client_order_id=coid,
                symbol=decision.symbol,
                action=decision.action,
                status="REJECTED",
                error="DUPLICATE_CLIENT_ORDER_ID",
            )

        # Reserve the leg before any provider mutation. Retain reservation on uncertain outcomes.
        if self.allow_hedge and is_open:
            try:
                self.order_fsm.open_thesis(symbol=decision.symbol, thesis_id=decision.decision_id,
                    direction=side, initial_state=OrderThesisState.PENDING_LIMIT,
                    decision_id=decision.decision_id, client_order_id=coid,
                    ttl_sec=self.limit_order_ttl_sec, allow_hedge=True,
                    **(dict(max_open_legs=self.risk_guard.config.max_open_positions, observed_legs=observed_legs)
                       if self.risk_guard.config.shark_demo else {}),
                    **(dict(allow_same_side_dca=True, max_dca_levels=limit, capital_budget_vst=self.capital_budget_vst,
                            entry_margin_vst=entry_margin, leverage=decision.leverage,
                            position_margins=position_margins, open_entry_margin=open_entry_margin,
                            allow_concurrent_dca_grid=bool(allow_concurrent_dca_grid and matched)) if dca else {}))
            except Exception as exc:
                self.ledger.update_status(coid, status='REJECTED', error=str(exc))
                return reject(str(exc) if dca and isinstance(exc, ValueError) else f"FSM_RESERVATION_FAILED: {exc}")

        # 4. Canonical BingX Hedge Mode parameters & exchange ISOLATED / leverage enforcement
        intent = _ACTION_TO_INTENT[decision.action]
        mapped = build_bingx_order_params(intent, hedged=True)
        lev = int(decision.leverage) if decision.leverage is not None else 1

        if decision.action in ("OPEN_LONG", "OPEN_SHORT") and not mapped["reduceOnly"]:
            try:
                ensure_isolated_margin_and_leverage(
                    self.exchange_client,
                    symbol=decision.symbol,
                    leverage=lev,
                    position_side=mapped["positionSide"],
                    require_isolated=self.risk_guard.config.require_isolated_margin,
                    margin_mode=self.margin_mode,
                )
            except Exception as exc:
                err_msg = f"ISOLATED_LEVERAGE_SETUP_FAILED: {exc}"
                self.ledger.update_status(coid, status="REJECTED", error=err_msg)
                if dca:
                    self.order_fsm.settle_dca_entry(coid, terminal=True)
                elif self.allow_hedge and self.order_fsm is not None:
                    self.order_fsm.transition(decision.symbol, OrderThesisState.FLAT, side=side, reason='SETUP_FAILED')
                return OrderResult(
                    client_order_id=coid,
                    symbol=decision.symbol,
                    action=decision.action,
                    status="REJECTED",
                    error=err_msg,
                )

        self.last_is_reduce_only = bool(mapped["reduceOnly"])
        params = _build_safe_bingx_wire_params(mapped, coid, decision.order_type, post_only, immediate_or_cancel)

        if decision.action in ("OPEN_LONG", "OPEN_SHORT") and not mapped["reduceOnly"]:
            if not (dca and allow_concurrent_dca_grid and matched):
                if decision.sl_price is not None:
                    params["stopLoss"] = {"triggerPrice": float(decision.sl_price)}
                if decision.tp_price is not None:
                    params["takeProfit"] = {"triggerPrice": float(decision.tp_price)}

        order_type = decision.order_type.lower()
        ref_price = (
            float(decision.entry_price)
            if (decision.entry_price is not None and decision.entry_price > 0)
            else float(current_price)
        )
        limit_price = ref_price if order_type == "limit" else None
        if limit_price is not None and limit_price > 0:
            limit_price = quantize_price_for_symbol(
                decision.symbol,
                limit_price,
                client=self.exchange_client,
                position_side="SHORT" if mapped["side"] == "buy" else "LONG",
            )

        if decision.qty is not None and decision.qty > 0:
            amount = float(decision.qty)
        elif position_qty is not None and position_qty > 0:
            amount = float(position_qty)
        elif decision.margin_vst > 0 and ref_price > 0:
            lev = decision.leverage if decision.leverage is not None else 1
            amount = float((decision.margin_vst * lev) / ref_price)
        else:
            amount = 0.0
        if matched and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT'):
            amount = min(amount, float(matched[0]['contracts']))

        specs = extract_instrument_specs(self.exchange_client)
        sym_norm = str(decision.symbol or "").upper().replace("/", "").replace("-", "").split(":")[0]
        _, qty_step = specs.get(sym_norm, (Decimal("0.0001"), Decimal("0.000001")))
        if amount > 0 and qty_step > 0:
            d_amt = (Decimal(f"{float(amount):.10f}") / qty_step).to_integral_value(rounding=ROUND_FLOOR) * qty_step
            amount = float(d_amt)
        if amount <= 0:
            self.ledger.update_status(coid, status="REJECTED", error="QTY_BELOW_MIN_STEP")
            if dca and self.order_fsm is not None:
                self.order_fsm.settle_dca_entry(coid, terminal=True)
            elif self.allow_hedge and is_open and self.order_fsm is not None:
                self.order_fsm.transition(decision.symbol, OrderThesisState.FLAT, side=side, reason="QTY_BELOW_MIN_STEP")
            return reject("QTY_BELOW_MIN_STEP")

        ccxt_symbol = _to_ccxt_swap_symbol(decision.symbol)

        logging.getLogger(__name__).info("Order %s %s positionSide=%s margin_mode=%s reduceOnly=%s",
                                         coid, decision.symbol, mapped["positionSide"], self.margin_mode, mapped["reduceOnly"])
        # 5. Submit to exchange without blind retries on timeout/exception
        try:
            order = self.exchange_client.create_order(
                symbol=ccxt_symbol,
                type=order_type,
                side=mapped["side"],
                amount=amount,
                price=limit_price,
                params=params,
            )
        except Exception as exc:
            err_msg = str(exc)
            self.ledger.update_status(coid, status="UNKNOWN", error=err_msg)
            if not dca and self.allow_hedge and is_open and self.order_fsm is not None:
                try:
                    self.order_fsm.transition(decision.symbol, OrderThesisState.RECONCILING, side=side, reason='SUBMISSION_OUTCOME_UNKNOWN')
                except Exception:
                    logging.getLogger(__name__).exception('Failed to retain uncertain leg reservation for %s', coid)
            return OrderResult(
                client_order_id=coid,
                symbol=decision.symbol,
                action=decision.action,
                status="UNKNOWN",
                error=err_msg,
            )

        ex_id = (
            str(order["id"])
            if isinstance(order, dict) and order.get("id") is not None
            else None
        )
        raw_status = (
            str(order.get("status") or "").lower()
            if isinstance(order, dict)
            else ""
        )
        final_status = "FILLED" if raw_status in ("closed", "filled") else "SUBMITTED"
        filled_qty = (
            float(order["filled"])
            if isinstance(order, dict) and order.get("filled") is not None
            else (amount if final_status == "FILLED" else 0.0)
        )
        avg_price = (
            float(order["average"])
            if isinstance(order, dict) and order.get("average") is not None
            else (
                float(order["price"])
                if isinstance(order, dict) and order.get("price") is not None
                else limit_price
            )
        )
        if self.allow_same_side_dca:
            terminal = raw_status in ("closed", "filled", "canceled", "cancelled", "expired", "rejected")
            if terminal and isinstance(order, dict) and order.get("filled") is not None:
                final_status = "FILLED" if filled_qty > 0 else "REJECTED"
            if terminal and (
                not isinstance(order, dict) or order.get("filled") is None
                or not math.isfinite(filled_qty) or filled_qty < 0
            ):
                final_status = "UNKNOWN"
            elif final_status == "FILLED" and (
                not isinstance(order, dict) or order.get("filled") is None or filled_qty <= 0
                or order.get("average") is None or not avg_price or not math.isfinite(avg_price)
                or not math.isfinite(filled_qty)
            ):
                final_status = "UNKNOWN"
            if dca:
                self.order_fsm.settle_dca_entry(
                    coid, order_id=ex_id, filled_qty=filled_qty, avg_price=avg_price,
                    terminal=final_status in ("FILLED", "REJECTED"),
                )

        self.ledger.update_status(
            coid,
            status=final_status,
            exchange_order_id=ex_id,
            filled_qty=filled_qty,
            avg_price=avg_price,
        )
        if self.order_fsm is not None:
            try:
                if dca:
                    pass  # Filled or pending state is already recorded with the reservation.
                elif decision.action in ("OPEN_LONG", "OPEN_SHORT"):
                    direction = "LONG" if decision.action == "OPEN_LONG" else "SHORT"
                    if self.risk_guard.config.shark_demo:
                        # Keep the reservation until the exchange position snapshot confirms the fill.
                        init_st = OrderThesisState.PENDING_LIMIT
                    elif order_type == "limit" and final_status != "FILLED":
                        init_st = OrderThesisState.PENDING_LIMIT
                    elif decision.sl_price is not None and decision.sl_price > 0:
                        init_st = OrderThesisState.OPEN_PROTECTED
                    else:
                        init_st = OrderThesisState.OPEN_UNPROTECTED
                    if self.allow_hedge:
                        if ex_id:
                            self.order_fsm.attach_order_id(decision.symbol, side, ex_id)
                        if init_st != OrderThesisState.PENDING_LIMIT:
                            self.order_fsm.transition(decision.symbol, init_st, side=side, reason='EXECUTOR_OPEN', entry_order_id=ex_id)
                    else:
                        self.order_fsm.open_thesis(
                            symbol=decision.symbol,
                            thesis_id=decision.decision_id,
                            direction=direction,
                            initial_state=init_st,
                            decision_id=decision.decision_id,
                            entry_order_id=ex_id,
                            client_order_id=coid,
                            ttl_sec=self.limit_order_ttl_sec,
                            replace_pending_limit=True,
                        )
                elif not is_open and final_status in ("FILLED", "SUBMITTED"):
                    full_close = final_status == "FILLED" and (
                        not self.allow_same_side_dca or (position_qty is not None and filled_qty >= position_qty)
                    )
                    if self.allow_same_side_dca and full_close:
                        self.order_fsm.release_dca_leg(decision.symbol, side)
                    cur_st = self.order_fsm.get_state(decision.symbol, side if self.allow_hedge else None)
                    if cur_st == OrderThesisState.PENDING_LIMIT and matched:
                        self.order_fsm.transition(decision.symbol, OrderThesisState.OPEN_PROTECTED,
                                                  side=side, reason="EXCHANGE_POSITION_CONFIRMED")
                        cur_st = OrderThesisState.OPEN_PROTECTED
                    if cur_st != OrderThesisState.FLAT and not (
                        self.allow_same_side_dca and protective_close and final_status == "SUBMITTED"
                    ):
                        target_st = (
                            OrderThesisState.FLAT
                            if full_close
                            else OrderThesisState.CLOSING
                        )
                        if cur_st != target_st:
                            self.order_fsm.transition(
                                decision.symbol,
                                target_st,
                                reason=f"EXECUTOR_{decision.action}:{final_status}",
                                entry_order_id=ex_id,
                                side=side if self.allow_hedge else None,
                            )
            except Exception as exc:
                logging.getLogger(__name__).exception('FSM update failed for %s', coid)
                return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action,
                    status=final_status, exchange_order_id=ex_id, filled_qty=filled_qty, avg_price=avg_price,
                    error=f'FSM_UPDATE_FAILED: {exc}')
        return OrderResult(
            client_order_id=coid,
            symbol=decision.symbol,
            action=decision.action,
            status=final_status,
            exchange_order_id=ex_id,
            filled_qty=filled_qty,
            avg_price=avg_price,
        )

    @staticmethod
    def _snapshot_margin(positions, orders) -> tuple[dict[tuple[str, str], float], float]:
        """Conservatively value snapshot exposure, rejecting incomplete sizing data."""
        def positive(value) -> float:
            number = float(value)
            if not math.isfinite(number) or number <= 0:
                raise ValueError("Invalid margin input")
            return number

        margins = {}
        leverages = {}
        for pos in positions:
            if float(pos.get("contracts") or 0) == 0:
                continue
            symbol = str(pos["symbol"]).split(":")[0].replace("/", "").upper()
            side = str(pos.get("positionSide") or pos.get("side") or "").upper()
            qty = positive(pos["contracts"])
            leverage = positive(pos["leverage"])
            key = (symbol, side)
            leverages[key] = leverage
            valuation = qty * max(positive(pos["entry_price"]), positive(pos.get("mark_price") or pos["entry_price"])) / leverage
            reported = float(pos.get("isolated_margin") or 0)
            if not math.isfinite(reported) or reported < 0:
                raise ValueError("Invalid isolated margin")
            margins[key] = margins.get(key, 0) + max(valuation, reported)
        pending = 0.0
        for order in orders:
            if str(order.get("reduceOnly")).lower() == "true":
                continue
            symbol = str(order["symbol"]).split(":")[0].replace("/", "").upper()
            side = str(order.get("positionSide") or "").upper()
            remaining = positive(order["amount"]) - float(order.get("filled") or 0)
            if not math.isfinite(remaining) or remaining < 0:
                raise ValueError("Invalid remaining amount")
            pending += remaining * positive(order["price"]) / positive(order.get("leverage") or leverages.get((symbol, side), 1))
        return margins, pending

    def cancel_dca_entry(self, client_id: str) -> bool:
        """Cancel only a known pending entry. Keep the budget reserved until terminal confirmation."""
        if not self.allow_same_side_dca or self.order_fsm is None:
            return False
        entry = self.order_fsm.dca_entry(client_id)
        if not entry or entry["status"] != "PENDING" or not entry["order_id"]:
            return False
        return bool(cancel_vst_order_by_id(self.exchange_client, entry["symbol"], entry["order_id"])["cancelled"])
