"""Lean Execution Engine combining RiskGuard, SQLite OrderLedger, and BingX Hedge Mode intents."""

from __future__ import annotations

from typing import Any
import logging
import math

from quantum_edge_core.contracts.lean import OrderResult, TradeDecision
from quantum_edge_core.execution.bingx_intent import build_bingx_order_params
from quantum_edge_core.execution.bingx_vst_adapter import ensure_isolated_margin_and_leverage
from quantum_edge_core.execution.order_ledger import (
    OrderLedger,
    OrderThesisFSMStore,
    OrderThesisState,
)
from quantum_edge_core.execution.risk_guard import LeanRiskGuard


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
    ) -> None:
        self.exchange_client = exchange_client
        self.ledger = ledger
        self.risk_guard = risk_guard or LeanRiskGuard()
        self.order_fsm = order_fsm
        self.limit_order_ttl_sec = float(limit_order_ttl_sec)
        self.allow_hedge = allow_hedge
        self.no_llm_loss_close = no_llm_loss_close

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
    ) -> OrderResult:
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
        duplicate = any(same_symbol(p) and (not self.allow_hedge or leg(p) in (side, '')) and float(p.get('contracts') or 0) > 0 for p in (open_positions or []))
        duplicate |= any(same_symbol(o) and o.get('reduceOnly') is not True and (not self.allow_hedge or leg(o) in (side, '', 'BUY', 'SELL')) for o in (open_orders or []))
        if self.order_fsm and is_open:
            duplicate |= self.order_fsm.has_active_thesis(decision.symbol, side if self.allow_hedge else None)
        if is_open and duplicate and (self.allow_hedge or open_positions is not None):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='SAME_SIDE_LEG_ALREADY_OPEN')
        if self.allow_hedge and is_open and (open_positions is None or open_orders is None or self.order_fsm is None):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='HEDGE_STATE_UNAVAILABLE')
        if self.no_llm_loss_close and not protective_close and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT') and (not matched or pnl is None or not math.isfinite(float(pnl))):
            return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error='POSITION_PNL_UNAVAILABLE')
        if matched and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT'):
            position_qty = float(matched[0]['contracts'])
        # 2. 4-rule Risk Guard validation
        allowed, reason = self.risk_guard.validate(
            decision=decision,
            open_positions_count=open_positions_count,
            current_price=current_price,
            **({'allow_hedge': self.allow_hedge,
                'no_llm_loss_close': self.no_llm_loss_close and not protective_close,
                'open_position_unrealized_pnl_vst': float(pnl) if pnl is not None else None,
                'same_side_position_exists': duplicate}
               if self.allow_hedge or self.no_llm_loss_close else {}),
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
                    ttl_sec=self.limit_order_ttl_sec, allow_hedge=True)
            except Exception as exc:
                self.ledger.update_status(coid, status='REJECTED', error=str(exc))
                return OrderResult(client_order_id=coid, symbol=decision.symbol, action=decision.action, status='REJECTED', error=f'FSM_RESERVATION_FAILED: {exc}')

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
                )
            except Exception as exc:
                err_msg = f"ISOLATED_LEVERAGE_SETUP_FAILED: {exc}"
                self.ledger.update_status(coid, status="REJECTED", error=err_msg)
                if self.allow_hedge and self.order_fsm is not None:
                    self.order_fsm.transition(decision.symbol, OrderThesisState.FLAT, side=side, reason='SETUP_FAILED')
                return OrderResult(
                    client_order_id=coid,
                    symbol=decision.symbol,
                    action=decision.action,
                    status="REJECTED",
                    error=err_msg,
                )

        params: dict[str, Any] = {
            "positionSide": mapped["positionSide"],
            "reduceOnly": mapped["reduceOnly"],
            "hedged": mapped["hedged"],
            "clientOrderId": coid,
        }

        if decision.action in ("OPEN_LONG", "OPEN_SHORT") and not mapped["reduceOnly"]:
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

        if decision.qty is not None and decision.qty > 0:
            amount = float(decision.qty)
        elif position_qty is not None and position_qty > 0:
            amount = float(position_qty)
        elif decision.margin_vst > 0 and ref_price > 0:
            lev = decision.leverage if decision.leverage is not None else 1
            amount = round((decision.margin_vst * lev) / ref_price, 6)
        else:
            amount = 0.0
        if matched and decision.action in ('CLOSE_LONG', 'CLOSE_SHORT'):
            amount = min(amount, float(matched[0]['contracts']))

        ccxt_symbol = _to_ccxt_swap_symbol(decision.symbol)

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
            if self.allow_hedge and is_open and self.order_fsm is not None:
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

        self.ledger.update_status(
            coid,
            status=final_status,
            exchange_order_id=ex_id,
        )
        if self.order_fsm is not None:
            try:
                if decision.action in ("OPEN_LONG", "OPEN_SHORT"):
                    direction = "LONG" if decision.action == "OPEN_LONG" else "SHORT"
                    if order_type == "limit" and final_status != "FILLED":
                        init_st = OrderThesisState.PENDING_LIMIT
                    elif decision.sl_price is not None and decision.sl_price > 0:
                        init_st = OrderThesisState.OPEN_PROTECTED
                    else:
                        init_st = OrderThesisState.OPEN_UNPROTECTED
                    if self.allow_hedge:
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
                elif decision.action in ("CLOSE_LONG", "CLOSE_SHORT"):
                    cur_st = self.order_fsm.get_state(decision.symbol, side if self.allow_hedge else None)
                    if cur_st != OrderThesisState.FLAT:
                        target_st = (
                            OrderThesisState.FLAT
                            if final_status == "FILLED"
                            else OrderThesisState.CLOSING
                        )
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
