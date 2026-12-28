"""Autonomous 5-second deterministic PositionProtectionWatcher (zero LLM dependencies).

Enforces orphan protective-order cleanup in FLAT state and emergency position
exits on liquidation proximity or missing-SL + stale-feed strictly through the
single canonical HarnessBridge -> LeanExecutor -> OrderLedger pipeline.
"""

from __future__ import annotations

import asyncio
import traceback
import logging
import time
import uuid
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Mapping, Sequence

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.execution.bingx_vst_adapter import (
    _exec_rest_call, normalize_vst_trade_fill, fetch_vst_trade_fills, fetch_vst_income_history,
    cancel_vst_open_orders,
    cancel_vst_order_by_id,
    fetch_vst_positions_and_orders,
    fetch_vst_status,
    get_symbol_tick_size,
    invalidate_vst_status_cache,
    is_vst_sandbox_client,
    move_vst_stop_loss,
    quantize_price_for_symbol,
    to_ccxt_swap_symbol,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge
from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController, LockOrderPlanV4
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderThesisFSMStore, OrderThesisState
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile
from quantum_edge_core.orchestrator.trade_management import (
    compute_adaptive_limit_ttl_minutes,
    evaluate_limit_order_lifecycle,
    evaluate_stepped_profit_protection,
)

_ORIG_FETCH_VST_STATUS = fetch_vst_status

logger = logging.getLogger("quantum_edge_core.execution.position_protection")

DEFAULT_ALLOWED_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


@dataclass(frozen=True, slots=True)
class PlannedLadderProtection:
    """Pre-fill SL/TP & ladder metadata registered BEFORE submitting entry orders."""

    ladder_id: str
    symbol: str
    side: str
    sl_price: float
    tp_price: float | None = None
    expected_total_qty: float = 0.0
    entry_ref_price: float = 0.0
    created_ts_ms: int = 0
    ttl_ladder_min: float = 60.0
    step_order_ids: tuple[str, ...] = ()


def evaluate_vst_aware_partial_tp_and_be(
    *,
    side: str,
    entry_price: float,
    initial_sl_price: float | None,
    bid_price: float | None,
    ask_price: float | None,
    mark_price: float,
    qty: float,
    qty_step: float = 0.001,
    min_qty: float = 0.001,
    partial_tp_done: bool = False,
    be_moved: bool = False,
    rt_fee_bps: float = 7.0,
) -> dict[str, Any]:
    """VST-aware 40% Partial TP at +0.85R & True Net-Positive BE+ with BBO breathing room.

    Prevents premature +0.5R/+0.6R tight pseudo-BE moves under wide BingX VST spreads.
    """
    side_u = str(side or "").strip().upper()
    is_long = side_u == "LONG"
    if side_u not in ("LONG", "SHORT") or entry_price <= 0 or mark_price <= 0 or qty <= 0:
        return {"action": "NONE"}

    has_bbo = (
        isinstance(bid_price, (int, float))
        and isinstance(ask_price, (int, float))
        and float(bid_price) > 0
        and float(ask_price) >= float(bid_price)
    )
    mid = 0.5 * (float(bid_price) + float(ask_price)) if has_bbo else float(mark_price)
    live_spread_bps = max(0.0, (float(ask_price) - float(bid_price)) / max(mid, 1e-12) * 1e4) if has_bbo else 0.0
    exec_exit_px = (float(bid_price) if is_long else float(ask_price)) if has_bbo else float(mark_price)

    if initial_sl_price is not None and initial_sl_price > 0 and abs(entry_price - initial_sl_price) > 1e-9:
        init_sl_dist_bps = abs(entry_price - float(initial_sl_price)) / entry_price * 1e4
    else:
        init_sl_dist_bps = 60.0
    r_dist = entry_price * (init_sl_dist_bps / 1e4)
    exec_profit_bps = ((exec_exit_px - entry_price) if is_long else (entry_price - exec_exit_px)) / entry_price * 1e4
    mfe_r = ((exec_exit_px - entry_price) if is_long else (entry_price - exec_exit_px)) / max(r_dist, 1e-12)

    raw_be_offset_bps = max(12.0, 1.0 * live_spread_bps + float(rt_fee_bps) + 3.0)
    cap_bps = 0.45 * init_sl_dist_bps
    true_be_offset_bps = min(raw_be_offset_bps, cap_bps) if cap_bps >= 12.0 else raw_be_offset_bps
    be_plus_price = (
        entry_price * (1.0 + true_be_offset_bps / 1e4)
        if is_long
        else entry_price * (1.0 - true_be_offset_bps / 1e4)
    )
    breathing_bps = max(12.0, 0.75 * live_spread_bps + 8.0)

    do_partial = False
    close_qty = 0.0
    if not partial_tp_done and mfe_r >= 0.85 and exec_profit_bps > true_be_offset_bps:
        step = max(float(qty_step or 0.001), 1e-9)
        raw_close = math.floor((0.40 * float(qty)) / step) * step
        rem_qty = float(qty) - raw_close
        if raw_close >= float(min_qty) and rem_qty >= float(min_qty):
            do_partial = True
            close_qty = round(raw_close, 8)

    clearance_bps = ((exec_exit_px - be_plus_price) if is_long else (be_plus_price - exec_exit_px)) / entry_price * 1e4
    do_be = (
        not be_moved
        and (partial_tp_done or do_partial or mfe_r >= 1.00)
        and clearance_bps >= breathing_bps
        and ((is_long and be_plus_price > entry_price) or (not is_long and be_plus_price < entry_price))
    )

    return {
        "action": "PARTIAL_AND_BE" if (do_partial and do_be) else ("PARTIAL_TP_40PCT" if do_partial else ("BE_PLUS_MOVED" if do_be else "NONE")),
        "do_partial_tp": do_partial,
        "close_qty": close_qty,
        "do_be_plus": do_be,
        "be_plus_price": be_plus_price if do_be else None,
        "mfe_r": round(mfe_r, 3),
        "live_spread_bps": round(live_spread_bps, 2),
        "true_be_offset_bps": round(true_be_offset_bps, 2),
        "breathing_bps": round(breathing_bps, 2),
        "clearance_bps": round(clearance_bps, 2),
    }


class PositionProtectionWatcher:
    """Always-on 5-second deterministic position safety loop (0 LLM tokens, single writer)."""

    def __init__(
        self,
        exchange_client: Any,
        bridge: HarnessBridge,
        *,
        allowed_symbols: Sequence[str] = DEFAULT_ALLOWED_SYMBOLS,
        order_id_prefix: str | None = "qe-",
        strict_prefix: bool = False,
        interval_sec: float = 5.0,
        idle_interval_sec: float = 25.0,
        status_cache_ttl_sec: float | None = None,
        max_liq_distance_pct: float = 2.0,
        stale_feed_limit_sec: float = 30.0,
        new_position_sl_grace_sec: float = 20.0,
        limit_order_ttl_sec: float = 1200.0,
        enable_breakeven_sl: bool = True,
        breakeven_trigger_pct: float = 0.50,
        breakeven_offset_pct: float = 0.20,
        breakeven_trigger_r: float = 0.60,
        breakeven_cost_buffer_bps: float = 12.0,
        venue_profile: VenueProfile | None = None,
        order_fsm: OrderThesisFSMStore | None = None,
        thesis_store: Any | None = None,
        dry_run: bool = False,
        allow_hedge: bool = False,
        scalp_take_profit_vst: float | None = None,
        margin_mode: Literal["ISOLATED", "CROSS"] = "ISOLATED",
        trading_style: str = "standard",
        auto_hedge_loss_vst: float = 45.0,
        order_ledger=None,
        usage_ledger=None,
        lock_ledger: LockLedgerV1 | None = None,
        reconciliation_since_ms: int | None = None,
        lock_ddn_controller: LockDDNController | None = None,
        lock_ddn_config: LockDDNConfig | None = None,
        market_data_provider: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None,
        max_market_lag_ms: int = 5000,
        lock_reject_cooldown_sec: float = 60.0,
        stale_limit_hard_ttl_sec: float | None = None,
        limit_runaway_bps: float = 45.0,
        enable_stepped_profit_protection: bool = False,
        partial_tp_trigger_r: float = 0.70,
        partial_tp_fraction: float = 0.50,
        partial_tp_lock_sl_r: float = 0.30,
        flat_time_stop_min: float = 180.0,
        flat_time_stop_max_abs_r: float = 0.25,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        on_exchange_close: Callable[..., None] | None = None,
        enable_missing_sl_repair: bool = True,
        limit_review_cooldown_sec: float = 300.0,
        adverse_review_r_threshold: float = -0.65,
        adverse_review_cooldown_sec: float = 300.0,
        min_live_notional_dust_vst: float = 25.0,
        exit_caution_min_r: float = 0.50,
        exit_caution_cooldown_sec: float = 300.0,
        limit_auto_cancel_runaway_bps: float = 65.0,
        limit_auto_cancel_age_min: float = 20.0,
    ) -> None:
        self.event_sink = event_sink
        self.on_exchange_close = on_exchange_close
        self._last_seen_open_positions: dict[tuple[str, str], dict[str, Any]] = {}
        self._fill_closed_keys_recent: dict[tuple[str, str], float] = {}
        self.market_data_provider = market_data_provider
        self.active_market_symbols: tuple[str, ...] = ()
        self.latest_vst_status: tuple[int, Mapping[str, Any]] | None = None
        self.max_market_lag_ms = max_market_lag_ms
        self._market_data_cache = {}
        self.ticks_attempted = self.ticks_completed = self.ticks_failed = 0
        self.reconcile_errors = self.quarantined_fills_total = self.last_tick_ts_ms = 0
        self._income_requires_row_validation: set[str] = set()
        self.last_error: str | None = None
        self.last_error_frames: list[str] = []
        self.lock_ledger = lock_ledger
        self.reconciliation_since_ms = reconciliation_since_ms
        self._entry_by_symbol = {}
        self.order_ledger = order_ledger
        self.usage_ledger = usage_ledger
        self._tracked_legs = {}
        self._pending_closed = {}
        if order_ledger is not None:
            with order_ledger._lock:
                conn = order_ledger._connect()
                try:
                    conn.execute("CREATE TABLE IF NOT EXISTS watcher_reconciliation (decision_id TEXT NOT NULL, side TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(decision_id, side))")
                    for row in conn.execute("SELECT payload FROM watcher_reconciliation"):
                        tracked = json.loads(row[0])
                        pos = tracked["position"]
                        if pos["symbol"] not in allowed_symbols:
                            continue
                        key = (pos["symbol"], str(pos.get("positionSide") or pos.get("side")).upper())
                        self._tracked_legs[key] = tracked
                    conn.commit()
                finally:
                    if order_ledger._memory_conn is None:
                        conn.close()
        self.client = exchange_client
        self.bridge = bridge
        self.allowed_symbols: frozenset[str] = frozenset(
            str(s).strip().upper() for s in allowed_symbols if str(s).strip()
        )
        self.order_id_prefix = order_id_prefix.strip() if order_id_prefix else None
        self.strict_prefix = bool(strict_prefix)
        self.interval_sec = max(interval_sec, 1.0)
        self.idle_interval_sec = max(float(idle_interval_sec), self.interval_sec)
        self.status_cache_ttl_sec = status_cache_ttl_sec
        self.max_liq_distance_pct = max_liq_distance_pct
        self.stale_feed_limit_sec = stale_feed_limit_sec
        self.new_position_sl_grace_sec = max(0.0, float(new_position_sl_grace_sec))
        self.limit_order_ttl_sec = max(0.0, float(limit_order_ttl_sec))
        self.stale_limit_hard_ttl_sec = (
            max(0.0, float(stale_limit_hard_ttl_sec))
            if stale_limit_hard_ttl_sec is not None
            else None
        )
        self.limit_runaway_bps = max(0.0, float(limit_runaway_bps))
        self.enable_stepped_profit_protection = bool(enable_stepped_profit_protection)
        self.partial_tp_trigger_r = float(partial_tp_trigger_r)
        self.partial_tp_fraction = float(partial_tp_fraction)
        self.partial_tp_lock_sl_r = float(partial_tp_lock_sl_r)
        self.flat_time_stop_min = max(0.0, float(flat_time_stop_min))
        self.flat_time_stop_max_abs_r = max(0.0, float(flat_time_stop_max_abs_r))
        self._pos_first_seen_ts: dict[tuple[str, str], float] = {}
        self._pos_age_meta: dict[tuple[str, str], dict[str, Any]] = {}
        self.limit_auto_cancel_runaway_bps: float = max(0.0, float(limit_auto_cancel_runaway_bps))
        self.limit_auto_cancel_age_min: float = max(0.0, float(limit_auto_cancel_age_min))
        self._partial_tp_done: dict[tuple[str, str], float] = {}
        self._planned_sl_by_pos: dict[tuple[str, str], float] = {}
        self._planned_ladders: dict[tuple[str, str], PlannedLadderProtection] = {}
        self._limit_runaway_last_emitted: dict[str, tuple[float, float]] = {}
        self.limit_runaway_cooldown_sec: float = 90.0
        self.limit_runaway_min_growth_bps: float = 10.0
        self._last_limit_review_ts: dict[str, float] = {}
        self.limit_review_cooldown_sec: float = max(0.0, float(limit_review_cooldown_sec))
        self._last_adverse_review_ts: dict[str, float] = {}
        self.adverse_review_r_threshold: float = float(adverse_review_r_threshold)
        self.adverse_review_cooldown_sec: float = max(0.0, float(adverse_review_cooldown_sec))
        self.min_live_notional_dust_vst: float = max(0.0, float(min_live_notional_dust_vst))
        self.exit_caution_min_r: float = float(exit_caution_min_r)
        self.exit_caution_cooldown_sec: float = max(0.0, float(exit_caution_cooldown_sec))
        self._last_exit_caution_ts: dict[str, float] = {}
        self._peak_qty_by_pos: dict[tuple[str, str], float] = {}
        self._active_alarm_latch: dict[str, tuple[float, str]] = {}
        self.active_watcher_alarms: list[str] = []
        self._open_orders_cache: tuple[float, list[dict[str, Any]]] | None = None
        self.open_orders_cache_ttl_sec: float = 3.0
        self._last_director_activity_ts = time.time()
        self.pending_limit_escalations: dict[str, dict[str, Any]] = {}
        self.enable_breakeven_sl = bool(enable_breakeven_sl)
        allow_dca_exec = bool(getattr(getattr(bridge, "executor", None), "allow_same_side_dca", False))
        self.enable_missing_sl_repair = bool(enable_missing_sl_repair) and not allow_dca_exec
        self._sl_repair_attempts: dict[tuple[str, str], dict[str, Any]] = {}
        self.sl_repair_cooldown_sec: float = 120.0
        self.sl_repair_max_attempts: int = 2
        self.breakeven_trigger_pct = float(breakeven_trigger_pct)
        self.breakeven_offset_pct = float(breakeven_offset_pct)
        self.breakeven_trigger_r = max(0.10, float(breakeven_trigger_r))
        self.breakeven_cost_buffer_bps = max(5.0, float(breakeven_cost_buffer_bps))
        self.venue_profile = venue_profile or build_venue_profile("BINGX_VST")
        self.order_fsm = order_fsm
        self.thesis_store = thesis_store
        self.dry_run = dry_run
        self.allow_hedge = allow_hedge
        self.margin_mode = margin_mode
        self.trading_journal: Any = None
        self.active_decay_alarms: list[str] = []
        self.shark = trading_style == "shark-cross-hedge"
        if self.shark and (margin_mode != "CROSS" or not allow_hedge or not self.venue_profile.is_sandbox):
            raise ValueError("Shark watcher requires VST CROSS hedge mode")
        self.auto_hedge_loss_vst = auto_hedge_loss_vst
        self.peak_equity = 0.0
        self.scalp_take_profit_vst = 30 if self.shark and scalp_take_profit_vst is None else scalp_take_profit_vst
        self.lock_ddn_controller = lock_ddn_controller
        if trading_style == "shark-lock-ddn" and self.lock_ddn_controller is None:
            self.lock_ddn_controller = LockDDNController(lock_ddn_config or LockDDNConfig(), self.venue_profile)
        if self.lock_ddn_controller is not None:
            if self.margin_mode != "CROSS" or not self.allow_hedge or not self.venue_profile.is_sandbox:
                raise ValueError("Lock DDN requires VST CROSS hedge mode")
            if self.lock_ledger is None:
                ledger = order_ledger or getattr(getattr(bridge,"executor",None),"ledger",None)
                if ledger is None:
                    raise ValueError("Lock DDN requires a canonical OrderLedger")
                self.lock_ledger = LockLedgerV1(ledger)
                self.order_ledger = ledger
            with self.lock_ledger.transaction() as conn:
                conn.execute("""CREATE TABLE IF NOT EXISTS lock_working_orders (
                    decision_id TEXT PRIMARY KEY, symbol TEXT, order_id TEXT, plan_json TEXT,
                    created_ms INTEGER, last_reprice_ms INTEGER, reprice_count INTEGER DEFAULT 0,
                    status TEXT, filled_qty REAL DEFAULT 0)""")
                conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS lock_working_leg
                    ON lock_working_orders(symbol,json_extract(plan_json,'$.action'))
                    WHERE status IN ('PENDING','SUBMITTED','UNKNOWN')""")
            self.scalp_take_profit_vst = None
        self._harvest_pending: set[tuple[str, str]] = set()
        self._last_feed_ts = time.time()
        self._be_moved_positions: dict[tuple[str, str], float] = {}
        self._trailing_tier_by_pos: dict[tuple[str, str], tuple[float, int]] = {}
        self._position_first_seen_ts: dict[tuple[str, str], float] = {}
        self.last_mode: Literal["ACTIVE", "IDLE"] = "IDLE"
        self.next_sleep_sec: float = self.interval_sec
        self._stop = asyncio.Event()
        self._last_periodic_reconcile = -float("inf")
        self._last_reconcile_exposure = None
        self.lock_reject_cooldown_ms = int(max(0.0, float(lock_reject_cooldown_sec)) * 1000)
        self._lock_reject_cooldown_until_ms: dict[tuple[str, str], int] = {}
        self._prev_dual_leg_symbols: set[str] = set()

    def _ddn_working(self, symbol):
        with self.lock_ledger.transaction() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM lock_working_orders WHERE symbol=? AND status IN ('PENDING','SUBMITTED','UNKNOWN')",
                (symbol,))]

    async def _submit_lock_plan(self, plan, *, mark, positions, orders, now_ms, created_ms=None, reprice_count=0, kill_reason: str = ""):
        if self.dry_run:
            return f"DRY_{plan.reason}:{plan.symbol}:{plan.action}"
        if plan.reason not in ("PANIC_LOCK", "FORCE_EXIT"):
            cd_until = self._lock_reject_cooldown_until_ms.get((plan.symbol, plan.action), 0)
            if now_ms < cd_until:
                return f"LOCK_REJECT_COOLDOWN:{plan.symbol}:{plan.action}"
        ledger = self.lock_ledger
        with ledger.transaction() as conn:
            if conn.execute("""SELECT 1 FROM lock_working_orders WHERE symbol=? AND status IN
                ('PENDING','SUBMITTED','UNKNOWN') AND json_extract(plan_json,'$.action')=?""",
                (plan.symbol,plan.action)).fetchone():
                return f"LOCK_WORKING_RESERVED:{plan.symbol}:{plan.action}"
        if plan.bank_reserve_vst and not ledger.reserve_bank(plan.symbol,plan.bank_reserve_vst):
            return f"LOCK_BANK_RESERVATION_REJECTED:{plan.symbol}"
        decision_id = "lock-" + uuid.uuid4().hex[:24]
        try:
            with ledger.transaction() as conn:
                conn.execute("INSERT INTO lock_working_orders VALUES (?,?,?,?,?,?,?,? ,0)",
                    (decision_id,plan.symbol,None,json.dumps(asdict(plan)),created_ms if created_ms is not None else now_ms,
                     now_ms,reprice_count,"PENDING"))
        except Exception:
            if plan.bank_reserve_vst:
                ledger.release_bank(plan.symbol,plan.bank_reserve_vst)
            raise
        side = plan.action.split("_")[-1]
        qty_pos = next((float(p.get("contracts") or 0) for p in positions
                       if p.get("symbol")==plan.symbol and (p.get("positionSide") or p.get("side"))==side),None)
        leverage = min(50, next((int(float(p.get("leverage") or 1)) for p in positions
                                if p.get("symbol")==plan.symbol),1))
        sign = 1 if side=="LONG" else -1
        ref = plan.limit_price or mark
        is_open_leg = plan.action in ("OPEN_LONG", "OPEN_SHORT")
        cat_sl = ref * (1 - sign * 0.12) if is_open_leg else None
        decision = TradeDecision(decision_id=decision_id,symbol=plan.symbol,action=plan.action,
            qty=plan.qty,order_type=plan.order_type,entry_price=plan.limit_price,leverage=leverage,
            margin_vst=plan.qty*ref/leverage,sl_price=cat_sl,
            tp_price=None,reason=plan.reason)
        executor = self.bridge.executor
        # Existing HarnessBridge lacks a post_only argument. Use its canonical executor and journal.
        try:
            result = await asyncio.to_thread(executor.execute,decision,current_price=mark,
                open_positions_count=len(positions),position_qty=qty_pos,open_positions=positions,
                open_orders=orders,post_only=plan.post_only,
                protective_close=plan.reason in ("FORCE_EXIT","CLEAN_PROFIT_EXIT","PROFIT_FUNDED_TRIM"))
        except Exception as exc:
            # Provider outcome may be unknown. Retain bank and leg reservation for reconciliation.
            with ledger.transaction() as conn:
                conn.execute("UPDATE lock_working_orders SET status='UNKNOWN' WHERE decision_id=?",(decision_id,))
            return f"LOCK_SUBMISSION_UNKNOWN:{plan.symbol}:{type(exc).__name__}"
        with ledger.transaction() as conn:
            state = "REJECTED" if result.status in ("REJECTED","SKIPPED_HOLD") else "SUBMITTED" if result.status=="FILLED" else result.status
            conn.execute("UPDATE lock_working_orders SET status=?,order_id=? WHERE decision_id=?",
                         (state,result.exchange_order_id,decision_id))
        if state=="REJECTED":
            if plan.bank_reserve_vst:
                ledger.release_bank(plan.symbol,plan.bank_reserve_vst)
            if self.lock_reject_cooldown_ms > 0:
                self._lock_reject_cooldown_until_ms[(plan.symbol, plan.action)] = int(now_ms) + self.lock_reject_cooldown_ms
        self.bridge._append_journal(decision,result)
        if state=="REJECTED":
            return f"LOCK_ORDER_REJECTED:{plan.symbol}:{result.error}"
        current_group = ledger.get_lock_group(plan.symbol)
        next_state = ("PANIC_LOCK" if plan.reason=="PANIC_LOCK" else
                      "LOCK_RANGE_SCALP" if plan.reason=="ADAPTIVE_HEDGE_STEP1" else current_group["state"])
        ledger.set_lock_state(plan.symbol,next_state,last_step_ts_ms=now_ms)
        invalidate_vst_status_cache(self.client)
        tag = {"ALLOW_STEP":"LOCK_DDN_STEP","PROFIT_FUNDED_TRIM":"LOCK_PROFIT_TRIM",
               "PANIC_LOCK":"LOCK_PANIC_LOCK","CLEAN_PROFIT_EXIT":"LOCK_CLEAN_EXIT",
               "FORCE_EXIT":"LOCK_FORCE_EXIT"}.get(plan.reason,plan.reason)
        if result.status == "FILLED" and plan.action in ("CLOSE_LONG", "CLOSE_SHORT") and self.on_exchange_close is not None:
            est_pnl = next(
                (
                    float(p.get("unrealized_pnl") or 0.0)
                    for p in positions
                    if str(p.get("symbol") or "").upper() == str(plan.symbol).upper()
                    and str(p.get("positionSide") or p.get("side") or "").upper() == side
                ),
                0.0,
            )
            try:
                self.on_exchange_close(
                    str(plan.symbol).upper(),
                    side,
                    est_pnl,
                    tag,
                    now_ms / 1000.0,
                    close_id=str(result.exchange_order_id or decision_id),
                )
            except Exception:
                pass
        if tag == "LOCK_FORCE_EXIT" and kill_reason:
            return f"{tag}:{plan.symbol}:{side}:{result.status}:reason={kill_reason}"
        return f"{tag}:{plan.symbol}:{side}:{result.status}"

    async def _check_lock_ddn(self,status,positions,orders):
        now_ms=int(time.time()*1000)
        controller=self.lock_ddn_controller
        ledger=self.lock_ledger
        actions=[]
        equity=(status.get("balance_vst") or {}).get("equity",(status.get("balance_vst") or {}).get("total"))
        if equity is None or not math.isfinite(float(equity)) or float(equity)<=0:
            return {"actions":["LOCK_ACCOUNT_DATA_UNAVAILABLE"],"watcher_mode":"ACTIVE","open_positions":len(positions)}
        exposure={}
        for pos in status.get("open_positions") or []:
            sym=pos["symbol"]
            side=str(pos.get("positionSide") or pos.get("side") or "").upper()
            mark=float(pos.get("mark_price") or pos.get("markPrice") or 0)
            if side not in ("LONG","SHORT") or mark<=0:
                continue
            record=exposure.setdefault(sym,dict(long_qty=0.,short_qty=0.,mark_price=mark))
            record[side.lower()+"_qty"]+=float(pos.get("contracts") or 0)
        with ledger.transaction() as conn:
            funding_paid = conn.execute("""SELECT COALESCE(SUM(-MIN(0,funding_signed_vst)),0)
                FROM lock_cashflow_events WHERE event_kind='FUNDING_FEE' AND ts_ms>=?""",(now_ms-86400000,)).fetchone()[0]
        funding_burn=max(float(status.get("funding_burn_24h_pct_eq") or 0),funding_paid/float(equity)*100)
        cross_risk=ledger.compute_cross_risk_pct(exposure,float(equity),
                         {sym:self.venue_profile.get_spec(sym).tier1_mmr for sym in exposure})
        market_lags = {}
        for symbol in sorted({p["symbol"] for p in positions}):
            legs=[p for p in positions if p["symbol"]==symbol and float(p.get("contracts") or 0)>0]
            if not legs:
                continue
            market=(status.get("market_data") or {}).get(symbol) or {}
            bid=float(market.get("best_bid") or 0)
            ask=float(market.get("best_ask") or 0)
            atr=market.get("atr_15m_bps")
            # Kill switches remain available on a missing book. Normal steps require actual BBO and ATR.
            timestamp = int(market.get("timestamp_ms") or market.get("ts_ms") or 0)
            lag = now_ms - timestamp
            market_lags[symbol] = lag if timestamp else None
            lag_limit = 15_000 if market.get("source") == "vst_rest" else self.max_market_lag_ms
            book_ok = (0 < bid < ask and 0 <= lag <= lag_limit
                       and atr is not None and math.isfinite(float(atr)) and float(atr) >= 0
                       and 0 <= now_ms - int(market.get("atr_observed_at_ms", now_ms)) <= 1_200_000)
            if not book_ok:
                actions.append(f"STALE_OR_MISSING_BBO:{symbol}")
            position_mark = float(legs[0].get("mark_price") or legs[0].get("markPrice") or 0)
            mark = float(market.get("mark_price") or position_mark) if book_ok else position_mark
            if mark<=0:
                actions.append(f"LOCK_MARK_UNAVAILABLE:{symbol}")
                continue
            quantities={side:sum(float(p["contracts"]) for p in legs if (p.get("positionSide") or p.get("side"))==side)
                        for side in ("LONG","SHORT")}
            def avg(side):
                qty=quantities[side]
                return sum(float(p.get("entry_price") or p.get("entryPrice") or 0)*float(p["contracts"])
                           for p in legs if (p.get("positionSide") or p.get("side"))==side)/qty if qty else 0.
            group=ledger.get_lock_group(symbol) or ledger.ensure_lock_group(symbol,
                "LONG" if quantities["LONG"] else "SHORT",sum(quantities.values())*mark,now_ms)
            if group["initial_primary_notional_vst"]<=0:
                primary="LONG" if quantities["LONG"]>=quantities["SHORT"] else "SHORT"
                with ledger.transaction() as conn:
                    conn.execute("""UPDATE lock_groups SET initial_primary_notional_vst=?,primary_side=?
                                    WHERE symbol=? AND initial_primary_notional_vst<=0""",
                                 (quantities[primary]*avg(primary),primary,symbol))
                group=ledger.get_lock_group(symbol)
            spread=float(market.get("spread_bps") or self.venue_profile.get_spec(symbol).typical_spread_bps)
            snap=ledger.compute_snapshot(symbol,mark,quantities["LONG"],avg("LONG"),quantities["SHORT"],avg("SHORT"),spread)
            working=self._ddn_working(symbol)
            pending=0.
            for row in working:
                plan=LockOrderPlanV4(**json.loads(row["plan_json"]))
                with ledger.transaction() as conn:
                    filled=conn.execute("SELECT COALESCE(SUM(qty),0) FROM lock_cashflow_events WHERE symbol=? AND order_id=? AND event_kind IN ('FILL_OPEN','FILL_CLOSE')",
                                        (symbol,row["order_id"])).fetchone()[0] if row["order_id"] else 0.
                if filled>=plan.qty:
                    with ledger.transaction() as conn:
                        conn.execute("UPDATE lock_working_orders SET status='FILLED' WHERE decision_id=?",(row["decision_id"],))
                    if plan.bank_reserve_vst:
                        ledger.release_bank(symbol,plan.bank_reserve_vst)
                    continue
                remaining=max(0.,plan.qty-filled)
                if plan.order_type == "LIMIT" and row["order_id"]:
                    if not book_ok:
                        ttl = controller.config.working_limit_ttl_ms
                        verdict, price = ("CANCEL_EXPIRED", None) if now_ms - row["created_ms"] >= ttl else ("KEEP", None)
                    else:
                        verdict,price=controller.evaluate_working_order_reprice(symbol=symbol,action=plan.action,
                            current_limit_px=plan.limit_price,best_bid=bid,best_ask=ask,atr_15m_bps=float(atr),
                            created_ts_ms=row["created_ms"],last_reprice_ts_ms=row["last_reprice_ms"],
                            reprice_count=row["reprice_count"],now_ms=now_ms)
                    if verdict!="KEEP" and not self.dry_run:
                        cancelled=await asyncio.to_thread(cancel_vst_order_by_id,self.client,symbol,row["order_id"])
                        if cancelled.get("cancelled"):
                            terminal = None
                            if callable(getattr(self.client,"fetch_order",None)):
                                terminal = await asyncio.to_thread(self.client.fetch_order,row["order_id"],to_ccxt_swap_symbol(symbol))
                            if (not terminal or terminal.get("status") not in ("canceled","cancelled","closed")
                                    or terminal.get("filled") is None or float(terminal["filled"])>filled):
                                actions.append(f"LOCK_CANCEL_AWAITING_RECONCILIATION:{symbol}:{row['order_id']}")
                            else:
                                with ledger.transaction() as conn:
                                    conn.execute("UPDATE lock_working_orders SET status='CANCELLED' WHERE decision_id=?",(row["decision_id"],))
                                if plan.bank_reserve_vst:
                                    ledger.release_bank(symbol,plan.bank_reserve_vst)
                                actions.append(f"LOCK_{verdict}:{symbol}:{row['order_id']}")
                                if verdict=="REPRICE":
                                    replacement=replace(plan,qty=remaining,limit_price=price,
                                        bank_reserve_vst=plan.bank_reserve_vst*remaining/plan.qty)
                                    actions.append(await self._submit_lock_plan(replacement,mark=mark,positions=positions,
                                        orders=orders,now_ms=now_ms,created_ms=row["created_ms"],
                                        reprice_count=row["reprice_count"]+1))
                                continue
                sign=1 if plan.action in ("OPEN_LONG","CLOSE_SHORT") else -1
                pending+=sign*remaining*mark/max(snap.initial_primary_notional_vst,1e-9)
            working=self._ddn_working(symbol)
            if group.get("last_step_ts_ms") is not None:
                controller.last_step[symbol]=max(controller.last_step.get(symbol,0),group["last_step_ts_ms"])
            if group.get("last_trim_ts_ms") is not None:
                controller.last_trim[symbol]=max(controller.last_trim.get(symbol,0),group["last_trim_ts_ms"])
            if group["state"]=="PANIC_LOCK":
                controller.last_panic[symbol]=group.get("last_step_ts_ms") or now_ms
            liq_distances=[abs(mark-float(p.get("liquidation_price") or p.get("liquidationPrice")))/mark*100
                           for p in legs if p.get("liquidation_price") or p.get("liquidationPrice")]
            try:
                policy=json.loads(group["policy_json"]) if group.get("policy_json") else None
            except (ValueError,TypeError):
                policy={"mode":"INVALID"}
            dual = snap.long_qty > 0 and snap.short_qty > 0
            opened = group.get("lock_opened_ts_ms") or 0
            lock_age = max(0., (now_ms-opened)/3600000) if (dual and opened > 0) else 0.
            # Feed failure disables ordinary entries. Independent account switches still run.
            # The controller uses a 5s reference window. The watcher validates venue-specific
            # freshness first and preserves the measured age in its telemetry.
            controller_lag = min(lag, 5_000) if book_ok else 0
            plans=controller.evaluate_symbol_tick(snap,mark_price=mark,best_bid=bid,best_ask=ask,
                now_ms=now_ms,spread_bps=spread,pending_working_delta_0=pending,working_orders=len(working),
                group=group,policy=policy,cross_risk_pct=cross_risk,
                min_liq_distance_pct=min(liq_distances) if liq_distances else None,
                market_lag_ms=controller_lag,funding_burn_24h_pct_eq=funding_burn if dual else 0.0,
                lock_age_hours=lock_age,normal_enabled=book_ok)
            kill_detail = str(getattr(controller, "last_kill_detail", "") or "")
            seen = getattr(self, "_dual_lock_symbols", set())
            if dual:
                seen.add(symbol)
            elif symbol in seen:
                seen.discard(symbol)
                ledger = self.lock_ledger
                with ledger.transaction() as conn:
                    conn.execute("UPDATE lock_groups SET state='SINGLE_LEG' WHERE symbol=?", (symbol,))
                self._orphan_symbols = getattr(self, "_orphan_symbols", set()) | {symbol}
                actions.append(f"ORPHAN_HEDGE_DETECTED:{symbol}")
                plans = []
            self._dual_lock_symbols = seen
            if not dual:
                imminent_liq_single = bool(liq_distances and min(liq_distances) < 3.0)
                if not imminent_liq_single:
                    plans = [p for p in plans if p.reason != "FORCE_EXIT"]
            if book_ok and controller.last_reason=="SINGLE_LEG" and symbol not in getattr(self, "_orphan_symbols", set()):
                plans=controller.evaluate_single_leg_adaptive_hedge(snap,mark_price=mark,best_bid=bid,
                    best_ask=ask,atr_15m_bps=float(atr),spread_bps=spread,now_ms=now_ms,
                    working_orders=len(working),group=group)
            if not book_ok:
                imminent_liq = bool(liq_distances and min(liq_distances) < 3)
                plans = [plan for plan in plans if plan.reason == "FORCE_EXIT" or
                         (plan.reason == "PANIC_LOCK" and (cross_risk >= (45 if self.venue_profile.is_sandbox else 30) or imminent_liq))]
            for plan in plans:
                actions.append(await self._submit_lock_plan(plan,mark=mark,positions=positions,orders=orders,
                                                           now_ms=now_ms,kill_reason=kill_detail if plan.reason=="FORCE_EXIT" else ""))
        self.last_mode="ACTIVE" if positions or orders else "IDLE"
        self.next_sleep_sec=self.interval_sec if positions or orders else self.idle_interval_sec
        return {"actions":actions,"watcher_mode":self.last_mode,"open_positions":len(positions),
                "open_orders":len(orders),"cross_risk_pct":cross_risk,"market_lag_ms":market_lags}

    async def _read_reconciliation_income(self, symbol: str, since: int) -> list:
        if symbol not in self._income_requires_row_validation:
            try:
                return await asyncio.to_thread(fetch_vst_income_history, self.client, symbol, since_ms=since, limit=200)
            except ValueError as exc:
                if str(exc) not in ("Income history lacks transaction ID", "Unexpected income history format"):
                    raise
                self._income_requires_row_validation.add(symbol)

        # The shared adapter requires an ID before yielding any row. Recover the same
        # pages with the same client and REST wrapper so malformed rows can be quarantined.
        method = getattr(self.client, "swapV2PrivateGetUserIncome", None)
        if not is_vst_sandbox_client(self.client) or not callable(method):
            return []
        cursor, rows = since, []
        while True:
            response = await asyncio.to_thread(
                _exec_rest_call, self.client, method,
                {"symbol": symbol.replace("USDT", "-USDT"), "limit": 200, "startTime": cursor},
            )
            if isinstance(response, str):
                response = _coerce_mapping(response) or _coerce_row_list(response)
            page = response.get("data", []) if isinstance(response, Mapping) else response
            if isinstance(page, str):
                s_page = page.strip()
                if not s_page:
                    return rows
                try:
                    page = json.loads(s_page)
                except Exception:
                    return rows
            if page is None or page == {} or page == "":
                return rows
            if isinstance(page, Mapping):
                arrays = [page[key] for key in ("income", "incomes", "incomeList", "list", "rows")
                          if isinstance(page.get(key), list)]
                if len(arrays) == 1:
                    page = arrays[0]
            if not isinstance(page, list):
                page = _coerce_row_list(page)
            norm_page = [_coerce_mapping(row) for row in page]
            norm_page = [row for row in norm_page if row]
            rows.extend(norm_page)
            if len(page) < 200:
                return rows
            next_cursor = max((_event_timestamp(row.get("time") or row.get("timestamp"))
                               for row in norm_page), default=0)
            if next_cursor <= cursor:
                logger.debug("Income pagination reached fixed timestamp cursor=%s; returning %d rows", cursor, len(rows))
                return rows
            cursor = next_cursor

    async def reconcile_all_pending_fills(self, *, symbols=None, since_ms=None):
        if self.dry_run or self.lock_ledger is None:
            return {}
        results = {}
        for symbol in symbols or sorted(self.allowed_symbols):
            try:
                # Overlap the full session: delayed exchange events can precede the high-water timestamp.
                since = since_ms if since_ms is not None else self.reconciliation_since_ms
                if since is None:
                    group = self.lock_ledger.get_lock_group(symbol)
                    since = group["lock_opened_ts_ms"] if isinstance(group, Mapping) and group.get("lock_opened_ts_ms") else int(time.time() * 1000)
                raw_fills = await asyncio.to_thread(fetch_vst_trade_fills, self.client, symbol, since_ms=since, limit=200)
                fills = _coerce_row_list(raw_fills)
                if self.lock_ddn_controller is not None:
                    trim_ids: set[str] = set()
                    try:
                        with self.lock_ledger.transaction() as conn:
                            trim_ids = {
                                str(row["order_id"])
                                for row in conn.execute(
                                    "SELECT order_id FROM lock_working_orders WHERE json_extract(plan_json,'$.is_losing_leg_trim')=1"
                                )
                                if row["order_id"] is not None
                            }
                    except Exception:
                        trim_ids = set()
                    if trim_ids:
                        fills = [
                            dict(fill, is_losing_leg_trim=True)
                            if isinstance(fill, Mapping) and str(fill.get("order") or "") in trim_ids
                            else fill
                            for fill in fills
                        ]
                try:
                    income = await self._read_reconciliation_income(symbol, since)
                except Exception as inc_exc:
                    logger.debug("Income read skipped for %s: %s", symbol, inc_exc)
                    income = []

                def _on_fill_close(rec: dict[str, Any]) -> None:
                    sym_c = str(rec.get("symbol") or "").upper()
                    side_c = str(rec.get("side") or "").upper()
                    self._fill_closed_keys_recent[(sym_c, side_c)] = time.time()
                    if self.on_exchange_close is not None:
                        closed_ts: float | None = None
                        try:
                            if rec.get("closed_at_utc"):
                                closed_ts = datetime.fromisoformat(str(rec["closed_at_utc"]).replace("Z", "+00:00")).timestamp()
                        except Exception:
                            closed_ts = None
                        self.on_exchange_close(
                            sym_c,
                            side_c,
                            float(rec.get("realized_net_pnl_vst") or 0.0),
                            str(rec.get("exit_reason") or "RECONCILED_FLAT"),
                            closed_ts,
                            close_id=str(rec.get("trade_id") or ""),
                            order_id=str(rec.get("exit_order_id") or ""),
                            close_qty=float(rec.get("qty") or 0.0),
                        )

                results[symbol] = reconcile_fills_by_cursor(
                    self.lock_ledger,
                    self.order_ledger,
                    symbol,
                    fills,
                    income,
                    self._entry_by_symbol.get(symbol, {}),
                    order_fsm=self.order_fsm,
                    session_start_ms=self.reconciliation_since_ms or since or 0,
                    on_close_callback=_on_fill_close,
                )
                self.quarantined_fills_total += int(results[symbol].get("new_quarantined_fills_count") or 0)
            except Exception as sym_exc:
                logger.warning("Watcher fill reconciliation failed-soft for %s: %s", symbol, sym_exc)
                results[symbol] = {"fills_applied": 0, "new_quarantined_fills_count": 0, "error": str(sym_exc)}
        if self.usage_ledger is not None and self.order_ledger is not None and hasattr(self.order_ledger, "list_closed_trades"):
            totals: dict[str, float] = {}
            for record in self.order_ledger.list_closed_trades(symbols=list(symbols or self.allowed_symbols)):
                if not isinstance(record, Mapping):
                    continue
                decision_id = record.get("decision_id")
                if not decision_id:
                    continue
                totals[str(decision_id)] = totals.get(str(decision_id), 0.0) + float(record.get("realized_net_pnl_vst") or 0.0)
            for decision_id, pnl in totals.items():
                try:
                    self.usage_ledger.update_decision_outcome(
                        decision_id,
                        outcome_pnl_vst=pnl,
                        execution_extra={"cursor_reconciled": True},
                    )
                except Exception:
                    pass
        return results

    async def reconcile_closed_trade_pnl(self, position: Mapping[str, Any], *, decision_id: str, opened_at_utc: str, exit_reason: str = "EXCHANGE_CLOSE") -> dict[str, Any] | None:
        """Persist verified fills only; absent/incomplete fills remain pending for retry."""
        if self.order_ledger is None:
            return None
        if self.lock_ledger is not None:
            await self.reconcile_all_pending_fills(symbols=[str(position["symbol"])])
            return {"cursor_reconciled": True}
        symbol = str(position["symbol"])
        side = str(position.get("positionSide") or position.get("side")).upper()
        since = int(datetime.fromisoformat(opened_at_utc).timestamp() * 1000)
        fills = _coerce_row_list(await asyncio.to_thread(fetch_vst_trade_fills, self.client, symbol, since_ms=since))
        closing = []
        for fill in fills:
            info = _coerce_mapping(fill.get("info"))
            if str(info.get("positionSide") or fill.get("positionSide") or "").upper() != side:
                continue
            if str(fill.get("side") or "").lower() != ("sell" if side == "LONG" else "buy"):
                continue
            if fill.get("timestamp") is None or int(fill["timestamp"]) < since:
                continue
            closing.append(fill)
        qty = sum(float(f.get("amount") or 0) for f in closing)
        expected = float(position.get("contracts") or 0)
        if not closing or expected <= 0 or abs(qty - expected) > max(1e-8, expected * .001):
            return None
        income = _coerce_row_list(await asyncio.to_thread(fetch_vst_income_history, self.client, symbol, since_ms=since))
        entry = float(position.get("entry_price") or position.get("entryPrice") or 0)
        if entry <= 0:
            return None
        exit_price = sum(float(f["price"]) * float(f["amount"]) for f in closing) / qty
        gross = (exit_price - entry) * qty * (1 if side == "LONG" else -1)
        leg_fills = [f for f in fills if str(_coerce_mapping(f.get("info")).get("positionSide") or f.get("positionSide") or "").upper() == side
                     and f.get("timestamp") is not None and since <= int(f["timestamp"]) <= max(int(c["timestamp"]) for c in closing)]
        fees = sum(abs(float(_coerce_mapping(f.get("fee")).get("cost") or 0)) for f in leg_fills)
        funding = sum(float(r.get("income") or _coerce_mapping(r.get("info")).get("income") or 0) for r in income if (r.get("incomeType") or _coerce_mapping(r.get("info")).get("incomeType")) == "FUNDING_FEE" and str(r.get("positionSide") or _coerce_mapping(r.get("info")).get("positionSide") or "").upper() == side)
        rec = dict(trade_id=decision_id + ":" + side, decision_id=decision_id, symbol=symbol, side=side,
            entry_price=entry, exit_price=exit_price, qty=qty, notional_vst=entry*qty,
            gross_pnl_vst=gross, fees_vst=fees, funding_vst=funding, realized_net_pnl_vst=gross-fees+funding,
            exit_order_id=str(closing[-1].get("order") or ""), exit_reason=exit_reason,
            opened_at_utc=opened_at_utc, closed_at_utc=datetime.fromtimestamp(max(int(f["timestamp"]) for f in closing)/1000, timezone.utc).isoformat())
        rec["fees_complete"] = all((f.get("fee") or {}).get("cost") is not None for f in leg_fills)
        rec["funding_history_available"] = bool(income)
        self.order_ledger.record_closed_trade(rec)
        if self.usage_ledger is not None:
            self.usage_ledger.update_decision_outcome(decision_id, outcome_pnl_vst=rec["realized_net_pnl_vst"], execution_extra={"exit_reason": exit_reason, "fees_vst": fees, "fees_complete": rec["fees_complete"], "funding_history_available": rec["funding_history_available"]})
        with self.order_ledger._lock:
            conn = self.order_ledger._connect()
            try:
                conn.execute("DELETE FROM watcher_reconciliation WHERE decision_id=? AND side=?", (decision_id, side))
                conn.commit()
            finally:
                if self.order_ledger._memory_conn is None:
                    conn.close()
        return rec

    def _quantize_price(self, symbol: str, price: float, side: str) -> float:
        return quantize_price_for_symbol(
            symbol, price, client=self.client, position_side=side
        )

    def _is_managed_order(self, order: Mapping[str, Any]) -> bool:
        """Check whether an open order belongs to QuantumEdge via clientOrderId prefix."""
        if not self.order_id_prefix:
            return True
        info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
        coid = str(
            order.get("clientOrderId")
            or info.get("clientOrderId")
            or info.get("clientOrderID")
            or ""
        ).strip()
        if coid:
            return coid.startswith(self.order_id_prefix)
        return not self.strict_prefix

    @staticmethod
    def _extract_stop_trigger_price(order: Mapping[str, Any]) -> float | None:
        """Extract positive finite stop/trigger price from normalized or raw ccxt BingX order."""
        info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
        for cand in (
            order.get("stopPrice"),
            order.get("triggerPrice"),
            info.get("stopPrice"),
            info.get("triggerPrice"),
            info.get("workingPrice"),
        ):
            if cand is None or cand == "":
                continue
            try:
                val = float(cand)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val > 0.0:
                return val
        return None

    @staticmethod
    def _order_effective_type(order: Mapping[str, Any]) -> str:
        """Resolve effective uppercase order type across rawType, info.type, info.rawType, and type."""
        info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
        candidates = [
            str(v).strip().upper()
            for v in (
                order.get("rawType"),
                info.get("type"),
                info.get("rawType"),
                order.get("type"),
            )
            if v is not None and str(v).strip()
        ]
        for cand in candidates:
            if any(tok in cand for tok in ("STOP", "TRIGGER", "PROFIT")):
                return cand
        return candidates[0] if candidates else ""

    def _has_protective_sl(
        self,
        pos: Mapping[str, Any],
        sym_orders: Sequence[Mapping[str, Any]],
    ) -> bool:
        """Return True if any open order represents a valid protective stop-loss for `pos`."""
        pos_side_raw = str(pos.get("positionSide") or pos.get("side") or "").upper()
        pos_side = "LONG" if "LONG" in pos_side_raw else ("SHORT" if "SHORT" in pos_side_raw else "")
        try:
            entry_px = float(pos.get("entry_price") or pos.get("entryPrice") or 0.0)
        except (TypeError, ValueError):
            entry_px = 0.0
        for order in sym_orders:
            info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
            o_pos_side = str(order.get("positionSide") or info.get("positionSide") or "").upper()
            if o_pos_side in ("LONG", "SHORT") and pos_side in ("LONG", "SHORT") and o_pos_side != pos_side:
                continue
            o_side = str(order.get("side") or info.get("side") or "").strip().lower()
            if o_side in ("buy", "sell"):
                if pos_side == "LONG" and o_side != "sell":
                    continue
                if pos_side == "SHORT" and o_side != "buy":
                    continue
            eff_type = self._order_effective_type(order)
            if "PROFIT" in eff_type:
                continue
            if any(
                tok in eff_type
                for tok in ("STOP_MARKET", "STOP", "TRAILING_STOP_MARKET", "TRIGGER_MARKET", "TRIGGER")
            ):
                return True
            stop_px = self._extract_stop_trigger_price(order)
            if stop_px is not None:
                if entry_px > 0.0:
                    if pos_side == "LONG" and stop_px < entry_px:
                        return True
                    if pos_side == "SHORT" and stop_px > entry_px:
                        return True
                elif order.get("reduceOnly") is True or (pos_side and o_pos_side == pos_side):
                    return True
        return False

    def touch_feed_heartbeat(self, ts_sec: float | None = None) -> None:
        self._last_feed_ts = ts_sec if ts_sec is not None else time.time()

    def register_planned_sl(self, symbol: str, side: str, sl_price: float) -> None:
        """Register planned invalidation SL (`1R` distance) for stepped profit protection."""
        sym_u = str(symbol or "").strip().upper()
        side_u = "LONG" if "LONG" in str(side).upper() or str(side).upper() == "BUY" else "SHORT"
        if sym_u and float(sl_price) > 0.0:
            self._planned_sl_by_pos[(sym_u, side_u)] = float(sl_price)
            self._last_director_activity_ts = time.time()

    def register_planned_ladder(
        self,
        *,
        ladder_id: str,
        symbol: str,
        side: str,
        sl_price: float,
        tp_price: float | None = None,
        expected_total_qty: float = 0.0,
        entry_ref_price: float = 0.0,
        created_ts_ms: int | None = None,
        ttl_ladder_min: float = 60.0,
        step_order_ids: Sequence[str] = (),
    ) -> PlannedLadderProtection:
        """Register pre-fill SL/TP & ladder metadata BEFORE submitting entry orders."""
        sym_u = str(symbol or "").strip().upper()
        side_u = "LONG" if "LONG" in str(side).upper() or str(side).upper() == "BUY" else "SHORT"
        ts_ms = int(created_ts_ms if created_ts_ms is not None else time.time() * 1000)
        plan = PlannedLadderProtection(
            ladder_id=str(ladder_id),
            symbol=sym_u,
            side=side_u,
            sl_price=float(sl_price),
            tp_price=(float(tp_price) if tp_price is not None and float(tp_price) > 0 else None),
            expected_total_qty=max(0.0, float(expected_total_qty)),
            entry_ref_price=max(0.0, float(entry_ref_price)),
            created_ts_ms=ts_ms,
            ttl_ladder_min=max(1.0, float(ttl_ladder_min)),
            step_order_ids=tuple(str(x) for x in step_order_ids if str(x).strip()),
        )
        self._planned_ladders[(sym_u, side_u)] = plan
        if float(sl_price) > 0.0:
            self._planned_sl_by_pos[(sym_u, side_u)] = float(sl_price)
            self._last_director_activity_ts = time.time()
        return plan

    def _fetch_open_orders_cached(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Shared short-TTL open-orders cache (default 3.0s) to cut 6h REST polling."""
        now_m = time.monotonic()
        if self._open_orders_cache is not None and (now_m - self._open_orders_cache[0]) < self.open_orders_cache_ttl_sec:
            cached = self._open_orders_cache[1]
        else:
            if not hasattr(self.client, "fetch_open_orders"):
                return []
            raw = _exec_rest_call(self.client, self.client.fetch_open_orders)
            cached = [dict(o) for o in (raw or []) if isinstance(o, Mapping)]
            self._open_orders_cache = (now_m, cached)
        if symbol is None:
            return list(cached)
        sym_u = str(symbol).strip().upper()
        return [o for o in cached if str(o.get("symbol") or "").replace("/USDT:USDT", "USDT").replace("-", "").upper() == sym_u]

    def sync_ladder_sl_create_first_cancel_second(
        self,
        *,
        symbol: str,
        side: str,
        live_qty: float,
        mark_price: float,
        open_orders: Sequence[Mapping[str, Any]],
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Atomic create-first, cancel-second SL sizing for growing ladder fills + auto-cancel steps 2..3 at +0.60R / TTL.

        Zero naked window: places replacement STOP_MARKET (MARK_PRICE, positionSide, NO reduceOnly in Hedge Mode)
        covering full ``live_qty`` FIRST, and ONLY after confirmed ``new_order_id`` cancels stale SL orders.
        """
        sym_u = str(symbol).strip().upper()
        side_u = "LONG" if "LONG" in str(side).upper() else "SHORT"
        key = (sym_u, side_u)
        now_s = float(now_ts if now_ts is not None else time.time())
        plan = self._planned_ladders.get(key)
        sl_price = (plan.sl_price if plan is not None else self._planned_sl_by_pos.get(key))
        actions: list[str] = []
        cancelled_steps: list[str] = []
        sl_result: dict[str, Any] | None = None

        sym_orders = [o for o in open_orders if str(o.get("symbol") or "").upper() == sym_u]
        existing_sl_orders: list[Mapping[str, Any]] = []
        resting_entry_limits: list[Mapping[str, Any]] = []
        for o in sym_orders:
            raw_t = str(o.get("rawType") or o.get("type") or "").upper()
            ps = str(o.get("positionSide") or "").upper()
            if ps and ps != side_u:
                continue
            if "STOP" in raw_t and "TAKE" not in raw_t:
                existing_sl_orders.append(o)
            elif raw_t == "LIMIT" and not o.get("reduceOnly"):
                resting_entry_limits.append(o)

        # 1) Create-first, cancel-second SL sync when live_qty > 0 and SL missing or under-sized
        if float(live_qty) > 0.0 and sl_price is not None and float(sl_price) > 0.0:
            covered_qty = sum(float(o.get("amount") or o.get("contracts") or 0.0) for o in existing_sl_orders)
            stale_sl_ids = [str(o.get("id") or "").strip() for o in existing_sl_orders if str(o.get("id") or "").strip()]
            need_resize = (len(existing_sl_orders) != 1) or (abs(covered_qty - float(live_qty)) / max(float(live_qty), 1e-9) > 0.01)
            if need_resize:
                if not self.dry_run:
                    sl_result = move_vst_stop_loss(
                        self.client,
                        symbol=sym_u,
                        position_side=side_u,
                        contracts=float(live_qty),
                        new_stop_price=float(sl_price),
                        old_order_ids=stale_sl_ids,
                        decision_id=f"lad-{int(now_s)}",
                    )
                actions.append(
                    f"LADDER_SL_SYNCED:{sym_u}:{side_u}:qty={float(live_qty):.4f}:sl={float(sl_price)}:replaced={len(stale_sl_ids)}"
                )

        # 2) Auto-cancel remaining unfilled ladder steps 2..3 on >= +0.60R favorable move OR ttl_ladder_min expiry
        if plan is not None and resting_entry_limits:
            d_sign = 1.0 if side_u == "LONG" else -1.0
            sl_dist = abs(plan.entry_ref_price - plan.sl_price) if plan.entry_ref_price > 0 else 0.0
            fav_r = (
                d_sign * (float(mark_price) - plan.entry_ref_price) / sl_dist
                if (sl_dist > 1e-12 and float(mark_price) > 0 and plan.entry_ref_price > 0)
                else 0.0
            )
            age_min = max(0.0, (now_s * 1000.0 - float(plan.created_ts_ms)) / 60_000.0)
            cancel_reason: str | None = None
            if fav_r >= 0.60:
                cancel_reason = f"FAV_MOVE_{fav_r:.2f}R"
            elif age_min >= plan.ttl_ladder_min:
                cancel_reason = f"LADDER_TTL_{age_min:.1f}m"
            if cancel_reason is not None:
                for ro in resting_entry_limits:
                    oid = str(ro.get("id") or "").strip()
                    if not oid:
                        continue
                    if not self.dry_run:
                        cancel_vst_order_by_id(self.client, sym_u, oid)
                    cancelled_steps.append(oid)
                if cancelled_steps:
                    actions.append(f"LADDER_STEPS_CANCELLED:{sym_u}:{side_u}:{cancel_reason}:n={len(cancelled_steps)}")

        return {
            "symbol": sym_u,
            "side": side_u,
            "sl_result": sl_result,
            "cancelled_step_ids": cancelled_steps,
            "actions": actions,
        }

    def note_director_activity(self, ts_sec: float | None = None) -> None:
        self._last_director_activity_ts = time.time() if ts_sec is None else float(ts_sec)

    def _resolve_live_position_opened_ts(
        self,
        *,
        sym: str,
        pos_side: str,
        entry_price: float,
        now_ts: float,
    ) -> float:
        """Resolve true position open timestamp, resetting on new plan/side/>5bps entry change and preferring journal opened_utc."""
        pos_key = (sym, pos_side)
        plan_id = ""
        j_opened_ts: float | None = None
        if self.trading_journal is not None and hasattr(self.trading_journal, "list_active_entries"):
            try:
                for ent in self.trading_journal.list_active_entries():
                    if str(getattr(ent, "symbol", "") or "").upper() != sym:
                        continue
                    ent_side = str(getattr(ent, "side", "") or "").upper()
                    if ent_side and ent_side != pos_side:
                        continue
                    if str(getattr(ent, "status", "") or "").upper() not in ("ACTIVE", "PYRAMIDED"):
                        continue
                    plan_id = str(getattr(ent, "plan_id", "") or "")
                    raw_open = getattr(ent, "opened_utc", None)
                    if raw_open:
                        parsed_ts = datetime.fromisoformat(str(raw_open).replace("Z", "+00:00")).timestamp()
                        if math.isfinite(parsed_ts) and 0.0 < parsed_ts <= (now_ts + 60.0):
                            j_opened_ts = float(parsed_ts)
                    break
            except Exception:
                pass

        meta = self._pos_age_meta.get(pos_key)
        replaced = False
        if meta is None:
            replaced = True
        else:
            prev_entry = float(meta.get("entry_price") or 0.0)
            prev_plan = str(meta.get("plan_id") or "")
            if str(meta.get("side") or "") != pos_side:
                replaced = True
            elif plan_id and prev_plan and plan_id != prev_plan:
                replaced = True
            elif entry_price > 0.0 and prev_entry > 0.0 and (abs(entry_price - prev_entry) / prev_entry * 10_000.0) > 5.0:
                replaced = True

        if replaced:
            if meta is not None:
                # Position replaced between watcher ticks without an observed flat tick -> clear stale cooldowns
                colon_k = f"{sym}:{pos_side}"
                self._last_adverse_review_ts.pop(colon_k, None)
                self._last_exit_caution_ts.pop(colon_k, None)
                self._active_alarm_latch.pop(f"{colon_k}|ADV", None)
                self._active_alarm_latch.pop(f"{colon_k}|XC", None)
                self._position_first_seen_ts[pos_key] = now_ts
            opened_ts = j_opened_ts if (j_opened_ts is not None and j_opened_ts > 0.0) else (
                float(self._pos_first_seen_ts[pos_key]) if (meta is None and pos_key in self._pos_first_seen_ts) else now_ts
            )
        else:
            # Prefer active journal plan's opened_utc over any stale cached first_seen_ts
            if j_opened_ts is not None and j_opened_ts > 0.0:
                opened_ts = j_opened_ts
            else:
                opened_ts = float(self._pos_first_seen_ts.get(pos_key, meta.get("opened_ts", now_ts)))

        self._pos_first_seen_ts[pos_key] = opened_ts
        self._pos_age_meta[pos_key] = {
            "opened_ts": opened_ts,
            "entry_price": round(float(entry_price), 6),
            "plan_id": plan_id,
            "side": pos_side,
        }
        return opened_ts

    def _release_cancelled_limit_slot_and_journal(
        self,
        *,
        sym_o: str,
        oid: str,
        ord_obj: Mapping[str, Any],
        active_pos_keys: set[tuple[str, str]],
        active_pos_symbols: set[str],
        reason: str,
    ) -> None:
        """Mark PENDING_LIMIT journal entry CANCELLED and reset OrderThesisFSM / ThesisStore slot cleanly."""
        if self.trading_journal is not None and hasattr(self.trading_journal, "list_active_entries"):
            try:
                for ent in list(self.trading_journal.list_active_entries()):
                    if str(getattr(ent, "symbol", "") or "").upper() != sym_o:
                        continue
                    if str(getattr(ent, "status", "") or "").upper() != "PENDING_LIMIT":
                        continue
                    ent_oid = str(getattr(ent, "order_id", "") or "").strip()
                    if ent_oid and ent_oid != oid:
                        continue
                    self.trading_journal.update_entry(
                        ent.plan_id,
                        owner="system",
                        status="CANCELLED",
                        exit_cause=reason.split(":", 1)[0],
                        outcome_notes=reason,
                    )
            except Exception:
                pass
        order_side = str(ord_obj.get("positionSide") or "").upper()
        active_same_leg = (sym_o, order_side) in active_pos_keys if self.allow_hedge else (sym_o in active_pos_symbols)
        if self.order_fsm is not None and not active_same_leg and (not self.allow_hedge or order_side in ("LONG", "SHORT")):
            try:
                if self.order_fsm.get_state(sym_o, order_side if self.allow_hedge else None) != OrderThesisState.FLAT:
                    self.order_fsm.transition(
                        sym_o,
                        OrderThesisState.FLAT,
                        reason=reason,
                        **({"side": order_side} if self.allow_hedge else {}),
                    )
            except Exception:
                pass
        if not self.allow_hedge and self.thesis_store is not None and hasattr(self.thesis_store, "mark_expired_by_symbol"):
            try:
                self.thesis_store.mark_expired_by_symbol(sym_o, new_state="EXPIRED")
            except Exception:
                pass

    async def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                await self.check_once()
            except Exception as exc:
                logger.error("PositionProtectionWatcher check failed: %s", exc, exc_info=True)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.next_sleep_sec)
            except asyncio.TimeoutError:
                continue

    def stop(self) -> None:
        self._stop.set()

    def _effective_status_ttl_sec(self) -> float:
        if self.status_cache_ttl_sec is not None:
            return max(0.0, float(self.status_cache_ttl_sec))
        # Real CCXT exchange clients share 2.0s TTL cache; in-memory mock classes run uncached unless configured
        if callable(getattr(self.client, "describe", None)) and isinstance(
            getattr(self.client, "urls", None), Mapping
        ):
            return 2.0
        return 0.0

    def update_market_data(self, symbol: str, snapshot: Mapping[str, Any]) -> None:
        current = self._market_data_cache.get(symbol, {})
        def stamp(row):
            return int(row.get("timestamp_ms") or row.get("ts_ms") or 0)
        if stamp(snapshot) >= stamp(current):
            self._market_data_cache[symbol] = dict(snapshot)

    async def check_once(self, status: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self.ticks_attempted += 1
        self.last_tick_ts_ms = int(time.time()*1000)
        try:
            result = await self._check_once(status)
        except Exception as exc:
            self.ticks_failed += 1
            self._record_health_error(exc)
            raise
        self.ticks_completed += 1
        return result

    def _record_health_error(self, exc: Exception) -> None:
        self.last_error = type(exc).__name__
        self.last_error_frames = [
            f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}:{frame.name}"
            for frame in traceback.extract_tb(exc.__traceback__)
        ]

    async def _check_once(self, status: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if status is None:
            if fetch_vst_status is not _ORIG_FETCH_VST_STATUS:
                status = await asyncio.to_thread(fetch_vst_status, self.client)
            elif self.margin_mode == "CROSS":
                status = await asyncio.to_thread(fetch_vst_status, self.client, fallback_symbols=tuple(sorted(self.allowed_symbols)), cache_ttl_sec=3.0)
            else:
                status = await asyncio.to_thread(
                    fetch_vst_positions_and_orders,
                    self.client,
                    fallback_symbols=tuple(sorted(self.allowed_symbols)),
                    cache_ttl_sec=self._effective_status_ttl_sec(),
                )
        self.latest_vst_status = (int(time.time() * 1000), status)
        drawdown = float(status.get("account_drawdown_pct") or 0)
        balance = status.get("balance_vst") or {}
        equity = balance.get("equity", balance.get("total"))
        if self.margin_mode == "CROSS" and equity is not None:
            self.peak_equity = max(self.peak_equity, float(equity))
            if self.peak_equity > 0:
                drawdown = max(drawdown, (self.peak_equity - float(equity)) * 100 / self.peak_equity)
        all_positions = status.get("open_positions") or []
        all_orders = status.get("open_orders") or []
        actions_taken: list[str] = []

        positions = [
            p for p in all_positions if str(p.get("symbol") or "").upper() in self.allowed_symbols
        ]
        for position in positions:
            side = str(position.get("positionSide") or position.get("side") or "").upper()
            entry = position.get("entry_price") or position.get("entryPrice")
            if entry:
                self._entry_by_symbol.setdefault(position["symbol"], {})[side] = float(entry)
        exposure = tuple(sorted((str(p.get("symbol")), str(p.get("positionSide") or p.get("side")),
                                 float(p.get("contracts") or 0)) for p in positions))
        # Account/position protection stays at 5s. Historical fills/income need not
        # be downloaded each tick: reconcile immediately on exposure change and
        # at least once a minute, plus the unconditional final reconciliation.
        reconcile_due = (exposure != self._last_reconcile_exposure or
                         time.monotonic() - self._last_periodic_reconcile >= 60.0)
        if self.lock_ledger is not None and not self.dry_run and reconcile_due:
            self._last_periodic_reconcile = time.monotonic()
            self._last_reconcile_exposure = exposure
            try:
                await self.reconcile_all_pending_fills()
            except Exception as exc:
                self.reconcile_errors += 1
                self._record_health_error(exc)
                logger.warning("Watcher fill reconciliation failed (%s)", self.last_error)
        if self.lock_ddn_controller is not None:
            self.active_market_symbols = tuple(sorted(
                {p["symbol"] for p in positions} |
                {symbol for symbol in self.allowed_symbols
                 if (self.lock_ledger.get_lock_group(symbol) or {}).get("state", "FLAT") not in ("FLAT", "SINGLE_LEG")}
            )) if self.lock_ledger is not None else ()
            if self.active_market_symbols and self.market_data_provider is not None:
                try:
                    for symbol, snapshot in (await asyncio.to_thread(self.market_data_provider)).items():
                        self.update_market_data(symbol, snapshot)
                except Exception as exc:
                    logger.warning("Watcher market data refresh failed (%s)", type(exc).__name__)
            for symbol, snapshot in (status.get("market_data") or {}).items():
                self.update_market_data(symbol, snapshot)
            # Run shared TTL/orphan/FSM/BE maintenance before submitting DDN plans.

        # Prune closed positions from RAM BE-SL tracker so new future entries get BE protection
        active_pos_keys = {
            (
                str(p.get("symbol") or "").upper(),
                "LONG"
                if "LONG" in str(p.get("positionSide") or p.get("side") or "").upper()
                else "SHORT",
            )
            for p in positions
            if str(p.get("symbol") or "").strip() and float(p.get("contracts") or 0.0) > 0
        }
        if self.order_ledger is not None and not self.dry_run and self.lock_ddn_controller is None:
            for key in self._tracked_legs.keys() - active_pos_keys:
                self._pending_closed[key] = self._tracked_legs[key]
            for key, tracked in list(self._pending_closed.items()):
                if key in active_pos_keys:
                    continue
                if await self.reconcile_closed_trade_pnl(**tracked) is not None:
                    del self._pending_closed[key]
            current = {}
            for p in positions:
                key = (str(p.get("symbol")), str(p.get("positionSide") or p.get("side")).upper())
                old = self._tracked_legs.get(key)
                record = self.order_fsm.get_record(*key) if self.order_fsm else None
                if old or (record and record.get("decision_id")):
                    current[key] = dict(old) if old else dict(decision_id=record["decision_id"], opened_at_utc=record["opened_at_utc"])
                    previous = current[key].get("position") or {}
                    # Retain original whole-leg quantity across partial closes.
                    if float(p.get("contracts") or 0) >= float(previous.get("contracts") or 0):
                        current[key]["position"] = dict(p)
                    with self.order_ledger._lock:
                        conn = self.order_ledger._connect()
                        try:
                            conn.execute("INSERT OR REPLACE INTO watcher_reconciliation VALUES (?,?,?)",
                                (current[key]["decision_id"], key[1], json.dumps(current[key])))
                            conn.commit()
                        finally:
                            if self.order_ledger._memory_conn is None:
                                conn.close()
            self._tracked_legs = current
        self._harvest_pending.intersection_update(active_pos_keys)
        for stale_key in [k for k in self._be_moved_positions if k not in active_pos_keys]:
            del self._be_moved_positions[stale_key]
        for stale_key in [k for k in self._trailing_tier_by_pos if k not in active_pos_keys]:
            del self._trailing_tier_by_pos[stale_key]
        for stale_ptp in [k for k in self._partial_tp_done if k not in active_pos_keys]:
            del self._partial_tp_done[stale_ptp]
        for stale_seen in [k for k in self._position_first_seen_ts if k not in active_pos_keys]:
            del self._position_first_seen_ts[stale_seen]
        for stale_fts in [k for k in self._pos_first_seen_ts if k not in active_pos_keys]:
            del self._pos_first_seen_ts[stale_fts]
        for stale_meta in [k for k in self._pos_age_meta if k not in active_pos_keys]:
            del self._pos_age_meta[stale_meta]
        for stale_rep in [k for k in self._sl_repair_attempts if k not in active_pos_keys]:
            del self._sl_repair_attempts[stale_rep]
        for stale_pk in [k for k in self._peak_qty_by_pos if k not in active_pos_keys]:
            del self._peak_qty_by_pos[stale_pk]
        active_colon_keys = {f"{s}:{sd}" for s, sd in active_pos_keys}
        for stale_adv in [k for k in self._last_adverse_review_ts if k not in active_colon_keys]:
            del self._last_adverse_review_ts[stale_adv]
        for stale_xc in [k for k in self._last_exit_caution_ts if k not in active_colon_keys]:
            del self._last_exit_caution_ts[stale_xc]
        for stale_lk in [k for k in self._active_alarm_latch if k.split("|", 1)[0] not in active_colon_keys]:
            del self._active_alarm_latch[stale_lk]
        # Preserve _planned_sl_by_pos while a pending pre-fill ladder/order is active within TTL (prevents fill-race deletion!)
        now_pl_ms = time.time() * 1000.0
        for stale_pl in list(self._planned_sl_by_pos.keys()):
            if stale_pl in active_pos_keys:
                continue
            plan_l = self._planned_ladders.get(stale_pl)
            if plan_l is not None and (now_pl_ms - float(plan_l.created_ts_ms)) < (plan_l.ttl_ladder_min * 60_000.0):
                continue
            del self._planned_sl_by_pos[stale_pl]
            self._planned_ladders.pop(stale_pl, None)
        # Notify PolicyBridge on any owned position that transitioned from open -> flat without a recent cursor fill
        now_close_wall = time.time()
        for disappeared_key in list(self._last_seen_open_positions.keys()):
            if disappeared_key not in active_pos_keys:
                prev_pos = self._last_seen_open_positions.pop(disappeared_key)
                recent_fill_ts = self._fill_closed_keys_recent.get(disappeared_key, 0.0)
                if self.on_exchange_close is not None and (now_close_wall - recent_fill_ts) > 15.0:
                    try:
                        est_pnl = float(prev_pos.get("unrealized_pnl") or 0.0)
                    except (TypeError, ValueError):
                        est_pnl = 0.0
                    try:
                        self.on_exchange_close(
                            disappeared_key[0],
                            disappeared_key[1],
                            est_pnl,
                            "RECONCILED_FLAT",
                            now_close_wall,
                        )
                    except Exception:
                        pass
        for p in positions:
            sym_p = str(p.get("symbol") or "").strip().upper()
            if sym_p and float(p.get("contracts") or 0.0) > 0:
                side_p = "LONG" if "LONG" in str(p.get("positionSide") or p.get("side") or "").upper() else "SHORT"
                self._last_seen_open_positions[(sym_p, side_p)] = dict(p)
        scoped_orders = [
            o for o in all_orders if str(o.get("symbol") or "").upper() in self.allowed_symbols
        ]
        managed_orders = [o for o in scoped_orders if self._is_managed_order(o)]
        ignored_foreign_positions = len(all_positions) - len(positions)
        ignored_foreign_orders = len(all_orders) - len(managed_orders)

        # 1. Clean up orphan protective orders per symbol when that symbol has NO active position
        active_pos_symbols = {
            str(p.get("symbol") or "").upper()
            for p in positions
            if str(p.get("symbol") or "").strip()
        }
        reduce_only_orphans = [
            o
            for o in managed_orders
            if (str(o.get("symbol") or "").upper() not in active_pos_symbols
                or (self.shark and o.get("positionSide") in ("LONG", "SHORT")
                    and (o.get("symbol"), o["positionSide"]) not in active_pos_keys
                    and not any(entry.get("symbol") == o.get("symbol") and entry.get("positionSide") == o["positionSide"]
                                and not entry.get("reduceOnly") and entry.get("type", "").upper() == "LIMIT"
                                for entry in scoped_orders)))
            and (
                o.get("reduceOnly") is True
                or self._order_effective_type(o)
                in ("STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TRAILING_STOP_MARKET", "TRIGGER_MARKET")
            )
        ]
        if reduce_only_orphans:
            orphan_symbols = sorted(
                {
                    str(o.get("symbol") or "").upper()
                    for o in reduce_only_orphans
                    if str(o.get("symbol") or "").strip()
                }
            )
            if not self.dry_run:
                for sym in orphan_symbols:
                    has_foreign_on_sym = any(
                        str(o.get("symbol") or "").upper() == sym
                        and not self._is_managed_order(o)
                        for o in scoped_orders
                    )
                    if has_foreign_on_sym or self.allow_hedge:
                        if not is_vst_sandbox_client(self.client):
                            raise RuntimeError(
                                "Refusing to cancel orders: client is not verified in BingX VST sandbox mode or REAL_TRADING is enabled."
                            )
                        for orphan in reduce_only_orphans:
                            if str(orphan.get("symbol") or "").upper() == sym and orphan.get("id"):
                                ccxt_sym = orphan.get("ccxt_symbol") or to_ccxt_swap_symbol(sym)
                                await asyncio.to_thread(
                                    self.client.cancel_order, str(orphan["id"]), ccxt_sym
                                )
                    else:
                        await asyncio.to_thread(
                            cancel_vst_open_orders, self.client, sym, entry_only=False
                        )
            actions_taken.append(f"CANCELLED_ORPHANS:{len(reduce_only_orphans)}")

        # 2. Managed resting entry LIMIT orders: runaway escalation (>= limit_runaway_bps) + emergency hard-TTL
        now_ts = time.time()
        expired_limit_ids: set[str] = set()
        eff_hard_ttl_sec = (
            self.stale_limit_hard_ttl_sec
            if self.stale_limit_hard_ttl_sec is not None
            else self.limit_order_ttl_sec
        )
        active_limit_ids: set[str] = set()
        for ord_obj in managed_orders:
            sym_o = str(ord_obj.get("symbol") or "").upper()
            oid = str(ord_obj.get("id") or "").strip()
            raw_t = str(ord_obj.get("rawType") or ord_obj.get("type") or "").upper()
            if (
                not oid
                or sym_o not in self.allowed_symbols
                or ord_obj.get("reduceOnly") is True
                or raw_t != "LIMIT"
            ):
                continue
            active_limit_ids.add(oid)
            ts_raw = ord_obj.get("timestamp")
            ts_sec = 0.0
            if ts_raw is not None:
                try:
                    ts_num = float(ts_raw)
                    ts_sec = (ts_num / 1000.0) if ts_num > 1e11 else ts_num
                except (TypeError, ValueError):
                    ts_sec = 0.0
            age_sec = max(0.0, now_ts - ts_sec) if ts_sec > 0 else 0.0
            age_min = age_sec / 60.0

            ord_px = float(ord_obj.get("price") or 0.0)
            pos_side_o = str(ord_obj.get("positionSide") or "").upper()
            wire_side_o = str(ord_obj.get("side") or "").lower()
            ord_dir = (
                pos_side_o
                if pos_side_o in ("LONG", "SHORT")
                else ("LONG" if wire_side_o == "buy" else "SHORT")
            )
            md_sym = (self._market_data_cache.get(sym_o) or {})
            mark_o = float(
                ord_obj.get("mark_price")
                or md_sym.get("mark_price")
                or next(
                    (
                        p.get("mark_price") or p.get("markPrice")
                        for p in positions
                        if str(p.get("symbol") or "").upper() == sym_o
                        and (p.get("mark_price") or p.get("markPrice"))
                    ),
                    0.0,
                )
                or 0.0
            )
            if mark_o <= 0.0 and md_sym.get("best_bid") and md_sym.get("best_ask"):
                mark_o = (float(md_sym["best_bid"]) + float(md_sym["best_ask"])) / 2.0

            auto_cancel_action: str | None = None
            lim_verdict = None
            adaptive_review_ttl_min = 12.0
            kyle_lambda_z = 0.0
            eff_runaway_bps = float(self.limit_runaway_bps)

            if ord_px > 0.0 and mark_o > 0.0 and self.limit_runaway_bps > 0.0:
                lim_offset_bps = abs(mark_o - ord_px) / max(mark_o, 1e-9) * 10_000.0
                sigma_1m_bps = float(
                    md_sym.get("sigma_1m_bps")
                    or ord_obj.get("sigma_1m_bps")
                    or 10.0
                )
                adaptive_review_ttl_min = compute_adaptive_limit_ttl_minutes(
                    lim_offset_bps, sigma_1m_bps
                )
                kyle_lambda_z = float(
                    md_sym.get("kyle_lambda_z")
                    if md_sym.get("kyle_lambda_z") is not None
                    else (ord_obj.get("kyle_lambda_z") or 0.0)
                )
                spread_o = float(md_sym.get("spread_bps") or ord_obj.get("spread_bps") or 0.0)
                atr15_o = float(md_sym.get("atr_15m_bps") or ord_obj.get("atr_15m_bps") or 0.0)
                eff_runaway_bps = max(
                    float(self.limit_runaway_bps),
                    1.8 * max(0.0, spread_o),
                    0.75 * max(0.0, atr15_o),
                )
                lim_verdict = evaluate_limit_order_lifecycle(
                    order_id=oid,
                    symbol=sym_o,
                    side=ord_dir,
                    limit_price=ord_px,
                    current_mark_price=mark_o,
                    order_age_sec=age_sec,
                    stale_limit_hard_ttl_sec=eff_hard_ttl_sec,
                    limit_runaway_bps=eff_runaway_bps,
                )
                if (
                    self.limit_auto_cancel_runaway_bps > 0.0
                    and float(lim_verdict.runaway_bps) > self.limit_auto_cancel_runaway_bps
                ):
                    auto_cancel_action = f"AUTO_CANCELLED_RUNAWAY_LIMIT:{sym_o}:{oid}:{float(lim_verdict.runaway_bps):.1f}bp"

            if (
                auto_cancel_action is None
                and self.limit_auto_cancel_age_min > 0.0
                and ts_sec > 0.0
                and age_min > self.limit_auto_cancel_age_min
            ):
                auto_cancel_action = f"AUTO_CANCELLED_STALE_LIMIT:{sym_o}:{oid}:{age_min:.1f}m"

            if auto_cancel_action is not None:
                cancel_ok = True
                if not self.dry_run:
                    try:
                        res_ac = await asyncio.to_thread(cancel_vst_order_by_id, self.client, sym_o, oid)
                        cancel_ok = bool(res_ac.get("cancelled", True))
                    except Exception as exc_ac:
                        logger.warning("Auto-cancel limit %s (%s) failed: %s", oid, sym_o, exc_ac)
                        cancel_ok = False
                if cancel_ok:
                    active_limit_ids.discard(oid)
                    expired_limit_ids.add(oid)
                    self.pending_limit_escalations.pop(oid, None)
                    self._limit_runaway_last_emitted.pop(oid, None)
                    self._last_limit_review_ts.pop(f"{sym_o}:{oid}", None)
                    actions_taken.append(auto_cancel_action)
                    if eff_hard_ttl_sec > 0 and ts_sec > 0 and age_sec > eff_hard_ttl_sec:
                        actions_taken.append(
                            f"DRY_WOULD_EXPIRE_LIMIT:{sym_o}:{oid}" if self.dry_run else f"EXPIRED_STALE_LIMIT:{sym_o}:{oid}"
                        )
                    self._release_cancelled_limit_slot_and_journal(
                        sym_o=sym_o,
                        oid=oid,
                        ord_obj=ord_obj,
                        active_pos_keys=active_pos_keys,
                        active_pos_symbols=active_pos_symbols,
                        reason=auto_cancel_action,
                    )
                    continue

            if lim_verdict is not None:
                if lim_verdict.status == "LIMIT_RUNAWAY_ESCALATION":
                    esc_payload = lim_verdict.to_dict()
                    esc_payload["kyle_lambda_z"] = round(kyle_lambda_z, 3)
                    esc_payload["adaptive_review_ttl_min"] = adaptive_review_ttl_min
                    esc_payload["effective_runaway_floor_bps"] = round(eff_runaway_bps, 2)
                    self.pending_limit_escalations[oid] = esc_payload
                    prev_emit = self._limit_runaway_last_emitted.get(oid)
                    should_emit = (
                        prev_emit is None
                        or (now_ts - prev_emit[0]) >= self.limit_runaway_cooldown_sec
                        or (lim_verdict.runaway_bps - prev_emit[1]) >= self.limit_runaway_min_growth_bps
                    )
                    if should_emit:
                        self._limit_runaway_last_emitted[oid] = (now_ts, float(lim_verdict.runaway_bps))
                        actions_taken.append(
                            f"LIMIT_RUNAWAY:{sym_o}:{oid}:{lim_verdict.runaway_bps:.1f}bps:kyle_z={kyle_lambda_z:.2f}"
                        )
                elif (
                    age_sec >= adaptive_review_ttl_min * 60.0
                    and (self.limit_auto_cancel_age_min <= 0.0 or adaptive_review_ttl_min < self.limit_auto_cancel_age_min)
                    and lim_verdict.status == "ACTIVE_WAITING"
                ):
                    esc_payload = lim_verdict.to_dict()
                    esc_payload["status"] = "LIMIT_REVIEW_WINDOW"
                    esc_payload["kyle_lambda_z"] = round(kyle_lambda_z, 3)
                    esc_payload["adaptive_review_ttl_min"] = adaptive_review_ttl_min
                    self.pending_limit_escalations[oid] = esc_payload
                    review_key = f"{sym_o}:{oid}"
                    last_rev = self._last_limit_review_ts.get(review_key, -1e9)
                    if (now_ts - last_rev) >= self.limit_review_cooldown_sec:
                        self._last_limit_review_ts[review_key] = now_ts
                        actions_taken.append(
                            f"LIMIT_REVIEW:{sym_o}:{oid}:{adaptive_review_ttl_min:.1f}m"
                        )
                elif oid in self.pending_limit_escalations and lim_verdict.status == "ACTIVE_WAITING":
                    del self.pending_limit_escalations[oid]

            if oid not in expired_limit_ids and eff_hard_ttl_sec > 0 and ts_sec > 0 and age_sec > eff_hard_ttl_sec:
                if not self.dry_run:
                    res_c = await asyncio.to_thread(
                        cancel_vst_order_by_id, self.client, sym_o, oid
                    )
                    if res_c.get("cancelled"):
                        expired_limit_ids.add(oid)
                        self.pending_limit_escalations.pop(oid, None)
                        actions_taken.append(f"EXPIRED_STALE_LIMIT:{sym_o}:{oid}")
                        order_side = str(ord_obj.get('positionSide') or '').upper()
                        active_same_leg = (sym_o, order_side) in active_pos_keys if self.allow_hedge else sym_o in active_pos_symbols
                        if self.order_fsm is not None and not active_same_leg and (not self.allow_hedge or order_side in ('LONG', 'SHORT')):
                            try:
                                if self.order_fsm.get_state(sym_o, order_side if self.allow_hedge else None) != OrderThesisState.FLAT:
                                    self.order_fsm.transition(
                                        sym_o,
                                        OrderThesisState.FLAT,
                                        reason=f"EXPIRED_STALE_LIMIT:{oid}",
                                        **({'side': order_side} if self.allow_hedge else {}),
                                    )
                            except Exception:
                                pass
                        if not self.allow_hedge and self.thesis_store is not None and hasattr(
                            self.thesis_store, "mark_expired_by_symbol"
                        ):
                            try:
                                self.thesis_store.mark_expired_by_symbol(
                                    sym_o, new_state="EXPIRED"
                                )
                            except Exception:
                                pass
                else:
                    expired_limit_ids.add(oid)
                    self.pending_limit_escalations.pop(oid, None)
                    actions_taken.append(f"DRY_WOULD_EXPIRE_LIMIT:{sym_o}:{oid}")
        for stale_oid in [oid for oid in self.pending_limit_escalations if oid not in active_limit_ids]:
            del self.pending_limit_escalations[stale_oid]
        for rev_key in [k for k in self._last_limit_review_ts if k.rsplit(":", 1)[-1] not in active_limit_ids]:
            del self._last_limit_review_ts[rev_key]
        active_adv_keys = {f"{s}:{sd}" for (s, sd) in active_pos_keys}
        for adv_k in [k for k in self._last_adverse_review_ts if k not in active_adv_keys]:
            del self._last_adverse_review_ts[adv_k]

        # 3. Check open scoped positions for missing SL + stale feed (with grace period) or imminent liquidation
        feed_stale = (now_ts - self._last_feed_ts) > self.stale_feed_limit_sec

        for pos in positions:
            sym = str(pos.get("symbol") or "").upper()
            side = str(pos.get("positionSide") or pos.get("side") or "").upper()
            entry_px = float(pos.get("entry_price") or pos.get("entryPrice") or 0.0)
            mark = float(pos.get("mark_price") or pos.get("markPrice") or entry_px or 0.0)
            liq_p = pos.get("liquidation_price")
            if liq_p is None:
                liq_p = pos.get("liquidationPrice")
            qty = float(pos.get("contracts") or 0.0)
            pos_side = "LONG" if "LONG" in side else ("SHORT" if "SHORT" in side else "")
            first_seen_ts = (
                self._position_first_seen_ts.setdefault((sym, pos_side), now_ts)
                if pos_side
                else now_ts
            )
            in_sl_grace = (
                self._last_feed_ts > 1_000_000_000.0
                and (now_ts - first_seen_ts) < self.new_position_sl_grace_sec
            )

            sym_orders = [
                o for o in scoped_orders if str(o.get("symbol") or "").upper() == sym
                and (
                    not self.allow_hedge
                    or str(
                        o.get("positionSide")
                        or (o.get("info") if isinstance(o.get("info"), dict) else {}).get("positionSide")
                        or ""
                    ).upper() in ("", pos_side)
                )
            ]
            has_sl = self._has_protective_sl(pos, sym_orders)

            lev_raw = pos.get("leverage")
            lev_val = (
                float(lev_raw)
                if (lev_raw is not None and float(lev_raw) > 0)
                else None
            )
            iso_margin_raw = (
                pos.get("isolated_margin")
                or pos.get("initialMargin")
                or pos.get("margin")
            )
            iso_margin_val = (
                float(iso_margin_raw)
                if (iso_margin_raw is not None and float(iso_margin_raw) > 0)
                else None
            )

            est_liq_p: float | None = None
            adaptive_guard_pct = self.max_liq_distance_pct
            if (
                self.margin_mode == "ISOLATED" and pos_side in ("LONG", "SHORT")
                and entry_px > 0
                and lev_val is not None
                and lev_val > 0
            ):
                est_liq_p, _init_dist_pct, adaptive_guard_pct = (
                    self.venue_profile.calc_isolated_liquidation(
                        sym,
                        pos_side,
                        entry_px,
                        lev_val,
                        isolated_margin_vst=iso_margin_val,
                        qty=qty if qty > 0 else None,
                    )
                )

            eff_liq_p = (
                float(liq_p)
                if (liq_p is not None and float(liq_p) > 0)
                else est_liq_p
            )
            eff_liq_guard_pct = min(self.max_liq_distance_pct, adaptive_guard_pct)
            crossed_liq = (
                eff_liq_p is not None
                and eff_liq_p > 0
                and mark > 0
                and (
                    (pos_side == "LONG" and mark <= eff_liq_p)
                    or (pos_side == "SHORT" and mark >= eff_liq_p)
                )
            )
            near_liq = bool(
                crossed_liq
                or (
                    eff_liq_p is not None
                    and eff_liq_p > 0
                    and mark > 0
                    and abs(mark - eff_liq_p) / mark * 100.0 <= eff_liq_guard_pct
                )
            )

            if self.margin_mode == "CROSS":
                near_liq = crossed_liq or bool(eff_liq_p and mark > 0 and abs(mark - eff_liq_p) / mark < 0.015)
                emergency = near_liq or drawdown >= 35
            else:
                emergency = near_liq or (not has_sl and feed_stale and not in_sl_grace)
            if emergency:
                close_action = "CLOSE_LONG" if "LONG" in side else "CLOSE_SHORT"
                dec = TradeDecision.model_validate(
                    {
                        "decision_id": f"prot-emerg-{sym.lower()}-{int(now_ts)}-{uuid.uuid4().hex[:6]}",
                        "symbol": sym,
                        "action": close_action,
                        "order_type": "MARKET",
                        "qty": qty,
                        "reason": (
                            f"PositionProtectionWatcher emergency close "
                            f"(near_liq={near_liq}, has_sl={has_sl}, stale={feed_stale})"
                        ),
                    }
                )
                if not self.dry_run:
                    await asyncio.to_thread(
                        self.bridge.submit_decision,
                        dec,
                        current_price=mark,
                        open_positions_count=len(positions),
                        position_qty=qty,
                        **({'open_positions': positions, 'open_orders': scoped_orders, 'protective_close': True} if self.allow_hedge else {}),
                    )
                    invalidate_vst_status_cache(self.client)
                actions_taken.append(f"EMERGENCY_{close_action}:{sym}")
                continue

            pnl = pos.get('unrealized_pnl')
            pending_close = any(o.get('reduceOnly') is True and str(o.get('positionSide') or '').upper() == pos_side
                                and str(o.get('rawType') or o.get('type') or '').upper() in ('MARKET', 'LIMIT') for o in sym_orders)
            if self.shark and qty > 0 and mark > 0 and pos_side and pnl is not None:
                spread = float(pos.get("spread_bps") or self.venue_profile.get_spec(sym).typical_spread_bps)
                costs = qty * mark * (self.venue_profile.taker_fee_bps + spread / 2) / 10000
                opposite = "SHORT" if pos_side == "LONG" else "LONG"
                pending_entry = any(o.get("symbol") == sym and not o.get("reduceOnly")
                                    and str(o.get("positionSide") or "").upper() in (opposite, "", "BOTH")
                                    for o in scoped_orders)
                if (self.auto_hedge_loss_vst > 0 and float(pnl) <= -self.auto_hedge_loss_vst
                        and (sym, opposite) not in active_pos_keys and not pending_entry
                        and lev_val and not (self.order_fsm and self.order_fsm.has_active_thesis(sym, opposite))):
                    sign = 1 if opposite == "LONG" else -1
                    hedge = TradeDecision(decision_id=f"prot-hedge-{uuid.uuid4().hex[:12]}", symbol=sym,
                        action=f"OPEN_{opposite}", order_type="MARKET", qty=qty, leverage=int(lev_val),
                        margin_vst=qty * mark / lev_val, sl_price=mark * (1 - sign * 0.08),
                        tp_price=mark * (1 + sign * 0.01), reason="SHARK_AUTO_HEDGE")
                    if self.dry_run:
                        actions_taken.append(f"DRY_AUTO_HEDGE:{sym}:{opposite}")
                    else:
                        result = await asyncio.to_thread(self.bridge.submit_decision, hedge,
                            current_price=mark, open_positions_count=len(positions),
                            open_positions=positions, open_orders=scoped_orders)
                        tag = "AUTO_HEDGE_OPENED" if result.status in ("SUBMITTED", "FILLED") else f"AUTO_HEDGE_{result.status}"
                        actions_taken.append(f"{tag}:{sym}:{opposite}")
                        invalidate_vst_status_cache(self.client)
                pnl = float(pnl) - costs
            if (self.scalp_take_profit_vst is not None and pnl is not None and pos_side in ('LONG', 'SHORT')
                    and qty > 0 and float(pnl) >= self.scalp_take_profit_vst and (sym, pos_side) not in self._harvest_pending and not pending_close):
                close_action = f'CLOSE_{pos_side}'
                dec = TradeDecision.model_validate({'decision_id': f'prot-scalp-{sym.lower()}-{uuid.uuid4().hex[:12]}',
                    'symbol': sym, 'action': close_action, 'order_type': 'MARKET', 'qty': qty,
                    'reason': f'SHARK_TP_HARVEST:{sym}:{pos_side}' if self.shark else f'SCALP_TP_HARVEST_{pos_side}'})
                if not self.dry_run:
                    result = await asyncio.to_thread(self.bridge.submit_decision, dec, current_price=mark,
                        open_positions_count=len(positions), position_qty=qty, open_positions=positions,
                        open_orders=scoped_orders, protective_close=True)
                    if result.status in ('SUBMITTED', 'FILLED', 'UNKNOWN'):
                        self._harvest_pending.add((sym, pos_side))
                    else:
                        actions_taken.append(f'SCALP_TP_REJECTED_{pos_side}:{sym}:{result.status}')
                        continue
                    invalidate_vst_status_cache(self.client)
                if self.shark:
                    tag = "DRY_SHARK_TP_HARVEST" if self.dry_run else ("SHARK_TP_UNCONFIRMED" if result.status == "UNKNOWN" else "SHARK_TP_HARVEST")
                    actions_taken.append(f"{tag}:{sym}:{pos_side}")
                else:
                    actions_taken.append(f'SCALP_TP_HARVEST_{pos_side}:{sym}')
                continue

            if self.lock_ddn_controller is not None and sum(p.get("symbol")==sym for p in positions)>1:
                continue
            entry = float(pos.get("entry_price") or pos.get("entryPrice") or 0.0)
            is_long = "LONG" in side
            is_short = "SHORT" in side
            # 180m flat time-stop: if position is stuck within |uPnL| < 0.25R after flat_time_stop_min, close cleanly to free slot
            if self.flat_time_stop_min > 0 and qty > 0 and mark > 0 and entry > 0 and (is_long or is_short) and not pending_close:
                pos_side_ts = "LONG" if is_long else "SHORT"
                pos_key_ts = (sym, pos_side_ts)
                first_seen = self._resolve_live_position_opened_ts(
                    sym=sym,
                    pos_side=pos_side_ts,
                    entry_price=entry,
                    now_ts=now_ts,
                )
                age_min = max(0.0, (now_ts - first_seen) / 60.0)
                if age_min >= self.flat_time_stop_min:
                    ref_sl = self._planned_sl_by_pos.get(pos_key_ts) or (entry * (0.992 if is_long else 1.008))
                    risk_dist = max(abs(entry - ref_sl), entry * 0.0025)
                    cur_r = ((mark - entry) if is_long else (entry - mark)) / risk_dist
                    if abs(cur_r) < self.flat_time_stop_max_abs_r:
                        if self.dry_run:
                            actions_taken.append(f"DRY_FLAT_TIME_STOP:{sym}:{pos_side_ts}:{age_min:.0f}m:{cur_r:+.2f}R")
                            continue
                        ts_dec = TradeDecision.model_validate({
                            "decision_id": f"prot-tstop-{sym.lower()}-{uuid.uuid4().hex[:10]}",
                            "symbol": sym,
                            "action": f"CLOSE_{pos_side_ts}",
                            "order_type": "MARKET",
                            "qty": qty,
                            "reason": f"FLAT_TIME_STOP_{int(age_min)}M_{cur_r:+.2f}R",
                        })
                        await asyncio.to_thread(
                            self.bridge.submit_decision,
                            ts_dec,
                            current_price=mark,
                            open_positions_count=len(positions),
                            position_qty=qty,
                            open_positions=positions,
                            open_orders=scoped_orders,
                        )
                        self._pos_first_seen_ts.pop(pos_key_ts, None)
                        self._pos_age_meta.pop(pos_key_ts, None)
                        actions_taken.append(f"FLAT_TIME_STOP_CLOSE:{sym}:{pos_side_ts}:{age_min:.0f}m:{cur_r:+.2f}R")
                        invalidate_vst_status_cache(self.client)
                        continue
            if self.enable_stepped_profit_protection and qty > 0 and mark > 0 and entry > 0 and (is_long or is_short):
                pos_side_sp = "LONG" if is_long else "SHORT"
                pos_key_sp = (sym, pos_side_sp)
                rounded_entry_sp = round(entry, 6)
                managed_sl_sp = [
                    o
                    for o in sym_orders
                    if self._is_managed_order(o)
                    and "STOP" in self._order_effective_type(o)
                    and "PROFIT" not in self._order_effective_type(o)
                ]
                cur_sl_sp: float | None = None
                old_sl_id_sp: str | None = None
                for sl_o in managed_sl_sp:
                    oinfo = _coerce_mapping(sl_o.get("info"))
                    for cand_p in (sl_o.get("stopPrice"), sl_o.get("triggerPrice"), oinfo.get("stopPrice"), oinfo.get("triggerPrice")):
                        if cand_p is not None:
                            try:
                                pv = float(cand_p)
                                if pv > 0:
                                    cur_sl_sp = pv
                                    old_sl_id_sp = str(sl_o["id"]) if sl_o.get("id") is not None else None
                                    break
                            except (TypeError, ValueError):
                                pass
                planned_sl = self._planned_sl_by_pos.get(pos_key_sp)
                if (planned_sl is not None and cur_sl_sp is not None
                        and now_ts - self._last_director_activity_ts > 600.0
                        and ((is_long and cur_sl_sp < planned_sl < mark)
                             or (is_short and cur_sl_sp > planned_sl > mark))):
                    q_sl = self._quantize_price(sym, planned_sl, pos_side_sp)
                    if self.dry_run:
                        actions_taken.append(f"DRY_STALE_DIRECTOR_SL_TIGHTEN:{sym}->{q_sl}")
                    else:
                        await asyncio.to_thread(
                            move_vst_stop_loss, self.client, symbol=sym,
                            position_side=pos_side_sp, contracts=qty, new_stop_price=q_sl,
                            old_order_id=old_sl_id_sp,
                            old_order_ids=[str(o["id"]) for o in managed_sl_sp if o.get("id")],
                            decision_id=f"{int(now_ts)}",
                        )
                        actions_taken.append(f"STALE_DIRECTOR_SL_TIGHTEN:{sym}->{q_sl}")
                        invalidate_vst_status_cache(self.client)
                    continue
                if planned_sl is None:
                    if cur_sl_sp is not None and ((is_long and cur_sl_sp < entry) or (is_short and cur_sl_sp > entry)):
                        planned_sl = cur_sl_sp
                    else:
                        planned_sl = entry * (0.992 if is_long else 1.008)
                stepped = evaluate_stepped_profit_protection(
                    side=pos_side_sp,
                    entry_price=entry,
                    current_mark_price=mark,
                    initial_sl_price=planned_sl,
                    current_sl_price=cur_sl_sp,
                    current_qty=qty,
                    partial_tp_done=(self._partial_tp_done.get(pos_key_sp) == rounded_entry_sp),
                    partial_tp_trigger_r=self.partial_tp_trigger_r,
                    partial_tp_fraction=self.partial_tp_fraction,
                    lock_sl_at_partial_r=self.partial_tp_lock_sl_r,
                )
                if stepped.action == "PARTIAL_TP_AND_LOCK_SL" and stepped.close_qty > 0 and not pending_close:
                    rem_qty = max(0.0, round(qty - stepped.close_qty, 8))
                    if self.dry_run:
                        self._partial_tp_done[pos_key_sp] = rounded_entry_sp
                        actions_taken.append(f"DRY_STEPPED_PARTIAL_TP:{sym}:{stepped.close_qty}")
                        if stepped.new_sl_price is not None and rem_qty > 0:
                            q_sl = self._quantize_price(sym, stepped.new_sl_price, pos_side_sp)
                            actions_taken.append(f"DRY_STEPPED_SL_LOCK:{sym}->{q_sl}")
                        continue
                    p_dec = TradeDecision.model_validate({
                        "decision_id": f"prot-ptp-{sym.lower()}-{uuid.uuid4().hex[:10]}",
                        "symbol": sym,
                        "action": f"CLOSE_{pos_side_sp}",
                        "order_type": "MARKET",
                        "qty": stepped.close_qty,
                        "reason": f"STEPPED_PARTIAL_TP_{stepped.current_r:.2f}R",
                    })
                    p_res = await asyncio.to_thread(
                        self.bridge.submit_decision,
                        p_dec,
                        current_price=mark,
                        open_positions_count=len(positions),
                        position_qty=qty,
                        open_positions=positions,
                        open_orders=scoped_orders,
                        protective_close=True,
                    )
                    if p_res.status in ("SUBMITTED", "FILLED", "UNKNOWN"):
                        self._partial_tp_done[pos_key_sp] = rounded_entry_sp
                        actions_taken.append(f"STEPPED_PARTIAL_TP:{sym}:{stepped.close_qty}")
                        if stepped.new_sl_price is not None and rem_qty > 0:
                            q_sl = self._quantize_price(sym, stepped.new_sl_price, pos_side_sp)
                            if (is_long and q_sl < mark) or (is_short and q_sl > mark):
                                await asyncio.to_thread(
                                    move_vst_stop_loss,
                                    self.client,
                                    symbol=sym,
                                    position_side=pos_side_sp,
                                    contracts=rem_qty,
                                    new_stop_price=q_sl,
                                    old_order_id=old_sl_id_sp,
                                    old_order_ids=[str(o["id"]) for o in managed_sl_sp if o.get("id")],
                                    decision_id=f"{int(now_ts)}",
                                )
                                self._be_moved_positions[pos_key_sp] = rounded_entry_sp
                                actions_taken.append(f"STEPPED_SL_LOCK:{sym}->{q_sl}")
                        invalidate_vst_status_cache(self.client)
                        continue
                elif stepped.action == "MOVE_SL_ONLY" and stepped.new_sl_price is not None:
                    q_sl = self._quantize_price(sym, stepped.new_sl_price, pos_side_sp)
                    tick_sp = float(get_symbol_tick_size(sym, client=self.client))
                    improves = cur_sl_sp is None or (
                        (is_long and q_sl > cur_sl_sp + 0.5 * tick_sp)
                        or (is_short and q_sl < cur_sl_sp - 0.5 * tick_sp)
                    )
                    if improves and ((is_long and q_sl < mark) or (is_short and q_sl > mark)):
                        if self.dry_run:
                            actions_taken.append(f"DRY_STEPPED_TRAIL_SL:{sym}->{q_sl}")
                        else:
                            await asyncio.to_thread(
                                move_vst_stop_loss,
                                self.client,
                                symbol=sym,
                                position_side=pos_side_sp,
                                contracts=qty,
                                new_stop_price=q_sl,
                                old_order_id=old_sl_id_sp,
                                old_order_ids=[str(o["id"]) for o in managed_sl_sp if o.get("id")],
                                decision_id=f"{int(now_ts)}",
                            )
                            self._be_moved_positions[pos_key_sp] = rounded_entry_sp
                            actions_taken.append(f"STEPPED_TRAIL_SL:{sym}->{q_sl}")
                        continue

            # P0 Missing-SL Repair Loop: if an open position in allowed_symbols has NO active STOP_MARKET, re-attach immediately
            entry_chk = float(pos.get("entry_price") or pos.get("entryPrice") or 0.0)
            is_long_chk = "LONG" in side
            is_short_chk = "SHORT" in side
            if (
                self.enable_missing_sl_repair
                and qty > 0
                and mark > 0
                and entry_chk > 0
                and (is_long_chk or is_short_chk)
                and not has_sl
            ):
                pos_side_rep = "LONG" if is_long_chk else "SHORT"
                pos_key_rep = (sym, pos_side_rep)
                pos_sig_rep = (round(entry_chk, 6), round(qty, 6))
                rep_rec = self._sl_repair_attempts.get(pos_key_rep)
                if rep_rec is not None and rep_rec.get("sig") != pos_sig_rep:
                    rep_rec = None
                rep_count = int(rep_rec.get("count", 0)) if rep_rec is not None else 0
                rep_last_ts = float(rep_rec.get("last_ts", 0.0)) if rep_rec is not None else 0.0
                cooldown_blocked = rep_rec is not None and (now_ts - rep_last_ts) < self.sl_repair_cooldown_sec
                cap_blocked = rep_count >= self.sl_repair_max_attempts
                if cooldown_blocked or cap_blocked:
                    logger.debug(
                        "SL_REPAIR_THROTTLED symbol=%s side=%s count=%d cooldown_blocked=%s cap_blocked=%s",
                        sym,
                        pos_side_rep,
                        rep_count,
                        cooldown_blocked,
                        cap_blocked,
                    )
                else:
                    rep_sl_raw: float | None = None
                    rep_source = "emergency_1_2pct"
                    planned_cand = self._planned_sl_by_pos.get(pos_key_rep)
                    if planned_cand is not None and (
                        (is_long_chk and planned_cand < mark) or (is_short_chk and planned_cand > mark)
                    ):
                        rep_sl_raw = float(planned_cand)
                        rep_source = "planned_sl"
                    elif self.trading_journal is not None and hasattr(self.trading_journal, "list_active_entries"):
                        try:
                            j_entry = next(
                                (
                                    e for e in self.trading_journal.list_active_entries()
                                    if str(e.symbol or "").upper() == sym
                                    and str(e.side or "").upper() == pos_side_rep
                                ),
                                None,
                            )
                            j_sl = (
                                getattr(j_entry, "live_sl", None)
                                or getattr(j_entry, "initial_sl", None)
                                or getattr(j_entry, "sl_price", None)
                            )
                            if j_sl is not None and float(j_sl) > 0 and (
                                (is_long_chk and float(j_sl) < mark) or (is_short_chk and float(j_sl) > mark)
                            ):
                                rep_sl_raw = float(j_sl)
                                rep_source = "journal_sl"
                        except Exception:
                            pass
                    if rep_sl_raw is None:
                        lev_rep = max(1.0, float(pos.get("leverage") or 10.0))
                        # Cap emergency stop safely before isolated liquidation distance
                        safe_dist_pct = min(0.012, (0.80 / lev_rep))
                        anchor_px = min(entry_chk, mark) if is_long_chk else max(entry_chk, mark)
                        rep_sl_raw = anchor_px * (1.0 - safe_dist_pct) if is_long_chk else anchor_px * (1.0 + safe_dist_pct)
                        rep_source = "emergency_1_2pct"
                    repaired_sl = self._quantize_price(sym, max(rep_sl_raw, 1e-8), pos_side_rep)
                    dup_existing = False
                    for existing_o in sym_orders:
                        ex_trig = self._extract_stop_trigger_price(existing_o)
                        if (
                            ex_trig is not None
                            and repaired_sl > 0
                            and abs(ex_trig - repaired_sl) / repaired_sl <= 0.005
                        ):
                            dup_existing = True
                            break
                    if dup_existing:
                        actions_taken.append(f"SKIP_DUPLICATE_SL_REPAIR:{sym}:{pos_side_rep}:{repaired_sl}")
                        logger.info(
                            "SKIP_DUPLICATE_SL_REPAIR symbol=%s side=%s repaired_sl=%s",
                            sym,
                            pos_side_rep,
                            repaired_sl,
                        )
                        has_sl = True
                    elif (is_long_chk and repaired_sl < mark) or (is_short_chk and repaired_sl > mark):
                        if not self.dry_run:
                            try:
                                await asyncio.to_thread(
                                    move_vst_stop_loss,
                                    self.client,
                                    symbol=sym,
                                    position_side=pos_side_rep,
                                    contracts=qty,
                                    new_stop_price=repaired_sl,
                                    old_order_id=None,
                                    old_order_ids=[],
                                    decision_id=f"repair-{int(now_ts)}",
                                )
                            except Exception as rep_exc:
                                logger.warning("Missing-SL repair placement failed for %s %s: %s", sym, pos_side_rep, rep_exc)
                        self._sl_repair_attempts[pos_key_rep] = {
                            "last_ts": now_ts,
                            "count": rep_count + 1,
                            "sig": pos_sig_rep,
                        }
                        if rep_source != "emergency_1_2pct":
                            self._planned_sl_by_pos.setdefault(pos_key_rep, float(repaired_sl))
                        actions_taken.append(f"WATCHER_REPAIRED_MISSING_SL:{sym}:{pos_side_rep}->{repaired_sl}({rep_source})")
                        logger.warning(
                            "WATCHER_REPAIRED_MISSING_SL symbol=%s side=%s repaired_sl_price=%s source=%s",
                            sym,
                            pos_side_rep,
                            repaired_sl,
                            rep_source,
                        )
                        if self.event_sink is not None:
                            try:
                                self.event_sink({
                                    "event": "WATCHER_REPAIRED_MISSING_SL",
                                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                                    "symbol": sym,
                                    "side": pos_side_rep,
                                    "repaired_sl_price": float(repaired_sl),
                                    "source": rep_source,
                                })
                            except Exception:
                                pass
                        has_sl = True

            if not (self.enable_breakeven_sl and qty > 0 and mark > 0):
                continue
            entry = float(pos.get("entry_price") or pos.get("entryPrice") or 0.0)
            if entry <= 0:
                continue
            is_long = "LONG" in side
            is_short = "SHORT" in side
            if not (is_long or is_short):
                continue
            pos_side = "LONG" if is_long else "SHORT"
            pos_key = (sym, pos_side)
            rounded_entry = round(entry, 6)

            fav_move_pct = (
                (mark - entry) / entry * 100.0
                if is_long
                else (entry - mark) / entry * 100.0
            )
            orphan_profit = sym in getattr(self, "_dual_lock_symbols", set()) and fav_move_pct > 0

            # Determine initial 1R risk distance for R-based BE & stepped trailing SL; recover dynamically if missing
            init_sl = self._planned_sl_by_pos.get(pos_key)
            if init_sl is None:
                # 1) Recover from active exchange STOP_MARKET order on the losing side of entry
                for sl_cand_ord in sym_orders:
                    raw_t_c = self._order_effective_type(sl_cand_ord)
                    if "STOP" not in raw_t_c or "PROFIT" in raw_t_c:
                        continue
                    ps_c = str(sl_cand_ord.get("positionSide") or "").upper()
                    if ps_c and ps_c != pos_side:
                        continue
                    info_c = sl_cand_ord.get("info") if isinstance(sl_cand_ord.get("info"), Mapping) else {}
                    for px_c in (
                        sl_cand_ord.get("stopPrice"),
                        sl_cand_ord.get("triggerPrice"),
                        info_c.get("stopPrice"),
                        info_c.get("triggerPrice"),
                        sl_cand_ord.get("price"),
                    ):
                        if px_c is None:
                            continue
                        try:
                            val_c = float(px_c)
                        except (TypeError, ValueError):
                            continue
                        if val_c > 0 and ((is_long and val_c < entry) or (is_short and val_c > entry)):
                            init_sl = val_c
                            self._planned_sl_by_pos[pos_key] = val_c
                            break
                    if init_sl is not None:
                        break
            if init_sl is None and self.trading_journal is not None and hasattr(self.trading_journal, "list_active_entries"):
                # 2) Recover from active trading_journal plan
                try:
                    j_ent = next(
                        (
                            e for e in self.trading_journal.list_active_entries()
                            if str(e.symbol or "").upper() == sym
                            and str(e.side or "").upper() == pos_side
                        ),
                        None,
                    )
                    j_init_sl = getattr(j_ent, "initial_sl", None) or getattr(j_ent, "sl_price", None)
                    if j_init_sl is not None and float(j_init_sl) > 0:
                        val_j = float(j_init_sl)
                        if (is_long and val_j < entry) or (is_short and val_j > entry):
                            init_sl = val_j
                            self._planned_sl_by_pos[pos_key] = val_j
                except Exception:
                    pass
            r_dist = abs(entry - init_sl) if (init_sl is not None and abs(entry - init_sl) > 1e-9) else 0.0
            current_r = (((mark - entry) if is_long else (entry - mark)) / r_dist) if r_dist > 0.0 else 0.0

            # Sync live fill / MFE / MAE into Auto-Journal without wiping LLM thesis fields
            if self.trading_journal is not None and hasattr(self.trading_journal, "sync_from_watcher"):
                try:
                    self.trading_journal.sync_from_watcher(
                        sym,
                        side=pos_side,
                        avg_fill_price=entry,
                        qty=qty,
                        mark_price=mark,
                        status="ACTIVE",
                    )
                except Exception:
                    pass

            # Track peak live contracts & auto-close dust tail (< min_live_notional_dust_vst, e.g. 0.1 AAVE = $9.44 < $25) after partial exit
            prev_peak_q = self._peak_qty_by_pos.get(pos_key, 0.0)
            if qty > prev_peak_q:
                self._peak_qty_by_pos[pos_key] = qty
            after_partial = (
                bool(pos.get("after_partial_exit"))
                or (pos_key in self._partial_tp_done)
                or (prev_peak_q > 0.0 and qty < prev_peak_q - 1e-9)
            )
            live_notional_vst = abs(qty) * mark
            if (
                self.min_live_notional_dust_vst > 0.0
                and after_partial
                and 0.0 < live_notional_vst < self.min_live_notional_dust_vst
                and not pending_close
            ):
                if self.dry_run:
                    actions_taken.append(
                        f"DUST_TAIL_AUTO_CLOSE:{sym}:{pos_side}:qty={qty}:notional={live_notional_vst:.2f}"
                    )
                else:
                    dust_dec = TradeDecision.model_validate({
                        "decision_id": f"prot-dust-{sym.lower()}-{uuid.uuid4().hex[:10]}",
                        "symbol": sym,
                        "action": f"CLOSE_{pos_side}",
                        "order_type": "MARKET",
                        "qty": qty,
                        "reason": f"DUST_TAIL_AUTO_CLOSE_{live_notional_vst:.2f}VST",
                    })
                    d_res = await asyncio.to_thread(
                        self.bridge.submit_decision,
                        dust_dec,
                        current_price=mark,
                        open_positions_count=len(positions),
                        position_qty=qty,
                        open_positions=positions,
                        open_orders=scoped_orders,
                        protective_close=True,
                    )
                    if d_res.status in ("SUBMITTED", "FILLED", "UNKNOWN"):
                        for rem_o in sym_orders:
                            o_ps = str(rem_o.get("positionSide") or "").upper()
                            if o_ps and o_ps != pos_side:
                                continue
                            if self._is_managed_order(rem_o) and rem_o.get("id"):
                                if rem_o.get("reduceOnly") is True or self._order_effective_type(rem_o) in (
                                    "STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TRAILING_STOP_MARKET", "TRIGGER_MARKET"
                                ):
                                    try:
                                        await asyncio.to_thread(cancel_vst_order_by_id, self.client, sym, str(rem_o["id"]))
                                    except Exception:
                                        pass
                        invalidate_vst_status_cache(self.client)
                        actions_taken.append(
                            f"DUST_TAIL_AUTO_CLOSE:{sym}:{pos_side}:qty={qty}:notional={live_notional_vst:.2f}"
                        )
                continue

            # Active -0.50R adverse drawdown wakeup alarm (mark-based so VST spread noise never false-triggers)
            if r_dist > 0.0 and current_r <= self.adverse_review_r_threshold:
                adv_key = f"{sym}:{pos_side}"
                last_adv = self._last_adverse_review_ts.get(adv_key, -1e9)
                if (now_ts - last_adv) >= self.adverse_review_cooldown_sec:
                    self._last_adverse_review_ts[adv_key] = now_ts
                    alm_adv = f"POSITION_ADVERSE_REVIEW:{sym}:{pos_side}:{current_r:.2f}R"
                    actions_taken.append(alm_adv)
                    self._active_alarm_latch[f"{adv_key}|ADV"] = (now_ts, alm_adv)
            else:
                self._active_alarm_latch.pop(f"{sym}:{pos_side}|ADV", None)

            # Optional Structural v3 EXIT_CAUTION_ONLY wake alarm when uPnL >= +0.50R aligns against position
            md_snap = self._market_data_cache.get(sym) if isinstance(self._market_data_cache, Mapping) else {}
            sv3_pos = (
                pos.get("structural_v3")
                or (md_snap.get("structural_v3") if isinstance(md_snap, Mapping) else None)
                or {}
            )
            xc_raw = str(
                pos.get("exit_caution")
                or (md_snap.get("exit_caution") if isinstance(md_snap, Mapping) else None)
                or (sv3_pos.get("exit_caution") if isinstance(sv3_pos, Mapping) else "")
                or "NONE"
            ).strip().upper()
            xc_against = (is_long and xc_raw in ("EXH_TOP", "S_DIV")) or (is_short and xc_raw in ("EXH_BOT", "B_DIV"))
            if r_dist > 0.0 and current_r >= self.exit_caution_min_r and xc_against:
                xc_key = f"{sym}:{pos_side}"
                last_xc = self._last_exit_caution_ts.get(xc_key, -1e9)
                if (now_ts - last_xc) >= self.exit_caution_cooldown_sec:
                    self._last_exit_caution_ts[xc_key] = now_ts
                    alm_xc = f"EXIT_CAUTION_REVIEW:{sym}:{pos_side}:{xc_raw}"
                    actions_taken.append(alm_xc)
                    self._active_alarm_latch[f"{xc_key}|XC"] = (now_ts, alm_xc)
            else:
                self._active_alarm_latch.pop(f"{sym}:{pos_side}|XC", None)

            # VST-aware 40% Partial TP at +0.85R & True Net-Positive BE+ (replaces premature +0.60R pseudo-BE)
            bid_px = md_snap.get("bid") if isinstance(md_snap, Mapping) else None
            ask_px = md_snap.get("ask") if isinstance(md_snap, Mapping) else None
            spec_be = self.venue_profile.get_spec(sym) if self.venue_profile is not None else None
            q_step_be = float(getattr(spec_be, "qty_step", 0.001) or 0.001)
            min_q_be = float(getattr(spec_be, "min_qty", 0.001) or 0.001)
            ptp_key = (sym, pos_side)
            vst_eval = evaluate_vst_aware_partial_tp_and_be(
                side=pos_side,
                entry_price=entry,
                initial_sl_price=init_sl,
                bid_price=bid_px,
                ask_price=ask_px,
                mark_price=mark,
                qty=qty,
                qty_step=q_step_be,
                min_qty=min_q_be,
                partial_tp_done=(self._partial_tp_done.get(ptp_key) == rounded_entry),
                be_moved=(self._be_moved_positions.get(pos_key) == rounded_entry),
            )
            if vst_eval.get("do_partial_tp") and float(vst_eval.get("close_qty") or 0.0) > 0:
                c_qty = float(vst_eval["close_qty"])
                rem_after_ptp = max(0.0, round(qty - c_qty, 8))
                # If 40% partial TP would leave a < $25 dust tail (e.g. 0.1 AAVE = $9.44), auto-close dust tail too
                auto_dust_fold = (
                    self.min_live_notional_dust_vst > 0.0
                    and 0.0 < (rem_after_ptp * mark) < self.min_live_notional_dust_vst
                )
                exec_close_qty = qty if auto_dust_fold else c_qty
                if self.dry_run:
                    self._partial_tp_done[ptp_key] = rounded_entry
                    actions_taken.append(
                        f"PARTIAL_TP_40PCT:{sym}:{pos_side}:qty={c_qty}:mfe_r={vst_eval['mfe_r']}:spr={vst_eval['live_spread_bps']}bp"
                    )
                    if auto_dust_fold:
                        actions_taken.append(
                            f"DUST_TAIL_AUTO_CLOSE:{sym}:{pos_side}:qty={rem_after_ptp}:notional={rem_after_ptp * mark:.2f}"
                        )
                        continue
                else:
                    p_dec = TradeDecision.model_validate({
                        "decision_id": f"prot-ptp40-{sym.lower()}-{uuid.uuid4().hex[:10]}",
                        "symbol": sym,
                        "action": f"CLOSE_{pos_side}",
                        "order_type": "MARKET",
                        "qty": exec_close_qty,
                        "reason": (
                            f"PARTIAL_TP_40PCT_PLUS_DUST_{vst_eval['mfe_r']:.2f}R"
                            if auto_dust_fold
                            else f"PARTIAL_TP_40PCT_{vst_eval['mfe_r']:.2f}R"
                        ),
                    })
                    p_res = await asyncio.to_thread(
                        self.bridge.submit_decision,
                        p_dec,
                        current_price=mark,
                        open_positions_count=len(positions),
                        position_qty=qty,
                        open_positions=positions,
                        open_orders=scoped_orders,
                        protective_close=True,
                    )
                    if p_res.status in ("SUBMITTED", "FILLED", "UNKNOWN"):
                        self._partial_tp_done[ptp_key] = rounded_entry
                        qty = max(0.0, round(qty - exec_close_qty, 8))
                        actions_taken.append(
                            f"PARTIAL_TP_40PCT:{sym}:{pos_side}:qty={c_qty}:mfe_r={vst_eval['mfe_r']}:spr={vst_eval['live_spread_bps']}bp"
                        )
                        if auto_dust_fold:
                            for rem_o in sym_orders:
                                o_ps = str(rem_o.get("positionSide") or "").upper()
                                if o_ps and o_ps != pos_side:
                                    continue
                                if self._is_managed_order(rem_o) and rem_o.get("id"):
                                    if rem_o.get("reduceOnly") is True or self._order_effective_type(rem_o) in (
                                        "STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TRAILING_STOP_MARKET", "TRIGGER_MARKET"
                                    ):
                                        try:
                                            await asyncio.to_thread(cancel_vst_order_by_id, self.client, sym, str(rem_o["id"]))
                                        except Exception:
                                            pass
                            invalidate_vst_status_cache(self.client)
                            actions_taken.append(
                                f"DUST_TAIL_AUTO_CLOSE:{sym}:{pos_side}:qty={rem_after_ptp}:notional={rem_after_ptp * mark:.2f}"
                            )
                            continue
                        if self.event_sink is not None:
                            try:
                                self.event_sink({
                                    "event": "PARTIAL_TP_40PCT",
                                    "symbol": sym,
                                    "side": pos_side,
                                    "close_qty": c_qty,
                                    "mfe_r": vst_eval["mfe_r"],
                                    "spread_bps": vst_eval["live_spread_bps"],
                                    "be_offset_bps": vst_eval["true_be_offset_bps"],
                                })
                            except Exception:
                                pass

            if r_dist > 0.0 and current_r >= 2.2:
                tier_level, lock_r, step_tag = 3, 1.4, "TRAILED_SL_R22"
            elif r_dist > 0.0 and current_r >= 1.50:
                tier_level, lock_r, step_tag = 2, 0.95, "TRAILED_SL_R15"
            elif r_dist > 0.0 and current_r >= 1.00:
                tier_level, lock_r, step_tag = 1, 0.45, "TRAILED_SL_R1"
            elif self.enable_breakeven_sl and r_dist > 0.0 and current_r >= self.breakeven_trigger_r:
                tier_level, lock_r, step_tag = 0, None, "BE_PLUS_MOVED"
            elif vst_eval.get("do_be_plus") and vst_eval.get("be_plus_price") is not None:
                tier_level, lock_r, step_tag = 0, None, "BE_PLUS_MOVED"
            elif r_dist <= 0.0 and (fav_move_pct >= self.breakeven_trigger_pct or orphan_profit) and vst_eval.get("do_be_plus"):
                tier_level, lock_r, step_tag = 0, None, "BE_PLUS_MOVED"
            else:
                continue

            if tier_level == 0 and self._be_moved_positions.get(pos_key) == rounded_entry:
                continue
            prev_tier = self._trailing_tier_by_pos.get(pos_key)
            if prev_tier is not None and prev_tier[0] == rounded_entry and prev_tier[1] >= tier_level:
                continue

            if lock_r is not None:
                raw_target_be = (entry + lock_r * r_dist) if is_long else (entry - lock_r * r_dist)
            elif vst_eval.get("be_plus_price") is not None:
                raw_target_be = float(vst_eval["be_plus_price"])
            elif r_dist > 0.0:
                # Mark-based +0.60R BE+ cost buffer: round-trip maker/taker fees + minimal profit lock, capped <= 0.35R
                fee_buf_px = entry * (self.breakeven_cost_buffer_bps / 10_000.0)
                min_r_buf_px = 0.08 * r_dist
                eff_buf_px = min(max(fee_buf_px, min_r_buf_px), 0.35 * r_dist)
                raw_target_be = (entry + eff_buf_px) if is_long else (entry - eff_buf_px)
            else:
                raw_target_be = (
                    entry * (1.0 + self.breakeven_offset_pct / 100.0)
                    if is_long
                    else entry * (1.0 - self.breakeven_offset_pct / 100.0)
                )
            target_be_sl = self._quantize_price(sym, raw_target_be, pos_side)
            # Ensure target stop stays strictly behind current mark price
            if (is_long and target_be_sl >= mark) or (is_short and target_be_sl <= mark):
                continue

            managed_sl_orders = [
                o
                for o in sym_orders
                if self._is_managed_order(o)
                and "STOP" in self._order_effective_type(o)
                and "PROFIT" not in self._order_effective_type(o)
                and (
                    not str(o.get("positionSide") or "").strip()
                    or str(o.get("positionSide") or "").upper() == pos_side
                )
            ]
            has_unmanaged_sl = any(
                "STOP" in self._order_effective_type(o)
                and "PROFIT" not in self._order_effective_type(o)
                and not self._is_managed_order(o)
                and (
                    not str(o.get("positionSide") or "").strip()
                    or str(o.get("positionSide") or "").upper() == pos_side
                )
                for o in sym_orders
            )
            # If foreign/unmanaged SL exists without any managed SL, do not overwrite foreign orders
            if has_unmanaged_sl and not managed_sl_orders:
                continue

            # If a qe-be-* SL order already exists on exchange for BE tier, mark idempotent and skip
            if tier_level == 0 and any(
                str(
                    sl_ord.get("clientOrderId")
                    or (sl_ord.get("info") or {}).get("clientOrderId")
                    or (sl_ord.get("info") or {}).get("clientOrderID")
                    or ""
                )
                .strip()
                .startswith("qe-be-")
                for sl_ord in managed_sl_orders
            ):
                self._be_moved_positions[pos_key] = rounded_entry
                self._trailing_tier_by_pos[pos_key] = (rounded_entry, 0)
                continue

            old_sl_id: str | None = None
            existing_sl_price: float | None = None
            for sl_ord in managed_sl_orders:
                ord_info = sl_ord.get("info") if isinstance(sl_ord.get("info"), Mapping) else {}
                p_val = None
                for cand in (
                    sl_ord.get("stopPrice"),
                    sl_ord.get("triggerPrice"),
                    ord_info.get("stopPrice"),
                    ord_info.get("triggerPrice"),
                    sl_ord.get("price"),
                ):
                    if cand is None:
                        continue
                    try:
                        parsed = float(cand)
                    except (TypeError, ValueError):
                        continue
                    if parsed > 0:
                        p_val = parsed
                        break
                if p_val is None:
                    continue
                if existing_sl_price is None or (
                    (is_long and p_val > existing_sl_price)
                    or (is_short and p_val < existing_sl_price)
                ):
                    existing_sl_price = p_val
                    old_sl_id = str(sl_ord["id"]) if sl_ord.get("id") is not None else None

            tick = float(get_symbol_tick_size(sym, client=self.client))
            # Never loosen or churn within 0.5*tick of existing protective SL
            if existing_sl_price is not None:
                if is_long and target_be_sl <= existing_sl_price + tick * 0.5:
                    if existing_sl_price >= entry:
                        self._be_moved_positions[pos_key] = rounded_entry
                    continue
                if is_short and target_be_sl >= existing_sl_price - tick * 0.5:
                    if existing_sl_price <= entry:
                        self._be_moved_positions[pos_key] = rounded_entry
                    continue

            if self.dry_run:
                self._trailing_tier_by_pos[pos_key] = (rounded_entry, tier_level)
                dry_tag = "DRY_WOULD_MOVE_BE_SL" if tier_level == 0 else f"DRY_{step_tag}"
                actions_taken.append(f"{dry_tag}:{sym}->{target_be_sl}")
                if self.trading_journal is not None and hasattr(self.trading_journal, "sync_from_watcher"):
                    try:
                        self.trading_journal.sync_from_watcher(
                            sym, side=pos_side, live_sl=target_be_sl, mark_price=mark, status="ACTIVE",
                        )
                    except Exception:
                        pass
            else:
                await asyncio.to_thread(
                    move_vst_stop_loss,
                    self.client,
                    symbol=sym,
                    position_side=pos_side,
                    contracts=qty,
                    new_stop_price=target_be_sl,
                    old_order_id=old_sl_id,
                    old_order_ids=[str(o["id"]) for o in managed_sl_orders if o.get("id")],
                    decision_id=f"{int(now_ts)}",
                )
                self._be_moved_positions[pos_key] = rounded_entry
                self._trailing_tier_by_pos[pos_key] = (rounded_entry, tier_level)
                actions_taken.append(f"{step_tag}:{sym}->{target_be_sl}")
                if self.trading_journal is not None and hasattr(self.trading_journal, "sync_from_watcher"):
                    try:
                        self.trading_journal.sync_from_watcher(
                            sym, side=pos_side, live_sl=target_be_sl, mark_price=mark, status="ACTIVE",
                        )
                    except Exception:
                        pass

        # Refresh active_watcher_alarms latch (45s visibility window so director snapshot polling never misses 1-tick alarms)
        for lk, (l_ts, _l_msg) in list(self._active_alarm_latch.items()):
            if (now_ts - l_ts) > 45.0:
                self._active_alarm_latch.pop(lk, None)
        self.active_watcher_alarms = [msg for (_ts, msg) in self._active_alarm_latch.values()]

        remaining_orders_list = [
            o
            for o in managed_orders
            if o not in reduce_only_orphans and str(o.get("id") or "") not in expired_limit_ids
        ]
        if not self.dry_run and self.order_fsm is not None:
            try:
                rec_events = self.order_fsm.reconcile_with_exchange(
                    positions,
                    remaining_orders_list,
                    sorted(self.allowed_symbols),
                    **({'allow_hedge': True} if self.allow_hedge else {}),
                )
                for ev in rec_events:
                    if ev.get("expired_thesis") and self.thesis_store is not None and hasattr(
                        self.thesis_store, "mark_expired_by_symbol"
                    ):
                        self.thesis_store.mark_expired_by_symbol(
                            ev["symbol"],
                            thesis_id=ev.get("thesis_id"),
                            new_state="EXPIRED",
                        )
                    elif ev.get("closed_position") and self.thesis_store is not None and hasattr(
                        self.thesis_store, "mark_expired_by_symbol"
                    ):
                        self.thesis_store.mark_expired_by_symbol(
                            ev["symbol"],
                            thesis_id=ev.get("thesis_id"),
                            new_state="CLOSED",
                        )
            except Exception as exc:
                logger.warning("OrderThesisFSMStore reconciliation skipped: %s", exc)

        remaining_managed_orders = max(
            0, len(managed_orders) - len(reduce_only_orphans) - len(expired_limit_ids)
        )
        if len(positions) > 0 or remaining_managed_orders > 0:
            self.last_mode = "ACTIVE"
            self.next_sleep_sec = self.interval_sec
        else:
            self.last_mode = "IDLE"
            self.next_sleep_sec = self.idle_interval_sec

        if self.lock_ddn_controller is not None:
            remaining_orders = [o for o in all_orders if str(o.get("id") or "") not in expired_limit_ids
                                and o not in reduce_only_orphans]
            ddn = await self._check_lock_ddn(dict(status, market_data=self._market_data_cache), positions, remaining_orders)
            actions_taken.extend(ddn["actions"])
        else:
            ddn = {}

        return {
            "market_lag_ms": ddn.get("market_lag_ms", {}),
            "dry_run": self.dry_run,
            "allowed_symbols": sorted(self.allowed_symbols),
            "open_positions": len(positions),
            "open_orders": len(managed_orders),
            "ignored_foreign_positions": ignored_foreign_positions,
            "ignored_foreign_orders": ignored_foreign_orders,
            "feed_stale": feed_stale,
            "watcher_mode": self.last_mode,
            "next_sleep_sec": self.next_sleep_sec,
            "actions": actions_taken,
        }


__all__ = ["PositionProtectionWatcher"]


def _event_timestamp(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _coerce_mapping(value: Any) -> dict[str, Any]:
    """Safely normalize a Mapping or JSON-encoded object string into a plain dict."""
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            except Exception:
                return {}
    return {}


def _coerce_row_list(payload: Any) -> list[dict[str, Any]]:
    """Safely normalize JSON string / envelope dict / list of rows into list[dict]."""
    if payload is None or payload == "" or payload == {}:
        return []
    if isinstance(payload, str):
        s = payload.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except Exception:
            return []
        return _coerce_row_list(parsed)
    if isinstance(payload, Mapping):
        for env_key in ("data", "income", "incomes", "incomeList", "fills", "trades", "list", "rows"):
            if env_key in payload and payload[env_key] is not payload:
                inner = payload[env_key]
                if inner is None or inner == "" or inner == {}:
                    return []
                return _coerce_row_list(inner)
        record_keys = {"id", "tranId", "tradeId", "incomeType", "order", "orderId", "amount", "income", "timestamp", "time"}
        if any(k in payload for k in record_keys):
            return [dict(payload)]
        return []
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        out: list[dict[str, Any]] = []
        for item in payload:
            if isinstance(item, Mapping):
                out.append(dict(item))
            elif isinstance(item, str):
                coerced = _coerce_mapping(item)
                if coerced:
                    out.append(coerced)
        return out
    return []


def reconcile_fills_by_cursor(lock_ledger, order_ledger, symbol, fills, income_rows,
                              avg_entry_by_side, ensure_primary_notional_vst=None, *, order_fsm=None, session_start_ms=0,
                              on_close_callback=None):
    """Reconcile valid rows independently. Persist unresolved identities for replay."""
    fills_applied = funding_applied = quarantined = newly_quarantined = 0
    raw_fills = _coerce_row_list(fills)
    clean_income_rows = _coerce_row_list(income_rows)
    sanitized_fills: list[dict[str, Any]] = []
    for raw_f in raw_fills:
        f_copy = dict(raw_f)
        f_copy["info"] = _coerce_mapping(f_copy.get("info"))
        if isinstance(f_copy.get("fee"), str):
            f_copy["fee"] = _coerce_mapping(f_copy.get("fee"))
        sanitized_fills.append(f_copy)
    normalized = [normalize_vst_trade_fill(f_item) for f_item in sanitized_fills]
    with lock_ledger.transaction() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS lock_fill_quarantine (
          event_uid TEXT PRIMARY KEY, symbol TEXT, order_id TEXT, ts_ms INTEGER, reason TEXT)""")
    def quarantine(uid, order_id, ts, reason):
        with lock_ledger.transaction() as conn:
            new = conn.execute("INSERT OR IGNORE INTO lock_fill_quarantine VALUES (?,?,?,?,?)",
                               (uid, symbol, order_id, ts, reason)).rowcount
        if new:
            logger.warning("Quarantined reconciliation row for %s (%s)", symbol, reason)
        return new

    income_by_order: dict[str, float] = {}
    seen_income_ids: set[str] = set()
    qty_by_order: dict[str, float] = {}
    sym_u = str(symbol or "").strip().upper()
    for row in clean_income_rows:
        info = _coerce_mapping(row.get("info"))
        row_sym = str(row.get("symbol") or info.get("symbol") or "").strip().upper().replace("/", "").split(":")[0]
        if row_sym and sym_u and row_sym != sym_u:
            continue
        kind = row.get("incomeType") or info.get("incomeType")
        oid = str(row.get("orderId") or info.get("orderId") or "")
        if kind == "REALIZED_PNL" and oid:
            inc_id = str(row.get("tranId") or row.get("id") or info.get("tranId") or info.get("id") or "").strip()
            if inc_id:
                if inc_id in seen_income_ids:
                    continue
                seen_income_ids.add(inc_id)
            try:
                inc_val = float(row.get("income", info.get("income", 0)) or 0.0)
            except (TypeError, ValueError):
                continue
            income_by_order[oid] = income_by_order.get(oid, 0.0) + inc_val
    for fill in normalized:
        oid = str(fill.get("order") or "")
        qty_by_order[oid] = qty_by_order.get(oid, 0.0) + float(fill.get("amount") or 0)
    for fill in sorted(normalized, key=lambda f: _event_timestamp(f["timestamp"])):
        ts = _event_timestamp(fill["timestamp"])
        if 0 < ts < session_start_ms:
            continue
        info = _coerce_mapping(fill.get("info"))
        order_id = fill["order"] or ""
        uid = f"fill:{symbol}:{fill['id']}"
        if fill["id"] is None:
            import hashlib
            material = repr((order_id, fill["timestamp"], fill["side"], fill["amount"], fill["price"]))
            uid += ":" + hashlib.sha256(material.encode()).hexdigest()
        side = str(info.get("positionSide") or fill.get("positionSide") or "").upper()
        with lock_ledger.transaction() as conn:
            order = conn.execute("SELECT decision_id,action FROM orders WHERE symbol=? AND exchange_order_id=?",
                                 (symbol,order_id)).fetchone() if order_id else None
        if side not in ("LONG", "SHORT") and order:
            side = order["action"].rsplit("_", 1)[-1]
        if side not in ("LONG", "SHORT") and order_fsm is not None and order_id:
            sides = [leg for leg in ("LONG", "SHORT") if
                     str((order_fsm.get_record(symbol, leg) or {}).get("entry_order_id") or "") == order_id]
            if len(sides) == 1:
                side = sides[0]
        decision_id = order["decision_id"] if order else str(fill.get("decision_id") or uid)
        try:
            if ts <= 0:
                raise ValueError("INVALID_FILL_TIMESTAMP")
            raw_qty = fill.get("amount")
            if raw_qty in (None, ""):
                raw_qty = info.get("executedQty") or info.get("qty") or info.get("cumQty")
            raw_price = fill.get("price")
            if raw_price in (None, ""):
                raw_price = info.get("avgPrice") or info.get("price")
            qty, price = float(raw_qty), float(raw_price)
            closed_at = datetime.fromtimestamp(ts / 1000, timezone.utc).isoformat()
            wire_side = fill["side"]
            if not wire_side and order and order["action"] in ("OPEN_LONG", "OPEN_SHORT", "CLOSE_LONG", "CLOSE_SHORT"):
                wire_side = "buy" if order["action"] in ("OPEN_LONG", "CLOSE_SHORT") else "sell"
            if fill["id"] is None or side not in ("LONG", "SHORT") or wire_side not in ("buy", "sell"):
                raise ValueError("AMBIGUOUS_FILL_IDENTITY")
            close = wire_side == ("sell" if side == "LONG" else "buy")
            expected_action = ("CLOSE_" if close else "OPEN_") + side
            if order and order["action"] != expected_action:
                raise ValueError("INCONSISTENT_ORDER_SIDE")
            fee_info = _coerce_mapping(fill.get("fee"))
            fee_raw = fee_info.get("cost") if fee_info else None
            if fee_raw in (None, ""):
                fee_raw = info.get("commission")
            # BingX VST sandbox fills frequently omit commission/fee; default safely to 0.0 instead of quarantining
            fee = abs(float(fee_raw)) if fee_raw not in (None, "") else 0.0
            gross_raw = info.get("realizedPNL")
            if gross_raw in (None, ""):
                gross_raw = info.get("realizedPnl")
            if order_id in income_by_order and qty_by_order.get(order_id, 0) > 0:
                gross_raw = income_by_order[order_id] * qty / qty_by_order[order_id]
            entry = avg_entry_by_side.get(side)
            if close and (entry is None or not math.isfinite(float(entry)) or float(entry) <= 0):
                # Fallback to latest OPEN order price for (symbol, side) in orders ledger before giving up
                try:
                    with lock_ledger.transaction() as conn:
                        open_row = conn.execute(
                            "SELECT entry_price FROM orders WHERE symbol=? AND action=? AND entry_price IS NOT NULL ORDER BY rowid DESC LIMIT 1",
                            (symbol, f"OPEN_{side}"),
                        ).fetchone()
                    if open_row and open_row[0] and float(open_row[0]) > 0:
                        entry = float(open_row[0])
                except Exception:
                    pass
            if close and gross_raw in (None, ""):
                if entry is None or not math.isfinite(float(entry)) or float(entry) <= 0:
                    entry = price
                    gross_raw = 0.0
                else:
                    gross_raw = None
            fill_realized_raw = info.get("realizedPNL")
            if fill_realized_raw in (None, ""):
                fill_realized_raw = info.get("realizedPnl")
            gross = float(gross_raw) if close and gross_raw is not None else (
                (price-float(entry))*qty*(1 if side=="LONG" else -1) if close else 0.)
            if close and entry is not None and math.isfinite(float(entry)) and float(entry) > 0:
                expected_gross = (price - float(entry)) * qty * (1 if side == "LONG" else -1)
                # Guard against BingX realizedPNL already net-of-fee or multi-trade inflated income_by_order
                if fee > 0 and abs(gross - (expected_gross - fee)) <= max(0.15, 0.05 * abs(expected_gross - fee)):
                    gross = expected_gross
                elif abs(gross - expected_gross) > max(1.5, 0.25 * abs(expected_gross)):
                    logger.warning(
                        "Sanity-corrected inflated realized PnL for %s %s oid=%s: raw=%.4f expected=%.4f -> %.4f",
                        symbol, side, order_id, gross, expected_gross, expected_gross,
                    )
                    gross = expected_gross
            if min(qty, price, ts) <= 0 or not all(math.isfinite(v) for v in (qty,price,fee,gross)):
                raise ValueError("INVALID_FILL_METRICS")
        except (ValueError, TypeError, OverflowError, OSError) as exc:
            quarantined += 1
            reason = str(exc)
            if reason not in {"INVALID_FILL_TIMESTAMP", "AMBIGUOUS_FILL_IDENTITY", "INCONSISTENT_ORDER_SIDE",
                              "MISSING_FILL_FEE", "MISSING_FILL_ENTRY_PRICE", "INVALID_FILL_METRICS"}:
                reason = "INVALID_FILL_METRICS"
            newly_quarantined += quarantine(uid, order_id, ts, reason)
            continue
        lock_ledger.ensure_lock_group(symbol,side,ensure_primary_notional_vst or 0,ts)
        raw_otype = str(info.get("type") or fill.get("type") or "").upper()
        if not close:
            close_reason = "ENTRY_FEE"
        elif "TAKE_PROFIT" in raw_otype:
            close_reason = "TP_HIT"
        elif "STOP" in raw_otype:
            close_reason = "SL_HIT"
        elif "TSTOP" in str(decision_id).upper() or "TIME_STOP" in str(decision_id).upper():
            close_reason = "TIME_STOP"
        elif order and str(order["action"] or "").startswith("CLOSE_"):
            close_reason = "MANUAL_CLOSE"
        elif gross > 0:
            close_reason = "TP_HIT"
        elif gross < 0:
            close_reason = "SL_HIT"
        else:
            close_reason = "RECONCILED_FLAT"
        realized_net = round(gross - fee, 6) if close else round(-fee, 6)
        record = dict(trade_id=uid, decision_id=decision_id, symbol=symbol, side=side,
                      exit_order_id=str(fill.get("order") or ""), entry_price=entry, exit_price=price, qty=qty,
                      gross_pnl_vst=gross, fees_vst=fee, funding_vst=0., realized_net_pnl_vst=realized_net,
                      exit_reason=close_reason, closed_at_utc=closed_at)
        if close:
            logger.info("Reconciled closed fill %s %s close_reason=%s realized_pnl_vst=%.4f", symbol, side, close_reason, realized_net)
        applied_now = lock_ledger.record_cashflow_idempotent(uid,symbol,"FILL_CLOSE" if close else "FILL_OPEN",
            ts,side,qty,price,gross,fee,order_id=str(fill.get("order") or ""),
            is_losing_leg_trim=bool(fill.get("is_losing_leg_trim")),closed_trade=record)
        fills_applied += applied_now
        if close and applied_now > 0 and on_close_callback is not None:
            try:
                on_close_callback(record)
            except Exception:
                pass
        with lock_ledger.transaction() as conn:
            conn.execute("DELETE FROM lock_fill_quarantine WHERE event_uid=?", (uid,))
    for row in clean_income_rows:
        info = _coerce_mapping(row.get("info"))
        inc_type = row.get("incomeType") or info.get("incomeType")
        if inc_type != "FUNDING_FEE":
            continue
        tid = row.get("tranId") or row.get("id") or info.get("tranId") or info.get("id")
        ts = _event_timestamp(row.get("time") or row.get("timestamp") or info.get("time") or info.get("timestamp"))
        if 0 < ts < session_start_ms:
            continue
        pos_side_val = row.get("positionSide") or info.get("positionSide")
        uid = f"fund:{symbol}:{tid}"
        if not tid:
            uid += f":{ts}:{pos_side_val}"
        try:
            raw_inc = row.get("income") if row.get("income") is not None else info.get("income")
            amount = float(raw_inc)
            if not tid or ts <= 0 or not math.isfinite(amount):
                raise ValueError("INVALID_FUNDING")
            closed_at = datetime.fromtimestamp(ts / 1000, timezone.utc).isoformat()
        except (KeyError, ValueError, TypeError, OverflowError, OSError):
            quarantined += 1
            newly_quarantined += quarantine(uid, "", ts, "INVALID_FUNDING")
            continue
        lock_ledger.ensure_lock_group(symbol, "LONG", ensure_primary_notional_vst or 0, ts)
        record = dict(trade_id=uid, decision_id=uid,symbol=symbol,side=str(pos_side_val or "BOTH"),
            gross_pnl_vst=0.,fees_vst=0.,funding_vst=amount,realized_net_pnl_vst=amount,
            exit_reason="FUNDING_FEE",closed_at_utc=closed_at)
        funding_applied += lock_ledger.record_cashflow_idempotent(uid,symbol,"FUNDING_FEE",ts,
            funding_signed_vst=amount,closed_trade=record)
        with lock_ledger.transaction() as conn:
            conn.execute("DELETE FROM lock_fill_quarantine WHERE event_uid=?", (uid,))
    group = lock_ledger.get_lock_group(symbol) or {}
    return dict(fills_applied=fills_applied, funding_applied=funding_applied,
                quarantined_fills_count=quarantined, new_quarantined_fills_count=newly_quarantined,
                last_reconciled_ts_ms=group.get("last_reconciled_ts_ms",0))


def evaluate_vpin_passive_guard(
    vpin_pct: float | None,
    *,
    threshold_pct: float = 85.0,
    base_post_only_offset_bps: float = 2.0,
    toxic_offset_mult: float = 2.5,
) -> dict[str, Any]:
    """DR v2 Section 3.1: At VPIN >= 85% (H), block passive counter-trend averaging and widen PostOnly offset."""
    val = float(vpin_pct) if vpin_pct is not None and math.isfinite(float(vpin_pct)) else 0.0
    high_toxicity = val >= float(threshold_pct)
    return {
        "vpin_pct": round(val, 2),
        "high_toxicity": high_toxicity,
        "block_passive_averaging": high_toxicity,
        "post_only_offset_bps": round(
            float(base_post_only_offset_bps) * (float(toxic_offset_mult) if high_toxicity else 1.0),
            4,
        ),
    }


def check_monotonic_sl_update(
    side: str,
    live_sl: float | None,
    requested_sl: float,
    *,
    tick_size: float = 0.01,
    atr_15m_px: float = 0.0,
) -> tuple[bool, str]:
    """Enforce strict Monotonic SL Tightening Invariant.

    Returns (allowed, code):
      - (False, "REJECT_MONOTONIC_SL_VIOLATION") if requested_sl widens risk vs live_sl
      - (False, "NOOP_ALREADY_MORE_PROTECTIVE") if live_sl is already within min_step
      - (True, "OK") if requested_sl strictly tightens by >= min_step
    """
    if live_sl is None or float(live_sl) <= 0:
        return True, "OK"
    s_u = str(side or "").strip().upper()
    live = float(live_sl)
    req = float(requested_sl)
    min_step = max(2.0 * max(float(tick_size), 1e-8), 0.15 * max(float(atr_15m_px), 0.0))
    if "LONG" in s_u:
        if req < live - 1e-9:
            return False, "REJECT_MONOTONIC_SL_VIOLATION"
        if req < live + min_step - 1e-9:
            return False, "NOOP_ALREADY_MORE_PROTECTIVE"
        return True, "OK"
    if "SHORT" in s_u:
        if req > live + 1e-9:
            return False, "REJECT_MONOTONIC_SL_VIOLATION"
        if req > live - min_step + 1e-9:
            return False, "NOOP_ALREADY_MORE_PROTECTIVE"
        return True, "OK"
    return False, "INVALID_SIDE"


def compute_3stage_ratchet_plan(
    *,
    side: str,
    entry_price: float,
    initial_sl: float,
    live_sl: float,
    mark_price: float,
    peak_mfe_r: float,
    partial_done: bool,
    atr_15m_bps: float = 40.0,
    spread_bps: float = 20.0,
    cost_buffer_bps: float = 12.0,
    tick_size: float = 0.01,
) -> dict[str, Any]:
    """DeepResearch 3-Stage Net-Zero Partial TP + Hybrid Chandelier Ratchet.

    - Stage A (peak_mfe >= +0.80R, pre-partial): tighten SL to max(entry - 0.45R, peak_mfe_px - max(2.4*ATR15m, 1.8*spread)).
    - Stage B (uR >= +1.0R, partial not done): trigger PARTIAL_TP_35_R1 (35% reduce) and move runner SL to entry -/+ 0.20R.
    - Stage C (partial_done & peak_mfe > +1.0R): SL = max_protective(StepFloor, Chandelier).
    """
    is_long = "LONG" in str(side or "").upper()
    entry = float(entry_price)
    r_dist = abs(entry - float(initial_sl))
    if entry <= 0 or r_dist <= 1e-9:
        return {"stage": "NONE", "action": "HOLD", "new_sl": None, "partial_tp_pct": 0.0}

    u_r = ((float(mark_price) - entry) / r_dist) if is_long else ((entry - float(mark_price)) / r_dist)
    eff_peak_r = max(float(peak_mfe_r), u_r)
    peak_px = (entry + eff_peak_r * r_dist) if is_long else (entry - eff_peak_r * r_dist)
    atr_px = entry * max(0.0, float(atr_15m_bps)) / 10_000.0
    spr_px = entry * max(0.0, float(spread_bps)) / 10_000.0
    cost_px = entry * max(0.0, float(cost_buffer_bps)) / 10_000.0

    stage = "NONE"
    action = "HOLD"
    partial_pct = 0.0
    target_sl: float | None = None

    if not partial_done and u_r >= 1.0:
        stage = "STAGE_B"
        action = "PARTIAL_TP_35_R1"
        partial_pct = 0.35
        target_sl = (entry - 0.20 * r_dist) if is_long else (entry + 0.20 * r_dist)
    elif not partial_done and eff_peak_r >= 0.80:
        stage = "STAGE_A"
        action = "TIGHTEN_SL_STAGE_A"
        buf = max(2.4 * atr_px, 1.8 * spr_px)
        if is_long:
            target_sl = max(entry - 0.45 * r_dist, peak_px - buf)
        else:
            target_sl = min(entry + 0.45 * r_dist, peak_px + buf)
    elif partial_done and eff_peak_r > 1.0:
        stage = "STAGE_C"
        action = "CHANDELIER_RATCHET"
        k_mult = 1.65 if eff_peak_r >= 1.85 else 2.25
        chan_buf = max(k_mult * atr_px, 1.7 * spr_px)
        chand_sl = (peak_px - chan_buf) if is_long else (peak_px + chan_buf)
        if eff_peak_r >= 2.30:
            step_sl = (entry + 1.25 * r_dist) if is_long else (entry - 1.25 * r_dist)
        elif eff_peak_r >= 1.85:
            step_sl = (entry + 0.70 * r_dist) if is_long else (entry - 0.70 * r_dist)
        elif eff_peak_r >= 1.40:
            step_sl = (entry + cost_px) if is_long else (entry - cost_px)
        else:
            step_sl = (entry - 0.20 * r_dist) if is_long else (entry + 0.20 * r_dist)
        target_sl = max(step_sl, chand_sl) if is_long else min(step_sl, chand_sl)

    if target_sl is None:
        return {"stage": stage, "action": action, "new_sl": None, "partial_tp_pct": partial_pct, "u_r": round(u_r, 3)}

    # Keep SL strictly behind mark price
    if is_long and target_sl >= float(mark_price):
        target_sl = float(mark_price) - max(2.0 * tick_size, spr_px)
    elif (not is_long) and target_sl <= float(mark_price):
        target_sl = float(mark_price) + max(2.0 * tick_size, spr_px)

    allowed, mono_code = check_monotonic_sl_update(
        side, live_sl, target_sl, tick_size=tick_size, atr_15m_px=atr_px
    )
    return {
        "stage": stage,
        "action": action if (allowed or partial_pct > 0) else mono_code,
        "new_sl": round(target_sl, 8) if allowed else None,
        "monotonic_code": mono_code,
        "partial_tp_pct": partial_pct,
        "u_r": round(u_r, 3),
        "peak_mfe_r": round(eff_peak_r, 3),
    }


def evaluate_thesis_decay_alarms(
    *,
    symbol: str,
    side: str,
    entry_price: float,
    initial_sl: float,
    mark_price: float,
    mfe_r: float,
    age_minutes: float,
    age_since_peak_mfe_min: float = 0.0,
    atr_15m_bps: float = 40.0,
    spread_bps: float = 20.0,
    btc_15m_bps: float = 0.0,
    beta_to_btc: float = 1.0,
    closed_15m_close: float | None = None,
    invalidation_price: float | None = None,
    cvd5: float | None = None,
) -> list[dict[str, Any]]:
    """Compute the 4 deterministic Thesis-Decay Alarms (`ALMQ`)."""
    sym_u = str(symbol or "").strip().upper()
    is_long = "LONG" in str(side or "").upper()
    r_dist = abs(float(entry_price) - float(initial_sl))
    if r_dist <= 1e-9 or float(entry_price) <= 0:
        return []
    u_r = ((float(mark_price) - float(entry_price)) / r_dist) if is_long else ((float(entry_price) - float(mark_price)) / r_dist)
    alarms: list[dict[str, Any]] = []

    # 1) TIME_STOP_WARN / TIME_STOP_AUTOCLOSE
    if sym_u == "BTCUSDT":
        ts_warn_min = 210.0
    elif sym_u in ("ETHUSDT", "BNBUSDT"):
        ts_warn_min = 180.0
    else:
        ts_warn_min = 150.0
    if float(age_minutes) >= ts_warn_min + 30.0 and float(mfe_r) < 0.35 and u_r < 0.05:
        alarms.append({"code": "TIME_STOP_AUTOCLOSE", "symbol": sym_u, "age_min": round(age_minutes, 1), "u_r": round(u_r, 2)})
    elif float(age_minutes) >= ts_warn_min and float(mfe_r) < 0.35 and u_r < 0.05:
        alarms.append({"code": "TIME_STOP_WARN", "symbol": sym_u, "age_min": round(age_minutes, 1), "u_r": round(u_r, 2)})

    # 2) MFE_STALL
    if float(mfe_r) >= 0.80 and float(age_since_peak_mfe_min) >= 60.0 and (0.20 < u_r < 0.55 * float(mfe_r)):
        tight_dist = float(mark_price) * max(1.4 * max(atr_15m_bps, 0.0), 1.7 * max(spread_bps, 0.0)) / 10_000.0
        rec_sl = (float(mark_price) - tight_dist) if is_long else (float(mark_price) + tight_dist)
        alarms.append({"code": "MFE_STALL", "symbol": sym_u, "mfe_r": round(mfe_r, 2), "u_r": round(u_r, 2), "recommended_sl": round(rec_sl, 6)})

    # 3) BTC_BOS_AGAINST (altcoin adverse BTC break)
    if sym_u != "BTCUSDT" and u_r <= -0.55:
        adverse_btc = (-float(btc_15m_bps)) if is_long else float(btc_15m_bps)
        thresh_bps = max(20.0, min(32.0, 24.0 / max(float(beta_to_btc), 0.5)))
        if adverse_btc >= thresh_bps:
            alarms.append({"code": "BTC_BOS_AGAINST", "symbol": sym_u, "btc_15m_bps": round(btc_15m_bps, 1), "u_r": round(u_r, 2)})

    # 4) INV_BREACHED / CVD_FLIP_AGAINST
    if closed_15m_close is not None and invalidation_price is not None and float(invalidation_price) > 0:
        breached = (float(closed_15m_close) < float(invalidation_price)) if is_long else (float(closed_15m_close) > float(invalidation_price))
        if breached:
            alarms.append({"code": "INV_BREACHED", "symbol": sym_u, "close_15m": float(closed_15m_close), "invalidation_price": float(invalidation_price)})
    if cvd5 is not None and u_r <= -0.45:
        adverse_cvd = (-float(cvd5)) if is_long else float(cvd5)
        if adverse_cvd >= 0.45:
            alarms.append({"code": "CVD_FLIP_AGAINST", "symbol": sym_u, "cvd5": round(float(cvd5), 2), "u_r": round(u_r, 2)})

    return alarms
