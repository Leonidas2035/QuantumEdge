"""DDN execution/safety decision engine."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from quantum_edge_core.lock_bot.ddn.config import (
    DDNConfig,
    DDNProfile,
)


@dataclass
class DDNIntent:
    action: str
    qty_hint: Optional[float] = None
    target: Optional[float] = None
    band_low: Optional[float] = None
    band_high: Optional[float] = None
    profile: Optional[str] = None
    expected_edge_bps: Optional[float] = None
    reason: Optional[str] = None
    urgency: Optional[str] = None


@dataclass
class DDNMarketSnapshot:
    mark_price: Optional[float]
    vwap_d: Optional[float]
    bands: Dict[str, Optional[float]]
    funding_rate: Optional[float]
    volatility_bps: Optional[float]
    market_lag_ms: Optional[int]


@dataclass
class DDNPositionSnapshot:
    long_qty: Optional[float]
    short_qty: Optional[float]
    margin_usage: Optional[float]
    distance_to_liq_bps: Optional[float]
    account_lag_ms: Optional[int]

    def net_delta(self) -> float:
        return (self.long_qty or 0.0) - (self.short_qty or 0.0)


@dataclass
class DDNContext:
    intent: DDNIntent
    market: DDNMarketSnapshot
    position: DDNPositionSnapshot
    profile: DDNProfile
    max_band_abs: float


@dataclass
class OrderPlan:
    side: str
    reduce_only: bool
    qty: float
    type: str
    limit_price: Optional[float]
    time_in_force: Optional[str]
    expected_cost_bps: float


@dataclass
class DDNDecision:
    verdict: str
    recommended_step_qty: Optional[float]
    order_plans: List[OrderPlan]
    reasons: List[str]
    expected_cost_bps: float
    adjusted_target: Optional[float] = None
    adjusted_band_low: Optional[float] = None
    adjusted_band_high: Optional[float] = None
    state_version_bump: bool = False


class DDNEngine:
    def __init__(self, cfg: DDNConfig) -> None:
        self._cfg = cfg
        self._action_ts: Deque[int] = deque()
        self._last_reject_ms: Optional[int] = None
        # Price Velocity Guard state
        self._last_price: Optional[float] = None
        self._last_price_ts_ms: Optional[int] = None

    def evaluate(self, ctx: DDNContext, now_ms: Optional[int] = None) -> DDNDecision:
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        intent = ctx.intent
        reasons: List[str] = []

        # ── Price Velocity Guard (Flash Crash Reflex) ────────────────
        mark = ctx.market.mark_price
        if mark and mark > 0:
            if (
                self._last_price is not None
                and self._last_price > 0
                and self._last_price_ts_ms is not None
            ):
                time_delta_s = (now_ms - self._last_price_ts_ms) / 1000.0
                if time_delta_s > 0:
                    velocity_bps = (
                        (abs(mark - self._last_price) / self._last_price)
                        * 10000.0
                        / time_delta_s
                    )
                    if velocity_bps > self._cfg.max_velocity_bps_per_sec:
                        self._last_price = mark
                        self._last_price_ts_ms = now_ms
                        return self._reject(
                            now_ms,
                            [
                                f"FLASH_CRASH_DETECTED "
                                f"(velocity={velocity_bps:.1f} bps/s "
                                f"> limit={self._cfg.max_velocity_bps_per_sec} bps/s)"
                            ],
                        )
            self._last_price = mark
            self._last_price_ts_ms = now_ms
        # ── End Velocity Guard ───────────────────────────────────────

        # ── Stale Data Check ──────────────────────────────────────────
        # Soft reject (no cooldown) when data hasn't arrived yet
        market_lag = ctx.market.market_lag_ms
        account_lag = ctx.position.account_lag_ms
        if market_lag is None or account_lag is None:
            if intent.action not in {"PANIC_LOCK", "PAUSE"}:
                # Soft verdict — does NOT trigger cooldown
                return DDNDecision(
                    verdict="REJECT",
                    recommended_step_qty=None,
                    order_plans=[],
                    reasons=["WAITING_FOR_DATA"],
                    expected_cost_bps=0.0,
                )
        elif _is_stale(market_lag, account_lag, self._cfg.panic_on_lag_ms):
            if intent.action not in {"PANIC_LOCK", "PAUSE"}:
                return self._reject(now_ms, ["STALE_DATA"])

        volatility = ctx.market.volatility_bps or 0.0
        if (
            _is_liq_risk(
                ctx.position.distance_to_liq_bps, self._cfg.min_distance_to_liq_bps
            )
            or intent.action == "PANIC_LOCK"
            or (
                volatility > self._cfg.max_volatility_bps_atr
                and ctx.position.net_delta() != 0
            )
        ):
            return self._panic_decision(ctx, now_ms)

        if intent.action in {"PAUSE", "RESUME"}:
            return DDNDecision(
                verdict="ALLOW",
                recommended_step_qty=None,
                order_plans=[],
                reasons=["OK"],
                expected_cost_bps=0.0,
            )

        if self._is_rate_limited(now_ms):
            return self._reject(now_ms, ["RATE_LIMIT"])

        if self._is_in_cooldown(now_ms) and intent.action not in {
            "PANIC_LOCK",
            "PAUSE",
        }:
            return DDNDecision(
                verdict="REJECT",
                recommended_step_qty=None,
                order_plans=[],
                reasons=["COOLDOWN"],
                expected_cost_bps=0.0,
            )

        if (
            ctx.position.margin_usage is not None
            and ctx.position.margin_usage > self._cfg.max_margin_usage
        ):
            if intent.action in {"ADD_LONG", "ADD_SHORT"}:
                return self._reject(now_ms, ["MARGIN_CAP"])

        if intent.action in {"SET_REGIME", "SET_DELTA_TARGET"}:
            return self._accept_profile_change(ctx)

        dynamic_target = self._dynamic_target_from_vwap(ctx)
        if dynamic_target is not None:
            ctx.profile.target = dynamic_target

        step_qty = self._compute_step_qty(ctx)
        if step_qty is None:
            return self._reject(now_ms, ["MISSING_MARK_PRICE"])

        qty = self._choose_qty(intent, step_qty, ctx.market.mark_price)
        if qty is None:
            return self._reject(now_ms, ["INVALID_QTY"])

        adjusted_qty = self._clamp_to_band(ctx, qty, reasons)
        if adjusted_qty is None:
            return self._reject(now_ms, reasons or ["BAND_CLAMP"])
        if (
            ctx.market.mark_price
            and adjusted_qty * ctx.market.mark_price < self._cfg.min_step_notional_usd
        ):
            return self._reject(now_ms, ["MIN_STEP"])

        cost_bps = self._estimate_cost_bps(intent, ctx.market.funding_rate)
        if not self._cost_guard(intent.expected_edge_bps, cost_bps):
            return self._reject(now_ms, ["NEGATIVE_EDGE"], cost_bps)

        order_plan = self._order_plan_for_intent(intent.action, adjusted_qty, cost_bps)
        verdict = "ALLOW" if math.isclose(adjusted_qty, qty, rel_tol=1e-6) else "MODIFY"
        self._record_action(now_ms)
        return DDNDecision(
            verdict=verdict,
            recommended_step_qty=adjusted_qty,
            order_plans=[order_plan] if order_plan else [],
            reasons=reasons or ["OK"],
            expected_cost_bps=cost_bps,
            adjusted_target=ctx.profile.target,
            adjusted_band_low=ctx.profile.band_low,
            adjusted_band_high=ctx.profile.band_high,
        )

    def _dynamic_target_from_vwap(self, ctx: DDNContext) -> Optional[float]:
        mark = ctx.market.mark_price
        vwap = ctx.market.vwap_d
        band_u = ctx.market.bands.get("band_2u")
        band_l = ctx.market.bands.get("band_2l")
        if not mark or not vwap or not band_u or not band_l:
            return None
        if band_u <= vwap or band_l >= vwap:
            return None

        if mark > vwap:
            pos = (mark - vwap) / (band_u - vwap)
        else:
            pos = (mark - vwap) / (vwap - band_l)

        fade_target = -pos * ctx.max_band_abs * 0.5
        fade_target = max(min(fade_target, ctx.profile.band_high), ctx.profile.band_low)
        return fade_target

    def _panic_decision(self, ctx: DDNContext, now_ms: int) -> DDNDecision:
        delta = ctx.position.net_delta()
        if delta == 0:
            return DDNDecision(
                verdict="PANIC_ONLY",
                recommended_step_qty=0.0,
                order_plans=[],
                reasons=["PANIC_TRIGGERED", "ALREADY_HEDGED"],
                expected_cost_bps=0.0,
            )
        side = "SELL" if delta > 0 else "BUY"
        qty = min(abs(delta), self._max_step_qty(ctx))
        plan = OrderPlan(
            side=side,
            reduce_only=True,
            qty=qty,
            type="MARKET",
            limit_price=None,
            time_in_force=None,
            expected_cost_bps=self._estimate_cost_bps(
                DDNIntent(action="PANIC_LOCK"), ctx.market.funding_rate
            ),
        )
        self._record_action(now_ms)
        return DDNDecision(
            verdict="PANIC_ONLY",
            recommended_step_qty=qty,
            order_plans=[plan],
            reasons=["PANIC_TRIGGERED"],
            expected_cost_bps=plan.expected_cost_bps,
        )

    def _accept_profile_change(self, ctx: DDNContext) -> DDNDecision:
        target = (
            ctx.intent.target if ctx.intent.target is not None else ctx.profile.target
        )
        band_low = (
            ctx.intent.band_low
            if ctx.intent.band_low is not None
            else ctx.profile.band_low
        )
        band_high = (
            ctx.intent.band_high
            if ctx.intent.band_high is not None
            else ctx.profile.band_high
        )
        band_low, band_high = _clamp_band(band_low, band_high, ctx.max_band_abs)
        modified = False
        if ctx.intent.band_low is not None and band_low != ctx.intent.band_low:
            modified = True
        if ctx.intent.band_high is not None and band_high != ctx.intent.band_high:
            modified = True
        return DDNDecision(
            verdict="MODIFY" if modified else "ALLOW",
            recommended_step_qty=None,
            order_plans=[],
            reasons=["OK"],
            expected_cost_bps=0.0,
            adjusted_target=target,
            adjusted_band_low=band_low,
            adjusted_band_high=band_high,
        )

    def _compute_step_qty(self, ctx: DDNContext) -> Optional[float]:
        mark = ctx.market.mark_price
        if not mark or mark <= 0:
            return None
        vol_bps = ctx.market.volatility_bps or 0.0
        vol_scale = min(vol_bps / 100.0, 1.0) * self._cfg.step_volatility_scale
        notional = self._cfg.min_step_notional_usd * (1.0 + vol_scale)
        notional = min(notional, self._cfg.max_step_notional_usd)
        return notional / mark

    def _max_step_qty(self, ctx: DDNContext) -> float:
        mark = ctx.market.mark_price or 1.0
        return self._cfg.max_step_notional_usd / mark

    def _choose_qty(
        self, intent: DDNIntent, step_qty: float, mark_price: Optional[float]
    ) -> Optional[float]:
        if intent.qty_hint is None:
            return step_qty
        if intent.qty_hint <= 0:
            return None
        if not mark_price or mark_price <= 0:
            return None
        max_qty = self._cfg.max_step_notional_usd / mark_price
        return min(intent.qty_hint, max_qty)

    def _clamp_to_band(
        self, ctx: DDNContext, qty: float, reasons: List[str]
    ) -> Optional[float]:
        delta = ctx.position.net_delta()
        target = ctx.profile.target
        band_low = ctx.profile.band_low
        band_high = ctx.profile.band_high
        band_low, band_high = _clamp_band(band_low, band_high, ctx.max_band_abs)

        action = ctx.intent.action
        next_delta = _apply_delta(delta, action, qty)
        if next_delta is None:
            return None
        if target + band_low <= next_delta <= target + band_high:
            return qty
        allowed_qty = _max_qty_within_band(
            delta, action, target + band_low, target + band_high
        )
        if allowed_qty is None or allowed_qty <= 0:
            reasons.append("BAND_CLAMP")
            return None
        reasons.append("BAND_CLAMP")
        return allowed_qty

    def _order_plan_for_intent(
        self, action: str, qty: float, cost_bps: float
    ) -> Optional[OrderPlan]:
        side, reduce_only = _order_side(action)
        if side is None:
            return None
        order_type = "MARKET" if action == "PANIC_LOCK" else "LIMIT"
        return OrderPlan(
            side=side,
            reduce_only=reduce_only,
            qty=qty,
            type=order_type,
            limit_price=None,
            time_in_force=None,
            expected_cost_bps=cost_bps,
        )

    def _estimate_cost_bps(
        self, intent: DDNIntent, funding_rate: Optional[float]
    ) -> float:
        order_type = "MARKET" if intent.action == "PANIC_LOCK" else "LIMIT"
        fee = (
            self._cfg.taker_fee_bps
            if order_type == "MARKET"
            else self._cfg.maker_fee_bps
        )
        slippage = (
            self._cfg.expected_slippage_bps_market if order_type == "MARKET" else 0.0
        )
        funding = abs(funding_rate or 0.0) * 10000.0 * self._cfg.funding_weight
        return fee + slippage + funding

    def _cost_guard(self, expected_edge_bps: Optional[float], cost_bps: float) -> bool:
        if expected_edge_bps is None:
            return cost_bps <= self._cfg.max_cost_bps_per_step
        return expected_edge_bps >= self._cfg.min_expected_edge_bps + cost_bps

    def _reject(
        self, now_ms: int, reasons: List[str], cost_bps: float = 0.0
    ) -> DDNDecision:
        self._last_reject_ms = now_ms
        return DDNDecision(
            verdict="REJECT",
            recommended_step_qty=None,
            order_plans=[],
            reasons=reasons,
            expected_cost_bps=cost_bps,
        )

    def _record_action(self, now_ms: int) -> None:
        self._action_ts.append(now_ms)
        while self._action_ts and now_ms - self._action_ts[0] > 60_000:
            self._action_ts.popleft()

    def _is_rate_limited(self, now_ms: int) -> bool:
        while self._action_ts and now_ms - self._action_ts[0] > 60_000:
            self._action_ts.popleft()
        return len(self._action_ts) >= self._cfg.max_steps_per_minute

    def _is_in_cooldown(self, now_ms: int) -> bool:
        if self._last_reject_ms is None:
            return False
        return now_ms - self._last_reject_ms < self._cfg.cooldown_ms_after_reject


def _clamp_band(
    band_low: float, band_high: float, max_abs: float
) -> tuple[float, float]:
    band_low = max(band_low, -max_abs)
    band_high = min(band_high, max_abs)
    if band_low > band_high:
        band_low, band_high = -max_abs, max_abs
    return band_low, band_high


def _apply_delta(delta: float, action: str, qty: float) -> Optional[float]:
    if action == "ADD_LONG":
        return delta + qty
    if action == "ADD_SHORT":
        return delta - qty
    if action == "TRIM_LONG":
        return delta - qty
    if action == "TRIM_SHORT":
        return delta + qty
    if action in {"SET_DELTA_TARGET", "SET_REGIME", "PAUSE", "RESUME", "EXIT_LOCK"}:
        return delta
    return None


def _max_qty_within_band(
    delta: float, action: str, band_low: float, band_high: float
) -> Optional[float]:
    if action == "ADD_LONG":
        return max(0.0, band_high - delta)
    if action == "ADD_SHORT":
        return max(0.0, delta - band_low)
    if action == "TRIM_LONG":
        return max(0.0, delta - band_low)
    if action == "TRIM_SHORT":
        return max(0.0, band_high - delta)
    return None


def _order_side(action: str) -> tuple[Optional[str], bool]:
    if action == "ADD_LONG":
        return "BUY", False
    if action == "ADD_SHORT":
        return "SELL", False
    if action == "TRIM_LONG":
        return "SELL", True
    if action == "TRIM_SHORT":
        return "BUY", True
    return None, False


def _is_stale(
    market_lag_ms: Optional[int], account_lag_ms: Optional[int], limit_ms: int
) -> bool:
    if market_lag_ms is None or account_lag_ms is None:
        return True
    return market_lag_ms > limit_ms or account_lag_ms > limit_ms


def _is_liq_risk(distance_bps: Optional[float], min_bps: float) -> bool:
    if distance_bps is None:
        return False
    return distance_bps < min_bps


@dataclass(frozen=True, slots=True)
class LockOrderPlanV4:
    symbol: str
    action: str
    qty: float
    order_type: str
    limit_price: float | None
    post_only: bool
    reason: str
    expected_step_cost_vst: float
    is_losing_leg_trim: bool = False
    bank_reserve_vst: float = 0.


class LockPolicyValidator:
    @staticmethod
    def validate_policy(policy, lock_snap, *, now_ms, last_policy_seq=None, snapshot_id=None):
        if policy.get("mode") not in ("LOCK_RANGE_SCALP","LOCK_TREND_UNLOCK","CLOSE_LOCK_PROFIT","PROFIT_FUNDED_TRIM","PAUSE"):
            return False, "INVALID_POLICY_MODE"
        if policy.get("symbol") != lock_snap.symbol or policy.get("lock_id") != lock_snap.lock_id:
            return False, "POLICY_LOCK_MISMATCH"
        try:
            seq = int(policy["sequence"])
            expiry = int(policy["expires_at_ms"])
            budget = float(policy.get("budget_from_realized_bank_vst",0))
            trim = float(policy.get("trim_losing_leg_pct",0))
            target = float(policy.get("target_net_delta",0))
            profit = float(policy.get("exit_profit_target_vst",0))
        except (KeyError,TypeError,ValueError,OverflowError):
            return False, "INVALID_POLICY"
        if not all(math.isfinite(v) for v in (budget,trim,target,profit)) or min(budget,trim,profit)<0 or trim>.25 or abs(target)>1:
            return False, "INVALID_POLICY"
        if seq <= (lock_snap.policy_seq if last_policy_seq is None else last_policy_seq):
            return False, "STALE_POLICY_SEQUENCE"
        if expiry <= now_ms:
            return False, "POLICY_EXPIRED"
        if snapshot_id is not None and policy.get("snapshot_id") != snapshot_id:
            return False, "POLICY_SNAPSHOT_MISMATCH"
        if trim>0 and budget > lock_snap.realized_bank_avail_vst+1e-6:
            return False, "TRIM_BUDGET_EXCEEDED"
        if policy.get("mode") == "CLOSE_LOCK_PROFIT" and lock_snap.p_liq_vst < profit:
            return False, "EXIT_PROFIT_NOT_MET"
        return True, "OK"

    @staticmethod
    def evaluate_kill_switch_detail(*, is_sandbox, cross_risk_pct=0., min_liq_distance_pct=None,
                                    velocity_bps_per_sec=0., market_lag_ms=0,
                                    funding_burn_24h_pct_eq=0., lock_age_hours=0.,
                                    pair_net_loss_vst: float = 0.0,
                                    max_pair_loss_vst: float | None = None) -> tuple[str | None, str]:
        values = [cross_risk_pct,velocity_bps_per_sec,market_lag_ms,funding_burn_24h_pct_eq,lock_age_hours,pair_net_loss_vst]
        if min_liq_distance_pct is not None:
            values.append(min_liq_distance_pct)
        if max_pair_loss_vst is not None:
            values.append(max_pair_loss_vst)
        if not all(math.isfinite(float(v)) for v in values):
            return "PANIC_LOCK", "non_finite_metric"
        if max_pair_loss_vst is not None and float(max_pair_loss_vst) > 0.0 and float(pair_net_loss_vst) <= -float(max_pair_loss_vst):
            return "FORCE_EXIT", f"pair_loss={float(pair_net_loss_vst):.2f}<=-{float(max_pair_loss_vst):.2f}"
        if funding_burn_24h_pct_eq > .35:
            return "FORCE_EXIT", f"funding_burn={float(funding_burn_24h_pct_eq):.3f}%>0.35%"
        age_limit = 24 if is_sandbox else 12
        if lock_age_hours > age_limit:
            return "FORCE_EXIT", f"lock_age={float(lock_age_hours):.1f}h>{age_limit}h"
        if cross_risk_pct >= (45 if is_sandbox else 30):
            return "PANIC_LOCK", f"cross_risk={float(cross_risk_pct):.1f}%"
        if min_liq_distance_pct is not None and min_liq_distance_pct < 3:
            return "PANIC_LOCK", f"liq_dist={float(min_liq_distance_pct):.2f}%<3%"
        if velocity_bps_per_sec > 50:
            return "PANIC_LOCK", f"velocity={float(velocity_bps_per_sec):.1f}bps/s"
        if market_lag_ms > 5000:
            return "PANIC_LOCK", f"market_lag={int(market_lag_ms)}ms"
        return None, ""

    @staticmethod
    def evaluate_kill_switches(*, is_sandbox, cross_risk_pct=0., min_liq_distance_pct=None,
                               velocity_bps_per_sec=0., market_lag_ms=0,
                               funding_burn_24h_pct_eq=0., lock_age_hours=0.,
                               pair_net_loss_vst: float = 0.0,
                               max_pair_loss_vst: float | None = None):
        kill, _ = LockPolicyValidator.evaluate_kill_switch_detail(
            is_sandbox=is_sandbox,
            cross_risk_pct=cross_risk_pct,
            min_liq_distance_pct=min_liq_distance_pct,
            velocity_bps_per_sec=velocity_bps_per_sec,
            market_lag_ms=market_lag_ms,
            funding_burn_24h_pct_eq=funding_burn_24h_pct_eq,
            lock_age_hours=lock_age_hours,
            pair_net_loss_vst=pair_net_loss_vst,
            max_pair_loss_vst=max_pair_loss_vst,
        )
        return kill


class LockDDNController:
    """P control in normalized notional units. Planning never invokes a provider."""

    def __init__(self, config, venue_profile):
        self.config, self.venue = config, venue_profile
        self.rebal_active = {}
        self.last_step = {}
        self.last_trim = {}
        self.last_panic = {}
        self.price_history = {}
        self.actions = deque()
        self.last_reason = "INIT"
        self.last_kill_detail = ""

    def _post_only_price(self, symbol, action, target_px, best_bid, best_ask):
        if not all(math.isfinite(v) and v>0 for v in (target_px,best_bid,best_ask)) or best_bid>=best_ask:
            raise ValueError("Invalid BBO")
        buy = action in ("OPEN_LONG","CLOSE_SHORT")
        return self.venue.quantize_price(symbol,min(target_px,best_bid) if buy else max(target_px,best_ask),
                                         rounding_mode="FLOOR" if buy else "CEIL")

    def evaluate_working_order_reprice(self, *, symbol, action, current_limit_px, best_bid, best_ask,
                                      atr_15m_bps, created_ts_ms, last_reprice_ts_ms, reprice_count, now_ms):
        cfg = self.config
        if now_ms-created_ts_ms>=cfg.working_limit_ttl_ms:
            return "CANCEL_EXPIRED", None
        if reprice_count>=cfg.max_reprices_per_order or now_ms-last_reprice_ts_ms<cfg.reprice_min_interval_ms:
            return "KEEP", None
        ref = best_bid if action in ("OPEN_LONG","CLOSE_SHORT") else best_ask
        if current_limit_px<=0 or not math.isfinite(atr_15m_bps):
            return "KEEP", None
        if abs(ref-current_limit_px)/current_limit_px*10000>=cfg.reprice_drift_atr_mult*max(atr_15m_bps,10):
            return "REPRICE", self._post_only_price(symbol,action,ref,best_bid,best_ask)
        return "KEEP", None

    def _anti_chasing_ok(self, action, limit_price, last_trim_side, last_trim_price, spread_bps):
        if action not in ("OPEN_LONG","OPEN_SHORT") or action.removeprefix("OPEN_") != last_trim_side or not last_trim_price:
            return True
        cfg=self.config
        gap = (cfg.min_reentry_gap_stress_bps if spread_bps>=35 else cfg.min_reentry_gap_vst_bps) if self.venue.is_sandbox else cfg.min_reentry_gap_mainnet_bps
        return (limit_price>=last_trim_price*(1+gap/10000) if action=="OPEN_SHORT"
                else limit_price<=last_trim_price*(1-gap/10000))

    def _normal_ready(self, snap, now_ms, working_orders):
        while self.actions and now_ms-self.actions[0]>=60000:
            self.actions.popleft()
        if working_orders>=self.config.max_working_orders:
            self.last_reason="MAX_WORKING_ORDERS"
            return False
        if now_ms-self.last_step.get(snap.symbol,-10**15)<self.config.step_cooldown_ms:
            self.last_reason="STEP_COOLDOWN"
            return False
        if len(self.actions)>=self.config.max_steps_per_minute:
            self.last_reason="STEP_RATE_LIMIT"
            return False
        return True

    def _plan(self,snap,action,qty,mark,bid,ask,reason,spread,group,now_ms,*,market=False,trim=False):
        qty=self.venue.quantize_qty(snap.symbol,qty)
        if qty<=0:
            self.last_reason="BELOW_QTY_STEP"
            return []
        price=None if market else self._post_only_price(snap.symbol,action,mark,bid,ask)
        if not market and not self._anti_chasing_ok(action,price,group.get("last_trim_side"),group.get("last_trim_price"),spread):
            self.last_reason="ANTI_CHASING_REENTRY_BLOCKED"
            return []
        cost=qty*(price or mark)*(self.venue.taker_fee_bps if market else self.venue.maker_fee_bps)/10000
        reserve=0.
        if trim:
            side=action.removeprefix("CLOSE_")
            avg=snap.long_avg if side=="LONG" else snap.short_avg
            loss=max(0.,(avg-price)*(1 if side=="LONG" else -1))*qty
            reserve=loss+cost
            if reserve>snap.realized_bank_avail_vst:
                self.last_reason="TRIM_BANK_INSUFFICIENT"
                return []
        self.last_reason=reason
        self.last_step[snap.symbol]=now_ms
        self.actions.append(now_ms)
        if trim:
            self.last_trim[snap.symbol]=now_ms
        return [LockOrderPlanV4(snap.symbol,action,qty,"MARKET" if market else "LIMIT",
                               price,not market,reason,cost,trim,reserve)]

    def evaluate_single_leg_adaptive_hedge(self,snap,*,mark_price,best_bid,best_ask,atr_15m_bps,
                                          spread_bps,now_ms,working_orders=0,group=None):
        if not self.config.allow_blind_single_leg_auto_hedge and not (group or {}).get("policy_json"):
            self.last_reason = "BLIND_SINGLE_LEG_HEDGE_DISABLED"
            return []
        from quantum_edge_core.execution.risk_guard import compute_adaptive_hedge_trigger_bps
        if bool(snap.long_qty)==bool(snap.short_qty) or working_orders or not self._normal_ready(snap,now_ms,working_orders):
            return []
        long=bool(snap.long_qty)
        avg=snap.long_avg if long else snap.short_avg
        if avg<=0:
            return []
        adverse=(avg-mark_price)/avg*10000*(1 if long else -1)
        threshold=compute_adaptive_hedge_trigger_bps(atr_15m_bps,spread_bps,is_sandbox=self.venue.is_sandbox)
        if adverse<threshold:
            self.last_reason="ADAPTIVE_HEDGE_BELOW_TRIGGER"
            return []
        return self._plan(snap,"OPEN_SHORT" if long else "OPEN_LONG",
                          .5*(snap.long_qty if long else snap.short_qty),mark_price,best_bid,best_ask,
                          "ADAPTIVE_HEDGE_STEP1",spread_bps,group or {},now_ms)

    def evaluate_symbol_tick(self,snap,*,mark_price,best_bid,best_ask,now_ms,spread_bps,
                             pending_working_delta_0=0.,working_orders=0,policy=None,group=None,
                             cross_risk_pct=0.,min_liq_distance_pct=None,market_lag_ms=0,
                             velocity_bps_per_sec=0.,funding_burn_24h_pct_eq=0.,lock_age_hours=0.,
                             normal_enabled=True,pair_net_loss_vst: float | None = None,
                             max_pair_loss_vst: float | None = None):
        from quantum_edge_core.execution.order_ledger import LockLedgerV1
        previous=self.price_history.get(snap.symbol)
        if previous and now_ms>previous[1]:
            velocity_bps_per_sec=max(velocity_bps_per_sec,abs(mark_price/previous[0]-1)*10000/((now_ms-previous[1])/1000))
        self.price_history[snap.symbol]=(mark_price,now_ms)
        eff_pair_loss = float(snap.p_liq_vst if pair_net_loss_vst is None else pair_net_loss_vst)
        eff_max_pair_loss = (
            max_pair_loss_vst
            if max_pair_loss_vst is not None
            else getattr(self.config, "max_pair_loss_vst", None)
        )
        is_dual_lock = bool(snap.long_qty > 0 and snap.short_qty > 0)
        eff_lock_age_hours = float(lock_age_hours) if is_dual_lock else 0.0
        kill, kill_detail = LockPolicyValidator.evaluate_kill_switch_detail(is_sandbox=self.venue.is_sandbox,
            cross_risk_pct=cross_risk_pct,min_liq_distance_pct=min_liq_distance_pct,
            market_lag_ms=market_lag_ms,velocity_bps_per_sec=velocity_bps_per_sec,
            funding_burn_24h_pct_eq=funding_burn_24h_pct_eq if is_dual_lock else 0.0,
            lock_age_hours=eff_lock_age_hours,
            pair_net_loss_vst=eff_pair_loss,max_pair_loss_vst=eff_max_pair_loss)
        self.last_kill_detail = kill_detail
        group=group or {}
        if kill=="FORCE_EXIT":
            # Normal single-leg directional positions (no opposing hedge leg) MUST NEVER be killed by LOCK_FORCE_EXIT
            # unless there is true emergency liquidation proximity (< 3%).
            imminent_liq = min_liq_distance_pct is not None and float(min_liq_distance_pct) < 3.0
            if not is_dual_lock and not imminent_liq:
                self.last_reason = "SINGLE_LEG_FORCE_EXIT_SUPPRESSED"
                self.last_kill_detail = ""
            else:
                return [plan for side,qty in (("LONG",snap.long_qty),("SHORT",snap.short_qty)) if qty > 0
                        for plan in self._plan(snap,"CLOSE_"+side,qty,mark_price,best_bid,best_ask,kill,spread_bps,group,now_ms,market=True)]
        if kill=="PANIC_LOCK":
            if now_ms-self.last_panic.get(snap.symbol,-10**15)<self.config.panic_cooldown_ms:
                self.last_reason="PANIC_COOLDOWN"
                return []
            # Pending orders count as exposure to avoid duplicate panic hedges.
            delta_qty=(snap.delta_0+pending_working_delta_0)*snap.initial_primary_notional_vst/mark_price
            self.last_panic[snap.symbol]=now_ms
            return self._plan(snap,"OPEN_SHORT" if delta_qty>0 else "OPEN_LONG",abs(delta_qty),
                              mark_price,best_bid,best_ask,kill,spread_bps,group,now_ms,market=True)
        has_explicit_policy = bool(policy)
        if policy:
            ok,reason=LockPolicyValidator.validate_policy(policy,snap,now_ms=now_ms,
                last_policy_seq=max(0,snap.policy_seq-1) if policy.get("sequence")==snap.policy_seq else snap.policy_seq)
            if not ok:
                self.last_reason=reason
                return []
        if policy and policy.get("mode")=="PAUSE":
            self.last_reason="POLICY_PAUSED"
            return []
        if not normal_enabled:
            self.last_reason="NORMAL_MARKET_DATA_UNAVAILABLE"
            return []
        if bool(snap.long_qty) != bool(snap.short_qty) and not policy:
            self.last_reason="SINGLE_LEG"
            return []
        if not self._normal_ready(snap,now_ms,working_orders):
            return []
        policy=policy or {}
        auto_trim_on = bool(getattr(self.config, "enable_autonomous_profit_trim", True)) and not has_explicit_policy
        is_dual_leg = snap.long_qty > 0 and snap.short_qty > 0
        want_clean_exit = (
            policy.get("mode")=="CLOSE_LOCK_PROFIT"
            and snap.p_liq_vst>=max(self.config.exit_profit_target_vst,float(policy.get("exit_profit_target_vst",0)))
        ) or (
            auto_trim_on and is_dual_leg and snap.p_liq_vst >= max(self.config.exit_profit_target_vst, 10.0)
        )
        if want_clean_exit:
            count=int(snap.long_qty>0)+int(snap.short_qty>0)
            if len(self.actions)+count>self.config.max_steps_per_minute or working_orders+count>self.config.max_working_orders:
                self.last_reason="EXIT_CAPACITY_WAIT"
                return []
            return [plan for side,qty in (("LONG",snap.long_qty),("SHORT",snap.short_qty)) if qty > 0
                    for plan in self._plan(snap,"CLOSE_"+side,qty,mark_price,best_bid,best_ask,"CLEAN_PROFIT_EXIT",spread_bps,group,now_ms)]
        min_bank = self.config.min_bank_vst if self.venue.is_sandbox else self.config.min_bank_mainnet
        if auto_trim_on and is_dual_leg and snap.realized_bank_avail_vst >= min_bank and min(snap.long_upnl,snap.short_upnl)<0:
            policy = dict(trim_losing_leg_pct=min(.25,self.config.max_trim_frac),
                          budget_from_realized_bank_vst=snap.realized_bank_avail_vst)
        if policy.get("trim_losing_leg_pct",0)>0:
            if now_ms-self.last_trim.get(snap.symbol,-10**15)<self.config.trim_cooldown_ms:
                self.last_reason="TRIM_COOLDOWN"
                return []
            side="LONG" if snap.long_upnl < snap.short_upnl else "SHORT"
            qty=snap.long_qty if side=="LONG" else snap.short_qty
            avg=snap.long_avg if side=="LONG" else snap.short_avg
            if min(snap.long_upnl,snap.short_upnl)>=0:
                self.last_reason="NO_LOSING_LEG"
                return []
            bank=min(snap.realized_bank_avail_vst,float(policy.get("budget_from_realized_bank_vst",0)))
            q=LockLedgerV1.compute_profit_funded_trim_qty(losing_leg_qty=qty,entry_price=avg,mark_price=mark_price,
                bank_avail_vst=bank,side=side,qty_step=float(self.venue.get_spec(snap.symbol).qty_step),
                min_bank_vst=self.config.min_bank_vst if self.venue.is_sandbox else self.config.min_bank_mainnet,
                alloc_alpha=self.config.alloc_alpha,max_trim_frac=min(self.config.max_trim_frac,policy["trim_losing_leg_pct"]),
                maker_fee_bps=self.venue.maker_fee_bps)
            return self._plan(snap,"CLOSE_"+side,q,mark_price,best_bid,best_ask,"PROFIT_FUNDED_TRIM",spread_bps,group,now_ms,trim=True)
        err=snap.delta_0+pending_working_delta_0-float(policy.get("target_net_delta",0.))
        active=self.rebal_active.get(snap.symbol,False)
        if abs(err)>self.config.band_enter:
            active=True
        elif abs(err)<=self.config.band_exit:
            active=False
        self.rebal_active[snap.symbol]=active
        if not active:
            min_bank = self.config.min_bank_vst if self.venue.is_sandbox else self.config.min_bank_mainnet
            if (
                auto_trim_on
                and is_dual_leg
                and snap.realized_bank_avail_vst >= min_bank
                and min(snap.long_upnl, snap.short_upnl) < 0
                and (now_ms - self.last_trim.get(snap.symbol, -10**15) >= self.config.trim_cooldown_ms)
            ):
                side = "LONG" if snap.long_upnl < snap.short_upnl else "SHORT"
                qty_l = snap.long_qty if side == "LONG" else snap.short_qty
                avg_l = snap.long_avg if side == "LONG" else snap.short_avg
                q_auto = LockLedgerV1.compute_profit_funded_trim_qty(
                    losing_leg_qty=qty_l,
                    entry_price=avg_l,
                    mark_price=mark_price,
                    bank_avail_vst=snap.realized_bank_avail_vst,
                    side=side,
                    qty_step=float(self.venue.get_spec(snap.symbol).qty_step),
                    min_bank_vst=min_bank,
                    alloc_alpha=self.config.alloc_alpha,
                    max_trim_frac=min(0.25, self.config.max_trim_frac),
                    maker_fee_bps=self.venue.maker_fee_bps,
                )
                if q_auto > 0:
                    trim_plans = self._plan(
                        snap,
                        "CLOSE_" + side,
                        q_auto,
                        mark_price,
                        best_bid,
                        best_ask,
                        "PROFIT_FUNDED_TRIM",
                        spread_bps,
                        group,
                        now_ms,
                        trim=True,
                    )
                    if trim_plans:
                        return trim_plans
            self.last_reason="DEADBAND_OK"
            return []
        frac=min(self.config.max_step_frac,max(self.config.min_step_frac,
                 self.config.kp_delta*max(0.,abs(err)-self.config.band_exit)))
        qty=frac*max(snap.initial_primary_notional_vst,1.)/max(mark_price,1e-9)
        # Prefer removing a profitable excess leg; losing exposure requires bank-funded policy.
        if err>0 and snap.long_upnl>0:
            action,qty="CLOSE_LONG",min(qty,snap.long_qty)
        elif err<0 and snap.short_upnl>0:
            action,qty="CLOSE_SHORT",min(qty,snap.short_qty)
        else:
            action="OPEN_SHORT" if err>0 else "OPEN_LONG"
        return self._plan(snap,action,qty,mark_price,best_bid,best_ask,"ALLOW_STEP",spread_bps,group,now_ms)
