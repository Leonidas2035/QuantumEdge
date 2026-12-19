"""Simple 4-rule Risk Guard for Lean Execution Core."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
from typing import Any, Literal

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.execution.venue_profile import VenueProfile

from enum import Enum

QUANTUMEDGE_DEFAULT_UNIVERSE: tuple[str, ...] = ("BNBUSDT", "LINKUSDT", "SUIUSDT")
CANONICAL_V4_7PAIR_UNIVERSE: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


class OrderLifecycleState(str, Enum):
    """Canonical 4-state high-leverage position lifecycle (Wave 3)."""

    CLEAN_ENTRY = "CLEAN_ENTRY"
    ADVERSE_DECISION = "ADVERSE_DECISION"
    ACTIVE_LOCK = "ACTIVE_LOCK"
    LOCK_UNWIND = "LOCK_UNWIND"


def resolve_order_lifecycle_state(
    *,
    long_qty: float = 0.0,
    short_qty: float = 0.0,
    adverse_bps: float = 0.0,
    atr_15m_bps: float = 40.0,
    thesis_invalidated: bool = False,
    adverse_decision_atr_mult: float = 1.5,
    is_unwinding: bool = False,
) -> OrderLifecycleState:
    """Resolve current 4-state lifecycle phase from leg quantities and adverse excursion."""
    has_long = float(long_qty or 0.0) > 0.0
    has_short = float(short_qty or 0.0) > 0.0
    if has_long and has_short:
        return OrderLifecycleState.LOCK_UNWIND if is_unwinding else OrderLifecycleState.ACTIVE_LOCK
    if has_long or has_short:
        trigger_bps = max(15.0, float(adverse_decision_atr_mult) * max(10.0, float(atr_15m_bps)))
        if thesis_invalidated or float(adverse_bps) >= trigger_bps:
            return OrderLifecycleState.ADVERSE_DECISION
    return OrderLifecycleState.CLEAN_ENTRY


def align_emergency_sl_beyond_hedge_trigger(
    *, entry_price: float, sl_price: float | None, side: str, hedge_trigger_bps: float,
    min_emergency_mult: float = 2.0, min_floor_bps: float = 120.0,
) -> tuple[float | None, bool]:
    """Move a valid protective stop outward to leave room for a passive hedge."""
    if sl_price is None or not all(math.isfinite(v) for v in (entry_price, sl_price, hedge_trigger_bps)):
        return sl_price, False
    if entry_price <= 0 or sl_price <= 0 or hedge_trigger_bps <= 0 or side not in ("LONG", "SHORT"):
        return sl_price, False
    direction = -1 if side == "LONG" else 1
    distance_bps = direction * (sl_price - entry_price) / entry_price * 10_000
    required_bps = max(min_emergency_mult * hedge_trigger_bps, min_floor_bps)
    if 0 < distance_bps < required_bps:
        adjusted = entry_price * (1 + direction * required_bps / 10_000)
        if adjusted > 0:
            return adjusted, True
    return sl_price, False


@dataclass(frozen=True, slots=True)
class HTFAlignmentVerdict:
    """Soft macro-beta alignment verdict gating counter-trend altcoin entries vs BTC 4h regime."""

    status: Literal[
        "ALIGNED",
        "NEUTRAL",
        "COUNTER_TREND_SCALED",
        "REJECT_HTF_BETA_CONFLICT",
    ]
    size_multiplier: float
    max_leverage_cap: int
    require_limit_order: bool
    reason: str


def _extract_beta_fields(beta_metrics: Any | None) -> tuple[float, float, float]:
    if beta_metrics is None:
        return 1.0, 0.0, 0.0
    if isinstance(beta_metrics, Mapping):
        b = beta_metrics.get("beta_to_btc")
        c = beta_metrics.get("corr_to_btc")
        ra = beta_metrics.get("resid_alpha_4h_bps")
    else:
        b = getattr(beta_metrics, "beta_to_btc", None)
        c = getattr(beta_metrics, "corr_to_btc", None)
        ra = getattr(beta_metrics, "resid_alpha_4h_bps", None)
    return (
        float(b) if b is not None else 1.0,
        float(c) if c is not None else 0.0,
        float(ra) if ra is not None else 0.0,
    )


def evaluate_htf_alignment_gate(
    *,
    symbol: str,
    side: str,
    btc_4h_regime: Literal["UP", "RANGE", "DOWN"] | str = "RANGE",
    btc_4h_p_down: float = 0.0,
    btc_4h_p_up: float = 0.0,
    beta_metrics: Any | None = None,
    ev_net_bps: float = 0.0,
    htf_1h_di_aligned: bool = False,
    is_hedge_entry: bool = False,
    range_mode: bool = False,
    live_spread_bps: float = 0.0,
    session_max_leverage: int | None = None,
) -> HTFAlignmentVerdict:
    """Evaluate soft HTF alignment gate without reducing max_leverage=50 on trend-aligned setups."""
    sym = str(symbol or "").strip().upper()
    side_raw = str(side or "").strip().upper()
    side_u = "LONG" if "LONG" in side_raw else ("SHORT" if "SHORT" in side_raw else "FLAT")
    reg = str(btc_4h_regime or "RANGE").strip().upper()
    if reg not in ("UP", "RANGE", "DOWN"):
        reg = "RANGE"
    session_cap = max(1, min(50, session_max_leverage if session_max_leverage is not None else 50))
    range_requires_limit = (range_mode or reg == "RANGE") and live_spread_bps >= 12.0

    if is_hedge_entry:
        aligned = sym == "BTCUSDT" or reg == "RANGE" or (side_u == "LONG" and reg == "UP") or (side_u == "SHORT" and reg == "DOWN")
        return HTFAlignmentVerdict(status="ALIGNED" if aligned else "COUNTER_TREND_SCALED",
            size_multiplier=1.0 if aligned else 0.5, max_leverage_cap=50 if aligned else 10,
            require_limit_order=True, reason="HEDGE_TREND_ALIGNED" if aligned else "HEDGE_COUNTER_TREND_SCALED")

    if sym == "BTCUSDT" or side_u == "FLAT" or reg == "RANGE":
        return HTFAlignmentVerdict(
            status="ALIGNED",
            size_multiplier=1.0,
            max_leverage_cap=session_cap,
            require_limit_order=range_requires_limit,
            reason=f"ALIGNED_OR_RANGE({sym},{reg})",
        )

    if (side_u == "LONG" and reg == "UP") or (side_u == "SHORT" and reg == "DOWN"):
        return HTFAlignmentVerdict(
            status="ALIGNED",
            size_multiplier=1.0,
            max_leverage_cap=session_cap,
            require_limit_order=range_requires_limit,
            reason=f"TREND_ALIGNED_BTC_4H_{reg}",
        )

    # Counter-trend altcoin (LONG vs BTC 4h DOWN, or SHORT vs BTC 4h UP)
    beta, corr, ra4h = _extract_beta_fields(beta_metrics)
    dom_prob = float(btc_4h_p_down) if reg == "DOWN" else float(btc_4h_p_up)
    alpha_ok = (ra4h >= 35.0) if side_u == "LONG" else (ra4h <= -35.0)

    if (
        dom_prob >= 0.70
        and beta >= 0.85
        and corr >= 0.55
        and not alpha_ok
        and (session_max_leverage is not None or not htf_1h_di_aligned)
    ):
        return HTFAlignmentVerdict(
            status="REJECT_HTF_BETA_CONFLICT",
            size_multiplier=0.0,
            max_leverage_cap=0,
            require_limit_order=True,
            reason=(
                f"REJECT_HTF_BETA_CONFLICT: {sym} {side_u} vs BTC_4H_{reg} "
                f"(p={dom_prob:.2f}, beta={beta:.2f}, corr={corr:.2f}, ra4h={ra4h:+.1f}bps)"
            ),
        )

    if range_mode:
        return HTFAlignmentVerdict(
            status="ALIGNED",
            size_multiplier=1.0,
            max_leverage_cap=session_cap,
            require_limit_order=range_requires_limit,
            reason="CONFIRMED_ASSET_RANGE",
        )

    if alpha_ok or float(ev_net_bps) >= 25.0 or bool(htf_1h_di_aligned):
        # The explicit session profile opts into v3 sizing.
        return HTFAlignmentVerdict(
            status="COUNTER_TREND_SCALED",
            size_multiplier=0.65 if session_max_leverage is not None else 0.35,
            max_leverage_cap=min(session_cap, 25 if session_max_leverage is not None else 10),
            require_limit_order=True,
            reason=(
                f"COUNTER_TREND_SCALED: {sym} {side_u} vs BTC_4H_{reg} "
                f"(ra4h={ra4h:+.1f}bps, ev={float(ev_net_bps):.1f}bps, di1h={bool(htf_1h_di_aligned)})"
            ),
        )

    return HTFAlignmentVerdict(
        status="REJECT_HTF_BETA_CONFLICT",
        size_multiplier=0.0,
        max_leverage_cap=0,
        require_limit_order=True,
        reason=(
            f"REJECT_HTF_BETA_CONFLICT: {sym} {side_u} lacks idiosyncratic alpha/EV vs BTC_4H_{reg} "
            f"(ra4h={ra4h:+.1f}bps, ev={float(ev_net_bps):.1f}bps)"
        ),
    )


@dataclass(slots=True)
class RiskConfig:
    allowed_symbols: tuple[str, ...] = CANONICAL_V4_7PAIR_UNIVERSE
    max_margin_vst: float = 1000.0
    max_leverage: int = 50
    max_open_positions: int = 3
    max_notional_per_pair_vst: float = 50_000.0
    require_sl_on_open: bool = True
    require_isolated_margin: bool = True
    enforce_sl_before_liquidation: bool = True
    liquidation_safety_factor: float = 0.80
    min_risk_per_trade_vst: float = 25.0
    max_risk_per_trade_vst: float = 40.0
    risk_budget_tolerance_pct: float = 0.05
    min_sl_floor_bps: float = 25.0
    sl_spread_mult: float = 1.8
    enforce_risk_budget_cap: bool = True
    entry_enabled: bool = True
    trading_style: str = "standard"
    shark_margin_vst: float = 500.0
    enable_anti_knife_gate: bool = False
    pair_capital_budget_vst: float | None = None
    risk_per_trade_r_pct: float = 0.02
    max_effective_leverage_per_pair: float = 4.0
    catastrophe_sl_atr_mult: float = 3.25
    adverse_decision_atr_mult: float = 1.5

    @property
    def shark_demo(self) -> bool:
        return self.trading_style in ("shark-cross-hedge", "shark-lock-ddn") and os.getenv("REAL_TRADING", "false").lower() in ("false", "0")


    @classmethod
    def for_qe_isolated_50x(
        cls,
        *,
        symbols: Sequence[str] = QUANTUMEDGE_DEFAULT_UNIVERSE,
        max_margin_vst: float = 1000.0,
        max_leverage: int = 50,
        max_open_positions: int = 3,
        max_notional_per_pair_vst: float = 50_000.0,
    ) -> RiskConfig:
        """Build isolated-margin 50x RiskConfig scoped strictly to the session universe."""
        cleaned = tuple(str(s).strip().upper() for s in symbols if str(s).strip())
        return cls(
            allowed_symbols=cleaned or QUANTUMEDGE_DEFAULT_UNIVERSE,
            max_margin_vst=float(max_margin_vst),
            max_leverage=int(max_leverage),
            max_open_positions=int(max_open_positions),
            max_notional_per_pair_vst=float(max_notional_per_pair_vst),
            require_sl_on_open=True,
            require_isolated_margin=True,
            enforce_sl_before_liquidation=True,
            liquidation_safety_factor=0.80,
            entry_enabled=True,
        )


class LeanRiskGuard:
    """Enforces pre-trade safety checks on entries without blocking exits."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self._pending_anti_knife: dict[str, dict[str, Any]] = {}
        self._pending_htf_verdicts: dict[str, HTFAlignmentVerdict] = {}

    def bind_next_anti_knife_metadata(self, decision_id, metadata):
        if len(self._pending_anti_knife) >= 64:
            self._pending_anti_knife.clear()
        self._pending_anti_knife[decision_id] = dict(metadata)

    def bind_next_htf_verdict(
        self, decision_id: str, verdict: HTFAlignmentVerdict | None
    ) -> None:
        """Bind a pre-computed HTFAlignmentVerdict for a specific decision_id prior to bridge submission."""
        if verdict is None or not decision_id:
            return
        if len(self._pending_htf_verdicts) > 64:
            self._pending_htf_verdicts.clear()
        self._pending_htf_verdicts[str(decision_id)] = verdict

    def validate(
        self,
        decision: TradeDecision,
        open_positions_count: int,
        current_price: float,
        *,
        htf_verdict: HTFAlignmentVerdict | None = None,
        anti_knife_metadata: Mapping[str, Any] | None = None,
        allow_hedge: bool = False,
        no_llm_loss_close: bool = False,
        open_position_unrealized_pnl_vst: float | None = None,
        same_side_position_exists: bool | None = None,
        allow_same_side_dca: bool = False,
        current_dca_level: int = 0,
        max_dca_levels: int = 4,
        capital_budget_vst: float | None = None,
        projected_total_margin_vst: float | None = None,
        thesis_invalidated: bool = False,
        adverse_decision_reached: bool = False,
        opposing_hedge_ev_bps: float | None = None,
        min_ev_floor_bps: float = 8.0,
        position_age_sec: float | None = None,
        venue_profile: VenueProfile | None = None,
        live_spread_bps: float | None = None,
    ) -> tuple[bool, str]:
        metadata = self._pending_anti_knife.pop(str(decision.decision_id), None)
        if anti_knife_metadata is not None:
            metadata = anti_knife_metadata
        if (self.config.enable_anti_knife_gate or self.config.trading_style == "shark-lock-ddn") and metadata is not None:
            allowed, reason = evaluate_anti_knife_entry_gate(action=decision.action, **metadata)
            if not allowed:
                return False, reason
        eff_htf = htf_verdict or self._pending_htf_verdicts.pop(
            str(decision.decision_id), None
        )
        can_exit_at_loss = thesis_invalidated or adverse_decision_reached and (
            not allow_hedge
            or opposing_hedge_ev_bps is None
            or opposing_hedge_ev_bps < min_ev_floor_bps
        )
        if (
            no_llm_loss_close
            and decision.action in ("CLOSE_LONG", "CLOSE_SHORT")
            and open_position_unrealized_pnl_vst is not None
            and open_position_unrealized_pnl_vst < 0
        ):
            if position_age_sec is not None and float(position_age_sec) < 60.0 and not adverse_decision_reached:
                return False, "HOLD_LOSING_POSITION_NO_LOSS_CLOSE"
            if not can_exit_at_loss:
                return False, "HOLD_LOSING_POSITION_NO_LOSS_CLOSE"
        # Exits and HOLD are never blocked by entry limits
        if decision.action in ("HOLD", "CLOSE_LONG", "CLOSE_SHORT"):
            return True, "OK"
        if allow_same_side_dca and current_dca_level >= max_dca_levels:
            return False, "MAX_DCA_LEVELS_REACHED"
        if allow_hedge and same_side_position_exists and not allow_same_side_dca:
            return False, "SAME_SIDE_LEG_ALREADY_OPEN"
        if capital_budget_vst is not None and (
            projected_total_margin_vst is None
            or not math.isfinite(projected_total_margin_vst)
            or not 0 <= projected_total_margin_vst <= capital_budget_vst
        ):
            return False, "CAPITAL_BUDGET_EXCEEDED"

        # 0. Soft HTF Alignment Gate (QE-06B / Wave 3: enforced across ALL modes including shark_demo)
        if eff_htf is not None and eff_htf.status == "REJECT_HTF_BETA_CONFLICT":
            reason_str = eff_htf.reason
            if not reason_str.startswith("REJECT_HTF_BETA_CONFLICT"):
                reason_str = f"REJECT_HTF_BETA_CONFLICT: {reason_str}"
            return False, reason_str

        # 1. Entry enabled & allowed symbol
        if not self.config.entry_enabled:
            return False, "ENTRY_DISABLED: new position entries are disabled"
        if decision.symbol not in self.config.allowed_symbols:
            return False, f"SYMBOL_NOT_ALLOWED: {decision.symbol}"

        if decision.order_type == "LIMIT" and current_price > 0 and decision.entry_price is not None:
            if decision.action == "OPEN_LONG" and decision.entry_price > current_price * (1.0035 if self.config.shark_demo else 1.0015):
                return False, "LIMIT_BUY_ABOVE_MARKET"
            if decision.action == "OPEN_SHORT" and decision.entry_price < current_price * (0.9965 if self.config.shark_demo else 0.9985):
                return False, "LIMIT_SELL_BELOW_MARKET"

        # 2. Margin, leverage, and max notional per pair bounds
        if decision.margin_vst <= 0 or decision.margin_vst > self.config.max_margin_vst:
            return (
                False,
                f"INVALID_MARGIN: margin_vst={decision.margin_vst} must be in (0, {self.config.max_margin_vst}]",
            )
        if decision.leverage is None or decision.leverage < 1 or decision.leverage > self.config.max_leverage:
            return (
                False,
                f"INVALID_LEVERAGE: leverage={decision.leverage} must be in [1, {self.config.max_leverage}]",
            )
        notional_vst = float(decision.margin_vst) * float(decision.leverage)
        if notional_vst > self.config.max_notional_per_pair_vst:
            return (
                False,
                f"MAX_NOTIONAL_EXCEEDED: notional={notional_vst:.2f} > max_notional_per_pair_vst={self.config.max_notional_per_pair_vst:.2f}",
            )
        if self.config.pair_capital_budget_vst is not None and self.config.pair_capital_budget_vst > 0:
            eff_lev_cap_notional = float(self.config.pair_capital_budget_vst) * float(
                self.config.max_effective_leverage_per_pair
            )
            if notional_vst > eff_lev_cap_notional * (1.0 + self.config.risk_budget_tolerance_pct):
                return (
                    False,
                    f"EFFECTIVE_LEVERAGE_CAP_EXCEEDED: notional={notional_vst:.2f} > cap={eff_lev_cap_notional:.2f}",
                )

        # 3. Open positions cap
        if open_positions_count >= self.config.max_open_positions and not (
            same_side_position_exists and allow_same_side_dca
        ):
            return (
                False,
                f"MAX_OPEN_POSITIONS_REACHED: {open_positions_count} >= {self.config.max_open_positions}",
            )

        # 4. Stop-loss presence, directional validity, and SL-before-liquidation buffer
        ref_price = (
            decision.entry_price
            if (decision.entry_price is not None and decision.entry_price > 0)
            else current_price
        )
        if self.config.require_sl_on_open:
            if decision.sl_price is None or decision.sl_price <= 0:
                return False, "MISSING_STOP_LOSS: sl_price is required for opening positions"
            if ref_price <= 0:
                return False, f"INVALID_REFERENCE_PRICE: ref_price={ref_price}"
            if decision.action == "OPEN_LONG" and decision.sl_price >= ref_price:
                return (
                    False,
                    f"INVALID_STOP_LOSS: OPEN_LONG requires sl_price ({decision.sl_price}) < ref_price ({ref_price})",
                )
            if decision.action == "OPEN_SHORT" and decision.sl_price <= ref_price:
                return (
                    False,
                    f"INVALID_STOP_LOSS: OPEN_SHORT requires sl_price ({decision.sl_price}) > ref_price ({ref_price})",
                )

        if (
            not self.config.shark_demo and self.config.enforce_sl_before_liquidation
            and decision.leverage >= 10
            and ref_price > 0
            and decision.sl_price is not None
        ):
            sl_distance_pct = abs(ref_price - decision.sl_price) / ref_price
            max_sl_distance_pct = self.config.liquidation_safety_factor / float(decision.leverage)
            if sl_distance_pct > max_sl_distance_pct:
                return (
                    False,
                    f"SL_BEYOND_LIQUIDATION_BUFFER: sl_dist={sl_distance_pct * 100.0:.2f}% > max_safe={max_sl_distance_pct * 100.0:.2f}% at {decision.leverage}x",
                )

        if not self.config.shark_demo and venue_profile is not None and decision.sl_price is not None and ref_price > 0:
            sl_rate = abs(ref_price - decision.sl_price) / ref_price
            side = "LONG" if decision.action == "OPEN_LONG" else "SHORT"
            _, liq_dist_pct, _ = venue_profile.calc_isolated_liquidation(decision.symbol, side, ref_price, decision.leverage)
            if self.config.enforce_sl_before_liquidation and sl_rate > self.config.liquidation_safety_factor * liq_dist_pct / 100:
                return False, "SL_BEYOND_MMR_LIQUIDATION_BUFFER"
            floor = venue_profile.min_sl_distance_bps(decision.symbol, live_spread_bps, floor_bps=self.config.min_sl_floor_bps, spread_mult=self.config.sl_spread_mult)
            if sl_rate * 10000 < floor - 0.5:
                return False, "SL_BELOW_SPREAD_FLOOR"
            spread = live_spread_bps if live_spread_bps is not None else venue_profile.get_spec(decision.symbol).typical_spread_bps
            if not venue_profile.allow_signal_spread_override:
                spread = max(spread, venue_profile.get_spec(decision.symbol).typical_spread_bps)
            exit_cost = 0.5 * max(0.0, spread) + venue_profile.taker_fee_bps + (3.0 if venue_profile.is_sandbox else 2.0)
            entry_cost = venue_profile.maker_fee_bps if decision.order_type == "LIMIT" else exit_cost
            loss = notional_vst * (sl_rate + (entry_cost + exit_cost) / 10000)
            if self.config.enforce_risk_budget_cap and loss > self.config.max_risk_per_trade_vst * (1 + self.config.risk_budget_tolerance_pct):
                return False, "RISK_BUDGET_EXCEEDED"

        return True, "OK"


def compute_adaptive_hedge_trigger_bps(atr_15m_bps, spread_bps, *, is_sandbox=True,
                                      taker_fee_bps=5., slip_bps=2.):
    if not all(math.isfinite(v) for v in (atr_15m_bps,spread_bps,taker_fee_bps,slip_bps)):
        raise ValueError("Adaptive trigger requires finite inputs")
    if min(atr_15m_bps,taker_fee_bps,slip_bps)<0:
        raise ValueError("Negative trigger input")
    spread = max(0.,spread_bps)
    return round(max((1.25 if is_sandbox else 1.15)*atr_15m_bps,3*spread,
                     2*taker_fee_bps+spread+slip_bps+(25 if is_sandbox else 15)),2)


def evaluate_anti_knife_entry_gate(*, action, di_diff_1d, di_diff_4h, di_diff_1h,
                                 btc_15m_bps, btc_4h_live_bps, btc_impulse_conflict=False,
                                 liq_sweep_reclaim_confirmed=False, cvd_value=0., adx_15m=0.,
                                 is_hedge_or_lock_step=False):
    if is_hedge_or_lock_step or action not in ("OPEN_LONG","OPEN_SHORT"):
        return True, "BYPASS_NON_PRIMARY"
    values = (di_diff_1d,di_diff_4h,di_diff_1h,btc_15m_bps,btc_4h_live_bps,cvd_value,adx_15m)
    if not all(math.isfinite(v) for v in values):
        return False, "ANTI_KNIFE_INVALID_METADATA"
    sign = 1 if action=="OPEN_LONG" else -1
    adverse_htf = all(sign*v<0 for v in (di_diff_1d,di_diff_4h,di_diff_1h))
    adverse_impulse = sign*btc_15m_bps<=-10 or sign*btc_4h_live_bps<=-30 or btc_impulse_conflict
    if adverse_htf and adverse_impulse:
        if liq_sweep_reclaim_confirmed and sign*cvd_value>0 and adx_15m<22:
            return True, "ALLOW_SWEEP_RECLAIM_ABSORPTION"
        return False, ("BLOCK_ANTI_KNIFE_LONG_VS_HTF_BTC_BEAR" if sign==1
                       else "BLOCK_ANTI_KNIFE_SHORT_VS_HTF_BTC_BULL")
    return True, "OK"
