"""Deterministic Hybrid Trade & Margin Management System (`HYBRID_VOL_CORE_PYRAMID_CPPI`).

Implements the approved pair budget envelope:
  - 40% Core Margin Cap
  - 40% Profit-Funded Pyramid (or Hedge) Cap -> up to 75-80% combined margin on confirmed trend
  - 20% Pair PnL / Drawdown Buffer (CPPI cushion)

All sizing and risk gates are 100% deterministic (0 LLM calls, 0 exchange imports)
and rely on `VenueProfile` for isolated liquidation and fee/spread parity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Mapping

from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile

HYBRID_MODEL_ID = "HYBRID_VOL_CORE_PYRAMID_CPPI"

TacticCode = Literal[
    "T1_TREND_PULLBACK",
    "T2_BREAKOUT_INTERCEPT",
    "T3_RANGE_SWEEP",
]
ConvictionTierCode = Literal["HOLD", "TIER_C", "TIER_B", "TIER_A"]
CppiRegimeCode = Literal[
    "NORMAL",
    "CPPI_HALF",
    "CPPI_QUARTER",
    "COOLDOWN_ONLY_REDUCE",
]
LimitDirectiveCode = Literal[
    "KEEP_LIMIT",
    "REPLACE_LIMIT",
    "CANCEL_AND_MARKET",
    "CANCEL_LIMIT",
]

PILLAR_NAMES: tuple[str, ...] = (
    "htf_leader_alignment",
    "leading_orderflow",
    "crowd_positioning",
    "execution_ev_math",
    "volatility_regime_fit",
)


def _norm_side(side: str) -> Literal["LONG", "SHORT"]:
    s = str(side or "").strip().upper()
    if s in ("LONG", "BUY", "OPEN_LONG"):
        return "LONG"
    if s in ("SHORT", "SELL", "OPEN_SHORT"):
        return "SHORT"
    raise ValueError(f"Unsupported trade side: {side!r}")


@dataclass(frozen=True, slots=True)
class PairBudgetEnvelope:
    """40% Core / 40% Hedge-or-Pyramid / 20% PnL Buffer pair capital envelope."""

    pair_budget_vst: float = 1000.0
    core_margin_cap_pct: float = 0.40
    pyramid_margin_cap_pct: float = 0.40
    max_combined_margin_pct: float = 0.80
    pnl_buffer_pct: float = 0.20
    unit_risk_r_pct: float = 0.02  # 1R = 20 VST on 1000 VST budget
    max_exchange_leverage: int = 50
    max_notional_vst: float = 50_000.0
    min_margin_vst: float = 10.0

    @property
    def unit_risk_1r_vst(self) -> float:
        return round(self.pair_budget_vst * self.unit_risk_r_pct, 4)

    @property
    def core_margin_cap_vst(self) -> float:
        return round(self.pair_budget_vst * self.core_margin_cap_pct, 4)

    @property
    def max_combined_margin_vst(self) -> float:
        return round(self.pair_budget_vst * self.max_combined_margin_pct, 4)

    @property
    def pnl_buffer_vst(self) -> float:
        return round(self.pair_budget_vst * self.pnl_buffer_pct, 4)


@dataclass(frozen=True, slots=True)
class ConvictionPillarsAssessment:
    """5 orthogonal binary conviction pillars mapped to HOLD / TIER_C / TIER_B / TIER_A."""

    score: int
    conviction_tier: ConvictionTierCode
    pillars: dict[str, int]
    pillars_passed: list[str]
    max_margin_pct: float
    target_r_mult: float
    core_r_cap: float
    pyramid_allowed: bool
    tactic: TacticCode
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CppiDrawdownState:
    """CPPI drawdown brake state over the 20% pair PnL cushion."""

    drawdown_pct: float
    loss_vst: float
    buffer_pct: float
    buffer_vst: float
    remaining_cushion_vst: float
    multiplier: float
    regime: CppiRegimeCode
    allow_new_entries: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CorePositionPlan:
    """Volatility-targeted initial Core position plan from planned `requested_sl` / `ATR`."""

    approved: bool
    symbol: str
    side: Literal["LONG", "SHORT"]
    conviction_tier: ConvictionTierCode
    tactic: TacticCode
    entry_price: float
    requested_sl_price: float
    emergency_sl_price: float | None
    tp_price: float
    requested_sl_dist_bps: float
    effective_sizing_stop_bps: float
    leverage: int
    qty: float
    notional_vst: float
    margin_vst: float
    margin_pct_of_budget: float
    planned_risk_vst: float
    planned_risk_r: float
    liq_price: float
    liq_dist_bps: float
    liq_before_sl: bool
    cppi_multiplier: float
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PyramidAddPlan:
    """Profit-funded 2nd-leg pyramid assessment (+30-40% margin up to 75-80% total)."""

    approved: bool
    symbol: str
    side: Literal["LONG", "SHORT"]
    conviction_tier: ConvictionTierCode
    tactic: TacticCode
    base_unrealized_r: float
    base_locked_sl_r: float
    add_leverage: int
    add_qty: float
    add_notional_vst: float
    add_margin_vst: float
    combined_margin_vst: float
    combined_margin_pct: float
    liq_price: float
    liq_before_sl: bool
    protected_profit_cushion_vst: float
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LimitLifecycleVerdict:
    """Managed resting LIMIT order lifecycle evaluation (runaway wakeup vs hard-TTL)."""

    order_id: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    age_sec: float
    runaway_bps: float
    status: Literal["ACTIVE_WAITING", "LIMIT_RUNAWAY_ESCALATION", "HARD_TTL_EXPIRED"]
    recommended_directive: LimitDirectiveCode
    should_wakeup_director: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SteppedProfitVerdict:
    """Stepped profit protection decision (+0.7R partial TP / +0.3R SL lock / trailing)."""

    action: Literal["NONE", "PARTIAL_TP_AND_LOCK_SL", "MOVE_SL_ONLY"]
    current_r: float
    close_fraction: float
    close_qty: float
    new_sl_price: float | None
    locked_r: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_orthogonal_pillars(
    *,
    side: str,
    tactic: TacticCode = "T1_TREND_PULLBACK",
    # Pillar 1: HTF & BTC Leader Alignment
    htf_1d_di_diff: float | None = None,
    htf_4h_di_diff: float | None = None,
    btc_4h_regime: str = "RANGE",
    btc_4h_ret_bps: float = 0.0,
    htf_aligned_override: bool | None = None,
    # Pillar 2: Leading Orderflow (L2 imbalance + CVD + walls)
    l2_imbalance: float = 0.0,
    cvd_delta: float = 0.0,
    wall_support: bool = False,
    orderflow_override: bool | None = None,
    # Pillar 3: Crowd Positioning (OI delta + LiqMap magnets + funding)
    oi_delta_pct: float = 0.0,
    liq_magnet_aligned: bool = False,
    funding_rate_bps: float = 0.0,
    crowd_override: bool | None = None,
    # Pillar 4: Execution EV Math (EV_net > 0, R:R >= 1.5, spread/fee coverage)
    ev_net_bps: float = 0.0,
    net_r_multiple: float = 0.0,
    gross_rr: float | None = None,
    spread_covered: bool = True,
    ev_math_override: bool | None = None,
    # Pillar 5: Volatility & Regime Fit vs Tactic
    atr_ratio: float = 1.0,
    hmm_up_prob: float = 0.33,
    hmm_down_prob: float = 0.33,
    hmm_range_prob: float = 0.34,
    adx_15m: float = 22.0,
    vol_regime_override: bool | None = None,
) -> ConvictionPillarsAssessment:
    """Score the 5 orthogonal conviction dimensions (0 or 1 each) and map to conviction tier."""
    norm_side = _norm_side(side)
    is_long = norm_side == "LONG"
    btc_reg = str(btc_4h_regime or "RANGE").strip().upper()

    # 1) htf_leader_alignment
    if htf_aligned_override is not None:
        p1 = int(bool(htf_aligned_override))
    else:
        di_4h = float(htf_4h_di_diff or 0.0)
        di_1d = float(htf_1d_di_diff if htf_1d_di_diff is not None else di_4h)
        if is_long:
            pair_ok = (di_4h >= 0.0 and di_1d >= -5.0) or (
                tactic == "T3_RANGE_SWEEP" and di_4h >= -8.0
            )
            btc_ok = btc_reg != "DOWN" and float(btc_4h_ret_bps) > -90.0
        else:
            pair_ok = (di_4h <= 0.0 and di_1d <= 5.0) or (
                tactic == "T3_RANGE_SWEEP" and di_4h <= 8.0
            )
            btc_ok = btc_reg != "UP" and float(btc_4h_ret_bps) < 90.0
        p1 = int(bool(pair_ok and btc_ok))

    # 2) leading_orderflow
    if orderflow_override is not None:
        p2 = int(bool(orderflow_override))
    else:
        dir_sign = 1.0 if is_long else -1.0
        imb_dir = float(l2_imbalance) * dir_sign
        cvd_dir = float(cvd_delta) * dir_sign
        of_ok = (imb_dir >= 0.04 and cvd_dir >= 0.0) or (
            wall_support and (imb_dir >= 0.0 or cvd_dir > 0.0)
        ) or (imb_dir >= 0.12)
        p2 = int(bool(of_ok))

    # 3) crowd_positioning
    if crowd_override is not None:
        p3 = int(bool(crowd_override))
    else:
        fund = float(funding_rate_bps)
        non_crowded_funding = (fund <= 2.5) if is_long else (fund >= -2.5)
        oi_supportive = float(oi_delta_pct) >= 0.25 or liq_magnet_aligned
        p3 = int(bool(non_crowded_funding and oi_supportive))

    # 4) execution_ev_math
    if ev_math_override is not None:
        p4 = int(bool(ev_math_override))
    else:
        rr_check = (
            float(gross_rr) >= 1.5
            if gross_rr is not None
            else float(net_r_multiple) >= 1.5
        )
        ev_ok = (
            float(ev_net_bps) > 0.0
            and float(net_r_multiple) >= 1.0
            and rr_check
            and bool(spread_covered)
        )
        p4 = int(bool(ev_ok))

    # 5) volatility_regime_fit
    if vol_regime_override is not None:
        p5 = int(bool(vol_regime_override))
    else:
        dir_hmm = float(hmm_up_prob if is_long else hmm_down_prob)
        ar = float(atr_ratio)
        adx = float(adx_15m)
        if tactic == "T1_TREND_PULLBACK":
            fit = (dir_hmm >= 0.45 or adx >= 20.0) and (0.55 <= ar <= 2.25)
        elif tactic == "T2_BREAKOUT_INTERCEPT":
            fit = (dir_hmm >= 0.45 or adx >= 18.0) and (0.80 <= ar <= 2.60)
        else:  # T3_RANGE_SWEEP
            fit = (float(hmm_range_prob) >= 0.42 or adx <= 24.0) and (0.45 <= ar <= 1.65)
        p5 = int(bool(fit))

    pillars = {
        "htf_leader_alignment": p1,
        "leading_orderflow": p2,
        "crowd_positioning": p3,
        "execution_ev_math": p4,
        "volatility_regime_fit": p5,
    }
    passed = [k for k in PILLAR_NAMES if pillars[k] == 1]
    score = sum(pillars.values())

    if score <= 2:
        tier: ConvictionTierCode = "HOLD"
        max_margin_pct = 0.0
        target_r = 0.0
        core_r_cap = 0.0
        pyr_ok = False
    elif score == 3:
        tier = "TIER_C"
        max_margin_pct = 0.20  # Pilot entry: up to 15-20% margin / 0.5R
        target_r = 0.5
        core_r_cap = 0.5
        pyr_ok = False
    elif score == 4:
        tier = "TIER_B"
        max_margin_pct = 0.30  # Standard entry: up to 30% margin / 1.0R
        target_r = 1.0
        core_r_cap = 1.0
        pyr_ok = tactic in ("T1_TREND_PULLBACK", "T2_BREAKOUT_INTERCEPT")
    else:
        tier = "TIER_A"
        max_margin_pct = 0.40  # Strong trend: up to 40% core margin / 1.5R total + pyramiding
        target_r = 1.5
        core_r_cap = 1.0  # Core leg capped at <= 1.0R; remaining +0.5R unlocked via profit pyramid
        pyr_ok = tactic in ("T1_TREND_PULLBACK", "T2_BREAKOUT_INTERCEPT")

    rationale = (
        f"score={score}/5->{tier}(cap={max_margin_pct*100:.0f}%,R={target_r},pyr={pyr_ok})"
        f"|passed={','.join(passed) if passed else 'NONE'}"
    )
    return ConvictionPillarsAssessment(
        score=score,
        conviction_tier=tier,
        pillars=pillars,
        pillars_passed=passed,
        max_margin_pct=max_margin_pct,
        target_r_mult=target_r,
        core_r_cap=core_r_cap,
        pyramid_allowed=pyr_ok,
        tactic=tactic,
        rationale=rationale,
    )


def compute_cppi_multiplier(
    *,
    envelope: PairBudgetEnvelope = PairBudgetEnvelope(),
    drawdown_pct: float | None = None,
    pair_pnl_vst: float | None = None,
    current_pair_equity_vst: float | None = None,
    peak_pair_equity_vst: float | None = None,
) -> CppiDrawdownState:
    """Compute stepped CPPI drawdown multiplier from the 20% pair PnL cushion.

    Thresholds:
      - DD < 10%       -> 1.0x (NORMAL)
      - 10% <= DD < 15% -> 0.5x (CPPI_HALF)
      - 15% <= DD < 20% -> 0.25x (CPPI_QUARTER)
      - DD >= 20%      -> 0.0x (COOLDOWN_ONLY_REDUCE)
    """
    budget = max(1e-6, float(envelope.pair_budget_vst))
    buffer_pct = float(envelope.pnl_buffer_pct) * 100.0
    buffer_vst = round(budget * float(envelope.pnl_buffer_pct), 4)

    if drawdown_pct is not None:
        dd_pct = abs(float(drawdown_pct))
        loss_vst = round(budget * (dd_pct / 100.0), 4)
    elif current_pair_equity_vst is not None:
        ref_peak = float(
            peak_pair_equity_vst if peak_pair_equity_vst is not None else budget
        )
        ref_peak = max(ref_peak, budget)
        loss_vst = round(max(0.0, ref_peak - float(current_pair_equity_vst)), 4)
        dd_pct = round(loss_vst / ref_peak * 100.0, 4)
    elif pair_pnl_vst is not None:
        loss_vst = round(max(0.0, -float(pair_pnl_vst)), 4)
        dd_pct = round(loss_vst / budget * 100.0, 4)
    else:
        dd_pct = 0.0
        loss_vst = 0.0

    remaining_cushion = round(max(0.0, buffer_vst - loss_vst), 4)

    if dd_pct < 10.0:
        mult = 1.0
        regime: CppiRegimeCode = "NORMAL"
    elif dd_pct < 15.0:
        mult = 0.5
        regime = "CPPI_HALF"
    elif dd_pct < 20.0:
        mult = 0.25
        regime = "CPPI_QUARTER"
    else:
        mult = 0.0
        regime = "COOLDOWN_ONLY_REDUCE"

    return CppiDrawdownState(
        drawdown_pct=round(dd_pct, 4),
        loss_vst=loss_vst,
        buffer_pct=round(buffer_pct, 4),
        buffer_vst=buffer_vst,
        remaining_cushion_vst=remaining_cushion,
        multiplier=mult,
        regime=regime,
        allow_new_entries=(mult > 0.0),
    )


def _check_liq_safety(
    venue: VenueProfile,
    symbol: str,
    side: Literal["LONG", "SHORT"],
    entry_price: float,
    sl_price: float,
    leverage: int,
) -> tuple[float, float, bool]:
    liq_price, liq_dist_pct, _ = venue.calc_isolated_liquidation(
        symbol, side, entry_price, leverage
    )
    liq_p = float(liq_price)
    liq_dist_bps = round(float(liq_dist_pct) * 100.0, 4)
    if side == "LONG":
        liq_before_sl = bool(sl_price < entry_price and liq_p >= sl_price)
    else:
        liq_before_sl = bool(sl_price > entry_price and liq_p <= sl_price)
    return liq_p, liq_dist_bps, liq_before_sl


def compute_core_position_plan(
    *,
    symbol: str,
    side: str,
    entry_price: float,
    requested_sl_price: float,
    tp_price: float,
    pillars: ConvictionPillarsAssessment,
    cppi: CppiDrawdownState,
    envelope: PairBudgetEnvelope = PairBudgetEnvelope(),
    venue_profile: VenueProfile | None = None,
    venue_id: str = "BINGX_VST",
    atr_15m_bps: float | None = None,
    emergency_sl_price: float | None = None,
    preferred_leverage: int | None = None,
    lock_leverage: bool = False,
    drift_alert_active: bool = False,
) -> CorePositionPlan:
    """Compute Volatility-Targeted Core position size strictly from `requested_sl_price` / `ATR`.

    Invariants:
      1. Wide `emergency_sl_price` NEVER inflates or distorts core sizing.
      2. Core margin is capped at `<= 40%` of pair budget (and tier cap: 20%/30%/40%).
      3. Planned risk at `requested_sl_price` (including round-trip fee+spread) is `<= 1.0R`.
      4. `liq_before_sl` MUST be `False` at the selected leverage (auto-steps down from 50x->25x->... unless `lock_leverage=True`).
    """
    norm_side = _norm_side(side)
    venue = venue_profile or build_venue_profile(venue_id)
    entry = float(entry_price)
    req_sl = float(requested_sl_price)
    tp = float(tp_price)
    emerg_sl = float(emergency_sl_price) if emergency_sl_price is not None else None

    if entry <= 0.0 or req_sl <= 0.0 or tp <= 0.0:
        raise ValueError("entry_price, requested_sl_price, and tp_price must be > 0")
    if norm_side == "LONG" and not (req_sl < entry < tp):
        return CorePositionPlan(
            approved=False,
            symbol=symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=0.0,
            effective_sizing_stop_bps=0.0,
            leverage=1,
            qty=0.0,
            notional_vst=0.0,
            margin_vst=0.0,
            margin_pct_of_budget=0.0,
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=0.0,
            liq_dist_bps=0.0,
            liq_before_sl=True,
            cppi_multiplier=cppi.multiplier,
            reject_reason="INVALID_LONG_BRACKET",
        )
    if norm_side == "SHORT" and not (tp < entry < req_sl):
        return CorePositionPlan(
            approved=False,
            symbol=symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=0.0,
            effective_sizing_stop_bps=0.0,
            leverage=1,
            qty=0.0,
            notional_vst=0.0,
            margin_vst=0.0,
            margin_pct_of_budget=0.0,
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=0.0,
            liq_dist_bps=0.0,
            liq_before_sl=True,
            cppi_multiplier=cppi.multiplier,
            reject_reason="INVALID_SHORT_BRACKET",
        )

    req_sl_bps = round(abs(entry - req_sl) / entry * 10_000.0, 4)
    atr_floor_bps = (
        max(0.0, float(atr_15m_bps) * 0.75) if atr_15m_bps is not None else 0.0
    )
    eff_stop_bps = round(max(req_sl_bps, atr_floor_bps, 5.0), 4)

    if pillars.conviction_tier == "HOLD" or pillars.max_margin_pct <= 0.0:
        return CorePositionPlan(
            approved=False,
            symbol=symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=req_sl_bps,
            effective_sizing_stop_bps=eff_stop_bps,
            leverage=1,
            qty=0.0,
            notional_vst=0.0,
            margin_vst=0.0,
            margin_pct_of_budget=0.0,
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=0.0,
            liq_dist_bps=0.0,
            liq_before_sl=False,
            cppi_multiplier=cppi.multiplier,
            reject_reason="INSUFFICIENT_CONVICTION_PILLARS",
        )

    if not cppi.allow_new_entries or cppi.multiplier <= 0.0:
        return CorePositionPlan(
            approved=False,
            symbol=symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=req_sl_bps,
            effective_sizing_stop_bps=eff_stop_bps,
            leverage=1,
            qty=0.0,
            notional_vst=0.0,
            margin_vst=0.0,
            margin_pct_of_budget=0.0,
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=0.0,
            liq_dist_bps=0.0,
            liq_before_sl=False,
            cppi_multiplier=cppi.multiplier,
            reject_reason="CPPI_COOLDOWN_ONLY_REDUCE",
        )

    spec = venue.get_spec(symbol)
    cost_bps = 2.0 * float(venue.taker_fee_bps) + float(spec.typical_spread_bps)
    all_in_stop_bps = eff_stop_bps + cost_bps

    # Core leg risk capped strictly at <= 1.0R (scaled by tier core_r_cap, CPPI multiplier, and drift brake)
    drift_mult = 0.5 if bool(drift_alert_active) else 1.0
    unit_1r_vst = envelope.unit_risk_1r_vst
    allowed_core_r = min(1.0, float(pillars.core_r_cap)) * float(cppi.multiplier) * drift_mult
    risk_budget_vst = min(unit_1r_vst, unit_1r_vst * allowed_core_r)

    # Select safe leverage where isolated liquidation lies strictly beyond requested_sl
    max_lev = min(int(envelope.max_exchange_leverage), int(spec.max_leverage))
    start_lev = min(max_lev, int(preferred_leverage)) if preferred_leverage else max_lev
    start_lev = max(1, start_lev)
    candidate_levs = (
        [start_lev]
        if lock_leverage
        else sorted({start_lev, 50, 35, 25, 20, 15, 10, 5, 3, 2, 1}, reverse=True)
    )
    candidate_levs = [lv for lv in candidate_levs if 1 <= lv <= start_lev]

    chosen_lev = start_lev
    liq_p = 0.0
    liq_dist_bps = 0.0
    liq_before = True
    for lv in candidate_levs:
        lp, ldb, lbs = _check_liq_safety(venue, spec.symbol, norm_side, entry, req_sl, lv)
        # Keep a 10% safety buffer between requested_sl_dist_bps and liq_dist_bps
        if not lbs and req_sl_bps < ldb * 0.92:
            chosen_lev = lv
            liq_p = lp
            liq_dist_bps = ldb
            liq_before = False
            break
        liq_p, liq_dist_bps, liq_before = lp, ldb, lbs

    if liq_before:
        return CorePositionPlan(
            approved=False,
            symbol=spec.symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=req_sl_bps,
            effective_sizing_stop_bps=eff_stop_bps,
            leverage=chosen_lev,
            qty=0.0,
            notional_vst=0.0,
            margin_vst=0.0,
            margin_pct_of_budget=0.0,
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=liq_p,
            liq_dist_bps=liq_dist_bps,
            liq_before_sl=True,
            cppi_multiplier=cppi.multiplier,
            reject_reason="LIQ_BEFORE_REQUESTED_SL",
        )

    # Volatility-targeted notional from planned stop distance
    raw_notional_from_risk = risk_budget_vst / max(all_in_stop_bps / 10_000.0, 1e-6)

    # Margin cap: strictly <= 40% pair budget (20% under drift_alert_active) AND tier cap * CPPI multiplier
    eff_core_cap_pct = float(envelope.core_margin_cap_pct) * drift_mult
    eff_margin_cap_pct = min(
        eff_core_cap_pct,
        float(pillars.max_margin_pct) * float(cppi.multiplier) * drift_mult,
    )
    max_core_margin_vst = float(envelope.pair_budget_vst) * eff_margin_cap_pct
    max_notional_from_margin = max_core_margin_vst * float(chosen_lev)
    notional_vst = min(
        raw_notional_from_risk,
        max_notional_from_margin,
        float(envelope.max_notional_vst),
    )
    margin_vst = notional_vst / float(chosen_lev)

    min_notional = float(getattr(spec, "min_notional_vst", getattr(spec, "min_notional", 5.0)) or 5.0)
    if margin_vst < float(envelope.min_margin_vst) or notional_vst < min_notional:
        return CorePositionPlan(
            approved=False,
            symbol=spec.symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            entry_price=entry,
            requested_sl_price=req_sl,
            emergency_sl_price=emerg_sl,
            tp_price=tp,
            requested_sl_dist_bps=req_sl_bps,
            effective_sizing_stop_bps=eff_stop_bps,
            leverage=chosen_lev,
            qty=0.0,
            notional_vst=round(notional_vst, 4),
            margin_vst=round(margin_vst, 4),
            margin_pct_of_budget=round(margin_vst / envelope.pair_budget_vst, 4),
            planned_risk_vst=0.0,
            planned_risk_r=0.0,
            liq_price=liq_p,
            liq_dist_bps=liq_dist_bps,
            liq_before_sl=False,
            cppi_multiplier=cppi.multiplier,
            reject_reason="BELOW_MIN_MARGIN_OR_NOTIONAL",
        )

    qty = venue.quantize_qty(spec.symbol, notional_vst / entry)
    if qty <= 0.0:
        qty = round(notional_vst / entry, 6)
    final_notional = round(qty * entry, 4)
    final_margin = round(final_notional / float(chosen_lev), 4)
    # Clamp if quantization nudged margin slightly above cap
    if final_margin > max_core_margin_vst + 1e-6:
        final_notional = round(max_core_margin_vst * float(chosen_lev), 4)
        qty = round(final_notional / entry, 6)
        final_margin = round(final_notional / float(chosen_lev), 4)

    planned_risk_vst = round(final_notional * ( (req_sl_bps + cost_bps) / 10_000.0 ), 4)
    planned_risk_r = round(planned_risk_vst / max(unit_1r_vst, 1e-9), 4)

    return CorePositionPlan(
        approved=True,
        symbol=spec.symbol,
        side=norm_side,
        conviction_tier=pillars.conviction_tier,
        tactic=pillars.tactic,
        entry_price=entry,
        requested_sl_price=req_sl,
        emergency_sl_price=emerg_sl,
        tp_price=tp,
        requested_sl_dist_bps=req_sl_bps,
        effective_sizing_stop_bps=eff_stop_bps,
        leverage=chosen_lev,
        qty=qty,
        notional_vst=final_notional,
        margin_vst=final_margin,
        margin_pct_of_budget=round(final_margin / envelope.pair_budget_vst, 4),
        planned_risk_vst=planned_risk_vst,
        planned_risk_r=planned_risk_r,
        liq_price=liq_p,
        liq_dist_bps=liq_dist_bps,
        liq_before_sl=False,
        cppi_multiplier=cppi.multiplier,
        reject_reason=None,
    )


def evaluate_pyramid_add(
    *,
    symbol: str,
    side: str,
    base_entry_price: float,
    base_initial_sl_price: float,
    base_current_sl_price: float,
    base_qty: float,
    base_margin_vst: float,
    current_mark_price: float,
    add_sl_price: float,
    pillars: ConvictionPillarsAssessment,
    cppi: CppiDrawdownState,
    envelope: PairBudgetEnvelope = PairBudgetEnvelope(),
    venue_profile: VenueProfile | None = None,
    venue_id: str = "BINGX_VST",
    preferred_leverage: int = 25,
    requested_add_margin_pct: float | None = None,
    drift_alert_active: bool = False,
) -> PyramidAddPlan:
    """Evaluate profit-funded 2nd-leg pyramid (+30-40% margin, total up to 75-80% margin).

    Strict requirements:
      - Only on `TIER_A` or `TIER_B` in `T1_TREND_PULLBACK` or `T2_BREAKOUT_INTERCEPT`.
      - Base leg unrealized move >= `+0.8R`.
      - Base leg protective SL already moved to >= `+0.25R` in profit.
      - Combined margin <= `75-80%` of pair budget (`envelope.max_combined_margin_pct`).
      - Add-leg risk is funded by base-leg locked profit + remaining cushion so 20% drawdown buffer cannot be breached.
    """
    norm_side = _norm_side(side)
    is_long = norm_side == "LONG"
    venue = venue_profile or build_venue_profile(venue_id)
    spec = venue.get_spec(symbol)

    base_entry = float(base_entry_price)
    init_sl = float(base_initial_sl_price)
    cur_sl = float(base_current_sl_price)
    mark = float(current_mark_price)
    add_sl = float(add_sl_price)
    b_qty = float(base_qty)
    b_margin = float(base_margin_vst)

    init_r_dist = max(abs(base_entry - init_sl), 1e-9)
    fav_move = (mark - base_entry) if is_long else (base_entry - mark)
    locked_move = (cur_sl - base_entry) if is_long else (base_entry - cur_sl)
    base_unrealized_r = round(fav_move / init_r_dist, 4)
    base_locked_sl_r = round(locked_move / init_r_dist, 4)

    def _reject(reason: str, lp: float = 0.0, lbs: bool = False) -> PyramidAddPlan:
        return PyramidAddPlan(
            approved=False,
            symbol=spec.symbol,
            side=norm_side,
            conviction_tier=pillars.conviction_tier,
            tactic=pillars.tactic,
            base_unrealized_r=base_unrealized_r,
            base_locked_sl_r=base_locked_sl_r,
            add_leverage=max(1, int(preferred_leverage)),
            add_qty=0.0,
            add_notional_vst=0.0,
            add_margin_vst=0.0,
            combined_margin_vst=round(b_margin, 4),
            combined_margin_pct=round(b_margin / envelope.pair_budget_vst, 4),
            liq_price=lp,
            liq_before_sl=lbs,
            protected_profit_cushion_vst=round(max(0.0, locked_move * b_qty), 4),
            reject_reason=reason,
        )

    if bool(drift_alert_active):
        return _reject("DRIFT_ALERT_PYRAMID_BLOCKED")
    if pillars.conviction_tier not in ("TIER_A", "TIER_B"):
        return _reject("PYRAMID_REQUIRES_TIER_A_OR_B")
    if pillars.tactic not in ("T1_TREND_PULLBACK", "T2_BREAKOUT_INTERCEPT"):
        return _reject("PYRAMID_REQUIRES_TREND_OR_BREAKOUT_TACTIC")
    if not cppi.allow_new_entries or cppi.multiplier <= 0.0:
        return _reject("CPPI_COOLDOWN_BLOCKS_PYRAMID")
    if base_unrealized_r < 0.80:
        return _reject("BASE_LEG_BELOW_0_8R_PROFIT")
    if base_locked_sl_r < 0.25:
        return _reject("BASE_SL_NOT_LOCKED_AT_0_25R")

    if (is_long and add_sl >= mark) or (not is_long and add_sl <= mark):
        return _reject("INVALID_PYRAMID_ADD_SL")

    # Target add margin: +30% for TIER_B (up to 75% combined), +40% for TIER_A (up to 80% combined)
    tier_total_cap_pct = (
        min(0.80, envelope.max_combined_margin_pct)
        if pillars.conviction_tier == "TIER_A"
        else min(0.75, envelope.max_combined_margin_pct)
    )
    default_add_pct = 0.40 if pillars.conviction_tier == "TIER_A" else 0.35
    target_add_pct = (
        float(requested_add_margin_pct)
        if requested_add_margin_pct is not None
        else default_add_pct
    )
    target_add_pct = min(target_add_pct, float(envelope.pyramid_margin_cap_pct)) * float(
        cppi.multiplier
    )

    max_total_margin_vst = float(envelope.pair_budget_vst) * tier_total_cap_pct
    avail_margin_room_vst = max(0.0, max_total_margin_vst - b_margin)
    desired_add_margin_vst = min(
        float(envelope.pair_budget_vst) * target_add_pct,
        avail_margin_room_vst,
    )
    if desired_add_margin_vst < float(envelope.min_margin_vst):
        return _reject("PYRAMID_MARGIN_CAP_EXHAUSTED")

    max_lev = min(int(envelope.max_exchange_leverage), int(spec.max_leverage))
    lev = max(1, min(max_lev, int(preferred_leverage)))
    lp, ldb, lbs = _check_liq_safety(venue, spec.symbol, norm_side, mark, add_sl, lev)
    add_sl_bps = abs(mark - add_sl) / mark * 10_000.0
    if lbs or add_sl_bps >= ldb * 0.92:
        for fallback_lev in (25, 20, 15, 10, 5, 3, 2, 1):
            if fallback_lev >= lev:
                continue
            lp, ldb, lbs = _check_liq_safety(
                venue, spec.symbol, norm_side, mark, add_sl, fallback_lev
            )
            if not lbs and add_sl_bps < ldb * 0.92:
                lev = fallback_lev
                break
    if lbs:
        return _reject("PYRAMID_LIQ_BEFORE_SL", lp=lp, lbs=True)

    # Profit-funded risk cap: add-leg stop loss is primarily funded by locked base profit
    locked_profit_vst = max(0.0, locked_move * b_qty)
    cost_bps = 2.0 * float(venue.taker_fee_bps) + float(spec.typical_spread_bps)
    max_add_risk_vst = min(
        locked_profit_vst + 0.25 * envelope.unit_risk_1r_vst,
        max(0.0, cppi.remaining_cushion_vst * 0.45),
    )
    max_notional_from_profit = max_add_risk_vst / max(
        (add_sl_bps + cost_bps) / 10_000.0, 1e-6
    )
    base_notional = b_qty * mark
    remaining_notional_cap = max(0.0, float(envelope.max_notional_vst) - base_notional)

    add_notional_vst = min(
        desired_add_margin_vst * float(lev),
        max_notional_from_profit,
        remaining_notional_cap,
    )
    add_margin_vst = add_notional_vst / float(lev)
    min_notional = float(getattr(spec, "min_notional_vst", getattr(spec, "min_notional", 5.0)) or 5.0)
    if add_margin_vst < float(envelope.min_margin_vst) or add_notional_vst < min_notional:
        return _reject("PYRAMID_ADD_BELOW_MIN_NOTIONAL")

    add_qty = venue.quantize_qty(spec.symbol, add_notional_vst / mark)
    if add_qty <= 0.0:
        add_qty = round(add_notional_vst / mark, 6)
    final_add_notional = round(add_qty * mark, 4)
    final_add_margin = round(final_add_notional / float(lev), 4)
    if b_margin + final_add_margin > max_total_margin_vst + 1e-6:
        final_add_margin = round(avail_margin_room_vst, 4)
        final_add_notional = round(final_add_margin * float(lev), 4)
        add_qty = round(final_add_notional / mark, 6)

    combined_margin = round(b_margin + final_add_margin, 4)
    return PyramidAddPlan(
        approved=True,
        symbol=spec.symbol,
        side=norm_side,
        conviction_tier=pillars.conviction_tier,
        tactic=pillars.tactic,
        base_unrealized_r=base_unrealized_r,
        base_locked_sl_r=base_locked_sl_r,
        add_leverage=lev,
        add_qty=add_qty,
        add_notional_vst=final_add_notional,
        add_margin_vst=final_add_margin,
        combined_margin_vst=combined_margin,
        combined_margin_pct=round(combined_margin / envelope.pair_budget_vst, 4),
        liq_price=lp,
        liq_before_sl=False,
        protected_profit_cushion_vst=round(locked_profit_vst, 4),
        reject_reason=None,
    )


def compute_adaptive_limit_ttl_minutes(
    limit_offset_bps: float,
    sigma_1m_bps: float,
    min_ttl_min: float = 12.0,
    max_ttl_min: float = 25.0,
) -> float:
    """Compute first-passage-time adaptive LIMIT review window in minutes.

    Formula: clip((max(limit_offset_bps, 1.0) / (0.6745 * max(sigma_1m_bps, 3.0))) ** 2, min_ttl, max_ttl).
    Examples:
      - d=20 bps, sigma=10 bps -> 12.0 min
      - d=30 bps, sigma=10 bps -> 19.8 min
    """
    d_eff = max(float(limit_offset_bps), 1.0)
    sig_eff = max(float(sigma_1m_bps), 3.0)
    raw_min = (d_eff / (0.6745 * sig_eff)) ** 2
    clipped = max(float(min_ttl_min), min(float(max_ttl_min), raw_min))
    return round(clipped, 2)


def should_trigger_cancel_and_market(
    *,
    runaway_bps: float,
    kyle_lambda_z: float,
    ofi_aligned: bool,
    ev_net_market_bps: float,
    vpin_tier: str = "LOW",
    runaway_threshold_bps: float = 45.0,
) -> tuple[bool, str]:
    """Gate CANCEL_AND_MARKET chase strictly on runaway, aligned OFI, impact/VPIN, and positive market EV."""
    if float(runaway_bps) < float(runaway_threshold_bps):
        return False, f"RUNAWAY_BELOW_THRESHOLD({runaway_bps:.1f}<{runaway_threshold_bps:.1f})"
    if not bool(ofi_aligned):
        return False, "OFI_NOT_ALIGNED"
    vpin_u = str(vpin_tier or "LOW").strip().upper()
    if float(kyle_lambda_z) < 1.5 and vpin_u != "HIGH":
        return False, f"LOW_IMPACT_PRESSURE(kyle_z={kyle_lambda_z:.2f},vpin={vpin_u})"
    if float(ev_net_market_bps) < 15.0:
        return False, f"MARKET_EV_BELOW_15BPS({ev_net_market_bps:.1f})"
    return True, "CANCEL_AND_MARKET_APPROVED"


def evaluate_limit_order_lifecycle(
    *,
    order_id: str,
    symbol: str,
    side: str,
    limit_price: float,
    current_mark_price: float,
    order_age_sec: float,
    stale_limit_hard_ttl_sec: float = 7200.0,
    limit_runaway_bps: float = 45.0,
) -> LimitLifecycleVerdict:
    """Evaluate resting LIMIT order against 2h emergency hard-TTL and runaway threshold."""
    norm_side = _norm_side(side)
    lim_px = float(limit_price)
    mark_px = float(current_mark_price)
    age = max(0.0, float(order_age_sec))

    if lim_px <= 0.0 or mark_px <= 0.0:
        return LimitLifecycleVerdict(
            order_id=str(order_id),
            symbol=str(symbol).upper(),
            side=norm_side,
            age_sec=round(age, 2),
            runaway_bps=0.0,
            status="ACTIVE_WAITING",
            recommended_directive="KEEP_LIMIT",
            should_wakeup_director=False,
            reason="PRICE_UNAVAILABLE",
        )

    # Positive runaway_bps means price moved in the anticipated profit direction WITHOUT filling the limit
    if norm_side == "LONG":
        runaway = (mark_px - lim_px) / lim_px * 10_000.0
    else:
        runaway = (lim_px - mark_px) / lim_px * 10_000.0
    runaway_rounded = round(runaway, 2)

    if stale_limit_hard_ttl_sec > 0.0 and age > float(stale_limit_hard_ttl_sec):
        return LimitLifecycleVerdict(
            order_id=str(order_id),
            symbol=str(symbol).upper(),
            side=norm_side,
            age_sec=round(age, 2),
            runaway_bps=runaway_rounded,
            status="HARD_TTL_EXPIRED",
            recommended_directive="CANCEL_LIMIT",
            should_wakeup_director=True,
            reason=f"HARD_TTL_EXCEEDED({age:.0f}s>{stale_limit_hard_ttl_sec:.0f}s)",
        )

    if limit_runaway_bps > 0.0 and runaway >= float(limit_runaway_bps):
        return LimitLifecycleVerdict(
            order_id=str(order_id),
            symbol=str(symbol).upper(),
            side=norm_side,
            age_sec=round(age, 2),
            runaway_bps=runaway_rounded,
            status="LIMIT_RUNAWAY_ESCALATION",
            recommended_directive="CANCEL_AND_MARKET",
            should_wakeup_director=True,
            reason=f"LIMIT_RUNAWAY({runaway_rounded:.1f}bps>={limit_runaway_bps:.1f}bps)",
        )

    return LimitLifecycleVerdict(
        order_id=str(order_id),
        symbol=str(symbol).upper(),
        side=norm_side,
        age_sec=round(age, 2),
        runaway_bps=runaway_rounded,
        status="ACTIVE_WAITING",
        recommended_directive="KEEP_LIMIT",
        should_wakeup_director=False,
        reason="RESTING_WITHIN_BAND",
    )


def evaluate_stepped_profit_protection(
    *,
    side: str,
    entry_price: float,
    current_mark_price: float,
    initial_sl_price: float,
    current_sl_price: float | None,
    current_qty: float,
    partial_tp_done: bool = False,
    partial_tp_trigger_r: float = 0.70,
    partial_tp_fraction: float = 0.50,
    lock_sl_at_partial_r: float = 0.30,
    trail_trigger_r: float = 1.45,
    trail_offset_r: float = 0.80,
) -> SteppedProfitVerdict:
    """Stepped deterministic profit protection (+0.7R partial 50% TP & +0.3R SL; >=1.2R trailing)."""
    norm_side = _norm_side(side)
    is_long = norm_side == "LONG"
    entry = float(entry_price)
    mark = float(current_mark_price)
    init_sl = float(initial_sl_price)
    qty = max(0.0, float(current_qty))
    r_dist = max(abs(entry - init_sl), 1e-9)

    fav_move = (mark - entry) if is_long else (entry - mark)
    current_r = round(fav_move / r_dist, 4)

    def _price_at_r(r_mult: float) -> float:
        return (entry + r_mult * r_dist) if is_long else (entry - r_mult * r_dist)

    def _improves_sl(candidate_sl: float) -> bool:
        if is_long and candidate_sl >= mark:
            return False
        if not is_long and candidate_sl <= mark:
            return False
        if current_sl_price is None or current_sl_price <= 0.0:
            return True
        if is_long:
            return candidate_sl > float(current_sl_price) + 1e-9
        return candidate_sl < float(current_sl_price) - 1e-9

    if current_r < float(partial_tp_trigger_r) or qty <= 0.0:
        return SteppedProfitVerdict(
            action="NONE",
            current_r=current_r,
            close_fraction=0.0,
            close_qty=0.0,
            new_sl_price=None,
            locked_r=0.0,
            reason="BELOW_STEP1_TRIGGER",
        )

    if not partial_tp_done:
        target_r = max(float(lock_sl_at_partial_r), current_r - float(trail_offset_r)) if current_r >= trail_trigger_r else float(lock_sl_at_partial_r)
        cand_sl = round(_price_at_r(target_r), 8)
        new_sl = cand_sl if _improves_sl(cand_sl) else None
        frac = min(0.90, max(0.0, float(partial_tp_fraction)))
        close_q = round(qty * frac, 6)
        return SteppedProfitVerdict(
            action="PARTIAL_TP_AND_LOCK_SL" if close_q > 0 else "MOVE_SL_ONLY",
            current_r=current_r,
            close_fraction=frac,
            close_qty=close_q,
            new_sl_price=new_sl,
            locked_r=round(target_r, 4),
            reason=f"STEP1_PARTIAL_TP_AT_{current_r:.2f}R",
        )

    if current_r >= float(trail_trigger_r):
        trail_r = max(0.60, current_r - float(trail_offset_r))
        cand_sl = round(_price_at_r(trail_r), 8)
        if _improves_sl(cand_sl):
            return SteppedProfitVerdict(
                action="MOVE_SL_ONLY",
                current_r=current_r,
                close_fraction=0.0,
                close_qty=0.0,
                new_sl_price=cand_sl,
                locked_r=round(trail_r, 4),
                reason=f"STEP2_TRAIL_SL_TO_{trail_r:.2f}R",
            )

    return SteppedProfitVerdict(
        action="NONE",
        current_r=current_r,
        close_fraction=0.0,
        close_qty=0.0,
        new_sl_price=None,
        locked_r=0.0,
        reason="HOLDING_RUNNER",
    )


def is_within_entry_cutoff_window(
    remaining_sec: float,
    no_new_entries_before_end_min: float = 30.0,
    *,
    total_duration_sec: float | None = None,
    enforce_on_short_session: bool = False,
) -> tuple[bool, str]:
    """Check whether new opening entries should be blocked before session deadline.

    Supports sessions from 6 hours (360m) up to 30 days (43,200m). Short smoke-test
    runs (`total_duration_sec <= cutoff_sec`) remain unblocked unless
    `enforce_on_short_session=True`.
    """
    if not math.isfinite(remaining_sec) or float(no_new_entries_before_end_min) <= 0.0:
        return False, "OPEN_FOR_NEW_ENTRIES"
    cutoff_sec = float(no_new_entries_before_end_min) * 60.0
    if (
        not enforce_on_short_session
        and total_duration_sec is not None
        and math.isfinite(total_duration_sec)
        and 0.0 < float(total_duration_sec) <= cutoff_sec
    ):
        return False, "SHORT_SESSION_EXEMPT"
    if float(remaining_sec) <= cutoff_sec:
        return (
            True,
            f"NO_NEW_ENTRIES_BEFORE_SESSION_END(rem={remaining_sec:.0f}s<=cutoff={cutoff_sec:.0f}s)",
        )
    return False, "OPEN_FOR_NEW_ENTRIES"


__all__ = [
    "HYBRID_MODEL_ID",
    "PILLAR_NAMES",
    "ConvictionPillarsAssessment",
    "ConvictionTierCode",
    "CorePositionPlan",
    "CppiDrawdownState",
    "CppiRegimeCode",
    "LimitDirectiveCode",
    "LimitLifecycleVerdict",
    "PairBudgetEnvelope",
    "PyramidAddPlan",
    "SteppedProfitVerdict",
    "TacticCode",
    "compute_adaptive_limit_ttl_minutes",
    "compute_core_position_plan",
    "compute_cppi_multiplier",
    "evaluate_limit_order_lifecycle",
    "evaluate_orthogonal_pillars",
    "evaluate_pyramid_add",
    "evaluate_stepped_profit_protection",
    "is_within_entry_cutoff_window",
    "should_trigger_cancel_and_market",
]
