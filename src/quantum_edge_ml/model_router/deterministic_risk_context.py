"""Deterministic 50x isolated-margin risk & EV calculator for local LLM prompt injection.

Pre-computes exact liquidation price, bps distances, round-trip fee/spread costs,
net R-multiple, and position sizing in Python via ``build_venue_profile(venue_id)``
so small 4B-8B local models (with ``enable_thinking=False``) never perform
error-prone mental arithmetic on Module F risk checks.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Literal, Mapping

from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_ml.model_router.backends.transport import LLMRequest


def _normalize_side(side: str) -> str:
    s = str(side or "").strip().upper()
    if s in ("LONG", "BUY", "OPEN_LONG"):
        return "LONG"
    if s in ("SHORT", "SELL", "OPEN_SHORT"):
        return "SHORT"
    raise ValueError(f"Unsupported trade side: {side!r}")


def build_deterministic_risk_brief(
    symbol: str,
    side: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    leverage: int | float = 50,
    venue_id: str = "BINGX_MAINNET",
    equity_usdt: float = 1000.0,
    risk_pct: float = 0.5,
    *,
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    maker_tp_exit: bool = True,
    slippage_bps: float = 2.0,
    funding_rate_bps: float = 0.0,
    funding_cost_bps: float | None = None,
    observed_spread_bps: float | None = None,
    emergency_sl_price: float | None = None,
    scenario_eval: Any | None = None,
    passes_ev_floor: bool | None = None,
    p_hit_tp: float | None = None,
    sized_margin_vst: float | None = None,
    sized_qty: float | None = None,
    min_net_r_multiple: float = 1.0,
) -> dict[str, Any]:
    """Compute exact 50x isolated liquidation, asymmetric maker/taker costs, R-multiple, and sizing metrics."""
    entry = float(entry_price)
    sl = float(sl_price)
    tp = float(tp_price)
    lev = float(leverage)
    eq = float(equity_usdt)
    rpct = float(risk_pct)
    fund_bps = float(funding_cost_bps if funding_cost_bps is not None else funding_rate_bps)
    slip_bps = max(0.0, float(slippage_bps))
    min_r = float(min_net_r_multiple)

    for label, val in (
        ("entry_price", entry),
        ("sl_price", sl),
        ("tp_price", tp),
        ("leverage", lev),
        ("equity_usdt", eq),
        ("risk_pct", rpct),
        ("funding_cost_bps", fund_bps),
        ("slippage_bps", slip_bps),
        ("min_net_r_multiple", min_r),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{label} must be finite, got {val!r}")
    if entry <= 0.0 or sl <= 0.0 or tp <= 0.0:
        raise ValueError("entry_price, sl_price, and tp_price must be strictly positive")
    if emergency_sl_price is not None:
        emerg_val = float(emergency_sl_price)
        if not math.isfinite(emerg_val) or emerg_val <= 0.0:
            raise ValueError(f"emergency_sl_price must be finite and > 0, got {emergency_sl_price!r}")
    else:
        emerg_val = sl
    if lev < 1.0:
        raise ValueError(f"leverage must be >= 1, got {leverage!r}")
    if eq <= 0.0 or rpct <= 0.0:
        raise ValueError("equity_usdt and risk_pct must be strictly positive")

    norm_side = _normalize_side(side)
    ord_t = str(order_type or "LIMIT").strip().upper()
    if ord_t not in ("LIMIT", "MARKET"):
        ord_t = "LIMIT"
    venue = build_venue_profile(venue_id)
    spec = venue.get_spec(symbol)

    liq_price, liq_dist_pct, _ = venue.calc_isolated_liquidation(
        spec.symbol,
        norm_side,
        entry,
        lev,
    )
    liq_dist_bps = round(float(liq_dist_pct) * 100.0, 4)
    sl_dist_bps = round(abs(entry - sl) / entry * 10_000.0, 4)
    emerg_sl_dist_bps = round(abs(entry - emerg_val) / entry * 10_000.0, 4)
    tp_dist_bps = round(abs(tp - entry) / entry * 10_000.0, 4)
    has_separate_emergency_sl = bool(abs(emerg_val - sl) > 1e-9)

    if norm_side == "LONG":
        liq_before_sl = bool(sl < entry and float(liq_price) >= sl)
        emergency_liq_before_sl = bool(emerg_val < entry and float(liq_price) >= emerg_val)
    else:
        liq_before_sl = bool(sl > entry and float(liq_price) <= sl)
        emergency_liq_before_sl = bool(emerg_val > entry and float(liq_price) <= emerg_val)

    if observed_spread_bps is None:
        spread_bps = float(spec.typical_spread_bps)
    elif venue.allow_signal_spread_override:
        spread_bps = float(observed_spread_bps)
    else:
        spread_bps = max(float(observed_spread_bps), float(spec.typical_spread_bps))

    # Asymmetric Maker vs. Taker execution cost model (DR v2 Section 5.2)
    f_maker = float(venue.maker_fee_bps)
    f_taker = float(venue.taker_fee_bps)
    half_spread = 0.5 * spread_bps
    if ord_t == "LIMIT":
        c_in = f_maker
        win_cost_bps = round(
            c_in + (f_maker if maker_tp_exit else (f_taker + half_spread + slip_bps)),
            4,
        )
        lose_cost_bps = round(c_in + f_taker + half_spread + slip_bps, 4)
    else:
        c_in = f_taker + half_spread + slip_bps
        win_cost_bps = round(c_in + (f_maker if maker_tp_exit else c_in), 4)
        lose_cost_bps = round(c_in + f_taker + half_spread + slip_bps, 4)

    round_trip_cost_bps = round(0.5 * (win_cost_bps + lose_cost_bps), 4)
    net_r_multiple = round(
        (tp_dist_bps - win_cost_bps - fund_bps)
        / max(sl_dist_bps + lose_cost_bps + fund_bps, 1e-9),
        4,
    )
    p_be = round(
        (sl_dist_bps + lose_cost_bps + fund_bps)
        / max(tp_dist_bps + sl_dist_bps + lose_cost_bps - win_cost_bps, 1e-9),
        4,
    )

    eff_passes_ev_floor = passes_ev_floor
    eff_p_hit_tp = p_hit_tp
    if scenario_eval is not None:
        if eff_passes_ev_floor is None:
            raw_pass = (
                scenario_eval.get("passes_ev_floor")
                if isinstance(scenario_eval, Mapping)
                else getattr(scenario_eval, "passes_ev_floor", None)
            )
            if raw_pass is not None:
                eff_passes_ev_floor = bool(raw_pass)
        if eff_p_hit_tp is None:
            raw_p = (
                scenario_eval.get("p_hit_tp")
                if isinstance(scenario_eval, Mapping)
                else getattr(scenario_eval, "p_hit_tp", None)
            )
            if raw_p is not None and math.isfinite(float(raw_p)):
                eff_p_hit_tp = float(raw_p)

    if eff_passes_ev_floor is not None:
        positive_ev_after_costs = bool(eff_passes_ev_floor)
    elif eff_p_hit_tp is not None:
        positive_ev_after_costs = bool(float(eff_p_hit_tp) > p_be)
    else:
        positive_ev_after_costs = bool(net_r_multiple >= min_r)

    if sized_qty is not None and math.isfinite(float(sized_qty)) and float(sized_qty) > 0.0:
        recommended_qty = round(float(sized_qty), 6)
        notional_usdt = round(recommended_qty * entry, 4)
        isolated_margin_usdt = (
            round(float(sized_margin_vst), 4)
            if (sized_margin_vst is not None and math.isfinite(float(sized_margin_vst)) and float(sized_margin_vst) > 0.0)
            else round(notional_usdt / lev, 4)
        )
    elif sized_margin_vst is not None and math.isfinite(float(sized_margin_vst)) and float(sized_margin_vst) > 0.0:
        isolated_margin_usdt = round(float(sized_margin_vst), 4)
        notional_usdt = round(isolated_margin_usdt * lev, 4)
        recommended_qty = round(notional_usdt / entry, 6)
    else:
        risk_usdt = eq * (rpct / 100.0)
        stop_dist = max(abs(entry - sl), 1e-9)
        recommended_qty = round(risk_usdt / stop_dist, 6)
        notional_usdt = round(recommended_qty * entry, 4)
        isolated_margin_usdt = round(notional_usdt / lev, 4)

    return {
        "symbol": spec.symbol,
        "side": norm_side,
        "order_type": ord_t,
        "maker_tp_exit": bool(maker_tp_exit),
        "venue_id": venue.venue_id,
        "equity_usdt": eq,
        "leverage": lev,
        "entry_price": entry,
        "sl_price": sl,
        "requested_sl_price": sl,
        "requested_sl_dist_bps": sl_dist_bps,
        "emergency_sl_price": emerg_val,
        "emergency_sl_dist_bps": emerg_sl_dist_bps,
        "has_separate_emergency_sl": has_separate_emergency_sl,
        "emergency_liq_before_sl": emergency_liq_before_sl,
        "tp_price": tp,
        "tier1_mmr": float(spec.tier1_mmr),
        "typical_spread_bps": round(spread_bps, 4),
        "liq_price": float(liq_price),
        "liq_dist_bps": liq_dist_bps,
        "sl_dist_bps": sl_dist_bps,
        "tp_dist_bps": tp_dist_bps,
        "liq_before_sl": liq_before_sl,
        "win_cost_bps": win_cost_bps,
        "lose_cost_bps": lose_cost_bps,
        "funding_cost_bps": round(fund_bps, 4),
        "round_trip_cost_bps": round_trip_cost_bps,
        "p_be": p_be,
        "net_r_multiple": net_r_multiple,
        "passes_ev_floor": eff_passes_ev_floor,
        "positive_ev_after_costs": positive_ev_after_costs,
        "recommended_qty": recommended_qty,
        "notional_usdt": notional_usdt,
        "isolated_margin_usdt": isolated_margin_usdt,
    }


def format_deterministic_risk_brief(brief: Mapping[str, Any]) -> str:
    """Render deterministic Python risk metrics as a compact prompt block for CPU critic/operator."""
    req_sl = brief.get("requested_sl_price", brief["sl_price"])
    req_sl_bps = brief.get("requested_sl_dist_bps", brief["sl_dist_bps"])
    emerg_sl = brief.get("emergency_sl_price", req_sl)
    emerg_sl_bps = brief.get("emergency_sl_dist_bps", req_sl_bps)
    ev_floor_tag = (
        f"|passes_ev_floor={brief['passes_ev_floor']}"
        if brief.get("passes_ev_floor") is not None
        else ""
    )
    return (
        "DETERMINISTIC_RISK_BRIEF|"
        f"symbol={brief['symbol']}|side={brief['side']}|venue={brief['venue_id']}|"
        f"lev={brief['leverage']:.0f}x|mmr={brief['tier1_mmr']}|spread_bps={brief['typical_spread_bps']}|"
        f"liq_price={brief['liq_price']}|liq_dist_bps={brief['liq_dist_bps']}|"
        f"requested_sl_price={req_sl}|requested_sl_dist_bps={req_sl_bps}|"
        f"emergency_sl_price={emerg_sl}|emergency_sl_dist_bps={emerg_sl_bps}|"
        f"sl_dist_bps={brief['sl_dist_bps']}|tp_dist_bps={brief['tp_dist_bps']}|"
        f"liq_before_sl={brief['liq_before_sl']}|round_trip_cost_bps={brief['round_trip_cost_bps']}|"
        f"net_r_multiple={brief['net_r_multiple']}{ev_floor_tag}|positive_ev_after_costs={brief['positive_ev_after_costs']}|"
        f"recommended_qty={brief['recommended_qty']}|isolated_margin_usdt={brief['isolated_margin_usdt']}"
    )


def inject_deterministic_risk_brief(req: LLMRequest, brief: Mapping[str, Any]) -> LLMRequest:
    """Return a shallow-copied ``LLMRequest`` with ``DETERMINISTIC_RISK_BRIEF`` appended to ``p2_dynamic_tail``."""
    block = format_deterministic_risk_brief(brief)
    tail = f"{req.p2_dynamic_tail}\n\n{block}" if req.p2_dynamic_tail else block
    return replace(req, p2_dynamic_tail=tail)


__all__ = [
    "build_deterministic_risk_brief",
    "format_deterministic_risk_brief",
    "inject_deterministic_risk_brief",
]
