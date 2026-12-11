"""Deterministic 50x isolated-margin risk & EV calculator for local LLM prompt injection.

Pre-computes exact liquidation price, bps distances, round-trip fee/spread costs,
net R-multiple, and position sizing in Python via ``build_venue_profile(venue_id)``
so small 4B-8B local models (with ``enable_thinking=False``) never perform
error-prone mental arithmetic on Module F risk checks.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping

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
    funding_rate_bps: float = 0.0,
    observed_spread_bps: float | None = None,
    emergency_sl_price: float | None = None,
    scenario_eval: Any | None = None,
    min_net_r_multiple: float = 1.0,
) -> dict[str, Any]:
    """Compute exact 50x isolated liquidation, cost drag, R-multiple, and sizing metrics.

    Separates ``requested_sl_price`` (planned thesis invalidation) from ``emergency_sl_price``
    (wide exchange emergency SL beyond hedge trigger) so local critics never flag false
    ``VETO_DATA_CONFLICT``. Binds ``positive_ev_after_costs`` to ``net_r_multiple >= 1.0``
    and ``passes_ev_floor`` (when ``scenario_eval`` is provided).
    """
    entry = float(entry_price)
    sl = float(sl_price)
    tp = float(tp_price)
    lev = float(leverage)
    eq = float(equity_usdt)
    rpct = float(risk_pct)
    fund_bps = float(funding_rate_bps)
    min_r = float(min_net_r_multiple)

    for label, val in (
        ("entry_price", entry),
        ("sl_price", sl),
        ("tp_price", tp),
        ("leverage", lev),
        ("equity_usdt", eq),
        ("risk_pct", rpct),
        ("funding_rate_bps", fund_bps),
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

    round_trip_fee_bps = 2.0 * float(venue.taker_fee_bps)
    round_trip_cost_bps = round(round_trip_fee_bps + spread_bps, 4)
    breakeven_bps = round(round_trip_cost_bps + fund_bps, 4)

    net_r_multiple = round(
        (tp_dist_bps - breakeven_bps) / max(sl_dist_bps + breakeven_bps, 1e-9),
        4,
    )
    passes_ev_floor: bool | None = None
    if scenario_eval is not None:
        if isinstance(scenario_eval, Mapping):
            raw_pass = scenario_eval.get("passes_ev_floor")
        else:
            raw_pass = getattr(scenario_eval, "passes_ev_floor", None)
        if raw_pass is not None:
            passes_ev_floor = bool(raw_pass)

    positive_ev_after_costs = bool(
        net_r_multiple >= min_r and (passes_ev_floor is not False)
    )

    risk_usdt = eq * (rpct / 100.0)
    stop_dist = max(abs(entry - sl), 1e-9)
    recommended_qty = round(risk_usdt / stop_dist, 6)
    notional_usdt = round(recommended_qty * entry, 4)
    isolated_margin_usdt = round(notional_usdt / lev, 4)

    return {
        "symbol": spec.symbol,
        "side": norm_side,
        "venue_id": venue.venue_id,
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
        "round_trip_cost_bps": round_trip_cost_bps,
        "net_r_multiple": net_r_multiple,
        "passes_ev_floor": passes_ev_floor,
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
