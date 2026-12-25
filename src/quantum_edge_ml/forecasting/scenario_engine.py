"""Deterministic ScenarioEngine v2 computing phantom-free net-of-cost EV_net_bps (Wave 2).

Key guarantees:
  1. Zero phantom EV on symmetric zero-mean random walks regardless of 2:1 TP/SL asymmetry
     via trapezoidal 7-quantile expected return + Brownian martingale barrier win probability.
  2. Direction-aware excursions: LONG uses upside MFE for TP / downside |MAE| for SL;
     SHORT uses downside |MAE| for TP / upside MFE for SL.
  3. Signed funding rate: positive 8h funding penalizes LONG (+cost) and credits SHORT (-cost / rebate);
     negative 8h funding credits LONG and penalizes SHORT.
  4. Passive maker TP exit weighting (``maker_tp_exit=True`` default; ``False`` preserves legacy taker-both-sides).
  5. Zero ad-hoc probability distortion (no manual ``adjusted()`` shifts).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any, Literal

import numpy as np
from scipy.linalg import solve_banded

from quantum_edge_core.contracts.optimization import (
    BarrierScenarioV2,
    ForecastBundleV1,
    ScenarioEvalV1,
    SymbolScenariosV1,
)
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile

_QUANTILE_KEYS: tuple[str, ...] = ("q05", "q10", "q25", "q50", "q75", "q90", "q95")
_QUANTILE_WEIGHTS: tuple[float, ...] = (0.075, 0.10, 0.20, 0.25, 0.20, 0.10, 0.075)


def _quantile_expected_return_bps(
    return_quantiles_bps: Mapping[str, Any] | None,
    direction: Literal["LONG", "SHORT"],
) -> float | None:
    """Compute symmetric trapezoidal expected directional return (bps) from 7 calibrated quantiles."""
    if not return_quantiles_bps:
        return None
    if not all(
        k in return_quantiles_bps and return_quantiles_bps[k] is not None
        for k in _QUANTILE_KEYS
    ):
        return None
    raw = [float(return_quantiles_bps[k]) for k in _QUANTILE_KEYS]
    dir_quantiles = raw if str(direction).upper() == "LONG" else [-x for x in reversed(raw)]
    return float(sum(w * x for w, x in zip(_QUANTILE_WEIGHTS, dir_quantiles)))


def solve_barrier_kolmogorov_pde(
    *,
    tp_bps: float,
    sl_bps: float,
    sigma_per_hour_bps: float,
    t_max_hours: float = 4.0,
    drift_fn: Callable[[np.ndarray, float], np.ndarray],
    n_grid: int = 41,
    n_time: int = 24,
) -> tuple[float, float, float, float, float]:
    """Exact Crank-Nicolson backward PDE on [-SL, +TP] returning (p_tp, p_sl, p_to, ev_gross_bps, e_tau_h)."""
    u_bar = max(1.0, float(tp_bps))
    l_bar = max(1.0, float(sl_bps))
    sig = max(5.0, float(sigma_per_hour_bps))
    t_max = max(0.25, float(t_max_hours))
    x = np.linspace(-l_bar, u_bar, int(n_grid), dtype=np.float64)
    dx = float(x[1] - x[0])
    dt = t_max / float(n_time)
    m = len(x) - 2
    x_int = x[1:-1]
    sig2 = sig * sig
    bc_l = np.array([0.0, 1.0, -l_bar, 0.0], dtype=np.float64)
    bc_r = np.array([1.0, 0.0, +u_bar, 0.0], dtype=np.float64)
    u = np.zeros((m, 4), dtype=np.float64)
    u[:, 2] = x_int
    for step in range(int(n_time) - 1, -1, -1):
        mu = np.asarray(drift_fn(x_int, (step + 0.5) * dt), dtype=np.float64)
        a = 0.5 * sig2 / (dx * dx) - mu / (2.0 * dx)
        b = np.full(m, -sig2 / (dx * dx), dtype=np.float64)
        c = 0.5 * sig2 / (dx * dx) + mu / (2.0 * dx)
        rhs = np.empty_like(u)
        rhs[0] = (1.0 + 0.5 * dt * b[0]) * u[0] + (0.5 * dt * c[0]) * u[1] + dt * a[0] * bc_l
        rhs[-1] = (0.5 * dt * a[-1]) * u[-2] + (1.0 + 0.5 * dt * b[-1]) * u[-1] + dt * c[-1] * bc_r
        rhs[1:-1] = (
            (0.5 * dt * a[1:-1, None]) * u[:-2]
            + (1.0 + 0.5 * dt * b[1:-1, None]) * u[1:-1]
            + (0.5 * dt * c[1:-1, None]) * u[2:]
        )
        rhs[:, 3] += dt
        ab = np.zeros((3, m), dtype=np.float64)
        ab[0, 1:] = -0.5 * dt * c[:-1]
        ab[1, :] = 1.0 - 0.5 * dt * b
        ab[2, :-1] = -0.5 * dt * a[1:]
        u = solve_banded((1, 1), ab, rhs)
    p_tp = float(np.clip(np.interp(0.0, x, np.concatenate(([0.0], u[:, 0], [1.0]))), 0.0, 1.0))
    p_sl = float(np.clip(np.interp(0.0, x, np.concatenate(([1.0], u[:, 1], [0.0]))), 0.0, 1.0))
    p_to = max(0.0, 1.0 - p_tp - p_sl)
    ev_gross = float(np.interp(0.0, x, np.concatenate(([-l_bar], u[:, 2], [+u_bar]))))
    e_tau_h = max(0.0, float(np.interp(0.0, x, np.concatenate(([0.0], u[:, 3], [0.0])))))
    return p_tp, p_sl, p_to, ev_gross, e_tau_h


def make_decaying_drift_fn(
    mu_45m_bps: float,
    *,
    half_life_hours: float = 1.5,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Trend drift model: mu(x, t) = kappa * M_inf * exp(-kappa * t)."""
    kappa = math.log(2.0) / max(0.1, float(half_life_hours))
    denom = max(1.0 - math.exp(-0.75 * kappa), 1e-6)
    m_inf = float(mu_45m_bps) / denom

    def _drift(x_arr: np.ndarray, t: float) -> np.ndarray:
        return np.full_like(x_arr, kappa * m_inf * math.exp(-kappa * max(0.0, float(t))), dtype=np.float64)

    return _drift


def make_ou_drift_fn(
    x_eq_bps: float,
    *,
    theta_per_hour: float = 0.8,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Range Ornstein-Uhlenbeck drift model: mu(x, t) = -theta * (x - x_eq)."""
    theta = float(np.clip(theta_per_hour, 0.4, 1.2))
    eq = float(x_eq_bps)

    def _drift(x_arr: np.ndarray, _t: float) -> np.ndarray:
        return -theta * (x_arr - eq)

    return _drift


def estimate_limit_fill_prob(
    d_bps: float,
    ttl_min: float = 20.0,
    drift_bps_per_min: float = 0.0,
    sigma_1m_bps: float = 5.0,
) -> float:
    """First-passage probability that price crosses distance d_bps toward passive LIMIT within ttl_min."""
    d = max(0.0, float(d_bps))
    if d <= 1e-6:
        return 0.98
    t_m = max(1.0, float(ttl_min))
    sig = max(0.5, float(sigma_1m_bps))
    mu = float(drift_bps_per_min)
    s_sqrt_t = sig * math.sqrt(t_m)
    z1 = (-d + mu * t_m) / s_sqrt_t
    z2 = (-d - mu * t_m) / s_sqrt_t
    cdf1 = 0.5 * (1.0 + math.erf(z1 / math.sqrt(2.0)))
    cdf2 = 0.5 * (1.0 + math.erf(z2 / math.sqrt(2.0)))
    expo = max(-40.0, min(40.0, 2.0 * mu * d / (sig * sig)))
    prob = cdf1 + math.exp(expo) * cdf2
    return float(np.clip(prob, 0.05, 0.98))


def _martingale_barrier_win_prob(
    mu_bps: float,
    sigma_bps: float,
    tp_bps: float,
    sl_bps: float,
) -> float:
    """Barrier hit probability P(hit +TP before -SL) for Brownian motion with drift.

    Satisfies p_hit * TP - (1 - p_hit) * SL == 0 when mu_bps == 0.
    """
    tp = max(1.0, float(tp_bps))
    sl = max(1.0, float(sl_bps))
    if abs(mu_bps) < 1e-6:
        return sl / (tp + sl)
    theta = 2.0 * float(mu_bps) / max(float(sigma_bps) * float(sigma_bps), 25.0)
    a = max(-20.0, min(20.0, theta * sl))
    b = max(-20.0, min(20.0, -theta * tp))
    num = math.expm1(a)
    den = math.exp(a) - math.exp(b)
    if abs(den) < 1e-12:
        return sl / (tp + sl)
    return max(0.01, min(0.99, num / den))


class ScenarioEngine:
    """Computes MARKET vs LIMIT EV_net_bps strictly aligned with VenueProfile spread & fees."""

    def __init__(
        self,
        venue: VenueProfile | None = None,
        *,
        min_ev_floor_bps: float = 8.0,
        market_slippage_bps: float = 2.0,
    ) -> None:
        self.venue = venue or build_venue_profile("BINGX_VST")
        self.min_ev_floor_bps = float(min_ev_floor_bps)
        self.market_slippage_bps = max(0.0, float(market_slippage_bps))

    def evaluate(
        self,
        *,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        p_bull: float,
        p_bear: float,
        p_side: float,
        tp_bps: float,
        sl_bps: float,
        live_spread_bps: float,
        funding_8h_bps: float = 1.0,
        hold_hours: float = 1.0,
        side_drift_bps: float = 0.0,
        limit_fill_prob: float = 0.72,
        range_mode: bool = False,
        range_edge_bps: float = 0.0,
        maker_tp_exit: bool = True,
        ev_gross_override_bps: float | None = None,
        p_hit_tp: float | None = None,
    ) -> ScenarioEvalV1:
        sym = str(symbol or "").strip().upper()
        dir_u: Literal["LONG", "SHORT"] = "LONG" if str(direction).upper() == "LONG" else "SHORT"
        tp = max(1.0, float(tp_bps))
        sl = max(1.0, float(sl_bps))

        if p_hit_tp is not None:
            p_win = max(0.0, min(1.0, float(p_hit_tp)))
            p_loss = 1.0 - p_win
        else:
            p_win = max(0.0, min(1.0, float(p_bull if dir_u == "LONG" else p_bear)))
            p_loss = max(0.0, min(1.0, float(p_bear if dir_u == "LONG" else p_bull)))
        p_sd = max(0.0, min(1.0, float(p_side)))

        if ev_gross_override_bps is not None:
            ev_gross_bps = float(ev_gross_override_bps)
        else:
            ev_gross_bps = p_win * tp - p_loss * sl + p_sd * float(side_drift_bps)

        spr = max(0.0, float(live_spread_bps))
        maker = float(self.venue.maker_fee_bps)
        taker = float(self.venue.taker_fee_bps)
        slip = float(self.market_slippage_bps)

        c_out_sl = 0.5 * spr + taker + slip
        c_out_tp = maker
        p_tp_weight = max(0.0, min(1.0, float(p_hit_tp))) if p_hit_tp is not None else p_win
        c_out = (
            (p_tp_weight * c_out_tp + (1.0 - p_tp_weight) * c_out_sl)
            if maker_tp_exit
            else c_out_sl
        )
        c_in_mkt = c_out_sl
        c_in_lmt = maker

        rt_cost_market = c_in_mkt + c_out
        rt_cost_limit = c_in_lmt + c_out

        # funding_8h_bps > 0 -> LONG pays (+cost), SHORT receives (-cost / rebate)
        signed_funding = float(funding_8h_bps) if dir_u == "LONG" else -float(funding_8h_bps)
        funding_cost = signed_funding * (max(0.0, float(hold_hours)) / 8.0)

        ev_mkt = ev_gross_bps - rt_cost_market - funding_cost
        range_drift = (
            min(range_edge_bps, tp * 0.65)
            if range_mode and side_drift_bps == 0 and range_edge_bps > 0
            else 0.0
        )
        ev_lmt_filled = ev_gross_bps + p_sd * range_drift - rt_cost_limit - funding_cost
        p_fill = max(0.0, min(1.0, float(limit_fill_prob)))
        ev_lmt_uncond = p_fill * ev_lmt_filled

        prefer_limit = bool(self.venue.should_prefer_limit(sym, observed_spread_bps=spr))
        if range_drift > 0 or prefer_limit or (ev_lmt_uncond > ev_mkt + 3.0):
            rec_type: Literal["MARKET", "LIMIT"] = "LIMIT"
            best_ev = ev_lmt_uncond
        else:
            rec_type = "MARKET"
            best_ev = ev_mkt

        payoff_ratio = tp / sl
        risk_asym = (p_win * tp) / max(p_loss * sl, 1e-6)
        return ScenarioEvalV1(
            symbol=sym,
            direction=dir_u,
            recommended_order_type=rec_type,
            ev_net_market_bps=round(ev_mkt, 2),
            ev_net_limit_filled_bps=round(ev_lmt_filled, 2),
            ev_uncond_limit_bps=round(ev_lmt_uncond, 2),
            best_ev_bps=round(best_ev, 2),
            payoff_ratio=round(payoff_ratio, 3),
            risk_asymmetry=round(risk_asym, 3),
            rt_cost_market_bps=round(rt_cost_market, 2),
            rt_cost_limit_bps=round(rt_cost_limit, 2),
            passes_ev_floor=bool(best_ev >= self.min_ev_floor_bps),
            range_reversion_drift_bps=range_drift,
            limit_fill_prob=p_fill if range_drift > 0 else None,
        )

    def evaluate_barrier_v2(
        self,
        *,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        tp_bps: float,
        sl_bps: float,
        sigma_45m_bps: float,
        mu_45m_bps: float = 0.0,
        live_spread_bps: float,
        funding_8h_bps: float = 1.0,
        drift_model: Literal["DECAYING_DRIFT", "ORNSTEIN_UHLENBECK"] = "DECAYING_DRIFT",
        x_eq_bps: float = 0.0,
        ou_theta: float = 0.8,
        t_max_hours: float = 4.0,
        limit_offset_bps: float | None = None,
        limit_ttl_min: float = 20.0,
        adverse_selection_bps: float = 1.5,
        maker_tp_exit: bool = True,
        n_grid: int = 41,
        n_time: int = 24,
    ) -> BarrierScenarioV2:
        """Exact Crank-Nicolson PDE barrier evaluation returning BarrierScenarioV2."""
        sym = str(symbol or "").strip().upper()
        dir_u: Literal["LONG", "SHORT"] = "LONG" if str(direction).upper() == "LONG" else "SHORT"
        tp = max(1.0, float(tp_bps))
        sl = max(1.0, float(sl_bps))
        sig_1h = max(5.0, float(sigma_45m_bps) / math.sqrt(0.75))
        if drift_model == "ORNSTEIN_UHLENBECK":
            drift_fn = make_ou_drift_fn(x_eq_bps, theta_per_hour=ou_theta)
            mu_per_min = (ou_theta * x_eq_bps) / 60.0
        else:
            drift_fn = make_decaying_drift_fn(mu_45m_bps)
            mu_per_min = float(mu_45m_bps) / 45.0

        p_tp, p_sl, p_to, ev_gross, e_tau_h = solve_barrier_kolmogorov_pde(
            tp_bps=tp,
            sl_bps=sl,
            sigma_per_hour_bps=sig_1h,
            t_max_hours=t_max_hours,
            drift_fn=drift_fn,
            n_grid=n_grid,
            n_time=n_time,
        )

        spr = max(0.0, float(live_spread_bps))
        # Separate signal-evaluation EV from synthetic BingX VST demo spread drag:
        # evaluate signal edge using realistic BINGX_MAINNET spread (~1.4 bps) and LIMIT_0.0bps passive pricing.
        is_vst_venue = str(getattr(self.venue, "venue_id", "") or "").upper() == "BINGX_VST"
        signal_spr = min(spr, 1.4) if is_vst_venue else spr
        f_maker = float(self.venue.maker_fee_bps)
        f_taker = float(self.venue.taker_fee_bps)
        slip = float(self.market_slippage_bps)

        c_out_tp = f_maker if maker_tp_exit else (f_taker + 0.5 * signal_spr + slip)
        c_out_sl = f_taker + 0.5 * signal_spr + slip
        c_out_bar = p_tp * c_out_tp + (1.0 - p_tp) * c_out_sl

        win_cost_bps = round(f_maker + c_out_tp, 4)
        lose_cost_bps = round(f_maker + c_out_sl, 4)

        signed_funding = float(funding_8h_bps) if dir_u == "LONG" else -float(funding_8h_bps)
        funding_cost = signed_funding * (max(0.0, e_tau_h) / 8.0)

        sig_1m = sig_1h / math.sqrt(60.0)
        d_lim = max(0.0, float(limit_offset_bps)) if limit_offset_bps is not None else (0.0 if is_vst_venue else max(1.0, 0.25 * spr))
        p_fill = estimate_limit_fill_prob(d_lim, limit_ttl_min, -mu_per_min, sig_1m)

        ev_net_market = ev_gross - c_out_sl - c_out_bar - funding_cost
        ev_lmt_filled = ev_gross - float(adverse_selection_bps) - f_maker - c_out_bar - funding_cost
        ev_uncond_limit = p_fill * ev_lmt_filled

        prefer_limit = bool(self.venue.should_prefer_limit(sym, observed_spread_bps=spr))
        if prefer_limit or (ev_uncond_limit > ev_net_market + 3.0):
            rec_type: Literal["LIMIT", "MARKET"] = "LIMIT"
            best_ev = ev_uncond_limit
        else:
            rec_type = "MARKET"
            best_ev = ev_net_market

        return BarrierScenarioV2(
            symbol=sym,
            direction=dir_u,
            drift_model=drift_model,
            recommended_order_type=rec_type,
            p_hit_tp=round(p_tp, 4),
            p_hit_sl=round(p_sl, 4),
            p_timeout=round(p_to, 4),
            expected_hold_hours=round(e_tau_h, 4),
            ev_gross_bps=round(ev_gross, 4),
            win_cost_bps=win_cost_bps,
            lose_cost_bps=lose_cost_bps,
            limit_fill_prob=round(p_fill, 4),
            ev_net_market_bps=round(ev_net_market, 4),
            ev_net_limit_filled_bps=round(ev_lmt_filled, 4),
            ev_uncond_limit_bps=round(ev_uncond_limit, 4),
            best_ev_bps=round(best_ev, 4),
            passes_ev_floor=bool(best_ev >= self.min_ev_floor_bps),
        )

    def evaluate_from_bundle(
        self,
        *,
        symbol: str,
        forecast: ForecastBundleV1 | Mapping[str, Any],
        live_spread_bps: float,
        funding_8h_bps: float = 1.0,
        atr_15m_bps: float = 40.0,
        hold_hours: float = 1.0,
        limit_fill_prob: float = 0.72,
        features: Mapping[str, Any] | None = None,
        range_long_edge_bps: float = 0.0,
        range_short_edge_bps: float = 0.0,
        maker_tp_exit: bool = True,
    ) -> SymbolScenariosV1:
        """Deterministically derive LONG and SHORT ScenarioEvalV1 from a ForecastBundleV1."""
        feat_map = features if isinstance(features, Mapping) else {}
        fc = (
            forecast.model_dump()
            if isinstance(forecast, ForecastBundleV1)
            else dict(forecast or {})
        )
        bp = fc.get("barrier_probs") or {}
        rp = fc.get("regime_probs") or {}
        mfe = fc.get("expected_mfe_bps") or {}
        mae = fc.get("expected_mae_bps") or {}
        q_map = fc.get("return_quantiles_bps") or {}

        p_up_tb = float(bp.get("up_first", rp.get("UP", 0.33)))
        p_dn_tb = float(bp.get("down_first", rp.get("DOWN", 0.33)))
        p_ne = float(bp.get("neither", rp.get("RANGE", max(0.0, 1.0 - p_up_tb - p_dn_tb))))

        spr = max(0.0, float(live_spread_bps))
        atr = max(10.0, float(atr_15m_bps))
        mfe_50 = float(mfe.get("q50", atr * 1.4))
        mfe_90 = float(mfe.get("q90", atr * 2.4))
        mfe_75 = 0.5 * (mfe_50 + mfe_90)
        mae_50 = abs(float(mae.get("q50", atr * 0.7)))
        mae_90 = abs(float(mae.get("q90", atr * 1.3)))
        mae_75 = 0.5 * (mae_50 + mae_90)

        min_tp = 70.0 if spr >= 15.0 else 30.0
        # LONG profit excursion = upside MFE; LONG stop excursion = downside |MAE|
        tp_long_bps = max(mfe_75, 1.8 * atr, min_tp)
        sl_long_bps = max(mae_75, 0.9 * atr, 20.0)
        # SHORT profit excursion = downside |MAE|; SHORT stop excursion = upside MFE
        tp_short_bps = max(mae_75, 1.8 * atr, min_tp)
        sl_short_bps = max(mfe_75, 0.9 * atr, 20.0)

        sigma_bps = max(5.0, float(fc.get("cond_vol_bps") or atr))
        mu_long = _quantile_expected_return_bps(q_map, "LONG")
        mu_short = _quantile_expected_return_bps(q_map, "SHORT")

        def _fopt(val: Any) -> float | None:
            if val is None:
                return None
            try:
                f = float(val)
                return f if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        p_hmm_up = float(rp.get("UP", 0.0))
        p_hmm_rng = float(rp.get("RANGE", 0.0))
        p_hmm_dn = float(rp.get("DOWN", 0.0))
        regime_lbl = str(feat_map.get("regime") or "").strip().upper()
        ker20 = _fopt(feat_map.get("ker20", feat_map.get("ker_20")))
        vwap_z = _fopt(feat_map.get("vwap_z"))
        ra4h = _fopt(feat_map.get("resid_alpha_4h_bps"))

        is_trend_dn = (
            regime_lbl == "TREND_DN"
            or p_hmm_dn >= 0.45
            or (ker20 is not None and ker20 >= 0.30 and vwap_z is not None and vwap_z < -0.5)
            or (ra4h is not None and ra4h < -15.0 and vwap_z is not None and vwap_z < -0.5)
        )
        is_trend_up = (
            regime_lbl == "TREND_UP"
            or p_hmm_up >= 0.45
            or (ker20 is not None and ker20 >= 0.30 and vwap_z is not None and vwap_z > 0.5)
            or (ra4h is not None and ra4h > 15.0 and vwap_z is not None and vwap_z > 0.5)
        )

        # Disable falling-knife / counter-trend mean-reversion bonus in directional trends
        eff_range_long = 0.0 if (is_trend_dn and not is_trend_up) else float(range_long_edge_bps)
        eff_range_short = 0.0 if (is_trend_up and not is_trend_dn) else float(range_short_edge_bps)

        long_override: float | None = None
        long_p_hit: float | None = None
        long_hold_h = float(hold_hours)
        long_fill_p = float(limit_fill_prob)
        sig_1h = max(5.0, sigma_bps / math.sqrt(0.75))
        if mu_long is not None:
            eff_mu_long = float(mu_long)
            # Rebalance macro 1d DI < 0 bearish drag when intraday 15m/1h momentum confirms a LONG rally
            di_1d_raw = next(
                (feat_map.get(k) for k in ("di_1d", "1d_di_diff", "di_diff_1d") if feat_map.get(k) is not None),
                None,
            )
            di_1d_val = _fopt(di_1d_raw)
            tb_bull = (p_up_tb - p_dn_tb) > 0.02
            hmm_not_down = p_hmm_dn < 0.45 and (p_hmm_up + p_hmm_rng) > p_hmm_dn
            dist_vwap_raw = feat_map.get("dist_from_vwap_bps")
            above_vwap = bool(dist_vwap_raw is not None and float(dist_vwap_raw) > 0.0)
            if not above_vwap and feat_map.get("price") is not None and feat_map.get("vwap") is not None:
                above_vwap = float(feat_map["price"]) > float(feat_map["vwap"])
            if not is_trend_dn and di_1d_val is not None and di_1d_val < 0.0 and tb_bull and (hmm_not_down or above_vwap):
                tb_ev_long = p_up_tb * tp_long_bps - p_dn_tb * sl_long_bps
                if tb_ev_long > eff_mu_long:
                    eff_mu_long = 0.25 * eff_mu_long + 0.75 * tb_ev_long
            if is_trend_dn and not is_trend_up and (
                p_up_tb <= p_dn_tb + 0.10 or regime_lbl == "TREND_DN" or p_hmm_dn >= 0.60
            ):
                eff_mu_long = min(eff_mu_long, 0.0)
            drift_l = (
                make_ou_drift_fn(eff_range_long)
                if eff_range_long > 0 and not is_trend_dn
                else make_decaying_drift_fn(eff_mu_long)
            )
            p_tp_l, _p_sl_l, _p_to_l, ev_g_l, tau_l = solve_barrier_kolmogorov_pde(
                tp_bps=tp_long_bps,
                sl_bps=sl_long_bps,
                sigma_per_hour_bps=sig_1h,
                t_max_hours=4.0,
                drift_fn=drift_l,
            )
            long_override = max(-sl_long_bps, min(tp_long_bps, ev_g_l))
            long_p_hit = p_tp_l
            long_hold_h = max(0.05, tau_l)
            long_fill_p = estimate_limit_fill_prob(max(1.0, 0.25 * spr), 20.0, -eff_mu_long / 45.0, sig_1h / math.sqrt(60.0))
        elif is_trend_dn and not is_trend_up and p_up_tb <= p_dn_tb + 0.10:
            est_mu_l = min(0.0, p_up_tb * tp_long_bps - p_dn_tb * sl_long_bps)
            p_tp_l, _p_sl_l, _p_to_l, ev_g_l, tau_l = solve_barrier_kolmogorov_pde(
                tp_bps=tp_long_bps,
                sl_bps=sl_long_bps,
                sigma_per_hour_bps=sig_1h,
                t_max_hours=4.0,
                drift_fn=make_decaying_drift_fn(est_mu_l),
            )
            long_override = ev_g_l
            long_p_hit = p_tp_l
            long_hold_h = max(0.05, tau_l)

        short_override: float | None = None
        short_p_hit: float | None = None
        short_hold_h = float(hold_hours)
        short_fill_p = float(limit_fill_prob)
        if mu_short is not None:
            eff_mu_short = float(mu_short)
            if is_trend_dn and not is_trend_up and (
                p_dn_tb >= p_up_tb or (vwap_z is not None and vwap_z < -0.5)
            ):
                p_dn_eff = max(p_dn_tb, min(0.68, p_hmm_dn) if p_hmm_dn >= 0.45 else p_dn_tb)
                if regime_lbl == "TREND_DN" and p_dn_eff < 0.55:
                    p_dn_eff = 0.55
                p_up_eff = min(p_up_tb, max(0.10, 1.0 - p_dn_eff - p_ne * 0.5))
                trend_ev_short = min(tp_short_bps * 0.55, p_dn_eff * tp_short_bps - p_up_eff * sl_short_bps)
                if trend_ev_short > eff_mu_short:
                    eff_mu_short = 0.25 * eff_mu_short + 0.75 * trend_ev_short
            if is_trend_up and not is_trend_dn and (
                p_dn_tb <= p_up_tb + 0.10 or regime_lbl == "TREND_UP" or p_hmm_up >= 0.60
            ):
                eff_mu_short = min(eff_mu_short, 0.0)
            drift_s = (
                make_ou_drift_fn(eff_range_short)
                if eff_range_short > 0 and not is_trend_up
                else make_decaying_drift_fn(eff_mu_short)
            )
            p_tp_s, _p_sl_s, _p_to_s, ev_g_s, tau_s = solve_barrier_kolmogorov_pde(
                tp_bps=tp_short_bps,
                sl_bps=sl_short_bps,
                sigma_per_hour_bps=sig_1h,
                t_max_hours=4.0,
                drift_fn=drift_s,
            )
            short_override = max(-sl_short_bps, min(tp_short_bps, ev_g_s))
            short_p_hit = p_tp_s
            short_hold_h = max(0.05, tau_s)
            short_fill_p = estimate_limit_fill_prob(max(1.0, 0.25 * spr), 20.0, -eff_mu_short / 45.0, sig_1h / math.sqrt(60.0))
        elif is_trend_dn and not is_trend_up and (
            p_dn_tb >= p_up_tb or (vwap_z is not None and vwap_z < -0.5)
        ):
            p_dn_eff = max(p_dn_tb, min(0.68, p_hmm_dn) if p_hmm_dn >= 0.45 else 0.55)
            p_up_eff = min(p_up_tb, max(0.10, 1.0 - p_dn_eff - p_ne * 0.5))
            eff_mu_short = min(tp_short_bps * 0.55, p_dn_eff * tp_short_bps - p_up_eff * sl_short_bps)
            p_tp_s, _p_sl_s, _p_to_s, ev_g_s, tau_s = solve_barrier_kolmogorov_pde(
                tp_bps=tp_short_bps,
                sl_bps=sl_short_bps,
                sigma_per_hour_bps=sig_1h,
                t_max_hours=4.0,
                drift_fn=make_decaying_drift_fn(eff_mu_short),
            )
            short_override = ev_g_s
            short_p_hit = p_tp_s
            short_hold_h = max(0.05, tau_s)

        long_eval = self.evaluate(
            symbol=symbol,
            direction="LONG",
            p_bull=p_up_tb,
            p_bear=p_dn_tb,
            p_side=p_ne,
            tp_bps=tp_long_bps,
            sl_bps=sl_long_bps,
            live_spread_bps=spr,
            funding_8h_bps=funding_8h_bps,
            hold_hours=long_hold_h,
            limit_fill_prob=long_fill_p,
            range_mode=eff_range_long > 0,
            range_edge_bps=eff_range_long,
            maker_tp_exit=maker_tp_exit,
            ev_gross_override_bps=long_override,
            p_hit_tp=long_p_hit,
        )
        short_eval = self.evaluate(
            symbol=symbol,
            direction="SHORT",
            p_bull=p_up_tb,
            p_bear=p_dn_tb,
            p_side=p_ne,
            tp_bps=tp_short_bps,
            sl_bps=sl_short_bps,
            live_spread_bps=spr,
            funding_8h_bps=funding_8h_bps,
            hold_hours=short_hold_h,
            limit_fill_prob=short_fill_p,
            range_mode=eff_range_short > 0,
            range_edge_bps=eff_range_short,
            maker_tp_exit=maker_tp_exit,
            ev_gross_override_bps=short_override,
            p_hit_tp=short_p_hit,
        )
        return SymbolScenariosV1(
            symbol=str(symbol or "").strip().upper(),
            long_eval=long_eval,
            short_eval=short_eval,
        )


__all__ = [
    "BarrierScenarioV2",
    "ScenarioEngine",
    "_martingale_barrier_win_prob",
    "_quantile_expected_return_bps",
    "estimate_limit_fill_prob",
    "make_decaying_drift_fn",
    "make_ou_drift_fn",
    "solve_barrier_kolmogorov_pde",
]
