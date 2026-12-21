"""Indicator Arena v2.0 Statistical Evaluation Engine (DR v2.0 Stage 3).

Implements institutional-grade, leakage-free indicator auditing:
  - Horizon IC / ICIR / Empirical Half-Life (`tau_1/2`) -> `5S_WATCHER_ONLY` vs `HERMES_SNAPSHOT`
  - Multicollinearity & VIF audit (`|Spearman rho| >= 0.75` duplicate detection + exact VIF)
  - Benjamini-Hochberg FDR (`q <= 0.05`) & Deflated Sharpe Ratio (Bailey & López de Prado 2014)
  - DualVenueExecutionSimulator (`BINGX_MAINNET` vs `BINGX_VST`, LIMIT vs MARKET costs)
  - Role Scoring (`Entry`, `Exit`, `Risk-Veto`, `Sizing`), LOO/AOI Ablation over `PurgedWalkForwardCV`
  - Hansen SPA + Holm-Bonferroni integration via `alpha_attribution.py`
  - Regime Stratification (`TREND`, `RANGE`, `VOL_BREAKOUT`, `LOW_LIQ_ASIA`)
  - Honest Data Provenance tagging (`TRACK1_OHLCV_ONLY` vs `TRACK2_REQUIRED` — never fakes L2)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.alpha_attribution import (
    hansen_spa_test,
    holm_bonferroni_adjust,
)
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile
from quantum_edge_ml.forecasting.purged_cv import (
    CombinatorialPurgedKFoldCV,
    PurgedWalkForwardCV,
    compute_cscv_pbo,
    compute_deflated_sharpe_and_mintrl,
    compute_spectral_n_eff,
)

DEFAULT_HORIZONS_MIN: tuple[int, ...] = (1, 3, 5, 15, 30, 60, 240, 720)

IndicatorVerdict = Literal["KEEP", "REFACTOR", "PRUNE", "ADD", "WATCHER_ONLY", "TRACK2_REQUIRED"]
IndicatorRole = Literal["Entry", "Exit", "Risk-Veto", "Sizing"]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF (no scipy dependency)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Average-tie ranking in pure NumPy (matches scipy.stats.rankdata)."""
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 5:
        return 0.0
    rx = _rankdata(xv)
    ry = _rankdata(yv)
    rx = rx - np.mean(rx)
    ry = ry - np.mean(ry)
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def compute_ic_and_halflife(
    feature_series: Sequence[float] | np.ndarray,
    forward_returns_by_horizon_min: Mapping[int, Sequence[float] | np.ndarray],
    *,
    n_blocks: int = 8,
) -> dict[str, Any]:
    """Compute Spearman IC(h), block-ICIR(h), two-sided p-value, and empirical half-life `tau_1/2`."""
    x_all = np.asarray(feature_series, dtype=np.float64)
    horizons = sorted(int(h) for h in forward_returns_by_horizon_min.keys())
    by_horizon: dict[int, dict[str, float]] = {}

    for h in horizons:
        y_all = np.asarray(forward_returns_by_horizon_min[h], dtype=np.float64)
        n = min(len(x_all), len(y_all))
        xv = x_all[:n]
        yv = y_all[:n]
        mask = np.isfinite(xv) & np.isfinite(yv)
        xc, yc = xv[mask], yv[mask]
        n_eff = len(xc)
        if n_eff < 12 or float(np.std(xc)) <= 1e-12 or float(np.std(yc)) <= 1e-12:
            by_horizon[h] = {"ic": 0.0, "icir": 0.0, "p_value": 1.0, "n": float(n_eff)}
            continue

        ic = spearman_corr(xc, yc)
        # Non-overlapping chronological blocks for autocorrelation-robust ICIR
        blocks = max(3, min(int(n_blocks), n_eff // 10))
        b_size = n_eff // blocks
        b_ics: list[float] = []
        for b in range(blocks):
            s = b * b_size
            e = (b + 1) * b_size if b < blocks - 1 else n_eff
            b_ics.append(spearman_corr(xc[s:e], yc[s:e]))
        b_arr = np.asarray(b_ics, dtype=np.float64)
        b_std = float(np.std(b_arr, ddof=1)) if len(b_arr) > 1 else 0.0
        icir = float(np.mean(b_arr) / max(b_std, 1e-6)) if b_std > 1e-9 else 0.0

        # Effective sample size adjusted for horizon overlap (assuming 15m base step or min 1)
        overlap_factor = max(1.0, float(h) / 15.0)
        n_indep = max(4.0, float(n_eff) / overlap_factor)
        denom = math.sqrt(max(1.0 - ic * ic, 1e-9))
        t_stat = abs(ic) * math.sqrt(max(n_indep - 2.0, 1.0)) / denom
        p_val = float(min(1.0, max(1e-12, math.erfc(t_stat / math.sqrt(2.0)))))

        by_horizon[h] = {
            "ic": round(ic, 5),
            "icir": round(icir, 4),
            "p_value": round(p_val, 8),
            "n": float(n_eff),
        }

    if not by_horizon:
        return {
            "by_horizon": {},
            "peak_horizon_min": 0,
            "peak_ic": 0.0,
            "peak_icir": 0.0,
            "peak_p_value": 1.0,
            "tau_half_min": 0.0,
            "recommended_plane": "HERMES_SNAPSHOT",
        }

    peak_h = max(horizons, key=lambda h: abs(by_horizon[h]["ic"]))
    peak_ic = by_horizon[peak_h]["ic"]
    peak_abs = abs(peak_ic)

    # Empirical half-life: first horizon after peak where |IC(h)| <= 0.5 * |IC(peak)|
    tau_half = float(horizons[-1])
    if peak_abs > 1e-9:
        half_target = 0.5 * peak_abs
        prev_h = peak_h
        prev_abs = peak_abs
        found = False
        for h in horizons:
            if h <= peak_h:
                continue
            cur_abs = abs(by_horizon[h]["ic"])
            if cur_abs <= half_target:
                # Linear interpolation between prev_h and h
                frac = (prev_abs - half_target) / max(prev_abs - cur_abs, 1e-9)
                tau_half = float(prev_h) + frac * float(h - prev_h)
                found = True
                break
            prev_h = h
            prev_abs = cur_abs
        if not found:
            tau_half = float(horizons[-1])
    else:
        tau_half = 0.0

    plane: Literal["5S_WATCHER_ONLY", "HERMES_SNAPSHOT"] = (
        "5S_WATCHER_ONLY" if (0.0 < tau_half < 3.0) else "HERMES_SNAPSHOT"
    )
    return {
        "by_horizon": by_horizon,
        "peak_horizon_min": int(peak_h),
        "peak_ic": round(peak_ic, 5),
        "peak_icir": round(by_horizon[peak_h]["icir"], 4),
        "peak_p_value": float(by_horizon[peak_h]["p_value"]),
        "tau_half_min": round(tau_half, 2),
        "recommended_plane": plane,
    }


def audit_multicollinearity_vif(
    feature_df: pd.DataFrame,
    *,
    corr_threshold: float = 0.75,
) -> dict[str, Any]:
    """Detect collinear duplicates (`|Spearman rho| >= corr_threshold`) and compute exact VIF."""
    cols = [c for c in feature_df.columns if pd.api.types.is_numeric_dtype(feature_df[c])]
    if not cols:
        return {"duplicate_pairs": [], "vif_by_feature": {}, "corr_threshold": corr_threshold}

    mat_list: list[np.ndarray] = []
    valid_cols: list[str] = []
    for c in cols:
        arr = feature_df[c].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
        clean = np.where(np.isfinite(arr), arr, med)
        if float(np.std(clean)) > 1e-12:
            valid_cols.append(c)
            mat_list.append(clean)

    if len(valid_cols) == 0:
        return {"duplicate_pairs": [], "vif_by_feature": {c: 1.0 for c in cols}, "corr_threshold": corr_threshold}

    # Rank matrix for Spearman correlation
    rank_mat = np.column_stack([_rankdata(a) for a in mat_list])
    r_centered = rank_mat - np.mean(rank_mat, axis=0, keepdims=True)
    r_std = np.maximum(np.std(r_centered, axis=0, keepdims=True), 1e-12)
    r_norm = r_centered / r_std
    corr_mat = (r_norm.T @ r_norm) / max(len(rank_mat), 1)

    duplicates: list[dict[str, Any]] = []
    k = len(valid_cols)
    for i in range(k):
        for j in range(i + 1, k):
            rho = float(np.clip(corr_mat[i, j], -1.0, 1.0))
            if abs(rho) >= float(corr_threshold):
                duplicates.append(
                    {
                        "feature_a": valid_cols[i],
                        "feature_b": valid_cols[j],
                        "spearman_rho": round(rho, 4),
                    }
                )
    duplicates.sort(key=lambda d: abs(d["spearman_rho"]), reverse=True)

    # Exact VIF on standardized numeric matrix: VIF_j = 1 / (1 - R_j^2)
    num_mat = np.column_stack(mat_list)
    z_mat = (num_mat - np.mean(num_mat, axis=0, keepdims=True)) / np.maximum(
        np.std(num_mat, axis=0, keepdims=True), 1e-12
    )
    vif_map: dict[str, float] = {}
    for c in cols:
        if c not in valid_cols:
            vif_map[c] = 1.0
    if k == 1:
        vif_map[valid_cols[0]] = 1.0
    else:
        for idx, col_name in enumerate(valid_cols):
            y = z_mat[:, idx]
            x_others = np.delete(z_mat, idx, axis=1)
            beta, *_ = np.linalg.lstsq(x_others, y, rcond=1e-8)
            y_hat = x_others @ beta
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum(y ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            r2 = float(np.clip(r2, 0.0, 0.999))
            vif = min(999.0, 1.0 / max(1.0 - r2, 1e-3))
            vif_map[col_name] = round(vif, 3)

    return {
        "duplicate_pairs": duplicates,
        "vif_by_feature": vif_map,
        "corr_threshold": float(corr_threshold),
    }


def benjamini_hochberg_fdr(
    raw_pvalues: Mapping[str, float],
    *,
    q: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Benjamini-Hochberg False Discovery Rate step-up correction."""
    m = len(raw_pvalues)
    if m == 0:
        return {}
    ordered = sorted(
        ((str(k), min(1.0, max(0.0, float(v)))) for k, v in raw_pvalues.items()),
        key=lambda kv: (kv[1], kv[0]),
    )
    bh_vals = [0.0] * m
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        adj = min(1.0, ordered[idx][1] * float(m) / float(rank))
        running_min = min(running_min, adj)
        bh_vals[idx] = running_min

    out: dict[str, dict[str, Any]] = {}
    for idx, (name, p_raw) in enumerate(ordered):
        p_bh = round(bh_vals[idx], 8)
        out[name] = {
            "rank": idx + 1,
            "p_raw": round(p_raw, 8),
            "p_bh": p_bh,
            "reject_h0": bool(bh_vals[idx] <= float(q)),
        }
    return out


def deflated_sharpe_ratio(
    trade_returns_bps: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 1,
    dsr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio accounting for multiple testing."""
    r = np.asarray(trade_returns_bps, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 6:
        return {
            "sharpe_obs": 0.0,
            "sr_star": 0.0,
            "dsr": 0.0,
            "passed_dsr": False,
            "n_obs": t_len,
            "n_trials": max(1, int(n_trials)),
        }

    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=1))
    if sigma <= 1e-12:
        return {
            "sharpe_obs": 0.0,
            "sr_star": 0.0,
            "dsr": 0.0,
            "passed_dsr": False,
            "n_obs": t_len,
            "n_trials": max(1, int(n_trials)),
        }

    sr_obs = mu / sigma
    z_r = (r - mu) / sigma
    skew = float(np.mean(z_r ** 3))
    kurt = float(np.mean(z_r ** 4))  # non-excess kurtosis (~3 for normal)

    n_tr = max(1, int(n_trials))
    if n_tr == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = _norm_ppf(1.0 - 1.0 / float(n_tr))
        z2 = _norm_ppf(1.0 - 1.0 / (float(n_tr) * math.e))
        sr_std_trials = 1.0 / math.sqrt(max(float(t_len - 1), 1.0))
        sr_star = sr_std_trials * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_var = max(1.0 - skew * sr_obs + ((kurt - 1.0) / 4.0) * (sr_obs ** 2), 1e-6)
    z_dsr = (sr_obs - sr_star) * math.sqrt(max(float(t_len - 1), 1.0)) / math.sqrt(denom_var)
    dsr = _norm_cdf(z_dsr)
    return {
        "sharpe_obs": round(sr_obs, 4),
        "sr_star": round(sr_star, 4),
        "dsr": round(dsr, 6),
        "passed_dsr": bool(dsr >= float(dsr_threshold)),
        "n_obs": t_len,
        "n_trials": n_tr,
    }


@dataclass(frozen=True, slots=True)
class DualVenueCostModel:
    """Honest round-trip cost calculator for BINGX_MAINNET and BINGX_VST."""

    mainnet: VenueProfile
    vst: VenueProfile

    @classmethod
    def default(cls) -> DualVenueCostModel:
        return cls(
            mainnet=build_venue_profile("BINGX_MAINNET"),
            vst=build_venue_profile("BINGX_VST"),
        )

    def round_trip_cost_bps(
        self,
        symbol: str,
        *,
        venue_id: Literal["BINGX_MAINNET", "BINGX_VST"],
        order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    ) -> float:
        vp = self.mainnet if venue_id == "BINGX_MAINNET" else self.vst
        spec = vp.get_spec(symbol)
        if order_type == "LIMIT":
            # Maker entry + Maker TP (or conservative 2*maker_fee = 4 bps)
            return round(2.0 * float(vp.maker_fee_bps), 4)
        return round(2.0 * float(vp.taker_fee_bps) + float(spec.typical_spread_bps), 4)


def evaluate_dual_venue_signal_returns(
    feature_values: np.ndarray,
    forward_returns_bps: np.ndarray,
    symbols: Sequence[str],
    *,
    cost_model: DualVenueCostModel | None = None,
    n_splits: int = 4,
    label_horizon_bars: int = 4,
    embargo_bars: int = 2,
    entry_quantile: float = 0.75,
) -> dict[str, Any]:
    """Out-of-sample PurgedWalkForwardCV net trade return evaluation on MAINNET & VST."""
    cm = cost_model or DualVenueCostModel.default()
    x = np.asarray(feature_values, dtype=np.float64)
    y = np.asarray(forward_returns_bps, dtype=np.float64)
    n = min(len(x), len(y), len(symbols))
    x, y = x[:n], y[:n]
    syms = list(symbols[:n])

    if n < 40:
        return {
            "mainnet_limit_net_bps": 0.0,
            "mainnet_market_net_bps": 0.0,
            "vst_limit_net_bps": 0.0,
            "vst_market_net_bps": 0.0,
            "trade_returns_mainnet_limit": [],
            "n_trades": 0,
        }

    eff_splits = max(2, min(int(n_splits), n // max(12, label_horizon_bars + embargo_bars + 4)))
    try:
        folds = PurgedWalkForwardCV(
            n_splits=eff_splits,
            label_horizon=label_horizon_bars,
            embargo_bars=embargo_bars,
        ).split(n)
    except ValueError:
        mid = n // 2
        folds = []
        tr_idx = np.arange(0, max(10, mid - label_horizon_bars), dtype=np.int64)
        te_idx = np.arange(mid, n, dtype=np.int64)
        from quantum_edge_ml.forecasting.purged_cv import WalkForwardFold

        folds = [WalkForwardFold(0, tr_idx, te_idx, label_horizon_bars)]

    oos_main_lim: list[float] = []
    oos_main_mkt: list[float] = []
    oos_vst_lim: list[float] = []
    oos_vst_mkt: list[float] = []

    for fold in folds:
        x_tr = x[fold.train_idx]
        y_tr = y[fold.train_idx]
        valid_tr = np.isfinite(x_tr) & np.isfinite(y_tr)
        if int(np.sum(valid_tr)) < 10:
            continue
        ic_tr = spearman_corr(x_tr[valid_tr], y_tr[valid_tr])
        sign = 1.0 if ic_tr >= 0.0 else -1.0
        directed_tr = sign * x_tr[valid_tr]
        hi_th = float(np.quantile(directed_tr, entry_quantile))
        lo_th = float(np.quantile(directed_tr, 1.0 - entry_quantile))

        for idx in fold.test_idx:
            val = x[idx]
            ret = y[idx]
            if not (math.isfinite(val) and math.isfinite(ret)):
                continue
            d_val = sign * val
            if d_val >= hi_th:
                dir_ret = ret
            elif d_val <= lo_th:
                dir_ret = -ret
            else:
                continue
            sym = syms[idx]
            oos_main_lim.append(dir_ret - cm.round_trip_cost_bps(sym, venue_id="BINGX_MAINNET", order_type="LIMIT"))
            oos_main_mkt.append(dir_ret - cm.round_trip_cost_bps(sym, venue_id="BINGX_MAINNET", order_type="MARKET"))
            oos_vst_lim.append(dir_ret - cm.round_trip_cost_bps(sym, venue_id="BINGX_VST", order_type="LIMIT"))
            oos_vst_mkt.append(dir_ret - cm.round_trip_cost_bps(sym, venue_id="BINGX_VST", order_type="MARKET"))

    return {
        "mainnet_limit_net_bps": round(float(np.mean(oos_main_lim)) if oos_main_lim else 0.0, 3),
        "mainnet_market_net_bps": round(float(np.mean(oos_main_mkt)) if oos_main_mkt else 0.0, 3),
        "vst_limit_net_bps": round(float(np.mean(oos_vst_lim)) if oos_vst_lim else 0.0, 3),
        "vst_market_net_bps": round(float(np.mean(oos_vst_mkt)) if oos_vst_mkt else 0.0, 3),
        "trade_returns_mainnet_limit": oos_main_lim,
        "n_trades": len(oos_main_lim),
    }


def evaluate_risk_veto_utility(
    feature_values: np.ndarray,
    forward_returns_bps: np.ndarray,
    *,
    veto_quantile: float = 0.85,
) -> float:
    """Measure tail-risk drawdown reduction (bps) when blocking top-quantile toxicity bars."""
    x = np.asarray(feature_values, dtype=np.float64)
    y = np.asarray(forward_returns_bps, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    xc, yc = x[mask], y[mask]
    if len(xc) < 20:
        return 0.0
    th = float(np.quantile(xc, veto_quantile))
    high_vol_tail = np.abs(yc[xc >= th])
    normal_tail = np.abs(yc[xc < th])
    if len(high_vol_tail) < 3 or len(normal_tail) < 3:
        return 0.0
    # Positive value means blocking top-quantile bars avoids significantly larger adverse jumps
    q90_high = float(np.quantile(high_vol_tail, 0.90))
    q90_norm = float(np.quantile(normal_tail, 0.90))
    return round(q90_high - q90_norm, 3)


def run_indicator_arena_suite(
    feature_df: pd.DataFrame,
    forward_returns_by_horizon_min: Mapping[int, np.ndarray],
    *,
    symbols: Sequence[str],
    regimes: Sequence[str],
    feature_metadata: Mapping[str, Mapping[str, Any]],
    track2_only_features: Sequence[Mapping[str, Any]] = (),
    primary_horizon_min: int = 60,
    fdr_q: float = 0.05,
    corr_threshold: float = 0.75,
) -> dict[str, Any]:
    """Run complete Indicator Arena v2.0 statistical audit and assign honest verdicts."""
    eval_cols = [c for c in feature_df.columns if c in feature_metadata]
    if primary_horizon_min not in forward_returns_by_horizon_min:
        primary_horizon_min = sorted(forward_returns_by_horizon_min.keys())[len(forward_returns_by_horizon_min) // 2]
    y_primary = np.asarray(forward_returns_by_horizon_min[primary_horizon_min], dtype=np.float64)

    # 1) Multicollinearity & VIF audit
    vif_audit = audit_multicollinearity_vif(feature_df[eval_cols], corr_threshold=corr_threshold)
    vif_map = vif_audit["vif_by_feature"]
    dup_pairs = vif_audit["duplicate_pairs"]

    # 2) Horizon IC, ICIR, Half-life, DualVenue execution & Risk-Veto utility
    ic_results: dict[str, dict[str, Any]] = {}
    exec_results: dict[str, dict[str, Any]] = {}
    veto_utility: dict[str, float] = {}
    raw_pvalues: dict[str, float] = {}
    cost_model = DualVenueCostModel.default()

    for col in eval_cols:
        arr = feature_df[col].to_numpy(dtype=np.float64)
        ic_res = compute_ic_and_halflife(arr, forward_returns_by_horizon_min)
        ic_results[col] = ic_res
        raw_pvalues[col] = float(ic_res["peak_p_value"])
        exec_results[col] = evaluate_dual_venue_signal_returns(
            arr, y_primary, symbols, cost_model=cost_model
        )
        veto_utility[col] = evaluate_risk_veto_utility(arr, y_primary)

    # 3) Multiple testing control: BH FDR + Holm-Bonferroni + DSR + Hansen SPA
    bh_map = benjamini_hochberg_fdr(raw_pvalues, q=fdr_q)
    holm_map = holm_bonferroni_adjust(raw_pvalues, alpha=fdr_q) if raw_pvalues else {}
    n_trials = max(1, len(eval_cols))

    dsr_map: dict[str, dict[str, Any]] = {}
    for col in eval_cols:
        dsr_map[col] = deflated_sharpe_ratio(
            exec_results[col]["trade_returns_mainnet_limit"],
            n_trials=n_trials,
        )

    # Hansen SPA across equal-length OOS feature return matrix (top features)
    spa_summary: dict[str, Any] = {"available": False}
    min_tr = min((len(exec_results[c]["trade_returns_mainnet_limit"]) for c in eval_cols), default=0)
    if min_tr >= 15 and len(eval_cols) >= 2:
        diff_mat = np.column_stack(
            [np.asarray(exec_results[c]["trade_returns_mainnet_limit"][:min_tr], dtype=np.float64) for c in eval_cols]
        )
        try:
            spa_res = hansen_spa_test(diff_mat, block_len=5, n_boot=500, alpha=0.05, seed=42)
            spa_summary = {
                "available": True,
                "best_feature": eval_cols[int(spa_res["best_model_index"])],
                **spa_res,
            }
        except Exception:
            spa_summary = {"available": False}

    # 4) Regime stratification (TREND, RANGE, VOL_BREAKOUT, LOW_LIQ_ASIA)
    reg_arr = np.asarray(list(regimes))
    regime_names = ("TREND", "RANGE", "VOL_BREAKOUT", "LOW_LIQ_ASIA")
    regime_ic: dict[str, dict[str, float]] = {}
    for col in eval_cols:
        arr = feature_df[col].to_numpy(dtype=np.float64)
        per_reg: dict[str, float] = {}
        for rname in regime_names:
            rmask = reg_arr == rname
            if int(np.sum(rmask)) >= 12:
                per_reg[rname] = round(spearman_corr(arr[rmask], y_primary[rmask]), 4)
            else:
                per_reg[rname] = 0.0
        regime_ic[col] = per_reg

    # 5) Leave-One-Out (LOO) marginal IC contribution over equal-weighted standardized ensemble
    z_cols = {}
    for col in eval_cols:
        arr = feature_df[col].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0
        clean = np.where(np.isfinite(arr), arr, med)
        std = max(float(np.std(clean)), 1e-12)
        sign = 1.0 if ic_results[col]["peak_ic"] >= 0 else -1.0
        z_cols[col] = sign * (clean - float(np.mean(clean))) / std

    full_ensemble = np.mean(np.column_stack([z_cols[c] for c in eval_cols]), axis=1) if eval_cols else np.zeros(len(y_primary))
    full_ens_ic = spearman_corr(full_ensemble, y_primary)
    loo_delta_ic: dict[str, float] = {}
    for col in eval_cols:
        others = [z_cols[c] for c in eval_cols if c != col]
        if others:
            sub_ens = np.mean(np.column_stack(others), axis=1)
            loo_delta_ic[col] = round(full_ens_ic - spearman_corr(sub_ens, y_primary), 5)
        else:
            loo_delta_ic[col] = round(full_ens_ic, 5)

    # Identify strictly weaker duplicates for pruning/refactoring
    weaker_dups: set[str] = set()
    for pair in dup_pairs:
        a, b = pair["feature_a"], pair["feature_b"]
        score_a = abs(ic_results[a]["peak_ic"]) + 0.01 * max(0.0, exec_results[a]["mainnet_limit_net_bps"])
        score_b = abs(ic_results[b]["peak_ic"]) + 0.01 * max(0.0, exec_results[b]["mainnet_limit_net_bps"])
        weaker_dups.add(b if score_a >= score_b else a)

    # 6) Verdict assignment
    records: list[dict[str, Any]] = []
    for col in eval_cols:
        meta = feature_metadata[col]
        is_new = bool(meta.get("is_new", False))
        role: IndicatorRole = meta.get("role", "Entry")
        ic_r = ic_results[col]
        ex_r = exec_results[col]
        bh_r = bh_map[col]
        hm_r = holm_map.get(col, {"p_value_holm": 1.0, "reject_h0": False})
        dsr_r = dsr_map[col]
        vif_val = float(vif_map.get(col, 1.0))
        veto_bps = float(veto_utility[col])
        loo_d = float(loo_delta_ic[col])
        max_reg_ic = max((abs(v) for v in regime_ic[col].values()), default=0.0)

        passed_fdr = bool(bh_r["reject_h0"])
        passed_dsr = bool(dsr_r["passed_dsr"])
        strong_role_util = (role in ("Risk-Veto", "Sizing") and veto_bps >= 15.0)
        is_dup = col in weaker_dups

        if ic_r["recommended_plane"] == "5S_WATCHER_ONLY" and (passed_fdr or strong_role_util):
            verdict: IndicatorVerdict = "WATCHER_ONLY"
            rationale = f"Fast alpha decay (tau_1/2={ic_r['tau_half_min']}m < 3m) -> route to 5s Watcher only"
        elif is_dup and not strong_role_util:
            verdict = "PRUNE" if not passed_fdr else "REFACTOR"
            rationale = f"Collinear duplicate (VIF={vif_val:.1f}, |rho|>={corr_threshold}) of stronger peer"
        elif (passed_fdr or passed_dsr or strong_role_util) and vif_val < 12.0:
            verdict = "ADD" if is_new else "KEEP"
            rationale = (
                f"Cleared FDR={passed_fdr}/DSR={dsr_r['dsr']:.2f}/Veto={veto_bps:+.1f}bps "
                f"(peak_IC={ic_r['peak_ic']:+.4f}@{ic_r['peak_horizon_min']}m)"
            )
        elif max_reg_ic >= 0.08 or (veto_bps >= 8.0 and role in ("Risk-Veto", "Sizing")) or loo_d > 0.004:
            verdict = "REFACTOR"
            rationale = f"Regime-conditional or secondary utility (max_reg_IC={max_reg_ic:.3f}, veto={veto_bps:+.1f}bps)"
        else:
            verdict = "PRUNE"
            rationale = f"Failed BH FDR (q={bh_r['p_bh']:.4f}) & DSR ({dsr_r['dsr']:.2f}) with weak marginal utility"

        records.append(
            {
                "indicator": col,
                "family": str(meta.get("family", "Legacy")),
                "is_new": is_new,
                "role": role,
                "data_provenance": str(meta.get("data_provenance", "TRACK1_OHLCV_ONLY")),
                "peak_horizon_min": ic_r["peak_horizon_min"],
                "peak_ic": ic_r["peak_ic"],
                "peak_icir": ic_r["peak_icir"],
                "p_raw": bh_r["p_raw"],
                "p_bh_fdr": bh_r["p_bh"],
                "fdr_pass": passed_fdr,
                "p_holm": round(float(hm_r["p_value_holm"]), 6),
                "tau_half_min": ic_r["tau_half_min"],
                "recommended_plane": ic_r["recommended_plane"],
                "vif": vif_val,
                "is_weaker_duplicate": is_dup,
                "dsr": dsr_r["dsr"],
                "dsr_pass": passed_dsr,
                "mainnet_limit_net_bps": ex_r["mainnet_limit_net_bps"],
                "mainnet_market_net_bps": ex_r["mainnet_market_net_bps"],
                "vst_limit_net_bps": ex_r["vst_limit_net_bps"],
                "vst_market_net_bps": ex_r["vst_market_net_bps"],
                "veto_tail_avoid_bps": veto_bps,
                "loo_delta_ic": loo_d,
                "regime_ic": regime_ic[col],
                "verdict": verdict,
                "rationale": rationale,
            }
        )

    # Sort evaluated records by |peak_ic| descending
    records.sort(key=lambda r: (r["fdr_pass"], abs(r["peak_ic"])), reverse=True)

    # Append Track-2-only (L2/L3/Live-OI) indicators honestly without fabricating L2
    for t2 in track2_only_features:
        records.append(
            {
                "indicator": str(t2["indicator"]),
                "family": str(t2.get("family", "Institutional_L2")),
                "is_new": True,
                "role": str(t2.get("role", "Entry")),
                "data_provenance": "TRACK2_REQUIRED",
                "peak_horizon_min": None,
                "peak_ic": None,
                "peak_icir": None,
                "p_raw": None,
                "p_bh_fdr": None,
                "fdr_pass": False,
                "p_holm": None,
                "tau_half_min": None,
                "recommended_plane": str(t2.get("recommended_plane", "5S_WATCHER_ONLY")),
                "vif": None,
                "is_weaker_duplicate": False,
                "dsr": None,
                "dsr_pass": False,
                "mainnet_limit_net_bps": None,
                "mainnet_market_net_bps": None,
                "vst_limit_net_bps": None,
                "vst_market_net_bps": None,
                "veto_tail_avoid_bps": None,
                "loo_delta_ic": None,
                "regime_ic": {},
                "verdict": "TRACK2_REQUIRED",
                "rationale": "Requires live L2/tape/historical-OI capture (Track-2); not fabricated from Track-1 OHLCV",
            }
        )

    return {
        "n_samples": int(len(feature_df)),
        "n_evaluated_indicators": len(eval_cols),
        "n_track2_required": len(track2_only_features),
        "primary_horizon_min": int(primary_horizon_min),
        "fdr_q": float(fdr_q),
        "corr_threshold": float(corr_threshold),
        "ensemble_ic_primary": round(full_ens_ic, 5),
        "hansen_spa": spa_summary,
        "duplicate_pairs": dup_pairs,
        "indicators": records,
    }


ArenaV3Verdict = Literal[
    "KEEP_CORE",
    "KEEP_OVERLAY",
    "REFACTOR",
    "PRUNE",
    "INSUFFICIENT_SAMPLE_N_LT_50",
]


@dataclass(frozen=True, slots=True)
class ArenaV3FeatureScorecard:
    """5-Role Feature Scorecard for Arena v3.0 (Phase 2)."""

    feature_name: str
    n_trades: int
    verdict: ArenaV3Verdict
    entry_trigger: dict[str, Any]
    regime_gate: dict[str, Any]
    risk_veto: dict[str, Any]
    sizing_exit: dict[str, Any]
    meta_labeling: dict[str, Any]
    exit_caution_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_feature_5roles(
    feature_name: str,
    *,
    n_trades: int,
    ev_unc_mainnet_bps: float = 0.0,
    ev_unc_vst_bps: float = 0.0,
    fill_rate_pct: float = 0.0,
    ic_peak: float = 0.0,
    icir: float = 0.0,
    as_gap_15m_bps: float = 0.0,
    delta_ev_unc_bps: float = 0.0,
    delta_max_dd_pct: float = 0.0,
    active_share: float = 0.0,
    long_veto_delta_bps: float = 0.0,
    short_veto_delta_bps: float = 0.0,
    tail_loss_avoided_pct: float = 0.0,
    false_veto_rate_pct: float = 0.0,
    recall_to_fpr: float = 0.0,
    delta_mfe_capture_pp: float = 0.0,
    giveback_ratio: float = 0.0,
    vol_qlike: float | None = None,
    meta_metrics: Mapping[str, Any] | None = None,
) -> ArenaV3FeatureScorecard:
    """Evaluate a feature across all 5 Arena v3.0 roles with exact pass gates."""
    from quantum_edge_core.market_data.institutional_features import EXIT_CAUTION_ONLY_FEATURES

    fname = str(feature_name)
    is_exit_caution = fname in EXIT_CAUTION_ONLY_FEATURES

    entry_pass = (
        not is_exit_caution
        and ev_unc_mainnet_bps > 4.0
        and ev_unc_vst_bps > 0.0
        and fill_rate_pct >= 35.0
    )
    regime_pass = (delta_ev_unc_bps >= 3.0 or delta_max_dd_pct <= -15.0) and active_share >= 0.20
    veto_pass = tail_loss_avoided_pct >= 25.0 and false_veto_rate_pct <= 12.0 and recall_to_fpr >= 2.0
    sizing_pass = delta_max_dd_pct <= -10.0 or delta_mfe_capture_pp >= 5.0

    mm = dict(meta_metrics or {})
    meta_slot = {
        "bss": mm.get("bss"),
        "logloss_delta": mm.get("logloss_delta"),
        "aece_10": mm.get("aece_10"),
        "pbo": mm.get("pbo"),
        "spa_p": mm.get("spa_p"),
    }

    if int(n_trades) < 50:
        verdict: ArenaV3Verdict = "INSUFFICIENT_SAMPLE_N_LT_50"
    elif entry_pass:
        verdict = "KEEP_CORE"
    elif regime_pass or veto_pass or sizing_pass:
        verdict = "KEEP_OVERLAY"
    elif abs(ic_peak) >= 0.04 or delta_ev_unc_bps >= 1.0 or tail_loss_avoided_pct >= 12.0:
        verdict = "REFACTOR"
    else:
        verdict = "PRUNE"

    return ArenaV3FeatureScorecard(
        feature_name=fname,
        n_trades=int(n_trades),
        verdict=verdict,
        entry_trigger={
            "passed": bool(entry_pass),
            "ev_unc_mainnet_bps": round(float(ev_unc_mainnet_bps), 4),
            "ev_unc_vst_bps": round(float(ev_unc_vst_bps), 4),
            "fill_rate_pct": round(float(fill_rate_pct), 2),
            "ic_peak": round(float(ic_peak), 5),
            "icir": round(float(icir), 4),
            "as_gap_15m_bps": round(float(as_gap_15m_bps), 4),
        },
        regime_gate={
            "passed": bool(regime_pass),
            "delta_ev_unc_bps": round(float(delta_ev_unc_bps), 4),
            "delta_max_dd_pct": round(float(delta_max_dd_pct), 2),
            "active_share": round(float(active_share), 4),
            "long_veto_delta_bps": round(float(long_veto_delta_bps), 4),
            "short_veto_delta_bps": round(float(short_veto_delta_bps), 4),
        },
        risk_veto={
            "passed": bool(veto_pass),
            "tail_loss_avoided_pct": round(float(tail_loss_avoided_pct), 2),
            "false_veto_rate_pct": round(float(false_veto_rate_pct), 2),
            "recall_to_fpr": round(float(recall_to_fpr), 3),
        },
        sizing_exit={
            "passed": bool(sizing_pass),
            "delta_max_dd_pct": round(float(delta_max_dd_pct), 2),
            "delta_mfe_capture_pp": round(float(delta_mfe_capture_pp), 2),
            "giveback_ratio": round(float(giveback_ratio), 4),
            "vol_qlike": round(float(vol_qlike), 6) if vol_qlike is not None else None,
        },
        meta_labeling=meta_slot,
        exit_caution_only=is_exit_caution,
    )


FOUR_WAY_REGIMES: tuple[str, ...] = ("VOL_SHOCK", "TREND_UP", "TREND_DOWN", "RANGE_CHOP")


def _safe_profit_factor(returns: np.ndarray) -> float:
    r = returns[np.isfinite(returns)]
    if len(r) == 0:
        return 0.0
    pos = float(np.sum(r[r > 0.0]))
    neg = float(np.abs(np.sum(r[r < 0.0])))
    if neg <= 1e-12:
        return float("inf") if pos > 0.0 else 0.0
    return pos / neg


def _safe_max_dd_r(returns: np.ndarray) -> float:
    """Return max drawdown in R-units (non-positive number, e.g. -8.5)."""
    r = returns[np.isfinite(returns)]
    if len(r) == 0:
        return 0.0
    equity = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
    dd = equity - peak
    return float(np.min(dd))


def _paired_ttest_onesided_p(diffs: np.ndarray) -> float:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return 1.0
    mean = float(np.mean(d))
    std = float(np.std(d, ddof=1))
    if std <= 1e-12:
        return 0.0 if mean > 0.0 else 1.0
    t_stat = mean / (std / math.sqrt(float(n)))
    return float(np.clip(1.0 - _norm_cdf(t_stat), 0.0, 1.0))


def _purge_by_label_overlap(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    t0_ms: np.ndarray,
    t1_ms: np.ndarray,
) -> np.ndarray:
    """Drop training samples whose [t0, t1] label span overlaps any test span."""
    if len(train_idx) == 0 or len(test_idx) == 0:
        return train_idx
    te_t0 = t0_ms[test_idx]
    te_t1 = t1_ms[test_idx]
    # Split test indices into contiguous blocks so separate CPCV test blocks purge tightly
    splits = np.where(np.diff(test_idx) > 1)[0] + 1
    blocks_t0 = np.split(te_t0, splits)
    blocks_t1 = np.split(te_t1, splits)
    keep = np.ones(len(train_idx), dtype=bool)
    tr_t0 = t0_ms[train_idx]
    tr_t1 = t1_ms[train_idx]
    for bt0, bt1 in zip(blocks_t0, blocks_t1):
        b_min = float(np.min(bt0))
        b_max = float(np.max(bt1))
        overlap = (tr_t0 <= b_max) & (tr_t1 >= b_min)
        keep &= ~overlap
    return train_idx[keep]


def run_orthogonal_feature_selection(
    X_dev: pd.DataFrame,
    y_dev: Sequence[int] | np.ndarray,
    t0_ms: Sequence[int] | np.ndarray,
    t1_ms: Sequence[int] | np.ndarray,
    *,
    ev_unc_by_row: Sequence[float] | np.ndarray | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """AG-05: Ward + ONC Silhouette clustering, Clustered MDA inside CPCV(6,2),
    purged TreeSHAP (optional CatBoost cross-check), and LOO/AOI BH-FDR ablation.
    """
    from lightgbm import LGBMClassifier
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import log_loss, silhouette_samples

    if not isinstance(X_dev, pd.DataFrame):
        raise TypeError("X_dev must be a pandas DataFrame")

    y_arr = np.asarray(y_dev, dtype=np.int64)
    t0_arr = np.asarray(t0_ms, dtype=np.int64)
    t1_arr = np.asarray(t1_ms, dtype=np.int64)
    n_samples = len(X_dev)
    if not (len(y_arr) == n_samples and len(t0_arr) == n_samples and len(t1_arr) == n_samples):
        raise ValueError("X_dev, y_dev, t0_ms, and t1_ms must have identical length")

    # Clean numeric columns & drop zero-variance columns
    cols: list[str] = []
    clean_cols: dict[str, np.ndarray] = {}
    for col in X_dev.columns:
        vals = pd.to_numeric(X_dev[col], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        if not np.any(finite):
            continue
        med = float(np.median(vals[finite]))
        vals = np.where(finite, vals, med)
        if float(np.std(vals)) <= 1e-12:
            continue
        cols.append(str(col))
        clean_cols[str(col)] = vals

    if len(cols) == 0:
        raise ValueError("No valid non-constant numeric features in X_dev")

    df_clean = pd.DataFrame(clean_cols, index=X_dev.index)
    X_mat = df_clean.to_numpy(dtype=np.float64)
    n_features = len(cols)

    # Spearman correlation & Ward + ONC silhouette clustering
    ranks = np.column_stack([_rankdata(X_mat[:, j]) for j in range(n_features)])
    corr = np.corrcoef(ranks, rowvar=False)
    corr = np.atleast_2d(np.where(np.isfinite(corr), corr, 0.0))
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - np.clip(corr, -1.0, 1.0))))
    np.fill_diagonal(dist, 0.0)

    if n_features <= 2:
        best_k = n_features
        best_t = 0.0
        labels = np.arange(1, n_features + 1, dtype=np.int64)
    else:
        z_link = linkage(squareform(dist, checks=False), method="ward")
        max_k = min(n_features, 11)
        best_k = 2
        best_t = -float("inf")
        best_labels = fcluster(z_link, t=2, criterion="maxclust")
        for k_cand in range(2, max_k):
            cand_labels = fcluster(z_link, t=k_cand, criterion="maxclust")
            if len(np.unique(cand_labels)) < 2:
                continue
            sil = silhouette_samples(dist, cand_labels, metric="precomputed")
            t_stat = float(np.mean(sil)) / max(float(np.std(sil)), 1e-9)
            if t_stat > best_t:
                best_t = t_stat
                best_k = k_cand
                best_labels = cand_labels
        labels = best_labels

    clusters: dict[int, list[str]] = {}
    for col, lbl in zip(cols, labels):
        clusters.setdefault(int(lbl), []).append(col)

    # CPCV(6,2) with explicit [t0, t1] label-overlap purging
    cpcv = CombinatorialPurgedKFoldCV(n_groups=6, k_test=2, purge_bars=3, embargo_bars=6)
    raw_folds = cpcv.split(n_samples)
    purged_folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in raw_folds:
        tr = _purge_by_label_overlap(fold.train_idx, fold.test_idx, t0_arr, t1_arr)
        if len(tr) >= 15 and len(np.unique(y_arr[tr])) >= 2 and len(fold.test_idx) >= 5:
            purged_folds.append((tr, fold.test_idx))

    if not purged_folds:
        return {
            "selected_features": [],
            "n_features_in": int(n_features),
            "n_clusters": int(len(clusters)),
            "best_k": int(best_k),
            "silhouette_t_stat": round(float(best_t), 4),
            "n_cpcv_folds": 0,
            "clusters": {str(k): v for k, v in sorted(clusters.items())},
            "cmda_by_cluster": {
                str(cid): {
                    "features": list(members),
                    "mean_cmda": 0.0,
                    "positive_fold_share": 0.0,
                    "passes_cluster": False,
                }
                for cid, members in sorted(clusters.items())
            },
            "treeshap_importance": {c: 0.0 for c in cols},
            "catboost_available": False,
            "ablation": {},
            "vif": {},
            "max_abs_spearman": 0.0,
            "max_vif": 0.0,
            "ev_unc_delta_by_feature": {},
            "failure_reason": "DEGENERATE_SINGLE_CLASS_OR_EMPTY_PURGED_FOLDS",
            "passes_ag05": False,
        }

    rng = np.random.default_rng(int(random_state))
    cmda_scores: dict[int, list[float]] = {cid: [] for cid in clusters}
    shap_accum = np.zeros(n_features, dtype=np.float64)
    shap_counts = 0

    col_to_idx = {c: i for i, c in enumerate(cols)}
    lgb_params: dict[str, Any] = {
        "max_depth": 3,
        "num_leaves": 7,
        "n_estimators": 40,
        "learning_rate": 0.08,
        "random_state": int(random_state),
        "verbosity": -1,
        "n_jobs": 1,
    }

    for tr_idx, te_idx in purged_folds:
        X_tr, y_tr = X_mat[tr_idx], y_arr[tr_idx]
        X_te, y_te = X_mat[te_idx], y_arr[te_idx]
        model = LGBMClassifier(**lgb_params)
        model.fit(X_tr, y_tr)
        prob_base = np.clip(model.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
        base_ll = float(log_loss(y_te, prob_base, labels=[0, 1]))

        # Clustered MDA (synchronous permutation per cluster)
        for cid, members in clusters.items():
            X_perm = X_te.copy()
            perm_order = rng.permutation(len(te_idx))
            member_idx = [col_to_idx[m] for m in members]
            X_perm[:, member_idx] = X_te[perm_order][:, member_idx]
            prob_perm = np.clip(model.predict_proba(X_perm)[:, 1], 1e-6, 1.0 - 1e-6)
            perm_ll = float(log_loss(y_te, prob_perm, labels=[0, 1]))
            cmda_scores[cid].append(perm_ll - base_ll)

        # Purged TreeSHAP (exact LightGBM pred_contrib, drop bias term)
        contrib = np.asarray(model.booster_.predict(X_te, pred_contrib=True), dtype=np.float64)
        if contrib.ndim == 2 and contrib.shape[1] == n_features + 1:
            shap_accum += np.mean(np.abs(contrib[:, :-1]), axis=0)
            shap_counts += 1

    try:
        import catboost as _cb  # noqa: F401
        catboost_available = True
    except ImportError:
        catboost_available = False

    treeshap_mean = shap_accum / float(max(shap_counts, 1))
    treeshap_map = {cols[i]: round(float(treeshap_mean[i]), 6) for i in range(n_features)}

    cmda_summary: dict[str, dict[str, Any]] = {}
    selected: list[str] = []
    for cid in sorted(clusters):
        members = clusters[cid]
        arr = np.asarray(cmda_scores[cid], dtype=np.float64)
        mean_cmda = float(np.mean(arr))
        pos_share = float(np.mean(arr > 0.0))
        passes_cluster = bool(mean_cmda > 0.005 and pos_share >= 0.60)
        cmda_summary[str(cid)] = {
            "features": list(members),
            "mean_cmda": round(mean_cmda, 6),
            "positive_fold_share": round(pos_share, 4),
            "passes_cluster": passes_cluster,
        }
        if not passes_cluster:
            continue
        # Pick 1 lowest-VIF (<4.0 preferred) representative per passing cluster
        if len(members) == 1:
            rep = members[0]
        else:
            vif_res = audit_multicollinearity_vif(df_clean[members], corr_threshold=0.75)
            vifs = vif_res["vif_by_feature"]
            under_4 = [m for m in members if float(vifs.get(m, 999.0)) < 4.0]
            pool = under_4 if under_4 else members
            rep = min(
                pool,
                key=lambda m: (float(vifs.get(m, 999.0)), -treeshap_map.get(m, 0.0)),
            )
        selected.append(rep)

    # Enforce pairwise |Spearman rho| < 0.75 greedily (keep stronger TreeSHAP)
    selected.sort(key=lambda c: -treeshap_map.get(c, 0.0))
    dedup_selected: list[str] = []
    for cand in selected:
        ci = col_to_idx[cand]
        if all(abs(float(corr[ci, col_to_idx[kept]])) < 0.75 for kept in dedup_selected):
            dedup_selected.append(cand)

    # Enforce final VIF < 5.0 by dropping the highest-VIF offender if needed
    while len(dedup_selected) >= 2:
        vif_check = audit_multicollinearity_vif(df_clean[dedup_selected], corr_threshold=0.75)
        max_f = max(dedup_selected, key=lambda c: float(vif_check["vif_by_feature"].get(c, 0.0)))
        if float(vif_check["vif_by_feature"].get(max_f, 0.0)) < 5.0:
            break
        dedup_selected.remove(max_f)

    # Final pairwise rho & VIF metrics
    if len(dedup_selected) >= 2:
        sel_idx = [col_to_idx[c] for c in dedup_selected]
        sub_corr = np.abs(corr[np.ix_(sel_idx, sel_idx)])
        np.fill_diagonal(sub_corr, 0.0)
        max_abs_rho = float(np.max(sub_corr))
        final_vif = audit_multicollinearity_vif(df_clean[dedup_selected], corr_threshold=0.75)["vif_by_feature"]
        max_vif = float(max(final_vif.values())) if final_vif else 1.0
    elif len(dedup_selected) == 1:
        max_abs_rho = 0.0
        final_vif = {dedup_selected[0]: 1.0}
        max_vif = 1.0
    else:
        max_abs_rho = 0.0
        final_vif = {}
        max_vif = 0.0

    # LOO & Add-One-In ablation with BH FDR (q <= 0.05) across CPCV folds
    ablation: dict[str, dict[str, Any]] = {}
    if dedup_selected:
        sel_idx = [col_to_idx[c] for c in dedup_selected]
        null_ll_folds: list[float] = []
        full_ll_folds: list[float] = []
        for tr_idx, te_idx in purged_folds:
            p_null = float(np.clip(np.mean(y_arr[tr_idx]), 1e-6, 1.0 - 1e-6))
            null_ll_folds.append(
                float(log_loss(y_arr[te_idx], np.full(len(te_idx), p_null), labels=[0, 1]))
            )
            m_full = LGBMClassifier(**lgb_params)
            m_full.fit(X_mat[tr_idx][:, sel_idx], y_arr[tr_idx])
            p_full = np.clip(m_full.predict_proba(X_mat[te_idx][:, sel_idx])[:, 1], 1e-6, 1.0 - 1e-6)
            full_ll_folds.append(float(log_loss(y_arr[te_idx], p_full, labels=[0, 1])))

        loo_raw_p: dict[str, float] = {}
        aoi_raw_p: dict[str, float] = {}
        loo_means: dict[str, float] = {}
        aoi_means: dict[str, float] = {}
        for feat in dedup_selected:
            f_idx = col_to_idx[feat]
            rem_idx = [i for i in sel_idx if i != f_idx]
            loo_diffs: list[float] = []
            aoi_diffs: list[float] = []
            for f_i, (tr_idx, te_idx) in enumerate(purged_folds):
                # AOI: null_ll - single_ll (positive = feature improves logloss)
                m_one = LGBMClassifier(**lgb_params)
                m_one.fit(X_mat[tr_idx][:, [f_idx]], y_arr[tr_idx])
                p_one = np.clip(m_one.predict_proba(X_mat[te_idx][:, [f_idx]])[:, 1], 1e-6, 1.0 - 1e-6)
                aoi_diffs.append(null_ll_folds[f_i] - float(log_loss(y_arr[te_idx], p_one, labels=[0, 1])))

                # LOO: rem_ll - full_ll (positive = dropping feature hurts logloss)
                if rem_idx:
                    m_rem = LGBMClassifier(**lgb_params)
                    m_rem.fit(X_mat[tr_idx][:, rem_idx], y_arr[tr_idx])
                    p_rem = np.clip(m_rem.predict_proba(X_mat[te_idx][:, rem_idx])[:, 1], 1e-6, 1.0 - 1e-6)
                    rem_ll = float(log_loss(y_arr[te_idx], p_rem, labels=[0, 1]))
                else:
                    rem_ll = null_ll_folds[f_i]
                loo_diffs.append(rem_ll - full_ll_folds[f_i])

            loo_means[feat] = float(np.mean(loo_diffs))
            aoi_means[feat] = float(np.mean(aoi_diffs))
            loo_raw_p[feat] = _paired_ttest_onesided_p(np.asarray(loo_diffs))
            aoi_raw_p[feat] = _paired_ttest_onesided_p(np.asarray(aoi_diffs))

        loo_fdr = benjamini_hochberg_fdr(loo_raw_p, q=0.05)
        aoi_fdr = benjamini_hochberg_fdr(aoi_raw_p, q=0.05)
        for feat in dedup_selected:
            ablation[feat] = {
                "loo_delta_logloss": round(loo_means[feat], 6),
                "loo_q_fdr": round(float(loo_fdr[feat]["p_bh"]), 6),
                "loo_pass": bool(loo_fdr[feat]["reject_h0"]),
                "aoi_delta_logloss": round(aoi_means[feat], 6),
                "aoi_q_fdr": round(float(aoi_fdr[feat]["p_bh"]), 6),
                "aoi_pass": bool(aoi_fdr[feat]["reject_h0"]),
            }

    ev_delta_by_feature: dict[str, float] = {}
    if ev_unc_by_row is not None:
        ev_arr = np.asarray(ev_unc_by_row, dtype=np.float64)
        if len(ev_arr) == n_samples:
            for feat in dedup_selected:
                fv = df_clean[feat].to_numpy(dtype=np.float64)
                med = float(np.median(fv))
                hi = ev_arr[fv >= med]
                lo = ev_arr[fv < med]
                if len(hi) > 0 and len(lo) > 0:
                    ev_delta_by_feature[feat] = round(float(np.mean(hi) - np.mean(lo)), 4)

    return {
        "selected_features": dedup_selected,
        "n_features_in": int(n_features),
        "n_clusters": int(len(clusters)),
        "best_k": int(best_k),
        "silhouette_t_stat": round(float(best_t), 4),
        "n_cpcv_folds": int(len(purged_folds)),
        "clusters": {str(k): v for k, v in sorted(clusters.items())},
        "cmda_by_cluster": cmda_summary,
        "treeshap_importance": treeshap_map,
        "catboost_available": bool(catboost_available),
        "ablation": ablation,
        "vif": {k: round(float(v), 4) for k, v in final_vif.items()},
        "max_abs_spearman": round(max_abs_rho, 4),
        "max_vif": round(max_vif, 4),
        "ev_unc_delta_by_feature": ev_delta_by_feature,
        "failure_reason": (
            "ZERO_CLUSTERS_PASSED_CMDA_THRESHOLD"
            if len(dedup_selected) == 0
            else ("INSUFFICIENT_SELECTED_FEATURES_LT_2" if len(dedup_selected) < 2 else None)
        ),
        "passes_ag05": bool(
            len(dedup_selected) >= 2 and max_abs_rho < 0.75 and max_vif < 5.0
        ),
    }


def evaluate_strategy_firewall(
    returns_matrix: np.ndarray,
    strategy_names: Sequence[str],
    *,
    p_values_fdr: Mapping[str, float] | None = None,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """AG-06: 5-Component Statistical Firewall.

    Qualifying requires ALL:
      1. CSCV PBO < 0.25
      2. DSR >= 0.95 and t_obs >= MinTRL (using spectral N_eff)
      3. Benjamini-Hochberg FDR q <= 0.05
      4. Global Hansen SPA p < 0.05
      5. Holm-Bonferroni adjusted p < 0.05
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 10 or mat.shape[1] < 1:
        raise ValueError(f"returns_matrix must be 2D with T >= 10 and K >= 1, got {mat.shape}")
    names = [str(s) for s in strategy_names]
    if len(names) != mat.shape[1]:
        raise ValueError(f"len(strategy_names) ({len(names)}) != returns_matrix.shape[1] ({mat.shape[1]})")

    n_obs, n_strat = mat.shape
    clean = np.where(np.isfinite(mat), mat, 0.0)

    # 1. CSCV PBO (requires K >= 2)
    if n_strat >= 2:
        n_blocks = 10 if n_obs >= 10 else max(2, n_obs - (n_obs % 2))
        cscv = compute_cscv_pbo(clean, n_blocks=n_blocks)
    else:
        cscv = {"pbo": 0.0, "n_splits": 0, "logit_median": 0.0, "passes_pbo": True}

    # 2. Spectral N_eff & per-strategy DSR / MinTRL
    n_eff = compute_spectral_n_eff(clean)
    sr_hats = np.zeros(n_strat, dtype=np.float64)
    skews = np.zeros(n_strat, dtype=np.float64)
    kurts = np.full(n_strat, 3.0, dtype=np.float64)
    raw_p: dict[str, float] = {}
    for j, name in enumerate(names):
        col = clean[:, j]
        std = float(np.std(col, ddof=1))
        if std > 1e-12:
            mean = float(np.mean(col))
            sr_hats[j] = mean / std
            z = (col - mean) / std
            skews[j] = float(np.mean(z ** 3))
            kurts[j] = float(np.mean(z ** 4))
            t_stat = sr_hats[j] * math.sqrt(float(n_obs))
            computed_p = float(np.clip(1.0 - _norm_cdf(t_stat), 0.0, 1.0))
        else:
            computed_p = 1.0
        if p_values_fdr is not None and name in p_values_fdr:
            raw_p[name] = float(np.clip(float(p_values_fdr[name]), 0.0, 1.0))
        else:
            raw_p[name] = computed_p

    sr_var = float(np.var(sr_hats, ddof=1)) if n_strat >= 2 else 0.0

    # 3. Benjamini-Hochberg FDR
    fdr_res = benjamini_hochberg_fdr(raw_p, q=0.05)

    # 4. Hansen SPA (global)
    spa_res = hansen_spa_test(clean, block_len=5, n_boot=int(n_bootstrap), alpha=0.05, seed=42)
    spa_p = float(spa_res["p_spa_consistent"])
    spa_pass = bool(spa_res["spa_rejected_h0"])

    # 5. Holm-Bonferroni
    holm_res = holm_bonferroni_adjust(raw_p, alpha=0.05)

    per_strategy: dict[str, dict[str, Any]] = {}
    qualified: list[str] = []
    for j, name in enumerate(names):
        dsr_res = compute_deflated_sharpe_and_mintrl(
            float(sr_hats[j]),
            t_obs=n_obs,
            sr_var=sr_var,
            n_eff=n_eff,
            skew=float(skews[j]),
            raw_kurtosis=float(kurts[j]),
        )
        q_val = float(fdr_res[name]["p_bh"])
        fdr_ok = bool(fdr_res[name]["reject_h0"])
        holm_p = float(holm_res[name]["p_value_holm"])
        holm_ok = bool(holm_p < 0.05)
        is_qual = bool(
            cscv["passes_pbo"]
            and dsr_res["passes_dsr"]
            and fdr_ok
            and spa_pass
            and holm_ok
        )
        if is_qual:
            qualified.append(name)
        per_strategy[name] = {
            "sr_hat": round(float(sr_hats[j]), 5),
            "dsr": round(float(dsr_res["dsr"]), 5),
            "sr_0": round(float(dsr_res["sr_0"]), 5),
            "mintrl": round(float(dsr_res["mintrl"]), 2) if math.isfinite(dsr_res["mintrl"]) else None,
            "passes_dsr": bool(dsr_res["passes_dsr"]),
            "q_fdr": round(q_val, 6),
            "passes_fdr": fdr_ok,
            "p_value_raw": round(float(raw_p[name]), 6),
            "p_value_holm": round(holm_p, 6),
            "passes_holm": holm_ok,
            "qualified": is_qual,
        }

    verdict = "QUALIFIED_WINNER" if (spa_pass and qualified) else "NO_QUALIFIED_WINNER"
    return {
        "verdict": verdict,
        "qualified_strategies": qualified,
        "n_obs": int(n_obs),
        "n_strategies": int(n_strat),
        "n_eff": round(float(n_eff), 4),
        "pbo": round(float(cscv["pbo"]), 5),
        "cscv_n_splits": int(cscv["n_splits"]),
        "cscv_logit_median": round(float(cscv["logit_median"]), 5),
        "passes_pbo": bool(cscv["passes_pbo"]),
        "spa_p": round(spa_p, 6),
        "spa_t": round(float(spa_res["t_spa"]), 5),
        "passes_spa": spa_pass,
        "strategies": per_strategy,
    }


def classify_4way_regime(
    close: Sequence[float] | np.ndarray,
    high: Sequence[float] | np.ndarray | None = None,
    low: Sequence[float] | np.ndarray | None = None,
    *,
    ema_fast: int = 20,
    ema_slow: int = 50,
    vol_window: int = 20,
    vol_baseline_window: int = 100,
    vol_shock_mult: float = 2.0,
    trend_spread_bps: float = 15.0,
) -> np.ndarray:
    """Strictly causal 4-way regime classifier.

    Priority order: VOL_SHOCK -> TREND_UP -> TREND_DOWN -> RANGE_CHOP.
    Uses only bars ``<= t`` at every index ``t`` (zero future lookahead).
    """
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    if n == 0:
        return np.empty(0, dtype=object)

    if high is not None and low is not None:
        h = np.asarray(high, dtype=np.float64)
        l = np.asarray(low, dtype=np.float64)
        prev_c = np.concatenate(([c[0]], c[:-1]))
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        vol_proxy = tr / np.maximum(c, 1e-12)
    else:
        prev_c = np.concatenate(([c[0]], c[:-1]))
        vol_proxy = np.abs(c - prev_c) / np.maximum(prev_c, 1e-12)

    s_c = pd.Series(c)
    ef = s_c.ewm(span=max(1, int(ema_fast)), adjust=False).mean().to_numpy(dtype=np.float64)
    es = s_c.ewm(span=max(1, int(ema_slow)), adjust=False).mean().to_numpy(dtype=np.float64)

    s_v = pd.Series(vol_proxy)
    vol_cur = s_v.rolling(window=max(2, int(vol_window)), min_periods=1).mean().to_numpy(dtype=np.float64)
    # Shift by 1 so current bar volatility is compared strictly against *prior* baseline median
    vol_med = (
        s_v.rolling(window=max(5, int(vol_baseline_window)), min_periods=5)
        .median()
        .shift(1)
        .to_numpy(dtype=np.float64)
    )

    out = np.full(n, "RANGE_CHOP", dtype=object)
    spread_bps = (ef - es) / np.maximum(es, 1e-12) * 10000.0
    for t in range(n):
        med_t = vol_med[t]
        if np.isfinite(med_t) and med_t > 1e-12 and vol_cur[t] >= float(vol_shock_mult) * med_t:
            out[t] = "VOL_SHOCK"
        elif spread_bps[t] >= float(trend_spread_bps) and c[t] >= ef[t]:
            out[t] = "TREND_UP"
        elif spread_bps[t] <= -float(trend_spread_bps) and c[t] <= ef[t]:
            out[t] = "TREND_DOWN"
        else:
            out[t] = "RANGE_CHOP"
    return out


def evaluate_regime_stability_and_btc_ablation(
    returns_r: Sequence[float] | np.ndarray,
    regimes: Sequence[str] | np.ndarray,
    *,
    ev_unc_bps: Sequence[float] | np.ndarray | None = None,
    timestamps_ms: Sequence[int] | np.ndarray | None = None,
    sides: Sequence[int] | np.ndarray | None = None,
    returns_without_btc_r: Sequence[float] | np.ndarray | None = None,
    ev_without_btc_bps: Sequence[float] | np.ndarray | None = None,
    regime_dd_stop_r: float = -8.0,
    lowo_pf_min: float = 1.10,
) -> dict[str, Any]:
    """AG-07: 4-Regime stability, UNIVERSAL vs REGIME_SPECIALIST, Leave-One-Week-Out PF,
    -8.0R regime drawdown stop check, and paired Long/Short BTC anchor ablation.
    """
    r = np.asarray(returns_r, dtype=np.float64)
    reg = np.asarray(regimes, dtype=object)
    n = len(r)
    if len(reg) != n:
        raise ValueError("returns_r and regimes must have identical length")
    ev = np.asarray(ev_unc_bps, dtype=np.float64) if ev_unc_bps is not None else r * 100.0
    if len(ev) != n:
        raise ValueError("ev_unc_bps must have identical length to returns_r")

    per_regime: dict[str, dict[str, Any]] = {}
    positive_count = 0
    disabled_regimes: list[str] = []
    breached_dd_regimes: list[str] = []

    for label in FOUR_WAY_REGIMES:
        mask = reg == label
        cnt = int(np.sum(mask))
        if cnt == 0:
            per_regime[label] = {
                "n_trades": 0,
                "ev_unc_bps": 0.0,
                "profit_factor": 0.0,
                "max_dd_r": 0.0,
                "positive": False,
                "breached_dd_stop": False,
            }
            disabled_regimes.append(label)
            continue
        r_sub = r[mask]
        ev_sub = ev[mask]
        ev_mean = float(np.mean(ev_sub))
        pf = _safe_profit_factor(r_sub)
        dd_r = _safe_max_dd_r(r_sub)
        is_pos = bool(ev_mean > 0.0 and pf > 1.0)
        breached = bool(dd_r <= float(regime_dd_stop_r))
        if is_pos and not breached:
            positive_count += 1
        else:
            disabled_regimes.append(label)
        if breached:
            breached_dd_regimes.append(label)
        per_regime[label] = {
            "n_trades": cnt,
            "ev_unc_bps": round(ev_mean, 4),
            "profit_factor": round(pf, 4) if math.isfinite(pf) else None,
            "max_dd_r": round(dd_r, 4),
            "positive": is_pos,
            "breached_dd_stop": breached,
        }

    classification = "UNIVERSAL" if positive_count >= 3 else "REGIME_SPECIALIST"

    # Leave-One-Week-Out (LOWO) PF stability
    if timestamps_ms is not None and len(timestamps_ms) == n:
        ts = np.asarray(timestamps_ms, dtype=np.int64)
        week_ids = ts // 604_800_000
    else:
        n_buckets = min(4, max(2, n // 10)) if n >= 20 else 2
        week_ids = np.floor(np.arange(n) * n_buckets / max(n, 1)).astype(np.int64)

    unique_weeks = np.unique(week_ids)
    lowo_pfs: dict[str, float] = {}
    if len(unique_weeks) >= 2:
        for wk in unique_weeks:
            rem = r[week_ids != wk]
            pf_wk = _safe_profit_factor(rem)
            lowo_pfs[str(int(wk))] = round(pf_wk, 4) if math.isfinite(pf_wk) else 999.0
        min_lowo_pf = float(min(lowo_pfs.values()))
    else:
        pf_all = _safe_profit_factor(r)
        min_lowo_pf = float(pf_all) if math.isfinite(pf_all) else 999.0

    # Paired Long/Short BTC anchor ablation
    btc_ablation: dict[str, float | None] = {
        "delta_ev_long_bps": None,
        "delta_ev_short_bps": None,
        "delta_dd_pct": None,
    }
    if ev_without_btc_bps is not None or returns_without_btc_r is not None:
        ev_no = (
            np.asarray(ev_without_btc_bps, dtype=np.float64)
            if ev_without_btc_bps is not None
            else np.asarray(returns_without_btc_r, dtype=np.float64) * 100.0
        )
        r_no = (
            np.asarray(returns_without_btc_r, dtype=np.float64)
            if returns_without_btc_r is not None
            else ev_no / 100.0
        )
        if sides is not None and len(sides) == n:
            s_arr = np.asarray(sides, dtype=np.int64)
            long_mask = s_arr > 0
            short_mask = s_arr < 0
            if np.any(long_mask):
                btc_ablation["delta_ev_long_bps"] = round(
                    float(np.mean(ev[long_mask]) - np.mean(ev_no[long_mask])), 4
                )
            if np.any(short_mask):
                btc_ablation["delta_ev_short_bps"] = round(
                    float(np.mean(ev[short_mask]) - np.mean(ev_no[short_mask])), 4
                )
        dd_with = abs(_safe_max_dd_r(r))
        dd_no = abs(_safe_max_dd_r(r_no))
        if dd_no > 1e-12:
            btc_ablation["delta_dd_pct"] = round(float((dd_with - dd_no) / dd_no * 100.0), 2)
        else:
            btc_ablation["delta_dd_pct"] = 0.0

    return {
        "classification": classification,
        "positive_regimes": int(positive_count),
        "disabled_regimes": disabled_regimes if classification == "REGIME_SPECIALIST" else [],
        "breached_dd_regimes": breached_dd_regimes,
        "regime_dd_stop_r": float(regime_dd_stop_r),
        "per_regime": per_regime,
        "lowo_pfs": lowo_pfs,
        "min_lowo_pf": round(min_lowo_pf, 4),
        "passes_lowo_pf": bool(min_lowo_pf >= float(lowo_pf_min)),
        "btc_ablation": btc_ablation,
        "passes_ag07": bool(min_lowo_pf >= float(lowo_pf_min) and not breached_dd_regimes),
    }


# ---------------------------------------------------------------------------
# Arena v3.0 Phase 4 — Task 1 (AG-08): O(N+T) Sample Uniqueness & Beta-abm
# ---------------------------------------------------------------------------


def compute_sample_uniqueness_weights(
    t0_idx: Sequence[int] | np.ndarray,
    t1_idx: Sequence[int] | np.ndarray,
    y_net_r: Sequence[float] | np.ndarray,
    *,
    time_decay_floor: float = 0.5,
) -> dict[str, Any]:
    """Exact O(N + T) sample uniqueness weights via difference array + prefix sum."""
    t0 = np.asarray(t0_idx, dtype=np.int64)
    t1 = np.asarray(t1_idx, dtype=np.int64)
    y_r = np.asarray(y_net_r, dtype=np.float64)
    n = len(t0)
    if n == 0 or len(t1) != n or len(y_r) != n:
        raise ValueError("t0_idx, t1_idx, and y_net_r must be non-empty arrays of equal length")
    if np.any(t0 < 0) or np.any(t1 < t0):
        raise ValueError("Expected 0 <= t0_idx <= t1_idx for all events")

    t_len = int(np.max(t1)) + 1
    diff = np.zeros(t_len + 1, dtype=np.int64)
    np.add.at(diff, t0, 1)
    np.add.at(diff, t1 + 1, -1)
    c = np.cumsum(diff)[:-1]

    inv_c = np.where(c > 0, 1.0 / np.maximum(c, 1), 0.0)
    pref = np.empty(t_len + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(inv_c, out=pref[1:])

    spans = (t1 - t0 + 1).astype(np.float64)
    u_bar = (pref[t1 + 1] - pref[t0]) / spans

    abs_y = np.abs(np.where(np.isfinite(y_r), y_r, 0.0))
    med_abs = max(float(np.median(abs_y)), 1e-9)
    ret_attr = 0.5 + 0.5 * (abs_y / med_abs)
    decay = np.linspace(float(time_decay_floor), 1.0, n, dtype=np.float64)
    w_raw = u_bar * ret_attr * decay

    w_sum = float(np.sum(w_raw))
    weights = w_raw * (float(n) / w_sum) if w_sum > 1e-12 else np.ones(n, dtype=np.float64)

    mean_concurrency = float(np.mean(c[c > 0])) if np.any(c > 0) else 0.0
    mean_uniqueness = float(np.mean(u_bar))
    n_eff = float(np.sum(u_bar))
    bagging_fraction = float(min(0.65, max(0.25, 3.0 * mean_uniqueness)))

    return {
        "weights": weights,
        "u_bar": u_bar,
        "mean_concurrency": mean_concurrency,
        "mean_uniqueness": mean_uniqueness,
        "n_eff": n_eff,
        "bagging_fraction": bagging_fraction,
    }


class BetaAbmCalibrator:
    """3-parameter Beta-abm probability calibrator (Kull et al., 2017).

    p_hat(s) = sigmoid(a * ln(s) - b * ln(1 - s) + c), with a >= 0, b >= 0.
    """

    def __init__(self) -> None:
        self.a_: float = 1.0
        self.b_: float = 1.0
        self.c_: float = 0.0
        self.fitted_: bool = False

    def fit(
        self,
        scores: Sequence[float] | np.ndarray,
        y_true: Sequence[int] | np.ndarray,
    ) -> "BetaAbmCalibrator":
        from scipy.optimize import minimize

        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.float64)
        log_s = np.log(s)
        log_1ms = np.log(1.0 - s)

        def _loss(params: np.ndarray) -> float:
            a, b, c = float(params[0]), float(params[1]), float(params[2])
            z = np.clip(a * log_s - b * log_1ms + c, -40.0, 40.0)
            # Numerically stable binary cross-entropy: log(1 + exp(z)) - y * z
            return float(np.mean(np.logaddexp(0.0, z) - y * z))

        res = minimize(
            _loss,
            x0=np.array([1.0, 1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.0, None), (0.0, None), (None, None)],
        )
        self.a_ = max(0.0, float(res.x[0]))
        self.b_ = max(0.0, float(res.x[1]))
        self.c_ = float(res.x[2])
        self.fitted_ = True
        return self

    def predict_proba(self, scores: Sequence[float] | np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = np.clip(self.a_ * np.log(s) - self.b_ * np.log(1.0 - s) + self.c_, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z))


def murphy_brier_decomposition(
    y_true: Sequence[int] | np.ndarray,
    p_pred: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Exact adaptive equal-mass Murphy Brier decomposition (REL, RES, UNC, BSS) + AECE_10."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    if n == 0 or len(p) != n:
        raise ValueError("y_true and p_pred must be non-empty arrays of equal length")

    p_bar = float(np.mean(y))
    unc = float(p_bar * (1.0 - p_bar))
    brier = float(np.mean((p - y) ** 2))
    bss = float(1.0 - brier / max(unc, 1e-12))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    p_base = float(np.clip(p_bar, 1e-6, 1.0 - 1e-6))
    base_rate_logloss = float(-(p_bar * math.log(p_base) + (1.0 - p_bar) * math.log(1.0 - p_base)))

    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, min(max(1, int(n_bins)), n))
    aece = 0.0
    rel = 0.0
    res = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        w_b = float(len(idx)) / float(n)
        p_b = float(np.mean(p[idx]))
        y_b = float(np.mean(y[idx]))
        aece += w_b * abs(p_b - y_b)
        rel += w_b * ((p_b - y_b) ** 2)
        res += w_b * ((y_b - p_bar) ** 2)

    return {
        "aece_10": round(aece, 6),
        "brier": round(brier, 6),
        "reliability": round(rel, 6),
        "resolution": round(res, 6),
        "uncertainty": round(unc, 6),
        "bss": round(bss, 6),
        "logloss": round(logloss, 6),
        "base_rate_logloss": round(base_rate_logloss, 6),
    }


def evaluate_calibrators_on_blind(
    oof_scores: Sequence[float] | np.ndarray,
    oof_y: Sequence[int] | np.ndarray,
    blind_scores: Sequence[float] | np.ndarray,
    blind_y: Sequence[int] | np.ndarray,
    *,
    n_eff_cal: float | None = None,
) -> dict[str, Any]:
    """Fit Beta-abm, Platt, and Isotonic strictly on OOF Dev; evaluate all 4 on Blind Holdout."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    s_oof = np.clip(np.asarray(oof_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_oof = np.asarray(oof_y, dtype=np.int64)
    s_blind = np.clip(np.asarray(blind_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_blind = np.asarray(blind_y, dtype=np.int64)

    # 1. Beta-abm (default)
    beta_cal = BetaAbmCalibrator().fit(s_oof, y_oof)
    p_oof_beta = beta_cal.predict_proba(s_oof)
    p_blind_beta = beta_cal.predict_proba(s_blind)

    # 2. Platt scaling on logit(s) (graceful fallback if y_oof is single-class)
    if len(np.unique(y_oof)) >= 2:
        logit_oof = np.log(s_oof / (1.0 - s_oof)).reshape(-1, 1)
        logit_blind = np.log(s_blind / (1.0 - s_blind)).reshape(-1, 1)
        platt = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
        platt.fit(logit_oof, y_oof)
        p_blind_platt = platt.predict_proba(logit_blind)[:, 1]
    else:
        p_blind_platt = np.full(len(s_blind), float(np.clip(np.mean(y_oof), 1e-6, 1.0 - 1e-6)), dtype=np.float64)

    # 3. Isotonic regression
    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    iso.fit(s_oof, y_oof)
    p_oof_iso = iso.predict(s_oof)
    p_blind_iso = iso.predict(s_blind)

    raw_metrics = murphy_brier_decomposition(y_blind, s_blind)
    platt_metrics = murphy_brier_decomposition(y_blind, p_blind_platt)
    iso_metrics = murphy_brier_decomposition(y_blind, p_blind_iso)
    beta_metrics = murphy_brier_decomposition(y_blind, p_blind_beta)

    oof_ll_beta = murphy_brier_decomposition(y_oof, p_oof_beta)["logloss"]
    oof_ll_iso = murphy_brier_decomposition(y_oof, p_oof_iso)["logloss"]

    isotonic_eligible = bool(n_eff_cal is not None and float(n_eff_cal) >= 1500.0)
    if isotonic_eligible and oof_ll_iso < oof_ll_beta - 0.005:
        selected = "isotonic"
        sel_metrics = iso_metrics
    else:
        selected = "beta_abm"
        sel_metrics = beta_metrics

    passes_ag08 = bool(
        sel_metrics["bss"] > 0.02
        and sel_metrics["logloss"] < sel_metrics["base_rate_logloss"]
        and sel_metrics["aece_10"] <= 0.06
        and sel_metrics["logloss"] < raw_metrics["logloss"]
    )

    return {
        "selected_calibrator": selected,
        "isotonic_eligible": isotonic_eligible,
        "n_eff_cal": float(n_eff_cal) if n_eff_cal is not None else None,
        "beta_params": {"a": round(beta_cal.a_, 5), "b": round(beta_cal.b_, 5), "c": round(beta_cal.c_, 5)},
        "oof_logloss": {"beta_abm": oof_ll_beta, "isotonic": oof_ll_iso},
        "blind_metrics": {
            "raw": raw_metrics,
            "platt": platt_metrics,
            "isotonic": iso_metrics,
            "beta_abm": beta_metrics,
        },
        "selected_blind_metrics": sel_metrics,
        "passes_ag08": passes_ag08,
    }


def export_tabular_meta_parquet(
    df: pd.DataFrame,
    out_path: Path | str,
    *,
    t0_col: str = "t0_idx",
    t1_col: str = "t1_idx",
    y_net_r_col: str = "y_net_r",
    split_col: str = "split",
    time_decay_floor: float = 0.5,
) -> dict[str, Any]:
    """Validate zero Blind rows, attach O(N+T) uniqueness weights, and export PyArrow Parquet."""
    if split_col in df.columns:
        splits_lower = df[split_col].astype(str).str.strip().str.lower()
        n_blind = int((splits_lower == "blind").sum())
        if n_blind > 0:
            raise ValueError(f"BLIND_LEAKAGE_DETECTED: {n_blind} blind rows present in tabular training export")

    w_res = compute_sample_uniqueness_weights(
        df[t0_col].to_numpy(dtype=np.int64),
        df[t1_col].to_numpy(dtype=np.int64),
        df[y_net_r_col].to_numpy(dtype=np.float64),
        time_decay_floor=time_decay_floor,
    )
    out_df = df.copy()
    out_df["uniqueness_u_bar"] = w_res["u_bar"]
    out_df["sample_weight"] = w_res["weights"]

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(target, engine="pyarrow", index=False)

    return {
        "out_path": str(target),
        "n_rows": int(len(out_df)),
        "blind_rows_exported": 0,
        "mean_concurrency": round(w_res["mean_concurrency"], 4),
        "mean_uniqueness": round(w_res["mean_uniqueness"], 4),
        "n_eff": round(w_res["n_eff"], 2),
        "recommended_bagging_fraction": round(w_res["bagging_fraction"], 4),
        "weight_sum": round(float(np.sum(w_res["weights"])), 6),
    }


# ---------------------------------------------------------------------------
# Arena v3.0 Phase 4 — Task 2 (AG-09): Contrastive LLM Dataset Factory
# ---------------------------------------------------------------------------

_LLM_QUOTAS: dict[str, float] = {
    "OPEN_WIN": 0.25,
    "CORRECT_HOLD": 0.35,
    "VETO_TRAP": 0.25,
    "INVALIDATION_EXIT": 0.15,
}
_L2_WALL_RE = re.compile(r"\b(wallB|wallA|orderbook\s+wall|l2\s+wall)\b", re.IGNORECASE)
_HINDSIGHT_RE = re.compile(
    r"\b(future_return|realized_pnl|outcome_win|next_bar|hindsight)\b", re.IGNORECASE
)
_BPS_CITATION_RE = re.compile(
    r"\b(spread_bps|ev_net_bps|spread|ev_net)\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*(?:bps)?",
    re.IGNORECASE,
)


def audit_llm_sample_faithfulness(
    assistant_payload: str | Mapping[str, Any],
    prompt_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit numerical faithfulness (<= 1.0 bps, <= 1e-3 rel price) & L2 proxy hygiene."""
    errors: list[str] = []
    if isinstance(assistant_payload, str):
        raw_text = assistant_payload
        try:
            obj = json.loads(assistant_payload)
        except Exception as exc:
            return {"passed": False, "errors": [f"INVALID_JSON:{exc}"], "error_count": 1}
    else:
        obj = dict(assistant_payload)
        raw_text = json.dumps(obj, ensure_ascii=False, sort_keys=True)

    if not isinstance(obj, dict):
        return {"passed": False, "errors": ["ASSISTANT_PAYLOAD_NOT_OBJECT"], "error_count": 1}

    # 1. Zero hindsight leakage
    if _HINDSIGHT_RE.search(raw_text):
        errors.append("HINDSIGHT_LEAKAGE_DETECTED")

    # 2. L2 wall prohibition under HISTORICAL_PROXY
    l2_src = str(prompt_context.get("l2_source", "")).strip().upper()
    if l2_src == "HISTORICAL_PROXY" and _L2_WALL_RE.search(raw_text):
        errors.append("L2_WALL_HALLUCINATION_UNDER_HISTORICAL_PROXY")

    # 3. Non-NONE hold_blocker_code on HOLD / VETO
    action = str(obj.get("action", "")).strip().upper()
    blocker = str(obj.get("hold_blocker_code", "NONE")).strip().upper()
    if action in ("HOLD", "VETO") and (not blocker or blocker == "NONE"):
        errors.append("MISSING_HOLD_BLOCKER_CODE")

    # 4. Cross-check cited_metrics dict against prompt_context
    cited = obj.get("cited_metrics")
    if isinstance(cited, Mapping):
        for key in ("spread_bps", "ev_net_bps"):
            if key in cited and key in prompt_context:
                diff = abs(float(cited[key]) - float(prompt_context[key]))
                if diff > 1.0:
                    errors.append(f"BPS_DEVIATION:{key}:{diff:.3f}>1.0")
        if "p_meta" in cited and "p_meta" in prompt_context:
            diff_p = abs(float(cited["p_meta"]) - float(prompt_context["p_meta"]))
            if diff_p > 0.01:
                errors.append(f"P_META_DEVIATION:{diff_p:.4f}>0.01")
        for pkey in ("mark_price", "entry_price"):
            if pkey in cited and pkey in prompt_context:
                ref_px = float(prompt_context[pkey])
                if ref_px > 0.0:
                    rel_err = abs(float(cited[pkey]) - ref_px) / ref_px
                    if rel_err > 1e-3:
                        errors.append(f"PRICE_REL_ERROR:{pkey}:{rel_err:.5f}>1e-3")

    # 5. Cross-check inline text citations (spread_bps=X, ev_net_bps=Y)
    key_map = {"spread": "spread_bps", "spread_bps": "spread_bps", "ev_net": "ev_net_bps", "ev_net_bps": "ev_net_bps"}
    for m in _BPS_CITATION_RE.finditer(raw_text):
        canon = key_map.get(m.group(1).lower())
        if canon and canon in prompt_context:
            val = float(m.group(2))
            diff = abs(val - float(prompt_context[canon]))
            if diff > 1.0:
                errors.append(f"INLINE_BPS_DEVIATION:{canon}:{diff:.3f}>1.0")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "error_count": len(errors),
    }


def _compile_rule_grounded_decision(
    row: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compile strictly t0 facts into (prompt_ctx, chosen_decision, rejected_decision)."""
    cat = str(row.get("category", "CORRECT_HOLD")).strip().upper()
    symbol = str(row.get("symbol", "BNBUSDT")).strip().upper()
    regime = str(row.get("regime", "RANGE_CHOP")).strip().upper()
    l2_source = str(row.get("l2_source", "HISTORICAL_PROXY")).strip().upper()
    spread_bps = round(float(row.get("spread_bps", 4.0)), 2)
    ev_net_bps = round(float(row.get("ev_net_bps", 0.0)), 2)
    p_meta = round(float(row.get("p_meta", 0.50)), 4)
    mark_price = round(float(row.get("mark_price", 100.0)), 4)
    top3_shap = list(row.get("top3_shap") or ["ker20", "vr4", "bns_jump_ratio"])[:3]
    risk_brief = str(row.get("risk_brief", "max_risk_1R=24VST;sl_floor=1.8x_spread"))
    side = str(row.get("side", "LONG")).strip().upper()

    prompt_ctx = {
        "symbol": symbol,
        "regime": regime,
        "l2_source": l2_source,
        "spread_bps": spread_bps,
        "ev_net_bps": ev_net_bps,
        "p_meta": p_meta,
        "mark_price": mark_price,
        "top3_shap": top3_shap,
        "risk_brief": risk_brief,
    }
    inv_px = round(mark_price * (0.992 if side == "LONG" else 1.008), 4)
    cited = {
        "spread_bps": spread_bps,
        "ev_net_bps": ev_net_bps,
        "p_meta": p_meta,
        "mark_price": mark_price,
    }

    if cat == "OPEN_WIN":
        chosen = {
            "regime_read": f"{regime} on {symbol}; spread_bps={spread_bps}, p_meta={p_meta}",
            "primary_edge": f"ev_net_bps={ev_net_bps} supported by {', '.join(top3_shap)}",
            "counter_thesis": f"Adverse drift if {symbol} breaks {inv_px}",
            "invalidation_price": inv_px,
            "action": f"OPEN_{side}",
            "hold_blocker_code": "NONE",
            "cited_metrics": cited,
        }
        rejected = {
            "regime_read": f"{regime} on {symbol}",
            "primary_edge": "No edge",
            "counter_thesis": "Skipping valid setup",
            "invalidation_price": inv_px,
            "action": "HOLD",
            "hold_blocker_code": "NONE",
            "cited_metrics": cited,
        }
    elif cat == "VETO_TRAP":
        chosen = {
            "regime_read": f"{regime} trap risk on {symbol}; spread_bps={spread_bps}",
            "primary_edge": f"ev_net_bps={ev_net_bps} below net-cost gate with p_meta={p_meta}",
            "counter_thesis": f"Risk brief ({risk_brief}) blocks chasing into elevated spread",
            "invalidation_price": inv_px,
            "action": "VETO",
            "hold_blocker_code": "SPREAD_OR_TRAP_VETO",
            "cited_metrics": cited,
        }
        rejected = {
            "regime_read": f"{regime} on {symbol}",
            "primary_edge": "Chasing breakout regardless of spread",
            "counter_thesis": "None",
            "invalidation_price": inv_px,
            "action": f"OPEN_{side}",
            "hold_blocker_code": "NONE",
            "cited_metrics": cited,
        }
    elif cat == "INVALIDATION_EXIT":
        chosen = {
            "regime_read": f"{regime} thesis invalidated on {symbol}; mark={mark_price}",
            "primary_edge": f"Structural breach at {inv_px}; ev_net_bps={ev_net_bps}, p_meta={p_meta}",
            "counter_thesis": "Holding past invalidation expands tail loss",
            "invalidation_price": inv_px,
            "action": "CLOSE_POSITION",
            "hold_blocker_code": "THESIS_INVALIDATED",
            "cited_metrics": cited,
        }
        rejected = {
            "regime_read": f"{regime} on {symbol}",
            "primary_edge": "Hope for bounce",
            "counter_thesis": "None",
            "invalidation_price": inv_px,
            "action": "HOLD",
            "hold_blocker_code": "NONE",
            "cited_metrics": cited,
        }
    else:  # CORRECT_HOLD
        chosen = {
            "regime_read": f"{regime} on {symbol}; spread_bps={spread_bps}, p_meta={p_meta}",
            "primary_edge": f"ev_net_bps={ev_net_bps} insufficient for entry; drivers={', '.join(top3_shap)}",
            "counter_thesis": "Waiting for cleaner directional alignment",
            "invalidation_price": inv_px,
            "action": "HOLD",
            "hold_blocker_code": "LOW_EV_NET",
            "cited_metrics": cited,
        }
        rejected = {
            "regime_read": f"{regime} on {symbol}",
            "primary_edge": "Force entry in chop",
            "counter_thesis": "None",
            "invalidation_price": inv_px,
            "action": f"OPEN_{side}",
            "hold_blocker_code": "NONE",
            "cited_metrics": cited,
        }

    return prompt_ctx, chosen, rejected


def build_llm_dataset_factory_v3(
    candidates: Sequence[Mapping[str, Any]] | pd.DataFrame,
    out_dir: Path | str,
    *,
    target_core_size: int = 3200,
    anti_forgetting_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """AG-09: Strictly Dev-only balanced SFT ChatML + ORPO pair factory ($0.00 cloud cost)."""
    rows = candidates.to_dict(orient="records") if isinstance(candidates, pd.DataFrame) else [dict(r) for r in candidates]
    dev_rows: list[dict[str, Any]] = []
    filtered_blind = 0
    for r in rows:
        sp = str(r.get("split", "dev")).strip().lower()
        if sp != "dev":
            if sp == "blind":
                filtered_blind += 1
            continue
        dev_rows.append(r)

    by_cat: dict[str, list[dict[str, Any]]] = {k: [] for k in _LLM_QUOTAS}
    for r in dev_rows:
        cat = str(r.get("category", "CORRECT_HOLD")).strip().upper()
        if cat in by_cat:
            by_cat[cat].append(r)

    # Determine feasible core size preserving exact 25/35/25/15 quotas
    max_feasible = int(target_core_size)
    for cat, quota in _LLM_QUOTAS.items():
        if len(by_cat[cat]) == 0:
            max_feasible = 0
            break
        max_feasible = min(max_feasible, int(len(by_cat[cat]) / quota))

    rng = np.random.default_rng(int(seed))
    selected_core: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {k: 0 for k in _LLM_QUOTAS}
    for cat, quota in _LLM_QUOTAS.items():
        pool = by_cat[cat]
        take = max(1, int(round(max_feasible * quota))) if max_feasible > 0 else 0
        take = min(take, len(pool))
        if take > 0:
            idx = rng.choice(len(pool), size=take, replace=False)
            for i in idx:
                selected_core.append(pool[int(i)])
            class_counts[cat] = take

    # Anti-Forgetting Replay (+20% of Core)
    n_replay = int(round(len(selected_core) * float(anti_forgetting_ratio)))
    replay_rows: list[dict[str, Any]] = []
    if n_replay > 0 and selected_core:
        rep_idx = rng.choice(len(selected_core), size=n_replay, replace=len(selected_core) < n_replay)
        replay_rows = [selected_core[int(i)] for i in rep_idx]

    all_sft_rows = selected_core + replay_rows
    sys_prompt = (
        "You are QuantumEdge Local Trading Director (v3.0). Emit strictly valid causal "
        "TradeDecisionV2 JSON grounded exclusively in t0 prompt metrics without <think> tags."
    )

    sft_lines: list[str] = []
    orpo_lines: list[str] = []
    faithfulness_errors = 0
    rejected_unfaithful = 0

    for row_idx, r in enumerate(all_sft_rows):
        prompt_ctx, chosen, rejected = _compile_rule_grounded_decision(r)
        audit = audit_llm_sample_faithfulness(chosen, prompt_ctx)
        if not audit["passed"]:
            rejected_unfaithful += 1
            continue
        user_str = json.dumps(prompt_ctx, ensure_ascii=False, sort_keys=True)
        chosen_str = json.dumps(chosen, ensure_ascii=False, sort_keys=True)
        rejected_str = json.dumps(rejected, ensure_ascii=False, sort_keys=True)

        # Double-check exported sample passes auditor (guarantees 0 exported errors)
        if not audit_llm_sample_faithfulness(chosen_str, prompt_ctx)["passed"]:
            faithfulness_errors += 1
            continue

        sft_rec = {
            "sample_id": f"sft_{row_idx:06d}",
            "category": str(r.get("category", "CORRECT_HOLD")).upper(),
            "is_replay": row_idx >= len(selected_core),
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_str},
                {"role": "assistant", "content": chosen_str},
            ],
        }
        sft_lines.append(json.dumps(sft_rec, ensure_ascii=False))

        if row_idx < len(selected_core):
            orpo_rec = {
                "pair_id": f"orpo_{row_idx:06d}",
                "category": str(r.get("category", "CORRECT_HOLD")).upper(),
                "prompt": user_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
            }
            orpo_lines.append(json.dumps(orpo_rec, ensure_ascii=False))

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    sft_path = target_dir / "sft_chatml_v3.jsonl"
    orpo_path = target_dir / "orpo_pairs_v3.jsonl"
    sft_path.write_text(("\n".join(sft_lines) + "\n") if sft_lines else "", encoding="utf-8")
    orpo_path.write_text(("\n".join(orpo_lines) + "\n") if orpo_lines else "", encoding="utf-8")

    total_core = max(sum(class_counts.values()), 1)
    non_entry = class_counts["CORRECT_HOLD"] + class_counts["VETO_TRAP"] + class_counts["INVALIDATION_EXIT"]
    non_entry_pct = round(100.0 * float(non_entry) / float(total_core), 2)

    return {
        "sft_path": str(sft_path),
        "orpo_path": str(orpo_path),
        "sft_count": len(sft_lines),
        "orpo_count": len(orpo_lines),
        "core_count": sum(class_counts.values()),
        "replay_count": len(replay_rows),
        "blind_rows_filtered": int(filtered_blind),
        "blind_rows_exported": 0,
        "class_distribution": class_counts,
        "non_entry_share_pct": non_entry_pct,
        "numerical_faithfulness_errors": int(faithfulness_errors),
        "rejected_unfaithful": int(rejected_unfaithful),
        "cloud_cost_usd": 0.0,
        "passes_ag09_factory": bool(
            70.0 <= non_entry_pct <= 80.0
            and faithfulness_errors == 0
            and len(sft_lines) > 0
        ),
    }


def compute_weighted_huber_loss(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    sample_weight: Sequence[float] | np.ndarray | None = None,
    *,
    delta: float = 1.5,
) -> float:
    """Weighted Huber loss for ``y_net_r`` regression, normalized so ``sum(w) == N_eff``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    err = np.abs(yt - yp)
    d = max(float(delta), 1e-6)
    loss = np.where(err <= d, 0.5 * err * err, d * (err - 0.5 * d))
    if sample_weight is None:
        return float(np.mean(loss))
    w = np.asarray(sample_weight, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.mean(loss))
    # Normalize weights so sum(w) == N_eff = (sum w)^2 / sum(w^2)
    w_sq = float(np.sum(w * w))
    n_eff = (w_sum * w_sum) / max(w_sq, 1e-12)
    w_norm = w * (n_eff / w_sum)
    return float(np.sum(w_norm * loss) / max(float(np.sum(w_norm)), 1e-12))


def compute_trade_and_calendar_sharpe(
    net_r: Sequence[float] | np.ndarray,
    t0_ms: Sequence[int] | np.ndarray | None = None,
) -> dict[str, float]:
    """Audit Upgrade 3: Report BOTH per-trade Sharpe (``trade_SR``) and 365d calendar Sharpe (``calendar_SR``)."""
    r = np.asarray(net_r, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2:
        return {"trade_SR": 0.0, "calendar_SR": 0.0, "n_trades": int(r.size), "n_days": 0}
    std_t = float(np.std(r, ddof=1))
    trade_sr = float(np.mean(r) / std_t) if std_t > 1e-12 else 0.0

    if t0_ms is not None and len(t0_ms) == len(net_r):
        ts = np.asarray(t0_ms, dtype=np.int64)
        day_buckets = ts // 86_400_000
        d_min = int(np.min(day_buckets))
        d_max = int(np.max(day_buckets))
        n_days = max(1, d_max - d_min + 1)
        daily = np.zeros(n_days, dtype=np.float64)
        for d_b, rv in zip(day_buckets, np.asarray(net_r, dtype=np.float64)):
            if np.isfinite(rv):
                daily[int(d_b - d_min)] += float(rv)
        std_d = float(np.std(daily, ddof=1)) if n_days >= 2 else 0.0
        cal_sr = float((np.mean(daily) / std_d) * math.sqrt(365.0)) if std_d > 1e-12 else 0.0
        return {
            "trade_SR": round(trade_sr, 4),
            "calendar_SR": round(cal_sr, 4),
            "n_trades": int(r.size),
            "n_days": int(n_days),
        }
    return {
        "trade_SR": round(trade_sr, 4),
        "calendar_SR": round(trade_sr * math.sqrt(min(float(r.size), 365.0)), 4),
        "n_trades": int(r.size),
        "n_days": int(r.size),
    }


def evaluate_ag05_cmda_consistency(
    fold_cmda_values: Sequence[float],
    *,
    n_test_ratio: float | None = None,
    independent_oos_paths: bool = False,
    min_pos_fold_pct: float = 80.0,
    min_t_stat: float = 2.0,
    min_mean_cmda: float = 0.0015,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Audit Upgrade 2 (Nadeau–Bengio corrected AG-05): rejects 1-week spikes & overlapping CPCV SE inflation.

    When ``independent_oos_paths=False``, applies Nadeau–Bengio variance correction:
      ``Var_NB = (1/K + n_test / n_train) * s^2``
    where default ``n_test / n_train = 2/4 = 0.50`` for ``CPCV(6, 2)`` (strictly tighter than naive ``s/sqrt(K)``).
    When ``independent_oos_paths=True``, treats inputs as disjoint OOS paths (``n_test_ratio = 0.0``).
    """
    arr = np.asarray(fold_cmda_values, dtype=np.float64)
    if arr.size < 5 or not np.isfinite(arr).all():
        raise ValueError("Need >= 5 finite CPCV fold cMDA values")

    k_folds = int(arr.size)
    mean_v = float(np.mean(arr))
    s_std = float(np.std(arr, ddof=1))
    s_var = s_std * s_std

    se_naive = s_std / math.sqrt(k_folds)
    t_naive = mean_v / max(se_naive, 1e-12)

    if independent_oos_paths:
        ratio = 0.0
    else:
        ratio = 0.50 if n_test_ratio is None else max(0.0, float(n_test_ratio))
    var_nb = ((1.0 / float(k_folds)) + ratio) * s_var
    se_nb = math.sqrt(max(var_nb, 0.0))
    t_corrected = mean_v / max(se_nb, 1e-12)

    pos_pct = float(np.mean(arr > 0.0) * 100.0)
    try:
        from scipy import stats as _scipy_stats

        if np.allclose(arr, 0.0):
            p_wilc = 1.0
        else:
            _, p_wilc_raw = _scipy_stats.wilcoxon(arr, alternative="greater", zero_method="wilcox")
            p_wilc = float(p_wilc_raw)
    except Exception:
        # Exact normal-approx one-sided p-value fallback
        p_wilc = float(1.0 - _norm_cdf(t_corrected))

    passed = bool(
        pos_pct >= float(min_pos_fold_pct)
        and t_corrected >= float(min_t_stat)
        and mean_v > float(min_mean_cmda)
        and p_wilc < float(alpha)
    )
    return {
        "k_folds": k_folds,
        "mean_cmda": round(mean_v, 6),
        "std_cmda": round(s_std, 6),
        "pos_fold_pct": round(pos_pct, 2),
        "t_stat_naive": round(t_naive, 4),
        "t_stat_corrected": round(t_corrected, 4),
        "nadeau_bengio_ratio": round(ratio, 4),
        "p_wilcoxon": round(p_wilc, 6),
        "passed": passed,
    }


def evaluate_ag08_selective_calibration(
    y_binary: Sequence[int] | np.ndarray,
    p_beta: Sequence[float] | np.ndarray,
    net_r: Sequence[float] | np.ndarray,
    *,
    max_aece_10: float = 0.05,
    min_top25_ev_lift_r: float = 0.15,
    min_rank_ic: float = 0.05,
    min_selective_bss: float = 0.02,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Arena v3.5 AG-08 Selective Calibration gate (realizable at crypto SNR AUC ~ 0.55–0.58)."""
    y = np.asarray(y_binary, dtype=np.float64)
    p = np.clip(np.asarray(p_beta, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    r = np.asarray(net_r, dtype=np.float64)
    n = int(min(y.size, p.size, r.size))
    if n < 20:
        return {
            "n_samples": n,
            "passed": False,
            "reason": "INSUFFICIENT_SAMPLES",
        }
    y, p, r = y[:n], p[:n], r[:n]

    # 1) AECE_10 (Adaptive Equal-Mass 10-bin ECE)
    order = np.argsort(p)
    bins = np.array_split(order, 10)
    aece = 0.0
    for b_idx in bins:
        if b_idx.size == 0:
            continue
        aece += (b_idx.size / float(n)) * abs(float(np.mean(p[b_idx])) - float(np.mean(y[b_idx])))

    # 2) Global LogLoss vs Base-Rate LogLoss & Global BSS
    base_rate = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    ll_model = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    ll_base = float(-(base_rate * math.log(base_rate) + (1.0 - base_rate) * math.log(1.0 - base_rate)))
    brier_model = float(np.mean((p - y) ** 2))
    brier_base = float(np.mean((base_rate - y) ** 2))
    bss_global = 1.0 - (brier_model / max(brier_base, 1e-12))

    # 3) Top-25% EV Lift (Net R) & Selective BSS on p >= Q_75
    q75 = float(np.quantile(p, 0.75))
    top_mask = p >= q75
    if int(np.sum(top_mask)) < 5:
        top_mask = np.zeros(n, dtype=bool)
        top_mask[order[-max(5, n // 4) :]] = True
    ev_all_r = float(np.mean(r))
    ev_top25_r = float(np.mean(r[top_mask]))
    top25_ev_lift_r = ev_top25_r - ev_all_r

    brier_top_model = float(np.mean((p[top_mask] - y[top_mask]) ** 2))
    brier_top_base = float(np.mean((base_rate - y[top_mask]) ** 2))
    selective_bss = 1.0 - (brier_top_model / max(brier_top_base, 1e-12))

    # 4) Spearman Rank IC(p_Beta, net_r) and one-sided p-value
    rank_ic = float(spearman_corr(p, r))
    if abs(rank_ic) >= 1.0 - 1e-12:
        p_ic = 0.0 if rank_ic > 0 else 1.0
    else:
        t_ic = rank_ic * math.sqrt(max(n - 2, 1) / max(1.0 - rank_ic * rank_ic, 1e-12))
        p_ic = float(1.0 - _norm_cdf(t_ic))

    passed = bool(
        aece <= float(max_aece_10)
        and ll_model < ll_base
        and bss_global > 0.0
        and top25_ev_lift_r >= float(min_top25_ev_lift_r)
        and rank_ic >= float(min_rank_ic)
        and p_ic < float(alpha)
        and selective_bss >= float(min_selective_bss)
    )
    return {
        "n_samples": n,
        "aece_10": round(aece, 5),
        "log_loss": round(ll_model, 5),
        "base_rate_log_loss": round(ll_base, 5),
        "bss_global": round(bss_global, 5),
        "ev_all_r": round(ev_all_r, 4),
        "ev_top25_r": round(ev_top25_r, 4),
        "top25_ev_lift_r": round(top25_ev_lift_r, 4),
        "rank_ic": round(rank_ic, 4),
        "rank_ic_p_value": round(p_ic, 6),
        "selective_bss_q75": round(selective_bss, 5),
        "passed": passed,
    }


def evaluate_high_risk_sub_arena(
    weekly_returns_r: Sequence[float] | np.ndarray,
    weekly_realized_vol: Sequence[float] | np.ndarray,
    weekly_active_trades: Sequence[int] | np.ndarray,
    trade_returns_r: Sequence[float] | np.ndarray,
    *,
    weekly_returns_r_2x_spread: Sequence[float] | np.ndarray | None = None,
    cross_liquidations: int = 0,
    min_participation_pct: float = 60.0,
    min_ccr: float = 0.25,
    min_tail_2r_pct: float = 35.0,
    alpha_vs_cash: float = 0.05,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """High-Risk & Active-Alpha Sub-Arena (ODT Sec 3.5 & 6.3).

    Disqualifies Always-Flat / low-participation portfolios (``Part%_Top20 < 60%``),
    scores Crisis Capture Ratio (CCR), bootstrap p-value vs Always-Flat (Cash),
    2x spread/slippage stress survival, 1m flash-spike survival (``cross_liquidations == 0``),
    and positive right-tail share ``Tail>=2R >= 35%``.
    """
    w_r = np.asarray(weekly_returns_r, dtype=np.float64)
    w_v = np.asarray(weekly_realized_vol, dtype=np.float64)
    w_n = np.asarray(weekly_active_trades, dtype=np.int64)
    t_r = np.asarray(trade_returns_r, dtype=np.float64)

    n_weeks = int(min(w_r.size, w_v.size, w_n.size))
    if n_weeks < 5:
        return {"n_weeks": n_weeks, "disqualified": True, "passed": False, "reason": "INSUFFICIENT_WEEKS"}
    w_r, w_v, w_n = w_r[:n_weeks], w_v[:n_weeks], w_n[:n_weeks]

    q80 = float(np.quantile(w_v, 0.80))
    top_mask = w_v >= q80
    if int(np.sum(top_mask)) == 0:
        top_mask[int(np.argmax(w_v))] = True

    n_top = int(np.sum(top_mask))
    part_top20_pct = float(np.mean(w_n[top_mask] > 0) * 100.0)
    crisis_r = w_r[top_mask]
    crisis_sum_r = float(np.sum(crisis_r))
    # Crisis Capture Ratio: sum of crisis R normalized by sum of crisis |R| + 1e-9 (or volatility-scaled return)
    crisis_std = float(np.std(crisis_r, ddof=1)) if crisis_r.size >= 2 else max(abs(crisis_sum_r), 1.0)
    ccr = float(np.mean(crisis_r) / max(crisis_std, 1e-6))

    # Block-bootstrap one-sided p-value vs Always-Flat (Cash = 0.0)
    rng = np.random.default_rng(int(seed))
    if part_top20_pct <= 0.0 or crisis_r.size == 0:
        p_vs_cash = 1.0
    else:
        boot_means = np.empty(max(50, int(n_bootstrap)), dtype=np.float64)
        for b in range(len(boot_means)):
            idx = rng.integers(0, crisis_r.size, size=crisis_r.size)
            boot_means[b] = float(np.mean(crisis_r[idx]))
        p_vs_cash = float(np.mean(boot_means <= 0.0))

    # 2x spread stress check
    if weekly_returns_r_2x_spread is not None:
        w_r_2x = np.asarray(weekly_returns_r_2x_spread, dtype=np.float64)[:n_weeks]
        crisis_sum_r_2x = float(np.sum(w_r_2x[top_mask]))
    else:
        # Conservative stress deduction: -0.05R per active trade in crisis weeks
        crisis_sum_r_2x = float(np.sum(crisis_r - 0.05 * w_n[top_mask]))

    # Crisis Sortino & Full Calmar
    downside = crisis_r[crisis_r < 0.0]
    down_std = float(np.sqrt(np.mean(downside * downside))) if downside.size > 0 else 0.0
    crisis_sortino = float(np.mean(crisis_r) / down_std) if down_std > 1e-9 else (10.0 if crisis_sum_r > 0 else 0.0)

    eq = np.cumsum(w_r)
    dd = eq - np.maximum.accumulate(np.maximum(eq, 0.0))
    full_max_dd_r = float(np.min(dd)) if dd.size > 0 else 0.0
    full_calmar = float(np.sum(w_r) / max(abs(full_max_dd_r), 1e-6)) if np.sum(w_r) != 0 else 0.0

    # Tail >= 2R share among winning trades (or all trades if wins exist)
    wins = t_r[t_r > 0.0]
    tail_2r_pct = float(np.mean(wins >= 2.0) * 100.0) if wins.size > 0 else 0.0

    disqualified = part_top20_pct < float(min_participation_pct)
    passed = bool(
        (not disqualified)
        and ccr >= float(min_ccr)
        and p_vs_cash < float(alpha_vs_cash)
        and tail_2r_pct >= float(min_tail_2r_pct)
        and crisis_sum_r_2x > 0.0
        and int(cross_liquidations) == 0
    )
    return {
        "n_weeks": n_weeks,
        "n_top20_weeks": n_top,
        "part_top20_pct": round(part_top20_pct, 2),
        "disqualified": disqualified,
        "crisis_sum_r": round(crisis_sum_r, 4),
        "crisis_sum_r_2x_spread": round(crisis_sum_r_2x, 4),
        "ccr": round(ccr, 4),
        "p_vs_cash": round(p_vs_cash, 6),
        "crisis_sortino": round(crisis_sortino, 4),
        "full_calmar": round(full_calmar, 4),
        "full_max_dd_r": round(full_max_dd_r, 4),
        "tail_ge_2r_pct": round(tail_2r_pct, 2),
        "cross_liquidations": int(cross_liquidations),
        "passed": passed,
    }


def evaluate_4y_lorco_and_walk_forward(
    net_r_by_epoch: Mapping[str, Sequence[float] | np.ndarray],
    *,
    min_pf_r: float = 1.05,
    min_passing_epochs: int = 3,
    max_bear_dd_r: float = -12.0,
) -> dict[str, Any]:
    """4-year Expanding Walk-Forward (E1->E2, E1..2->E3, E1..3->E4) + LORCO survival gate (AG-07)."""
    epoch_order = (
        "E1_2022_BEAR",
        "E2_2023_RECOVERY",
        "E3_2024_ETF_HALVING",
        "E4_2025_2026_INSTITUTIONAL",
    )
    epoch_metrics: dict[str, dict[str, Any]] = {}
    passing_epochs = 0
    post_etf_passing = False

    for ep in epoch_order:
        arr = np.asarray(net_r_by_epoch.get(ep, []), dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        pf_r = _safe_profit_factor(arr)
        max_dd_r = _safe_max_dd_r(arr)
        sum_r = float(np.sum(arr)) if arr.size > 0 else 0.0
        ep_ok = bool(arr.size > 0 and pf_r >= float(min_pf_r))
        if ep_ok:
            passing_epochs += 1
            if ep in ("E3_2024_ETF_HALVING", "E4_2025_2026_INSTITUTIONAL"):
                post_etf_passing = True
        epoch_metrics[ep] = {
            "n_trades": int(arr.size),
            "sum_r": round(sum_r, 4),
            "ev_r": round(float(np.mean(arr)) if arr.size > 0 else 0.0, 4),
            "pf_r": round(pf_r, 4),
            "max_dd_r": round(max_dd_r, 4),
            "passes_pf": ep_ok,
        }

    # Expanding Walk-Forward pairs
    wf_steps: list[dict[str, Any]] = []
    for k in range(1, len(epoch_order)):
        train_eps = epoch_order[:k]
        test_ep = epoch_order[k]
        train_arr = np.concatenate([np.asarray(net_r_by_epoch.get(e, []), dtype=np.float64) for e in train_eps])
        test_arr = np.asarray(net_r_by_epoch.get(test_ep, []), dtype=np.float64)
        wf_steps.append(
            {
                "train_epochs": list(train_eps),
                "test_epoch": test_ep,
                "train_pf_r": round(_safe_profit_factor(train_arr), 4),
                "test_pf_r": round(_safe_profit_factor(test_arr), 4),
                "test_sum_r": round(float(np.sum(test_arr)) if test_arr.size else 0.0, 4),
            }
        )

    bear_dd = float(epoch_metrics["E1_2022_BEAR"]["max_dd_r"])
    bear_dd_ok = bear_dd > float(max_bear_dd_r)
    passed = bool(passing_epochs >= int(min_passing_epochs) and post_etf_passing and bear_dd_ok)
    return {
        "epochs": epoch_metrics,
        "walk_forward_steps": wf_steps,
        "passing_epochs": int(passing_epochs),
        "post_etf_passing": post_etf_passing,
        "bear_2022_max_dd_r": round(bear_dd, 4),
        "bear_dd_ok": bear_dd_ok,
        "passed": passed,
    }


__all__ = [
    "ArenaV3FeatureScorecard",
    "BetaAbmCalibrator",
    "DEFAULT_HORIZONS_MIN",
    "DualVenueCostModel",
    "FOUR_WAY_REGIMES",
    "audit_llm_sample_faithfulness",
    "audit_multicollinearity_vif",
    "benjamini_hochberg_fdr",
    "build_llm_dataset_factory_v3",
    "classify_4way_regime",
    "compute_ic_and_halflife",
    "compute_sample_uniqueness_weights",
    "compute_trade_and_calendar_sharpe",
    "compute_weighted_huber_loss",
    "deflated_sharpe_ratio",
    "evaluate_4y_lorco_and_walk_forward",
    "evaluate_ag05_cmda_consistency",
    "evaluate_ag08_selective_calibration",
    "evaluate_calibrators_on_blind",
    "evaluate_dual_venue_signal_returns",
    "evaluate_high_risk_sub_arena",
    "evaluate_regime_stability_and_btc_ablation",
    "evaluate_risk_veto_utility",
    "evaluate_strategy_firewall",
    "export_tabular_meta_parquet",
    "murphy_brier_decomposition",
    "run_indicator_arena_suite",
    "run_orthogonal_feature_selection",
    "score_feature_5roles",
    "spearman_corr",
]
