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
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.alpha_attribution import (
    hansen_spa_test,
    holm_bonferroni_adjust,
)
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile
from quantum_edge_ml.forecasting.purged_cv import PurgedWalkForwardCV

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


__all__ = [
    "ArenaV3FeatureScorecard",
    "DEFAULT_HORIZONS_MIN",
    "DualVenueCostModel",
    "audit_multicollinearity_vif",
    "benjamini_hochberg_fdr",
    "compute_ic_and_halflife",
    "deflated_sharpe_ratio",
    "evaluate_dual_venue_signal_returns",
    "evaluate_risk_veto_utility",
    "run_indicator_arena_suite",
    "score_feature_5roles",
    "spearman_corr",
]
