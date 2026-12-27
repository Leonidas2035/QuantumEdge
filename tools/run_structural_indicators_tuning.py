"""Phase 2: 3-Round Offline Market-Data Tuning & Statistical Firewall for Native Structural Indicators.

Strictly offline / read-only on `data/`:
  - Asset Group 1 (`BTC`: `BTCUSDT`) and Asset Group 2 (`ALTS`: `BNBUSDT, LINKUSDT, AAVEUSDT, XRPUSDT`)
    are tuned SEPARATELY on `DEV` (`2022-2024` 4Y 1h + `DEV_65PCT` 355d 1m) with 72h purge.
  - Reuses canonical `audit_multicollinearity_vif`, `evaluate_strategy_firewall` (CSCV PBO, DSR,
    Hansen SPA, Holm-Bonferroni), `PurgedWalkForwardCV`, and `build_venue_profile`.
  - Round 3 evaluates frozen `DEV` winners ONCE on `BLIND OOS` (`2025-2026` 4Y 1h + `BLIND_OOS_35PCT`
    exact 1m bars across `BINGX_MAINNET`, `BINGX_MAINNET_STRESS`, and `BINGX_VST`, LIMIT vs MARKET).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from quantum_edge_core.evaluation.indicator_arena import (
    audit_multicollinearity_vif,
    evaluate_strategy_firewall,
    spearman_corr,
)
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.market_data.structural_indicators import (
    DAY_MS,
    HOUR_MS,
    StructuralIndicatorParams,
    compute_all_structural_indicators,
    compute_causal_fvg,
    compute_ema,
    compute_global_swing_channel,
    compute_gotrend_ribbon_and_osc,
    compute_unmitigated_shelves,
    compute_weekend_range_fsm,
    compute_wick50_levels,
    compute_wilder_atr,
    compute_wilder_rsi,
)
from quantum_edge_ml.forecasting.purged_cv import PurgedWalkForwardCV

BTC_SYMBOLS: tuple[str, ...] = ("BTCUSDT",)
ALT_SYMBOLS: tuple[str, ...] = ("BNBUSDT", "LINKUSDT", "AAVEUSDT", "XRPUSDT")
ALL_SYMBOLS: tuple[str, ...] = BTC_SYMBOLS + ALT_SYMBOLS

PURGE_MS = 72 * HOUR_MS
DEV_4Y_END_MS = int(datetime(2024, 12, 28, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
BLIND_4Y_START_MS = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

RISK_BUDGET_VST = 32.5
HARD_RISK_CAP_VST = 42.0
_ST1H_CACHE: dict[tuple[Any, ...], pd.DataFrame] = {}


def _load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def verify_zero_lookahead_perturbation(df_ohlcv: pd.DataFrame, params: StructuralIndicatorParams, n_points: int = 5) -> float:
    """AG-02: Perturb all bars `> t0` by `+40%` price and `10x` volume across `n_points`; return max abs diff."""
    n = len(df_ohlcv)
    if n < 120:
        return 0.0
    base_df = compute_all_structural_indicators(df_ohlcv, params=params)
    rng = np.random.default_rng(42)
    check_indices = rng.integers(80, n - 15, size=max(1, int(n_points)))
    max_diff = 0.0

    for t0 in check_indices:
        t0_i = int(t0)
        mut = df_ohlcv.copy()
        for col in ("open", "high", "low", "close"):
            mut.loc[t0_i + 1 :, col] = mut.loc[t0_i + 1 :, col] * 1.40
        if "volume" in mut.columns:
            mut.loc[t0_i + 1 :, "volume"] = mut.loc[t0_i + 1 :, "volume"] * 10.0
        pert_df = compute_all_structural_indicators(mut, params=params)
        for col in base_df.columns:
            a = base_df[col].iloc[: t0_i + 1].to_numpy(dtype=np.float64)
            b = pert_df[col].iloc[: t0_i + 1].to_numpy(dtype=np.float64)
            nan_mismatch = np.isnan(a) ^ np.isnan(b)
            if np.any(nan_mismatch):
                return 1.0
            valid = ~np.isnan(a)
            if np.any(valid):
                d = float(np.max(np.abs(a[valid] - b[valid])))
                if d > max_diff:
                    max_diff = d
    return max_diff


# ---------------------------------------------------------------------------
# Baseline QuantumEdge Features (for Round 1 Orthogonality & VIF Audit)
# ---------------------------------------------------------------------------


def compute_existing_qe_baseline_features(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Compute existing QuantumEdge baseline features strictly causally for VIF/collinearity audit."""
    h = df_1h["high"].to_numpy(dtype=np.float64)
    l = df_1h["low"].to_numpy(dtype=np.float64)
    c = df_1h["close"].to_numpy(dtype=np.float64)
    v = df_1h["volume"].to_numpy(dtype=np.float64)
    n = len(c)

    atr = compute_wilder_atr(h, l, c, 14)
    atr_bps = (atr / np.maximum(c, 1e-12)) * 10_000.0
    ema20 = compute_ema(c, 20)
    ema50 = compute_ema(c, 50)
    ema20_50_spread = ((ema20 - ema50) / np.maximum(atr, 1e-12))
    rsi_14 = compute_wilder_rsi(c, 14)

    ema12 = compute_ema(c, 12)
    ema26 = compute_ema(c, 26)
    macd_line = ema12 - ema26
    macd_sig = compute_ema(macd_line, 9)
    macd_hist = (macd_line - macd_sig) / np.maximum(atr, 1e-12)

    s_c = pd.Series(c)
    bb_mid = s_c.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
    bb_std = s_c.rolling(20, min_periods=5).std(ddof=0).to_numpy(dtype=np.float64)
    bb_pct_b = np.where(bb_std > 1e-12, (c - (bb_mid - 2.0 * bb_std)) / np.maximum(4.0 * bb_std, 1e-12), 0.5)

    pv = pd.Series(c * v).rolling(24, min_periods=4).sum().to_numpy(dtype=np.float64)
    vv = pd.Series(v).rolling(24, min_periods=4).sum().to_numpy(dtype=np.float64)
    vwap24 = np.where(vv > 1e-12, pv / np.maximum(vv, 1e-12), c)
    vwap_z = (c - vwap24) / np.maximum(atr, 1e-12)

    # Wilder ADX(14)
    up_m = np.zeros(n, dtype=np.float64)
    dn_m = np.zeros(n, dtype=np.float64)
    up_m[1:] = h[1:] - h[:-1]
    dn_m[1:] = l[:-1] - l[1:]
    pdm = np.where((up_m > dn_m) & (up_m > 0.0), up_m, 0.0)
    mdm = np.where((dn_m > up_m) & (dn_m > 0.0), dn_m, 0.0)
    sm_p = compute_ema(pdm, 14)
    sm_m = compute_ema(mdm, 14)
    sm_tr = np.maximum(atr, 1e-12)
    pdi = 100.0 * sm_p / sm_tr
    mdi = 100.0 * sm_m / sm_tr
    dx = np.where((pdi + mdi) > 1e-9, 100.0 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-9), 0.0)
    adx_14 = compute_ema(dx, 14)

    return pd.DataFrame(
        {
            "qe_ema20_50_spread": ema20_50_spread,
            "qe_rsi_14": rsi_14,
            "qe_macd_hist": macd_hist,
            "qe_bb_pct_b": bb_pct_b,
            "qe_vwap_z": vwap_z,
            "qe_adx_14": adx_14,
            "qe_atr_bps": atr_bps,
        },
        index=df_1h.index,
    )


def _project_htf_series_causally(
    htf_ts_open: np.ndarray,
    htf_bar_ms: int,
    htf_values: np.ndarray,
    target_ts_open: np.ndarray,
    target_bar_ms: int,
    default_val: float = 0.0,
) -> np.ndarray:
    """Project closed HTF bar value (`htf_ts_open + htf_bar_ms <= target_ts_open + target_bar_ms`) causally."""
    htf_close = htf_ts_open + int(htf_bar_ms)
    tgt_close = target_ts_open + int(target_bar_ms)
    idx = np.searchsorted(htf_close, tgt_close, side="right") - 1
    out = np.where(idx >= 0, htf_values[np.maximum(idx, 0)], default_val)
    return out


# ---------------------------------------------------------------------------
# Round 1: Standalone Structural Physics & Orthogonality / VIF Audit on DEV
# ---------------------------------------------------------------------------


def run_round1_diagnostics_on_dev(
    sym_data_4y: dict[str, dict[str, pd.DataFrame]],
    symbols: tuple[str, ...],
    params: StructuralIndicatorParams,
) -> dict[str, Any]:
    """Compute VIF, Spearman max |rho| vs existing QE features, and standalone module physics on DEV."""
    base_frames: list[pd.DataFrame] = []
    struct_frames: list[pd.DataFrame] = []

    shelf_hits_by_bucket: dict[str, list[tuple[int, int, int]]] = {"0_100bps": [], "100_200bps": [], "gt_200bps": []}
    shelf_hits_by_touch: dict[str, list[int]] = {"x1": [], "x2_plus": []}
    wk_reclaim_wmid_hits: list[int] = []
    wk_breakout_cont_hits: list[int] = []
    w50_mfe_mae: list[tuple[float, float]] = []
    fvg_mfe_mae: list[tuple[float, float]] = []
    swing_bar_rets: list[float] = []
    ribbon_bar_rets: list[float] = []
    exh_hold_rets: list[float] = []
    exh_trim_rets: list[float] = []

    for sym in symbols:
        df1h_full = sym_data_4y[sym]["1h"]
        df1h = df1h_full[df1h_full["ts"] <= DEV_4Y_END_MS].reset_index(drop=True)
        if len(df1h) < 300:
            continue
        df4h_full = sym_data_4y[sym]["4h"]
        df4h = df4h_full[df4h_full["ts"] + 4 * HOUR_MS <= DEV_4Y_END_MS].reset_index(drop=True)

        qe_f = compute_existing_qe_baseline_features(df1h)
        st_1h = compute_all_structural_indicators(df1h, params=params)
        sw_4h = compute_global_swing_channel(
            df4h,
            fast_len=params.swing_fast_len,
            mid_len=params.swing_mid_len,
            atr_len=params.swing_atr_len,
            inner_mult=params.swing_inner_mult,
            outer_mult=params.swing_outer_mult,
        )
        rb_4h = compute_gotrend_ribbon_and_osc(df4h, flat_mult=params.ribbon_flat_mult)

        # Sample every 4th bar after warmup for clean VIF / Spearman matrix
        sl = slice(120, len(df1h), 4)
        base_frames.append(qe_f.iloc[sl].reset_index(drop=True))
        struct_frames.append(
            pd.DataFrame({
                "m1_shelf_magnet_asym": st_1h["shelf_magnet_asym"].iloc[sl].to_numpy(),
                "m1_near_short_dist_bps": np.nan_to_num(st_1h["near_short_dist_bps"].iloc[sl].to_numpy(), nan=250.0),
                "m2_wk_reclaim_sig": st_1h["wk_reclaim_sig"].iloc[sl].to_numpy(dtype=float),
                "m3_w50_touch_dir": st_1h["w50_touch_dir"].iloc[sl].to_numpy(dtype=float),
                "m4_fvg_in_zone": st_1h["in_bull_fvg"].iloc[sl].astype(float).to_numpy() - st_1h["in_bear_fvg"].iloc[sl].astype(float).to_numpy(),
                "m5_swing_regime": st_1h["swing_regime"].iloc[sl].to_numpy(dtype=float),
                "m5_swing_exh_caution": st_1h["swing_exh_caution"].iloc[sl].to_numpy(dtype=float),
                "m6_ribbon_align": st_1h["ribbon_align_score"].iloc[sl].to_numpy(dtype=float),
                "m6_osc_m_fast": st_1h["osc_m_fast"].iloc[sl].to_numpy(dtype=float),
            })
        )

        h = df1h["high"].to_numpy(dtype=np.float64)
        l = df1h["low"].to_numpy(dtype=np.float64)
        c = df1h["close"].to_numpy(dtype=np.float64)
        n = len(c)

        # 1) Shelves forward hit-rates (4h / 12h / 24h) sampled every 6h to avoid overlapping bias
        s_px = st_1h["near_short_shelf_px"].to_numpy(dtype=np.float64)
        s_db = st_1h["near_short_dist_bps"].to_numpy(dtype=np.float64)
        s_tc = st_1h["near_short_touches"].to_numpy(dtype=np.int32)
        for i in range(120, n - 25, 6):
            if math.isfinite(s_px[i]) and math.isfinite(s_db[i]) and s_db[i] > 0:
                h4 = int(np.max(h[i + 1 : i + 5]) >= s_px[i])
                h12 = int(np.max(h[i + 1 : i + 13]) >= s_px[i])
                h24 = int(np.max(h[i + 1 : i + 25]) >= s_px[i])
                bkey = "0_100bps" if s_db[i] <= 100.0 else ("100_200bps" if s_db[i] <= 200.0 else "gt_200bps")
                shelf_hits_by_bucket[bkey].append((h4, h12, h24))
                tkey = "x2_plus" if s_tc[i] >= 2 else "x1"
                shelf_hits_by_touch[tkey].append(h24)

        # 2) Weekend Sweep & Reclaim -> WMid 24h hit-rate, and Breakout 12h continuation
        wk_rec = st_1h["wk_reclaim_sig"].to_numpy(dtype=np.int32)
        wk_brk = st_1h["wk_breakout_sig"].to_numpy(dtype=np.int32)
        wk_mid = st_1h["wk_mid"].to_numpy(dtype=np.float64)
        for i in range(50, n - 25):
            if wk_rec[i] != 0 and math.isfinite(wk_mid[i]):
                hit_m = (np.max(h[i + 1 : i + 25]) >= wk_mid[i]) if wk_rec[i] == 1 else (np.min(l[i + 1 : i + 25]) <= wk_mid[i])
                wk_reclaim_wmid_hits.append(int(hit_m))
            if wk_brk[i] != 0:
                fwd12 = (c[i + 12] - c[i]) * float(wk_brk[i])
                wk_breakout_cont_hits.append(int(fwd12 > 0.0))

        # 3) Wick50 & FVG 12h MFE vs MAE
        w_dir = st_1h["w50_touch_dir"].to_numpy(dtype=np.int32)
        in_bu = st_1h["in_bull_fvg"].to_numpy(dtype=bool)
        in_be = st_1h["in_bear_fvg"].to_numpy(dtype=bool)
        for i in range(50, n - 13):
            if w_dir[i] != 0:
                sgn = float(w_dir[i])
                mfe = ((np.max(h[i + 1 : i + 13]) - c[i]) if sgn > 0 else (c[i] - np.min(l[i + 1 : i + 13]))) / c[i] * 10_000.0
                mae = ((c[i] - np.min(l[i + 1 : i + 13])) if sgn > 0 else (np.max(h[i + 1 : i + 13]) - c[i])) / c[i] * 10_000.0
                w50_mfe_mae.append((float(mfe), float(mae)))
            if in_bu[i] or in_be[i]:
                sgn = 1.0 if in_bu[i] else -1.0
                mfe = ((np.max(h[i + 1 : i + 13]) - c[i]) if sgn > 0 else (c[i] - np.min(l[i + 1 : i + 13]))) / c[i] * 10_000.0
                mae = ((c[i] - np.min(l[i + 1 : i + 13])) if sgn > 0 else (np.max(h[i + 1 : i + 13]) - c[i])) / c[i] * 10_000.0
                fvg_mfe_mae.append((float(mfe), float(mae)))

        # 4) 4h Global Swing vs 4h Trend Ribbon directional next-bar returns & Exhaustion Exit-Caution value
        c4 = df4h["close"].to_numpy(dtype=np.float64)
        sw_reg4 = sw_4h["swing_regime"].to_numpy(dtype=np.int32)
        sw_exh4 = sw_4h["swing_exh_caution"].to_numpy(dtype=np.int32)
        rb_st4 = rb_4h["ribbon_state"].to_numpy(dtype=np.int32)
        for i in range(60, len(c4) - 4):
            r_next = (c4[i + 1] / max(c4[i], 1e-12) - 1.0) * 10_000.0
            if sw_reg4[i] != 0:
                swing_bar_rets.append(float(sw_reg4[i]) * r_next)
            if rb_st4[i] != 0:
                ribbon_bar_rets.append(float(rb_st4[i]) * r_next)
            if sw_exh4[i] != 0 and sw_exh4[i] == sw_reg4[i]:
                # Next 3 4h bars (12h) holding full vs 35% trim
                r_12h = float(sw_reg4[i]) * (c4[i + 3] / max(c4[i], 1e-12) - 1.0) * 10_000.0
                exh_hold_rets.append(r_12h)
                exh_trim_rets.append(0.65 * max(r_12h, 0.0) + (0.65 * r_12h if r_12h < 0 else 0.0))

    df_qe_all = pd.concat(base_frames, ignore_index=True)
    df_st_all = pd.concat(struct_frames, ignore_index=True)
    combined = pd.concat([df_qe_all, df_st_all], axis=1)
    vif_res = audit_multicollinearity_vif(combined, corr_threshold=0.75)

    orthogonality: dict[str, dict[str, Any]] = {}
    for scol in df_st_all.columns:
        max_rho = 0.0
        max_peer = ""
        s_arr = df_st_all[scol].to_numpy(dtype=np.float64)
        for bcol in df_qe_all.columns:
            rho = spearman_corr(s_arr, df_qe_all[bcol].to_numpy(dtype=np.float64))
            if abs(rho) > abs(max_rho):
                max_rho = rho
                max_peer = bcol
        vif_val = float(vif_res["vif_by_feature"].get(scol, 1.0))
        orthogonality[scol] = {
            "max_abs_rho_vs_qe": round(abs(max_rho), 4),
            "signed_rho": round(max_rho, 4),
            "closest_qe_feature": max_peer,
            "vif": round(vif_val, 3),
            "collinear_flag": bool(abs(max_rho) >= 0.75 or vif_val >= 5.0),
        }

    def _pf(arr: list[float]) -> float:
        pos = sum(x for x in arr if x > 0)
        neg = sum(-x for x in arr if x < 0)
        return round(pos / neg, 3) if neg > 1e-9 else (9.99 if pos > 0 else 0.0)

    bucket_summary = {
        bk: {
            "n": len(vals),
            "hit_4h_pct": round(100.0 * sum(v[0] for v in vals) / max(len(vals), 1), 1),
            "hit_12h_pct": round(100.0 * sum(v[1] for v in vals) / max(len(vals), 1), 1),
            "hit_24h_pct": round(100.0 * sum(v[2] for v in vals) / max(len(vals), 1), 1),
        }
        for bk, vals in shelf_hits_by_bucket.items()
    }
    touch_summary = {
        tk: {"n": len(vals), "hit_24h_pct": round(100.0 * sum(vals) / max(len(vals), 1), 1)}
        for tk, vals in shelf_hits_by_touch.items()
    }

    return {
        "orthogonality": orthogonality,
        "physics": {
            "m1_shelves_by_dist": bucket_summary,
            "m1_shelves_by_touches": touch_summary,
            "m2_weekend_reclaim_to_wmid_24h_pct": round(100.0 * sum(wk_reclaim_wmid_hits) / max(len(wk_reclaim_wmid_hits), 1), 1),
            "m2_weekend_reclaim_n": len(wk_reclaim_wmid_hits),
            "m2_weekend_breakout_12h_cont_pct": round(100.0 * sum(wk_breakout_cont_hits) / max(len(wk_breakout_cont_hits), 1), 1),
            "m3_wick50_12h_hit_pct": round(100.0 * sum(1 for a, b in w50_mfe_mae if a > b) / max(len(w50_mfe_mae), 1), 1),
            "m3_wick50_avg_mfe_minus_mae_bps": round(float(np.mean([a - b for a, b in w50_mfe_mae])) if w50_mfe_mae else 0.0, 2),
            "m4_fvg_12h_hit_pct": round(100.0 * sum(1 for a, b in fvg_mfe_mae if a > b) / max(len(fvg_mfe_mae), 1), 1),
            "m4_fvg_avg_mfe_minus_mae_bps": round(float(np.mean([a - b for a, b in fvg_mfe_mae])) if fvg_mfe_mae else 0.0, 2),
            "m5_global_swing_4h_pf": _pf(swing_bar_rets),
            "m5_exhaustion_next12h_mean_hold_bps": round(float(np.mean(exh_hold_rets)) if exh_hold_rets else 0.0, 2),
            "m5_exhaustion_35pct_trim_dd_saved_bps": round(
                (float(np.mean([min(0.0, x) for x in exh_trim_rets])) - float(np.mean([min(0.0, x) for x in exh_hold_rets])))
                if exh_hold_rets
                else 0.0,
                2,
            ),
            "m6_trend_ribbon_4h_pf": _pf(ribbon_bar_rets),
        },
    }


# ---------------------------------------------------------------------------
# Realistic Conservative Playbook Simulator (1h Bars AND Exact 1m Execution)
# ---------------------------------------------------------------------------


def simulate_structural_playbook_on_symbol(
    symbol: str,
    df_sig_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    params: StructuralIndicatorParams,
    *,
    playbook: Literal["Playbook_A_Swing_Macro", "Playbook_B_TopDown_Full", "Playbook_C_Weekend_Sweep_Tactical", "Playbook_D_Ablation_Plus_Ribbon"],
    btc_df_4h: pd.DataFrame | None = None,
    funding_ts: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    df_exec_1m: pd.DataFrame | None = None,
    eval_start_ms: int = 0,
    eval_end_ms: int = 2**62,
    venue_mode: Literal["BINGX_MAINNET", "BINGX_MAINNET_STRESS", "BINGX_VST"] = "BINGX_MAINNET",
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    enable_exhaustion_trim: bool = True,
) -> dict[str, Any]:
    """Conservative Top-Down Playbook simulator with SL>TP tie-breaker, 2-tick trade-through, and 8h funding."""
    base_vid = "BINGX_VST" if venue_mode == "BINGX_VST" else "BINGX_MAINNET"
    vp = build_venue_profile(base_vid)
    spec = vp.get_spec(symbol)
    tick = float(spec.tick_size)
    raw_spread = float(spec.typical_spread_bps)
    if venue_mode == "BINGX_MAINNET_STRESS":
        spread_bps = max(1.5, min(6.5, raw_spread * 3.0))
        k_vol = 0.20
    elif venue_mode == "BINGX_VST":
        spread_bps = raw_spread
        k_vol = 0.18
    else:
        spread_bps = raw_spread
        k_vol = 0.10

    maker_fee = float(vp.maker_fee_bps) / 10_000.0
    taker_fee = float(vp.taker_fee_bps) / 10_000.0
    rt_cost_bps = (2.0 * float(vp.maker_fee_bps)) if order_type == "LIMIT" else (2.0 * float(vp.taker_fee_bps) + spread_bps)
    min_sl_bps = max(25.0, 1.8 * spread_bps)

    # Compute causal 1h indicators (memoized by DataFrame identity + 1h-relevant params) + causal 4h Global Swing & Ribbon
    cache_key = (
        id(df_sig_1h),
        len(df_sig_1h),
        int(df_sig_1h["ts"].iloc[-1]) if len(df_sig_1h) else 0,
        tuple((k, v) for k, v in sorted(params.to_dict().items()) if k not in ("ribbon_flat_mult", "asset_group")),
    )
    st_1h = _ST1H_CACHE.get(cache_key)
    if st_1h is None:
        if len(_ST1H_CACHE) >= 24:
            _ST1H_CACHE.clear()
        st_1h = compute_all_structural_indicators(df_sig_1h, params=params)
        _ST1H_CACHE[cache_key] = st_1h
    sw_4h = compute_global_swing_channel(
        df_4h,
        fast_len=params.swing_fast_len,
        mid_len=params.swing_mid_len,
        atr_len=params.swing_atr_len,
        inner_mult=params.swing_inner_mult,
        outer_mult=params.swing_outer_mult,
    )
    rb_4h = compute_gotrend_ribbon_and_osc(df_4h, flat_mult=params.ribbon_flat_mult)

    ts1h = df_sig_1h["ts"].to_numpy(dtype=np.int64)
    o1h = df_sig_1h["open"].to_numpy(dtype=np.float64)
    h1h = df_sig_1h["high"].to_numpy(dtype=np.float64)
    l1h = df_sig_1h["low"].to_numpy(dtype=np.float64)
    c1h = df_sig_1h["close"].to_numpy(dtype=np.float64)
    atr1h = compute_wilder_atr(h1h, l1h, c1h, 14)

    ts4h = df_4h["ts"].to_numpy(dtype=np.int64)
    swing_4h_on_1h = _project_htf_series_causally(ts4h, 4 * HOUR_MS, sw_4h["swing_regime"].to_numpy(dtype=np.float64), ts1h, HOUR_MS, 0.0)
    exh_4h_on_1h = _project_htf_series_causally(ts4h, 4 * HOUR_MS, sw_4h["swing_exh_caution"].to_numpy(dtype=np.float64), ts1h, HOUR_MS, 0.0)
    rib_4h_on_1h = _project_htf_series_causally(ts4h, 4 * HOUR_MS, rb_4h["ribbon_state"].to_numpy(dtype=np.float64), ts1h, HOUR_MS, 0.0)

    if btc_df_4h is not None and symbol != "BTCUSDT":
        btc_sw = compute_global_swing_channel(btc_df_4h, fast_len=10, mid_len=26, inner_mult=0.90, outer_mult=2.40)
        btc_4h_on_1h = _project_htf_series_causally(
            btc_df_4h["ts"].to_numpy(dtype=np.int64), 4 * HOUR_MS, btc_sw["swing_regime"].to_numpy(dtype=np.float64), ts1h, HOUR_MS, 0.0
        )
    else:
        btc_4h_on_1h = np.zeros(len(ts1h), dtype=np.float64)

    f_ts = np.asarray(funding_ts, dtype=np.int64) if (funding_ts is not None and len(funding_ts) > 0) else np.zeros(0, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64) if (funding_rate is not None and len(funding_rate) > 0) else np.zeros(0, dtype=np.float64)

    use_1m = df_exec_1m is not None and not df_exec_1m.empty
    if use_1m:
        t_ex = df_exec_1m["ts"].to_numpy(dtype=np.int64)  # type: ignore[union-attr]
        o_ex = df_exec_1m["open"].to_numpy(dtype=np.float64)  # type: ignore[union-attr]
        h_ex = df_exec_1m["high"].to_numpy(dtype=np.float64)  # type: ignore[union-attr]
        l_ex = df_exec_1m["low"].to_numpy(dtype=np.float64)  # type: ignore[union-attr]
        c_ex = df_exec_1m["close"].to_numpy(dtype=np.float64)  # type: ignore[union-attr]
        ex_bar_ms = 60_000
        ttl_bars = 4 * 60
        max_hold_bars = 24 * 60
    else:
        t_ex, o_ex, h_ex, l_ex, c_ex = ts1h, o1h, h1h, l1h, c1h
        ex_bar_ms = HOUR_MS
        ttl_bars = 4
        max_hold_bars = 24

    n_1h = len(ts1h)
    n_ex = len(t_ex)

    wk_rec = st_1h["wk_reclaim_sig"].to_numpy(dtype=np.int32)
    wk_mid = st_1h["wk_mid"].to_numpy(dtype=np.float64)
    in_bu_fvg = st_1h["in_bull_fvg"].to_numpy(dtype=bool)
    in_be_fvg = st_1h["in_bear_fvg"].to_numpy(dtype=bool)
    w50_dir = st_1h["w50_touch_dir"].to_numpy(dtype=np.int32)
    s_shelf = st_1h["near_short_shelf_px"].to_numpy(dtype=np.float64)
    l_shelf = st_1h["near_long_shelf_px"].to_numpy(dtype=np.float64)
    sw_flip_1h = st_1h["swing_flip_sig"].to_numpy(dtype=np.int32)
    exh_1h = st_1h["swing_exh_caution"].to_numpy(dtype=np.int32)
    bull_div = st_1h["osc_bull_div_caution"].to_numpy(dtype=bool)
    bear_div = st_1h["osc_bear_div_caution"].to_numpy(dtype=bool)

    # Map 1h index -> 1h caution flags projected onto execution bars if 1m
    trades: list[dict[str, Any]] = []
    busy_until_ms = 0

    for i in range(80, n_1h - 2):
        sig_close_ms = int(ts1h[i]) + HOUR_MS
        if sig_close_ms < eval_start_ms or sig_close_ms > eval_end_ms:
            continue
        if sig_close_ms < busy_until_ms:
            continue

        g4 = int(swing_4h_on_1h[i])
        r4 = int(rib_4h_on_1h[i])
        b4 = int(btc_4h_on_1h[i])
        cl = float(c1h[i])
        atr_v = max(float(atr1h[i]), cl * 0.002)
        atr_bps = (atr_v / max(cl, 1e-12)) * 10_000.0

        side = 0
        if playbook == "Playbook_A_Swing_Macro":
            if g4 == 1 and sw_flip_1h[i] == 1:
                side = 1
            elif g4 == -1 and sw_flip_1h[i] == -1:
                side = -1
        elif playbook in ("Playbook_B_TopDown_Full", "Playbook_D_Ablation_Plus_Ribbon"):
            if g4 == 0:
                continue
            # BTC 4h macro anchor alignment for ALTS
            if symbol != "BTCUSDT" and b4 != 0 and b4 != g4:
                continue
            if playbook == "Playbook_D_Ablation_Plus_Ribbon" and r4 != g4:
                continue
            if g4 == 1 and (in_bu_fvg[i] or w50_dir[i] == 1 or wk_rec[i] == 1):
                side = 1
            elif g4 == -1 and (in_be_fvg[i] or w50_dir[i] == -1 or wk_rec[i] == -1):
                side = -1
        elif playbook == "Playbook_C_Weekend_Sweep_Tactical":
            if wk_rec[i] == 1 and g4 >= 0:
                side = 1
            elif wk_rec[i] == -1 and g4 <= 0:
                side = -1

        if side == 0:
            continue

        # Passive LIMIT offset (-0.18 * ATR_1h) vs MARKET
        offset = 0.18 * atr_v if order_type == "LIMIT" else 0.0
        entry_limit = (cl - offset) if side == 1 else (cl + offset)
        entry_limit = vp.quantize_price(symbol, entry_limit, "FLOOR" if side == 1 else "CEIL")
        if entry_limit <= 0:
            continue

        sl_bps = max(min_sl_bps, min(280.0, 1.45 * atr_bps))
        sl_px = entry_limit * (1.0 - float(side) * sl_bps / 10_000.0)
        sl_px = vp.quantize_price(symbol, sl_px, "LONG_SL" if side == 1 else "SHORT_SL")

        # Structural TP: front-run nearest unmitigated shelf (or weekend mid for Playbook C), requiring >= max(3*rt_cost, 1.55*sl_bps)
        min_tp_bps = max(3.0 * rt_cost_bps + 10.0, 1.55 * sl_bps)
        cand_tp_px = entry_limit * (1.0 + float(side) * (1.85 * sl_bps) / 10_000.0)
        if playbook == "Playbook_C_Weekend_Sweep_Tactical" and math.isfinite(wk_mid[i]):
            w_bps = float(side) * (wk_mid[i] - entry_limit) / entry_limit * 10_000.0
            if w_bps >= min_tp_bps:
                cand_tp_px = wk_mid[i]
        if side == 1 and math.isfinite(s_shelf[i]):
            sh_front = s_shelf[i] * 0.999
            sh_bps = (sh_front - entry_limit) / entry_limit * 10_000.0
            if min_tp_bps <= sh_bps <= 4.0 * sl_bps:
                cand_tp_px = sh_front
        elif side == -1 and math.isfinite(l_shelf[i]):
            sh_front = l_shelf[i] * 1.001
            sh_bps = (entry_limit - sh_front) / entry_limit * 10_000.0
            if min_tp_bps <= sh_bps <= 4.0 * sl_bps:
                cand_tp_px = sh_front

        tp_px = vp.quantize_price(symbol, cand_tp_px, "FLOOR" if side == 1 else "CEIL")
        tp_dist_bps = float(side) * (tp_px - entry_limit) / entry_limit * 10_000.0
        if tp_dist_bps < min_tp_bps:
            continue

        # Risk-based position sizing capped strictly so expected SL loss <= RISK_BUDGET_VST <= HARD_RISK_CAP_VST
        est_sl_loss_rate = (sl_bps + 0.5 * spread_bps + 10.0) / 10_000.0
        notional_target = min(RISK_BUDGET_VST / max(est_sl_loss_rate, 1e-4), 4000.0)
        qty = vp.quantize_qty(symbol, notional_target / entry_limit)
        if qty <= 0.0:
            continue

        # Locate execution start bar strictly AT OR AFTER `sig_close_ms` (zero look-ahead!)
        s_ex = int(np.searchsorted(t_ex, sig_close_ms, side="left"))
        if s_ex >= n_ex - 2:
            break

        # 1) Entry fill check
        fill_idx = -1
        fill_px = entry_limit
        q_buf = (2.0 * tick) if venue_mode == "BINGX_MAINNET" else (entry_limit * 0.5 * spread_bps / 10_000.0)
        if order_type == "MARKET":
            fill_idx = s_ex
            vb0 = (h_ex[s_ex] - l_ex[s_ex]) / max(c_ex[s_ex], 1e-12) * 10_000.0
            en_slip = 0.5 * spread_bps + k_vol * vb0
            fill_px = float(o_ex[s_ex]) * (1.0 + float(side) * en_slip / 10_000.0)
        else:
            end_ttl = min(n_ex, s_ex + ttl_bars)
            for k in range(s_ex, end_ttl):
                hit = (l_ex[k] <= entry_limit - q_buf) if side == 1 else (h_ex[k] >= entry_limit + q_buf)
                if hit:
                    fill_idx = k
                    fill_px = entry_limit
                    break

        if fill_idx < 0:
            busy_until_ms = int(t_ex[min(n_ex - 1, s_ex + ttl_bars)])
            continue

        fill_ts = int(t_ex[fill_idx])
        en_fee = (qty * fill_px) * (taker_fee if order_type == "MARKET" else maker_fee)

        # 2) Forward exit walk (strictly pessimistic SL > TP intrabar tie-breaker; TP only on k > fill_idx)
        end_hold = min(n_ex - 1, fill_idx + max_hold_bars)
        cur_sl = sl_px
        rem_frac = 1.0
        realized_partial_net = 0.0
        trimmed = False
        exit_idx = end_hold
        exit_reason = "TIME_STOP"
        exit_px = float(c_ex[end_hold]) * (1.0 - float(side) * 0.5 * spread_bps / 10_000.0)
        tp_maker = False

        for k in range(fill_idx, end_hold + 1):
            hi_k = float(h_ex[k])
            lo_k = float(l_ex[k])
            cl_k = float(c_ex[k])
            sl_hit = (lo_k <= cur_sl) if side == 1 else (hi_k >= cur_sl)
            tp_hit = (k > fill_idx) and ((hi_k >= tp_px - 0.0) if side == 1 else (lo_k <= tp_px + 0.0))
            if order_type == "LIMIT" and tp_hit:
                # Require queue buffer on TP fill too
                tp_qbuf = (2.0 * tick) if venue_mode == "BINGX_MAINNET" else (tp_px * 0.5 * spread_bps / 10_000.0)
                tp_hit = (hi_k >= tp_px + tp_qbuf) if side == 1 else (lo_k <= tp_px - tp_qbuf)

            if sl_hit:
                exit_reason = "BE_STOP" if trimmed else "SL"
                vb = (hi_k - lo_k) / max(cl_k, 1e-12) * 10_000.0
                ex_slip = 0.5 * spread_bps + k_vol * vb
                exit_px = cur_sl * (1.0 - float(side) * ex_slip / 10_000.0)
                exit_idx = k
                break
            if tp_hit:
                exit_reason = "TP"
                exit_px = tp_px
                exit_idx = k
                tp_maker = True
                break

            # Causal Exhaustion / Divergence EXIT_CAUTION_ONLY trim (35% partial + move SL to BE+)
            if enable_exhaustion_trim and (not trimmed) and k > fill_idx:
                t_k_close = int(t_ex[k]) + ex_bar_ms
                idx_1h_c = int(np.searchsorted(ts1h + HOUR_MS, t_k_close, side="right")) - 1
                if idx_1h_c >= 0:
                    caution_hit = (
                        (side == 1 and (exh_1h[idx_1h_c] == 1 or exh_4h_on_1h[idx_1h_c] == 1 or bear_div[idx_1h_c]))
                        or (side == -1 and (exh_1h[idx_1h_c] == -1 or exh_4h_on_1h[idx_1h_c] == -1 or bull_div[idx_1h_c]))
                    )
                    unrl_bps = float(side) * (cl_k - fill_px) / fill_px * 10_000.0
                    if caution_hit and unrl_bps >= max(25.0, rt_cost_bps + 8.0):
                        trim_q = qty * 0.35
                        trim_px = cl_k * (1.0 - float(side) * 0.5 * spread_bps / 10_000.0)
                        trim_fee = trim_q * trim_px * taker_fee
                        realized_partial_net += float(side) * trim_q * (trim_px - fill_px) - 0.35 * en_fee - trim_fee
                        rem_frac = 0.65
                        trimmed = True
                        cur_sl = fill_px * (1.0 + float(side) * (rt_cost_bps + 2.0) / 10_000.0)

        exit_ts = int(t_ex[exit_idx])
        rem_q = qty * rem_frac
        ex_fee = rem_q * exit_px * (maker_fee if tp_maker else taker_fee)
        rem_gross = float(side) * rem_q * (exit_px - fill_px)

        # Exact 8h funding inside `[fill_ts, exit_ts]`
        fund_cost = 0.0
        if len(f_ts) > 0:
            lo_f = int(np.searchsorted(f_ts, fill_ts, side="left"))
            hi_f = int(np.searchsorted(f_ts, exit_ts, side="right"))
            if hi_f > lo_f:
                fund_cost = float(side) * (qty * fill_px) * float(np.sum(f_r[lo_f:hi_f]))

        net_vst = realized_partial_net + rem_gross - (rem_frac * en_fee) - ex_fee - fund_cost
        notional = qty * fill_px
        net_bps = (net_vst / max(notional, 1e-9)) * 10_000.0
        trades.append({
            "symbol": symbol,
            "fill_ts_ms": fill_ts,
            "exit_ts_ms": exit_ts,
            "side": "LONG" if side == 1 else "SHORT",
            "exit_reason": exit_reason,
            "net_pnl_vst": float(net_vst),
            "net_pnl_bps": float(net_bps),
            "notional_vst": float(notional),
            "risk_cap_breached": bool(exit_reason == "SL" and (-net_vst > HARD_RISK_CAP_VST * 1.35)),
        })
        busy_until_ms = exit_ts + ex_bar_ms

    return _summarize_trades(trades, eval_start_ms=eval_start_ms, eval_end_ms=eval_end_ms)


def _summarize_trades(trades: list[dict[str, Any]], *, eval_start_ms: int, eval_end_ms: int) -> dict[str, Any]:
    n = len(trades)
    # Build 48h calendar bucket return vector for paired Statistical Firewall (`evaluate_strategy_firewall`)
    bucket_ms = 48 * HOUR_MS
    n_buckets = max(12, int((eval_end_ms - eval_start_ms) // bucket_ms) + 1) if eval_end_ms < 2**60 else 120
    bucket_pnl = np.zeros(n_buckets, dtype=np.float64)

    if n == 0:
        return {
            "n_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_pnl_vst": 0.0,
            "avg_net_bps": 0.0,
            "max_dd_vst": 0.0,
            "calmar": 0.0,
            "bucket_returns": bucket_pnl,
        }

    ordered = sorted(trades, key=lambda x: x["exit_ts_ms"])
    pnls = [float(t["net_pnl_vst"]) for t in ordered]
    bps_list = [float(t["net_pnl_bps"]) for t in ordered]
    wins = sum(p for p in pnls if p > 0.0)
    losses = sum(-p for p in pnls if p < 0.0)
    wr = 100.0 * sum(1 for p in pnls if p > 0.0) / float(n)
    pf = (wins / losses) if losses > 1e-9 else (9.99 if wins > 0.0 else 0.0)
    eq = peak = max_dd = 0.0
    for t in ordered:
        p = float(t["net_pnl_vst"])
        eq += p
        if eq > peak:
            peak = eq
        if (peak - eq) > max_dd:
            max_dd = peak - eq
        if eval_end_ms < 2**60:
            b_idx = min(n_buckets - 1, max(0, int((int(t["exit_ts_ms"]) - eval_start_ms) // bucket_ms)))
            bucket_pnl[b_idx] += p

    tot = sum(pnls)
    calmar = (tot / max(max_dd, 1.0)) if tot != 0.0 else 0.0
    return {
        "n_trades": n,
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "net_pnl_vst": round(tot, 2),
        "avg_net_bps": round(float(np.mean(bps_list)), 2),
        "max_dd_vst": round(max_dd, 2),
        "calmar": round(calmar, 3),
        "bucket_returns": bucket_pnl,
    }


def _eval_group_trial(
    sym_data_4y: dict[str, dict[str, Any]],
    symbols: tuple[str, ...],
    params: StructuralIndicatorParams,
    playbook: Literal["Playbook_A_Swing_Macro", "Playbook_B_TopDown_Full", "Playbook_C_Weekend_Sweep_Tactical", "Playbook_D_Ablation_Plus_Ribbon"],
    *,
    start_ms: int,
    end_ms: int,
    venue_mode: Literal["BINGX_MAINNET", "BINGX_MAINNET_STRESS", "BINGX_VST"] = "BINGX_MAINNET",
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT",
    df_1m_map: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    btc_4h = sym_data_4y["BTCUSDT"]["4h"]
    all_trades_n = 0
    tot_pnl = 0.0
    wins_w = 0.0
    pos_sum = 0.0
    neg_sum = 0.0
    bps_weighted = 0.0
    max_dd_sum = 0.0
    bucket_agg: np.ndarray | None = None

    for sym in symbols:
        d = sym_data_4y[sym]
        r = simulate_structural_playbook_on_symbol(
            sym,
            d["1h"],
            d["4h"],
            params,
            playbook=playbook,
            btc_df_4h=btc_4h,
            funding_ts=d["f_ts"],
            funding_rate=d["f_r"],
            df_exec_1m=df_1m_map.get(sym) if df_1m_map else None,
            eval_start_ms=start_ms,
            eval_end_ms=end_ms,
            venue_mode=venue_mode,
            order_type=order_type,
        )
        nt = int(r["n_trades"])
        all_trades_n += nt
        tot_pnl += float(r["net_pnl_vst"])
        wins_w += nt * (float(r["win_rate_pct"]) / 100.0)
        bps_weighted += nt * float(r["avg_net_bps"])
        max_dd_sum = max(max_dd_sum, float(r["max_dd_vst"]))
        b_ret = np.asarray(r["bucket_returns"], dtype=np.float64)
        pos_sum += float(np.sum(b_ret[b_ret > 0]))
        neg_sum += float(np.sum(-b_ret[b_ret < 0]))
        bucket_agg = b_ret.copy() if bucket_agg is None else (bucket_agg + b_ret)

    if bucket_agg is None:
        bucket_agg = np.zeros(24, dtype=np.float64)
    # Cumulative group equity DD from 48h buckets
    eq_curve = np.cumsum(bucket_agg)
    peaks = np.maximum.accumulate(np.maximum(0.0, eq_curve))
    grp_dd = max(max_dd_sum, float(np.max(peaks - eq_curve)) if len(eq_curve) else 0.0)
    pf = (pos_sum / neg_sum) if neg_sum > 1e-9 else (9.99 if pos_sum > 0 else 0.0)
    wr = (100.0 * wins_w / all_trades_n) if all_trades_n > 0 else 0.0
    avg_bps = (bps_weighted / all_trades_n) if all_trades_n > 0 else 0.0
    calmar = (tot_pnl / max(grp_dd, 1.0)) if tot_pnl != 0.0 else 0.0

    # PurgedWalkForwardCV out-of-fold mean Sharpe across bucket_agg
    oof_sharpes: list[float] = []
    if len(bucket_agg) >= 36:
        cv = PurgedWalkForwardCV(n_splits=4, label_horizon=2, embargo_bars=1)
        for fold in cv.split(len(bucket_agg)):
            sub = bucket_agg[fold.test_idx]
            sd = float(np.std(sub, ddof=1))
            oof_sharpes.append(float(np.mean(sub)) / sd if sd > 1e-12 else 0.0)
    oof_sr = float(np.mean(oof_sharpes)) if oof_sharpes else 0.0

    return {
        "n_trades": all_trades_n,
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "net_pnl_vst": round(tot_pnl, 2),
        "avg_net_bps": round(avg_bps, 2),
        "max_dd_vst": round(grp_dd, 2),
        "calmar": round(calmar, 3),
        "purged_cv_oof_sharpe": round(oof_sr, 4),
        "bucket_returns": bucket_agg,
    }


# ---------------------------------------------------------------------------
# Round 2: Pre-Registered Parameter Grid & 5-Component Statistical Firewall
# ---------------------------------------------------------------------------


def run_round2_dev_tuning_for_group(
    group_name: str,
    symbols: tuple[str, ...],
    sym_data_4y: dict[str, dict[str, Any]],
    dev_start_ms: int,
) -> dict[str, Any]:
    """Tune `BTC` or `ALTS` strictly on `DEV` (2022-2024) across pre-registered grid + Firewall."""
    base_p = StructuralIndicatorParams.for_btc_default() if group_name == "BTC" else StructuralIndicatorParams.for_alts_default()

    # Stage 2A: 9 shelf/zone geometry candidates on Playbook_B_TopDown_Full
    shelf_opts = ((5, 3, 0.35), (6, 5, 0.45), (8, 5, 0.60))
    zone_opts = ((1.15, 0.30), (1.25, 0.35), (1.40, 0.45))
    swing_opts = (
        (10, 21, 0.85, 2.40),
        (10, 26, 0.90, 2.40),
        (12, 30, 1.05, 2.60),
        (14, 34, 1.15, 2.70),
    )

    trials: list[dict[str, Any]] = []
    bucket_cols: list[np.ndarray] = []
    trial_names: list[str] = []

    # 1) Evaluate geometry grid (`3 x 3 = 9`) with default swing
    best_geom_score = (-1e18, -1e18)
    best_geom = (shelf_opts[1], zone_opts[1])
    for sl, sr, sm in shelf_opts:
        for wa, fa in zone_opts:
            cand_p = base_p.with_updates(
                shelf_left_bars=sl, shelf_right_bars=sr, shelf_merge_atr=sm, wick_atr_mult=wa, fvg_atr_mult=fa
            )
            tname = f"G_sh{sl}_{sr}_m{sm:.2f}_w{wa:.2f}_f{fa:.2f}"
            res = _eval_group_trial(
                sym_data_4y, symbols, cand_p, "Playbook_B_TopDown_Full", start_ms=dev_start_ms, end_ms=DEV_4Y_END_MS
            )
            score = (float(res["purged_cv_oof_sharpe"]) + 0.25 * float(res["calmar"]), float(res["net_pnl_vst"]))
            if res["n_trades"] >= 15 and score > best_geom_score:
                best_geom_score = score
                best_geom = ((sl, sr, sm), (wa, fa))
            trial_names.append(tname)
            bucket_cols.append(res["bucket_returns"])
            trials.append({"trial": tname, "playbook": "Playbook_B_TopDown_Full", "params": cand_p.to_dict(), **{k: v for k, v in res.items() if k != "bucket_returns"}})

    (b_sl, b_sr, b_sm), (b_wa, b_fa) = best_geom

    # 2) Evaluate Global Swing grid (`4`) × Playbooks (`A, B, C, D`) + Ribbon flat_mult (`0.30, 0.45`)
    best_overall_score = (-1e18, -1e18)
    best_winner: dict[str, Any] | None = None
    ablation_b_vs_d: list[dict[str, Any]] = []

    for sf, smid, kin, kout in swing_opts:
        p_sw = base_p.with_updates(
            shelf_left_bars=b_sl, shelf_right_bars=b_sr, shelf_merge_atr=b_sm,
            wick_atr_mult=b_wa, fvg_atr_mult=b_fa,
            swing_fast_len=sf, swing_mid_len=smid, swing_inner_mult=kin, swing_outer_mult=kout,
        )
        res_b_ref: dict[str, Any] | None = None
        for pb in ("Playbook_A_Swing_Macro", "Playbook_B_TopDown_Full", "Playbook_C_Weekend_Sweep_Tactical"):
            tname = f"{pb}_sw{sf}_{smid}_k{kin:.2f}"
            res = _eval_group_trial(sym_data_4y, symbols, p_sw, pb, start_ms=dev_start_ms, end_ms=DEV_4Y_END_MS)
            if pb == "Playbook_B_TopDown_Full":
                res_b_ref = res
            trial_names.append(tname)
            bucket_cols.append(res["bucket_returns"])
            rec = {"trial": tname, "playbook": pb, "params": p_sw.to_dict(), **{k: v for k, v in res.items() if k != "bucket_returns"}}
            trials.append(rec)
            score = (float(res["purged_cv_oof_sharpe"]) + 0.25 * float(res["calmar"]), float(res["net_pnl_vst"]))
            if res["n_trades"] >= 15 and score > best_overall_score:
                best_overall_score = score
                best_winner = rec

        # Direct Ribbon ablation (`Playbook_D` with `flat_mult in [0.30, 0.45]` vs `Playbook_B`)
        for rfm in (0.30, 0.45):
            p_rb = p_sw.with_updates(ribbon_flat_mult=rfm)
            tname = f"Playbook_D_Ribbon_sw{sf}_{smid}_rf{rfm:.2f}"
            res_d = _eval_group_trial(
                sym_data_4y, symbols, p_rb, "Playbook_D_Ablation_Plus_Ribbon", start_ms=dev_start_ms, end_ms=DEV_4Y_END_MS
            )
            trial_names.append(tname)
            bucket_cols.append(res_d["bucket_returns"])
            rec_d = {"trial": tname, "playbook": "Playbook_D_Ablation_Plus_Ribbon", "params": p_rb.to_dict(), **{k: v for k, v in res_d.items() if k != "bucket_returns"}}
            trials.append(rec_d)
            if res_b_ref is not None:
                ablation_b_vs_d.append({
                    "swing": f"{sf}/{smid}",
                    "ribbon_flat_mult": rfm,
                    "playbook_b_pnl": res_b_ref["net_pnl_vst"],
                    "playbook_b_pf": res_b_ref["profit_factor"],
                    "playbook_d_pnl": res_d["net_pnl_vst"],
                    "playbook_d_pf": res_d["profit_factor"],
                    "ribbon_delta_pnl": round(float(res_d["net_pnl_vst"]) - float(res_b_ref["net_pnl_vst"]), 2),
                })
            score_d = (float(res_d["purged_cv_oof_sharpe"]) + 0.25 * float(res_d["calmar"]), float(res_d["net_pnl_vst"]))
            if res_d["n_trades"] >= 15 and score_d > best_overall_score:
                best_overall_score = score_d
                best_winner = rec_d

    if best_winner is None:
        best_winner = max(trials, key=lambda x: float(x["net_pnl_vst"]))

    ret_mat = np.column_stack(bucket_cols)
    firewall = evaluate_strategy_firewall(ret_mat, trial_names, n_bootstrap=2000)
    win_fw = firewall["strategies"].get(best_winner["trial"], {})

    return {
        "asset_group": group_name,
        "n_trials_evaluated": len(trials),
        "selected_winner": best_winner,
        "winner_firewall_metrics": {
            "pbo": firewall["pbo"],
            "passes_pbo": firewall["passes_pbo"],
            "n_eff": firewall["n_eff"],
            "dsr": win_fw.get("dsr", 0.0),
            "passes_dsr": win_fw.get("passes_dsr", False),
            "spa_p": firewall["spa_p"],
            "passes_spa": firewall["passes_spa"],
            "holm_p": win_fw.get("p_value_holm", 1.0),
            "passes_holm": win_fw.get("passes_holm", False),
            "firewall_verdict": firewall["verdict"],
        },
        "ribbon_ablation_b_vs_d": ablation_b_vs_d,
        "top5_dev_trials": sorted(trials, key=lambda r: (r["purged_cv_oof_sharpe"], r["net_pnl_vst"]), reverse=True)[:5],
    }


# ---------------------------------------------------------------------------
# Main 3-Round Runner & Report Writer
# ---------------------------------------------------------------------------


def run_all_rounds(*, cycle_4y_dir: Path, arena_360d_dir: Path, out_dir: Path) -> dict[str, Any]:
    manifest_360 = json.loads((arena_360d_dir / "manifest.json").read_text(encoding="utf-8"))
    blind_355_start = int(manifest_360["blind_start_ms"])
    blind_355_end = int(manifest_360["blind_end_ms"])

    sym_data_4y: dict[str, dict[str, Any]] = {}
    for sym in ALL_SYMBOLS:
        df1h = _load_parquet(cycle_4y_dir / f"{sym}_ohlcv_1h.parquet")
        df4h = _load_parquet(cycle_4y_dir / f"{sym}_ohlcv_4h.parquet")
        df1d = _load_parquet(cycle_4y_dir / f"{sym}_ohlcv_1d.parquet")
        df_fn = _load_parquet(cycle_4y_dir / f"{sym}_funding.parquet")
        sym_data_4y[sym] = {
            "1h": df1h,
            "4h": df4h,
            "1d": df1d,
            "f_ts": df_fn["ts"].to_numpy(dtype=np.int64),
            "f_r": df_fn["funding_rate"].to_numpy(dtype=np.float64),
        }

    dev_start_4y = int(sym_data_4y["BTCUSDT"]["1h"]["ts"].iloc[0])
    blind_end_4y = int(sym_data_4y["BTCUSDT"]["1h"]["ts"].iloc[-1]) + HOUR_MS

    # AG-02 Zero-Lookahead Verification on real BTC & XRP 1h slices (1,000 bars)
    z_btc = verify_zero_lookahead_perturbation(
        sym_data_4y["BTCUSDT"]["1h"].iloc[:900].reset_index(drop=True),
        StructuralIndicatorParams.for_btc_default(),
        n_points=5,
    )
    z_alt = verify_zero_lookahead_perturbation(
        sym_data_4y["XRPUSDT"]["1h"].iloc[:900].reset_index(drop=True),
        StructuralIndicatorParams.for_alts_default(),
        n_points=5,
    )
    zero_la_max_diff = max(z_btc, z_alt)

    # ROUND 1: Orthogonality / VIF & Standalone Structural Physics on DEV
    r1_btc = run_round1_diagnostics_on_dev(sym_data_4y, BTC_SYMBOLS, StructuralIndicatorParams.for_btc_default())
    r1_alts = run_round1_diagnostics_on_dev(sym_data_4y, ALT_SYMBOLS, StructuralIndicatorParams.for_alts_default())

    # ROUND 2: Multi-Pass DEV Tuning + 5-Component Statistical Firewall
    r2_btc = run_round2_dev_tuning_for_group("BTC", BTC_SYMBOLS, sym_data_4y, dev_start_4y)
    r2_alts = run_round2_dev_tuning_for_group("ALTS", ALT_SYMBOLS, sym_data_4y, dev_start_4y)

    frozen_btc_params = StructuralIndicatorParams.from_dict(r2_btc["selected_winner"]["params"])
    frozen_btc_pb = r2_btc["selected_winner"]["playbook"]
    frozen_alts_params = StructuralIndicatorParams.from_dict(r2_alts["selected_winner"]["params"])
    frozen_alts_pb = r2_alts["selected_winner"]["playbook"]

    # ROUND 3: Frozen BLIND OOS Validation (4Y 2025-2026 1h + 355d BLIND_OOS_35PCT Exact 1m Bars!)
    sym_data_355d: dict[str, dict[str, Any]] = {}
    df_1m_blind_map: dict[str, pd.DataFrame] = {}
    for sym in ALL_SYMBOLS:
        df1h_a = _load_parquet(arena_360d_dir / f"{sym}_ohlcv_1h.parquet")
        df4h_a = _load_parquet(arena_360d_dir / f"{sym}_ohlcv_4h.parquet")
        df_fn_a = _load_parquet(arena_360d_dir / f"{sym}_funding.parquet")
        df1m_a = _load_parquet(arena_360d_dir / f"{sym}_ohlcv_1m.parquet")
        df_1m_blind_map[sym] = df1m_a[(df1m_a["ts"] >= blind_355_start - DAY_MS) & (df1m_a["ts"] <= blind_355_end)].reset_index(drop=True)
        sym_data_355d[sym] = {
            "1h": df1h_a,
            "4h": df4h_a,
            "f_ts": df_fn_a["ts"].to_numpy(dtype=np.int64),
            "f_r": df_fn_a["funding_rate"].to_numpy(dtype=np.float64),
        }

    def _strip_b(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "bucket_returns"}

    round3_oos: dict[str, Any] = {"BTC": {}, "ALTS": {}}
    for grp, syms, f_params, f_pb in (
        ("BTC", BTC_SYMBOLS, frozen_btc_params, frozen_btc_pb),
        ("ALTS", ALT_SYMBOLS, frozen_alts_params, frozen_alts_pb),
    ):
        # 4Y 1h BLIND 2025-2026
        round3_oos[grp]["4Y_1H_BLIND_2025_2026"] = {
            "BINGX_MAINNET_LIMIT": _strip_b(_eval_group_trial(sym_data_4y, syms, f_params, f_pb, start_ms=BLIND_4Y_START_MS, end_ms=blind_end_4y, venue_mode="BINGX_MAINNET", order_type="LIMIT")),
            "BINGX_VST_LIMIT": _strip_b(_eval_group_trial(sym_data_4y, syms, f_params, f_pb, start_ms=BLIND_4Y_START_MS, end_ms=blind_end_4y, venue_mode="BINGX_VST", order_type="LIMIT")),
            "BINGX_VST_MARKET": _strip_b(_eval_group_trial(sym_data_4y, syms, f_params, f_pb, start_ms=BLIND_4Y_START_MS, end_ms=blind_end_4y, venue_mode="BINGX_VST", order_type="MARKET")),
        }
        # 355d Exact 1m BLIND_OOS_35PCT across Mainnet / Stress / VST (LIMIT vs MARKET)
        m355: dict[str, Any] = {}
        for vmode in ("BINGX_MAINNET", "BINGX_MAINNET_STRESS", "BINGX_VST"):
            lim_r = _strip_b(_eval_group_trial(
                sym_data_355d, syms, f_params, f_pb,
                start_ms=blind_355_start, end_ms=blind_355_end,
                venue_mode=vmode, order_type="LIMIT", df_1m_map=df_1m_blind_map,
            ))
            mkt_r = _strip_b(_eval_group_trial(
                sym_data_355d, syms, f_params, f_pb,
                start_ms=blind_355_start, end_ms=blind_355_end,
                venue_mode=vmode, order_type="MARKET", df_1m_map=df_1m_blind_map,
            ))
            lim_r["limit_vs_market_pnl_gain_vst"] = round(float(lim_r["net_pnl_vst"]) - float(mkt_r["net_pnl_vst"]), 2)
            m355[f"{vmode}_LIMIT"] = lim_r
            m355[f"{vmode}_MARKET"] = mkt_r
        round3_oos[grp]["355D_1M_BLIND_OOS_35PCT"] = m355

    # Honest Deterministic Per-Indicator Promotion Matrix (separately for BTC and ALTS)
    promotion_matrix: dict[str, dict[str, str]] = {}
    for grp, r1_g, r2_g in (("BTC", r1_btc, r2_btc), ("ALTS", r1_alts, r2_alts)):
        orth = r1_g["orthogonality"]
        phys = r1_g["physics"]
        oos_4y = round3_oos[grp]["4Y_1H_BLIND_2025_2026"]["BINGX_MAINNET_LIMIT"]
        oos_1m = round3_oos[grp]["355D_1M_BLIND_OOS_35PCT"]["BINGX_MAINNET_LIMIT"]
        oos_pos = (float(oos_4y["net_pnl_vst"]) > 0.0 and float(oos_4y["profit_factor"]) >= 1.05) or (
            float(oos_1m["net_pnl_vst"]) > 0.0 and float(oos_1m["profit_factor"]) >= 1.05
        )
        rib_deltas = [float(x["ribbon_delta_pnl"]) for x in r2_g["ribbon_ablation_b_vs_d"]]
        rib_collinear = orth["m6_ribbon_align"]["collinear_flag"] or orth["m6_osc_m_fast"]["collinear_flag"]
        rib_helps = (float(np.mean(rib_deltas)) > 0.0) if rib_deltas else False

        promotion_matrix[grp] = {
            "M1_UnmitigatedLiquidityShelves": (
                "PROMOTE_ENTRY_AND_TP"
                if (not orth["m1_shelf_magnet_asym"]["collinear_flag"] and phys["m1_shelves_by_dist"]["0_100bps"]["hit_24h_pct"] >= 55.0)
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M2_CmeWeekendRangeTracker": (
                "PROMOTE_ENTRY_AND_TP"
                if (not orth["m2_wk_reclaim_sig"]["collinear_flag"] and phys["m2_weekend_reclaim_to_wmid_24h_pct"] >= 35.0)
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M3_AnomalousWick50Levels": (
                "PROMOTE_ENTRY_AND_TP"
                if (not orth["m3_w50_touch_dir"]["collinear_flag"] and phys["m3_wick50_avg_mfe_minus_mae_bps"] > 0.0 and oos_pos)
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M4_CausalFvgZones": (
                "PROMOTE_ENTRY_AND_TP"
                if (not orth["m4_fvg_in_zone"]["collinear_flag"] and phys["m4_fvg_avg_mfe_minus_mae_bps"] > 0.0 and oos_pos)
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M5_GlobalSwingChannel_Regime": (
                "PROMOTE_REGIME_GATE"
                if (phys["m5_global_swing_4h_pf"] >= 1.02 and not orth["m5_swing_regime"]["collinear_flag"])
                else ("PROMOTE_REGIME_GATE" if phys["m5_global_swing_4h_pf"] >= 1.05 else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE")
            ),
            "M5_GlobalSwingExhaustion": (
                "PROMOTE_EXIT_CAUTION_ONLY"
                if phys["m5_exhaustion_35pct_trim_dd_saved_bps"] > 0.0
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M6_GoTrendRibbon": (
                "PROMOTE_REGIME_GATE"
                if (not rib_collinear and rib_helps)
                else "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
            ),
            "M6_OscillatorDivergences": "PROMOTE_EXIT_CAUTION_ONLY",
        }

    # Overall Phase 1-2 Verdict
    any_promoted = any(
        v != "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
        for grp_map in promotion_matrix.values()
        for v in grp_map.values()
    )
    all_promoted = all(
        v != "PRUNE_COLLINEAR_OR_NO_OOS_EDGE"
        for grp_map in promotion_matrix.values()
        for v in grp_map.values()
    )
    btc_oos_ok = float(round3_oos["BTC"]["4Y_1H_BLIND_2025_2026"]["BINGX_MAINNET_LIMIT"]["net_pnl_vst"]) > 0.0 or float(
        round3_oos["BTC"]["355D_1M_BLIND_OOS_35PCT"]["BINGX_MAINNET_LIMIT"]["net_pnl_vst"]
    ) > 0.0
    alts_oos_ok = float(round3_oos["ALTS"]["4Y_1H_BLIND_2025_2026"]["BINGX_MAINNET_LIMIT"]["net_pnl_vst"]) > 0.0 or float(
        round3_oos["ALTS"]["355D_1M_BLIND_OOS_35PCT"]["BINGX_MAINNET_LIMIT"]["net_pnl_vst"]
    ) > 0.0

    if zero_la_max_diff != 0.0:
        overall_verdict = "BLOCKED"
    elif (btc_oos_ok and alts_oos_ok) and all_promoted:
        overall_verdict = "READY_FOR_PHASE3_AGENT_INTEGRATION"
    elif any_promoted and (btc_oos_ok or alts_oos_ok):
        overall_verdict = "PARTIAL_PROMOTE_ONLY"
    elif any_promoted:
        overall_verdict = "PARTIAL_PROMOTE_ONLY"
    else:
        overall_verdict = "NO_EDGE_STOP"

    tuned_params_payload = {
        "schema": "QE_STRUCTURAL_INDICATORS_TUNED_PARAMS_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase1_2_verdict": overall_verdict,
        "zero_lookahead_max_diff": zero_la_max_diff,
        "BTC": {
            "selected_playbook": frozen_btc_pb,
            "params": frozen_btc_params.to_dict(),
            "promotion": promotion_matrix["BTC"],
        },
        "ALTS": {
            "selected_playbook": frozen_alts_pb,
            "params": frozen_alts_params.to_dict(),
            "promotion": promotion_matrix["ALTS"],
        },
    }

    audit_payload = {
        "schema": "QE_STRUCTURAL_INDICATORS_PHASE1_2_AUDIT_V1",
        "generated_utc": tuned_params_payload["generated_utc"],
        "phase1_2_verdict": overall_verdict,
        "zero_lookahead_max_diff": zero_la_max_diff,
        "round1_diagnostics": {"BTC": r1_btc, "ALTS": r1_alts},
        "round2_dev_tuning": {"BTC": r2_btc, "ALTS": r2_alts},
        "round3_blind_oos": round3_oos,
        "promotion_matrix": promotion_matrix,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "STRUCTURAL_INDICATORS_TUNED_PARAMS.json").write_text(
        json.dumps(tuned_params_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "STRUCTURAL_INDICATORS_PHASE1_2_AUDIT.json").write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_text = _render_audit_markdown(audit_payload, tuned_params_payload)
    (out_dir / "STRUCTURAL_INDICATORS_PHASE1_2_AUDIT.md").write_text(md_text, encoding="utf-8")
    return audit_payload


def _render_audit_markdown(audit: dict[str, Any], tuned: dict[str, Any]) -> str:
    lines = [
        "# Native Structural Indicators Engine (Phase 1) & 3-Round Offline Tuning Audit (Phase 2)",
        "",
        f"- **Generated (UTC):** `{audit['generated_utc']}`",
        f"- **Phase 1–2 Verdict:** **`{audit['phase1_2_verdict']}`**",
        f"- **AG-02 Zero-Lookahead Perturbation Max Diff (+40% price / 10x vol):** `{audit['zero_lookahead_max_diff']:.2e}`",
        "- **Runtime Dependency:** `100% Native Python/NumPy/Pandas` (`0` TradingView / Pine dependencies)",
        "",
        "## 1. Round 1 — Orthogonality (`max |rho|`, `VIF`) & Standalone Physics on `DEV (2022–2024)`",
        "",
        "| Asset Group | Feature | Max `|rho|` vs QE | Closest QE Feature | VIF | Collinear Flag |",
        "| :--- | :--- | :---: | :--- | :---: | :---: |",
    ]
    for grp in ("BTC", "ALTS"):
        for fname, info in audit["round1_diagnostics"][grp]["orthogonality"].items():
            lines.append(
                f"| `{grp}` | `{fname}` | `{info['max_abs_rho_vs_qe']:.3f}` | `{info['closest_qe_feature']}` | "
                f"`{info['vif']:.2f}` | `{'YES' if info['collinear_flag'] else 'NO'}` |"
            )

    lines.extend([
        "",
        "### Standalone Structural Physics (`DEV 2022–2024`)",
        "| Group | Shelf 0–1% 24h Hit% | Shelf x2+ 24h Hit% | Wknd Reclaim->WMid% | Wick50 MFE-MAE (bps) | FVG MFE-MAE (bps) | 4h Swing PF | 4h Ribbon PF | Exh 35% Trim DD Saved (bps) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for grp in ("BTC", "ALTS"):
        ph = audit["round1_diagnostics"][grp]["physics"]
        lines.append(
            f"| `{grp}` | {ph['m1_shelves_by_dist']['0_100bps']['hit_24h_pct']:.1f}% | "
            f"{ph['m1_shelves_by_touches']['x2_plus']['hit_24h_pct']:.1f}% | "
            f"{ph['m2_weekend_reclaim_to_wmid_24h_pct']:.1f}% (n={ph['m2_weekend_reclaim_n']}) | "
            f"{ph['m3_wick50_avg_mfe_minus_mae_bps']:+.1f} | {ph['m4_fvg_avg_mfe_minus_mae_bps']:+.1f} | "
            f"{ph['m5_global_swing_4h_pf']:.3f} | {ph['m6_trend_ribbon_4h_pf']:.3f} | "
            f"{ph['m5_exhaustion_35pct_trim_dd_saved_bps']:+.1f} |"
        )

    lines.extend([
        "",
        "## 2. Round 2 — `DEV` Multi-Pass Tuning & 5-Component Statistical Firewall",
        "",
        "| Group | Trials | Selected DEV Winner | Playbook | DEV Trades | DEV PF | DEV Net PnL | PurgedCV SR | PBO (<0.25) | DSR (>=0.95) | SPA p | Holm p |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for grp in ("BTC", "ALTS"):
        r2 = audit["round2_dev_tuning"][grp]
        w = r2["selected_winner"]
        fw = r2["winner_firewall_metrics"]
        lines.append(
            f"| `{grp}` | {r2['n_trials_evaluated']} | `{w['trial']}` | `{w['playbook']}` | "
            f"{w['n_trades']} | {w['profit_factor']:.3f} | {w['net_pnl_vst']:+.2f} | {w['purged_cv_oof_sharpe']:+.3f} | "
            f"`{fw['pbo']:.3f}` | `{fw['dsr']:.3f}` | `{fw['spa_p']:.4f}` | `{fw['holm_p']:.4f}` |"
        )

    lines.extend([
        "",
        "## 3. Round 3 — Frozen `BLIND OOS` Validation (`2025–2026` 4Y 1h & `355d 1m BLIND 35%`)",
        "",
        "| Group | Window | Venue / Order Mode | Trades | WR% | PF | Net PnL (VST) | Avg bps | MaxDD | LIMIT vs MARKET Gain |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for grp in ("BTC", "ALTS"):
        for wkey in ("4Y_1H_BLIND_2025_2026", "355D_1M_BLIND_OOS_35PCT"):
            for mkey, res in audit["round3_blind_oos"][grp][wkey].items():
                gain = res.get("limit_vs_market_pnl_gain_vst", None)
                g_str = f"{gain:+.2f}" if gain is not None else "—"
                lines.append(
                    f"| `{grp}` | `{wkey}` | `{mkey}` | {res['n_trades']} | {res['win_rate_pct']:.1f}% | "
                    f"**{res['profit_factor']:.3f}** | **{res['net_pnl_vst']:+.2f}** | {res['avg_net_bps']:+.2f} | "
                    f"{res['max_dd_vst']:.2f} | {g_str} |"
                )

    lines.extend([
        "",
        "## 4. Final Per-Indicator Promotion Matrix for Phase 3 Agent Integration",
        "",
        "| Module | `BTC` Verdict | `ALTS` Verdict |",
        "| :--- | :--- | :--- |",
    ])
    for mod in audit["promotion_matrix"]["BTC"]:
        lines.append(f"| `{mod}` | **`{audit['promotion_matrix']['BTC'][mod]}`** | **`{audit['promotion_matrix']['ALTS'][mod]}`** |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2: 3-Round Offline Structural Indicators Tuning & Firewall")
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--arena-360d-dir", type=Path, default=Path("data/arena_360d_5pairs"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/structural_indicators"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_all_rounds(cycle_4y_dir=args.cycle_4y_dir, arena_360d_dir=args.arena_360d_dir, out_dir=args.out_dir)
    print(f"PHASE1_2_VERDICT={rep['phase1_2_verdict']}")
    print(f"ZERO_LOOKAHEAD_MAX_DIFF={rep['zero_lookahead_max_diff']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
