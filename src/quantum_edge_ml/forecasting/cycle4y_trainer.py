"""4-Year Institutional 1h Triple-Barrier LightGBM Trainer & Statistical Audit (Track 2).

Strictly causal, zero-lookahead, read-only over ``data/cycle_4y_btc_universe/``.
Enforces XRPUSDT exclusion from core_symbols, Dev/Purge/Blind chronological separation,
orthogonality hygiene, PurgedWalkForwardCV + CPCV(6, 2) PBO, Beta vs Platt calibration,
and honest Blind promotion gates (never silently promoting a failed model).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from quantum_edge_core.evaluation.alpha_attribution import hansen_spa_test
from quantum_edge_ml.forecasting.purged_cv import (
    CombinatorialPurgedKFoldCV,
    PurgedWalkForwardCV,
    brier_score,
    compute_pbo,
    log_loss,
)

CORE_SYMBOLS_DEFAULT: tuple[str, ...] = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
ANCHOR_SYMBOL_DEFAULT: str = "BTCUSDT"
FORBIDDEN_CORE_SYMBOLS: frozenset[str] = frozenset({"XRPUSDT"})

EPOCH_RANGES: tuple[tuple[str, str, str], ...] = (
    ("E1_2022_BEAR", "2022-01-01", "2023-01-01"),
    ("E2_2023_RECOVERY", "2023-01-01", "2024-01-01"),
    ("E3_2024_ETF_HALVING", "2024-01-01", "2025-01-01"),
    ("E4_2025_2026_LATE", "2025-01-01", "2027-01-01"),
)

FEATURE_COLUMNS: tuple[str, ...] = (
    # Price & Trend
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "vwap_z_24h",
    "ema20_50_spread_bps",
    "di_diff_14",
    "rsi_14_norm",
    "bb_pct_b_20",
    "atr_1h_bps",
    "rv_24h_bps",
    "vol_ratio_4h_24h",
    # Cross-Asset BTC Anchor
    "btc_ret_1h",
    "btc_ret_4h",
    "btc_ret_24h",
    "resid_alpha_4h_bps",
    "resid_alpha_24h_bps",
    "btc_rv_24h_bps",
    # Spot-Perp Basis
    "basis_bps",
    "basis_z_72h",
    "basis_delta_4h",
    # Derivatives (Real 4Y OI, L/S, Funding)
    "oi_delta_1h_pct",
    "oi_delta_4h_pct",
    "oi_delta_24h_pct",
    "oi_price_quadrant",
    "ls_ratio_log",
    "ls_ratio_z_72h",
    "ls_ratio_delta_4h",
    "funding_8h_bps",
    "funding_z_72h",
    # Options Implied Vol (Deribit DVOL)
    "btc_dvol",
    "btc_dvol_z_72h",
    "btc_dvol_delta_24h",
    "eth_btc_dvol_spread",
    # Cyclical Time
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
)


@dataclass(frozen=True)
class TrainerConfig:
    cycle_4y_dir: Path = Path("data/cycle_4y_btc_universe")
    core_symbols: tuple[str, ...] = CORE_SYMBOLS_DEFAULT
    anchor_symbol: str = ANCHOR_SYMBOL_DEFAULT
    horizon_hours: int = 12
    dev_fraction: float = 0.75
    purge_hours: int = 72
    embargo_hours: int = 24
    sl_min_bps: float = 60.0
    sl_max_bps: float = 260.0
    sl_atr_mult: float = 1.25
    rr_target: float = 2.0
    sigma_floor_bps: float = 45.0
    n_jobs: int = 4
    seed: int = 42
    # Cost models (bps)
    mainnet_maker_bps: float = 2.0
    mainnet_taker_sl_bps: float = 5.7  # 5.0 taker + 0.7 slip
    vst_maker_bps: float = 2.0
    vst_half_spread_bps: float = 14.0
    vst_stress_spread_bps: float = 25.0


def _validate_symbols(core_symbols: Sequence[str], anchor_symbol: str) -> tuple[tuple[str, ...], str]:
    core = tuple(str(s).strip().upper() for s in core_symbols if str(s).strip())
    if not core:
        raise ValueError("core_symbols must be non-empty")
    forbidden = set(core) & FORBIDDEN_CORE_SYMBOLS
    if forbidden:
        raise ValueError(f"XRPUSDT must stay strictly isolated from core_symbols, found: {sorted(forbidden)}")
    anchor = str(anchor_symbol or ANCHOR_SYMBOL_DEFAULT).strip().upper()
    return core, anchor


def _normalize_ts_ms(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ts"] = pd.to_numeric(out["ts"], errors="coerce").astype("int64")
    out = out.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    return out


def _causal_rsi_norm(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return ((rsi - 50.0) / 50.0).fillna(0.0)


def _causal_di_diff_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series]:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0.0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0.0), dn_move, 0.0), index=high.index)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan)
    di_diff = (plus_di - minus_di).fillna(0.0)
    atr_bps = ((atr / close.replace(0.0, np.nan)) * 1e4).fillna(0.0)
    return di_diff, atr_bps


def _causal_zscore(series: pd.Series, window: int) -> pd.Series:
    min_p = max(12, window // 4)
    mean = series.rolling(window, min_periods=min_p).mean()
    std = series.rolling(window, min_periods=min_p).std(ddof=0)
    return ((series - mean) / std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-6.0, 6.0)


def _align_symbol_frame(
    *,
    symbol: str,
    ohlcv_1h: pd.DataFrame,
    btc_1h: pd.DataFrame,
    spot_1h: pd.DataFrame | None,
    oi_1h: pd.DataFrame | None,
    ls_1h: pd.DataFrame | None,
    funding: pd.DataFrame | None,
    btc_dvol: pd.DataFrame | None,
    eth_dvol: pd.DataFrame | None,
) -> pd.DataFrame:
    """Strictly causal timestamp alignment (no future fill, no gap fabrication)."""
    df = _normalize_ts_ms(ohlcv_1h)[["ts", "open", "high", "low", "close", "volume"]].copy()
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df["symbol"] = str(symbol).upper()

    # Exact inner join with BTC anchor on timestamp (zero forward-fill across missing bars)
    btc = _normalize_ts_ms(btc_1h)[["ts", "close"]].rename(columns={"close": "btc_close"})
    btc["btc_close"] = pd.to_numeric(btc["btc_close"], errors="coerce")
    df = df.merge(btc, on="ts", how="inner")

    # Backward-only merge_asof with strict freshness caps
    hour_ms = 3_600_000
    if spot_1h is not None and not spot_1h.empty:
        sp = _normalize_ts_ms(spot_1h)[["ts", "close"]].rename(columns={"close": "spot_close"})
        sp["spot_close"] = pd.to_numeric(sp["spot_close"], errors="coerce")
        df = pd.merge_asof(df, sp, on="ts", direction="backward", tolerance=2 * hour_ms)
    else:
        df["spot_close"] = np.nan

    if oi_1h is not None and not oi_1h.empty:
        oi = _normalize_ts_ms(oi_1h)[["ts", "oi"]]
        oi["oi"] = pd.to_numeric(oi["oi"], errors="coerce")
        df = pd.merge_asof(df, oi, on="ts", direction="backward", tolerance=2 * hour_ms)
    else:
        df["oi"] = np.nan

    if ls_1h is not None and not ls_1h.empty:
        ls = _normalize_ts_ms(ls_1h)[["ts", "buy_ratio", "sell_ratio"]]
        ls["buy_ratio"] = pd.to_numeric(ls["buy_ratio"], errors="coerce")
        ls["sell_ratio"] = pd.to_numeric(ls["sell_ratio"], errors="coerce")
        df = pd.merge_asof(df, ls, on="ts", direction="backward", tolerance=2 * hour_ms)
    else:
        df["buy_ratio"] = np.nan
        df["sell_ratio"] = np.nan

    if funding is not None and not funding.empty:
        fd = _normalize_ts_ms(funding)[["ts", "funding_rate"]]
        fd["funding_rate"] = pd.to_numeric(fd["funding_rate"], errors="coerce")
        df = pd.merge_asof(df, fd, on="ts", direction="backward", tolerance=12 * hour_ms)
    else:
        df["funding_rate"] = np.nan

    if btc_dvol is not None and not btc_dvol.empty:
        bd = _normalize_ts_ms(btc_dvol)[["ts", "dvol_close"]].rename(columns={"dvol_close": "btc_dvol_raw"})
        bd["btc_dvol_raw"] = pd.to_numeric(bd["btc_dvol_raw"], errors="coerce")
        df = pd.merge_asof(df, bd, on="ts", direction="backward", tolerance=4 * hour_ms)
    else:
        df["btc_dvol_raw"] = np.nan

    if eth_dvol is not None and not eth_dvol.empty:
        ed = _normalize_ts_ms(eth_dvol)[["ts", "dvol_close"]].rename(columns={"dvol_close": "eth_dvol_raw"})
        ed["eth_dvol_raw"] = pd.to_numeric(ed["eth_dvol_raw"], errors="coerce")
        df = pd.merge_asof(df, ed, on="ts", direction="backward", tolerance=4 * hour_ms)
    else:
        df["eth_dvol_raw"] = np.nan

    return df.sort_values("ts").reset_index(drop=True)


def build_causal_features(aligned: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal 1h institutional features from an aligned symbol dataframe.

    Every operation uses only rows ``<= t0`` (no centered windows, no bfill, no negative shift).
    """
    df = aligned.copy().sort_values("ts").reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float).clip(lower=0.0)
    btc_close = df["btc_close"].astype(float)

    # Flag contiguous bar sequences so multi-day gaps (e.g. LINKUSDT) reset rolling pct changes safely
    dt_hours = (df["ts"].diff() / 3_600_000.0).fillna(1.0)
    is_gap = dt_hours > 2.5

    log_ret_1h = np.log(close / close.shift(1).replace(0.0, np.nan))
    log_ret_1h = log_ret_1h.where(~is_gap, np.nan).fillna(0.0)
    df["ret_1h"] = log_ret_1h * 1e4
    df["ret_4h"] = (np.log(close / close.shift(4).replace(0.0, np.nan))).where(~is_gap.rolling(4, min_periods=1).max().astype(bool), np.nan).fillna(0.0) * 1e4
    df["ret_24h"] = (np.log(close / close.shift(24).replace(0.0, np.nan))).where(~is_gap.rolling(24, min_periods=1).max().astype(bool), np.nan).fillna(0.0) * 1e4

    # VWAP z-score (24h causal rolling)
    tp = (high + low + close) / 3.0
    pv_24 = (tp * vol).rolling(24, min_periods=6).sum()
    v_24 = vol.rolling(24, min_periods=6).sum()
    vwap_24 = pv_24 / v_24.replace(0.0, np.nan)
    vwap_std = (close - vwap_24).rolling(24, min_periods=6).std(ddof=0)
    df["vwap_z_24h"] = ((close - vwap_24) / vwap_std.replace(0.0, np.nan)).fillna(0.0).clip(-6.0, 6.0)

    ema20 = close.ewm(span=20, adjust=False, min_periods=10).mean()
    ema50 = close.ewm(span=50, adjust=False, min_periods=20).mean()
    df["ema20_50_spread_bps"] = (((ema20 / ema50.replace(0.0, np.nan)) - 1.0) * 1e4).fillna(0.0).clip(-2000.0, 2000.0)

    di_diff, atr_bps = _causal_di_diff_atr(high, low, close, period=14)
    df["di_diff_14"] = di_diff
    df["atr_1h_bps"] = atr_bps
    df["rsi_14_norm"] = _causal_rsi_norm(close, period=14)

    bb_mid = close.rolling(20, min_periods=10).mean()
    bb_std = close.rolling(20, min_periods=10).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    df["bb_pct_b_20"] = ((close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)).fillna(0.5).clip(-2.0, 3.0)

    df["rv_24h_bps"] = log_ret_1h.rolling(24, min_periods=6).std(ddof=0).fillna(0.0) * 1e4
    vol_4 = vol.rolling(4, min_periods=2).mean()
    vol_24 = vol.rolling(24, min_periods=6).mean()
    df["vol_ratio_4h_24h"] = (vol_4 / vol_24.replace(0.0, np.nan)).fillna(1.0).clip(0.0, 10.0)

    # Cross-Asset BTC anchor
    btc_log_1h = np.log(btc_close / btc_close.shift(1).replace(0.0, np.nan)).where(~is_gap, np.nan).fillna(0.0)
    df["btc_ret_1h"] = btc_log_1h * 1e4
    df["btc_ret_4h"] = (np.log(btc_close / btc_close.shift(4).replace(0.0, np.nan))).where(~is_gap.rolling(4, min_periods=1).max().astype(bool), np.nan).fillna(0.0) * 1e4
    df["btc_ret_24h"] = (np.log(btc_close / btc_close.shift(24).replace(0.0, np.nan))).where(~is_gap.rolling(24, min_periods=1).max().astype(bool), np.nan).fillna(0.0) * 1e4
    df["resid_alpha_4h_bps"] = (df["ret_4h"] - df["btc_ret_4h"]).clip(-2000.0, 2000.0)
    df["resid_alpha_24h_bps"] = (df["ret_24h"] - df["btc_ret_24h"]).clip(-4000.0, 4000.0)
    df["btc_rv_24h_bps"] = btc_log_1h.rolling(24, min_periods=6).std(ddof=0).fillna(0.0) * 1e4

    # Spot-Perp Basis
    spot_close = df["spot_close"].astype(float)
    basis_bps = ((close / spot_close.replace(0.0, np.nan)) - 1.0) * 1e4
    df["basis_bps"] = basis_bps.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-500.0, 500.0)
    df["basis_z_72h"] = _causal_zscore(df["basis_bps"], 72)
    df["basis_delta_4h"] = (df["basis_bps"] - df["basis_bps"].shift(4)).fillna(0.0).clip(-500.0, 500.0)

    # Derivatives: OI, L/S ratio, Funding
    oi = df["oi"].astype(float).replace(0.0, np.nan)
    df["oi_delta_1h_pct"] = (oi.pct_change(1, fill_method=None) * 100.0).where(~is_gap, np.nan).fillna(0.0).clip(-50.0, 50.0)
    df["oi_delta_4h_pct"] = (oi.pct_change(4, fill_method=None) * 100.0).where(~is_gap.rolling(4, min_periods=1).max().astype(bool), np.nan).fillna(0.0).clip(-100.0, 100.0)
    df["oi_delta_24h_pct"] = (oi.pct_change(24, fill_method=None) * 100.0).where(~is_gap.rolling(24, min_periods=1).max().astype(bool), np.nan).fillna(0.0).clip(-200.0, 200.0)
    # 4-quadrant OI-Price code: +2 (P+OI+), +1 (P+OI-), -1 (P-OI-), -2 (P-OI+)
    p_up = df["ret_4h"] >= 0.0
    oi_up = df["oi_delta_4h_pct"] >= 0.0
    df["oi_price_quadrant"] = np.where(p_up & oi_up, 2.0, np.where(p_up & ~oi_up, 1.0, np.where(~p_up & ~oi_up, -1.0, -2.0)))

    buy_r = df["buy_ratio"].astype(float).clip(lower=1e-6)
    sell_r = df["sell_ratio"].astype(float).clip(lower=1e-6)
    df["ls_ratio_log"] = np.log(buy_r / sell_r).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)
    df["ls_ratio_z_72h"] = _causal_zscore(df["ls_ratio_log"], 72)
    df["ls_ratio_delta_4h"] = (df["ls_ratio_log"] - df["ls_ratio_log"].shift(4)).fillna(0.0).clip(-4.0, 4.0)

    df["funding_8h_bps"] = (df["funding_rate"].astype(float) * 1e4).fillna(0.0).clip(-200.0, 200.0)
    df["funding_z_72h"] = _causal_zscore(df["funding_8h_bps"], 72)

    # Options Implied Vol (Deribit DVOL)
    bdvol = df["btc_dvol_raw"].astype(float)
    edvol = df["eth_dvol_raw"].astype(float)
    df["btc_dvol"] = bdvol.fillna(0.0)
    df["btc_dvol_z_72h"] = _causal_zscore(bdvol, 72)
    df["btc_dvol_delta_24h"] = (bdvol - bdvol.shift(24)).fillna(0.0).clip(-100.0, 100.0)
    df["eth_btc_dvol_spread"] = (edvol - bdvol).fillna(0.0).clip(-100.0, 100.0)

    # Cyclical UTC Time
    dt_utc = pd.to_datetime(df["ts"], unit="ms", utc=True)
    hour = dt_utc.dt.hour.astype(float)
    dow = dt_utc.dt.dayofweek.astype(float)
    df["sin_hour"] = np.sin(2.0 * math.pi * hour / 24.0)
    df["cos_hour"] = np.cos(2.0 * math.pi * hour / 24.0)
    df["sin_dow"] = np.sin(2.0 * math.pi * dow / 7.0)
    df["cos_dow"] = np.cos(2.0 * math.pi * dow / 7.0)

    # Ensure strictly finite float values across all features
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)
    return df


def verify_zero_lookahead(
    aligned: pd.DataFrame,
    *,
    n_probes: int = 10,
    seed: int = 42,
) -> float:
    """Perturb all rows > t0 by +40% price / 10x OI & volume and assert zero diff at <= t0."""
    n = len(aligned)
    if n < 100:
        raise ValueError(f"Need at least 100 rows for zero-lookahead check, got {n}")
    rng = np.random.default_rng(seed)
    base_feats = build_causal_features(aligned)[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    probe_indices = rng.integers(low=max(20, n // 10), high=n - 10, size=max(1, int(n_probes)))
    max_diff = 0.0
    for t0 in probe_indices:
        pert = aligned.copy()
        mask = pert.index > int(t0)
        for col in ("open", "high", "low", "close", "btc_close", "spot_close"):
            if col in pert.columns:
                pert.loc[mask, col] = pert.loc[mask, col] * 1.40
        for col in ("volume", "oi"):
            if col in pert.columns:
                pert.loc[mask, col] = pert.loc[mask, col] * 10.0
        pert_feats = build_causal_features(pert)[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        diff = float(np.max(np.abs(pert_feats[: int(t0) + 1] - base_feats[: int(t0) + 1])))
        if diff > max_diff:
            max_diff = diff
    return max_diff


def compute_dual_triple_barrier_labels(
    df: pd.DataFrame,
    cfg: TrainerConfig,
) -> pd.DataFrame:
    """Compute dual-direction (LONG & SHORT) Triple-Barrier labels with conservative tie-breaking.

    Same-bar TP+SL touch is ALWAYS labeled loss (0).
    Returns a copy containing targets, barrier widths, hold hours, and net bps under BOTH
    ``BINGX_MAINNET`` and ``BINGX_VST`` (plus uniqueness & time-decay sample weights).
    """
    n = len(df)
    H = max(1, int(cfg.horizon_hours))
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    atr_bps = df["atr_1h_bps"].to_numpy(dtype=np.float64)
    funding_bps = df["funding_8h_bps"].to_numpy(dtype=np.float64)
    ts = df["ts"].to_numpy(dtype=np.int64)

    sigma_bps = np.maximum(atr_bps, float(cfg.sigma_floor_bps))
    sl_bps = np.clip(float(cfg.sl_atr_mult) * sigma_bps, float(cfg.sl_min_bps), float(cfg.sl_max_bps))
    tp_bps = float(cfg.rr_target) * sl_bps

    y_long = np.zeros(n, dtype=np.int64)
    y_short = np.zeros(n, dtype=np.int64)
    y_long_3c = np.ones(n, dtype=np.int64)   # 0=SL_FIRST, 1=TIMEOUT, 2=TP_FIRST
    y_short_3c = np.ones(n, dtype=np.int64)
    long_to_ret = np.zeros(n, dtype=np.float64)
    short_to_ret = np.zeros(n, dtype=np.float64)
    long_exit_ts = np.zeros(n, dtype=np.int64)
    short_exit_ts = np.zeros(n, dtype=np.int64)
    long_hold = np.zeros(n, dtype=np.int64)
    short_hold = np.zeros(n, dtype=np.int64)
    long_mainnet_bps = np.zeros(n, dtype=np.float64)
    short_mainnet_bps = np.zeros(n, dtype=np.float64)
    long_vst_bps = np.zeros(n, dtype=np.float64)
    short_vst_bps = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    long_conc = np.zeros(n, dtype=np.float64)
    short_conc = np.zeros(n, dtype=np.float64)

    for i in range(n - H):
        # Skip bars whose forward horizon crosses a multi-day gap (> 2.5h between consecutive bars)
        end_i = i + H
        if np.any(np.diff(ts[i : end_i + 1]) > 9_000_000):
            continue
        entry = close[i]
        if entry <= 0.0:
            continue
        valid[i] = True
        sl_b = sl_bps[i]
        tp_b = tp_bps[i]

        # LONG barriers
        l_tp_px = entry * (1.0 + tp_b / 1e4)
        l_sl_px = entry * (1.0 - sl_b / 1e4)
        l_hit = 0
        l_cls = 1  # TIMEOUT unless TP or SL hit
        l_exit_j = end_i
        l_gross = (close[end_i] / entry - 1.0) * 1e4
        l_exit_fee_mn = cfg.mainnet_taker_sl_bps
        for j in range(i + 1, end_i + 1):
            hit_sl = low[j] <= l_sl_px
            hit_tp = high[j] >= l_tp_px
            if hit_sl and hit_tp:
                # Conservative tie-break: SL wins
                l_hit = 0
                l_cls = 0
                l_exit_j = j
                l_gross = -sl_b
                l_exit_fee_mn = cfg.mainnet_taker_sl_bps
                break
            if hit_sl:
                l_hit = 0
                l_cls = 0
                l_exit_j = j
                l_gross = -sl_b
                l_exit_fee_mn = cfg.mainnet_taker_sl_bps
                break
            if hit_tp:
                l_hit = 1
                l_cls = 2
                l_exit_j = j
                l_gross = tp_b
                l_exit_fee_mn = cfg.mainnet_maker_bps
                break
        y_long[i] = l_hit
        y_long_3c[i] = l_cls
        if l_cls == 1:
            long_to_ret[i] = l_gross
        long_exit_ts[i] = ts[l_exit_j]
        l_bars = max(1, l_exit_j - i)
        long_hold[i] = l_bars
        long_conc[i : l_exit_j + 1] += 1.0
        # Funding paid by LONGs (approx proportional to 8h intervals inside hold)
        l_fund = float(funding_bps[i]) * (l_bars / 8.0)
        long_mainnet_bps[i] = l_gross - cfg.mainnet_maker_bps - l_exit_fee_mn - l_fund
        long_vst_bps[i] = l_gross - cfg.vst_maker_bps - cfg.vst_half_spread_bps - l_fund

        # SHORT barriers
        s_tp_px = entry * (1.0 - tp_b / 1e4)
        s_sl_px = entry * (1.0 + sl_b / 1e4)
        s_hit = 0
        s_cls = 1  # TIMEOUT unless TP or SL hit
        s_exit_j = end_i
        s_gross = (1.0 - close[end_i] / entry) * 1e4
        s_exit_fee_mn = cfg.mainnet_taker_sl_bps
        for j in range(i + 1, end_i + 1):
            hit_sl = high[j] >= s_sl_px
            hit_tp = low[j] <= s_tp_px
            if hit_sl and hit_tp:
                # Conservative tie-break: SL wins
                s_hit = 0
                s_cls = 0
                s_exit_j = j
                s_gross = -sl_b
                s_exit_fee_mn = cfg.mainnet_taker_sl_bps
                break
            if hit_sl:
                s_hit = 0
                s_cls = 0
                s_exit_j = j
                s_gross = -sl_b
                s_exit_fee_mn = cfg.mainnet_taker_sl_bps
                break
            if hit_tp:
                s_hit = 1
                s_cls = 2
                s_exit_j = j
                s_gross = tp_b
                s_exit_fee_mn = cfg.mainnet_maker_bps
                break
        y_short[i] = s_hit
        y_short_3c[i] = s_cls
        if s_cls == 1:
            short_to_ret[i] = s_gross
        short_exit_ts[i] = ts[s_exit_j]
        s_bars = max(1, s_exit_j - i)
        short_hold[i] = s_bars
        short_conc[i : s_exit_j + 1] += 1.0
        s_fund = -float(funding_bps[i]) * (s_bars / 8.0)
        short_mainnet_bps[i] = s_gross - cfg.mainnet_maker_bps - s_exit_fee_mn - s_fund
        short_vst_bps[i] = s_gross - cfg.vst_maker_bps - cfg.vst_half_spread_bps - s_fund

    # Sample uniqueness weights * soft chronological decay in [0.5, 1.0]
    time_decay = np.linspace(0.5, 1.0, n, dtype=np.float64)
    w_long = np.zeros(n, dtype=np.float64)
    w_short = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if not valid[i]:
            continue
        lc = long_conc[i : i + max(1, long_hold[i]) + 1]
        sc = short_conc[i : i + max(1, short_hold[i]) + 1]
        w_long[i] = float(np.mean(1.0 / np.maximum(lc, 1.0))) * time_decay[i]
        w_short[i] = float(np.mean(1.0 / np.maximum(sc, 1.0))) * time_decay[i]

    out = df.copy()
    out["valid_label"] = valid
    out["sl_bps"] = sl_bps
    out["tp_bps"] = tp_bps
    out["y_long_tp"] = y_long
    out["y_short_tp"] = y_short
    out["y_long_3c"] = y_long_3c
    out["y_short_3c"] = y_short_3c
    out["long_timeout_ret_bps"] = long_to_ret
    out["short_timeout_ret_bps"] = short_to_ret
    out["long_exit_ts"] = long_exit_ts
    out["short_exit_ts"] = short_exit_ts
    out["long_hold_bars"] = long_hold
    out["short_hold_bars"] = short_hold
    out["long_mainnet_bps"] = long_mainnet_bps
    out["short_mainnet_bps"] = short_mainnet_bps
    out["long_vst_bps"] = long_vst_bps
    out["short_vst_bps"] = short_vst_bps
    out["w_long"] = w_long
    out["w_short"] = w_short
    return out[out["valid_label"]].reset_index(drop=True)


def _select_orthogonal_features_dev(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    *,
    corr_thresh: float = 0.75,
    vif_thresh: float = 5.0,
) -> list[str]:
    """Dev-only zero-variance guard + Spearman |rho| < 0.75 + VIF < 5.0 feature hygiene."""
    stds = X_dev.std(ddof=0)
    cols = [c for c in X_dev.columns if float(stds.get(c, 0.0)) >= 1e-10]
    if not cols:
        return list(X_dev.columns[:1])

    # Rank by absolute Spearman IC against target strictly on DEV
    ic_scores: dict[str, float] = {}
    for c in cols:
        rho, _ = spearmanr(X_dev[c].to_numpy(dtype=np.float64), y_dev)
        ic_scores[c] = abs(float(rho)) if np.isfinite(rho) else 0.0
    ordered = sorted(cols, key=lambda c: (-ic_scores[c], c))

    # Greedy correlation pruning (|rho| < corr_thresh)
    sample_n = min(len(X_dev), 12_000)
    X_sub = X_dev[ordered].iloc[-sample_n:]
    corr_df = X_sub.corr(method="spearman").abs().fillna(0.0)
    selected: list[str] = []
    for c in ordered:
        if all(float(corr_df.loc[c, s]) < corr_thresh for s in selected):
            selected.append(c)

    # Iterative VIF pruning (VIF < vif_thresh)
    while len(selected) > 2:
        mat = X_sub[selected].to_numpy(dtype=np.float64)
        cmat = np.corrcoef(mat, rowvar=False)
        cmat = np.nan_to_num(cmat, nan=0.0)
        try:
            inv = np.linalg.pinv(cmat)
            vifs = np.diag(inv)
        except np.linalg.LinAlgError:
            break
        max_idx = int(np.argmax(vifs))
        if float(vifs[max_idx]) <= vif_thresh:
            break
        # Drop the highest-VIF column with lowest IC if tied
        selected.pop(max_idx)
    return selected


def _fit_beta_calibrator(raw_p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit Beta calibration: sigmoid(a * ln(s) - b * ln(1-s) + c) with a, b >= 0."""
    p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y, dtype=np.float64)
    l1 = np.log(p)
    l2 = -np.log(1.0 - p)

    def _nll(params: np.ndarray) -> float:
        a, b, c = params
        z = np.clip(a * l1 + b * l2 + c, -30.0, 30.0)
        prob = np.clip(expit(z), 1e-9, 1.0 - 1e-9)
        return float(-np.mean(yt * np.log(prob) + (1.0 - yt) * np.log(1.0 - prob)) + 1e-4 * (a * a + b * b))

    res = minimize(_nll, x0=np.array([1.0, 1.0, 0.0]), bounds=[(0.0, 10.0), (0.0, 10.0), (-10.0, 10.0)], method="L-BFGS-B")
    a, b, c = [float(v) for v in res.x]
    return {"method": "beta", "a": a, "b": b, "c": c}


def _fit_platt_calibrator(raw_p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit Platt scaling: sigmoid(a * logit(s) + c) with a >= 0."""
    p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y, dtype=np.float64)
    logit_p = np.log(p / (1.0 - p))

    def _nll(params: np.ndarray) -> float:
        a, c = params
        z = np.clip(a * logit_p + c, -30.0, 30.0)
        prob = np.clip(expit(z), 1e-9, 1.0 - 1e-9)
        return float(-np.mean(yt * np.log(prob) + (1.0 - yt) * np.log(1.0 - prob)) + 1e-4 * a * a)

    res = minimize(_nll, x0=np.array([1.0, 0.0]), bounds=[(0.0, 10.0), (-10.0, 10.0)], method="L-BFGS-B")
    a, c = [float(v) for v in res.x]
    return {"method": "platt", "a": a, "c": c}


def apply_calibrator(raw_p: np.ndarray | float, cal: Mapping[str, Any]) -> np.ndarray:
    """Apply saved Beta or Platt calibrator deterministically."""
    p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    method = str(cal.get("method") or "platt").lower()
    if method == "beta":
        z = float(cal["a"]) * np.log(p) - float(cal["b"]) * np.log(1.0 - p) + float(cal["c"])
    else:
        logit_p = np.log(p / (1.0 - p))
        z = float(cal["a"]) * logit_p + float(cal["c"])
    return expit(np.clip(z, -30.0, 30.0))


def compute_aece_10(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Adaptive Equal-Mass Expected Calibration Error (10 quantile bins)."""
    yt = np.asarray(y_true, dtype=np.float64)
    pp = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    order = np.argsort(pp)
    bins = np.array_split(order, min(n_bins, len(yt)))
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        ece += (len(idx) / len(yt)) * abs(float(np.mean(yt[idx])) - float(np.mean(pp[idx])))
    return float(ece)


def compute_brier_skill_score(y_true: np.ndarray, p_pred: np.ndarray, base_rate: float) -> float:
    """Murphy Brier Skill Score: 1 - BS / BS_ref."""
    yt = np.asarray(y_true, dtype=np.float64)
    pp = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ref = np.full_like(pp, np.clip(float(base_rate), 1e-6, 1.0 - 1e-6))
    bs = brier_score(yt, pp)
    bs_ref = brier_score(yt, ref)
    return float(1.0 - (bs / max(bs_ref, 1e-12)))


def _trading_metrics(
    returns_bps: np.ndarray,
    sl_bps: np.ndarray,
    ts_ms: np.ndarray,
) -> dict[str, Any]:
    r = np.asarray(returns_bps, dtype=np.float64)
    if len(r) == 0:
        return {
            "n_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy_bps": 0.0,
            "max_dd_r": 0.0,
            "lomo_pf": 0.0,
        }
    wins = float(np.sum(r[r > 0]))
    losses = float(abs(np.sum(r[r < 0])))
    pf = wins / losses if losses > 1e-12 else (99.0 if wins > 0 else 0.0)
    r_mult = r / np.maximum(np.asarray(sl_bps, dtype=np.float64), 1.0)
    eq = np.cumsum(r_mult)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd_r = float(np.max(peak - eq)) if len(eq) else 0.0

    # Leave-One-Month-Out PF
    months = pd.to_datetime(ts_ms, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    uniq_m = np.unique(months)
    if len(uniq_m) >= 2:
        lomo_pfs = []
        for m in uniq_m:
            sub = r[months != m]
            w_m = float(np.sum(sub[sub > 0]))
            l_m = float(abs(np.sum(sub[sub < 0])))
            lomo_pfs.append(w_m / l_m if l_m > 1e-12 else (99.0 if w_m > 0 else 0.0))
        lomo_pf = float(np.min(lomo_pfs))
    else:
        lomo_pf = float(pf)

    return {
        "n_trades": int(len(r)),
        "win_rate": round(float(np.mean(r > 0)), 4),
        "profit_factor": round(float(pf), 4),
        "expectancy_bps": round(float(np.mean(r)), 3),
        "max_dd_r": round(max_dd_r, 3),
        "lomo_pf": round(lomo_pf, 4),
    }


def _make_lgbm(cfg: TrainerConfig) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
        n_estimators=120,
        learning_rate=0.04,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=int(cfg.n_jobs),
        random_state=int(cfg.seed),
        verbose=-1,
    )


def _train_single_side(
    *,
    side: str,
    dev_df: pd.DataFrame,
    blind_df: pd.DataFrame,
    features: list[str],
    cfg: TrainerConfig,
) -> dict[str, Any]:
    y_col = "y_long_tp" if side == "LONG" else "y_short_tp"
    w_col = "w_long" if side == "LONG" else "w_short"
    mn_col = "long_mainnet_bps" if side == "LONG" else "short_mainnet_bps"
    vst_col = "long_vst_bps" if side == "LONG" else "short_vst_bps"

    X_dev = dev_df[features].to_numpy(dtype=np.float64)
    y_dev = dev_df[y_col].to_numpy(dtype=np.int64)
    w_dev = dev_df[w_col].to_numpy(dtype=np.float64)
    X_blind = blind_df[features].to_numpy(dtype=np.float64)
    y_blind = blind_df[y_col].to_numpy(dtype=np.int64)

    base_rate = float(np.mean(y_dev))
    wf_cv = PurgedWalkForwardCV(
        n_splits=5,
        label_horizon=int(cfg.horizon_hours) + 24,
        embargo_bars=int(cfg.embargo_hours),
    )
    folds = wf_cv.split(len(dev_df))

    oof_lgbm = np.full(len(dev_df), np.nan, dtype=np.float64)
    oof_logreg = np.full(len(dev_df), np.nan, dtype=np.float64)
    for f in folds:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_dev[f.train_idx])
        Xte_s = scaler.transform(X_dev[f.test_idx])
        lr = LogisticRegression(C=0.2, max_iter=300, random_state=cfg.seed)
        lr.fit(Xtr_s, y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        oof_logreg[f.test_idx] = lr.predict_proba(Xte_s)[:, 1]

        clf = _make_lgbm(cfg)
        clf.fit(X_dev[f.train_idx], y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        oof_lgbm[f.test_idx] = clf.predict_proba(X_dev[f.test_idx])[:, 1]

    oof_mask = np.isfinite(oof_lgbm) & np.isfinite(oof_logreg)
    oof_blend = 0.5 * oof_lgbm[oof_mask] + 0.5 * oof_logreg[oof_mask]
    y_oof = y_dev[oof_mask]
    p_oof_lgbm = oof_lgbm[oof_mask]
    p_oof_lr = oof_logreg[oof_mask]

    # Beta vs Platt calibration strictly on OOF Dev
    beta_cal = _fit_beta_calibrator(p_oof_lgbm, y_oof)
    platt_cal = _fit_platt_calibrator(p_oof_lgbm, y_oof)
    ll_beta = log_loss(y_oof, apply_calibrator(p_oof_lgbm, beta_cal))
    ll_platt = log_loss(y_oof, apply_calibrator(p_oof_lgbm, platt_cal))
    chosen_cal = beta_cal if ll_beta <= ll_platt else platt_cal
    p_oof_cal = apply_calibrator(p_oof_lgbm, chosen_cal)

    # CPCV(6, 2) PBO on DEV
    cpcv = CombinatorialPurgedKFoldCV(
        n_groups=6,
        k_test=2,
        purge_bars=int(cfg.horizon_hours) + 12,
        embargo_bars=int(cfg.embargo_hours),
    )
    cpcv_folds = cpcv.split(len(dev_df))
    perf_mat = np.zeros((len(cpcv_folds), 2), dtype=np.float64)
    for fi, f in enumerate(cpcv_folds):
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_dev[f.train_idx])
        Xte_s = scaler.transform(X_dev[f.test_idx])
        lr = LogisticRegression(C=0.2, max_iter=200, random_state=cfg.seed)
        lr.fit(Xtr_s, y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        p_lr_f = lr.predict_proba(Xte_s)[:, 1]
        clf_f = _make_lgbm(cfg)
        clf_f.fit(X_dev[f.train_idx], y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        p_lg_f = clf_f.predict_proba(X_dev[f.test_idx])[:, 1]
        perf_mat[fi, 0] = -log_loss(y_dev[f.test_idx], p_lr_f)
        perf_mat[fi, 1] = -log_loss(y_dev[f.test_idx], p_lg_f)
    pbo = float(compute_pbo(perf_mat))

    # Select EV threshold strictly on OOF Dev (maximize Sharpe-like score with min 40 trades)
    oof_tp = dev_df["tp_bps"].to_numpy(dtype=np.float64)[oof_mask]
    oof_sl = dev_df["sl_bps"].to_numpy(dtype=np.float64)[oof_mask]
    oof_cost = cfg.mainnet_maker_bps + cfg.mainnet_taker_sl_bps
    oof_ev = p_oof_cal * oof_tp - (1.0 - p_oof_cal) * oof_sl - oof_cost
    oof_ret_mn = dev_df[mn_col].to_numpy(dtype=np.float64)[oof_mask]

    best_thresh = 0.0
    best_score = -1e9
    for th in (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0):
        sel = oof_ev > th
        if int(np.sum(sel)) < 40:
            continue
        r_sel = oof_ret_mn[sel]
        score = float(np.mean(r_sel) / max(float(np.std(r_sel)), 1.0)) * math.sqrt(len(r_sel))
        if score > best_score:
            best_score = score
            best_thresh = float(th)

    # Fit final full-Dev models
    final_scaler = StandardScaler()
    X_dev_s = final_scaler.fit_transform(X_dev)
    X_blind_s = final_scaler.transform(X_blind)
    final_lr = LogisticRegression(C=0.2, max_iter=300, random_state=cfg.seed)
    final_lr.fit(X_dev_s, y_dev, sample_weight=w_dev)
    final_lgbm = _make_lgbm(cfg)
    final_lgbm.fit(X_dev, y_dev, sample_weight=w_dev)

    p_blind_raw = final_lgbm.predict_proba(X_blind)[:, 1]
    p_blind_cal = apply_calibrator(p_blind_raw, chosen_cal)
    p_blind_lr = final_lr.predict_proba(X_blind_s)[:, 1]
    p_blind_base = np.full(len(y_blind), np.clip(base_rate, 1e-6, 1.0 - 1e-6))

    blind_bss = compute_brier_skill_score(y_blind, p_blind_cal, base_rate)
    blind_ll = float(log_loss(y_blind, p_blind_cal))
    blind_base_ll = float(log_loss(y_blind, p_blind_base))
    blind_aece = compute_aece_10(y_blind, p_blind_cal, n_bins=10)

    blind_tp = blind_df["tp_bps"].to_numpy(dtype=np.float64)
    blind_sl = blind_df["sl_bps"].to_numpy(dtype=np.float64)
    blind_ts = blind_df["ts"].to_numpy(dtype=np.int64)
    blind_mn = blind_df[mn_col].to_numpy(dtype=np.float64)
    blind_vst = blind_df[vst_col].to_numpy(dtype=np.float64)
    blind_ev = p_blind_cal * blind_tp - (1.0 - p_blind_cal) * blind_sl - oof_cost
    trade_mask = blind_ev > best_thresh

    mn_metrics = _trading_metrics(blind_mn[trade_mask], blind_sl[trade_mask], blind_ts[trade_mask])
    vst_metrics = _trading_metrics(blind_vst[trade_mask], blind_sl[trade_mask], blind_ts[trade_mask])

    # Strategy vs zero/naive daily return diff for Hansen SPA test
    strat_series = np.where(trade_mask, blind_mn, 0.0)
    naive_series = np.zeros_like(strat_series)
    lr_ev = p_blind_lr * blind_tp - (1.0 - p_blind_lr) * blind_sl - oof_cost
    lr_series = np.where(lr_ev > best_thresh, blind_mn, 0.0)
    # Aggregate to daily windows for SPA stability
    days = pd.to_datetime(blind_ts, unit="ms", utc=True).strftime("%Y-%m-%d").to_numpy()
    uniq_days = np.unique(days)
    diff_vs_naive = np.array([float(np.sum(strat_series[days == d] - naive_series[days == d])) for d in uniq_days])
    diff_vs_lr = np.array([float(np.sum(strat_series[days == d] - lr_series[days == d])) for d in uniq_days])
    diff_mat = np.column_stack([diff_vs_naive, diff_vs_lr])
    spa = hansen_spa_test(diff_mat, block_len=5, n_boot=2000, alpha=0.05, seed=cfg.seed) if len(uniq_days) >= 10 else {"p_spa_consistent": 1.0, "t_spa": 0.0, "spa_rejected_h0": False}

    # Per-symbol Blind breakdown
    by_symbol: dict[str, Any] = {}
    for sym in sorted(blind_df["symbol"].unique()):
        sm = (blind_df["symbol"] == sym).to_numpy()
        tm_s = sm & trade_mask
        by_symbol[str(sym)] = {
            "bss": round(compute_brier_skill_score(y_blind[sm], p_blind_cal[sm], base_rate), 5),
            "logloss": round(float(log_loss(y_blind[sm], p_blind_cal[sm])), 5),
            "mainnet": _trading_metrics(blind_mn[tm_s], blind_sl[tm_s], blind_ts[tm_s]),
            "vst": _trading_metrics(blind_vst[tm_s], blind_sl[tm_s], blind_ts[tm_s]),
        }

    return {
        "side": side,
        "model": final_lgbm,
        "calibrator": chosen_cal,
        "base_rate_dev": round(base_rate, 5),
        "ev_threshold_bps": best_thresh,
        "oof_metrics": {
            "lgbm_logloss": round(float(log_loss(y_oof, p_oof_lgbm)), 5),
            "logreg_logloss": round(float(log_loss(y_oof, p_oof_lr)), 5),
            "blend_logloss": round(float(log_loss(y_oof, oof_blend)), 5),
            "cal_logloss": round(float(log_loss(y_oof, p_oof_cal)), 5),
            "beta_logloss": round(float(ll_beta), 5),
            "platt_logloss": round(float(ll_platt), 5),
            "chosen_calibrator": chosen_cal["method"],
            "pbo": round(pbo, 4),
        },
        "blind_metrics": {
            "bss": round(blind_bss, 5),
            "logloss": round(blind_ll, 5),
            "base_logloss": round(blind_base_ll, 5),
            "aece_10": round(blind_aece, 5),
            "hansen_spa_p": round(float(spa.get("p_spa_consistent", 1.0)), 5),
            "hansen_spa_t": round(float(spa.get("t_spa", 0.0)), 4),
            "mainnet": mn_metrics,
            "vst": vst_metrics,
            "by_symbol": by_symbol,
        },
        "blind_probs": p_blind_cal,
    }


def _epoch_breakdown(
    full_df: pd.DataFrame,
    p_long_dev_or_blind: np.ndarray | None = None,
) -> dict[str, Any]:
    dt = pd.to_datetime(full_df["ts"], unit="ms", utc=True)
    out: dict[str, Any] = {}
    for name, start_s, end_s in EPOCH_RANGES:
        m = ((dt >= pd.Timestamp(start_s, tz="UTC")) & (dt < pd.Timestamp(end_s, tz="UTC"))).to_numpy()
        out[name] = {
            "rows": int(np.sum(m)),
            "long_tp_rate": round(float(np.mean(full_df["y_long_tp"].to_numpy()[m])), 4) if np.any(m) else 0.0,
            "short_tp_rate": round(float(np.mean(full_df["y_short_tp"].to_numpy()[m])), 4) if np.any(m) else 0.0,
            "mean_sl_bps": round(float(np.mean(full_df["sl_bps"].to_numpy()[m])), 2) if np.any(m) else 0.0,
        }
    return out


def load_cycle4y_panel(cfg: TrainerConfig) -> tuple[pd.DataFrame, float]:
    """Load, align, verify zero-lookahead, featurize, and label the 4Y institutional panel."""
    core_syms, anchor_sym = _validate_symbols(cfg.core_symbols, cfg.anchor_symbol)
    base = Path(cfg.cycle_4y_dir)
    if not base.exists():
        raise FileNotFoundError(f"4Y dataset directory not found: {base}")

    btc_1h = pd.read_parquet(base / f"{anchor_sym}_ohlcv_1h.parquet")
    btc_dvol = pd.read_parquet(base / "DERIBIT_BTC_dvol_1h.parquet") if (base / "DERIBIT_BTC_dvol_1h.parquet").exists() else None
    eth_dvol = pd.read_parquet(base / "DERIBIT_ETH_dvol_1h.parquet") if (base / "DERIBIT_ETH_dvol_1h.parquet").exists() else None

    frames: list[pd.DataFrame] = []
    max_lookahead_diff = 0.0
    for sym in core_syms:
        ohlcv = pd.read_parquet(base / f"{sym}_ohlcv_1h.parquet")
        spot = pd.read_parquet(base / f"{sym}_spot_1h.parquet") if (base / f"{sym}_spot_1h.parquet").exists() else None
        oi = pd.read_parquet(base / f"{sym}_oi_1h.parquet") if (base / f"{sym}_oi_1h.parquet").exists() else None
        ls = pd.read_parquet(base / f"{sym}_ls_ratio_1h.parquet") if (base / f"{sym}_ls_ratio_1h.parquet").exists() else None
        fd = pd.read_parquet(base / f"{sym}_funding.parquet") if (base / f"{sym}_funding.parquet").exists() else None
        aligned = _align_symbol_frame(
            symbol=sym,
            ohlcv_1h=ohlcv,
            btc_1h=btc_1h,
            spot_1h=spot,
            oi_1h=oi,
            ls_1h=ls,
            funding=fd,
            btc_dvol=btc_dvol,
            eth_dvol=eth_dvol,
        )
        diff = verify_zero_lookahead(aligned, n_probes=10, seed=cfg.seed)
        max_lookahead_diff = max(max_lookahead_diff, diff)
        feat_df = build_causal_features(aligned)
        labeled = compute_dual_triple_barrier_labels(feat_df, cfg)
        frames.append(labeled)

    panel = pd.concat(frames, ignore_index=True).sort_values(["ts", "symbol"]).reset_index(drop=True)
    return panel, max_lookahead_diff


def split_dev_purge_blind(panel: pd.DataFrame, *, dev_fraction: float = 0.75, purge_hours: int = 72) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Strict chronological DEV / PURGE / BLIND split by UTC timestamp."""
    uniq_ts = np.sort(panel["ts"].unique())
    if len(uniq_ts) < 200:
        raise ValueError(f"Insufficient timestamps ({len(uniq_ts)}) for chronological split")
    cut_idx = int(len(uniq_ts) * float(dev_fraction))
    dev_end_ts = int(uniq_ts[cut_idx - 1])
    purge_ms = int(purge_hours) * 3_600_000
    blind_start_ts = dev_end_ts + purge_ms
    dev_df = panel[panel["ts"] <= dev_end_ts].reset_index(drop=True)
    blind_df = panel[panel["ts"] > blind_start_ts].reset_index(drop=True)
    assert dev_df["ts"].max() < blind_df["ts"].min() - (purge_ms - 1), "DEV/BLIND purge seam violated"
    meta = {
        "dev_rows": int(len(dev_df)),
        "blind_rows": int(len(blind_df)),
        "purged_rows": int(len(panel) - len(dev_df) - len(blind_df)),
        "dev_start_utc": datetime.fromtimestamp(int(dev_df["ts"].min()) / 1000.0, tz=timezone.utc).isoformat(),
        "dev_end_utc": datetime.fromtimestamp(int(dev_df["ts"].max()) / 1000.0, tz=timezone.utc).isoformat(),
        "blind_start_utc": datetime.fromtimestamp(int(blind_df["ts"].min()) / 1000.0, tz=timezone.utc).isoformat(),
        "blind_end_utc": datetime.fromtimestamp(int(blind_df["ts"].max()) / 1000.0, tz=timezone.utc).isoformat(),
    }
    return dev_df, blind_df, meta


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cycle4y_training(
    cfg: TrainerConfig,
    *,
    out_model_dir: Path = Path("models/lgbm_4y_v1"),
    out_report_dir: Path = Path("reports/ml"),
) -> dict[str, Any]:
    """Run full 4Y offline training, statistical audit, promotion gate, and artifact export."""
    os.environ["REAL_TRADING"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(int(cfg.n_jobs))
    os.environ["OPENBLAS_NUM_THREADS"] = str(int(cfg.n_jobs))

    panel, zero_lookahead_diff = load_cycle4y_panel(cfg)
    dev_df, blind_df, split_meta = split_dev_purge_blind(
        panel, dev_fraction=cfg.dev_fraction, purge_hours=cfg.purge_hours
    )

    # Dev-only orthogonal feature selection (shared across heads for consistency)
    y_combined = ((dev_df["y_long_tp"] == 1) | (dev_df["y_short_tp"] == 1)).astype(np.int64).to_numpy()
    selected_features = _select_orthogonal_features_dev(dev_df[list(FEATURE_COLUMNS)], y_combined)

    long_res = _train_single_side(side="LONG", dev_df=dev_df, blind_df=blind_df, features=selected_features, cfg=cfg)
    short_res = _train_single_side(side="SHORT", dev_df=dev_df, blind_df=blind_df, features=selected_features, cfg=cfg)

    # Evaluate honest promotion gates across BOTH heads (strictly all must pass)
    gates: dict[str, bool] = {
        "zero_lookahead": bool(zero_lookahead_diff == 0.0),
        "long_bss_gt_002": bool(long_res["blind_metrics"]["bss"] > 0.02),
        "long_logloss_beats_base": bool(long_res["blind_metrics"]["logloss"] < long_res["blind_metrics"]["base_logloss"]),
        "long_aece_le_006": bool(long_res["blind_metrics"]["aece_10"] <= 0.06),
        "long_pbo_lt_025": bool(long_res["oof_metrics"]["pbo"] < 0.25),
        "long_spa_p_lt_005": bool(long_res["blind_metrics"]["hansen_spa_p"] < 0.05),
        "long_mainnet_pf_ge_115": bool(long_res["blind_metrics"]["mainnet"]["profit_factor"] >= 1.15),
        "long_mainnet_trades_ge_40": bool(long_res["blind_metrics"]["mainnet"]["n_trades"] >= 40),
        "short_bss_gt_002": bool(short_res["blind_metrics"]["bss"] > 0.02),
        "short_logloss_beats_base": bool(short_res["blind_metrics"]["logloss"] < short_res["blind_metrics"]["base_logloss"]),
        "short_aece_le_006": bool(short_res["blind_metrics"]["aece_10"] <= 0.06),
        "short_pbo_lt_025": bool(short_res["oof_metrics"]["pbo"] < 0.25),
        "short_spa_p_lt_005": bool(short_res["blind_metrics"]["hansen_spa_p"] < 0.05),
        "short_mainnet_pf_ge_115": bool(short_res["blind_metrics"]["mainnet"]["profit_factor"] >= 1.15),
        "short_mainnet_trades_ge_40": bool(short_res["blind_metrics"]["mainnet"]["n_trades"] >= 40),
    }
    promoted = all(gates.values())

    # Save versioned artifacts
    out_model_dir.mkdir(parents=True, exist_ok=True)
    long_path = out_model_dir / "lgbm_long.txt"
    short_path = out_model_dir / "lgbm_short.txt"
    long_res["model"].booster_.save_model(str(long_path))
    short_res["model"].booster_.save_model(str(short_path))

    cal_payload = {
        "long": long_res["calibrator"],
        "short": short_res["calibrator"],
        "long_ev_threshold_bps": long_res["ev_threshold_bps"],
        "short_ev_threshold_bps": short_res["ev_threshold_bps"],
    }
    (out_model_dir / "calibrator.json").write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
    (out_model_dir / "selected_features.json").write_text(
        json.dumps({"selected_features": selected_features, "all_features": list(FEATURE_COLUMNS)}, indent=2) + "\n",
        encoding="utf-8",
    )

    long_sha = _sha256_file(long_path)
    short_sha = _sha256_file(short_path)
    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "core_symbols": list(cfg.core_symbols),
        "anchor_symbol": cfg.anchor_symbol,
        "xrp_isolated": True,
        "horizon_hours": int(cfg.horizon_hours),
        "zero_lookahead_max_diff": float(zero_lookahead_diff),
        "promoted": bool(promoted),
        "verdict": "PROMOTED" if promoted else "REJECTED_NO_EDGE",
        "gates": gates,
        "selected_features_count": len(selected_features),
        "selected_features": selected_features,
        "artifacts": {
            "lgbm_long": {"file": "lgbm_long.txt", "sha256": long_sha},
            "lgbm_short": {"file": "lgbm_short.txt", "sha256": short_sha},
            "calibrator": {"file": "calibrator.json"},
            "selected_features": {"file": "selected_features.json"},
        },
        "model_sha256": hashlib.sha256(f"{long_sha}:{short_sha}".encode("ascii")).hexdigest(),
        "split": split_meta,
        "epochs": _epoch_breakdown(panel),
        "long_head": {k: v for k, v in long_res.items() if k not in ("model", "blind_probs")},
        "short_head": {k: v for k, v in short_res.items() if k not in ("model", "blind_probs")},
    }
    (out_model_dir / "manifest_4y_lgbm.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Write Markdown & JSON audit report
    out_report_dir.mkdir(parents=True, exist_ok=True)
    report_json = out_report_dir / "QE_TRACK2_LGBM_4Y_AUDIT_V1.json"
    report_md = out_report_dir / "QE_TRACK2_LGBM_4Y_AUDIT_V1.md"
    report_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(_render_audit_markdown(manifest), encoding="utf-8")
    return manifest


def _render_audit_markdown(m: Mapping[str, Any]) -> str:
    lh = m["long_head"]
    sh = m["short_head"]
    lines = [
        "# QuantumEdge Track 2 — 4-Year Institutional 1h Triple-Barrier LightGBM Audit",
        "",
        f"- **Verdict:** `{m['verdict']}` (`promoted={m['promoted']}`)",
        f"- **Core symbols:** `{','.join(m['core_symbols'])}` (Anchor: `{m['anchor_symbol']}`, `XRPUSDT` strictly isolated)",
        f"- **Horizon:** `{m['horizon_hours']}h` | **Zero-Lookahead max diff:** `{m['zero_lookahead_max_diff']:.2e}`",
        f"- **Split:** DEV `{m['split']['dev_rows']}` rows ({m['split']['dev_start_utc'][:10]} → {m['split']['dev_end_utc'][:10]}) | PURGE `{m['split']['purged_rows']}` | BLIND `{m['split']['blind_rows']}` rows ({m['split']['blind_start_utc'][:10]} → {m['split']['blind_end_utc'][:10]})",
        f"- **Selected Orthogonal Features ({m['selected_features_count']}):** `{', '.join(m['selected_features'])}`",
        "",
        "## Blind Evaluation Summary",
        "| Head | Calibrator | BSS | LogLoss (Base) | AECE_10 | PBO | SPA p | Mainnet n | Mainnet PF | Mainnet Exp (bps) | VST n | VST PF | VST Exp (bps) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| LONG | {lh['oof_metrics']['chosen_calibrator']} | {lh['blind_metrics']['bss']} | {lh['blind_metrics']['logloss']} ({lh['blind_metrics']['base_logloss']}) | {lh['blind_metrics']['aece_10']} | {lh['oof_metrics']['pbo']} | {lh['blind_metrics']['hansen_spa_p']} | {lh['blind_metrics']['mainnet']['n_trades']} | {lh['blind_metrics']['mainnet']['profit_factor']} | {lh['blind_metrics']['mainnet']['expectancy_bps']} | {lh['blind_metrics']['vst']['n_trades']} | {lh['blind_metrics']['vst']['profit_factor']} | {lh['blind_metrics']['vst']['expectancy_bps']} |",
        f"| SHORT | {sh['oof_metrics']['chosen_calibrator']} | {sh['blind_metrics']['bss']} | {sh['blind_metrics']['logloss']} ({sh['blind_metrics']['base_logloss']}) | {sh['blind_metrics']['aece_10']} | {sh['oof_metrics']['pbo']} | {sh['blind_metrics']['hansen_spa_p']} | {sh['blind_metrics']['mainnet']['n_trades']} | {sh['blind_metrics']['mainnet']['profit_factor']} | {sh['blind_metrics']['mainnet']['expectancy_bps']} | {sh['blind_metrics']['vst']['n_trades']} | {sh['blind_metrics']['vst']['profit_factor']} | {sh['blind_metrics']['vst']['expectancy_bps']} |",
        "",
        "## Promotion Gates",
        "| Gate | Passed |",
        "|---|---|",
    ]
    for g, ok in m["gates"].items():
        lines.append(f"| `{g}` | `{'PASS' if ok else 'FAIL'}` |")
    lines.append("")
    lines.append("## Per-Epoch Dataset Breakdown")
    lines.append("| Epoch | Rows | LONG TP Rate | SHORT TP Rate | Mean SL (bps) |")
    lines.append("|---|---:|---:|---:|---:|")
    for ep, d in m["epochs"].items():
        lines.append(f"| `{ep}` | {d['rows']} | {d['long_tp_rate']} | {d['short_tp_rate']} | {d['mean_sl_bps']} |")
    lines.append("")
    return "\n".join(lines)


def apply_causal_event_filter(df: pd.DataFrame, mode: str = "none") -> pd.DataFrame:
    """Strictly causal structural event filter (uses only <= t0 features)."""
    m = str(mode or "none").strip().lower()
    if m in ("none", "all_bars", "all"):
        return df.reset_index(drop=True)
    if m != "causal_events":
        raise ValueError(f"Unsupported event_filter mode: {mode!r}")
    cond = (
        (df["vwap_z_24h"].abs() >= 1.25)
        | (df["oi_delta_4h_pct"].abs() >= 1.5)
        | (df["basis_z_72h"].abs() >= 1.5)
        | (df["ret_4h"].abs() >= 1.2 * df["atr_1h_bps"].clip(lower=1.0))
    )
    return df[cond].reset_index(drop=True)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    ez = np.exp(np.clip(z, -40.0, 40.0))
    return ez / np.maximum(np.sum(ez, axis=1, keepdims=True), 1e-12)


def compute_multiclass_logloss(y_3c: np.ndarray, probs: np.ndarray) -> float:
    yt = np.asarray(y_3c, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    return float(-np.mean(np.log(p[np.arange(len(yt)), yt])))


def compute_multiclass_bss(y_3c: np.ndarray, probs: np.ndarray, base_probs: np.ndarray) -> float:
    yt = np.asarray(y_3c, dtype=np.int64)
    oh = np.eye(3, dtype=np.float64)[yt]
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    bp = np.broadcast_to(np.asarray(base_probs, dtype=np.float64), p.shape)
    bs = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    bs_ref = float(np.mean(np.sum((bp - oh) ** 2, axis=1)))
    return float(1.0 - bs / max(bs_ref, 1e-12))


def _fit_temperature_calibrator(raw_probs: np.ndarray, y_3c: np.ndarray) -> dict[str, Any]:
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    log_p = np.log(p)
    yt = np.asarray(y_3c, dtype=np.int64)

    def _nll(params: np.ndarray) -> float:
        temp = float(params[0])
        q = _softmax_rows(log_p / max(temp, 0.05))
        return float(-np.mean(np.log(np.clip(q[np.arange(len(yt)), yt], 1e-9, 1.0))))

    res = minimize(_nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return {"method": "temperature", "T": float(res.x[0])}


def _fit_ovr_calibrator(raw_probs: np.ndarray, y_3c: np.ndarray) -> dict[str, Any]:
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_3c, dtype=np.int64)
    cals: list[dict[str, Any]] = []
    for c in range(3):
        yc = (yt == c).astype(np.int64)
        bc = _fit_beta_calibrator(p[:, c], yc)
        pc = _fit_platt_calibrator(p[:, c], yc)
        cals.append(bc if log_loss(yc, apply_calibrator(p[:, c], bc)) <= log_loss(yc, apply_calibrator(p[:, c], pc)) else pc)
    return {"method": "ovr_simplex", "per_class": cals}


def apply_multiclass_calibrator(raw_probs: np.ndarray, cal: Mapping[str, Any]) -> np.ndarray:
    p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    method = str(cal.get("method") or "temperature").lower()
    if method == "temperature":
        return _softmax_rows(np.log(p) / max(float(cal.get("T") or 1.0), 0.05))
    per_c = cal.get("per_class") or []
    out = np.zeros_like(p, dtype=np.float64)
    for c in range(3):
        out[:, c] = apply_calibrator(p[:, c], per_c[c]) if c < len(per_c) else p[:, c]
    return out / np.maximum(np.sum(out, axis=1, keepdims=True), 1e-12)


def compute_3class_ev_net_bps(
    probs_3c: np.ndarray,
    tp_bps: np.ndarray | float,
    sl_bps: np.ndarray | float,
    mu_timeout_bps: float,
    *,
    cost_win_bps: float,
    cost_lose_bps: float,
    cost_to_bps: float,
) -> np.ndarray:
    """True 3-outcome EV_net = P(TP)*(TP-c_win) - P(SL)*(SL+c_lose) + P(TO)*(mu_TO-c_to)."""
    p = np.asarray(probs_3c, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    p_sl, p_to, p_tp = p[:, 0], p[:, 1], p[:, 2]
    return (
        p_tp * (np.asarray(tp_bps, dtype=np.float64) - float(cost_win_bps))
        - p_sl * (np.asarray(sl_bps, dtype=np.float64) + float(cost_lose_bps))
        + p_to * (float(mu_timeout_bps) - float(cost_to_bps))
    )


def simulate_non_overlapping_trades(
    df: pd.DataFrame,
    trade_mask: np.ndarray,
    *,
    ret_col: str,
    exit_ts_col: str,
) -> np.ndarray:
    """Enforce realistic 1-position-per-symbol non-overlapping execution; returns boolean mask of taken trades."""
    taken = np.zeros(len(df), dtype=bool)
    busy_until: dict[str, int] = {}
    syms = df["symbol"].to_numpy()
    ts = df["ts"].to_numpy(dtype=np.int64)
    ex_ts = df[exit_ts_col].to_numpy(dtype=np.int64)
    mask = np.asarray(trade_mask, dtype=bool)
    for i in range(len(df)):
        if not mask[i]:
            continue
        sym = str(syms[i])
        if ts[i] < busy_until.get(sym, -1):
            continue
        taken[i] = True
        busy_until[sym] = int(ex_ts[i])
    return taken


def _make_lgbm_3class(cfg: TrainerConfig) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
        n_estimators=140,
        learning_rate=0.04,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=int(cfg.n_jobs),
        random_state=int(cfg.seed),
        verbose=-1,
    )


def _train_single_side_3class(
    *,
    side: str,
    dev_df: pd.DataFrame,
    blind_df: pd.DataFrame,
    features: list[str],
    cfg: TrainerConfig,
) -> dict[str, Any]:
    y_col = "y_long_3c" if side == "LONG" else "y_short_3c"
    w_col = "w_long" if side == "LONG" else "w_short"
    to_col = "long_timeout_ret_bps" if side == "LONG" else "short_timeout_ret_bps"
    mn_col = "long_mainnet_bps" if side == "LONG" else "short_mainnet_bps"
    vst_col = "long_vst_bps" if side == "LONG" else "short_vst_bps"
    ex_col = "long_exit_ts" if side == "LONG" else "short_exit_ts"

    X_dev = dev_df[features].to_numpy(dtype=np.float64)
    y_dev = dev_df[y_col].to_numpy(dtype=np.int64)
    w_dev = dev_df[w_col].to_numpy(dtype=np.float64)
    X_blind = blind_df[features].to_numpy(dtype=np.float64)
    y_blind = blind_df[y_col].to_numpy(dtype=np.int64)

    base_probs = np.array([float(np.mean(y_dev == c)) for c in range(3)], dtype=np.float64)
    base_probs = np.clip(base_probs, 1e-6, 1.0)
    base_probs /= np.sum(base_probs)

    wf_cv = PurgedWalkForwardCV(
        n_splits=5,
        label_horizon=int(cfg.horizon_hours) + 24,
        embargo_bars=int(cfg.embargo_hours),
    )
    folds = wf_cv.split(len(dev_df))

    oof_lgbm = np.full((len(dev_df), 3), np.nan, dtype=np.float64)
    oof_lr = np.full((len(dev_df), 3), np.nan, dtype=np.float64)
    for f in folds:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_dev[f.train_idx])
        Xte_s = scaler.transform(X_dev[f.test_idx])
        lr = LogisticRegression(C=0.2, max_iter=300, random_state=cfg.seed)
        lr.fit(Xtr_s, y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        oof_lr[f.test_idx] = lr.predict_proba(Xte_s)

        clf = _make_lgbm_3class(cfg)
        clf.fit(X_dev[f.train_idx], y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        oof_lgbm[f.test_idx] = clf.predict_proba(X_dev[f.test_idx])

    oof_mask = np.all(np.isfinite(oof_lgbm), axis=1) & np.all(np.isfinite(oof_lr), axis=1)
    y_oof = y_dev[oof_mask]
    p_oof_lgbm = oof_lgbm[oof_mask]
    p_oof_lr = oof_lr[oof_mask]

    # Temperature vs OvR calibration strictly on OOF Dev
    temp_cal = _fit_temperature_calibrator(p_oof_lgbm, y_oof)
    ovr_cal = _fit_ovr_calibrator(p_oof_lgbm, y_oof)
    ll_temp = compute_multiclass_logloss(y_oof, apply_multiclass_calibrator(p_oof_lgbm, temp_cal))
    ll_ovr = compute_multiclass_logloss(y_oof, apply_multiclass_calibrator(p_oof_lgbm, ovr_cal))
    chosen_cal = temp_cal if ll_temp <= ll_ovr else ovr_cal
    p_oof_cal = apply_multiclass_calibrator(p_oof_lgbm, chosen_cal)
    oof_base_ll = compute_multiclass_logloss(y_oof, np.broadcast_to(base_probs, p_oof_cal.shape))
    oof_cal_ll = compute_multiclass_logloss(y_oof, p_oof_cal)

    # Winsorized conditional timeout mean strictly on DEV OOF
    to_vals = dev_df[to_col].to_numpy(dtype=np.float64)[oof_mask][y_oof == 1]
    if len(to_vals) >= 10:
        lo_w, hi_w = np.percentile(to_vals, [1.0, 99.0])
        mu_timeout_bps = float(np.mean(np.clip(to_vals, lo_w, hi_w)))
    else:
        mu_timeout_bps = float(np.mean(to_vals)) if len(to_vals) else 0.0

    # CPCV(6, 2) PBO on DEV
    cpcv = CombinatorialPurgedKFoldCV(
        n_groups=6,
        k_test=2,
        purge_bars=int(cfg.horizon_hours) + 12,
        embargo_bars=int(cfg.embargo_hours),
    )
    cpcv_folds = cpcv.split(len(dev_df))
    perf_mat = np.zeros((len(cpcv_folds), 2), dtype=np.float64)
    for fi, f in enumerate(cpcv_folds):
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_dev[f.train_idx])
        Xte_s = scaler.transform(X_dev[f.test_idx])
        lr_f = LogisticRegression(C=0.2, max_iter=200, random_state=cfg.seed)
        lr_f.fit(Xtr_s, y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        clf_f = _make_lgbm_3class(cfg)
        clf_f.fit(X_dev[f.train_idx], y_dev[f.train_idx], sample_weight=w_dev[f.train_idx])
        perf_mat[fi, 0] = -compute_multiclass_logloss(y_dev[f.test_idx], lr_f.predict_proba(Xte_s))
        perf_mat[fi, 1] = -compute_multiclass_logloss(y_dev[f.test_idx], clf_f.predict_proba(X_dev[f.test_idx]))
    pbo = float(compute_pbo(perf_mat))

    # Select EV threshold strictly on OOF Dev
    c_win_mn = 2.0 * cfg.mainnet_maker_bps
    c_lose_mn = cfg.mainnet_maker_bps + cfg.mainnet_taker_sl_bps
    c_to_mn = c_lose_mn
    oof_ev = compute_3class_ev_net_bps(
        p_oof_cal,
        dev_df["tp_bps"].to_numpy(dtype=np.float64)[oof_mask],
        dev_df["sl_bps"].to_numpy(dtype=np.float64)[oof_mask],
        mu_timeout_bps,
        cost_win_bps=c_win_mn,
        cost_lose_bps=c_lose_mn,
        cost_to_bps=c_to_mn,
    )
    oof_ret_mn = dev_df[mn_col].to_numpy(dtype=np.float64)[oof_mask]
    best_thresh = 0.0
    best_score = -1e9
    for th in (0.0, 4.0, 8.0, 12.0, 18.0):
        sel = oof_ev > th
        if int(np.sum(sel)) < 80:
            continue
        r_sel = oof_ret_mn[sel]
        score = float(np.mean(r_sel) / max(float(np.std(r_sel)), 1.0)) * math.sqrt(len(r_sel))
        if score > best_score:
            best_score = score
            best_thresh = float(th)

    # Fit final full-Dev models
    final_scaler = StandardScaler()
    X_dev_s = final_scaler.fit_transform(X_dev)
    X_blind_s = final_scaler.transform(X_blind)
    final_lr = LogisticRegression(C=0.2, max_iter=300, random_state=cfg.seed)
    final_lr.fit(X_dev_s, y_dev, sample_weight=w_dev)
    final_lgbm = _make_lgbm_3class(cfg)
    final_lgbm.fit(X_dev, y_dev, sample_weight=w_dev)

    p_blind_cal = apply_multiclass_calibrator(final_lgbm.predict_proba(X_blind), chosen_cal)
    p_blind_lr = final_lr.predict_proba(X_blind_s)
    p_blind_base = np.broadcast_to(base_probs, p_blind_cal.shape)

    blind_mc_bss = compute_multiclass_bss(y_blind, p_blind_cal, base_probs)
    blind_ll = compute_multiclass_logloss(y_blind, p_blind_cal)
    blind_base_ll = compute_multiclass_logloss(y_blind, p_blind_base)
    blind_aece_tp = compute_aece_10((y_blind == 2).astype(np.int64), p_blind_cal[:, 2], n_bins=10)

    blind_tp = blind_df["tp_bps"].to_numpy(dtype=np.float64)
    blind_sl = blind_df["sl_bps"].to_numpy(dtype=np.float64)
    blind_ts = blind_df["ts"].to_numpy(dtype=np.int64)
    blind_mn = blind_df[mn_col].to_numpy(dtype=np.float64)
    blind_vst = blind_df[vst_col].to_numpy(dtype=np.float64)

    blind_ev_mn = compute_3class_ev_net_bps(
        p_blind_cal, blind_tp, blind_sl, mu_timeout_bps,
        cost_win_bps=c_win_mn, cost_lose_bps=c_lose_mn, cost_to_bps=c_to_mn,
    )
    raw_mask = blind_ev_mn > best_thresh
    taken_mask = simulate_non_overlapping_trades(blind_df, raw_mask, ret_col=mn_col, exit_ts_col=ex_col)

    mn_metrics = _trading_metrics(blind_mn[taken_mask], blind_sl[taken_mask], blind_ts[taken_mask])
    vst_metrics = _trading_metrics(blind_vst[taken_mask], blind_sl[taken_mask], blind_ts[taken_mask])

    # Daily Hansen SPA test on non-overlapping Blind returns vs Naive(0) & Logistic
    lr_ev = compute_3class_ev_net_bps(
        p_blind_lr, blind_tp, blind_sl, mu_timeout_bps,
        cost_win_bps=c_win_mn, cost_lose_bps=c_lose_mn, cost_to_bps=c_to_mn,
    )
    lr_taken = simulate_non_overlapping_trades(blind_df, lr_ev > best_thresh, ret_col=mn_col, exit_ts_col=ex_col)
    strat_s = np.where(taken_mask, blind_mn, 0.0)
    lr_s = np.where(lr_taken, blind_mn, 0.0)
    days = pd.to_datetime(blind_ts, unit="ms", utc=True).strftime("%Y-%m-%d").to_numpy()
    uniq_days = np.unique(days)
    if len(uniq_days) >= 10:
        d_naive = np.array([float(np.sum(strat_s[days == d])) for d in uniq_days])
        d_lr = np.array([float(np.sum(strat_s[days == d] - lr_s[days == d])) for d in uniq_days])
        spa = hansen_spa_test(np.column_stack([d_naive, d_lr]), block_len=5, n_boot=2000, alpha=0.05, seed=cfg.seed)
    else:
        spa = {"p_spa_consistent": 1.0, "t_spa": 0.0, "spa_rejected_h0": False}

    # Feature importances (gain)
    imp_vals = final_lgbm.booster_.feature_importance(importance_type="gain")
    top_feats = [
        {"feature": f, "gain": round(float(g), 2)}
        for f, g in sorted(zip(features, imp_vals), key=lambda x: -float(x[1]))[:10]
    ]

    by_symbol: dict[str, Any] = {}
    for sym in sorted(blind_df["symbol"].unique()):
        sm = (blind_df["symbol"] == sym).to_numpy()
        tm_s = sm & taken_mask
        by_symbol[str(sym)] = {
            "mc_bss": round(compute_multiclass_bss(y_blind[sm], p_blind_cal[sm], base_probs), 5),
            "logloss": round(compute_multiclass_logloss(y_blind[sm], p_blind_cal[sm]), 5),
            "mainnet": _trading_metrics(blind_mn[tm_s], blind_sl[tm_s], blind_ts[tm_s]),
            "vst": _trading_metrics(blind_vst[tm_s], blind_sl[tm_s], blind_ts[tm_s]),
        }

    return {
        "side": side,
        "model": final_lgbm,
        "calibrator": chosen_cal,
        "mu_timeout_bps": round(mu_timeout_bps, 3),
        "ev_threshold_bps": best_thresh,
        "class_dist_blind": {
            "sl_pct": round(100.0 * float(np.mean(y_blind == 0)), 2),
            "to_pct": round(100.0 * float(np.mean(y_blind == 1)), 2),
            "tp_pct": round(100.0 * float(np.mean(y_blind == 2)), 2),
        },
        "oof_metrics": {
            "base_logloss": round(oof_base_ll, 5),
            "cal_logloss": round(oof_cal_ll, 5),
            "ll_improvement": round(oof_base_ll - oof_cal_ll, 5),
            "temp_logloss": round(ll_temp, 5),
            "ovr_logloss": round(ll_ovr, 5),
            "chosen_calibrator": chosen_cal["method"],
            "pbo": round(pbo, 4),
        },
        "blind_metrics": {
            "mc_bss": round(blind_mc_bss, 5),
            "logloss": round(blind_ll, 5),
            "base_logloss": round(blind_base_ll, 5),
            "aece_tp_10": round(blind_aece_tp, 5),
            "hansen_spa_p": round(float(spa.get("p_spa_consistent", 1.0)), 5),
            "hansen_spa_t": round(float(spa.get("t_spa", 0.0)), 4),
            "mainnet": mn_metrics,
            "vst": vst_metrics,
            "by_symbol": by_symbol,
        },
        "top_features": top_feats,
    }


def _evaluate_3class_gates(zero_lookahead_diff: float, long_res: Mapping[str, Any], short_res: Mapping[str, Any]) -> dict[str, bool]:
    lb, lo = long_res["blind_metrics"], long_res["oof_metrics"]
    sb, so = short_res["blind_metrics"], short_res["oof_metrics"]
    return {
        "zero_lookahead": bool(zero_lookahead_diff == 0.0),
        "long_mc_bss_gt_0015": bool(lb["mc_bss"] > 0.015),
        "long_logloss_beats_base": bool(lb["logloss"] < lb["base_logloss"]),
        "long_aece_tp_le_006": bool(lb["aece_tp_10"] <= 0.06),
        "long_pbo_lt_025": bool(lo["pbo"] < 0.25),
        "long_spa_p_lt_005": bool(lb["hansen_spa_p"] < 0.05),
        "long_mainnet_pf_ge_115": bool(lb["mainnet"]["profit_factor"] >= 1.15),
        "long_mainnet_trades_ge_40": bool(lb["mainnet"]["n_trades"] >= 40),
        "short_mc_bss_gt_0015": bool(sb["mc_bss"] > 0.015),
        "short_logloss_beats_base": bool(sb["logloss"] < sb["base_logloss"]),
        "short_aece_tp_le_006": bool(sb["aece_tp_10"] <= 0.06),
        "short_pbo_lt_025": bool(so["pbo"] < 0.25),
        "short_spa_p_lt_005": bool(sb["hansen_spa_p"] < 0.05),
        "short_mainnet_pf_ge_115": bool(sb["mainnet"]["profit_factor"] >= 1.15),
        "short_mainnet_trades_ge_40": bool(sb["mainnet"]["n_trades"] >= 40),
    }


def run_cycle4y_3class_matrix(
    base_cfg: TrainerConfig,
    *,
    out_model_dir: Path = Path("models/lgbm_4y_v1"),
    out_report_dir: Path = Path("reports/ml"),
) -> dict[str, Any]:
    """Run 4-config 3-class matrix (12h/24h x all_bars/causal_events), pick winner strictly by DEV OOF."""
    os.environ["REAL_TRADING"] = "false"
    os.environ["OMP_NUM_THREADS"] = str(int(base_cfg.n_jobs))
    os.environ["OPENBLAS_NUM_THREADS"] = str(int(base_cfg.n_jobs))

    matrix_specs = (
        ("12h_all_bars", 12, "none"),
        ("12h_causal_events", 12, "causal_events"),
        ("24h_all_bars", 24, "none"),
        ("24h_causal_events", 24, "causal_events"),
    )
    panel_cache: dict[int, tuple[pd.DataFrame, float]] = {}
    results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_oof_gain = -1e9

    for name, horizon_h, ev_filter in matrix_specs:
        cfg_i = TrainerConfig(**{**asdict(base_cfg), "horizon_hours": horizon_h})
        if horizon_h not in panel_cache:
            panel_cache[horizon_h] = load_cycle4y_panel(cfg_i)
        panel_raw, z_diff = panel_cache[horizon_h]
        panel = apply_causal_event_filter(panel_raw, ev_filter)
        dev_df, blind_df, split_meta = split_dev_purge_blind(panel, dev_fraction=cfg_i.dev_fraction, purge_hours=cfg_i.purge_hours)
        y_any_tp = ((dev_df["y_long_3c"] == 2) | (dev_df["y_short_3c"] == 2)).astype(np.int64).to_numpy()
        selected_features = _select_orthogonal_features_dev(dev_df[list(FEATURE_COLUMNS)], y_any_tp)

        long_res = _train_single_side_3class(side="LONG", dev_df=dev_df, blind_df=blind_df, features=selected_features, cfg=cfg_i)
        short_res = _train_single_side_3class(side="SHORT", dev_df=dev_df, blind_df=blind_df, features=selected_features, cfg=cfg_i)
        gates = _evaluate_3class_gates(z_diff, long_res, short_res)
        oof_gain = 0.5 * (long_res["oof_metrics"]["ll_improvement"] + short_res["oof_metrics"]["ll_improvement"])
        results[name] = {
            "name": name,
            "horizon_hours": horizon_h,
            "event_filter": ev_filter,
            "zero_lookahead_max_diff": float(z_diff),
            "split": split_meta,
            "selected_features": selected_features,
            "oof_avg_ll_improvement": round(oof_gain, 5),
            "promoted": all(gates.values()),
            "gates": gates,
            "long_res": long_res,
            "short_res": short_res,
        }
        if oof_gain > best_oof_gain:
            best_oof_gain = oof_gain
            best_name = name

    win = results[best_name]
    out_model_dir.mkdir(parents=True, exist_ok=True)
    long_path = out_model_dir / "lgbm_long.txt"
    short_path = out_model_dir / "lgbm_short.txt"
    win["long_res"]["model"].booster_.save_model(str(long_path))
    win["short_res"]["model"].booster_.save_model(str(short_path))

    cal_payload = {
        "schema_version": "lgbm_4y_3class_v2",
        "long": win["long_res"]["calibrator"],
        "short": win["short_res"]["calibrator"],
        "long_mu_timeout_bps": win["long_res"]["mu_timeout_bps"],
        "short_mu_timeout_bps": win["short_res"]["mu_timeout_bps"],
        "long_ev_threshold_bps": win["long_res"]["ev_threshold_bps"],
        "short_ev_threshold_bps": win["short_res"]["ev_threshold_bps"],
    }
    (out_model_dir / "calibrator.json").write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
    (out_model_dir / "selected_features.json").write_text(
        json.dumps({"selected_features": win["selected_features"], "all_features": list(FEATURE_COLUMNS)}, indent=2) + "\n",
        encoding="utf-8",
    )
    long_sha = _sha256_file(long_path)
    short_sha = _sha256_file(short_path)

    def _strip(res_d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: v for k, v in res_d.items() if k not in ("long_res", "short_res")
        } | {
            "long_head": {k: v for k, v in res_d["long_res"].items() if k != "model"},
            "short_head": {k: v for k, v in res_d["short_res"].items() if k != "model"},
        }

    manifest = {
        "schema_version": "lgbm_4y_3class_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "core_symbols": list(base_cfg.core_symbols),
        "anchor_symbol": base_cfg.anchor_symbol,
        "xrp_isolated": True,
        "selected_config": best_name,
        "horizon_hours": win["horizon_hours"],
        "event_filter": win["event_filter"],
        "zero_lookahead_max_diff": win["zero_lookahead_max_diff"],
        "promoted": bool(win["promoted"]),
        "verdict": "PROMOTED_READY_FOR_LIVE_SHADOW" if win["promoted"] else "REJECTED_NO_EDGE_DIAGNOSTIC_READY",
        "gates": win["gates"],
        "selected_features_count": len(win["selected_features"]),
        "selected_features": win["selected_features"],
        "artifacts": {
            "lgbm_long": {"file": "lgbm_long.txt", "sha256": long_sha},
            "lgbm_short": {"file": "lgbm_short.txt", "sha256": short_sha},
            "calibrator": {"file": "calibrator.json"},
            "selected_features": {"file": "selected_features.json"},
        },
        "model_sha256": hashlib.sha256(f"{long_sha}:{short_sha}".encode("ascii")).hexdigest(),
        "matrix": {k: _strip(v) for k, v in results.items()},
    }
    (out_model_dir / "manifest_4y_lgbm.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    out_report_dir.mkdir(parents=True, exist_ok=True)
    (out_report_dir / "QE_TRACK2_LGBM_4Y_3CLASS_AUDIT_V2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_report_dir / "QE_TRACK2_LGBM_4Y_3CLASS_AUDIT_V2.md").write_text(_render_3class_matrix_md(manifest), encoding="utf-8")
    return manifest


def _render_3class_matrix_md(m: Mapping[str, Any]) -> str:
    lines = [
        "# QuantumEdge Track 2 — 4Y 3-Class (SL / TIMEOUT / TP) LightGBM Matrix Audit v2",
        "",
        f"- **Verdict:** `{m['verdict']}` (`promoted={m['promoted']}`)",
        f"- **DEV-OOF Selected Config:** `{m['selected_config']}` (`horizon={m['horizon_hours']}h`, `event_filter={m['event_filter']}`)",
        f"- **Core symbols:** `{','.join(m['core_symbols'])}` (Anchor: `{m['anchor_symbol']}`, `XRPUSDT` isolated)",
        f"- **Zero-Lookahead max diff:** `{m['zero_lookahead_max_diff']:.2e}`",
        "",
        "## 4-Config Blind Scorecard (Non-Overlapping 1-Pos/Symbol)",
        "| Config | Head | SL% / TO% / TP% | MC-BSS | LogLoss (Base) | AECE_TP | PBO | SPA p | MN n / WR / PF / EV / DD_R | VST n / WR / PF / EV / DD_R |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for cfg_name, cfg_res in m["matrix"].items():
        for h_lbl, h_key in (("LONG", "long_head"), ("SHORT", "short_head")):
            hd = cfg_res[h_key]
            bm = hd["blind_metrics"]
            om = hd["oof_metrics"]
            cd = hd["class_dist_blind"]
            mn = bm["mainnet"]
            vs = bm["vst"]
            lines.append(
                f"| `{cfg_name}` | {h_lbl} | {cd['sl_pct']}/{cd['to_pct']}/{cd['tp_pct']} | {bm['mc_bss']} | "
                f"{bm['logloss']} ({bm['base_logloss']}) | {bm['aece_tp_10']} | {om['pbo']} | {bm['hansen_spa_p']} | "
                f"{mn['n_trades']} / {mn['win_rate']*100:.1f}% / {mn['profit_factor']} / {mn['expectancy_bps']} / {mn['max_dd_r']} | "
                f"{vs['n_trades']} / {vs['win_rate']*100:.1f}% / {vs['profit_factor']} / {vs['expectancy_bps']} / {vs['max_dd_r']} |"
            )
    win = m["matrix"][m["selected_config"]]
    lines.append("")
    lines.append(f"## Winning Config (`{m['selected_config']}`) Top-10 Features (Gain)")
    for h_lbl, h_key in (("LONG", "long_head"), ("SHORT", "short_head")):
        top_str = ", ".join(f"{f['feature']}({f['gain']})" for f in win[h_key]["top_features"][:10])
        lines.append(f"- **{h_lbl}:** {top_str}")
    lines.append("")
    lines.append(f"## Winning Config (`{m['selected_config']}`) Per-Symbol Blind Breakdown")
    lines.append("| Symbol | Head | MC-BSS | LogLoss | MN n | MN PF | MN EV_bps | VST PF | VST EV_bps |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sym in m["core_symbols"]:
        for h_lbl, h_key in (("LONG", "long_head"), ("SHORT", "short_head")):
            sb = win[h_key]["blind_metrics"]["by_symbol"].get(sym, {})
            if sb:
                lines.append(
                    f"| `{sym}` | {h_lbl} | {sb['mc_bss']} | {sb['logloss']} | {sb['mainnet']['n_trades']} | "
                    f"{sb['mainnet']['profit_factor']} | {sb['mainnet']['expectancy_bps']} | "
                    f"{sb['vst']['profit_factor']} | {sb['vst']['expectancy_bps']} |"
                )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "CORE_SYMBOLS_DEFAULT",
    "FEATURE_COLUMNS",
    "TrainerConfig",
    "apply_calibrator",
    "apply_causal_event_filter",
    "apply_multiclass_calibrator",
    "build_causal_features",
    "compute_3class_ev_net_bps",
    "compute_aece_10",
    "compute_brier_skill_score",
    "compute_dual_triple_barrier_labels",
    "compute_multiclass_bss",
    "compute_multiclass_logloss",
    "load_cycle4y_panel",
    "run_cycle4y_3class_matrix",
    "run_cycle4y_training",
    "simulate_non_overlapping_trades",
    "split_dev_purge_blind",
    "verify_zero_lookahead",
]
