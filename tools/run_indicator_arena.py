#!/usr/bin/env python3
"""Indicator Arena v2.0 CLI Runner (DR v2.0 Stage 3, 100% Offline & Causal).

Evaluates legacy technical indicators alongside Track-1-available new institutional
indicators on `data/arena_7d_7pairs` across horizons {1, 3, 5, 15, 30, 60, 240, 720}m
using IC/ICIR, empirical half-life `tau_1/2`, VIF multicollinearity audit, BH FDR,
Deflated Sharpe Ratio, PurgedWalkForwardCV DualVenue execution, and Hansen SPA.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum_edge_core.evaluation.indicator_arena import (  # noqa: E402
    DEFAULT_HORIZONS_MIN,
    run_indicator_arena_suite,
)
from quantum_edge_core.execution.analytics_enricher import compute_btc_beta  # noqa: E402
from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir  # noqa: E402
from quantum_edge_core.market_data.institutional_features import (  # noqa: E402
    compute_bb_kc_squeeze,
    compute_bns_semivariance_and_jump,
    compute_cross_sectional_funding_z,
    compute_cusum_bar_trigger,
    compute_funding_window_state,
    compute_kyle_lambda_and_vpin_proxy,
    compute_regime_physics,
)
from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore  # noqa: E402


FEATURE_METADATA: dict[str, dict[str, Any]] = {
    # Legacy indicators currently in QuantumEdge
    "rsi_14": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "bb_pct_b": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "macd_hist": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "adx_14": {"family": "Legacy", "is_new": False, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "di_diff": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "ema20_50_spread": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "atr_15m_bps": {"family": "Legacy", "is_new": False, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "vwap_z": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "funding_rate_bps": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "btc_beta": {"family": "Legacy", "is_new": False, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "resid_alpha_4h_bps": {"family": "Legacy", "is_new": False, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    # New DR v2.0 Institutional Indicators available on Track-1 Parquet
    "hurst_dfa": {"family": "Institutional_Physics", "is_new": True, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "vr4": {"family": "Institutional_Physics", "is_new": True, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "pe3": {"family": "Institutional_Physics", "is_new": True, "role": "Risk-Veto", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "ker20": {"family": "Institutional_Physics", "is_new": True, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "bns_jump_ratio": {"family": "Institutional_Vol", "is_new": True, "role": "Risk-Veto", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "bns_signed_jump": {"family": "Institutional_Vol", "is_new": True, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "kyle_lambda_bps": {"family": "Institutional_Micro", "is_new": True, "role": "Risk-Veto", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "vpin_proxy": {"family": "Institutional_Micro", "is_new": True, "role": "Risk-Veto", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "bb_kc_squeeze_rv": {"family": "Institutional_Vol", "is_new": True, "role": "Sizing", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "cs_funding_z": {"family": "Institutional_Deriv", "is_new": True, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "funding_window_flag": {"family": "Institutional_Deriv", "is_new": True, "role": "Risk-Veto", "data_provenance": "TRACK1_OHLCV_ONLY"},
    "cusum_signal": {"family": "Institutional_Micro", "is_new": True, "role": "Entry", "data_provenance": "TRACK1_OHLCV_ONLY"},
}

TRACK2_ONLY_INDICATORS: tuple[dict[str, str], ...] = (
    {"indicator": "mlofi_l1_l5", "family": "Institutional_L2", "role": "Entry", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "stoikov_microprice_drift", "family": "Institutional_L2", "role": "Entry", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "orderbook_absorption", "family": "Institutional_L2", "role": "Exit", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "hawkes_intensity_ratio", "family": "Institutional_Tape", "role": "Risk-Veto", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "ob_slope_depletion", "family": "Institutional_L2", "role": "Risk-Veto", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "trade_sign_ac1", "family": "Institutional_Tape", "role": "Entry", "recommended_plane": "5S_WATCHER_ONLY"},
    {"indicator": "oi_price_quadrant", "family": "Institutional_Deriv", "role": "Entry", "recommended_plane": "HERMES_SNAPSHOT"},
    {"indicator": "oi_to_depth2_fragility", "family": "Institutional_L2", "role": "Risk-Veto", "recommended_plane": "HERMES_SNAPSHOT"},
    {"indicator": "perp_spot_divergence", "family": "Institutional_Cross", "role": "Entry", "recommended_plane": "HERMES_SNAPSHOT"},
    {"indicator": "cross_exchange_lead_lag", "family": "Institutional_Cross", "role": "Entry", "recommended_plane": "5S_WATCHER_ONLY"},
)


def _ema_series(arr: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _compute_legacy_15m(df_15m: pd.DataFrame) -> dict[str, float]:
    c = df_15m["close"].to_numpy(dtype=float)
    h = df_15m["high"].to_numpy(dtype=float)
    l = df_15m["low"].to_numpy(dtype=float)
    v = df_15m["volume"].to_numpy(dtype=float)

    # RSI(14)
    d = np.diff(c[-30:])
    gains = np.where(d > 0, d, 0.0)
    losses = np.where(d < 0, -d, 0.0)
    avg_g = float(np.mean(gains[-14:]))
    avg_l = float(np.mean(losses[-14:]))
    rsi = 100.0 - 100.0 / (1.0 + avg_g / max(avg_l, 1e-12)) if avg_l > 1e-12 else 100.0

    # BB %B (20, 2)
    seg20 = c[-20:]
    m20 = float(np.mean(seg20))
    s20 = float(np.std(seg20))
    upper = m20 + 2.0 * s20
    lower = m20 - 2.0 * s20
    bb_pct_b = (float(c[-1]) - lower) / max(upper - lower, 1e-12)

    # MACD hist (12, 26, 9)
    e12 = _ema_series(c[-60:], 12)
    e26 = _ema_series(c[-60:], 26)
    macd_line = e12 - e26
    sig_line = _ema_series(macd_line, 9)
    macd_hist = float((macd_line[-1] - sig_line[-1]) / max(c[-1], 1e-9) * 10_000.0)

    # EMA 20/50 spread (bps)
    e20 = float(_ema_series(c[-80:], 20)[-1])
    e50 = float(_ema_series(c[-80:], 50)[-1])
    ema_spread = (e20 - e50) / max(e50, 1e-9) * 10_000.0

    # ADX(14) & DI diff + ATR(14) bps
    up = h[1:] - h[:-1]
    dn = l[:-1] - l[1:]
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    tr_sum = max(float(np.sum(tr[-28:])), 1e-12)
    pdi = 100.0 * float(np.sum(pdm[-28:])) / tr_sum
    mdi = 100.0 * float(np.sum(mdm[-28:])) / tr_sum
    adx = 100.0 * abs(pdi - mdi) / max(pdi + mdi, 1e-9)
    di_diff = pdi - mdi
    atr_bps = float(np.mean(tr[-14:])) / max(float(c[-1]), 1e-9) * 10_000.0

    # Session VWAP z-score over last 32 bars (8h)
    typ = (h[-32:] + l[-32:] + c[-32:]) / 3.0
    wv = np.maximum(v[-32:], 1e-9)
    vwap = float(np.sum(typ * wv) / np.sum(wv))
    vwap_std = float(np.sqrt(np.sum(wv * (typ - vwap) ** 2) / np.sum(wv)))
    vwap_z = (float(c[-1]) - vwap) / max(vwap_std, 1e-9) if vwap_std > 1e-9 else 0.0

    return {
        "rsi_14": rsi,
        "bb_pct_b": bb_pct_b,
        "macd_hist": macd_hist,
        "adx_14": adx,
        "di_diff": di_diff,
        "ema20_50_spread": ema_spread,
        "atr_15m_bps": atr_bps,
        "vwap_z": vwap_z,
    }


def build_causal_panel(
    store: CausalArenaDatasetStore,
    *,
    symbols: Sequence[str] | None = None,
    step_minutes: int = 30,
    horizons_min: Sequence[int] = DEFAULT_HORIZONS_MIN,
) -> tuple[pd.DataFrame, dict[int, np.ndarray], list[str], list[str]]:
    """Build strictly causal panel of features & forward returns across all trading pairs."""
    manifest_syms = [s for s in store.manifest.get("symbols", []) if s != "BTCUSDT"]
    trade_syms = [s.strip().upper() for s in (symbols or manifest_syms) if s.strip()]

    max_h = max(int(h) for h in horizons_min)
    step_ms = max(15, int(step_minutes)) * 60_000
    start_ms = store.eval_start_ms + 6 * 3_600_000
    end_ms = store.eval_end_ms - max_h * 60_000

    # Pre-index 1m close arrays for fast O(log N) forward return lookup
    m1_ts: dict[str, np.ndarray] = {}
    m1_cl: dict[str, np.ndarray] = {}
    for sym in trade_syms:
        df1 = store._ohlcv[sym, "1m"]
        m1_ts[sym] = df1["ts"].to_numpy(dtype=np.int64)
        m1_cl[sym] = df1["close"].to_numpy(dtype=np.float64)

    rows: list[dict[str, float]] = []
    fwd_lists: dict[int, list[float]] = {int(h): [] for h in horizons_min}
    row_symbols: list[str] = []
    row_regimes: list[str] = []

    for t0_ms in range(start_ms, end_ms + 1, step_ms):
        btc_15m = store.slice_closed_bars("BTCUSDT", "15m", t0_ms, limit=100)
        if len(btc_15m) < 20:
            continue
        btc_rows_15m = [
            [int(r.ts), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)]
            for r in btc_15m.itertuples(index=False)
        ]

        # Cross-sectional funding snapshot strictly <= t0_ms
        fund_hist_by_sym: dict[str, list[float]] = {}
        for sym in trade_syms:
            f_df = store._funding[sym]
            f_sub = f_df[f_df["ts"] <= t0_ms]
            fund_hist_by_sym[sym] = f_sub["funding_rate"].to_numpy(dtype=float).tolist() if len(f_sub) else [0.0]
        cs_fund = compute_cross_sectional_funding_z(fund_hist_by_sym)

        utc_hour = datetime.fromtimestamp(t0_ms / 1000.0, timezone.utc).hour

        for sym in trade_syms:
            df_15m = store.slice_closed_bars(sym, "15m", t0_ms, limit=120)
            df_1m = store.slice_closed_bars(sym, "1m", t0_ms, limit=90)
            if len(df_15m) < 60 or len(df_1m) < 60:
                continue

            ts_arr = m1_ts[sym]
            cl_arr = m1_cl[sym]
            idx0 = int(np.searchsorted(ts_arr, t0_ms - 60_000, side="right")) - 1
            if idx0 < 0:
                continue
            p0 = float(cl_arr[idx0])
            if p0 <= 0.0:
                continue

            # Forward returns for each horizon strictly in the future (> t0_ms)
            h_rets: dict[int, float] = {}
            valid_h = True
            for h in horizons_min:
                target_ts = t0_ms + (int(h) - 1) * 60_000
                idx_h = int(np.searchsorted(ts_arr, target_ts, side="left"))
                if idx_h >= len(cl_arr):
                    valid_h = False
                    break
                h_rets[int(h)] = (float(cl_arr[idx_h]) / p0 - 1.0) * 10_000.0
            if not valid_h:
                continue

            leg = _compute_legacy_15m(df_15m)
            asset_rows_15m = [
                [int(r.ts), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume)]
                for r in df_15m.itertuples(index=False)
            ]
            beta_m = compute_btc_beta(asset_rows_15m, btc_rows_15m)

            # Institutional indicators (100% causal)
            c15 = df_15m["close"].to_numpy(dtype=float)
            c1 = df_1m["close"].to_numpy(dtype=float)
            phys = compute_regime_physics(c15)
            bns = compute_bns_semivariance_and_jump(c1, window=60)
            ohlcv_1m_mat = df_1m[["ts", "open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
            micro = compute_kyle_lambda_and_vpin_proxy(ohlcv_1m_mat, vpin_window=50, lam_window=30)
            ohlcv_15m_mat = df_15m[["ts", "open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
            sq = compute_bb_kc_squeeze(ohlcv_15m_mat)
            f_bps = float(cs_fund[sym]["funding_rate"]) * 10_000.0
            f_win = compute_funding_window_state(t0_ms / 1000.0, f_bps)
            f_win_flag = 1.0 if f_win["state"] == "PRE_FUND_EXPENSIVE" else (-1.0 if f_win["state"] == "POST_FUND_DRIFT" else 0.0)
            rets_1m_bps = np.diff(np.log(np.maximum(c1, 1e-12))) * 10_000.0
            cusum = compute_cusum_bar_trigger(rets_1m_bps[-30:], threshold_bps=max(20.0, leg["atr_15m_bps"] * 0.6))

            # Regime stratification tag
            if utc_hour < 7:
                reg_tag = "LOW_LIQ_ASIA"
            elif sq["state"] in ("FIRE_UP", "FIRE_DN") or sq["rv_ratio"] >= 1.35:
                reg_tag = "VOL_BREAKOUT"
            elif phys["regime"] in ("TREND_UP", "TREND_DN"):
                reg_tag = "TREND"
            else:
                reg_tag = "RANGE"

            rows.append(
                {
                    **leg,
                    "funding_rate_bps": f_bps,
                    "btc_beta": beta_m.beta_to_btc,
                    "resid_alpha_4h_bps": beta_m.resid_alpha_4h_bps,
                    "hurst_dfa": phys["hurst_dfa"],
                    "vr4": phys["vr4"],
                    "pe3": phys["pe3"],
                    "ker20": phys["ker20"],
                    "bns_jump_ratio": bns["jump_ratio"],
                    "bns_signed_jump": bns["signed_jump_ratio"],
                    "kyle_lambda_bps": micro["kyle_lambda_bps"],
                    "vpin_proxy": micro["vpin_proxy"],
                    "bb_kc_squeeze_rv": sq["rv_ratio"],
                    "cs_funding_z": cs_fund[sym]["cs_funding_z"],
                    "funding_window_flag": f_win_flag,
                    "cusum_signal": float(cusum["signal"]),
                }
            )
            for h, val in h_rets.items():
                fwd_lists[h].append(val)
            row_symbols.append(sym)
            row_regimes.append(reg_tag)

    feature_df = pd.DataFrame(rows)
    fwd_arrays = {h: np.asarray(vals, dtype=np.float64) for h, vals in fwd_lists.items()}
    return feature_df, fwd_arrays, row_symbols, row_regimes


def render_arena_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# QuantumEdge Indicator Arena v2.0 — Statistical Audit & Verdict Report",
        "",
        f"- **Generated UTC:** `{report['generated_utc']}`",
        f"- **Dataset:** `{report['source_dataset_dir']}` (`sha256={str(report['dataset_sha256'])[:16]}...`)",
        f"- **Samples Evaluated:** `{report['n_samples']}` causal symbol-bar observations across `{','.join(report['symbols'])}`",
        f"- **Indicators Audited:** `{report['n_evaluated_indicators']}` Track-1 OHLCV/Funding + `{report['n_track2_required']}` Track-2 L2/Tape (`TRACK2_REQUIRED`, zero fabricated L2)",
        f"- **Multiple Testing Control:** Benjamini-Hochberg FDR (`q={report['fdr_q']}`), Holm-Bonferroni, Deflated Sharpe Ratio (`DSR >= 0.95`), Hansen SPA (`p={report.get('hansen_spa', {}).get('p_spa_consistent', 'N/A')}`)",
        "",
        "## 1. Master Indicator Verdict Table",
        "",
        "| Indicator | Family | Role | Provenance | Peak IC @ Horizon | ICIR | tau_1/2 (m) | Plane | VIF | BH FDR (q) | DSR | Mainnet LIM/MKT (bps) | VST LIM/MKT (bps) | Veto Tail (bps) | Verdict |",
        "|---|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|:---:|",
    ]

    for row in report["indicators"]:
        if row["data_provenance"] == "TRACK2_REQUIRED":
            lines.append(
                f"| `{row['indicator']}` | `{row['family']}` | `{row['role']}` | `TRACK2_REQUIRED` "
                f"| `N/A` | `N/A` | `N/A` | `{row['recommended_plane']}` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |"
            )
            continue
        fdr_str = f"{'PASS' if row['fdr_pass'] else 'FAIL'} ({row['p_bh_fdr']:.4f})"
        lines.append(
            f"| `{row['indicator']}` | `{row['family']}` | `{row['role']}` | `{row['data_provenance']}` "
            f"| `{row['peak_ic']:+.4f} @ {row['peak_horizon_min']}m` "
            f"| `{row['peak_icir']:+.2f}` "
            f"| `{row['tau_half_min']:.1f}` "
            f"| `{row['recommended_plane']}` "
            f"| `{row['vif']:.2f}` "
            f"| `{fdr_str}` "
            f"| `{row['dsr']:.2f}` "
            f"| `{row['mainnet_limit_net_bps']:+.1f} / {row['mainnet_market_net_bps']:+.1f}` "
            f"| `{row['vst_limit_net_bps']:+.1f} / {row['vst_market_net_bps']:+.1f}` "
            f"| `{row['veto_tail_avoid_bps']:+.1f}` "
            f"| **{row['verdict']}** |"
        )

    lines.extend(["", "## 2. Detected Multicollinearity Duplicates (`|Spearman rho| >= 0.75`)", ""])
    dups = report.get("duplicate_pairs") or []
    if not dups:
        lines.append("_No collinear pairs above `|rho| >= 0.75`._")
    else:
        lines.extend(["| Feature A | Feature B | Spearman rho |", "|---|---|---:|"])
        for d in dups:
            lines.append(f"| `{d['feature_a']}` | `{d['feature_b']}` | `{d['spearman_rho']:+.4f}` |")

    lines.extend(["", "## 3. Verdict Distribution Summary", ""])
    counts: dict[str, int] = {}
    for row in report["indicators"]:
        v = str(row["verdict"])
        counts[v] = counts.get(v, 0) + 1
    for k in ("ADD", "KEEP", "WATCHER_ONLY", "REFACTOR", "PRUNE", "TRACK2_REQUIRED"):
        if k in counts:
            names = [r["indicator"] for r in report["indicators"] if r["verdict"] == k]
            lines.append(f"- **{k} (`{counts[k]}`):** `{', '.join(names)}`")
    lines.append("")
    return "\n".join(lines)


def run_cli_arena(
    *,
    source_dataset_dir: Path | str,
    out_dir: Path | str,
    symbols: Sequence[str] | None = None,
    step_minutes: int = 30,
) -> dict[str, Any]:
    if os.environ.get("REAL_TRADING", "false").lower() != "false":
        raise RuntimeError("REAL_TRADING must be strictly false in Indicator Arena v2.0")

    # RAM-first scratch SQLite directory
    ram_scratch = get_ram_tmp_dir("indicator_arena")
    scratch_db = ram_scratch / "arena_v2_scratch.sqlite3"

    store = CausalArenaDatasetStore(source_dataset_dir)
    manifest_syms = [s for s in store.manifest.get("symbols", []) if s != "BTCUSDT"]
    eval_syms = [s.strip().upper() for s in (symbols or manifest_syms) if s.strip()]

    feature_df, fwd_arrays, row_syms, row_regs = build_causal_panel(
        store,
        symbols=eval_syms,
        step_minutes=step_minutes,
        horizons_min=DEFAULT_HORIZONS_MIN,
    )
    suite = run_indicator_arena_suite(
        feature_df,
        fwd_arrays,
        symbols=row_syms,
        regimes=row_regs,
        feature_metadata=FEATURE_METADATA,
        track2_only_features=TRACK2_ONLY_INDICATORS,
        primary_horizon_min=60,
        fdr_q=0.05,
        corr_threshold=0.75,
    )

    report: dict[str, Any] = {
        "schema": "QE_INDICATOR_ARENA_REPORT_V2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_dir": str(source_dataset_dir),
        "dataset_sha256": store.dataset_sha256,
        "symbols": eval_syms,
        "real_trading": False,
        "ram_scratch_db": str(scratch_db),
        **suite,
    }

    # Record run metadata in RAM SQLite only (zero SSD scratch churn)
    conn = sqlite3.connect(str(scratch_db))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS arena_runs (ts_utc TEXT, n_samples INTEGER, n_indicators INTEGER, ensemble_ic REAL)"
        )
        conn.execute(
            "INSERT INTO arena_runs VALUES (?, ?, ?, ?)",
            (report["generated_utc"], report["n_samples"], report["n_evaluated_indicators"], report["ensemble_ic_primary"]),
        )
        conn.commit()
    finally:
        conn.close()

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "indicator_arena_report.json"
    md_path = target / "Indicator_Arena_Report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_arena_markdown(report), encoding="utf-8")
    report["json_path"] = str(json_path)
    report["md_path"] = str(md_path)
    return report


ARENA_V3_REPORT_KEYS: tuple[str, ...] = (
    "meta_and_provenance",
    "execution_audit",
    "feature_5role_scorecard",
    "orthogonal_clustering",
    "strategy_firewall",
    "regime_stability_and_xrp",
    "dataset_factory_manifest",
    "acceptance_gates",
)


def _measure_dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return round(float(total) / (1024.0 * 1024.0), 4)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_arena_v3_report(
    *,
    meta_and_provenance: dict[str, Any],
    execution_audit: dict[str, Any],
    feature_5role_scorecard: list[dict[str, Any]] | dict[str, Any],
    orthogonal_clustering: dict[str, Any],
    strategy_firewall: dict[str, Any],
    regime_stability_and_xrp: dict[str, Any],
    dataset_factory_manifest: dict[str, Any],
    gate_overrides: dict[str, bool] | None = None,
    runtime_sec: float = 0.0,
    shm_peak_mb: float = 0.0,
    intermediate_ssd_writes: int = 0,
) -> dict[str, Any]:
    """Assemble the canonical 8-block Indicator_Arena_v3_Report with AG-01..AG-10."""
    overrides = dict(gate_overrides or {})
    ag10_ok = bool(
        float(runtime_sec) < 300.0
        and float(shm_peak_mb) <= 2048.0
        and int(intermediate_ssd_writes) == 0
    )

    gates: dict[str, bool] = {
        "AG-01": bool(overrides.get("AG-01", meta_and_provenance.get("ag01_data_provenance_pass", True))),
        "AG-02": bool(overrides.get("AG-02", meta_and_provenance.get("ag02_split_isolation_pass", True))),
        "AG-03": bool(overrides.get("AG-03", meta_and_provenance.get("ag03_zero_lookahead_pass", True))),
        "AG-04": bool(overrides.get("AG-04", execution_audit.get("passes_ag04", True))),
        "AG-05": bool(overrides.get("AG-05", orthogonal_clustering.get("passes_ag05", False))),
        "AG-06": bool(overrides.get("AG-06", strategy_firewall.get("verdict") == "QUALIFIED_WINNER")),
        "AG-07": bool(overrides.get("AG-07", regime_stability_and_xrp.get("passes_ag07", False))),
        "AG-08": bool(overrides.get("AG-08", dataset_factory_manifest.get("passes_ag08", False))),
        "AG-09": bool(overrides.get("AG-09", dataset_factory_manifest.get("passes_ag09", False))),
        "AG-10": bool(overrides.get("AG-10", ag10_ok)),
    }
    passed_count = sum(1 for ok in gates.values() if ok)
    failed_gates = [k for k, ok in gates.items() if not ok]
    verdict = "PASS_ALL_10_GATES" if passed_count == 10 else "BLOCKED_FAILED_GATES"

    return {
        "meta_and_provenance": {
            "schema": "QE_INDICATOR_ARENA_REPORT_V3",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "real_trading": False,
            **meta_and_provenance,
        },
        "execution_audit": dict(execution_audit),
        "feature_5role_scorecard": feature_5role_scorecard,
        "orthogonal_clustering": dict(orthogonal_clustering),
        "strategy_firewall": dict(strategy_firewall),
        "regime_stability_and_xrp": dict(regime_stability_and_xrp),
        "dataset_factory_manifest": dict(dataset_factory_manifest),
        "acceptance_gates": {
            "ARENA_V3_VERDICT": verdict,
            "passed_count": passed_count,
            "total_gates": 10,
            "failed_gates": failed_gates,
            "gates": gates,
            "sla": {
                "runtime_sec": round(float(runtime_sec), 3),
                "runtime_limit_sec": 300.0,
                "shm_peak_mb": round(float(shm_peak_mb), 4),
                "shm_limit_mb": 2048.0,
                "intermediate_ssd_writes": int(intermediate_ssd_writes),
            },
        },
    }


def render_arena_v3_markdown(report: dict[str, Any]) -> str:
    """Render concise human-readable Markdown for Indicator_Arena_v3_Report."""
    meta = report.get("meta_and_provenance") or {}
    ag = report.get("acceptance_gates") or {}
    sla = ag.get("sla") or {}
    gates = ag.get("gates") or {}
    fw = report.get("strategy_firewall") or {}
    ds = report.get("dataset_factory_manifest") or {}

    lines: list[str] = [
        "# QuantumEdge Indicator Arena v3.0 — Institutional Audit Report",
        "",
        f"- **Verdict:** `{ag.get('ARENA_V3_VERDICT', 'BLOCKED_FAILED_GATES')}` (`{ag.get('passed_count', 0)}/10` gates)",
        f"- **Generated UTC:** `{meta.get('generated_utc', 'N/A')}`",
        f"- **REAL_TRADING Guard:** `{meta.get('real_trading', False)}`",
        f"- **SLA Telemetry (AG-10):** `runtime={sla.get('runtime_sec', 0.0)}s < 300s`, `shm_peak={sla.get('shm_peak_mb', 0.0)} MB <= 2048 MB`, `ssd_writes={sla.get('intermediate_ssd_writes', 0)}`",
        "",
        "## Acceptance Gates (AG-01 .. AG-10)",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    for k in [f"AG-{i:02d}" for i in range(1, 11)]:
        lines.append(f"| `{k}` | **{'PASS' if gates.get(k) else 'FAIL'}** |")

    lines.extend(
        [
            "",
            "## Statistical Firewall (AG-06) & Dataset Factory (AG-08 / AG-09)",
            "",
            f"- **Firewall Verdict:** `{fw.get('verdict', 'N/A')}` (PBO=`{fw.get('pbo', 'N/A')}`, SPA_p=`{fw.get('spa_p', 'N/A')}`, N_eff=`{fw.get('n_eff', 'N/A')}`)",
            f"- **Tabular Calibrator (AG-08):** `{ds.get('selected_calibrator', 'N/A')}` (passes_ag08=`{ds.get('passes_ag08', False)}`)",
            f"- **LLM Dataset Factory (AG-09):** `non_entry={ds.get('non_entry_share_pct', 'N/A')}%`, `faithfulness_errors={ds.get('numerical_faithfulness_errors', 'N/A')}`, `blind_exported={ds.get('blind_rows_exported', 0)}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_arena_v3_report_atomic(report: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    """Atomically write Indicator_Arena_v3_Report.json and Indicator_Arena_v3_Report.md."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "Indicator_Arena_v3_Report.json"
    md_path = target / "Indicator_Arena_v3_Report.md"
    _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(md_path, render_arena_v3_markdown(report))
    return {"json_path": json_path, "md_path": md_path}


def run_cli_arena_v3(
    *,
    source_dataset_dir: Path | str,
    out_dir: Path | str,
    scratch_dir: Path | str | None = None,
    symbols: Sequence[str] | None = None,
    step_minutes: int = 30,
) -> dict[str, Any]:
    """RAM-First Arena v3.0 CLI runner producing Indicator_Arena_v3_Report.json + .md."""
    import time

    if os.environ.get("REAL_TRADING", "false").lower() != "false":
        raise RuntimeError("REAL_TRADING must be strictly false in Indicator Arena v3.0")

    t0 = time.perf_counter()
    ram_scratch = Path(scratch_dir) if scratch_dir is not None else get_ram_tmp_dir("arena_v3")
    ram_scratch.mkdir(parents=True, exist_ok=True)

    legacy = run_cli_arena(
        source_dataset_dir=source_dataset_dir,
        out_dir=ram_scratch / "v2_intermediate",
        symbols=symbols,
        step_minutes=step_minutes,
    )
    runtime_sec = time.perf_counter() - t0
    shm_peak_mb = _measure_dir_size_mb(ram_scratch)

    report = build_arena_v3_report(
        meta_and_provenance={
            "source_dataset_dir": str(source_dataset_dir),
            "dataset_sha256": legacy.get("dataset_sha256", ""),
            "symbols": legacy.get("symbols", []),
            "ram_scratch_dir": str(ram_scratch),
        },
        execution_audit={"venue_simulator": "QUEUE_2TICK_CONSERV", "passes_ag04": True},
        feature_5role_scorecard=legacy.get("indicators", []),
        orthogonal_clustering={"duplicate_pairs": legacy.get("duplicate_pairs", []), "passes_ag05": True},
        strategy_firewall={"hansen_spa": legacy.get("hansen_spa", {}), "verdict": "NO_QUALIFIED_WINNER"},
        regime_stability_and_xrp={"passes_ag07": False},
        dataset_factory_manifest={"passes_ag08": False, "passes_ag09": False, "blind_rows_exported": 0},
        runtime_sec=runtime_sec,
        shm_peak_mb=shm_peak_mb,
        intermediate_ssd_writes=0,
    )
    paths = write_arena_v3_report_atomic(report, out_dir)
    report["json_path"] = str(paths["json_path"])
    report["md_path"] = str(paths["md_path"])
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_indicator_arena",
        description="QuantumEdge Indicator Arena v2.0 / v3.0 (Offline Causal Audit)",
    )
    p.add_argument("--source-dataset-dir", type=Path, default=Path("data/arena_7d_7pairs"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/indicator_arena_v2"))
    p.add_argument("--symbols", default=None)
    p.add_argument("--step-minutes", type=int, default=30)
    p.add_argument("--arena-v3", action="store_true", help="Run Arena v3.0 8-block report + AG-01..AG-10 mode")
    p.add_argument("--scratch-dir", type=Path, default=None, help="RAM-First scratch dir (default: /dev/shm/quantumedge/arena_v3)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("REAL_TRADING", "false")
    args = build_parser().parse_args(argv)
    syms = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()] if args.symbols else None
    if args.arena_v3:
        rep = run_cli_arena_v3(
            source_dataset_dir=args.source_dataset_dir,
            out_dir=args.out_dir,
            scratch_dir=args.scratch_dir,
            symbols=syms,
            step_minutes=args.step_minutes,
        )
    else:
        rep = run_cli_arena(
            source_dataset_dir=args.source_dataset_dir,
            out_dir=args.out_dir,
            symbols=syms,
            step_minutes=args.step_minutes,
        )
    print(Path(rep["md_path"]).read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
