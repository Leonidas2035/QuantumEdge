"""Read-only 4-Year Multi-Cycle (2022–2026) & 355d Native 1m XRPUSDT DynDCA v3 Audit CLI.

Strictly offline / read-only: NEVER places orders, NEVER modifies datasets, writes ONLY to --out-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_core.evaluation.indicator_arena import classify_4way_regime
from quantum_edge_core.evaluation.model_arena import (
    simulate_xrp_dyndca_grid_1m_v3,
    simulate_xrp_dyndca_grid_bar_v3,
)
from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore

EPOCHS_4Y: tuple[tuple[str, int, int], ...] = (
    ("E1_2022_BEAR", int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2022, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E2_2023_RECOVERY", int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2023, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E3_2024_ETF_HALVING", int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E4_2025_2026_INSTITUTIONAL", int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)),
)

PRESET_DEFAULT_V3 = dict(step_atr_mult=1.05, step_spread_mult=2.0, tp_min_bps=95.0, tp_step_mult=1.05, hard_sl_bps=380.0, cooldown_after_sl_min=0)
PRESET_P4_V3 = dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=130.0, tp_step_mult=1.05, hard_sl_bps=420.0, cooldown_after_sl_min=120)


def _read_first_existing(root: Path, candidates: tuple[str, ...]) -> pd.DataFrame | None:
    for name in candidates:
        p = root / name
        if p.is_file():
            return pd.read_parquet(p)
    return None


def _build_causal_1h_regimes_and_atr(df_xrp: pd.DataFrame, df_btc: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    ts = df_xrp["ts"].to_numpy(dtype=np.int64)
    h = df_xrp["high"].to_numpy(dtype=np.float64)
    l = df_xrp["low"].to_numpy(dtype=np.float64)
    c = df_xrp["close"].to_numpy(dtype=np.float64)
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    # Scale 1h ATR to 15m equivalent (div by sqrt(4) = 2.0) for parity with 15m step_atr_mult
    atr_15m_equiv_bps = ((pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64) / np.maximum(c, 1e-9)) * 10_000.0) * 0.5

    regs = classify_4way_regime(c, h, l)
    ret4h = np.zeros(len(c), dtype=np.float64)
    if len(c) > 4:
        ret4h[4:] = (c[4:] / np.maximum(c[:-4], 1e-9) - 1.0) * 10_000.0

    if df_btc is not None and len(df_btc) >= 5:
        bts = df_btc["ts"].to_numpy(dtype=np.int64)
        bc = df_btc["close"].to_numpy(dtype=np.float64)
        bret4 = np.zeros(len(bc), dtype=np.float64)
        bret4[4:] = (bc[4:] / np.maximum(bc[:-4], 1e-9) - 1.0) * 10_000.0
        ib = np.searchsorted(bts, ts, side="right") - 1
        btc_4h = np.where(ib >= 0, bret4[np.maximum(ib, 0)], 0.0)
        btc_dn = (regs != "VOL_SHOCK") & (btc_4h <= -60.0) & (ret4h <= -20.0)
        regs = np.where(btc_dn, "TREND_DOWN", regs)

    return regs, atr_15m_equiv_bps


def run_xrp_4y_audit(
    *,
    cycle_4y_dir: Path | str,
    arena_360d_dir: Path | str | None = None,
    out_dir: Path | str = "/dev/shm/quantumedge/arena_v3/xrp_4y_audit",
) -> dict[str, Any]:
    root_4y = Path(cycle_4y_dir)
    df_xrp = _read_first_existing(root_4y, ("XRPUSDT_ohlcv_1h.parquet", "XRPUSDT_linear_1h.parquet"))
    if df_xrp is None or df_xrp.empty:
        raise FileNotFoundError(f"XRPUSDT 1h parquet not found in {root_4y}")
    df_btc = _read_first_existing(root_4y, ("BTCUSDT_ohlcv_1h.parquet", "BTCUSDT_linear_1h.parquet"))
    df_fn = _read_first_existing(root_4y, ("XRPUSDT_funding.parquet", "XRPUSDT_funding_8h.parquet"))

    df_xrp = df_xrp.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    ts = df_xrp["ts"].to_numpy(dtype=np.int64)
    h = df_xrp["high"].to_numpy(dtype=np.float64)
    l = df_xrp["low"].to_numpy(dtype=np.float64)
    c = df_xrp["close"].to_numpy(dtype=np.float64)
    regs, atr_bps = _build_causal_1h_regimes_and_atr(df_xrp, df_btc)

    f_ts = df_fn["ts"].to_numpy(dtype=np.int64) if (df_fn is not None and not df_fn.empty) else np.zeros(0, dtype=np.int64)
    f_r = df_fn["funding_rate"].to_numpy(dtype=np.float64) if (df_fn is not None and not df_fn.empty) else np.zeros(0, dtype=np.float64)

    def _eval_window(mask: np.ndarray, spread_bps: float) -> dict[str, Any]:
        if int(np.sum(mask)) < 24:
            return {"available": False}
        res_def = simulate_xrp_dyndca_grid_bar_v3(
            ts[mask], h[mask], l[mask], c[mask], regs[mask],
            bar_minutes=60, atr_bps_bar=atr_bps[mask], funding_ts=f_ts, funding_rate=f_r,
            spread_bps=spread_bps, **PRESET_DEFAULT_V3,
        )
        res_p4 = simulate_xrp_dyndca_grid_bar_v3(
            ts[mask], h[mask], l[mask], c[mask], regs[mask],
            bar_minutes=60, atr_bps_bar=atr_bps[mask], funding_ts=f_ts, funding_rate=f_r,
            spread_bps=spread_bps, **PRESET_P4_V3,
        )
        return {"available": True, "default_v3": res_def, "tuned_p4": res_p4}

    results_4y: dict[str, dict[str, Any]] = {}
    for ep_name, s_ms, e_ms in EPOCHS_4Y:
        m = (ts >= s_ms) & (ts <= e_ms)
        results_4y[ep_name] = {
            "BINGX_VST_28bps": _eval_window(m, 28.0),
            "BINGX_MAINNET_1_4bps": _eval_window(m, 1.4),
        }
    all_m = np.ones(len(ts), dtype=bool)
    results_4y["FULL_4Y_TOTAL"] = {
        "BINGX_VST_28bps": _eval_window(all_m, 28.0),
        "BINGX_MAINNET_1_4bps": _eval_window(all_m, 1.4),
    }

    # Optional 355d Native 1m BingX evaluation
    res_360d: dict[str, Any] | None = None
    if arena_360d_dir is not None and (Path(arena_360d_dir) / "manifest.json").is_file():
        store_360 = CausalArenaDatasetStore(arena_360d_dir, compact_1m_float32=True)
        from tools.run_indicator_arena import _compute_real_xrp_causal_regimes_and_atr

        x_data = _compute_real_xrp_causal_regimes_and_atr(store_360)
        if x_data is not None:
            t1m, h1m, l1m, c1m, r1m, a1m = x_data
            res_360d = {}
            for vname, sp in (("BINGX_VST_28bps", 28.0), ("BINGX_MAINNET_1_4bps", 1.4)):
                res_360d[vname] = {
                    "default_v3": simulate_xrp_dyndca_grid_1m_v3(
                        t1m, h1m, l1m, c1m, r1m, atr_15m_bps_1m=a1m, spread_bps=sp, **PRESET_DEFAULT_V3
                    ),
                    "tuned_p4": simulate_xrp_dyndca_grid_1m_v3(
                        t1m, h1m, l1m, c1m, r1m, atr_15m_bps_1m=a1m, spread_bps=sp, **PRESET_P4_V3
                    ),
                }

    report = {
        "schema": "QE_XRP_DYNDCA_V3_4Y_AUDIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cycle_4y_dir": str(root_4y),
        "arena_360d_dir": str(arena_360d_dir) if arena_360d_dir else None,
        "bars_4y_1h": int(len(df_xrp)),
        "epochs_4y": results_4y,
        "native_355d_1m": res_360d,
    }

    lines = [
        "# XRPUSDT DynDCA v3 — 4-Year Multi-Cycle (2022–2026) & 355d Native 1m Audit",
        "",
        f"- **4Y Source:** `{root_4y}` (`{len(df_xrp)}` 1h bars) | **Preset:** `P4_sp22_tp130_sl420_cd120`",
        "",
    ]
    for venue_key, venue_label in (("BINGX_VST_28bps", "BINGX_VST (28 bps)"), ("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)")):
        lines.extend([
            f"## {venue_label} — 4-Year Epoch Breakdown (1h + 8h Funding)",
            "| Epoch | v1 PnL | v1 PF | v1 CumDD | Def v3 PnL | P4 v3 PnL | P4 PF | P4 CumDD | DD% vs v1 | LONG (N/PnL) | SHORT (N/PnL) | TP/SL/TTL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ep in ("E1_2022_BEAR", "E2_2023_RECOVERY", "E3_2024_ETF_HALVING", "E4_2025_2026_INSTITUTIONAL", "FULL_4Y_TOTAL"):
            blk = results_4y[ep][venue_key]
            if not blk.get("available"):
                continue
            d3 = blk["default_v3"]
            p4 = blk["tuned_p4"]
            lines.append(
                f"| `{ep}` | {p4['v1_base_net_pnl_vst']:+.1f} | {p4['v1_base_pf']:.2f} | {p4['v1_cum_max_dd_vst']:.1f} | "
                f"{d3['v3_total_pnl_vst']:+.1f} | **{p4['v3_total_pnl_vst']:+.1f}** | **{p4['v3_pf']:.2f}** | "
                f"{p4['v3_max_dd_vst']:.1f} | {p4['max_dd_change_vs_v1_pct']:+.1f}% | "
                f"{p4['n_long_cycles']}/{p4['long_pnl_vst']:+.1f} | {p4['n_short_cycles']}/{p4['short_pnl_vst']:+.1f} | "
                f"{p4['n_tp_exits']}/{p4['n_sl_exits']}/{p4['n_ttl_exits']} |"
            )
        lines.append("")

    if res_360d is not None:
        lines.extend([
            "## 355d Native 1m BingX Archive (`data/arena_360d_5pairs`)",
            "| Venue | v1 PnL | v1 PF | v1 CumDD | Def v3 PnL | P4 v3 PnL | P4 PF | P4 CumDD | DD% vs v1 | LONG/SHORT Cycles |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for venue_key, venue_label in (("BINGX_VST_28bps", "VST 28 bps"), ("BINGX_MAINNET_1_4bps", "Mainnet 1.4 bps")):
            d3 = res_360d[venue_key]["default_v3"]
            p4 = res_360d[venue_key]["tuned_p4"]
            lines.append(
                f"| `{venue_label}` | {p4['v1_base_net_pnl_vst']:+.1f} | {p4['v1_base_pf']:.2f} | {p4['v1_cum_max_dd_vst']:.1f} | "
                f"{d3['v3_total_pnl_vst']:+.1f} | **{p4['v3_total_pnl_vst']:+.1f}** | **{p4['v3_pf']:.2f}** | "
                f"{p4['v3_max_dd_vst']:.1f} | {p4['max_dd_change_vs_v1_pct']:+.1f}% | "
                f"{p4['n_long_cycles']}/{p4['n_short_cycles']} |"
            )
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "xrp_4y_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "xrp_4y_audit.md").write_text(md_text, encoding="utf-8")
    report["md_text"] = md_text
    report["md_path"] = str(out / "xrp_4y_audit.md")
    report["json_path"] = str(out / "xrp_4y_audit.json")
    return report


V31_PRESETS: dict[str, dict[str, Any]] = {
    "P4_baseline": dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=130.0, tp_step_mult=1.05, hard_sl_bps=420.0, max_levels=3, cooldown_after_sl_min=120),
    "V31_SoftStop_SL320": dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=130.0, tp_step_mult=1.05, hard_sl_bps=320.0, max_levels=3, cooldown_after_sl_min=180),
    "V31_WideTP_TP160_SL360": dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=160.0, tp_step_mult=1.05, hard_sl_bps=360.0, max_levels=3, cooldown_after_sl_min=120),
    "V31_SoftDerisk_50pct": dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=130.0, tp_step_mult=1.05, hard_sl_bps=380.0, max_levels=3, cooldown_after_sl_min=120, soft_derisk_bps=220.0, soft_derisk_frac=0.50),
    "V31_CompactCap_2Lvl": dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=145.0, tp_step_mult=1.05, hard_sl_bps=340.0, max_levels=2, cooldown_after_sl_min=120),
}


def _simulate_v3_soft_derisk_bars(
    ts: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    regs: np.ndarray,
    *,
    atr_bps: np.ndarray,
    bar_minutes: int = 1,
    funding_ts: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    spread_bps: float = 28.0,
    base_margin_vst: float = 100.0,
    leverage: float = 10.0,
    step_atr_mult: float = 1.05,
    step_spread_mult: float = 2.2,
    tp_min_bps: float = 130.0,
    tp_step_mult: float = 1.05,
    hard_sl_bps: float = 380.0,
    max_levels: int = 3,
    cooldown_after_sl_min: int = 120,
    cycle_ttl_minutes: int = 2880,
    soft_derisk_bps: float = 220.0,
    soft_derisk_frac: float = 0.50,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """DynDCA v3 simulator with soft de-risk trim (50% reduceOnly cut at -220 bps adverse move)."""
    import math as _math

    n = len(c)
    if n < 10:
        return {"available": False, "v3_total_pnl_vst": 0.0, "v3_pf": 0.0, "v3_max_dd_vst": 0.0, "v3_calmar": 0.0, "n_cycles": 0}
    b_min = max(1, int(bar_minutes))
    bar_ms = b_min * 60_000
    ttl_bars = max(1, int(_math.ceil(cycle_ttl_minutes / b_min)))
    cd_bars = max(0, int(_math.ceil(cooldown_after_sl_min / b_min)))
    weights = (1.0, 1.25, 1.50)[:max(1, min(3, int(max_levels)))]
    base_not = float(base_margin_vst) * float(leverage)
    f_ts = np.asarray(funding_ts, dtype=np.int64) if (funding_ts is not None and len(funding_ts) > 0) else np.zeros(0, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64) if (funding_rate is not None and len(funding_rate) > 0) else np.zeros(0, dtype=np.float64)
    f_idx = int(np.searchsorted(f_ts, int(ts[0]), side="right")) if f_ts.size else 0

    total_pnl = gross_wins = gross_losses = equity = peak_eq = max_dd = 0.0
    n_cycles = n_sl = n_soft = 0
    side = 0
    qty = avg_px = anchor_px = step_bps = cycle_fees = cycle_funding = cycle_realized = 0.0
    next_level = cycle_start_i = 0
    l1_fill_i = sl_cd_i = -1
    soft_done = False

    for i in range(n):
        t_cur = int(ts[i])
        if f_ts.size and f_idx < f_ts.size and f_ts[f_idx] <= t_cur + bar_ms:
            while f_idx < f_ts.size and f_ts[f_idx] <= t_cur + bar_ms:
                if side != 0 and qty > 0.0:
                    cycle_funding += float(side) * qty * float(c[i]) * float(f_r[f_idx])
                f_idx += 1

        reg = str(regs[i]).upper()
        if side == 0:
            if i < sl_cd_i or reg == "VOL_SHOCK":
                continue
            side = -1 if reg == "TREND_DOWN" else 1
            anchor_px = float(c[i])
            step_bps = max(step_atr_mult * float(atr_bps[i]), step_spread_mult * float(spread_bps))
            next_level = 0
            qty = avg_px = cycle_fees = cycle_funding = cycle_realized = 0.0
            cycle_start_i = i
            l1_fill_i = -1
            soft_done = False

        while next_level < len(weights) and not soft_done:
            lvl_px = anchor_px * (1.0 - float(side) * next_level * step_bps / 10_000.0)
            if (l[i] <= lvl_px) if side == 1 else (h[i] >= lvl_px):
                add_not = base_not * weights[next_level]
                add_q = add_not / max(lvl_px, 1e-12)
                avg_px = (qty * avg_px + add_q * lvl_px) / max(qty + add_q, 1e-12)
                qty += add_q
                cycle_fees += add_not * (maker_fee_bps / 10_000.0)
                if next_level == 0:
                    l1_fill_i = i
                next_level += 1
            else:
                break

        if qty <= 0.0:
            continue

        adv_px = float(l[i]) if side == 1 else float(h[i])
        upnl_adv = float(side) * qty * (adv_px - avg_px) + cycle_realized - cycle_fees - cycle_funding
        if peak_eq - (equity + upnl_adv) > max_dd:
            max_dd = peak_eq - (equity + upnl_adv)

        # Soft de-risk 50% reduceOnly trim at -soft_derisk_bps before hard SL
        if (not soft_done) and i > l1_fill_i:
            sdr_px = avg_px * (1.0 - float(side) * soft_derisk_bps / 10_000.0)
            sdr_hit = (l[i] <= sdr_px) if side == 1 else (h[i] >= sdr_px)
            if sdr_hit:
                cut_q = qty * soft_derisk_frac
                ex_fee = cut_q * sdr_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
                cut_pnl = float(side) * cut_q * (sdr_px - avg_px) - ex_fee
                cycle_realized += cut_pnl
                qty -= cut_q
                cycle_fees *= (1.0 - soft_derisk_frac)
                cycle_funding *= (1.0 - soft_derisk_frac)
                soft_done = True
                n_soft += 1

        tp_bps = max(tp_min_bps, tp_step_mult * step_bps)
        tp_px = avg_px * (1.0 + float(side) * tp_bps / 10_000.0)
        sl_px = avg_px * (1.0 - float(side) * hard_sl_bps / 10_000.0)
        sl_hit = (l[i] <= sl_px) if side == 1 else (h[i] >= sl_px)
        tp_hit = (i > l1_fill_i) and ((h[i] >= tp_px) if side == 1 else (l[i] <= tp_px))
        ttl_hit = (i - cycle_start_i) >= ttl_bars

        closed = False
        was_sl = False
        realized = 0.0
        if sl_hit:
            ex_fee = qty * sl_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = cycle_realized + float(side) * qty * (sl_px - avg_px) - cycle_fees - ex_fee - cycle_funding
            closed = True
            was_sl = True
            n_sl += 1
        elif tp_hit:
            ex_fee = qty * tp_px * (maker_fee_bps / 10_000.0)
            realized = cycle_realized + float(side) * qty * (tp_px - avg_px) - cycle_fees - ex_fee - cycle_funding
            closed = True
        elif ttl_hit or i == n - 1:
            ex_px = float(c[i])
            ex_fee = qty * ex_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = cycle_realized + float(side) * qty * (ex_px - avg_px) - cycle_fees - ex_fee - cycle_funding
            closed = True

        if closed:
            n_cycles += 1
            total_pnl += realized
            if realized >= 0.0:
                gross_wins += realized
            else:
                gross_losses += abs(realized)
            equity += realized
            if equity > peak_eq:
                peak_eq = equity
            max_dd = max(max_dd, peak_eq - equity)
            if was_sl and cd_bars > 0:
                sl_cd_i = i + cd_bars
            side = 0
            qty = 0.0

    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else (10.0 if gross_wins > 0 else 0.0)
    calmar = (total_pnl / max(max_dd, 1e-6)) if total_pnl != 0.0 else 0.0
    return {
        "available": True,
        "spread_bps": float(spread_bps),
        "n_cycles": int(n_cycles),
        "n_sl_exits": int(n_sl),
        "n_soft_derisk": int(n_soft),
        "v3_total_pnl_vst": round(total_pnl, 2),
        "v3_pf": round(pf, 3),
        "v3_max_dd_vst": round(max_dd, 2),
        "v3_calmar": round(calmar, 3),
    }


def _eval_preset_1m(t, h, l, c, r, a, sp, params):
    if "soft_derisk_bps" in params:
        return _simulate_v3_soft_derisk_bars(
            t, h, l, c, r, atr_bps=a, bar_minutes=1, spread_bps=sp,
            step_atr_mult=params["step_atr_mult"], step_spread_mult=params["step_spread_mult"],
            tp_min_bps=params["tp_min_bps"], tp_step_mult=params["tp_step_mult"],
            hard_sl_bps=params["hard_sl_bps"], max_levels=params["max_levels"],
            cooldown_after_sl_min=params["cooldown_after_sl_min"],
            soft_derisk_bps=params["soft_derisk_bps"], soft_derisk_frac=params["soft_derisk_frac"],
        )
    return simulate_xrp_dyndca_grid_1m_v3(t, h, l, c, r, atr_15m_bps_1m=a, spread_bps=sp, **params)


def _eval_preset_bar(t, h, l, c, r, a, f_ts, f_r, sp, params):
    if "soft_derisk_bps" in params:
        return _simulate_v3_soft_derisk_bars(
            t, h, l, c, r, atr_bps=a, bar_minutes=60, funding_ts=f_ts, funding_rate=f_r, spread_bps=sp,
            step_atr_mult=params["step_atr_mult"], step_spread_mult=params["step_spread_mult"],
            tp_min_bps=params["tp_min_bps"], tp_step_mult=params["tp_step_mult"],
            hard_sl_bps=params["hard_sl_bps"], max_levels=params["max_levels"],
            cooldown_after_sl_min=params["cooldown_after_sl_min"],
            soft_derisk_bps=params["soft_derisk_bps"], soft_derisk_frac=params["soft_derisk_frac"],
        )
    return simulate_xrp_dyndca_grid_bar_v3(
        t, h, l, c, r, bar_minutes=60, atr_bps_bar=a, funding_ts=f_ts, funding_rate=f_r, spread_bps=sp, **params
    )


def run_v31_calibration_audit(
    *,
    cycle_4y_dir: Path | str,
    arena_360d_dir: Path | str,
    out_dir: Path | str,
) -> dict[str, Any]:
    """Strict DEV_65PCT -> BLIND_OOS_35PCT + 4Y 1h calibration across 5 pre-registered DynDCA v3 presets."""
    root_4y = Path(cycle_4y_dir)
    root_360 = Path(arena_360d_dir)
    manifest = json.loads((root_360 / "manifest.json").read_text(encoding="utf-8"))
    eval_start = int(manifest["eval_start_ms"])
    dev_end = int(manifest["dev_end_ms"])
    blind_start = int(manifest["blind_start_ms"])
    blind_end = int(manifest["blind_end_ms"])

    df_xrp = _read_first_existing(root_4y, ("XRPUSDT_ohlcv_1h.parquet", "XRPUSDT_linear_1h.parquet"))
    if df_xrp is None or df_xrp.empty:
        raise FileNotFoundError(f"XRPUSDT 1h parquet not found in {root_4y}")
    df_btc = _read_first_existing(root_4y, ("BTCUSDT_ohlcv_1h.parquet", "BTCUSDT_linear_1h.parquet"))
    df_fn = _read_first_existing(root_4y, ("XRPUSDT_funding.parquet", "XRPUSDT_funding_8h.parquet"))
    df_xrp = df_xrp.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    ts1h = df_xrp["ts"].to_numpy(dtype=np.int64)
    h1h = df_xrp["high"].to_numpy(dtype=np.float64)
    l1h = df_xrp["low"].to_numpy(dtype=np.float64)
    c1h = df_xrp["close"].to_numpy(dtype=np.float64)
    regs1h, atr1h = _build_causal_1h_regimes_and_atr(df_xrp, df_btc)
    f_ts = df_fn["ts"].to_numpy(dtype=np.int64) if (df_fn is not None and not df_fn.empty) else np.zeros(0, dtype=np.int64)
    f_r = df_fn["funding_rate"].to_numpy(dtype=np.float64) if (df_fn is not None and not df_fn.empty) else np.zeros(0, dtype=np.float64)

    # Zero-lookahead perturbation proof (+40% future 1h bars past midpoint)
    mid_idx = len(df_xrp) // 2
    df_xrp_p = df_xrp.copy()
    for col in ("open", "high", "low", "close"):
        df_xrp_p.loc[mid_idx + 1 :, col] *= 1.40
    regs_p, atr_p = _build_causal_1h_regimes_and_atr(df_xrp_p, df_btc)
    zero_la_atr = float(np.max(np.abs(atr1h[: mid_idx + 1] - atr_p[: mid_idx + 1])))
    zero_la_reg = 0.0 if bool(np.array_equal(regs1h[: mid_idx + 1], regs_p[: mid_idx + 1])) else 1.0
    zero_la_max = max(zero_la_atr, zero_la_reg)

    store_360 = CausalArenaDatasetStore(root_360, compact_1m_float32=True)
    from tools.run_indicator_arena import _compute_real_xrp_causal_regimes_and_atr

    x_data = _compute_real_xrp_causal_regimes_and_atr(store_360)
    if x_data is None:
        raise RuntimeError(f"Failed to load 355d 1m XRP data from {root_360}")
    t1m, h1m, l1m, c1m, r1m, a1m = x_data
    masks_1m = {
        "DEV_65PCT": (t1m >= eval_start) & (t1m <= dev_end),
        "BLIND_OOS_35PCT": (t1m >= blind_start) & (t1m <= blind_end),
        "FULL_355D": (t1m >= eval_start) & (t1m <= blind_end),
    }

    res_355d: dict[str, dict[str, dict[str, Any]]] = {}
    res_4y: dict[str, dict[str, dict[str, Any]]] = {}
    for vkey, sp in (("BINGX_MAINNET_1_4bps", 1.4), ("BINGX_VST_28bps", 28.0)):
        res_355d[vkey] = {}
        res_4y[vkey] = {}
        for pname, params in V31_PRESETS.items():
            res_355d[vkey][pname] = {
                wname: _eval_preset_1m(t1m[m], h1m[m], l1m[m], c1m[m], r1m[m], a1m[m], sp, params)
                for wname, m in masks_1m.items()
            }
            ep_map = {
                ep: _eval_preset_bar(
                    ts1h[(ts1h >= s) & (ts1h <= e)],
                    h1h[(ts1h >= s) & (ts1h <= e)],
                    l1h[(ts1h >= s) & (ts1h <= e)],
                    c1h[(ts1h >= s) & (ts1h <= e)],
                    regs1h[(ts1h >= s) & (ts1h <= e)],
                    atr1h[(ts1h >= s) & (ts1h <= e)],
                    f_ts, f_r, sp, params,
                )
                for ep, s, e in EPOCHS_4Y
            }
            ep_map["FULL_4Y_TOTAL"] = _eval_preset_bar(ts1h, h1h, l1h, c1h, regs1h, atr1h, f_ts, f_r, sp, params)
            res_4y[vkey][pname] = ep_map

    # Strict DEV_65PCT selection ONLY (Mainnet 1.4 bps)
    pnames = list(V31_PRESETS.keys())
    dev_ranked = sorted(
        pnames,
        key=lambda pn: (
            1 if float(res_355d["BINGX_MAINNET_1_4bps"][pn]["DEV_65PCT"]["v3_total_pnl_vst"]) > 0.0 else 0,
            float(res_355d["BINGX_MAINNET_1_4bps"][pn]["DEV_65PCT"]["v3_calmar"]),
            float(res_355d["BINGX_MAINNET_1_4bps"][pn]["DEV_65PCT"]["v3_pf"]),
            float(res_355d["BINGX_MAINNET_1_4bps"][pn]["DEV_65PCT"]["v3_total_pnl_vst"]),
        ),
        reverse=True,
    )
    dev_best = dev_ranked[0]
    p4_dev = res_355d["BINGX_MAINNET_1_4bps"]["P4_baseline"]["DEV_65PCT"]
    p4_oos = res_355d["BINGX_MAINNET_1_4bps"]["P4_baseline"]["BLIND_OOS_35PCT"]
    b_dev = res_355d["BINGX_MAINNET_1_4bps"][dev_best]["DEV_65PCT"]
    b_oos = res_355d["BINGX_MAINNET_1_4bps"][dev_best]["BLIND_OOS_35PCT"]
    b_4y = res_4y["BINGX_MAINNET_1_4bps"][dev_best]["FULL_4Y_TOTAL"]

    promote = (
        dev_best != "P4_baseline"
        and zero_la_max == 0.0
        and float(b_dev["v3_total_pnl_vst"]) > float(p4_dev["v3_total_pnl_vst"])
        and float(b_oos["v3_total_pnl_vst"]) > float(p4_oos["v3_total_pnl_vst"])
        and float(b_oos["v3_max_dd_vst"]) < float(p4_oos["v3_max_dd_vst"])
        and float(b_4y["v3_total_pnl_vst"]) > 0.0
        and float(b_4y["v3_pf"]) >= 1.20
    )
    selected_default = dev_best if promote else "P4_baseline"

    report: dict[str, Any] = {
        "schema": "QE_XRP_DYNDCA_V31_CALIBRATION_AUDIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "selected_default_preset": selected_default,
        "dev_best_candidate": dev_best,
        "promoted_over_p4": promote,
        "dev_ranking": dev_ranked,
        "zero_lookahead_max_diff": zero_la_max,
        "zero_lookahead_atr_diff": zero_la_atr,
        "zero_lookahead_regime_diff": zero_la_reg,
        "native_355d_1m": res_355d,
        "cycle_4y_1h": res_4y,
    }

    lines = [
        "# XRPUSDT DynDCA v3 / v3.1 — Strict DEV→BLIND Calibration Audit",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **DEV Best Candidate (`DEV_65PCT` Mainnet 1.4 bps):** `{dev_best}`",
        f"- **Promoted Over `P4_baseline`:** `{promote}`",
        f"- **Selected Default Preset:** **`{selected_default}`**",
        f"- **Zero-Lookahead Max Diff (+40% future bars):** `{zero_la_max:.2e}`",
        f"- **DEV Ranking:** `{' > '.join(dev_ranked)}`",
        "",
    ]
    for vkey, vlabel in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        lines.extend([
            f"## {vlabel} — 355d Native 1m (`DEV_65PCT / BLIND_OOS_35PCT / FULL_355D`)",
            "| Preset | DEV PnL (PF/DD) | BLIND OOS PnL (PF/DD) | FULL Net PnL | FULL PF | FULL MaxDD | Cycles | SL |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pn in pnames:
            d = res_355d[vkey][pn]["DEV_65PCT"]
            o = res_355d[vkey][pn]["BLIND_OOS_35PCT"]
            f = res_355d[vkey][pn]["FULL_355D"]
            lines.append(
                f"| `{pn}` | {d['v3_total_pnl_vst']:+.1f} (`{d['v3_pf']:.2f}`/`{d['v3_max_dd_vst']:.0f}`) | "
                f"{o['v3_total_pnl_vst']:+.1f} (`{o['v3_pf']:.2f}`/`{o['v3_max_dd_vst']:.0f}`) | "
                f"**{f['v3_total_pnl_vst']:+.1f}** | **{f['v3_pf']:.3f}** | {f['v3_max_dd_vst']:.1f} | "
                f"{f['n_cycles']} | {f['n_sl_exits']} |"
            )
        lines.extend([
            "",
            f"## {vlabel} — 4-Year Multi-Cycle 1h (`FULL_4Y_TOTAL`, 2022–2026 + Funding)",
            "| Preset | E1 2022 | E2 2023 | E3 2024 | E4 2025-26 | FULL 4Y PnL | PF | MaxDD | Cycles |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pn in pnames:
            ep = res_4y[vkey][pn]
            tot = ep["FULL_4Y_TOTAL"]
            lines.append(
                f"| `{pn}` | {ep['E1_2022_BEAR']['v3_total_pnl_vst']:+.1f} | {ep['E2_2023_RECOVERY']['v3_total_pnl_vst']:+.1f} | "
                f"{ep['E3_2024_ETF_HALVING']['v3_total_pnl_vst']:+.1f} | {ep['E4_2025_2026_INSTITUTIONAL']['v3_total_pnl_vst']:+.1f} | "
                f"**{tot['v3_total_pnl_vst']:+.1f}** | **{tot['v3_pf']:.3f}** | {tot['v3_max_dd_vst']:.1f} | {tot['n_cycles']} |"
            )
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "XRP_DYNDCA_V31_AUDIT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "XRP_DYNDCA_V31_AUDIT.md").write_text(md_text, encoding="utf-8")
    report["md_text"] = md_text
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only 4-Year & 355d XRPUSDT DynDCA v3/v3.1 Audit")
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--arena-360d-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("/dev/shm/quantumedge/arena_v3/xrp_4y_audit"))
    p.add_argument("--eval-v31-grid", action="store_true", help="Run strict DEV->BLIND v3.1 5-preset calibration matrix")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.eval_v31_grid:
        if args.arena_360d_dir is None:
            raise SystemExit("--eval-v31-grid requires --arena-360d-dir")
        rep = run_v31_calibration_audit(
            cycle_4y_dir=args.cycle_4y_dir,
            arena_360d_dir=args.arena_360d_dir,
            out_dir=args.out_dir,
        )
        print(f"SELECTED_DEFAULT_PRESET={rep['selected_default_preset']}")
        print(f"ZERO_LOOKAHEAD_MAX_DIFF={rep['zero_lookahead_max_diff']:.2e}")
        return 0
    rep = run_xrp_4y_audit(
        cycle_4y_dir=args.cycle_4y_dir,
        arena_360d_dir=args.arena_360d_dir,
        out_dir=args.out_dir,
    )
    print(rep["md_text"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
