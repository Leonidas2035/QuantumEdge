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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only 4-Year & 355d XRPUSDT DynDCA v3 Audit")
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--arena-360d-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("/dev/shm/quantumedge/arena_v3/xrp_4y_audit"))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_xrp_4y_audit(
        cycle_4y_dir=args.cycle_4y_dir,
        arena_360d_dir=args.arena_360d_dir,
        out_dir=args.out_dir,
    )
    print(rep["md_text"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
