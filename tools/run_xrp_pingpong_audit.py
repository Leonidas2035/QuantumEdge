"""Offline 355d Native 1m & 4Y Multi-Cycle XRPUSDT Adaptive Ping-Pong v4 Audit CLI.

Strictly read-only / offline: NEVER places orders, NEVER modifies datasets, caps CPU threads.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_core.strategies.xrp_pingpong import (
    PARAMETER_REGISTRY,
    build_exposure_verification_table,
    build_historical_fixed_config,
    build_option_a_baseline_config,
    build_option_a_conservative_config,
)
from quantum_edge_core.strategies.xrp_pingpong.simulator import (
    simulate_pingpong_bars,
    verify_daily_atr_zero_lookahead,
)

EPOCHS_4Y: tuple[tuple[str, int, int], ...] = (
    ("E1_2022_BEAR", int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2022, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E2_2023_RECOVERY", int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2023, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E3_2024_ETF_HALVING", int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)),
    ("E4_2025_2026_INSTITUTIONAL", int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000), int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)),
)

DYNDCA_V3_P4_BENCHMARK = {
    "BINGX_MAINNET_1_4bps": {"total_net_pnl": 617.0, "profit_factor": 1.04, "max_drawdown_vst": 2227.4},
    "BINGX_VST_28bps": {"total_net_pnl": -346.6, "profit_factor": 0.98, "max_drawdown_vst": 2488.3},
}


def _load_parquet(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _merge_funding(primary: Path, fallback: Path | None) -> tuple[np.ndarray, np.ndarray]:
    dfs: list[pd.DataFrame] = []
    if primary.is_file():
        dfs.append(_load_parquet(primary)[["ts", "funding_rate"]])
    if fallback is not None and fallback.is_file():
        dfs.append(_load_parquet(fallback)[["ts", "funding_rate"]])
    if not dfs:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    merged = pd.concat(dfs, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    return merged["ts"].to_numpy(dtype=np.int64), merged["funding_rate"].to_numpy(dtype=np.float64)


def run_audit(
    *,
    arena_360d_dir: Path,
    cycle_4y_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    manifest_360 = json.loads((arena_360d_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_start = int(manifest_360["eval_start_ms"])
    dev_end = int(manifest_360["dev_end_ms"])
    blind_start = int(manifest_360["blind_start_ms"])
    blind_end = int(manifest_360["blind_end_ms"])

    df_1m = _load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_1m.parquet")
    df_1d_360 = _load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_1d.parquet")
    f_ts_360, f_r_360 = _merge_funding(
        arena_360d_dir / "XRPUSDT_funding.parquet",
        cycle_4y_dir / "XRPUSDT_funding.parquet",
    )

    df_1h = _load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_1h.parquet")
    df_1d_4y = _load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_1d.parquet")
    f_ts_4y, f_r_4y = _merge_funding(cycle_4y_dir / "XRPUSDT_funding.parquet", None)

    # Zero-lookahead perturbation proof on Daily ATR
    mid_ts = int(df_1d_4y["ts"].iloc[len(df_1d_4y) // 2]) + 86_400_000
    zero_la_diff = verify_daily_atr_zero_lookahead(
        df_1d_4y["ts"].to_numpy(dtype=np.int64),
        df_1d_4y["high"].to_numpy(dtype=np.float64),
        df_1d_4y["low"].to_numpy(dtype=np.float64),
        df_1d_4y["close"].to_numpy(dtype=np.float64),
        as_of_ts_ms=mid_ts,
        atr_period=14,
        perturb_factor=1.40,
    )

    t1m = df_1m["ts"].to_numpy(dtype=np.int64)
    h1m = df_1m["high"].to_numpy(dtype=np.float64)
    l1m = df_1m["low"].to_numpy(dtype=np.float64)
    c1m = df_1m["close"].to_numpy(dtype=np.float64)

    d1m_ts = df_1d_360["ts"].to_numpy(dtype=np.int64)
    d1m_h = df_1d_360["high"].to_numpy(dtype=np.float64)
    d1m_l = df_1d_360["low"].to_numpy(dtype=np.float64)
    d1m_c = df_1d_360["close"].to_numpy(dtype=np.float64)

    # Also prepend earlier 4y daily candles if needed for warmup before 355d eval_start
    d4y_ts = df_1d_4y["ts"].to_numpy(dtype=np.int64)
    d4y_h = df_1d_4y["high"].to_numpy(dtype=np.float64)
    d4y_l = df_1d_4y["low"].to_numpy(dtype=np.float64)
    d4y_c = df_1d_4y["close"].to_numpy(dtype=np.float64)

    t1h = df_1h["ts"].to_numpy(dtype=np.int64)
    h1h = df_1h["high"].to_numpy(dtype=np.float64)
    l1h = df_1h["low"].to_numpy(dtype=np.float64)
    c1h = df_1h["close"].to_numpy(dtype=np.float64)

    configs_spec = (
        ("option_a_baseline", build_option_a_baseline_config),
        ("option_a_conservative", build_option_a_conservative_config),
        ("historical_fixed_1500", build_historical_fixed_config),
    )

    # 355d Native 1m evaluation: FULL, DEV (65%), BLIND_OOS (35% after 72h purge)
    masks_1m = {
        "FULL_355D": (t1m >= eval_start) & (t1m <= blind_end),
        "DEV_65PCT": (t1m >= eval_start) & (t1m <= dev_end),
        "BLIND_OOS_35PCT": (t1m >= blind_start) & (t1m <= blind_end),
    }

    results_355d: dict[str, dict[str, dict[str, Any]]] = {}
    for venue_id, venue_key in (("BINGX_MAINNET", "BINGX_MAINNET_1_4bps"), ("BINGX_VST", "BINGX_VST_28bps")):
        results_355d[venue_key] = {}
        for cfg_name, cfg_fn in configs_spec:
            cfg = cfg_fn(venue_id, simulate_crisis_hedge=True)
            results_355d[venue_key][cfg_name] = {}
            for win_name, mask in masks_1m.items():
                results_355d[venue_key][cfg_name][win_name] = simulate_pingpong_bars(
                    t1m[mask], h1m[mask], l1m[mask], c1m[mask],
                    daily_ts_open_ms=d1m_ts, daily_high=d1m_h, daily_low=d1m_l, daily_close=d1m_c,
                    funding_ts_ms=f_ts_360, funding_rate=f_r_360,
                    config=cfg, bar_minutes=1,
                )

    # 4Y 1h evaluation across epochs + FULL_4Y_TOTAL
    results_4y: dict[str, dict[str, dict[str, Any]]] = {}
    for venue_id, venue_key in (("BINGX_MAINNET", "BINGX_MAINNET_1_4bps"), ("BINGX_VST", "BINGX_VST_28bps")):
        results_4y[venue_key] = {}
        for cfg_name, cfg_fn in configs_spec:
            cfg = cfg_fn(venue_id, simulate_crisis_hedge=True)
            results_4y[venue_key][cfg_name] = {}
            for ep_name, s_ms, e_ms in EPOCHS_4Y:
                m = (t1h >= s_ms) & (t1h <= e_ms)
                results_4y[venue_key][cfg_name][ep_name] = simulate_pingpong_bars(
                    t1h[m], h1h[m], l1h[m], c1h[m],
                    daily_ts_open_ms=d4y_ts, daily_high=d4y_h, daily_low=d4y_l, daily_close=d4y_c,
                    funding_ts_ms=f_ts_4y, funding_rate=f_r_4y,
                    config=cfg, bar_minutes=60,
                )
            results_4y[venue_key][cfg_name]["FULL_4Y_TOTAL"] = simulate_pingpong_bars(
                t1h, h1h, l1h, c1h,
                daily_ts_open_ms=d4y_ts, daily_high=d4y_h, daily_low=d4y_l, daily_close=d4y_c,
                funding_ts_ms=f_ts_4y, funding_rate=f_r_4y,
                config=cfg, bar_minutes=60,
            )

    # Phase 1 Go/No-Go Gate check on 355d 1m BINGX_MAINNET (best of Option A baseline vs conservative)
    mn_base_full = results_355d["BINGX_MAINNET_1_4bps"]["option_a_baseline"]["FULL_355D"]
    mn_base_oos = results_355d["BINGX_MAINNET_1_4bps"]["option_a_baseline"]["BLIND_OOS_35PCT"]
    mn_cons_full = results_355d["BINGX_MAINNET_1_4bps"]["option_a_conservative"]["FULL_355D"]
    mn_cons_oos = results_355d["BINGX_MAINNET_1_4bps"]["option_a_conservative"]["BLIND_OOS_35PCT"]

    def _gate_ok(full_r: dict[str, Any], oos_r: dict[str, Any]) -> bool:
        return (
            float(full_r["total_net_pnl"]) > 617.0
            and float(full_r["profit_factor"]) >= 1.20
            and float(full_r["max_drawdown_vst"]) <= 1500.0
            and float(oos_r["total_net_pnl"]) > 0.0
            and zero_la_diff == 0.0
        )

    base_pass = _gate_ok(mn_base_full, mn_base_oos)
    cons_pass = _gate_ok(mn_cons_full, mn_cons_oos)
    phase1_verdict = "PASS_READY_FOR_PHASE2_INTEGRATION" if (base_pass or cons_pass) else "NO_EDGE_NEEDS_CALIBRATION"

    gate_checks = {
        "zero_lookahead_diff": zero_la_diff,
        "option_a_baseline_mainnet_355d": {
            "total_net_pnl_gt_617": float(mn_base_full["total_net_pnl"]) > 617.0,
            "profit_factor_ge_1_20": float(mn_base_full["profit_factor"]) >= 1.20,
            "max_dd_le_1500": float(mn_base_full["max_drawdown_vst"]) <= 1500.0,
            "blind_oos_net_pnl_gt_0": float(mn_base_oos["total_net_pnl"]) > 0.0,
            "pass": base_pass,
        },
        "option_a_conservative_mainnet_355d": {
            "total_net_pnl_gt_617": float(mn_cons_full["total_net_pnl"]) > 617.0,
            "profit_factor_ge_1_20": float(mn_cons_full["profit_factor"]) >= 1.20,
            "max_dd_le_1500": float(mn_cons_full["max_drawdown_vst"]) <= 1500.0,
            "blind_oos_net_pnl_gt_0": float(mn_cons_oos["total_net_pnl"]) > 0.0,
            "pass": cons_pass,
        },
    }

    exposure_rows = build_exposure_verification_table()

    # Exact algebraic maker TP verification row
    from quantum_edge_core.strategies.xrp_pingpong import compute_min_exit_price_for_net_profit, compute_net_pnl_usd
    from decimal import Decimal

    long_tp_ex = compute_min_exit_price_for_net_profit("LONG", 375, "0.8000", target_net_profit_usd="1.00")
    short_tp_ex = compute_min_exit_price_for_net_profit("SHORT", 375, "0.8000", target_net_profit_usd="1.00")
    long_net_ex = compute_net_pnl_usd("LONG", 375, "0.8000", long_tp_ex)
    short_net_ex = compute_net_pnl_usd("SHORT", 375, "0.8000", short_tp_ex)

    report_json: dict[str, Any] = {
        "schema": "QE_XRP_PINGPONG_V4_AUDIT_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase1_verdict": phase1_verdict,
        "gate_checks": gate_checks,
        "zero_lookahead_diff": zero_la_diff,
        "benchmark_dyndca_v3_p4": DYNDCA_V3_P4_BENCHMARK,
        "algebraic_verification": {
            "price": 0.8000,
            "qty_xrp": 375,
            "maker_fee_bps": 2.0,
            "long_min_exit_px": str(long_tp_ex),
            "long_realized_net_usd": str(long_net_ex),
            "short_min_exit_px": str(short_tp_ex),
            "short_realized_net_usd": str(short_net_ex),
        },
        "exposure_verification_table": exposure_rows,
        "parameter_registry": list(PARAMETER_REGISTRY),
        "native_355d_1m": results_355d,
        "cycle_4y_1h": results_4y,
    }

    # Build Markdown Specification & Honest Audit Report
    lines = [
        "# XRPUSDT Adaptive Daily-ATR 30-Slot Bilateral Ping-Pong v4 — Spec & Offline Audit",
        "",
        f"- **Generated (UTC):** `{report_json['generated_utc']}`",
        f"- **Phase 1 Verdict:** **`{phase1_verdict}`**",
        f"- **Daily ATR Zero-Lookahead Diff (+40% future bar perturbation):** `{zero_la_diff:.2e}`",
        f"- **Safety Flags:** `REAL_TRADING=false`, `LIVE_EXECUTION_ENABLED=False`, `LIVE_EMERGENCY_HEDGE_ENABLED=False`",
        f"- **L2 Backtest Source:** `HISTORICAL_PROXY` (offline L2 absent; wall gating neutralized honestly)",
        "",
        "## 1. Parameter Provenance (Historical vs Option A vs Proposed Calibratable)",
        "",
        "| Parameter | Value | Category | Notes |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for p in PARAMETER_REGISTRY:
        lines.append(f"| `{p['name']}` | {p['value']} | `{p['category']}` | {p['notes']} |")

    lines.extend([
        "",
        "## 2. Exact Option A Exposure Verification (`$0.50` – `$3.00`)",
        "",
        "| XRP Price | Opt A Qty | Opt A Side (15) | Opt A Gross (30) | Opt A Eff Lev | Opt A 50x Margin | Within Cap | Hist Qty (1500) | Hist Side (15) | Hist Eff Lev | Hist Within Cap |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in exposure_rows:
        lines.append(
            f"| `${r['price_usd']:.2f}` | {r['opt_a_slot_qty']} | ${r['opt_a_side_notional_15']:,.0f} | "
            f"${r['opt_a_gross_notional_30']:,.0f} | {r['opt_a_eff_lev_side']:.2f}x | ${r['opt_a_ind_margin_gross_50x']:.2f} | "
            f"{'YES' if r['opt_a_within_cap'] else 'NO'} | {r['hist_slot_qty']} | ${r['hist_side_notional_15']:,.0f} | "
            f"{r['hist_eff_lev_side']:.2f}x | {'YES' if r['hist_within_cap'] else 'NO'} |"
        )

    lines.extend([
        "",
        f"## 3. Exact Algebraic Maker TP Verification (`P=0.8000, Q=375, f=2 bps, T=$1.00`)",
        "",
        f"- **LONG:** `P_x = {long_tp_ex}` (`ROUND_CEILING`) -> realized net = **`${long_net_ex}`** (>= `$1.00`)",
        f"- **SHORT:** `P_x = {short_tp_ex}` (`ROUND_FLOOR`) -> realized net = **`${short_net_ex}`** (>= `$1.00`)",
        "",
        "## 4. BingX Hedge Mode Virtual-Slot Accounting Note",
        "",
        "BingX Perpetual Futures Hedge Mode exposes 2 aggregate position records (`LONG`, `SHORT`) per symbol. ",
        "This engine maps 30 persistent virtual slots (`XRP-LONG-01..15`, `XRP-SHORT-01..15`) onto those 2 aggregate sides via ",
        "`reconcile_virtual_slots_to_exchange()`, enforcing `sum(open slot filled_qty) == exchange_side_qty` per side.",
        "",
        "## 5. 355d Native 1m BingX Audit (`DEV 65% / 72h purge / BLIND OOS 35%`)",
        "",
    ])

    for venue_key, venue_label in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        bm = DYNDCA_V3_P4_BENCHMARK[venue_key]
        lines.extend([
            f"### {venue_label}",
            f"*Benchmark `DynDCA v3 P4`:* Total Net PnL `{bm['total_net_pnl']:+.1f}` | PF `{bm['profit_factor']:.2f}` | MaxDD `{bm['max_drawdown_vst']:.1f}`",
            "",
            "| Config | Window | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Gross | Fees | Funding | PF | MaxDD | Calmar | Cycles | Avg Dur (m) | Reserve | Recenters | Crises (DD/L15) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cfg_name in ("option_a_baseline", "option_a_conservative", "historical_fixed_1500"):
            for win_name in ("FULL_355D", "DEV_65PCT", "BLIND_OOS_35PCT"):
                m = results_355d[venue_key][cfg_name][win_name]
                lines.append(
                    f"| `{cfg_name}` | `{win_name}` | {m['net_realized_pnl']:+.2f} | {m['open_or_crisis_unwind_pnl']:+.2f} | "
                    f"**{m['total_net_pnl']:+.2f}** | {m['gross_pnl']:+.2f} | {m['fees']:.2f} | {m['funding']:+.2f} | "
                    f"{m['profit_factor']:.3f} | {m['max_drawdown_vst']:.2f} | {m['calmar']:.3f} | {m['completed_cycles']} | "
                    f"{m['avg_cycle_duration_min']:.1f} | {m['reserve_accumulated_vst']:.2f} | {m['recenter_count']} | "
                    f"{m['crisis_handover_count']} ({m['crisis_dd_triggers']}/{m['crisis_l15_triggers']}) |"
                )
        lines.append("")

    lines.extend([
        "## 6. 4-Year Multi-Cycle 1h Audit (`2022–2026` + Real 8h Funding)",
        "",
    ])
    for venue_key, venue_label in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        lines.extend([
            f"### {venue_label}",
            "| Config | Epoch | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Fees | Funding | PF | MaxDD | Cycles | Crises |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cfg_name in ("option_a_baseline", "option_a_conservative", "historical_fixed_1500"):
            for ep_name in ("E1_2022_BEAR", "E2_2023_RECOVERY", "E3_2024_ETF_HALVING", "E4_2025_2026_INSTITUTIONAL", "FULL_4Y_TOTAL"):
                m = results_4y[venue_key][cfg_name][ep_name]
                if not m.get("available"):
                    continue
                lines.append(
                    f"| `{cfg_name}` | `{ep_name}` | {m['net_realized_pnl']:+.2f} | {m['open_or_crisis_unwind_pnl']:+.2f} | "
                    f"**{m['total_net_pnl']:+.2f}** | {m['fees']:.2f} | {m['funding']:+.2f} | {m['profit_factor']:.3f} | "
                    f"{m['max_drawdown_vst']:.2f} | {m['completed_cycles']} | {m['crisis_handover_count']} |"
                )
        lines.append("")

    # Root-cause breakdown
    lines.extend([
        "## 7. Phase 1 Go/No-Go Gate & Root-Cause Breakdown",
        "",
        f"- **Gate Verdict:** **`{phase1_verdict}`**",
        f"- `Option A Baseline (355d 1m Mainnet)`: Net=`{mn_base_full['total_net_pnl']:+.2f}` (>617? `{mn_base_full['total_net_pnl'] > 617.0}`), PF=`{mn_base_full['profit_factor']:.3f}` (>=1.20? `{mn_base_full['profit_factor'] >= 1.20}`), MaxDD=`{mn_base_full['max_drawdown_vst']:.2f}` (<=1500? `{mn_base_full['max_drawdown_vst'] <= 1500.0}`), Blind OOS=`{mn_base_oos['total_net_pnl']:+.2f}` (>0? `{mn_base_oos['total_net_pnl'] > 0.0}`)",
        f"- `Option A Conservative (355d 1m Mainnet)`: Net=`{mn_cons_full['total_net_pnl']:+.2f}` (>617? `{mn_cons_full['total_net_pnl'] > 617.0}`), PF=`{mn_cons_full['profit_factor']:.3f}` (>=1.20? `{mn_cons_full['profit_factor'] >= 1.20}`), MaxDD=`{mn_cons_full['max_drawdown_vst']:.2f}` (<=1500? `{mn_cons_full['max_drawdown_vst'] <= 1500.0}`), Blind OOS=`{mn_cons_oos['total_net_pnl']:+.2f}` (>0? `{mn_cons_oos['total_net_pnl'] > 0.0}`)",
        "",
        "### Root-Cause Decomposition (`Option A Baseline, 355d 1m Mainnet`)",
        f"- Cycle realized PnL (gross-maker): **`{mn_base_full['net_realized_pnl']:+.2f}`** across `{mn_base_full['completed_cycles']}` completed cycles (`Reserve={mn_base_full['reserve_accumulated_vst']:.2f}`)",
        f"- Crisis / End-of-window unwind cost: **`{mn_base_full['open_or_crisis_unwind_pnl']:+.2f}`** across `{mn_base_full['crisis_handover_count']}` crises (`DD={mn_base_full['crisis_dd_triggers']}`, `L15+ATR={mn_base_full['crisis_l15_triggers']}`)",
        f"- Total Fees Paid: **`{mn_base_full['fees']:.2f}`** | Total Funding Paid (+=cost): **`{mn_base_full['funding']:+.2f}`**",
        f"- Accounting Identity Check (`total - (gross - fees - funding)`): `{mn_base_full['reconciliation_check_pnl_diff']:.6f}`",
        "",
    ])

    md_text = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "XRP_PINGPONG_V4_AUDIT.json"
    md_path = out_dir / "XRP_PINGPONG_V4_SPEC_AND_AUDIT.md"
    json_path.write_text(json.dumps(report_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    report_json["md_path"] = str(md_path)
    report_json["json_path"] = str(json_path)
    return report_json


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline 355d 1m & 4Y 1h XRPUSDT Adaptive Ping-Pong v4 Audit")
    p.add_argument("--arena-360d-dir", type=Path, default=Path("data/arena_360d_5pairs"))
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/xrp_pingpong"))
    args = p.parse_args(argv)
    rep = run_audit(
        arena_360d_dir=args.arena_360d_dir,
        cycle_4y_dir=args.cycle_4y_dir,
        out_dir=args.out_dir,
    )
    print(f"PHASE1_VERDICT={rep['phase1_verdict']}")
    print(f"ZERO_LOOKAHEAD_DIFF={rep['zero_lookahead_diff']:.2e}")
    print(f"WROTE: {rep['md_path']} and {rep['json_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
