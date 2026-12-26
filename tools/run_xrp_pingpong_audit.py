"""Offline Phase 1.5 Tail-Risk Calibration Audit CLI for XRPUSDT Adaptive Ping-Pong v4.1.

Strict DEV_65PCT winner selection (NO BLIND P-HACKING), evaluated transparently on BLIND_OOS,
FULL_355D (Mainnet 1.4 bps & VST 28 bps), and 4Y 1h (E1..E4 + FULL_4Y_TOTAL).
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
    compute_min_exit_price_for_net_profit,
    compute_net_pnl_usd,
)
from quantum_edge_core.strategies.xrp_pingpong.config import build_phase1b_candidate_configs
from quantum_edge_core.strategies.xrp_pingpong.simulator import (
    simulate_pingpong_bars,
    verify_daily_atr_zero_lookahead,
    verify_htf_regime_zero_lookahead,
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
    return pd.read_parquet(path).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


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


def _ohlcv_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        df["ts"].to_numpy(dtype=np.int64),
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
    )


def run_audit(*, arena_360d_dir: Path, cycle_4y_dir: Path, out_dir: Path) -> dict[str, Any]:
    manifest_360 = json.loads((arena_360d_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_start = int(manifest_360["eval_start_ms"])
    dev_end = int(manifest_360["dev_end_ms"])
    blind_start = int(manifest_360["blind_start_ms"])
    blind_end = int(manifest_360["blind_end_ms"])

    t1m, h1m, l1m, c1m = _ohlcv_arrays(_load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_1m.parquet"))
    d1m_ts, d1m_h, d1m_l, d1m_c = _ohlcv_arrays(_load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_1d.parquet"))
    x4_360 = _ohlcv_arrays(_load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_4h.parquet"))
    b4_360 = _ohlcv_arrays(_load_parquet(arena_360d_dir / "BTCUSDT_ohlcv_4h.parquet"))
    f_ts_360, f_r_360 = _merge_funding(arena_360d_dir / "XRPUSDT_funding.parquet", cycle_4y_dir / "XRPUSDT_funding.parquet")

    t1h, h1h, l1h, c1h = _ohlcv_arrays(_load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_1h.parquet"))
    d4y_ts, d4y_h, d4y_l, d4y_c = _ohlcv_arrays(_load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_1d.parquet"))
    x4_4y = _ohlcv_arrays(_load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_4h.parquet"))
    b4_4y = _ohlcv_arrays(_load_parquet(cycle_4y_dir / "BTCUSDT_ohlcv_4h.parquet"))
    f_ts_4y, f_r_4y = _merge_funding(cycle_4y_dir / "XRPUSDT_funding.parquet", None)

    # Zero-lookahead proofs (Daily ATR + HTF 4h Regime)
    mid_d = int(d4y_ts[len(d4y_ts) // 2]) + 86_400_000
    atr_la_diff = verify_daily_atr_zero_lookahead(d4y_ts, d4y_h, d4y_l, d4y_c, as_of_ts_ms=mid_d, atr_period=14)
    mid_4h = int(x4_4y[0][len(x4_4y[0]) // 2]) + 4 * 3_600_000
    htf_la_diff = verify_htf_regime_zero_lookahead(
        x4_4y[0], x4_4y[1], x4_4y[2], x4_4y[3],
        as_of_ts_ms=mid_4h,
        btc_4h_ts_open_ms=b4_4y[0], btc_4h_high=b4_4y[1], btc_4h_low=b4_4y[2], btc_4h_close=b4_4y[3],
    )
    zero_la_max_diff = max(atr_la_diff, htf_la_diff)

    masks_1m = {
        "DEV_65PCT": (t1m >= eval_start) & (t1m <= dev_end),
        "BLIND_OOS_35PCT": (t1m >= blind_start) & (t1m <= blind_end),
        "FULL_355D": (t1m >= eval_start) & (t1m <= blind_end),
    }

    max_acct_diff = 0.0
    results_355d: dict[str, dict[str, dict[str, Any]]] = {}
    results_4y: dict[str, dict[str, dict[str, Any]]] = {}

    for venue_id, venue_key in (("BINGX_MAINNET", "BINGX_MAINNET_1_4bps"), ("BINGX_VST", "BINGX_VST_28bps")):
        cands = build_phase1b_candidate_configs(venue_id, simulate_crisis_hedge=True)
        results_355d[venue_key] = {}
        results_4y[venue_key] = {}
        for cname, cfg in cands.items():
            results_355d[venue_key][cname] = {}
            for win_name, mask in masks_1m.items():
                r = simulate_pingpong_bars(
                    t1m[mask], h1m[mask], l1m[mask], c1m[mask],
                    daily_ts_open_ms=d1m_ts, daily_high=d1m_h, daily_low=d1m_l, daily_close=d1m_c,
                    funding_ts_ms=f_ts_360, funding_rate=f_r_360,
                    xrp_4h_ts_open_ms=x4_360[0], xrp_4h_high=x4_360[1], xrp_4h_low=x4_360[2], xrp_4h_close=x4_360[3],
                    btc_4h_ts_open_ms=b4_360[0], btc_4h_high=b4_360[1], btc_4h_low=b4_360[2], btc_4h_close=b4_360[3],
                    config=cfg, bar_minutes=1,
                )
                results_355d[venue_key][cname][win_name] = r
                max_acct_diff = max(max_acct_diff, float(r.get("reconciliation_check_pnl_diff", 0.0)))

            results_4y[venue_key][cname] = {}
            for ep_name, s_ms, e_ms in EPOCHS_4Y:
                m = (t1h >= s_ms) & (t1h <= e_ms)
                r = simulate_pingpong_bars(
                    t1h[m], h1h[m], l1h[m], c1h[m],
                    daily_ts_open_ms=d4y_ts, daily_high=d4y_h, daily_low=d4y_l, daily_close=d4y_c,
                    funding_ts_ms=f_ts_4y, funding_rate=f_r_4y,
                    xrp_4h_ts_open_ms=x4_4y[0], xrp_4h_high=x4_4y[1], xrp_4h_low=x4_4y[2], xrp_4h_close=x4_4y[3],
                    btc_4h_ts_open_ms=b4_4y[0], btc_4h_high=b4_4y[1], btc_4h_low=b4_4y[2], btc_4h_close=b4_4y[3],
                    config=cfg, bar_minutes=60,
                )
                results_4y[venue_key][cname][ep_name] = r
                max_acct_diff = max(max_acct_diff, float(r.get("reconciliation_check_pnl_diff", 0.0)))
            r_all = simulate_pingpong_bars(
                t1h, h1h, l1h, c1h,
                daily_ts_open_ms=d4y_ts, daily_high=d4y_h, daily_low=d4y_l, daily_close=d4y_c,
                funding_ts_ms=f_ts_4y, funding_rate=f_r_4y,
                xrp_4h_ts_open_ms=x4_4y[0], xrp_4h_high=x4_4y[1], xrp_4h_low=x4_4y[2], xrp_4h_close=x4_4y[3],
                btc_4h_ts_open_ms=b4_4y[0], btc_4h_high=b4_4y[1], btc_4h_low=b4_4y[2], btc_4h_close=b4_4y[3],
                config=cfg, bar_minutes=60,
            )
            results_4y[venue_key][cname]["FULL_4Y_TOTAL"] = r_all
            max_acct_diff = max(max_acct_diff, float(r_all.get("reconciliation_check_pnl_diff", 0.0)))

    # Strict DEV_65PCT winner selection ONLY (NO BLIND or 4Y leakage!)
    cand_names = list(results_355d["BINGX_MAINNET_1_4bps"].keys())
    dev_ranked = sorted(
        cand_names,
        key=lambda cn: (
            1 if float(results_355d["BINGX_MAINNET_1_4bps"][cn]["DEV_65PCT"]["total_net_pnl"]) > 0.0 else 0,
            float(results_355d["BINGX_MAINNET_1_4bps"][cn]["DEV_65PCT"]["total_net_pnl"]),
            float(results_355d["BINGX_MAINNET_1_4bps"][cn]["DEV_65PCT"]["profit_factor"]),
            float(results_355d["BINGX_MAINNET_1_4bps"][cn]["DEV_65PCT"]["calmar"]),
        ),
        reverse=True,
    )
    winner = dev_ranked[0]

    w_full = results_355d["BINGX_MAINNET_1_4bps"][winner]["FULL_355D"]
    w_oos = results_355d["BINGX_MAINNET_1_4bps"][winner]["BLIND_OOS_35PCT"]
    w_4y = results_4y["BINGX_MAINNET_1_4bps"][winner]["FULL_4Y_TOTAL"]

    gate_checks = {
        "zero_lookahead_ok": zero_la_max_diff == 0.0,
        "accounting_identity_ok": max_acct_diff < 1e-6,
        "full_355d_pnl_gt_617": float(w_full["total_net_pnl"]) > 617.0,
        "full_355d_pf_ge_1_20": float(w_full["profit_factor"]) >= 1.20,
        "full_355d_dd_le_1500": float(w_full["max_drawdown_vst"]) <= 1500.0,
        "blind_oos_pnl_gt_0": float(w_oos["total_net_pnl"]) > 0.0,
        "blind_oos_pf_ge_1_10": float(w_oos["profit_factor"]) >= 1.10,
        "full_4y_pnl_gt_0": float(w_4y["total_net_pnl"]) > 0.0,
        "full_4y_pf_ge_1_05": float(w_4y["profit_factor"]) >= 1.05,
    }
    phase1b_verdict = (
        "GO_FOR_PHASE2_LIVE_WIRING"
        if all(gate_checks.values())
        else "NO_EDGE_STOP_PINGPONG_KEEP_DYNDCA_V3"
    )

    exposure_rows = build_exposure_verification_table()
    long_tp_ex = compute_min_exit_price_for_net_profit("LONG", 375, "0.8000", target_net_profit_usd="1.00")
    short_tp_ex = compute_min_exit_price_for_net_profit("SHORT", 375, "0.8000", target_net_profit_usd="1.00")

    report_json: dict[str, Any] = {
        "schema": "QE_XRP_PINGPONG_V41_PHASE1B_AUDIT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase1b_verdict": phase1b_verdict,
        "dev_selected_winner": winner,
        "dev_ranking": dev_ranked,
        "gate_checks": gate_checks,
        "zero_lookahead_daily_atr_diff": atr_la_diff,
        "zero_lookahead_htf_regime_diff": htf_la_diff,
        "zero_lookahead_max_diff": zero_la_max_diff,
        "accounting_identity_max_diff": max_acct_diff,
        "benchmark_dyndca_v3_p4": DYNDCA_V3_P4_BENCHMARK,
        "exposure_verification_table": exposure_rows,
        "parameter_registry": list(PARAMETER_REGISTRY),
        "native_355d_1m": results_355d,
        "cycle_4y_1h": results_4y,
    }

    lines = [
        "# XRPUSDT Adaptive Daily-ATR Ping-Pong v4.1 — Phase 1.5 Tail-Risk Calibration Audit",
        "",
        f"- **Generated (UTC):** `{report_json['generated_utc']}`",
        f"- **Phase 1B Verdict:** **`{phase1b_verdict}`**",
        f"- **DEV-Selected Winner (`DEV_65PCT` Mainnet 1.4 bps ONLY):** **`{winner}`**",
        f"- **Zero-Lookahead Max Diff (Daily ATR + HTF 4h Regime):** `{zero_la_max_diff:.2e}` (`ATR={atr_la_diff:.2e}`, `HTF={htf_la_diff:.2e}`)",
        f"- **Accounting Identity Max Diff:** `{max_acct_diff:.8f}`",
        f"- **Safety Flags:** `REAL_TRADING=false`, `LIVE_EXECUTION_ENABLED=False`, `LIVE_EMERGENCY_HEDGE_ENABLED=False`",
        f"- **Algebraic Check (`P=0.80, Q=375, f=2bps`):** LONG `{long_tp_ex}` (`${compute_net_pnl_usd('LONG', 375, '0.8000', long_tp_ex)}`), SHORT `{short_tp_ex}` (`${compute_net_pnl_usd('SHORT', 375, '0.8000', short_tp_ex)}`)",
        "",
        "## 1. Option A vs Historical Exposure Verification (`$0.50`–`$3.00`)",
        "",
        "| XRP Price | Opt A Qty | Opt A Side (15) | Opt A Eff Lev | Within Cap | Hist Qty | Hist Side (15) | Hist Eff Lev | Within Cap |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in exposure_rows:
        lines.append(
            f"| `${r['price_usd']:.2f}` | {r['opt_a_slot_qty']} | ${r['opt_a_side_notional_15']:,.0f} | "
            f"{r['opt_a_eff_lev_side']:.2f}x | {'YES' if r['opt_a_within_cap'] else 'NO'} | "
            f"{r['hist_slot_qty']} | ${r['hist_side_notional_15']:,.0f} | {r['hist_eff_lev_side']:.2f}x | "
            f"{'YES' if r['hist_within_cap'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## 2. 355d Native 1m Calibration Matrix (`DEV 65% / 72h purge / BLIND OOS 35%`)",
        "",
    ])
    for venue_key, venue_label in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        bm = DYNDCA_V3_P4_BENCHMARK[venue_key]
        lines.extend([
            f"### {venue_label} — *Benchmark `DynDCA v3 P4`: Net `{bm['total_net_pnl']:+.1f}` | PF `{bm['profit_factor']:.2f}` | MaxDD `{bm['max_drawdown_vst']:.1f}`*",
            "",
            "| Config | Window | Net PnL | PF | MaxDD | MAE | Cycles | Fill->TP% | Hold (m) | Trim (N/Cost) | Crises (AvgLoss) | SoftDR | Esc | Immut.Reserve |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cname in cand_names:
            for win_name in ("DEV_65PCT", "BLIND_OOS_35PCT", "FULL_355D"):
                m = results_355d[venue_key][cname][win_name]
                mark = " ⭐" if (cname == winner and venue_key == "BINGX_MAINNET_1_4bps") else ""
                lines.append(
                    f"| `{cname}`{mark} | `{win_name}` | **{m['total_net_pnl']:+.2f}** | {m['profit_factor']:.3f} | "
                    f"{m['max_drawdown_vst']:.1f} | {m['inventory_mae_vst']:.1f} | {m['completed_cycles']} | "
                    f"{m['fill_to_tp_conversion_pct']:.1f}% | {m['avg_holding_time_min']:.0f} | "
                    f"{m['trim_closes_count']}/{m['trim_cost_vst']:.1f} | "
                    f"{m['crisis_handover_count']} ({m['avg_crisis_loss_vst']:.1f}) | "
                    f"{m['soft_derisk_count']} | {m['range_escape_count']} | {m['reserve_accumulated_vst']:.1f} |"
                )
        lines.append("")

    lines.extend([
        "## 3. 4-Year Multi-Cycle 1h Evaluation (`FULL_4Y_TOTAL` & Epochs, 2022–2026)",
        "",
    ])
    for venue_key, venue_label in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        lines.extend([
            f"### {venue_label}",
            "| Config | Epoch | Net PnL | PF | MaxDD | Cycles | Trim (N/Cost) | Crises (AvgLoss) | Immut.Reserve | Fees | Funding |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cname in cand_names:
            for ep_name in ("E1_2022_BEAR", "E2_2023_RECOVERY", "E3_2024_ETF_HALVING", "E4_2025_2026_INSTITUTIONAL", "FULL_4Y_TOTAL"):
                m = results_4y[venue_key][cname][ep_name]
                lines.append(
                    f"| `{cname}` | `{ep_name}` | **{m['total_net_pnl']:+.2f}** | {m['profit_factor']:.3f} | "
                    f"{m['max_drawdown_vst']:.1f} | {m['completed_cycles']} | {m['trim_closes_count']}/{m['trim_cost_vst']:.1f} | "
                    f"{m['crisis_handover_count']} ({m['avg_crisis_loss_vst']:.1f}) | {m['reserve_accumulated_vst']:.1f} | "
                    f"{m['fees']:.1f} | {m['funding']:+.1f} |"
                )
        lines.append("")

    lines.extend([
        "## 4. Phase 1.5 Go/No-Go Gate (Applied STRICTLY to DEV-Selected Winner)",
        "",
        f"- **DEV Ranking:** `{' > '.join(dev_ranked)}`",
        f"- **Winner:** `{winner}` | **Verdict:** **`{phase1b_verdict}`**",
        "",
        "| Gate Check | Passed |",
        "| :--- | :---: |",
    ])
    for k, v in gate_checks.items():
        lines.append(f"| `{k}` | `{'PASS' if v else 'FAIL'}` |")
    lines.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "XRP_PINGPONG_V4_AUDIT.json"
    md_path = out_dir / "XRP_PINGPONG_V4_SPEC_AND_AUDIT.md"
    json_path.write_text(json.dumps(report_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    report_json["md_path"] = str(md_path)
    report_json["json_path"] = str(json_path)
    return report_json


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 1.5 Tail-Risk Calibration Audit CLI")
    p.add_argument("--arena-360d-dir", type=Path, default=Path("data/arena_360d_5pairs"))
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/xrp_pingpong"))
    args = p.parse_args(argv)
    rep = run_audit(arena_360d_dir=args.arena_360d_dir, cycle_4y_dir=args.cycle_4y_dir, out_dir=args.out_dir)
    print(f"PHASE1B_VERDICT={rep['phase1b_verdict']}")
    print(f"DEV_SELECTED_WINNER={rep['dev_selected_winner']}")
    print(f"ZERO_LOOKAHEAD_MAX_DIFF={rep['zero_lookahead_max_diff']:.2e}")
    print(f"ACCOUNTING_IDENTITY_MAX_DIFF={rep['accounting_identity_max_diff']:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
