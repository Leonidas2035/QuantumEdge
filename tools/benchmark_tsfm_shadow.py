#!/usr/bin/env python3
"""Offline Shadow Benchmark Harness for PurgedWalkForwardCV Baseline + TSFM Shadow Adapters (QE-08).

Runs purely offline without downloading model weights or touching exchange APIs:
  - `--synthetic`: deterministic 600-bar 15m crypto regime generator
  - `--parquet <PATH>`: real dataset parquet file (e.g. data/ml_dataset.parquet)
  - `--replay-jsonl <PATH>`: replay archive recorded by MarketSnapshotRecorder
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_ml.forecasting.purged_cv import run_purged_walk_forward_baseline
from quantum_edge_ml.forecasting.tsfm_shadow import (
    TSFMShadowManager,
    evaluate_tsfm_promotion_gate,
)


def generate_synthetic_15m_bars(n_bars: int = 600, seed: int = 42) -> pd.DataFrame:
    """Deterministic multi-regime 15m crypto OHLCV generator for offline benchmark."""
    rng = np.random.default_rng(seed)
    n = max(240, int(n_bars))
    seg = n // 3
    rets = np.concatenate(
        [
            rng.normal(+0.0014, 0.0028, seg),
            rng.normal(0.0000, 0.0018, seg),
            rng.normal(-0.0015, 0.0032, n - 2 * seg),
        ]
    )
    closes = 600.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[600.0], closes[:-1]])
    wicks_u = np.abs(rng.normal(0.0, 0.0016, n))
    wicks_d = np.abs(rng.normal(0.0, 0.0016, n))
    highs = np.maximum(opens, closes) * (1.0 + wicks_u)
    lows = np.minimum(opens, closes) * (1.0 - wicks_d)
    vols = rng.uniform(50.0, 500.0, n)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
    )


def _load_bars_from_replay(replay_path: Path) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for raw in replay_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        ctxs = obj.get("contexts_by_symbol") or {}
        for ctx in ctxs.values():
            bars = (ctx.get("ohlcv_by_tf") or {}).get("15m") or []
            for b in bars:
                if isinstance(b, dict) and "close" in b:
                    rows.append(
                        {
                            "open": float(b["open"]),
                            "high": float(b["high"]),
                            "low": float(b["low"]),
                            "close": float(b["close"]),
                            "volume": float(b.get("volume", 1.0)),
                        }
                    )
            if rows:
                return pd.DataFrame(rows).tail(800).reset_index(drop=True)
    raise ValueError(f"No 15m OHLCV bars found in replay JSONL: {replay_path}")


def run_benchmark(
    *,
    ohlcv_df: pd.DataFrame,
    devices: str = "cpu",
    horizon_bars: int = 3,
    n_splits: int = 4,
    embargo_bars: int = 6,
) -> dict[str, Any]:
    baseline_metrics = run_purged_walk_forward_baseline(
        ohlcv_df,
        horizon_bars=horizon_bars,
        n_splits=n_splits,
        embargo_bars=embargo_bars,
    )
    mgr = TSFMShadowManager(device=devices)
    adapter_reports: list[dict[str, Any]] = []
    sample_df = ohlcv_df.tail(256).reset_index(drop=True)
    eval_res = mgr.evaluate_symbol(
        sample_df,
        lgbm_q50_bps=0.0,
        lgbm_iqr_bps=30.0,
        horizon_steps=horizon_bars,
    )
    for res in eval_res["shadow_results"]:
        adapter_reports.append(
            {
                "model_name": res.model_name,
                "device": res.device,
                "status": res.status,
                "latency_ms": res.latency_ms,
                "peak_vram_mib": res.peak_vram_mib,
                "error": res.error,
            }
        )

    any_ok = any(r["status"] == "OK" for r in adapter_reports)
    if any_ok:
        promo_verdict = evaluate_tsfm_promotion_gate(baseline_metrics, baseline_metrics)
    else:
        promo_verdict = {
            "promote": False,
            "crps_delta_pct": 0.0,
            "brier_delta": 0.0,
            "reason": "NO_SHADOW_TSFM_PACKAGES_INSTALLED_FAIL_SOFT",
        }

    return {
        "n_bars": int(len(ohlcv_df)),
        "horizon_bars": int(horizon_bars),
        "devices": devices,
        "baseline_metrics": baseline_metrics,
        "shadow_adapters": adapter_reports,
        "ensemble_disagreement": {
            "score": eval_res["disagreement_score"],
            "level": eval_res["disagreement_level"],
        },
        "promotion_verdict": promo_verdict,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark_tsfm_shadow",
        description="Offline PurgedWalkForwardCV + Shadow TSFM Benchmark Harness (QE-08)",
    )
    src_grp = p.add_mutually_exclusive_group()
    src_grp.add_argument(
        "--synthetic",
        action="store_true",
        default=False,
        help="Run deterministic 600-bar synthetic 15m crypto benchmark",
    )
    src_grp.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="Optional Parquet dataset with open/high/low/close/volume columns",
    )
    src_grp.add_argument(
        "--replay-jsonl",
        type=Path,
        default=None,
        help="Optional replay JSONL archive recorded by MarketSnapshotRecorder",
    )
    p.add_argument("--bars", type=int, default=600, help="Number of synthetic bars (default: 600)")
    p.add_argument("--devices", default="cpu", help="Target TSFM device (default: cpu)")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.parquet is not None:
        df = pd.read_parquet(args.parquet)[["open", "high", "low", "close", "volume"]].astype(float)
    elif args.replay_jsonl is not None:
        df = _load_bars_from_replay(args.replay_jsonl)
    else:
        df = generate_synthetic_15m_bars(n_bars=args.bars)

    report = run_benchmark(ohlcv_df=df, devices=args.devices)
    bm = report["baseline_metrics"]
    print(
        "BENCHMARK_BASELINE | "
        f"n_bars={report['n_bars']} folds={bm.get('n_folds')} eval_n={bm.get('n_eval_samples')} "
        f"CRPS={bm.get('crps_approx'):.4f} PinballMean={bm.get('pinball_loss'):.4f} "
        f"Pinball(10/50/90)={bm.get('pinball_q10'):.3f}/{bm.get('pinball_q50'):.3f}/{bm.get('pinball_q90'):.3f} "
        f"Brier={bm.get('brier_score'):.4f} LogLoss={bm.get('log_loss'):.4f} "
        f"ECE={bm.get('ece'):.4f} Coverage80={bm.get('coverage_80'):.4f} (raw={bm.get('raw_coverage_80'):.4f})",
        flush=True,
    )
    for ad in report["shadow_adapters"]:
        print(
            f"SHADOW_ADAPTER | {ad['model_name']} | device={ad['device']} "
            f"| status={ad['status']} | latency_ms={ad['latency_ms']} | peak_vram_mib={ad['peak_vram_mib']}",
            flush=True,
        )
    pv = report["promotion_verdict"]
    print(
        f"PROMOTION_VERDICT | promote={pv['promote']} | reason={pv['reason']}",
        flush=True,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
