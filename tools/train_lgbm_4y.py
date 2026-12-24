#!/usr/bin/env python3
"""Offline CLI trainer for the 4-Year Institutional 1h Triple-Barrier LightGBM Forecaster."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import quantum_edge_core.orchestrator.deterministic_orchestrator  # noqa: F401, E402
from quantum_edge_ml.forecasting.cycle4y_trainer import (  # noqa: E402
    CORE_SYMBOLS_DEFAULT,
    TrainerConfig,
    run_cycle4y_3class_matrix,
    run_cycle4y_training,
)


def main(argv: list[str] | None = None) -> int:
    os.environ["REAL_TRADING"] = "false"
    p = argparse.ArgumentParser(prog="train_lgbm_4y", description="Offline 4Y 1h Triple-Barrier LightGBM Trainer")
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--symbols", default=",".join(CORE_SYMBOLS_DEFAULT))
    p.add_argument("--anchor-symbol", default="BTCUSDT")
    p.add_argument("--horizon-hours", type=int, default=12)
    p.add_argument("--event-filter", choices=("none", "causal_events"), default="none")
    p.add_argument("--matrix-3class", action="store_true", default=False, help="Run 4-config 3-class (12h/24h x all/events) matrix audit")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--out-model-dir", type=Path, default=Path("models/lgbm_4y_v1"))
    p.add_argument("--out-report-dir", type=Path, default=Path("reports/ml"))
    args = p.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = str(int(args.n_jobs))
    os.environ["OPENBLAS_NUM_THREADS"] = str(int(args.n_jobs))
    symbols = tuple(s.strip().upper() for s in str(args.symbols).split(",") if s.strip())
    cfg = TrainerConfig(
        cycle_4y_dir=args.cycle_4y_dir,
        core_symbols=symbols,
        anchor_symbol=str(args.anchor_symbol).upper(),
        horizon_hours=int(args.horizon_hours),
        n_jobs=int(args.n_jobs),
    )
    if args.matrix_3class:
        manifest = run_cycle4y_3class_matrix(
            cfg,
            out_model_dir=args.out_model_dir,
            out_report_dir=args.out_report_dir,
        )
        print(json.dumps({
            "verdict": manifest["verdict"],
            "promoted": manifest["promoted"],
            "selected_config": manifest["selected_config"],
            "zero_lookahead_max_diff": manifest["zero_lookahead_max_diff"],
            "gates": manifest["gates"],
        }, indent=2))
        return 0
    manifest = run_cycle4y_training(
        cfg,
        out_model_dir=args.out_model_dir,
        out_report_dir=args.out_report_dir,
    )
    print(json.dumps({
        "verdict": manifest["verdict"],
        "promoted": manifest["promoted"],
        "zero_lookahead_max_diff": manifest["zero_lookahead_max_diff"],
        "selected_features_count": manifest["selected_features_count"],
        "long_blind": manifest["long_head"]["blind_metrics"],
        "short_blind": manifest["short_head"]["blind_metrics"],
        "gates": manifest["gates"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
