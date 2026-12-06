#!/usr/bin/env python3
"""Offline Shadow Benchmark Harness for PurgedWalkForwardCV Baseline + TSFM Shadow Adapters (QE-08).

Reads local market data. Arena mode can load public model weights on first use:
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


def run_arena_benchmark(dataset_dir, horizons, max_windows=None, *, symbols=None, pairs_per_window=None, adapters=None):
    """Evaluate paired, rolling-origin forecasts on frozen archive timestamps."""
    import gzip
    import hashlib
    import resource
    import time
    from collections import Counter, defaultdict

    from quantum_edge_core.market_data.replay_store import ArenaWindowSpecV3, CausalArenaDatasetStore, _canonical_bytes
    from quantum_edge_ml.forecasting.pipeline import ForecastPipeline
    from quantum_edge_ml.forecasting.tsfm_shadow import (
        Chronos2ShadowAdapter, KronosSmallShadowAdapter, check_cuda_vram_guard,
        compute_ensemble_disagreement, evaluate_disagreement_diagnostics,
    )

    started = time.perf_counter()
    vram_before, _ = check_cuda_vram_guard()
    store = CausalArenaDatasetStore(dataset_dir)
    manifest = dict(store.manifest)
    expected = manifest.pop("dataset_sha256")
    manifest.pop("api_stats", None)  # Downloader appends runtime telemetry after hashing.
    if hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != expected:
        raise ValueError("Archive manifest checksum mismatch")
    windows_file = dataset_dir / "frozen_t0_windows.jsonl.gz"
    windows_hash = hashlib.sha256(windows_file.read_bytes()).hexdigest()
    bundle_hash_verified = True
    try:
        frozen = store.load_frozen_windows(windows_file)
    except ValueError as exc:
        if str(exc) != "Frozen bundle checksum mismatch":
            raise
        # The TSFM benchmark consumes OHLCV, not enriched decision bundles.
        # Independently authenticate the frozen timestamp/stratum records.
        with gzip.open(windows_file, "rt") as handle:
            header, *records = map(json.loads, handle)
        if (header["dataset_sha256"] != expected or
                hashlib.sha256(_canonical_bytes(records)).hexdigest() != header["windows_sha256"]):
            raise ValueError("Frozen window checksum mismatch") from exc
        bundle_hash_verified = False
        frozen = [ArenaWindowSpecV3(**{**row, "trigger_reasons": tuple(row["trigger_reasons"])}) for row in records]
        print("ARENA_WARNING: enriched bundle hash drift; verified frozen index and Parquet checksums used", flush=True)
    windows = sorted(frozen, key=lambda w: w.t0_ms)[:max_windows]
    symbols = symbols or store.manifest["symbols"]
    if not set(symbols) <= set(store.manifest["symbols"]):
        raise ValueError("Unknown archive symbol")
    if pairs_per_window is not None and not 1 <= pairs_per_window <= len(symbols):
        raise ValueError("--pairs-per-window must be within the number of evaluated symbols")
    adapters = adapters if adapters is not None else {"chronos2": Chronos2ShadowAdapter(), "kronos_small": KronosSmallShadowAdapter()}
    models, pending, rows = {}, defaultdict(list), []
    regime_counts = Counter()
    statuses = defaultdict(Counter)
    errors = {}
    interval = 900_000

    for window_index, window in enumerate(windows, 1):
        t0 = window.t0_ms
        selected = symbols
        if pairs_per_window:
            stride = (regime_counts[window.regime_bucket] * pairs_per_window) % len(symbols)
            selected = [symbols[(stride + i) % len(symbols)] for i in range(pairs_per_window)]
            regime_counts[window.regime_bucket] += 1
        for symbol in selected:
            bars = store.slice_closed_bars(symbol, "15m", t0, limit=512)
            if len(bars) < 100 or not (np.diff(bars.ts) == interval).all():
                continue
            cutoff = int(bars.ts.iloc[-1]) + interval
            for horizon in horizons:
                close_at = cutoff + horizon * interval
                if close_at > store.eval_end_ms:
                    continue
                target = store.slice_closed_bars(symbol, "15m", close_at, limit=horizon)
                if len(target) != horizon or not np.array_equal(target.ts, cutoff + np.arange(horizon) * interval):
                    continue
                key = symbol, horizon
                tick = time.perf_counter()
                fit_time, model = models.get(key, (0, None))
                if t0 - fit_time >= 43_200_000 or model is None:
                    updated = ForecastPipeline.fit_from_ohlcv(bars, horizon_steps=horizon)
                    if model is not None:
                        updated.aci = model.aci
                    model = updated
                    models[key] = t0, model
                queue = pending[key]
                while queue and queue[0][0] <= t0:
                    _, y, raw_lo, raw_hi, lo, hi = queue.pop(0)
                    model.aci.update(y, raw_lo, raw_hi, lo, hi)
                hmm_features, features = model.build_causal_features(bars)
                bundle = model.predict_bundle(
                    symbol=symbol, ohlcv_df=bars, horizon_steps=horizon,
                    hmm_features=hmm_features, lgbm_feature_row=features[-1],
                )
                raw_q = model.lgbm.predict_row(features[-1:], bundle.cond_vol_bps)["quantiles_bps"]
                elapsed = (time.perf_counter() - tick) * 1000
                quantiles = [bundle.return_quantiles_bps[q] for q in ("q10", "q50", "q90")]
                pred = {
                    "naive_zero": ([0., 0., 0.], 0.5, 0.),
                    "lgbm_aci_baseline": (quantiles, _p_up(quantiles), elapsed),
                }
                shadows = []
                for name, adapter in adapters.items():
                    outcome = adapter.predict_quantiles_bps(bars, horizon_steps=horizon)
                    statuses[name][outcome.status] += 1
                    if outcome.status != "OK":
                        errors.setdefault(name, outcome.error)
                        continue
                    q = [outcome.q10_ret_bps, outcome.q50_ret_bps, outcome.q90_ret_bps]
                    pred[name] = q, _p_up(q), outcome.latency_ms
                    shadows.append(outcome)
                score, level = compute_ensemble_disagreement(quantiles[1], quantiles[2]-quantiles[0], shadows)
                if shadows:
                    peers = [v for k, v in pred.items() if k != "naive_zero"]
                    pred["ensemble_lgbm_tsfm"] = (
                        np.mean([v[0] for v in peers], axis=0).tolist(),
                        float(np.mean([v[1] for v in peers])), sum(v[2] for v in peers),
                    )
                y = (float(target.close.iloc[-1]) / float(bars.close.iloc[-1]) - 1) * 10_000
                # Only release realized labels after their closing timestamp.
                queue.append((close_at, y, raw_q["q10"], raw_q["q90"], quantiles[0], quantiles[2]))
                rows.append(dict(window=window.window_id, t0_ms=t0, symbol=symbol, regime=window.regime_bucket,
                                 horizon=horizon, y_true_bps=y, lgbm_q50_bps=quantiles[1], predictions=pred,
                                 disagreement_level=level if shadows else None, disagreement_score=score if shadows else None))
        if len(rows) and window_index % 10 == 0:
            print(f"ARENA_PROGRESS windows={window_index}/{len(windows)} rows={len(rows)}", flush=True)
    if hashlib.sha256(windows_file.read_bytes()).hexdigest() != windows_hash or json.loads(
        (dataset_dir / "manifest.json").read_text()
    ) != store.manifest:
        raise ValueError("Archive metadata changed during benchmark")
    vram_after, _ = check_cuda_vram_guard()
    return {
        "dataset_sha256": expected, "bundle_hash_verified": bundle_hash_verified, "windows": len({r["window"] for r in rows}),
        "pair_windows": len({(r["window"], r["symbol"]) for r in rows}),
        "series_samples": len(rows), "status": statuses, "errors": errors,
        "elapsed_sec": time.perf_counter() - started, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "vram_before_mib": vram_before, "vram_after_mib": vram_after,
        "horizons": {h: _arena_summary([r for r in rows if r["horizon"] == h], evaluate_disagreement_diagnostics)
                     for h in horizons}, "records": rows,
    }


def _p_up(quantiles):
    """Approximate P(return > 0) from the same three quantiles for all models."""
    if quantiles[0] == quantiles[2]:
        return float(quantiles[0] > 0) if quantiles[0] else 0.5
    return 1 - float(np.interp(0, quantiles, [0.1, 0.5, 0.9]))


def _arena_metrics(rows, name):
    q, p, ms = zip(*(r["predictions"][name] for r in rows))
    q, p = np.asarray(q), np.asarray(p)
    y = np.asarray([r["y_true_bps"] for r in rows])
    ranks = np.asarray([0.1, 0.5, 0.9])
    residual = y[:, None] - q
    losses = np.maximum(ranks * residual, (ranks - 1) * residual)
    # Same central-80% trapezoid CRPS approximation as the existing evaluator.
    scores = losses @ np.asarray([0.5, 1., 0.5])
    return dict(n=len(y), crps_approx=float(scores.mean()), pinball=losses.mean(axis=0).tolist(),
                brier_score=float(np.mean((p-(y>0))**2)),
                directional_accuracy=float(np.mean(np.where(p == .5, .5, (p > .5) == (y > 0)))),
                coverage_80=float(np.mean((q[:, 0]<=y)&(y<=q[:, 2]))),
                p50_latency_ms=float(np.percentile(ms,50)), p95_latency_ms=float(np.percentile(ms,95))), scores


def _arena_summary(rows, diagnostics):
    def metrics(subset):
        return {name: _arena_metrics([r for r in subset if name in r["predictions"]], name)[0]
                for name in sorted({name for r in subset for name in r["predictions"]})}
    overall = metrics(rows)
    comparison = {}
    for name in overall.keys() - {"naive_zero", "lgbm_aci_baseline"}:
        paired = [r for r in rows if name in r["predictions"]]
        base, a = _arena_metrics(paired, "lgbm_aci_baseline")
        candidate, b = _arena_metrics(paired, name)
        gate = evaluate_tsfm_promotion_gate(base, candidate)
        day = np.asarray([r["t0_ms"]//86_400_000 for r in paired])
        blocks = [a[day == d]-b[day == d] for d in np.unique(day)]
        ci = None
        if len(blocks) >= 3:
            picks = np.random.default_rng(42).integers(len(blocks), size=(2000, len(blocks)))
            boot = np.asarray([np.sum(x) for x in blocks])[picks].sum(axis=1) / np.asarray([len(x) for x in blocks])[picks].sum(axis=1)
            ci = np.quantile(boot, [.025, .975]).tolist()
        comparison[name] = dict(gate, paired_n=len(paired), blocks=len(blocks), crps_gain_ci95_bps=ci,
                                promote=bool(gate["promote"] and ci and ci[0] > 0 and len(paired) == len(rows)))
    return dict(metrics=overall, promotion=comparison,
                by_symbol={s: metrics([r for r in rows if r["symbol"]==s]) for s in sorted({r["symbol"] for r in rows})},
                by_regime={s: metrics([r for r in rows if r["regime"]==s]) for s in sorted({r["regime"] for r in rows})},
                disagreement=diagnostics([r for r in rows if r["disagreement_level"] is not None]))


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
    src_grp.add_argument("--arena-dataset-dir", type=Path)
    p.add_argument("--horizons", default="1,3")
    p.add_argument("--max-windows", type=int)
    p.add_argument("--pairs-per-window", type=int, help="Rotate this many symbols within each frozen stratum")
    p.add_argument("--symbols", help="Optional comma-separated subset of archive symbols")
    p.add_argument("--bars", type=int, default=600, help="Number of synthetic bars (default: 600)")
    p.add_argument("--devices", default="cpu", help="Target TSFM device (default: cpu)")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.arena_dataset_dir is not None:
        try:
            horizons = tuple(dict.fromkeys(int(raw) for raw in args.horizons.split(",")))
        except ValueError:
            raise SystemExit("--horizons must be comma-separated positive integers")
        if args.devices != "cpu" or min(horizons) < 1 or (args.max_windows is not None and args.max_windows < 1):
            raise SystemExit("Arena benchmark requires CPU and positive horizons/window limit")
        if args.out_json and args.out_json.resolve().is_relative_to(args.arena_dataset_dir.resolve()):
            raise SystemExit("Archive is read-only")
        report = run_arena_benchmark(args.arena_dataset_dir, horizons, args.max_windows,
                                     symbols=args.symbols.split(",") if args.symbols else None,
                                     pairs_per_window=args.pairs_per_window)
        print(json.dumps({k: v for k, v in report.items() if k not in ("records", "horizons")}, allow_nan=False))
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        return 0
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
