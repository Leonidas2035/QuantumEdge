#!/usr/bin/env python3
"""Compare four model arms offline on matching decisions, or generate a seeded demonstration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# Support direct execution from a source checkout without installing the package.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_edge_core.evaluation.acceptance_matrix import (
    evaluate_14_gate_acceptance_matrix, synthetic_healthy_profile,
)
from quantum_edge_core.evaluation.model_arena import (
    CARBON, HERMES, HYBRID, HYDROGEN, ArenaDecisionSample, BlindModelArena,
    load_hermes_standalone_readonly,
)


def synthetic_samples() -> list[ArenaDecisionSample]:
    """Generate 60 chronological windows and pass Arm D through the read-only importer."""
    samples = []
    hermes_rows = []
    for i in range(60):
        hold = i % 4 == 0
        outcome = 0 if hold else (-7 if i % 3 == 0 else 11)
        for arm, delta, iecu, latency in (
            (CARBON, 0, 4000, 9000), (HYDROGEN, -0.4, 3500, 6000),
            (HYBRID, 0.2, 1200, 2200), (HERMES, -1.5, 6000, 12000),
        ):
            sample = ArenaDecisionSample(
                window_id=f"w{i:04d}", arm_id=arm, symbol=("BNBUSDT", "LINKUSDT", "SUIUSDT")[i % 3],
                action="HOLD" if hold else ("LONG" if i % 2 else "SHORT"),
                net_pnl_bps=0 if hold else outcome + delta, iecu=iecu + i, latency_ms=latency + 10 * i,
                is_hold=hold, hold_correct=hold and i % 5 != 0,
            )
            if arm == HERMES:
                hermes_rows.append(sample.model_dump_json())
            else:
                samples.append(sample)
    with TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None) as temp:
        path = Path(temp) / "mock_hermes.jsonl"
        path.write_text("\n".join(hermes_rows) + "\n", encoding="utf-8")
        samples.extend(load_hermes_standalone_readonly(path))
    return samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--samples-jsonl", type=Path, help="Recorded decisions with blinded arm IDs")
    parser.add_argument("--hermes-log", type=Path, help="Arm D export to include with recorded decisions")
    parser.add_argument("--verify-acceptance-matrix", action="store_true", help="Run the synthetic GO/NO_GO demonstration")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--decisions-per-week", type=int, default=2016, help="Default assumes a five-minute decision interval")
    args = parser.parse_args(argv)
    if args.synthetic and args.hermes_log:
        parser.error("--hermes-log requires --samples-jsonl")
    try:
        if args.synthetic:
            samples = synthetic_samples()
        else:
            with args.samples_jsonl.open("rb") as stream:
                samples = [ArenaDecisionSample.model_validate_json(line) for line in stream if line.strip()]
            if args.hermes_log:
                samples.extend(load_hermes_standalone_readonly(args.hermes_log))
        report = BlindModelArena(decisions_per_week=args.decisions_per_week).evaluate(samples)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    md = report.to_markdown()
    if args.synthetic:
        md = md.replace("# Blind model arena", "# Blind model arena (synthetic)", 1)
    result = {"synthetic": args.synthetic, **report.model_dump()}
    if args.verify_acceptance_matrix:
        healthy = synthetic_healthy_profile()
        unhealthy = healthy.model_copy(update={"orphan_orders": 1})
        reports = [evaluate_14_gate_acceptance_matrix(profile) for profile in (healthy, unhealthy)]
        result["synthetic_acceptance_matrix"] = dict(zip(("healthy", "orphan_order"), (r.model_dump() for r in reports)))
        md += "\n## Synthetic acceptance matrix\n\n"
        for label, evaluation in zip(("Healthy fixture", "One orphan order"), reports):
            md += f"- {label}: {evaluation.verdict} ({evaluation.passed_count}/{evaluation.total_gates}).\n"
        if [r.verdict for r in reports] != ["GO_FOR_QE13_REAL", "NO_GO"]:
            raise RuntimeError("Synthetic acceptance matrix counterexample did not separate the two profiles")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(json.dumps(result, allow_nan=False) if args.json else md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
