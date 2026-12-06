#!/usr/bin/env python3
"""Compare four model arms offline on matching decisions, or generate a seeded demonstration."""
from __future__ import annotations

import argparse
import asyncio
import math
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# Support direct execution from a source checkout without installing the package.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_edge_core.evaluation.acceptance_matrix import (
    SimToLiveCalibrationV3, evaluate_14_gate_acceptance_matrix, synthetic_healthy_profile,
)
from quantum_edge_core.evaluation.model_arena import (
    CARBON, HERMES, HYBRID, HYDROGEN, ArenaDecisionSample, BlindModelArena,
    load_hermes_standalone_readonly, run_arena_v3, build_default_arena_arms_v3, QuotaCircuitBreakerTriggered,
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
    source.add_argument("--dataset-dir", type=Path)
    source.add_argument("--samples-jsonl", type=Path, help="Recorded decisions with blinded arm IDs")
    parser.add_argument("--hermes-log", type=Path, help="Arm D export to include with recorded decisions")
    parser.add_argument("--verify-acceptance-matrix", action="store_true", help="Run the synthetic GO/NO_GO demonstration")
    parser.add_argument("--sim2live-json", type=Path, help="Evaluate calibration evidence alongside the matrix demo")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--decisions-per-week", type=int, default=2016, help="Default assumes a five-minute decision interval")
    parser.add_argument('--export-qlora-dir', type=Path)
    parser.add_argument('--run-id', default=None)
    parser.add_argument('--arms', default='arm_0_no_llm_baseline,arm_codex_sol_high,arm_agy_carbon_high')
    parser.add_argument('--model-override', action='append', default=[])
    parser.add_argument('--thinking-level', choices=('low','medium','high'), default='high')
    parser.add_argument('--local-llm-url', default='http://127.0.0.1:8081/v1')
    parser.add_argument('--resume-arena', action='store_true')
    parser.add_argument('--max-5h-iecu', type=float, default=2150000.)
    parser.add_argument('--max-windows', type=int)
    parser.add_argument('--request-timeout-sec', type=float, default=None, help='Request timeout (default 300s for high, 150s otherwise)')
    parser.add_argument('--inter-window-sleep-sec', type=float, default=None, help='Cloud pacing (default 6s, local/mock 0s)')
    parser.add_argument('--stratified-sample', type=int, help='Select N windows per regime')
    parser.add_argument('--dry-mock-arms', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=Path('/dev/shm/quantumedge/arena_out'))
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('runtime/arena_checkpoints'))
    args = parser.parse_args(argv)
    if args.sim2live_json and not args.verify_acceptance_matrix:
        parser.error("--sim2live-json requires --verify-acceptance-matrix")
    if args.dataset_dir:
        if args.hermes_log or args.verify_acceptance_matrix:
            parser.error('--hermes-log and --verify-acceptance-matrix apply to legacy input modes')
        if not math.isfinite(args.max_5h_iecu) or args.max_5h_iecu <= 0:
            parser.error('--max-5h-iecu must be positive and finite')
        if args.max_windows is not None and args.max_windows <= 0:
            parser.error('--max-windows must be positive')
        if args.resume_arena and not args.run_id:
            parser.error('--resume-arena requires --run-id')
        run_id = args.run_id or datetime.now(timezone.utc).strftime('arena_v3_%Y%m%dT%H%M%S_%fZ')
        presets = {cfg.arm_id:cfg for cfg in build_default_arena_arms_v3(local_llm_url=args.local_llm_url)}
        names = [s.strip() for s in args.arms.split(',') if s.strip()]
        if not names or len(set(names)) != len(names) or any(n not in presets for n in names):
            parser.error('--arms must contain distinct known arm IDs')
        overrides = {}
        for spec in args.model_override:
            arm,sep,model = spec.partition('=')
            if not sep or arm not in names or not model.strip() or arm in overrides:
                parser.error('--model-override requires a selected arm_id=nonempty_model once per arm')
            overrides[arm] = model.strip()
        configs = [presets[n].model_copy(update={'thinking_level':args.thinking_level, 'cloud_model':overrides.get(n,presets[n].cloud_model)}) for n in names]
        try:
            result = asyncio.run(run_arena_v3(dataset_dir=args.dataset_dir,run_id=run_id,arm_configs=configs,
                out_dir=args.out_dir,checkpoint_dir=args.checkpoint_dir,resume_arena=args.resume_arena,
                max_5h_iecu=args.max_5h_iecu,max_windows=args.max_windows,dry_mock_arms=args.dry_mock_arms,
                stratified_sample=args.stratified_sample, request_timeout_sec=args.request_timeout_sec,
                inter_window_sleep_sec=args.inter_window_sleep_sec))
            exit_code = 0
        except QuotaCircuitBreakerTriggered as exc:
            result = dict(getattr(exc,'summary',{}))
            cert_path = args.out_dir/run_id/'isolation_certificates.json'
            certs = json.loads(cert_path.read_text()) if cert_path.exists() else []
            result.update(status='PAUSED_QUOTA_75',run_id=run_id,arm_id=certs[-1]['arm_id'] if certs else names[0],checkpoint_dir=str(args.checkpoint_dir))
            exit_code = 75
        result['arm_configs'] = [cfg.model_dump() for cfg in configs]
        target = args.out_dir/run_id
        target.mkdir(parents=True,exist_ok=True)
        temporary=target/'arena_v3_run_summary.json.tmp'
        temporary.write_text(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
        temporary.replace(target/'arena_v3_run_summary.json')
        if exit_code == 0:
            from quantum_edge_core.evaluation import evaluate_arena_v3_results, render_arena_winner_report_md
            from quantum_edge_ml.distillation.qlora_pipeline import export_arena_winner_distillation_jsonl
            certs=json.loads((target/'isolation_certificates.json').read_text())
            records={cfg.arm_id:[json.loads(line) for line in (args.checkpoint_dir/run_id/(cfg.arm_id+'.jsonl')).read_text().splitlines()] for cfg in configs}
            import hashlib
            for arm,rows in records.items():
                for i,row in enumerate(rows):
                    trace=args.checkpoint_dir/run_id/(arm+'.jsonl.traces')/(hashlib.sha256(row['window_id'].encode()).hexdigest()+'.json')
                    if trace.is_file(): rows[i]={**json.loads(trace.read_text()),**row}
            winner_report=evaluate_arena_v3_results(run_id=run_id,dataset_sha256=result['dataset_sha256'],clean_cache_all_verified=all(c['clean_cache_verified'] for c in certs),records_by_arm=records,arm_configs_by_id={cfg.arm_id:cfg for cfg in configs})
            (target/'Arena_Winner_Report.md').write_text(render_arena_winner_report_md(winner_report))
            (target/'arena_winner_report.json').write_text(winner_report.model_dump_json(indent=2)+'\n')
            if args.export_qlora_dir:
                winner=winner_report.recommended_winner or next(iter(winner_report.top2_finalists),None)
                args.export_qlora_dir.mkdir(parents=True,exist_ok=True)
                if winner:
                    export_arena_winner_distillation_jsonl(args.checkpoint_dir/run_id/(winner+'.jsonl'),args.export_qlora_dir/(run_id+'_'+winner+'_sft.jsonl'),winner_arm_id=winner)
                else:
                    (args.export_qlora_dir/(run_id+'_NO_WINNER_sft.jsonl')).write_text('')
        if args.out_md:
            args.out_md.parent.mkdir(parents=True,exist_ok=True)
            args.out_md.write_text('# Arena V3 run\n\n```json\n'+json.dumps(result,indent=2,allow_nan=False)+'\n```\n')
        print(json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False))
        return exit_code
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
        calibration = SimToLiveCalibrationV3(
            sim_fill_rate=.60, live_fill_rate=.55, sim_slippage_bps=4, live_slippage_bps=6,
            sim_expectancy_bps=10, live_expectancy_bps=7, live_closed_trades=20,
            foreign_account_positions_seen=0, ws_updates_applied=100,
        )
        demo_calibration = calibration.evaluate()
        result["synthetic_sim_to_live"] = demo_calibration
        healthy = synthetic_healthy_profile().model_copy(update={
            "max_sl_loss_vst": 40.0,
            "real_oi_active": True,
            "cvd_present": True,
            "ws_updates_applied": calibration.ws_updates_applied,
            "invalidation_discipline": .90,
            "hansen_spa_p": .01,
            "holm_p": .02,
            "sim_to_live_passed": demo_calibration["passed"],
        })
        unhealthy = healthy.model_copy(update={"orphan_orders": 1})
        reports = [evaluate_14_gate_acceptance_matrix(profile) for profile in (healthy, unhealthy)]
        result["synthetic_acceptance_matrix"] = dict(zip(("healthy", "orphan_order"), (r.model_dump() for r in reports)))
        md += "\n## Synthetic acceptance matrix\n\n"
        for label, evaluation in zip(("Healthy fixture", "One orphan order"), reports):
            md += f"- {label}: {evaluation.verdict} ({evaluation.passed_count}/{evaluation.total_gates}).\n"
        md += f"- Synthetic Sim-to-Live fixture: {'PASS' if demo_calibration['passed'] else 'FAIL'}.\n"
        if args.sim2live_json:
            try:
                evidence = SimToLiveCalibrationV3.model_validate_json(args.sim2live_json.read_bytes())
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
            measured = evidence.evaluate()
            result["sim_to_live"] = measured
            md += "\n## Measured Sim-to-Live calibration\n\n"
            for check, passed in measured["checks"].items():
                md += f"- {check}: {'PASS' if passed else 'FAIL'}.\n"
        if [r.verdict for r in reports] != ["GO_FOR_QE13_REAL", "NO_GO"]:
            raise RuntimeError("Synthetic acceptance matrix counterexample did not separate the two profiles")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(json.dumps(result, allow_nan=False) if args.json else md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
