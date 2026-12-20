#!/usr/bin/env python3
"""CLI orchestrator for QuantumEdge Local Trading Arena v1.0."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

# Support direct execution from source checkout without package installation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_edge_core.contracts.optimization import LocalArenaReportV1
from quantum_edge_core.evaluation.local_arena.aggregator import ALL_ARENA_ROLES
from quantum_edge_core.evaluation.local_arena.runner import (
    ArenaRunResult,
    LocalArenaRunner,
    load_arm_configs_from_lock,
)
from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir


def render_arena_leaderboard_md(report: LocalArenaReportV1) -> str:
    """Render deterministic Markdown leaderboard and audit summary for LocalArenaReportV1."""
    lines: list[str] = [
        f"# QuantumEdge Local Trading Arena v1.0 Report (`{report.run_id}`)",
        "",
        f"- **Split**: `{report.split}`",
        f"- **Dataset SHA-256**: `{report.dataset_sha256}`",
        f"- **Created UTC**: `{report.created_utc.isoformat()}`",
        f"- **Clean Cache Verified**: `{report.clean_cache_verified}`",
        f"- **REAL_TRADING=false Guard**: `{report.real_trading_guard}`",
        "",
        "## 5-Axis & RTX 4060 Hardware Matrix",
        "",
        "| Arm ID | Quant | Peak VRAM (MiB) | p50 (ms) | p95 (ms) | KV Reuse % | Think Leaks | Trading | Faithfulness | Calibration | Struct/Agent | Viability |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in report.arms:
        ax = arm.axis_scores
        lines.append(
            f"| `{arm.arm_id}` | `{arm.quant_profile}` | {arm.peak_vram_mib:.1f} | "
            f"{arm.p50_ms:.1f} | {arm.p95_ms:.1f} | {arm.kv_reuse_pct:.1f}% | "
            f"{arm.think_tag_leaks_count} | {ax.trading_quality:.1f} | "
            f"{ax.faithfulness:.1f} | {ax.calibration:.1f} | "
            f"{ax.structural_agentic:.1f} | {ax.rtx4060_viability:.1f} |"
        )

    lines.extend(["", "## Per-Role Qualification & Leaderboards", ""])
    arm_by_id = {a.arm_id: a for a in report.arms}
    for role in ALL_ARENA_ROLES:
        ranked = report.role_leaderboards.get(role, [])
        lines.append(f"### `{role}`")
        for idx, arm_id in enumerate(ranked, start=1):
            a = arm_by_id.get(arm_id)
            if a is None:
                continue
            r_score = a.role_scores.get(role, 0.0)
            r_status = a.role_status.get(role, "FAIL")
            lines.append(f"{idx}. `{arm_id}` — **{r_status}** (`score={r_score:.2f}`)")
        lines.append("")

    lines.extend(["## Actionability & QLoRA Export Matrix", ""])
    if not report.actionability_matrix:
        lines.append("_No actionability items emitted._")
    else:
        lines.append("| Arm | Role | Category | QLoRA Export | Diagnosis | Recommendation |")
        lines.append("|---|---|---|---|---|---|")
        for item in report.actionability_matrix:
            lines.append(
                f"| `{item.arm_id}` | `{item.role}` | `{item.category}` | "
                f"`{item.export_to_qlora}` | {item.diagnosis} | {item.recommendation} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_arena_outputs(result: ArenaRunResult, out_dir: Path | str) -> dict[str, Path]:
    """Persist frozen final outputs (report JSON, leaderboard Markdown, per-case gradings JSONL)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    report_path = target / "arena_report.json"
    leaderboard_path = target / "arena_leaderboard.md"
    gradings_path = target / "per_case_gradings.jsonl"

    report_path.write_text(
        result.report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    leaderboard_path.write_text(
        render_arena_leaderboard_md(result.report),
        encoding="utf-8",
    )
    lines = [
        json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False)
        for rec in result.per_case_records
    ]
    gradings_path.write_text(
        ("\n".join(lines) + "\n") if lines else "",
        encoding="utf-8",
    )
    return {
        "arena_report": report_path,
        "arena_leaderboard": leaderboard_path,
        "per_case_gradings": gradings_path,
    }


def evaluate_arena_v3_blind_gate(
    candidate_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    p_holm: float,
) -> dict[str, Any]:
    """AG-09 local promotion gate for fine-tuned GGUF candidate vs baseline GGUF."""
    peak_vram_mib = float(candidate_metrics.get("peak_vram_mib", 99999.0))
    cache_ram_mb = int(candidate_metrics.get("cache_ram_mb", -1))
    enable_thinking = candidate_metrics.get("enable_thinking", True)
    gbnf_valid_pct = float(candidate_metrics.get("gbnf_valid_pct", 0.0))
    think_tag_leaks = int(candidate_metrics.get("think_tag_leaks", 1))
    hallucination_rate_pct = float(candidate_metrics.get("hallucination_rate_pct", 100.0))
    false_veto_rate_pct = float(candidate_metrics.get("false_veto_rate_pct", 100.0))
    p_h = float(p_holm)

    checks = {
        "vram_le_7372": peak_vram_mib <= 7372.0,
        "cache_ram_zero": cache_ram_mb == 0,
        "enable_thinking_false": enable_thinking is False,
        "gbnf_valid_ge_99_5": gbnf_valid_pct >= 99.5,
        "zero_think_leaks": think_tag_leaks == 0,
        "hallucination_le_2pct": hallucination_rate_pct <= 2.0,
        "false_veto_le_15pct": false_veto_rate_pct <= 15.0,
        "p_holm_lt_0_05": p_h < 0.05,
    }
    if "score" in candidate_metrics and "score" in baseline_metrics:
        checks["beats_baseline_score"] = float(candidate_metrics["score"]) > float(baseline_metrics["score"])

    failed = [k for k, ok in checks.items() if not ok]
    return {
        "passed": len(failed) == 0,
        "verdict": "PROMOTE_CANDIDATE_GGUF" if not failed else "REJECT_CANDIDATE_GGUF",
        "failed_checks": failed,
        "checks": checks,
        "p_holm": round(p_h, 6),
    }


def _parse_arms_tokens(raw_arms: Sequence[str] | None) -> list[str] | None:
    if not raw_arms:
        return None
    tokens: list[str] = []
    for item in raw_arms:
        for part in str(item).split(","):
            clean = part.strip()
            if clean and clean.lower() != "all":
                tokens.append(clean)
    return tokens or None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Arena dataset directory containing public/ and private/ subdirectories",
    )
    p.add_argument(
        "--models-lock",
        type=Path,
        default=Path("models/local_arena_models.lock.json"),
        help="Path to local_arena_models.lock.json",
    )
    p.add_argument(
        "--split",
        choices=("dev", "calibration", "blind"),
        default="dev",
        help="Dataset split to evaluate",
    )
    p.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help=(
            "Optional arm IDs or aliases (Gemma-4-E4B-it, Ministral-3-8B-Instruct, "
            "Ministral-3-8B-Reasoning, Qwen3.5-4B)"
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for arena_report.json, arena_leaderboard.md, per_case_gradings.jsonl",
    )
    p.add_argument("--run-id", default=None, help="Optional deterministic run identifier")
    p.add_argument("--base-port", type=int, default=18081)
    p.add_argument("--ctx-size", type=int, default=8192)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--kv-cache-type", default="q8_0")
    p.add_argument("--llama-server-bin", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("REAL_TRADING", "false")
    args = build_parser().parse_args(argv)
    arm_tokens = _parse_arms_tokens(args.arms)
    arms = load_arm_configs_from_lock(
        args.models_lock,
        arms_filter=arm_tokens,
        base_port=args.base_port,
        ctx_size=args.ctx_size,
        ngl=args.ngl,
        kv_cache_type=args.kv_cache_type,
    )
    runner = LocalArenaRunner(
        dataset_dir=args.dataset_dir,
        split=args.split,
        ram_root=get_ram_tmp_dir("local_arena"),
        llama_server_bin=args.llama_server_bin,
        run_id=args.run_id,
    )
    result = runner.run(arms)
    written = write_arena_outputs(result, args.out_dir)

    summary: dict[str, Any] = {
        "run_id": result.report.run_id,
        "split": result.report.split,
        "dataset_sha256": result.report.dataset_sha256,
        "clean_cache_verified": result.report.clean_cache_verified,
        "real_trading_guard": result.report.real_trading_guard,
        "arms": [
            {
                "arm_id": r.arm_id,
                "status": r.status,
                "peak_vram_mib": r.peak_vram_mib,
                "kv_reuse_pct": r.kv_reuse_pct,
                "cases": len(r.per_case_records),
            }
            for r in result.arm_results
        ],
        "outputs": {k: str(v) for k, v in written.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
