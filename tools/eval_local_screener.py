#!/usr/bin/env python3
"""Offline & Live Gate Evaluator for Local 4B Stage-1 Screener (QE-09).

Evaluates 20 deterministic synthetic Stage-1 market snapshots (6 high-EV trend
candidates + 14 noisy/low-edge HOLD cases) against ``LocalLlamaCppTransport``:
  - ``--mock``: 100% offline deterministic verification via ``httpx.MockTransport``
  - ``--live-url``: live ``llama-server`` benchmark on RTX 4060 8 GB

Promotion gates:
  - ``json_validity_rate == 1.0``
  - ``think_tag_leaks == 0``
  - ``candidate_recall >= 0.95``
  - ``noise_filter_rate >= 0.85``
  - ``latency_p95_ms < 1800.0``
  - ``vram_used_mib <= 7372`` (when GPU present)
  - ``cloud_iecu == 0.0``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_core.contracts.optimization import HoldBlockerCode, ScreeningDecisionV1
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
from quantum_edge_ml.model_router.usage_ledger import UsageLedger

EVAL_SYSTEM_PROMPT = (
    "You are QuantumEdge Local Stage-1 Cross-Asset Screener. Inspect all pairs' "
    "spread_bps, EV_net_bps, and HTF regime alignment. Return ONLY JSON matching "
    "ScreeningDecisionV1 (DRILL_DOWN on clear positive-EV aligned setup, else HOLD "
    "with explicit hold_blocker_code)."
)


def build_synthetic_screening_cases() -> list[dict[str, Any]]:
    """Build 20 deterministic Stage-1 cases: 6 profitable trend candidates + 14 noisy HOLDs."""
    cases: list[dict[str, Any]] = []
    symbols = ("BNBUSDT", "LINKUSDT", "SUIUSDT")

    # 6 clear profitable trend setups
    for idx in range(6):
        sym = symbols[idx % len(symbols)]
        direction = "LONG" if idx % 2 == 0 else "SHORT"
        ev_bps = round(16.5 + idx * 3.2, 2)
        cases.append(
            {
                "case_id": f"cand_{idx + 1:02d}",
                "expected_action": "DRILL_DOWN",
                "expected_symbol": sym,
                "payload": {
                    "snapshot_id": f"snap-cand-{idx + 1:02d}",
                    "btc_4h_regime": "UP" if direction == "LONG" else "DOWN",
                    "pairs": [
                        {
                            "symbol": sym,
                            "spread_bps": 6.5,
                            "ev_net_long_bps": ev_bps if direction == "LONG" else -12.0,
                            "ev_net_short_bps": ev_bps if direction == "SHORT" else -12.0,
                            "htf_aligned": True,
                            "regime": "UP" if direction == "LONG" else "DOWN",
                        },
                        {
                            "symbol": symbols[(idx + 1) % len(symbols)],
                            "spread_bps": 24.0,
                            "ev_net_long_bps": -5.0,
                            "ev_net_short_bps": -6.5,
                            "htf_aligned": False,
                            "regime": "RANGE",
                        },
                    ],
                },
            }
        )

    # 14 noisy / negative-EV / wide-spread HOLD setups
    blocker_cycle = (
        HoldBlockerCode.NEGATIVE_EV_NET,
        HoldBlockerCode.SPREAD_EXCEEDS_EDGE,
        HoldBlockerCode.CONFLICTING_HTF_REGIME,
        HoldBlockerCode.NO_LIQ_ASYMMETRY,
    )
    for idx in range(14):
        blocker = blocker_cycle[idx % len(blocker_cycle)]
        cases.append(
            {
                "case_id": f"noise_{idx + 1:02d}",
                "expected_action": "HOLD",
                "expected_symbol": None,
                "blocker": blocker.value,
                "payload": {
                    "snapshot_id": f"snap-noise-{idx + 1:02d}",
                    "btc_4h_regime": "RANGE",
                    "noise_blocker_hint": blocker.value,
                    "pairs": [
                        {
                            "symbol": s,
                            "spread_bps": 28.0 if blocker == HoldBlockerCode.SPREAD_EXCEEDS_EDGE else 14.0,
                            "ev_net_long_bps": round(-3.5 - (idx % 5) * 1.8, 2),
                            "ev_net_short_bps": round(-4.0 - (idx % 4) * 1.5, 2),
                            "htf_aligned": False,
                            "regime": "RANGE",
                        }
                        for s in symbols
                    ],
                },
            }
        )
    return cases


def _build_mock_screener_transport() -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})

        req_body = json.loads(request.content.decode("utf-8"))
        # Enforce transport wire invariants inside MockTransport
        assert req_body.get("cache_prompt") is True
        assert (req_body.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        rf = req_body.get("response_format") or {}
        assert rf.get("type") == "json_schema"
        assert (rf.get("json_schema") or {}).get("strict") is True

        user_msg = req_body["messages"][-1]["content"]
        data = json.loads(user_msg)
        best_sym = None
        best_ev = -999.0
        for p in data.get("pairs") or []:
            ev = max(float(p.get("ev_net_long_bps", -999.0)), float(p.get("ev_net_short_bps", -999.0)))
            if p.get("htf_aligned") and ev > best_ev:
                best_ev = ev
                best_sym = p.get("symbol")

        if best_sym and best_ev >= 8.0:
            reply_obj = {
                "market_regime_summary": f"Clean HTF-aligned setup on {best_sym} with positive net EV.",
                "action": "DRILL_DOWN",
                "candidate_symbol": best_sym,
                "hold_blocker_code": "NONE",
                "candidate_rationale": f"{best_sym} clears net EV floor ({best_ev:+.1f} bps) with aligned HTF.",
                "estimated_edge_bps": best_ev,
                "thesis_status": "NEW",
                "confidence": 0.84,
            }
        else:
            blocker = data.get("noise_blocker_hint") or "NEGATIVE_EV_NET"
            reply_obj = {
                "market_regime_summary": "Choppy cross-asset range with negative net EV after spread/fees.",
                "action": "HOLD",
                "candidate_symbol": None,
                "hold_blocker_code": blocker,
                "candidate_rationale": "All monitored pairs fail net EV or spread asymmetry filter.",
                "estimated_edge_bps": -2.5,
                "thesis_status": "CONFIRMED",
                "confidence": 0.86,
            }

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-local-mock",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(reply_obj),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1240,
                    "completion_tokens": 68,
                    "total_tokens": 1308,
                },
                "timings": {
                    "cache_n": 1024,
                    "prompt_n": 216,
                    "predicted_n": 68,
                },
            },
        )

    return httpx.MockTransport(_handler)


async def run_screener_evaluation(
    *,
    use_mock: bool = True,
    live_url: str = "http://127.0.0.1:8081/v1",
    model_name: str = "qwen3.5-4b-q4_k_m",
) -> dict[str, Any]:
    cases = build_synthetic_screening_cases()
    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger = UsageLedger(Path(tmp_dir) / "eval_screener.sqlite3")
        http_tr = _build_mock_screener_transport() if use_mock else None
        vram_reader = (lambda: 4290) if use_mock else None
        transport = LocalLlamaCppTransport(
            base_url=live_url,
            model_name=model_name,
            usage_ledger=ledger,
            timeout_sec=12.0,
            max_vram_mib=7372,
            enable_thinking=False,
            http_transport=http_tr,
            vram_reader=vram_reader,
        )
        try:
            valid_json_cnt = 0
            cand_total = 0
            cand_hits = 0
            noise_total = 0
            noise_hits = 0
            latencies_ms: list[float] = []

            error_counts: dict[str, int] = {}
            for idx, case in enumerate(cases, start=1):
                exp_act = case["expected_action"]
                if exp_act == "DRILL_DOWN":
                    cand_total += 1
                else:
                    noise_total += 1
                started = time.perf_counter()
                try:
                    parsed, _ = await transport.infer_structured(
                        decision_id=f"eval-{idx:02d}",
                        snapshot_id=case["payload"]["snapshot_id"],
                        stage="stage1_screen",
                        system_prompt=EVAL_SYSTEM_PROMPT,
                        user_payload=case["payload"],
                        response_model=ScreeningDecisionV1,
                        max_tokens=384,
                    )
                    valid_json_cnt += 1
                    if exp_act == "DRILL_DOWN":
                        if (
                            parsed.action == "DRILL_DOWN"
                            and parsed.candidate_symbol == case["expected_symbol"]
                        ):
                            cand_hits += 1
                    else:
                        if parsed.action == "HOLD":
                            noise_hits += 1
                except Exception as exc:
                    name = type(exc).__name__
                    error_counts[name] = error_counts.get(name, 0) + 1
                finally:
                    latencies_ms.append((time.perf_counter() - started) * 1000)

            vram_used_mib, vram_ok = transport.check_vram_headroom_mib()
            summary_ledger = ledger.summarize()
            total_n = len(cases)
            json_validity_rate = round(valid_json_cnt / total_n, 4) if total_n else 0.0
            think_leaks = int(transport.think_tag_leaks_count)
            cand_recall = round(cand_hits / cand_total, 4) if cand_total else 0.0
            noise_filter_rate = round(noise_hits / noise_total, 4) if noise_total else 0.0
            lat_p95 = (
                round(float(np.percentile(np.asarray(latencies_ms, dtype=float), 95)), 2)
                if latencies_ms
                else 99999.0
            )
            cloud_iecu = float(summary_ledger.get("cloud_iecu", 0.0))

            gate_pass = bool(
                json_validity_rate >= 1.0
                and think_leaks == 0
                and cand_recall >= 0.95
                and noise_filter_rate >= 0.85
                and lat_p95 < 1800.0
                and vram_ok
                and cloud_iecu == 0.0
            )
            return {
                "mode": "MOCK" if use_mock else "LIVE",
                "model_name": model_name,
                "cases_total": total_n,
                "error_counts": error_counts,
                "candidates_total": cand_total,
                "noise_total": noise_total,
                "json_validity_rate": json_validity_rate,
                "think_tag_leaks": think_leaks,
                "candidate_recall": cand_recall,
                "noise_filter_rate": noise_filter_rate,
                "latency_p50_ms": round(float(np.median(latencies_ms)), 2) if latencies_ms else None,
                "latency_p95_ms": lat_p95,
                "vram_used_mib": vram_used_mib,
                "local_requests_count": summary_ledger.get("local_requests_count", 0),
                "local_cache_read_tokens": summary_ledger.get("local_cache_read_tokens", 0),
                "cloud_iecu": cloud_iecu,
                "GATE_PASS": gate_pass,
            }
        finally:
            await transport.close()
            ledger.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval_local_screener",
        description="Evaluate Local 4B Stage-1 Screener JSON/Recall/Noise/VRAM Gates",
    )
    grp = p.add_mutually_exclusive_group()
    grp.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Run 100% offline evaluation via httpx.MockTransport",
    )
    grp.add_argument(
        "--live-url",
        default=None,
        help="Evaluate against live llama-server URL (e.g. http://127.0.0.1:8081/v1)",
    )
    p.add_argument("--model", default="qwen3.5-4b-q4_k_m", help="Local model alias")
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    use_mock = bool(args.mock or not args.live_url)
    live_url = str(args.live_url or "http://127.0.0.1:8081/v1")
    metrics = asyncio.run(
        run_screener_evaluation(
            use_mock=use_mock,
            live_url=live_url,
            model_name=args.model,
        )
    )
    print(
        f"EVAL_LOCAL_SCREENER | mode={metrics['mode']} | cases={metrics['cases_total']} "
        f"| json_validity_rate={metrics['json_validity_rate']:.2f} "
        f"| think_tag_leaks={metrics['think_tag_leaks']} "
        f"| candidate_recall={metrics['candidate_recall']:.2f} "
        f"| noise_filter_rate={metrics['noise_filter_rate']:.2f} "
        f"| latency_p50_ms={metrics['latency_p50_ms']:.2f} "
        f"| latency_p95_ms={metrics['latency_p95_ms']:.2f} "
        f"| vram_used_mib={metrics['vram_used_mib']} "
        f"| cloud_iecu={metrics['cloud_iecu']:.1f} "
        f"| GATE_PASS={metrics['GATE_PASS']}",
        flush=True,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0 if metrics["GATE_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
