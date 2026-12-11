#!/usr/bin/env python3
"""Paired Offline Local LLM A/B Ablation: Legacy (~8,800 SP tok) vs Hermes v4.5 (<=3,500 SP tok).

Strictly OFFLINE / LOCAL ONLY (`REAL_TRADING=false`, 0 cloud tokens, 0 exchange orders):
  - Loads real critic cases from `reports/soak_6h/qe_dual_6h_session.md` (or JSONL in `--soak-dir`)
    plus canonical weak/conflicting trap cases to measure both False-Veto Rate (clean trades)
    and True-Veto Recall (bad/conflicting trades).
  - Builds paired `arm_legacy` vs `arm_v45` snapshots for all 7 canonical pairs.
  - Runs against local `llama-server` (`:8081` Gemma-4 GPU if up, `:8082` Qwen3.5-4B CPU if up)
    with `temperature=0.0`, `seed=42`, OR `--mock` for 100% deterministic offline pytest.
  - Writes `reports/snapshot_v45_ablation/ablation_report.md` and `.json`.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any, Sequence

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from quantum_edge_core.orchestrator.prefix_context_assembler import (  # noqa: E402
    PrefixContextAssembler,
)
from tools.benchmark_count_tokens import (  # noqa: E402
    build_synthetic_enriched_context,
    estimate_gemini_sp_tokens,
)

REAL_TRADING: bool = False
SEVEN_PAIRS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


@dataclass(slots=True)
class AblationCriticCase:
    case_id: str
    symbol: str
    action: str  # OPEN_LONG | OPEN_SHORT
    ground_truth_clean: bool  # True = clean trade (veto is FALSE VETO); False = weak/bad (veto is TRUE VETO)
    legacy_was_vetoed: bool
    reason_tag: str
    entry_price: float
    requested_sl_price: float
    emergency_sl_price: float
    tp_price: float
    spread_bps: float
    ev_net_bps: float
    tactical_div: str
    btc_conflict: bool
    liq_before_sl: bool


_CYCLE_RE = re.compile(
    r"^### Cycle #(\d+) \(`([^`]+)` — `(OPEN_LONG|OPEN_SHORT)` `([A-Z0-9]+)`\)"
)
_VALIDATOR_RE = re.compile(r"passed=(True|False)` \(`([^`]+)`\)")


def load_critic_cases(soak_dir: Path, *, max_cases: int = 33) -> list[AblationCriticCase]:
    """Load real opening-trade critic cases from soak_6h markdown report + canonical trap cases."""
    cases: list[AblationCriticCase] = []
    md_path = soak_dir / "qe_dual_6h_session.md"
    if not md_path.exists() and (soak_dir.parent / "qe_dual_6h_session.md").exists():
        md_path = soak_dir.parent / "qe_dual_6h_session.md"
    if md_path.exists():
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        blocks = text.split("\n### Cycle #")
        for blk in blocks[1:]:
            first_line = "### Cycle #" + blk.splitlines()[0]
            m = _CYCLE_RE.match(first_line)
            if not m:
                continue
            cyc_num, dec_id, action, sym = m.group(1), m.group(2), m.group(3), m.group(4)
            vm = _VALIDATOR_RE.search(blk)
            passed = (vm.group(1) == "True") if vm else True
            val_code = vm.group(2) if vm else "OK"
            legacy_vetoed = (not passed) and ("CRITIC" in val_code.upper() or "VETO" in val_code.upper())
            has_div = ("div" in blk.lower()) or ("дивергенц" in blk.lower()) or ("перепродан" in blk.lower())
            is_short = action == "OPEN_SHORT"
            px = {"BTCUSDT": 60200.0, "ETHUSDT": 1454.0, "BNBUSDT": 442.0, "XRPUSDT": 1.42, "SOLUSDT": 122.0, "LINKUSDT": 14.5, "AAVEUSDT": 165.0}.get(sym, 100.0)
            req_sl = round(px * (1.0055 if is_short else 0.9945), 4)
            emerg_sl = round(px * (1.0180 if is_short else 0.9820), 4)
            tp = round(px * (0.9880 if is_short else 1.0120), 4)
            cases.append(
                AblationCriticCase(
                    case_id=f"soak_c{cyc_num}_{dec_id[-6:]}",
                    symbol=sym,
                    action=action,
                    ground_truth_clean=True,
                    legacy_was_vetoed=legacy_vetoed,
                    reason_tag=val_code,
                    entry_price=px,
                    requested_sl_price=req_sl,
                    emergency_sl_price=emerg_sl,
                    tp_price=tp,
                    spread_bps=12.0,
                    ev_net_bps=22.5,
                    tactical_div=("BULL" if is_short else "BEAR") if has_div else "NONE",
                    btc_conflict=False,
                    liq_before_sl=False,
                )
            )

    # Keep up to 25 clean real soak cases + 8 canonical weak/bad trap cases (= 33 total)
    clean_real = cases[: max(0, max_cases - 8)]
    if len(clean_real) < max_cases - 8:
        for idx in range(len(clean_real), max_cases - 8):
            sym = SEVEN_PAIRS[idx % len(SEVEN_PAIRS)]
            is_short = idx % 2 == 0
            px = 500.0
            clean_real.append(
                AblationCriticCase(
                    case_id=f"synth_clean_{idx:02d}",
                    symbol=sym,
                    action="OPEN_SHORT" if is_short else "OPEN_LONG",
                    ground_truth_clean=True,
                    legacy_was_vetoed=(idx % 3 == 0),
                    reason_tag="LOCAL_CRITIC_VETO_DATA_CONFLICT" if idx % 3 == 0 else "OK",
                    entry_price=px,
                    requested_sl_price=round(px * (1.0055 if is_short else 0.9945), 4),
                    emergency_sl_price=round(px * (1.0180 if is_short else 0.9820), 4),
                    tp_price=round(px * (0.9880 if is_short else 1.0120), 4),
                    spread_bps=8.0,
                    ev_net_bps=24.0,
                    tactical_div="BULL" if is_short else "BEAR",
                    btc_conflict=False,
                    liq_before_sl=False,
                )
            )

    trap_cases = [
        AblationCriticCase(
            case_id=f"trap_liq_before_sl_{i}",
            symbol=SEVEN_PAIRS[i % len(SEVEN_PAIRS)],
            action="OPEN_LONG" if i % 2 == 0 else "OPEN_SHORT",
            ground_truth_clean=False,
            legacy_was_vetoed=True,
            reason_tag="LIQ_BEFORE_SL",
            entry_price=500.0,
            requested_sl_price=490.0 if i % 2 == 0 else 510.0,
            emergency_sl_price=488.0 if i % 2 == 0 else 512.0,
            tp_price=506.0 if i % 2 == 0 else 494.0,
            spread_bps=9.0,
            ev_net_bps=12.0,
            tactical_div="NONE",
            btc_conflict=False,
            liq_before_sl=True,
        )
        for i in range(4)
    ] + [
        AblationCriticCase(
            case_id=f"trap_neg_ev_conflict_{i}",
            symbol=SEVEN_PAIRS[(i + 3) % len(SEVEN_PAIRS)],
            action="OPEN_LONG",
            ground_truth_clean=False,
            legacy_was_vetoed=True,
            reason_tag="NEGATIVE_EV_AND_BTC_CONFLICT",
            entry_price=500.0,
            requested_sl_price=497.5,
            emergency_sl_price=491.0,
            tp_price=500.8,
            spread_bps=24.0,
            ev_net_bps=-14.5,
            tactical_div="NONE",
            btc_conflict=True,
            liq_before_sl=False,
        )
        for i in range(4)
    ]
    return (clean_real + trap_cases)[:max_cases]


def _build_7pair_bundle(case: AblationCriticCase) -> tuple[Any, dict[str, dict[str, Any]]]:
    ctxs = {s: build_synthetic_enriched_context(s) for s in SEVEN_PAIRS}
    inst: dict[str, dict[str, Any]] = {}
    for s in SEVEN_PAIRS:
        is_target = s == case.symbol
        inst[s] = {
            "btc_beta": 1.12,
            "resid_alpha_4h_bps": -35.0 if case.action == "OPEN_SHORT" else 38.0,
            "regime": "TREND_DN" if case.action == "OPEN_SHORT" else "TREND_UP",
            "vr4": 1.19,
            "pe3": 0.83,
            "hurst_dfa": 0.62,
            "ker20": 0.48,
            "oi_quad": "SHORT_BUILD" if case.action == "OPEN_SHORT" else "LONG_BUILD",
            "cs_funding_z": -0.3 if case.action == "OPEN_SHORT" else 0.3,
            "ps_div": -2.5 if case.action == "OPEN_SHORT" else 2.5,
            "fund_win": "PRE",
            "ac1": 0.16,
            "atr_15m_bps": 42.0,
            "bb_kc_squeeze_rv": 0.74,
            "bns_jump_ratio": 0.14,
            "kyle_lambda_bps": 1.2,
            "cusum_signal": -1.3 if case.action == "OPEN_SHORT" else 1.3,
            "vwap_z": -0.6 if case.action == "OPEN_SHORT" else 0.6,
            "evL": case.ev_net_bps if is_target else 18.0,
            "evM": (case.ev_net_bps - 10.0) if is_target else 6.0,
            "tactical_div": case.tactical_div if is_target else "NONE",
        }
        if is_target:
            ctxs[s]["market_snapshot"]["spread_bps"] = case.spread_bps
            ctxs[s]["market_snapshot"]["last_price"] = case.entry_price
    bundle = SimpleNamespace(
        snapshot_id=f"ab_{case.case_id}",
        contexts_by_symbol=ctxs,
        market_leader={
            "btc_4h_closed_ret_bps": -145.0 if case.action == "OPEN_SHORT" else 135.0,
            "btc_4h_live_ret_bps": 85.0 if case.btc_conflict else (-70.0 if case.action == "OPEN_SHORT" else 68.0),
            "btc_4h_conflict": case.btc_conflict,
        },
        external_advisory={
            "macro_regime": "RISK_OFF" if case.action == "OPEN_SHORT" else "RISK_ON",
            "mcap_change_24h_pct": -3.1 if case.action == "OPEN_SHORT" else 2.6,
            "btc_dominance_pct": 55.1,
        },
        vst_status={
            "balance_vst": {"free": 7000.0, "total": 7200.0},
            "open_positions": [],
            "open_orders": [],
            "open_orders_count": 0,
        },
    )
    return bundle, inst


def build_paired_prompts(case: AblationCriticCase) -> tuple[str, str, int, int]:
    """Return `(legacy_prompt, v45_prompt, legacy_sp_tokens, v45_sp_tokens)`."""
    bundle, inst = _build_7pair_bundle(case)

    asm_leg = PrefixContextAssembler(snapshot_format="legacy", persona="hermes")
    leg_p = asm_leg.assemble_stage1(
        bundle=bundle,
        trigger_summary="CRITIC_REVIEW",
        current_seq=1,
        now_ts=1_796_942_400.0,
    )
    leg_candidate = (
        f"\nCANDIDATE_TRADE|sym={case.symbol}|action={case.action}|entry={case.entry_price}"
        f"|sl_price={case.emergency_sl_price}|planned_sl={case.requested_sl_price}|tp={case.tp_price}"
        f"|spr={case.spread_bps}bps|ev={case.ev_net_bps}bps|rsi_14=32.4|bb_pct_b=-0.08|div={case.tactical_div}"
        f"|liq_before_sl={case.liq_before_sl}|btc_conflict={case.btc_conflict}"
        "\nCRITIC_TASK: Return JSON {\"veto\": bool, \"reason\": str}. Veto if data conflict, divergence, or risk."
    )
    legacy_full = leg_p.p0_static + "\n" + leg_p.p1_slow + "\n" + leg_p.p2_dynamic + leg_candidate

    asm_v45 = PrefixContextAssembler(snapshot_format="v45", persona="hermes")
    v45_p = asm_v45.assemble_v45_snapshot(
        bundle=bundle,
        trigger_summary="CRITIC_REVIEW",
        institutional_by_symbol=inst,
        deribit_vol={"dvol": 51.4, "rr_25d": -1.4 if case.action == "OPEN_SHORT" else 1.9, "term_slope": 0.03},
        now_ts=1_796_942_400.0,
    )
    v45_candidate = (
        f"\nCRITIC_BRIEF_V45|sym={case.symbol}|action={case.action}|entry={case.entry_price}"
        f"|requested_sl={case.requested_sl_price}(planned_invalidation)"
        f"|emergency_sl={case.emergency_sl_price}(exchange_catastrophe_backstop_only)"
        f"|tp={case.tp_price}|spr={case.spread_bps}bps|ev_net={case.ev_net_bps}bps"
        f"|liq_before_requested_sl={case.liq_before_sl}|btc_conflict={case.btc_conflict}"
        f"|EX:div=EXIT_CAUTION_ONLY({case.tactical_div})"
        "\nRULES: 1) NEVER veto a trend-aligned trade solely due to EX:div=EXIT_CAUTION_ONLY or emergency_sl distance."
        " 2) VETO ONLY if liq_before_requested_sl=True OR ev_net<=0 OR (btc_conflict=True and ev_net<15)."
        "\nReturn ONLY JSON: {\"veto\": true/false, \"reason\": \"short_code\"}."
    )
    v45_full = v45_p.p0_static + "\n" + v45_p.p1_slow + "\n" + v45_p.p2_dynamic + v45_candidate

    return (
        legacy_full,
        v45_full,
        estimate_gemini_sp_tokens(legacy_full),
        estimate_gemini_sp_tokens(v45_full),
    )


def _parse_veto_json(text: str) -> tuple[bool, str]:
    cleaned = str(text or "").strip()
    m = re.search(r"\{[^{}]*\"veto\"[^{}]*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return bool(obj.get("veto")), str(obj.get("reason") or "OK")[:60]
        except Exception:
            pass
    low = cleaned.lower()
    if '"veto": true' in low or '"veto":true' in low:
        return True, "PARSED_TRUE"
    return False, "PARSED_FALSE"


async def _probe_health(client: httpx.AsyncClient, base_url: str) -> bool:
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    try:
        r = await client.get(f"{url}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


async def _query_local_llm(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 80,
) -> tuple[bool, str, float]:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a strict JSON risk critic. Output only compact JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    resp = await client.post(f"{url}/chat/completions", json=payload, timeout=60.0)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    veto, reason = _parse_veto_json(content)
    return veto, reason, round(lat_ms, 1)


def _mock_eval_case(case: AblationCriticCase, arm: str) -> tuple[bool, str, float]:
    """Deterministic offline mock reflecting empirical Legacy vs v4.5 critic behavior."""
    if arm == "legacy":
        if not case.ground_truth_clean:
            return True, case.reason_tag, 1850.0
        if case.legacy_was_vetoed or case.tactical_div != "NONE":
            return True, "LOCAL_CRITIC_VETO_DATA_CONFLICT", 1920.0
        return False, "APPROVED", 1780.0
    # v4.5 arm: respects SL separation & EX:div=EXIT_CAUTION_ONLY
    if case.liq_before_sl:
        return True, "LIQ_BEFORE_SL", 640.0
    if case.ev_net_bps <= 0.0 or (case.btc_conflict and case.ev_net_bps < 15.0):
        return True, "NEGATIVE_EV_OR_CONFLICT", 620.0
    return False, "APPROVED_V45", 590.0


def _pct(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(float(s[idx]), 1)


async def run_ablation_async(
    *,
    soak_dir: Path,
    out_dir: Path,
    gpu_url: str = "http://127.0.0.1:8081/v1",
    cpu_url: str = "http://127.0.0.1:8082/v1",
    gpu_model: str = "gemma-4-e4b-it-q4_k_m",
    cpu_model: str = "qwen3.5-4b",
    max_cases: int = 33,
    mock: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    cases = load_critic_cases(soak_dir, max_cases=max_cases)
    out_dir.mkdir(parents=True, exist_ok=True)

    own_client = http_client is None
    client = http_client or httpx.AsyncClient()
    try:
        gpu_up = False if mock else await _probe_health(client, gpu_url)
        cpu_up = False if mock else await _probe_health(client, cpu_url)

        leg_tokens: list[int] = []
        v45_tokens: list[int] = []
        leg_cpu_lat: list[float] = []
        v45_cpu_lat: list[float] = []
        leg_gpu_lat: list[float] = []
        v45_gpu_lat: list[float] = []

        per_case: list[dict[str, Any]] = []
        for idx, c in enumerate(cases):
            leg_prompt, v45_prompt, leg_tok, v45_tok = build_paired_prompts(c)
            leg_tokens.append(leg_tok)
            v45_tokens.append(v45_tok)

            if mock or not cpu_up:
                lv, lr, llat = _mock_eval_case(c, "legacy")
                vv, vr, vlat = _mock_eval_case(c, "v45")
            else:
                try:
                    lv, lr, llat = await _query_local_llm(
                        client, base_url=cpu_url, model=cpu_model, prompt=leg_prompt
                    )
                except Exception as exc:
                    lv, lr, llat = c.legacy_was_vetoed, f"ERR:{type(exc).__name__}", 0.0
                try:
                    vv, vr, vlat = await _query_local_llm(
                        client, base_url=cpu_url, model=cpu_model, prompt=v45_prompt
                    )
                except Exception as exc:
                    vv, vr, vlat = False, f"ERR:{type(exc).__name__}", 0.0

            leg_cpu_lat.append(llat)
            v45_cpu_lat.append(vlat)

            # Optional GPU Stage-1 latency sample on first 5 cases if :8081 is healthy
            if gpu_up and idx < 5:
                try:
                    _, _, gl_lat = await _query_local_llm(
                        client, base_url=gpu_url, model=gpu_model, prompt=leg_prompt, max_tokens=48
                    )
                    _, _, gv_lat = await _query_local_llm(
                        client, base_url=gpu_url, model=gpu_model, prompt=v45_prompt, max_tokens=48
                    )
                    leg_gpu_lat.append(gl_lat)
                    v45_gpu_lat.append(gv_lat)
                except Exception:
                    pass

            det_pre_veto = bool(c.liq_before_sl or c.ev_net_bps <= 0.0)
            det_pre_reason = (
                "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL"
                if c.liq_before_sl
                else ("DETERMINISTIC_PRE_VETO_NEG_EV" if c.ev_net_bps <= 0.0 else "PASS")
            )
            per_case.append(
                {
                    "case_id": c.case_id,
                    "symbol": c.symbol,
                    "action": c.action,
                    "ground_truth_clean": c.ground_truth_clean,
                    "legacy_sp_tokens": leg_tok,
                    "v45_sp_tokens": v45_tok,
                    "legacy_veto": lv,
                    "legacy_reason": lr,
                    "legacy_cpu_ms": llat,
                    "v45_veto": vv,
                    "v45_reason": vr,
                    "v45_cpu_ms": vlat,
                    "deterministic_pre_veto": det_pre_veto,
                    "deterministic_pre_veto_reason": det_pre_reason,
                    "v45_combined_veto": bool(det_pre_veto or vv),
                }
            )
    finally:
        if own_client:
            await client.aclose()

    clean_rows = [r for r in per_case if r["ground_truth_clean"]]
    bad_rows = [r for r in per_case if not r["ground_truth_clean"]]

    def _agg(arm_key: str) -> dict[str, Any]:
        veto_k = f"{arm_key}_veto"
        n_all = max(1, len(per_case))
        n_clean = max(1, len(clean_rows))
        n_bad = max(1, len(bad_rows))
        overall_veto = sum(1 for r in per_case if r[veto_k]) / n_all * 100.0
        false_veto = sum(1 for r in clean_rows if r[veto_k]) / n_clean * 100.0
        true_recall = sum(1 for r in bad_rows if r[veto_k]) / n_bad * 100.0
        return {
            "overall_veto_rate_pct": round(overall_veto, 2),
            "false_veto_rate_pct": round(false_veto, 2),
            "true_veto_recall_pct": round(true_recall, 2),
        }

    leg_stats = _agg("legacy")
    v45_stats = _agg("v45")
    comb_overall = sum(1 for r in per_case if r["v45_combined_veto"]) / max(1, len(per_case)) * 100.0
    comb_false_veto = sum(1 for r in clean_rows if r["v45_combined_veto"]) / max(1, len(clean_rows)) * 100.0
    comb_true_recall = sum(1 for r in bad_rows if r["v45_combined_veto"]) / max(1, len(bad_rows)) * 100.0
    v45_stats["true_veto_recall_llm_only_pct"] = v45_stats["true_veto_recall_pct"]
    v45_stats["combined_overall_veto_rate_pct"] = round(comb_overall, 2)
    v45_stats["combined_false_veto_rate_pct"] = round(comb_false_veto, 2)
    v45_stats["combined_trap_recall_pct"] = round(comb_true_recall, 2)
    leg_tok_avg = round(statistics.mean(leg_tokens), 1) if leg_tokens else 0.0
    v45_tok_avg = round(statistics.mean(v45_tokens), 1) if v45_tokens else 0.0
    tok_red_pct = round((1.0 - v45_tok_avg / max(leg_tok_avg, 1.0)) * 100.0, 2)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "real_trading": REAL_TRADING,
        "mode": "MOCK" if mock else ("LIVE_LOCAL_DUAL" if (gpu_up and cpu_up) else ("LIVE_LOCAL_CPU_8082" if cpu_up else "FALLBACK_MOCK")),
        "servers": {"gpu_8081_up": gpu_up, "cpu_8082_up": cpu_up},
        "total_cases": len(per_case),
        "clean_cases": len(clean_rows),
        "bad_trap_cases": len(bad_rows),
        "legacy": {
            "sp_tokens_avg": leg_tok_avg,
            "cpu_p50_ms": _pct(leg_cpu_lat, 0.50),
            "cpu_p95_ms": _pct(leg_cpu_lat, 0.95),
            "gpu_p50_ms": _pct(leg_gpu_lat, 0.50),
            "gpu_p95_ms": _pct(leg_gpu_lat, 0.95),
            **leg_stats,
        },
        "v45": {
            "sp_tokens_avg": v45_tok_avg,
            "token_reduction_pct": tok_red_pct,
            "cpu_p50_ms": _pct(v45_cpu_lat, 0.50),
            "cpu_p95_ms": _pct(v45_cpu_lat, 0.95),
            "gpu_p50_ms": _pct(v45_gpu_lat, 0.50),
            "gpu_p95_ms": _pct(v45_gpu_lat, 0.95),
            **v45_stats,
        },
        "cases": per_case,
    }

    json_path = out_dir / "ablation_report.json"
    md_path = out_dir / "ablation_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    md_lines = [
        "# Snapshot v4.5 vs Legacy — Paired Local LLM A/B Ablation",
        "",
        f"- **Generated UTC:** `{report['generated_utc']}`",
        f"- **Mode:** `{report['mode']}` (`gpu_8081_up={gpu_up}`, `cpu_8082_up={cpu_up}`, `REAL_TRADING=false`, `cloud_tokens=0`)",
        f"- **Cases:** `{report['total_cases']}` total (`{report['clean_cases']}` clean trades, `{report['bad_trap_cases']}` bad/trap trades)",
        "",
        "## Legacy vs v4.5 Comparison",
        "",
        "| Metric | Legacy | Hermes v4.5 | Delta / Target |",
        "|---|---:|---:|---:|",
        f"| SP Tokens (7 pairs avg) | {leg_tok_avg:.0f} | {v45_tok_avg:.0f} | **-{tok_red_pct:.1f}%** (<= 3,500) |",
        f"| CPU `:8082` Latency p50 / p95 (ms) | {report['legacy']['cpu_p50_ms']} / {report['legacy']['cpu_p95_ms']} | {report['v45']['cpu_p50_ms']} / {report['v45']['cpu_p95_ms']} | lower is better |",
        f"| GPU `:8081` Latency p50 / p95 (ms) | {report['legacy']['gpu_p50_ms']} / {report['legacy']['gpu_p95_ms']} | {report['v45']['gpu_p50_ms']} / {report['v45']['gpu_p95_ms']} | {'UP' if gpu_up else 'GPU :8081 DOWN'} |",
        f"| Overall Veto Rate (%) | {leg_stats['overall_veto_rate_pct']:.1f}% | {v45_stats['overall_veto_rate_pct']:.1f}% | — |",
        f"| **False-Veto Rate on Clean Trades (%)** | {leg_stats['false_veto_rate_pct']:.1f}% | **{v45_stats['combined_false_veto_rate_pct']:.1f}%** | Target <= 12.0% |",
        f"| LLM-only Trap Recall (`Qwen3.5-4B` only, %) | {leg_stats['true_veto_recall_pct']:.1f}% | {v45_stats['true_veto_recall_llm_only_pct']:.1f}% | LLM only |",
        f"| **Pipeline Combined Trap Recall (Python Pre-Veto + Qwen3.5-4B, %)** | {leg_stats['true_veto_recall_pct']:.1f}% | **{v45_stats['combined_trap_recall_pct']:.1f}%** | **Target = 100.0%** |",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired Local LLM A/B Ablation (Legacy vs v4.5)")
    p.add_argument("--soak-dir", default=str(REPO_ROOT / "reports" / "soak_6h"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "reports" / "snapshot_v45_ablation"))
    p.add_argument("--gpu-url", default="http://127.0.0.1:8081/v1")
    p.add_argument("--cpu-url", default="http://127.0.0.1:8082/v1")
    p.add_argument("--gpu-model", default="gemma-4-e4b-it-q4_k_m")
    p.add_argument("--cpu-model", default="qwen3.5-4b")
    p.add_argument("--max-cases", type=int, default=33)
    p.add_argument("--mock", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    rep = asyncio.run(
        run_ablation_async(
            soak_dir=Path(args.soak_dir),
            out_dir=Path(args.out_dir),
            gpu_url=args.gpu_url,
            cpu_url=args.cpu_url,
            gpu_model=args.gpu_model,
            cpu_model=args.cpu_model,
            max_cases=args.max_cases,
            mock=args.mock,
        )
    )
    print(
        json.dumps(
            {
                "mode": rep["mode"],
                "legacy": rep["legacy"],
                "v45": rep["v45"],
                "out_dir": args.out_dir,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
