"""Offline unit & integration tests for Roadmap v2.0 Phase 4 (QE-09):
LocalLlamaCppTransport (GBNF JSON, enable_thinking=False, VRAM guard, zero cloud IECU),
ReasoningEffortRouter cloud escalation & hysteresis, Hybrid Orchestrator Local Stage-1 +
fail-soft Cloud fallback + Post-Stage-2 Adversarial Critic (PASS/WARN/VETO_DATA_CONFLICT),
Offline QLoRA distillation export + live llama-server pause guard, and eval_local_screener CLI.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import subprocess
import uuid
from typing import Any

import httpx
import pytest

from quantum_edge_core.contracts import (
    CritiqueVerdictV1,
    DecisionAuditV1,
    HoldBlockerCode,
    RequestStatus,
    ScenarioEvalV1,
    ScreeningDecisionV1,
    SymbolScenariosV1,
    ThinkingLevel,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.execution import (
    HarnessBridge,
    LeanExecutor,
    LeanRiskGuard,
    OrderLedger,
    PaperExchangeClient,
    RiskConfig,
    build_venue_profile,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ThesisMemoryStore,
)
from quantum_edge_ml.distillation import (
    QLoRAConfig,
    check_live_local_llm_paused,
    export_distillation_jsonl,
    run_offline_qlora_and_export_gguf,
)
from quantum_edge_ml.model_router.backends import (
    ImageAttachment,
    LLMRequest,
    LLMResponse,
    LLMTransport,
    LocalLlamaCppTransport,
)
from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
import tools.eval_local_screener as eval_screener_cli


class _CountingCloudTransport(LLMTransport):
    def __init__(self, ledger: UsageLedger, replies: list[str]) -> None:
        super().__init__(ledger)
        self.replies = list(replies)
        self.stages: list[str] = []

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.stages.append(req.stage)
        txt = self.replies.pop(0)
        rec = UsageRecordV1(
            record_id=f"cloud-{uuid.uuid4().hex[:10]}",
            decision_id=req.decision_id,
            stage=req.stage,
            transport=TransportChannel.AGY_CLI_PROXY,
            model_provider_id=req.model,
            thinking_level=req.thinking_level,
            request_status=RequestStatus.OK,
            provider_input_tokens=500,
            cache_read_tokens=400,
            output_tokens=40,
            thinking_tokens=60,
            total_tokens=600,
            input_chars=1200,
            output_chars=len(txt),
            latency_ms=42.0,
            timeout_ms=5000.0,
        )
        self.ledger.record_usage(rec)
        return LLMResponse(text=txt, usage=rec)

    async def count_tokens(
        self, model: str, text_parts: list[str], images: list[ImageAttachment] | None = None
    ) -> dict[str, int]:
        return {"text_tokens": 0, "image_tokens_media_res": 0, "total_tokens": 0}

    async def close(self) -> None:
        return None


def test_local_llamacpp_transport_gbnf_schema_zero_think_and_zero_cloud_iecu(
    tmp_path: Path,
) -> None:
    ledger = UsageLedger(tmp_path / "qe09_transport.sqlite3")
    captured_bodies: list[dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        reply = {
            "market_regime_summary": "BTCUSDT range-bound; spreads wider than short-term edge.",
            "action": "HOLD",
            "candidate_symbol": None,
            "hold_blocker_code": "SPREAD_EXCEEDS_EDGE",
            "candidate_rationale": "No pair passes net EV floor.",
            "estimated_edge_bps": -3.0,
            "thesis_status": "CONFIRMED",
            "confidence": 0.88,
        }
        content_str = (
            f"<think>hidden leak</think>{json.dumps(reply)}"
            if len(captured_bodies) == 2
            else json.dumps(reply)
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content_str}}],
                "usage": {
                    "prompt_tokens": 1400,
                    "completion_tokens": 75,
                    "total_tokens": 1475,
                },
                "timings": {"cache_n": 1024, "prompt_n": 376, "predicted_n": 75},
            },
        )

    tr = LocalLlamaCppTransport(
        base_url="http://127.0.0.1:8081/v1",
        model_name="qwen3.5-4b-q4_k_m",
        usage_ledger=ledger,
        enable_thinking=False,
        http_transport=httpx.MockTransport(_mock_handler),
        vram_reader=lambda: 4250,
    )
    try:
        assert asyncio.run(tr.health_check()) is True
        vram_mib, vram_ok = tr.check_vram_headroom_mib()
        assert vram_mib == 4250 and vram_ok is True

        parsed, resp = asyncio.run(
            tr.infer_structured(
                decision_id="dec-local-01",
                snapshot_id="snap-01",
                stage="stage1_screen",
                system_prompt="Screen pairs strictly.",
                user_payload={"pairs": ["BTCUSDT", "BNBUSDT"]},
                allowed_symbols=["BTCUSDT", "BNBUSDT"],
                response_model=ScreeningDecisionV1,
            )
        )
        assert parsed.action == "HOLD"
        assert tr.last_had_think_tags is False
        assert resp.usage.transport == TransportChannel.LOCAL_LLAMACPP
        assert resp.usage.cache_read_tokens == 1024
        assert resp.usage.iecu == 0.0

        sent = captured_bodies[0]
        assert sent["cache_prompt"] is True
        assert sent["chat_template_kwargs"]["enable_thinking"] is False
        assert sent["response_format"]["type"] == "json_schema"
        assert sent["response_format"]["json_schema"]["strict"] is True

        branches = sent["response_format"]["json_schema"]["schema"]["oneOf"]
        drill, hold = [b["properties"] for b in branches]
        assert drill["stage1_action"]["const"] == "DRILL_DOWN"
        assert drill["candidate_symbol"] == {"type": "string", "enum": ["BTCUSDT", "BNBUSDT"]}
        assert hold["candidate_symbol"] == {"type": "null"}
        assert "NONE" not in hold["hold_blocker_code"]["enum"]
        assert all(not b["additionalProperties"] and set(b["required"]) == set(b["properties"]) for b in branches)
        assert sent["max_tokens"] == 192

        # Second call simulates an accidental <think>...</think> leak and verifies clean strip + flag
        parsed2, _ = asyncio.run(
            tr.infer_structured(
                decision_id="dec-local-02",
                snapshot_id="snap-02",
                stage="stage1_screen",
                system_prompt="Screen pairs strictly.",
                user_payload={"pairs": ["LINKUSDT"]},
                response_model=ScreeningDecisionV1,
            )
        )
        assert parsed2.hold_blocker_code == HoldBlockerCode.SPREAD_EXCEEDS_EDGE
        assert tr.last_had_think_tags is True
        assert tr.think_tag_leaks_count == 1

        # Add one cloud record and verify cloud_iecu ignores all local calls!
        cloud_rec = UsageRecordV1(
            record_id="cloud-ref-01",
            decision_id="dec-cloud-01",
            stage="stage2_drill",
            transport=TransportChannel.AGY_CLI_PROXY,
            model_provider_id="gemini-4-carbon",
            thinking_level=ThinkingLevel.MEDIUM,
            request_status=RequestStatus.OK,
            provider_input_tokens=1000,
            cache_read_tokens=800,
            output_tokens=50,
            thinking_tokens=50,
            total_tokens=1100,
            latency_ms=120.0,
            timeout_ms=5000.0,
        )
        ledger.record_usage(cloud_rec)
        expected_cloud_iecu = cloud_rec.iecu
        assert expected_cloud_iecu == pytest.approx(200.0 + 40.0 + 500.0)

        summary = ledger.summarize()
        assert summary["local_requests_count"] == 2
        assert summary["cloud_requests_count"] == 1
        assert summary["local_cache_read_tokens"] == 2048
        assert summary["cloud_iecu"] == pytest.approx(740.0)
        assert summary["sum_iecu"] == pytest.approx(740.0)

        # Verify VRAM guard (> 7372 MiB) blocks inference cleanly with NULL token fields & iecu=0.0
        tr_oom = LocalLlamaCppTransport(
            usage_ledger=ledger,
            http_transport=httpx.MockTransport(_mock_handler),
            vram_reader=lambda: 7850,
        )
        try:
            with pytest.raises(RuntimeError, match="VRAM_GUARD_EXCEEDED"):
                asyncio.run(
                    tr_oom.infer_structured(
                        decision_id="dec-oom",
                        snapshot_id="snap-oom",
                        stage="stage1_screen",
                        system_prompt="s",
                        user_payload="u",
                        response_model=ScreeningDecisionV1,
                    )
                )
        finally:
            asyncio.run(tr_oom.close())
    finally:
        asyncio.run(tr.close())
        ledger.close()


def test_hybrid_orchestrator_local_stage1_hold_uses_zero_cloud_calls_and_falls_back_on_error(
    tmp_path: Path,
) -> None:
    u_ledger = UsageLedger(tmp_path / "u_hyb.sqlite3")
    o_ledger = OrderLedger(tmp_path / "o_hyb.sqlite3")
    t_store = ThesisMemoryStore(tmp_path / "t_hyb.sqlite3")
    try:
        paper = PaperExchangeClient()
        guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x())
        bridge = HarnessBridge(LeanExecutor(paper, o_ledger, guard), tmp_path / "j_hyb.jsonl")
        asm = PrefixContextAssembler(thesis_store=t_store, include_images=False)
        bundle = _make_4pair_bundle()

        # 1. Local Stage-1 confident HOLD -> 0 cloud calls and 0.0 cloud_iecu!
        def _local_hold_handler(_req: httpx.Request) -> httpx.Response:
            msg = {
                "market_regime_summary": "Low volatility range across BTC and monitored alts.",
                "action": "HOLD",
                "candidate_symbol": None,
                "hold_blocker_code": "NO_LIQ_ASYMMETRY",
                "candidate_rationale": "No asymmetric liquidation cluster within 1.5%.",
                "estimated_edge_bps": 1.5,
                "thesis_status": "CONFIRMED",
                "confidence": 0.87,
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(msg)}}],
                    "usage": {"prompt_tokens": 1100, "completion_tokens": 60, "total_tokens": 1160},
                    "timings": {"cache_n": 900, "prompt_n": 200, "predicted_n": 60},
                },
            )

        cloud_tr1 = _CountingCloudTransport(u_ledger, replies=[])
        local_tr1 = LocalLlamaCppTransport(
            usage_ledger=u_ledger,
            http_transport=httpx.MockTransport(_local_hold_handler),
            vram_reader=lambda: 4100,
        )
        try:
            orch1 = DeterministicTradingOrchestrator(
                transport=cloud_tr1,
                ledger=u_ledger,
                bridge=bridge,
                assembler=asm,
                local_transport=local_tr1,
                enable_local_stage1=True,
            )
            audit1 = asyncio.run(orch1.run_decision_cycle(bundle, dry_run=True, current_seq=1))
            assert cloud_tr1.stages == []
            assert audit1.validator_reason == "LOCAL_STAGE1_FAST_HOLD"
            assert audit1.decision_payload["action"] == "HOLD"
            assert audit1.decision_payload["stage1_backend"] == "local_llamacpp"

            s1 = u_ledger.summarize()
            assert s1["local_requests_count"] == 1
            assert s1["cloud_requests_count"] == 0
            assert s1["cloud_iecu"] == 0.0
            assert s1["sum_iecu"] == 0.0
        finally:
            asyncio.run(local_tr1.close())

        # 2. Local Stage-1 ConnectError -> fail-soft fallback to Cloud transport without crashing!
        def _local_down_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused on 127.0.0.1:8081", request=request)

        cloud_hold_json = json.dumps(
            {
                "market_regime_summary": "Cloud fallback Stage-1 hold.",
                "action": "HOLD",
                "candidate_symbol": None,
                "hold_blocker_code": "SPREAD_EXCEEDS_EDGE",
                "candidate_rationale": "Fallback screening held cleanly.",
                "estimated_edge_bps": 0.0,
            }
        )
        cloud_tr2 = _CountingCloudTransport(u_ledger, replies=[cloud_hold_json])
        local_tr2 = LocalLlamaCppTransport(
            usage_ledger=u_ledger,
            http_transport=httpx.MockTransport(_local_down_handler),
            vram_reader=lambda: 4100,
        )
        try:
            orch2 = DeterministicTradingOrchestrator(
                transport=cloud_tr2,
                ledger=u_ledger,
                bridge=bridge,
                assembler=asm,
                local_transport=local_tr2,
                enable_local_stage1=True,
            )
            audit2 = asyncio.run(orch2.run_decision_cycle(bundle, dry_run=True, current_seq=2))
            assert cloud_tr2.stages == ["stage1_screen"]
            assert audit2.validator_passed is True
            assert audit2.validator_reason == "STAGE1_FAST_HOLD"
            assert audit2.decision_payload["stage1_backend"] == "cloud_fallback"
        finally:
            asyncio.run(local_tr2.close())
    finally:
        t_store.close()
        u_ledger.close()


def test_local_adversarial_critic_pass_warn_and_veto_data_conflict(
    tmp_path: Path,
) -> None:
    u_ledger = UsageLedger(tmp_path / "u_crit.sqlite3")
    o_ledger = OrderLedger(tmp_path / "o_crit.sqlite3")
    t_store = ThesisMemoryStore(tmp_path / "t_crit.sqlite3")
    try:
        guard = LeanRiskGuard(
            RiskConfig.for_qe_isolated_50x(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"))
        )
        asm = PrefixContextAssembler(thesis_store=t_store, include_images=False)
        bundle = _make_4pair_bundle()

        s1_drill_btc = {
            "market_regime_summary": "BTCUSDT bullish breakout setup.",
            "action": "DRILL_DOWN",
            "candidate_symbol": "BTCUSDT",
            "hold_blocker_code": "NONE",
            "candidate_rationale": "Strong orderflow + tight spread.",
            "estimated_edge_bps": 28.0,
            "thesis_status": "NEW",
            "confidence": 0.85,
        }
        btc_px = float(bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["last_price"])
        s2_open_long = json.dumps(
            {
                "regime_read": "BTCUSDT 4h/1h bullish expansion",
                "primary_edge": "Positive EV_net breakout above liquidity shelf",
                "counter_thesis": "Sudden funding spike could stall continuation",
                "invalidation_price": round(btc_px * 0.985, 2),
                "action": "OPEN_LONG",
                "symbol": "BTCUSDT",
                "hold_blocker_code": "NONE",
                "thesis_status": "NEW",
                "confidence": 0.82,
                "evidence_refs": ["BTCUSDT:15m"],
                "order_type": "LIMIT",
                "entry_price": btc_px,
                "sl_price": round(btc_px * 0.99, 2),
                "tp_price": round(btc_px * 1.02, 2),
                "margin_vst": 400.0,
                "leverage": 10,
                "qty": None,
            }
        )

        def _run_with_critic_verdict(
            verdict_dict: dict[str, Any],
        ) -> tuple[DecisionAuditV1, list[dict[str, Any]]]:
            paper = PaperExchangeClient()
            bridge = HarnessBridge(
                LeanExecutor(paper, o_ledger, guard),
                tmp_path / f"j_{verdict_dict['severity']}.jsonl",
            )

            def _handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                schema_name = (
                    (body.get("response_format") or {}).get("json_schema") or {}
                ).get("name", "")
                if "CritiqueVerdict" in schema_name or "adversarial_critic" in schema_name:
                    out_obj = verdict_dict
                else:
                    out_obj = s1_drill_btc
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": json.dumps(out_obj)}}],
                        "usage": {"prompt_tokens": 600, "completion_tokens": 50, "total_tokens": 650},
                        "timings": {"cache_n": 400, "prompt_n": 200, "predicted_n": 50},
                    },
                )

            cloud_tr = _CountingCloudTransport(u_ledger, replies=[s2_open_long])
            local_tr = LocalLlamaCppTransport(
                usage_ledger=u_ledger,
                http_transport=httpx.MockTransport(_handler),
                vram_reader=lambda: 4200,
            )
            try:
                orch = DeterministicTradingOrchestrator(
                    transport=cloud_tr,
                    ledger=u_ledger,
                    bridge=bridge,
                    assembler=asm,
                    venue_profile=build_venue_profile("BINGX_VST"),
                    local_transport=local_tr,
                    enable_local_stage1=True,
                    enable_adversarial_critic=True,
                )
                audit = asyncio.run(orch.run_decision_cycle(bundle, dry_run=False))
                return audit, list(paper.submitted_orders)
            finally:
                asyncio.run(local_tr.close())

        # 1. PASS -> 1.0x margin (400.0 VST) and order submitted
        audit_pass, orders_pass = _run_with_critic_verdict(
            {
                "approved": True,
                "severity": "PASS",
                "counter_thesis_risk": "Aligned across HTF and microstructure.",
                "suggested_size_mult": 1.0,
            }
        )
        assert audit_pass.validator_passed is True
        assert len(orders_pass) >= 1
        assert audit_pass.decision_payload["margin_vst"] == pytest.approx(400.0)

        # 2. WARN -> suggested_size_mult=0.5 halves margin & exchange order amount!
        audit_warn, orders_warn = _run_with_critic_verdict(
            {
                "approved": True,
                "severity": "WARN",
                "counter_thesis_risk": "Elevated OI crowding warrants 0.5x size.",
                "suggested_size_mult": 0.5,
            }
        )
        assert audit_warn.validator_passed is True
        assert len(orders_warn) >= 1
        assert audit_warn.decision_payload["margin_vst"] == pytest.approx(200.0)
        # The hard 40 VST writer cap can bind the PASS size before the critic WARN multiplier.
        assert 0 < orders_warn[0]["amount"] <= orders_pass[0]["amount"]
        assert audit_warn.decision_payload["critic_verdict"]["severity"] == "WARN"

        # 3. VETO_DATA_CONFLICT -> blocked with LOCAL_CRITIC_VETO_DATA_CONFLICT, 0 orders!
        audit_veto, orders_veto = _run_with_critic_verdict(
            {
                "approved": False,
                "severity": "VETO_DATA_CONFLICT",
                "counter_thesis_risk": "Severe divergence between spot basis and perp CVD.",
                "suggested_size_mult": 0.25,
            }
        )
        assert audit_veto.validator_passed is False
        assert audit_veto.validator_reason == "LOCAL_CRITIC_VETO_DATA_CONFLICT"
        assert len(orders_veto) == 0
        assert audit_veto.decision_payload["critic_verdict"]["severity"] == "VETO_DATA_CONFLICT"
    finally:
        t_store.close()
        u_ledger.close()


def test_reasoning_router_hysteresis_and_carbon_vs_neon_cap() -> None:
    scores = [0.64, 0.67, 0.63, 0.72, 0.62, 0.58, 0.92]

    r_carbon = ReasoningEffortRouter(model_id="gemini-4-carbon", hysteresis=0.05)
    r_neon = ReasoningEffortRouter(model_id="gemini-4-neon", hysteresis=0.05)

    levels_carbon = [r_carbon.select_level_from_score("BTCUSDT", d)[1] for d in scores]
    levels_neon = [r_neon.select_level_from_score("BTCUSDT", d)[1] for d in scores]

    assert levels_carbon == [
        ThinkingLevel.MEDIUM,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.HIGH,
        ThinkingLevel.HIGH,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.HIGH,  # gemini-4-carbon clamps xhigh -> high!
    ]
    assert levels_neon == [
        ThinkingLevel.MEDIUM,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.HIGH,
        ThinkingLevel.HIGH,
        ThinkingLevel.MEDIUM,
        ThinkingLevel.XHIGH,  # gemini-4-neon unlocks xhigh!
    ]

    # Verify deterministic cloud escalation rules
    hold_conf = ScreeningDecisionV1(
        market_regime_summary="Quiet range.",
        action="HOLD",
        hold_blocker_code=HoldBlockerCode.NO_LIQ_ASYMMETRY,
        candidate_rationale="Flat orderflow.",
        confidence=0.85,
    )
    assert r_carbon.should_escalate_to_cloud(screen=hold_conf) == (
        False,
        "LOCAL_STAGE1_SUFFICIENT_HOLD",
    )
    assert r_carbon.should_escalate_to_cloud(screen=hold_conf, force_macro_sync=True) == (
        True,
        "SCHEDULED_MACRO_SYNC",
    )

    drill = ScreeningDecisionV1(
        market_regime_summary="SUI breakout.",
        action="DRILL_DOWN",
        candidate_symbol="SUIUSDT",
        candidate_rationale="Strong positive EV.",
    )
    assert r_carbon.should_escalate_to_cloud(screen=drill) == (
        True,
        "LOCAL_STAGE1_CANDIDATE",
    )

    weak_pos = ScreeningDecisionV1(
        market_regime_summary="Reversal risk on open position.",
        action="HOLD",
        hold_blocker_code=HoldBlockerCode.ACTIVE_POSITION_ON_TRACK,
        candidate_rationale="Momentum fading.",
        thesis_status="WEAKENED",
        confidence=0.80,
    )
    assert r_carbon.should_escalate_to_cloud(screen=weak_pos, open_positions_count=1) == (
        True,
        "LOCAL_POSITION_ALERT",
    )

    low_conf_hold = ScreeningDecisionV1(
        market_regime_summary="Uncertain setup.",
        action="HOLD",
        hold_blocker_code=HoldBlockerCode.CONFLICTING_HTF_REGIME,
        candidate_rationale="Uncertain local read.",
        confidence=0.62,
    )
    high_ev_scen = {
        "BNBUSDT": SymbolScenariosV1(
            symbol="BNBUSDT",
            long_eval=ScenarioEvalV1(
                symbol="BNBUSDT",
                direction="LONG",
                recommended_order_type="LIMIT",
                ev_net_market_bps=4.0,
                ev_net_limit_filled_bps=18.0,
                ev_uncond_limit_bps=12.96,
                best_ev_bps=12.96,
                payoff_ratio=2.0,
                risk_asymmetry=2.4,
                rt_cost_market_bps=30.0,
                rt_cost_limit_bps=16.0,
                passes_ev_floor=True,
            ),
            short_eval=ScenarioEvalV1(
                symbol="BNBUSDT",
                direction="SHORT",
                recommended_order_type="LIMIT",
                ev_net_market_bps=-15.0,
                ev_net_limit_filled_bps=-8.0,
                ev_uncond_limit_bps=-5.76,
                best_ev_bps=-5.76,
                payoff_ratio=1.2,
                risk_asymmetry=0.6,
                rt_cost_market_bps=30.0,
                rt_cost_limit_bps=16.0,
                passes_ev_floor=False,
            ),
        )
    }
    assert r_carbon.should_escalate_to_cloud(
        screen=low_conf_hold, scenarios_by_symbol=high_ev_scen
    ) == (True, "LOW_CONF_HIGH_EV_ESCALATION")


def test_qlora_export_from_usage_ledger_and_live_server_pause_guard(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "distill_ledger.sqlite3"
    journal_path = tmp_path / "distill_journal.jsonl"
    out_jsonl = tmp_path / "chatml_train.jsonl"

    ledger = UsageLedger(db_path)
    try:
        # 2 valid teacher records
        for idx in (1, 2):
            ledger.record_decision_audit(
                DecisionAuditV1(
                    decision_id=f"valid-{idx}",
                    snapshot_id=f"snap-{idx}",
                    context_hash="ctxhash12345678",
                    prefix_hash="pfxhash12345678",
                    model_provider_id="gemini-4-neon",
                    thinking_level=ThinkingLevel.HIGH,
                    complexity_score=0.74,
                    usage_record_ids=[f"u-{idx}"],
                    decision_payload={
                        "action": "OPEN_LONG",
                        "symbol": "BNBUSDT",
                        "order_type": "LIMIT",
                        "entry_price": 620.0,
                        "sl_price": 612.0,
                        "tp_price": 638.0,
                        "confidence": 0.84,
                        "regime_read": "BNB 4h uptrend",
                        "primary_edge": "Positive EV_net + real OI expansion",
                        "counter_thesis": "BTC pullback risk",
                    },
                    validator_passed=True,
                    validator_reason="OK",
                    execution_result={"status": "FILLED"},
                    outcome_pnl_vst=18.5,
                )
            )
        # 1 failed validator record (must be filtered out)
        ledger.record_decision_audit(
            DecisionAuditV1(
                decision_id="invalid-val-0",
                snapshot_id="snap-bad",
                context_hash="ctxhash12345678",
                prefix_hash="pfxhash12345678",
                model_provider_id="gemini-4-carbon",
                thinking_level=ThinkingLevel.MEDIUM,
                usage_record_ids=[],
                decision_payload={"action": "OPEN_LONG", "symbol": "BNBUSDT"},
                validator_passed=False,
                validator_reason="LOCAL_CRITIC_VETO_DATA_CONFLICT",
                execution_result={"status": "REJECTED"},
            )
        )
        # 1 journal-rejected trade (must be filtered out)
        ledger.record_decision_audit(
            DecisionAuditV1(
                decision_id="journal-rej-1",
                snapshot_id="snap-jbad",
                context_hash="ctxhash12345678",
                prefix_hash="pfxhash12345678",
                model_provider_id="gemini-4-carbon",
                thinking_level=ThinkingLevel.MEDIUM,
                usage_record_ids=[],
                decision_payload={"action": "OPEN_SHORT", "symbol": "LINKUSDT"},
                validator_passed=True,
                validator_reason="OK",
                execution_result={"status": "SUBMITTED"},
            )
        )
        journal_path.write_text(
            json.dumps({"decision_id": "journal-rej-1", "status": "REJECTED"}) + "\n",
            encoding="utf-8",
        )
    finally:
        ledger.close()

    res = export_distillation_jsonl(
        db_path, out_jsonl, min_samples=2, journal_path=journal_path
    )
    assert res["exported_count"] == 2
    assert res["meets_min_samples"] is True
    assert res["written"] is True
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    row0 = json.loads(lines[0])
    assert [m["role"] for m in row0["messages"]] == ["system", "user", "assistant"]
    assert json.loads(row0["messages"][2]["content"])["symbol"] == "BNBUSDT"

    # Bind an ephemeral localhost listener to simulate live llama-server holding VRAM
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = int(srv.getsockname()[1])
    try:
        assert check_live_local_llm_paused("127.0.0.1", port) is False
        cfg = QLoRAConfig(live_server_host="127.0.0.1", live_server_port=port)
        with pytest.raises(RuntimeError, match="LIVE_LLAMA_SERVER_RUNNING_PAUSE_REQUIRED"):
            run_offline_qlora_and_export_gguf(out_jsonl, cfg)
    finally:
        srv.close()
    assert check_live_local_llm_paused("127.0.0.1", port) is True


def test_eval_local_screener_mock_cli_passes_all_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "screener_eval.json"
    rc = eval_screener_cli.main(["--mock", "--out-json", str(out_json)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "EVAL_LOCAL_SCREENER" in stdout
    assert "GATE_PASS=True" in stdout

    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    assert metrics["cases_total"] == 20
    assert metrics["candidates_total"] == 6
    assert metrics["noise_total"] == 14
    assert metrics["json_validity_rate"] == 1.0
    assert metrics["think_tag_leaks"] == 0
    assert metrics["candidate_recall"] >= 0.95
    assert metrics["noise_filter_rate"] >= 0.85
    assert metrics["cloud_iecu"] == 0.0
    assert metrics["GATE_PASS"] is True

    # Verify deploy/scripts/start_local_llm.sh --print-cmd flags and P0/P1 token ceiling
    script_path = Path(__file__).resolve().parents[1] / "deploy" / "scripts" / "start_local_llm.sh"
    proc = subprocess.run(
        [str(script_path), "--print-cmd"],
        capture_output=True,
        text=True,
        check=True,
    )
    cmd_str = proc.stdout
    assert "--n-gpu-layers 99" in cmd_str
    assert "--ctx-size 8192" in cmd_str
    assert "--flash-attn on" in cmd_str
    assert "--cache-type-k q8_0" in cmd_str
    assert "enable_thinking" in cmd_str

    t_store = ThesisMemoryStore(tmp_path / "tok_qe09.sqlite3")
    try:
        asm = PrefixContextAssembler(thesis_store=t_store, include_images=False)
        s1 = asm.assemble_stage1(bundle=_make_4pair_bundle(), trigger_summary="QE09_TOK")
        p0_tok = estimate_gemini_sp_tokens(s1.p0_static)
        p1_tok = estimate_gemini_sp_tokens(s1.p1_slow)
        assert p0_tok >= 4_096
        assert (p0_tok + p1_tok) <= 7_500
    finally:
        t_store.close()
