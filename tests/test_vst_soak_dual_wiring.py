"""Offline tests for 3-tier DualLocalModelRouter wiring in tools/run_vst_session.py & qe-vst-soak.service."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import httpx
import pytest

from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    DeterministicTradingOrchestrator,
    HarnessBridge,
    PreFetchedBundle,
)
from quantum_edge_ml.model_router.backends.transport import AgyProxyTransport
from quantum_edge_ml.model_router.dual_local_router import (
    DualLocalModelRouter,
    DualLocalRouterConfig,
)
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tools.run_vst_session import _render_session_report, build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_vst_session_dual_local_cli_flags_and_defaults() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.enable_dual_local_router is False
    assert defaults.local_critic_url == "http://127.0.0.1:8082/v1"
    assert defaults.local_gpu_model == "gemma-4-e4b-it-q4_k_m"
    assert defaults.local_cpu_model == "qwen3.5-4b"
    assert defaults.cloud_proxy_url.startswith("http://")

    parsed = parser.parse_args(
        [
            "--transport",
            "agy-proxy",
            "--cloud-proxy-url",
            "http://127.0.0.1:8045/v1",
            "--model",
            "hydrogen-medium",
            "--tier2-model",
            "hydrogen-medium",
            "--tier2-escalation-model",
            "hydrogen-medium",
            "--enable-dual-local-router",
            "--local-llm-url",
            "http://127.0.0.1:8081/v1",
            "--local-critic-url",
            "http://127.0.0.1:8082/v1",
            "--local-gpu-model",
            "gemma-4-e4b-it-q4_k_m",
            "--local-cpu-model",
            "qwen3.5-4b",
            "--enable-local-critic",
        ]
    )
    assert parsed.enable_dual_local_router is True
    assert parsed.transport == "agy-proxy"
    assert parsed.model == "hydrogen-medium"
    assert parsed.tier2_model == "hydrogen-medium"
    assert parsed.tier2_escalation_model == "hydrogen-medium"
    assert parsed.local_llm_url == "http://127.0.0.1:8081/v1"
    assert parsed.local_critic_url == "http://127.0.0.1:8082/v1"
    assert parsed.enable_local_critic is True


def _make_sample_bundle(symbol: str = "BNBUSDT", price: float = 600.0) -> PreFetchedBundle:
    bars = [
        {"ts": 1_795_000_000_000 + i * 900_000, "open": price, "high": price * 1.002, "low": price * 0.998, "close": price, "volume": 250.0}
        for i in range(40)
    ]
    return PreFetchedBundle(
        snapshot_id="snap-dual-test",
        vst_status={
            "allowed_symbols": [symbol],
            "balance_free_vst": 5000.0,
            "equity_vst": 5000.0,
            "open_positions": [],
            "open_orders": [],
            "open_positions_count": 0,
            "open_orders_count": 0,
        },
        contexts_by_symbol={
            symbol: {
                "market_snapshot": {
                    "symbol": symbol,
                    "last_price": price,
                    "bid": price * 0.9999,
                    "ask": price * 1.0001,
                    "spread_bps": 2.0,
                    "is_stale": False,
                },
                "ohlcv_by_tf": {"15m": bars, "1h": bars, "4h": bars},
                "derivatives": {"mark_price": price, "funding_rate": 0.0001, "open_interest": 100_000.0},
            }
        },
        fetch_ms=5.0,
        market_leader={"px": 62000.0, "chg_15m_bps": 15.0, "chg_4h_bps": 80.0, "trend": "UP"},
    )


class _DummyPaperClient:
    def set_leverage(self, symbol: str, leverage: int, **kwargs: Any) -> dict[str, Any]:
        return {"symbol": symbol, "leverage": leverage}

    def create_order(self, **kwargs: Any) -> dict[str, Any]:
        return {"id": "paper-ord-001", "status": "open", "info": kwargs}

    def fetch_positions(self, symbols: Any = None) -> list[dict[str, Any]]:
        return []

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return []


def test_three_tier_vst_cycle_gpu_cpu_cloud_veto_and_report_telemetry(tmp_path: Path) -> None:
    gpu_calls: list[dict[str, Any]] = []
    cpu_calls: list[dict[str, Any]] = []
    cloud_calls: list[dict[str, Any]] = []
    cloud_mode = {"mode": "safe_long"}

    def gpu_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        gpu_calls.append(body)
        screen = {
            "stage1_action": "DRILL_DOWN",
            "candidate_symbol": "BNBUSDT",
            "hold_blocker_code": "NONE",
            "market_regime_summary": "Uptrend",
            "candidate_rationale": "Positive aligned edge",
            "thesis_status": "NEW",
            "confidence": 0.85,
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(screen)}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 40, "total_tokens": 220},
            },
        )

    def cpu_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cpu_calls.append(body)
        # CPU critic must NEVER receive image_url
        for m in body.get("messages") or []:
            assert not isinstance(m.get("content"), list)
        verdict = {
            "approved": True,
            "severity": "PASS",
            "counter_thesis_risk": "Acceptable 50x buffer.",
            "suggested_size_mult": 1.0,
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(verdict)}}],
                "usage": {"prompt_tokens": 140, "completion_tokens": 30, "total_tokens": 170},
            },
        )

    def cloud_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cloud_calls.append(body)
        if cloud_mode["mode"] == "down":
            raise httpx.ConnectError("Connection refused to :8045")
        if cloud_mode["mode"] == "liq_trap":
            # SL is 585.0 (-250 bps) while 50x isolated liquidation is ~-145.8 bps -> liq_before_sl=True!
            dec = {
                "regime_read": "Bullish continuation",
                "primary_edge": "Breakout momentum",
                "counter_thesis": "Wide stop risk",
                "action": "OPEN_LONG",
                "symbol": "BNBUSDT",
                "order_type": "LIMIT",
                "entry_price": 600.0,
                "sl_price": 585.0,
                "tp_price": 620.0,
                "margin_vst": 200.0,
                "leverage": 50,
                "risk_score": 0.3,
                "conviction": 0.85,
                "thesis_status": "NEW",
                "confidence": 0.85,
            }
        else:
            # Safe 50x setup: SL at 596.0 (-66.7 bps << 145.8 bps liq), TP at 612.0 (+200 bps >> costs)
            dec = {
                "regime_read": "Bullish continuation",
                "primary_edge": "Clean breakout",
                "counter_thesis": "Minor resistance",
                "action": "OPEN_LONG",
                "symbol": "BNBUSDT",
                "order_type": "LIMIT",
                "entry_price": 600.0,
                "sl_price": 596.0,
                "tp_price": 612.0,
                "margin_vst": 200.0,
                "leverage": 50,
                "risk_score": 0.25,
                "conviction": 0.85,
                "thesis_status": "NEW",
                "confidence": 0.86,
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": json.dumps(dec)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 90, "total_tokens": 590},
            },
        )

    async def _run() -> None:
        usage_ledger = UsageLedger(tmp_path / "usage.sqlite3")
        order_ledger = OrderLedger(tmp_path / "orders.sqlite3")
        order_fsm = OrderThesisFSMStore(tmp_path / "orders.sqlite3")
        risk_guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x(symbols=("BNBUSDT",)))
        executor = LeanExecutor(_DummyPaperClient(), order_ledger, risk_guard, order_fsm=order_fsm)
        bridge = HarnessBridge(executor, journal_path=tmp_path / "journal.jsonl")
        venue_profile = build_venue_profile("BINGX_VST")

        cloud_http_client = httpx.AsyncClient(transport=httpx.MockTransport(cloud_handler))
        cloud_transport = AgyProxyTransport(
            usage_ledger,
            base_url="http://127.0.0.1:8045/v1",
            http_client=cloud_http_client,
            record_to_ledger=True,
            preserve_explicit_model_alias=True,
        )
        dual_cfg = DualLocalRouterConfig(
            gpu_url="http://127.0.0.1:8081/v1",
            cpu_url="http://127.0.0.1:8082/v1",
            dual_enabled=True,
            gpu_model="gemma-4-e4b-it-q4_k_m",
            cpu_model="qwen3.5-4b",
            cloud_model="hydrogen-medium",
            cloud_url="http://127.0.0.1:8045/v1",
        )
        dual_router = DualLocalModelRouter(
            config=dual_cfg,
            ledger=usage_ledger,
            cloud_transport=cloud_transport,
            gpu_http_transport=httpx.MockTransport(gpu_handler),
            cpu_http_transport=httpx.MockTransport(cpu_handler),
            gpu_vram_reader=lambda: 5120,
            cpu_vram_reader=lambda: 0,
        )
        orch = DeterministicTradingOrchestrator(
            transport=cloud_transport,
            ledger=usage_ledger,
            bridge=bridge,
            position_sizer=None,
            order_fsm=order_fsm,
            venue_profile=venue_profile,
            enable_scenario_ev_pre_filter=False,
            local_transport=dual_router.gpu_transport,
            dual_local_router=dual_router,
            enable_local_stage1=True,
            enable_adversarial_critic=True,
            model_id="hydrogen-medium",
            tier2_escalation_model_id="hydrogen-medium",
        )

        try:
            # 1) Safe 3-tier cycle: GPU Stage-1 -> Cloud hydrogen-medium -> CPU Critic (with risk brief)
            audit_ok = await orch.run_decision_cycle(_make_sample_bundle())
            assert audit_ok.validator_passed is True
            assert len(gpu_calls) == 1
            assert len(cloud_calls) == 1
            assert cloud_calls[0]["model"] == "gemini-4-hydrogen-medium"
            assert len(cpu_calls) == 1
            assert "RISK_BRIEF" in cpu_calls[0]["messages"][1]["content"]
            assert "positive_ev_after_costs=True" in cpu_calls[0]["messages"][1]["content"]
            assert audit_ok.decision_payload["deterministic_risk_brief"]["liq_before_sl"] is False

            # 2) Deterministic local VETO when liq_before_sl=True (CPU critic skipped, order rejected)
            cloud_mode["mode"] = "liq_trap"
            audit_veto = await orch.run_decision_cycle(_make_sample_bundle())
            assert audit_veto.validator_passed is False
            assert audit_veto.validator_reason == "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL"
            assert audit_veto.execution_result == {
                "status": "REJECTED",
                "reason": "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL",
            }
            assert len(cpu_calls) == 1  # deterministic VETO fired before CPU critic

            # 3) Cloud :8045 unreachable -> fail-closed HOLD without crashing session
            cloud_mode["mode"] = "down"
            audit_fc = await orch.run_decision_cycle(_make_sample_bundle())
            assert audit_fc.validator_passed is False
            assert str(audit_fc.validator_reason).startswith("CLOUD_ARBITER_UNAVAILABLE_FAIL_CLOSED")
            assert audit_fc.decision_payload["action"] == "HOLD"

            telem = dual_router.telemetry_snapshot()
            assert telem["gpu_calls"] == 3
            assert telem["cpu_calls"] == 1
            assert telem["cloud_calls"] == 2
            assert telem["deterministic_local_vetos"] == 1
            assert telem["fail_closed_events"] == 1
            assert telem["peak_vram_mib"] == pytest.approx(5120.0)

            md = _render_session_report(
                {
                    "session_status": "COMPLETED",
                    "dual_router_telemetry": telem,
                }
            )
            assert "## 2B. 3-Tier Router Telemetry" in md
            assert "gemma-4-e4b-it-q4_k_m" in md
            assert "qwen3.5-4b" in md
            assert "hydrogen-medium" in md
            assert "deterministic_local_vetos=`1`" in md
            assert "fail_closed_events=`1`" in md
        finally:
            await dual_router.close()
            await cloud_http_client.aclose()
            order_fsm.close()
            usage_ledger.close()

    asyncio.run(_run())


def test_qe_vst_soak_service_dual_6h_unit_and_systemd_verify() -> None:
    unit_path = REPO_ROOT / "deploy" / "systemd" / "user" / "qe-vst-soak.service"
    text = unit_path.read_text(encoding="utf-8")

    # Legacy codex / gpt-6.1-terra / single local llm service must be completely absent
    assert "codex-direct" not in text
    assert "gpt-6.1-terra" not in text
    assert "--codex-" not in text
    assert "qe-local-llm.service" not in text

    # Required 6h 3-tier dual-local soak directives
    for required in (
        "After=qe-local-llm-dual.target qe-local-llm-gpu.service qe-local-llm-cpu.service qe-market-hub.service",
        "Requires=qe-local-llm-gpu.service qe-local-llm-cpu.service qe-market-hub.service",
        "Environment=REAL_TRADING=false",
        "Environment=QE_VENUE_ID=BINGX_VST",
        "Environment=QE_LLM_DUAL_ENABLED=true",
        "Environment=QE_LLM_GPU_URL=http://127.0.0.1:8081/v1",
        "Environment=QE_LLM_CPU_URL=http://127.0.0.1:8082/v1",
        "Environment=QE_LLM_CLOUD_MODEL=gemini-4-hydrogen-medium",
        "ExecStartPre=/usr/bin/mkdir -p /dev/shm/quantumedge/qe_dual_6h %h/QuantumEdge/reports/soak_6h",
        "--duration-minutes 360",
        "--transport agy-proxy",
        "--model gemini-4-hydrogen-medium",
        "--tier2-model gemini-4-hydrogen-medium",
        "--tier2-escalation-model gemini-4-hydrogen-medium",
        "--enable-dual-local-router",
        "--local-llm-url http://127.0.0.1:8081/v1",
        "--local-critic-url http://127.0.0.1:8082/v1",
        "--enable-local-critic",
        "/dev/shm/quantumedge/qe_dual_6h/usage.sqlite3",
        "%h/QuantumEdge/reports/soak_6h/qe_dual_6h_session.md",
        "--close-on-exit --close-on-crash",
        "--fail-on-foreign-positions",
        "Restart=no",
        "WatchdogSec=90s",
    ):
        assert required in text, f"Missing expected directive in qe-vst-soak.service: {required!r}"

    if shutil.which("systemd-analyze"):
        proc = subprocess.run(
            ["systemd-analyze", "--user", "verify", str(unit_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        # Filter benign unit-not-installed warnings for sibling units not yet symlinked in ~/.config/systemd/user
        stderr_lines = [
            ln for ln in (proc.stderr or "").splitlines()
            if ln.strip()
            and "not found" not in ln.lower()
            and "failed to load" not in ln.lower()
        ]
        assert not [ln for ln in stderr_lines if "error" in ln.lower()], proc.stderr


def test_agy_proxy_short_alias_normalization_and_http_500_body_diagnostics(tmp_path: Path) -> None:
    from quantum_edge_core.contracts.optimization import RequestStatus, ThinkingLevel
    from quantum_edge_ml.model_router.backends.transport import LLMRequest

    seen_models: list[str] = []
    mode = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(str(body.get("model")))
        if mode["fail"]:
            return httpx.Response(
                500,
                json={"error": {"message": "invalid model selection: bad-model-xyz", "type": "server_error"}},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    async def _run() -> None:
        ledger = UsageLedger(tmp_path / "proxy_diag.sqlite3")
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        tr = AgyProxyTransport(
            ledger,
            base_url="http://127.0.0.1:8045/v1",
            http_client=client,
            record_to_ledger=True,
            preserve_explicit_model_alias=True,
        )
        try:
            r1 = await tr.generate(
                LLMRequest(
                    decision_id="alias-1",
                    stage="stage2_drill",
                    model="hydrogen-medium",
                    system_instruction="sys",
                    p2_dynamic_tail="usr",
                    thinking_level=ThinkingLevel.HIGH,
                )
            )
            r2 = await tr.generate(
                LLMRequest(
                    decision_id="alias-2",
                    stage="stage2_drill",
                    model="hydrogen-high",
                    system_instruction="sys",
                    p2_dynamic_tail="usr",
                    thinking_level=ThinkingLevel.MEDIUM,
                )
            )
            assert seen_models == ["gemini-4-hydrogen-medium", "gemini-4-hydrogen-high"]
            assert r1.usage.agy_alias == "gemini-4-hydrogen-medium"
            assert r2.usage.agy_alias == "gemini-4-hydrogen-high"

            mode["fail"] = True
            with pytest.raises(httpx.HTTPStatusError, match="invalid model selection: bad-model-xyz"):
                await tr.generate(
                    LLMRequest(
                        decision_id="err-500",
                        stage="stage2_drill",
                        model="hydrogen-medium",
                        system_instruction="sys",
                        p2_dynamic_tail="usr",
                    )
                )

            rows = ledger.fetch_usage_rows()
            err_rows = [r for r in rows if r["decision_id"] == "err-500"]
            assert len(err_rows) == 1
            assert err_rows[0]["request_status"] == RequestStatus.ERROR.value
            assert "invalid model selection: bad-model-xyz" in str(err_rows[0]["error_code"])
        finally:
            await tr.close()
            await client.aclose()
            ledger.close()

    asyncio.run(_run())

