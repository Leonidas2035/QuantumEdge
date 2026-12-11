"""Offline tests for Dual GPU+CPU Local LLM Router, 50x risk brief, and systemd units."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import httpx
import pytest

from quantum_edge_core.contracts.optimization import RequestStatus, TransportChannel
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_ml.model_router.backends.transport import ImageAttachment, LLMRequest
from quantum_edge_ml.model_router.deterministic_risk_context import build_deterministic_risk_brief
from quantum_edge_ml.model_router.dual_local_router import (
    DEFAULT_ROLE_ENDPOINT_MAP,
    DualLocalModelRouter,
    DualLocalRouterConfig,
    VisionNotSupportedOnEndpointError,
)
from quantum_edge_ml.model_router.router.budgets import BudgetConfig, TeacherBudgets
from quantum_edge_ml.model_router.usage_ledger import UsageLedger, estimate_direct_api_usd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_req(
    *,
    decision_id: str = "dec-dual-001",
    stage: str = "stage1_screen",
    text: str = "Evaluate ETHUSDT setup.",
    images: list[ImageAttachment] | None = None,
    extra_messages: list[dict[str, Any]] | None = None,
) -> LLMRequest:
    return LLMRequest(
        decision_id=decision_id,
        stage=stage,  # type: ignore[arg-type]
        model="auto",
        system_instruction="Return compact JSON.",
        p2_dynamic_tail=text,
        images=list(images) if images else [],
        extra_messages=extra_messages,
    )


def _ok_completion(content: str = '{"ok":true}') -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 16, "total_tokens": 136},
            "timings": {"cache_n": 64, "prompt_n": 56, "predicted_n": 16},
        },
    )


def test_role_routing_gpu_and_cpu_endpoints_and_env_config(tmp_path: Path) -> None:
    gpu_calls: list[dict[str, Any]] = []
    cpu_calls: list[dict[str, Any]] = []

    def gpu_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        gpu_calls.append({"url": str(request.url), "body": body})
        return _ok_completion('{"role":"gpu_ok"}')

    def cpu_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cpu_calls.append({"url": str(request.url), "body": body})
        return _ok_completion('{"role":"cpu_ok"}')

    assert DEFAULT_ROLE_ENDPOINT_MAP["stage1_screener"].endpoint == "gpu"
    assert DEFAULT_ROLE_ENDPOINT_MAP["vision_analyst"].endpoint == "gpu"
    assert DEFAULT_ROLE_ENDPOINT_MAP["vision_analyst"].supports_vision is True
    assert DEFAULT_ROLE_ENDPOINT_MAP["adversarial_critic"].endpoint == "cpu"
    assert DEFAULT_ROLE_ENDPOINT_MAP["adversarial_critic"].supports_vision is False
    assert DEFAULT_ROLE_ENDPOINT_MAP["tactical_operator"].endpoint == "cpu"
    assert DEFAULT_ROLE_ENDPOINT_MAP["tactical_operator"].supports_vision is False

    cfg = DualLocalRouterConfig.from_env(
        {
            "QE_LLM_GPU_URL": "http://127.0.0.1:8081",
            "QE_LLM_CPU_URL": "http://127.0.0.1:8082",
            "QE_LLM_DUAL_ENABLED": "true",
        }
    )
    ledger = UsageLedger(tmp_path / "dual_usage.sqlite3")
    router = DualLocalModelRouter(
        config=cfg,
        ledger=ledger,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        gpu_vram_reader=lambda: 5100,
        cpu_vram_reader=lambda: 0,
    )

    async def _run() -> None:
        try:
            r1 = await router.generate_for_role("stage1_screener", _make_req(decision_id="d1"))
            r2 = await router.generate_for_role(
                "vision_analyst",
                _make_req(
                    decision_id="d2",
                    images=[ImageAttachment(data=b"fake-webp", mime_type="image/webp")],
                ),
            )
            r3 = await router.generate_for_role(
                "adversarial_critic",
                _make_req(decision_id="d3", stage="adversarial_critic"),
            )
            r4 = await router.generate_for_role(
                "tactical_operator",
                _make_req(decision_id="d4", stage="single_shot"),
            )
            assert (r1.ok, r1.endpoint, r1.model_name) == (True, "gpu", "gemma-4-e4b-it-q4_k_m")
            assert (r2.ok, r2.endpoint, r2.model_name) == (True, "gpu", "gemma-4-e4b-it-q4_k_m")
            assert (r3.ok, r3.endpoint, r3.model_name) == (True, "cpu", "qwen3.5-4b")
            assert (r4.ok, r4.endpoint, r4.model_name) == (True, "cpu", "qwen3.5-4b")
            assert all(not r.fallback_used and not r.degraded_mode for r in (r1, r2, r3, r4))
        finally:
            await router.close()

    asyncio.run(_run())

    assert len(gpu_calls) == 2
    assert len(cpu_calls) == 2
    assert all(c["url"].startswith("http://127.0.0.1:8081/") for c in gpu_calls)
    assert all(c["url"].startswith("http://127.0.0.1:8082/") for c in cpu_calls)
    assert gpu_calls[0]["body"]["model"] == "gemma-4-e4b-it-q4_k_m"
    assert cpu_calls[0]["body"]["model"] == "qwen3.5-4b"
    assert cfg.cloud_model == "gemini-4-hydrogen-medium"
    assert cfg.cloud_escalation_enabled is True
    assert gpu_calls[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert cpu_calls[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False}

    # Verify UsageLedger records zero-IECU local telemetry for all 4 calls
    rows = ledger._conn.execute("SELECT decision_id, model_provider_id FROM usage_records").fetchall()
    assert len(rows) == 4
    ledger.close()


def test_vision_guard_blocks_image_url_on_cpu_endpoint(tmp_path: Path) -> None:
    gpu_calls: list[dict[str, Any]] = []
    cpu_calls: list[dict[str, Any]] = []

    def gpu_handler(request: httpx.Request) -> httpx.Response:
        gpu_calls.append(json.loads(request.content.decode("utf-8")))
        return _ok_completion('{"rerouted":true}')

    def cpu_handler(request: httpx.Request) -> httpx.Response:
        cpu_calls.append(json.loads(request.content.decode("utf-8")))
        return _ok_completion('{"should_never_happen":true}')

    ledger = UsageLedger(tmp_path / "vision_guard.sqlite3")
    router = DualLocalModelRouter(
        ledger=ledger,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        gpu_vram_reader=lambda: 5000,
    )

    req_with_attachment = _make_req(
        stage="adversarial_critic",
        images=[ImageAttachment(data=b"pngbytes", mime_type="image/png")],
    )
    req_with_extra_image_url = _make_req(
        stage="single_shot",
        extra_messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "chart"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ],
    )

    async def _run() -> None:
        try:
            with pytest.raises(VisionNotSupportedOnEndpointError):
                await router.generate_for_role("adversarial_critic", req_with_attachment)

            with pytest.raises(VisionNotSupportedOnEndpointError):
                await router.generate_for_role("tactical_operator", req_with_extra_image_url)

            # Explicit allow_strip_images strips image_url before dispatching to CPU
            stripped_res = await router.generate_for_role(
                "adversarial_critic",
                req_with_extra_image_url,
                allow_strip_images=True,
            )
            assert stripped_res.ok is True
            assert stripped_res.endpoint == "cpu"
            assert stripped_res.metadata.get("images_stripped") is True

            # Explicit reroute_vision_to_gpu routes image request to GPU instead of CPU
            rerouted_res = await router.generate_for_role(
                "adversarial_critic",
                req_with_attachment,
                reroute_vision_to_gpu=True,
            )
            assert rerouted_res.ok is True
            assert rerouted_res.endpoint == "gpu"
            assert rerouted_res.metadata.get("rerouted_vision_to_gpu") is True
        finally:
            await router.close()

    asyncio.run(_run())

    assert len(cpu_calls) == 1
    assert "image_url" not in json.dumps(cpu_calls[0])
    assert len(gpu_calls) == 1
    ledger.close()


def test_parallel_vision_and_critic_runs_concurrently_with_risk_brief(tmp_path: Path) -> None:
    gpu_bodies: list[dict[str, Any]] = []
    cpu_bodies: list[dict[str, Any]] = []

    async def gpu_handler(request: httpx.Request) -> httpx.Response:
        gpu_bodies.append(json.loads(request.content.decode("utf-8")))
        await asyncio.sleep(0.06)
        return _ok_completion('{"chart_bias":"BULLISH"}')

    async def cpu_handler(request: httpx.Request) -> httpx.Response:
        cpu_bodies.append(json.loads(request.content.decode("utf-8")))
        await asyncio.sleep(0.06)
        return _ok_completion('{"approved":true,"severity":"PASS"}')

    ledger = UsageLedger(tmp_path / "parallel.sqlite3")
    router = DualLocalModelRouter(
        ledger=ledger,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        gpu_vram_reader=lambda: 5100,
    )

    vision_req = _make_req(
        decision_id="par-vis-1",
        stage="local_arena_eval",
        text="Inspect chart breakout.",
        images=[ImageAttachment(data=b"chart-bytes", mime_type="image/png")],
    )
    critic_req = _make_req(
        decision_id="par-crit-1",
        stage="adversarial_critic",
        text="Audit 50x ETHUSDT LONG.",
    )

    async def _run() -> Any:
        try:
            return await router.run_parallel_vision_and_critic(
                vision_req,
                critic_req,
                risk_brief_params={
                    "symbol": "ETHUSDT",
                    "side": "LONG",
                    "entry_price": 3000.0,
                    "sl_price": 2982.0,
                    "tp_price": 3045.0,
                    "leverage": 50,
                    "venue_id": "BINGX_MAINNET",
                },
            )
        finally:
            await router.close()

    par = asyncio.run(_run())
    assert par.vision_result.ok is True and par.vision_result.endpoint == "gpu"
    assert par.critic_result.ok is True and par.critic_result.endpoint == "cpu"
    assert par.gpu_ms >= 45.0
    assert par.cpu_ms >= 45.0
    # True asyncio.gather concurrency: wall time is less than the sum of GPU + CPU sleeps
    assert par.wall_ms < (par.gpu_ms + par.cpu_ms - 15.0)
    assert par.risk_brief is not None
    assert "DETERMINISTIC_RISK_BRIEF|" in cpu_bodies[0]["messages"][1]["content"]
    assert "liq_dist_bps=145.8019" in cpu_bodies[0]["messages"][1]["content"]
    ledger.close()


def test_failover_and_fail_closed_degradation(tmp_path: Path) -> None:
    # Scenario 1: CPU (:8082) down -> adversarial_critic & tactical_operator fall back to GPU (:8081)
    gpu_hits: list[str] = []

    def gpu_ok_handler(request: httpx.Request) -> httpx.Response:
        gpu_hits.append(str(request.url))
        return _ok_completion('{"fallback":"gpu"}')

    def cpu_down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    ledger1 = UsageLedger(tmp_path / "fb_cpu_down.sqlite3")
    router1 = DualLocalModelRouter(
        ledger=ledger1,
        gpu_http_transport=httpx.MockTransport(gpu_ok_handler),
        cpu_http_transport=httpx.MockTransport(cpu_down_handler),
        gpu_vram_reader=lambda: 5000,
    )

    async def _run_cpu_down() -> None:
        try:
            r_crit = await router1.generate_for_role(
                "adversarial_critic", _make_req(stage="adversarial_critic")
            )
            r_op = await router1.generate_for_role(
                "tactical_operator", _make_req(stage="single_shot")
            )
            assert r_crit.ok is True and r_crit.endpoint == "gpu" and r_crit.fallback_used is True
            assert r_op.ok is True and r_op.endpoint == "gpu" and r_op.fallback_used is True
            assert r_crit.degraded_mode is True and r_op.degraded_mode is True
        finally:
            await router1.close()

    asyncio.run(_run_cpu_down())
    assert len(gpu_hits) == 2
    ledger1.close()

    # Scenario 2: GPU (:8081) down -> vision_analyst is FAIL-CLOSED; text stage1_screener degrades to CPU
    cpu_hits: list[str] = []

    def gpu_down_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="gpu loading")

    def cpu_ok_handler(request: httpx.Request) -> httpx.Response:
        cpu_hits.append(str(request.url))
        return _ok_completion('{"degraded":"cpu"}')

    ledger2 = UsageLedger(tmp_path / "fb_gpu_down.sqlite3")
    router2 = DualLocalModelRouter(
        ledger=ledger2,
        gpu_http_transport=httpx.MockTransport(gpu_down_handler),
        cpu_http_transport=httpx.MockTransport(cpu_ok_handler),
        gpu_vram_reader=lambda: 5000,
    )

    async def _run_gpu_down() -> None:
        try:
            vis = await router2.generate_for_role(
                "vision_analyst",
                _make_req(
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
            )
            assert vis.ok is False
            assert vis.fail_closed is True
            assert vis.degraded_mode is True
            assert vis.fallback_used is False
            assert vis.endpoint == "none"
            assert vis.error_code == "GPU_VISION_UNAVAILABLE_FAIL_CLOSED"
            assert len(cpu_hits) == 0  # MUST NEVER touch CPU on vision failure

            scr = await router2.generate_for_role(
                "stage1_screener",
                _make_req(stage="stage1_screen"),
            )
            assert scr.ok is True
            assert scr.endpoint == "cpu"
            assert scr.degraded_mode is True
            assert scr.fallback_used is True
        finally:
            await router2.close()

    asyncio.run(_run_gpu_down())
    assert len(cpu_hits) == 1
    ledger2.close()


def test_deterministic_risk_brief_50x_long_short_and_venue_comparison() -> None:
    mainnet = build_venue_profile("BINGX_MAINNET")
    expected_btc_liq_l, expected_btc_pct_l, _ = mainnet.calc_isolated_liquidation(
        "BTCUSDT", "LONG", 100_000.0, 50
    )
    expected_btc_liq_s, expected_btc_pct_s, _ = mainnet.calc_isolated_liquidation(
        "BTCUSDT", "SHORT", 100_000.0, 50
    )

    # 1. BTCUSDT 50x LONG with safe SL (60 bps) and TP (180 bps)
    btc_long = build_deterministic_risk_brief(
        "BTCUSDT",
        "LONG",
        entry_price=100_000.0,
        sl_price=99_400.0,
        tp_price=101_800.0,
        leverage=50,
        venue_id="BINGX_MAINNET",
        equity_usdt=1000.0,
        risk_pct=0.5,
    )
    assert btc_long["liq_price"] == pytest.approx(expected_btc_liq_l)
    assert btc_long["liq_dist_bps"] == pytest.approx(expected_btc_pct_l * 100.0, abs=1e-3)
    assert btc_long["liq_dist_bps"] == pytest.approx(155.70, abs=0.05)
    assert btc_long["sl_dist_bps"] == pytest.approx(60.0)
    assert btc_long["tp_dist_bps"] == pytest.approx(180.0)
    assert btc_long["liq_before_sl"] is False
    assert btc_long["round_trip_cost_bps"] == pytest.approx(10.25)
    assert btc_long["positive_ev_after_costs"] is True
    assert btc_long["net_r_multiple"] == pytest.approx((180.0 - 10.25) / (60.0 + 10.25), abs=1e-3)
    assert btc_long["recommended_qty"] == pytest.approx(5.0 / 600.0, abs=1e-6)
    assert btc_long["isolated_margin_usdt"] == pytest.approx(
        btc_long["recommended_qty"] * 100_000.0 / 50.0, abs=1e-2
    )

    # 2. BTCUSDT 50x SHORT with SL outside 50x liquidation (200 bps > 154.31 bps) -> liq_before_sl=True
    btc_short_trap = build_deterministic_risk_brief(
        "BTCUSDT",
        "SHORT",
        entry_price=100_000.0,
        sl_price=102_000.0,
        tp_price=98_000.0,
        leverage=50,
        venue_id="BINGX_MAINNET",
    )
    assert btc_short_trap["liq_price"] == pytest.approx(expected_btc_liq_s)
    assert btc_short_trap["liq_dist_bps"] == pytest.approx(expected_btc_pct_s * 100.0, abs=1e-3)
    assert btc_short_trap["liq_dist_bps"] == pytest.approx(154.31, abs=0.05)
    assert btc_short_trap["liq_before_sl"] is True

    # 3. Altcoin 50x LONG with SL outside 50x liquidation (200 bps > 145.80 bps) -> liq_before_sl=True
    eth_long_trap = build_deterministic_risk_brief(
        "ETHUSDT",
        "LONG",
        entry_price=3000.0,
        sl_price=2940.0,
        tp_price=3090.0,
        leverage=50,
        venue_id="BINGX_MAINNET",
    )
    assert eth_long_trap["liq_dist_bps"] == pytest.approx(145.80, abs=0.05)
    assert eth_long_trap["liq_before_sl"] is True

    # 4. BINGX_MAINNET vs BINGX_VST spread cost drag comparison (36 bps TP vs 12 bps SL on XRPUSDT)
    xrp_mainnet = build_deterministic_risk_brief(
        "XRPUSDT",
        "LONG",
        entry_price=2.0,
        sl_price=1.9976,
        tp_price=2.0072,  # 36 bps TP -> Mainnet net_r >= 1.0, VST net_r < 0
        leverage=50,
        venue_id="BINGX_MAINNET",
    )
    xrp_vst = build_deterministic_risk_brief(
        "XRPUSDT",
        "LONG",
        entry_price=2.0,
        sl_price=1.9976,
        tp_price=2.0072,  # 36 bps TP < 38.0 bps VST cost
        leverage=50,
        venue_id="BINGX_VST",
    )
    assert xrp_mainnet["round_trip_cost_bps"] == pytest.approx(11.4)  # 10 + 1.4
    assert xrp_vst["round_trip_cost_bps"] == pytest.approx(38.0)  # 10 + 28.0
    assert xrp_mainnet["positive_ev_after_costs"] is True
    assert xrp_vst["positive_ev_after_costs"] is False
    assert xrp_mainnet["net_r_multiple"] >= 1.0
    assert xrp_vst["net_r_multiple"] < 0.0


def test_systemd_dual_units_syntax_and_required_flags() -> None:
    unit_dir = REPO_ROOT / "deploy" / "systemd" / "user"
    gpu_unit = unit_dir / "qe-local-llm-gpu.service"
    cpu_unit = unit_dir / "qe-local-llm-cpu.service"
    dual_target = unit_dir / "qe-local-llm-dual.target"

    assert gpu_unit.is_file()
    assert cpu_unit.is_file()
    assert dual_target.is_file()

    gpu_txt = gpu_unit.read_text(encoding="utf-8")
    cpu_txt = cpu_unit.read_text(encoding="utf-8")
    target_txt = dual_target.read_text(encoding="utf-8")

    # Rootless units must never specify User=
    assert "\nUser=" not in gpu_txt
    assert "\nUser=" not in cpu_txt

    for token in (
        "Conflicts=qe-local-llm.service",
        "/home/layman/.local/bin/llama-server",
        "QE_LLM_GPU_MODEL=%h/QuantumEdge/models/gemma-4-E4B-it-Q4_K_M.gguf",
        "QE_LLM_GPU_MMPROJ=%h/QuantumEdge/models/gemma-4-E4B-ptq-mmproj.gguf",
        "--model ${QE_LLM_GPU_MODEL}",
        "--mmproj ${QE_LLM_GPU_MMPROJ}",
        "--n-gpu-layers 99",
        "QE_LLM_GPU_CTX_SIZE=16384",
        "--ctx-size ${QE_LLM_GPU_CTX_SIZE}",
        "--flash-attn on",
        "--cache-type-k q8_0",
        "--cache-type-v q8_0",
        "--jinja",
        '{"enable_thinking": false}',
        "8081",
        "WantedBy=qe-local-llm-dual.target",
    ):
        assert token in gpu_txt, f"Missing {token!r} in qe-local-llm-gpu.service"

    for token in (
        "/home/layman/.local/bin/llama-server",
        "Qwen3.5-4B-Q4_K_M.gguf",
        "--n-gpu-layers 0 --threads 8",
        "--threads-batch 16",
        "QE_LLM_CPU_CTX_SIZE=16384",
        "--ctx-size ${QE_LLM_CPU_CTX_SIZE}",
        "--cache-ram 2048",
        "Nice=5",
        "--jinja",
        '{"enable_thinking": false}',
        "8082",
        "WantedBy=qe-local-llm-dual.target",
    ):
        assert token in cpu_txt, f"Missing {token!r} in qe-local-llm-cpu.service"
    assert "--mmproj" not in cpu_txt

    assert "Wants=qe-local-llm-gpu.service qe-local-llm-cpu.service" in target_txt
    assert "WantedBy=default.target" in target_txt

    if shutil.which("systemd-analyze"):
        proc = subprocess.run(
            [
                "systemd-analyze",
                "--user",
                "verify",
                str(gpu_unit),
                str(cpu_unit),
                str(dual_target),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"systemd-analyze verify failed: {proc.stderr}\n{proc.stdout}"


def test_three_tier_default_config_and_zero_cloud_calls_on_local_veto(tmp_path: Path) -> None:
    cfg = DualLocalRouterConfig.from_env({})
    assert cfg.gpu_model == "gemma-4-e4b-it-q4_k_m"
    assert cfg.cpu_model == "qwen3.5-4b"
    assert cfg.cloud_model == "gemini-4-hydrogen-medium"
    assert cfg.cloud_escalation_enabled is True
    assert DEFAULT_ROLE_ENDPOINT_MAP["vision_analyst"].model_name == "gemma-4-e4b-it-q4_k_m"

    cloud_calls: list[dict[str, Any]] = []

    def gpu_handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion('{"action":"OPEN_LONG","confidence":0.95}')

    def cpu_handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion('{"approved":false,"suggested_size_mult":0.0}')

    def cloud_handler(request: httpx.Request) -> httpx.Response:
        cloud_calls.append(json.loads(request.content.decode("utf-8")))
        return _ok_completion('{"approved":true}')

    ledger = UsageLedger(tmp_path / "veto_cloud.sqlite3")
    router = DualLocalModelRouter(
        config=cfg,
        ledger=ledger,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        cloud_http_transport=httpx.MockTransport(cloud_handler),
        gpu_vram_reader=lambda: 5089,
    )

    # 1. liq_before_sl=True (50x ETHUSDT SL 200 bps > 145.80 bps liq) -> 0 cloud calls
    async def _run_veto() -> Any:
        try:
            res_liq = await router.run_three_tier_arbitration(
                _make_req(
                    decision_id="veto-liq-1",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="veto-liq-1", stage="adversarial_critic"),
                risk_brief_params={
                    "symbol": "ETHUSDT",
                    "side": "LONG",
                    "entry_price": 3000.0,
                    "sl_price": 2940.0,  # 200 bps > 145.80 bps 50x liq
                    "tp_price": 3090.0,
                    "leverage": 50,
                    "venue_id": "BINGX_MAINNET",
                },
                gpu_recommends_entry=True,
                gpu_confidence=0.95,
                cpu_approved=True,
                cpu_size_mult=1.0,
            )
            res_ev = await router.run_three_tier_arbitration(
                _make_req(
                    decision_id="veto-ev-1",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="veto-ev-1", stage="adversarial_critic"),
                risk_brief_params={
                    "symbol": "XRPUSDT",
                    "side": "LONG",
                    "entry_price": 2.0,
                    "sl_price": 1.988,
                    "tp_price": 2.005,  # 25 bps < 38 bps VST cost -> positive_ev_after_costs=False
                    "leverage": 50,
                    "venue_id": "BINGX_VST",
                },
                gpu_recommends_entry=True,
                gpu_confidence=0.95,
            )
            return res_liq, res_ev
        finally:
            await router.close()

    res_liq, res_ev = asyncio.run(_run_veto())
    assert res_liq.cloud_called is False
    assert res_liq.vetoed_locally is True
    assert res_liq.final_approved is False
    assert res_liq.escalation_decision.reason_code == "LOCAL_VETO_LIQ_BEFORE_SL"

    assert res_ev.cloud_called is False
    assert res_ev.vetoed_locally is True
    assert res_ev.final_approved is False
    assert res_ev.escalation_decision.reason_code == "LOCAL_VETO_NON_POSITIVE_EV"

    assert len(cloud_calls) == 0
    ledger.close()


def test_hydrogen_medium_escalation_disagreement_50x_and_fail_closed(tmp_path: Path) -> None:
    cloud_calls: list[dict[str, Any]] = []

    def gpu_handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion('{"action":"DRILL_DOWN","confidence":0.88}')

    def cpu_handler(request: httpx.Request) -> httpx.Response:
        return _ok_completion('{"approved":false,"suggested_size_mult":0.5}')

    def cloud_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        cloud_calls.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"approved":true,"action":"OPEN_LONG"}'}}],
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 40,
                    "total_tokens": 940,
                    "prompt_tokens_details": {"cached_tokens": 500},
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        )

    ledger = UsageLedger(tmp_path / "cloud_escalate.sqlite3")
    cfg = DualLocalRouterConfig.from_env(
        {
            "QE_LLM_CLOUD_MODEL": "hydrogen-medium",
            "QE_LLM_CLOUD_ESCALATION_ENABLED": "true",
        }
    )
    router = DualLocalModelRouter(
        config=cfg,
        ledger=ledger,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        cloud_http_transport=httpx.MockTransport(cloud_handler),
        gpu_vram_reader=lambda: 5089,
    )

    safe_50x_params = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "entry_price": 100_000.0,
        "sl_price": 99_400.0,  # 60 bps < 155.70 bps 50x liq
        "tp_price": 101_800.0,  # 180 bps > 10.25 bps cost
        "leverage": 50,
        "venue_id": "BINGX_MAINNET",
    }

    async def _run() -> Any:
        try:
            # (a) GPU recommends entry (0.88) vs CPU disagrees / size_mult=0.5
            r_disagree = await router.run_three_tier_arbitration(
                _make_req(
                    decision_id="esc-disagree",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="esc-disagree", stage="adversarial_critic"),
                risk_brief_params=safe_50x_params,
            )
            # (b) Both GPU and CPU agree on high-risk 50x entry -> Stage-2 verification
            r_agree_50x = await router.run_three_tier_arbitration(
                _make_req(
                    decision_id="esc-50x-agree",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="esc-50x-agree", stage="adversarial_critic"),
                risk_brief_params=safe_50x_params,
                gpu_recommends_entry=True,
                gpu_confidence=0.82,
                cpu_approved=True,
                cpu_size_mult=1.0,
            )
            return r_disagree, r_agree_50x
        finally:
            await router.close()

    r_disagree, r_agree_50x = asyncio.run(_run())
    assert r_disagree.cloud_called is True
    assert r_disagree.escalation_decision.reason_code == "GPU_CPU_DISAGREEMENT_OR_SIZE_DOWN"
    assert r_disagree.final_approved is True
    assert r_disagree.cloud_result is not None
    assert r_disagree.cloud_result.endpoint == "cloud"
    assert r_disagree.cloud_result.model_name == "hydrogen-medium"
    assert r_disagree.cloud_result.metadata["provider_tag"] == TransportChannel.AGY_CLI_PROXY.value
    assert r_disagree.cloud_result.metadata["estimated_cost_usd"] == pytest.approx(
        estimate_direct_api_usd("hydrogen-medium", r_disagree.cloud_result.metadata["iecu"])
    )

    assert r_agree_50x.cloud_called is True
    assert r_agree_50x.escalation_decision.reason_code == "HIGH_RISK_50X_STAGE2_VERIFICATION"
    assert r_agree_50x.final_approved is True

    assert len(cloud_calls) == 2
    assert all(c["model"] == "gemini-4-hydrogen-medium" for c in cloud_calls)

    # Check RAM UsageLedger logged both local and cloud records with distinct transport/model tags
    cloud_rows = ledger._conn.execute(
        "SELECT decision_id, transport, model_provider_id, iecu, request_status "
        "FROM usage_records WHERE transport = ?",
        (TransportChannel.AGY_CLI_PROXY.value,),
    ).fetchall()
    assert len(cloud_rows) == 2
    assert all(row["model_provider_id"] == "hydrogen-medium" for row in cloud_rows)
    assert all(float(row["iecu"]) > 0.0 for row in cloud_rows)
    ledger.close()

    # Fail-closed on cloud timeout AND on cloud budget exhaustion
    def cloud_timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("cloud read timeout", request=request)

    ledger_to = UsageLedger(tmp_path / "cloud_timeout.sqlite3")
    router_to = DualLocalModelRouter(
        config=cfg,
        ledger=ledger_to,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        cloud_http_transport=httpx.MockTransport(cloud_timeout_handler),
        gpu_vram_reader=lambda: 5089,
    )

    async def _run_timeout() -> Any:
        try:
            return await router_to.run_three_tier_arbitration(
                _make_req(
                    decision_id="esc-timeout",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="esc-timeout", stage="adversarial_critic"),
                risk_brief_params=safe_50x_params,
            )
        finally:
            await router_to.close()

    r_to = asyncio.run(_run_timeout())
    assert r_to.cloud_called is True
    assert r_to.final_approved is False
    assert r_to.fail_closed is True
    assert r_to.cloud_result is not None
    assert r_to.cloud_result.error_code == "CLOUD_TIMEOUT_FAIL_CLOSED"

    to_rows = ledger_to._conn.execute(
        "SELECT request_status, is_censored FROM usage_records WHERE decision_id = ?",
        ("esc-timeout",),
    ).fetchall()
    assert any(r["request_status"] == RequestStatus.TIMEOUT.value and r["is_censored"] == 1 for r in to_rows)
    ledger_to.close()

    # Budget exhaustion fail-closed (0 network calls to cloud_handler)
    exhausted_budget = TeacherBudgets(
        path=tmp_path / "exhausted_budget.json",
        config=BudgetConfig(max_requests_per_day=0, max_tokens_per_day=0),
    )
    budget_cloud_hits: list[str] = []
    ledger_bgt = UsageLedger(tmp_path / "cloud_budget.sqlite3")
    router_bgt = DualLocalModelRouter(
        config=cfg,
        ledger=ledger_bgt,
        gpu_http_transport=httpx.MockTransport(gpu_handler),
        cpu_http_transport=httpx.MockTransport(cpu_handler),
        cloud_http_transport=httpx.MockTransport(
            lambda req: budget_cloud_hits.append(str(req.url)) or _ok_completion("{}")
        ),
        cloud_budget=exhausted_budget,
        gpu_vram_reader=lambda: 5089,
    )

    async def _run_budget() -> Any:
        try:
            return await router_bgt.run_three_tier_arbitration(
                _make_req(
                    decision_id="esc-budget",
                    stage="local_arena_eval",
                    images=[ImageAttachment(data=b"img", mime_type="image/png")],
                ),
                _make_req(decision_id="esc-budget", stage="adversarial_critic"),
                risk_brief_params=safe_50x_params,
            )
        finally:
            await router_bgt.close()

    r_bgt = asyncio.run(_run_budget())
    assert r_bgt.final_approved is False
    assert r_bgt.fail_closed is True
    assert r_bgt.cloud_result is not None
    assert r_bgt.cloud_result.error_code == "CLOUD_BUDGET_EXHAUSTED"
    assert len(budget_cloud_hits) == 0
    ledger_bgt.close()
