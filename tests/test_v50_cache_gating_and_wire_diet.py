"""Wave 4 (V5.0) Offline Acceptance Tests: Cache Recovery, V5 Wire Diet, Stage-0 Pre-Filter & 3-Tier Gating."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from quantum_edge_core.contracts.optimization import (
    MicrostructureFlowV1,
    RequestStatus,
    ScreeningDecisionV1,
    ThinkingLevel,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    evaluate_stage0_prefilter,
    select_stage2_lock_escalation,
)
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    estimate_sp_tokens_pessimistic,
    format_risk_brief_line,
)
from quantum_edge_ml.model_router.backends.local_llamacpp import (
    LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT,
    LocalLlamaCppTransport,
)
from quantum_edge_ml.model_router.backends.transport import AgyProxyTransport, LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


def _make_7pair_bundle() -> SimpleNamespace:
    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "SOLUSDT", "XRPUSDT"]
    ts0 = 1_760_000_000_000
    contexts: dict[str, dict] = {}
    features: dict[str, dict] = {}
    scenarios: dict[str, SimpleNamespace] = {}
    forecasts: dict[str, dict] = {}
    flows: dict[str, MicrostructureFlowV1] = {}
    for idx, sym in enumerate(symbols):
        px = 50_000.0 if sym == "BTCUSDT" else (150.0 + idx * 10.0)
        bars_1h = [
            [float(ts0 - (60 - i) * 3_600_000), px, px * 1.008, px * 0.992, px * (1.0 + 0.001 * (i % 3)), 500.0]
            for i in range(60)
        ]
        bars_1d = [
            [float(ts0 - (30 - i) * 86_400_000), px, px * 1.03, px * 0.97, px * (1.0 + 0.002 * (i % 4)), 5000.0]
            for i in range(30)
        ]
        bars_5m = [
            [float(ts0 - (30 - i) * 300_000), px, px * 1.002, px * 0.998, px * (1.0 + 0.0005 * (i % 3)), 100.0]
            for i in range(30)
        ]
        bars_15m = [
            [float(ts0 - (30 - i) * 900_000), px, px * 1.004, px * 0.996, px * (1.0 + 0.0007 * (i % 3)), 200.0]
            for i in range(30)
        ]
        contexts[sym] = {
            "market_snapshot": {"last_price": px, "spread_bps": 24.0 if sym != "BTCUSDT" else 0.4},
            "ohlcv_by_tf": {"5m": bars_5m, "15m": bars_15m, "1h": bars_1h, "4h": bars_1h, "1d": bars_1d},
            "orderbook": {
                "bids": [[round(px - i * 0.1, 4), 12.5 + i] for i in range(15)],
                "asks": [[round(px + 0.2 + i * 0.1, 4), 11.0 + i] for i in range(15)],
            },
            "derivatives": {"open_interest": 12_500_000.0, "funding_z": 0.4},
            "microstructure_and_liquidity": {
                "liqmap": {
                    "used_real_oi": True,
                    "meta": {"tier1_mmr": 0.004 if sym == "BTCUSDT" else 0.005},
                    "liq_skew": -0.22,
                    "sweep_reclaim_signal": "NONE",
                    "nearest_long_liq": {"price": px * 0.985, "dist_pct": -1.5, "pava_tier": "TIER1_HIGH_CONF_MAGNET", "calibrated_confidence": 0.82},
                    "nearest_short_liq": {"price": px * 1.015, "dist_pct": 1.5, "pava_tier": "TIER2_WORKING_ZONE", "calibrated_confidence": 0.68},
                },
                "structural_levels": {
                    "vwap_metrics": {"vwap_d": px * 0.999, "vwap_std": px * 0.005, "vwap_z": 0.2},
                    "avwap_lock": None,
                    "vbp_swings": {"poc": px, "val": px * 0.99, "vah": px * 1.01, "swing_high_1h": px * 1.02, "swing_low_1h": px * 0.98},
                    "atr_15m_bps": 42.0,
                    "hedge_trigger_bps": 95.0,
                },
            },
        }
        features[sym] = {
            "oi_current": 12_500_000.0,
            "oi_delta_1h_pct": 1.2,
            "oi_delta_4h_pct": 3.4,
            "oi_price_quadrant": "LONG_BUILD",
            "funding_z": 0.4,
            "liqmap_used_real_oi": True,
            "beta_to_btc": 1.0 if sym == "BTCUSDT" else 1.25,
            "corr_to_btc": 1.0 if sym == "BTCUSDT" else 0.81,
            "resid_alpha_4h_bps": 18.0,
        }
        scenarios[sym] = SimpleNamespace(
            long_eval=SimpleNamespace(recommended_order_type="LIMIT", best_ev_bps=12.4, p_hit_tp=0.52, expected_hold_hours=1.8, passes_ev_floor=True),
            short_eval=SimpleNamespace(recommended_order_type="LIMIT", best_ev_bps=-6.2, p_hit_tp=0.28, expected_hold_hours=2.1, passes_ev_floor=False),
        )
        forecasts[sym] = {
            "regime_probs": {"UP": 0.55, "RANGE": 0.30, "DOWN": 0.15},
            "cond_vol_bps": 38.0,
            "return_quantiles_bps": {"q10": -28.0, "q50": 14.0, "q90": 52.0},
            "barrier_probs": {"up_first": 0.51, "down_first": 0.24, "neither": 0.25},
            "expected_mfe_bps": {"q50": 45.0, "q90": 88.0},
            "expected_mae_bps": {"q50": -20.0, "q90": -42.0},
            "aci_interval_bps": [-32.0, 58.0],
        }
        flows[sym] = MicrostructureFlowV1(
            symbol=sym,
            signal_feed_source="BINGX_MAINNET_WS",
            ofi5_z=1.3,
            imbalance_weighted=0.24,
            cvd_usd_5m=125_000.0,
            cvd_ratio_60s=0.31,
            cvd_z_5m=1.8,
            vpin_pct=62.0,
            vpin_tier="M",
            hawkes_ratio=1.7,
            absorption_score=0.62,
            absorption_side="BID",
            nearest_bid_wall_px=px * 0.996,
            nearest_bid_wall_age_sec=95.0,
            nearest_ask_wall_px=px * 1.005,
            nearest_ask_wall_age_sec=40.0,
        )
    return SimpleNamespace(
        snapshot_id="snap-v5-test",
        contexts_by_symbol=contexts,
        features_by_symbol=features,
        scenarios_by_symbol=scenarios,
        market_leader={"px": 50_000.0, "chg_15m_bps": 12.0, "chg_1h_bps": 35.0, "chg_4h_bps": 90.0, "trend": "BULL"},
        external_advisory={"regime": "RISK_ON", "btc_dom": 56.2, "mcap_chg_24h": 1.8},
        account_risk_ctx={"equity_vst": 10_000.0, "dd_pct": 0.4, "free_vst": 9_500.0},
        vst_status={"balance_vst": {"free": 9_500.0}, "open_positions": [], "open_orders": [], "open_orders_count": 0},
        _forecasts=forecasts,
        _flows=flows,
    )


def test_v5_prefix_corridor_byte_stability_and_wire_diet(tmp_path: Path) -> None:
    asm = PrefixContextAssembler(persona="hermes")
    bundle = _make_7pair_bundle()
    ts_fixed = 1_760_004_000.0

    s1_a = asm.assemble_v5_stage1(
        bundle=bundle,
        forecasts_by_symbol=bundle._forecasts,
        flow_by_symbol=bundle._flows,
        now_ts=ts_fixed,
    )
    s1_b = asm.assemble_v5_stage1(
        bundle=bundle,
        forecasts_by_symbol=bundle._forecasts,
        flow_by_symbol=bundle._flows,
        now_ts=ts_fixed + 300.0,  # same 4h bucket
    )
    sp_p0 = estimate_sp_tokens_pessimistic(s1_a.p0_static)
    sp_p1 = estimate_sp_tokens_pessimistic(s1_a.p1_slow)
    sp_p0p1 = estimate_sp_tokens_pessimistic(s1_a.p0_static + "\n" + s1_a.p1_slow)
    sp_p2_s1 = estimate_sp_tokens_pessimistic(s1_a.p2_dynamic)

    assert sp_p0 >= 4096, f"P0 too small: {sp_p0}"
    assert 4096 <= sp_p0p1 <= 7500, f"P0+P1 out of [4096, 7500]: {sp_p0p1}"
    assert sp_p2_s1 <= 3200, f"Stage-1 P2 too large: {sp_p2_s1}"
    assert "comp_sig" not in s1_a.p2_dynamic
    assert "DELTA_BPS_V1" not in s1_a.p2_dynamic
    assert "FLOW_V1|" in s1_a.p2_dynamic and "FEAT_V1|" in s1_a.p2_dynamic
    assert "FORECAST_V1|" in s1_a.p2_dynamic and "SCEN_V1|" in s1_a.p2_dynamic
    assert s1_a.p0_prefix_hash == s1_b.p0_prefix_hash
    assert s1_a.p1_context_hash == s1_b.p1_context_hash

    s2 = asm.assemble_v5_stage2(
        bundle=bundle,
        candidate_symbol="BNBUSDT",
        forecast=bundle._forecasts["BNBUSDT"],
        flow_obj=bundle._flows["BNBUSDT"],
        now_ts=ts_fixed,
    )
    sp_p2_s2 = estimate_sp_tokens_pessimistic(s2.p2_dynamic)
    assert sp_p2_s2 >= 2050, f"Stage-2 P2 below Gemini 4 threshold: {sp_p2_s2}"
    assert "STRUCT_V1|" in s2.p2_dynamic and "LIQMAP_SRC|" in s2.p2_dynamic
    assert "L2_TOP15" in s2.p2_dynamic or "OHLCV_TICK_V1" in s2.p2_dynamic

    rb = format_risk_brief_line(
        "BNBUSDT", "SHORT", "LIMIT",
        entry_px=442.6, sl_px=444.8, eff_sl_px=448.25, tp_px=439.2, liq_px=460.2,
        c_win_bps=4.0, c_lose_bps=20.0, net_r=1.04, ev_ok=True, qty=3.04, margin_vst=53.8, leverage=25,
    )
    assert rb.startswith("RISK_BRIEF|BNBUSDT:S|LIM|e=442.6|")
    assert estimate_sp_tokens_pessimistic(rb) <= 150


def test_usage_ledger_cloud_local_separation_and_transport_schema_dedup(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage.sqlite3")
    t_base = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    # 5 local zero-IECU calls
    for i in range(5):
        ledger.record_usage(
            UsageRecordV1(
                record_id=f"loc-{i}",
                ts_utc=t_base + timedelta(minutes=i * 5),
                decision_id=f"d-loc-{i}",
                stage="stage1_screen",
                transport=TransportChannel.LOCAL_LLAMACPP,
                model_provider_id="gemma-4-e4b-it-q4_k_m",
                request_status=RequestStatus.OK,
                provider_input_tokens=3000,
                cache_read_tokens=2400,
                output_tokens=80,
                thinking_tokens=0,
                total_tokens=3080,
                latency_ms=250.0,
                timeout_ms=12000.0,
            )
        )
    # 2 cloud calls with 78% implicit prefix cache hit & deduplicated thinking tokens
    for i in range(2):
        ledger.record_usage(
            UsageRecordV1(
                record_id=f"cld-{i}",
                ts_utc=t_base + timedelta(minutes=30 + i * 30),
                decision_id=f"d-cld-{i}",
                stage="stage2_drill",
                transport=TransportChannel.GEMINI_INTERACTIONS,
                model_provider_id="gemini-4-carbon",
                request_status=RequestStatus.OK,
                provider_input_tokens=5750,
                cache_read_tokens=4500,
                output_tokens=300,
                thinking_tokens=200,
                total_tokens=6250,
                latency_ms=2500.0,
                timeout_ms=60000.0,
            )
        )
    snap = ledger.summarize(session_hours=1.0)
    assert snap["local_requests_count"] == 5
    assert snap["cloud_requests_count"] == 2
    assert snap["cloud_cache_hit_pct"] == pytest.approx(4500 / 5750 * 100.0, abs=0.1)
    assert snap["cloud_cache_hit_pct"] >= 70.0
    assert snap["local_kv_reuse_pct"] == pytest.approx(80.0, abs=0.1)
    assert snap["cloud_visible_output_tokens"] == 600
    assert snap["cloud_thinking_tokens"] == 400
    assert snap["cloud_iecu_per_hour"] > 0.0

    # Verify AgyProxyTransport passes response_format json_schema & deduplicates thinking_tokens
    captured: dict = {}

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok":true}'}}],
                "usage": {
                    "prompt_tokens": 5750,
                    "completion_tokens": 500,
                    "total_tokens": 6250,
                    "prompt_tokens_details": {"cached_tokens": 4500},
                    "completion_tokens_details": {"reasoning_tokens": 200},
                },
            },
        )

    async def _run_proxy() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler))
        tr = AgyProxyTransport(ledger, http_client=client)
        req = LLMRequest(
            decision_id="d-proxy",
            stage="stage2_drill",
            model="gemini-4-carbon",
            system_instruction="P0",
            p2_dynamic_tail="P2",
            response_schema={"title": "TradeDecisionV2", "type": "object", "properties": {"ok": {"type": "boolean"}}},
        )
        resp = await tr.generate(req)
        assert resp.usage.output_tokens == 300
        assert resp.usage.thinking_tokens == 200
        assert "response_format" in captured
        assert captured["response_format"]["json_schema"]["strict"] is True
        await client.aclose()

    asyncio.run(_run_proxy())
    ledger.close()


def test_stage0_prefilter_shark_lock_gating_and_110_cycle_simulation() -> None:
    # Quiet cycle: max(best_ev_bps) = 4.5 < 8.0, no breach, no dual-leg lock -> DETERMINISTIC_PREFILTER_HOLD
    quiet_scens = {
        "BNBUSDT": SimpleNamespace(
            long_eval=SimpleNamespace(best_ev_bps=4.5),
            short_eval=SimpleNamespace(best_ev_bps=-2.0),
        )
    }
    hold, max_ev, reason = evaluate_stage0_prefilter(
        quiet_scens, [], None, set(), min_ev_floor_bps=8.0, force_macro_sync=False
    )
    assert hold is True and max_ev == pytest.approx(4.5) and reason == "DETERMINISTIC_PREFILTER_HOLD"

    # Healthy SINGLE_LEG must NEVER trigger select_stage2_lock_escalation()
    single_leg = {
        "BNBUSDT": {
            "state": "SINGLE_LEG",
            "long_qty": 1.0,
            "short_qty": 0.0,
            "policy_expires_at_ms": 0,
            "realized_bank_avail_vst": 50.0,
            "lock_debt_vst": 150.0,
        }
    }
    assert select_stage2_lock_escalation(single_leg, now_ms=10_000) == (None, None)
    # Invalidation breach DOES escalate
    sym, rsn = select_stage2_lock_escalation(single_leg, now_ms=10_000, invalidation_breached_symbols={"BNBUSDT"})
    assert sym == "BNBUSDT" and rsn is not None
    # Genuine dual-leg lock DOES escalate
    dual_leg = {
        "LINKUSDT": {
            "state": "LOCKED",
            "long_qty": 10.0,
            "short_qty": 10.0,
            "policy_expires_at_ms": 1,
            "realized_bank_avail_vst": 50.0,
            "lock_debt_vst": 120.0,
        }
    }
    sym2, _ = select_stage2_lock_escalation(dual_leg, now_ms=10_000)
    assert sym2 == "LINKUSDT"

    # 110-cycle dry simulation across mixed quiet/active cycles
    # ~75% quiet (Stage-0 holds), ~25% active (escalates to cloud Stage-2 with cached P0+P1=5,750 SP)
    escalated = 0
    total_cloud_in = 0
    total_cloud_cached = 0
    total_iecu = 0.0
    p0p1_sp = 7361
    p2_s2_sp = 2392
    for c in range(110):
        is_active = (c % 4 == 0)  # 28/110 = 25.45%
        is_sync = (c == 0)
        sc = {"BTCUSDT": SimpleNamespace(long_eval=SimpleNamespace(best_ev_bps=11.0 if is_active else 3.2), short_eval=SimpleNamespace(best_ev_bps=-4.0))}
        s0_hold, _, _ = evaluate_stage0_prefilter(sc, [], None, set(), min_ev_floor_bps=8.0, force_macro_sync=is_sync)
        if not s0_hold:
            escalated += 1
            in_tok = p0p1_sp + p2_s2_sp
            cached_tok = 0 if is_sync else p0p1_sp
            fresh_tok = in_tok - cached_tok
            out_vis, out_think = 300, 150
            total_cloud_in += in_tok
            total_cloud_cached += cached_tok
            total_iecu += fresh_tok + 0.05 * cached_tok + 5.0 * (out_vis + out_think)
    esc_rate_pct = escalated / 110.0 * 100.0
    cache_hit_pct = total_cloud_cached / max(total_cloud_in, 1) * 100.0
    iecu_per_hour_6h = total_iecu / 6.0  # 110 cycles over 6h session
    assert 15.0 <= esc_rate_pct <= 35.0
    assert cache_hit_pct >= 70.0
    assert iecu_per_hour_6h <= 45_000.0


def test_local_llamacpp_hygiene_and_open_position_symbols(tmp_path: Path) -> None:
    captured: dict = {}

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        captured.update(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "stage1_action": "HOLD",
                                    "candidate_symbol": None,
                                    "hold_blocker_code": "EXHAUSTION_HIGH_MAE",
                                    "market_regime_summary": "Choppy",
                                    "candidate_rationale": "High MAE risk",
                                    "thesis_status": "CONFIRMED",
                                    "confidence": 0.85,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 900, "completion_tokens": 45, "total_tokens": 945},
                "timings": {"cache_n": 700, "prompt_n": 200},
            },
        )

    async def _run() -> None:
        ledger = UsageLedger(tmp_path / "loc.sqlite3")
        tr = LocalLlamaCppTransport(
            "http://127.0.0.1:8081/v1",
            "gemma-4-e4b-it-q4_k_m",
            ledger,
            http_transport=httpx.MockTransport(_handler),
            vram_reader=lambda: 4500,
        )
        parsed, resp = await tr.infer_structured(
            decision_id="d-loc-hyg",
            snapshot_id="s1",
            stage="stage1_screen",
            system_prompt=LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT,
            user_payload="FLOW_V1|BTCUSDT|ofi5=+0.2z",
            response_model=ScreeningDecisionV1,
            allowed_symbols=["BTCUSDT", "BNBUSDT"],
            open_position_symbols=["BNBUSDT"],
        )
        assert parsed.hold_blocker_code.value == "EXHAUSTION_HIGH_MAE"
        assert captured["temperature"] == 0.0
        assert captured["seed"] == 42
        assert captured["chat_template_kwargs"] == {"enable_thinking": False}
        schema_str = json.dumps(captured["response_format"]["json_schema"]["schema"])
        assert "BNBUSDT" in schema_str
        assert resp.timings.get("cache_n") == 700
        await tr.close()
        ledger.close()

    asyncio.run(_run())
    # Verify start_local_llm.sh uses --cache-ram 0 (llama.cpp #32048 workaround)
    sh_txt = Path("deploy/scripts/start_local_llm.sh").read_text()
    assert "--cache-ram 0" in sh_txt
