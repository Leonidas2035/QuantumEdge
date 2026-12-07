"""Offline coverage for range trading and the split AGY inference path."""

import asyncio
import json
from datetime import datetime, timezone

import pytest

from quantum_edge_core.contracts.optimization import ScreeningDecisionV1, ThinkingLevel, TradeDecisionV2
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.risk_guard import RiskConfig, evaluate_htf_alignment_gate
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    DeterministicTradingOrchestrator,
    PreFetchedBundle,
)
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
from quantum_edge_ml.model_router.backends.transport import AgyDirectCliTransport, LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tests import test_v3_pre_live_btc_liqmap_and_guards as pre_live
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import build_parser


def test_prompts_contain_hermes_dna_range_playbook_and_feature_legend(tmp_path):
    with ThesisMemoryStore(tmp_path / "theses.sqlite") as store:
        assembler = PrefixContextAssembler(thesis_store=store, include_images=False, trading_style="arena_standard")
        prompt = assembler.assemble_stage1(bundle=_make_4pair_bundle(), trigger_summary="test")
    for tag in ("HERMES_TRADING_DNA_AND_REGIME_PLAYBOOK", "TREND_MODE", "RANGE_FLAT_MODE", "FEATURE_SIGN_LEGEND"):
        assert tag in prompt.p0_static
    for text in ("CVD > 0", "CVD < 0", "imb10 > 0", "100 bps = 1%", "BTC_LIQMAP"):
        assert text in prompt.p0_static
    tokens = estimate_gemini_sp_tokens(prompt.p0_static) + estimate_gemini_sp_tokens(prompt.p1_slow)
    print(f"P0_P1_SP_TOKENS={tokens}")
    assert tokens <= 7500


def test_scenario_engine_range_mode_unblocks_passive_limit_edge_setup():
    engine = ScenarioEngine(build_venue_profile("BINGX_VST"))
    params = dict(
        symbol="LINKUSDT", direction="LONG", p_bull=0.25, p_bear=0.20, p_side=0.55,
        tp_bps=72.0, sl_bps=45.0, live_spread_bps=25.0, limit_fill_prob=0.50,
    )
    old = engine.evaluate(**params)
    assert old == engine.evaluate(**params, range_mode=False, range_edge_bps=90.0)
    new = engine.evaluate(**params, range_mode=True, range_edge_bps=90.0)
    assert old.ev_net_limit_filled_bps < 0 < new.ev_net_limit_filled_bps
    assert new.ev_net_market_bps == old.ev_net_market_bps
    assert new.rt_cost_limit_bps == old.rt_cost_limit_bps
    assert new.range_reversion_drift_bps == pytest.approx(72.0 * 0.65)
    assert new.ev_uncond_limit_bps == pytest.approx(0.50 * new.ev_net_limit_filled_bps, abs=0.01)
    assert new.recommended_order_type == "LIMIT"
    assert new.is_range_edge_limit


def test_htf_gate_and_sizer_full_risk_budget_in_range_and_hard_reject_in_btc_dump():
    risk = RiskConfig(allowed_symbols=("BTCUSDT","BNBUSDT","LINKUSDT","SUIUSDT"), max_leverage=50, min_risk_per_trade_vst=25.0, max_risk_per_trade_vst=40.0)
    venue = build_venue_profile("BINGX_VST")
    common = dict(symbol="LINKUSDT", side="LONG", live_spread_bps=25.0, session_max_leverage=risk.max_leverage)
    aligned = evaluate_htf_alignment_gate(**common, btc_4h_regime="RANGE")
    assert (aligned.size_multiplier, aligned.max_leverage_cap, aligned.require_limit_order) == (1.0, 50, True)

    decision = TradeDecisionV2(
        symbol="LINKUSDT", action="OPEN_LONG", order_type="LIMIT", entry_price=100.0,
        sl_price=99.45, tp_price=101.2, margin_vst=3, leverage=10,
        regime_read="Confirmed price range", primary_edge="Passive entry at the lower edge",
        counter_thesis="Downward break invalidates the range", invalidation_price=99.5, confidence=0.8,
    )
    result = ConvictionPositionSizer().size_order(
        decision=decision, ctx={"market_snapshot": {"last_price": 100, "spread_bps": 25}},
        forecast=None, risk_config=risk, venue_profile=venue, htf_verdict=aligned,
    )
    print(f"RANGE_EST_SL_LOSS_VST={result.est_loss_at_sl_vst}; RANGE_LEVERAGE={result.leverage}")
    assert 25.0 <= result.est_loss_at_sl_vst <= 40.0
    assert result.leverage == 50
    moderate = evaluate_htf_alignment_gate(**common, btc_4h_regime="DOWN", ev_net_bps=30)
    assert (moderate.status, moderate.size_multiplier, moderate.max_leverage_cap) == ("COUNTER_TREND_SCALED", 0.65, 25)
    hard = evaluate_htf_alignment_gate(
        **common, btc_4h_regime="DOWN", btc_4h_p_down=0.72, range_mode=True,
        beta_metrics={"beta_to_btc": 0.95, "corr_to_btc": 0.73, "resid_alpha_4h_bps": 0},
        htf_1h_di_aligned=True,
    )
    assert hard.status == "REJECT_HTF_BETA_CONFLICT"


def test_pre_live_guards_btc_liqmap_coingecko_age_and_limit_cross_market(tmp_path, monkeypatch):
    pre_live.test_btc_liqmap_closed_bars_and_bps()
    pre_live.test_prefetch_and_both_prompt_paths_include_btc_map(tmp_path, monkeypatch)
    pre_live.test_coingecko_age_and_stale_basis_suppression()
    pre_live.test_limit_cross_market_guard_and_boundary()


def test_agy_direct_stage1_stage2_model_split_and_exact_neon_high_slug(tmp_path, monkeypatch):
    flags = build_parser().parse_args([
        "--transport", "agy-direct", "--model", "gemini-4-neon-high",
        "--stage1-model", "gemini-4-hydrogen-medium", "--reuse-session",
    ])
    screen = ScreeningDecisionV1(
        action="DRILL_DOWN", candidate_symbol="LINKUSDT", market_regime_summary="BTC in range",
        candidate_rationale="Long at the lower edge", confidence=0.8, hold_blocker_code="NONE",
    )
    hold = TradeDecisionV2(
        symbol="LINKUSDT", action="HOLD", regime_read="Compression at range edge",
        primary_edge="Await confirmation near the low", counter_thesis="Range may break downward",
        hold_blocker_code="NEGATIVE_EV_NET", confidence=0.8,
    )
    calls = []
    sleeps = []
    payloads = [
        (screen, "hydrogen-1"), None, (hold, "neon-1"),
        (screen, "hydrogen-2"), (hold, "neon-2"),
    ]

    class Process:
        def __init__(self, reply):
            self.reply = reply
            self.returncode = 1 if reply is None else 0

        async def communicate(self):
            if self.reply is None:
                return b"", b"HTTP 429 Too Many Requests"
            decision, conversation_id = self.reply
            return json.dumps({
                "status": "SUCCESS", "response": decision.model_dump_json(),
                "conversation_id": conversation_id, "usage": {
                    "input_tokens": 100, "cache_read_tokens": 60, "output_tokens": 80,
                    "thinking_tokens": 20, "total_tokens": 180,
                },
            }).encode(), b""

    async def subprocess(*cmd, **_kwargs):
        calls.append(cmd)
        return Process(payloads.pop(0))

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", subprocess)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    end = 1_800_000_000_000
    bars = [
        [end - i * 900_000, 100.0, 102.0, 99.0, 100.0, 100]
        for i in range(24, 0, -1)
    ]
    # This still-open candle would put last price mid-range if included.
    future = [end - 1, 100, 102, 96, 100, 100]
    context = {
        "market_snapshot": {
            "symbol": "LINKUSDT", "last_price": 99.5, "spread_bps": 25,
            "ts_utc": datetime.fromtimestamp(end / 1000, timezone.utc).isoformat(),
        },
        "ohlcv_by_tf": {"15m": bars},
    }
    bundle = PreFetchedBundle(
        snapshot_id="range-snapshot",
        vst_status={"sandbox": True, "open_positions": [], "open_orders": []},
        contexts_by_symbol={"LINKUSDT": context}, fetch_ms=1, market_leader={"btc_4h_regime": "RANGE"},
    )
    forecasts = {"LINKUSDT": {"barrier_probs": {"up_first": 0.25, "down_first": 0.20, "neither": 0.55}}}
    ledger = UsageLedger(tmp_path / "usage.sqlite")
    try:
        transport = AgyDirectCliTransport(
            ledger, workdir=tmp_path / "agy", reuse_session=flags.reuse_session, pass_json_schema=True,
            preserve_explicit_model_alias=True,
        )
        orchestrator = DeterministicTradingOrchestrator(
            ledger=ledger, bridge=None, transport=transport, model_id=flags.model,
            stage1_model_id=flags.stage1_model, trading_style="arena_standard",
        )
        initial = orchestrator.evaluate_symbol_scenario(bundle, "LINKUSDT", forecasts["LINKUSDT"])
        old = orchestrator.scenario_engine.evaluate_from_bundle(
            symbol="LINKUSDT", forecast=forecasts["LINKUSDT"], live_spread_bps=25,
        )
        assert old.long_eval.best_ev_bps < 0 and old.short_eval.best_ev_bps < 0
        context["ohlcv_by_tf"]["15m"] = [*bars, future]
        assert orchestrator.evaluate_symbol_scenario(bundle, "LINKUSDT", forecasts["LINKUSDT"]) == initial
        assert initial.long_eval.is_range_edge_limit
        assert not initial.short_eval.is_range_edge_limit

        async def run():
            for _ in range(2):
                audit = await orchestrator.run_decision_cycle(
                    bundle=bundle, trigger_summary="test", forecasts_by_symbol=forecasts,
                )
                assert audit.decision_payload["action"] == "HOLD"

        asyncio.run(run())
        command_list = calls
        models = [cmd[cmd.index("--model") + 1] for cmd in command_list]
        assert models == ["gemini-4-hydrogen-medium", "gemini-4-neon-high", "gemini-4-neon-high",
                          "gemini-4-hydrogen-medium", "gemini-4-neon-high"]
        assert all("--resume" not in cmd for cmd in command_list[:3])
        assert command_list[3][command_list[3].index("--resume") + 1] == "hydrogen-1"
        assert command_list[4][command_list[4].index("--resume") + 1] == "neon-1"
        for cmd in calls:
            assert "--sandbox" in cmd and "--disable-slash-commands" in cmd
            assert any(arg.startswith("--json-schema=") for arg in cmd)
            assert cmd[-1].startswith("--print=")
            assert "REGIME_HINT=RANGE_EDGE_LIMIT:LONG" in cmd[-1]
        assert sleeps == [15.0]
        token_fields = ("provider_input_tokens", "cache_read_tokens", "output_tokens", "thinking_tokens", "total_tokens")
        rows = ledger.fetch_usage_rows()
        assert len(rows) == 5
        assert rows[1]["request_status"] == "error"
        assert tuple(rows[1][k] for k in token_fields) == (None,) * 5
        assert tuple(rows[2][k] for k in token_fields) == (100, 60, 60, 20, 180)
    finally:
        ledger.close()


def test_agy_direct_cmd_never_passes_flag_as_print_value(tmp_path, monkeypatch):
    prompt = 'Reply with valid JSON: {"ok": true}\n' + "x" * (25 * 1024)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    class Process:
        returncode = 0

        async def communicate(self):
            return b'{"status":"SUCCESS","structured_output":{"ok":true}}', b""

    async def subprocess(*cmd, **kwargs):
        assert "--print" not in cmd
        assert cmd[-1].startswith("--print=" + prompt)
        assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
        assert len(cmd[-1].encode()) < 32 * 4096
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", subprocess)
    with UsageLedger(tmp_path / "usage.sqlite") as ledger:
        transport = AgyDirectCliTransport(
            ledger, workdir=tmp_path, pass_json_schema=True, max_transient_retries=0,
        )
        resumed = transport.build_command(
            agy_alias="gemini-4-hydrogen-medium", timeout_sec=30,
            prompt_text=prompt,
            resume_session_id="previous", response_schema=schema,
        )
        assert "--print" not in resumed
        assert resumed[-1] == "--print=" + prompt
        assert resumed[resumed.index("--resume") + 1] == "previous"
        reply = asyncio.run(transport.generate(LLMRequest(
            decision_id="agy-print-inline", stage="stage1_screen",
            model="gemini-4-hydrogen-medium", system_instruction="",
            p2_dynamic_tail=prompt, thinking_level=ThinkingLevel.MEDIUM,
            timeout_sec=30, response_schema=schema,
        )))
        assert json.loads(reply.text) == {"ok": True}
