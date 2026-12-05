"""Offline contracts for the Hermes canary."""
import asyncio
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path

from quantum_edge_core.contracts.lean import FullMarketContext
from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
from quantum_edge_core.orchestrator.deterministic_orchestrator import _fetch_btc_leader_pulse, format_btc_leader_line
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
from quantum_edge_core.orchestrator.prompts import HERMES_CORE_DNA_V5_ADDENDUM, build_p0_static_prefix
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tests.test_codex_direct_transport import _stateful_jsonl, request
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools import qe_harness_cli
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import _build_codex_transport, build_parser


def test_hermes_core_dna_v5_in_p0_and_token_budget_ok(tmp_path):
    bundle = _make_4pair_bundle()
    with ThesisMemoryStore(tmp_path / "theses") as store:
        asm = PrefixContextAssembler(thesis_store=store, persona="hermes")
        a, b = [asm.assemble_stage1(bundle=bundle, trigger_summary="test", now_ts=t)
                for t in (7 * 3600 - 1, 7 * 3600)]
        assert (a.p0_static, a.p1_slow) == (b.p0_static, b.p1_slow)
        assert "SESSION|ASIA" in a.p2_dynamic and "SESSION|EU" in b.p2_dynamic
        for key in ("HERMES_CORE_DNA_V5", "0–1%", "Session UTC", "Token-Diet Output Contract"):
            assert key in a.p0_static
        assert estimate_gemini_sp_tokens(HERMES_CORE_DNA_V5_ADDENDUM) <= 900
        n = estimate_gemini_sp_tokens(a.p0_static + "\n" + a.p1_slow)
        print(f"HERMES_PREFIX_TOKENS={n}")
        assert n <= 7500
        assert build_p0_static_prefix() == build_p0_static_prefix(persona="default")
        assert HERMES_CORE_DNA_V5_ADDENDUM not in build_p0_static_prefix()


def test_codex_direct_per_stage_effort_low_to_medium_with_reuse_session(tmp_path, monkeypatch):
    args = build_parser().parse_args(["--transport", "codex-direct", "--hermes-token-diet", "--model", "gpt-6.1-terra"])
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    with UsageLedger(tmp_path / "usage") as ledger:
        transport = _build_codex_transport(args, ledger)
        transport.sandbox_cwd = tmp_path / "empty"
        calls = []
        async def invoke(cmd, prompt, timeout):
            calls.append((cmd, prompt))
            Path(cmd[cmd.index("-o")+1]).write_text('{"action":"HOLD"}')
            return _stateful_jsonl("11111111-1111-4111-8111-111111111111", 80)
        monkeypatch.setattr(transport, "_invoke_subprocess", invoke)
        req = replace(request(p1_slow_prefix="hourly prefix"), model="gpt-6.1-terra")
        asyncio.run(transport.generate(replace(req, stage="stage1_screen")))
        resp = asyncio.run(transport.generate(req))
        assert "model_reasoning_effort=low" in calls[0][0]
        assert "model_reasoning_effort=medium" in calls[1][0] and "resume" in calls[1][0]
        assert "hourly prefix" in calls[0][1] and "hourly prefix" not in calls[1][1]
        assert transport.max_session_turns == 16
        assert (resp.usage.provider_input_tokens, resp.usage.cache_read_tokens, resp.usage.output_tokens,
                resp.usage.thinking_tokens, resp.usage.total_tokens) == (100, 80, 5, 0, 105)
        assert ledger.summarize()["sum_iecu"] == resp.usage.iecu * 2


def test_btc_leader_separates_closed_and_live_4h_with_conflict_flag(monkeypatch):
    from quantum_edge_core.orchestrator import deterministic_orchestrator as orch
    now = 1800000000
    monkeypatch.setattr(orch.time, "time", lambda: now)
    class Feed:
        def fetch_ticker(self, symbol):
            return {"last": 98.98, "timestamp": now * 1000}
        def fetch_ohlcv(self, symbol, timeframe, limit):
            step = 3600000 if timeframe == "1h" else 900000
            return [[now*1000 - (limit-i)*step, 100, 104, 98,
                     102.75 if timeframe == "1h" and i == limit-1 else 100, 1]
                    for i in range(limit)]
    pulse = _fetch_btc_leader_pulse(Feed())
    assert pulse["chg_4h_live_bps"] == -102 and pulse["chg_4h_bps"] == 275
    assert "|4h_closed=275.0bps|4h_live=-102.0bps|conflict=Y" in format_btc_leader_line(pulse)


def test_qe_harness_cli_context_compact_shrinks_payload_using_canonical_serializer(tmp_path, monkeypatch):
    raw = _make_4pair_bundle().contexts_by_symbol["SOLUSDT"]
    raw["market_snapshot"]["ts_utc"] = "2026-12-01T00:00:00Z"
    ctx = FullMarketContext.model_validate(raw)
    monkeypatch.setattr(qe_harness_cli, "create_bingx_vst_client", lambda: object())
    monkeypatch.setattr(qe_harness_cli, "fetch_full_vst_context", lambda *a, **kw: ctx)
    paths = [tmp_path/"full", tmp_path/"compact"]
    for path, flags in zip(paths, ([], ["--compact"])):
        assert qe_harness_cli.main(["context", "--symbol", "SOLUSDT", "--out", str(path), *flags]) == 0
    payload = json.loads(paths[1].read_text(), parse_float=Decimal)
    decoded = {tf: MarketContextSerializer.decode_ohlcv_tick_delta(text)["bars"]
               for tf, text in payload["ohlcv_by_tf"].items()}
    payload["ohlcv_by_tf"] = decoded
    assert payload == json.loads(paths[0].read_text(), parse_float=Decimal)
    reduction = 100 * (1 - paths[1].stat().st_size / paths[0].stat().st_size)
    print(f"COMPACT_REDUCTION={reduction:.2f}")
    assert reduction >= 60


def test_run_vst_session_cli_parses_hermes_token_diet_and_terra_canary_flags():
    parser = build_parser()
    flags = ["--hermes-token-diet", "--transport", "codex-direct", "--model", "gpt-6.1-terra", "--duration-minutes", "15"]
    args = parser.parse_args(flags)
    assert (args.persona, args.reuse_session, args.codex_stage1_effort, args.codex_stage2_effort) == ("hermes", True, "low", "medium")
    override = parser.parse_args(flags + ["--persona", "default", "--no-reuse-session", "--codex-stage2-effort", "high"])
    assert (override.persona, override.reuse_session, override.codex_stage2_effort) == ("default", False, "high")
    assert parser.parse_args([]).persona == "default"
