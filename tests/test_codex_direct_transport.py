"""Offline contract tests for the Codex CLI transport."""
import asyncio
import json
from pathlib import Path

import pytest

from quantum_edge_core.contracts.optimization import RequestStatus, ThinkingLevel, TradeDecisionV2, TransportChannel
from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport, LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tools.run_vst_session import _build_codex_transport, build_parser


def request(**kwargs):
    return LLMRequest(decision_id="d1", stage="stage2_drill", model="default",
                      system_instruction="system", p2_dynamic_tail="user",
                      response_schema={"type": "object", "properties": {"action": {"type": "string"}},
                                       "required": ["action"], "additionalProperties": False}, **kwargs)


def test_codex_direct_cli_transport_parses_jsonl_usage_and_last_message_into_ledger(tmp_path, monkeypatch):
    with UsageLedger(tmp_path / "ledger.sqlite") as ledger:
        workspace = Path('/dev/shm/quantumedge') / ('test_codex_' + tmp_path.name)
        transport = CodexDirectCliTransport(ledger, codex_bin="codex", sandbox_cwd=workspace)
        async def invoke(cmd, prompt, timeout):
            assert cmd[-1] == "-" and "system" in prompt and "user" in prompt
            assert cmd[cmd.index('-s') + 1] == 'read-only'
            assert '--skip-git-repo-check' in cmd and '--ephemeral' in cmd
            schema = json.loads(Path(cmd[cmd.index('--output-schema') + 1]).read_text())
            assert schema['additionalProperties'] is False and set(schema['required']) == set(schema['properties'])
            decision = TradeDecisionV2(regime_read='Range-bound market', primary_edge='No valid edge', counter_thesis='Possible breakout', action='HOLD', symbol='BNBUSDT', confidence=0.5, hold_blocker_code='NEGATIVE_EV_NET')
            Path(cmd[cmd.index('-o') + 1]).write_text(decision.model_dump_json())
            return json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 30, "reasoning_tokens": 10}})
        monkeypatch.setattr(transport, '_invoke_subprocess', invoke)
        req = request(thinking_level=ThinkingLevel.XHIGH)
        req.response_schema = TradeDecisionV2.model_json_schema()
        result = asyncio.run(transport.generate(req))
        assert json.loads(result.text)['action'] == 'HOLD'
        assert result.usage.transport == TransportChannel.CODEX_DIRECT
        assert result.usage.iecu == 231
        assert result.usage.output_tokens == 20 and result.usage.thinking_tokens == 10
        assert ledger.summarize()['cloud_requests_count'] == 1
        assert ledger.summarize()['cloud_iecu'] == 231
        assert list(workspace.iterdir()) == []
        workspace.rmdir()


def test_codex_direct_cli_transport_maps_quota_and_timeout_to_unknown_usage(tmp_path, monkeypatch):
    with UsageLedger(tmp_path / 'ledger.sqlite') as ledger:
        transport = CodexDirectCliTransport(ledger, sandbox_cwd=tmp_path / 'empty')
        async def quota(*args):
            raise RuntimeError('usage limit reached')
        monkeypatch.setattr(transport, '_invoke_subprocess', quota)
        with pytest.raises(RuntimeError, match='quota'):
            asyncio.run(transport.generate(request()))
        async def timeout(*args):
            raise TimeoutError('late')
        monkeypatch.setattr(transport, '_invoke_subprocess', timeout)
        with pytest.raises(TimeoutError):
            asyncio.run(transport.generate(request()))
        rows = ledger.fetch_usage_rows()
        assert [row['request_status'] for row in rows] == [RequestStatus.QUOTA_REACHED.value, RequestStatus.TIMEOUT.value]
        assert all(row['provider_input_tokens'] is None and row['iecu'] is None for row in rows)
        assert list(transport.sandbox_cwd.iterdir()) == []


def test_run_vst_session_builds_codex_direct_transport_without_gemini_model_leak(tmp_path, monkeypatch):
    args = build_parser().parse_args(['--transport', 'codex-direct'])
    with UsageLedger(tmp_path / 'ledger.sqlite') as ledger:
        transport = _build_codex_transport(args, ledger)
        transport.sandbox_cwd = tmp_path / 'empty'
        async def invoke(cmd, prompt, timeout):
            assert '-m' not in cmd
            return json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{}'}}) + '\n' + json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 10, 'cached_input_tokens': 0, 'output_tokens': 5}})
        monkeypatch.setattr(transport, '_invoke_subprocess', invoke)
        result = asyncio.run(transport.generate(LLMRequest(decision_id='d', stage='stage2_drill', model=args.model, system_instruction='s')))
        assert args.model == 'default' and result.usage.thinking_tokens == 0
        assert result.usage.iecu == 35 and ledger.summarize()['cloud_iecu'] == 35


def _stateful_jsonl(thread_id, cached_tokens, *, id_key="thread_id"):
    return "\n".join(map(json.dumps, [
        {"type": "thread.started", id_key: thread_id},
        {"type": "turn.completed", "usage": {
            "input_tokens": 100, "cached_input_tokens": cached_tokens, "output_tokens": 5,
        }},
    ]))


def test_codex_reuse_session_resumes_with_cycle_delta_and_records_cache_usage(tmp_path, monkeypatch):
    from dataclasses import replace

    thread_id = "11111111-1111-4111-8111-111111111111"
    args = build_parser().parse_args(["--transport", "codex-direct", "--reuse-session"])
    with UsageLedger(tmp_path / "ledger.sqlite") as ledger:
        transport = _build_codex_transport(args, ledger)
        transport.sandbox_cwd = tmp_path / "workspace"
        calls = []

        async def invoke(cmd, prompt, timeout):
            calls.append((cmd, prompt))
            assert "--ephemeral" not in cmd
            assert "--json" in cmd and "--skip-git-repo-check" in cmd and cmd[-1] == "-"
            assert Path(cmd[cmd.index("--output-schema") + 1]).exists()
            Path(cmd[cmd.index("-o") + 1]).write_text('{"action":"HOLD"}')
            return _stateful_jsonl(thread_id, 80 if len(calls) > 1 else 0)

        monkeypatch.setattr(transport, "_invoke_subprocess", invoke)

        async def run():
            first = request(p1_slow_prefix="stable macro data")
            await transport.generate(first)
            assert transport._active_thread_id == thread_id and transport._session_turns == 1
            response = await transport.generate(replace(first, p2_dynamic_tail="second snapshot"))
            assert response.interaction_id == thread_id
            assert response.usage.cache_read_tokens == 80
            await transport.generate(replace(first, p1_slow_prefix="updated macro data",
                                             p2_dynamic_tail="third snapshot"))
            assert transport._session_turns == 3

        asyncio.run(run())
        first_cmd, first_prompt = calls[0]
        assert first_cmd[1:2] == ["exec"] and "-s" in first_cmd and "-C" in first_cmd
        assert "[SYSTEM]\nsystem" in first_prompt and "stable macro data" in first_prompt
        resume_cmd, delta = calls[1]
        assert resume_cmd[1:3] == ["exec", "resume"] and resume_cmd[-2:] == [thread_id, "-"]
        assert "-s" not in resume_cmd and "-C" not in resume_cmd
        assert 'sandbox_mode="read-only"' in resume_cmd
        assert "second snapshot" in delta and "stable macro data" not in delta and "[SYSTEM" not in delta
        assert "[P1 REPLACEMENT]\nupdated macro data" in calls[2][1]
        assert [row["cache_read_tokens"] for row in ledger.fetch_usage_rows()] == [0, 80, 80]
        assert list(transport.sandbox_cwd.iterdir()) == []


def test_codex_reuse_session_rotates_at_cap_and_falls_back_on_missing_thread(tmp_path, monkeypatch):
    thread_a = "11111111-1111-4111-8111-111111111111"
    thread_b = "22222222-2222-4222-8222-222222222222"
    thread_c = "33333333-3333-4333-8333-333333333333"
    calls = []
    with UsageLedger(tmp_path / "ledger.sqlite") as ledger:
        transport = CodexDirectCliTransport(
            ledger, sandbox_cwd=tmp_path / "workspace", reuse_session=True, max_session_turns=2,
        )

        async def invoke(cmd, prompt, timeout):
            calls.append((cmd, prompt))
            attempt = len(calls)
            if attempt == 4:
                # The missing session can be reported in JSONL or via a nonzero subprocess exit.
                return json.dumps({"type": "turn.failed", "error": {"message": f"No saved session found with ID {thread_b}"}})
            if attempt == 6:
                raise RuntimeError("usage limit reached")
            Path(cmd[cmd.index("-o") + 1]).write_text('{"action":"HOLD"}')
            return _stateful_jsonl([thread_a, thread_a, thread_b, None, thread_c][attempt - 1], 0,
                                   id_key="session_id" if attempt in (3, 5) else "thread_id")

        monkeypatch.setattr(transport, "_invoke_subprocess", invoke)

        async def run():
            req = request(p1_slow_prefix="stable macro data")
            for expected in (thread_a, thread_a, thread_b, thread_c):
                assert (await transport.generate(req)).interaction_id == expected
            assert transport._active_thread_id == thread_c and transport._session_turns == 1
            with pytest.raises(RuntimeError, match="quota"):
                await transport.generate(req)
            assert transport._active_thread_id is None

        asyncio.run(run())
        for index in (0, 2, 4):
            assert "resume" not in calls[index][0] and "--ephemeral" not in calls[index][0]
            assert "stable macro data" in calls[index][1]
        assert calls[1][0][-2] == thread_a and calls[3][0][-2] == thread_b
        assert calls[5][0][-2] == thread_c and len(calls) == 6
        rows = ledger.fetch_usage_rows()
        assert rows[3]["request_status"] == RequestStatus.ERROR.value
        assert rows[4]["retry_of"] == rows[3]["record_id"]
        assert rows[5]["request_status"] == RequestStatus.QUOTA_REACHED.value
        assert list(transport.sandbox_cwd.iterdir()) == []


def test_codex_usage_fallback_distinguishes_equal_input_from_cumulative_totals():
    from quantum_edge_ml.model_router.backends.transport import _CodexThreadTotals, _compute_codex_turn_delta
    previous = _CodexThreadTotals(100, 0, 5, 0)
    turn, totals = _compute_codex_turn_delta(stream_usage={'input_tokens':100,'cached_input_tokens':80,'output_tokens':5}, rollout_last_usage=None, prev_totals=previous, is_resumed_turn=True)
    assert turn['input_tokens']==100 and turn['cached_input_tokens']==80
    assert totals.input_tokens == 200
    previous = _CodexThreadTotals(97857, 10000, 5000, 300)
    turn, totals = _compute_codex_turn_delta(stream_usage={'input_tokens':138666,'cached_input_tokens':46480,'output_tokens':5635,'reasoning_tokens':520}, rollout_last_usage=None, prev_totals=previous, is_resumed_turn=True)
    assert (turn['input_tokens'],turn['cached_input_tokens'],turn['output_tokens'],turn['reasoning_tokens']) == (40809,36480,415,220)
    assert turn['input_tokens']-turn['cached_input_tokens']+.05*turn['cached_input_tokens']+5*(turn['output_tokens']+turn['reasoning_tokens'])==9328
    assert totals.input_tokens==138666
