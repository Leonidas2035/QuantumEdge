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
