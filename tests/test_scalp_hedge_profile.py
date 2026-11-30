"""Offline regression coverage for Codex output accounting."""
import asyncio
import json

import pytest

from quantum_edge_core.contracts.optimization import RequestStatus
from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport, LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


def test_codex_direct_computes_nonzero_iecu_when_reasoning_tokens_omitted(tmp_path, monkeypatch):
    with UsageLedger(tmp_path / 'usage.sqlite') as ledger:
        transport = CodexDirectCliTransport(ledger, sandbox_cwd=tmp_path / 'cwd')
        req = LLMRequest(decision_id='d', stage='stage2_drill', model='default', system_instruction='s')

        async def success(*args):
            return '\n'.join(map(json.dumps, [
                {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{}'}},
                {'type': 'turn.completed', 'usage': {'input_tokens': 100, 'cached_input_tokens': 20, 'output_tokens': 30}},
            ]))

        monkeypatch.setattr(transport, '_invoke_subprocess', success)
        response = asyncio.run(transport.generate(req))
        assert response.usage.thinking_tokens == 0
        assert response.usage.output_tokens == 30
        assert response.usage.iecu == 231
        assert ledger.summarize()['cloud_iecu'] == 231

        async def timeout(*args):
            raise TimeoutError('timeout')

        monkeypatch.setattr(transport, '_invoke_subprocess', timeout)
        with pytest.raises(TimeoutError):
            asyncio.run(transport.generate(req))

        async def quota(*args):
            raise RuntimeError('usage limit')

        monkeypatch.setattr(transport, '_invoke_subprocess', quota)
        with pytest.raises(RuntimeError, match='quota'):
            asyncio.run(transport.generate(req))
        rows = ledger.fetch_usage_rows()
        assert [row['request_status'] for row in rows] == [RequestStatus.OK.value, RequestStatus.TIMEOUT.value, RequestStatus.QUOTA_REACHED.value]
        assert all(row['thinking_tokens'] is None and row['iecu'] is None for row in rows[1:])
