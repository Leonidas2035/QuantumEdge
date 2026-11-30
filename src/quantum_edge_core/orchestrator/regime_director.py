"""Asynchronous, advisory cloud regime director using the canonical LLM transport."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from quantum_edge_core.contracts.optimization import ThinkingLevel
from quantum_edge_ml.model_router.backends.transport import LLMRequest, LLMTransport


class RegimeDirectiveV1(BaseModel):
    model_config = ConfigDict(extra='forbid')
    regime: Literal['ALLOW_BOTH_DCA', 'LONG_DCA_ONLY', 'SHORT_DCA_ONLY', 'HEDGE_ONLY', 'PAUSE_VOLATILITY']
    max_dca_levels: int = Field(ge=1, le=4)
    grid_spacing_mult: float = Field(ge=.8, le=2.5)
    rationale: str = Field(max_length=160)


class RegimeDirector:
    """Schedule nonblocking refreshes; failures retain the last known directive."""
    def __init__(self, transport: LLMTransport, *, model: str = 'default', interval_sec: float = 900,
                 timeout_sec: float = 60) -> None:
        if interval_sec <= 0 or timeout_sec <= 0:
            raise ValueError('interval and timeout must be positive')
        self.transport, self.model = transport, model
        self.interval_sec, self.timeout_sec = interval_sec, timeout_sec
        self.directive = RegimeDirectiveV1(regime='ALLOW_BOTH_DCA', max_dca_levels=4,
            grid_spacing_mult=1.0, rationale='Use deterministic entry filters until cloud update')
        self.last_attempt: float | None = None
        self.last_error: str | None = None
        self._task: asyncio.Task[None] | None = None
        self._btc_spike_latched = False
        self._refresh_requested = False

    def maybe_schedule(self, context: dict[str, Any], *, btc_15m_bps: float = 0,
                       hedge_opened: bool = False, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        spike = abs(btc_15m_bps) >= 60
        self._refresh_requested |= (spike and not self._btc_spike_latched) or hedge_opened
        self._btc_spike_latched = spike
        due = self.last_attempt is None or current - self.last_attempt >= self.interval_sec
        if self._task is not None and not self._task.done():
            return False
        if not (due or self._refresh_requested):
            return False
        self._refresh_requested = False
        self.last_attempt = current
        self._task = asyncio.create_task(self._refresh(dict(context)))
        return True

    async def _refresh(self, context: dict[str, Any]) -> None:
        req = LLMRequest(decision_id=f'regime-{uuid.uuid4().hex}', stage='single_shot', model=self.model,
            system_instruction='Return a conservative XRP DCA regime directive as JSON. Existing positions still need protection.',
            p2_dynamic_tail=json.dumps(context, separators=(',', ':'), default=str),
            response_schema=RegimeDirectiveV1.model_json_schema(), thinking_level=ThinkingLevel.HIGH,
            timeout_sec=self.timeout_sec)
        try:
            resp = await asyncio.wait_for(self.transport.generate(req), timeout=self.timeout_sec)
            self.directive = RegimeDirectiveV1.model_validate_json(resp.text)
            self.last_error = None
        except Exception as exc:
            self.last_error = f'{type(exc).__name__}: {exc}'

    async def close(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
