"""Best-effort post-trade reporter, independent of trading decisions."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
import httpx

logger = logging.getLogger(__name__)


class LocalPostTradeReporter:
    def __init__(self, base_url: str = 'http://127.0.0.1:8081/v1', *, timeout_sec: float = 8.0,
                 http_transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(base_url=base_url.rstrip('/'), timeout=timeout_sec, transport=http_transport)
        self._tasks: set[asyncio.Task[None]] = set()

    def submit(self, trade: dict[str, Any]) -> bool:
        if len(self._tasks) >= 4:
            return False
        task = asyncio.create_task(self._report(dict(trade)))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def _report(self, trade: dict[str, Any]) -> None:
        try:
            response = await self._http.post('chat/completions', json={'model': 'qwen3.5-4b-q4_k_m',
                'messages': [{'role': 'system', 'content': 'Summarize the closed trade briefly.'},
                             {'role': 'user', 'content': json.dumps(trade, default=str)}],
                'max_tokens': 160, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}})
            response.raise_for_status()
            logger.info('Post-trade summary: %s', response.json()['choices'][0]['message']['content'])
        except Exception as exc:
            logger.warning('Post-trade reporter unavailable: %s', exc)

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._http.aclose()
