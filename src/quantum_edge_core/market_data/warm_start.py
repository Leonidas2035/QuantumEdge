"""Native public BingX backfill, injectable for strictly offline tests."""
from __future__ import annotations
import aiohttp
import logging

logger = logging.getLogger(__name__)

BASE_URL = 'https://open-api.bingx.com'

async def fetch_public_json(path, params):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        async with session.get(BASE_URL + path, params=params) as response:
            response.raise_for_status()
            result = await response.json()
            if str(result.get('code', 0)) != '0':
                raise ValueError(f"BingX public endpoint rejected request (code={result.get('code')}, message={str(result.get('msg') or '')[:200]})")
            return result

async def run_warm_start(symbol, writer=None, *, fetcher=None):
    fetcher = fetcher or fetch_public_json
    try:
        result = await fetcher('/openApi/swap/v3/quote/klines',
            dict(symbol=symbol.replace('USDT','-USDT'), interval='1m', limit=120))
    except ValueError as exc:
        logger.warning('Warm start %s: %s', symbol, exc)
        raise
    rows = sorted(result.get('data') or [], key=lambda r: int(r['time']))
    for row in rows:
        if writer is not None:
            writer.enqueue('kline', dict(symbol=symbol, interval='1m'),
                {key: float(row[key]) for key in ('open','high','low','close','volume')},
                int(row['time']) * 1000000)
    return rows
