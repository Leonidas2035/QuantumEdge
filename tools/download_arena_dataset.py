"""One-shot, unauthenticated BingX public archive download; never submits orders."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats, BingXRestRateLimiter, to_ccxt_swap_symbol as _to_ccxt_swap_symbol,
    create_public_bingx_mainnet_client,
)
from quantum_edge_core.market_data.replay_store import ARENA_TIMEFRAMES, CausalArenaDatasetStore

OHLCV_COLUMNS = ['ts','open','high','low','close','volume']


def _frame(rows, columns):
    df = pd.DataFrame(rows, columns=columns)
    df['ts'] = df['ts'].astype('int64')
    for c in columns[1:]:
        df[c] = df[c].astype('float64')
    return df.drop_duplicates('ts').sort_values('ts').reset_index(drop=True)


def fetch_ohlcv_paginated(client, limiter, symbol, tf, start_ms, end_ms, *, mark=False):
    step = ARENA_TIMEFRAMES[tf][0]
    cursor, rows = start_ms, []
    while cursor < end_ms:
        page_end = min(end_ms, cursor+1000*step)
        params = {'until':page_end-1}
        if mark:
            params['price'] = 'mark'  # Installed CCXT maps this to public markPriceKlines.
        page = limiter.call_with_rate_limit(client.fetch_ohlcv,_to_ccxt_swap_symbol(symbol),tf,cursor,1000,params)
        rows.extend(r[:6] for r in page if cursor<=int(r[0])<page_end)
        cursor = page_end
    return _frame(rows, OHLCV_COLUMNS)


def normalize_mark_open_timestamps(df):
    """CCXT BingX parse_ohlcv uses closeTime; map inclusive minute-end to open."""
    result = df.copy()
    remainder = result.ts % 60_000
    if not remainder.isin([0,59_999]).all():
        raise ValueError('unrecognized mark kline timestamp alignment')
    result['ts'] = (result.ts // 60_000 * 60_000).astype('int64')
    return result.drop_duplicates('ts').sort_values('ts').reset_index(drop=True)


def fetch_mark_klines_paginated(client, limiter, symbol, start_ms, end_ms):
    try:
        return normalize_mark_open_timestamps(fetch_ohlcv_paginated(client,limiter,symbol,'1m',start_ms,end_ms,mark=True)), None
    except Exception as exc:
        return _frame([],OHLCV_COLUMNS), type(exc).__name__+': '+str(exc)[:200]


def fetch_funding_history_paginated(client, limiter, symbol, start_ms, end_ms):
    rows, cursor = [], start_ms
    while cursor < end_ms:
        page = limiter.call_with_rate_limit(client.fetch_funding_rate_history,_to_ccxt_swap_symbol(symbol),cursor,1000)
        batch = [r for r in page if r.get('timestamp') is not None and cursor<=r['timestamp']<end_ms]
        rows.extend((r['timestamp'],r['fundingRate']) for r in batch)
        if not batch:
            break
        cursor = max(int(r['timestamp']) for r in batch)+1
        if len(page)<1000:
            break
    return _frame(rows,['ts','funding_rate'])


def fetch_oi_history_failsoft(client, limiter, symbol, start_ms, end_ms):
    rows, cursor = [], start_ms
    if client.has.get('fetchOpenInterestHistory'):
        try:
            while cursor < end_ms:
                page = limiter.call_with_rate_limit(client.fetch_open_interest_history,_to_ccxt_swap_symbol(symbol),'15m',cursor,200)
                batch = [(r['timestamp'],r.get('openInterestAmount') or r.get('openInterestValue')) for r in page if r.get('timestamp') is not None and cursor<=r['timestamp']<end_ms]
                rows.extend(batch)
                if not batch or len(page)<200:
                    break
                cursor = max(r[0] for r in batch)+1
            if rows:
                return _frame(rows,['ts','oi']), 'HISTORICAL'
        except Exception:
            pass
    try:
        r = limiter.call_with_rate_limit(client.fetch_open_interest,_to_ccxt_swap_symbol(symbol))
        value = r.get('openInterestAmount') or r.get('openInterestValue')
        if value is not None and r.get('timestamp') is not None:
            return _frame([(r['timestamp'],value)],['ts','oi']), 'SNAPSHOT_ONLY_UNAVAILABLE_HIST'
    except Exception:
        pass
    return _frame([],['ts','oi']), 'SNAPSHOT_ONLY_UNAVAILABLE_HIST'


def validate_continuity(df, step_ms, eval_start_ms, eval_end_ms):
    ts = df.ts.to_numpy(dtype=np.int64)
    start = ((eval_start_ms+step_ms-1)//step_ms)*step_ms
    expected = np.arange(start,eval_end_ms-step_ms+1,step_ms,dtype=np.int64)
    actual = ts[(ts>=eval_start_ms)&(ts+step_ms<=eval_end_ms)]
    missing = len(np.setdiff1d(expected,actual))
    return dict(rows_total=len(df),rows_eval=len(actual),monotonic=bool(df.ts.is_monotonic_increasing),
                missing_bars=int(missing),missing_bars_pct=100*missing/max(1,len(expected)),duplicates=int(df.ts.duplicated().sum()))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--symbols',default='BNBUSDT,LINKUSDT,SUIUSDT,BTCUSDT')
    p.add_argument('--days',type=int,default=7)
    p.add_argument('--end-utc')
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--freeze-windows',action='store_true')
    return p


def main(argv=None):
    args=build_parser().parse_args(argv)
    if args.days<1:
        raise ValueError('days must be positive')
    symbols=list(dict.fromkeys(s.strip().upper() for s in args.symbols.split(',') if s.strip()))
    if not symbols or any(not s.endswith('USDT') or not s.isalnum() for s in symbols):
        raise ValueError('invalid symbols')
    if args.freeze_windows and 'BTCUSDT' not in symbols:
        raise ValueError('BTCUSDT is required for causal regime windows')
    end=datetime.fromisoformat(args.end_utc.replace('Z','+00:00')) if args.end_utc else datetime.now(timezone.utc)
    if end.tzinfo is None:
        raise ValueError('end-utc must include timezone')
    end_ms=int(end.timestamp()*1000)//300_000*300_000
    start_ms=end_ms-args.days*86_400_000
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError('refusing to overwrite an existing immutable dataset')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    stats=ApiBudgetStats()
    limiter=BingXRestRateLimiter(rate_per_sec=4.,burst=6,stats=stats)
    client=create_public_bingx_mainnet_client()
    manifest=dict(schema='QE_ARENA_7D_DATASET_V3',symbols=symbols,eval_start_ms=start_ms,eval_end_ms=end_ms,days=args.days,
                  l2_source='HISTORICAL_PROXY',index_source='MARK_PROXY',oi_sources={},files={})
    def save(name,df,extra=None):
        path=args.out_dir/name
        df.to_parquet(path,index=False)
        manifest['files'][name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows_total':len(df),**(extra or {})}
    for symbol in symbols:
        for tf,(step,warmup) in ARENA_TIMEFRAMES.items():
            df=fetch_ohlcv_paginated(client,limiter,symbol,tf,start_ms//step*step-warmup*step,end_ms)
            save(f'{symbol}_ohlcv_{tf}.parquet',df,validate_continuity(df,step,start_ms,end_ms))
            print(symbol,tf,manifest['files'][f'{symbol}_ohlcv_{tf}.parquet'],flush=True)
        mark,error=fetch_mark_klines_paginated(client,limiter,symbol,start_ms-400*60_000,end_ms)
        save(f'{symbol}_mark_1m.parquet',mark,{'error':error,'timestamp_semantics':'OPEN_MS_NORMALIZED_FROM_CCXT_CLOSE_TIME',**validate_continuity(mark,60_000,start_ms,end_ms)})
        funding=fetch_funding_history_paginated(client,limiter,symbol,start_ms-8*3_600_000,end_ms)
        save(f'{symbol}_funding.parquet',funding)
        oi,source=fetch_oi_history_failsoft(client,limiter,symbol,start_ms-350*900_000,end_ms)
        manifest['oi_sources'][symbol]=source
        save(f'{symbol}_oi_15m.parquet',oi,{'oi_source':source})
    manifest['dataset_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest['api_stats']=stats.snapshot()
    (args.out_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    if args.freeze_windows:
        store=CausalArenaDatasetStore(args.out_dir)
        specs=store.select_stratified_event_windows(trading_symbols=tuple(s for s in symbols if s!='BTCUSDT'))
        store.save_frozen_windows(specs,args.out_dir/'frozen_t0_windows.jsonl.gz')
        print('FROZEN_WINDOWS',len(specs),flush=True)
    print('DATASET_SHA256',manifest['dataset_sha256'],flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
