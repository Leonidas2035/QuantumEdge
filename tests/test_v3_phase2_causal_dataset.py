"""Offline archive, model and event-selection causality checks (no network)."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.market_data.replay_store import (
    ARENA_TIMEFRAMES, CausalArenaDatasetStore, arena_bundle_sha256,
)
from tools.download_arena_dataset import validate_continuity


@pytest.fixture
def dataset(tmp_path):
    import tempfile
    # Each test gets an isolated RAM archive; never mutate a shared test fixture.
    root = Path('/dev/shm/quantumedge/p2_test_ds')
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as name:
        path = Path(name)
        base = 1_790_035_200_000 // 86_400_000 * 86_400_000
        symbols = ['BNBUSDT','LINKUSDT','SUIUSDT','BTCUSDT']
        for symbol in symbols:
            for tf,(step,_) in ARENA_TIMEFRAMES.items():
                ts = np.arange(base,base+10*86_400_000,step,dtype=np.int64)
                t = (ts-base)/86_400_000
                close = 100*np.exp(.025*np.sin(t*2*np.pi)+.004*np.sin(t*60))
                width = close*(.001 + .004*(np.sin(t*3)>0))
                df = pd.DataFrame(dict(ts=ts,open=close*.9999,high=close+width,low=close-width,close=close,volume=100+200*(np.arange(len(ts))%47==0)))
                df.to_parquet(path/f'{symbol}_ohlcv_{tf}.parquet',index=False)
                if tf=='1m':
                    df.to_parquet(path/f'{symbol}_mark_1m.parquet',index=False)
            pd.DataFrame({'ts':np.arange(base,base+10*86_400_000,8*3_600_000,dtype=np.int64),'funding_rate':.0001}).to_parquet(path/f'{symbol}_funding.parquet',index=False)
            pd.DataFrame({'ts':[base+10*86_400_000],'oi':[12345.]}).to_parquet(path/f'{symbol}_oi_15m.parquet',index=False)
        manifest=dict(schema='QE_ARENA_7D_DATASET_V3',symbols=symbols,eval_start_ms=base+3*86_400_000,eval_end_ms=base+10*86_400_000,dataset_sha256='synthetic-fixture',oi_sources={s:'SNAPSHOT_ONLY_UNAVAILABLE_HIST' for s in symbols})
        (path/'manifest.json').write_text(json.dumps(manifest))
        yield path


def test_zero_lookahead_perturbation_invariant(dataset):
    from quantum_edge_ml.forecasting.pipeline import ForecastPipeline
    store = CausalArenaDatasetStore(dataset)
    t0 = store.eval_start_ms+3*86_400_000
    a = store.build_causal_t0_bundle(window_id='t0',t0_ms=t0)
    xa = store.slice_closed_bars('BNBUSDT','15m',t0)
    for file in dataset.glob('*.parquet'):
        df = pd.read_parquet(file)
        tf = file.stem.rsplit('_',1)[-1]
        if '_ohlcv_' in file.name or '_mark_' in file.name:
            future = df.ts+ARENA_TIMEFRAMES[tf][0]>t0
            df.loc[future,['open','high','low','close']] *= 1.4
            df.loc[future,'volume'] *= 10
        else:
            df.loc[df.ts>t0,df.columns!='ts'] *= 10
        df.to_parquet(file,index=False)
    changed = CausalArenaDatasetStore(dataset)
    b = changed.build_causal_t0_bundle(window_id='t0',t0_ms=t0)
    xb = changed.slice_closed_bars('BNBUSDT','15m',t0)
    assert asdict(a)==asdict(b) and arena_bundle_sha256(a)==arena_bundle_sha256(b)
    assert (xa.ts+900_000<=t0).all()
    for fa,fb in zip(ForecastPipeline.build_causal_features(xa),ForecastPipeline.build_causal_features(xb)):
        assert np.max(np.abs(fa-fb)) == 0
    # Separate fitted instances exercise StickyCausalHMM, StabilizedGJRGARCH and all LGBM heads.
    pa = ForecastPipeline.fit_from_ohlcv(xa,random_state=42)
    pb = ForecastPipeline.fit_from_ohlcv(xb,random_state=42)
    ra = pa.predict_bundle(symbol='BNBUSDT',ohlcv_df=xa).model_dump()
    rb = pb.predict_bundle(symbol='BNBUSDT',ohlcv_df=xb).model_dump()
    # IDs/timestamps are not model outputs and can differ between fresh predictions.
    for key in ('forecast_id','ts_utc'):
        ra.pop(key,None); rb.pop(key,None)
    assert ra==rb


def test_historical_proxy_l2_provenance_flag(dataset):
    store = CausalArenaDatasetStore(dataset)
    bundle = store.build_causal_t0_bundle(window_id='proxy',t0_ms=store.eval_start_ms)
    for c in bundle.contexts_by_symbol.values():
        assert c['orderbook']['l2_source']=='HISTORICAL_PROXY'
        assert not c['orderbook']['asks'] and not c['orderbook']['bids']
        assert c['microstructure_and_liquidity']['l2_source']=='HISTORICAL_PROXY'
        assert c['microstructure_and_liquidity']['orderflow']['metrics']['layering']=={'asks_layers':0,'bids_layers':0}
        assert c['derivatives']['index_source']=='MARK_PROXY'
        assert c['derivatives']['oi_history']==[]
        assert c['microstructure_and_liquidity']['liqmap']['real_oi']=='N'
    future = store.slice_future_1m_bars('BNBUSDT',store.eval_start_ms,60)
    assert len(future)==60 and future.ts.min()>=store.eval_start_ms
    assert future.mark_low.notna().all()


def test_stratified_event_filter_determinism_and_cooldown(dataset):
    store = CausalArenaDatasetStore(dataset)
    a = store.select_stratified_event_windows(per_regime_quota=2)
    b = store.select_stratified_event_windows(per_regime_quota=2)
    assert a==b and a
    assert len(a)<=8
    assert all(y.t0_ms-x.t0_ms>=1_800_000 for x,y in zip(a,a[1:]))
    assert all(sum(s.regime_bucket==r for s in a)<=2 for r in ('BULL','BEAR','RANGE','HIGH_VOL'))
    one,two=dataset/'one.gz',dataset/'two.gz'
    store.save_frozen_windows(a,one); store.save_frozen_windows(b,two)
    assert one.read_bytes()==two.read_bytes()
    assert store.load_frozen_windows(one)==a
    import gzip
    lines=gzip.decompress(one.read_bytes()).splitlines()
    altered=json.loads(lines[1]); altered['t0_ms']+=300_000
    lines[1]=json.dumps(altered).encode()
    one.write_bytes(gzip.compress(b'\n'.join(lines)))
    with pytest.raises(ValueError,match='checksum'):
        store.load_frozen_windows(one)


def test_validate_continuity_detects_gaps_and_duplicates():
    df=pd.DataFrame({'ts':[0,60_000,60_000,180_000]})
    result=validate_continuity(df,60_000,0,240_000)
    assert result['missing_bars']==1 and result['duplicates']==1 and result['monotonic']
    assert not validate_continuity(df.iloc[::-1],60_000,0,240_000)['monotonic']
    from tools.download_arena_dataset import normalize_mark_open_timestamps
    aligned=normalize_mark_open_timestamps(pd.DataFrame({'ts':[59_999,119_999,179_999]}))
    assert aligned.ts.tolist()==[0,60_000,120_000]
    assert validate_continuity(aligned,60_000,0,180_000)['missing_bars']==0
