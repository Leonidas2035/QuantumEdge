"""Offline Wave 1 SHM bridge regressions."""
import asyncio
from quantum_edge_core.market_data.shm_store import ShmSnapshotStore
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge


def test_shm_first_health_microstructure_and_no_subscriber(tmp_path, monkeypatch):
    monkeypatch.setattr('quantum_edge_core.market_data.shm_store._is_ram_path', lambda _: True)
    store = ShmSnapshotStore(tmp_path)
    store.write_market_snapshot('LINKUSDT', dict(last_price=7.67, bid=7.66, ask=7.68,
        feed_venue_id='BINGX_MAINNET', orderflow={'ofi_1s': 2}, derivs={'open_interest': 3}))
    bridge = HubSnapshotBridge(shm_store=store)
    assert bridge.start_background() is None
    assert bridge.get_live_feed_health(symbols=['LINKUSDT'])['live_ws_active']
    snap = bridge.get_fresh_snapshot('LINKUSDT')
    assert snap['feed_venue_id'] == 'BINGX_MAINNET'
    assert snap['orderflow']['ofi_1s'] == 2 and snap['derivs']['open_interest'] == 3
    assert not bridge.get_live_feed_health(symbols=['LINKUSDT','BTCUSDT'])['live_ws_active']
    assert store.snapshot_status['market_BTCUSDT'] == 'MISSING'
    (tmp_path/'broken.json').write_text('{')
    assert store.read_latest('broken')[1]
    assert store.snapshot_status['broken'] == 'CORRUPT'
    assert store.read_latest('market_LINKUSDT', max_age_sec=0)[1]
    assert store.snapshot_status['market_LINKUSDT'] == 'STALE'


def test_bridge_rejects_synthetic_and_normalizes_seconds():
    bridge = HubSnapshotBridge()
    assert bridge.ingest_message('market.depth.LINKUSDT', {'price':2797.86}) is None
    snap = bridge.ingest_message('depth.LINKUSDT', {'price':7.67, 'bid':'bad', 'ask':None,
        'timestamp':1800000000, 'orderflow':{'cvd_ratio_60s':.2}})
    assert snap['ts_exchange_ms'] == 1800000000000
    assert snap['orderflow']['cvd_ratio_60s'] == .2


def test_native_warmstart_symbols_and_usd_microstructure():
    from quantum_edge_core.market_data.config import CANONICAL_7_SYMBOLS, TsdbConfig
    from quantum_edge_core.market_data.warm_start import run_warm_start
    from quantum_edge_core.market_data.microstructure.calculator import MicrostructureCalculator
    assert len(CANONICAL_7_SYMBOLS)==7 and 'AAVEUSDT' in CANONICAL_7_SYMBOLS and 'SUIUSDT' not in CANONICAL_7_SYMBOLS
    calls=[]
    async def fetch(path, params):
        calls.append((path,params))
        return {'data':[dict(time=1000,open=1,high=2,low=1,close=2,volume=3)]}
    assert len(asyncio.run(run_warm_start('BTCUSDT',fetcher=fetch)))==1
    assert calls[0][0]=='/openApi/swap/v3/quote/klines' and calls[0][1]['limit']==120
    calc=MicrostructureCalculator()
    calc.update_trade(10_000_000_000, .77, 30000,'buy')
    m=calc.snapshot_v2('XRPUSDT',[[.77,30000]],[[.7701,20000]],10_000_000_000,.0001)
    assert m['cvd_usd_60s']==23100 and m['cvd_ratio_60s']==1
    assert m['absorption_score']==1 and -.001<m['wall_persistence_sec']<.001
    m=calc.snapshot_v2('XRPUSDT',[[.77,30000]],[[.7701,20000]],16_000_000_000,.0001)
    assert m['wall_persistence_sec']==6


def test_global_gate_outlier_and_silence(tmp_path):
    from quantum_edge_core.market_data.wakeup_gate import SymmetricCusumFilter, EventDrivenWakeupGate, ShadowWakeupLogger
    from quantum_edge_core.orchestrator.event_loop import EventDrivenTradingLoop
    f=SymmetricCusumFilter(); f.update(7.67); before=(f.last_price,f.ewma_var)
    assert f.update(2797.86) is None and before==(f.last_price,f.ewma_var)
    gate=EventDrivenWakeupGate(virtual_clock=True,shadow_logger=ShadowWakeupLogger(tmp_path/'wake.log'))
    async def run():
        await gate.evaluate_tick(symbol='BTCUSDT',price=100,ts_sec=1000,imbalance_top10=.9)
        assert await gate.poll_deadline(1001)
        await gate.evaluate_tick(symbol='ETHUSDT',price=100,ts_sec=1010,imbalance_top10=.9)
        assert await gate.poll_deadline(1011) is None
        urgent=await gate.evaluate_tick(symbol='ETHUSDT',price=100,ts_sec=1012,thesis_invalidated=True)
        assert urgent and urgent.urgent_bypass
        class Store:
            def read_latest(self,*a,**kw): return None,True,1000
            def write_atomic(self,*a,**kw): pass
        loop=EventDrivenTradingLoop(orchestrator=None,prefetch=None,shm_store=Store(),symbols=[],wakeup_gate=gate)
        assert await loop.poll_trigger(2000) is None
        assert await loop.poll_trigger(2900)=='SILENCE_FALLBACK_POLL'
    asyncio.run(run())


def test_hub_publishes_canonical_snapshot_and_derivative_batch(tmp_path, monkeypatch):
    import logging
    from types import SimpleNamespace
    from quantum_edge_core.events import OrderBookUpdate
    from quantum_edge_core.market_data.hub import MarketDataHubService
    from quantum_edge_core.market_data.config import CANONICAL_7_SYMBOLS
    monkeypatch.setattr('quantum_edge_core.market_data.shm_store._is_ram_path', lambda _: True)
    hub=object.__new__(MarketDataHubService)
    hub.shm_store=ShmSnapshotStore(tmp_path)
    hub.config=SimpleNamespace(mode='live',symbols=CANONICAL_7_SYMBOLS)
    hub._shm_interval=.25; hub._shm_last={}; hub._shm_flow={}; hub._shm_hawkes={}
    hub._flow_by_symbol={}; hub._derivs_by_symbol={}; hub.oi_history={}
    hub._instrument_steps={'XRPUSDT':(.0001,.1)}
    hub._shm_bridge=HubSnapshotBridge(); hub.logger=logging.getLogger('test_hub')
    calls=[]
    async def fetch(path,params):
        calls.append((path,params))
        if path.endswith('premiumIndex'):
            return {'data':[{'symbol':s.replace('USDT','-USDT'),'markPrice':'1','lastFundingRate':'.0001'} for s in CANONICAL_7_SYMBOLS]}
        return {'data':{'openInterest':'100'}}
    hub.public_fetcher=fetch
    asyncio.run(hub.refresh_derivatives(now=10000))
    assert len(calls)==8 and len(hub.oi_history)==7
    hub._publish_shm('depth.XRPUSDT',OrderBookUpdate(symbol='XRPUSDT',bids=[[.77,30000]],asks=[[.7701,20000]],timestamp=1800000000))
    snap,stale,_=hub.shm_store.read_latest('market_XRPUSDT')
    assert not stale and snap['feed_venue_id']=='BINGX_MAINNET' and snap['tick_size']==.0001
    assert snap['derivs']['open_interest']==100 and 'cvd_usd_60s' in snap['orderflow']
    assert (tmp_path/'market_XRPUSDT.json').is_file()


def test_hub_disables_legacy_synthetic_publisher_and_quest_default(monkeypatch):
    import ast
    from pathlib import Path
    from quantum_edge_core.market_data.config import TsdbConfig
    monkeypatch.delenv("MARKET_DATA_TSDB_ENABLED", raising=False)
    assert TsdbConfig().enabled is False
    tree = ast.parse(Path("src/quantum_edge_core/market_data/hub.py").read_text())
    service = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MarketDataHubService")
    init = next(n for n in service.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert any(isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Attribute)
               and n.target.attr == "orderbook" and isinstance(n.value, ast.Constant)
               and n.value.value is None for n in ast.walk(init))
    assert not any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                   and n.value.startswith(("market.depth.", "market.walls.", "market.metrics"))
                   for n in ast.walk(service))
