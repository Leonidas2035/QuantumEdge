import numpy as np
from pathlib import Path
from tools.liqmap.model import build_heatmap, _round_zone_price, classify_regime, ALT_LEVERAGE_MIX
from tools.orderflow.detectors import detect_absorption, detect_liquidity_grab, detect_trades_delta_usd, detect_icebergs
from quantum_edge_core.execution.analytics_enricher import compute_liqmap_orderflow_signals, compute_market_analytics


def bars(n=100):
    return [[i*3600000, .77, .771, .769, .77, 100] for i in range(n)]


def test_liqmap_v2_tick_size_precision_xrp_and_alt_leverage_mix():
    assert _round_zone_price(.7652,.0001)==.7652
    assert set(ALT_LEVERAGE_MIX)=={5,10,20,50}
    hm=build_heatmap(bars(),symbol='XRPUSDT',tick_size=.0001)
    assert all(abs(z['price']*10000-round(z['price']*10000))<1e-8 for z in hm['zones'])


def test_liqmap_v2_recent_sweeps_3h_gap_detection_and_delta_oi_scaling():
    data=bars(10); data[-1]=[9*3600000,.74,.741,.739,.74,0]
    hm=build_heatmap(data,symbol='XRPUSDT')
    assert hm['recent_sweeps_3h']['swept_long_intensity']>0
    assert hm['recent_sweeps_3h']['bars_since_sweep']==0
    base=bars(10)
    up=build_heatmap(base,oi_series=[(i*3600000,100+i) for i in range(10)])
    down=build_heatmap(base,oi_series=[(i*3600000,100-i) for i in range(10)])
    assert np.sum(up['grid'])>np.sum(down['grid'])
    # Future OI observations cannot alter historical weights.
    oi=[(0,100),(3600000,102)]
    assert build_heatmap(base,oi_series=oi)['grid']==build_heatmap(base,oi_series=oi+[(999999999,1)])['grid']


def test_liqmap_v2_classify_regime_works_on_100_bars():
    data=[[i,100+i,101+i,99+i,100+i,1] for i in range(100)]
    assert classify_regime(data,100)=='bull'


def test_analytics_enricher_sweep_reclaim_signal_liq_skew_and_composite_disabled():
    liq=dict(last_price=1,zones=[dict(price=.99,intensity=.2,dist_pct=-1,side='LONG_LIQ'),dict(price=1.01,intensity=.8,dist_pct=1,side='SHORT_LIQ')],recent_sweeps_3h={'swept_long_intensity':.6})
    out=compute_liqmap_orderflow_signals(liq,{'orderflow':{'cvd_ratio_60s':.2}}, {})
    assert out['sweep_reclaim_signal']=='BULL_SQUEEZE_SETUP' and out['liq_skew']==.6
    result=compute_market_analytics('XRPUSDT',{'1h':bars()}, {'bids':[], 'asks':[]}, {})
    assert result['composite_signal']['status']=='DISABLED'


def test_orderflow_v2_tick_aware_iceberg_spoofing_absorption_and_liquidity_grab():
    events=[dict(type='trade',timestamp=i*1000,price=p,amount=20000,side='sell') for i,p in enumerate([.77,.765,.769])]
    assert detect_liquidity_grab(events)
    assert detect_absorption([events[0]],tick_size=.0001)
    usd,ratio=detect_trades_delta_usd(events)
    assert usd<0 and ratio==-1
    books=[dict(type='book',timestamp=0,bids=[[.77,1]],asks=[[.78,1]]),dict(type='trade',timestamp=1,price=.7701,amount=3,side='sell'),dict(type='book',timestamp=2,bids=[[.77,1]],asks=[[.78,1]])]
    assert detect_icebergs(books,tick_size=.0001)
    assert not detect_icebergs(books,tick_size=.00001)


def test_tsfm_shadow_removed_and_forecast_bundle_clean():
    from quantum_edge_core.contracts.optimization import ForecastBundleV1
    assert not Path('src/quantum_edge_ml/forecasting/tsfm_shadow.py').exists()
    assert ForecastBundleV1.model_fields['tsfm_disagreement'].default is None
    assert '|dis=' not in Path('src/quantum_edge_core/contracts/optimization.py').read_text()


def test_reasoning_router_null_disagreement_matches_zero():
    from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
    router = ReasoningEffortRouter(model_id="gemini-4-carbon")
    kwargs = dict(ctx={}, vst_status={})
    assert router.compute_complexity(forecast={"tsfm_disagreement": None}, **kwargs) == router.compute_complexity(forecast={"tsfm_disagreement": 0.0}, **kwargs)
