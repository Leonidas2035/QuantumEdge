"""Offline causal BTC map, advisory age and LIMIT guard checks."""
from dataclasses import replace

import pytest

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.contracts.optimization import ExternalAdvisoryV1
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    compute_btc_liqmap, format_btc_liqmap_line, _fetch_btc_leader_pulse,
)


def hourly_bars(now):
    return [[now-i*3_600_000, 50000,50010,49990,50000,1000] for i in range(40,0,-1)]


def test_btc_liqmap_closed_bars_and_bps():
    now=1_800_000_000_000
    bars=hourly_bars(now)
    result=compute_btc_liqmap(bars,now_ms=now,current_price=50000)
    assert result['source']=='OHLCV_MODEL'
    assert result['up']['side']=='SHORT_LIQ' and result['dn']['side']=='LONG_LIQ'
    assert result['up']['price']>50000>result['dn']['price']
    assert result['up']['dist_bps']==pytest.approx(round((result['up']['price']/50000-1)*10000,2))
    assert result['dn']['dist_bps']<0
    # Neither an open hourly candle nor future candles may affect the map.
    future=[[now-1,1e8,1e9,1e7,1e8,1e20],[now,1,1,1,1,1e20]]
    assert compute_btc_liqmap(bars+future,now_ms=now,current_price=50000)==result


def test_prefetch_and_both_prompt_paths_include_btc_map(tmp_path, monkeypatch):
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler,ThesisMemoryStore
    from quantum_edge_core.orchestrator.deterministic_orchestrator import StatelessStagePromptAssembler
    from tests.test_phase3_orchestrator import _make_4pair_bundle
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
    import quantum_edge_core.orchestrator.deterministic_orchestrator as module
    now=1_800_000_000_000
    monkeypatch.setattr(module.time,'time',lambda:now/1000)
    class Client:
        def fetch_ohlcv(self,symbol,timeframe,limit):
            step=900000 if timeframe=='15m' else 3600000
            return [[now-i*step,50000,50010,49990,50000,1000] for i in range(40,0,-1)]+[[now,9e8,9e8,9e8,9e8,1e9]]
    pulse=_fetch_btc_leader_pulse(Client())
    assert pulse is not None and pulse['px']==50000
    assert pulse['liqmap']['up'] and pulse['liqmap']['dn']
    line=format_btc_liqmap_line(pulse)
    assert line.startswith('BTC_LIQMAP|px=50000.0|up=') and '|dn=' in line
    bundle=replace(_make_4pair_bundle(),market_leader=pulse)
    legacy=StatelessStagePromptAssembler()
    assert line in legacy.assemble_stage1(bundle=bundle,trigger_summary='test').p2_dynamic
    assert line in legacy.assemble_stage2(bundle=bundle,candidate_symbol='BTCUSDT',stage1_summary={}).p2_dynamic
    with ThesisMemoryStore(tmp_path/'theses.sqlite') as store:
        asm=PrefixContextAssembler(thesis_store=store,include_images=False)
        one=asm.assemble_stage1(bundle=bundle,trigger_summary='test')
        two=asm.assemble_stage2(bundle=bundle,candidate_symbol='BTCUSDT',stage1_summary={'action':'DRILL_DOWN'})
        assert line in one.p2_dynamic and line in two.p2_dynamic
        assert line not in one.p0_static+one.p1_slow
        assert estimate_gemini_sp_tokens(one.p0_static)+estimate_gemini_sp_tokens(one.p1_slow)<=7500
        bare=asm.assemble_stage1(bundle=replace(bundle,market_leader={k:v for k,v in pulse.items() if k!='liqmap'}),trigger_summary='test')
        assert one.prefix_hash==bare.prefix_hash


def test_coingecko_age_and_stale_basis_suppression():
    base=dict(source='coingecko',status='OK',fetched_ts_utc='2026-12-03T00:00:00Z',asset_snapshots={'SUIUSDT':{'bingx_basis_bps':86.12}})
    for age,status,show in [(0,'OK',True),(30,'OK',True),(30.01,'OK',False),(600,'OK',False),(0,'STALE',False),(0,'UNAVAILABLE',False)]:
        line=ExternalAdvisoryV1(**{**base,'age_sec':age,'status':status}).to_compact_prompt_line()
        assert f'age={int(age)}s' in line
        assert ('|basis=' in line)==show


def test_limit_cross_market_guard_and_boundary():
    guard=LeanRiskGuard(RiskConfig(allowed_symbols=("SUIUSDT",)))
    fields=dict(decision_id='d',symbol='SUIUSDT',margin_vst=10,leverage=2,order_type='LIMIT',reason='test')
    long=TradeDecision(**fields,action='OPEN_LONG',entry_price=.6839,sl_price=.655,tp_price=.7335)
    assert guard.validate(long,0,.6681)==(False,'LIMIT_BUY_ABOVE_MARKET')
    short=TradeDecision(**fields,action='OPEN_SHORT',entry_price=.65,sl_price=.68,tp_price=.62)
    assert guard.validate(short,0,.6681)==(False,'LIMIT_SELL_BELOW_MARKET')
    for action,entry in [('OPEN_LONG',100*1.0015),('OPEN_LONG',99),('OPEN_SHORT',100*.9985),('OPEN_SHORT',101)]:
        d=TradeDecision(**fields,action=action,entry_price=entry,sl_price=95 if action=='OPEN_LONG' else 105,tp_price=110 if action=='OPEN_LONG' else 90)
        assert guard.validate(d,0,100)==(True,'OK')
    # Market orders and exits retain their own existing validation rules.
    assert guard.validate(long.model_copy(update={'order_type':'MARKET'}),0,.6681)[1]!='LIMIT_BUY_ABOVE_MARKET'
    assert guard.validate(long.model_copy(update={'action':'CLOSE_LONG'}),0,.6681)==(True,'OK')
