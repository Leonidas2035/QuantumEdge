"""Deterministic offline execution-path tests; no exchange clients or dataset dependency."""
import math

import numpy as np
import pytest

from quantum_edge_core.evaluation import DualVenueExecutionSimulator, SimulatedOrderInputV3
from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.risk_guard import RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile


def order(**changes):
    data = dict(order_id='o',window_id='w',symbol='SUIUSDT',side='LONG',order_type='LIMIT',
                limit_price=1.,sl_price=.98,tp_price=1.02,margin_vst=10.,leverage=10,risk_budget_vst=30.,t0_ms=0)
    return SimulatedOrderInputV3(**{**data,**changes})


def bar(i=0, **changes):
    return {**dict(ts=i*60_000,open=1.,high=1.001,low=.9999,close=1.,volume=1.),**changes}


def test_limit_pass_through_vs_shallow_touch():
    sim=DualVenueExecutionSimulator()
    assert sim.simulate_single_venue(order(),[bar(low=1.)]).status=='TTL_EXPIRED'
    passed=sim.simulate_single_venue(order(),[bar(),bar(1,high=1.03,close=1.02)])
    assert passed.status=='FILLED_CLOSED' and passed.exit_reason=='TP'
    touched=sim.simulate_single_venue(order(),[bar(low=1.,volume=2000),bar(1,high=1.03,close=1.02)])
    assert touched.status=='FILLED_CLOSED'
    expired=sim.simulate_single_venue(order(ttl_minutes=20),[bar(low=1.),bar(20)])
    assert expired.status=='TTL_EXPIRED' and expired.realized_net_pnl_vst==0
    bars=[bar(i,high=1.01,close=1.+i*.0005) for i in range(6)]
    result=sim.simulate_single_venue(order(),bars)
    assert result.adverse_selection_5m_bps==pytest.approx(25.)
    # Mirrored SHORT pass-through and volume-only touch.
    short=order(side='SHORT',sl_price=1.02,tp_price=.98)
    assert sim.simulate_single_venue(short,[bar(high=1.,low=.999)]).status=='TTL_EXPIRED'
    assert sim.simulate_single_venue(short,[bar(high=1.0001),bar(1,low=.97,close=.98)]).exit_reason=='TP'
    assert sim.simulate_single_venue(short,[bar(high=1.,volume=2000),bar(1,low=.97,close=.98)]).exit_reason=='TP'
    assert sim.simulate_single_venue(order(),[]).status=='TTL_EXPIRED'
    assert sim.simulate_single_venue(order(margin_vst=.001,leverage=1),[bar()]).status=='TTL_EXPIRED'


def test_pessimistic_intra_bar_sl_beats_tp_and_no_same_bar_limit_tp():
    sim=DualVenueExecutionSimulator()
    same=sim.simulate_single_venue(order(),[bar(high=1.03,close=1.01)])
    assert same.status=='OPEN_AT_HORIZON' and same.exit_reason=='HORIZON_CLOSE'
    stop=sim.simulate_single_venue(order(),[bar(high=1.03,low=.979,close=1.)],manual_close_ts_ms=0)
    assert stop.exit_reason=='SL' and stop.exit_price<.98
    manual=sim.simulate_single_venue(order(),[bar(high=1.03)],manual_close_ts_ms=0)
    assert manual.exit_reason=='LLM_CLOSE'  # manual also precedes TP
    market=sim.simulate_single_venue(order(order_type='MARKET'),[bar(high=1.03)])
    assert market.exit_reason=='TP'
    gap=sim.simulate_single_venue(order(),[bar(),bar(1,open=.985,high=.986,low=.979,close=.981)])
    assert gap.exit_reason=='SL' and gap.extreme_gap_bar
    # Nonfinite input contracts are rejected, never emitted as NaN outcomes.
    with pytest.raises(ValueError):
        order(margin_vst=float('nan'))


def test_50x_isolated_liquidation_on_sui_mmr():
    sim=DualVenueExecutionSimulator()
    venue=build_venue_profile('BINGX_VST')
    for side in ('LONG','SHORT'):
        request=order(side=side,margin_vst=100,leverage=50,sl_price=.995 if side=='LONG' else 1.005)
        qty=venue.quantize_qty('SUIUSDT',5000)
        liq,_,_=venue.calc_isolated_liquidation('SUIUSDT',side,1.,50,isolated_margin_vst=100,qty=qty)
        marks={'mark_low':liq-.00001,'mark_high':1.01} if side=='LONG' else {'mark_low':.99,'mark_high':liq+.00001}
        # Traded prices do not breach liquidation; mark range controls precedence.
        result=sim.simulate_single_venue(request,[bar(low=.999,high=1.001,**marks)],venue_id='BINGX_VST',manual_close_ts_ms=0)
        assert result.exit_reason=='LIQUIDATION' and abs(result.exit_price-liq)<1e-6
        assert result.realized_net_pnl_vst==-100
        assert result.r_multiple==pytest.approx(-100/30)


def test_dual_venue_spread_and_funding_accounting():
    sim=DualVenueExecutionSimulator()
    bars=[bar(i,low=.999,high=1.001) for i in range(3)]
    funding=[(-1,.8),(0,.0001),(60_000,.0002),(180_000,.8)]
    long=sim.simulate_dual_venue(order(order_type='MARKET'),bars,funding)
    assert long['BINGX_VST'].realized_net_pnl_vst < long['BINGX_MAINNET'].realized_net_pnl_vst
    for side in ('LONG','SHORT'):
        request=order(side=side,sl_price=.98 if side=='LONG' else 1.02,tp_price=1.02 if side=='LONG' else .98)
        result=sim.simulate_single_venue(request,bars,funding)
        sign=1 if side=='LONG' else -1
        assert result.funding_vst==pytest.approx(sign*result.notional_vst*.0003)
        expected_fee=result.notional_vst*.0002+result.qty*result.exit_price*.0005
        assert result.fees_vst==pytest.approx(expected_fee)
        assert result.realized_net_pnl_vst==pytest.approx(result.gross_pnl_vst-expected_fee-result.funding_vst)
        assert result.r_multiple==pytest.approx(result.realized_net_pnl_vst/request.risk_budget_vst)
        assert result.net_pnl_bps==pytest.approx(result.realized_net_pnl_vst/result.notional_vst*10000)


def test_llm_manual_close_and_horizon_close_accounting():
    sim=DualVenueExecutionSimulator()
    bars=[bar(i,high=1.01,low=.999,close=1.002) for i in range(4)]
    manual=sim.simulate_single_venue(order(),bars,manual_close_ts_ms=60_000)
    horizon=sim.simulate_single_venue(order(),bars)
    assert manual.exit_reason=='LLM_CLOSE' and manual.exit_ts_ms==60_000
    assert horizon.status=='OPEN_AT_HORIZON' and horizon.exit_ts_ms==180_000
    assert horizon.exit_reason=='HORIZON_CLOSE'
    assert manual.slippage_bps>horizon.slippage_bps
    assert horizon.fees_vst>0
    assert horizon.realized_net_pnl_vst==pytest.approx(horizon.gross_pnl_vst-horizon.fees_vst)
    assert sim.simulate_single_venue(order(),[bar(mark_low=float('nan'),mark_high=float('nan'))]).model_dump_json()


def test_risk_cap_invariant_across_100_simulated_stops():
    rng=np.random.default_rng(42)
    sim=DualVenueExecutionSimulator()
    sizer=ConvictionPositionSizer()
    losses=[]
    # 100 distinct orders, each checked on both venues (200 stop outcomes).
    for i in range(100):
        symbol=('BNBUSDT','LINKUSDT','SUIUSDT')[i%3]
        side='LONG' if i%2==0 else 'SHORT'
        sign=1 if side=='LONG' else -1
        entry={'BNBUSDT':550.,'LINKUSDT':14.,'SUIUSDT':.67}[symbol]
        distance=float(rng.uniform(.0055,.008))
        sl=entry*(1-sign*distance)
        for vid in ('BINGX_MAINNET','BINGX_VST'):
            venue=build_venue_profile(vid)
            decision=TradeDecision(decision_id=str(i),symbol=symbol,action='OPEN_'+side,order_type='LIMIT',
                entry_price=entry,sl_price=sl,tp_price=entry*(1+sign*.015),confidence=.8,reason='test')
            sized=sizer.size_order(decision=decision,ctx={'market_snapshot':{'spread_bps':venue.get_spec(symbol).typical_spread_bps}},forecast=None,risk_config=RiskConfig(),venue_profile=venue)
            request=order(order_id=str(i),symbol=symbol,side=side,limit_price=entry,sl_price=sl,tp_price=decision.tp_price,
                          margin_vst=sized.margin_vst,leverage=sized.leverage,risk_budget_vst=25+15*sized.conviction)
            first=dict(ts=0,open=entry,high=entry*1.0002,low=entry*.9998,close=entry,volume=1e7)
            second=dict(ts=60_000,open=entry,high=max(entry*1.0001,sl*1.0001),low=min(entry*.9999,sl*.9999),close=sl,volume=1e7)
            result=sim.simulate_single_venue(request,[first,second],venue_id=vid)
            assert result.exit_reason=='SL'
            assert not result.risk_cap_breached
            assert not result.extreme_gap_bar
            assert all(math.isfinite(x) for x in (result.realized_net_pnl_vst,result.slippage_bps,result.r_multiple))
            losses.append(-result.realized_net_pnl_vst)
    print('SIMULATED_100_STOPS_MAX_LOSS_VST=',max(losses))
    assert max(losses)<=42
