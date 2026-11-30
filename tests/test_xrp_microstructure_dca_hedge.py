"""Offline feature, proposal and asynchronous isolation tests."""
import asyncio
import math
from types import SimpleNamespace

import httpx
import numpy as np

from quantum_edge_core.strategies.microstructure_features import (
    compute_hurst_exponent, compute_ofi_and_cvd_absorption,
    compute_hawkes_and_yang_zhang_vol, detect_liquidation_sweep_and_oi_drop,
)
from quantum_edge_core.orchestrator.regime_director import RegimeDirector, RegimeDirectiveV1
from quantum_edge_core.ops.local_post_trade_reporter import LocalPostTradeReporter
from quantum_edge_core.strategies.xrp_dca_hedge_engine import XrpDcaHedgePlanner


def test_hurst_exponent_distinguishes_mean_reverting_from_trending_impulse():
    rng = np.random.default_rng(42)
    ar = [0.0]
    for _ in range(999):
        ar.append(-.4 * ar[-1] + rng.normal())
    trend = [i * .1 + rng.normal(0, .1) for i in range(1000)]
    assert compute_hurst_exponent(ar) < .45
    assert compute_hurst_exponent(trend) > .55
    assert compute_hurst_exponent([1, 2]) == .5


def test_ofi_cvd_absorption_and_liquidation_sweep_detection():
    trades = [{'price': 1.0, 'amount': 2, 'side': 'sell'}, {'price': .9999, 'amount': 2, 'side': 'sell'}]
    result = compute_ofi_and_cvd_absorption(trades, {'bids': [[1, 10]], 'asks': [[1.01, 5]]})
    assert result['bullish_absorption'] and result['cvd_delta_bps'] < 0
    bars = [{'open': 1, 'high': 1.01, 'low': .99, 'close': 1, 'volume': 10} for _ in range(4)]
    bars.append({'open': 1, 'high': 1.01, 'low': .95, 'close': .995, 'volume': 23})
    assert detect_liquidation_sweep_and_oi_drop(bars, [1000, 994])['long_liq_sweep']
    stats = compute_hawkes_and_yang_zhang_vol(bars, [0, .1, .2, .3, .4, .5, .6])
    assert stats['yang_zhang_bps'] > 0 and stats['hawkes_ratio'] >= 2.5


def test_offline_planner_freezes_and_proposes_hedge_and_trailing_close(tmp_path):
    directive = RegimeDirectiveV1(regime='ALLOW_BOTH_DCA', max_dca_levels=4, grid_spacing_mult=1, rationale='offline')
    planner = XrpDcaHedgePlanner(tmp_path / 'state.sqlite')
    planner.state.basket_side = 'LONG'
    planner.state.dca_levels_filled = 3
    planner.state.basket_qty = 5000
    planner.state.basket_avg_entry = 1
    planner.state.last_entry = .98
    planner.state.basket_margin_used = 400
    common = dict(price=.95, spread_bps=1, ofi=-.35, bullish_absorption=False, bearish_absorption=False,
                  basket_unrealized_pnl=-200, directive=directive)
    assert planner.propose(hurst=.57, **common).reason == 'DCA_FROZEN_HIGH_HURST'
    hedge = planner.propose(hurst=.60, **common)
    assert hedge.action == 'OPEN_HEDGE' and hedge.side == 'SHORT' and hedge.qty == 3000
    assert hedge.margin_vst + planner.state.basket_margin_used <= 960
    planner.state.hedge_active = True
    planner.state.hedge_side = 'SHORT'
    planner.state.hedge_qty = 3000
    assert planner.propose(hurst=.47, hedge_unrealized_pnl=13, **common).action == 'CLOSE_HEDGE'
    planner.state.hedge_active = False
    planner.state.realized_cycle_pnl_vst = 13
    common['basket_unrealized_pnl'] = 5
    assert planner.propose(hurst=.45, **common).action == 'HOLD'
    common['basket_unrealized_pnl'] = 2
    assert planner.propose(hurst=.45, **common).action == 'CLOSE_BASKET'
    planner.save_state()
    planner.close()
    again = XrpDcaHedgePlanner(tmp_path / 'state.sqlite')
    assert again.state.dca_levels_filled == 3 and again.state.realized_cycle_pnl_vst == 13
    again.close()


def test_cloud_regime_director_and_background_4b_reporter_never_block_execution():
    class Transport:
        async def generate(self, req):
            await asyncio.sleep(0)
            return SimpleNamespace(text='{"regime":"ALLOW_BOTH_DCA","max_dca_levels":4,"grid_spacing_mult":1,"rationale":"stable"}')
    def offline_error(request):
        raise httpx.ConnectError('offline', request=request)
    async def check():
        director = RegimeDirector(Transport())
        reporter = LocalPostTradeReporter(http_transport=httpx.MockTransport(offline_error))
        assert director.maybe_schedule({}, now=1)
        assert reporter.submit({'side': 'SHORT'})
        await asyncio.sleep(.02)
        assert director.directive.regime == 'ALLOW_BOTH_DCA'
        assert not director.maybe_schedule({}, now=2)
        assert director.maybe_schedule({}, now=901)
        await director.close()
        await reporter.close()
    asyncio.run(check())
