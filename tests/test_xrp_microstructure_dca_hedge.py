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


def test_true_rs_hurst_estimator_separates_mean_reverting_and_trending():
    rng = np.random.default_rng(42)
    persistent = [0.0]
    for _ in range(1999):
        persistent.append(.85 * persistent[-1] + rng.normal(0, .005))
    mean_reverting = np.exp(.02 * np.sin(np.arange(2000) * .6))
    trending = np.exp(np.cumsum(np.asarray(persistent) + .003))
    assert compute_hurst_exponent(mean_reverting) < .45
    assert compute_hurst_exponent(trending) > .55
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


def test_canonical_lean_executor_same_side_dca_respects_max_levels_and_1000_budget(tmp_path):
    from quantum_edge_core.contracts.lean import TradeDecision
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from tools.run_xrp_dca_hedge import ReplayVenue, MockDirectorTransport, build_service

    venue = ReplayVenue(20)
    service = build_service(DynDCAConfig(), tmp_path, venue, RegimeDirector(MockDirectorTransport()))

    def entry(side, margin, ident, cap=None):
        tick = venue.tick_at(1)
        return service.router.submit(
            TradeDecision(decision_id=ident, symbol="XRPUSDT", action=f"OPEN_{side}",
                          order_type="LIMIT", entry_price=1, margin_vst=margin,
                          leverage=20, sl_price=.962 if side == "LONG" else 1.038, reason="test"),
            price=1, positions=tick.positions, orders=[], level_limit=cap,
        )

    try:
        for level, margin in enumerate((120, 120, 160, 200)):
            assert entry("LONG", margin, f"entry-{level}").status == "FILLED"
        assert service.fsm.get_record("XRPUSDT", "LONG")["dca_level"] == 4
        assert entry("LONG", 1, "fifth").error == "MAX_DCA_LEVELS_REACHED"
        assert entry("SHORT", 401, "over-budget", 1).error == "CAPITAL_BUDGET_EXCEEDED"
        assert len(venue.orders) == 4
        assert entry("SHORT", 360, "hedge", 1).status == "FILLED"
        assert entry("SHORT", 1, "extra-hedge", 1).error == "MAX_DCA_LEVELS_REACHED"
        assert len(venue.orders) == 5
        assert sum(pos["contracts"] / 20 for pos in venue.positions.values()) == 960
    finally:
        service.planner.close()
        service.fsm.close()


def test_dyn_dca_magnet_effect_no_loss_tp_and_no_unsafe_reduce_only_fallback(tmp_path):
    from quantum_edge_core.contracts.lean import TradeDecision
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from quantum_edge_core.dyn_dca_bot.execution.grid_manager import GridManager
    from quantum_edge_core.dyn_dca_bot.market_data.l2_aggregator import L2Aggregator
    from quantum_edge_core.dyn_dca_bot.strategy.dca_engine import DCAEngine
    from tools.run_xrp_dca_hedge import ReplayVenue, MockDirectorTransport, build_service

    book = {"bids": [[1.0001 - i * .0001, 1 if i != 2 else 100] for i in range(20)],
            "asks": [[1.0002, 1]]}
    walls = L2Aggregator().analyze_orderbook(book)
    engine = DCAEngine(.45, 1.25)
    assert engine.magnet_price(1.0001, walls, "buy") == 1
    assert engine.spacing_bps(2) == .45 * 100 * 1.25**2
    config = DynDCAConfig(base_profit_pct=.45, funding_comp_pct=.20)
    assert GridManager(config).take_profit_price(1, "LONG", .0001) == 1.0065

    class RejectingVenue(ReplayVenue):
        def __init__(self):
            super().__init__(20)
            self.attempts = []

        def create_order(self, **kwargs):
            p = kwargs["params"]
            d = p.get("positionSide")
            s = kwargs.get("side")
            is_ro = p.get("reduceOnly", (s == "sell" and d == "LONG") or (s == "buy" and d == "SHORT"))
            self.attempts.append(bool(is_ro))
            raise RuntimeError("ReduceOnly rejected")

    venue = RejectingVenue()
    service = build_service(config, tmp_path, venue, RegimeDirector(MockDirectorTransport()))
    try:
        result = service.router.submit(TradeDecision(
            decision_id="reduce-test", symbol="XRPUSDT", action="CLOSE_LONG",
            qty=2, entry_price=1, reason="test",
        ), price=1, positions=[dict(symbol="XRPUSDT", positionSide="LONG", contracts=2, unrealized_pnl=1)],
            orders=[])
        assert result.status == "UNKNOWN"
        assert venue.attempts == [True]
    finally:
        service.planner.close()
        service.fsm.close()


def test_end_to_end_xrp_dca_hedge_session_dry_run_executes_dca_freeze_hedge_and_trailing_tp(tmp_path):
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from tools.run_xrp_dca_hedge import ReplayVenue, MockDirectorTransport, build_service

    async def check():
        venue = ReplayVenue(20)
        director = RegimeDirector(MockDirectorTransport())
        service = build_service(DynDCAConfig(), tmp_path, venue, director)
        async def tick(price, hurst, ofi=0, absorb=False):
            # Inject deterministic feature states while retaining the real strategy,
            # snapshot reconciliation, position protection and canonical execution.
            service.features = lambda snapshot: dict(
                hurst=hurst, ofi=ofi, bullish_absorption=absorb, bearish_absorption=False,
                yang_zhang_bps=0, grid_spacing_mult=1, absorption_id=str(price),
            )
            return await service.step(venue.tick_at(price))
        try:
            assert await tick(1.0, .40, absorb=True) == "OPEN_BASKET"
            assert await tick(.993, .40, absorb=True) == "ADD_DCA"
            assert await tick(.986, .40, absorb=True) == "ADD_DCA"
            assert await tick(.982, .57, -.35, absorb=True) == "DCA_FROZEN_HIGH_HURST"
            assert await tick(.981, .62, -.35) == "OPEN_HEDGE"
            assert venue.positions["SHORT"]["contracts"] <= .6 * venue.positions["LONG"]["contracts"]
            assert await tick(.975, .43, absorb=True) == "CLOSE_HEDGE"
            assert set(venue.positions) == {"LONG"}
            assert service.planner.state.realized_cycle_pnl_vst > 0
            assert await tick(1.008, .45) == "WAIT_FOR_SETUP"
            assert await tick(1.007, .45) == "CLOSE_BASKET"
            assert service.closed_cycle_pnl >= 12
            assert not venue.positions
        finally:
            await director.close()
            service.planner.close()
            service.fsm.close()

    asyncio.run(check())


def test_pending_reservation_survives_restart_and_prevents_second_order(tmp_path):
    from quantum_edge_core.contracts.lean import TradeDecision
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from tools.run_xrp_dca_hedge import ReplayVenue, MockDirectorTransport, build_service

    class PendingVenue(ReplayVenue):
        submissions = 0

        def create_order(self, **kwargs):
            self.submissions += 1
            return {"id": "unsettled", "status": "open", "filled": 0}

    venue = PendingVenue(20)
    config = DynDCAConfig()
    service = build_service(config, tmp_path, venue, RegimeDirector(MockDirectorTransport()))

    def submit(current, side):
        return current.router.submit(TradeDecision(
            decision_id=f"test-{side}", symbol="XRPUSDT", action=f"OPEN_{side}",
            margin_vst=600, entry_price=1, sl_price=.962 if side == "LONG" else 1.038,
            leverage=20, reason="test",
        ), price=1, positions=[], orders=[])

    submitted = submit(service, "LONG")
    assert submitted.status == "SUBMITTED"
    assert service.fsm.get_record("XRPUSDT", "LONG")["dca_level"] == 0
    service.fsm.close()
    service.planner.close()
    restarted = build_service(config, tmp_path, venue, RegimeDirector(MockDirectorTransport()))
    try:
        assert submit(restarted, "SHORT").error == "DCA_ENTRY_RECONCILIATION_REQUIRED"
        assert venue.submissions == 1
        restarted.fsm.settle_dca_entry(
            submitted.client_order_id, order_id="unsettled", filled_qty=1000, avg_price=1,
            terminal=True,
        )
        assert restarted.fsm.get_record("XRPUSDT", "LONG")["dca_level"] == 1
        assert restarted.fsm.dca_entry(submitted.client_order_id)["margin"] == 50
    finally:
        restarted.fsm.close()
        restarted.planner.close()


def test_xrp_overnight_profile_allows_vst_spread_and_50x_order_under_pair_cap(tmp_path):
    from dataclasses import replace

    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from tools.run_xrp_dca_hedge import MockDirectorTransport, ReplayVenue, build_service

    class CaptureVenue(ReplayVenue):
        def create_order(self, **kwargs):
            self.params = kwargs["params"]
            return super().create_order(**kwargs)

    async def run():
        venue = CaptureVenue(50)
        config = replace(DynDCAConfig.load(), leverage=50, capital_budget_vst=4000)
        assert (config.base_margin_vst + sum(config.safety_margins_vst)) * (1 + config.hedge_ratio) * 50 == 48_000
        director = RegimeDirector(MockDirectorTransport())
        service = build_service(config, tmp_path, venue, director)
        service.features = lambda _: dict(
            hurst=.4, ofi=.3, bullish_absorption=True, bearish_absorption=False,
            absorption_id="snapshot-one",
        )
        tick = venue.tick_at(1.0)
        tick.bid, tick.ask = 1 - .0013425, 1 + .0013425
        try:
            assert service.executor.risk_guard.config.max_notional_per_pair_vst == 50_000
            assert service.executor.capital_budget_vst == 4000
            assert await service.step(tick) == "OPEN_BASKET"
            stop = venue.params["stopLoss"]["triggerPrice"]
            assert (tick.ask - stop) / tick.ask < .8 / 50
            assert venue.positions["LONG"]["leverage"] == 50

            action = service.planner.propose(
                price=.985, spread_bps=35.01, hurst=.4, ofi=.3,
                bullish_absorption=True, bearish_absorption=False, directive=director.directive,
            )
            assert action.reason == "SPREAD_TOO_WIDE"
        finally:
            await director.close()
            service.planner.close()
            service.fsm.close()

    asyncio.run(run())


def test_vst_entry_order_leverage_is_counted_in_shared_margin():
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from tools.run_xrp_dca_hedge import _normalize_vst_order

    order = _normalize_vst_order({"symbol": "SUI/USDT:USDT", "amount": 40_000, "price": .65,
                                  "info": {"positionSide": "LONG", "leverage": "50X", "reduceOnly": "false"}})
    positions, pending = LeanExecutor._snapshot_margin([], [order])
    assert positions == {}
    assert pending == 520
