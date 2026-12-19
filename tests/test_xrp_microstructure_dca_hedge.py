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
    assert planner.propose(hurst=.59, **dict(common, ofi=0.0)).reason == 'DCA_FROZEN_HIGH_HURST'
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
        service = build_service(DynDCAConfig(enable_resting_grid=False), tmp_path, venue, director)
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
            assert await tick(.982, .59, 0.0, absorb=True) == "DCA_FROZEN_HIGH_HURST"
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
            assert (tick.bid - stop) / tick.bid < .8 / 50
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


def test_xrp_vst_market_source_caches_ohlcv_and_recovers_from_100410_rate_limit(tmp_path):
    from unittest.mock import patch
    from types import SimpleNamespace
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from tools.run_xrp_dca_hedge import (
        ReplayVenue,
        VstMarketSource,
        build_parser,
        parse_rate_limit_backoff_sec,
        run as run_xrp_session,
    )

    # 1) parse_rate_limit_backoff_sec parses 100410 messages and clamps cleanly to [15, 300]
    assert parse_rate_limit_backoff_sec(RuntimeError('bingx {"code":100410,"msg":"Rate limit exceeded, retry in 42s"}')) == 42.0
    assert parse_rate_limit_backoff_sec(RuntimeError('bingx {"code":100410,"msg":"Rate limit exceeded"}')) == 60.0
    assert parse_rate_limit_backoff_sec(RuntimeError('bingx {"code":100410,"msg":"Rate limit exceeded in 5s"}')) == 15.0
    assert parse_rate_limit_backoff_sec(ValueError("unrelated error")) is None

    # 2) VstMarketSource caches 1m (20s), 5m (60s), and BTC 15m (30s) across rapid 2s ticks
    ohlcv_calls: list[tuple[str, str]] = []

    class _FakeBingX:
        def fetch_ohlcv(self, sym, timeframe="1m", limit=160):
            ohlcv_calls.append((sym, timeframe))
            base_ts = int(1_797_000_000_000)
            return [[base_ts + i * 60_000, 0.75, 0.76, 0.74, 0.755, 100.0] for i in range(max(2, min(limit, 10)))]
        def fetch_open_orders(self):
            return []
        def fetch_trades(self, sym, limit=100):
            return []

    cfg = DynDCAConfig(max_allowed_spread_bps=35.0, max_spread_grid_ratio=0.85)
    src = VstMarketSource(_FakeBingX(), cfg, ohlcv_1m_ttl_sec=20.0, ohlcv_5m_ttl_sec=60.0, btc_15m_ttl_sec=30.0)
    fake_status = {"open_positions": [], "open_orders": [], "balance_vst": {"free": 1000.0, "equity": 1000.0}}

    def _fake_full_ctx(client, symbol, *, timeframes, ohlcv_limit, ohlcv_cache, **kwargs):
        bars_map = {}
        for tf in timeframes:
            cached = ohlcv_cache.get(symbol, tf, ohlcv_limit)
            if cached is None:
                raw = client.fetch_ohlcv(symbol, timeframe=tf, limit=ohlcv_limit)
                cached = [{"ts": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]} for r in raw]
                ohlcv_cache.put(symbol, tf, ohlcv_limit, cached)
            bars_map[tf] = cached
        return SimpleNamespace(
            ohlcv_by_tf=bars_map,
            market_snapshot=SimpleNamespace(last_price=0.755),
            orderbook={"bids": [[0.754, 100.0]], "asks": [[0.756, 100.0]]},
            derivatives={"oi_history": [], "funding_rate": 0.0},
            account_state={"free_margin_vst": 1000.0},
        )

    with patch("tools.run_xrp_dca_hedge.fetch_vst_status", return_value=fake_status), \
         patch("tools.run_xrp_dca_hedge.fetch_full_vst_context", side_effect=_fake_full_ctx):
        src.snapshot()
        src.snapshot()
        src.snapshot()
    # Across 3 rapid snapshots, 1m, 5m, and BTC 15m were each fetched ONLY ONCE (cached!)
    assert len(ohlcv_calls) == 3, ohlcv_calls

    # 3) Session loop recovers cleanly from simulated 100410 Rate Limit error without crashing
    tick_calls = {"n": 0}
    orig_tick_at = ReplayVenue.tick_at

    def _flaky_tick_at(self, price: float):
        tick_calls["n"] += 1
        if tick_calls["n"] == 1:
            raise RuntimeError('bingx {"code":100410,"msg":"Rate limit exceeded, retry in 15s"}')
        return orig_tick_at(self, price)

    async def _fast_wait_for(coro, timeout=None):
        coro.close()
        raise TimeoutError()

    args = build_parser().parse_args(["--dry-run", "--duration-minutes", "0.005", "--tick-interval-sec", "0.001"])
    with patch.object(ReplayVenue, "tick_at", _flaky_tick_at), \
         patch("tools.run_xrp_dca_hedge.asyncio.wait_for", side_effect=_fast_wait_for):
        asyncio.run(run_xrp_session(args, tmp_path))
    assert tick_calls["n"] >= 2


def test_xrp_dyndca_never_spams_1_2pct_sl_and_normalizes_stop_market(tmp_path):
    from unittest.mock import patch
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from quantum_edge_core.orchestrator.regime_director import RegimeDirector
    from tools.run_xrp_dca_hedge import (
        MockDirectorTransport,
        ReplayVenue,
        _normalize_vst_order,
        build_service,
    )

    # 1) _normalize_vst_order preserves BingX rawType & stopPrice/triggerPrice from raw ccxt order
    norm = _normalize_vst_order({
        "id": "ord-sl-1",
        "symbol": "XRP/USDT:USDT",
        "type": "market",
        "side": "buy",
        "amount": 3009.0,
        "info": {
            "type": "STOP_MARKET",
            "positionSide": "SHORT",
            "stopPrice": "0.8060",
            "leverage": "20X",
        },
    })
    assert norm["symbol"] == "XRPUSDT"
    assert norm["rawType"] == "STOP_MARKET"
    assert norm["positionSide"] == "SHORT"
    assert norm["stopPrice"] is not None and abs(norm["stopPrice"] - 0.8060) < 1e-9

    # 2) XRP DynDCA build_service disables Missing-SL 1.2% Repair Loop -> 0 STOP_MARKET spam across repeated ticks
    cfg = DynDCAConfig()
    venue = ReplayVenue(cfg.leverage)
    director = RegimeDirector(MockDirectorTransport())
    service = build_service(cfg, tmp_path, venue, director)
    assert service.watcher.enable_missing_sl_repair is False

    placed: list[dict] = []
    status_open_short = {
        "sandbox": True,
        "status_complete": True,
        "balance_vst": {"free": 5000.0, "total": 5000.0, "equity": 5000.0},
        "open_positions": [{
            "symbol": "XRPUSDT",
            "side": "short",
            "positionSide": "SHORT",
            "contracts": 3009.0,
            "entry_price": 0.7964,
            "mark_price": 0.7970,
            "leverage": 20.0,
            "liquidation_price": 0.8350,
        }],
        "open_orders": [],
    }
    try:
        with patch(
            "quantum_edge_core.execution.position_protection.move_vst_stop_loss",
            side_effect=lambda *a, **kw: placed.append(kw) or {"id": "unexpected"},
        ):
            for _ in range(5):
                res = asyncio.run(service.watcher.check_once(status_open_short))
                assert not any("WATCHER_REPAIRED_MISSING_SL" in str(x) for x in res["actions"]), res["actions"]
        assert placed == []
    finally:
        asyncio.run(director.close())
        service.planner.close()
        service.fsm.close()


def test_option_a_resting_grid_no_loss_tp_breakout_hedge_and_clean_reconcile(tmp_path):
    """Comprehensive Option A suite:
    1) Passive Maker L1 (immediate_or_cancel=False, non-crossing price) + resting L2-L4 grid + single reduceOnly NO-LOSS TP
    2) Resting L2 fill updates basket_avg_entry, dca_levels_filled=2, and replaces NO-LOSS TP without duplicating SLs
    3) Breakout (hurst > 0.58 + adverse >= 1.2% + breakout OFI) cancels L2-L4 and opens 60% hedge even at L1
    4) Trailing TP pullback ($13 -> $10 when target=$12, pullback=$3) is NOT blocked by NO_LOSS_TP_VIOLATION
    5) Exchange-side TP/SL fill cancels leftover grid orders, resets BasketState(), and resumes trading
    """
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from quantum_edge_core.dyn_dca_bot.main import MarketTick
    from quantum_edge_core.strategies.xrp_dca_hedge_engine import BasketState
    from tools.run_xrp_dca_hedge import MockDirectorTransport, build_service

    class RestingVenue:
        _qe_sandbox_verified = True

        def __init__(self, leverage: int = 20) -> None:
            self.leverage = leverage
            self.positions: dict[str, dict] = {}
            self.open_orders: dict[str, dict] = {}
            self.all_orders: dict[str, dict] = {}
            self.created: list[dict] = []
            self.cancelled: list[str] = []
            self.mark = 1.0
            self._next_id = 1

        def create_order(self, *, symbol, type, side, amount, price, params):
            oid = str(self._next_id)
            self._next_id += 1
            is_close = bool(params.get("reduceOnly", False)) or (
                side == "sell" and params.get("positionSide") == "LONG"
            ) or (
                side == "buy" and params.get("positionSide") == "SHORT"
            )
            order = {
                "id": oid,
                "symbol": "XRPUSDT",
                "ccxt_symbol": symbol,
                "type": type,
                "rawType": "LIMIT",
                "side": side,
                "amount": float(amount),
                "price": float(price),
                "filled": 0.0,
                "average": None,
                "status": "open",
                "reduceOnly": is_close,
                "positionSide": params.get("positionSide"),
                "clientOrderId": params.get("newClientOrderId"),
                "params": dict(params),
                "leverage": self.leverage,
            }
            self.created.append(order)
            self.open_orders[oid] = order
            self.all_orders[oid] = order
            return dict(order)

        def cancel_order(self, order_id, symbol=None):
            oid = str(order_id)
            self.cancelled.append(oid)
            if oid in self.open_orders:
                o = self.open_orders.pop(oid)
                o["status"] = "canceled"
                self.all_orders[oid] = o
            return {"id": oid, "status": "canceled"}

        def fetch_order(self, order_id, symbol=None):
            return dict(self.all_orders[str(order_id)])

        def fill_order(self, order_id: str, fill_price: float | None = None):
            oid = str(order_id)
            o = self.open_orders.pop(oid)
            px = float(o["price"] if fill_price is None else fill_price)
            qty = float(o["amount"])
            o["status"] = "closed"
            o["filled"] = qty
            o["average"] = px
            self.all_orders[oid] = o
            p_side = o["positionSide"]
            cur = self.positions.get(p_side)
            if o["reduceOnly"]:
                if cur:
                    cur["contracts"] -= qty
                    if cur["contracts"] <= 1e-8:
                        del self.positions[p_side]
            else:
                old_qty = cur["contracts"] if cur else 0.0
                old_cost = cur["entry_price"] * old_qty if cur else 0.0
                new_qty = old_qty + qty
                self.positions[p_side] = {
                    "symbol": "XRPUSDT",
                    "positionSide": p_side,
                    "contracts": new_qty,
                    "leverage": self.leverage,
                    "entry_price": (old_cost + qty * px) / new_qty,
                }
            return o

        def tick_at(self, price: float) -> MarketTick:
            self.mark = price
            positions = []
            for s, row in self.positions.items():
                sign = 1 if s == "LONG" else -1
                positions.append(dict(row, mark_price=price,
                                      unrealized_pnl=sign * row["contracts"] * (price - row["entry_price"])))
            bid, ask = round(price - 0.0001, 4), round(price + 0.0001, 4)
            bars = [dict(open=price, high=price, low=price, close=price, volume=10) for _ in range(129)]
            return MarketTick(
                price, bid, ask, positions, list(self.open_orders.values()),
                book={"bids": [[bid, 30]], "asks": [[ask, 10]]},
                bars_1m=bars, bars_5m=bars,
            )

    # 1) Backward compatibility: old JSON payload without resting_grid_orders / resting_tp_order loads cleanly
    old_payload = BasketState(basket_side="LONG", dca_levels_filled=1, basket_qty=100.0)
    assert old_payload.resting_grid_orders == [] and old_payload.resting_tp_order is None

    async def scenario_grid_and_tp():
        venue = RestingVenue(20)
        cfg = DynDCAConfig(
            enable_resting_grid=True, entry_order_ttl_sec=180.0,
            dca_freeze_hurst=0.58, hedge_trigger_adverse_pct=1.20, tp_reprice_min_ticks=2,
            max_allowed_spread_bps=35.0, max_spread_grid_ratio=0.85,
        )
        director = RegimeDirector(MockDirectorTransport())
        service = build_service(cfg, tmp_path / "s1", venue, director)

        def set_feats(hurst=0.40, ofi=0.0, absorb=False, tag="t1"):
            service.features = lambda _snap: dict(
                hurst=hurst, ofi=ofi, bullish_absorption=absorb, bearish_absorption=False,
                long_liq_sweep=False, short_liq_sweep=False,
                yang_zhang_bps=0.0, grid_spacing_mult=1.0, absorption_id=tag,
            )

        try:
            # L1 passive maker entry (GTC, not IOC, price == bid)
            set_feats(0.40, absorb=True, tag="l1")
            res = await service.step(venue.tick_at(1.0000))
            assert res == "OPEN_BASKET"
            l1 = venue.created[0]
            assert l1["price"] <= 0.9999  # <= bid (non-crossing)
            assert l1["params"].get("timeInForce", "GTC").upper() != "IOC"

            # L1 fills -> next tick reconciles L1 and immediately places resting L2, L3, L4 + single reduceOnly TP
            venue.fill_order(l1["id"], 0.9999)
            set_feats(0.40, absorb=False, tag="after_l1")
            await service.step(venue.tick_at(0.9999))
            st = service.planner.state
            assert st.basket_side == "LONG" and st.dca_levels_filled == 1
            assert len(st.resting_grid_orders) == 3, st.resting_grid_orders
            assert {o["level"] for o in st.resting_grid_orders} == {2, 3, 4}
            # Zero redundant SL attached on L2-L4 resting orders
            grid_ids_check = {x["order_id"] for x in st.resting_grid_orders}
            l234_orders = [o for o in venue.created if o["id"] in grid_ids_check]
            assert len(l234_orders) == 3
            assert all("stopLoss" not in o["params"] for o in l234_orders)
            assert st.resting_tp_order is not None
            old_tp_id = st.resting_tp_order["order_id"]
            old_tp_px = st.resting_tp_order["price"]
            old_tp_qty = st.resting_tp_order["qty"]

            # L2 fills -> updates avg_entry, dca_levels_filled=2, replaces resting NO-LOSS TP (new price & qty)
            l2_info = next(o for o in st.resting_grid_orders if o["level"] == 2)
            venue.fill_order(l2_info["order_id"], l2_info["price"])
            await service.step(venue.tick_at(l2_info["price"]))
            st2 = service.planner.state
            assert st2.dca_levels_filled == 2
            assert st2.basket_avg_entry < 0.9999
            assert len(st2.resting_grid_orders) == 2
            assert st2.resting_tp_order is not None
            assert st2.resting_tp_order["order_id"] != old_tp_id
            assert old_tp_id in venue.cancelled
            assert st2.resting_tp_order["qty"] > old_tp_qty
            assert st2.resting_tp_order["price"] < old_tp_px

            # Exchange-side resting TP fills -> cancels leftover L3/L4, resets BasketState(), returns EXCHANGE_TP_FILLED
            tp_oid = st2.resting_tp_order["order_id"]
            l34_ids = {o["order_id"] for o in st2.resting_grid_orders}
            venue.fill_order(tp_oid, st2.resting_tp_order["price"])
            act = await service.step(venue.tick_at(st2.resting_tp_order["price"]))
            assert act == "EXCHANGE_TP_FILLED", act
            assert service.planner.state.basket_side is None
            assert service.planner.state.resting_grid_orders == []
            assert l34_ids.issubset(set(venue.cancelled))
            assert service.closed_cycle_pnl > 0
        finally:
            await director.close()
            service.planner.close()
            service.fsm.close()

    async def scenario_l1_breakout_hedge_and_trailing_tp():
        venue = RestingVenue(20)
        cfg = DynDCAConfig(
            enable_resting_grid=True, entry_order_ttl_sec=180.0,
            dca_freeze_hurst=0.58, hedge_trigger_adverse_pct=1.20, tp_reprice_min_ticks=2,
            max_allowed_spread_bps=35.0, max_spread_grid_ratio=0.85,
        )
        director = RegimeDirector(MockDirectorTransport())
        service = build_service(cfg, tmp_path / "s2", venue, director)
        service.features = lambda _snap: dict(
            hurst=0.40, ofi=0.0, bullish_absorption=True, bearish_absorption=False,
            long_liq_sweep=False, short_liq_sweep=False,
            yang_zhang_bps=0.0, grid_spacing_mult=1.0, absorption_id="open-l1",
        )
        try:
            await service.step(venue.tick_at(1.0000))
            venue.fill_order(venue.created[0]["id"], 1.0000)
            service.features = lambda _snap: dict(
                hurst=0.40, ofi=0.0, bullish_absorption=False, bearish_absorption=False,
                long_liq_sweep=False, short_liq_sweep=False,
                yang_zhang_bps=0.0, grid_spacing_mult=1.0, absorption_id="idle",
            )
            await service.step(venue.tick_at(1.0000))
            assert service.planner.state.dca_levels_filled == 1
            grid_ids = {o["order_id"] for o in service.planner.state.resting_grid_orders}
            assert len(grid_ids) == 3

            # Breakout at L1: hurst=0.61 (>0.58), adverse=1.5% (>=1.2%), ofi=-0.40
            # MUST cancel L2-L4 resting grid and fire OPEN_HEDGE (60%)
            service.features = lambda _snap: dict(
                hurst=0.61, ofi=-0.40, bullish_absorption=False, bearish_absorption=False,
                long_liq_sweep=False, short_liq_sweep=False,
                yang_zhang_bps=0.0, grid_spacing_mult=1.0, absorption_id="breakout",
            )
            act = await service.step(venue.tick_at(0.9850))
            assert act == "OPEN_HEDGE", act
            assert grid_ids.issubset(set(venue.cancelled))
            assert service.planner.state.resting_grid_orders == []

            # Verify trailing TP pullback ($13 -> $10 with target=$12, pullback=$3) is NOT rejected
            service.planner.state = BasketState(
                basket_side="LONG", dca_levels_filled=1, basket_qty=2400.0,
                basket_avg_entry=1.0000, basket_margin_used=120.0,
                realized_cycle_pnl_vst=0.0, entry_costs_vst=0.5,
                trailing_peak_vst=13.0,
            )
            # Mark 1.0052 -> unrealized=12.48, est_close=1.20, entry_cost=0.50 -> leg_net = 10.78 (>= 9.0, < 12.0)
            venue.positions = {
                "LONG": {"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 2400.0,
                         "leverage": 20, "entry_price": 1.0000},
            }
            service.planner.save_state()
            service.features = lambda _snap: dict(
                hurst=0.45, ofi=0.0, bullish_absorption=False, bearish_absorption=False,
                long_liq_sweep=False, short_liq_sweep=False,
                yang_zhang_bps=0.0, grid_spacing_mult=1.0, absorption_id="trail",
            )
            # Confirm propose allows TRAILING_TAKE_PROFIT and step does NOT return NO_LOSS_TP_VIOLATION
            tp_act = await service.step(venue.tick_at(1.0052))
            assert tp_act != "NO_LOSS_TP_VIOLATION"
            # Verify exchange-side SL/external close resets BasketState cleanly instead of locking
            venue.positions.clear()
            reset_act = await service.step(venue.tick_at(0.9800))
            assert reset_act == "EXCHANGE_POSITION_CLOSED_RESET", reset_act
            assert service.planner.state.basket_side is None
        finally:
            await director.close()
            service.planner.close()
            service.fsm.close()

    asyncio.run(scenario_grid_and_tp())
    asyncio.run(scenario_l1_breakout_hedge_and_trailing_tp())


