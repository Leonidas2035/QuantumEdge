"""Offline QE-10 acceptance checks using private tmpfs snapshots and SQLite WAL."""

import asyncio
import json
import math
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from quantum_edge_core.contracts.optimization import RequestStatus, UsageRecordV1
from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from quantum_edge_core.market_data.shm_store import ShmSnapshotStore
from quantum_edge_core.market_data.wakeup_gate import (
    EventDrivenWakeupGate,
    HawkesTracker,
    ShadowWakeupLogger,
)
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


@pytest.fixture
def ram_dir():
    with TemporaryDirectory(dir="/dev/shm", prefix="qe10-test-") as path:
        yield Path(path)


def test_hawkes_tracker_o1_matches_exact_on_sum_within_1e12(record_property):
    tracker = HawkesTracker()
    events = []
    now = 0.0
    max_error = 0.0
    for i in range(200):
        events.append(now)
        computed = tracker.on_trade(now) * tracker.mu
        expected = tracker.mu + tracker.alpha * math.fsum(
            math.exp(-tracker.beta * (now - past)) for past in events
        )
        max_error = max(max_error, abs(computed - expected))
        now += (i % 7 + 1) * 0.015625
    record_property("hawkes_max_error", max_error)
    assert max_error < 1e-12


def test_event_wakeup_gate_liq_magnet_2_5x_spread_filter_and_700ms_coalescing(ram_dir):
    async def replay(shadow):
        log_path = ram_dir / f"shadow-{shadow}.jsonl"
        logger = ShadowWakeupLogger(log_path)
        gate = EventDrivenWakeupGate(shadow_mode=shadow, shadow_logger=logger)

        async def tick(symbol, seconds, **metrics):
            return await gate.evaluate_tick(
                symbol=symbol, price=100, ts_sec=100 + seconds, **metrics
            )

        liq = dict(atr_15m_bps=70, nearest_liq_usd=500_000)
        assert await tick("SUIUSDT", 0, spread_bps=26, nearest_liq_dist_bps=28, **liq) is None
        assert await tick("SUIUSDT", 0.71) is None
        assert await tick("SUIUSDT", 1, spread_bps=26, nearest_liq_dist_bps=72, **liq) is None
        assert await tick("BTCUSDT", 1.1, spread_bps=0.25, nearest_liq_dist_bps=28, **liq) is None
        assert await tick("BNBUSDT", 1.2, imbalance_top10=0.8) is None
        assert await tick("LINKUSDT", 1.4, hmm_regime_delta=0.3) is None
        assert await tick("LINKUSDT", 1.699) is None
        event = await tick("LINKUSDT", 1.701)
        assert set(event.symbols) == {"BNBUSDT", "LINKUSDT", "SUIUSDT", "BTCUSDT"}
        assert sum("LIQ_MAGNET" in trigger for trigger in event.triggers) >= 1
        assert not event.urgent_bypass
        urgent = await tick("BNBUSDT", 1.8, thesis_invalidated=True)
        assert urgent.urgent_bypass
        assert any("THESIS_INVALIDATION" in trigger for trigger in urgent.triggers)
        logger.close()
        rows = [json.loads(line) for line in log_path.read_text().splitlines()]
        emitted = [row for row in rows if row["event_should_wake"]]
        assert len(emitted) == 2
        assert all(row["event_did_wake"] is (not shadow) for row in emitted)

    for shadow in (False, True):
        asyncio.run(replay(shadow))


def test_shm_snapshot_store_1000_concurrent_rw_zero_corruption_and_cross_venue_guard(ram_dir, monkeypatch):
    from quantum_edge_core.events import MarketTrade, OrderBookUpdate
    from quantum_edge_core.market_data import hub

    store = ShmSnapshotStore(ram_dir)
    target = store.write_atomic("contended", {"seq": -1, "mirror": -1})

    def update_and_read(i):
        store.write_atomic("contended", {"seq": i, "mirror": i})
        # Parse the actual file independently so a swallowed decode error cannot pass.
        envelope = json.loads(target.read_text())
        assert envelope["data"]["seq"] == envelope["data"]["mirror"]
        data, stale, age = store.read_latest("contended")
        assert data["seq"] == data["mirror"] and not stale and age >= 0

    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(update_and_read, range(1000)))
    assert store.list_keys() == ["contended"]
    target.write_text("{")
    assert store.read_latest("contended")[:2] == (None, True)
    assert store.read_latest("missing")[:2] == (None, True)
    # Drive only the publication path. Constructing a full hub binds the ZMQ publisher.
    service = object.__new__(hub.MarketDataHubService)
    service.shm_store = store
    service.config = SimpleNamespace(mode="live")
    service._shm_interval = 0.25
    service._shm_last = {}
    service._shm_bridge = HubSnapshotBridge()
    service._shm_flow = {}
    service._shm_hawkes = {}
    service._flow_by_symbol = {}
    service._instrument_steps = {}
    service._derivs_by_symbol = {}
    tick = 10.0
    monkeypatch.setattr(hub, "time", SimpleNamespace(monotonic=lambda: tick, time_ns=time.time_ns))

    def publish_trade(symbol, price):
        trade = MarketTrade(symbol=symbol, price=price, quantity=1, side="BUY", timestamp=time.time())
        service._publish_shm("trade." + symbol, trade)

    publish_trade("SUIUSDT", 2.4)
    health = (ram_dir / "hub_health.json").read_bytes()
    tick += 0.125
    service._publish_shm("orderbook.SUIUSDT", OrderBookUpdate(
        symbol="SUIUSDT", bids=[[2.49, 4]], asks=[[2.51, 5]], imbalance_top10=0.8,
        timestamp=time.time(),
    ))
    publish_trade("BTCUSDT", 100)
    assert store.read_latest("market_BTCUSDT")[0]["price"] == 100
    assert store.read_latest("market_SUIUSDT")[0]["price"] == 2.4
    assert (ram_dir / "hub_health.json").read_bytes() == health
    tick += 0.125
    publish_trade("SUIUSDT", 2.5)
    assert (ram_dir / "hub_health.json").read_bytes() != health
    bridge = HubSnapshotBridge(
        shm_store=store,
        venue_profile=build_venue_profile("BINGX_VST", signal_feed_venue="BINGX_MAINNET"),
    )
    result = bridge.get_fresh_snapshot("SUI/USDT:USDT")
    assert result["last_price"] == 2.5
    assert result["bids"] == [[2.49, 4]] and result["asks"] == [[2.51, 5]]
    assert result["imbalance_top10"] == 0.8
    assert result["spread_override_allowed"] is False


def test_event_driven_trading_loop_triggers_orchestrator_only_on_wake_and_suppresses_in_shadow(ram_dir):
    from quantum_edge_core.orchestrator.event_loop import EventDrivenTradingLoop

    async def run(shadow):
        bundle = SimpleNamespace(contexts_by_symbol={}, vst_status={})
        prefetch = SimpleNamespace(fetch_all=AsyncMock(return_value=bundle))
        cycle = AsyncMock(return_value=SimpleNamespace(decision_id="offline"))
        store = ShmSnapshotStore(ram_dir)
        snapshot = {}
        loop = EventDrivenTradingLoop(
            orchestrator=SimpleNamespace(run_decision_cycle=cycle),
            prefetch=prefetch, shm_store=store, symbols=["BNBUSDT"],
            tick_provider=lambda: {"BNBUSDT": snapshot}, shadow_mode=shadow,
        )
        for i in range(20):
            snapshot.update(price=100, ts_sec=200 + i, imbalance_top10=0.8 if i == 3 else 0.0,
                            thesis_invalidated=i == 12)
            await loop.step(now=200 + i)
        assert cycle.await_count == prefetch.fetch_all.await_count == (0 if shadow else 2)
        assert loop.stats.ticks_evaluated == 20
        assert loop.stats.shadow_suppressed == (2 if shadow else 0)
        assert store.read_latest("wakeup_state")[0] is not None
        if not shadow:
            assert store.read_latest("session_live")[0] is not None

    for shadow in (False, True):
        asyncio.run(run(shadow))


def test_qe_tui_and_agy_tui_once_mode_read_only_exit_zero(ram_dir, monkeypatch, capsys):
    from quantum_edge_core.tui import agy_tui, qe_tui

    store = ShmSnapshotStore(ram_dir)
    store.write_market_snapshot("BNBUSDT", {"price": 878.125, "spread_bps": 26})
    store.write_atomic("session_live", {"mode": "event-driven"})
    orders, usage = ram_dir / "orders.sqlite3", ram_dir / "usage.sqlite3"
    with OrderThesisFSMStore(orders) as fsm, UsageLedger(usage) as ledger:
        fsm.open_thesis(symbol="BNBUSDT", thesis_id="fixture", direction="LONG")
        for transport, iecu in (("agy_cli_proxy", 123.0), ("local_llamacpp", 0.0)):
            ledger.record_usage(UsageRecordV1(
                record_id=transport, decision_id="fixture", stage="stage1_screen",
                model_provider_id="fixture", transport=transport, request_status=RequestStatus.OK,
                latency_ms=20, timeout_ms=500, provider_input_tokens=100,
                cache_read_tokens=10, output_tokens=20, total_tokens=120, iecu=iecu,
            ))
        connect = sqlite3.connect
        opened = []

        def require_read_only(database, *args, **kwargs):
            assert str(database).startswith("file:") and "mode=ro" in str(database)
            assert kwargs.get("uri") is True
            opened.append(str(database))
            return connect(database, *args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", require_read_only)
        files = [p for p in ram_dir.iterdir() if p.suffix == ".sqlite3" or p.name.endswith("-wal")]
        before = {p: p.read_bytes() for p in files}
        assert qe_tui.main(["--once", "--shm-dir", str(ram_dir), "--orders-db", str(orders)]) == 0
        qe = capsys.readouterr().out
        assert "BNBUSDT" in qe and "PENDING_LIMIT" in qe
        assert agy_tui.main(["--once", "--shm-dir", str(ram_dir), "--ledger-db", str(usage)]) == 0
        agy = capsys.readouterr().out
        assert all(label in agy for label in ("local_llamacpp", "cloud_iecu", "VRAM"))
        assert len(opened) >= 2
        assert before == {p: p.read_bytes() for p in files}
