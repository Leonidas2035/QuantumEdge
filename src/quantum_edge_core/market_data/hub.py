"""Entry point for the MarketDataHub service."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import logging
import logging.config
from logging.handlers import RotatingFileHandler
import os
import sys
import time
import yaml
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from quantum_edge_core.market_data.config import CANONICAL_7_SYMBOLS
DEFAULT_HUB_SYMBOLS = CANONICAL_7_SYMBOLS


def resolve_hub_symbols(env_value: str | None = None) -> list[str]:
    """Resolve MarketDataHub symbol list from MARKET_DATA_SYMBOLS or canonical v4 defaults."""
    raw = os.environ.get("MARKET_DATA_SYMBOLS") if env_value is None else env_value
    if raw and str(raw).strip():
        syms = [s.strip().upper() for s in str(raw).split(",") if s.strip()]
        if syms:
            return syms
    return list(DEFAULT_HUB_SYMBOLS)


def configure_hub_logging(
    log_level: str = "WARNING",
    log_path: Path = Path("/dev/shm/quantumedge/market_hub.log"),
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure quiet WARNING-level rotated RAM logging for MarketDataHub."""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    level_val = getattr(logging, str(log_level or "WARNING").strip().upper(), logging.WARNING)
    hub_logger = logging.getLogger("quantum_edge_core.market_data.hub")
    hub_logger.setLevel(level_val)
    resolved = str(target.resolve())
    has_handler = any(
        isinstance(h, RotatingFileHandler) and str(Path(h.baseFilename).resolve()) == resolved
        for h in hub_logger.handlers
    )
    if not has_handler:
        handler = RotatingFileHandler(
            str(target),
            maxBytes=int(max_bytes),
            backupCount=int(backup_count),
            encoding="utf-8",
        )
        handler.setLevel(level_val)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        hub_logger.addHandler(handler)
    return hub_logger


from quantum_edge_core.core.service import BaseService
from quantum_edge_core.logging_setup import setup_logging
from quantum_edge_core.utils.async_runner import run_service
from quantum_edge_core.events import (
    MarketTrade,
    KlineEvent,
    OrderBookUpdate,
    LiquidationEvent,
)

from quantum_edge_core.market_data.account.account_state import (
    AccountState,
    FINAL_ORDER_STATUSES,
)
from quantum_edge_core.market_data.account.publisher import AccountPublisher
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from quantum_edge_core.market_data.wakeup_gate import HawkesTracker
from quantum_edge_core.market_data.shm_store import ShmSnapshotStore
from quantum_edge_core.market_data.bus.event_bus import EventBus
from quantum_edge_core.market_data.config import HubConfig
from quantum_edge_core.market_data.feeds.mock_feed import MockLiveFeed
from quantum_edge_core.market_data.feeds.bingx import BingXLiveFeed
from quantum_edge_core.market_data.feeds.liquidations import LiquidationFeed
from quantum_edge_core.market_data.analytics.alpha_engine import AlphaEngine
from quantum_edge_core.market_data.ipc.publisher import ZmqPublisher
from quantum_edge_core.market_data.ipc.snapshot_server import (
    SnapshotCache,
    SnapshotServer,
)
from quantum_edge_core.market_data.models import HeartbeatEvent, Priority, TradeEvent
from quantum_edge_core.market_data.models.account_snapshot import AccountSnapshot
from quantum_edge_core.market_data.models.account_delta import AccountDelta
from quantum_edge_core.market_data.orderbook.aggregator import OrderBookAggregator
from quantum_edge_core.market_data.microstructure import (
    MicrostructurePublisher,
    MicrostructureCalculator,
)
from quantum_edge_core.market_data.lockbot.engine import LockbotDerivedEngine
from quantum_edge_core.market_data.lockbot.publisher import LockbotPublisher
from quantum_edge_core.market_data.spool.status import summarize_spool
from quantum_edge_core.market_data.tsdb.quest_writer import QuestILPWriter

# Forward references for type hinting (Legacy components)
MicrostructureAnalyzer = Any


class StatusReporter:
    """Writes periodic status JSON for MarketDataHub."""

    def __init__(
        self,
        path: Path,
        interval: float,
        status_fn: Callable[[], dict],
        stop_event: asyncio.Event,
    ) -> None:
        self._path = path
        self._interval = max(interval, 1.0)
        self._status_fn = status_fn
        self._stop_event = stop_event
        self._task: Optional[asyncio.Task] = None

    @property
    def task(self) -> Optional[asyncio.Task]:
        return self._task

    async def start(self) -> None:
        if self._task:
            return
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if not self._task:
            return
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task

    async def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._write_status()
            except Exception as exc:
                logging.warning("Status reporter failed: %s", exc)
            await asyncio.sleep(self._interval)

    def _write_status(self) -> None:
        payload = self._status_fn()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


def cleanup_old_logs(days: int = 14):
    logger = logging.getLogger("quantum_edge_core.market_data.hub")
    for log_file in Path(".").glob("*.log.*"):
        if log_file.stat().st_mtime < (time.time() - days * 86400):
            try:
                log_file.unlink()
            except OSError as e:
                logger.warning(f"Failed to delete old log {log_file}: {e}")


class MarketDataHubService(BaseService):
    """Service orchestrating the data-plane components."""

    def __init__(self, config: HubConfig | None = None, *,
                 shm_store: ShmSnapshotStore | None = None, shm_publish_interval_sec: float = 0.25,
                 public_fetcher=None, enable_questdb: bool | None = None) -> None:
        super().__init__("MarketDataHub")
        self.config = config or HubConfig.load()
        if enable_questdb is not None:
            self.config.tsdb.enabled = enable_questdb
        from quantum_edge_core.market_data.warm_start import fetch_public_json
        self.public_fetcher = public_fetcher or fetch_public_json
        self._flow_by_symbol = {}
        self._warm_bars = {}
        self._derivs_by_symbol = {}
        self.oi_history = {}
        self._instrument_steps = {}
        self.shm_store = shm_store
        self._shm_interval = max(0.25, shm_publish_interval_sec)
        self._shm_last: dict[str, float] = {}
        self._shm_bridge = HubSnapshotBridge(ring_maxlen=8)
        self._shm_flow: dict[str, dict[str, float]] = {}
        self._shm_hawkes: dict[str, HawkesTracker] = {}
        self.bus = EventBus(l0_hwm=self.config.l0_hwm, l1_hwm=self.config.l1_hwm)
        # Use new ZmqPublisher (port 5555 default, or config if we had it)
        self.publisher = ZmqPublisher(port=5555)
        self.writer: Optional[QuestILPWriter] = (
            QuestILPWriter(host="127.0.0.1", port=9009)
            if self.config.tsdb.enabled
            else None
        )
        self.snapshot_cache = SnapshotCache(trade_tail=self.config.snapshot.trade_tail)
        self.snapshot_server = SnapshotServer(self.config, self.snapshot_cache)
        # self.feeds = [
        #     BinanceSpotFeed(self.config, self.bus),
        #     BinanceFuturesFeed(self.config, self.bus),
        # ]

        # Force Mock mode if requested to bypass Binance bans
        if self.config.mode == "mock":
            self.feeds = [
                MockLiveFeed(self.config, self.bus)
                # LiquidationFeed(self.config, self.bus) # Disabled to prevent Binance connections
            ]
        else:
            self.feeds = [BingXLiveFeed(self.config, self.bus)]

        self.alpha_engine = AlphaEngine(symbol="BTCUSDT")  # Default symbol
        self.microstructure_calculator = MicrostructureCalculator(
            ofi_window_sec=1.0,
            cvd_window_sec=10.0,
            whale_wall_threshold=10.0,
        )
        self.ob_aggregator = OrderBookAggregator(
            self.config.orderbook,
            self.publisher,
            self.bus,
            self.snapshot_cache,
            microstructure=self.microstructure_calculator,
        )
        self.last_metrics_pub = 0.0
        self._last_mid_price: float = 0.0  # Cache for OB aggregator

        # Legacy components commented out
        self.microstructure_analyzer: Optional[MicrostructureAnalyzer] = None
        self.microstructure_publisher: Optional[MicrostructurePublisher] = None
        self.lockbot_publisher: Optional[LockbotPublisher] = None
        self.lockbot_engine: Optional[LockbotDerivedEngine] = None
        if self.config.microstructure.enabled:
            pass
            # self.microstructure_analyzer = MicrostructureAnalyzer(
            #     window_n=self.config.microstructure.ofi_window_n,
            #     eps=self.config.microstructure.zscore_eps,
            #     trade_window_sec=self.config.microstructure.trade_window_sec,
            # )
            # self.microstructure_publisher = MicrostructurePublisher(
            #     self.publisher,
            #     self.bus,
            #     # writer=self.writer, # Disable legacy writer integration for now
            #     event_type=self.config.microstructure.publish_topic_suffix,
            # )
        if self.config.lockbot.enabled:
            # self.lockbot_publisher = LockbotPublisher(self.publisher, self.bus, self.writer)
            # lockbot_cfg = self.config.lockbot
            # self.lockbot_engine = LockbotDerivedEngine(...) (Disabled to avoid writer conflict)
            pass
            lockbot_cfg = self.config.lockbot
            self.lockbot_engine = LockbotDerivedEngine(
                self.lockbot_publisher,
                vwap_publish_interval_ms=lockbot_cfg.vwap_publish_interval_ms,
                avwap_publish_interval_ms=lockbot_cfg.avwap_publish_interval_ms,
                heatmap_publish_interval_ms=lockbot_cfg.heatmap_publish_interval_ms,
                heatmap_window_s=lockbot_cfg.heatmap_window_s,
                heatmap_bin_type=lockbot_cfg.heatmap_bin_type,
                heatmap_bin_size=lockbot_cfg.heatmap_bin_size,
                heatmap_half_life_s=lockbot_cfg.heatmap_half_life_s,
                heatmap_top_n=lockbot_cfg.heatmap_top_n,
            )
        # Legacy OrderBookAggregator disabled — replaced by self.ob_aggregator (L138)
        self.orderbook: Optional[OrderBookAggregator] = None
        self.account_state = AccountState(self.config.account)
        self.account_publisher = AccountPublisher(self.publisher)
        self._account_repair_manager = AccountRepairManager(
            state=self.account_state,
            publisher=self.account_publisher,
            symbols=self.config.symbols,
            include_market=self.config.account_runtime.publish_market_prices,
        )
        self._tasks: list[asyncio.Task] = []
        self._stop_event = asyncio.Event()
        self._start_ts = time.time()
        self._last_event_ts: Dict[Tuple[Optional[str], str], int] = {}
        self._status_reporter = StatusReporter(
            Path(self.config.status_file),
            float(self.config.status_interval_sec),
            self._collect_status,
            self._stop_event,
        )
        self._account_streams: List[Any] = []
        self._account_stream_tasks: List[asyncio.Task] = []
        self._account_lock = asyncio.Lock()

    async def run(self) -> None:
        """Main service loop."""
        cfg_log_path = Path("config/logging.yaml")
        if cfg_log_path.exists():
            with suppress(Exception):
                logging.config.dictConfig(
                    yaml.safe_load(cfg_log_path.read_text(encoding="utf-8"))
                )
        self.logger = configure_hub_logging(
            log_level=os.environ.get("MARKET_HUB_LOG_LEVEL", "WARNING"),
            log_path=Path(os.environ.get("MARKET_HUB_LOG_PATH", "/dev/shm/quantumedge/market_hub.log")),
        )
        self.logger.info("Initializing MarketDataHub")
        if self.shm_store is None:
            self.shm_store = ShmSnapshotStore()
        cleanup_old_logs()
        if self.writer:
            await self.writer.connect()

        from quantum_edge_core.market_data.warm_start import run_warm_start
        for symbol in self.config.symbols:
            try:
                self._warm_bars[symbol] = await run_warm_start(symbol, self.writer, fetcher=self.public_fetcher)
            except Exception as exc:
                self.logger.warning("Warm start unavailable for %s: %s", symbol, type(exc).__name__)
        try:
            contracts = await self.public_fetcher('/openApi/swap/v2/quote/contracts', {})
            for row in contracts.get('data') or []:
                sym = row['symbol'].replace('-', '')
                self._instrument_steps[sym] = (float(row.get('tickSize') or 10**-int(row['pricePrecision'])),
                    float(row.get('stepSize') or 10**-int(row['quantityPrecision'])))
        except Exception as exc:
            self.logger.warning("Instrument metadata unavailable: %s", type(exc).__name__)

        if self.orderbook:
            await self.orderbook.start()
        await self._status_reporter.start()
        if self._status_reporter.task:
            self._tasks.append(self._status_reporter.task)
        self.snapshot_server.start()
        # await self._publish_initial_account_snapshot()
        # self._start_account_streams()
        for feed in self.feeds:
            await feed.start()
        self._tasks.extend(
            [
                asyncio.create_task(self._dispatcher_loop()),
                asyncio.create_task(self._heartbeat_loop()),
                asyncio.create_task(self._derivatives_loop()),
            ]
        )
        # Status loop disabled as writer metrics changed
        # if self.writer:
        #     self._tasks.append(asyncio.create_task(self._status_loop()))
        # Main service "wait" loop - we wait on shutdown event which BaseService handles
        await self._shutdown_event.wait()

    async def cleanup(self) -> None:
        """Clean up resources on shutdown."""
        self._stop_event.set()  # Ensure internal stop event is set
        for feed in self.feeds:
            await feed.stop()
        await self.publisher.stop()
        self.snapshot_server.stop()
        await self._status_reporter.stop()
        if self.orderbook:
            await self.orderbook.stop()
        if self.writer:
            await self.writer.stop()
        for stream in self._account_streams:
            await stream.stop()
        for task in self._account_stream_tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await self._account_repair_manager.stop()
        for task in self._tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def refresh_derivatives(self, now=None):
        now = time.time() if now is None else now
        premium = await self.public_fetcher('/openApi/swap/v2/quote/premiumIndex', {})
        rows = premium.get('data') or []
        rows = rows if isinstance(rows, list) else [rows]
        by_symbol = {r['symbol'].replace('-', ''): r for r in rows}
        async def fetch_oi(sym):
            try:
                raw = await self.public_fetcher('/openApi/swap/v2/quote/openInterest', {'symbol':sym.replace('USDT','-USDT')})
                row = raw.get('data') or {}
                if isinstance(row, list): row = row[0]
                oi = float(row['openInterest'])
                history = self.oi_history.setdefault(sym, deque(maxlen=360))
                if not history or now - history[-1][0] >= 60:
                    history.append((now, oi))
                def change(hours):
                    prior = next((v for t,v in reversed(history) if t<=now-hours*3600), None)
                    return (oi/prior-1)*100 if prior and prior>0 else None
                p = by_symbol.get(sym, {})
                self._derivs_by_symbol[sym] = dict(funding_rate=p.get('lastFundingRate'),
                    mark_price=p.get('markPrice'), index_price=p.get('indexPrice'), open_interest=oi,
                    oi_delta_1h_pct=change(1), oi_delta_4h_pct=change(4), updated_at=now)
            except Exception as exc:
                self.logger.warning("Derivatives unavailable for %s: %s", sym, type(exc).__name__)
        await asyncio.gather(*(fetch_oi(sym) for sym in self.config.symbols))

    async def _derivatives_loop(self):
        while not self._stop_event.is_set():
            try:
                await self.refresh_derivatives()
            except Exception as exc:
                self.logger.warning("Derivatives batch unavailable: %s", type(exc).__name__)
            await asyncio.sleep(30)

    def _publish_shm(self, topic: str, event: Any) -> None:
        if not isinstance(event, (MarketTrade, TradeEvent, OrderBookUpdate, KlineEvent)):
            return
        now = time.monotonic()
        if now - self._shm_last.get("hub_health", -float("inf")) >= self._shm_interval:
            ts_ns = getattr(event, "ts_ns", None)
            if ts_ns is None and isinstance(event, (MarketTrade, OrderBookUpdate)):
                ts_ns = int(event.timestamp * 1e9)
            self.shm_store.write_atomic("hub_health", {
                "status": "receiving", "last_topic": topic,
                "ws_lag_ms": max(0, (time.time_ns() - ts_ns) / 1e6) if ts_ns else None,
            })
            self._shm_last["hub_health"] = now
        fields = ("symbol", "price", "mid_price", "close", "bids", "asks", "timestamp")
        payload = {name: getattr(event, name) for name in fields if hasattr(event, name)}
        if hasattr(event, "ts_ns"):
            payload["ts_exchange_ms"] = int(event.ts_ns / 1_000_000)
        snap = self._shm_bridge.ingest_message(topic, payload)
        if snap is None:
            return
        snap["bids"], snap["asks"] = snap["bids"][:20], snap["asks"][:20]
        sym = snap["symbol"]
        calc = self._flow_by_symbol.setdefault(sym, MicrostructureCalculator())
        ts_ns = int(snap['ts_exchange_ms'] * 1_000_000)
        if isinstance(event, (TradeEvent, MarketTrade)):
            calc.update_trade(ts_ns, float(getattr(event, 'price', 0)),
                float(getattr(event, 'size', getattr(event, 'quantity', 0))),
                str(getattr(event, 'side', getattr(event, 'taker_side', 'unknown'))))
        tick, step = self._instrument_steps.get(sym, (None, None))
        snap['tick_size'], snap['qty_step'] = tick, step
        if tick:
            snap['orderflow'] = calc.snapshot_v2(sym, snap['bids'], snap['asks'], ts_ns, tick)
            snap['recent_books'] = calc.get_recent_book_snapshots(limit=10)
        snap['derivs'] = dict(self._derivs_by_symbol.get(sym, {}))
        # Count every arrival before throttling the published aggregate.
        if sym not in self._shm_hawkes:
            # DR v2 Section 3.1: beta=0.20 s^-1, alpha/beta=0.65 -> alpha=0.13
            self._shm_hawkes[sym] = HawkesTracker(mu=2.0, alpha=0.13, beta=0.20)
        tracker = self._shm_hawkes[sym]
        if isinstance(event, (TradeEvent, MarketTrade)):
            tracker.on_trade(now)
        flow = self._shm_flow.setdefault(sym, {})
        for name in ("imbalance_top10", "cvd_10s", "ofi_1s"):
            if hasattr(event, name):
                flow[name] = getattr(event, name)
        if now - self._shm_last.get(sym, -float("inf")) >= self._shm_interval:
            snap["feed_venue_id"] = "MOCK" if self.config.mode == "mock" else "BINGX_MAINNET"
            snap["price"] = snap["last_price"]
            snap["is_trade"] = isinstance(event, (TradeEvent, MarketTrade))
            snap.update(flow, hawkes_ratio=tracker.current_ratio(now))
            self.shm_store.write_market_snapshot(sym, snap)
            self._shm_last[sym] = now

    async def _dispatcher_loop(self) -> None:
        while not self._stop_event.is_set():
            event = await self.bus.get_event()
            try:
                key = (getattr(event, "symbol", None), getattr(event, "event_type", ""))
                self._last_event_ts[key] = getattr(event, "ts_ns", time.time_ns())
                self.snapshot_cache.update(event)

                # Feed trade event to microstructure calculator
                if isinstance(event, (TradeEvent, MarketTrade)):
                    ts_ns = getattr(event, "ts_ns", None)
                    if ts_ns is None:
                        ts_sec = getattr(event, "timestamp", 0)
                        ts_ns = int(ts_sec * 1_000_000_000) if ts_sec > 0 else time.time_ns()
                    price = float(getattr(event, "price", 0.0))
                    qty = float(getattr(event, "size", getattr(event, "quantity", 0.0)))
                    side = str(getattr(event, "side", getattr(event, "taker_side", "unknown")))
                    self.microstructure_calculator.update_trade(ts_ns, price, qty, side)

                # Derive topic
                symbol = getattr(event, "symbol", "global") or "global"  # Handle None
                ev_type = getattr(event, "event_type", "unknown")
                topic = f"{ev_type}.{symbol}".lower()

                if isinstance(event, OrderBookUpdate):
                    try:
                        bids = getattr(event, "bids", [])
                        asks = getattr(event, "asks", [])
                        if getattr(event, "mid_price", 0.0) > 0.0:
                            # Already computed accurately by feed parser
                            pass
                        elif bids and asks:
                            best_bid = float(bids[0][0])
                            best_ask = float(asks[0][0])
                            event.mid_price = (best_bid + best_ask) / 2.0
                            event.mid = event.mid_price
                            event.spread = best_ask - best_bid
                        else:
                            event.mid_price = self._last_mid_price
                            event.mid = self._last_mid_price
                            event.spread = 0.0
                        self._last_mid_price = getattr(event, "mid_price", self._last_mid_price)

                        # Feed orderbook update to calculator and enrich event fields
                        ts_ns = getattr(event, "ts_ns", None)
                        if ts_ns is None:
                            ts_sec = getattr(event, "timestamp", 0)
                            ts_ns = int(ts_sec * 1_000_000_000) if ts_sec > 0 else time.time_ns()
                        metrics = self.microstructure_calculator.update_book(
                            symbol=event.symbol,
                            bids=bids,
                            asks=asks,
                            ts_ns=ts_ns
                        )
                        event.ofi_1s = float(metrics["ofi_1s"])
                        event.cvd_10s = float(metrics["cvd_10s"])
                        event.imbalance_top10 = float(metrics["imbalance_top10"])
                        
                        from quantum_edge_core.events import WhaleWall
                        event.whale_walls = [
                            WhaleWall(
                                priority="L0",
                                event_type="whale_wall",
                                seq=0,
                                side=w["side"],
                                price=w["price"],
                                quantity=w["qty"]
                            )
                            for w in metrics["whale_walls"]
                        ]

                        self.logger.debug(
                            "Broadcasting Microstructure: OFI=%s CVD=%s Imb=%s Walls=%s",
                            float(metrics.get("ofi_1s", 0.0)),
                            float(metrics.get("cvd_10s", 0.0)),
                            float(metrics.get("imbalance_top10", 0.0)),
                            len(metrics.get("whale_walls", [])),
                        )
                    except Exception as e:
                        self.logger.error("Malformed OrderBookUpdate tick handled: %s", e)

                await self.publisher.publish(topic, event)
                if self.shm_store is not None:
                    try:
                        self._publish_shm(topic, event)
                    except (ValueError, TypeError, OSError) as exc:
                        self.logger.warning("SHM snapshot unavailable: %s", exc)
                self.logger.debug("Hub broadcasted tick to ZMQ", topic=topic)
                if self.lockbot_engine and isinstance(event, TradeEvent):
                    ts_event_ms = int(event.ts_ns / 1_000_000)
                    taker_side = str(event.taker_side or "").lower()
                    is_buyer_maker = (
                        True
                        if taker_side == "sell"
                        else False if taker_side == "buy" else None
                    )
                    feed_source = (
                        "mock_ws"
                        if self.config.mode == "mock"
                        or any(isinstance(f, MockLiveFeed) for f in self.feeds)
                        else "bingx_ws"
                    )
                    self.lockbot_engine.on_trade(
                        symbol=event.symbol,
                        price=event.price,
                        qty=event.size,
                        ts_event_ms=ts_event_ms,
                        is_buyer_maker=is_buyer_maker,
                        agg_trade_id=event.seq,
                        source=feed_source,
                    )
                if isinstance(
                    event, (TradeEvent, MarketTrade, KlineEvent, OrderBookUpdate)
                ):
                    # 4. Analytics — ONLY for trade-like events (not OrderBookUpdate)
                    if isinstance(event, (TradeEvent, MarketTrade)):
                        whale_event = self.alpha_engine.update_trade(event)
                        if whale_event:
                            await self.publisher.publish(
                                "market.alpha.whale", whale_event
                            )

                    # 5. Persist (only if QuestDB writer is available)
                    if self.writer:
                        if isinstance(event, KlineEvent):
                            self._persist_kline(event)
                        elif isinstance(event, OrderBookUpdate):
                            self._persist_orderbook(event)
                            self._persist_microstructure(event)
                        elif isinstance(event, (TradeEvent, MarketTrade)):
                            self._persist_trade(event)

                if isinstance(event, LiquidationEvent):
                    # Liquidation events: ZMQ broadcast + QuestDB persist
                    # (topic already derived as liquidation.btcusdt at L267)
                    if self.writer:
                        self._persist_liquidation(event)

            except Exception as e:
                self.logger.error(
                    "Pipeline crashed on tick — event survived",
                    error=str(e),
                    event_type=getattr(event, "event_type", "?"),
                    exc_info=True,
                )

    def _persist_microstructure(self, event: OrderBookUpdate) -> None:
        """Write microstructure indicators to market_features table via ILP."""
        symbol = str(getattr(event, "symbol", "unknown"))
        ts_ns = getattr(event, "ts_ns", None)
        if ts_ns is None:
            ts_sec = float(getattr(event, "timestamp", 0.0))
            ts_ns = int(ts_sec * 1_000_000_000) if ts_sec > 0 else time.time_ns()
        
        self.logger.debug(
            "Persist Microstructure: symbol=%s ofi=%s cvd=%s imb=%s walls=%s",
            symbol,
            float(getattr(event, "ofi_1s", 0.0)),
            float(getattr(event, "cvd_10s", 0.0)),
            float(getattr(event, "imbalance_top10", 0.0)),
            len(getattr(event, "whale_walls", []) or []),
        )
        
        self.writer.enqueue(
            table="market_features",
            symbols={"symbol": symbol},
            columns={
                "mid_price": float(event.mid_price),
                "spread": float(event.spread),
                "rsi_14": 0.0,
                "macd_line": 0.0,
                "macd_signal": 0.0,
                "atr_14": 0.0,
                "ofi_raw": float(event.ofi_1s),
                "ofi_1s": float(event.ofi_1s),
                "cvd_10s": float(event.cvd_10s),
                "imbalance_top10": float(event.imbalance_top10),
                "volume_delta": float(event.cvd_10s),
            },
            timestamp_ns=ts_ns,
        )

    def _get_next_offset(self) -> int:
        """Helper to generate a rolling nanosecond offset to prevent QuestDB WAL duplication."""
        self._ns_offset = getattr(self, "_ns_offset", 0) + 1
        return self._ns_offset % 1_000_000  # Wrap around at 1ms

    def _persist_trade(self, event: Any) -> None:
        # Map event to ILP structure
        # Support both legacy TradeEvent and new MarketTrade
        # new: symbol, price, quantity/size, side
        symbol = str(getattr(event, "symbol", "unknown"))
        side = str(getattr(event, "side", getattr(event, "taker_side", "unknown")))
        price = float(getattr(event, "price", 0.0))
        qty = float(getattr(event, "quantity", getattr(event, "size", 0.0)))

        # Fallback to server ingest time if no timestamp found
        ts_ns = None
        ts_sec = float(getattr(event, "timestamp", 0.0))
        if ts_sec > 0:
            ts_ns = int(ts_sec * 1_000_000_000) + self._get_next_offset()
        else:
            ts_ns_val = getattr(event, "ts_ns", None)  # Legacy support
            if ts_ns_val:
                ts_ns = int(float(ts_ns_val)) + self._get_next_offset()

        self.writer.enqueue(
            table="trades",
            symbols={"symbol": symbol, "side": side},
            columns={"price": price, "qty": qty},
            timestamp_ns=ts_ns,
        )

    def _persist_kline(self, event: Any) -> None:
        """Write KlineEvent to klines_1m table via ILP."""
        symbol = str(getattr(event, "symbol", "unknown"))
        ts_sec = float(getattr(event, "timestamp", 0.0))
        ts_ns = int(ts_sec * 1_000_000_000) if ts_sec > 0 else None

        self.writer.enqueue(
            table="klines_1m",
            symbols={"symbol": symbol},
            columns={
                "open": float(getattr(event, "open", 0.0)),
                "high": float(getattr(event, "high", 0.0)),
                "low": float(getattr(event, "low", 0.0)),
                "close": float(getattr(event, "close", 0.0)),
                "volume": float(getattr(event, "volume", 0.0)),
                "trades_count": int(getattr(event, "trades", 0)),
            },
            timestamp_ns=ts_ns,
        )

    def _persist_orderbook(self, event: Any) -> None:
        """Write OrderBookUpdate to orderbook_snapshots table via ILP.

        Each bid/ask level is a separate ILP row for efficient querying.
        Per-row nanosecond offset prevents QuestDB timestamp collision.
        """
        symbol = str(getattr(event, "symbol", "unknown"))
        ts_sec = float(getattr(event, "timestamp", 0.0))
        base_ts_ns = int(ts_sec * 1_000_000_000) if ts_sec > 0 else None

        bids = getattr(event, "bids", [])
        asks = getattr(event, "asks", [])

        self.logger.info(
            "PERSIST_OB: symbol=%s bids=%d asks=%d ts=%.3f base_ns=%s",
            symbol,
            len(bids),
            len(asks),
            ts_sec,
            base_ts_ns,
        )

        if base_ts_ns is None:
            self.logger.warning("PERSIST_OB: skipping — no timestamp")
            return

        row_offset = 0  # nanosecond offset to avoid timestamp collision

        try:
            for depth, level in enumerate(bids):
                if len(level) < 2:
                    continue
                self.writer.enqueue(
                    table="orderbook_snapshots",
                    symbols={"symbol": symbol, "side": "BUY"},
                    columns={
                        "price": float(level[0]),
                        "qty": float(level[1]),
                        "wall_size": 0.0,
                        "wall_distance_pct": 0.0,
                        "depth_level": depth,
                    },
                    timestamp_ns=base_ts_ns + row_offset,
                )
                row_offset += 1

            for depth, level in enumerate(asks):
                if len(level) < 2:
                    continue
                self.writer.enqueue(
                    table="orderbook_snapshots",
                    symbols={"symbol": symbol, "side": "SELL"},
                    columns={
                        "price": float(level[0]),
                        "qty": float(level[1]),
                        "wall_size": 0.0,
                        "wall_distance_pct": 0.0,
                        "depth_level": depth,
                    },
                    timestamp_ns=base_ts_ns + row_offset,
                )
                row_offset += 1

            self.logger.info(
                "PERSIST_OB: enqueued %d ILP rows for %s", row_offset, symbol
            )
        except Exception as exc:
            self.logger.error("PERSIST_OB: FAILED — %s", exc, exc_info=True)

    def _persist_liquidation(self, event: Any) -> None:
        # Map liquidation event to ILP
        symbol = str(getattr(event, "symbol", "unknown"))
        side = str(getattr(event, "side", "unknown"))
        price = float(getattr(event, "price", 0.0))
        qty = float(getattr(event, "qty", 0.0))
        usd_size = float(getattr(event, "usd_size", 0.0))
        ts_sec = float(getattr(event, "timestamp", 0.0))

        # Convert epoch seconds to nanoseconds for ILP, add offset
        ts_ns = (
            int(ts_sec * 1_000_000_000) + self._get_next_offset()
            if ts_sec > 0
            else None
        )

        self.writer.enqueue(
            table="liquidations",
            symbols={"symbol": symbol, "side": side},
            columns={"price": price, "qty": qty, "usd_size": usd_size},
            timestamp_ns=ts_ns,
        )

    async def _status_loop(self) -> None:
        while not self._stop_event.is_set():
            metrics = self.writer.metrics  # type: ignore[attr-defined]
            logging.info(
                "TSDB warm-path rows=%d dropped=%d last_flush=%s queue=%d",
                metrics.written_rows,
                metrics.dropped_rows,
                metrics.last_flush_ts,
                self.writer.queue_depth(),  # type: ignore[attr-defined]
            )
            await asyncio.sleep(5)

    async def _heartbeat_loop(self) -> None:
        symbol = self.config.symbols[0]
        while not self._stop_event.is_set():
            event = HeartbeatEvent(
                ts_ns=time.time_ns(),
                symbol=symbol,
                event_type="heartbeat",
                seq=self.bus.assign_sequence(symbol, "heartbeat"),
                priority=Priority.L2,
                peer="heart",
                extra={"status": "ok"},
            )
            await self.bus.publish(event)
            await asyncio.sleep(5)

    def _collect_status(self) -> dict:
        now = time.time()
        status = {
            "uptime_seconds": now - self._start_ts,
            "endpoints": {
                "zmq_pub": self.config.zmq.endpoint,
                "snapshot": self.config.snapshot.endpoint,
            },
            "last_events": [
                {
                    "symbol": symbol,
                    "event_type": event_type,
                    "ts_ns": ts_ns,
                }
                for (symbol, event_type), ts_ns in sorted(
                    self._last_event_ts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ],
        }
        if self.writer and hasattr(self.writer, "metrics"):
            metrics = self.writer.metrics
            status["tsdb"] = {
                "written_rows": metrics.written_rows,
                "dropped_rows": metrics.dropped_rows,
                "last_flush_ts": metrics.last_flush_ts,
                "errors": metrics.errors,
                "queue_depth": (
                    self.writer.queue_depth()
                    if hasattr(self.writer, "queue_depth")
                    else 0
                ),
            }
            l2_info = {
                "enabled": self.config.l2.enabled,
                "spool_dir": self.config.l2.spool_dir,
                "spooled_total": metrics.l2_spooled_total,
                "buffered_total": metrics.l2_buffered_total,
                "written_total": metrics.l2_written_total,
                "write_errors": metrics.l2_write_errors_total,
                "buffer_overflow": metrics.l2_buffer_overflow_total,
                "spool_summary": self._spool_summary_dict(),
                "replay_state": self._read_replay_state(),
            }
            status["l2"] = l2_info
        else:
            status["tsdb"] = None
            status["l2"] = {
                "enabled": self.config.l2.enabled,
                "spool_dir": self.config.l2.spool_dir,
            }
        if self.orderbook:
            stats = self.orderbook.stats
            status["orderbook"] = {
                "enabled": True,
                "orderbook_updates_total": stats.orderbook_updates_total,
                "depth_publish_total": stats.depth_publish_total,
                "walls_publish_total": stats.walls_publish_total,
                "orderbook_resync_total": stats.orderbook_resync_total,
                "last_depth_ts_ns": self.orderbook.last_depth_ts,
                "last_walls_ts_ns": self.orderbook.last_walls_ts,
            }
        else:
            status["orderbook"] = {"enabled": False}
        return status

    def _read_replay_state(self) -> Optional[dict]:
        state_path = Path(self.config.l2.spool_dir) / ".replay_state.json"
        if not state_path.exists():
            return None
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"error": str(exc)}

    def _spool_summary_dict(self) -> dict:
        summary = summarize_spool(Path(self.config.l2.spool_dir))
        return {
            "bytes": summary.bytes,
            "files": summary.files,
            "oldest": str(summary.oldest) if summary.oldest else None,
            "newest": str(summary.newest) if summary.newest else None,
        }

    async def _publish_initial_account_snapshot(self) -> None:
        snapshot = await self._account_repair_manager.run_snapshot_once()
        self.account_publisher.publish_snapshot(snapshot)

    def _start_account_streams(self) -> None:
        if self.config.mode == "mock":
            self.logger.info(
                "Mock mode: Skipping account stream connections to Binance"
            )
            return

        if self.config.account_runtime.enable_spot:
            spot_stream = BinanceSpotUserStream(
                self.config.account,
                handler=self._handle_spot_event,
                on_reconnect=self._handle_account_reconnect,
            )
            self._account_streams.append(spot_stream)
            task = asyncio.create_task(spot_stream.run())
            self._account_stream_tasks.append(task)
            self._tasks.append(task)
        if self.config.account_runtime.enable_usdm:
            usdm_stream = BinanceUsdmUserStream(
                self.config.account,
                handler=self._handle_usdm_event,
                on_reconnect=self._handle_account_reconnect,
            )
            self._account_streams.append(usdm_stream)
            task = asyncio.create_task(usdm_stream.run())
            self._account_stream_tasks.append(task)
            self._tasks.append(task)

    async def _handle_spot_event(self, payload: Dict[str, Any]) -> None:
        event_type = payload.get("e")
        delta: Optional[AccountDelta] = None
        repair_needed = False
        async with self._account_lock:
            if event_type == "outboundAccountPosition":
                delta = self.account_state.apply_spot_outboundAccountPosition(payload)
            elif event_type == "executionReport":
                raw_order = payload.get("o") or payload
                order_id = str(raw_order.get("orderId", "")) if raw_order else ""
                existed = bool(
                    order_id and order_id in self.account_state.spot_open_orders
                )
                delta = self.account_state.apply_spot_execution_report(payload)
                if (
                    delta
                    and order_id
                    and delta.patch.spot
                    and delta.patch.spot.orders_update
                ):
                    status = delta.patch.spot.orders_update[0].status
                    repair_needed = status in FINAL_ORDER_STATUSES and not existed
        if delta:
            self.account_publisher.publish_delta(delta)
        if repair_needed:
            await self._account_repair_manager.request_repair()

    async def _handle_usdm_event(self, payload: Dict[str, Any]) -> None:
        event_type = payload.get("e")
        delta: Optional[AccountDelta] = None
        repair_needed = False
        async with self._account_lock:
            if event_type == "ACCOUNT_UPDATE":
                delta = self.account_state.apply_usdm_ACCOUNT_UPDATE(payload)
            elif event_type == "ORDER_TRADE_UPDATE":
                raw_order = payload.get("o") or payload
                order_id = str(raw_order.get("orderId", "")) if raw_order else ""
                existed = bool(
                    order_id and order_id in self.account_state.usdm_open_orders
                )
                delta = self.account_state.apply_usdm_ORDER_TRADE_UPDATE(payload)
                if (
                    delta
                    and order_id
                    and delta.patch.usdm
                    and delta.patch.usdm.orders_update
                ):
                    status = delta.patch.usdm.orders_update[0].status
                    repair_needed = status in FINAL_ORDER_STATUSES and not existed
        if delta:
            self.account_publisher.publish_delta(delta)
        if repair_needed:
            await self._account_repair_manager.request_repair()

    async def _handle_account_reconnect(self) -> None:
        await self._account_repair_manager.request_repair()


async def run() -> None:
    service = MarketDataHubService()
    await service.start()


def _status_command(file: Optional[str], raw: bool) -> int:
    config = HubConfig.load()
    path = Path(file or config.status_file)
    if not path.exists():
        print(f"Status file not found: {path}", file=sys.stderr)
        return 1
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Failed to read status file: {exc}", file=sys.stderr)
        return 1
    if raw:
        print(json.dumps(data, separators=(",", ":")))
    else:
        print(json.dumps(data, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="MarketDataHub service")
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="Run the MarketDataHub service")
    run_parser.add_argument("--enable-questdb", action="store_true", default=None)
    status_parser = subparsers.add_parser("status", help="Print latest status JSON")
    status_parser.add_argument("--file", "-f", help="Status file override")
    status_parser.add_argument("--json", action="store_true", help="Print compact JSON")
    parser.set_defaults(command="run")
    args = parser.parse_args()
    if args.command == "status":
        sys.exit(_status_command(args.file, args.json))
    try:
        if args.command == "run":
            # Initialize service and run via async_runner
            service = MarketDataHubService(enable_questdb=args.enable_questdb)
            run_service(service._runner_wrapper())
        else:
            run_service(run())
    except KeyboardInterrupt:
        pass


class AccountRepairManager:
    """Runs canonical REST snapshots on demand while throttling duplicates."""

    def __init__(
        self,
        state: AccountState,
        publisher: AccountPublisher,
        symbols: List[str],
        include_market: bool,
    ) -> None:
        self._state = state
        self._publisher = publisher
        self._symbols = symbols
        self._include_market = include_market
        self._lock = asyncio.Lock()
        self._repair_task: Optional[asyncio.Task] = None
        self._pending = False

    async def run_snapshot_once(self) -> AccountSnapshot:
        return await self._execute_snapshot()

    async def request_repair(self) -> None:
        async with self._lock:
            if self._repair_task and not self._repair_task.done():
                self._pending = True
                return
            self._repair_task = asyncio.create_task(self._repair_worker())

    async def stop(self) -> None:
        if self._repair_task:
            self._repair_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._repair_task

    async def _repair_worker(self) -> None:
        try:
            await self._execute_snapshot()
        finally:
            async with self._lock:
                if self._pending:
                    self._pending = False
                    self._repair_task = asyncio.create_task(self._repair_worker())
                else:
                    self._repair_task = None

    async def _execute_snapshot(self) -> AccountSnapshot:
        snapshot = await asyncio.to_thread(
            self._state.build_snapshot, self._symbols, self._include_market
        )
        self._publisher.publish_snapshot(snapshot)
        return snapshot


if __name__ == "__main__":
    main()
