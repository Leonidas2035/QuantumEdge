"""BingX Perpetual Swap WebSocket Feed.

Subscribes to BingX Mainnet full-snapshot streams per symbol (NEVER @incrDepth):
    - trade (with string trade ID t preserved for IDs > 2^53; m=True -> sell, m=False -> buy)
    - depth20@200ms (BTC/ETH) / depth20@500ms (alts)
    - kline_1m
    - markPrice

Emits MarketTrade, OrderBookUpdate, and KlineEvent objects into the EventBus.
"""

from __future__ import annotations

import asyncio
import gzip
import io
import json
import logging
import os
import time
import aiohttp
from typing import Any, Dict, List

from quantum_edge_core.market_data.bus.event_bus import EventBus
from quantum_edge_core.market_data.config import HubConfig
from quantum_edge_core.market_data.feeds.base import BaseFeed
from quantum_edge_core.market_data.lob_manager import OrderBookManager
from quantum_edge_core.events import (
    KlineEvent,
    OrderBookUpdate,
    MarketTrade,
    WhaleWall,
)

MAX_TOPICS_PER_CONNECTION = 200
FAST_DEPTH_SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT"})


def to_bingx_symbol(symbol: str) -> str:
    """Convert BTCUSDT to BTC-USDT."""
    if "-" in symbol:
        return symbol.upper()
    if symbol.upper().endswith("USDT"):
        base = symbol.upper()[:-4]
        return f"{base}-USDT"
    return symbol.upper()


def from_bingx_symbol(symbol: str) -> str:
    """Convert BTC-USDT to BTCUSDT."""
    return symbol.replace("-", "").upper()


def depth_stream_for_symbol(symbol: str) -> str:
    """Return full-snapshot BingX depth stream (NEVER @incrDepth)."""
    compact = from_bingx_symbol(symbol)
    interval = "200ms" if compact in FAST_DEPTH_SYMBOLS else "500ms"
    return f"{to_bingx_symbol(compact)}@depth20@{interval}"


def build_subscription_topics(
    symbols: List[str],
    *,
    max_topics: int = MAX_TOPICS_PER_CONNECTION,
    logger: logging.Logger | None = None,
) -> List[Dict[str, str]]:
    """Build BingX Mainnet WS subscription messages respecting the 200-topic cap."""
    subs: List[Dict[str, str]] = []
    cap = max(1, min(int(max_topics), MAX_TOPICS_PER_CONNECTION))
    for raw_sym in symbols:
        sym = from_bingx_symbol(raw_sym)
        bx_sym = to_bingx_symbol(sym)
        candidates = (
            {"id": f"trade_{sym}", "reqType": "sub", "dataType": f"{bx_sym}@trade"},
            {"id": f"depth_{sym}", "reqType": "sub", "dataType": depth_stream_for_symbol(sym)},
            {"id": f"kline_{sym}", "reqType": "sub", "dataType": f"{bx_sym}@kline_1m"},
            {"id": f"mark_{sym}", "reqType": "sub", "dataType": f"{bx_sym}@markPrice"},
        )
        for msg in candidates:
            if len(subs) >= cap:
                if logger is not None:
                    logger.warning(
                        "BingX WS topic cap (%d) reached; rotate excess symbols onto a second connection.",
                        cap,
                    )
                return subs
            subs.append(msg)
    return subs


class BingXLiveFeed(BaseFeed):
    """
    Connects to BingX Perpetual Swap WebSocket streams and emits typed
    events via the internal EventBus.
    """

    DEFAULT_WS_URL = "wss://open-api-swap.bingx.com/swap-market"

    def __init__(self, config: HubConfig, bus: EventBus) -> None:
        super().__init__(config, bus)
        self.symbols = [from_bingx_symbol(s) for s in config.symbols]
        self.ws_url = os.getenv("BINGX_WS_URL", self.DEFAULT_WS_URL)
        self.logger = logging.getLogger("BingXLiveFeed")
        self._lob: Dict[str, OrderBookManager] = {
            s: OrderBookManager(symbol=s) for s in self.symbols
        }
        self._mark_prices: Dict[str, float] = {}
        self._last_trade_ids: Dict[str, str] = {}
        self._last_topic_warn_ts: float = 0.0
        self.ws_messages_received: int = 0
        self.pongs_sent: int = 0

    def get_subscription_messages(self) -> List[Dict[str, str]]:
        """Return validated subscription payloads (never @incrDepth, <= 200 topics)."""
        now = time.monotonic()
        use_logger = self.logger if (now - self._last_topic_warn_ts) >= 60.0 else None
        msgs = build_subscription_topics(self.symbols, logger=use_logger)
        if len(self.symbols) * 4 > MAX_TOPICS_PER_CONNECTION and use_logger is not None:
            self._last_topic_warn_ts = now
        return msgs

    async def _run(self) -> None:
        """Main run loop with reconnection logic."""
        retry_delay = 1.0
        while not self._stop_event.is_set():
            try:
                await self._connect_and_listen()
                retry_delay = 1.0  # Reset delay on clean disconnect
            except Exception as e:
                if self._stop_event.is_set():
                    break
                self.logger.error(
                    "BingX connection failed: %s. Retrying in %.1fs",
                    e,
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60.0)

    async def _connect_and_listen(self) -> None:
        self.logger.info("Connecting to BingX Swap WS: %s", self.ws_url)
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(self.ws_url) as ws:
                self.logger.info("Connected to BingX WS")

                for sub_msg in self.get_subscription_messages():
                    await ws.send_json(sub_msg)

                # Listen to incoming messages
                while not self._stop_event.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=120.0)
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            await self._handle_binary_message(msg.data, ws)
                        elif msg.type == aiohttp.WSMsgType.CLOSED:
                            self.logger.warning("BingX WS closed by server")
                            return
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            self.logger.error("BingX WS connection error")
                            return
                    except asyncio.TimeoutError:
                        self.logger.warning("No data from BingX WS for 120s, reconnecting...")
                        return

    async def _handle_binary_message(self, data_bytes: bytes, ws) -> None:
        # Decompress GZIP
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data_bytes)) as f:
                decompressed = f.read()
            data_str = decompressed.decode("utf-8")
        except Exception as e:
            self.logger.error("Failed to decompress BingX WS message: %s", e)
            return

        if "Ping" in data_str or data_str.strip().lower() == "ping":
            try:
                await ws.send_str("Pong")
                self.pongs_sent += 1
            except Exception as e:
                self.logger.error("Failed to send Pong: %s", e)
            return

        try:
            payload = json.loads(data_str)
        except Exception as e:
            self.logger.error("Failed to parse BingX JSON: %s", e)
            return

        # Check for errors in subscription responses
        if "code" in payload and payload["code"] != 0:
            self.logger.error("BingX subscription error: %s", payload.get("msg"))
            return

        data_type = payload.get("dataType", "")
        if not data_type:
            return

        # Parse channel and symbol
        # e.g., "BTC-USDT@trade" -> "BTC-USDT", "trade"
        parts = data_type.split("@")
        if len(parts) < 2:
            return
        bx_sym, stream_type = parts[0], parts[1]
        symbol = from_bingx_symbol(bx_sym)

        # Get payload data
        data_obj = payload.get("data")
        if not data_obj:
            return

        self.ws_messages_received += 1
        if stream_type == "trade":
            trades_list = data_obj if isinstance(data_obj, list) else [data_obj]
            await self._handle_trades(symbol, trades_list)
        elif stream_type.startswith("depth"):
            await self._handle_depth(symbol, data_obj, payload.get("ts", 0))
        elif stream_type.startswith("kline"):
            kline_list = data_obj if isinstance(data_obj, list) else [data_obj]
            await self._handle_klines(symbol, kline_list)
        elif stream_type.startswith("markPrice"):
            await self._handle_mark_price(symbol, data_obj)

    async def _handle_trades(self, symbol: str, trades: list) -> None:
        for t in trades:
            if not isinstance(t, dict):
                continue
            price = float(t["p"])
            qty = float(t["q"])
            # BingX/Binance invariant: m=True (buyer is maker) -> aggressive SELL (-1)
            # m=False (seller is maker) -> aggressive BUY (+1)
            is_buyer_maker = bool(t.get("m", False))
            raw_tid = t.get("t")
            trade_id_str = str(raw_tid) if raw_tid is not None else ""
            if trade_id_str:
                self._last_trade_ids[symbol] = trade_id_str
            timestamp = float(t.get("T", time.time() * 1000)) / 1000.0

            event = MarketTrade(
                priority="L0",
                event_type="trade",
                seq=self.bus.assign_sequence(symbol, "trade"),
                symbol=symbol,
                price=price,
                quantity=qty,
                side="sell" if is_buyer_maker else "buy",
                timestamp=timestamp,
            )
            await self.bus.publish(event)

    async def _handle_mark_price(self, symbol: str, data: Any) -> None:
        row = data[0] if isinstance(data, list) and data else data
        if not isinstance(row, dict):
            return
        raw_px = row.get("p") or row.get("markPrice") or row.get("price")
        if raw_px is None:
            return
        try:
            px = float(raw_px)
        except (TypeError, ValueError):
            return
        if px > 0:
            self._mark_prices[symbol] = px

    async def _handle_depth(self, symbol: str, depth_data: dict, ts_ms: int) -> None:
        try:
            bids = depth_data.get("bids", [])
            asks = depth_data.get("asks", [])

            if not bids or not asks:
                raise ValueError("Empty orderbook sides received")

            lob = self._lob.get(symbol)
            if lob is None:
                lob = OrderBookManager(symbol=symbol)
                self._lob[symbol] = lob

            # Handle different BingX formats (dict vs list)
            best_bid = float(bids[0]["price"] if isinstance(bids[0], dict) else bids[0][0])
            best_ask = float(asks[0]["price"] if isinstance(asks[0], dict) else asks[0][0])
            
            mid_price = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid

            # Since it's a snapshot, we replace the bids and asks in the LOB manager
            lob._bids = {float(p["price"] if isinstance(p, dict) else p[0]): float(p["qty"] if isinstance(p, dict) else p[1]) for p in bids}
            lob._asks = {float(p["price"] if isinstance(p, dict) else p[0]): float(p["qty"] if isinstance(p, dict) else p[1]) for p in asks}
            lob._initialized = True

            # Compute mid/spread/whale walls
            snap_data = lob.get_snapshot(depth=20, wall_threshold=20.0)

            walls = [
                WhaleWall(
                    priority="L0",
                    event_type="whale_wall",
                    seq=0,
                    side=w["side"],
                    price=w["price"],
                    quantity=w["quantity"],
                )
                for w in snap_data["whale_walls"]
            ]

            event = OrderBookUpdate(
                priority="L0",
                event_type="depth",
                seq=self.bus.assign_sequence(symbol, "depth"),
                symbol=symbol,
                bids=snap_data["bids"],
                asks=snap_data["asks"],
                mid=mid_price,
                mid_price=mid_price,
                spread=spread,
                whale_walls=walls,
                timestamp=float(ts_ms or time.time() * 1000) / 1000.0,
            )
            await self.bus.publish(event)
        except Exception as e:
            self.logger.error(f"BingX L2 Parser Error: {e} - Payload: {depth_data}")

    async def _handle_klines(self, symbol: str, kline_list: list) -> None:
        for k in kline_list:
            close_price = float(k["c"])
            volume = float(k["v"])
            open_time_ms = int(k["T"])

            event = KlineEvent(
                priority="L0",
                event_type="kline",
                seq=self.bus.assign_sequence(symbol, "kline"),
                symbol=symbol,
                interval="1m",
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=close_price,
                volume=volume,
                trades=0,
                is_closed=False,
                price=close_price,
                quantity=volume,
                timestamp=open_time_ms / 1000.0,
            )
            await self.bus.publish(event)
