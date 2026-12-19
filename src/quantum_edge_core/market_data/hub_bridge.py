"""WS-First HubSnapshotBridge subscribing to MarketDataHubService ZMQ PUB (:5555).

Maintains RAM-only RingMarketBuffer snapshots per symbol without creating a
secondary WebSocket client or secondary CCXT exchange adapter. When fresh ZMQ
snapshots are available, PreFetchCoordinator reads top-of-book, orderbook, and
last price straight from RAM (0 REST calls), falling back seamlessly to REST
when MarketDataHubService is offline or stale.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import threading
import time
from typing import Any, Mapping, Sequence

import zmq
import zmq.asyncio

from quantum_edge_core.execution.bingx_vst_adapter import normalize_compact_symbol
from quantum_edge_core.execution.storage_policy import RingMarketBuffer
from quantum_edge_core.execution.venue_profile import VenueProfile
from quantum_edge_core.market_data.shm_store import ShmSnapshotStore
from quantum_edge_core.market_data.wakeup_gate import decode_zmq_payload

logger = logging.getLogger("quantum_edge_core.market_data.hub_bridge")

HUB_BRIDGE_SUB_PREFIXES: tuple[bytes, ...] = (
    b"trade.",
    b"orderbook.",
    b"depth.",
    b"kline.",
)


def _normalize_levels(raw_levels: Any, max_levels: int = 50) -> list[list[float]]:
    if not isinstance(raw_levels, (list, tuple)):
        return []
    out: list[list[float]] = []
    for lvl in raw_levels[:max_levels]:
        if isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
            try:
                p, q = float(lvl[0]), float(lvl[1])
                if p > 0 and q >= 0:
                    out.append([p, q])
            except (TypeError, ValueError):
                continue
        elif isinstance(lvl, Mapping):
            try:
                p = float(lvl.get("price") or lvl.get("p") or 0.0)
                q = float(lvl.get("qty") or lvl.get("size") or lvl.get("q") or 0.0)
                if p > 0 and q >= 0:
                    out.append([p, q])
            except (TypeError, ValueError):
                continue
    return out


class HubSnapshotBridge:
    """Thread-safe RAM cache fed by MarketDataHubService ZMQ PUB messages."""

    def __init__(
        self,
        *,
        shm_store: ShmSnapshotStore | None = None,
        enable_zmq: bool = False,
        endpoint: str = "tcp://127.0.0.1:5555",
        ring_maxlen: int = 128,
        default_max_age_sec: float = 15.0,
        venue_profile: VenueProfile | None = None,
        feed_venue_id: str = "BINGX_MAINNET",
    ) -> None:
        self.shm_store = shm_store
        self.enable_zmq = enable_zmq
        self.endpoint = endpoint
        self.ring_maxlen = max(8, int(ring_maxlen))
        self.default_max_age_sec = float(default_max_age_sec)
        self.venue_profile = venue_profile
        self.feed_venue_id = str(feed_venue_id or "BINGX_MAINNET").strip().upper()
        self._lock = threading.Lock()
        self._buffers: dict[str, RingMarketBuffer[dict[str, Any]]] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.messages_ingested: int = 0

    @property
    def spread_override_allowed(self) -> bool:
        """Allow ZMQ spread/book to replace execution book only when venues match."""
        if self.venue_profile is None:
            return True
        exec_venue = str(self.venue_profile.execution_venue).strip().upper()
        if exec_venue != self.feed_venue_id:
            return False
        return bool(self.venue_profile.allow_signal_spread_override)

    def _extract_symbol(self, topic: str, payload: Mapping[str, Any]) -> str:
        raw_sym = str(payload.get("symbol") or "").strip()
        if not raw_sym and "." in topic:
            raw_sym = topic.rsplit(".", 1)[-1].strip()
        compact = normalize_compact_symbol(raw_sym) or raw_sym.replace("-", "").replace("/", "").upper()
        return compact

    def ingest_message(
        self,
        topic: str,
        payload: Mapping[str, Any],
        *,
        now_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """Ingest one decoded ZMQ message deterministically into RAM RingMarketBuffer."""
        if topic.startswith(("market.depth.", "market.walls", "market.metrics")):
            return None
        if not isinstance(payload, Mapping):
            return None
        sym = self._extract_symbol(topic, payload)
        if not sym or sym == "GLOBAL":
            return None

        ref_now = time.time() if now_ts is None else float(now_ts)
        bids = _normalize_levels(payload.get("bids"))
        asks = _normalize_levels(payload.get("asks"))

        price_cand = (
            payload.get("price")
            or payload.get("last_price")
            or payload.get("last")
            or payload.get("close")
            or payload.get("mid_price")
            or payload.get("mid")
        )
        parsed_last: float | None = None
        if price_cand is not None:
            try:
                val = float(price_cand)
                if val > 0:
                    parsed_last = val
            except (TypeError, ValueError):
                parsed_last = None

        with self._lock:
            prev = dict(self._latest.get(sym) or {})
            eff_bids = bids if bids else list(prev.get("bids") or [])
            eff_asks = asks if asks else list(prev.get("asks") or [])

            bid_raw = payload.get("bid") or payload.get("best_bid")
            ask_raw = payload.get("ask") or payload.get("best_ask")
            def positive(raw, fallback):
                try:
                    value = float(raw)
                    return value if math.isfinite(value) and value > 0 else fallback
                except (TypeError, ValueError):
                    return fallback
            eff_bid = positive(bid_raw, eff_bids[0][0] if eff_bids else float(prev.get("bid") or 0))
            eff_ask = positive(ask_raw, eff_asks[0][0] if eff_asks else float(prev.get("ask") or 0))
            eff_last = parsed_last or (
                (eff_bid + eff_ask) / 2.0
                if (eff_bid > 0 and eff_ask > 0)
                else float(prev.get("last_price") or eff_bid or eff_ask or 0.0)
            )
            if eff_last <= 0:
                return None

            if eff_bid <= 0:
                eff_bid = eff_last
            if eff_ask <= 0:
                eff_ask = eff_last
            mid = (eff_bid + eff_ask) / 2.0 if (eff_bid > 0 and eff_ask > 0) else eff_last
            spread_bps = (
                round(((eff_ask - eff_bid) / mid) * 10_000.0, 4)
                if (mid > 0 and eff_ask >= eff_bid)
                else float(payload.get("spread_bps") or prev.get("spread_bps") or 0.0)
            )

            stamp = positive(payload.get("ts_exchange_ms") or payload.get("timestamp"), ref_now * 1000)
            if stamp < 1e11:
                stamp *= 1000
            snap = {
                "symbol": sym,
                "last_price": eff_last,
                "bid": eff_bid,
                "ask": eff_ask,
                "spread_bps": spread_bps,
                "bids": eff_bids,
                "asks": eff_asks,
                "timestamp": int(stamp),
                "ts_exchange_ms": int(stamp),
                "feed_venue_id": str(payload.get("feed_venue_id") or self.feed_venue_id).upper(),
                "orderflow": dict(payload.get("orderflow") or prev.get("orderflow") or {}),
                "derivs": dict(payload.get("derivs") or prev.get("derivs") or {}),
                "recent_books": list(payload.get("recent_books") or prev.get("recent_books") or [])[-16:],
                "updated_at": ref_now,
                "last_topic": topic,
            }
            buf = self._buffers.get(sym)
            if buf is None:
                buf = RingMarketBuffer(maxlen=self.ring_maxlen)
                self._buffers[sym] = buf
            buf.append(snap)
            self._latest[sym] = snap
            self.messages_ingested += 1
            return dict(snap)

    def get_fresh_snapshot(
        self,
        symbol: str,
        max_age_sec: float | None = None,
        *,
        now_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """Return fresh RAM market snapshot if younger than max_age_sec, else None."""
        sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
        limit_age = self.default_max_age_sec if max_age_sec is None else float(max_age_sec)
        ref_now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            snap = self._latest.get(sym) if self.enable_zmq or self.shm_store is None else None
        age = max(0.0, ref_now - snap["updated_at"]) if snap else float("inf")
        from_shm = snap is None or age > limit_age
        if from_shm:
            if self.shm_store is None:
                return None
            snap, stale, age = self.shm_store.read_latest(f"market_{sym}", max_age_sec=limit_age)
            if not snap or stale:
                return None
        out = dict(snap)
        for field in ("bids", "asks"):
            out[field] = [list(level) for level in snap.get(field, [])]
        out["source"] = "hub_shm_ram" if from_shm else "hub_zmq_ram"
        out["age_sec"] = round(age, 4)
        venue = str(snap.get("feed_venue_id") or ("UNKNOWN" if from_shm else self.feed_venue_id)).upper()
        out["feed_venue_id"] = venue
        out["spread_override_allowed"] = self.spread_override_allowed and venue == self.feed_venue_id
        return out

    def get_live_feed_health(
        self,
        *,
        symbols: Sequence[str] | None = None,
        max_age_sec: float = 15.0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Report subscriber freshness from applied in-memory snapshots."""
        ref_now = time.time() if now_ts is None else float(now_ts)
        if not math.isfinite(ref_now) or not math.isfinite(max_age_sec) or max_age_sec < 0:
            raise ValueError("now_ts must be finite and max_age_sec must be finite and nonnegative")
        requested = None if symbols is None else {
            normalize_compact_symbol(symbol) or symbol.strip().upper() for symbol in symbols
        }
        with self._lock:
            updates = self.messages_ingested
            tracked = sorted(self._latest)
            scope = set(tracked) if requested is None else requested
            ages = {
                symbol: max(0.0, ref_now - self._latest[symbol]["updated_at"])
                for symbol in scope if symbol in self._latest
            }
        if self.shm_store is not None:
            if requested is None:
                scope.update(key.removeprefix("market_") for key in self.shm_store.list_keys() if key.startswith("market_"))
            for symbol in scope:
                snapshot = self.get_fresh_snapshot(symbol, max_age_sec, now_ts=ref_now)
                if snapshot is not None:
                    ages[symbol] = snapshot["age_sec"]
                elif not self.enable_zmq:
                    ages.pop(symbol, None)
            tracked = sorted(scope)
        fresh = {symbol for symbol, age in ages.items() if age <= max_age_sec}
        stale = scope - fresh
        return {
            "ws_updates_applied": updates,
            "symbols_tracked": tracked,
            "symbols_fresh": sorted(fresh),
            "symbols_stale": sorted(stale),
            "max_snapshot_age_sec": max(ages.values(), default=None),
            "live_ws_active": (updates > 0 or self.shm_store is not None) and bool(fresh) and (requested is None or not stale),
        }

    def get_ring_history(self, symbol: str) -> list[dict[str, Any]]:
        sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
        with self._lock:
            buf = self._buffers.get(sym)
            return buf.snapshot() if buf is not None else []

    def get_recent_orderbooks(self, symbol: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return multi-snapshot L2 book history from RAM ring buffer for iceberg/spoof detectors."""
        n = max(1, int(limit))
        hist = self.get_ring_history(symbol)
        books: list[dict[str, Any]] = []
        for snap in hist[-max(n, 32):]:
            if snap.get("bids") or snap.get("asks"):
                books.append(
                    {
                        "type": "book",
                        "timestamp": int(snap.get("ts_exchange_ms") or snap.get("timestamp") or 0),
                        "bids": [list(lvl) for lvl in (snap.get("bids") or [])[:20]],
                        "asks": [list(lvl) for lvl in (snap.get("asks") or [])[:20]],
                    }
                )
        if not books:
            fresh = self.get_fresh_snapshot(symbol)
            if fresh and fresh.get("recent_books"):
                return list(fresh["recent_books"])[-n:]
        return books[-n:]

    def build_microstructure_flow_v1(self, symbol: str) -> Any | None:
        """Return typed MicrostructureFlowV1 from fresh RAM snapshot if available."""
        from quantum_edge_core.contracts.optimization import MicrostructureFlowV1

        snap = self.get_fresh_snapshot(symbol)
        if not snap:
            return None
        of = snap.get("orderflow") or {}
        if not isinstance(of, Mapping):
            return None
        venue = str(snap.get("feed_venue_id") or self.feed_venue_id).upper()
        src = (
            "BYBIT_PUBLIC_WS"
            if "BYBIT" in venue
            else ("HISTORICAL_PROXY" if "PROXY" in venue or "MOCK" in venue else "BINGX_MAINNET_WS")
        )
        vpin_pct = float(of.get("vpin_pct", 50.0))
        vpin_tier = of.get("vpin_tier") or ("H" if vpin_pct >= 85.0 else ("M" if vpin_pct >= 50.0 else "L"))
        abs_side = str(of.get("absorption_side") or "NONE").upper()
        if abs_side not in ("NONE", "BID", "ASK"):
            abs_side = "NONE"
        return MicrostructureFlowV1(
            symbol=normalize_compact_symbol(symbol) or str(symbol).upper(),
            signal_feed_source=src,  # type: ignore[arg-type]
            ofi5_z=float(of.get("ofi5_z", 0.0)),
            imbalance_weighted=max(-1.0, min(1.0, float(of.get("imbalance_weighted", of.get("imbalance_top10", 0.0))))),
            cvd_usd_5m=float(of.get("cvd_usd_5m", of.get("cvd_usd_60s", 0.0))),
            cvd_ratio_60s=max(-1.0, min(1.0, float(of.get("cvd_ratio_60s", 0.0)))),
            cvd_z_5m=float(of.get("cvd_z_5m", 0.0)),
            vpin_pct=max(0.0, min(100.0, vpin_pct)),
            vpin_tier=vpin_tier,  # type: ignore[arg-type]
            hawkes_ratio=max(0.0, float(of.get("hawkes_ratio", snap.get("hawkes_ratio", 1.0)))),
            absorption_score=max(0.0, min(1.0, float(of.get("absorption_score", 0.0)))),
            absorption_side=abs_side,  # type: ignore[arg-type]
            nearest_bid_wall_px=of.get("nearest_bid_wall_px"),
            nearest_bid_wall_age_sec=of.get("nearest_bid_wall_age_sec"),
            nearest_ask_wall_px=of.get("nearest_ask_wall_px"),
            nearest_ask_wall_age_sec=of.get("nearest_ask_wall_age_sec"),
        )

    async def run_subscriber(
        self,
        *,
        zmq_context: zmq.asyncio.Context | None = None,
        poll_timeout_ms: int = 100,
    ) -> None:
        """Fail-soft ZMQ SUB loop over existing MarketDataHubService."""
        self._stop_event.clear()
        ctx = zmq_context or zmq.asyncio.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.connect(self.endpoint)
            for prefix in HUB_BRIDGE_SUB_PREFIXES:
                sock.setsockopt(zmq.SUBSCRIBE, prefix)
            poller = zmq.asyncio.Poller()
            poller.register(sock, zmq.POLLIN)
            while not self._stop_event.is_set():
                events = dict(await poller.poll(timeout=poll_timeout_ms))
                if sock not in events:
                    continue
                frames = await sock.recv_multipart()
                if len(frames) < 2:
                    continue
                topic = frames[0].decode("utf-8", errors="ignore")
                try:
                    payload = decode_zmq_payload(frames[1])
                except Exception:
                    continue
                self.ingest_message(topic, payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("HubSnapshotBridge ZMQ subscriber stopped softly: %s", exc)
        finally:
            sock.close(linger=0)

    def start_background(self) -> asyncio.Task[None] | None:
        if self.shm_store is not None and not self.enable_zmq:
            return None
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run_subscriber())
        return self._task

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=1.5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
                with contextlib.suppress(Exception):
                    await self._task
            self._task = None


__all__ = ["HUB_BRIDGE_SUB_PREFIXES", "HubSnapshotBridge"]
