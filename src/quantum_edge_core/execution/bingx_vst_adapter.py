"""BingX VST (Sandbox) read/execution adapter for QuantumEdge HarnessBridge."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
import logging
import os
import random
import threading
import time
from typing import Any, Literal
import uuid

import ccxt
from dotenv import load_dotenv

from quantum_edge_core.contracts.lean import FullMarketContext, MarketSnapshot
from quantum_edge_core.execution.analytics_enricher import compute_market_analytics
from quantum_edge_core.execution.full_market_context import build_full_market_context
from quantum_edge_core.execution.risk_guard import RiskConfig


def to_ccxt_swap_symbol(symbol: str) -> str:
    """Convert 'BTCUSDT' -> 'BTC/USDT:USDT' for CCXT BingX perpetual swap."""
    sym = symbol.strip()
    if "/" in sym:
        return sym
    upper = sym.upper()
    if upper.endswith("USDT") and len(upper) > 4:
        return f"{upper[:-4]}/USDT:USDT"
    return upper


def normalize_compact_symbol(ccxt_symbol: str | None) -> str:
    """Convert 'BTC/USDT:USDT' or 'BTC-USDT' -> 'BTCUSDT'."""
    if not ccxt_symbol:
        return ""
    s = str(ccxt_symbol).split(":")[0]
    return s.replace("/", "").replace("-", "").upper()


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


@dataclass
class ApiBudgetStats:
    """Thread-safe in-RAM telemetry counters for BingX API rate optimization (QE-04)."""

    rest_calls_total: int = 0
    rest_cache_hits: int = 0
    rate_limit_retries: int = 0
    ws_updates_applied: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def inc_rest_call(self, n: int = 1) -> None:
        with self._lock:
            self.rest_calls_total += int(n)

    def inc_cache_hit(self, n: int = 1) -> None:
        with self._lock:
            self.rest_cache_hits += int(n)

    def inc_rate_limit_retry(self, n: int = 1) -> None:
        with self._lock:
            self.rate_limit_retries += int(n)

    def inc_ws_update(self, n: int = 1) -> None:
        with self._lock:
            self.ws_updates_applied += int(n)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "rest_calls_total": self.rest_calls_total,
                "rest_cache_hits": self.rest_cache_hits,
                "rate_limit_retries": self.rate_limit_retries,
                "ws_updates_applied": self.ws_updates_applied,
            }

    def reset(self) -> None:
        with self._lock:
            self.rest_calls_total = 0
            self.rest_cache_hits = 0
            self.rate_limit_retries = 0
            self.ws_updates_applied = 0


GLOBAL_API_BUDGET_STATS = ApiBudgetStats()


def _is_bingx_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "100410",
            "429",
            "too many requests",
            "rate limit",
            "frequency limit",
            "ddosprotection",
            "ratelimitexceeded",
        )
    )


def _is_bingx_transient_error(exc: Exception) -> bool:
    if _is_bingx_rate_limit_error(exc):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "100421",
            "timestamp",
            "remotedisconnected",
            "remote end closed",
            "connectionerror",
            "networkerror",
            "readtimeout",
            "connection aborted",
            "connection reset",
        )
    )


class BingXRestRateLimiter:
    """Thread-safe token-bucket limiter with jittered retry on BingX code=100410 / HTTP 429."""

    def __init__(
        self,
        *,
        rate_per_sec: float = 5.0,
        burst: int = 8,
        stats: ApiBudgetStats | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        base_backoff_sec: float = 0.35,
    ) -> None:
        if rate_per_sec <= 0 or burst <= 0:
            raise ValueError("rate_per_sec and burst must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.burst = float(burst)
        self.stats = stats or GLOBAL_API_BUDGET_STATS
        self._sleep_fn = sleep_fn
        self.base_backoff_sec = float(base_backoff_sec)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        needed = max(0.0, float(tokens))
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)
                self._last_refill = now
                if self._tokens >= needed:
                    self._tokens -= needed
                    return waited
                deficit = needed - self._tokens
                sleep_sec = deficit / self.rate_per_sec
            self._sleep_fn(sleep_sec)
            waited += sleep_sec

    def call_with_rate_limit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        max_retries: int = 2,
        enforce_bucket: bool = True,
        stats_override: ApiBudgetStats | None = None,
        **kwargs: Any,
    ) -> Any:
        target_stats = stats_override or self.stats
        attempts = max(0, int(max_retries)) + 1
        for attempt in range(attempts):
            if enforce_bucket:
                self.acquire(1.0)
            target_stats.inc_rest_call(1)
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt + 1 < attempts and _is_bingx_transient_error(exc):
                    target_stats.inc_rate_limit_retry(1)
                    jitter = 0.85 + 0.30 * random.random()
                    delay = self.base_backoff_sec * (2**attempt) * jitter
                    if delay > 0:
                        self._sleep_fn(delay)
                    continue
                raise


DEFAULT_BINGX_RATE_LIMITER = BingXRestRateLimiter()


def _exec_rest_call(
    client: Any,
    fn: Callable[..., Any],
    *args: Any,
    rate_limiter: BingXRestRateLimiter | None = None,
    stats: ApiBudgetStats | None = None,
    **kwargs: Any,
) -> Any:
    limiter = rate_limiter or DEFAULT_BINGX_RATE_LIMITER
    enforce = rate_limiter is not None or isinstance(client, ccxt.Exchange)
    return limiter.call_with_rate_limit(
        fn,
        *args,
        enforce_bucket=enforce,
        stats_override=stats,
        **kwargs,
    )


DEFAULT_OHLCV_TTL_SEC: dict[str, float] = {
    "1d": 3600.0,
    "4h": 900.0,
    "1h": 300.0,
    "15m": 60.0,
    "5m": 30.0,
    "1m": 15.0,
}


class OhlcvRamTtlCache:
    """Pure in-RAM TTL cache preventing redundant 1d/4h/1h OHLCV REST downloads across cycles."""

    def __init__(self, ttl_by_tf: Mapping[str, float] | None = None) -> None:
        self.ttl_by_tf: dict[str, float] = dict(DEFAULT_OHLCV_TTL_SEC)
        if ttl_by_tf:
            for k, v in ttl_by_tf.items():
                self.ttl_by_tf[str(k)] = float(v)
        self._store: dict[tuple[str, str, int], tuple[float, list[dict[str, Any]]]] = {}
        self._lock = threading.Lock()

    def get(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        now_mono: float | None = None,
    ) -> list[dict[str, Any]] | None:
        key = (normalize_compact_symbol(symbol) or symbol.strip().upper(), str(timeframe), int(limit))
        ttl = self.ttl_by_tf.get(str(timeframe), 30.0)
        if ttl <= 0:
            return None
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            stored_at, bars = entry
            if (now - stored_at) > ttl:
                self._store.pop(key, None)
                return None
            return [dict(b) for b in bars]

    def put(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        bars: Sequence[Mapping[str, Any]],
        *,
        now_mono: float | None = None,
    ) -> None:
        key = (normalize_compact_symbol(symbol) or symbol.strip().upper(), str(timeframe), int(limit))
        now = time.monotonic() if now_mono is None else float(now_mono)
        copied = [dict(b) for b in bars]
        with self._lock:
            self._store[key] = (now, copied)

    def invalidate(self, symbol: str | None = None) -> None:
        with self._lock:
            if symbol is None:
                self._store.clear()
                return
            sym = normalize_compact_symbol(symbol) or symbol.strip().upper()
            for k in [k for k in self._store if k[0] == sym]:
                self._store.pop(k, None)


class OiRamHistoryBuffer:
    """Thread-safe RAM-only Open Interest history ring buffer (deque(maxlen=360) per symbol, 0 SSD writes)."""

    def __init__(self, *, maxlen: int = 360, warm_ttl_sec: float = 300.0) -> None:
        self.maxlen = max(16, int(maxlen))
        self.warm_ttl_sec = max(0.0, float(warm_ttl_sec))
        self._buffers: dict[str, deque[tuple[int, float]]] = {}
        self._warm_ts: dict[str, float] = {}
        self._lock = threading.Lock()

    def record(self, symbol: str, ts_ms: int | float, oi_value: float) -> None:
        sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
        if not sym or oi_value is None or float(oi_value) <= 0:
            return
        t_int = int(float(ts_ms))
        v_flt = float(oi_value)
        with self._lock:
            buf = self._buffers.get(sym)
            if buf is None:
                buf = deque(maxlen=self.maxlen)
                self._buffers[sym] = buf
            if buf and buf[-1][0] == t_int:
                buf[-1] = (t_int, v_flt)
            elif not buf or t_int > buf[-1][0]:
                buf.append((t_int, v_flt))
            else:
                merged = {ts: val for ts, val in buf}
                merged[t_int] = v_flt
                sorted_items = sorted(merged.items())[-self.maxlen :]
                buf.clear()
                buf.extend(sorted_items)

    def record_many(self, symbol: str, points: Sequence[tuple[int | float, float]]) -> None:
        for ts_ms, oi_val in points:
            self.record(symbol, ts_ms, oi_val)

    def get_history(self, symbol: str) -> list[tuple[int, float]]:
        sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
        with self._lock:
            buf = self._buffers.get(sym)
            return list(buf) if buf is not None else []

    def maybe_warm_from_client(
        self,
        client: Any,
        symbol: str,
        *,
        timeframe: str = "15m",
        limit: int = 120,
        rate_limiter: BingXRestRateLimiter | None = None,
        stats: ApiBudgetStats | None = None,
        now_mono: float | None = None,
    ) -> int:
        """Fail-soft 1-shot warm-start from fetch_open_interest_history when supported."""
        sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
        fn = getattr(client, "fetch_open_interest_history", None)
        if not callable(fn):
            return 0
        has_map = getattr(client, "has", None)
        if isinstance(has_map, Mapping) and not has_map.get("fetchOpenInterestHistory", False):
            return 0

        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            existing = self._buffers.get(sym)
            if existing is not None and len(existing) >= 12:
                return 0
            last_w = self._warm_ts.get(sym)
            if last_w is not None and (now - last_w) < self.warm_ttl_sec:
                return 0
            self._warm_ts[sym] = now

        ccxt_sym = to_ccxt_swap_symbol(sym)
        try:
            raw = _exec_rest_call(
                client,
                fn,
                ccxt_sym,
                timeframe,
                None,
                limit,
                rate_limiter=rate_limiter,
                stats=stats,
            )
        except Exception:
            return 0
        if not isinstance(raw, (list, tuple)):
            return 0
        parsed_pts: list[tuple[int, float]] = []
        for item in raw:
            if isinstance(item, Mapping):
                ts_cand = item.get("timestamp") or (item.get("info") or {}).get("timestamp") or (item.get("info") or {}).get("time")
                oi_cand = (
                    item.get("openInterestAmount")
                    if item.get("openInterestAmount") is not None
                    else (
                        item.get("openInterestValue")
                        if item.get("openInterestValue") is not None
                        else (item.get("info") or {}).get("openInterest")
                    )
                )
                ts_f = _opt_float(ts_cand)
                oi_f = _opt_float(oi_cand)
                if ts_f is not None and ts_f > 0 and oi_f is not None and oi_f > 0:
                    parsed_pts.append((int(ts_f), float(oi_f)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                ts_f = _opt_float(item[0])
                oi_f = _opt_float(item[1])
                if ts_f is not None and ts_f > 0 and oi_f is not None and oi_f > 0:
                    parsed_pts.append((int(ts_f), float(oi_f)))
        if parsed_pts:
            self.record_many(sym, parsed_pts)
            return 1
        return 0


GLOBAL_OI_RAM_BUFFER = OiRamHistoryBuffer()


CANONICAL_7_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)

_VST_STATUS_CACHE: dict[int, tuple[Any, float, tuple[str, ...], dict[str, Any]]] = {}
_VST_STATUS_CACHE_LOCK = threading.RLock()
_VST_POS_ORD_CACHE_LOCK = threading.Lock()
_VST_POS_ORD_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
_VST_WATCHER_BBO_LOCK = threading.Lock()
_VST_WATCHER_BBO_CACHE: dict[tuple[int, str], tuple[Any, float, dict[str, Any]]] = {}


def invalidate_vst_status_cache(client: Any | None = None) -> None:
    """Invalidate RAM positions/orders and watcher BBO snapshot caches on order mutation."""
    with _VST_STATUS_CACHE_LOCK:
        if client is None:
            _VST_STATUS_CACHE.clear()
        else:
            _VST_STATUS_CACHE.pop(id(client), None)
    with _VST_POS_ORD_CACHE_LOCK:
        if client is None:
            _VST_POS_ORD_CACHE.clear()
        else:
            _VST_POS_ORD_CACHE.pop(id(client), None)
    with _VST_WATCHER_BBO_LOCK:
        if client is None:
            _VST_WATCHER_BBO_CACHE.clear()
        else:
            cid = id(client)
            for key in [k for k in _VST_WATCHER_BBO_CACHE if k[0] == cid]:
                _VST_WATCHER_BBO_CACHE.pop(key, None)


def extract_instrument_specs(client_or_markets: Any) -> dict[str, tuple[Decimal, Decimal]]:
    """Extract (tick_size, qty_step) Decimal steps from a CCXT client or markets dict.

    Supports both ``ccxt.TICK_SIZE`` (4) and ``ccxt.DECIMAL_PLACES`` (2) without
    issuing network calls when ``markets`` is already populated.
    """
    from quantum_edge_core.execution.market_context_serializer import DEFAULT_INSTRUMENT_SPECS

    specs: dict[str, tuple[Decimal, Decimal]] = dict(DEFAULT_INSTRUMENT_SPECS)
    specs.setdefault("AAVEUSDT", (Decimal("0.01"), Decimal("0.01")))
    if isinstance(client_or_markets, Mapping):
        markets: Any = client_or_markets
        precision_mode: Any = ccxt.TICK_SIZE
    else:
        raw_markets = getattr(client_or_markets, "markets", None)
        markets = raw_markets if isinstance(raw_markets, Mapping) else {}
        precision_mode = getattr(client_or_markets, "precisionMode", ccxt.TICK_SIZE)

    try:
        is_tick_mode = int(precision_mode) == int(ccxt.TICK_SIZE)
    except (TypeError, ValueError):
        is_tick_mode = True
    for m in markets.values():
        if not isinstance(m, Mapping):
            continue
        raw_sym = normalize_compact_symbol(str(m.get("symbol") or m.get("id") or ""))
        prec = m.get("precision") or {}
        p_raw, a_raw = prec.get("price"), prec.get("amount")
        if raw_sym and p_raw is not None and a_raw is not None:
            if is_tick_mode:
                specs[raw_sym] = (Decimal(str(p_raw)), Decimal(str(a_raw)))
            else:
                specs[raw_sym] = (
                    Decimal("10") ** (-int(p_raw)),
                    Decimal("10") ** (-int(a_raw)),
                )
    return specs


def create_bingx_vst_client(*, load_env: bool = True) -> ccxt.bingx:
    """Create a synchronous CCXT BingX swap client strictly locked to VST sandbox mode.

    Loads credentials from environment / local .env without logging or exposing secret values.
    """
    if load_env:
        load_dotenv()

    if str(os.getenv("REAL_TRADING", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise RuntimeError(
            "REAL_TRADING is prohibited in create_bingx_vst_client(); only BingX VST sandbox is permitted."
        )

    api_key = (
        os.getenv("BINGX_TESTNET_API_KEY")
        or os.getenv("BINGX_DEMO_API_KEY")
        or os.getenv("BINGX_API_KEY")
        or ""
    )
    api_secret = (
        os.getenv("BINGX_TESTNET_SECRET")
        or os.getenv("BINGX_DEMO_API_SECRET")
        or os.getenv("BINGX_SECRET")
        or ""
    )

    client = ccxt.bingx(
        {
            "apiKey": api_key,
            "secret": api_secret,
            "options": {
                "defaultType": "swap",
                "warnOnFetchOpenOrdersWithoutSymbol": False,
            },
            "enableRateLimit": True,
            "timeout": 30000,
        }
    )
    client.set_sandbox_mode(True)
    client._qe_sandbox_verified = True
    return client


def is_vst_sandbox_client(client: Any) -> bool:
    """Verify that the exchange client is strictly locked to BingX VST sandbox and REAL_TRADING is off."""
    if str(os.getenv("REAL_TRADING", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    if getattr(client, "_qe_sandbox_verified", False) is True:
        return True
    urls = getattr(client, "urls", None)
    if isinstance(urls, dict):
        api_urls = urls.get("api")
        if "open-api-vst" in str(api_urls):
            return True
    return False


_HARMLESS_MARGIN_LEV_FRAGMENTS: tuple[str, ...] = (
    "no need to change",
    "already",
    "not modified",
    "same",
)


def _is_harmless_setup_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(frag in msg for frag in _HARMLESS_MARGIN_LEV_FRAGMENTS)


_margin_mode_lock = threading.Lock()


def ensure_vst_margin_mode(client: Any, symbol: str, margin_mode: Literal["ISOLATED", "CROSS"] = "ISOLATED") -> dict[str, Any]:
    if margin_mode not in ("CROSS", "ISOLATED"):
        raise ValueError("Unsupported margin mode")
    if os.getenv("REAL_TRADING", "false").lower() not in ("false", "0", "no", "off"):
        raise RuntimeError("Demo margin setup requires REAL_TRADING=false")
    if isinstance(client, ccxt.Exchange) and not is_vst_sandbox_client(client):
        raise RuntimeError("Margin setup requires BingX VST")
    symbol = to_ccxt_swap_symbol(symbol)
    with _margin_mode_lock:
        cache = getattr(client, "_qe_margin_modes", {})
        status = "cached"
        if cache.get(symbol) != margin_mode:
            try:
                client.set_margin_mode("CROSSED" if margin_mode == "CROSS" else "ISOLATED", symbol)
                status = "applied"
            except Exception as exc:
                message = str(exc).lower()
                already = "already crossed" if margin_mode == "CROSS" else "already isolated"
                if not any(term in message for term in ("margin type not modified", "no need to change", already)):
                    raise
                status = "already_set"
            cache[symbol] = margin_mode
            client._qe_margin_modes = cache
        return {"margin_mode": margin_mode, "status": status}


def ensure_isolated_margin_and_leverage(
    client: Any,
    *,
    symbol: str,
    leverage: int,
    position_side: str,
    require_isolated: bool = True,
    margin_mode: Literal["ISOLATED", "CROSS"] = "ISOLATED",
) -> dict[str, Any]:
    """Ensure ISOLATED margin mode and target leverage on BingX VST before opening a trade.

    Fail-safe on paper/offline clients that do not implement set_margin_mode / set_leverage.
    Enforces VST sandbox check for real ccxt.Exchange clients.
    """
    if str(os.getenv("REAL_TRADING", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise RuntimeError(
            "REAL_TRADING is prohibited in ensure_isolated_margin_and_leverage()."
        )

    set_mm = getattr(client, "set_margin_mode", None)
    set_lev = getattr(client, "set_leverage", None)
    if not callable(set_mm) and not callable(set_lev):
        return {"applied": False, "reason": "client_unsupported"}

    if isinstance(client, ccxt.Exchange) and not is_vst_sandbox_client(client):
        raise RuntimeError(
            "Refusing to set margin mode / leverage: ccxt client is not verified in VST sandbox mode."
        )

    ccxt_sym = to_ccxt_swap_symbol(symbol)
    side_upper = position_side.strip().upper()
    mm_status = "skipped"
    lev_status = "skipped"

    if margin_mode == "CROSS" or (require_isolated and callable(set_mm)):
        mm_status = ensure_vst_margin_mode(client, symbol, margin_mode)["status"]

    if callable(set_lev):
        target_lev = int(leverage)
        with _margin_mode_lock:
            raw_lev_cache = getattr(client, "_qe_leverages", None)
            lev_cache = raw_lev_cache if isinstance(raw_lev_cache, dict) else {}
            cached_lev = lev_cache.get((ccxt_sym, side_upper))
        if cached_lev == target_lev:
            lev_status = "cached"
        else:
            try:
                set_lev(target_lev, ccxt_sym, params={"side": side_upper})
                lev_status = "applied"
            except Exception as exc:
                if _is_harmless_setup_error(exc):
                    lev_status = "already_set"
                else:
                    raise RuntimeError(
                        f"set_leverage({target_lev}, {ccxt_sym}, side={side_upper}) failed: {exc}"
                    ) from exc
            with _margin_mode_lock:
                raw_lev_cache = getattr(client, "_qe_leverages", None)
                lev_cache = raw_lev_cache if isinstance(raw_lev_cache, dict) else {}
                lev_cache[(ccxt_sym, side_upper)] = target_lev
                try:
                    client._qe_leverages = lev_cache
                except Exception:
                    pass

    return {
        "applied": True,
        "symbol": normalize_compact_symbol(ccxt_sym) or symbol.upper(),
        "ccxt_symbol": ccxt_sym,
        "margin_mode": mm_status,
        "leverage": int(leverage),
        "leverage_status": lev_status,
        "position_side": side_upper,
    }


_PROTECTIVE_ORDER_TYPES: frozenset[str] = frozenset(
    {"STOP_MARKET", "TAKE_PROFIT_MARKET", "STOP", "TAKE_PROFIT", "TRAILING_STOP_MARKET"}
)


def _is_protective_order(order: Mapping[str, Any]) -> bool:
    """Identify exchange-side protective orders (reduceOnly or STOP*/TAKE_PROFIT*)."""
    info = order.get("info") if isinstance(order.get("info"), Mapping) else {}
    ro_raw = order.get("reduceOnly")
    if ro_raw is None:
        ro_raw = info.get("reduceOnly")
    if isinstance(ro_raw, str):
        if ro_raw.strip().lower() in {"true", "1", "yes"}:
            return True
    elif bool(ro_raw):
        return True
    for cand in (order.get("rawType"), info.get("type"), info.get("rawType"), order.get("type")):
        if cand is not None and str(cand).strip().upper() in _PROTECTIVE_ORDER_TYPES:
            return True
    return False


def cancel_vst_open_orders(
    client: Any,
    symbol: str | None = None,
    *,
    entry_only: bool = True,
) -> dict[str, Any]:
    """Safely cancel open orders on BingX VST sandbox for a symbol (or ALL symbols).

    When ``entry_only=True`` (default), exchange-side protective SL/TP and reduceOnly
    orders are strictly preserved so open positions are never left naked.
    """
    if not is_vst_sandbox_client(client):
        raise RuntimeError(
            "Refusing to cancel orders: client is not verified in BingX VST sandbox mode or REAL_TRADING is enabled."
        )

    compact_sym = normalize_compact_symbol(symbol) if (symbol and symbol.upper() != "ALL") else "ALL"
    if compact_sym != "ALL":
        ccxt_sym = to_ccxt_swap_symbol(compact_sym)
        open_orders = list(_exec_rest_call(client, client.fetch_open_orders, ccxt_sym) or [])
    else:
        status_info = fetch_vst_status(client)
        open_orders = [
            {
                **o,
                "id": o["id"],
                "symbol": o.get("ccxt_symbol") or to_ccxt_swap_symbol(str(o["symbol"])),
            }
            for o in status_info.get("open_orders", [])
            if o.get("id")
        ]

    cancelled_ids: list[str] = []
    skipped_protective_ids: list[str] = []
    errors: list[dict[str, str]] = []
    for o in open_orders:
        oid = str(o.get("id") or "")
        ord_sym = o.get("symbol") or (to_ccxt_swap_symbol(compact_sym) if compact_sym != "ALL" else "")
        if not oid or not ord_sym:
            continue
        if entry_only and _is_protective_order(o):
            skipped_protective_ids.append(oid)
            continue
        try:
            _exec_rest_call(client, client.cancel_order, oid, ord_sym)
            cancelled_ids.append(oid)
        except Exception as exc:
            errors.append({"order_id": oid, "symbol": str(ord_sym), "error": str(exc)})

    invalidate_vst_status_cache(client)
    return {
        "sandbox": True,
        "symbol": compact_sym,
        "entry_only": bool(entry_only),
        "found_open_orders": len(open_orders),
        "skipped_protective_count": len(skipped_protective_ids),
        "skipped_protective_order_ids": skipped_protective_ids,
        "cancelled_count": len(cancelled_ids),
        "cancelled_order_ids": cancelled_ids,
        "errors": errors,
    }


def cancel_vst_order_by_id(
    client: Any,
    symbol: str,
    order_id: str,
    *,
    rate_limiter: BingXRestRateLimiter | None = None,
    stats: ApiBudgetStats | None = None,
) -> dict[str, Any]:
    """Safely cancel a single open order by id on BingX VST sandbox (fail-soft on already gone)."""
    if not is_vst_sandbox_client(client):
        raise RuntimeError(
            "Refusing to cancel order: client is not verified in BingX VST sandbox mode or REAL_TRADING is enabled."
        )
    compact_sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    ccxt_sym = to_ccxt_swap_symbol(compact_sym)
    oid = str(order_id).strip()
    if not oid:
        return {"sandbox": True, "symbol": compact_sym, "order_id": oid, "cancelled": False, "error": "empty_order_id"}
    try:
        _exec_rest_call(
            client,
            client.cancel_order,
            oid,
            ccxt_sym,
            rate_limiter=rate_limiter,
            stats=stats,
        )
        cancelled = True
        err = None
    except Exception as exc:
        cancelled = False
        err = str(exc)
        _vst_logger.warning("cancel_vst_order_by_id(%s, %s) failed soft: %s", compact_sym, oid, exc)
    invalidate_vst_status_cache(client)
    return {
        "sandbox": True,
        "symbol": compact_sym,
        "ccxt_symbol": ccxt_sym,
        "order_id": oid,
        "cancelled": cancelled,
        "error": err,
    }


def _fetch_raw_positions_and_orders(
    client: Any,
    *,
    fallback_symbols: Sequence[str] = CANONICAL_7_SYMBOLS,
    rate_limiter: BingXRestRateLimiter | None = None,
    stats: ApiBudgetStats | None = None,
) -> dict[str, Any]:
    provider_gets = 0
    # BingX filtered position requests can hide SHORT legs; always fetch unfiltered.
    positions_raw = _exec_rest_call(
        client, client.fetch_positions, rate_limiter=rate_limiter, stats=stats
    )
    provider_gets += 1
    active_positions: list[dict[str, Any]] = []
    pos_symbols: set[str] = set()
    for p in positions_raw or []:
        contracts = _opt_float(p.get("contracts"))
        if contracts is None and isinstance(p.get("info"), dict):
            contracts = _opt_float(
                p["info"].get("positionAmt") or p["info"].get("availableAmt")
            )
        if contracts is not None and abs(contracts) > 0:
            compact_sym = normalize_compact_symbol(p.get("symbol"))
            if compact_sym:
                pos_symbols.add(compact_sym)
            info = p.get("info") if isinstance(p.get("info"), dict) else {}
            active_positions.append(
                {
                    "symbol": compact_sym or p.get("symbol"),
                    "ccxt_symbol": p.get("symbol"),
                    "side": p.get("side"),
                    "positionSide": info.get("positionSide")
                    or (str(p.get("side") or "").upper() or None),
                    "contracts": abs(contracts),
                    "entry_price": _opt_float(p.get("entryPrice")),
                    "mark_price": _opt_float(p.get("markPrice")),
                    "unrealized_pnl": _opt_float(p.get("unrealizedPnl")),
                    "leverage": _opt_float(p.get("leverage")),
                    "liquidation_price": _opt_float(p.get("liquidationPrice")),
                    "margin_mode": p.get("marginMode"),
                }
            )

    open_orders_raw: list[dict[str, Any]] = []
    status_complete = True
    try:
        open_orders_raw = list(
            _exec_rest_call(
                client, client.fetch_open_orders, rate_limiter=rate_limiter, stats=stats
            )
            or []
        )
        provider_gets += 1
    except Exception:
        seen_ids: set[str] = set()
        scan_syms = set(fallback_symbols) | pos_symbols
        for sym in sorted(scan_syms):
            try:
                per_sym = (
                    _exec_rest_call(
                        client,
                        client.fetch_open_orders,
                        to_ccxt_swap_symbol(sym),
                        rate_limiter=rate_limiter,
                        stats=stats,
                    )
                    or []
                )
                provider_gets += 1
                for o in per_sym:
                    oid = str(o.get("id") or "")
                    if oid not in seen_ids:
                        seen_ids.add(oid)
                        open_orders_raw.append(o)
            except Exception:
                status_complete = False
                continue

    open_orders: list[dict[str, Any]] = []
    order_symbols: set[str] = set()
    for o in open_orders_raw:
        compact_sym = normalize_compact_symbol(o.get("symbol"))
        if compact_sym:
            order_symbols.add(compact_sym)
        info = o.get("info") if isinstance(o.get("info"), dict) else {}
        trigger_price = None
        for candidate in (
            o.get("stopPrice"),
            o.get("triggerPrice"),
            o.get("stopLossPrice"),
            o.get("takeProfitPrice"),
            info.get("stopPrice"),
            info.get("StopPrice"),
            info.get("triggerPrice"),
            info.get("stopLossPrice"),
            o.get("price"),
            info.get("price"),
        ):
            parsed = _opt_float(candidate)
            if parsed is not None and parsed > 0:
                trigger_price = parsed
                break

        open_orders.append(
            {
                "id": str(o.get("id")) if o.get("id") is not None else None,
                "clientOrderId": (
                    o.get("clientOrderId")
                    or info.get("clientOrderId")
                    or info.get("clientOrderID")
                ),
                "symbol": compact_sym or o.get("symbol"),
                "ccxt_symbol": o.get("symbol"),
                "type": o.get("type"),
                "rawType": info.get("type") or info.get("rawType") or o.get("type"),
                "workingType": info.get("workingType"),
                "side": o.get("side"),
                "positionSide": o.get("positionSide") or info.get("positionSide"),
                "reduceOnly": o.get("reduceOnly") if o.get("reduceOnly") is not None else info.get("reduceOnly"),
                "price": _opt_float(o.get("price")),
                "triggerPrice": trigger_price,
                "stopPrice": trigger_price,
                "amount": _opt_float(o.get("amount")),
                "filled": _opt_float(o.get("filled")),
                "status": o.get("status"),
                "timestamp": o.get("timestamp"),
            }
        )

    snap = {
        "status_complete": status_complete,
        "open_positions_count": len(active_positions),
        "open_positions_symbols": sorted(pos_symbols),
        "open_positions": active_positions,
        "open_orders_count": len(open_orders),
        "open_orders_symbols": sorted(order_symbols),
        "open_orders": open_orders,
        "provider_gets": provider_gets,
    }
    with _VST_POS_ORD_CACHE_LOCK:
        _VST_POS_ORD_CACHE[id(client)] = (time.monotonic(), snap)
    return snap


def fetch_vst_positions_and_orders(
    client: Any,
    *,
    fallback_symbols: Sequence[str] = CANONICAL_7_SYMBOLS,
    allowed_symbols: Sequence[str] | None = None,
    cache_ttl_sec: float = 3.0,
    rate_limiter: BingXRestRateLimiter | None = None,
    stats: ApiBudgetStats | None = None,
) -> dict[str, Any]:
    """Lightweight positions + open_orders fetch (skips fetch_balance, uses thread-safe RAM TTL cache)."""
    target_stats = stats or GLOBAL_API_BUDGET_STATS
    base_snap: dict[str, Any] | None = None
    from_cache = False
    if cache_ttl_sec > 0:
        now = time.monotonic()
        with _VST_POS_ORD_CACHE_LOCK:
            cached = _VST_POS_ORD_CACHE.get(id(client))
            if cached is not None and (now - cached[0]) <= float(cache_ttl_sec):
                base_snap = cached[1]
                from_cache = True
    if base_snap is not None:
        target_stats.inc_cache_hit(1)
        pos_list = [dict(p) for p in base_snap["open_positions"]]
        ord_list = [dict(o) for o in base_snap["open_orders"]]
        p_gets = 0
    else:
        fresh = _fetch_raw_positions_and_orders(
            client,
            fallback_symbols=fallback_symbols,
            rate_limiter=rate_limiter,
            stats=target_stats,
        )
        pos_list = [dict(p) for p in fresh["open_positions"]]
        ord_list = [dict(o) for o in fresh["open_orders"]]
        p_gets = int(fresh["provider_gets"])

    if allowed_symbols is not None:
        allowed_set = {
            normalize_compact_symbol(str(s)) or str(s).strip().upper()
            for s in allowed_symbols
            if str(s).strip()
        }
        pos_list = [
            p
            for p in pos_list
            if (normalize_compact_symbol(str(p.get("symbol") or "")) or str(p.get("symbol") or "").upper())
            in allowed_set
        ]
        ord_list = [
            o
            for o in ord_list
            if (normalize_compact_symbol(str(o.get("symbol") or "")) or str(o.get("symbol") or "").upper())
            in allowed_set
        ]

    return {
        "sandbox": True,
        "from_cache": from_cache,
        "open_positions_count": len(pos_list),
        "open_positions_symbols": sorted({str(p.get("symbol") or "") for p in pos_list if p.get("symbol")}),
        "open_positions": pos_list,
        "open_orders_count": len(ord_list),
        "open_orders_symbols": sorted({str(o.get("symbol") or "") for o in ord_list if o.get("symbol")}),
        "open_orders": ord_list,
        "provider_gets": p_gets,
    }


def fetch_vst_status(
    client: Any,
    *,
    fallback_symbols: Sequence[str] = CANONICAL_7_SYMBOLS,
    rate_limiter: BingXRestRateLimiter | None = None,
    stats: ApiBudgetStats | None = None,
    cache_ttl_sec: float = 0.0,
) -> dict[str, Any]:
    """Read-only fetch of VST balance, active positions, and open orders on BingX sandbox."""
    scope = tuple(sorted(fallback_symbols))
    if cache_ttl_sec > 0:
        with _VST_STATUS_CACHE_LOCK:
            cached = _VST_STATUS_CACHE.get(id(client))
            if (
                cached
                and cached[0] is client
                and cached[2] == scope
                and time.monotonic() - cached[1] <= cache_ttl_sec
            ):
                (stats or DEFAULT_BINGX_RATE_LIMITER.stats).inc_cache_hit()
                return dict(cached[3])

    # Perform REST calls outside _VST_STATUS_CACHE_LOCK so concurrent callers never block up to 30s
    balance_raw = _exec_rest_call(
        client, client.fetch_balance, rate_limiter=rate_limiter, stats=stats
    )
    vst_bucket = (
        balance_raw.get("VST")
        if isinstance(balance_raw, dict) and isinstance(balance_raw.get("VST"), dict)
        else (balance_raw.get("USDT", {}) if isinstance(balance_raw, dict) else {})
    )
    free_vst = _opt_float(vst_bucket.get("free"))
    total_vst = _opt_float(vst_bucket.get("total"))
    used_vst = _opt_float(vst_bucket.get("used"))
    balance_rows = (balance_raw.get("info") or {}).get("data") if isinstance(balance_raw, dict) else None
    equity_vst = None
    if isinstance(balance_rows, list):
        equity_vst = next(
            (
                _opt_float(row["equity"])
                for row in balance_rows
                if isinstance(row, dict)
                and row.get("asset") in ("VST", "USDT")
                and row.get("equity") is not None
            ),
            None,
        )

    po = _fetch_raw_positions_and_orders(
        client,
        fallback_symbols=fallback_symbols,
        rate_limiter=rate_limiter,
        stats=stats,
    )
    result = {
        "sandbox": True,
        "status_complete": po.get("status_complete", True),
        "balance_vst": {
            "free": free_vst,
            "total": total_vst,
            **({"equity": equity_vst} if equity_vst is not None else {}),
            "used": used_vst,
        },
        "open_positions_count": po["open_positions_count"],
        "open_positions_symbols": po["open_positions_symbols"],
        "open_positions": po["open_positions"],
        "open_orders_count": po["open_orders_count"],
        "open_orders_symbols": po["open_orders_symbols"],
        "open_orders": po["open_orders"],
        "provider_gets": 1 + int(po["provider_gets"]),
    }

    with _VST_STATUS_CACHE_LOCK:
        _VST_STATUS_CACHE[id(client)] = (client, time.monotonic(), scope, result)
    return result


def apply_ws_signal_preserving_vst_spread(
    *,
    market_snapshot: Mapping[str, Any],
    ws_snap: Mapping[str, Any] | None,
    target_stats: ApiBudgetStats | None = None,
) -> dict[str, Any]:
    """Attach fresh WS signal price and count ws_updates while preserving VST bid/ask/spread when cross-venue."""
    out = dict(market_snapshot)
    if not isinstance(ws_snap, Mapping):
        return out
    ws_bids = ws_snap.get("bids") or []
    ws_asks = ws_snap.get("asks") or []
    ws_bid = _opt_float(ws_snap.get("bid"))
    if (ws_bid is None or ws_bid <= 0) and ws_bids:
        ws_bid = _opt_float(ws_bids[0][0])
    ws_ask = _opt_float(ws_snap.get("ask"))
    if (ws_ask is None or ws_ask <= 0) and ws_asks:
        ws_ask = _opt_float(ws_asks[0][0])
    ws_last = _opt_float(ws_snap.get("last_price"))
    if ws_last is None or ws_last <= 0:
        if ws_bid and ws_ask:
            ws_last = (ws_bid + ws_ask) / 2.0
        else:
            ws_last = ws_bid or ws_ask
    if ws_last is None or ws_last <= 0:
        return out

    stats = target_stats or GLOBAL_API_BUDGET_STATS
    stats.inc_ws_update(1)
    out["signal_ws_price"] = float(ws_last)
    ws_age = _opt_float(ws_snap.get("age_sec"))
    if ws_age is not None:
        out["signal_ws_age_sec"] = float(ws_age)
    if isinstance(ws_snap.get("orderflow"), Mapping):
        out["orderflow"] = dict(ws_snap["orderflow"])
    if isinstance(ws_snap.get("recent_books"), list) and ws_snap["recent_books"]:
        out["recent_books"] = list(ws_snap["recent_books"])

    if bool(ws_snap.get("spread_override_allowed", False)):
        eff_bid = ws_bid if (ws_bid is not None and ws_bid > 0) else float(ws_last)
        eff_ask = ws_ask if (ws_ask is not None and ws_ask > 0) else float(ws_last)
        mid = (eff_bid + eff_ask) / 2.0 if (eff_bid > 0 and eff_ask > 0) else float(ws_last)
        eff_spread = _opt_float(ws_snap.get("spread_bps"))
        if eff_spread is None:
            eff_spread = (
                round(((eff_ask - eff_bid) / mid) * 10_000.0, 4)
                if (mid > 0 and eff_ask >= eff_bid)
                else 0.0
            )
        out["bid"] = eff_bid
        out["ask"] = eff_ask
        out["last_price"] = float(ws_last)
        out["spread_bps"] = float(eff_spread)
        out["source"] = "hub_ws_ram"
    return out


def fetch_full_vst_context(
    client: Any,
    symbol: str,
    risk_config: RiskConfig | None = None,
    timeframes: Sequence[str] = ("5m", "15m", "1h", "4h", "1d"),
    ohlcv_limit: int = 100,
    orderbook_limit: int = 50,
    include_analytics: bool = True,
    *,
    history_bars_for_ml: int = 300,
    oi_buffer: OiRamHistoryBuffer | None = None,
    btc_ohlcv_15m: Sequence[Any] | None = None,
    ohlcv_cache: OhlcvRamTtlCache | None = None,
    market_bridge: Any | None = None,
    shared_vst_status: Mapping[str, Any] | None = None,
    rate_limiter: BingXRestRateLimiter | None = None,
    api_stats: ApiBudgetStats | None = None,
) -> FullMarketContext:
    """Fetch uncompressed multi-TF market, orderbook, derivatives, and VST account context."""
    target_stats = api_stats or GLOBAL_API_BUDGET_STATS
    effective_risk = risk_config or RiskConfig()
    compact_symbol = normalize_compact_symbol(symbol) or symbol.upper()
    ccxt_symbol = to_ccxt_swap_symbol(compact_symbol)
    provider_gets = 0
    snapshot_source = "bingx_vst_sandbox"

    ws_snap = (
        market_bridge.get_fresh_snapshot(compact_symbol)
        if (market_bridge is not None and hasattr(market_bridge, "get_fresh_snapshot"))
        else None
    )
    ws_spread_override_ok = (
        bool(ws_snap.get("spread_override_allowed", True))
        if isinstance(ws_snap, Mapping)
        else False
    )
    if (
        isinstance(ws_snap, Mapping)
        and ws_spread_override_ok
        and ws_snap.get("bids")
        and ws_snap.get("asks")
        and float(ws_snap.get("last_price") or 0.0) > 0
    ):
        target_stats.inc_ws_update(1)
        snapshot_source = "hub_ws_ram"
        bids = [[float(lvl[0]), float(lvl[1])] for lvl in (ws_snap.get("bids") or [])[:orderbook_limit]]
        asks = [[float(lvl[0]), float(lvl[1])] for lvl in (ws_snap.get("asks") or [])[:orderbook_limit]]
        last_price = float(ws_snap["last_price"])
        bid_val = float(ws_snap.get("bid") or (bids[0][0] if bids else last_price))
        ask_val = float(ws_snap.get("ask") or (asks[0][0] if asks else last_price))
        mid_val = (bid_val + ask_val) / 2.0 if (bid_val > 0 and ask_val > 0) else last_price
        spread_bps = (
            float(ws_snap["spread_bps"])
            if ws_snap.get("spread_bps") is not None
            else (
                round(((ask_val - bid_val) / mid_val) * 10_000.0, 4)
                if (mid_val and mid_val > 0 and ask_val >= bid_val)
                else 0.0
            )
        )
        orderbook_raw: dict[str, Any] = {
            "bids": bids,
            "asks": asks,
            "timestamp": ws_snap.get("timestamp"),
            "datetime": None,
        }
        ticker: dict[str, Any] = {"bid": bid_val, "ask": ask_val, "last": last_price}
    else:
        orderbook_raw = _exec_rest_call(
            client,
            client.fetch_order_book,
            ccxt_symbol,
            limit=orderbook_limit,
            rate_limiter=rate_limiter,
            stats=target_stats,
        )
        provider_gets += 1
        bids = [
            [float(level[0]), float(level[1])]
            for level in (orderbook_raw.get("bids") or [])
        ]
        asks = [
            [float(level[0]), float(level[1])]
            for level in (orderbook_raw.get("asks") or [])
        ]

        ticker = _exec_rest_call(
            client,
            client.fetch_ticker,
            ccxt_symbol,
            rate_limiter=rate_limiter,
            stats=target_stats,
        )
        provider_gets += 1
        best_bid = _opt_float(ticker.get("bid"))
        if (best_bid is None or best_bid <= 0) and bids:
            best_bid = bids[0][0]
        best_ask = _opt_float(ticker.get("ask"))
        if (best_ask is None or best_ask <= 0) and asks:
            best_ask = asks[0][0]
        last_price = _opt_float(ticker.get("last"))
        if last_price is None or last_price <= 0:
            if best_bid and best_ask:
                last_price = (best_bid + best_ask) / 2.0
            else:
                last_price = best_bid or best_ask or 0.0

        bid_val = best_bid if best_bid is not None else last_price
        ask_val = best_ask if best_ask is not None else last_price
        mid_val = (bid_val + ask_val) / 2.0 if (bid_val > 0 and ask_val > 0) else last_price
        spread_bps = (
            round(((ask_val - bid_val) / mid_val) * 10_000.0, 4)
            if (mid_val and mid_val > 0 and ask_val >= bid_val)
            else 0.0
        )
        ws_signal_meta: dict[str, Any] = {}
        if isinstance(ws_snap, Mapping) and not ws_spread_override_ok:
            ws_merged = apply_ws_signal_preserving_vst_spread(
                market_snapshot={
                    "bid": bid_val,
                    "ask": ask_val,
                    "last_price": last_price,
                    "spread_bps": spread_bps,
                },
                ws_snap=ws_snap,
                target_stats=target_stats,
            )
            if "signal_ws_price" in ws_merged:
                ws_signal_meta["signal_ws_price"] = ws_merged["signal_ws_price"]
            if "signal_ws_age_sec" in ws_merged:
                ws_signal_meta["signal_ws_age_sec"] = ws_merged["signal_ws_age_sec"]

    ohlcv_by_tf: dict[str, list[dict[str, Any]]] = {}
    for tf in timeframes:
        tf_str = str(tf)
        eff_ohlcv_limit = (
            max(int(ohlcv_limit), int(history_bars_for_ml))
            if (tf_str in ("15m", "1h") and int(ohlcv_limit) >= 100 and int(history_bars_for_ml) > int(ohlcv_limit))
            else int(ohlcv_limit)
        )
        cached_bars = (
            ohlcv_cache.get(compact_symbol, tf_str, eff_ohlcv_limit)
            if ohlcv_cache is not None
            else None
        )
        if cached_bars is not None:
            target_stats.inc_cache_hit(1)
            ohlcv_by_tf[tf_str] = cached_bars
            continue
        raw_bars = (
            _exec_rest_call(
                client,
                client.fetch_ohlcv,
                ccxt_symbol,
                timeframe=tf_str,
                limit=eff_ohlcv_limit,
                rate_limiter=rate_limiter,
                stats=target_stats,
            )
            or []
        )
        provider_gets += 1
        parsed_bars = [
            {
                "ts": int(bar[0]),
                "open": float(bar[1]),
                "high": float(bar[2]),
                "low": float(bar[3]),
                "close": float(bar[4]),
                "volume": float(bar[5]),
            }
            for bar in raw_bars
        ]
        ohlcv_by_tf[tf_str] = parsed_bars
        if ohlcv_cache is not None and parsed_bars:
            ohlcv_cache.put(compact_symbol, tf_str, eff_ohlcv_limit, parsed_bars)

    derivatives: dict[str, Any] = {
        "funding_rate": None,
        "next_funding_time": None,
        "open_interest": None,
        "mark_price": None,
        "index_price": None,
        "long_short_ratio": None,
    }
    ws_derivs: Mapping[str, Any] = {}
    if isinstance(ws_snap, Mapping):
        cand_d = ws_snap.get("derivs") or ws_snap.get("derivatives")
        if isinstance(cand_d, Mapping) and cand_d:
            ws_derivs = cand_d

    shm_has_funding = False
    if ws_derivs:
        fr_shm = _opt_float(ws_derivs.get("funding_rate", ws_derivs.get("fundingRate")))
        mp_shm = _opt_float(ws_derivs.get("mark_price", ws_derivs.get("markPrice")))
        ip_shm = _opt_float(ws_derivs.get("index_price", ws_derivs.get("indexPrice")))
        nft_shm = ws_derivs.get("next_funding_time", ws_derivs.get("nextFundingTime"))
        if fr_shm is not None:
            derivatives["funding_rate"] = fr_shm
            derivatives["next_funding_time"] = nft_shm
            if mp_shm is not None:
                derivatives["mark_price"] = mp_shm
            if ip_shm is not None:
                derivatives["index_price"] = ip_shm
            shm_has_funding = True
            target_stats.inc_cache_hit(1)

    if not shm_has_funding and hasattr(client, "fetch_funding_rate"):
        try:
            fr = _exec_rest_call(
                client,
                client.fetch_funding_rate,
                ccxt_symbol,
                rate_limiter=rate_limiter,
                stats=target_stats,
            )
            provider_gets += 1
            if isinstance(fr, dict):
                fr_info = fr.get("info") if isinstance(fr.get("info"), dict) else {}
                derivatives["funding_rate"] = _opt_float(fr.get("fundingRate"))
                derivatives["next_funding_time"] = (
                    fr.get("fundingTimestamp")
                    or fr.get("fundingDatetime")
                    or fr_info.get("nextFundingTime")
                )
                derivatives["mark_price"] = _opt_float(
                    fr.get("markPrice") if fr.get("markPrice") is not None else fr_info.get("markPrice")
                )
                derivatives["index_price"] = _opt_float(
                    fr.get("indexPrice") if fr.get("indexPrice") is not None else fr_info.get("indexPrice")
                )
        except Exception:
            pass

    shm_has_oi = False
    if ws_derivs:
        oi_shm = _opt_float(
            ws_derivs.get(
                "open_interest",
                ws_derivs.get("openInterestAmount", ws_derivs.get("openInterest")),
            )
        )
        if oi_shm is not None and oi_shm > 0:
            derivatives["open_interest"] = oi_shm
            oi_ts_ms = int(
                _opt_float(ws_derivs.get("timestamp") or (ws_snap.get("timestamp") if isinstance(ws_snap, Mapping) else None))
                or (time.time() * 1000.0)
            )
            target_oi_buf = oi_buffer if oi_buffer is not None else GLOBAL_OI_RAM_BUFFER
            target_oi_buf.record(compact_symbol, oi_ts_ms, float(oi_shm))
            derivatives["oi_history"] = target_oi_buf.get_history(compact_symbol)
            shm_has_oi = True
            target_stats.inc_cache_hit(1)

    if not shm_has_oi and hasattr(client, "fetch_open_interest"):
        try:
            oi = _exec_rest_call(
                client,
                client.fetch_open_interest,
                ccxt_symbol,
                rate_limiter=rate_limiter,
                stats=target_stats,
            )
            provider_gets += 1
            if isinstance(oi, dict):
                oi_info = oi.get("info") if isinstance(oi.get("info"), dict) else {}
                oi_val = (
                    oi.get("openInterestAmount")
                    if oi.get("openInterestAmount") is not None
                    else (
                        oi.get("openInterestValue")
                        if oi.get("openInterestValue") is not None
                        else oi_info.get("openInterest")
                    )
                )
                derivatives["open_interest"] = _opt_float(oi_val)
                oi_ts_raw = oi.get("timestamp") or oi_info.get("time") or oi_info.get("timestamp")
                oi_ts_ms = int(_opt_float(oi_ts_raw) or (time.time() * 1000.0))
                if derivatives["open_interest"] is not None and derivatives["open_interest"] > 0:
                    target_oi_buf = oi_buffer if oi_buffer is not None else GLOBAL_OI_RAM_BUFFER
                    provider_gets += target_oi_buf.maybe_warm_from_client(
                        client,
                        compact_symbol,
                        timeframe="15m",
                        limit=120,
                        rate_limiter=rate_limiter,
                        stats=target_stats,
                    )
                    target_oi_buf.record(compact_symbol, oi_ts_ms, float(derivatives["open_interest"]))
                    derivatives["oi_history"] = target_oi_buf.get_history(compact_symbol)
        except Exception:
            pass

    if "oi_history" not in derivatives and oi_buffer is not None:
        hist_existing = oi_buffer.get_history(compact_symbol)
        if hist_existing:
            derivatives["oi_history"] = hist_existing

    bid_vol_10 = sum(b[1] for b in bids[:10])
    ask_vol_10 = sum(a[1] for a in asks[:10])
    imbalance_top10 = (
        round((bid_vol_10 - ask_vol_10) / (bid_vol_10 + ask_vol_10), 6)
        if (bid_vol_10 + ask_vol_10) > 0
        else 0.0
    )
    microstructure: dict[str, Any] = {
        "bid_vol_top10": round(bid_vol_10, 6),
        "ask_vol_top10": round(ask_vol_10, 6),
        "imbalance_top10": imbalance_top10,
        "bid_levels_count": len(bids),
        "ask_levels_count": len(asks),
    }

    orderbook_dict: dict[str, Any] = {
        "bids": bids,
        "asks": asks,
        "timestamp": orderbook_raw.get("timestamp"),
        "datetime": orderbook_raw.get("datetime"),
    }
    if isinstance(ws_snap, Mapping):
        if isinstance(ws_snap.get("orderflow"), Mapping):
            orderbook_dict["orderflow"] = dict(ws_snap["orderflow"])
        if isinstance(ws_snap.get("recent_books"), list) and ws_snap["recent_books"]:
            orderbook_dict["recent_books"] = list(ws_snap["recent_books"])
        elif market_bridge is not None and hasattr(market_bridge, "get_recent_orderbooks"):
            hist_books = market_bridge.get_recent_orderbooks(compact_symbol, limit=10)
            if hist_books:
                orderbook_dict["recent_books"] = hist_books
        if not ws_spread_override_ok and float(ws_snap.get("last_price") or 0.0) > 0:
            # Signal Feed vs Execution Feed isolation: count WS signal update while preserving VST spread!
            target_stats.inc_ws_update(1)

    if include_analytics:
        analytics = compute_market_analytics(
            symbol=compact_symbol,
            ohlcv_by_tf=ohlcv_by_tf,
            orderbook=orderbook_dict,
            derivatives=derivatives,
            ticker=ticker if isinstance(ticker, dict) else None,
            client=client,
            btc_ohlcv_15m=btc_ohlcv_15m,
        )
        provider_gets += int(analytics.pop("_provider_gets", 0))
        microstructure["analytics_enabled"] = True
        microstructure.update(analytics)
        lm_sec = analytics.get("liqmap") or {}
        microstructure["liq_sweep_reclaim_confirmed"] = bool(
            lm_sec.get("liq_sweep_reclaim_confirmed") is True
            or str(lm_sec.get("sweep_reclaim_signal") or "NONE") != "NONE"
        )
    else:
        microstructure["analytics_enabled"] = False

    if shared_vst_status is not None:
        status_info = dict(shared_vst_status)
    else:
        status_info = fetch_vst_status(
            client, rate_limiter=rate_limiter, stats=target_stats
        )
        provider_gets += int(status_info.get("provider_gets", 0))

    has_active_sym_exposure = any(
        (normalize_compact_symbol(str(p.get("symbol") or "")) or str(p.get("symbol") or "").upper()) == compact_symbol
        and float(p.get("contracts") or 0.0) > 0.0
        for p in (status_info.get("open_positions") or [])
    ) or any(
        (normalize_compact_symbol(str(o.get("symbol") or "")) or str(o.get("symbol") or "").upper()) == compact_symbol
        for o in (status_info.get("open_orders") or [])
    )

    recent_trades: list[dict[str, Any]] = []
    if has_active_sym_exposure and hasattr(client, "fetch_my_trades"):
        try:
            raw_my_trades = (
                _exec_rest_call(
                    client,
                    client.fetch_my_trades,
                    ccxt_symbol,
                    limit=20,
                    rate_limiter=rate_limiter,
                    stats=target_stats,
                )
                or []
            )
            provider_gets += 1
            for t in raw_my_trades:
                recent_trades.append(
                    {
                        "id": str(t.get("id")) if t.get("id") is not None else None,
                        "order": str(t.get("order")) if t.get("order") is not None else None,
                        "symbol": compact_symbol,
                        "side": t.get("side"),
                        "price": _opt_float(t.get("price")),
                        "amount": _opt_float(t.get("amount")),
                        "cost": _opt_float(t.get("cost")),
                        "timestamp": t.get("timestamp"),
                    }
                )
        except Exception:
            pass

    bal = status_info.get("balance_vst") or {}
    account_state = {
        "free_margin_vst": bal.get("free"),
        "total_equity_vst": bal.get("total"),
        "used_margin_vst": bal.get("used"),
        "open_positions": status_info.get("open_positions", []),
        "open_orders": status_info.get("open_orders", []),
        "recent_trades": recent_trades,
    }

    snapshot = MarketSnapshot(
        symbol=compact_symbol,
        bid=bid_val,
        ask=ask_val,
        last_price=last_price,
        spread_bps=spread_bps,
        ts_utc=datetime.now(timezone.utc),
        source=snapshot_source,
        is_stale=False,
        indicators=ws_signal_meta if "ws_signal_meta" in locals() else {},
    )

    return build_full_market_context(
        snapshot,
        ohlcv_by_tf=ohlcv_by_tf,
        orderbook={
            "bids": bids,
            "asks": asks,
            "timestamp": orderbook_raw.get("timestamp"),
            "datetime": orderbook_raw.get("datetime"),
        },
        derivatives=derivatives,
        microstructure_and_liquidity=microstructure,
        account_state=account_state,
        risk_limits=effective_risk,
        raw_extras={
            "ccxt_symbol": ccxt_symbol,
            "sandbox": True,
            "provider_gets": provider_gets,
        },
    )


_vst_logger = logging.getLogger("quantum_edge_core.execution.bingx_vst_adapter")


def get_symbol_tick_size(symbol: str, *, client: Any | None = None) -> Decimal:
    """Return instrument tick_size Decimal for compact symbol (markets -> DEFAULT_INSTRUMENT_SPECS -> 0.0001)."""
    compact = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    specs = extract_instrument_specs(client) if client is not None else extract_instrument_specs({})
    pair = specs.get(compact)
    if pair is not None and pair[0] > 0:
        return pair[0]
    return Decimal("0.0001")


def quantize_price_for_symbol(
    symbol: str,
    price: float,
    *,
    client: Any | None = None,
    position_side: str | None = None,
) -> float:
    """Quantize price cleanly to exchange tick_size (ceiling for LONG SL protection, floor for SHORT)."""
    tick = get_symbol_tick_size(symbol, client=client)
    side_norm = str(position_side or "").strip().upper()
    if "LONG" in side_norm:
        rounding = ROUND_CEILING
    elif "SHORT" in side_norm:
        rounding = ROUND_FLOOR
    else:
        rounding = ROUND_HALF_UP
    # Clean binary float noise (e.g. 100.20000000000001) before Decimal rounding
    d_price = Decimal(f"{float(price):.10f}")
    return float(d_price.quantize(tick, rounding=rounding))


def move_vst_stop_loss(
    client: Any,
    *,
    symbol: str,
    position_side: str,
    contracts: float,
    new_stop_price: float,
    old_order_id: str | None = None,
    old_order_ids: Sequence[str] | None = None,
    decision_id: str | None = None,
) -> dict[str, Any]:
    """Create a replacement reduceOnly STOP_MARKET order FIRST, then cancel old SL.

    Enforces strict BingX VST sandbox verification and NEVER cancels old_order_id
    unless the replacement STOP_MARKET order returns a confirmed exchange order id.
    """
    if not is_vst_sandbox_client(client):
        raise RuntimeError(
            "Refusing to move stop loss: client is not verified in BingX VST sandbox mode or REAL_TRADING is enabled."
        )
    qty = float(contracts)
    raw_stop_p = float(new_stop_price)
    if qty <= 0 or raw_stop_p <= 0:
        raise ValueError(
            f"move_vst_stop_loss requires positive contracts ({qty}) and new_stop_price ({raw_stop_p})."
        )
    compact = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    ccxt_sym = to_ccxt_swap_symbol(compact)
    side_norm = str(position_side or "").strip().upper()
    if "LONG" in side_norm:
        pos_side = "LONG"
        close_side = "sell"
    elif "SHORT" in side_norm:
        pos_side = "SHORT"
        close_side = "buy"
    else:
        raise ValueError(f"Unsupported position_side for move_vst_stop_loss: {position_side!r}")
    stop_p = quantize_price_for_symbol(
        compact, raw_stop_p, client=client, position_side=pos_side
    )

    suffix = (decision_id or uuid.uuid4().hex[:8]).replace(" ", "")[:18]
    coid = f"qe-be-{compact.lower()}-{suffix}"[:36]
    params = {
        "positionSide": pos_side,
        "hedged": True,
        "stopPrice": stop_p,
        "stopLossPrice": stop_p,
        "workingType": "MARK_PRICE",
        "clientOrderId": coid,
    }
    created = _exec_rest_call(
        client,
        client.create_order,
        ccxt_sym,
        "STOP_MARKET",
        close_side,
        qty,
        None,
        params,
    )
    new_order_id: str | None = None
    if isinstance(created, Mapping):
        raw_id = created.get("id")
        if raw_id is None and isinstance(created.get("info"), Mapping):
            raw_id = created["info"].get("orderId")
        if raw_id is not None and str(raw_id).strip():
            new_order_id = str(raw_id).strip()
    if not new_order_id:
        raise RuntimeError(
            f"Replacement STOP_MARKET order for {compact} returned no order id; keeping old SL {old_order_id}."
        )

    old_cancelled = False
    cancel_error: str | None = None
    for old_id in dict.fromkeys([*([old_order_id] if old_order_id else []), *(old_order_ids or [])]):
        if str(old_id) == new_order_id:
            continue
        try:
            _exec_rest_call(client, client.cancel_order, str(old_id), ccxt_sym)
            old_cancelled = True
        except Exception as exc:
            cancel_error = str(exc)
            _vst_logger.warning("Replacement %s created; old stop %s cancellation failed: %s", new_order_id, old_id, exc)

    invalidate_vst_status_cache(client)
    return {
        "symbol": compact,
        "ccxt_symbol": ccxt_sym,
        "position_side": pos_side,
        "contracts": qty,
        "new_stop_price": stop_p,
        "client_order_id": coid,
        "new_order_id": new_order_id,
        "old_order_id": old_order_id,
        "old_cancelled": old_cancelled,
        "cancel_error": cancel_error,
    }


def normalize_vst_trade_fill(fill: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve exchange identity, or derive it from the observable fill tuple."""
    info = fill.get("info") if isinstance(fill.get("info"), Mapping) else {}

    def first(*values):
        return next((v for v in values if v is not None and str(v).strip().lower() not in ("", "none", "null")), None)

    order = first(fill.get("order"), fill.get("orderId"), info.get("orderId"))
    ts = first(fill.get("timestamp"), info.get("tradeTime"), info.get("time"))
    if ts is None and info.get("filledTime"):
        ts = ccxt.Exchange.parse8601(str(info["filledTime"]))
    side = str(first(fill.get("side"), info.get("side")) or "").lower()
    qty = first(fill.get("amount"), info.get("volume"), info.get("qty"))
    price = first(fill.get("price"), info.get("tradePrice"), info.get("price"))
    identity = first(fill.get("id"), fill.get("tradeId"), info.get("tradeId"), info.get("fillId"), info.get("tranId"))
    if identity is None and order is not None and ts is not None and qty is not None and price is not None:
        try:
            identity = f"synth-{order}-{int(ts)}-{side}-{float(qty):.8f}-{float(price):.8f}"
        except (ValueError, TypeError):
            pass
    return dict(fill, info=info, id=str(identity) if identity is not None else None,
                order=str(order) if order is not None else None, timestamp=ts,
                side=side, amount=qty, price=price)


def fetch_vst_watcher_bbo(
    client,
    symbol,
    *,
    rate_limiter=None,
    stats=None,
    cache_ttl_sec: float = 2.5,
):
    """Read the execution venue touch through the existing sandbox rate limiter with 2.5s TTL RAM cache."""
    if not is_vst_sandbox_client(client) or not callable(getattr(client, "fetch_order_book", None)):
        return {}
    compact_sym = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    cache_key = (id(client), compact_sym)
    target_stats = stats or GLOBAL_API_BUDGET_STATS
    if cache_ttl_sec > 0:
        now_m = time.monotonic()
        with _VST_WATCHER_BBO_LOCK:
            cached = _VST_WATCHER_BBO_CACHE.get(cache_key)
            if cached is not None and cached[0] is client and (now_m - cached[1]) <= float(cache_ttl_sec):
                target_stats.inc_cache_hit(1)
                return dict(cached[2])

    requested_at_ms = int(time.time() * 1000)
    book = _exec_rest_call(
        client,
        client.fetch_order_book,
        to_ccxt_swap_symbol(compact_sym),
        limit=5,
        rate_limiter=rate_limiter,
        stats=stats,
    )
    if not book.get("bids") or not book.get("asks"):
        return {}
    bid, ask = float(book["bids"][0][0]), float(book["asks"][0][0])
    if not 0 < bid < ask:
        return {}
    out = dict(
        best_bid=bid,
        best_ask=ask,
        spread_bps=(ask - bid) / ((bid + ask) / 2) * 10000,
        timestamp_ms=int(book.get("timestamp") or requested_at_ms),
    )
    if cache_ttl_sec > 0:
        with _VST_WATCHER_BBO_LOCK:
            _VST_WATCHER_BBO_CACHE[cache_key] = (client, time.monotonic(), dict(out))
    return out


def fetch_vst_trade_fills(client, symbol, *, since_ms=None, limit=50):
    """Read overlapping trade pages. Refuse an ambiguous full timestamp page."""
    if not is_vst_sandbox_client(client) or not callable(getattr(client, "fetch_my_trades", None)):
        return []
    rows, unidentified, cursor = {}, [], since_ms
    while True:
        page = list(_exec_rest_call(client, client.fetch_my_trades, to_ccxt_swap_symbol(symbol), cursor, limit) or [])
        normalized = [normalize_vst_trade_fill(row) for row in page]
        for row in normalized:
            if row["id"] is None:
                unidentified.append(row)
            else:
                rows[row["id"]] = row
        if len(page) < limit:
            return [*rows.values(), *unidentified]
        next_cursor = max((int(row["timestamp"]) for row in normalized if row["timestamp"]), default=0)
        if cursor is not None and next_cursor <= cursor:
            raise RuntimeError("Trade pagination stalled at a full timestamp page")
        cursor = next_cursor


def fetch_vst_income_history(client, symbol, *, since_ms=None, limit=50):
    """Read all signed income pages. Fail visibly so the caller retains pending work."""
    if not is_vst_sandbox_client(client):
        return []
    method = getattr(client, "swapV2PrivateGetUserIncome", None)
    if not callable(method):
        return []
    compact = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    bingx_sym = f"{compact[:-4]}-USDT" if compact.endswith("USDT") and len(compact) > 4 else compact
    rows, cursor = {}, since_ms
    while True:
        params = {"symbol": bingx_sym, "limit": limit}
        if cursor is not None:
            params["startTime"] = cursor
        result = _exec_rest_call(client, method, params)
        page = result.get("data", []) if isinstance(result, dict) else result
        if not isinstance(page, list):
            raise ValueError("Unexpected income history format")
        for row in page:
            uid = row.get("tranId", row.get("id"))
            if uid is None:
                raise ValueError("Income history lacks transaction ID")
            rows[str(uid)] = row
        if len(page) < limit:
            return list(rows.values())
        next_cursor = max(int(row.get("time") or row.get("timestamp")) for row in page)
        if cursor is not None and next_cursor <= cursor:
            raise RuntimeError("Income pagination stalled")
        cursor = next_cursor


def place_vst_batch_orders(
    client: Any,
    *,
    symbol: str,
    side: str,
    steps: Sequence[Mapping[str, Any]],
    post_only: bool = True,
    decision_id: str | None = None,
) -> dict[str, Any]:
    """Place up to 5 BingX VST Hedge-Mode LIMIT orders via ``batchOrders`` with sequential fallback.

    Strictly omits ``reduceOnly`` in Hedge Mode (uses ``positionSide=LONG|SHORT``) to prevent error 109400.
    """
    if not is_vst_sandbox_client(client):
        raise RuntimeError(
            "Refusing to place batch orders: client is not verified in BingX VST sandbox mode or REAL_TRADING is enabled."
        )
    if not steps or len(steps) > 5:
        raise ValueError(f"BingX batchOrders requires 1..5 orders, got {len(steps) if steps else 0}")

    compact = normalize_compact_symbol(symbol) or str(symbol).strip().upper()
    bingx_sym = f"{compact[:-4]}-USDT" if compact.endswith("USDT") and len(compact) > 4 else compact
    ccxt_sym = to_ccxt_swap_symbol(compact)
    pos_side = "LONG" if "LONG" in str(side).upper() else "SHORT"
    wire_side_upper = "BUY" if pos_side == "LONG" else "SELL"
    wire_side_ccxt = wire_side_upper.lower()
    suffix = (decision_id or uuid.uuid4().hex[:8]).replace(" ", "")[:14]

    batch_payload: list[dict[str, Any]] = []
    for idx, st in enumerate(steps, start=1):
        px = quantize_price_for_symbol(compact, float(st["price"]), client=client, position_side=pos_side)
        qty = float(st["qty"])
        if px <= 0.0 or qty <= 0.0:
            raise ValueError(f"Invalid ladder step {idx}: price={px}, qty={qty}")
        coid = f"qe-lad-{compact.lower()}-{suffix}-{idx}"[:36]
        item: dict[str, Any] = {
            "symbol": bingx_sym,
            "type": "LIMIT",
            "side": wire_side_upper,
            "positionSide": pos_side,
            "price": px,
            "quantity": qty,
            "timeInForce": "PostOnly" if post_only else "GTC",
            "clientOrderId": coid,
        }
        batch_payload.append(item)

    batch_method = getattr(client, "swapV2PrivatePostTradeBatchOrders", None)
    order_ids: list[str] = []
    mode_used = "batchOrders"
    fallback_reason: str | None = None

    if callable(batch_method):
        try:
            import json as _json

            resp = _exec_rest_call(
                client,
                batch_method,
                {"batchOrders": _json.dumps(batch_payload, separators=(",", ":"))},
            )
            data = (resp.get("data") or {}) if isinstance(resp, Mapping) else {}
            raw_orders = data.get("orders") if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
            if isinstance(raw_orders, list) and len(raw_orders) == len(batch_payload):
                for ro in raw_orders:
                    oid = str((ro or {}).get("orderId") or (ro or {}).get("id") or "").strip()
                    if oid:
                        order_ids.append(oid)
            if len(order_ids) != len(batch_payload):
                raise RuntimeError(f"batchOrders incomplete response ({len(order_ids)}/{len(batch_payload)})")
        except Exception as exc:
            order_ids.clear()
            fallback_reason = str(exc)

    if not order_ids:
        mode_used = "sequential_fallback"
        for item in batch_payload:
            params: dict[str, Any] = {
                "positionSide": pos_side,
                "hedged": True,
                "timeInForce": item["timeInForce"],
                "clientOrderId": item["clientOrderId"],
            }
            created = _exec_rest_call(
                client,
                client.create_order,
                ccxt_sym,
                "LIMIT",
                wire_side_ccxt,
                float(item["quantity"]),
                float(item["price"]),
                params,
            )
            oid = ""
            if isinstance(created, Mapping):
                raw_id = created.get("id")
                if raw_id is None and isinstance(created.get("info"), Mapping):
                    raw_id = created["info"].get("orderId")
                oid = str(raw_id or item["clientOrderId"]).strip()
            order_ids.append(oid or item["clientOrderId"])

    invalidate_vst_status_cache(client)
    return {
        "symbol": compact,
        "position_side": pos_side,
        "mode": mode_used,
        "fallback_reason": fallback_reason,
        "order_ids": order_ids,
        "orders_submitted": len(order_ids),
        "payload": batch_payload,
    }


def reconcile_vst_income_breakdown(
    client: Any,
    symbols: Sequence[str],
    *,
    since_ms: int | None = None,
    account_equity_delta_vst: float | None = None,
) -> dict[str, Any]:
    """Reconcile paginated BingX ``user/income`` deduplicated by ``tranId`` into PnL/Funding/Fees/Foreign drift."""
    seen: dict[str, Mapping[str, Any]] = {}
    errors: list[str] = []
    for sym in dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()):
        try:
            rows = fetch_vst_income_history(client, sym, since_ms=since_ms, limit=200)
            for r in rows:
                if not isinstance(r, Mapping):
                    continue
                info = r.get("info") if isinstance(r.get("info"), Mapping) else {}
                tid = str(r.get("tranId") or r.get("id") or info.get("tranId") or "").strip()
                if not tid:
                    continue
                seen[tid] = r
        except Exception as exc:
            errors.append(f"{sym}:{type(exc).__name__}:{exc}")

    realized_trade_pnl = 0.0
    funding_net = 0.0
    fees_total = 0.0
    for r in seen.values():
        info = r.get("info") if isinstance(r.get("info"), Mapping) else {}
        inc_type = str(r.get("incomeType") or info.get("incomeType") or "").upper()
        raw_val = r.get("income") if r.get("income") is not None else info.get("income", 0.0)
        try:
            val = float(raw_val or 0.0)
        except (TypeError, ValueError):
            val = 0.0
        if inc_type == "REALIZED_PNL":
            realized_trade_pnl += val
        elif inc_type == "FUNDING_FEE":
            funding_net += val
        elif inc_type in ("COMMISSION", "TRADING_FEE", "FEE"):
            fees_total += val

    scoped_net = realized_trade_pnl + funding_net + fees_total
    foreign_drift = (
        round(float(account_equity_delta_vst) - scoped_net, 4)
        if account_equity_delta_vst is not None
        else None
    )
    return {
        "tran_count": len(seen),
        "realized_trade_pnl_vst": round(realized_trade_pnl, 4),
        "funding_net_vst": round(funding_net, 4),
        "fees_vst": round(fees_total, 4),
        "scoped_net_income_vst": round(scoped_net, 4),
        "account_equity_delta_vst": (round(float(account_equity_delta_vst), 4) if account_equity_delta_vst is not None else None),
        "foreign_account_drift_vst": foreign_drift,
        "errors": errors,
    }


def create_public_bingx_mainnet_client() -> ccxt.bingx:
    """Unauthenticated public swap-data client; never loads credentials or enables VST writes."""
    client = ccxt.bingx({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    client.load_markets()
    return client
