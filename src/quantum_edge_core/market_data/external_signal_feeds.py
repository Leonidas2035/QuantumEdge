"""Read-only Public Signal Feed Client (Signal Feed vs Execution Feed separation).

Zero private API keys, zero exchange mutations, zero `ccxt.bingx` imports.
Provides:
  - 15m Open Interest history: Bybit V5 (primary) -> Binance FAPI (failover)
  - Spot reference price: Binance Vision Spot (primary) -> Bybit V5 Spot (failover)
  - Deribit options forward signals: DVOL, 25-delta Risk Reversal, 30d-7d Term Structure
    with in-RAM TTL caching and fail-soft fallback on network/timeout errors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable, Literal

import httpx

BYBIT_OI_URL = "https://api.bybit.com/v5/market/open-interest"
BINANCE_FAPI_OI_URL = "https://fapi.binance.com/futures/data/openInterestHist"
BINANCE_VISION_SPOT_URL = "https://data-api.binance.vision/api/v3/ticker/price"
BYBIT_SPOT_TICKER_URL = "https://api.bybit.com/v5/market/tickers"
DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
DERIBIT_BOOK_SUMMARY_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"


def _clean_symbol(symbol: str) -> str:
    s = str(symbol or "").strip().upper()
    s = s.replace("/USDT:USDT", "USDT").replace("/USDT", "USDT").replace("-", "").replace("/", "")
    return s


@dataclass(frozen=True, slots=True)
class SpotPriceQuote:
    symbol: str
    price: float
    ts_ms: int
    source: Literal["binance_vision_spot", "bybit_v5_spot"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DeribitForwardSnapshot:
    ts_ms: int
    currency: str
    dvol: float | None
    rr_25d: float | None
    term_30d_minus_7d: float | None
    regime_tag: Literal["STRESS_BACKWARDATION", "PUT_SKEW_FEAR", "CALL_SKEW_GREED", "CONTANGO_CALM", "UNAVAILABLE"]
    status: Literal["OK", "STALE", "UNAVAILABLE"] = "OK"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PublicSignalFeedClient:
    """Strictly read-only public market signal client with primary/failover & RAM TTL cache."""

    def __init__(
        self,
        *,
        timeout_sec: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.timeout_sec = max(0.5, float(timeout_sec))
        self._clock_fn = clock_fn
        self._client = httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(self.timeout_sec, connect=min(2.0, self.timeout_sec)),
            headers={"User-Agent": "QuantumEdge-SignalFeed/2.0"},
        )
        self._deribit_cache: dict[str, tuple[float, DeribitForwardSnapshot]] = {}
        self.stats: dict[str, int] = {
            "oi_bybit_ok": 0,
            "oi_binance_failover_ok": 0,
            "spot_binance_ok": 0,
            "spot_bybit_failover_ok": 0,
            "deribit_live_ok": 0,
            "deribit_cache_hits": 0,
            "errors": 0,
        }

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _oi_value(row: Any) -> Any:
        """Accept public OI field aliases and list-wrapped result rows."""
        if isinstance(row, list):
            row = row[0] if row else None
        if not isinstance(row, dict):
            return None
        return row.get("open_interest", row.get("openInterest", row.get("sumOpenInterest", row.get("sumOpenInterestValue"))))

    def __enter__(self) -> PublicSignalFeedClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def fetch_oi_history_15m(self, symbol: str, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch 15m Open Interest history: Bybit V5 primary, Binance FAPI failover."""
        sym = _clean_symbol(symbol)
        lim = max(1, min(int(limit), 200))

        # 1) Primary: Bybit V5 linear perpetual OI
        try:
            resp = self._client.get(
                BYBIT_OI_URL,
                params={
                    "category": "linear",
                    "symbol": sym,
                    "intervalTime": "15min",
                    "limit": str(lim),
                },
            )
            resp.raise_for_status()
            body = resp.json()
            rows = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            parsed: list[dict[str, Any]] = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                ts_raw = r.get("timestamp")
                oi_raw = self._oi_value(r)
                if ts_raw is None or oi_raw is None:
                    continue
                oi_val = float(oi_raw)
                if math.isfinite(oi_val) and oi_val > 0.0:
                    parsed.append(
                        {"ts": int(ts_raw), "oi": oi_val, "open_interest": oi_val, "source": "bybit_v5"}
                    )
            if parsed:
                parsed.sort(key=lambda item: item["ts"])
                self.stats["oi_bybit_ok"] += 1
                return parsed
        except Exception:
            self.stats["errors"] += 1

        # 2) Failover: Binance FAPI openInterestHist
        try:
            resp = self._client.get(
                BINANCE_FAPI_OI_URL,
                params={"symbol": sym, "period": "15m", "limit": str(lim)},
            )
            resp.raise_for_status()
            rows = resp.json()
            parsed = []
            if isinstance(rows, list):
                for r in rows:
                    if not isinstance(r, dict):
                        continue
                    ts_raw = r.get("timestamp")
                    oi_raw = r.get("sumOpenInterest") or r.get("sumOpenInterestValue")
                    if ts_raw is None or oi_raw is None:
                        continue
                    oi_val = float(oi_raw)
                    if math.isfinite(oi_val) and oi_val > 0.0:
                        parsed.append(
                            {"ts": int(ts_raw), "oi": oi_val, "open_interest": oi_val, "source": "binance_fapi"}
                        )
            if parsed:
                parsed.sort(key=lambda item: item["ts"])
                self.stats["oi_binance_failover_ok"] += 1
                return parsed
        except Exception:
            self.stats["errors"] += 1

        return []

    def fetch_spot_price(self, symbol: str) -> SpotPriceQuote | None:
        """Fetch public Spot price: Binance Vision primary, Bybit V5 Spot failover."""
        sym = _clean_symbol(symbol)
        now_ms = int(time.time() * 1000)

        # 1) Primary: data-api.binance.vision
        try:
            resp = self._client.get(BINANCE_VISION_SPOT_URL, params={"symbol": sym})
            resp.raise_for_status()
            body = resp.json()
            px = float(body.get("price")) if isinstance(body, dict) and body.get("price") is not None else 0.0
            if math.isfinite(px) and px > 0.0:
                self.stats["spot_binance_ok"] += 1
                return SpotPriceQuote(symbol=sym, price=px, ts_ms=now_ms, source="binance_vision_spot")
        except Exception:
            self.stats["errors"] += 1

        # 2) Failover: Bybit V5 Spot ticker
        try:
            resp = self._client.get(BYBIT_SPOT_TICKER_URL, params={"category": "spot", "symbol": sym})
            resp.raise_for_status()
            body = resp.json()
            items = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            if items and isinstance(items[0], dict):
                px_raw = items[0].get("lastPrice") or items[0].get("bid1Price")
                px = float(px_raw) if px_raw is not None else 0.0
                if math.isfinite(px) and px > 0.0:
                    self.stats["spot_bybit_failover_ok"] += 1
                    return SpotPriceQuote(symbol=sym, price=px, ts_ms=now_ms, source="bybit_v5_spot")
        except Exception:
            self.stats["errors"] += 1

        return None

    @staticmethod
    def _classify_deribit_regime(
        dvol: float | None,
        rr_25d: float | None,
        term_30_7: float | None,
    ) -> Literal["STRESS_BACKWARDATION", "PUT_SKEW_FEAR", "CALL_SKEW_GREED", "CONTANGO_CALM", "UNAVAILABLE"]:
        if dvol is None and rr_25d is None and term_30_7 is None:
            return "UNAVAILABLE"
        if (term_30_7 is not None and term_30_7 < -3.0) or (dvol is not None and dvol >= 75.0):
            return "STRESS_BACKWARDATION"
        if rr_25d is not None and rr_25d <= -4.0:
            return "PUT_SKEW_FEAR"
        if rr_25d is not None and rr_25d >= 4.0:
            return "CALL_SKEW_GREED"
        return "CONTANGO_CALM"

    def fetch_deribit_forward_signals(
        self,
        currency: str = "BTC",
        ttl_sec: float = 600.0,
    ) -> DeribitForwardSnapshot:
        """Fetch Deribit DVOL, 25-delta Risk Reversal & 30d-7d IV term slope with RAM TTL cache."""
        ccy = str(currency or "BTC").strip().upper()
        now_mono = float(self._clock_fn())
        cached = self._deribit_cache.get(ccy)
        if cached is not None and (now_mono - cached[0]) < max(0.0, float(ttl_sec)):
            self.stats["deribit_cache_hits"] += 1
            return cached[1]

        now_ms = int(time.time() * 1000)
        dvol_val: float | None = None
        rr_25d_val: float | None = None
        term_val: float | None = None

        try:
            r_dvol = self._client.get(
                DERIBIT_DVOL_URL,
                params={
                    "currency": ccy,
                    "start_timestamp": str(now_ms - 6 * 3_600_000),
                    "end_timestamp": str(now_ms),
                    "resolution": "3600",
                },
            )
            r_dvol.raise_for_status()
            d_body = r_dvol.json()
            candles = ((d_body.get("result") or {}).get("data") or []) if isinstance(d_body, dict) else []
            if candles and isinstance(candles[-1], (list, tuple)) and len(candles[-1]) >= 5:
                v = float(candles[-1][4])
                if math.isfinite(v) and v > 0.0:
                    dvol_val = round(v, 3)
        except Exception:
            self.stats["errors"] += 1

        try:
            r_book = self._client.get(
                DERIBIT_BOOK_SUMMARY_URL,
                params={"currency": ccy, "kind": "option"},
            )
            r_book.raise_for_status()
            b_body = r_book.json()
            items = (b_body.get("result") or []) if isinstance(b_body, dict) else []
            call_25_ivs: list[float] = []
            put_25_ivs: list[float] = []
            iv_7d: list[float] = []
            iv_30d: list[float] = []
            for row in items:
                if not isinstance(row, dict):
                    continue
                mark_iv = row.get("mark_iv")
                if mark_iv is None:
                    continue
                iv = float(mark_iv)
                if not math.isfinite(iv) or iv <= 0.0:
                    continue
                # Optional delta & dte fields (or parsed instrument buckets)
                delta = row.get("delta")
                dte = row.get("dte_days")
                inst = str(row.get("instrument_name") or "").upper()
                if delta is not None:
                    d_f = float(delta)
                    if 0.18 <= d_f <= 0.32:
                        call_25_ivs.append(iv)
                    elif -0.32 <= d_f <= -0.18:
                        put_25_ivs.append(iv)
                elif inst.endswith("-C"):
                    call_25_ivs.append(iv)
                elif inst.endswith("-P"):
                    put_25_ivs.append(iv)
                if dte is not None:
                    dte_f = float(dte)
                    if 4.0 <= dte_f <= 11.0:
                        iv_7d.append(iv)
                    elif 22.0 <= dte_f <= 38.0:
                        iv_30d.append(iv)
            if call_25_ivs and put_25_ivs:
                rr_25d_val = round(
                    (sum(call_25_ivs) / len(call_25_ivs)) - (sum(put_25_ivs) / len(put_25_ivs)),
                    3,
                )
            if iv_30d and iv_7d:
                term_val = round(
                    (sum(iv_30d) / len(iv_30d)) - (sum(iv_7d) / len(iv_7d)),
                    3,
                )
        except Exception:
            self.stats["errors"] += 1

        if dvol_val is None and rr_25d_val is None and term_val is None:
            if cached is not None:
                prev = cached[1]
                return DeribitForwardSnapshot(
                    ts_ms=prev.ts_ms,
                    currency=prev.currency,
                    dvol=prev.dvol,
                    rr_25d=prev.rr_25d,
                    term_30d_minus_7d=prev.term_30d_minus_7d,
                    regime_tag=prev.regime_tag,
                    status="STALE",
                )
            return DeribitForwardSnapshot(
                ts_ms=now_ms,
                currency=ccy,
                dvol=None,
                rr_25d=None,
                term_30d_minus_7d=None,
                regime_tag="UNAVAILABLE",
                status="UNAVAILABLE",
            )

        snap = DeribitForwardSnapshot(
            ts_ms=now_ms,
            currency=ccy,
            dvol=dvol_val,
            rr_25d=rr_25d_val,
            term_30d_minus_7d=term_val,
            regime_tag=self._classify_deribit_regime(dvol_val, rr_25d_val, term_val),
            status="OK",
        )
        self._deribit_cache[ccy] = (now_mono, snap)
        self.stats["deribit_live_ok"] += 1
        return snap


__all__ = [
    "DeribitForwardSnapshot",
    "PublicSignalFeedClient",
    "SpotPriceQuote",
]
