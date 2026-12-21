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
BYBIT_ACCOUNT_RATIO_URL = "https://api.bybit.com/v5/market/account-ratio"
BYBIT_SPOT_KLINE_URL = "https://api.bybit.com/v5/market/kline"
BYBIT_KLINE_URL = BYBIT_SPOT_KLINE_URL
BYBIT_FUNDING_HISTORY_URL = "https://api.bybit.com/v5/market/funding/history"
OKX_HISTORY_CANDLES_URL = "https://www.okx.com/api/v5/market/history-candles"
OKX_LIQUIDATIONS_URL = "https://www.okx.com/api/v5/public/liquidation-orders"
BINGX_LIQ_STATS_URL = "https://open-api.bingx.com/openApi/swap/v2/quote/liquidationStats"
BINGX_LS_RATIO_URL = "https://open-api.bingx.com/openApi/swap/v1/longShortRatio/history"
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
        self._account_ratio_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._liq_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self.stats: dict[str, int] = {
            "oi_bybit_ok": 0,
            "oi_binance_failover_ok": 0,
            "spot_binance_ok": 0,
            "spot_bybit_failover_ok": 0,
            "deribit_live_ok": 0,
            "deribit_cache_hits": 0,
            "account_ratio_ok": 0,
            "liquidations_ok": 0,
            "bingx_probe_ok": 0,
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

    def fetch_account_ratio(
        self,
        symbol: str,
        *,
        period: str = "15min",
        limit: int = 20,
        ttl_sec: float = 300.0,
    ) -> dict[str, Any] | None:
        """Fetch Bybit V5 public long/short account ratio with RAM TTL cache (fail-soft)."""
        sym = _clean_symbol(symbol)
        now_mono = float(self._clock_fn())
        cached = self._account_ratio_cache.get(sym)
        if cached is not None and (now_mono - cached[0]) < max(0.0, float(ttl_sec)):
            return cached[1]
        try:
            resp = self._client.get(
                BYBIT_ACCOUNT_RATIO_URL,
                params={"category": "linear", "symbol": sym, "period": period, "limit": str(max(1, min(int(limit), 100)))},
            )
            resp.raise_for_status()
            body = resp.json()
            rows = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            if rows and isinstance(rows[0], dict):
                buy_r = float(rows[0].get("buyRatio") or 0.5)
                sell_r = float(rows[0].get("sellRatio") or 0.5)
                out = {
                    "symbol": sym,
                    "buy_ratio": buy_r,
                    "sell_ratio": sell_r,
                    "ls_ratio": round(buy_r / max(sell_r, 1e-6), 4),
                    "ts_ms": int(rows[0].get("timestamp") or int(time.time() * 1000)),
                    "source": "bybit_v5_account_ratio",
                }
                self._account_ratio_cache[sym] = (now_mono, out)
                self.stats["account_ratio_ok"] += 1
                return out
        except Exception:
            self.stats["errors"] += 1
        return cached[1] if cached is not None else None

    def fetch_public_liquidations(
        self,
        uly: str = "BTC-USDT",
        *,
        limit: int = 50,
        ttl_sec: float = 30.0,
    ) -> list[dict[str, Any]]:
        """Fetch OKX V5 public liquidation orders with RAM TTL cache (fail-soft)."""
        key = str(uly or "BTC-USDT").strip().upper()
        now_mono = float(self._clock_fn())
        cached = self._liq_cache.get(key)
        if cached is not None and (now_mono - cached[0]) < max(0.0, float(ttl_sec)):
            return cached[1]
        try:
            resp = self._client.get(
                OKX_LIQUIDATIONS_URL,
                params={"instType": "SWAP", "uly": key, "state": "filled", "limit": str(max(1, min(int(limit), 100)))},
            )
            resp.raise_for_status()
            body = resp.json()
            data = (body.get("data") or []) if isinstance(body, dict) else []
            out: list[dict[str, Any]] = []
            for group in data:
                details = group.get("details") if isinstance(group, dict) else []
                for d in details or []:
                    if not isinstance(d, dict):
                        continue
                    out.append(
                        {
                            "side": str(d.get("side") or "").upper(),
                            "pos_side": str(d.get("posSide") or "").upper(),
                            "price": float(d.get("bkPx") or 0.0),
                            "size": float(d.get("sz") or 0.0),
                            "ts_ms": int(d.get("ts") or 0),
                            "source": "okx_v5_liq",
                        }
                    )
            self._liq_cache[key] = (now_mono, out)
            self.stats["liquidations_ok"] += 1
            return out
        except Exception:
            self.stats["errors"] += 1
            return cached[1] if cached is not None else []

    def probe_bingx_derivatives(
        self,
        symbol: str,
        *,
        enable_bingx_probe: bool = False,
    ) -> dict[str, Any]:
        """Opt-in fail-soft BingX Mainnet probe (disabled by default in offline tests)."""
        if not enable_bingx_probe:
            return {"status": "DISABLED", "liquidation_stats": None, "long_short_ratio": None}
        bx_sym = _clean_symbol(symbol)
        if bx_sym.endswith("USDT") and "-" not in bx_sym:
            bx_sym = f"{bx_sym[:-4]}-USDT"
        liq_stats: Any = None
        ls_ratio: Any = None
        try:
            r1 = self._client.get(BINGX_LIQ_STATS_URL, params={"symbol": bx_sym})
            r1.raise_for_status()
            liq_stats = r1.json().get("data")
        except Exception:
            self.stats["errors"] += 1
        try:
            r2 = self._client.get(BINGX_LS_RATIO_URL, params={"symbol": bx_sym, "period": "15m"})
            r2.raise_for_status()
            ls_ratio = r2.json().get("data")
        except Exception:
            self.stats["errors"] += 1
        if liq_stats is not None or ls_ratio is not None:
            self.stats["bingx_probe_ok"] += 1
        return {
            "status": "OK" if (liq_stats is not None or ls_ratio is not None) else "UNAVAILABLE",
            "liquidation_stats": liq_stats,
            "long_short_ratio": ls_ratio,
        }


def classify_oi_price_quadrant(
    price_delta_pct: float | None,
    oi_delta_pct: float | None,
    *,
    eps: float = 0.0,
) -> Literal["LONG_BUILD", "SHORT_COVER", "SHORT_BUILD", "LONG_CAP", "NEUTRAL"]:
    """DR v2 Sec 3.2: 4-quadrant (delta_P, delta_OI) positioning taxonomy."""
    if price_delta_pct is None or oi_delta_pct is None:
        return "NEUTRAL"
    dp = float(price_delta_pct)
    do = float(oi_delta_pct)
    if not (math.isfinite(dp) and math.isfinite(do)):
        return "NEUTRAL"
    if dp > eps and do > eps:
        return "LONG_BUILD"
    if dp > eps and do < -eps:
        return "SHORT_COVER"
    if dp < -eps and do > eps:
        return "SHORT_BUILD"
    if dp < -eps and do < -eps:
        return "LONG_CAP"
    return "NEUTRAL"


def compute_mad_funding_zscores(
    funding_rate_history: dict[str, list[float]],
    current_rates: dict[str, float],
    *,
    eps: float = 1e-6,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute 30d MAD-robust funding z-score and cross-sectional deviation vs universe median."""
    import numpy as np

    z_by_sym: dict[str, float] = {}
    for sym, rate in current_rates.items():
        hist = [float(x) for x in funding_rate_history.get(sym, []) if math.isfinite(float(x))]
        if len(hist) < 5 or not math.isfinite(float(rate)):
            z_by_sym[sym] = 0.0
            continue
        arr = np.asarray(hist, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        denom = max(1.4826 * mad, eps)
        z_by_sym[sym] = round(float((float(rate) - med) / denom), 4)

    if z_by_sym:
        import numpy as np

        univ_med = float(np.median(list(z_by_sym.values())))
        rel_by_sym = {sym: round(val - univ_med, 4) for sym, val in z_by_sym.items()}
    else:
        rel_by_sym = {}
    return z_by_sym, rel_by_sym


def fetch_bybit_v5_open_interest_history(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    interval: str = "15min",
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 8.0,
    max_pages: int = 40,
    sleep_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Read-only paginated Bybit V5 historical open-interest fetcher (zero API key required).

    Walks backward from ``end_ms`` via ``endTime`` cursor, deduplicates by ``ts``,
    and returns rows sorted ascending: ``[{"ts": int, "oi": float}, ...]``.
    """
    sym = _clean_symbol(symbol)
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        return []
    cursor_end = e_ms
    by_ts: dict[int, float] = {}
    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(2.5, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV3/3.0"},
    ) as client:
        for _ in range(max(1, int(max_pages))):
            resp = client.get(
                BYBIT_OI_URL,
                params={
                    "category": "linear",
                    "symbol": sym,
                    "intervalTime": str(interval),
                    "endTime": str(cursor_end),
                    "limit": "200",
                },
            )
            resp.raise_for_status()
            body = resp.json()
            rows = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            if not rows:
                break
            min_ts_seen: int | None = None
            added = 0
            for r in rows:
                if not isinstance(r, dict):
                    continue
                raw_ts = r.get("timestamp")
                raw_oi = r.get("openInterest", r.get("open_interest", r.get("sumOpenInterest")))
                if raw_ts is None or raw_oi is None:
                    continue
                t_val = int(raw_ts)
                o_val = float(raw_oi)
                if not math.isfinite(o_val) or o_val <= 0.0:
                    continue
                if min_ts_seen is None or t_val < min_ts_seen:
                    min_ts_seen = t_val
                if s_ms <= t_val <= e_ms and t_val not in by_ts:
                    by_ts[t_val] = o_val
                    added += 1
            if min_ts_seen is None or min_ts_seen <= s_ms or len(rows) < 200 or added == 0:
                if min_ts_seen is not None and min_ts_seen <= s_ms:
                    break
                if len(rows) < 200:
                    break
                if min_ts_seen is None or min_ts_seen >= cursor_end:
                    break
            cursor_end = min_ts_seen - 1
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)
    return [{"ts": t, "oi": by_ts[t]} for t in sorted(by_ts)]


def _empty_df(columns: list[str]) -> Any:
    import pandas as pd

    return pd.DataFrame({c: pd.Series(dtype="int64" if c == "ts" else "float64") for c in columns})


def fetch_bybit_v5_spot_klines_history(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    interval: str = "60",
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    max_pages: int = 30,
    sleep_sec: float = 0.0,
) -> Any:
    """Read-only paginated Spot 1h OHLCV history: Bybit V5 Spot primary -> OKX V5 Spot fallback.

    Returns sorted deduplicated DataFrame ``["ts", "open", "high", "low", "close", "volume"]``
    with ``df.attrs["source"]`` set to ``BYBIT_V5_SPOT`` or ``OKX_V5_SPOT``.
    Zero Binance Spot REST calls.
    """
    import pandas as pd

    cols = ["ts", "open", "high", "low", "close", "volume"]
    sym = _clean_symbol(symbol)
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        df_e = _empty_df(cols)
        df_e.attrs["source"] = "BYBIT_V5_SPOT"
        return df_e

    rows_by_ts: dict[int, tuple[float, float, float, float, float]] = {}
    source_used = "BYBIT_V5_SPOT"

    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV33/3.3"},
    ) as client:
        # 1) Primary: Bybit V5 Spot klines
        try:
            cursor_end = e_ms
            for _ in range(max(1, int(max_pages))):
                resp = client.get(
                    BYBIT_SPOT_KLINE_URL,
                    params={
                        "category": "spot",
                        "symbol": sym,
                        "interval": str(interval),
                        "start": str(s_ms),
                        "end": str(cursor_end),
                        "limit": "1000",
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                items = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
                if not items:
                    break
                min_ts_seen: int | None = None
                added = 0
                for row in items:
                    if not isinstance(row, (list, tuple)) or len(row) < 6:
                        continue
                    t_val = int(row[0])
                    o_v, h_v, l_v, c_v, vol_v = (
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                        float(row[4]),
                        float(row[5]),
                    )
                    if not (math.isfinite(c_v) and c_v > 0.0):
                        continue
                    if min_ts_seen is None or t_val < min_ts_seen:
                        min_ts_seen = t_val
                    if s_ms <= t_val <= e_ms and t_val not in rows_by_ts:
                        rows_by_ts[t_val] = (o_v, h_v, l_v, c_v, vol_v)
                        added += 1
                if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 1000 or added == 0:
                    if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 1000 or min_ts_seen >= cursor_end:
                        break
                cursor_end = min_ts_seen - 1
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
        except Exception:
            rows_by_ts.clear()

        # 2) Fallback: OKX V5 Spot history-candles
        if not rows_by_ts:
            source_used = "OKX_V5_SPOT"
            base = sym[:-4] if sym.endswith("USDT") else sym
            inst_id = f"{base}-USDT"
            bar_map = {"60": "1H", "15": "15m", "240": "4H", "D": "1D"}
            okx_bar = bar_map.get(str(interval), "1H")
            try:
                cursor_after = e_ms + 1
                for _ in range(max(1, int(max_pages) * 4)):
                    resp = client.get(
                        OKX_HISTORY_CANDLES_URL,
                        params={
                            "instId": inst_id,
                            "bar": okx_bar,
                            "after": str(cursor_after),
                            "limit": "100",
                        },
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    items = (body.get("data") or []) if isinstance(body, dict) else []
                    if not items:
                        break
                    min_ts_seen = None
                    added = 0
                    for row in items:
                        if not isinstance(row, (list, tuple)) or len(row) < 6:
                            continue
                        t_val = int(row[0])
                        o_v, h_v, l_v, c_v, vol_v = (
                            float(row[1]),
                            float(row[2]),
                            float(row[3]),
                            float(row[4]),
                            float(row[5]),
                        )
                        if not (math.isfinite(c_v) and c_v > 0.0):
                            continue
                        if min_ts_seen is None or t_val < min_ts_seen:
                            min_ts_seen = t_val
                        if s_ms <= t_val <= e_ms and t_val not in rows_by_ts:
                            rows_by_ts[t_val] = (o_v, h_v, l_v, c_v, vol_v)
                            added += 1
                    if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 100 or added == 0:
                        if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 100 or min_ts_seen >= cursor_after:
                            break
                    cursor_after = min_ts_seen
                    if sleep_sec > 0.0:
                        time.sleep(sleep_sec)
            except Exception:
                pass

    if not rows_by_ts:
        df_empty = _empty_df(cols)
        df_empty.attrs["source"] = source_used
        return df_empty

    sorted_ts = sorted(rows_by_ts)
    df = pd.DataFrame(
        [[t, *rows_by_ts[t]] for t in sorted_ts],
        columns=cols,
    )
    df["ts"] = df["ts"].astype("int64")
    for c in cols[1:]:
        df[c] = df[c].astype("float64")
    df.attrs["source"] = source_used
    return df.reset_index(drop=True)


def fetch_deribit_dvol_history(
    currency: str = "BTC",
    *,
    start_ms: int,
    end_ms: int,
    resolution: int = 3600,
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    sleep_sec: float = 0.0,
) -> Any:
    """Read-only paginated Deribit V2 public DVOL volatility index history (30d chunks).

    Returns sorted deduplicated DataFrame ``["ts", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]``.
    """
    import pandas as pd

    cols = ["ts", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]
    ccy = str(currency or "BTC").strip().upper()
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        df_e = _empty_df(cols)
        df_e.attrs["source"] = "DERIBIT_PUBLIC_V2"
        return df_e

    chunk_ms = 30 * 86_400_000
    rows_by_ts: dict[int, tuple[float, float, float, float]] = {}

    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV33/3.3"},
    ) as client:
        cur_start = s_ms
        while cur_start < e_ms:
            cur_end = min(e_ms, cur_start + chunk_ms)
            try:
                resp = client.get(
                    DERIBIT_DVOL_URL,
                    params={
                        "currency": ccy,
                        "resolution": str(int(resolution)),
                        "start_timestamp": str(cur_start),
                        "end_timestamp": str(cur_end),
                    },
                )
                resp.raise_for_status()
                body = resp.json()
                data = ((body.get("result") or {}).get("data") or []) if isinstance(body, dict) else []
                for row in data:
                    if not isinstance(row, (list, tuple)) or len(row) < 5:
                        continue
                    t_val = int(row[0])
                    o_v, h_v, l_v, c_v = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                    if math.isfinite(c_v) and c_v > 0.0 and s_ms <= t_val <= e_ms:
                        rows_by_ts[t_val] = (o_v, h_v, l_v, c_v)
            except Exception:
                pass
            cur_start = cur_end
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

    if not rows_by_ts:
        df_empty = _empty_df(cols)
        df_empty.attrs["source"] = "DERIBIT_PUBLIC_V2"
        return df_empty

    sorted_ts = sorted(rows_by_ts)
    df = pd.DataFrame([[t, *rows_by_ts[t]] for t in sorted_ts], columns=cols)
    df["ts"] = df["ts"].astype("int64")
    for c in cols[1:]:
        df[c] = df[c].astype("float64")
    df.attrs["source"] = "DERIBIT_PUBLIC_V2"
    return df.reset_index(drop=True)


def fetch_bybit_v5_account_ratio_history(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    period: str = "1h",
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    max_pages: int = 20,
    sleep_sec: float = 0.0,
) -> Any:
    """Read-only paginated Bybit V5 linear long/short account ratio history (fail-soft).

    Returns sorted deduplicated DataFrame ``["ts", "buy_ratio", "sell_ratio"]``.
    """
    import pandas as pd

    cols = ["ts", "buy_ratio", "sell_ratio"]
    sym = _clean_symbol(symbol)
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        df_e = _empty_df(cols)
        df_e.attrs["source"] = "BYBIT_V5_ACCOUNT_RATIO"
        return df_e

    rows_by_ts: dict[int, tuple[float, float]] = {}
    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV33/3.3"},
    ) as client:
        cursor_end = e_ms
        next_cursor: str | None = None
        for _ in range(max(1, int(max_pages))):
            try:
                params: dict[str, str] = {
                    "category": "linear",
                    "symbol": sym,
                    "period": str(period),
                    "limit": "500",
                }
                if next_cursor:
                    params["cursor"] = next_cursor
                else:
                    params["endTime"] = str(cursor_end)
                resp = client.get(BYBIT_ACCOUNT_RATIO_URL, params=params)
                resp.raise_for_status()
                body = resp.json()
                result = (body.get("result") or {}) if isinstance(body, dict) else {}
                items = (result.get("list") or []) if isinstance(result, dict) else []
                if not items:
                    break
                min_ts_seen: int | None = None
                added = 0
                for row in items:
                    if not isinstance(row, dict):
                        continue
                    raw_ts = row.get("timestamp")
                    raw_buy = row.get("buyRatio")
                    raw_sell = row.get("sellRatio")
                    if raw_ts is None or raw_buy is None or raw_sell is None:
                        continue
                    t_val = int(raw_ts)
                    b_v = float(raw_buy)
                    s_v = float(raw_sell)
                    if not (math.isfinite(b_v) and math.isfinite(s_v)):
                        continue
                    if min_ts_seen is None or t_val < min_ts_seen:
                        min_ts_seen = t_val
                    if s_ms <= t_val <= e_ms and t_val not in rows_by_ts:
                        rows_by_ts[t_val] = (b_v, s_v)
                        added += 1
                next_cursor = str(result.get("nextPageCursor") or "").strip() or None
                if min_ts_seen is None or min_ts_seen <= s_ms or added == 0:
                    break
                if not next_cursor:
                    if len(items) < 500 or min_ts_seen >= cursor_end:
                        break
                    cursor_end = min_ts_seen - 1
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
            except Exception:
                break

    if not rows_by_ts:
        df_empty = _empty_df(cols)
        df_empty.attrs["source"] = "BYBIT_V5_ACCOUNT_RATIO"
        return df_empty

    sorted_ts = sorted(rows_by_ts)
    df = pd.DataFrame([[t, *rows_by_ts[t]] for t in sorted_ts], columns=cols)
    df["ts"] = df["ts"].astype("int64")
    df["buy_ratio"] = df["buy_ratio"].astype("float64")
    df["sell_ratio"] = df["sell_ratio"].astype("float64")
    df.attrs["source"] = "BYBIT_V5_ACCOUNT_RATIO"
    return df.reset_index(drop=True)


def _bybit_get_json_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, str],
    *,
    max_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute a read-only Bybit V5 GET with retry/jitter on HTTP 429 or retCode 10006."""
    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_retries))):
        try:
            resp = client.get(url, params=params)
            if resp.status_code == 429:
                if attempt >= max_retries - 1:
                    resp.raise_for_status()
                wait_s = min(30.0, (0.5 * (2**attempt)) + 0.13 * (attempt + 1))
                sleep_fn(wait_s)
                continue
            resp.raise_for_status()
            body = resp.json()
            if isinstance(body, dict):
                ret_code = body.get("retCode")
                if ret_code in (10006, "10006"):
                    if attempt >= max_retries - 1:
                        raise RuntimeError(f"Bybit V5 rate limit retCode=10006 after {max_retries} attempts")
                    wait_s = min(30.0, (0.75 * (2**attempt)) + 0.17 * (attempt + 1))
                    sleep_fn(wait_s)
                    continue
                return body
            return {}
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response is not None and exc.response.status_code == 429 and attempt < max_retries - 1:
                wait_s = min(30.0, (0.5 * (2**attempt)) + 0.13 * (attempt + 1))
                sleep_fn(wait_s)
                continue
            raise
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt >= max_retries - 1:
                raise
            wait_s = min(15.0, (0.5 * (2**attempt)) + 0.11 * (attempt + 1))
            sleep_fn(wait_s)
    if last_exc is not None:
        raise last_exc
    return {}


def fetch_bybit_v5_earliest_listing_ts(
    symbol: str,
    *,
    category: str = "linear",
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Query Bybit V5 daily kline with ``start=9999&limit=1`` to determine exact earliest listing ts (ms).

    Prevents pre-listing forward-fill holes across multi-year (4y) macro archives.
    Returns ``0`` if the symbol has no data on the requested category.
    """
    sym = _clean_symbol(symbol)
    cat = str(category or "linear").strip().lower()
    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV35/3.5"},
    ) as client:
        body = _bybit_get_json_with_retry(
            client,
            BYBIT_KLINE_URL,
            params={
                "category": cat,
                "symbol": sym,
                "interval": "D",
                "start": "9999",
                "limit": "1",
            },
            sleep_fn=sleep_fn,
        )
    items = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
    if not items:
        return 0
    row = items[0]
    if isinstance(row, (list, tuple)) and len(row) >= 1:
        try:
            return max(0, int(row[0]))
        except (TypeError, ValueError):
            return 0
    return 0


def _bybit_interval_to_ms(interval: str) -> int:
    iv = str(interval).strip()
    mapping = {
        "1": 60_000,
        "3": 180_000,
        "5": 300_000,
        "15": 900_000,
        "30": 1_800_000,
        "60": 3_600_000,
        "120": 7_200_000,
        "240": 14_400_000,
        "360": 21_600_000,
        "720": 43_200_000,
        "D": 86_400_000,
        "W": 7 * 86_400_000,
    }
    if iv in mapping:
        return mapping[iv]
    try:
        return max(1, int(iv)) * 60_000
    except ValueError:
        return 3_600_000


def fetch_bybit_v5_klines_history(
    symbol: str,
    *,
    category: str = "linear",
    interval: str = "60",
    start_ms: int,
    end_ms: int,
    rate_limit_rps: float = 12.0,
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    max_pages: int | None = None,
    progress_every: int = 100,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Read-only reverse-chronological paginated Bybit V5 kline fetcher (linear or spot).

    Steps ``end`` cursor backward cleanly (``limit=1000``), retries with jitter on HTTP 429 /
    ``retCode=10006``, deduplicates by ``ts``, and returns a strictly monotonic ascending DataFrame
    ``["ts", "open", "high", "low", "close", "volume"]``. Zero Binance Spot REST calls.
    """
    import pandas as pd

    cols = ["ts", "open", "high", "low", "close", "volume"]
    sym = _clean_symbol(symbol)
    cat = str(category or "linear").strip().lower()
    iv = str(interval).strip()
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    src_tag = f"BYBIT_V5_{cat.upper()}"
    if e_ms <= s_ms:
        df_e = _empty_df(cols)
        df_e.attrs["source"] = src_tag
        return df_e

    step_ms = _bybit_interval_to_ms(iv)
    est_pages = int(math.ceil((e_ms - s_ms) / max(1, step_ms * 999))) + 4
    page_cap = max(1, int(max_pages)) if max_pages is not None else max(10, est_pages)
    min_interval_sec = (1.0 / float(rate_limit_rps)) if (rate_limit_rps and float(rate_limit_rps) > 0.0) else 0.0

    rows_by_ts: dict[int, tuple[float, float, float, float, float]] = {}
    cursor_end = e_ms

    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV35/3.5"},
    ) as client:
        for page_idx in range(1, page_cap + 1):
            t_req = time.monotonic()
            body = _bybit_get_json_with_retry(
                client,
                BYBIT_KLINE_URL,
                params={
                    "category": cat,
                    "symbol": sym,
                    "interval": iv,
                    "start": str(s_ms),
                    "end": str(cursor_end),
                    "limit": "1000",
                },
                sleep_fn=sleep_fn,
            )
            items = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            if not items:
                break
            min_ts_seen: int | None = None
            added = 0
            for row in items:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                t_val = int(row[0])
                o_v, h_v, l_v, c_v, vol_v = (
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                )
                if not (math.isfinite(c_v) and c_v > 0.0):
                    continue
                if min_ts_seen is None or t_val < min_ts_seen:
                    min_ts_seen = t_val
                if s_ms <= t_val <= e_ms and t_val not in rows_by_ts:
                    rows_by_ts[t_val] = (o_v, h_v, l_v, c_v, vol_v)
                    added += 1

            if progress_every > 0 and page_idx % progress_every == 0:
                print(
                    f"[bybit_v5_klines] {sym} {cat} iv={iv} page={page_idx}/{page_cap} "
                    f"rows={len(rows_by_ts)} min_ts={min_ts_seen}",
                    flush=True,
                )

            if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 1000 or min_ts_seen >= cursor_end or added == 0:
                break
            cursor_end = min_ts_seen - 1
            if min_interval_sec > 0.0:
                elapsed = time.monotonic() - t_req
                if elapsed < min_interval_sec:
                    sleep_fn(min_interval_sec - elapsed)

    if not rows_by_ts:
        df_empty = _empty_df(cols)
        df_empty.attrs["source"] = src_tag
        return df_empty

    sorted_ts = sorted(rows_by_ts)
    df = pd.DataFrame([[t, *rows_by_ts[t]] for t in sorted_ts], columns=cols)
    df["ts"] = df["ts"].astype("int64")
    for c in cols[1:]:
        df[c] = df[c].astype("float64")
    df.attrs["source"] = src_tag
    return df.reset_index(drop=True)


def fetch_bybit_v5_funding_history(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    rate_limit_rps: float = 12.0,
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 10.0,
    max_pages: int = 100,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Read-only paginated Bybit V5 linear funding rate history (``limit=200``).

    Returns sorted, deduplicated DataFrame ``["ts", "funding_rate"]``.
    """
    import pandas as pd

    cols = ["ts", "funding_rate"]
    sym = _clean_symbol(symbol)
    s_ms = int(start_ms)
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        df_e = _empty_df(cols)
        df_e.attrs["source"] = "BYBIT_V5_FUNDING"
        return df_e

    min_interval_sec = (1.0 / float(rate_limit_rps)) if (rate_limit_rps and float(rate_limit_rps) > 0.0) else 0.0
    rows_by_ts: dict[int, float] = {}
    cursor_end = e_ms

    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(timeout_sec, connect=min(3.0, timeout_sec)),
        headers={"User-Agent": "QuantumEdge-ArenaV35/3.5"},
    ) as client:
        for _ in range(max(1, int(max_pages))):
            t_req = time.monotonic()
            body = _bybit_get_json_with_retry(
                client,
                BYBIT_FUNDING_HISTORY_URL,
                params={
                    "category": "linear",
                    "symbol": sym,
                    "startTime": str(s_ms),
                    "endTime": str(cursor_end),
                    "limit": "200",
                },
                sleep_fn=sleep_fn,
            )
            items = ((body.get("result") or {}).get("list") or []) if isinstance(body, dict) else []
            if not items:
                break
            min_ts_seen: int | None = None
            added = 0
            for row in items:
                if not isinstance(row, dict):
                    continue
                raw_ts = row.get("fundingRateTimestamp") or row.get("timestamp")
                raw_fr = row.get("fundingRate")
                if raw_ts is None or raw_fr is None:
                    continue
                t_val = int(raw_ts)
                fr_val = float(raw_fr)
                if not math.isfinite(fr_val):
                    continue
                if min_ts_seen is None or t_val < min_ts_seen:
                    min_ts_seen = t_val
                if s_ms <= t_val <= e_ms and t_val not in rows_by_ts:
                    rows_by_ts[t_val] = fr_val
                    added += 1
            if min_ts_seen is None or min_ts_seen <= s_ms or len(items) < 200 or min_ts_seen >= cursor_end or added == 0:
                break
            cursor_end = min_ts_seen - 1
            if min_interval_sec > 0.0:
                elapsed = time.monotonic() - t_req
                if elapsed < min_interval_sec:
                    sleep_fn(min_interval_sec - elapsed)

    if not rows_by_ts:
        df_empty = _empty_df(cols)
        df_empty.attrs["source"] = "BYBIT_V5_FUNDING"
        return df_empty

    sorted_ts = sorted(rows_by_ts)
    df = pd.DataFrame([[t, rows_by_ts[t]] for t in sorted_ts], columns=cols)
    df["ts"] = df["ts"].astype("int64")
    df["funding_rate"] = df["funding_rate"].astype("float64")
    df.attrs["source"] = "BYBIT_V5_FUNDING"
    return df.reset_index(drop=True)


__all__ = [
    "DeribitForwardSnapshot",
    "PublicSignalFeedClient",
    "SpotPriceQuote",
    "classify_oi_price_quadrant",
    "compute_mad_funding_zscores",
    "fetch_bybit_v5_account_ratio_history",
    "fetch_bybit_v5_earliest_listing_ts",
    "fetch_bybit_v5_funding_history",
    "fetch_bybit_v5_klines_history",
    "fetch_bybit_v5_open_interest_history",
    "fetch_bybit_v5_spot_klines_history",
    "fetch_deribit_dvol_history",
]
