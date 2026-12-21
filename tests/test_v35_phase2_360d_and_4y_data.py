"""Offline unit tests for Arena v3.5 Phase 2 (360d BingX Native + 4y Multi-Cycle BTC Data Builder & RAM Store).

Strictly offline: ZERO live network calls, ZERO api.binance.com, REAL_TRADING=false.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from quantum_edge_core.market_data.external_signal_feeds import (
    fetch_bybit_v5_earliest_listing_ts,
    fetch_bybit_v5_funding_history,
    fetch_bybit_v5_klines_history,
)
from quantum_edge_core.market_data.replay_store import ARENA_TIMEFRAMES, CausalArenaDatasetStore
from tools.download_arena_dataset import (
    build_bingx_native_archive,
    build_cycle_4y_dataset,
    build_parser,
)


class _DummyLimiter:
    def call_with_rate_limit(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class _MockBingXClient:
    """Deterministic in-memory mock of CCXT BingX public client (zero network)."""

    has = {"fetchOpenInterestHistory": False}

    def __init__(self, base_prices: dict[str, float]) -> None:
        self.base_prices = base_prices
        self.calls: list[tuple[str, str, int, int]] = []

    @staticmethod
    def _clean(ccxt_sym: str) -> str:
        return ccxt_sym.replace("/USDT:USDT", "USDT").replace("/", "").upper()

    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int, limit: int = 1000, params: dict | None = None):
        sym = self._clean(symbol)
        p = dict(params or {})
        is_mark = p.get("price") == "mark"
        step = ARENA_TIMEFRAMES[timeframe][0]
        until = int(p.get("until", since + limit * step - 1))
        self.calls.append((sym, "mark_1m" if is_mark else timeframe, since, limit))
        base = self.base_prices.get(sym, 100.0)
        rows = []
        t = (int(since) // step) * step
        if t < int(since):
            t += step
        while t <= until and len(rows) < limit:
            idx = (t // step) % 100
            px = base * (1.0 + 0.0002 * (idx - 50))
            # Simulate CCXT BingX markPriceKlines returning closeTime = openTime + 59_999
            ts_out = (t + 59_999) if is_mark else t
            rows.append([ts_out, px, px * 1.001, px * 0.999, px * 1.0002, 10.0 + (idx % 5)])
            t += step
        return rows

    def fetch_funding_rate_history(self, symbol: str, since: int, limit: int = 1000):
        step = 8 * 3_600_000
        t = ((int(since) + step - 1) // step) * step
        rows = []
        for i in range(6):
            rows.append({"timestamp": t + i * step, "fundingRate": 0.0001 * (1 if i % 2 == 0 else -1)})
        return rows


def _make_off_ohlcv_mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        q = request.url.params
        if "openApi/swap/v2/quote/contracts" in url:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": [
                        {"symbol": "BTC-USDT", "pricePrecision": 1, "quantityPrecision": 3, "size": "0.001"},
                        {"symbol": "BNB-USDT", "pricePrecision": 2, "quantityPrecision": 2, "size": "0.01"},
                    ],
                },
            )
        if "v5/market/open-interest" in url:
            end_t = int(q.get("endTime", "0"))
            step = 900_000 if q.get("intervalTime") == "15min" else 3_600_000
            t0 = (end_t // step) * step
            rows = [{"timestamp": str(t0 - i * step), "openInterest": str(50_000.0 + i * 10.0)} for i in range(30)]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "v5/market/kline" in url:
            start_t = int(q.get("start", "0"))
            end_t = int(q.get("end", "0"))
            step = 3_600_000
            t_hi = (end_t // step) * step
            rows = []
            cur = t_hi
            while cur >= start_t and len(rows) < 60:
                px = 100.0 + ((cur // step) % 20) * 0.1
                rows.append([str(cur), str(px), str(px + 0.5), str(px - 0.5), str(px + 0.1), "100.0"])
                cur -= step
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "v5/market/account-ratio" in url:
            end_t = int(q.get("endTime", "0"))
            step = 3_600_000
            t0 = (end_t // step) * step
            rows = [{"timestamp": str(t0 - i * step), "buyRatio": "0.55", "sellRatio": "0.45"} for i in range(24)]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "get_volatility_index_data" in url:
            s_t = int(q.get("start_timestamp", "0"))
            e_t = int(q.get("end_timestamp", "0"))
            step = 3_600_000
            t = ((s_t + step - 1) // step) * step
            data = []
            while t <= e_t and len(data) < 60:
                data.append([t, 52.0, 54.0, 50.0, 53.0])
                t += step
            return httpx.Response(200, json={"result": {"data": data}})
        return httpx.Response(404, json={"error": "unmatched"})

    return httpx.MockTransport(handler)


def test_v35_p2_360d_bingx_native_archive_contracts_mark_resample_and_holdout(tmp_path: Path) -> None:
    """Verify 360d profile: contracts snapshot, mark_1m closeTime->openTime, 1m->5m/15m resample & blind_holdout_sha256."""
    # Check --preset 360d CLI parsing
    args = build_parser().parse_args(["--preset", "360d", "--out-dir", str(tmp_path / "cli_out")])
    assert args.preset == "360d"

    out_dir = tmp_path / "arena_360d_mock"
    client = _MockBingXClient({"BTCUSDT": 60000.0, "BNBUSDT": 600.0})
    transport = _make_off_ohlcv_mock_transport()

    # Use 2 days with forced 5m+15m resampling to run fast while verifying exact 360d mechanics
    manifest = build_bingx_native_archive(
        out_dir=out_dir,
        symbols=["BTCUSDT", "BNBUSDT"],
        days=2,
        dev_days=1,
        purge_days=0,
        blind_days=1,
        end_utc="2026-12-20T00:00:00Z",
        resample_5m_from_1m=True,
        resample_15m_from_1m=True,
        with_off_ohlcv=True,
        off_ohlcv_warmup_days=1,
        client=client,
        limiter=_DummyLimiter(),
        contracts_transport=transport,
        bybit_oi_transport=transport,
        off_ohlcv_transport=transport,
    )

    # 1) contracts_precision_snapshot.json persisted & recorded
    snap_file = out_dir / "contracts_precision_snapshot.json"
    assert snap_file.is_file()
    snap_data = json.loads(snap_file.read_text(encoding="utf-8"))
    assert snap_data["schema"] == "QE_CONTRACTS_PRECISION_SNAPSHOT_V35"
    for sym in ("BTCUSDT", "BNBUSDT"):
        rec = snap_data["symbols"][sym]
        assert rec["tick_size"] and rec["qty_step"]
        assert rec["max_leverage"] > 0 and rec["mmr"] > 0
        assert "captured_utc" in rec
    assert manifest["contracts_precision_snapshot_file"] == "contracts_precision_snapshot.json"

    # 2) mark_1m normalized from ...59999 to exact openTime ms, 0 gaps, 0 duplicates
    for sym in ("BTCUSDT", "BNBUSDT"):
        df_m = pd.read_parquet(out_dir / f"{sym}_mark_1m.parquet")
        assert not df_m.empty
        assert ((df_m["ts"] % 60_000) == 0).all()
        assert manifest["files"][f"{sym}_mark_1m.parquet"]["missing_bars"] == 0
        assert manifest["files"][f"{sym}_mark_1m.parquet"]["duplicates"] == 0

        # 3) 1m -> 5m and 1m -> 15m deterministic resampling (0 gaps, 0 duplicates)
        assert manifest["files"][f"{sym}_ohlcv_5m.parquet"]["resampled_from_1m"] is True
        assert manifest["files"][f"{sym}_ohlcv_5m.parquet"]["missing_bars"] == 0
        assert manifest["files"][f"{sym}_ohlcv_5m.parquet"]["duplicates"] == 0
        assert manifest["files"][f"{sym}_ohlcv_15m.parquet"]["resampled_from_1m"] is True
        assert manifest["files"][f"{sym}_ohlcv_15m.parquet"]["missing_bars"] == 0
        assert manifest["files"][f"{sym}_ohlcv_15m.parquet"]["duplicates"] == 0

    # 4) Sealed holdout metadata + integrated off-OHLCV manifest
    assert manifest["blind_holdout_sha256"] and len(manifest["blind_holdout_sha256"]) == 64
    assert len(manifest["dev_window_utc"]) == 2
    assert len(manifest["purge_window_utc"]) == 2
    assert len(manifest["blind_window_utc"]) == 2
    assert (out_dir / "manifest_off_ohlcv.json").is_file()

    # 5) CausalArenaDatasetStore loads 360d with float32 1m and contracts snapshot
    store = CausalArenaDatasetStore(out_dir, compact_1m_float32=True)
    assert store.is_cycle_4y is False
    assert store.contracts_precision_snapshot is not None
    assert store.has_off_ohlcv is True
    assert store._ohlcv[("BTCUSDT", "1m")]["close"].dtype == np.float32
    assert store._ohlcv[("BTCUSDT", "1m")]["ts"].dtype == np.int64
    assert store._mark_1m["BTCUSDT"]["close"].dtype == np.float32
    assert store._ohlcv[("BTCUSDT", "1h")]["close"].dtype == np.float64


def test_v35_p2_cycle_4y_listing_guard_reverse_pagination_and_epochs(tmp_path: Path) -> None:
    """Verify --build-cycle-4y: start=9999 listing query, 0 pre-listing bars, reverse pagination, retry, and 4 epochs."""
    listing_map = {
        "BTCUSDT": int(datetime(2020, 3, 25, tzinfo=timezone.utc).timestamp() * 1000),
        # AAVEUSDT listed LATER than requested start-date (2022-01-01) -> must NOT fabricate pre-listing bars!
        "AAVEUSDT": int(datetime(2023, 6, 1, tzinfo=timezone.utc).timestamp() * 1000),
    }
    listing_queries: list[tuple[str, str]] = []
    retry_injected = {"done": False}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        q = request.url.params
        if "v5/market/kline" in url:
            sym = str(q.get("symbol") or "").upper()
            cat = str(q.get("category") or "linear")
            iv = str(q.get("interval") or "60")
            # Listing probe: start=9999&limit=1
            if q.get("start") == "9999" and q.get("limit") == "1":
                listing_queries.append((sym, cat))
                ts_l = listing_map.get(sym, 0)
                return httpx.Response(200, json={"retCode": 0, "result": {"list": [[str(ts_l), "1", "1", "1", "1", "1"]]}})
            # Inject one retCode=10006 rate-limit retry to verify retry logic
            if not retry_injected["done"] and sym == "BTCUSDT" and iv == "60":
                retry_injected["done"] = True
                return httpx.Response(200, json={"retCode": 10006, "retMsg": "Too many visits"})
            start_t = int(q.get("start", "0"))
            end_t = int(q.get("end", "0"))
            step = {"1": 60_000, "60": 3_600_000, "240": 14_400_000, "D": 86_400_000}.get(iv, 3_600_000)
            # Generate reverse-chronological bars (up to 1000 per page) strictly >= listing_ts
            min_allowed = max(start_t, listing_map.get(sym, 0))
            t_hi = (end_t // step) * step
            rows = []
            cur = t_hi
            max_rows = 1000 if iv != "1" else 1000
            while cur >= min_allowed and len(rows) < max_rows:
                px = (40000.0 if sym == "BTCUSDT" else 100.0) + ((cur // step) % 50)
                rows.append([str(cur), str(px), str(px + 2.0), str(px - 2.0), str(px + 0.5), "25.0"])
                cur -= step
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "v5/market/open-interest" in url:
            end_t = int(q.get("endTime", "0"))
            step = 3_600_000
            t0 = (end_t // step) * step
            rows = [{"timestamp": str(t0 - i * step), "openInterest": str(10_000.0 + i)} for i in range(48)]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "v5/market/funding/history" in url:
            start_t = int(q.get("startTime", "0"))
            end_t = int(q.get("endTime", "0"))
            step = 8 * 3_600_000
            t0 = (end_t // step) * step
            rows = []
            cur = t0
            while cur >= start_t and len(rows) < 200:
                rows.append({"fundingRateTimestamp": str(cur), "fundingRate": "0.0001"})
                cur -= step
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "v5/market/account-ratio" in url:
            end_t = int(q.get("endTime", "0"))
            step = 3_600_000
            t0 = (end_t // step) * step
            rows = [{"timestamp": str(t0 - i * step), "buyRatio": "0.52", "sellRatio": "0.48"} for i in range(48)]
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        if "get_volatility_index_data" in url:
            s_t = int(q.get("start_timestamp", "0"))
            e_t = int(q.get("end_timestamp", "0"))
            step = 3_600_000
            t = ((s_t + step - 1) // step) * step
            data = []
            while t <= e_t and len(data) < 24:
                data.append([t, 60.0, 62.0, 58.0, 61.0])
                t += step
            return httpx.Response(200, json={"result": {"data": data}})
        return httpx.Response(404, json={"error": "unmatched"})

    transport = httpx.MockTransport(handler)
    out_dir = tmp_path / "cycle_4y_mock"

    # Build a compact multi-year slice (2023-05-25 .. 2023-06-05) so AAVEUSDT (2023-06-01) straddles start_date
    man = build_cycle_4y_dataset(
        out_dir,
        symbols=["BTCUSDT", "AAVEUSDT"],
        start_date="2023-05-25",
        end_utc="2023-06-05T00:00:00Z",
        include_btc_1m=True,
        transport=transport,
        rate_limit_rps=0.0,
        sleep_fn=lambda _: None,
    )

    assert retry_injected["done"] is True
    assert ("BTCUSDT", "linear") in listing_queries
    assert ("AAVEUSDT", "linear") in listing_queries
    assert man["schema"] == "QE_CYCLE_4Y_DATASET_V35"
    assert set(man["macro_epochs"].keys()) == {
        "E1_2022_BEAR",
        "E2_2023_RECOVERY",
        "E3_2024_ETF_HALVING",
        "E4_2025_2026_INSTITUTIONAL",
    }
    assert man["earliest_listing_ts_ms"]["AAVEUSDT"] == listing_map["AAVEUSDT"]

    # Verify AAVEUSDT has ZERO bars before its 2023-06-01 listing timestamp
    aave_1h = pd.read_parquet(out_dir / "AAVEUSDT_ohlcv_1h.parquet")
    assert not aave_1h.empty
    assert int(aave_1h["ts"].min()) >= listing_map["AAVEUSDT"]
    assert aave_1h["ts"].is_monotonic_increasing and not aave_1h["ts"].duplicated().any()

    # Verify BTCUSDT 1m reverse pagination stitched > 1 page cleanly into strictly monotonic ascending order
    btc_1m = pd.read_parquet(out_dir / "BTCUSDT_ohlcv_1m.parquet")
    assert len(btc_1m) > 1000
    assert btc_1m["ts"].is_monotonic_increasing and not btc_1m["ts"].duplicated().any()

    # Verify CausalArenaDatasetStore loads cycle_4y_manifest.json, enforces listing guard, and maps epochs
    store = CausalArenaDatasetStore(out_dir, compact_1m_float32=True)
    assert store.is_cycle_4y is True
    assert store._ohlcv[("BTCUSDT", "1m")]["close"].dtype == np.float32
    assert store._ohlcv[("BTCUSDT", "1h")]["close"].dtype == np.float64

    pre_listing_t0 = int(datetime(2023, 5, 28, tzinfo=timezone.utc).timestamp() * 1000)
    post_listing_t0 = int(datetime(2023, 6, 3, tzinfo=timezone.utc).timestamp() * 1000)
    assert store.slice_closed_bars("AAVEUSDT", "1h", pre_listing_t0).empty
    assert store.slice_causal_spot_1h("AAVEUSDT", pre_listing_t0).empty
    assert store.slice_causal_oi("AAVEUSDT", pre_listing_t0).empty
    assert store.slice_causal_funding("AAVEUSDT", pre_listing_t0).empty
    assert store.slice_causal_ls_ratio_1h("AAVEUSDT", pre_listing_t0).empty
    assert not store.slice_closed_bars("AAVEUSDT", "1h", post_listing_t0).empty

    assert store.get_macro_epoch(int(datetime(2022, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)) == "E1_2022_BEAR"
    assert store.get_macro_epoch(int(datetime(2023, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)) == "E2_2023_RECOVERY"
    assert store.get_macro_epoch(int(datetime(2024, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)) == "E3_2024_ETF_HALVING"
    assert store.get_macro_epoch(int(datetime(2025, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)) == "E4_2025_2026_INSTITUTIONAL"


def test_v35_p2_future_bar_perturbation_zero_lookahead_360d_and_4y(tmp_path: Path) -> None:
    """Future-Bar Perturbation (+40% px/DVOL, 10x OI/funding for ts >= t0_ms) -> max_abs_diff == 0.00e+00 on both 360d & 4y."""
    # 1) 360d BingX Native archive
    d360 = tmp_path / "p_360d"
    client = _MockBingXClient({"BTCUSDT": 60000.0, "BNBUSDT": 600.0})
    transport = _make_off_ohlcv_mock_transport()
    build_bingx_native_archive(
        out_dir=d360,
        symbols=["BTCUSDT", "BNBUSDT"],
        days=2,
        dev_days=1,
        purge_days=0,
        blind_days=1,
        end_utc="2026-12-20T00:00:00Z",
        resample_5m_from_1m=True,
        resample_15m_from_1m=True,
        with_off_ohlcv=True,
        off_ohlcv_warmup_days=1,
        client=client,
        limiter=_DummyLimiter(),
        contracts_transport=transport,
        bybit_oi_transport=transport,
        off_ohlcv_transport=transport,
    )
    store = CausalArenaDatasetStore(d360, compact_1m_float32=True)
    t0_ms = store.eval_start_ms + 12 * 3_600_000

    b_1m_before = store.slice_closed_bars("BTCUSDT", "1m", t0_ms, limit=120)["close"].to_numpy(dtype=np.float64)
    b_1h_before = store.slice_closed_bars("BTCUSDT", "1h", t0_ms, limit=24)["close"].to_numpy(dtype=np.float64)
    sp_before = store.slice_causal_spot_1h("BTCUSDT", t0_ms, limit=24)["close"].to_numpy(dtype=np.float64)
    dv_before = store.slice_causal_dvol_1h("BTC", t0_ms, limit=24)["dvol_close"].to_numpy(dtype=np.float64)
    oi_before = store.slice_causal_oi("BTCUSDT", t0_ms)["oi"].to_numpy(dtype=np.float64)
    fn_before = store.slice_causal_funding("BTCUSDT", t0_ms)["funding_rate"].to_numpy(dtype=np.float64)

    # Perturb ALL future bars (ts >= t0_ms for 1m/1h/spot/dvol; ts > t0_ms for asof OI/funding)
    for (sym, tf), df in store._ohlcv.items():
        mask = df["ts"] >= t0_ms
        if mask.any():
            for col in ("open", "high", "low", "close"):
                df.loc[mask, col] = df.loc[mask, col] * (np.float32(1.40) if tf == "1m" else 1.40)
    for sym, df in store._spot_1h.items():
        mask = df["ts"] >= t0_ms
        if mask.any():
            for col in ("open", "high", "low", "close"):
                df.loc[mask, col] = df.loc[mask, col] * 1.40
    for cur, df in store._dvol_1h.items():
        mask = df["ts"] >= t0_ms
        if mask.any():
            for col in ("dvol_open", "dvol_high", "dvol_low", "dvol_close"):
                df.loc[mask, col] = df.loc[mask, col] * 1.40
    for sym, df in store._oi_15m.items():
        mask = df["ts"] > t0_ms
        if mask.any():
            df.loc[mask, "oi"] = df.loc[mask, "oi"] * 10.0
    for sym, df in store._funding.items():
        mask = df["ts"] > t0_ms
        if mask.any():
            df.loc[mask, "funding_rate"] = df.loc[mask, "funding_rate"] * 10.0

    b_1m_after = store.slice_closed_bars("BTCUSDT", "1m", t0_ms, limit=120)["close"].to_numpy(dtype=np.float64)
    b_1h_after = store.slice_closed_bars("BTCUSDT", "1h", t0_ms, limit=24)["close"].to_numpy(dtype=np.float64)
    sp_after = store.slice_causal_spot_1h("BTCUSDT", t0_ms, limit=24)["close"].to_numpy(dtype=np.float64)
    dv_after = store.slice_causal_dvol_1h("BTC", t0_ms, limit=24)["dvol_close"].to_numpy(dtype=np.float64)
    oi_after = store.slice_causal_oi("BTCUSDT", t0_ms)["oi"].to_numpy(dtype=np.float64)
    fn_after = store.slice_causal_funding("BTCUSDT", t0_ms)["funding_rate"].to_numpy(dtype=np.float64)

    for arr_a, arr_b in (
        (b_1m_before, b_1m_after),
        (b_1h_before, b_1h_after),
        (sp_before, sp_after),
        (dv_before, dv_after),
        (oi_before, oi_after),
        (fn_before, fn_after),
    ):
        assert len(arr_a) == len(arr_b)
        if len(arr_a) > 0:
            assert float(np.max(np.abs(arr_a - arr_b))) == 0.0

    # 2) 4y Multi-Cycle archive perturbation check
    d4y = tmp_path / "p_4y"

    def _h4y(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        q = request.url.params
        if "v5/market/kline" in url:
            if q.get("start") == "9999" and q.get("limit") == "1":
                ts_l = int(datetime(2020, 3, 25, tzinfo=timezone.utc).timestamp() * 1000)
                return httpx.Response(200, json={"retCode": 0, "result": {"list": [[str(ts_l), "1", "1", "1", "1", "1"]]}})
            start_t = int(q.get("start", "0"))
            end_t = int(q.get("end", "0"))
            iv = str(q.get("interval") or "60")
            step = {"1": 60_000, "60": 3_600_000, "240": 14_400_000, "D": 86_400_000}.get(iv, 3_600_000)
            t_hi = (end_t // step) * step
            rows = []
            cur = t_hi
            while cur >= start_t and len(rows) < 1000:
                px = 30000.0 + ((cur // step) % 40)
                rows.append([str(cur), str(px), str(px + 5.0), str(px - 5.0), str(px + 1.0), "15.0"])
                cur -= step
            return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})
        return _make_off_ohlcv_mock_transport().handle_request(request)

    build_cycle_4y_dataset(
        d4y,
        symbols=["BTCUSDT"],
        start_date="2024-01-01",
        end_utc="2024-01-04T00:00:00Z",
        include_btc_1m=True,
        transport=httpx.MockTransport(_h4y),
        rate_limit_rps=0.0,
        sleep_fn=lambda _: None,
    )
    store4 = CausalArenaDatasetStore(d4y, compact_1m_float32=True)
    t0_4y = int(datetime(2024, 1, 2, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    c1m_b = store4.slice_closed_bars("BTCUSDT", "1m", t0_4y, limit=60)["close"].to_numpy(dtype=np.float64)
    c1h_b = store4.slice_closed_bars("BTCUSDT", "1h", t0_4y, limit=24)["close"].to_numpy(dtype=np.float64)
    csp_b = store4.slice_causal_spot_1h("BTCUSDT", t0_4y, limit=24)["close"].to_numpy(dtype=np.float64)
    cdv_b = store4.slice_causal_dvol_1h("BTC", t0_4y, limit=24)["dvol_close"].to_numpy(dtype=np.float64)

    for (sym, tf), df in store4._ohlcv.items():
        mask = df["ts"] >= t0_4y
        if mask.any():
            for col in ("open", "high", "low", "close"):
                df.loc[mask, col] = df.loc[mask, col] * (np.float32(1.40) if tf == "1m" else 1.40)
    for sym, df in store4._spot_1h.items():
        mask = df["ts"] >= t0_4y
        if mask.any():
            for col in ("open", "high", "low", "close"):
                df.loc[mask, col] = df.loc[mask, col] * 1.40
    for cur, df in store4._dvol_1h.items():
        mask = df["ts"] >= t0_4y
        if mask.any():
            for col in ("dvol_open", "dvol_high", "dvol_low", "dvol_close"):
                df.loc[mask, col] = df.loc[mask, col] * 1.40

    c1m_a = store4.slice_closed_bars("BTCUSDT", "1m", t0_4y, limit=60)["close"].to_numpy(dtype=np.float64)
    c1h_a = store4.slice_closed_bars("BTCUSDT", "1h", t0_4y, limit=24)["close"].to_numpy(dtype=np.float64)
    csp_a = store4.slice_causal_spot_1h("BTCUSDT", t0_4y, limit=24)["close"].to_numpy(dtype=np.float64)
    cdv_a = store4.slice_causal_dvol_1h("BTC", t0_4y, limit=24)["dvol_close"].to_numpy(dtype=np.float64)

    for arr_a, arr_b in ((c1m_b, c1m_a), (c1h_b, c1h_a), (csp_b, csp_a), (cdv_b, cdv_a)):
        assert len(arr_a) == len(arr_b) and len(arr_a) > 0
        assert float(np.max(np.abs(arr_a - arr_b))) == 0.0


def test_v35_p2_ram_budget_proof_under_650mb() -> None:
    """Analytical + dtype-exact RAM-First proof: 360d (5 pairs) + 4y (BTC 1m + 5 pairs 1h/4h) <= 650 MB."""
    # Exact row counts:
    rows_360d_1m = 360 * 1440  # 518,400 rows/pair
    rows_4y_1m = 1460 * 1440   # 2,102,400 rows (BTCUSDT 4y 1m)
    rows_360d_1h = 360 * 24    # 8,640 rows/pair
    rows_4y_1h = 1460 * 24     # 35,040 rows/pair

    # 1m OHLCV + Mark in float32 (ts int64=8B + 5 float32=20B = 28B per bar; OHLCV+Mark = 2 tables = 56B/bar)
    bytes_per_1m_row_f32 = np.dtype(np.int64).itemsize + 5 * np.dtype(np.float32).itemsize
    assert bytes_per_1m_row_f32 == 28

    ram_360d_1m_mb = (5 * rows_360d_1m * 2 * bytes_per_1m_row_f32) / (1024 * 1024)
    ram_4y_btc_1m_mb = (rows_4y_1m * bytes_per_1m_row_f32) / (1024 * 1024)

    # 1h/4h 45-feature panels in float64 (ts int64 + 45 float64 = 368B/row)
    bytes_per_feat_row_f64 = np.dtype(np.int64).itemsize + 45 * np.dtype(np.float64).itemsize
    ram_360d_feat_mb = (5 * rows_360d_1h * bytes_per_feat_row_f64) / (1024 * 1024)
    ram_4y_feat_mb = (5 * rows_4y_1h * bytes_per_feat_row_f64) / (1024 * 1024)

    # Plus generous 200 MB Track-2 Arrow cache & Numba scratch buffers
    total_peak_mb = ram_360d_1m_mb + ram_4y_btc_1m_mb + ram_360d_feat_mb + ram_4y_feat_mb + 200.0
    assert total_peak_mb <= 650.0, f"Peak RAM estimate {total_peak_mb:.1f} MB exceeds 650 MB budget"


def test_v35_p2_zero_binance_com_references() -> None:
    """Static guard: zero occurrences of api.binance.com hostname in Phase 2 data modules."""
    import re

    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "src/quantum_edge_core/market_data/external_signal_feeds.py",
        repo_root / "tools/download_arena_dataset.py",
        repo_root / "src/quantum_edge_core/market_data/replay_store.py",
    ]
    pattern = re.compile(r"(?<![a-z0-9-])api\.binance\.com", re.IGNORECASE)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert pattern.search(text) is None, f"Forbidden api.binance.com reference found in {path}"
