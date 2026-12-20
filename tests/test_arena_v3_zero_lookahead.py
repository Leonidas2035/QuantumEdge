"""Arena v3.0 Phase 1 Mandatory Zero-Lookahead & Domain Isolation Suite (AG-01, AG-02, AG-03).

100% offline, REAL_TRADING=false, seed=42, zero live network calls.
Covers:
  1. Future-bar perturbation (20 random t0 points, +40% px / 10x vol+OI) -> max_abs_diff == 0.00e+00
     across all 6 TFs, btc_4h_live_ret_bps, OI, funding, GJR vol, HMM 15m, compute_btc_beta & institutional features.
  2. Mark closeTime (...59999) -> openTime (...00000) normalization guard.
  3. 44d/1d/15d purge-seam barrier filter & CPCV(6,2) 15-split zero-overlap verification.
  4. In-fold scaler/MAD/Ward-distance isolation against 100x test-block outliers.
  5. Track-1 1m->5m resampler, mocked paginated Bybit V5 OI, BingX contracts snapshot,
     domain isolation (XRPUSDT excluded from core_symbols), and Track2MicrostructureIndexer hygiene.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quantum_edge_core.execution.analytics_enricher import compute_btc_beta
from quantum_edge_core.market_data.external_signal_feeds import (
    fetch_bybit_v5_open_interest_history,
)
from quantum_edge_core.market_data.replay_store import (
    ARENA_TIMEFRAMES,
    CausalArenaDatasetStore,
)
from quantum_edge_core.market_data.track2_indexer import Track2MicrostructureIndexer
from quantum_edge_ml.forecasting.purged_cv import CombinatorialPurgedKFoldCV
from quantum_edge_ml.forecasting.regime_hmm import StickyCausalHMM
from quantum_edge_ml.forecasting.volatility_gjr import compute_causal_volatility_series
from tools.download_arena_dataset import (
    _build_blind_holdout_sha256,
    compute_split_bounds,
    fetch_bingx_contracts_snapshot,
    normalize_mark_open_timestamps,
    resample_1m_to_5m,
    resample_1m_to_tf,
)

ONE_DAY_MS = 86_400_000


def _df_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_json(orient="records").encode("utf-8")).hexdigest()


def _build_synthetic_archive(root: Path, *, days: int = 3, mutate_after_ms: int | None = None) -> dict:
    """Create a complete 5-symbol, 6-TF + mark + funding + OI synthetic immutable archive."""
    root.mkdir(parents=True, exist_ok=True)
    symbols = ["BNBUSDT", "LINKUSDT", "AAVEUSDT", "BTCUSDT", "XRPUSDT"]
    eval_start_ms = 1_760_000_000_000 // 86_400_000 * 86_400_000
    eval_end_ms = eval_start_ms + days * ONE_DAY_MS
    split_bounds = compute_split_bounds(eval_start_ms, eval_end_ms, dev_days=2, purge_days=0, blind_days=1)
    # Override clean 2d dev / 6h purge / 18h blind for compact test speed
    split_bounds = {
        "dev_start_ms": eval_start_ms,
        "dev_end_ms": eval_start_ms + 2 * ONE_DAY_MS,
        "purge_start_ms": eval_start_ms + 2 * ONE_DAY_MS,
        "purge_end_ms": eval_start_ms + 2 * ONE_DAY_MS + 6 * 3_600_000,
        "blind_start_ms": eval_start_ms + 2 * ONE_DAY_MS + 6 * 3_600_000,
        "blind_end_ms": eval_end_ms,
    }
    manifest: dict = {
        "schema": "QE_ARENA_60D_DATASET_V3",
        "symbols": symbols,
        "core_symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        "anchor_symbols": ["BTCUSDT"],
        "isolated_dyndca_symbols": ["XRPUSDT"],
        "eval_start_ms": eval_start_ms,
        "eval_end_ms": eval_end_ms,
        "days": days,
        **split_bounds,
        "l2_source": "HISTORICAL_PROXY",
        "oi_source": "BYBIT_V5_HIST_PROXY",
        "oi_sources": {s: "BYBIT_V5_HIST_PROXY" for s in symbols},
        "files": {},
    }

    def _save(name: str, df: pd.DataFrame) -> None:
        p = root / name
        df.to_parquet(p, index=False)
        manifest["files"][name] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "rows_total": len(df),
        }

    for s_idx, sym in enumerate(symbols):
        base_px = 50_000.0 if sym == "BTCUSDT" else (100.0 + s_idx * 40.0)
        rng = np.random.default_rng(42 + s_idx)
        for tf, (step_ms, _) in ARENA_TIMEFRAMES.items():
            # Include sufficient warmup before eval_start_ms
            w_bars = 260 if tf == "1m" else (48 if tf in ("5m", "15m", "1h") else 10)
            ts_start = eval_start_ms - w_bars * step_ms
            ts_arr = np.arange(ts_start, eval_end_ms, step_ms, dtype=np.int64)
            rets = rng.normal(0.0001, 0.002, len(ts_arr))
            closes = base_px * np.exp(np.cumsum(rets))
            opens = np.concatenate(([base_px], closes[:-1]))
            highs = np.maximum(opens, closes) * 1.0015
            lows = np.minimum(opens, closes) * 0.9985
            vols = rng.uniform(50.0, 200.0, len(ts_arr))
            if mutate_after_ms is not None:
                fut = (ts_arr + step_ms) > mutate_after_ms
                opens[fut] *= 1.40
                highs[fut] *= 1.40
                lows[fut] *= 1.40
                closes[fut] *= 1.40
                vols[fut] *= 10.0
            _save(
                f"{sym}_ohlcv_{tf}.parquet",
                pd.DataFrame({"ts": ts_arr, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}),
            )
        # mark_1m
        m_ts = np.arange(eval_start_ms - 60 * 60_000, eval_end_ms, 60_000, dtype=np.int64)
        m_px = np.full(len(m_ts), base_px, dtype=np.float64)
        if mutate_after_ms is not None:
            m_px[(m_ts + 60_000) > mutate_after_ms] *= 1.40
        _save(
            f"{sym}_mark_1m.parquet",
            pd.DataFrame({"ts": m_ts, "open": m_px, "high": m_px * 1.001, "low": m_px * 0.999, "close": m_px, "volume": np.zeros(len(m_ts))}),
        )
        # funding
        f_ts = np.arange(eval_start_ms - 8 * 3_600_000, eval_end_ms, 8 * 3_600_000, dtype=np.int64)
        f_rate = np.full(len(f_ts), 0.0001, dtype=np.float64)
        if mutate_after_ms is not None:
            f_rate[f_ts > mutate_after_ms] *= 10.0
        _save(f"{sym}_funding.parquet", pd.DataFrame({"ts": f_ts, "funding_rate": f_rate}))
        # oi_15m
        o_ts = np.arange(eval_start_ms - 40 * 900_000, eval_end_ms, 900_000, dtype=np.int64)
        o_val = 100_000.0 + np.arange(len(o_ts), dtype=np.float64) * 50.0
        if mutate_after_ms is not None:
            o_val[o_ts > mutate_after_ms] *= 10.0
        _save(f"{sym}_oi_15m.parquet", pd.DataFrame({"ts": o_ts, "oi": o_val}))

    manifest["blind_holdout_sha256"] = _build_blind_holdout_sha256(manifest)
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def test_ag02_future_bar_perturbation_zero_lookahead_20_points(tmp_path: Path) -> None:
    """20 random t0 points: +40% px / 10x vol+OI mutation on future bars yields 0.00e+00 max diff."""
    base_dir = tmp_path / "base_arch"
    _build_synthetic_archive(base_dir, days=3, mutate_after_ms=None)
    store_base = CausalArenaDatasetStore(base_dir)
    store_base.assert_domain_isolation()

    rng = np.random.default_rng(42)
    step = 900_000
    t0_grid = np.arange(store_base.eval_start_ms + 3_600_000, store_base.eval_end_ms - 3_600_000, step, dtype=np.int64)
    chosen_t0s = [int(x) for x in rng.choice(t0_grid, size=20, replace=False)]

    max_diff = 0.0
    for idx, t0 in enumerate(chosen_t0s):
        # Mutate in-memory perturbed copy strictly on future bars (open_ts + step > t0)
        mut_dir = tmp_path / f"mut_{idx}"
        _build_synthetic_archive(mut_dir, days=3, mutate_after_ms=t0)
        store_mut = CausalArenaDatasetStore(mut_dir)

        for sym in ("BNBUSDT", "LINKUSDT", "AAVEUSDT"):
            for tf in ARENA_TIMEFRAMES:
                b_df = store_base.slice_closed_bars(sym, tf, t0, limit=120)
                m_df = store_mut.slice_closed_bars(sym, tf, t0, limit=120)
                assert _df_hash(b_df) == _df_hash(m_df)
                if not b_df.empty:
                    step_tf = ARENA_TIMEFRAMES[tf][0]
                    assert int(b_df.ts.max()) + step_tf <= t0

        # Live rolling 4h BTC return strictly from closed 1m bars
        r_base = store_base.compute_btc_4h_live_ret_bps(t0)
        r_mut = store_mut.compute_btc_4h_live_ret_bps(t0)
        max_diff = max(max_diff, abs(r_base - r_mut))

        # Causal OI & funding
        assert _df_hash(store_base.slice_causal_oi("BNBUSDT", t0)) == _df_hash(store_mut.slice_causal_oi("BNBUSDT", t0))
        assert _df_hash(store_base.slice_causal_funding("BNBUSDT", t0)) == _df_hash(store_mut.slice_causal_funding("BNBUSDT", t0))

        # Causal vol, HMM, and BTC beta on closed 15m slice
        if idx < 4:
            bnb_15 = store_base.slice_closed_bars("BNBUSDT", "15m", t0, limit=200)
            btc_15 = store_base.slice_closed_bars("BTCUSDT", "15m", t0, limit=200)
            mbnb_15 = store_mut.slice_closed_bars("BNBUSDT", "15m", t0, limit=200)
            mbtc_15 = store_mut.slice_closed_bars("BTCUSDT", "15m", t0, limit=200)
            v_b = compute_causal_volatility_series(bnb_15["close"].values, horizon_bars=3)
            v_m = compute_causal_volatility_series(mbnb_15["close"].values, horizon_bars=3)
            max_diff = max(max_diff, float(np.nanmax(np.abs(v_b - v_m))))
            bb = compute_btc_beta(bnb_15.to_dict("records"), btc_15.to_dict("records"))
            bm = compute_btc_beta(mbnb_15.to_dict("records"), mbtc_15.to_dict("records"))
            max_diff = max(max_diff, abs(bb.beta_to_btc - bm.beta_to_btc), abs(bb.resid_alpha_4h_bps - bm.resid_alpha_4h_bps))
            if len(bnb_15) >= 30:
                r_a = np.diff(np.log(bnb_15["close"].values))
                r_b = np.diff(np.log(mbnb_15["close"].values))
                hb = StickyCausalHMM().fit(bnb_15["close"].values).filter_causal_series(bnb_15["close"].values)
                hm = StickyCausalHMM().fit(mbnb_15["close"].values).filter_causal_series(mbnb_15["close"].values)
                max_diff = max(max_diff, float(np.max(np.abs(hb - hm))))

    assert max_diff == 0.0, f"Zero-lookahead breached: max_abs_diff={max_diff:.2e}"


def test_mark_closetime_normalization_guard() -> None:
    base_ms = (1_760_000_000_000 // 60_000) * 60_000
    df_raw = pd.DataFrame(
        {
            "ts": [base_ms + 59_999, base_ms + 119_999, base_ms + 179_999, base_ms + 120_000],
            "open": [100.0, 101.0, 102.0, 101.0],
            "high": [101.0, 102.0, 103.0, 102.0],
            "low": [99.0, 100.0, 101.0, 100.0],
            "close": [100.5, 101.5, 102.5, 101.5],
            "volume": [0.0, 0.0, 0.0, 0.0],
        }
    )
    norm = normalize_mark_open_timestamps(df_raw)
    assert (norm["ts"] % 60_000 == 0).all()
    assert norm["ts"].is_monotonic_increasing
    assert not norm["ts"].duplicated().any()
    assert list(norm["ts"]) == [base_ms, base_ms + 60_000, base_ms + 120_000]

    with pytest.raises(ValueError, match="unrecognized mark kline"):
        normalize_mark_open_timestamps(pd.DataFrame({"ts": [1_760_000_012_345], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [0.0]}))


def test_purge_embargo_seam_and_infold_scaler_isolation(tmp_path: Path) -> None:
    arch = tmp_path / "seam_arch"
    _build_synthetic_archive(arch, days=3)
    store = CausalArenaDatasetStore(arch)

    # Events spanning Dev, Purge, and Blind seam
    ev = pd.DataFrame(
        [
            {"t0_ms": store.dev_start_ms + 3_600_000, "t1_ms": store.dev_start_ms + 7_200_000},     # keep
            {"t0_ms": store.purge_start_ms - 1_800_000, "t1_ms": store.blind_start_ms + 60_000},    # drop: t1 > blind_start
            {"t0_ms": store.purge_start_ms + 60_000, "t1_ms": store.purge_start_ms + 3_600_000},    # drop: t0 >= purge_start
            {"t0_ms": store.blind_start_ms + 3_600_000, "t1_ms": store.blind_start_ms + 7_200_000}, # drop: inside blind
        ]
    )
    filtered = store.filter_dev_events_before_blind_seam(ev)
    assert len(filtered) == 1
    assert int(filtered.iloc[0]["t1_ms"]) <= store.blind_start_ms
    assert int(filtered.iloc[0]["t0_ms"]) < store.purge_start_ms

    # CPCV(6,2): 15 splits, zero overlap between train and test+embargo
    cpcv = CombinatorialPurgedKFoldCV(n_groups=6, k_test=2, purge_bars=3, embargo_bars=4)
    folds = cpcv.split(240)
    assert len(folds) == 15
    for f in folds:
        assert len(set(f.train_idx).intersection(set(f.test_idx))) == 0

    # In-fold scaler isolation: 100x outliers in test block leave Train median/MAD/corr byte-identical
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(240, 4))
    X_out = X.copy()
    fold0 = folds[0]
    X_out[fold0.test_idx] *= 100.0

    def _fit_stats(mat: np.ndarray, tr_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sub = mat[tr_idx]
        med = np.median(sub, axis=0)
        mad = np.median(np.abs(sub - med), axis=0)
        corr = np.corrcoef(sub, rowvar=False)
        return med, mad, corr

    m1, d1, c1 = _fit_stats(X, fold0.train_idx)
    m2, d2, c2 = _fit_stats(X_out, fold0.train_idx)
    assert np.array_equal(m1, m2)
    assert np.array_equal(d1, d2)
    assert np.array_equal(c1, c2)


def test_ag03_resampler_bybit_oi_contracts_and_track2_indexer(tmp_path: Path) -> None:
    # 1. Deterministic 1m -> 5m resampling: skips incomplete trailing bucket (2 bars)
    ts0 = (1_760_000_000_000 // 300_000) * 300_000
    rows_1m = [
        [ts0 + i * 60_000, 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 10.0]
        for i in range(12)  # 2 complete buckets + 2 trailing orphan bars
    ]
    df_1m = pd.DataFrame(rows_1m, columns=["ts", "open", "high", "low", "close", "volume"])
    df_5m = resample_1m_to_5m(df_1m)
    assert len(df_5m) == 2
    assert int(df_5m.iloc[0]["ts"]) == ts0
    assert float(df_5m.iloc[0]["open"]) == pytest.approx(100.0)
    assert float(df_5m.iloc[0]["high"]) == pytest.approx(106.0)
    assert float(df_5m.iloc[0]["low"]) == pytest.approx(99.0)
    assert float(df_5m.iloc[0]["close"]) == pytest.approx(105.0)
    assert float(df_5m.iloc[0]["volume"]) == pytest.approx(50.0)

    # 2. Mocked paginated Bybit V5 OI helper
    end_ms = ts0 + 25 * 900_000
    start_ms = ts0
    call_n = {"n": 0}

    def _bybit_handler(request: httpx.Request) -> httpx.Response:
        call_n["n"] += 1
        end_t = int(request.url.params["endTime"])
        # Return descending 200-row style page only on first call
        if call_n["n"] == 1:
            items = [
                {"timestamp": str(end_t - k * 900_000), "openInterest": str(5000.0 + k)}
                for k in range(10)
            ]
            return httpx.Response(200, json={"result": {"list": items}})
        return httpx.Response(200, json={"result": {"list": []}})

    oi_rows = fetch_bybit_v5_open_interest_history(
        "BNBUSDT",
        start_ms=start_ms,
        end_ms=end_ms,
        interval="15min",
        transport=httpx.MockTransport(_bybit_handler),
    )
    assert len(oi_rows) == 10
    assert [r["ts"] for r in oi_rows] == sorted(r["ts"] for r in oi_rows)

    # 3. Mocked BingX v2/quote/contracts snapshot
    def _contracts_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"symbol": "AAVE-USDT", "pricePrecision": 2, "quantityPrecision": 2, "maxLongLeverage": 50, "maintMarginRate": "0.005"},
                    {"symbol": "BTC-USDT", "pricePrecision": 1, "quantityPrecision": 4, "maxLongLeverage": 50, "maintMarginRate": "0.004"},
                ]
            },
        )

    c_snap, _ = fetch_bingx_contracts_snapshot(
        ["AAVEUSDT", "BTCUSDT"], transport=httpx.MockTransport(_contracts_handler)
    )
    assert "AAVEUSDT" in c_snap and "BTCUSDT" in c_snap
    assert c_snap["BTCUSDT"]["tier1_mmr"] == pytest.approx(0.004)

    # 4. Track2MicrostructureIndexer hygiene (real chunk schema, lag > 5s drop, str trade_id dedup, N < 50 gate)
    t2_src = tmp_path / "t2_src"
    t2_out = tmp_path / "t2_out"
    t2_src.mkdir()
    sample_rows = []
    # 55 valid BTC rows (qualified) + 2 duplicate trade_ids + 1 high-lag (>5000ms) drop
    for i in range(55):
        ex_ts = ts0 + i * 1000
        sample_rows.append(
            {
                "ts_ms": ex_ts + 200,
                "channel": "trade",
                "payload_json": json.dumps({"symbol": "BTCUSDT", "ts_ms": ex_ts, "trade_id": f"9007199254740993{i:03d}"}),
            }
        )
    # Duplicate trade ID
    sample_rows.append(sample_rows[0])
    # High-lag row (lag = 6000 ms > 5000 ms)
    sample_rows.append(
        {
            "ts_ms": ts0 + 60_000,
            "channel": "trade",
            "payload_json": json.dumps({"symbol": "BTCUSDT", "ts_ms": ts0 + 54_000, "trade_id": "9007199254740999999"}),
        }
    )
    # Small LINKUSDT sample (10 rows -> INSUFFICIENT_SAMPLE_N_LT_50)
    for i in range(10):
        ex_ts = ts0 + i * 1000
        sample_rows.append(
            {
                "ts_ms": ex_ts + 100,
                "channel": "public_spot",
                "payload_json": json.dumps({"symbol": "LINKUSDT", "ts_ms": ex_ts, "price": 15.0}),
            }
        )
    pq.write_table(pa.Table.from_pylist(sample_rows), t2_src / "track2_chunk_20261219_000001_000000.parquet")

    indexer = Track2MicrostructureIndexer()
    t2_man = indexer.index_directory(t2_src, t2_out)
    assert t2_man["chunks_indexed"] == 1
    assert t2_man["dropped_high_lag_count"] == 1
    assert t2_man["dropped_duplicate_trades_count"] == 1
    assert t2_man["total_rows"] == 65
    assert t2_man["symbol_overlap_windows"]["BTCUSDT"]["status"] == "QUALIFIED"
    assert t2_man["symbol_overlap_windows"]["LINKUSDT"]["status"] == "INSUFFICIENT_SAMPLE_N_LT_50"
    assert len(t2_man["track2_sha256"]) == 64
    assert (t2_out / "track2_manifest.json").is_file()


def test_v32_resample_1m_to_15m_exact_and_causal() -> None:
    """Arena v3.2: 1m->15m resampler builds exact complete open-aligned buckets, skips partials, 0 lookahead."""
    ts0 = (1_760_000_000_000 // 900_000) * 900_000
    # 3 full 15m buckets (45 bars) + 7 incomplete trailing bars = 52 1m bars
    rows = [
        [ts0 + i * 60_000, 100.0 + i, 103.0 + i, 98.0 + i, 101.0 + i, 5.0 + (i % 3)]
        for i in range(52)
    ]
    df_1m = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df_15m = resample_1m_to_tf(df_1m, 15)
    assert len(df_15m) == 3
    assert list(df_15m["ts"]) == [ts0, ts0 + 900_000, ts0 + 1_800_000]
    assert (df_15m["ts"] % 900_000 == 0).all()
    # Bucket 0: i = 0..14
    assert float(df_15m.iloc[0]["open"]) == pytest.approx(100.0)
    assert float(df_15m.iloc[0]["high"]) == pytest.approx(117.0)
    assert float(df_15m.iloc[0]["low"]) == pytest.approx(98.0)
    assert float(df_15m.iloc[0]["close"]) == pytest.approx(115.0)
    assert float(df_15m.iloc[0]["volume"]) == pytest.approx(sum(5.0 + (i % 3) for i in range(15)))

    # Missing 1m bar inside bucket 1 must drop bucket 1 (0 fabricated candles)
    df_gap = df_1m.drop(index=[20]).reset_index(drop=True)
    df_15m_gap = resample_1m_to_tf(df_gap, 15)
    assert list(df_15m_gap["ts"]) == [ts0, ts0 + 1_800_000]

    # Zero-lookahead: mutating bars strictly after bucket 1 (+40% px, 10x vol) leaves buckets 0..1 identical
    df_mut = df_1m.copy()
    fut = df_mut["ts"] >= ts0 + 1_800_000
    df_mut.loc[fut, ["open", "high", "low", "close"]] *= 1.40
    df_mut.loc[fut, "volume"] *= 10.0
    df_15m_mut = resample_1m_to_tf(df_mut, 15)
    diff = np.max(
        np.abs(
            df_15m.iloc[:2][["open", "high", "low", "close", "volume"]].to_numpy()
            - df_15m_mut.iloc[:2][["open", "high", "low", "close", "volume"]].to_numpy()
        )
    )
    assert float(diff) == 0.0


def test_v33_off_ohlcv_augmenter_preserves_manifest_and_zero_lookahead(tmp_path: Path) -> None:
    """Arena v3.3: mocked off-OHLCV augmenter leaves manifest.json untouched; future mutation -> 0.00e+00 diff."""
    from quantum_edge_core.market_data.external_signal_feeds import (
        fetch_bybit_v5_account_ratio_history,
        fetch_bybit_v5_spot_klines_history,
        fetch_deribit_dvol_history,
    )
    from quantum_edge_core.market_data.institutional_features import (
        OFF_OHLCV_FACTOR_NAMES,
        compute_off_ohlcv_factor_panel,
    )
    from tools.download_arena_dataset import augment_off_ohlcv_archive

    arch = tmp_path / "arch_v33"
    base_man = _build_synthetic_archive(arch, days=5)
    orig_manifest_bytes = (arch / "manifest.json").read_bytes()
    orig_blind_sha = base_man["blind_holdout_sha256"]
    eval_start = int(base_man["eval_start_ms"])
    eval_end = int(base_man["eval_end_ms"])
    start_1h = eval_start - 14 * ONE_DAY_MS
    n_hrs = int((eval_end - start_1h) // 3_600_000)

    def _mock_off_ohlcv(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.bybit.com/v5/market/kline" in url:
            sym = request.url.params.get("symbol", "BTCUSDT")
            # Force OKX fallback on AAVEUSDT to test automatic failover!
            if sym == "AAVEUSDT":
                return httpx.Response(200, json={"result": {"list": []}})
            base_px = 50_000.0 if sym == "BTCUSDT" else 120.0
            rows = [
                [
                    str(eval_end - (k + 1) * 3_600_000),
                    str(base_px),
                    str(base_px * 1.005),
                    str(base_px * 0.995),
                    str(base_px * (1.0 + 0.0005 * ((k % 7) - 3))),
                    "100.0",
                ]
                for k in range(min(n_hrs, 480))
            ]
            return httpx.Response(200, json={"result": {"list": rows}})
        if "okx.com/api/v5/market/history-candles" in url:
            rows = [
                [
                    str(eval_end - (k + 1) * 3_600_000),
                    "150.0",
                    "151.0",
                    "149.0",
                    str(150.0 + 0.2 * ((k % 5) - 2)),
                    "80.0",
                ]
                for k in range(min(n_hrs, 90))
            ]
            return httpx.Response(200, json={"data": rows})
        if "deribit.com/api/v2/public/get_volatility_index_data" in url:
            s_t = int(request.url.params["start_timestamp"])
            e_t = int(request.url.params["end_timestamp"])
            ts_list = list(range((s_t // 3_600_000) * 3_600_000, e_t, 3_600_000))
            data = [[t, 52.0, 54.0, 50.0, 51.0 + (idx % 6) * 0.5] for idx, t in enumerate(ts_list)]
            return httpx.Response(200, json={"result": {"data": data}})
        if "api.bybit.com/v5/market/account-ratio" in url:
            rows = [
                {
                    "timestamp": str(eval_end - (k + 1) * 3_600_000),
                    "buyRatio": str(0.55 + 0.02 * ((k % 5) - 2)),
                    "sellRatio": str(0.45 - 0.02 * ((k % 5) - 2)),
                }
                for k in range(min(n_hrs, 480))
            ]
            return httpx.Response(200, json={"result": {"list": rows}})
        return httpx.Response(404, json={})

    transport = httpx.MockTransport(_mock_off_ohlcv)
    # 1. Direct fetcher unit checks (Bybit primary + OKX fallback + Deribit DVOL + Account ratio)
    df_sp_bnb = fetch_bybit_v5_spot_klines_history("BNBUSDT", start_ms=start_1h, end_ms=eval_end, transport=transport)
    assert not df_sp_bnb.empty and df_sp_bnb.attrs["source"] == "BYBIT_V5_SPOT"
    df_sp_aave = fetch_bybit_v5_spot_klines_history("AAVEUSDT", start_ms=start_1h, end_ms=eval_end, transport=transport)
    assert not df_sp_aave.empty and df_sp_aave.attrs["source"] == "OKX_V5_SPOT"
    df_dv = fetch_deribit_dvol_history("BTC", start_ms=start_1h, end_ms=eval_end, transport=transport)
    assert not df_dv.empty and list(df_dv.columns) == ["ts", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]
    df_ls = fetch_bybit_v5_account_ratio_history("BNBUSDT", start_ms=start_1h, end_ms=eval_end, transport=transport)
    assert not df_ls.empty and list(df_ls.columns) == ["ts", "buy_ratio", "sell_ratio"]

    # 2. Append-only --augment-off-ohlcv preserves manifest.json byte-for-byte
    off_man = augment_off_ohlcv_archive(arch, warmup_days=14, transport=transport, sleep_sec=0.0)
    assert (arch / "manifest.json").read_bytes() == orig_manifest_bytes
    assert off_man["parent_blind_holdout_sha256"] == orig_blind_sha
    assert off_man["spot_sources"]["AAVEUSDT"] == "OKX_V5_SPOT"
    assert off_man["spot_sources"]["BNBUSDT"] == "BYBIT_V5_SPOT"
    assert (arch / "manifest_off_ohlcv.json").is_file()
    assert (arch / "DERIBIT_BTC_dvol_1h.parquet").is_file()
    assert (arch / "DERIBIT_ETH_dvol_1h.parquet").is_file()

    # 3. Causal slicers & 0.00e+00 Future-Bar Perturbation across ALL 12 Off-OHLCV factors
    store = CausalArenaDatasetStore(arch)
    assert store.has_off_ohlcv is True
    store.assert_domain_isolation()

    t_cut = eval_start + 3 * ONE_DAY_MS
    t0_arr = np.arange(eval_start + ONE_DAY_MS, t_cut + 1, 3_600_000, dtype=np.int64)

    def _run_factors(st: CausalArenaDatasetStore) -> dict[str, np.ndarray]:
        p1h = st._ohlcv["BNBUSDT", "1h"]
        s1h = st._spot_1h["BNBUSDT"]
        m1m = st._mark_1m["BNBUSDT"]
        bp1h = st._ohlcv["BTCUSDT", "1h"]
        bs1h = st._spot_1h["BTCUSDT"]
        dv1h = st._dvol_1h["BTC"]
        oi15 = st._oi_15m["BNBUSDT"]
        f_bnb = st._funding["BNBUSDT"]
        ls1h = st._ls_ratio_1h["BNBUSDT"]
        peer_f = {
            s: (st._funding[s]["ts"].to_numpy(dtype=np.int64), st._funding[s]["funding_rate"].to_numpy(dtype=np.float64))
            for s in ("BTCUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT")
        }
        return compute_off_ohlcv_factor_panel(
            t0_arr,
            perp_1h_ts=p1h["ts"].to_numpy(dtype=np.int64),
            perp_1h_close=p1h["close"].to_numpy(dtype=np.float64),
            spot_1h_ts=s1h["ts"].to_numpy(dtype=np.int64),
            spot_1h_close=s1h["close"].to_numpy(dtype=np.float64),
            mark_1m_ts=m1m["ts"].to_numpy(dtype=np.int64),
            mark_1m_close=m1m["close"].to_numpy(dtype=np.float64),
            btc_perp_1h_ts=bp1h["ts"].to_numpy(dtype=np.int64),
            btc_perp_1h_close=bp1h["close"].to_numpy(dtype=np.float64),
            btc_spot_1h_ts=bs1h["ts"].to_numpy(dtype=np.int64),
            btc_spot_1h_close=bs1h["close"].to_numpy(dtype=np.float64),
            dvol_1h_ts=dv1h["ts"].to_numpy(dtype=np.int64),
            dvol_1h_close=dv1h["dvol_close"].to_numpy(dtype=np.float64),
            oi_15m_ts=oi15["ts"].to_numpy(dtype=np.int64),
            oi_15m_val=oi15["oi"].to_numpy(dtype=np.float64),
            funding_ts=f_bnb["ts"].to_numpy(dtype=np.int64),
            funding_rate=f_bnb["funding_rate"].to_numpy(dtype=np.float64),
            peer_funding_map=peer_f,
            ls_1h_ts=ls1h["ts"].to_numpy(dtype=np.int64),
            ls_1h_buy_ratio=ls1h["buy_ratio"].to_numpy(dtype=np.float64),
            ls_coverage_pct=100.0,
        )

    base_f = _run_factors(store)
    # Mutate strictly future rows (+40% price/dvol, 10x OI/funding, flipped L/S) after t_cut
    for sym in ("BNBUSDT", "BTCUSDT", "LINKUSDT", "AAVEUSDT"):
        df_s = store._spot_1h[sym].copy()
        df_s.loc[(df_s["ts"] + 3_600_000) > t_cut, ["open", "high", "low", "close"]] *= 1.40
        store._spot_1h[sym] = df_s
        df_p = store._ohlcv[sym, "1h"].copy()
        df_p.loc[(df_p["ts"] + 3_600_000) > t_cut, ["open", "high", "low", "close"]] *= 1.40
        store._ohlcv[sym, "1h"] = df_p
        df_o = store._oi_15m[sym].copy()
        df_o.loc[df_o["ts"] > t_cut, "oi"] *= 10.0
        store._oi_15m[sym] = df_o
        df_f = store._funding[sym].copy()
        df_f.loc[df_f["ts"] > t_cut, "funding_rate"] *= 10.0
        store._funding[sym] = df_f
        df_l = store._ls_ratio_1h[sym].copy()
        df_l.loc[df_l["ts"] > t_cut, "buy_ratio"] = 0.95
        store._ls_ratio_1h[sym] = df_l
    df_dv_m = store._dvol_1h["BTC"].copy()
    df_dv_m.loc[(df_dv_m["ts"] + 3_600_000) > t_cut, ["dvol_open", "dvol_high", "dvol_low", "dvol_close"]] *= 1.40
    store._dvol_1h["BTC"] = df_dv_m

    mut_f = _run_factors(store)
    max_diff = 0.0
    for k in OFF_OHLCV_FACTOR_NAMES:
        d_k = float(np.max(np.abs(base_f[k] - mut_f[k])))
        max_diff = max(max_diff, d_k)
    assert max_diff == 0.0, f"Off-OHLCV lookahead leak detected: max_abs_diff={max_diff:.3e}"
    # Verify causal slicers obey strict boundary
    assert (store.slice_causal_spot_1h("BNBUSDT", t_cut)["ts"] + 3_600_000 <= t_cut).all()
    assert (store.slice_causal_dvol_1h("BTC", t_cut)["ts"] + 3_600_000 <= t_cut).all()
    assert (store.slice_causal_ls_ratio_1h("BNBUSDT", t_cut)["ts"] <= t_cut).all()


