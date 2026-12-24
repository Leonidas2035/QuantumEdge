from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quantum_edge_core.orchestrator.deterministic_orchestrator  # noqa: F401
from quantum_edge_ml.forecasting.cycle4y_trainer import (
    FEATURE_COLUMNS,
    TrainerConfig,
    _align_symbol_frame,
    _fit_beta_calibrator,
    _fit_ovr_calibrator,
    _fit_platt_calibrator,
    _fit_temperature_calibrator,
    _validate_symbols,
    apply_calibrator,
    apply_causal_event_filter,
    apply_multiclass_calibrator,
    build_causal_features,
    compute_3class_ev_net_bps,
    compute_aece_10,
    compute_brier_skill_score,
    compute_dual_triple_barrier_labels,
    simulate_non_overlapping_trades,
    split_dev_purge_blind,
    verify_zero_lookahead,
)
from quantum_edge_ml.forecasting.pipeline import Cycle4YLGBMInferenceAdapter


def _make_synth_aligned(n: int = 320, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = 1_700_000_000_000
    ts = t0 + np.arange(n, dtype=np.int64) * 3_600_000
    rets = rng.normal(0.0, 0.008, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    vol = rng.uniform(1000.0, 5000.0, size=n)
    ohlcv = pd.DataFrame({"ts": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": vol})
    btc = pd.DataFrame({"ts": ts, "close": 40_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, size=n)))})
    spot = pd.DataFrame({"ts": ts, "close": close * (1.0 + rng.normal(0.0, 0.0005, size=n))})
    oi = pd.DataFrame({"ts": ts, "oi": 1_000_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))})
    buy_r = rng.uniform(0.4, 0.6, size=n)
    ls = pd.DataFrame({"ts": ts, "buy_ratio": buy_r, "sell_ratio": 1.0 - buy_r})
    funding = pd.DataFrame({"ts": ts[::8], "funding_rate": rng.normal(0.0001, 0.0002, size=len(ts[::8]))})
    dvol = pd.DataFrame({"ts": ts, "dvol_close": 50.0 + np.cumsum(rng.normal(0.0, 0.3, size=n))})
    return _align_symbol_frame(
        symbol="BNBUSDT",
        ohlcv_1h=ohlcv,
        btc_1h=btc,
        spot_1h=spot,
        oi_1h=oi,
        ls_1h=ls,
        funding=funding,
        btc_dvol=dvol,
        eth_dvol=dvol * 1.1,
    )


def test_xrp_excluded_from_core_symbols() -> None:
    with pytest.raises(ValueError, match="XRPUSDT"):
        _validate_symbols(("BNBUSDT", "XRPUSDT"), "BTCUSDT")


def test_zero_lookahead_perturbation_invariance() -> None:
    aligned = _make_synth_aligned(260)
    max_diff = verify_zero_lookahead(aligned, n_probes=10, seed=42)
    assert max_diff == 0.0


def test_conservative_same_bar_tp_sl_tie_break() -> None:
    n = 40
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 3_600_000
    close = np.full(n, 100.0)
    high = np.full(n, 100.5)
    low = np.full(n, 99.5)
    # Bar 1 spikes both +5% and -5% simultaneously (hits both TP and SL)
    high[1] = 105.0
    low[1] = 95.0
    df = pd.DataFrame({
        "ts": ts,
        "symbol": ["BNBUSDT"] * n,
        "open": close,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000.0),
        "atr_1h_bps": np.full(n, 50.0),
        "funding_8h_bps": np.zeros(n),
    })
    labeled = compute_dual_triple_barrier_labels(df, TrainerConfig(horizon_hours=12))
    assert int(labeled.iloc[0]["y_long_tp"]) == 0
    assert int(labeled.iloc[0]["y_short_tp"]) == 0
    assert float(labeled.iloc[0]["long_mainnet_bps"]) < 0.0
    assert float(labeled.iloc[0]["short_mainnet_bps"]) < 0.0


def test_dev_purge_blind_seam_zero_overlap() -> None:
    aligned = _make_synth_aligned(400)
    feats = build_causal_features(aligned)
    labeled = compute_dual_triple_barrier_labels(feats, TrainerConfig(horizon_hours=12))
    dev_df, blind_df, meta = split_dev_purge_blind(labeled, dev_fraction=0.75, purge_hours=72)
    assert dev_df["ts"].max() < blind_df["ts"].min()
    assert (blind_df["ts"].min() - dev_df["ts"].max()) >= 72 * 3_600_000
    assert meta["purged_rows"] > 0
    assert len(set(FEATURE_COLUMNS) - set(feats.columns)) == 0


def test_calibrator_monotonicity_and_metrics() -> None:
    rng = np.random.default_rng(7)
    raw_p = np.clip(rng.uniform(0.05, 0.95, size=500), 1e-4, 1 - 1e-4)
    y = (rng.uniform(0, 1, size=500) < raw_p).astype(np.int64)
    grid = np.linspace(0.05, 0.95, 25)
    for cal in (_fit_beta_calibrator(raw_p, y), _fit_platt_calibrator(raw_p, y)):
        preds = apply_calibrator(grid, cal)
        assert np.all(np.diff(preds) >= -1e-9)
    aece = compute_aece_10(y, raw_p)
    bss = compute_brier_skill_score(y, raw_p, float(np.mean(y)))
    assert 0.0 <= aece <= 1.0
    assert bss > 0.0


def test_inference_adapter_blocks_unpromoted_unless_explicit(tmp_path: Path) -> None:
    (tmp_path / "manifest_4y_lgbm.json").write_text(
        json.dumps({"promoted": False, "model_sha256": "abc123", "selected_features": ["ret_1h"]}),
        encoding="utf-8",
    )
    adapter = Cycle4YLGBMInferenceAdapter(tmp_path)
    assert adapter.active is False
    with pytest.raises(RuntimeError):
        adapter.predict_calibrated_barriers({"ret_1h": 1.0})


def test_3class_labels_calibration_ev_nonoverlap_and_event_filter() -> None:
    # 1) 3-class conservative tie-break + TIMEOUT class
    n = 40
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 3_600_000
    close = np.full(n, 100.0)
    high = np.full(n, 100.2)
    low = np.full(n, 99.8)
    high[1], low[1] = 105.0, 95.0  # bar 0 hits both TP & SL on bar 1 -> 0 (SL_FIRST)
    df = pd.DataFrame({
        "ts": ts, "symbol": ["BNBUSDT"] * n, "open": close, "high": high, "low": low,
        "close": close, "volume": np.full(n, 1000.0), "atr_1h_bps": np.full(n, 50.0), "funding_8h_bps": np.zeros(n),
    })
    labeled = compute_dual_triple_barrier_labels(df, TrainerConfig(horizon_hours=12))
    assert int(labeled.iloc[0]["y_long_3c"]) == 0
    assert int(labeled.iloc[0]["y_short_3c"]) == 0
    assert int(labeled.iloc[5]["y_long_3c"]) == 1  # quiet flat -> TIMEOUT

    # 2) Multiclass calibrator simplex sum == 1.0
    rng = np.random.default_rng(11)
    raw_p = rng.dirichlet([1.5, 2.5, 1.5], size=300)
    y_3c = np.array([rng.choice(3, p=row) for row in raw_p], dtype=np.int64)
    for cal in (_fit_temperature_calibrator(raw_p, y_3c), _fit_ovr_calibrator(raw_p, y_3c)):
        q = apply_multiclass_calibrator(raw_p, cal)
        assert q.shape == (300, 3)
        assert np.allclose(np.sum(q, axis=1), 1.0, atol=1e-6)
        assert np.all((q >= 0.0) & (q <= 1.0))

    # 3) True 3-outcome EV_net positive when P(TO) is high and P(TP) > P(SL)
    ev = compute_3class_ev_net_bps(
        np.array([[0.15, 0.55, 0.30]]),
        tp_bps=240.0, sl_bps=120.0, mu_timeout_bps=5.0,
        cost_win_bps=4.0, cost_lose_bps=7.7, cost_to_bps=7.7,
    )
    assert float(ev[0]) > 40.0

    # 4) Non-overlapping 1-pos-per-symbol simulation
    sim_df = pd.DataFrame({
        "symbol": ["BNBUSDT", "BNBUSDT", "LINKUSDT", "BNBUSDT"],
        "ts": [1000, 2000, 2000, 5000],
        "long_exit_ts": [4000, 5000, 4000, 8000],
        "long_mainnet_bps": [10.0, 10.0, 10.0, 10.0],
    })
    taken = simulate_non_overlapping_trades(sim_df, np.array([True, True, True, True]), ret_col="long_mainnet_bps", exit_ts_col="long_exit_ts")
    assert taken.tolist() == [True, False, True, True]

    # 5) Causal event filter reduces rows strictly causally
    aligned = _make_synth_aligned(260)
    feats = build_causal_features(aligned)
    filtered = apply_causal_event_filter(feats, "causal_events")
    assert 0 < len(filtered) < len(feats)
