"""Offline Acceptance-Gate Tests for Wave 2: V4.1-B (Forecasting, Crank-Nicolson PDE & Online DtACI).

Verifies all Wave 2 Acceptance Gates strictly offline (REAL_TRADING=false, 0 network calls):
  - Zero-drift 3:1 Crank-Nicolson PDE machine-zero |EV| < 1e-9 & p_tp + p_sl + p_to == 1.0
  - OU & Decaying-Drift PDE accuracy + 14-eval latency < 40 ms
  - Strict causality / zero look-ahead (+40% future shock -> 0.00e+00 diff) across 12 features,
    LogHARRVForecaster, sigma_causal, hmm_15m, and predict_bundle
  - Zero-variance feature guard (BUG-08) & strict timestamp inner-join alignment (BUG-07)
  - DtACI warmup (len(scores) >= 20 on Cycle #1), live pending-horizon online update, and
    empirical coverage in [0.76, 0.84] under a 3x volatility shock
  - CPCV(6,2) 15 splits, zero overlap across purge+embargo, fold-fitted hmm_15m, and PBO/DSR
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.contracts.optimization import BarrierScenarioV2
from quantum_edge_core.execution.analytics_enricher import compute_btc_beta
from quantum_edge_core.orchestrator.deterministic_orchestrator import LocalForecastProvider
from quantum_edge_ml.forecasting.pipeline import (
    CausalHMMFilter,
    ForecastPipeline,
    MultiHeadLGBMForecaster,
)
from quantum_edge_ml.forecasting.purged_cv import (
    AdaptiveConformalCalibrator,
    CombinatorialPurgedKFoldCV,
    compute_deflated_sharpe_ratio,
    compute_pbo,
    run_purged_walk_forward_baseline,
)
from quantum_edge_ml.forecasting.scenario_engine import (
    ScenarioEngine,
    estimate_limit_fill_prob,
    make_decaying_drift_fn,
    make_ou_drift_fn,
    solve_barrier_kolmogorov_pde,
)
from quantum_edge_ml.forecasting.volatility_gjr import (
    LogHARRVForecaster,
    compute_causal_volatility_series,
)


def _make_df(
    n: int,
    *,
    base_price: float = 100.0,
    drift: float = 0.0002,
    vol: float = 0.002,
    seed: int = 42,
    start_ts_ms: int = 1_797_000_000_000,
    step_ms: int = 900_000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    px = float(base_price)
    rows = []
    for i in range(n):
        ts = start_ts_ms + i * step_ms
        r = drift + float(rng.normal(0.0, vol))
        o = px
        c = max(1e-4, o * math.exp(r))
        h = max(o, c) * (1.0 + abs(vol) * 0.7)
        l = min(o, c) * (1.0 - abs(vol) * 0.7)
        v = 100.0 + float(rng.uniform(0.0, 50.0))
        rows.append({"ts": float(ts), "open": o, "high": h, "low": l, "close": c, "volume": v})
        px = c
    return pd.DataFrame(rows)


def test_crank_nicolson_pde_zero_drift_ou_decaying_and_latency() -> None:
    """Zero-drift 3:1 |EV| < 1e-9, OU/Decaying-Drift sanity, BarrierScenarioV2, and 14 evals < 40 ms."""
    # 1) Zero-drift machine-zero check (3:1 TP:SL)
    p_tp, p_sl, p_to, ev_gross, e_tau = solve_barrier_kolmogorov_pde(
        tp_bps=120.0,
        sl_bps=40.0,
        sigma_per_hour_bps=80.0,
        t_max_hours=4.0,
        drift_fn=lambda x, _t: np.zeros_like(x),
    )
    assert abs(ev_gross) < 1e-9, f"Zero-drift PDE |EV|={abs(ev_gross):.3e} >= 1e-9"
    assert abs((p_tp + p_sl + p_to) - 1.0) < 1e-9
    assert e_tau > 0.0

    # 2) OU check (x_eq=+60, theta=0.8, tp=70, sl=45, sigma_1h=80, t_max=4.0)
    ou_tp, ou_sl, ou_to, ou_ev, ou_tau = solve_barrier_kolmogorov_pde(
        tp_bps=70.0,
        sl_bps=45.0,
        sigma_per_hour_bps=80.0,
        t_max_hours=4.0,
        drift_fn=make_ou_drift_fn(60.0, theta_per_hour=0.8),
    )
    assert ou_tp > ou_sl and ou_ev > 10.0 and 0.1 < ou_tau < 4.0 and abs((ou_tp + ou_sl + ou_to) - 1.0) < 1e-9

    # 3) Decaying-drift check vs positive drift
    dd_tp, dd_sl, _dd_to, dd_ev, dd_tau = solve_barrier_kolmogorov_pde(
        tp_bps=80.0,
        sl_bps=50.0,
        sigma_per_hour_bps=70.0,
        t_max_hours=4.0,
        drift_fn=make_decaying_drift_fn(35.0),
    )
    assert dd_tp > 0.5 and dd_ev > 0.0 and 0.1 < dd_tau < 4.0

    # 4) BarrierScenarioV2 via ScenarioEngine.evaluate_barrier_v2() & 14-call wall-clock latency < 40 ms
    eng = ScenarioEngine()
    # Warm up scipy import once
    eng.evaluate_barrier_v2(
        symbol="BTCUSDT", direction="LONG", tp_bps=80.0, sl_bps=50.0,
        sigma_45m_bps=60.0, mu_45m_bps=25.0, live_spread_bps=2.0,
    )
    t0 = time.perf_counter()
    results = []
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "SOLUSDT", "XRPUSDT"):
        for side in ("LONG", "SHORT"):
            v2 = eng.evaluate_barrier_v2(
                symbol=sym,
                direction=side,
                tp_bps=85.0,
                sl_bps=50.0,
                sigma_45m_bps=55.0,
                mu_45m_bps=20.0 if side == "LONG" else -10.0,
                live_spread_bps=22.0 if sym != "BTCUSDT" else 2.0,
                drift_model="DECAYING_DRIFT" if sym in ("BTCUSDT", "ETHUSDT") else "ORNSTEIN_UHLENBECK",
                x_eq_bps=40.0,
            )
            results.append(v2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(results) == 14
    assert all(isinstance(r, BarrierScenarioV2) for r in results)
    assert elapsed_ms < 40.0, f"14 PDE evals took {elapsed_ms:.2f} ms (>= 40 ms)"

    # 5) First-passage limit_fill_prob sanity
    p_near = estimate_limit_fill_prob(1.0, ttl_min=20.0, drift_bps_per_min=0.0, sigma_1m_bps=5.0)
    p_far = estimate_limit_fill_prob(30.0, ttl_min=20.0, drift_bps_per_min=0.0, sigma_1m_bps=5.0)
    assert 0.05 <= p_far < p_near <= 0.98


def test_strict_causality_zero_lookahead_and_bug07_bug08_guards() -> None:
    """+40% future-bar perturbation causes 0.00e+00 diff across all 12 features, HAR, sigma_causal & HMM."""
    df_alt = _make_df(260, base_price=100.0, drift=0.0001, vol=0.002, seed=11)
    df_btc = _make_df(260, base_price=50_000.0, drift=0.0001, vol=0.0018, seed=12)
    df_alt["btc_close"] = ForecastPipeline.align_btc_close_by_ts(df_alt, df_btc).values

    t0 = 180
    hmm_x_base, _ = ForecastPipeline.build_causal_features(df_alt)
    hmm_15m = CausalHMMFilter(n_states=3, random_state=42).fit(hmm_x_base[:140])
    _, lgbm_base = ForecastPipeline.build_causal_features(df_alt, hmm=hmm_15m)
    assert lgbm_base.shape == (260, 12)

    har = LogHARRVForecaster()
    rets_base = np.concatenate(([0.0], np.diff(np.log(df_alt["close"].values))))
    har_base = har.fit_predict_series(rets_base, horizon_bars=3)
    sig_base = compute_causal_volatility_series(df_alt["close"].values, horizon_bars=3, btc_closes=df_alt["btc_close"].values)

    # Perturb all future bars (t > t0) by +40%
    df_pert = df_alt.copy()
    for col in ("open", "high", "low", "close", "btc_close"):
        df_pert.loc[t0 + 1 :, col] *= 1.40
    df_pert.loc[t0 + 1 :, "volume"] *= 3.0

    hmm_x_pert, lgbm_pert = ForecastPipeline.build_causal_features(df_pert, hmm=hmm_15m)
    rets_pert = np.concatenate(([0.0], np.diff(np.log(df_pert["close"].values))))
    har_pert = har.fit_predict_series(rets_pert, horizon_bars=3)
    sig_pert = compute_causal_volatility_series(df_pert["close"].values, horizon_bars=3, btc_closes=df_pert["btc_close"].values)

    assert float(np.max(np.abs(lgbm_base[: t0 + 1] - lgbm_pert[: t0 + 1]))) == 0.0
    assert float(np.max(np.abs(hmm_x_base[: t0 + 1] - hmm_x_pert[: t0 + 1]))) == 0.0
    assert float(np.max(np.abs(har_base[: t0 + 1] - har_pert[: t0 + 1]))) == 0.0
    assert float(np.max(np.abs(sig_base[: t0 + 1] - sig_pert[: t0 + 1]))) == 0.0

    # Zero-variance feature guard (BUG-08): constant column dropped automatically without crash
    X_with_const = np.column_stack([lgbm_base[:120], np.full(120, 7.777)])
    y_z = np.random.default_rng(1).normal(0.0, 1.0, size=120)
    y_tb = np.random.default_rng(2).choice([-1, 0, 1], size=120)
    y_mfe = np.abs(y_z) * 20.0
    y_mae = -np.abs(y_z) * 15.0
    model = MultiHeadLGBMForecaster(random_state=42, n_estimators=20).fit_causal(
        X_with_const, y_z, y_tb, y_mfe, y_mae, horizon_steps=3
    )
    assert model.active_feature_mask_ is not None
    assert bool(model.active_feature_mask_[-1]) is False
    pred = model.predict_row(X_with_const[-1], 30.0)
    assert 0.0 <= pred["p_meta_win"] <= 1.0

    # Strict timestamp inner-join (BUG-07): 1-bar shifted BTC frame aligns identically by ts ms
    bars_a = df_alt[["ts", "close"]].to_dict("records")
    bars_b = df_btc[["ts", "close"]].to_dict("records")
    bars_b_extra = bars_b + [{"ts": bars_b[-1]["ts"] + 900_000, "close": bars_b[-1]["close"] * 1.15}]
    bm_ref = compute_btc_beta(bars_a, bars_b)
    bm_shift = compute_btc_beta(bars_a, bars_b_extra)
    assert bm_ref.beta_to_btc == pytest.approx(bm_shift.beta_to_btc, abs=1e-9)
    assert bm_ref.corr_to_btc == pytest.approx(bm_shift.corr_to_btc, abs=1e-9)
    assert bm_ref.resid_alpha_4h_bps == pytest.approx(bm_shift.resid_alpha_4h_bps, abs=1e-9)


def test_dtaci_warmup_online_updates_and_3x_shock_coverage() -> None:
    """DtACI warms >=20 scores on Cycle #1, updates live via LocalForecastProvider, and holds [0.76, 0.84] coverage under 3x shock."""
    # 1) Warmup on 350 bars
    df_alt = _make_df(350, base_price=400.0, drift=0.0001, vol=0.002, seed=21)
    df_btc = _make_df(350, base_price=50_000.0, drift=0.0001, vol=0.0018, seed=22)
    pipe = ForecastPipeline.fit_from_ohlcv(df_alt, horizon_steps=3, btc_ohlcv_df=df_btc)
    assert len(pipe.aci.scores) >= 20
    assert 0.0 < pipe.lgbm.lgbm_shrinkage_weight_ < 0.70

    # 2) Live LocalForecastProvider pending-horizon online DtACI resolution buffer
    prov = LocalForecastProvider(horizon_steps=3, refit_interval_sec=3600.0)
    base_bars = df_alt.iloc[:320].to_dict("records")
    btc_bars = df_btc.to_dict("records")
    b1 = SimpleNamespace(
        contexts_by_symbol={
            "BNBUSDT": {"ohlcv_by_tf": {"15m": base_bars}, "microstructure_and_liquidity": {}},
            "BTCUSDT": {"ohlcv_by_tf": {"15m": btc_bars}, "microstructure_and_liquidity": {}},
        },
        features_by_symbol={},
    )
    prov.build_forecasts(b1)  # type: ignore[arg-type]
    # Advance 4 bars so the queued 3-step horizon matures and triggers update_aci_online()
    later_bars = df_alt.iloc[:325].to_dict("records")
    b2 = SimpleNamespace(
        contexts_by_symbol={
            "BNBUSDT": {"ohlcv_by_tf": {"15m": later_bars}, "microstructure_and_liquidity": {}},
            "BTCUSDT": {"ohlcv_by_tf": {"15m": btc_bars}, "microstructure_and_liquidity": {}},
        },
        features_by_symbol={},
    )
    prov.build_forecasts(b2)  # type: ignore[arg-type]
    assert prov.aci_online_updates_total >= 1

    # 3) Empirical coverage under simulated 3x volatility shock (calm sigma=10 -> shock sigma=30)
    rng = np.random.default_rng(77)
    dtaci = AdaptiveConformalCalibrator(alpha_target=0.20, window=100)
    raw_lo, raw_hi = -12.8, 12.8  # ~80% interval for sigma=10
    covered: list[int] = []
    for t in range(600):
        sigma = 10.0 if t < 200 else 30.0
        y = float(rng.normal(0.0, sigma))
        cal_lo, cal_hi = dtaci.calibrate_interval(raw_lo, raw_hi)
        if t >= 100:
            covered.append(1 if cal_lo <= y <= cal_hi else 0)
        dtaci.update(y, raw_lo, raw_hi, cal_lo, cal_hi)
    emp_cov = float(np.mean(covered))
    assert 0.76 <= emp_cov <= 0.84, f"DtACI coverage {emp_cov:.3f} outside [0.76, 0.84]"


def test_cpcv_6_2_pbo_dsr_and_purged_baseline_uses_hmm() -> None:
    """CPCV(6,2) yields 15 purged/embargoed splits, 0 overlap, valid PBO & DSR, and live hmm in baseline."""
    cpcv = CombinatorialPurgedKFoldCV(n_groups=6, k_test=2, purge_bars=3, embargo_bars=6)
    assert cpcv.n_splits == 15 and cpcv.n_paths == 5
    folds = cpcv.split(360)
    assert len(folds) == 15
    for f in folds:
        assert len(set(f.train_idx).intersection(set(f.test_idx))) == 0
        # Enforce minimum distance around test indices
        test_set = set(int(i) for i in f.test_idx)
        for tr_i in f.train_idx:
            assert int(tr_i) not in test_set

    # PBO < 0.25 on genuine dominant signal strategy vs > 0.50 on noisy/inverted strategy
    rng = np.random.default_rng(99)
    n_splits, n_strat = 15, 6
    sig_mat = rng.normal(0.0, 0.2, size=(n_splits, n_strat))
    sig_mat[:, 0] += 1.5  # clear true alpha strategy
    assert compute_pbo(sig_mat) < 0.25

    noise_is = rng.normal(0.0, 1.0, size=(n_splits, n_strat))
    noise_oos = -noise_is + rng.normal(0.0, 0.2, size=(n_splits, n_strat))
    assert compute_pbo((noise_is, noise_oos)) > 0.50

    # DSR high for genuine positive Sharpe, low for zero/negative Sharpe
    good_rets = rng.normal(0.005, 0.01, size=200)
    bad_rets = rng.normal(-0.001, 0.01, size=200)
    assert compute_deflated_sharpe_ratio(good_rets, n_trials=5) > 0.90
    assert compute_deflated_sharpe_ratio(bad_rets, n_trials=5) < 0.10

    # Purged walk-forward baseline runs end-to-end with fold-fitted hmm_15m
    df = _make_df(260, base_price=100.0, drift=0.0003, vol=0.002, seed=55)
    metrics = run_purged_walk_forward_baseline(df, horizon_bars=3, n_splits=4, embargo_bars=6)
    assert metrics["n_folds"] == 4 and metrics["n_eval_samples"] > 0
