"""Offline verification suite for Arena v3.0 Phase 3 (AG-05, AG-06, AG-07).

Covers:
  - CPCV(6,2) = 15 splits / 5 paths & CPCV(8,2) = 28 splits / 7 paths
  - Vectorized CSCV(S=10) PBO = 252 splits in < 200 ms
  - Spectral N_eff & DSR/MinTRL
  - AG-05: Ward + ONC Silhouette clustering, Clustered MDA, Purged TreeSHAP, LOO/AOI BH-FDR
  - AG-06: 5-Component Statistical Firewall (noise -> NO_QUALIFIED_WINNER; alpha -> QUALIFIED_WINNER)
  - AG-07: Strictly causal 4-way regime classifier (0.00e+00 lookahead), UNIVERSAL vs REGIME_SPECIALIST,
           Leave-One-Week-Out PF, -8.0R regime DD stop, and paired Long/Short BTC anchor ablation
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.indicator_arena import (
    FOUR_WAY_REGIMES,
    classify_4way_regime,
    evaluate_regime_stability_and_btc_ablation,
    evaluate_strategy_firewall,
    run_orthogonal_feature_selection,
)
from quantum_edge_ml.forecasting.purged_cv import (
    CombinatorialPurgedKFoldCV,
    compute_cscv_pbo,
    compute_deflated_sharpe_and_mintrl,
    compute_spectral_n_eff,
)


def test_cpcv_6_2_and_8_2_splits_and_paths() -> None:
    cv6 = CombinatorialPurgedKFoldCV(n_groups=6, k_test=2, purge_bars=3, embargo_bars=6)
    assert cv6.n_splits == 15
    assert cv6.n_paths == 5
    folds6 = cv6.split(300)
    assert len(folds6) == 15
    for f in folds6:
        assert len(np.intersect1d(f.train_idx, f.test_idx)) == 0

    cv8 = CombinatorialPurgedKFoldCV(n_groups=8, k_test=2, purge_bars=3, embargo_bars=6)
    assert cv8.n_splits == 28
    assert cv8.n_paths == 7
    folds8 = cv8.split(400)
    assert len(folds8) == 28
    for f in folds8:
        assert len(np.intersect1d(f.train_idx, f.test_idx)) == 0


def test_cscv_pbo_252_splits_speed_and_accuracy() -> None:
    rng = np.random.default_rng(42)
    t_obs, n_strat = 600, 15
    # Strategy 0 has genuine positive drift; rest are pure noise
    mat = rng.normal(0.0, 1.0, size=(t_obs, n_strat))
    mat[:, 0] += 0.35

    t0 = time.perf_counter()
    res = compute_cscv_pbo(mat, n_blocks=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["n_splits"] == 252
    assert elapsed_ms < 200.0, f"CSCV(S=10, K=15) too slow: {elapsed_ms:.1f} ms"
    assert res["pbo"] < 0.25
    assert res["passes_pbo"] is True


def test_spectral_n_eff_correlation_bounds() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(300, 1))
    # 6 nearly identical strategies -> N_eff near 1
    dup_mat = np.hstack([base + rng.normal(scale=0.01, size=(300, 1)) for _ in range(6)])
    n_eff_dup = compute_spectral_n_eff(dup_mat)
    assert 1.0 <= n_eff_dup < 1.2

    # 6 independent strategies -> N_eff close to 6
    ind_mat = rng.normal(size=(500, 6))
    n_eff_ind = compute_spectral_n_eff(ind_mat)
    assert 5.0 < n_eff_ind <= 6.0


def test_dsr_and_mintrl_behavior() -> None:
    good = compute_deflated_sharpe_and_mintrl(
        0.25, t_obs=500, sr_var=0.002, n_eff=5.0, skew=0.0, raw_kurtosis=3.0
    )
    assert good["dsr"] >= 0.95
    assert good["mintrl"] < 500
    assert good["passes_dsr"] is True

    weak = compute_deflated_sharpe_and_mintrl(
        0.02, t_obs=100, sr_var=0.005, n_eff=10.0, skew=-0.5, raw_kurtosis=5.0
    )
    assert weak["passes_dsr"] is False
    assert weak["dsr"] < 0.95


def test_firewall_noise_rejected_and_alpha_qualified() -> None:
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 1.0, size=(400, 8))
    names = [f"noise_{i}" for i in range(8)]
    res_noise = evaluate_strategy_firewall(noise, names, n_bootstrap=500)
    assert res_noise["verdict"] == "NO_QUALIFIED_WINNER"
    assert res_noise["qualified_strategies"] == []
    assert res_noise["cscv_n_splits"] == 252

    alpha_mat = rng.normal(0.0, 1.0, size=(500, 8))
    alpha_mat[:, 2] += 0.42  # strong genuine alpha
    names_a = [f"strat_{i}" for i in range(8)]
    res_alpha = evaluate_strategy_firewall(alpha_mat, names_a, n_bootstrap=500)
    assert res_alpha["verdict"] == "QUALIFIED_WINNER"
    assert "strat_2" in res_alpha["qualified_strategies"]
    assert res_alpha["passes_pbo"] is True
    assert res_alpha["passes_spa"] is True
    assert res_alpha["strategies"]["strat_2"]["passes_dsr"] is True
    assert res_alpha["strategies"]["strat_2"]["passes_fdr"] is True
    assert res_alpha["strategies"]["strat_2"]["passes_holm"] is True
    for i in range(8):
        if i != 2:
            assert res_alpha["strategies"][f"strat_{i}"]["qualified"] is False


def test_ag05_orthogonal_feature_selection_collinear_recovery() -> None:
    rng = np.random.default_rng(42)
    n = 360
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    # 3 collinear copies of s1 + 1 orthogonal signal s2 + 3 noise features
    df = pd.DataFrame(
        {
            "sig_a1": s1,
            "sig_a2": s1 + rng.normal(scale=0.05, size=n),
            "sig_a3": s1 * 1.1 + rng.normal(scale=0.08, size=n),
            "sig_b": s2,
            "noise_1": rng.normal(size=n),
            "noise_2": rng.normal(size=n),
            "noise_3": rng.normal(size=n),
        }
    )
    logits = 1.6 * s1 + 1.4 * s2
    y = (logits > 0.0).astype(np.int64)
    t0_ms = np.arange(n, dtype=np.int64) * 300_000
    t1_ms = t0_ms + 900_000  # 3-bar label horizon
    ev_row = 12.0 * s1 + 8.0 * s2 + rng.normal(scale=2.0, size=n)

    res = run_orthogonal_feature_selection(
        df, y, t0_ms, t1_ms, ev_unc_by_row=ev_row, random_state=42
    )
    assert res["n_features_in"] == 7
    assert res["n_cpcv_folds"] == 15
    assert res["max_abs_spearman"] < 0.75
    assert res["max_vif"] < 5.0
    assert res["passes_ag05"] is True

    selected = set(res["selected_features"])
    assert len(selected & {"sig_a1", "sig_a2", "sig_a3"}) == 1, f"Expected 1 rep from cluster A: {selected}"
    assert "sig_b" in selected
    assert len(selected & {"noise_1", "noise_2", "noise_3"}) == 0
    assert len(res["treeshap_importance"]) == 7
    assert isinstance(res["catboost_available"], bool)
    for feat in selected:
        assert feat in res["ablation"]
        assert feat in res["ev_unc_delta_by_feature"]


def test_ag07_4way_regime_causality_stability_and_btc_ablation() -> None:
    rng = np.random.default_rng(99)
    n = 260
    close = 100.0 + np.cumsum(rng.normal(0.05, 0.2, size=n))
    high = close + 0.25
    low = close - 0.25
    # Inject volatility shock in the last 30 bars
    close_shocked = close.copy()
    high_shocked = high.copy()
    low_shocked = low.copy()
    high_shocked[230:] += 8.0
    low_shocked[230:] -= 8.0

    reg_base = classify_4way_regime(close, high, low)
    reg_shock = classify_4way_regime(close_shocked, high_shocked, low_shocked)

    # Strictly causal: 0 differences before bar 230
    assert np.array_equal(reg_base[:230], reg_shock[:230])
    assert set(reg_shock).issubset(set(FOUR_WAY_REGIMES))
    assert "VOL_SHOCK" in set(reg_shock[230:])

    # Test UNIVERSAL classification (3/4 regimes positive) + LOWO PF + BTC ablation
    n_tr = 80
    regimes = np.array(
        ["TREND_UP"] * 20 + ["TREND_DOWN"] * 20 + ["RANGE_CHOP"] * 20 + ["VOL_SHOCK"] * 20,
        dtype=object,
    )
    returns_r = np.concatenate(
        [
            np.full(20, 0.8),
            np.full(20, 0.6),
            np.full(20, 0.4),
            np.full(20, -0.3),  # max DD = -6.0R (above -8.0R stop)
        ]
    )
    # Mix alternating tiny losses so PF is finite
    returns_r[1::5] = -0.2
    sides = np.tile(np.array([1, -1], dtype=np.int64), 40)
    timestamps_ms = np.arange(n_tr, dtype=np.int64) * 86_400_000  # ~11 weeks
    ev_with = returns_r * 15.0 + 3.0
    ev_no_btc = returns_r * 15.0
    returns_no_btc = returns_r - 0.1

    stab = evaluate_regime_stability_and_btc_ablation(
        returns_r,
        regimes,
        ev_unc_bps=ev_with,
        timestamps_ms=timestamps_ms,
        sides=sides,
        returns_without_btc_r=returns_no_btc,
        ev_without_btc_bps=ev_no_btc,
        regime_dd_stop_r=-8.0,
        lowo_pf_min=1.10,
    )
    assert stab["classification"] == "UNIVERSAL"
    assert stab["positive_regimes"] >= 3
    assert stab["passes_lowo_pf"] is True
    assert stab["breached_dd_regimes"] == []
    assert stab["passes_ag07"] is True
    assert stab["btc_ablation"]["delta_ev_long_bps"] == 3.0
    assert stab["btc_ablation"]["delta_ev_short_bps"] == 3.0

    # Test REGIME_SPECIALIST + -8.0R DD stop breach
    bad_r = np.concatenate([np.full(20, 1.0), np.full(60, -0.5)])
    stab_spec = evaluate_regime_stability_and_btc_ablation(
        bad_r, regimes, regime_dd_stop_r=-8.0, lowo_pf_min=1.10
    )
    assert stab_spec["classification"] == "REGIME_SPECIALIST"
    assert "TREND_DOWN" in stab_spec["disabled_regimes"]
    assert "RANGE_CHOP" in stab_spec["breached_dd_regimes"]
    assert stab_spec["passes_ag07"] is False
