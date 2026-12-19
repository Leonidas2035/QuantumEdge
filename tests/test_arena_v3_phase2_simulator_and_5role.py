"""Arena v3.0 Phase 2 Offline Tests: 4 New Features, QUEUE_2TICK_CONSERV & 5-Role Scorecard (AG-04)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quantum_edge_core.evaluation.indicator_arena import (
    ArenaV3FeatureScorecard,
    score_feature_5roles,
)
from quantum_edge_core.evaluation.model_arena import (
    DualVenueExecutionSimulator,
    SimulatedOrderInputV3,
    evaluate_xrp_dyndca_regime_gate,
    summarize_queue_2tick_batch,
)
from quantum_edge_core.market_data.institutional_features import (
    EXIT_CAUTION_ONLY_FEATURES,
    compute_btc_vol_quantile_spillover,
    compute_flush_reversion_tail_z,
    compute_gk_yz_vol_ratio,
    compute_log_basis_carry_factor,
)


def test_4_new_institutional_features_finite_and_causal() -> None:
    rng = np.random.default_rng(42)
    n = 160
    rets = rng.normal(0.0, 0.004, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([100.0], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0005, 0.003, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0005, 0.003, n))
    btc_close = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, n)))
    funding = np.full(n, 0.0001) + rng.normal(0.0, 0.00005, n)
    jr = np.full(n, 0.05)
    oi_d = rng.normal(0.0, 1.0, n)

    # Inject extreme flush at bar 120 with reclaim
    close[120] = close[119] * 0.94
    low[120] = close[120] * 0.98
    high[120] = close[119]
    jr[120] = 0.85
    oi_d[120] = -3.0

    # Mutate future bars [125:] by +40%
    c_sh = close.copy()
    o_sh = open_.copy()
    h_sh = high.copy()
    l_sh = low.copy()
    b_sh = btc_close.copy()
    f_sh = funding.copy()
    j_sh = jr.copy()
    oi_sh = oi_d.copy()
    c_sh[125:] *= 1.40
    o_sh[125:] *= 1.40
    h_sh[125:] *= 1.40
    l_sh[125:] *= 1.40
    b_sh[125:] *= 1.40
    f_sh[125:] *= 5.0
    j_sh[125:] = 0.99
    oi_sh[125:] *= -5.0

    f1_a, f1_b = compute_log_basis_carry_factor(close, funding), compute_log_basis_carry_factor(c_sh, f_sh)
    f2_a, f2_b = compute_gk_yz_vol_ratio(open_, high, low, close), compute_gk_yz_vol_ratio(o_sh, h_sh, l_sh, c_sh)
    f3_a, f3_b = compute_btc_vol_quantile_spillover(btc_close, close), compute_btc_vol_quantile_spillover(b_sh, c_sh)
    f4_a, f4_b = compute_flush_reversion_tail_z(close, high, low, jr, oi_d), compute_flush_reversion_tail_z(c_sh, h_sh, l_sh, j_sh, oi_sh)

    for a, b in ((f1_a, f1_b), (f2_a, f2_b), (f3_a, f3_b), (f4_a, f4_b)):
        assert np.all(np.isfinite(a))
        assert float(np.max(np.abs(a[:125] - b[:125]))) == 0.0

    # Flush reversion stays 0.0 in distribution center and fires at tail bar 120
    assert f4_a[50] == 0.0
    assert f4_a[120] > 1.0
    assert EXIT_CAUTION_ONLY_FEATURES == frozenset({"rsi_14", "bb_pct_b", "macd_hist"})


def test_queue_2tick_conserv_sl_tp_tie_liq_funding_and_risk_cap() -> None:
    sim = DualVenueExecutionSimulator()
    t0 = 1_760_000_000_000

    def _bar(i: int, o: float, h: float, l: float, c: float, v: float = 10.0, m_l: float | None = None, m_h: float | None = None) -> dict:
        return dict(ts=t0 + i * 60_000, open=o, high=h, low=l, close=c, volume=v,
                    mark_low=l if m_l is None else m_l, mark_high=h if m_h is None else m_h)

    # 1. Shallow touch alone with small volume does NOT fill immediately
    ord_lim = SimulatedOrderInputV3(
        order_id="o1", window_id="w1", symbol="BNBUSDT", side="LONG", order_type="LIMIT",
        limit_price=400.0, sl_price=398.0, tp_price=404.0, margin_vst=200.0, leverage=10,
        risk_budget_vst=32.5, t0_ms=t0, ttl_minutes=20,
    )
    bars_shallow = [_bar(i, 400.5, 401.0, 400.0, 400.5, v=5.0) for i in range(25)]
    res_sh = sim.simulate_queue_2tick_conserv(ord_lim, bars_shallow, venue_mode="BINGX_MAINNET", median_60m_vol_1m=100.0)
    assert res_sh["filled"] is False and res_sh["exit_reason"] == "TTL_EXPIRED"

    # 2. 2-tick trade-through fills 100%, TP blocked on fill bar k == k_fill, SL > TP on same-bar tie (100% SL wins!)
    bars_tie = [
        _bar(0, 400.2, 405.0, 399.90, 400.1, v=50.0),  # fills at bar 0 (2-tick through for BNB tick=0.01); TP=404 hit on fill bar must NOT exit TP
        _bar(1, 400.5, 405.0, 397.50, 401.0, v=50.0),  # BOTH SL=398 and TP=404 hit on bar 1 -> SL MUST win
        _bar(2, 401.0, 402.0, 400.0, 401.5, v=50.0),
    ]
    res_tie = sim.simulate_queue_2tick_conserv(ord_lim, bars_tie, venue_mode="BINGX_MAINNET", median_60m_vol_1m=100.0)
    assert res_tie["filled"] is True
    assert res_tie["fill_mode"] == "TRADE_THROUGH_2TICK"
    assert res_tie["exit_reason"] == "SL"
    assert res_tie["sl_tp_ties"] == 1
    assert res_tie["risk_cap_breached"] is False

    # 3. 50x isolated liquidation catches wick on mark_low before SL
    ord_50x = SimulatedOrderInputV3(
        order_id="o2", window_id="w1", symbol="BTCUSDT", side="LONG", order_type="LIMIT",
        limit_price=50_000.0, sl_price=48_000.0, tp_price=51_000.0, margin_vst=100.0, leverage=50,
        risk_budget_vst=32.5, t0_ms=t0, ttl_minutes=20,
    )
    bars_liq = [
        _bar(0, 50_010.0, 50_020.0, 49_999.0, 50_005.0, v=50.0),
        _bar(1, 50_000.0, 50_010.0, 49_900.0, 49_950.0, v=50.0, m_l=49_100.0, m_h=50_010.0),
    ]
    res_liq = sim.simulate_queue_2tick_conserv(ord_50x, bars_liq, venue_mode="BINGX_MAINNET", median_60m_vol_1m=10.0)
    assert res_liq["filled"] is True and res_liq["exit_reason"] == "LIQUIDATION"
    assert res_liq["realized_net_pnl_vst"] == pytest.approx(-100.0)

    # 4. 8h signed funding applied at boundary + batch AS_Gap summary
    bars_tp = [
        _bar(0, 400.2, 400.5, 399.90, 400.1, v=50.0),
        _bar(1, 400.1, 404.5, 399.9, 404.0, v=50.0),
    ]
    res_f0 = sim.simulate_queue_2tick_conserv(ord_lim, bars_tp, funding_events=(), venue_mode="BINGX_MAINNET_STRESS", median_60m_vol_1m=100.0)
    res_fp = sim.simulate_queue_2tick_conserv(ord_lim, bars_tp, funding_events=[(t0 + 60_000, 0.0005)], venue_mode="BINGX_MAINNET_STRESS", median_60m_vol_1m=100.0)
    assert res_f0["exit_reason"] == "TP"
    assert res_fp["funding_vst"] > 0.0
    assert res_fp["realized_net_pnl_vst"] < res_f0["realized_net_pnl_vst"]

    batch = summarize_queue_2tick_batch([res_sh, res_tie, res_f0])
    assert batch["fill_rate_pct"] == pytest.approx(66.67, abs=0.01)
    assert batch["sl_tp_ties"] == 1
    assert batch["risk_cap_breaches"] == 0
    assert math.isfinite(batch["as_gap_15m_bps"])
    assert math.isfinite(batch["ev_unc_bps"])


def test_xrp_dyndca_isolated_track_and_5role_scorecard() -> None:
    xrp_base = [
        {"regime": "TREND_DOWN", "dd_vst": 250.0, "lock_debt_vst": 400.0, "grid_revenue_vst": 0.0},
        {"regime": "RANGE_CHOP", "dd_vst": 30.0, "lock_debt_vst": 0.0, "grid_revenue_vst": 100.0},
    ]
    xrp_gated = [
        {"regime": "TREND_DOWN", "dd_vst": 140.0, "lock_debt_vst": 220.0, "grid_revenue_vst": 0.0},
        {"regime": "RANGE_CHOP", "dd_vst": 25.0, "lock_debt_vst": 0.0, "grid_revenue_vst": 88.0},
    ]
    xrp_res = evaluate_xrp_dyndca_regime_gate(xrp_base, xrp_gated)
    assert xrp_res["track"] == "ISOLATED_DYNDCA" and xrp_res["symbol"] == "XRPUSDT"
    assert xrp_res["trend_shock_dd_change_pct"] == pytest.approx(-44.0)
    assert xrp_res["range_chop_revenue_retention_pct"] == pytest.approx(88.0)
    assert xrp_res["passes_gate"] is True

    # 5-role scorecard verdicts
    sc_low_n = score_feature_5roles("mlofi", n_trades=30, ev_unc_mainnet_bps=12.0, ev_unc_vst_bps=5.0, fill_rate_pct=60.0)
    assert isinstance(sc_low_n, ArenaV3FeatureScorecard)
    assert sc_low_n.verdict == "INSUFFICIENT_SAMPLE_N_LT_50"

    sc_core = score_feature_5roles(
        "flush_reversion_tail_z", n_trades=80,
        ev_unc_mainnet_bps=8.5, ev_unc_vst_bps=2.1, fill_rate_pct=52.0, ic_peak=0.09, icir=1.4,
        meta_metrics={"bss": 0.12, "pbo": 0.18},
    )
    assert sc_core.verdict == "KEEP_CORE"
    assert sc_core.entry_trigger["passed"] is True
    assert sc_core.meta_labeling["bss"] == pytest.approx(0.12)

    # EXIT_CAUTION_ONLY feature cannot become KEEP_CORE entry trigger
    sc_rsi = score_feature_5roles("rsi_14", n_trades=80, ev_unc_mainnet_bps=9.0, ev_unc_vst_bps=3.0, fill_rate_pct=60.0)
    assert sc_rsi.exit_caution_only is True
    assert sc_rsi.entry_trigger["passed"] is False
    assert sc_rsi.verdict != "KEEP_CORE"
