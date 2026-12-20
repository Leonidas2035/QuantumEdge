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


def test_v34_ladder_pullback_3step_and_profit_pyramid_2step_risk_bounded() -> None:
    """Arena v3.4: 3-step ladder & 2-step profit pyramid have 0 risk breaches & strict k > k_trig causality."""
    from quantum_edge_core.evaluation.model_arena import (
        build_passive_brackets_and_sizing,
        simulate_ladder_pullback_3step_batch,
        simulate_profit_pyramid_2step_batch,
    )
    from quantum_edge_core.execution.venue_profile import build_venue_profile

    venue = build_venue_profile("BINGX_MAINNET")
    spec = venue.get_spec("BNBUSDT")
    br = build_passive_brackets_and_sizing(
        venue, "BNBUSDT", 600.0, atr_bps=40.0, side="LONG",
        passive_offset_bps=0.0, tp_mult=2.0, k_atr=1.5,
        risk_budget_vst=32.5, max_risk_ceiling_vst=42.0, k_vol_est=0.20,
    )
    px = float(br["limit_price"])
    sl = float(br["sl_price"])
    tp = float(br["tp_price"])
    qty = float(br["qty"])
    sl_dist = px - sl

    # --- 1. PULLBACK_LADDER_3STEP: 3 events: (0) Rung 1 only -> TP; (1) All 3 rungs -> TP; (2) All 3 rungs -> 3x SL flash spike ---
    n_bars = 120
    t0_base = 1_760_000_000_000
    ts = t0_base + np.arange(n_bars, dtype=np.int64) * 60_000
    close = np.full(n_bars, px, dtype=np.float64)
    high = np.full(n_bars, px + 0.2, dtype=np.float64)
    low = np.full(n_bars, px - 0.1, dtype=np.float64)
    vol = np.full(n_bars, 200.0, dtype=np.float64)

    # Event 0 (start=0): fills Rung 1 only at bar 1, rallies to TP at bar 5
    low[1] = px - 0.05
    high[5] = tp + 1.0
    close[5] = tp

    # Event 1 (start=30): pulls back through Rung 1, 2, 3 (without hitting SL) at bars 31-33, then hits TP at bar 38
    low[31] = px - 0.05
    low[32] = px - 0.40 * sl_dist
    low[33] = px - 0.70 * sl_dist
    high[38] = tp + 1.0
    close[38] = tp

    # Event 2 (start=60): fills all 3 rungs at bars 61-63, then massive 3x ATR flash spike hits SL at bar 65
    low[61] = px - 0.05
    low[62] = px - 0.40 * sl_dist
    low[63] = px - 0.70 * sl_dist
    low[65] = sl - 15.0  # massive 3x spike through SL
    high[65] = px + 2.0
    close[65] = sl - 5.0

    lad = simulate_ladder_pullback_3step_batch(
        ts_1m=ts, high_1m=high, low_1m=low, close_1m=close, vol_1m=vol,
        funding_ts=np.empty(0, dtype=np.int64), funding_rate=np.empty(0, dtype=np.float64),
        median_60m_vol_1m=vol,
        start_idx_1m=np.array([0, 30, 60], dtype=np.int64),
        t0_ms=np.array([ts[0], ts[30], ts[60]], dtype=np.int64),
        sides=np.array([1, 1, 1], dtype=np.int8),
        entry_prices=np.array([px, px, px], dtype=np.float64),
        sl_prices=np.array([sl, sl, sl], dtype=np.float64),
        tp_prices=np.array([tp, tp, tp], dtype=np.float64),
        base_qtys=np.array([qty, qty, qty], dtype=np.float64),
        atr_bps_arr=np.array([40.0, 40.0, 40.0], dtype=np.float64),
        risk_budgets_vst=np.array([32.5, 32.5, 32.5], dtype=np.float64),
        tick_size=float(spec.tick_size), spread_bps=6.0, k_vol=0.20,
    )
    assert lad["filled"].tolist() == [True, True, True]
    assert int(lad["rungs_filled"][0]) == 1
    assert int(lad["rungs_filled"][1]) == 3
    # Full 3-rung pullback fill must strictly improve average entry price & expand notional vs Rung 1 only
    assert float(lad["avg_entry_price"][1]) < float(lad["avg_entry_price"][0])
    assert float(lad["notional_mult"][1]) > float(lad["notional_mult"][0])
    assert float(lad["net_r"][1]) > float(lad["net_r"][0])
    # Hard AG-04 risk ceiling invariant: 0 breaches even under 3x flash spike across all 3 rungs!
    assert lad["summary"]["risk_cap_breaches"] == 0

    # --- 2. PROFIT_PYRAMID_2STEP: triggers BE +0.25R at +0.80R strictly on bars > k_trig, locks profit on reversal ---
    ts_p = t0_base + np.arange(60, dtype=np.int64) * 60_000
    c_p = np.full(60, px, dtype=np.float64)
    h_p = np.full(60, px + 0.1, dtype=np.float64)
    l_p = np.full(60, px - 0.05, dtype=np.float64)
    v_p = np.full(60, 200.0, dtype=np.float64)

    # Event 0 (start=0): fills Leg 1 at bar 1, hits +0.85R at bar 3 (triggers pyramid), reverses to BE +0.25R at bar 5 (without Leg 2 fill)
    l_p[1] = px - 0.10
    h_p[3] = px + 0.85 * sl_dist
    c_p[3] = px + 0.80 * sl_dist
    h_p[4] = px + 0.82 * sl_dist
    l_p[4] = px + 0.70 * sl_dist  # above Leg 2 limit (+0.55R)
    l_p[5] = px + 0.20 * sl_dist  # hits BE +0.25R stop cleanly on bar 5 > trig_i=3!
    h_p[5] = px + 0.40 * sl_dist
    c_p[5] = px + 0.25 * sl_dist

    # Event 1 (start=20): fills Leg 1 at bar 21, hits +0.85R at bar 23, stays > BE on bar 24, fills Leg 2 (+0.55R) at bar 25, hits TP at bar 28
    l_p[21] = px - 0.10
    h_p[23] = px + 0.85 * sl_dist
    c_p[23] = px + 0.80 * sl_dist
    l_p[24] = px + 0.65 * sl_dist
    h_p[24] = px + 0.85 * sl_dist
    l_p[25] = px + 0.50 * sl_dist  # fills Leg 2 at +0.55R without hitting BE +0.25R
    h_p[25] = px + 0.75 * sl_dist
    l_p[26:29] = px + 0.60 * sl_dist
    h_p[28] = tp + 1.0
    c_p[28] = tp

    pyr = simulate_profit_pyramid_2step_batch(
        ts_1m=ts_p, high_1m=h_p, low_1m=l_p, close_1m=c_p, vol_1m=v_p,
        funding_ts=np.empty(0, dtype=np.int64), funding_rate=np.empty(0, dtype=np.float64),
        median_60m_vol_1m=v_p,
        start_idx_1m=np.array([0, 20], dtype=np.int64),
        t0_ms=np.array([ts_p[0], ts_p[20]], dtype=np.int64),
        sides=np.array([1, 1], dtype=np.int8),
        entry_prices=np.array([px, px], dtype=np.float64),
        sl_prices=np.array([sl, sl], dtype=np.float64),
        tp_prices=np.array([tp, tp], dtype=np.float64),
        base_qtys=np.array([qty, qty], dtype=np.float64),
        risk_budgets_vst=np.array([32.5, 32.5], dtype=np.float64),
        tick_size=float(spec.tick_size), spread_bps=6.0, k_vol=0.10,
    )
    assert pyr["filled"].tolist() == [True, True]
    assert pyr["pyramid_triggered"].tolist() == [True, True]
    assert bool(pyr["leg2_filled"][1]) is True
    assert float(pyr["notional_mult"][1]) == pytest.approx(1.20, abs=0.02)
    # Event 0: sharp reversal after +0.85R caps worst-case combined loss strictly <= 0.15R
    assert float(pyr["net_r"][0]) >= -0.15
    # Event 1: pyramids Leg 2 to TP and strictly beats Event 0 with positive net R
    assert float(pyr["net_r"][1]) > 0.70
    assert pyr["summary"]["risk_cap_breaches"] == 0

