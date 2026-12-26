"""Offline unit tests for Weekend Range / Monday Liquidation Sweep & XRP DynDCA v3 Enhancements Study."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.model_arena import simulate_xrp_dyndca_grid_bar_v3
from tools.run_weekend_range_and_dyndca_study import (
    DAY_MS,
    HOUR_MS,
    analyze_weekend_ranges_and_sweeps,
    apply_enhancement_to_regimes,
    build_weekend_membership_masks,
    compute_causal_1h_indicators,
    exact_two_sided_binom_pvalue,
    simulate_dyndca_v3_with_trace,
    verify_all_indicators_zero_lookahead,
)


def _make_synthetic_4w_1h() -> pd.DataFrame:
    """Build 4 exact weeks of 1h candles starting Monday 2024-01-01T00:00:00Z with deterministic sweeps."""
    t0 = int(datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Monday
    n = 4 * 7 * 24 + 48
    ts = t0 + np.arange(n, dtype=np.int64) * HOUR_MS
    op = np.full(n, 1.0000, dtype=np.float64)
    hi = np.full(n, 1.0050, dtype=np.float64)
    lo = np.full(n, 0.9950, dtype=np.float64)
    cl = np.full(n, 1.0000, dtype=np.float64)
    vol = np.full(n, 1000.0, dtype=np.float64)

    # Week 0 (W_CAL Sat=120..168): weekend range [0.9900, 1.0100] (WR = 200 bps around 1.00)
    # Post-weekend Monday (168..192): HIGH_ONLY sweep (+25 bps -> 1.0126) AND reclaim inside [0.99, 1.01] within 4h
    for w, mode_case in enumerate(("HIGH_ONLY", "LOW_ONLY", "DOUBLE_SWEEP", "STAY_INSIDE")):
        base = w * 168
        sat0, mon0 = base + 120, base + 168
        hi[sat0:mon0] = 1.0100
        lo[sat0:mon0] = 0.9900
        if mode_case == "HIGH_ONLY":
            hi[mon0 + 2] = 1.0130  # > 1.0100 * 1.0015 (sweeps WH by 30 bps)
            cl[mon0 + 2] = 1.0080  # closes back inside [0.9900, 1.0100] within 4h!
            lo[mon0 + 6] = 0.9990  # reaches WMid (1.0000)!
        elif mode_case == "LOW_ONLY":
            lo[mon0 + 3] = 0.9870  # sweeps WL by 30 bps
            cl[mon0 + 4] = 0.9920  # reclaims inside within 4h
        elif mode_case == "DOUBLE_SWEEP":
            hi[mon0 + 1] = 1.0130  # sweeps HIGH first
            lo[mon0 + 5] = 0.9870  # then sweeps LOW
        elif mode_case == "STAY_INSIDE":
            hi[mon0 : mon0 + 48] = 1.0080
            lo[mon0 : mon0 + 48] = 0.9920

    return pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})


def test_w_cal_and_w_cme_boundaries_and_exact_hit_rates() -> None:
    df = _make_synthetic_4w_1h()
    res_cal = analyze_weekend_ranges_and_sweeps(df, bar_ms=HOUR_MS, mode="W_CAL", sweep_min_bps=10.0, reclaim_sweep_bps=15.0)
    assert res_cal["available"] is True
    assert res_cal["n_weekends"] == 4
    assert abs(res_cal["wr_bps_median"] - 200.0) < 1e-2

    p24 = res_cal["post_24h_10bps"]
    assert p24["pct_sweep_high_only"] == 25.0
    assert p24["pct_sweep_low_only"] == 25.0
    assert p24["pct_double_sweep"] == 25.0
    assert p24["double_high_first_pct"] == 100.0
    assert p24["pct_stay_inside"] == 25.0
    assert p24["pct_any_sweep"] == 75.0

    rc = res_cal["sweep_reclaim_15bps"]
    assert rc["n_sweeps_15bps_24h"] == 3
    assert rc["reclaim_4h_pct"] >= 66.0
    assert rc["reach_wmid_24h_pct"] >= 66.0

    # Verify W_CME boundary masks (Friday 21:00 UTC -> Sunday 21:00 UTC = exactly 48 1h bars/week)
    ts = df["ts"].to_numpy(dtype=np.int64)
    in_cme, allow_cme, flat_cme = build_weekend_membership_masks(ts[:168], HOUR_MS, mode="W_CME", pre_close_flatten_ms=HOUR_MS)
    assert int(np.sum(in_cme)) == 48
    assert int(np.sum(allow_cme)) == 47
    assert int(np.sum(flat_cme)) == 1
    # First bar in W_CME is index 4*24 + 21 = 117 (Fri 21:00 UTC); flatten bar is index 6*24 + 20 = 164 (Sun 20:00..21:00 UTC)
    assert bool(in_cme[117]) is True and bool(in_cme[116]) is False
    assert bool(flat_cme[164]) is True and bool(in_cme[165]) is False
    assert abs(exact_two_sided_binom_pvalue(5, 10, 0.5) - 1.0) < 1e-9


def test_all_causal_indicators_and_liqmap_zero_lookahead() -> None:
    rng = np.random.default_rng(42)
    n = 420
    t0 = int(datetime(2024, 3, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts = t0 + np.arange(n, dtype=np.int64) * HOUR_MS
    cl = 0.60 + np.cumsum(rng.normal(0.0, 0.004, size=n))
    cl = np.maximum(cl, 0.20)
    op = np.roll(cl, 1)
    op[0] = cl[0]
    hi = np.maximum(op, cl) + rng.uniform(0.001, 0.006, size=n)
    lo = np.minimum(op, cl) - rng.uniform(0.001, 0.006, size=n)
    vol = rng.uniform(1e5, 5e5, size=n)

    df_x = pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})
    df_dvol = pd.DataFrame({"ts": ts, "dvol_close": 55.0 + np.cumsum(rng.normal(0.0, 0.4, size=n))})
    df_oi = pd.DataFrame({"ts": ts, "oi": 1.5e8 + np.cumsum(rng.normal(0.0, 1e6, size=n))})
    df_fn = pd.DataFrame({"ts": ts[::8], "funding_rate": rng.normal(0.0001, 0.0003, size=len(ts[::8]))})
    buy_r = np.clip(0.55 + rng.normal(0.0, 0.08, size=n), 0.15, 0.85)
    df_ls = pd.DataFrame({"ts": ts, "buy_ratio": buy_r, "sell_ratio": 1.0 - buy_r})

    max_diff = verify_all_indicators_zero_lookahead(
        df_x, df_dvol_1h=df_dvol, df_oi_1h=df_oi, df_funding=df_fn, df_ls_1h=df_ls, perturb_factor=1.40
    )
    assert max_diff == 0.0

    ind = compute_causal_1h_indicators(df_x, df_dvol_1h=df_dvol, df_oi_1h=df_oi, df_funding=df_fn, df_ls_1h=df_ls)
    base_regs = np.full(n, "TREND_DOWN", dtype=object)
    # Squeeze guard blocks TREND_DOWN when funding < -1 bps and oi_delta_4h > +2%
    ind["funding_bps"][-1] = -2.5
    ind["oi_delta_4h_pct"][-1] = 3.5
    gated = apply_enhancement_to_regimes(base_regs, ts, ind, enable_e3_squeeze=True)
    assert gated[-1] == "VOL_SHOCK"


def test_trace_simulator_exact_parity_and_weekend_flatten_gate() -> None:
    rng = np.random.default_rng(7)
    n = 360
    t0 = int(datetime(2024, 5, 6, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)  # Monday
    ts = t0 + np.arange(n, dtype=np.int64) * HOUR_MS
    c = 0.55 + 0.02 * np.sin(np.arange(n) / 9.0) + rng.normal(0.0, 0.002, size=n)
    h = c * 1.008
    l = c * 0.992
    regs = np.where((np.arange(n) // 60) % 2 == 0, "RANGE_CHOP", "TREND_DOWN")
    atr = np.full(n, 45.0, dtype=np.float64)
    f_ts = ts[::8]
    f_r = np.full(len(f_ts), 0.0001, dtype=np.float64)

    ref = simulate_xrp_dyndca_grid_bar_v3(
        ts, h, l, c, regs, bar_minutes=60, atr_bps_bar=atr, funding_ts=f_ts, funding_rate=f_r, spread_bps=1.4
    )
    tr = simulate_dyndca_v3_with_trace(
        ts, h, l, c, regs, bar_minutes=60, atr_bps_bar=atr, funding_ts=f_ts, funding_rate=f_r, spread_bps=1.4, record_cycles=True
    )
    assert tr["v3_total_pnl_vst"] == ref["v3_total_pnl_vst"]
    assert tr["n_cycles"] == ref["n_cycles"]

    # Weekend-only mask strictly prevents weekday entries and forces pre-Monday flatten
    in_w, allow_w, flat_w = build_weekend_membership_masks(ts, HOUR_MS, mode="W_CME", pre_close_flatten_ms=HOUR_MS)
    wk_res = simulate_dyndca_v3_with_trace(
        ts, h, l, c, regs,
        bar_minutes=60, atr_bps_bar=atr, funding_ts=f_ts, funding_rate=f_r, spread_bps=1.4,
        entry_allowed_mask=allow_w, force_flatten_mask=flat_w, record_cycles=True,
    )
    assert wk_res["n_cycles"] > 0
    for cy in wk_res["cycles"]:
        idx = int(np.searchsorted(ts, cy["entry_ts_ms"]))
        assert bool(allow_w[idx]) is True
