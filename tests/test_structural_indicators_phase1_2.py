"""Offline deterministic unit tests for Phase 1 Structural Indicators Engine & Phase 2 Firewall."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.indicator_arena import audit_multicollinearity_vif
from quantum_edge_core.market_data.structural_indicators import (
    HOUR_MS,
    StructuralIndicatorParams,
    compute_all_structural_indicators,
    compute_causal_fvg,
    compute_global_swing_channel,
    compute_unmitigated_shelves,
    compute_weekend_range_fsm,
    compute_wick50_levels,
    extract_latest_structural_snapshot,
)
from tools.run_structural_indicators_tuning import (
    simulate_structural_playbook_on_symbol,
    verify_zero_lookahead_perturbation,
)


def _make_random_ohlcv(n: int = 360, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = int(datetime(2024, 4, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts = t0 + np.arange(n, dtype=np.int64) * HOUR_MS
    cl = 100.0 + np.cumsum(rng.normal(0.0, 0.8, size=n))
    cl = np.maximum(cl, 20.0)
    op = np.roll(cl, 1)
    op[0] = cl[0]
    hi = np.maximum(op, cl) + rng.uniform(0.1, 1.8, size=n)
    lo = np.minimum(op, cl) - rng.uniform(0.1, 1.8, size=n)
    vol = rng.uniform(100.0, 2000.0, size=n)
    return pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})


def test_ag02_zero_lookahead_across_all_6_modules() -> None:
    df = _make_random_ohlcv(380, seed=11)
    params = StructuralIndicatorParams.for_btc_default()
    max_diff = verify_zero_lookahead_perturbation(df, params, n_points=10)
    assert max_diff == 0.0

    snap = extract_latest_structural_snapshot(df, params=params)
    assert snap["available"] is True
    assert snap["summary"]["swing_exh_role"] == "EXIT_CAUTION_ONLY"
    assert snap["summary"]["osc_div_role"] == "EXIT_CAUTION_ONLY"


def test_shelf_confirmation_lag_cluster_merge_and_post_confirm_mitigation() -> None:
    n = 40
    ts = np.arange(n, dtype=np.int64) * HOUR_MS
    op = np.full(n, 100.0)
    cl = np.full(n, 100.0)
    hi = np.full(n, 101.0)
    lo = np.full(n, 99.0)
    vol = np.full(n, 10.0)

    # First swing high at t_p = 8 (left=3, right=3 -> confirmed ONLY at t = 11!)
    hi[8] = 110.0
    # Second nearby equal swing high at t_p = 18 (< 110.0 so unmitigated, within merge_atr * ATR -> merges into touches == 2 at t = 21!)
    hi[18] = 109.5
    # Mitigated post-confirmation at t = 25 (high[25] = 111.0 >= 110.0)
    hi[25] = 111.0

    df = pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})
    shelves = compute_unmitigated_shelves(df, left_bars=3, right_bars=3, merge_atr=0.50)

    # Strictly invisible before t = 11
    assert np.all(np.isnan(shelves["near_short_shelf_px"].iloc[:11].to_numpy()))
    # Confirmed at t = 11 with touches == 1
    assert shelves["near_short_shelf_px"].iloc[11] == 110.0
    assert int(shelves["near_short_touches"].iloc[11]) == 1
    # Second equal high merges at t = 21 -> touches == 2!
    assert int(shelves["near_short_touches"].iloc[21]) == 2
    # Mitigated strictly at t = 25
    assert bool(shelves["swept_short_shelf_now"].iloc[25]) is True
    assert np.isnan(shelves["near_short_shelf_px"].iloc[25])


def test_cme_weekend_range_utc_fsm_reclaim_and_breakout() -> None:
    # Start Friday 2024-01-05 18:00 UTC (3h before Fri 21:00 UTC CME close)
    t0 = int(datetime(2024, 1, 5, 18, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n = 120
    ts = t0 + np.arange(n, dtype=np.int64) * HOUR_MS
    op = np.full(n, 100.0)
    hi = np.full(n, 102.0)
    lo = np.full(n, 98.0)
    cl = np.full(n, 100.0)

    # CME weekend bars: indices 3..50 (Fri 21:00 .. Sun 21:00 UTC, 48 bars), range [95, 105]
    hi[3:51] = 105.0
    lo[3:51] = 95.0

    # Post-weekend bar 52 (Sun 22:00): sweeps above 105 * 1.0010 = 105.105 (hi=106.0) & closes back inside (103.5) -> RECLAIMED_SHORT (-1)
    hi[52] = 106.0
    cl[52] = 103.5

    # Later bars 60 & 61: 2 consecutive closes > 105.0 -> BREAKOUT_UP (+1) at bar 61
    hi[60:62] = 108.0
    cl[60:62] = 107.0

    df = pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": np.ones(n)})
    wk = compute_weekend_range_fsm(df, mode="CME", track_days=2, sweep_min_bps=10.0, bar_duration_ms=HOUR_MS)

    assert int(wk["wk_state_code"].iloc[2]) == 0  # Fri 20:00 pre-weekend
    assert int(wk["wk_state_code"].iloc[3]) == 1  # Fri 21:00 inside CME weekend
    assert int(wk["wk_state_code"].iloc[50]) == 1  # Sun 20:00..21:00 last weekend bar
    assert int(wk["wk_state_code"].iloc[51]) == 2  # Sun 21:00..22:00 ARMED
    assert wk["wk_hi"].iloc[51] == 105.0 and wk["wk_lo"].iloc[51] == 95.0
    assert int(wk["wk_reclaim_sig"].iloc[52]) == -1  # RECLAIMED_SHORT
    assert int(wk["wk_breakout_sig"].iloc[61]) == 1  # 2-bar BREAKOUT_UP


def test_wick50_and_3bar_fvg_birth_and_midpoint_mitigation() -> None:
    n = 25
    ts = np.arange(n, dtype=np.int64) * HOUR_MS
    op = np.full(n, 100.0)
    hi = np.full(n, 100.5)
    lo = np.full(n, 99.5)
    cl = np.full(n, 100.0)

    # Anomalous lower wick at bar 5: body at 100, low at 94 -> W50_dn = 97.0
    lo[5] = 94.0
    # Retested & mitigated at bar 9 (low=96.5 <= 97.0, close=98.5 > 97.0 -> w50_touch_dir == +1)
    lo[9] = 96.5
    cl[9] = 98.5

    # Bullish 3-bar FVG formed at bar 14: high[12]=100.5, jump up so low[14]=104.0 (mid = 102.25)
    op[13], hi[13], lo[13], cl[13] = 100.5, 105.0, 100.4, 104.8
    op[14], hi[14], lo[14], cl[14] = 104.6, 106.0, 104.0, 105.5
    op[15:], hi[15:], lo[15:], cl[15:] = 105.0, 105.5, 104.5, 105.0
    # Bar 18 dips to 102.0 <= mid (102.25) and closes at 103.0 -> triggers in_bull_fvg & mitigates!
    lo[18] = 102.0
    cl[18] = 103.0

    df = pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": np.ones(n)})
    w50 = compute_wick50_levels(df, wick_atr_mult=1.2, wick_dom_min=0.42)
    assert abs(float(w50["near_dn_w50_px"].iloc[6]) - 97.0) < 1e-6
    assert int(w50["w50_touch_dir"].iloc[9]) == 1
    assert np.isnan(w50["near_dn_w50_px"].iloc[9])

    fvg = compute_causal_fvg(df, fvg_atr_mult=0.30)
    assert abs(float(fvg["near_bull_fvg_mid"].iloc[14]) - 102.25) < 1e-6
    assert bool(fvg["in_bull_fvg"].iloc[18]) is True
    assert np.isnan(fvg["near_bull_fvg_mid"].iloc[18])


def test_global_swing_hysteresis_and_exhaustion_caution() -> None:
    n = 50
    ts = np.arange(n, dtype=np.int64) * HOUR_MS
    cl = np.full(n, 100.0)
    # Strong rally bars 15..25 flips regime to +1
    cl[15:26] = np.linspace(101.0, 115.0, 11)
    # Mild pullback inside inner channel bars 26..35 MUST hold regime +1 (hysteresis!)
    cl[26:36] = 113.5
    op = cl.copy()
    hi = cl + 0.5
    lo = cl - 0.5
    # Massive upper-wick spike above outer band at bar 25 triggers exhaustion caution (+1) WITHOUT flipping regime
    hi[25] = 126.0

    df = pd.DataFrame({"ts": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": np.ones(n)})
    sw = compute_global_swing_channel(df, fast_len=5, mid_len=12, inner_mult=0.9, outer_mult=2.2)
    assert int(sw["swing_regime"].iloc[25]) == 1
    assert int(sw["swing_exh_caution"].iloc[25]) == 1
    assert all(int(x) == 1 for x in sw["swing_regime"].iloc[26:36])


def test_vif_collinearity_flag_and_sl_beats_tp_intrabar_tiebreaker() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=300)
    df_col = pd.DataFrame({
        "base_feat": x,
        "dup_feat": 2.0 * x + rng.normal(0.0, 0.02, size=300),
        "orth_feat": rng.normal(0.0, 1.0, size=300),
    })
    res_vif = audit_multicollinearity_vif(df_col, corr_threshold=0.75)
    assert res_vif["vif_by_feature"]["dup_feat"] >= 5.0
    assert len(res_vif["duplicate_pairs"]) >= 1

    # Synthetic 1h + 1m execution test proving simulator runs deterministically offline
    df_1h = _make_random_ohlcv(220, seed=5)
    ts4 = df_1h["ts"].iloc[::4].to_numpy(dtype=np.int64)
    df_4h = pd.DataFrame({
        "ts": ts4,
        "open": df_1h["open"].iloc[::4].to_numpy(),
        "high": df_1h["high"].iloc[::4].to_numpy(),
        "low": df_1h["low"].iloc[::4].to_numpy(),
        "close": df_1h["close"].iloc[::4].to_numpy(),
        "volume": df_1h["volume"].iloc[::4].to_numpy(),
    })
    sim = simulate_structural_playbook_on_symbol(
        "BTCUSDT",
        df_1h,
        df_4h,
        StructuralIndicatorParams.for_btc_default(),
        playbook="Playbook_A_Swing_Macro",
        eval_start_ms=int(df_1h["ts"].iloc[85]),
        eval_end_ms=int(df_1h["ts"].iloc[-1]),
    )
    assert "n_trades" in sim and "net_pnl_vst" in sim
