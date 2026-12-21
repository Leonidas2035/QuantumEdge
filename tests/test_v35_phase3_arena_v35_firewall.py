"""Offline unit & E2E tests for Arena v3.5 Phase 3.

Strictly offline: ZERO live network calls, REAL_TRADING=false, never touches live download dirs.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from quantum_edge_core.evaluation.indicator_arena import (
    compute_trade_and_calendar_sharpe,
    compute_weighted_huber_loss,
    evaluate_4y_lorco_and_walk_forward,
    evaluate_ag05_cmda_consistency,
    evaluate_ag08_selective_calibration,
    evaluate_high_risk_sub_arena,
)
from quantum_edge_core.evaluation.model_arena import (
    simulate_ladder_pullback_3step_batch_v35,
    simulate_profit_pyramid_2step_batch_v35,
    simulate_xrp_dyndca_grid_1m_v3,
)
from quantum_edge_core.market_data.institutional_features import (
    ARENA_V35_FACTOR_NAMES,
    compute_arena_v35_factor_panel,
)
from tools.run_indicator_arena import ARENA_V35_STRATEGIES, run_cli_arena_v35


def test_v35_p3_ladder_and_pyramid_queue2tick_funding_t1_cross_vs_isolated_and_chandelier() -> None:
    """Verify QUEUE_2TICK_CONSERV, exact 8h funding, t1_ms, 0 CROSS liqs on 4% flash-spike, ISOLATED mark_1m liq & 4h pyramid."""
    n_bars = 600
    base_ts = 1_700_000_000_000
    ts_1m = base_ts + np.arange(n_bars, dtype=np.int64) * 60_000
    close = np.full(n_bars, 100.0, dtype=np.float64)
    high = np.full(n_bars, 100.1, dtype=np.float64)
    low = np.full(n_bars, 99.9, dtype=np.float64)
    vol = np.full(n_bars, 500.0, dtype=np.float64)
    med60 = np.full(n_bars, 100.0, dtype=np.float64)

    # Bar 5: passive limit fill at 100.0 (crosses 2 ticks below 100.0 = 99.98 with ample volume)
    low[5] = 99.90
    # Bar 20: 4.0% flash-spike down on mark_low_1m (to 96.0) while SL is at 95.0 (below liq_dist=3% in ISOLATED!)
    mark_hi = high.copy()
    mark_lo = low.copy()
    mark_lo[20] = 96.0
    # Bar 50..150: strong uptrend to 108.0 then pullback to 104.0 to trigger Chandelier trailing exit
    close[25:100] = np.linspace(100.5, 108.0, 75)
    high[25:100] = close[25:100] + 0.2
    low[25:100] = close[25:100] - 0.2
    mark_hi[25:100] = high[25:100]
    mark_lo[25:100] = low[25:100]
    close[100:160] = np.linspace(108.0, 102.0, 60)
    high[100:160] = close[100:160] + 0.1
    low[100:160] = close[100:160] - 0.1
    mark_hi[100:160] = high[100:160]
    mark_lo[100:160] = low[100:160]

    # Exact 8h funding event at bar 40 (+10 bps -> LONG pays 10 bps)
    funding_ts = np.asarray([ts_1m[40]], dtype=np.int64)
    funding_rate = np.asarray([0.0010], dtype=np.float64)

    common = dict(
        ts_1m=ts_1m,
        high_1m=high,
        low_1m=low,
        close_1m=close,
        vol_1m=vol,
        mark_high_1m=mark_hi,
        mark_low_1m=mark_lo,
        funding_ts=funding_ts,
        funding_rate=funding_rate,
        median_60m_vol_1m=med60,
        start_idx_1m=np.asarray([0], dtype=np.int64),
        t0_ms=np.asarray([ts_1m[0]], dtype=np.int64),
        sides=np.asarray([1], dtype=np.int8),
        p1_arr=np.asarray([100.0], dtype=np.float64),
        sl_arr=np.asarray([95.0], dtype=np.float64),
        tp_arr=np.asarray([110.0], dtype=np.float64),
        atr_abs_arr=np.asarray([1.0], dtype=np.float64),
        risk_1r_arr=np.asarray([50.0], dtype=np.float64),
        full_notional_arr=np.asarray([1000.0], dtype=np.float64),
        liq_dist_rate_arr=np.asarray([0.03], dtype=np.float64),  # 3% isolated liq distance
        weights=(0.60, 0.25, 0.15),
        tick_size=0.01,
        spread_bps=2.0,
        tp_mode="CHANDELIER_2_25ATR",
    )

    # 1) ISOLATED detects liquidation on mark_low_1m=96.0 (< 97.0 liq_px) at bar 20
    res_iso = simulate_ladder_pullback_3step_batch_v35(**common, margin_mode="ISOLATED")
    assert res_iso["filled"][0]
    assert res_iso["liquidated"][0]
    assert int(res_iso["t1_ms"][0]) == int(ts_1m[20])

    # 2) CROSS survives the 4% flash-spike with 0 liquidations, pays 8h funding, and trails Chandelier to positive exit!
    res_cross = simulate_ladder_pullback_3step_batch_v35(**common, margin_mode="CROSS", cross_equity_vst=10_000.0)
    assert res_cross["filled"][0]
    assert not res_cross["liquidated"][0]
    assert res_cross["summary"]["n_liquidated"] == 0
    assert int(res_cross["t1_ms"][0]) > int(ts_1m[100])
    assert float(res_cross["net_r"][0]) > 0.0

    # 3) Verify exact 8h funding deduction: zero funding produces higher net_pnl_bps by exactly 10 bps
    res_nofund = simulate_ladder_pullback_3step_batch_v35(
        **{**common, "funding_rate": np.asarray([0.0], dtype=np.float64)},
        margin_mode="CROSS",
        cross_equity_vst=10_000.0,
    )
    assert abs((float(res_nofund["net_pnl_bps"][0]) - float(res_cross["net_pnl_bps"][0])) - 10.0) < 1e-6

    # 4) QUEUE_2TICK_CONSERV blocks fill when volume is too thin
    res_thin = simulate_ladder_pullback_3step_batch_v35(
        **{**common, "vol_1m": np.full(n_bars, 0.1, dtype=np.float64)},
        margin_mode="CROSS",
    )
    assert not res_thin["filled"][0]

    # 5) 4h Pyramid blocked on 1h, active on 4h with +1.5R trigger and causal Net-Zero BE + Chandelier
    pyr_1h = simulate_profit_pyramid_2step_batch_v35(
        ts_1m=ts_1m,
        high_1m=high,
        low_1m=low,
        close_1m=close,
        vol_1m=vol,
        mark_high_1m=mark_hi,
        mark_low_1m=mark_lo,
        funding_ts=funding_ts,
        funding_rate=funding_rate,
        median_60m_vol_1m=med60,
        start_idx_1m=np.asarray([0], dtype=np.int64),
        t0_ms=np.asarray([ts_1m[0]], dtype=np.int64),
        sides=np.asarray([1], dtype=np.int8),
        entry_prices=np.asarray([100.0], dtype=np.float64),
        sl_prices=np.asarray([97.0], dtype=np.float64),
        atr_4h_abs_arr=np.asarray([1.0], dtype=np.float64),
        risk_1r_arr=np.asarray([50.0], dtype=np.float64),
        base_notional_arr=np.asarray([1000.0], dtype=np.float64),
        timeframe="1h",
        margin_mode="CROSS",
    )
    assert pyr_1h["summary"]["enabled"] is False
    assert pyr_1h["summary"]["n_filled"] == 0

    pyr_4h = simulate_profit_pyramid_2step_batch_v35(
        ts_1m=ts_1m,
        high_1m=high,
        low_1m=low,
        close_1m=close,
        vol_1m=vol,
        mark_high_1m=mark_hi,
        mark_low_1m=mark_lo,
        funding_ts=funding_ts,
        funding_rate=funding_rate,
        median_60m_vol_1m=med60,
        start_idx_1m=np.asarray([0], dtype=np.int64),
        t0_ms=np.asarray([ts_1m[0]], dtype=np.int64),
        sides=np.asarray([1], dtype=np.int8),
        entry_prices=np.asarray([100.0], dtype=np.float64),
        sl_prices=np.asarray([97.0], dtype=np.float64),  # 1R = 3.0 -> +1.5R trigger at 104.5
        atr_4h_abs_arr=np.asarray([1.0], dtype=np.float64),
        risk_1r_arr=np.asarray([50.0], dtype=np.float64),
        base_notional_arr=np.asarray([1000.0], dtype=np.float64),
        timeframe="4h",
        add_trigger_r=1.5,
        margin_mode="CROSS",
    )
    assert pyr_4h["summary"]["enabled"] is True
    assert pyr_4h["filled"][0]
    assert pyr_4h["pyramid_triggered"][0]
    assert float(pyr_4h["notional_mult"][0]) == 1.5
    assert int(pyr_4h["t1_ms"][0]) > int(ts_1m[100])
    assert float(pyr_4h["net_r"][0]) > 0.0


def test_v35_p3_ag05_nadeau_bengio_rejects_spikes_and_noise_passes_consistent() -> None:
    """Nadeau–Bengio AG-05 rejects 1-week spikes & noise, tightens t_stat vs naive, and passes consistent clusters."""
    # 1) 1-week spike in 15 CPCV folds -> REJECT
    spike = [0.08] + [0.0] * 14
    r_spike = evaluate_ag05_cmda_consistency(spike, n_test_ratio=0.50)
    assert r_spike["passed"] is False
    assert r_spike["t_stat_corrected"] < r_spike["t_stat_naive"]

    # 2) Zero-mean noise -> REJECT
    noise = [0.004, -0.005, 0.002, -0.003, 0.001, -0.002, 0.003, -0.001, 0.002, -0.004, 0.001, -0.001, 0.002, -0.002, 0.001]
    r_noise = evaluate_ag05_cmda_consistency(noise, n_test_ratio=0.50)
    assert r_noise["passed"] is False

    # 3) Genuine 15/15 consistent cluster -> PASS even under Nadeau-Bengio variance correction!
    consistent = [0.012, 0.011, 0.013, 0.010, 0.012, 0.011, 0.014, 0.012, 0.011, 0.013, 0.012, 0.011, 0.012, 0.013, 0.011]
    r_ok = evaluate_ag05_cmda_consistency(consistent, n_test_ratio=0.50)
    assert r_ok["t_stat_corrected"] < r_ok["t_stat_naive"]
    assert r_ok["pos_fold_pct"] == 100.0
    assert r_ok["t_stat_corrected"] >= 2.0
    assert r_ok["p_wilcoxon"] < 0.05
    assert r_ok["passed"] is True

    # 4) Weighted Huber loss finite & normalized
    huber = compute_weighted_huber_loss([1.0, -1.0, 2.0], [0.8, -0.5, 1.5], [1.0, 0.5, 0.5])
    assert huber > 0.0 and np.isfinite(huber)


def test_v35_p3_ag08_selective_calibration_passes_calibrated_rejects_overconfident() -> None:
    """AG-08 passes calibrated crypto meta-filter (AUC~0.60) and rejects overconfident uncalibrated scores."""
    rng = np.random.default_rng(42)
    n = 400
    # True probabilities spanning [0.35, 0.65] -> realistic crypto SNR
    p_true = rng.uniform(0.35, 0.68, size=n)
    y = (rng.uniform(0.0, 1.0, size=n) < p_true).astype(int)
    net_r = np.where(y == 1, 1.8, -1.0)

    r_cal = evaluate_ag08_selective_calibration(y, p_true, net_r)
    assert r_cal["aece_10"] <= 0.05
    assert r_cal["log_loss"] < r_cal["base_rate_log_loss"]
    assert r_cal["bss_global"] > 0.0
    assert r_cal["top25_ev_lift_r"] >= 0.15
    assert r_cal["rank_ic"] >= 0.05
    assert r_cal["selective_bss_q75"] >= 0.02
    assert r_cal["passed"] is True

    # Overconfident raw scores (pushed toward 0.05 / 0.95) -> REJECT
    p_over = np.where(p_true >= 0.5, 0.95, 0.05)
    r_bad = evaluate_ag08_selective_calibration(y, p_over, net_r)
    assert r_bad["aece_10"] > 0.05
    assert r_bad["passed"] is False


def test_v35_p3_high_risk_sub_arena_disqualifies_flat_passes_crisis_alpha() -> None:
    """High-Risk Sub-Arena disqualifies Always-Flat and passes active crisis alpha under 2x spread stress."""
    n_weeks = 52
    w_vol = np.linspace(1.0, 5.0, n_weeks)

    # Always-Flat (Cash) -> disqualified (0% participation)
    res_flat = evaluate_high_risk_sub_arena(
        np.zeros(n_weeks),
        w_vol,
        np.zeros(n_weeks, dtype=np.int64),
        np.zeros(0),
        cross_liquidations=0,
    )
    assert res_flat["disqualified"] is True
    assert res_flat["passed"] is False

    # Active Crisis Alpha: strong positive R in Top-20% vol weeks, 0 CROSS liqs, Tail>=2R >= 40%
    w_r = np.full(n_weeks, 0.1, dtype=np.float64)
    w_r[-11:] = np.array([2.4, 3.1, 1.8, 2.9, 2.2, 3.5, 1.6, 2.7, 3.0, 2.5, 2.8])
    w_n = np.full(n_weeks, 2, dtype=np.int64)
    trade_r = np.array([2.5, 3.0, -1.0, 2.2, 1.1, 2.8, -1.0, 2.4, 3.2, 0.8])
    res_ok = evaluate_high_risk_sub_arena(
        w_r,
        w_vol,
        w_n,
        trade_r,
        weekly_returns_r_2x_spread=w_r - 0.15,
        cross_liquidations=0,
    )
    assert res_ok["disqualified"] is False
    assert res_ok["part_top20_pct"] >= 60.0
    assert res_ok["ccr"] >= 0.25
    assert res_ok["p_vs_cash"] < 0.05
    assert res_ok["tail_ge_2r_pct"] >= 35.0
    assert res_ok["crisis_sum_r_2x_spread"] > 0.0
    assert res_ok["passed"] is True


def test_v35_p3_xrp_dyndca_v3_outperforms_v1_on_4_regimes() -> None:
    """XRPUSDT DynDCA v3 (Regime-Mirrored Short Grid + PostOnly TP + 380 bps SL) beats v1 on PnL & Worst uPnL."""
    n = 6000
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    close = np.empty(n, dtype=np.float64)
    regs = np.empty(n, dtype=object)

    # 1) RANGE_CHOP (0..2000): clean oscillating range around 1.00 (+-1.5%)
    t1 = np.arange(2000)
    close[:2000] = 1.0 + 0.015 * np.sin(2.0 * np.pi * t1 / 240.0)
    regs[:2000] = "RANGE_CHOP"

    # 2) TREND_DOWN (2000..4000): sharp -25% bear trend with small bounces (destroys v1 LONG-only, profits v3 SHORT-DCA!)
    t2 = np.arange(2000)
    close[2000:4000] = 1.0 - 0.25 * (t2 / 2000.0) + 0.008 * np.sin(2.0 * np.pi * t2 / 180.0)
    regs[2000:4000] = "TREND_DOWN"

    # 3) VOL_SHOCK (4000..4500): violent whipsaw (v3 pauses new cycles)
    t3 = np.arange(500)
    close[4000:4500] = 0.75 + 0.04 * np.sin(2.0 * np.pi * t3 / 30.0)
    regs[4000:4500] = "VOL_SHOCK"

    # 4) TREND_UP (4500..6000): steady +15% recovery
    t4 = np.arange(1500)
    close[4500:6000] = 0.75 + 0.15 * (t4 / 1500.0) + 0.008 * np.sin(2.0 * np.pi * t4 / 200.0)
    regs[4500:6000] = "TREND_UP"

    high = close * 1.003
    low = close * 0.997
    res = simulate_xrp_dyndca_grid_1m_v3(ts, high, low, close, regs, spread_bps=28.0)
    assert res["available"] is True
    assert res["n_cycles"] > 0
    assert res["n_short_cycles"] > 0  # SHORT-DCA activated in TREND_DOWN
    assert res["n_vol_shock_paused_bars"] > 0  # VOL_SHOCK paused new cycles
    assert res["v1_cum_max_dd_vst"] >= res["v1_cycle_max_dd_vst"]
    assert res["v3_total_pnl_vst"] > res["v1_base_net_pnl_vst"]
    assert res["v3_max_dd_vst"] <= res["v1_cum_max_dd_vst"]

    # Same-bar L1 fill + TP MUST be blocked (i == l1_fill_i cannot TP!)
    ts_sb = 1_700_000_000_000 + np.arange(80, dtype=np.int64) * 60_000
    c_sb = np.full(80, 1.00, dtype=np.float64)
    h_sb = np.full(80, 1.001, dtype=np.float64)
    l_sb = np.full(80, 0.999, dtype=np.float64)
    # Bar 0 spikes high enough to hit TP (+200 bps) on the exact same bar L1 fills -> MUST NOT close on bar 0!
    h_sb[0] = 1.03
    l_sb[0] = 0.999
    r_sb = simulate_xrp_dyndca_grid_1m_v3(ts_sb, h_sb, l_sb, c_sb, np.full(80, "RANGE_CHOP", dtype=object), spread_bps=1.4)
    assert r_sb["n_cycles"] == 1  # Only closes at end-of-window bar 79, NOT on bar 0!


def _write_synthetic_store(root: Path, *, is_4y: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    syms = ["BTCUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "XRPUSDT"]
    files_meta: dict[str, dict] = {}

    def _save(name: str, df: pd.DataFrame) -> None:
        p = root / name
        df.to_parquet(p, index=False)
        files_meta[name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows_total": len(df)}

    if not is_4y:
        start_ms = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp() * 1000)
        n_1m = 4 * 1440  # 4 days of 1m bars
        end_ms = start_ms + n_1m * 60_000
        ts_1m = start_ms + np.arange(n_1m, dtype=np.int64) * 60_000
        rng = np.random.default_rng(7)
        for idx_s, sym in enumerate(syms):
            base = 50000.0 if sym == "BTCUSDT" else (600.0 if sym == "BNBUSDT" else 15.0 + idx_s * 5.0)
            c = base * np.exp(np.cumsum(rng.normal(0.0, 0.0012, size=n_1m)))
            o = np.roll(c, 1)
            o[0] = c[0]
            h = np.maximum(o, c) * 1.0015
            l = np.minimum(o, c) * 0.9985
            v = np.full(n_1m, 500.0)
            df_1m = pd.DataFrame({"ts": ts_1m, "open": o, "high": h, "low": l, "close": c, "volume": v})
            _save(f"{sym}_ohlcv_1m.parquet", df_1m)
            _save(f"{sym}_mark_1m.parquet", df_1m)
            for tf, mult in (("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440)):
                step_rows = n_1m // mult
                sl = df_1m.iloc[: step_rows * mult]
                df_tf = pd.DataFrame({
                    "ts": sl["ts"].to_numpy()[::mult],
                    "open": sl["open"].to_numpy()[::mult],
                    "high": sl["high"].to_numpy().reshape(step_rows, mult).max(axis=1),
                    "low": sl["low"].to_numpy().reshape(step_rows, mult).min(axis=1),
                    "close": sl["close"].to_numpy()[mult - 1 :: mult],
                    "volume": sl["volume"].to_numpy().reshape(step_rows, mult).sum(axis=1),
                })
                _save(f"{sym}_ohlcv_{tf}.parquet", df_tf)
            f_ts = np.arange(start_ms, end_ms, 8 * 3_600_000, dtype=np.int64)
            _save(f"{sym}_funding.parquet", pd.DataFrame({"ts": f_ts, "funding_rate": np.full(len(f_ts), 0.0001)}))
            oi_ts = np.arange(start_ms, end_ms, 900_000, dtype=np.int64)
            _save(f"{sym}_oi_15m.parquet", pd.DataFrame({"ts": oi_ts, "oi": np.linspace(10000.0, 12000.0, len(oi_ts))}))
        man = {
            "schema": "QE_ARENA_60D_DATASET_V3",
            "symbols": syms,
            "core_symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
            "anchor_symbols": ["BTCUSDT"],
            "isolated_dyndca_symbols": ["XRPUSDT"],
            "eval_start_ms": start_ms + 24 * 3_600_000,
            "eval_end_ms": end_ms,
            "l2_source": "HISTORICAL_PROXY",
            "oi_source": "BYBIT_V5_HIST_PROXY",
            "files": files_meta,
        }
        man["dataset_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
        (root / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    else:
        # Compact 4-epoch synthetic 4y store (2022, 2023, 2024, 2025)
        ep_starts = [
            int(datetime(2022, 6, 1, tzinfo=timezone.utc).timestamp() * 1000),
            int(datetime(2023, 6, 1, tzinfo=timezone.utc).timestamp() * 1000),
            int(datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp() * 1000),
            int(datetime(2025, 6, 1, tzinfo=timezone.utc).timestamp() * 1000),
        ]
        ts_list = []
        for s in ep_starts:
            ts_list.extend(list(s + np.arange(20, dtype=np.int64) * 14_400_000))
        ts_4h = np.asarray(ts_list, dtype=np.int64)
        for sym in syms:
            c = 100.0 * np.exp(np.linspace(0.0, 0.2, len(ts_4h)))
            df_4h = pd.DataFrame({"ts": ts_4h, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(len(ts_4h), 100.0)})
            _save(f"{sym}_ohlcv_4h.parquet", df_4h)
            _save(f"{sym}_ohlcv_1h.parquet", df_4h)
            _save(f"{sym}_ohlcv_1d.parquet", df_4h)
            _save(f"{sym}_funding.parquet", pd.DataFrame({"ts": ts_4h[:5], "funding_rate": np.zeros(5)}))
            _save(f"{sym}_oi_1h.parquet", pd.DataFrame({"ts": ts_4h[:5], "oi": np.full(5, 1000.0)}))
        man4 = {
            "schema": "QE_CYCLE_4Y_DATASET_V35",
            "symbols": syms,
            "core_symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
            "eval_start_ms": int(ts_4h[0]),
            "eval_end_ms": int(ts_4h[-1]),
            "files": files_meta,
        }
        man4["dataset_sha256"] = hashlib.sha256(json.dumps(man4, sort_keys=True).encode()).hexdigest()
        (root / "cycle_4y_manifest.json").write_text(json.dumps(man4), encoding="utf-8")


def test_v35_p3_e2e_arena_v35_s01_to_s17_4y_lorco_and_zero_lookahead(tmp_path: Path) -> None:
    """Full E2E --arena-v35 (S01..S17 + 4y LORCO + trade_SR/calendar_SR + 0 N/A) + 0.00e+00 factor perturbation."""
    d_main = tmp_path / "synth_360d"
    d_4y = tmp_path / "synth_4y"
    out_dir = tmp_path / "out_v35"
    _write_synthetic_store(d_main, is_4y=False)
    _write_synthetic_store(d_4y, is_4y=True)

    rep = run_cli_arena_v35(
        source_dataset_dir=d_main,
        out_dir=out_dir,
        cycle_4y_dir=d_4y,
        timeframe="4h",
        margin_mode="CROSS",
    )
    assert rep["schema"] == "QE_INDICATOR_ARENA_V35_REPORT"
    # All 10 gates AG-01..AG-10 (including AG-02!) must be present and genuinely computed
    assert set(rep["acceptance_gates"].keys()) == {f"AG-{i:02d}" for i in range(1, 11)}
    assert rep["acceptance_gates"]["AG-02"]["passed"] is True
    assert "verdict=" in rep["acceptance_gates"]["AG-06"]["detail"]
    assert rep["high_risk_sub_arena"]["weekly_btc_vol_source"] == "REAL_CAUSAL_BTC_1H_RV"
    assert "ag05_cmda_audit" in rep and "ag08_calibration_audit" in rep
    assert len(rep["locked_blind_top5"]) == 5
    assert rep["xrp_dyndca_v3"]["available"] is True
    assert "tuned_blind_vst" in rep["xrp_dyndca_v3"] and "tuned_blind_mainnet" in rep["xrp_dyndca_v3"]
    assert set(rep["strategy_matrix"].keys()) == set(ARENA_V35_STRATEGIES)
    assert "S17_stat_arb_pair_spread_4h" in rep["strategy_matrix"]
    for sid, sm in rep["strategy_matrix"].items():
        assert "DEV" in sm and "BLIND" in sm
        assert "trade_SR" in sm["DEV"]["BINGX_MAINNET"]
        assert "calendar_SR" in sm["DEV"]["BINGX_MAINNET"]
    assert len(rep["entry_mechanics_ablation"]) == 6
    assert rep["cycle_4y_lorco"] is not None
    assert set(rep["cycle_4y_lorco"]["epochs"].keys()) == {
        "E1_2022_BEAR",
        "E2_2023_RECOVERY",
        "E3_2024_ETF_HALVING",
        "E4_2025_2026_INSTITUTIONAL",
    }
    md_text = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "N/A" not in md_text
    assert Path(rep["json_path"]).is_file()

    # Future-Bar Perturbation on compute_arena_v35_factor_panel -> exact 0.00e+00 diff
    n_h = 120
    t_h = 1_700_000_000_000 + np.arange(n_h, dtype=np.int64) * 3_600_000
    c_h = 100.0 + np.sin(np.arange(n_h) / 5.0) * 3.0
    o_h, hi_h, lo_h = c_h.copy(), c_h + 1.0, c_h - 1.0
    sp_h = c_h * 0.999
    btc_h = 50000.0 + np.cos(np.arange(n_h) / 6.0) * 500.0
    dv_h = np.full(n_h, 55.0)
    oi_h = np.linspace(10000.0, 12000.0, n_h)
    fr_h = np.full(n_h, 0.0001)

    t0_eval = np.asarray([t_h[80]], dtype=np.int64)
    before = compute_arena_v35_factor_panel(
        t0_eval,
        perp_1h_ts=t_h, perp_1h_open=o_h, perp_1h_high=hi_h, perp_1h_low=lo_h, perp_1h_close=c_h,
        spot_1h_ts=t_h, spot_1h_close=sp_h, btc_1h_ts=t_h, btc_1h_close=btc_h,
        dvol_1h_ts=t_h, dvol_1h_close=dv_h, oi_ts=t_h, oi_val=oi_h, funding_ts=t_h, funding_rate=fr_h,
        link_1h=(t_h, c_h), aave_1h=(t_h, sp_h * 1.1), bnb_1h=(t_h, c_h * 5.0),
    )

    # Perturb ALL future bars (ts >= t0_eval[0] for bars; ts > t0_eval[0] for asof OI/funding)
    c_p, o_p, hi_p, lo_p, sp_p, btc_p, dv_p = c_h.copy(), o_h.copy(), hi_h.copy(), lo_h.copy(), sp_h.copy(), btc_h.copy(), dv_h.copy()
    oi_p, fr_p = oi_h.copy(), fr_h.copy()
    c_p[80:] *= 1.40; o_p[80:] *= 1.40; hi_p[80:] *= 1.40; lo_p[80:] *= 1.40
    sp_p[80:] *= 1.40; btc_p[80:] *= 1.40; dv_p[80:] *= 1.40
    oi_p[81:] *= 10.0; fr_p[81:] *= 10.0

    after = compute_arena_v35_factor_panel(
        t0_eval,
        perp_1h_ts=t_h, perp_1h_open=o_p, perp_1h_high=hi_p, perp_1h_low=lo_p, perp_1h_close=c_p,
        spot_1h_ts=t_h, spot_1h_close=sp_p, btc_1h_ts=t_h, btc_1h_close=btc_p,
        dvol_1h_ts=t_h, dvol_1h_close=dv_p, oi_ts=t_h, oi_val=oi_p, funding_ts=t_h, funding_rate=fr_p,
        link_1h=(t_h, c_p), aave_1h=(t_h, sp_p * 1.1), bnb_1h=(t_h, c_p * 5.0),
    )
    for k in ARENA_V35_FACTOR_NAMES:
        assert float(np.max(np.abs(before[k] - after[k]))) == 0.0, f"Lookahead leaked in factor {k}"
