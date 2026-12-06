"""Offline Stage 5 verification: HonestMakerQueueSimulator, 6 stress scenarios & 5-arm ablation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from quantum_edge_core.evaluation import (
    HonestMakerQueueSimulator,
    MakerQueueConfig,
    run_5arm_lock_ablation_on_dataset,
    run_lock_stress_suite_v4,
)


def test_honest_maker_queue_shallow_touch_partial_and_race_fill() -> None:
    sim = HonestMakerQueueSimulator(MakerQueueConfig())

    # 1. Shallow touch (ticks_through == 0) with small volume: v_eff <= q_ahead -> 0 fill!
    # d_bbo = 0.25 * 1000 = 250, q_ahead = 0.65 * 250 = 162.5
    # touch bar vol = 500 -> v_eff = 0.15 * 500 = 75 < 162.5
    shallow_bars = [
        {"ts": 1000, "open": 100.2, "high": 100.3, "low": 100.0, "close": 100.2, "volume": 500.0},
        {"ts": 2000, "open": 100.2, "high": 100.5, "low": 100.1, "close": 100.4, "volume": 500.0},
    ]
    r_shallow = sim.simulate_post_only_order(
        order_id="ord-shallow",
        side="BUY",
        limit_price=100.0,
        qty=50.0,
        tick_size=0.01,
        median_1m_vol=1000.0,
        future_1m_bars=shallow_bars,
        ttl_bars=4,
    )
    assert r_shallow.filled_qty == 0.0
    assert r_shallow.status == "EXPIRED_UNFILLED"
    assert r_shallow.fees_vst == 0.0
    assert r_shallow.remaining_queue_ahead < 162.5

    # 2. Partial fill: ticks_through == 1 -> v_eff = 0.50 * 350 = 175 > 162.5 -> take = 12.5 < 50
    partial_bars = [
        {"ts": 1000, "open": 100.1, "high": 100.2, "low": 99.99, "close": 100.05, "volume": 350.0},
        {"ts": 2000, "open": 100.05, "high": 100.3, "low": 100.05, "close": 100.2, "volume": 200.0},
    ]
    r_partial = sim.simulate_post_only_order(
        order_id="ord-partial",
        side="BUY",
        limit_price=100.0,
        qty=50.0,
        tick_size=0.01,
        median_1m_vol=1000.0,
        future_1m_bars=partial_bars,
        ttl_bars=4,
    )
    assert r_partial.status == "PARTIAL_FILLED"
    assert 0.0 < r_partial.filled_qty < 50.0

    # 3. Full fill with fees and 5m adverse selection
    full_bars = [
        {"ts": 1000, "open": 100.1, "high": 100.2, "low": 99.90, "close": 99.95, "volume": 2000.0},
        {"ts": 2000, "open": 99.95, "high": 100.0, "low": 99.80, "close": 99.85, "volume": 1000.0},
        {"ts": 3000, "open": 99.85, "high": 99.9, "low": 99.70, "close": 99.75, "volume": 1000.0},
        {"ts": 4000, "open": 99.75, "high": 99.8, "low": 99.60, "close": 99.65, "volume": 1000.0},
        {"ts": 5000, "open": 99.65, "high": 99.7, "low": 99.55, "close": 99.60, "volume": 1000.0},
        {"ts": 6000, "open": 99.60, "high": 99.65, "low": 99.45, "close": 99.50, "volume": 1000.0},
    ]
    r_full = sim.simulate_post_only_order(
        order_id="ord-full",
        side="BUY",
        limit_price=100.0,
        qty=50.0,
        tick_size=0.01,
        median_1m_vol=1000.0,
        future_1m_bars=full_bars,
        ttl_bars=4,
    )
    assert r_full.status == "FILLED"
    assert r_full.filled_qty == 50.0
    assert math.isclose(r_full.fees_vst, 50.0 * 100.0 * 2.0 / 10_000.0, rel_tol=1e-9)
    assert r_full.adverse_selection_5m_bps is not None
    assert math.isclose(r_full.adverse_selection_5m_bps, -50.0, rel_tol=1e-6)

    # 4. Deterministic cancel race fill on high-range breached bar (p_race == 1.0 when rng_bps >= 60)
    race_bars = [
        {"ts": 1000, "open": 100.5, "high": 100.6, "low": 100.2, "close": 100.3, "volume": 500.0},
        {"ts": 2000, "open": 100.3, "high": 100.4, "low": 99.5, "close": 99.6, "volume": 2000.0},
    ]
    r_race_1 = sim.simulate_post_only_order(
        order_id="ord-race-det",
        side="BUY",
        limit_price=100.0,
        qty=50.0,
        tick_size=0.01,
        median_1m_vol=1000.0,
        future_1m_bars=race_bars,
        ttl_bars=4,
        cancel_at_bar_idx=1,
    )
    r_race_2 = sim.simulate_post_only_order(
        order_id="ord-race-det",
        side="BUY",
        limit_price=100.0,
        qty=50.0,
        tick_size=0.01,
        median_1m_vol=1000.0,
        future_1m_bars=race_bars,
        ttl_bars=4,
        cancel_at_bar_idx=1,
    )
    assert r_race_1.status == "CANCEL_RACE_FILLED"
    assert r_race_1 == r_race_2


def test_6_stress_scenarios_both_venues_safety_and_economics() -> None:
    report = run_lock_stress_suite_v4(venues=("BINGX_VST", "BINGX_MAINNET"), seed=42)
    assert report["all_safety_passed"] is True
    expected_ids = {
        "S1_DUMP_6PCT",
        "S2_V_REVERSAL",
        "S3_LONG_RANGE",
        "S4_VWAP_CHOP",
        "S5_HIGH_NEGATIVE_FUNDING",
        "S6_EXTREME_VST_SPREAD_40BPS",
    }
    for venue_id in ("BINGX_VST", "BINGX_MAINNET"):
        v_res = report["venues"][venue_id]
        assert set(v_res.keys()) == expected_ids
        for sc_id, res in v_res.items():
            assert res.safety_passed is True, f"{venue_id} {sc_id} failed safety"
            assert res.unauthorized_market_scalps == 0
            assert math.isfinite(res.final_p_liq_vst)
            assert math.isfinite(res.peak_lock_debt_vst)
        assert v_res["S6_EXTREME_VST_SPREAD_40BPS"].adaptive_hedge_trigger_bps >= 120.0
        assert v_res["S6_EXTREME_VST_SPREAD_40BPS"].maker_fill_ratio == 1.0
        assert v_res["S5_HIGH_NEGATIVE_FUNDING"].funding_paid_vst > 0.0


def test_5arm_ablation_on_real_arena_7d_live_and_ablation_comparison() -> None:
    dataset_dir = Path("/home/layman/QuantumEdge/data/arena_7d_live")
    assert dataset_dir.exists(), "Frozen 7-day archive must exist"
    res = run_5arm_lock_ablation_on_dataset(
        dataset_dir,
        venue_id="BINGX_VST",
        max_windows=40,
        seed=42,
        n_boot=500,
    )
    assert res["dataset_sha256"] == "6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9"
    assert res["l2_source"] == "HISTORICAL_PROXY"
    assert res["n_windows"] == 40
    expected_arms = {
        "arm_a_legacy_shark",
        "arm_b_full_lockddn",
        "arm_c_no_trim",
        "arm_d_no_trend_unlock",
        "arm_e_no_vwap",
    }
    assert set(res["arms"].keys()) == expected_arms
    assert res["arms"]["arm_b_full_lockddn"]["unauthorized_market_scalps"] == 0.0
    assert set(res["mbb_vs_arm_a"].keys()) == expected_arms - {"arm_a_legacy_shark"}
    assert set(res["holm_vs_arm_a"].keys()) == expected_arms - {"arm_a_legacy_shark"}
    assert set(res["ablation_deltas_vs_arm_b"].keys()) == {
        "arm_c_no_trim",
        "arm_d_no_trend_unlock",
        "arm_e_no_vwap",
    }
    for arm_id, h_row in res["holm_vs_arm_a"].items():
        assert 0.0 <= h_row["p_value_holm"] <= 1.0


def test_5arm_ablation_synthetic_fallback_when_dir_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        run_5arm_lock_ablation_on_dataset(missing)

    fallback = run_5arm_lock_ablation_on_dataset(
        missing,
        venue_id="BINGX_MAINNET",
        max_windows=12,
        seed=42,
        n_boot=200,
        allow_synthetic_fallback=True,
    )
    assert fallback["dataset_sha256"] == "SYNTHETIC_FALLBACK"
    assert fallback["n_windows"] == 12
    assert "arm_b_full_lockddn" in fallback["arms"]
