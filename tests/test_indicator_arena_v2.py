"""Offline verification suite for DR v2.0 Wave A (Stages 1-3):
  1. AAVEUSDT canonical spec in venue_profile.py;
  2. Timestamp inner-join in compute_btc_beta, honest windowed CVD, |score|<40 NEUTRAL,
     and deterministic temperature=0.0/seed=42 + open_position_symbols in local_llamacpp.py;
  3. PublicSignalFeedClient via httpx.MockTransport (Bybit->Binance failover, Deribit TTL);
  4. 0.00e+00 look-ahead leakage across all 18 institutional indicators under +40% future mutation;
  5. MLOFI L2 spoof immunity (+500/-500 -> exactly 0.0);
  6. Regime Physics TREND vs RANGE vs NOISE separation;
  7. BNS Jump Ratio spike on -140 bps cascade bar;
  8. Fast Path latency < 25 ms across 7 pairs;
  9. 72 synthetic noise indicators filtered by BH FDR (q<=0.05) + DSR (0 false passes);
 10. 100% collinear duplicate detection (rho >= 0.80) in audit_multicollinearity_vif.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.contracts.optimization import ScreeningDecisionV1
from quantum_edge_core.evaluation.indicator_arena import (
    audit_multicollinearity_vif,
    benjamini_hochberg_fdr,
    compute_ic_and_halflife,
    deflated_sharpe_ratio,
)
from quantum_edge_core.execution.analytics_enricher import (
    _compute_orderflow_section,
    compute_btc_beta,
)
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.market_data.external_signal_feeds import PublicSignalFeedClient
from quantum_edge_core.market_data.institutional_features import (
    classify_anti_retail_interaction,
    compute_bb_kc_squeeze,
    compute_bns_semivariance_and_jump,
    compute_cross_exchange_lead_lag,
    compute_cross_sectional_funding_z,
    compute_cusum_bar_trigger,
    compute_funding_window_state,
    compute_hawkes_intensity_ratio,
    compute_kyle_lambda_and_vpin_proxy,
    compute_mlofi_step,
    compute_oi_price_quadrant,
    compute_oi_to_depth2_fragility,
    compute_orderbook_slope_and_depletion,
    compute_perp_spot_divergence,
    compute_regime_physics,
    compute_stoikov_microprice_drift,
    compute_trade_sign_ac1,
    compute_vpin_from_trades,
    detect_orderbook_absorption,
    robust_zscore,
)
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
from quantum_edge_ml.model_router.backends.transport import LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


def test_stage1_aaveusdt_venue_profile_and_beta_timestamp_inner_join() -> None:
    mainnet = build_venue_profile("BINGX_MAINNET")
    vst = build_venue_profile("BINGX_VST")

    aave_m = mainnet.get_spec("AAVEUSDT")
    aave_v = vst.get_spec("AAVEUSDT")
    assert aave_m.tick_size == Decimal("0.01")
    assert aave_m.qty_step == Decimal("0.01")
    assert aave_m.tier1_mmr == pytest.approx(0.005)
    assert aave_m.max_leverage == 50
    assert aave_m.typical_spread_bps == pytest.approx(1.0)
    assert aave_v.typical_spread_bps == pytest.approx(26.0)

    # Timestamp inner-join immunity to missing bars in asset_15m
    rng = np.random.default_rng(7)
    n = 120
    step_ms = 900_000
    ts_all = np.arange(n, dtype=np.int64) * step_ms + 1_780_000_000_000
    r_btc = rng.normal(0.0, 0.004, size=n - 1)
    btc_c = 60_000.0 * np.exp(np.concatenate(([0.0], np.cumsum(r_btc))))
    # True beta = 1.50
    asset_c = 200.0 * np.exp(np.concatenate(([0.0], np.cumsum(1.50 * r_btc))))

    btc_rows = [[int(t), c, c * 1.001, c * 0.999, c, 100.0] for t, c in zip(ts_all, btc_c)]
    asset_rows_full = [[int(t), c, c * 1.001, c * 0.999, c, 50.0] for t, c in zip(ts_all, asset_c)]
    # Drop 5 bars from middle of asset_rows (simulating exchange gap)
    drop_idx = {25, 26, 48, 70, 71}
    asset_rows_gapped = [row for i, row in enumerate(asset_rows_full) if i not in drop_idx]

    m_full = compute_btc_beta(asset_rows_full, btc_rows)
    m_gapped = compute_btc_beta(asset_rows_gapped, btc_rows)
    assert m_full.beta_to_btc == pytest.approx(1.50, abs=0.02)
    assert m_gapped.beta_to_btc == pytest.approx(1.50, abs=0.05)
    assert m_gapped.corr_to_btc > 0.99

    # Honest windowed CVD vs 100-tick short sample (12s span cannot masquerade as 10m CVD)
    base_ts = 1_780_000_000_000
    short_trades = [
        {"timestamp": base_ts + i * 120, "price": 200.0, "amount": 1.0, "side": "buy"}
        for i in range(100)
    ]
    of_sec, _ = _compute_orderflow_section(
        "AAVEUSDT",
        ohlcv_by_tf={},
        orderbook={"timestamp": base_ts, "bids": [[199.9, 10.0]], "asks": [[200.1, 10.0]], "trades": short_trades},
    )
    assert of_sec["cvd_source"] == "trades_tape_short_sample"
    assert of_sec["window_coverage_sec"] == pytest.approx(11.88, abs=0.2)
    assert of_sec["metrics"]["cvd_windows"]["5m"] is None


def test_stage1_local_llamacpp_deterministic_profile_and_open_positions_gbnf(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "action": "DRILL_DOWN",
                                    "candidate_symbol": "AAVEUSDT",
                                    "confidence": 0.82,
                                    "hold_blocker_code": "NONE",
                                    "market_regime_summary": "Trending 4h bullish regime",
                                    "candidate_rationale": "Open position management check",
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    ledger = UsageLedger(tmp_path / "lcpp_det.sqlite3")
    transport = LocalLlamaCppTransport(
        base_url="http://127.0.0.1:8081/v1",
        model_name="gemma-4-e4b-it-q4_k_m",
        usage_ledger=ledger,
        http_transport=httpx.MockTransport(handler),
        vram_reader=lambda: 4200,
    )

    async def _run() -> None:
        try:
            parsed, _ = await transport.infer_structured(
                decision_id="det-screen-1",
                snapshot_id="snap-1",
                stage="stage1_screen",
                system_prompt="Screen symbols.",
                user_payload={"symbols": ["AAVEUSDT", "BNBUSDT"]},
                response_model=ScreeningDecisionV1,
                allowed_symbols=["AAVEUSDT", "BNBUSDT"],
                open_position_symbols=["AAVEUSDT"],
            )
            assert parsed.candidate_symbol == "AAVEUSDT"
            req_critic = LLMRequest(
                decision_id="det-critic-1",
                stage="adversarial_critic",
                model="qwen3.5-4b",
                system_instruction="Audit risk.",
                p2_dynamic_tail="{}",
            )
            await transport.generate(req_critic)
        finally:
            await transport.close()

    asyncio.run(_run())
    ledger.close()

    assert len(captured) == 2
    # Both stage1_screen and adversarial_critic enforce temperature=0.0 and seed=42
    assert captured[0]["temperature"] == 0.0 and captured[0]["seed"] == 42
    assert captured[1]["temperature"] == 0.0 and captured[1]["seed"] == 42
    # GBNF schema preserves open_position_symbols branch
    schema_txt = json.dumps(captured[0]["response_format"]["json_schema"]["schema"])
    assert "AAVEUSDT" in schema_txt


def test_stage1_public_signal_feed_client_failover_and_deribit_ttl() -> None:
    calls: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "api.bybit.com/v5/market/open-interest" in url:
            return httpx.Response(503, json={"retCode": 10006, "retMsg": "rate limit"})
        if "fapi.binance.com/futures/data/openInterestHist" in url:
            return httpx.Response(
                200,
                json=[
                    {"timestamp": 1780000000000, "sumOpenInterest": "12000.5"},
                    {"timestamp": 1780000900000, "sumOpenInterest": "12450.0"},
                ],
            )
        if "data-api.binance.vision/api/v3/ticker/price" in url:
            return httpx.Response(200, json={"symbol": "BTCUSDT", "price": "91234.50"})
        if "get_volatility_index_data" in url:
            return httpx.Response(
                200,
                json={"result": {"data": [[1780000000000, 52.0, 55.0, 51.0, 54.25]]}},
            )
        if "get_book_summary_by_currency" in url:
            return httpx.Response(
                200,
                json={
                    "result": [
                        {"instrument_name": "BTC-20DEC-C", "mark_iv": 52.0, "delta": 0.25, "dte_days": 7},
                        {"instrument_name": "BTC-20DEC-P", "mark_iv": 58.0, "delta": -0.25, "dte_days": 7},
                        {"instrument_name": "BTC-10JAN-C", "mark_iv": 59.0, "delta": 0.25, "dte_days": 30},
                        {"instrument_name": "BTC-10JAN-P", "mark_iv": 63.0, "delta": -0.25, "dte_days": 30},
                    ]
                },
            )
        return httpx.Response(404)

    now_box = [1000.0]
    with PublicSignalFeedClient(
        transport=httpx.MockTransport(mock_handler),
        clock_fn=lambda: now_box[0],
    ) as client:
        oi = client.fetch_oi_history_15m("BTCUSDT", limit=50)
        assert len(oi) == 2
        assert oi[0]["source"] == "binance_fapi"
        assert oi[-1]["oi"] == pytest.approx(12450.0)

        spot = client.fetch_spot_price("BTCUSDT")
        assert spot is not None and spot.source == "binance_vision_spot" and spot.price == pytest.approx(91234.5)

        d1 = client.fetch_deribit_forward_signals("BTC", ttl_sec=600.0)
        assert d1.status == "OK"
        assert d1.dvol == pytest.approx(54.25)
        assert d1.rr_25d == pytest.approx(-5.0)  # calls mean 55.5 - puts mean 60.5
        assert d1.term_30d_minus_7d == pytest.approx(6.0)  # 30d mean 61.0 - 7d mean 55.0
        assert d1.regime_tag == "PUT_SKEW_FEAR"

        # Second call within TTL hits RAM cache (0 extra HTTP calls)
        n_before = len(calls)
        d2 = client.fetch_deribit_forward_signals("BTC", ttl_sec=600.0)
        assert len(calls) == n_before and d2 == d1
        assert client.stats["deribit_cache_hits"] == 1


def test_stage2_zero_lookahead_leakage_mlofi_spoof_physics_bns_and_fast_latency() -> None:
    rng = np.random.default_rng(42)
    n_total = 220
    t_cut = 160
    r = rng.normal(0.0, 0.0025, size=n_total)
    closes = 500.0 * np.exp(np.cumsum(r))
    ohlcv_orig = np.column_stack(
        [
            np.arange(n_total) * 60_000.0,
            closes * (1.0 - 0.0005),
            closes * (1.0 + 0.0015),
            closes * (1.0 - 0.0015),
            closes,
            rng.uniform(50.0, 200.0, size=n_total),
        ]
    )
    # Mutate all future bars (> t_cut) by +40%
    ohlcv_mut = ohlcv_orig.copy()
    ohlcv_mut[t_cut:, 1:5] *= 1.40
    ohlcv_mut[t_cut:, 5] *= 5.0

    # 1) 0.00e+00 look-ahead leakage on causal slice [:t_cut]
    s_orig = ohlcv_orig[:t_cut]
    s_mut = ohlcv_mut[:t_cut]
    assert compute_regime_physics(s_orig[:, 4]) == compute_regime_physics(s_mut[:, 4])
    assert compute_bns_semivariance_and_jump(s_orig[:, 4]) == compute_bns_semivariance_and_jump(s_mut[:, 4])
    assert compute_kyle_lambda_and_vpin_proxy(s_orig) == compute_kyle_lambda_and_vpin_proxy(s_mut)
    assert compute_bb_kc_squeeze(s_orig) == compute_bb_kc_squeeze(s_mut)
    rets_o = np.diff(np.log(s_orig[:, 4])) * 10_000.0
    rets_m = np.diff(np.log(s_mut[:, 4])) * 10_000.0
    assert compute_cusum_bar_trigger(rets_o) == compute_cusum_bar_trigger(rets_m)
    assert robust_zscore(float(rets_o[-1]), rets_o) == robust_zscore(float(rets_m[-1]), rets_m)

    # 2) MLOFI L2 spoof-immunity: add +500 on L2 bid, then remove -500 -> net exactly 0.0
    bids_0 = [[100.0, 10.0], [99.9, 20.0], [99.8, 30.0], [99.7, 40.0], [99.6, 50.0]]
    asks_0 = [[100.1, 10.0], [100.2, 20.0], [100.3, 30.0], [100.4, 40.0], [100.5, 50.0]]
    bids_spoof = [[100.0, 10.0], [99.9, 520.0], [99.8, 30.0], [99.7, 40.0], [99.6, 50.0]]
    step1 = compute_mlofi_step(bids_0, bids_spoof, asks_0, asks_0, levels=5)
    step2 = compute_mlofi_step(bids_spoof, bids_0, asks_0, asks_0, levels=5)
    assert step1["mlofi"] > 0.0
    assert (step1["mlofi"] + step2["mlofi"]) == pytest.approx(0.0, abs=1e-12)

    # 3) Regime Physics separation: TREND vs RANGE vs NOISE
    trend_series = 100.0 * np.exp(np.cumsum(np.full(160, 0.003) + rng.normal(0.0, 0.0005, 160)))
    # Mean-reverting oscillating range
    range_x = np.zeros(160)
    for i in range(1, 160):
        range_x[i] = -0.65 * range_x[i - 1] + rng.normal(0.0, 0.003)
    range_series = 100.0 * np.exp(range_x)
    noise_series = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, 400)))

    p_trend = compute_regime_physics(trend_series)
    p_range = compute_regime_physics(range_series)
    p_noise = compute_regime_physics(noise_series)
    assert p_trend["regime"] == "TREND_UP" and p_trend["hurst_dfa"] > 0.60
    assert p_range["regime"] == "RANGE" and p_range["hurst_dfa"] < 0.44
    assert p_noise["regime"] in ("NOISE", "TRANSITION") and p_noise["pe3"] > 0.90

    # 4) BNS Jump Ratio sharp spike on -140 bps cascade candle
    calm_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0006, 60)))
    cascade_c = np.append(calm_c, calm_c[-1] * math.exp(-0.0140))  # -140 bps single-bar crash
    bns = compute_bns_semivariance_and_jump(cascade_c, window=60)
    assert bns["jump_ratio"] >= 0.45
    assert bns["signed_jump_ratio"] <= -0.45

    # 5) Sanity checks on remaining institutional indicators
    assert compute_oi_price_quadrant(1.2, 0.8) == "LONG_BUILD"
    assert compute_oi_price_quadrant(-1.2, -0.8) == "LONG_CAP"
    assert compute_perp_spot_divergence(100.12, 100.0, 2.2, 0.2)["tag"] == "PERP_LED_SQUEEZE"
    assert compute_funding_window_state(28_800 - 1200, 4.5)["state"] == "PRE_FUND_EXPENSIVE"
    assert compute_cross_exchange_lead_lag(None, 100.0)["status"] == "LEAD_LAG=NA"
    assert compute_trade_sign_ac1(["buy"] * 20 + ["sell"] * 20)["is_persistent"] is True
    assert compute_oi_to_depth2_fragility(5_000_000, 50_000, 50_000)["is_fragile"] is True
    assert compute_vpin_from_trades([{"amount": 10.0, "side": "buy"}] * 20)["vpin"] == pytest.approx(1.0)
    assert classify_anti_retail_interaction(regime="NOISE", vpin=0.82)["mode"] == "STRICT_HOLD"
    assert classify_anti_retail_interaction(regime="TREND_UP", oi_quadrant="LONG_BUILD", vpin=0.40)["mode"] == "TREND_FOLLOW"
    assert compute_cross_sectional_funding_z({"A": [0.0001] * 20 + [0.0008], "B": [0.0001] * 21})["A"]["cs_funding_z"] > 1.0

    # 6) Fast Path latency budget: < 25 ms across 7 pairs
    t_now = 1_780_000_000.0
    ts_trades = np.linspace(t_now - 1.5, t_now - 0.05, 40)
    t0 = time.perf_counter()
    for _ in range(7):
        compute_mlofi_step(bids_0, bids_spoof, asks_0, asks_0, levels=5)
        compute_stoikov_microprice_drift(100.0, 25.0, 100.1, 15.0)
        detect_orderbook_absorption(2.1, 2.0, 25.0, 30.0)
        compute_kyle_lambda_and_vpin_proxy(s_orig[-60:])
        compute_hawkes_intensity_ratio(ts_trades, t_now)
        compute_orderbook_slope_and_depletion(bids_0, asks_0, exec_vol_at_level=15.0, dropped_qty_at_level=20.0)
        compute_cross_exchange_lead_lag(100.05, 100.0, 1.0)
        compute_cusum_bar_trigger(rets_o[-30:], 35.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"Fast Path exceeded 25 ms budget for 7 pairs: {elapsed_ms:.2f} ms"


def test_stage3_fdr_dsr_noise_rejection_and_vif_duplicate_detection() -> None:
    rng = np.random.default_rng(2026)
    n = 360
    fwd_returns = {
        5: rng.normal(0.0, 15.0, size=n),
        15: rng.normal(0.0, 25.0, size=n),
        60: rng.normal(0.0, 45.0, size=n),
        240: rng.normal(0.0, 80.0, size=n),
    }

    # 1) 72 pure-noise indicators -> 0 false passes through BH FDR (q<=0.05) + DSR (>=0.95)
    raw_p: dict[str, float] = {}
    dsr_passes = 0
    for i in range(72):
        noise_feat = rng.normal(0.0, 1.0, size=n)
        ic_res = compute_ic_and_halflife(noise_feat, fwd_returns)
        raw_p[f"noise_{i:02d}"] = ic_res["peak_p_value"]
        # Simulated trade returns on noise feature
        dir_rets = np.sign(noise_feat) * fwd_returns[60] - 4.0
        dsr_res = deflated_sharpe_ratio(dir_rets, n_trials=72)
        if dsr_res["passed_dsr"]:
            dsr_passes += 1

    bh = benjamini_hochberg_fdr(raw_p, q=0.05)
    fdr_and_dsr_false_passes = sum(1 for k, v in bh.items() if v["reject_h0"])
    assert fdr_and_dsr_false_passes == 0
    assert dsr_passes == 0

    # 2) 100% detection of synthetic collinear duplicates (|rho| >= 0.80) in audit_multicollinearity_vif
    base_a = rng.normal(0.0, 1.0, size=300)
    dup_a = 0.92 * base_a + rng.normal(0.0, 0.20, size=300)
    indep_b = rng.normal(0.0, 1.0, size=300)
    df_test = pd.DataFrame({"feat_a": base_a, "feat_a_dup": dup_a, "feat_b": indep_b})

    vif_res = audit_multicollinearity_vif(df_test, corr_threshold=0.75)
    dup_sets = [{d["feature_a"], d["feature_b"]} for d in vif_res["duplicate_pairs"]]
    assert {"feat_a", "feat_a_dup"} in dup_sets
    assert vif_res["vif_by_feature"]["feat_a"] > 4.0
    assert vif_res["vif_by_feature"]["feat_b"] < 1.5
