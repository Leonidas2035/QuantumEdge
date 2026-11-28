"""Offline unit tests for Roadmap v2.0 Phase 2 (QE-06B):
StickyCausalHMM (zero look-ahead + zero DOWN collapse), StabilizedGJRGARCH (analytic forecast + caps),
causal OI alignment + real OI in LiqMap with level deduplication, MarketFeatureSetV1 + Rolling BTC Beta,
and Soft HTFAlignmentGate in risk_guard.py.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.contracts import MarketFeatureSetV1, TradeDecision, TradeDecisionV2
from quantum_edge_core.execution.analytics_enricher import (
    BtcBetaMetrics,
    _deduplicate_liqmap_zones,
    align_oi_series_to_ohlcv,
    compute_btc_beta,
    enrich_vst_context,
)
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.risk_guard import (
    LeanRiskGuard,
    RiskConfig,
    evaluate_htf_alignment_gate,
)
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ThesisMemoryStore,
)
from quantum_edge_ml.forecasting import (
    CausalRegimeOutput,
    ForecastPipeline,
    StabilizedGJRGARCH,
    StickyCausalHMM,
    VolatilityForecastV1,
)
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens


def test_sticky_causal_hmm_zero_lookahead_leakage_and_no_down_state_collapse() -> None:
    rng = np.random.default_rng(42)

    # 1. Zero look-ahead leakage on 400-bar series with +8 sigma shock at t >= 250
    train_rets = np.concatenate(
        [
            rng.normal(-0.0035, 0.0020, 80),
            rng.normal(0.0000, 0.0012, 80),
            rng.normal(+0.0035, 0.0020, 80),
        ]
    )
    train_closes = 600.0 * np.exp(np.cumsum(train_rets))
    hmm = StickyCausalHMM(sticky_kappa=12.0, min_covar=0.05, n_iter=40, mad_clip_k=3.0).fit(
        train_closes
    )

    sigma = 0.0025
    base_rets = rng.normal(0.0, sigma, 400)
    closes_base = 600.0 * np.exp(np.cumsum(base_rets))
    shock_rets = base_rets.copy()
    shock_rets[250:] = +8.0 * sigma  # +8 sigma shock strictly at t >= 250
    closes_shock = 600.0 * np.exp(np.cumsum(shock_rets))

    post_base = hmm.filter_causal_series(closes_base)
    post_shock = hmm.filter_causal_series(closes_shock)

    max_diff = float(np.max(np.abs(post_base[:250] - post_shock[:250])))
    assert max_diff == 0.0
    assert np.allclose(np.sum(post_base, axis=1), 1.0)

    # 2. 3-regime series UP -> RANGE -> DOWN (N=120) with two +-280 bps outliers -> zero state collapse!
    rng2 = np.random.default_rng(2026)
    seg_up = rng2.normal(+0.0040, 0.0015, 40)
    seg_rng = rng2.normal(0.0000, 0.0010, 40)
    seg_dn = rng2.normal(-0.0042, 0.0015, 40)
    rets_3reg = np.concatenate([seg_up, seg_rng, seg_dn])
    # Inject two +-280 bps outliers
    rets_3reg[18] = +0.0280
    rets_3reg[62] = -0.0280
    closes_3reg = 15.0 * np.exp(np.cumsum(rets_3reg))

    hmm_3 = StickyCausalHMM(sticky_kappa=12.0, min_covar=0.05, n_iter=40, mad_clip_k=3.0).fit(
        closes_3reg
    )
    assert hmm_3.means_[0, 0] < hmm_3.means_[1, 0] < hmm_3.means_[2, 0]

    post_3 = hmm_3.filter_causal_series(closes_3reg)
    # Bearish segment (after brief transition burn-in): average P(DOWN) > 0.60
    bear_avg_p_down = float(np.mean(post_3[85:, 0]))
    assert bear_avg_p_down > 0.60

    latest = hmm_3.latest_state(closes_3reg)
    assert isinstance(latest, CausalRegimeOutput)
    assert latest.dominant_regime == "DOWN"
    assert 0.0 <= latest.regime_entropy <= 1.0
    assert 0.0 <= latest.p_transition_next <= 1.0


def test_stabilized_gjr_garch_caps_explosion_and_clips_vol_zscore() -> None:
    rng = np.random.default_rng(77)
    log_rets = rng.normal(0.0, 0.0022, size=400)
    # Inject +-220 bps spikes / wicks including near the tail
    for spike_idx, sign in ((90, 1.0), (190, -1.0), (310, 1.0), (397, -1.0), (399, -1.0)):
        log_rets[spike_idx] = sign * 0.0220

    gjr = StabilizedGJRGARCH(mad_clip_k=3.0, max_persistence=0.995, max_vol_mult=3.0)
    fc = gjr.forecast(log_rets, horizon_bars=3)

    assert isinstance(fc, VolatilityForecastV1)
    assert math.isfinite(fc.sigma_h_bps) and fc.sigma_h_bps > 0.0
    assert math.isfinite(fc.realized_h_bps) and fc.realized_h_bps > 0.0
    assert math.isfinite(fc.vol_zscore)
    assert fc.persistence < 0.995
    assert fc.sigma_h_bps <= 3.0 * fc.realized_h_bps + 1e-6
    assert -4.0 <= fc.vol_zscore <= 4.0

    # Verify ForecastPipeline caps quantiles strictly within [-4 * sigma_h_bps, +4 * sigma_h_bps]
    closes = 620.0 * np.exp(np.cumsum(log_rets))
    opens = np.concatenate([[620.0], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.003
    lows = np.minimum(opens, closes) * 0.997
    vols = rng.uniform(50.0, 400.0, size=400)
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
    )

    pipe = ForecastPipeline.fit_from_ohlcv(df, horizon_steps=3, random_state=42)
    # Force huge conformal scores in ACI to verify post-ACI [-4*sigma, +4*sigma] hard cap
    for _ in range(30):
        pipe.aci.scores.append(2500.0)
    bundle = pipe.predict_bundle(symbol="BNBUSDT", ohlcv_df=df, horizon="15m", horizon_steps=3)

    cap = 4.0 * bundle.cond_vol_bps
    q_vals = [bundle.return_quantiles_bps[k] for k in ("q05", "q10", "q25", "q50", "q75", "q90", "q95")]
    assert q_vals == sorted(q_vals)
    for v in q_vals:
        assert -cap - 0.11 <= v <= cap + 0.11
    assert -4.0 <= bundle.vol_zscore <= 4.0


def test_align_oi_series_causal_asof_and_liqmap_uses_real_oi_without_duplicate_levels() -> None:
    t0 = 1_760_000_000_000
    step_ms = 900_000  # 15m
    bars = [
        {
            "ts": t0 + i * step_ms,
            "open": 3.12 + 0.002 * math.sin(i / 4.0),
            "high": 3.14 + 0.002 * math.sin(i / 4.0),
            "low": 3.10 + 0.002 * math.sin(i / 4.0),
            "close": 3.125 + 0.002 * math.cos(i / 4.0),
            "volume": 1500.0 + (i % 9) * 120.0,
        }
        for i in range(80)
    ]
    oi_base = [(t0 + i * step_ms - 10_000, 10_000_000.0 + i * 50_000.0) for i in range(80)]
    oi_future_shock = list(oi_base)
    for i in range(50, 80):
        oi_future_shock[i] = (oi_base[i][0], 999_000_000.0)

    aligned_base = align_oi_series_to_ohlcv(bars, oi_base)
    aligned_shock = align_oi_series_to_ohlcv(bars, oi_future_shock)
    assert aligned_base is not None and aligned_shock is not None
    assert aligned_base[:50] == aligned_shock[:50]  # Zero future leakage!
    assert align_oi_series_to_ohlcv(bars, oi_base[:1]) is None  # < 10 valid points -> None

    # Verify LiqMap real OI + price level deduplication
    dup_zones = [
        {"price": 3.0500, "intensity": 0.62, "side": "LONG_LIQ", "dist_pct": -2.4, "volume": 100.0, "confidence": 0.55},
        {"price": 3.0500, "intensity": 0.88, "side": "LONG_LIQ", "dist_pct": -2.4, "volume": 250.0, "confidence": 0.71},
        {"price": 3.2100, "intensity": 0.74, "side": "SHORT_LIQ", "dist_pct": 2.7, "volume": 180.0, "confidence": 0.66},
    ]
    deduped = _deduplicate_liqmap_zones(dup_zones, current_regime="flat")
    assert len(deduped) == 2
    merged_long = next(z for z in deduped if z["side"] == "LONG_LIQ")
    assert merged_long["intensity"] == 0.88
    assert merged_long["volume"] == 350.0

    orderbook = {
        "bids": [[3.120, 800.0], [3.118, 1200.0]],
        "asks": [[3.128, 850.0], [3.130, 1100.0]],
        "timestamp": t0 + 79 * step_ms,
    }
    derivatives = {
        "funding_rate": 0.0001,
        "open_interest": oi_base[-1][1],
        "oi_history": oi_base,
    }
    analytics = enrich_vst_context(
        symbol="SUIUSDT",
        ohlcv_by_tf={"15m": bars, "1h": bars},
        orderbook=orderbook,
        derivatives=derivatives,
    )
    assert analytics["liqmap"]["status"] == "OK"
    assert analytics["liqmap"]["used_real_oi"] is True
    assert analytics["market_features"]["liqmap_used_real_oi"] is True
    prices_seen = [z["price"] for z in analytics["liqmap"]["zones"]]
    assert len(prices_seen) == len(set(prices_seen))


def test_btc_beta_and_soft_htf_alignment_gate_blocks_countertrend_knives_and_keeps_trends() -> None:
    rng = np.random.default_rng(123)
    btc_rets = rng.normal(-0.0015, 0.0025, 100)
    alt_rets = 1.25 * btc_rets + rng.normal(0.0, 0.0008, 100)
    btc_closes = 95_000.0 * np.exp(np.cumsum(btc_rets))
    alt_closes = 15.0 * np.exp(np.cumsum(alt_rets))

    bm = compute_btc_beta(alt_closes, btc_closes, window=96, bars_4h=16)
    assert 1.05 <= bm.beta_to_btc <= 1.45
    assert bm.corr_to_btc > 0.70

    # 1. 5/5 trend-aligned SHORTs on BTC 4h DOWN -> ALIGNED (1.0x, max_lev=50)
    for sym in ("BNBUSDT", "LINKUSDT", "SUIUSDT", "BNBUSDT", "SUIUSDT"):
        v_short = evaluate_htf_alignment_gate(
            symbol=sym,
            side="SHORT",
            btc_4h_regime="DOWN",
            btc_4h_p_down=0.82,
            btc_4h_p_up=0.05,
            beta_metrics=bm,
        )
        assert v_short.status == "ALIGNED"
        assert v_short.size_multiplier == 1.0
        assert v_short.max_leverage_cap == 50
        assert v_short.require_limit_order is False

    # 2. 6/6 counter-trend LONGs vs BTC 4h DOWN (P=0.78, beta=1.15, corr=0.72, ra4h=-15 bps) -> REJECT!
    knife_beta = BtcBetaMetrics(
        beta_to_btc=1.15,
        corr_to_btc=0.72,
        resid_alpha_last_bps=-4.0,
        resid_alpha_4h_bps=-15.0,
        sample_bars=96,
    )
    guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x())
    for idx, sym in enumerate(("BNBUSDT", "LINKUSDT", "SUIUSDT", "BNBUSDT", "LINKUSDT", "SUIUSDT")):
        v_long = evaluate_htf_alignment_gate(
            symbol=sym,
            side="LONG",
            btc_4h_regime="DOWN",
            btc_4h_p_down=0.78,
            btc_4h_p_up=0.08,
            beta_metrics=knife_beta,
            ev_net_bps=12.0,
            htf_1h_di_aligned=False,
        )
        assert v_long.status == "REJECT_HTF_BETA_CONFLICT"
        assert v_long.size_multiplier == 0.0

        dec_open = TradeDecision(
            decision_id=f"knife-{idx}",
            symbol=sym,
            action="OPEN_LONG",
            order_type="MARKET",
            entry_price=100.0,
            sl_price=99.0,
            tp_price=103.0,
            margin_vst=500.0,
            leverage=20,
            reason="countertrend knife",
        )
        ok, msg = guard.validate(dec_open, open_positions_count=0, current_price=100.0, htf_verdict=v_long)
        assert ok is False and "REJECT_HTF_BETA_CONFLICT" in msg

    # Exits are NEVER blocked even if htf_verdict is passed
    dec_close = TradeDecision(
        decision_id="close-ok",
        symbol="LINKUSDT",
        action="CLOSE_LONG",
        order_type="MARKET",
        qty=10.0,
        reason="exit",
    )
    ok_exit, _ = guard.validate(dec_close, open_positions_count=1, current_price=15.0, htf_verdict=v_long)
    assert ok_exit is True

    # 3. Counter-trend LONG with strong idiosyncratic alpha (resid_alpha_4h=+55 bps) -> COUNTER_TREND_SCALED
    alpha_beta = BtcBetaMetrics(
        beta_to_btc=1.10,
        corr_to_btc=0.68,
        resid_alpha_last_bps=18.0,
        resid_alpha_4h_bps=55.0,
        sample_bars=96,
    )
    v_scaled = evaluate_htf_alignment_gate(
        symbol="SUIUSDT",
        side="LONG",
        btc_4h_regime="DOWN",
        btc_4h_p_down=0.78,
        btc_4h_p_up=0.08,
        beta_metrics=alpha_beta,
    )
    assert v_scaled.status == "COUNTER_TREND_SCALED"
    assert v_scaled.size_multiplier == pytest.approx(0.35)
    assert v_scaled.max_leverage_cap == 10
    assert v_scaled.require_limit_order is True

    # Verify ConvictionPositionSizer applies 0.35x scale & <= 10x leverage cap
    sizer = ConvictionPositionSizer()
    dec_v2 = TradeDecisionV2(
        regime_read="SUI idiosyncratic breakout",
        primary_edge="Strong +55bps residual alpha vs BTC",
        counter_thesis="BTC macro drag",
        action="OPEN_LONG",
        symbol="SUIUSDT",
        confidence=0.80,
        order_type="LIMIT",
        entry_price=3.10,
        sl_price=3.069,  # 1.0% SL (normally allows up to 50x, capped to 10x by HTF gate!)
        tp_price=3.20,
        margin_vst=800.0,
        leverage=40,
    )
    ctx_stub: dict[str, Any] = {"market_snapshot": {"last_price": 3.10, "spread_bps": 20.0}}
    sz_aligned = sizer.size_order(
        decision=dec_v2,
        ctx=ctx_stub,
        forecast=None,
        risk_config=RiskConfig.for_qe_isolated_50x(),
        current_price=3.10,
    )
    sz_scaled = sizer.size_order(
        decision=dec_v2,
        ctx=ctx_stub,
        forecast=None,
        risk_config=RiskConfig.for_qe_isolated_50x(),
        current_price=3.10,
        htf_verdict=v_scaled,
    )
    assert sz_scaled.leverage <= 10
    assert sz_scaled.notional_vst < sz_aligned.notional_vst


def test_market_feature_set_v1_compact_line_and_p0_p1_p2_token_budgets(
    tmp_path: Path,
) -> None:
    feat = MarketFeatureSetV1(
        symbol="BTCUSDT",
        oi_current=485_000_000.0,
        oi_delta_1h_pct=1.45,
        oi_delta_4h_pct=4.20,
        oi_series_points=96,
        liqmap_used_real_oi=True,
        beta_to_btc=1.0,
        corr_to_btc=1.0,
        resid_alpha_last_bps=0.0,
        resid_alpha_4h_bps=0.0,
        btc_4h_regime="DOWN",
        btc_4h_p_down=0.76,
        btc_4h_p_up=0.09,
    )
    line = feat.to_compact_prompt_line()
    assert line.startswith("FEAT_V1|BTCUSDT|")
    assert "real_oi=Y" in line
    assert estimate_gemini_sp_tokens(line) <= 75

    store = ThesisMemoryStore(tmp_path / "qe06b_tok.sqlite3")
    try:
        asm = PrefixContextAssembler(thesis_store=store, include_images=False)
        base_bundle = _make_4pair_bundle()
        s1_base = asm.assemble_stage1(bundle=base_bundle, trigger_summary="BASE")

        feats_map = {
            sym: MarketFeatureSetV1(
                symbol=sym,
                oi_current=50_000_000.0,
                oi_delta_1h_pct=-0.8,
                oi_delta_4h_pct=-2.4,
                oi_series_points=80,
                liqmap_used_real_oi=True,
                beta_to_btc=1.18,
                corr_to_btc=0.74,
                resid_alpha_4h_bps=-12.5,
                btc_4h_regime="DOWN",
                btc_4h_p_down=0.76,
                btc_4h_p_up=0.09,
            )
            for sym in base_bundle.contexts_by_symbol
        }
        feats_map["BTCUSDT"] = feat
        bundle_with_feats = dataclasses.replace(base_bundle, features_by_symbol=feats_map)

        s1 = asm.assemble_stage1(bundle=bundle_with_feats, trigger_summary="QE06B")
        s2 = asm.assemble_stage2(
            bundle=bundle_with_feats,
            candidate_symbol="BTCUSDT",
            stage1_summary={"action": "DRILL_DOWN", "candidate_symbol": "BTCUSDT"},
        )
        assert s1.prefix_hash == s1_base.prefix_hash
        assert s2.prefix_hash == s1_base.prefix_hash
        assert line in s1.p2_dynamic
        assert line in s2.p2_dynamic

        p0_tok = estimate_gemini_sp_tokens(s1.p0_static)
        p1_tok = estimate_gemini_sp_tokens(s1.p1_slow)
        p0_p1_tok = p0_tok + p1_tok
        p2_s2_tok = estimate_gemini_sp_tokens(s2.p2_dynamic)

        assert p0_tok >= 4_096
        assert 4_096 <= p0_p1_tok <= 7_500
        assert p2_s2_tok >= 2_050
    finally:
        store.close()
