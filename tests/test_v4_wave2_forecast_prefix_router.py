"""Wave 2 offline verification suite: ScenarioEngine v2, ForecastPipeline ACI/Cache/19-Features,
ThesisMemoryStore active-leg closure, P2 Trajectory & RecentDecisionMemory, LocalLlamaCpp Circuit Breaker,
ReasoningEffortRouter 5-factor live calibration, and AgyDirectCliTransport empty-conv-id backoff retry.

Strictly offline: 0 live exchange calls, 0 external HTTP calls, 0 live LLM/AGY/Codex subprocesses,
no @pytest.mark.asyncio (uses synchronous tests and asyncio.run()).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any
import uuid

import httpx
import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.contracts.optimization import (
    ForecastBundleV1,
    HoldBlockerCode,
    RequestStatus,
    ScreeningDecisionV1,
    ThinkingLevel,
    TradeDecisionV2,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.execution import (
    HarnessBridge,
    LeanExecutor,
    LeanRiskGuard,
    OrderLedger,
    PaperExchangeClient,
    RiskConfig,
    build_venue_profile,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    RecentDecisionMemory,
    ThesisMemoryStore,
    format_trajectory_v1_line,
)
from quantum_edge_ml.forecasting.pipeline import (
    CausalHMMFilter,
    ForecastModelCache,
    ForecastPipeline,
)
from quantum_edge_ml.forecasting.scenario_engine import (
    ScenarioEngine,
    _martingale_barrier_win_prob,
    _quantile_expected_return_bps,
)
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
from quantum_edge_ml.model_router.backends.transport import (
    AgyDirectCliTransport,
    ImageAttachment,
    LLMRequest,
    LLMResponse,
    LLMTransport,
)
from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from test_phase3_orchestrator import _make_4pair_bundle


def _make_synthetic_ohlcv_with_exog(n_bars: int = 160, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.0035, size=n_bars)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.roll(closes, 1)
    opens[0] = closes[0] * 0.999
    spreads = np.abs(rng.normal(0.0025, 0.001, size=n_bars)) * closes
    highs = np.maximum(opens, closes) + spreads
    lows = np.minimum(opens, closes) - spreads
    volumes = rng.uniform(500.0, 2500.0, size=n_bars)

    btc_closes = 65000.0 * np.exp(np.cumsum(0.7 * rets + rng.normal(0.0, 0.0015, size=n_bars)))
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "btc_close": btc_closes,
            "imbalance_top10": np.clip(rng.normal(0.05, 0.25, size=n_bars), -1.0, 1.0),
            "cvd_ratio_60s": np.clip(rng.normal(0.02, 0.30, size=n_bars), -1.0, 1.0),
            "oi_delta_4h": rng.normal(0.4, 1.2, size=n_bars),
            "funding_rate": rng.normal(0.0001, 0.0002, size=n_bars),
        }
    )


def _make_7pair_bundle() -> Any:
    base = _make_4pair_bundle()
    ctxs = dict(base.contexts_by_symbol)
    template = ctxs["BTCUSDT"]
    extra_specs = [
        ("BNBUSDT", 620.0),
        ("SUIUSDT", 3.45),
        ("AVAXUSDT", 38.20),
    ]
    for sym, px in extra_specs:
        if sym in ctxs:
            continue
        c_copy = json.loads(json.dumps(template))
        c_copy["market_snapshot"]["symbol"] = sym
        c_copy["market_snapshot"]["last_price"] = px
        c_copy["market_snapshot"]["bid"] = round(px * 0.9988, 4)
        c_copy["market_snapshot"]["ask"] = round(px * 1.0012, 4)
        c_copy["market_snapshot"]["spread_bps"] = 24.0
        # Ensure >= 20 bars on 15m so RSI trajectory renders deterministically
        bars_15m = [
            [
                1700000000000 + i * 900_000,
                round(px + 0.10 * i, 2),
                round(px + 0.10 * i + 0.50, 2),
                round(px + 0.10 * i - 0.30, 2),
                round(px + 0.10 * i + 0.20, 2),
                1200.0 + 15.0 * i,
            ]
            for i in range(24)
        ]
        c_copy.setdefault("ohlcv_by_tf", {})["15m"] = bars_15m
        c_copy.setdefault("microstructure_and_liquidity", {}).setdefault("orderflow", {})["cvd_history"] = [
            -0.22,
            0.09,
            0.41,
        ]
        c_copy["microstructure_and_liquidity"]["oi_4h_steps_pct"] = [0.2, 0.8, 1.5]
        ctxs[sym] = c_copy

    for sym in list(ctxs.keys())[:7]:
        c_obj = ctxs[sym]
        px = float((c_obj.get("market_snapshot") or {}).get("last_price") or 100.0)
        if len(((c_obj.get("ohlcv_by_tf") or {}).get("15m")) or []) < 20:
            c_obj.setdefault("ohlcv_by_tf", {})["15m"] = [
                [
                    1700000000000 + i * 900_000,
                    round(px + 0.10 * (i % 5), 2),
                    round(px + 0.10 * (i % 5) + 0.50, 2),
                    round(px + 0.10 * (i % 5) - 0.30, 2),
                    round(px + 0.10 * (i % 5) + 0.20, 2),
                    1000.0,
                ]
                for i in range(24)
            ]
    # Keep deterministic 7 symbols
    seven_keys = list(ctxs.keys())[:7]
    return dataclasses.replace(base, contexts_by_symbol={k: ctxs[k] for k in seven_keys})


def test_scenario_engine_zero_phantom_ev_on_symmetric_random_walk() -> None:
    sym_quantiles = {
        "q05": -90.0,
        "q10": -60.0,
        "q25": -25.0,
        "q50": 0.0,
        "q75": 25.0,
        "q90": 60.0,
        "q95": 90.0,
    }
    assert _quantile_expected_return_bps(sym_quantiles, "LONG") == pytest.approx(0.0, abs=1e-9)
    assert _quantile_expected_return_bps(sym_quantiles, "SHORT") == pytest.approx(0.0, abs=1e-9)

    p_hit_2to1 = _martingale_barrier_win_prob(0.0, 30.0, tp_bps=90.0, sl_bps=45.0)
    assert p_hit_2to1 == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert (p_hit_2to1 * 90.0 - (1.0 - p_hit_2to1) * 45.0) == pytest.approx(0.0, abs=1e-9)

    # Even with symmetric barrier_probs (0.45 / 0.45) AND 2:1 TP/SL (90 / 45),
    # ScenarioEngine v2 produces strictly 0.0 gross EV and strictly negative net EV.
    fc_rw = ForecastBundleV1(
        symbol="LINKUSDT",
        horizon="15m",
        regime_probs={"UP": 0.30, "RANGE": 0.40, "DOWN": 0.30},
        regime_maturity="MATURE",
        regime_entropy=0.95,
        cond_vol_bps=30.0,
        vol_zscore=0.0,
        return_quantiles_bps=sym_quantiles,
        barrier_probs={"up_first": 0.45, "down_first": 0.45, "neither": 0.10},
        expected_mfe_bps={"q50": 80.0, "q90": 100.0},  # mfe_75 = 90.0
        expected_mae_bps={"q50": -40.0, "q90": -50.0},  # mae_75 = 45.0
    )
    eng = ScenarioEngine(build_venue_profile("BINGX_VST"), min_ev_floor_bps=8.0)
    scen = eng.evaluate_from_bundle(
        symbol="LINKUSDT",
        forecast=fc_rw,
        live_spread_bps=25.0,
        funding_8h_bps=0.0,
        atr_15m_bps=40.0,
        hold_hours=1.0,
    )

    for side_eval in (scen.long_eval, scen.short_eval):
        implied_gross = side_eval.ev_net_market_bps + side_eval.rt_cost_market_bps
        assert implied_gross == pytest.approx(0.0, abs=0.02)
        assert side_eval.ev_net_market_bps < 0.0
        assert side_eval.ev_net_limit_filled_bps < 0.0
        assert side_eval.best_ev_bps < 0.0
        assert side_eval.passes_ev_floor is False


def test_scenario_engine_short_uses_downside_mae_for_tp_and_signed_funding() -> None:
    # Strong bullish skew: upside MFE = 150 bps, downside |MAE| = 30 bps.
    fc_bull = {
        "regime_probs": {"UP": 0.78, "RANGE": 0.12, "DOWN": 0.10},
        "cond_vol_bps": 25.0,
        "return_quantiles_bps": {
            "q05": -32.0,
            "q10": -20.0,
            "q25": 10.0,
            "q50": 45.0,
            "q75": 95.0,
            "q90": 135.0,
            "q95": 165.0,
        },
        "barrier_probs": {"up_first": 0.75, "down_first": 0.12, "neither": 0.13},
        "expected_mfe_bps": {"q50": 140.0, "q90": 160.0},  # mfe_75 = 150.0
        "expected_mae_bps": {"q50": -25.0, "q90": -35.0},  # mae_75 = 30.0
    }
    eng = ScenarioEngine(build_venue_profile("BINGX_MAINNET"), min_ev_floor_bps=8.0)

    scen_zero_fund = eng.evaluate_from_bundle(
        symbol="BTCUSDT",
        forecast=fc_bull,
        live_spread_bps=1.0,  # min_tp = 30.0
        funding_8h_bps=0.0,
        atr_15m_bps=15.0,  # 1.8 * atr = 27.0 <= 30.0
        hold_hours=8.0,
    )
    # LONG gets tp=150, sl=30 -> payoff_ratio = 5.0
    assert scen_zero_fund.long_eval.payoff_ratio == pytest.approx(5.0, abs=0.01)
    # SHORT gets tp=30 (downside |MAE|), sl=150 (upside MFE) -> payoff_ratio = 0.2 (NOT 5.0!)
    assert scen_zero_fund.short_eval.payoff_ratio == pytest.approx(0.2, abs=0.01)
    assert scen_zero_fund.short_eval.best_ev_bps < 0.0
    assert scen_zero_fund.long_eval.best_ev_bps > 20.0

    # Positive 8h funding (+8.0 bps): PDE uses exact expected holding time e_tau_h (0 < delta < 8.0),
    # LONG pays funding and SHORT receives equal-sign rebate with exact +8/-8 symmetry.
    scen_pos_fund = eng.evaluate_from_bundle(
        symbol="BTCUSDT",
        forecast=fc_bull,
        live_spread_bps=1.0,
        funding_8h_bps=8.0,
        atr_15m_bps=15.0,
        hold_hours=8.0,
    )
    long_pos_cost = scen_zero_fund.long_eval.ev_net_market_bps - scen_pos_fund.long_eval.ev_net_market_bps
    short_pos_rebate = scen_pos_fund.short_eval.ev_net_market_bps - scen_zero_fund.short_eval.ev_net_market_bps
    assert 0.0 < long_pos_cost <= 8.0
    assert 0.0 < short_pos_rebate <= 8.0

    # Negative 8h funding (-8.0 bps): LONG receives rebate, SHORT pays funding symmetrically.
    scen_neg_fund = eng.evaluate_from_bundle(
        symbol="BTCUSDT",
        forecast=fc_bull,
        live_spread_bps=1.0,
        funding_8h_bps=-8.0,
        atr_15m_bps=15.0,
        hold_hours=8.0,
    )
    long_neg_rebate = scen_neg_fund.long_eval.ev_net_market_bps - scen_zero_fund.long_eval.ev_net_market_bps
    short_neg_cost = scen_zero_fund.short_eval.ev_net_market_bps - scen_neg_fund.short_eval.ev_net_market_bps
    assert long_neg_rebate == pytest.approx(long_pos_cost, abs=0.05)
    assert short_neg_cost == pytest.approx(short_pos_rebate, abs=0.05)

    # Passive maker TP exit lowers round-trip cost vs conservative taker-both-sides
    scen_taker_exit = eng.evaluate_from_bundle(
        symbol="BTCUSDT",
        forecast=fc_bull,
        live_spread_bps=1.0,
        funding_8h_bps=0.0,
        atr_15m_bps=15.0,
        hold_hours=8.0,
        maker_tp_exit=False,
    )
    assert scen_zero_fund.long_eval.rt_cost_limit_bps < scen_taker_exit.long_eval.rt_cost_limit_bps


def test_forecast_pipeline_warms_aci_cqr_and_uses_ram_model_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_synthetic_ohlcv_with_exog(n_bars=160, seed=7)

    # 1. Verify 12 strictly backward-looking orthogonal features (zero look-ahead before shock index 110)
    assert len(ForecastPipeline.FEATURE_NAMES) == 12
    hmm_X_base, lgbm_X_base = ForecastPipeline.build_causal_features(df)
    assert lgbm_X_base.shape == (160, 12)

    df_shock = df.copy()
    df_shock.loc[110:, "close"] *= 5.0
    df_shock.loc[110:, "high"] *= 5.5
    df_shock.loc[110:, "btc_close"] *= 4.0
    df_shock.loc[110:, "imbalance_top10"] = -0.99
    df_shock.loc[110:, "cvd_ratio_60s"] = -0.99
    df_shock.loc[110:, "oi_delta_4h"] = 25.0
    _, lgbm_X_shock = ForecastPipeline.build_causal_features(df_shock)
    max_diff_proxy = float(np.max(np.abs(lgbm_X_base[:110] - lgbm_X_shock[:110])))
    assert max_diff_proxy == 0.0

    fitted_hmm = CausalHMMFilter(n_states=3, random_state=42).fit(hmm_X_base[:100])
    _, lgbm_X_hmm_a = ForecastPipeline.build_causal_features(df, hmm=fitted_hmm)
    _, lgbm_X_hmm_b = ForecastPipeline.build_causal_features(df_shock, hmm=fitted_hmm)
    assert float(np.max(np.abs(lgbm_X_hmm_a[:110] - lgbm_X_hmm_b[:110]))) == 0.0

    # 2. Verify chronological purged ACI-CQR warm-up & thread-safe ForecastModelCache
    now_clock = [1000.0]
    cache = ForecastModelCache(ttl_sec=3600.0, clock_fn=lambda: now_clock[0])

    fit_calls = [0]
    orig_fit = ForecastPipeline.fit_from_ohlcv

    def _counting_fit(*args: Any, **kwargs: Any) -> ForecastPipeline:
        fit_calls[0] += 1
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(ForecastPipeline, "fit_from_ohlcv", _counting_fit)

    pipe1, hit1 = cache.get_or_fit("linkusdt", df, horizon="15m", horizon_steps=3)
    assert hit1 is False
    assert fit_calls[0] == 1
    assert len(pipe1.aci.scores) >= 20  # Live ACI-CQR active immediately on cycle #1!

    prev_scores_len = len(pipe1.aci.scores)
    updated_alpha = pipe1.update_aci_online(y_true_bps=95.0, raw_q10_bps=-15.0, raw_q90_bps=20.0)
    assert len(pipe1.aci.scores) == prev_scores_len + 1
    assert 0.01 <= updated_alpha <= 0.50

    # 2nd call within TTL hits RAM cache with 0 retraining
    now_clock[0] += 300.0
    pipe2, hit2 = cache.get_or_fit("LINKUSDT", df, horizon="15m", horizon_steps=3)
    assert hit2 is True
    assert pipe2 is pipe1
    assert fit_calls[0] == 1

    bundle = cache.predict_bundle(symbol="LINKUSDT", ohlcv_df=df, horizon="15m", horizon_steps=3)
    assert fit_calls[0] == 1
    assert bundle.symbol == "LINKUSDT"
    assert bundle.return_quantiles_bps["q10"] <= bundle.return_quantiles_bps["q50"] <= bundle.return_quantiles_bps["q90"]

    # After TTL expiry (3600s), cache cleanly refits
    now_clock[0] += 3601.0
    _, hit3 = cache.get_or_fit("LINKUSDT", df, horizon="15m", horizon_steps=3)
    assert hit3 is False
    assert fit_calls[0] == 2


def test_thesis_store_closes_prior_active_leg_and_p2_memory_preserves_p0_p1_hashes(
    tmp_path: Path,
) -> None:
    with ThesisMemoryStore(tmp_path / "theses_wave2.sqlite3") as store:
        open_short_1 = TradeDecisionV2(
            regime_read="SUI 15m distribution below VWAP",
            primary_edge="CVD divergence + downside magnet",
            counter_thesis="BTC short squeeze",
            invalidation_price=3.62,
            action="OPEN_SHORT",
            symbol="SUIUSDT",
            hold_blocker_code=HoldBlockerCode.NONE,
            thesis_status="NEW",
            confidence=0.76,
            evidence_refs=["SUIUSDT:15m"],
            order_type="LIMIT",
            entry_price=3.50,
            sl_price=3.62,
            tp_price=3.28,
            margin_vst=300.0,
        )
        store.upsert_from_decision(
            decision_id="th-short-1",
            decision=open_short_1,
            snapshot_id="snap-1",
            seq=1,
        )
        # Re-opening SHORT on same leg must close prior ACTIVE row before inserting new ACTIVE row
        store.upsert_from_decision(
            decision_id="th-short-2",
            decision=open_short_1,
            snapshot_id="snap-2",
            seq=2,
        )
        # Opening opposite LONG leg (scalp-hedge) must leave SHORT leg untouched
        open_long_1 = open_short_1.model_copy(
            update={
                "action": "OPEN_LONG",
                "invalidation_price": 3.35,
                "sl_price": 3.35,
                "tp_price": 3.72,
            }
        )
        store.upsert_from_decision(
            decision_id="th-long-1",
            decision=open_long_1,
            snapshot_id="snap-3",
            seq=3,
        )

        active_before_close = store._conn.execute(
            "SELECT thesis_id, direction, position_state FROM theses WHERE symbol='SUIUSDT' AND position_state='ACTIVE'"
        ).fetchall()
        assert {(r["thesis_id"], r["direction"]) for r in active_before_close} == {
            ("th-short-2", "SHORT"),
            ("th-long-1", "LONG"),
        }

        # CLOSE_SHORT must close ALL prior ACTIVE SHORT rows on SUIUSDT while preserving ACTIVE LONG
        close_short = TradeDecisionV2(
            regime_read="SUI short target hit at support",
            primary_edge="Take profit on SHORT leg",
            counter_thesis="Further breakdown possible",
            action="CLOSE_SHORT",
            symbol="SUIUSDT",
            hold_blocker_code=HoldBlockerCode.NONE,
            thesis_status="CONFIRMED",
            confidence=0.88,
            evidence_refs=["SUIUSDT:15m"],
        )
        store.upsert_from_decision(
            decision_id="th-short-close",
            decision=close_short,
            snapshot_id="snap-4",
            seq=4,
        )
        short_active_after = store._conn.execute(
            "SELECT COUNT(*) FROM theses WHERE symbol='SUIUSDT' AND direction='SHORT' AND position_state='ACTIVE'"
        ).fetchone()[0]
        long_active_after = store._conn.execute(
            "SELECT COUNT(*) FROM theses WHERE symbol='SUIUSDT' AND direction='LONG' AND position_state='ACTIVE'"
        ).fetchone()[0]
        assert short_active_after == 0
        assert long_active_after == 1

        # Verify P2 RECENT_CYCLES + TRAJ_V1 preserve byte-exact P0 & P1 hashes across 7 pairs
        traj_line = format_trajectory_v1_line(
            "LINKUSDT",
            rsi_steps=[40.2, 51.1, 60.4],
            cvd_steps=[-0.20, 0.10, 0.42],
            oi4h_steps=[0.2, 1.4],
        )
        assert traj_line == "TRAJ_V1|LINKUSDT|rsi15=40->51->60(+20)|cvd60=-0.20->+0.10->+0.42|oi4h=+0.2%->+1.4%"

        recent_mem = RecentDecisionMemory(maxlen=5)
        asm = PrefixContextAssembler(
            thesis_store=store,
            include_images=False,
            recent_memory=recent_mem,
        )
        bundle_7 = _make_7pair_bundle()
        base_ts = 1_733_580_060.0  # Fixed intra-hour timestamp

        s1_first = asm.assemble_stage1(
            bundle=bundle_7,
            trigger_summary="cycle-1",
            now_ts=base_ts,
            current_seq=1,
        )
        s2_first = asm.assemble_stage2(
            bundle=bundle_7,
            candidate_symbol="BNBUSDT",
            stage1_summary="cycle-1",
            now_ts=base_ts,
        )

        recent_mem.record(
            symbol="BNBUSDT",
            action="HOLD",
            rsi_15m=40.2,
            ev_bps=2.1,
            blocker="NEGATIVE_EV_NET",
            ts_epoch=base_ts - 540.0,
        )
        recent_mem.record(
            symbol="BNBUSDT",
            action="HOLD",
            rsi_15m=51.4,
            ev_bps=6.3,
            blocker="SPREAD_EXCEEDS_EDGE",
            ts_epoch=base_ts - 240.0,
        )

        s1_second = asm.assemble_stage1(
            bundle=bundle_7,
            trigger_summary="cycle-2",
            now_ts=base_ts + 60.0,
            current_seq=2,
        )
        s2_second = asm.assemble_stage2(
            bundle=bundle_7,
            candidate_symbol="BNBUSDT",
            stage1_summary="cycle-2",
            now_ts=base_ts + 60.0,
        )

        # P0 and P1 hashes MUST stay 100% identical while P2 carries RECENT_CYCLES + TRAJ_V1
        assert s1_second.p0_prefix_hash == s1_first.p0_prefix_hash
        assert s1_second.p1_context_hash == s1_first.p1_context_hash
        assert s1_second.prefix_hash == s1_first.prefix_hash
        assert s1_second.context_hash != s1_first.context_hash

        assert s2_second.p0_prefix_hash == s2_first.p0_prefix_hash
        assert s2_second.p1_context_hash == s2_first.p1_context_hash
        assert s2_second.prefix_hash == s2_first.prefix_hash
        assert s2_second.context_hash != s2_first.context_hash

        assert "RECENT_CYCLES:" in s1_second.p2_dynamic
        assert "TRAJ_V1|" in s1_second.p2_dynamic
        assert "RECENT_CYCLES:" not in s1_second.p0_static
        assert "RECENT_CYCLES:" not in s1_second.p1_slow
        assert "RECENT_CYCLES:" in s2_second.p2_dynamic
        assert "TRAJ_V1|BNBUSDT|" in s2_second.p2_dynamic
        assert s1_second.estimated_p2_tokens < 3500


def test_local_llm_circuit_breaker_vram_cache_and_fallback_throttle(
    tmp_path: Path,
) -> None:
    fake_now = [1000.0]
    http_attempts = [0]
    server_online = [False]
    vram_reads = [0]

    valid_s1_json = json.dumps(
        {
            "market_regime_summary": "Calm balanced range across majors.",
            "stage1_action": "HOLD",
            "candidate_symbol": "",
            "hold_blocker_code": "NEGATIVE_EV_NET",
            "thesis_status": "CONFIRMED",
            "confidence": 0.85,
        }
    )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        http_attempts[0] += 1
        if not server_online[0]:
            raise httpx.ConnectError("Connection refused :8081", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": valid_s1_json}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 28, "total_tokens": 148},
            },
        )

    def _fake_vram() -> int:
        vram_reads[0] += 1
        return 4100

    ledger = UsageLedger(tmp_path / "cb_ledger.sqlite3")
    local_tr = LocalLlamaCppTransport(
        usage_ledger=ledger,
        base_url="http://127.0.0.1:8081/v1",
        timeout_sec=12.0,
        vram_reader=_fake_vram,
        http_transport=httpx.MockTransport(_mock_handler),
        cb_failure_threshold=3,
        cb_cooldown_sec=30.0,
        vram_cache_ttl_sec=30.0,
        clock_fn=lambda: fake_now[0],
    )

    def _mk_req(idx: int) -> LLMRequest:
        return LLMRequest(
            decision_id=f"dec-cb-{idx}",
            stage="stage1_screen",
            model="qwen3-4b-fintech-q4",
            thinking_level=ThinkingLevel.LOW,
            system_instruction="Screen market.",
            p1_slow_prefix="P1",
            p2_dynamic_tail="P2",
            timeout_sec=12.0,
        )

    # 1. Three consecutive ConnectErrors trip the Circuit Breaker
    for i in range(3):
        with pytest.raises(httpx.ConnectError):
            asyncio.run(local_tr.generate(_mk_req(i)))
    assert http_attempts[0] == 3
    assert local_tr.is_circuit_open is True
    assert local_tr.circuit_state == "OPEN"
    # VRAM reader was cached across all 3 calls within the 30s TTL!
    assert vram_reads[0] == 1

    rows_after_3 = ledger._conn.execute("SELECT COUNT(*) FROM usage_records").fetchone()[0]
    assert rows_after_3 == 3

    # 4th call while OPEN fails fast with 0 network attempts and 0 new DB rows
    with pytest.raises(RuntimeError, match="LOCAL_LLM_CIRCUIT_OPEN"):
        asyncio.run(local_tr.generate(_mk_req(4)))
    assert http_attempts[0] == 3
    assert ledger._conn.execute("SELECT COUNT(*) FROM usage_records").fetchone()[0] == 3

    # Advance clock past 30s cooldown -> HALF_OPEN probe succeeds and closes breaker; VRAM re-probed once
    fake_now[0] += 31.0
    assert local_tr.circuit_state == "HALF_OPEN"
    server_online[0] = True
    resp_ok = asyncio.run(local_tr.generate(_mk_req(5)))
    assert "HOLD" in resp_ok.text
    assert local_tr.circuit_state == "CLOSED"
    assert local_tr.consecutive_failures == 0
    assert vram_reads[0] == 2
    # Immediate next call reuses the fresh 30s VRAM cache
    asyncio.run(local_tr.generate(_mk_req(6)))
    assert vram_reads[0] == 2

    # 2. Orchestrator cloud fallback throttle (1 cloud Stage-1 fallback max per 600s when :8081 is dead)
    server_online[0] = False
    local_tr.reset_circuit_breaker()

    class _CloudStub(LLMTransport):
        def __init__(self, u_ledger: UsageLedger) -> None:
            super().__init__(u_ledger)
            self.stage1_calls = 0

        async def generate(self, req: LLMRequest) -> LLMResponse:
            if req.stage == "stage1_screen":
                self.stage1_calls += 1
            txt = json.dumps(
                {
                    "market_regime_summary": "Cloud fallback Stage-1 hold.",
                    "action": "HOLD",
                    "candidate_symbol": "",
                    "hold_blocker_code": "NEGATIVE_EV_NET",
                    "candidate_rationale": "No edge on cloud fallback.",
                    "estimated_edge_bps": 0.0,
                }
            )
            rec = UsageRecordV1(
                record_id=f"cloud-{uuid.uuid4().hex[:10]}",
                decision_id=req.decision_id,
                stage=req.stage,
                transport=TransportChannel.AGY_CLI_PROXY,
                model_provider_id=req.model,
                thinking_level=req.thinking_level,
                request_status=RequestStatus.OK,
                provider_input_tokens=150,
                output_tokens=25,
                total_tokens=175,
                input_chars=500,
                output_chars=len(txt),
                latency_ms=10.0,
                timeout_ms=15000.0,
            )
            self.ledger.record_usage(rec)
            return LLMResponse(text=txt, usage=rec)

        async def count_tokens(
            self, model: str, text_parts: list[str], images: list[ImageAttachment] | None = None
        ) -> dict[str, int]:
            return {"text_tokens": 0, "image_tokens_media_res": 0, "total_tokens": 0}

        async def close(self) -> None:
            return None

    o_ledger = OrderLedger(tmp_path / "cb_orders.sqlite3")
    t_store = ThesisMemoryStore(tmp_path / "cb_theses.sqlite3")
    try:
        bridge = HarnessBridge(
            LeanExecutor(PaperExchangeClient(), o_ledger, LeanRiskGuard(RiskConfig.for_qe_isolated_50x())),
            tmp_path / "cb_journal.jsonl",
        )
        cloud_tr = _CloudStub(ledger)
        orch = DeterministicTradingOrchestrator(
            transport=cloud_tr,
            ledger=ledger,
            bridge=bridge,
            assembler=PrefixContextAssembler(thesis_store=t_store, include_images=False),
            local_transport=local_tr,
            enable_local_stage1=True,
            local_stage1_timeout_sec=12.0,
            forbid_stage1_cloud_fallback=False,
            stage1_cloud_fallback_min_interval_sec=600.0,
        )
        bundle = _make_4pair_bundle()

        # Cycle #1 with dead :8081 -> uses cloud fallback once
        audit_1 = asyncio.run(orch.run_decision_cycle(bundle, dry_run=True, current_seq=1))
        assert cloud_tr.stage1_calls == 1
        assert audit_1.validator_reason == "STAGE1_FAST_HOLD"

        # Cycle #2 within 600s -> throttled to safe HOLD without burning cloud quota!
        audit_2 = asyncio.run(orch.run_decision_cycle(bundle, dry_run=True, current_seq=2))
        assert cloud_tr.stage1_calls == 1
        assert audit_2.validator_reason == "LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED"
        assert audit_2.decision_payload["action"] == "HOLD"

        # Strict forbid_stage1_cloud_fallback=True blocks cloud Stage-1 immediately
        orch_forbid = DeterministicTradingOrchestrator(
            transport=cloud_tr,
            ledger=ledger,
            bridge=bridge,
            assembler=PrefixContextAssembler(thesis_store=t_store, include_images=False),
            local_transport=local_tr,
            enable_local_stage1=True,
            forbid_stage1_cloud_fallback=True,
        )
        audit_3 = asyncio.run(orch_forbid.run_decision_cycle(bundle, dry_run=True, current_seq=3))
        assert cloud_tr.stage1_calls == 1
        assert audit_3.validator_reason == "LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED"
        assert audit_3.decision_payload["stage1_backend"] == "local_unavailable_throttled"
    finally:
        asyncio.run(local_tr.close())
        t_store.close()
        ledger.close()


def test_reasoning_router_recalibrated_weights_escalates_on_lock_conflict_and_spread_ratio() -> None:
    router = ReasoningEffortRouter(model_id="gemini-4-carbon", hysteresis=0.05)
    assert set(router.WEIGHTS.keys()) == {
        "regime_entropy",
        "vol_anomaly",
        "exposure_and_lock_debt",
        "htf_vs_orderflow_conflict",
        "spread_vs_atr_ratio",
    }
    assert sum(router.WEIGHTS.values()) == pytest.approx(1.0, abs=1e-9)

    # 1. Calm aligned market on VST (25 bps spread vs 100 bps ATR -> ratio 0.25, no lock debt, aligned signals)
    calm_ctx = {
        "market_snapshot": {"symbol": "LINKUSDT", "last_price": 15.0, "spread_bps": 25.0},
        "microstructure_and_liquidity": {
            "market_features": {"di_4h": 18.0},
            "orderflow": {"metrics": {"imbalance_top10": 0.42, "cvd_ratio_60s": 0.35}},
            "composite_signal": {"components": {"atr": 0.15}},  # 100 bps ATR
        },
    }
    calm_fc = {"regime_entropy": 0.28, "vol_zscore": 0.3}
    calm_vst = {"open_positions_count": 0, "open_positions": []}
    d_calm = router.compute_complexity(ctx=calm_ctx, forecast=calm_fc, vst_status=calm_vst)
    assert d_calm < 0.30

    # 2. Stressed lock debt + HTF vs orderflow conflict + high spread/ATR ratio escalates to HIGH
    stress_ctx = {
        "market_snapshot": {"symbol": "LINKUSDT", "last_price": 15.0, "spread_bps": 28.0},
        "microstructure_and_liquidity": {
            "market_features": {"di_4h": 22.0},  # Strong bullish 4H
            "orderflow": {"metrics": {"imbalance_top10": -0.60, "cvd_ratio_60s": -0.52}},  # Heavy sell flow conflict!
            "composite_signal": {"components": {"atr": 0.06}},  # 40 bps ATR -> spread/ATR = 0.70
        },
    }
    stress_fc = {"regime_entropy": 0.84, "vol_zscore": 2.1}
    stress_vst = {
        "open_positions_count": 2,
        "open_positions": [{"symbol": "LINKUSDT", "unrealized_pnl": -42.0}],
    }
    score, level = router.select_level(
        symbol="LINKUSDT",
        ctx=stress_ctx,
        forecast=stress_fc,
        vst_status=stress_vst,
        stage=2,
        lock_snapshot={"lock_debt_vst": 165.0},
        account_risk_ctx={"cross_risk_pct": 16.0},
    )
    assert score >= 0.75
    assert level == ThinkingLevel.HIGH

    # 3. should_escalate_to_cloud: MANAGE_OPEN_POSITION with 0 positions & no candidate does NOT escalate
    manage_screen = ScreeningDecisionV1.model_construct(
        market_regime_summary="Range check across majors.",
        stage1_action="MANAGE_OPEN_POSITION",
        action="MANAGE_OPEN_POSITION",
        candidate_symbol="",
        candidate_rationale="Monitoring open position.",
        hold_blocker_code=HoldBlockerCode.NONE,
        thesis_status="CONFIRMED",
        confidence=0.80,
    )
    esc_flat, reason_flat = router.should_escalate_to_cloud(
        screen=manage_screen,
        open_positions_count=0,
        has_underwater_position=False,
    )
    assert esc_flat is False
    assert reason_flat == "NO_OPEN_POSITION_TO_MANAGE"

    # With open underwater position, MANAGE_OPEN_POSITION escalates with dedicated reason
    esc_uw, reason_uw = router.should_escalate_to_cloud(
        screen=manage_screen,
        open_positions_count=1,
        has_underwater_position=True,
    )
    assert esc_uw is True
    assert reason_uw == "LOCAL_UNDERWATER_POSITION_ALERT"


def test_agy_direct_retries_empty_conversation_id_on_fresh_call_with_backoff(
    tmp_path: Path,
) -> None:
    ledger = UsageLedger(tmp_path / "agy_retry.sqlite3")
    sleeps: list[float] = []
    calls = [0]

    async def _fake_sleep(sec: float) -> None:
        sleeps.append(float(sec))

    async def _flaky_runner(**kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        calls[0] += 1
        if calls[0] <= 2:
            raise RuntimeError(
                "agy returned non-SUCCESS status: failed to start conversation: backend returned an empty conversation id"
            )
        return {
            "status": "SUCCESS",
            "session_id": "conv-ok-3",
            "response": '{"action":"HOLD"}',
            "stats": {
                "models": {
                    "gemini-4-carbon": {
                        "tokens": {
                            "input": 200,
                            "candidates": 18,
                            "thoughts": 12,
                            "total": 230,
                            "cached": 100,
                        }
                    }
                }
            },
        }

    try:
        tr = AgyDirectCliTransport(
            ledger=ledger,
            workdir=tmp_path / "agy_ws",
            runner_override=_flaky_runner,
            reuse_session=False,
            empty_conv_id_backoff_sec=(1.5, 3.0),
            sleep_fn=_fake_sleep,
        )
        req = LLMRequest(
            decision_id="dec-agy-empty-conv",
            stage="stage2_drill",
            model="gemini-4-carbon",
            thinking_level=ThinkingLevel.MEDIUM,
            system_instruction="Return JSON.",
            p1_slow_prefix="P1",
            p2_dynamic_tail="P2",
            timeout_sec=30.0,
        )
        resp = asyncio.run(tr.generate(req))
        assert resp.text == '{"action":"HOLD"}'
        assert calls[0] == 3
        assert sleeps == [1.5, 3.0]

        rows = ledger._conn.execute(
            "SELECT record_id, request_status, retry_of FROM usage_records WHERE decision_id='dec-agy-empty-conv' ORDER BY rowid ASC"
        ).fetchall()
        assert len(rows) == 3
        assert rows[0]["request_status"] == RequestStatus.ERROR.value
        assert rows[0]["retry_of"] is None
        assert rows[1]["request_status"] == RequestStatus.ERROR.value
        assert rows[1]["retry_of"] == rows[0]["record_id"]
        assert rows[2]["request_status"] == RequestStatus.OK.value
        assert rows[2]["retry_of"] == rows[0]["record_id"]
    finally:
        ledger.close()
