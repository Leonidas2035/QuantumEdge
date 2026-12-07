"""Offline unit & integration tests for Roadmap v2.0 Phase 3 (QE-07 + QE-08):
PurgedWalkForwardCV, unified AdaptiveConformalCalibrator (ACI-CQR),
ScenarioEngine EV_net_bps (VST vs Mainnet parity + Orchestrator Pre-Filter & HTF Gate wiring),
and Isolated Shadow TSFM Adapters + Promotion Gate + benchmark_tsfm_shadow.py.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
from pathlib import Path
import uuid
from typing import Any

import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.contracts import (
    ForecastBundleV1,
    HoldBlockerCode,
    RequestStatus,
    ScenarioEvalV1,
    SymbolScenariosV1,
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
from quantum_edge_core.execution.analytics_enricher import BtcBetaMetrics
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ThesisMemoryStore,
)
from quantum_edge_ml.forecasting import (
    AdaptiveConformalCalibrator,
    Chronos2ShadowAdapter,
    KronosSmallShadowAdapter,
    PurgedWalkForwardCV,
    ScenarioEngine,
    TSFMShadowManager,
    TSFMShadowResult,
    TimesFM25ShadowAdapter,
    compute_ensemble_disagreement,
    evaluate_tsfm_promotion_gate,
    interval_coverage,
)
from quantum_edge_ml.model_router.backends.transport import (
    ImageAttachment,
    LLMRequest,
    LLMResponse,
    LLMTransport,
)
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
import tools.benchmark_tsfm_shadow as bench_cli


def test_purged_walk_forward_cv_enforces_zero_horizon_overlap() -> None:
    cv = PurgedWalkForwardCV(n_splits=5, label_horizon=12, embargo_bars=6)
    folds = cv.split(2_000)
    assert len(folds) == 5
    for fold in folds:
        assert fold.purge_gap == 12
        assert len(fold.train_idx) > 0 and len(fold.test_idx) > 0
        assert int(np.max(fold.train_idx)) + 12 < int(np.min(fold.test_idx))
        assert int(np.min(fold.test_idx)) - int(np.max(fold.train_idx)) == 12 + 6 + 1

    with pytest.raises(ValueError, match="Insufficient"):
        PurgedWalkForwardCV(n_splits=5, label_horizon=12, embargo_bars=6).split(50)


def test_adaptive_conformal_calibrator_recovers_coverage_after_2_2x_vol_shock() -> None:
    rng = np.random.default_rng(2026)
    # Uncalibrated 80% normal quantile interval for sigma=1.0 is [-1.28155, +1.28155]
    q_lo_raw, q_hi_raw = -1.28155, 1.28155

    y_all = np.concatenate(
        [
            rng.normal(0.0, 1.0, size=500),
            rng.normal(0.0, 2.2, size=500),  # 2.2x volatility shock at t=500!
        ]
    )
    aci = AdaptiveConformalCalibrator(alpha_target=0.20, gamma=0.03, window=100)

    cal_lo_post: list[float] = []
    cal_hi_post: list[float] = []
    raw_lo_post: list[float] = []
    raw_hi_post: list[float] = []
    y_post: list[float] = []

    burn_after_shock = 60
    for idx, y_val in enumerate(y_all):
        yv = float(y_val)
        c_lo, c_hi = aci.calibrate_interval(q_lo_raw, q_hi_raw)
        if idx >= 500 + burn_after_shock:
            y_post.append(yv)
            raw_lo_post.append(q_lo_raw)
            raw_hi_post.append(q_hi_raw)
            cal_lo_post.append(c_lo)
            cal_hi_post.append(c_hi)
        aci.update(yv, q_lo_raw, q_hi_raw, c_lo, c_hi)

    raw_cov = interval_coverage(y_post, raw_lo_post, raw_hi_post)
    aci_cov = interval_coverage(y_post, cal_lo_post, cal_hi_post)
    assert raw_cov < 0.60
    assert 0.76 <= aci_cov <= 0.84


def test_scenario_engine_exact_vst_vs_mainnet_ev_and_limit_switch() -> None:
    vst_eng = ScenarioEngine(build_venue_profile("BINGX_VST"), min_ev_floor_bps=8.0)
    mn_eng = ScenarioEngine(build_venue_profile("BINGX_MAINNET"), min_ev_floor_bps=8.0)

    vst_eval = vst_eng.evaluate(
        symbol="LINKUSDT",
        direction="LONG",
        p_bull=0.62,
        p_bear=0.23,
        p_side=0.15,
        tp_bps=90.0,
        sl_bps=45.0,
        live_spread_bps=25.0,
        funding_8h_bps=1.0,
        hold_hours=1.0,
        limit_fill_prob=0.72,
        maker_tp_exit=False,
    )
    assert vst_eval.ev_net_market_bps == pytest.approx(6.32, abs=0.05)
    assert vst_eval.ev_net_limit_filled_bps == pytest.approx(23.82, abs=0.05)
    assert vst_eval.ev_uncond_limit_bps == pytest.approx(17.15, abs=0.05)
    assert vst_eval.recommended_order_type == "LIMIT"
    assert vst_eval.best_ev_bps == pytest.approx(17.15, abs=0.05)
    assert vst_eval.passes_ev_floor is True

    mn_eval = mn_eng.evaluate(
        symbol="BTCUSDT",
        direction="LONG",
        p_bull=0.62,
        p_bear=0.23,
        p_side=0.15,
        tp_bps=90.0,
        sl_bps=45.0,
        live_spread_bps=0.35,
        funding_8h_bps=1.0,
        hold_hours=1.0,
        limit_fill_prob=0.72,
        maker_tp_exit=False,
    )
    assert mn_eval.ev_net_market_bps == pytest.approx(30.98, abs=0.05)
    assert mn_eval.ev_net_limit_filled_bps == pytest.approx(36.15, abs=0.05)
    assert mn_eval.passes_ev_floor is True
    assert mn_eval.recommended_order_type == "MARKET"


def test_orchestrator_scenario_ev_prefilter_blocks_negative_ev_stage2_and_passes_ev_to_htf_gate(
    tmp_path: Path,
) -> None:
    class _CountingTransport(LLMTransport):
        def __init__(self, ledger: UsageLedger, replies: list[str]) -> None:
            super().__init__(ledger)
            self.replies = list(replies)
            self.stages: list[str] = []

        async def generate(self, req: LLMRequest) -> LLMResponse:
            self.stages.append(req.stage)
            txt = self.replies.pop(0)
            rec = UsageRecordV1(
                record_id=f"qe07-{uuid.uuid4().hex[:10]}",
                decision_id=req.decision_id,
                stage=req.stage,
                transport=TransportChannel.AGY_CLI_PROXY,
                model_provider_id=req.model,
                thinking_level=req.thinking_level,
                request_status=RequestStatus.OK,
                provider_input_tokens=100,
                cache_read_tokens=50,
                output_tokens=20,
                thinking_tokens=30,
                total_tokens=200,
                input_chars=400,
                output_chars=len(txt),
                latency_ms=5.0,
                timeout_ms=1000.0,
            )
            self.ledger.record_usage(rec)
            return LLMResponse(text=txt, usage=rec)

        async def count_tokens(
            self, model: str, text_parts: list[str], images: list[ImageAttachment] | None = None
        ) -> dict[str, int]:
            return {"text_tokens": 0, "image_tokens_media_res": 0, "total_tokens": 0}

        async def close(self) -> None:
            return None

    u_ledger = UsageLedger(tmp_path / "u_qe07.sqlite3")
    o_ledger = OrderLedger(tmp_path / "o_qe07.sqlite3")
    t_store = ThesisMemoryStore(tmp_path / "t_qe07.sqlite3")
    try:
        paper = PaperExchangeClient()
        guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x())
        bridge = HarnessBridge(LeanExecutor(paper, o_ledger, guard), tmp_path / "j.jsonl")
        asm = PrefixContextAssembler(thesis_store=t_store, include_images=False)

        base_bundle = _make_4pair_bundle()
        # Inject BNBUSDT with bad barrier probs -> ScenarioEngine gives negative EV in both L & S
        ctx_bnb = dict(base_bundle.contexts_by_symbol["BTCUSDT"])
        ctx_bnb["market_snapshot"] = {
            "symbol": "BNBUSDT",
            "bid": 620.0,
            "ask": 621.55,
            "last_price": 620.0,
            "spread_bps": 25.0,
            "is_stale": False,
        }
        ctx_bnb["microstructure_and_liquidity"] = {
            "composite_signal": {"components": {"atr": 2.48}}
        }
        bundle_neg = dataclasses.replace(
            base_bundle,
            contexts_by_symbol={"BNBUSDT": ctx_bnb},
            vst_status={**base_bundle.vst_status, "open_positions": [], "open_positions_count": 0},
        )
        fc_neg = ForecastBundleV1(
            symbol="BNBUSDT",
            horizon="15m",
            regime_probs={"UP": 0.15, "RANGE": 0.70, "DOWN": 0.15},
            regime_maturity="MATURE",
            regime_entropy=0.82,
            cond_vol_bps=22.0,
            vol_zscore=0.2,
            return_quantiles_bps={
                "q05": -40.0, "q10": -25.0, "q25": -10.0, "q50": 0.0,
                "q75": 10.0, "q90": 25.0, "q95": 40.0,
            },
            barrier_probs={"up_first": 0.18, "down_first": 0.18, "neither": 0.64},
            expected_mfe_bps={"q50": 28.0, "q90": 50.0},
            expected_mae_bps={"q50": -22.0, "q90": -48.0},
        )
        s1_drill_bnb = json.dumps(
            {
                "market_regime_summary": "Choppy low-conviction BNB range.",
                "action": "DRILL_DOWN",
                "candidate_symbol": "BNBUSDT",
                "hold_blocker_code": "NONE",
                "candidate_rationale": "Checking BNBUSDT despite flat edge.",
                "estimated_edge_bps": 10.0,
            }
        )
        tr1 = _CountingTransport(u_ledger, [s1_drill_bnb])
        orch1 = DeterministicTradingOrchestrator(
            transport=tr1,
            ledger=u_ledger,
            bridge=bridge,
            assembler=asm,
            venue_profile=build_venue_profile("BINGX_VST"),
            enable_scenario_ev_pre_filter=True,
        )
        audit_neg = asyncio.run(
            orch1.run_decision_cycle(
                bundle_neg,
                forecasts_by_symbol={"BNBUSDT": fc_neg},
                dry_run=True,
                current_seq=1,
            )
        )
        # Stage-2 must be skipped cleanly via SCENARIO_EV_PREFILTER_HOLD!
        assert tr1.stages == ["stage1_screen"]
        assert audit_neg.validator_reason == "SCENARIO_EV_PREFILTER_HOLD"
        assert audit_neg.decision_payload["action"] == "HOLD"
        assert audit_neg.decision_payload["hold_blocker_code"] == HoldBlockerCode.NEGATIVE_EV_NET.value

        # 2. Positive EV setup clears pre-filter and passes real ScenarioEngine EV_net_bps into HTF Gate!
        fc_pos = ForecastBundleV1(
            symbol="BNBUSDT",
            horizon="15m",
            regime_probs={"UP": 0.72, "RANGE": 0.18, "DOWN": 0.10},
            regime_maturity="EARLY",
            regime_entropy=0.45,
            cond_vol_bps=24.0,
            vol_zscore=0.3,
            return_quantiles_bps={
                "q05": -20.0, "q10": -5.0, "q25": 25.0, "q50": 52.0,
                "q75": 80.0, "q90": 110.0, "q95": 140.0,
            },
            barrier_probs={"up_first": 0.74, "down_first": 0.10, "neither": 0.16},
            expected_mfe_bps={"q50": 75.0, "q90": 125.0},
            expected_mae_bps={"q50": -18.0, "q90": -36.0},
        )
        s2_open_long = json.dumps(
            {
                "regime_read": "BNB idiosyncratic strength vs choppy BTC 4h downtrend",
                "primary_edge": "High EV_net_bps LIMIT setup into SHORT_LIQ magnet",
                "counter_thesis": "BTC drop drags alts down",
                "invalidation_price": 612.0,
                "action": "OPEN_LONG",
                "symbol": "BNBUSDT",
                "hold_blocker_code": "NONE",
                "thesis_status": "NEW",
                "confidence": 0.78,
                "evidence_refs": ["BNBUSDT:15m"],
                "order_type": "LIMIT",
                "entry_price": 620.0,
                "sl_price": 614.0,
                "tp_price": 632.0,
                "margin_vst": 400.0,
                "leverage": 10,
                "qty": None,
            }
        )
        from quantum_edge_core.contracts import MarketFeatureSetV1

        bundle_pos = dataclasses.replace(
            bundle_neg,
            features_by_symbol={
                "BNBUSDT": MarketFeatureSetV1(
                    symbol="BNBUSDT",
                    beta_to_btc=0.80,
                    corr_to_btc=0.50,
                    resid_alpha_4h_bps=12.0,  # Below 35 bps, so only real ScenarioEngine EV >= 25 saves it to COUNTER_TREND_SCALED!
                    btc_4h_regime="DOWN",
                    btc_4h_p_down=0.65,
                    btc_4h_p_up=0.15,
                )
            },
        )
        tr2 = _CountingTransport(u_ledger, [s1_drill_bnb, s2_open_long])
        orch2 = DeterministicTradingOrchestrator(
            transport=tr2,
            ledger=u_ledger,
            bridge=bridge,
            assembler=asm,
            venue_profile=build_venue_profile("BINGX_VST"),
            enable_scenario_ev_pre_filter=True,
        )
        audit_pos = asyncio.run(
            orch2.run_decision_cycle(
                bundle_pos,
                forecasts_by_symbol={"BNBUSDT": fc_pos},
                dry_run=True,
                current_seq=2,
            )
        )
        assert tr2.stages == ["stage1_screen", "stage2_drill"]
        assert audit_pos.decision_payload["scenario_eval"]["best_ev_bps"] >= 25.0
        assert audit_pos.decision_payload["htf_alignment"]["status"] == "COUNTER_TREND_SCALED"
    finally:
        u_ledger.close()
        t_store.close()


def test_tsfm_shadow_fail_soft_disagreement_vram_guard_and_promotion_gate() -> None:
    df = bench_cli.generate_synthetic_15m_bars(n_bars=120, seed=7)

    # 1. Fail-soft UNAVAILABLE when optional packages absent (default cpu)
    c2 = Chronos2ShadowAdapter()
    t25 = TimesFM25ShadowAdapter()
    kr = KronosSmallShadowAdapter()
    for ad in (c2, t25, kr):
        res = ad.predict_quantiles_bps(df, horizon_steps=3)
        assert res.device == "cpu"
        assert res.status == "UNAVAILABLE"

    # 2. CUDA OOM_GUARD triggers cleanly when VRAM > 7,372 MiB
    c2_oom = Chronos2ShadowAdapter(
        device="cuda",
        max_vram_mib=7372,
        vram_reader=lambda: 7950,
        predict_override=lambda d, h: (-20.0, 10.0, 40.0),
    )
    res_oom = c2_oom.predict_quantiles_bps(df, horizon_steps=3)
    assert res_oom.status == "OOM_GUARD"
    assert res_oom.peak_vram_mib == 7950.0

    # 3. compute_ensemble_disagreement marks opposite signs as HIGH (>= 0.65)
    c2_conflict = Chronos2ShadowAdapter(
        predict_override=lambda d, h: (-60.0, -35.0, -5.0),
    )
    mgr = TSFMShadowManager(adapters=[c2_conflict])
    sh_eval = mgr.evaluate_symbol(df, lgbm_q50_bps=+28.0, lgbm_iqr_bps=22.0, horizon_steps=3)
    assert sh_eval["disagreement_score"] >= 0.65
    assert sh_eval["disagreement_level"] == "HIGH"

    # 4. Strict Promotion Gate rejects shadow when CRPS does not improve
    base_m = {"crps_approx": 18.5, "brier_score": 0.21}
    bad_shadow = {"crps_approx": 19.0, "brier_score": 0.20}
    good_shadow = {"crps_approx": 17.2, "brier_score": 0.19}
    v_bad = evaluate_tsfm_promotion_gate(base_m, bad_shadow)
    v_good = evaluate_tsfm_promotion_gate(base_m, good_shadow)
    assert v_bad["promote"] is False
    assert v_good["promote"] is True


def test_benchmark_tsfm_shadow_synthetic_cli_runs_and_p0_p1_p2_tokens_within_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "bench_out.json"
    rc = bench_cli.main(["--synthetic", "--bars", "360", "--devices", "cpu", "--out-json", str(out_json)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "BENCHMARK_BASELINE" in stdout
    assert "PROMOTION_VERDICT" in stdout
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["baseline_metrics"]["crps_approx"] > 0.0
    assert 0.0 <= payload["baseline_metrics"]["coverage_80"] <= 1.0

    # Verify SCEN_V1 in P2 preserves P0 >= 4,096, P0 + P1 <= 7,500, and P2_S2 >= 2,050
    store = ThesisMemoryStore(tmp_path / "qe07_tok.sqlite3")
    try:
        asm = PrefixContextAssembler(thesis_store=store, include_images=False)
        base_bundle = _make_4pair_bundle()
        eng = ScenarioEngine(build_venue_profile("BINGX_VST"))
        scens = {
            sym: SymbolScenariosV1(
                symbol=sym,
                long_eval=eng.evaluate(
                    symbol=sym, direction="LONG", p_bull=0.58, p_bear=0.22, p_side=0.20,
                    tp_bps=90.0, sl_bps=45.0, live_spread_bps=24.0,
                ),
                short_eval=eng.evaluate(
                    symbol=sym, direction="SHORT", p_bull=0.58, p_bear=0.22, p_side=0.20,
                    tp_bps=90.0, sl_bps=45.0, live_spread_bps=24.0,
                ),
            )
            for sym in base_bundle.contexts_by_symbol
        }
        b_scen = dataclasses.replace(base_bundle, scenarios_by_symbol=scens)
        s1 = asm.assemble_stage1(bundle=b_scen, trigger_summary="SCEN_TOK")
        s2 = asm.assemble_stage2(
            bundle=b_scen,
            candidate_symbol="BTCUSDT",
            stage1_summary={"action": "DRILL_DOWN", "candidate_symbol": "BTCUSDT"},
        )
        assert "SCEN_V1|BTCUSDT|" in s1.p2_dynamic
        assert "SCEN_V1|BTCUSDT|" in s2.p2_dynamic

        p0_tok = estimate_gemini_sp_tokens(s1.p0_static)
        p1_tok = estimate_gemini_sp_tokens(s1.p1_slow)
        p2_tok = estimate_gemini_sp_tokens(s2.p2_dynamic)
        assert p0_tok >= 4_096
        assert 4_096 <= (p0_tok + p1_tok) <= 7_500
        assert p2_tok >= 2_050
    finally:
        store.close()


def test_kronos_ohlcv_and_disagreement_diagnostics():
    from quantum_edge_ml.forecasting.tsfm_shadow import (
        KronosSmallShadowAdapter, evaluate_disagreement_diagnostics,
    )

    def predict(frame, horizon):
        assert horizon == 3
        assert list(frame.columns) == ["open", "high", "low", "close", "volume"]
        return (-3, 2, 5)

    adapter = KronosSmallShadowAdapter(predict_override=predict)
    assert adapter.predict_quantiles_bps(ohlcv=np.ones((30, 5))).q50_ret_bps == 2
    diagnostics = evaluate_disagreement_diagnostics([
        dict(disagreement_level="HIGH", lgbm_q50_bps=10, y_true_bps=-30),
    ])
    assert diagnostics["HIGH"]["baseline_mae_bps"] == 40
    assert diagnostics["LOW"]["n"] == 0


def test_arena_cli_uses_only_closed_bars(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hashlib
    import json
    from quantum_edge_core.market_data import replay_store
    from tools import benchmark_tsfm_shadow as bench

    step = 900_000
    t0 = 120 * step + 1
    manifest = {"symbols": ["BTCUSDT"]}
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "frozen_t0_windows.jsonl.gz").write_bytes(b"fixture")
    df = bench.generate_synthetic_15m_bars()
    df["ts"] = np.arange(len(df)) * step

    class Store:
        eval_end_ms = t0 + 3 * step

        def __init__(self, _):
            self.manifest = manifest

        def load_frozen_windows(self, _):
            return [SimpleNamespace(t0_ms=t0, window_id="fixture", regime_bucket="BULL")]

        def slice_closed_bars(self, symbol, tf, stamp, limit):
            return df[df.ts + step <= stamp].tail(limit)

    monkeypatch.setattr(replay_store, "CausalArenaDatasetStore", Store)
    import quantum_edge_ml.forecasting.tsfm_shadow as shadow
    for name in ("Chronos2ShadowAdapter", "KronosSmallShadowAdapter"):
        monkeypatch.setattr(shadow, name, lambda: shadow._BaseLazyTSFMAdapter(
            predict_override=lambda frame, horizon: (0, 0, 0)
        ))
    out = tmp_path.parent / f"{tmp_path.name}_output.json"
    assert bench.main(["--arena-dataset-dir", str(tmp_path), "--out-json", str(out)]) == 0
    rows = json.loads(out.read_text())["records"]
    assert [row["horizon"] for row in rows] == [1, 3]
    for row in rows:
        expected = (df.close.iloc[119 + row["horizon"]] / df.close.iloc[119] - 1) * 10_000
        assert abs(row["y_true_bps"] - expected) < 1e-9
