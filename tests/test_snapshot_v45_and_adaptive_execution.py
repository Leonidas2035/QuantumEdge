"""Offline tests for Hermes v4.5 Snapshot, Adaptive LIMIT Execution, Drift Brake, Track-2 Recorder & A/B Ablation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx

from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.market_data.external_signal_feeds import PublicSignalFeedClient
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ResyncMode,
    format_pair_v2_wire,
)
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
from quantum_edge_core.orchestrator.trade_management import (
    PairBudgetEnvelope,
    compute_adaptive_limit_ttl_minutes,
    compute_core_position_plan,
    compute_cppi_multiplier,
    evaluate_orthogonal_pillars,
    evaluate_pyramid_add,
    should_trigger_cancel_and_market,
)
from tools.benchmark_count_tokens import (
    build_synthetic_enriched_context,
    estimate_gemini_sp_tokens,
)
from tools.record_track2_signal_feed import Track2SignalFeedRecorder
from tools.run_snapshot_v45_ablation import (
    build_paired_prompts,
    load_critic_cases,
    run_ablation_async,
)

SEVEN_PAIRS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


def _make_7pair_bundle() -> tuple[Any, dict[str, dict[str, Any]]]:
    ctxs = {s: build_synthetic_enriched_context(s) for s in SEVEN_PAIRS}
    # Inject noisy low-score comp_sig on BTCUSDT to confirm pruning (<40 omitted)
    ctxs["BTCUSDT"]["microstructure_and_liquidity"]["composite_signal"] = {
        "status": "OK",
        "signal": "LONG",
        "score": 18,
    }
    inst = {
        s: {
            "btc_beta": 1.15,
            "resid_alpha_4h_bps": 38.0,
            "regime": "TREND_UP",
            "vr4": 1.21,
            "pe3": 0.82,
            "hurst_dfa": 0.63,
            "ker20": 0.49,
            "oi_quad": "LONG_BUILD",
            "cs_funding_z": 0.35,
            "ps_div": 2.8,
            "fund_win": "PRE",
            "ac1": 0.15,
            "atr_15m_bps": 42.0,
            "bb_kc_squeeze_rv": 0.71,
            "bns_jump_ratio": 0.14,
            "kyle_lambda_bps": 1.3,
            "cusum_signal": 1.4,
            "vwap_z": 0.58,
            "evL": 24.0,
            "evM": 11.0,
            "tactical_div": "BEAR",
        }
        for s in SEVEN_PAIRS
    }
    bundle = SimpleNamespace(
        snapshot_id="snap_v45_test_01",
        contexts_by_symbol=ctxs,
        market_leader={
            "btc_4h_closed_ret_bps": 115.0,
            "btc_4h_live_ret_bps": 60.0,
            "btc_4h_conflict": False,
        },
        external_advisory={
            "macro_regime": "RISK_ON",
            "mcap_change_24h_pct": 2.1,
            "btc_dominance_pct": 54.5,
        },
        vst_status={
            "balance_vst": {"free": 7000.0, "total": 7250.0},
            "open_positions": [],
            "open_orders": [],
            "open_orders_count": 0,
        },
    )
    return bundle, inst


def test_hermes_v45_snapshot_budget_and_pruned_features(tmp_path: Path) -> None:
    bundle, inst = _make_7pair_bundle()
    asm = PrefixContextAssembler(snapshot_format="v45")

    res1 = asm.assemble_v45_snapshot(
        bundle=bundle,
        institutional_by_symbol=inst,
        deribit_vol={"dvol": 51.2, "rr_25d": 1.7, "term_slope": 0.04},
        alarms_5s=["LIMIT_RUNAWAY:ETHUSDT:ord1:47.5bps"],
        journal_cards=[{"symbol": "ETHUSDT", "side": "LONG", "status": "OPEN", "unrealized_r": 0.8}],
        account_risk_ctx={"equity_vst": 7250.0, "cppi_cushion_pct": 18.5, "core_used_pct": 35.0, "drawdown_pct": 1.5},
        current_seq=1,
        now_ts=1_796_942_400.0,
    )
    res2 = asm.assemble_v45_snapshot(
        bundle=bundle,
        institutional_by_symbol=inst,
        deribit_vol={"dvol": 51.2, "rr_25d": 1.7, "term_slope": 0.04},
        current_seq=2,
        now_ts=1_796_942_700.0,  # same hour bucket -> P1 cache hit / local reconstruct
    )

    p0_tok = estimate_gemini_sp_tokens(res1.p0_static)
    p1_tok = estimate_gemini_sp_tokens(res1.p1_slow)
    p2_tok = estimate_gemini_sp_tokens(res1.p2_dynamic)
    total_tok = p0_tok + p1_tok + p2_tok

    assert p0_tok <= 800
    assert p1_tok <= 750
    assert p2_tok <= 1950
    assert total_tok <= 3500

    # Byte-stable P0 & hourly P1 cache reuse
    assert res1.p0_static == build_p0_v45_constitution()
    assert res1.p0_prefix_hash == res2.p0_prefix_hash
    assert res1.p1_context_hash == res2.p1_context_hash
    assert res2.resync_mode == ResyncMode.LOCAL_RECONSTRUCT

    # Verify pruned ballast is absent and winners/role-lock are present
    combined = res1.p1_slow + "\n" + res1.p2_dynamic
    for forbidden in ("rsi_14", "bb_pct_b", "macd_hist", "vpin_proxy", "imbalance_full", "DELTA_BPS_V1"):
        assert forbidden not in combined
    assert "MACRO_GLOBAL|" in res1.p1_slow
    assert "P1_MAC|BTCUSDT|" in res1.p1_slow
    assert "PAIR_V2|BTCUSDT|" in res1.p2_dynamic
    assert "vz=+0.58" in res1.p2_dynamic
    assert "vr4=1.21" in res1.p2_dynamic
    assert "EX:div=EXIT_CAUTION_ONLY(BEAR)" in res1.p2_dynamic
    assert "ALARMS_5S|LIMIT_RUNAWAY:ETHUSDT:ord1:47.5bps" in res1.p2_dynamic
    assert "JOURNAL_ACTIVE|ETHUSDT:L:OPEN:+0.8R" in res1.p2_dynamic
    assert "ACC_RISK|" in res1.p2_dynamic
    # Without Track-2 L2, walls must honestly report NA
    btc_line = format_pair_v2_wire("BTCUSDT", bundle.contexts_by_symbol["BTCUSDT"], institutional=inst["BTCUSDT"])
    assert "wB=NA,wA=NA" in btc_line
    assert ",cs=" not in btc_line  # |score|=18 < 40 pruned


def test_adaptive_limit_ttl_and_cancel_and_market_gate() -> None:
    # Exact first-passage-time formula checks
    assert compute_adaptive_limit_ttl_minutes(20.0, 10.0) == 12.0
    assert abs(compute_adaptive_limit_ttl_minutes(30.0, 10.0) - 19.78) <= 0.05
    assert compute_adaptive_limit_ttl_minutes(60.0, 10.0) == 25.0  # upper clip
    assert compute_adaptive_limit_ttl_minutes(5.0, 20.0) == 12.0  # lower clip

    # Strict 4-condition CANCEL_AND_MARKET gate
    ok, reason = should_trigger_cancel_and_market(
        runaway_bps=48.0,
        kyle_lambda_z=1.8,
        ofi_aligned=True,
        ev_net_market_bps=18.5,
    )
    assert ok is True
    assert reason == "CANCEL_AND_MARKET_APPROVED"

    ok_vpin, _ = should_trigger_cancel_and_market(
        runaway_bps=46.0,
        kyle_lambda_z=0.5,
        ofi_aligned=True,
        ev_net_market_bps=16.0,
        vpin_tier="HIGH",
    )
    assert ok_vpin is True

    # Each gate failure must block
    assert should_trigger_cancel_and_market(runaway_bps=40.0, kyle_lambda_z=2.0, ofi_aligned=True, ev_net_market_bps=20.0)[0] is False
    assert should_trigger_cancel_and_market(runaway_bps=50.0, kyle_lambda_z=2.0, ofi_aligned=False, ev_net_market_bps=20.0)[0] is False
    assert should_trigger_cancel_and_market(runaway_bps=50.0, kyle_lambda_z=1.0, ofi_aligned=True, ev_net_market_bps=20.0, vpin_tier="LOW")[0] is False
    assert should_trigger_cancel_and_market(runaway_bps=50.0, kyle_lambda_z=2.0, ofi_aligned=True, ev_net_market_bps=10.0)[0] is False


def test_drift_brake_halves_volcore_and_blocks_pyramid() -> None:
    pillars = evaluate_orthogonal_pillars(
        side="LONG",
        tactic="T1_TREND_PULLBACK",
        htf_aligned_override=True,
        orderflow_override=True,
        crowd_override=True,
        ev_math_override=True,
        vol_regime_override=True,
    )
    assert pillars.conviction_tier == "TIER_A"
    cppi = compute_cppi_multiplier(current_pair_equity_vst=1000.0, peak_pair_equity_vst=1000.0)
    env = PairBudgetEnvelope(pair_budget_vst=1000.0)

    normal_plan = compute_core_position_plan(
        symbol="ETHUSDT",
        side="LONG",
        entry_price=2000.0,
        requested_sl_price=1990.0,  # 50 bps
        tp_price=2030.0,
        pillars=pillars,
        cppi=cppi,
        envelope=env,
        preferred_leverage=10,
        drift_alert_active=False,
    )
    drift_plan = compute_core_position_plan(
        symbol="ETHUSDT",
        side="LONG",
        entry_price=2000.0,
        requested_sl_price=1990.0,
        tp_price=2030.0,
        pillars=pillars,
        cppi=cppi,
        envelope=env,
        preferred_leverage=10,
        drift_alert_active=True,
    )
    assert normal_plan.approved is True
    assert drift_plan.approved is True
    assert drift_plan.margin_vst <= env.pair_budget_vst * 0.20 + 1e-6
    assert drift_plan.margin_vst < normal_plan.margin_vst * 0.60

    pyr_blocked = evaluate_pyramid_add(
        symbol="ETHUSDT",
        side="LONG",
        base_entry_price=2000.0,
        base_initial_sl_price=1990.0,
        base_current_sl_price=2003.5,
        base_qty=1.0,
        base_margin_vst=200.0,
        current_mark_price=2010.0,
        add_sl_price=2003.5,
        pillars=pillars,
        cppi=cppi,
        envelope=env,
        drift_alert_active=True,
    )
    assert pyr_blocked.approved is False
    assert pyr_blocked.reject_reason == "DRIFT_ALERT_PYRAMID_BLOCKED"


def test_position_protection_watcher_attaches_kyle_and_adaptive_ttl(monkeypatch: Any) -> None:
    now_ms = int(1_796_942_400_000)
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time", lambda: now_ms / 1000.0)
    monkeypatch.setattr(
        "quantum_edge_core.execution.position_protection.fetch_vst_positions_and_orders",
        lambda *_a, **_kw: {
            "open_positions": [],
            "open_orders": [
                {
                    "id": "ord-runaway-1",
                    "symbol": "ETHUSDT",
                    "type": "LIMIT",
                    "rawType": "LIMIT",
                    "side": "buy",
                    "positionSide": "LONG",
                    "price": 2000.0,
                    "reduceOnly": False,
                    "timestamp": now_ms - 600_000,  # 10 min old (< 7200s hard TTL)
                }
            ],
        },
    )

    watcher = PositionProtectionWatcher(
        exchange_client=object(),
        bridge=SimpleNamespace(submit_decision=lambda *_a, **_kw: None),
        allowed_symbols=["ETHUSDT"],
        dry_run=True,
        limit_runaway_bps=45.0,
        stale_limit_hard_ttl_sec=7200.0,
    )
    watcher._market_data_cache["ETHUSDT"] = {
        "mark_price": 2010.0,  # +50 bps runaway
        "sigma_1m_bps": 10.0,
        "kyle_lambda_z": 2.15,
    }

    res = asyncio.run(watcher.check_once())
    assert any("LIMIT_RUNAWAY:ETHUSDT:ord-runaway-1" in a and "kyle_z=2.15" in a for a in res["actions"])
    esc = watcher.pending_limit_escalations["ord-runaway-1"]
    assert esc["kyle_lambda_z"] == 2.15
    assert esc["runaway_bps"] >= 45.0
    assert 12.0 <= esc["adaptive_review_ttl_min"] <= 25.0


def test_track2_signal_feed_recorder_offline_ram_to_archive(tmp_path: Path) -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "deribit.com" in url:
            return httpx.Response(
                200,
                json={"result": {"data": [[1796942400000, 50.0, 52.0, 49.0, 51.5]]}},
            )
        if "bybit.com" in url and "open-interest" in url:
            return httpx.Response(
                200,
                json={"result": {"list": [{"openInterest": "12345.6", "timestamp": "1796942400000"}]}},
            )
        return httpx.Response(200, json={"price": "60200.5", "result": {"list": [{"lastPrice": "60200.5"}]}})

    transport = httpx.MockTransport(_mock_handler)
    client = PublicSignalFeedClient(transport=transport)
    ram_dir = tmp_path / "ram_buf"
    arch_dir = tmp_path / "archive"

    emitted = {"done": False}

    def _zmq_mock() -> list[dict[str, Any]]:
        if emitted["done"]:
            return []
        emitted["done"] = True
        return [{"channel": "hub_l2", "symbol": "BTCUSDT", "bid": 60200.0, "ask": 60201.0}]

    rec = Track2SignalFeedRecorder(
        symbols=("BTCUSDT",),
        ram_buf_dir=ram_dir,
        archive_dir=arch_dir,
        flush_interval_sec=900.0,
        poll_interval_sec=60.0,
        signal_client=client,
        zmq_message_provider=_zmq_mock,
    )
    summary = asyncio.run(rec.run_async(duration_sec=0.05))
    assert summary["real_trading"] is False
    assert summary["records_ingested"] >= 2
    assert len(summary["flushed_files"]) == 1
    chunk = Path(summary["flushed_files"][0])
    assert chunk.exists()
    lines = [json.loads(ln) for ln in chunk.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["channel"] == "hub_l2" for r in lines)


def test_snapshot_v45_ablation_mock_end_to_end(tmp_path: Path) -> None:
    soak_dir = Path(__file__).resolve().parents[1] / "reports" / "soak_6h"
    cases = load_critic_cases(soak_dir, max_cases=33)
    assert len(cases) == 33

    _, _, leg_tok, v45_tok = build_paired_prompts(cases[0])
    assert leg_tok > 5000
    assert v45_tok <= 3500

    out_dir = tmp_path / "ablation_out"
    rep = asyncio.run(
        run_ablation_async(
            soak_dir=soak_dir,
            out_dir=out_dir,
            max_cases=33,
            mock=True,
        )
    )
    assert rep["real_trading"] is False
    assert rep["v45"]["sp_tokens_avg"] <= 3500.0
    assert rep["v45"]["token_reduction_pct"] >= 50.0
    assert rep["v45"]["false_veto_rate_pct"] <= 12.0
    assert rep["v45"]["true_veto_recall_pct"] == 100.0
    assert (out_dir / "ablation_report.md").exists()
    assert (out_dir / "ablation_report.json").exists()


def test_v45_zero_na_on_realistic_prefetched_bundle_and_real_7d_noise_rate() -> None:
    from quantum_edge_core.contracts.optimization import (
        ForecastBundleV1,
        MarketFeatureSetV1,
        ScenarioEvalV1,
    )
    from quantum_edge_core.market_data.institutional_features import compute_regime_physics
    from tools.run_vst_session import _enrich_bundle_v45_signals

    ctxs = {s: build_synthetic_enriched_context(s) for s in SEVEN_PAIRS}
    feats = {
        s: MarketFeatureSetV1(
            symbol=s,
            oi_current=125000.0,
            oi_delta_1h_pct=1.4,
            oi_delta_4h_pct=2.8,
            oi_series_points=16,
            liqmap_used_real_oi=True,
            beta_to_btc=1.0 if s == "BTCUSDT" else 1.25,
            corr_to_btc=0.88,
            resid_alpha_last_bps=12.0,
            resid_alpha_4h_bps=35.0,
            btc_4h_regime="UP",
            btc_4h_p_down=0.10,
            btc_4h_p_up=0.78,
        )
        for s in SEVEN_PAIRS
    }
    forecasts = {
        s: ForecastBundleV1(
            symbol=s,
            horizon="15m",
            regime_probs={"TREND_UP": 0.82, "RANGE": 0.12, "TREND_DOWN": 0.06},
            regime_maturity="ESTABLISHED",
            regime_entropy=0.45,
            cond_vol_bps=38.0,
            vol_zscore=0.3,
            return_quantiles_bps={"q05": -55.0, "q25": -15.0, "q50": 18.0, "q75": 48.0, "q95": 95.0},
            barrier_probs={"up_first": 0.64, "down_first": 0.24, "timeout": 0.12},
            expected_mfe_bps={"q50": 68.0, "q75": 92.0},
            expected_mae_bps={"q50": 28.0, "q75": 42.0},
        )
        for s in SEVEN_PAIRS
    }
    scenarios = {
        s: SimpleNamespace(
            long_eval=ScenarioEvalV1(
                symbol=s,
                direction="LONG",
                recommended_order_type="LIMIT",
                ev_net_market_bps=12.0,
                ev_net_limit_filled_bps=26.0,
                ev_uncond_limit_bps=21.0,
                best_ev_bps=26.0,
                payoff_ratio=2.1,
                risk_asymmetry=1.8,
                rt_cost_market_bps=12.0,
                rt_cost_limit_bps=4.0,
                passes_ev_floor=True,
                limit_fill_prob=0.80,
            ),
            short_eval=ScenarioEvalV1(
                symbol=s,
                direction="SHORT",
                recommended_order_type="LIMIT",
                ev_net_market_bps=-18.0,
                ev_net_limit_filled_bps=-6.0,
                ev_uncond_limit_bps=-5.0,
                best_ev_bps=-6.0,
                payoff_ratio=0.8,
                risk_asymmetry=0.6,
                rt_cost_market_bps=12.0,
                rt_cost_limit_bps=4.0,
                passes_ev_floor=False,
                limit_fill_prob=0.80,
            ),
        )
        for s in SEVEN_PAIRS
    }
    bundle = SimpleNamespace(
        snapshot_id="snap_realistic_v45",
        contexts_by_symbol=ctxs,
        features_by_symbol=feats,
        scenarios_by_symbol=scenarios,
        market_leader={"btc_4h_closed_ret_bps": 110.0, "btc_4h_live_ret_bps": 55.0, "btc_4h_conflict": False},
        external_advisory={"macro_regime": "RISK_ON", "mcap_change_24h_pct": 2.3, "btc_dominance_pct": 54.0},
        vst_status={
            "balance_vst": {"free": 261600.0, "total": 261600.0, "equity": 261600.0},
            "open_positions": [],
            "open_orders": [],
            "open_orders_count": 0,
        },
    )
    _enrich_bundle_v45_signals(bundle)
    asm = PrefixContextAssembler(snapshot_format="v45")
    res = asm.assemble_v45_snapshot(
        bundle=bundle,
        forecasts_by_symbol=forecasts,
        now_ts=1_796_942_400.0,  # 22:00 UTC -> must be US (never OFF)
    )
    assert "ACC_RISK|eq=261.6k|pair_cap=1000|" in res.p2_dynamic
    for sym in SEVEN_PAIRS:
        line = next(ln for ln in res.p2_dynamic.splitlines() if ln.startswith(f"PAIR_V2|{sym}|"))
        for bad in (
            "b=NA",
            ",s=OFF",
            "hmm=NA",
            "fw=NA",
            "msl=NA",
            "atr=NA",
            "sqz=NA",
            "cus=NA",
            "vz=NA",
            "evL=NA",
            "evS=NA",
            "tb=NA",
        ):
            assert bad not in line, f"Unexpected {bad} in {line}"
        assert "hmm=U.82" in line
        assert "evL=+26,evS=-6" in line
        assert "tb=0.64/0.24" in line

    # Check real 7d 7-pair archive NOISE rate (< 35%) if present locally
    archive_dir = Path(__file__).resolve().parents[1] / "data" / "arena_7d_7pairs"
    if archive_dir.exists():
        import pyarrow.parquet as pq

        noise_cnt = 0
        tot_cnt = 0
        for pq_file in sorted(archive_dir.glob("*_ohlcv_15m.parquet")):
            tbl = pq.read_table(pq_file)
            closes = [float(x) for x in tbl["close"].to_pylist() if x is not None]
            for end in range(120, len(closes), 20):
                reg = compute_regime_physics(closes[end - 120 : end])["regime"]
                tot_cnt += 1
                if reg == "NOISE":
                    noise_cnt += 1
        assert tot_cnt > 0
        assert (noise_cnt / tot_cnt) * 100.0 < 35.0


def test_public_signal_oi_parser_accepts_aliases_and_list_wrapping() -> None:
    assert PublicSignalFeedClient._oi_value({"openInterest": "12.5"}) == "12.5"
    assert PublicSignalFeedClient._oi_value({"open_interest": "8"}) == "8"
    assert PublicSignalFeedClient._oi_value([{"sumOpenInterest": "4"}]) == "4"
    assert PublicSignalFeedClient._oi_value([]) is None


def test_scenario_engine_trend_dn_alignment_and_t5m_wire_budget() -> None:
    """Verify ScenarioEngine never emits falling-knife evL>+15 in TREND_DN and T5M fits <2000 SP tokens."""
    from quantum_edge_core.contracts.optimization import ForecastBundleV1
    from quantum_edge_core.execution.venue_profile import build_venue_profile
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine

    engine = ScenarioEngine(venue=build_venue_profile("BINGX_VST"))
    fc = ForecastBundleV1(
        symbol="ETHUSDT",
        regime_probs={"UP": 0.05, "RANGE": 0.08, "DOWN": 0.87},
        regime_maturity="ESTABLISHED",
        regime_entropy=0.45,
        barrier_probs={"up_first": 0.30, "down_first": 0.48, "neither": 0.22},
        return_quantiles_bps={"q10": -90.0, "q50": -18.0, "q90": 45.0},
        expected_mfe_bps={"q50": 55.0, "q90": 95.0},
        expected_mae_bps={"q50": 65.0, "q90": 110.0},
        cond_vol_bps=40.0,
        vol_zscore=0.5,
    )
    scenarios = engine.evaluate_from_bundle(
        symbol="ETHUSDT",
        forecast=fc,
        live_spread_bps=2.5,
        atr_15m_bps=40.0,
        features={"regime": "TREND_DN", "ker20": 0.52, "vwap_z": -1.5, "resid_alpha_4h_bps": -45.0},
        range_long_edge_bps=80.0,  # would previously cause falling-knife evL>+15
        range_short_edge_bps=0.0,
    )
    assert scenarios.short_eval.best_ev_bps > scenarios.long_eval.best_ev_bps, scenarios
    assert scenarios.long_eval.best_ev_bps <= 15.0, scenarios.long_eval
    assert scenarios.short_eval.best_ev_bps > 0.0, scenarios.short_eval

    # Verify T5M segment appears on PAIR_V2 and 7-pair snapshot stays < 2000 SP tokens
    bars_5m = [
        [1_700_000_000_000 + i * 300_000, 2000.0 - i * 0.5, 2002.0 - i * 0.5, 1997.0 - i * 0.5, 1999.0 - i * 0.5, 120.0 + i]
        for i in range(20)
    ]
    ctx = {
        "market_snapshot": {"last_price": 1989.5, "spread_bps": 2.5},
        "ohlcv_by_tf": {"5m": bars_5m, "15m": bars_5m},
        "orderbook": {"bids": [[1989.0, 12.0], [1988.5, 18.0]], "asks": [[1990.0, 10.0], [1990.5, 10.0]]},
        "microstructure_and_liquidity": {"institutional_features": {"regime": "TREND_DN", "ker20": 0.52, "vwap_z": -1.5}},
    }
    rows = [
        format_pair_v2_wire(sym, ctx, forecast=fc, scenario=scenarios, session="US")
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "LINKUSDT", "AAVEUSDT")
    ]
    for row in rows:
        for tok in ("|T5M:", "vw=", "e9=", "bb=", "sw=", "m5=", "ob=60"):
            assert tok in row, f"Missing {tok} in {row}"
    total_sp = estimate_gemini_sp_tokens("\n".join(rows))
    assert total_sp < 2000, f"7-pair v45_p2_dynamic with T5M exceeded budget: {total_sp}"
