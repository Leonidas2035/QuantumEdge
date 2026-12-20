"""Offline verification suite for Arena v3.0 Phase 4 (AG-08, AG-09, AG-10)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from quantum_edge_core.evaluation.indicator_arena import (
    audit_llm_sample_faithfulness,
    build_llm_dataset_factory_v3,
    compute_sample_uniqueness_weights,
    evaluate_calibrators_on_blind,
    export_tabular_meta_parquet,
)
from quantum_edge_ml.distillation.qlora_pipeline import (
    ORPOTrainingProfile,
    validate_hardware_fit,
)
from tools.run_indicator_arena import (
    ARENA_V3_REPORT_KEYS,
    build_arena_v3_report,
    run_cli_arena_v3,
    write_arena_v3_report_atomic,
)
from tools.run_local_arena import evaluate_arena_v3_blind_gate


def _bruteforce_uniqueness(t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
    t_len = int(np.max(t1)) + 1
    c = np.zeros(t_len, dtype=np.int64)
    for a, b in zip(t0, t1):
        c[a : b + 1] += 1
    out = np.empty(len(t0), dtype=np.float64)
    for i, (a, b) in enumerate(zip(t0, t1)):
        out[i] = float(np.mean(1.0 / c[a : b + 1]))
    return out


def test_ag08_sample_uniqueness_exact_vs_bruteforce_and_speed(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_small = 250
    t0_s = np.sort(rng.integers(0, 600, size=n_small))
    t1_s = t0_s + rng.integers(1, 35, size=n_small)
    y_r_s = rng.normal(0.1, 1.0, size=n_small)

    res_s = compute_sample_uniqueness_weights(t0_s, t1_s, y_r_s, time_decay_floor=0.5)
    u_bf = _bruteforce_uniqueness(t0_s, t1_s)
    max_diff = float(np.max(np.abs(res_s["u_bar"] - u_bf)))
    assert max_diff < 1e-12, f"O(N+T) uniqueness drift {max_diff:.3e}"
    assert abs(float(np.sum(res_s["weights"])) - float(n_small)) < 1e-9
    assert 0.25 <= res_s["bagging_fraction"] <= 0.65

    # Speed test on 10,000 events
    n_big = 10_000
    t0_b = np.sort(rng.integers(0, 20_000, size=n_big))
    t1_b = t0_b + rng.integers(1, 48, size=n_big)
    y_r_b = rng.normal(0.0, 1.0, size=n_big)
    ts = time.perf_counter()
    res_b = compute_sample_uniqueness_weights(t0_b, t1_b, y_r_b)
    elapsed_ms = (time.perf_counter() - ts) * 1000.0
    assert elapsed_ms < 50.0, f"O(N+T) uniqueness too slow on 10k events: {elapsed_ms:.2f} ms"
    assert abs(float(np.sum(res_b["weights"])) - float(n_big)) < 1e-6

    # Export Parquet & Blind-row rejection
    df_dev = pd.DataFrame({"t0_idx": t0_s, "t1_idx": t1_s, "y_net_r": y_r_s, "split": "dev"})
    pq_path = tmp_path / "tabular_meta_v3.parquet"
    manifest = export_tabular_meta_parquet(df_dev, pq_path)
    assert pq_path.is_file()
    assert manifest["n_rows"] == n_small
    assert manifest["blind_rows_exported"] == 0
    assert abs(manifest["weight_sum"] - float(n_small)) < 1e-4

    df_bad = df_dev.copy()
    df_bad.loc[0, "split"] = "blind"
    with pytest.raises(ValueError, match="BLIND_LEAKAGE_DETECTED"):
        export_tabular_meta_parquet(df_bad, tmp_path / "bad.parquet")


def test_ag08_beta_abm_calibration_and_isotonic_guard() -> None:
    rng = np.random.default_rng(42)
    n_oof, n_blind = 1600, 1000

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        latent = rng.normal(0.0, 1.2, size=n)
        p_true = 1.0 / (1.0 + np.exp(-latent))
        y = (rng.uniform(size=n) < p_true).astype(np.int64)
        # Overconfident + shifted raw GBDT probabilities
        raw_logit = 2.6 * latent + 0.55
        s_raw = 1.0 / (1.0 + np.exp(-np.clip(raw_logit, -20.0, 20.0)))
        return s_raw, y

    s_oof, y_oof = _gen(n_oof)
    s_blind, y_blind = _gen(n_blind)

    res = evaluate_calibrators_on_blind(s_oof, y_oof, s_blind, y_blind, n_eff_cal=800.0)
    assert res["selected_calibrator"] == "beta_abm"
    assert res["isotonic_eligible"] is False
    sel = res["selected_blind_metrics"]
    raw = res["blind_metrics"]["raw"]
    assert sel["bss"] > 0.02
    assert sel["logloss"] < sel["base_rate_logloss"]
    assert sel["logloss"] < raw["logloss"]
    assert sel["aece_10"] <= 0.06
    assert res["passes_ag08"] is True


def test_ag09_llm_dataset_factory_and_faithfulness_auditor(tmp_path: Path) -> None:
    cats = ["OPEN_WIN", "CORRECT_HOLD", "VETO_TRAP", "INVALIDATION_EXIT"]
    rows: list[dict[str, object]] = []
    for i in range(400):
        cat = cats[i % 4]
        rows.append(
            {
                "split": "blind" if i < 40 else "dev",
                "category": cat,
                "symbol": "BNBUSDT",
                "regime": "TREND_UP" if cat == "OPEN_WIN" else "RANGE_CHOP",
                "l2_source": "HISTORICAL_PROXY",
                "spread_bps": 4.2,
                "ev_net_bps": 11.5 if cat == "OPEN_WIN" else -2.3,
                "p_meta": 0.68 if cat == "OPEN_WIN" else 0.34,
                "mark_price": 605.25,
                "top3_shap": ["ker20", "vr4", "bns_jump_ratio"],
                "side": "LONG",
            }
        )

    manifest = build_llm_dataset_factory_v3(rows, tmp_path, target_core_size=120, anti_forgetting_ratio=0.20, seed=42)
    assert manifest["blind_rows_filtered"] == 40
    assert manifest["blind_rows_exported"] == 0
    assert 70.0 <= manifest["non_entry_share_pct"] <= 80.0
    assert manifest["numerical_faithfulness_errors"] == 0
    assert manifest["cloud_cost_usd"] == 0.0
    assert manifest["passes_ag09_factory"] is True
    assert Path(manifest["sft_path"]).is_file()
    assert Path(manifest["orpo_path"]).is_file()

    # Corrupted sample checks
    ctx = {"l2_source": "HISTORICAL_PROXY", "spread_bps": 4.2, "ev_net_bps": 11.5, "p_meta": 0.68, "mark_price": 605.25}
    bad_bps = {
        "regime_read": "TREND_UP; spread_bps=9.2",
        "primary_edge": "ev_net_bps=11.5",
        "action": "OPEN_LONG",
        "hold_blocker_code": "NONE",
        "cited_metrics": {"spread_bps": 9.2, "ev_net_bps": 11.5, "p_meta": 0.68, "mark_price": 605.25},
    }
    res_bps = audit_llm_sample_faithfulness(bad_bps, ctx)
    assert res_bps["passed"] is False
    assert any("BPS_DEVIATION" in e for e in res_bps["errors"])

    bad_l2 = {
        "regime_read": "Strong wallB support on orderbook wall",
        "primary_edge": "ev_net_bps=11.5",
        "action": "OPEN_LONG",
        "hold_blocker_code": "NONE",
        "cited_metrics": {"spread_bps": 4.2, "ev_net_bps": 11.5, "p_meta": 0.68, "mark_price": 605.25},
    }
    res_l2 = audit_llm_sample_faithfulness(bad_l2, ctx)
    assert res_l2["passed"] is False
    assert "L2_WALL_HALLUCINATION_UNDER_HISTORICAL_PROXY" in res_l2["errors"]


def test_ag09_qlora_orpo_profile_and_blind_gate() -> None:
    prof_4b = ORPOTrainingProfile()
    fit_4b = validate_hardware_fit(prof_4b, available_vram_gib=8.0)
    assert fit_4b["fits_local_gpu"] is True
    assert fit_4b["requires_cloud_burst"] is False
    assert fit_4b["merge_in_system_ram_bf16"] is True
    assert fit_4b["use_imatrix_q4_k_m"] is True

    fit_8b = validate_hardware_fit(
        ORPOTrainingProfile(base_model_id="unsloth/Ministral-3-8B-Instruct-2512", estimated_vram_gib=11.5),
        available_vram_gib=8.0,
    )
    assert fit_8b["fits_local_gpu"] is False
    assert fit_8b["requires_cloud_burst"] is True

    fit_grpo = validate_hardware_fit(ORPOTrainingProfile(method="GRPO"), available_vram_gib=8.0)
    assert fit_grpo["fits_local_gpu"] is False
    assert fit_grpo["requires_cloud_burst"] is True

    good_cand = {
        "peak_vram_mib": 4450.0,
        "cache_ram_mb": 0,
        "enable_thinking": False,
        "gbnf_valid_pct": 99.8,
        "think_tag_leaks": 0,
        "hallucination_rate_pct": 0.5,
        "false_veto_rate_pct": 8.0,
        "score": 84.5,
    }
    base = {"score": 78.0}
    g_pass = evaluate_arena_v3_blind_gate(good_cand, base, p_holm=0.012)
    assert g_pass["passed"] is True
    assert g_pass["verdict"] == "PROMOTE_CANDIDATE_GGUF"

    for bad_key, bad_val in [
        ("cache_ram_mb", 512),
        ("think_tag_leaks", 1),
        ("peak_vram_mib", 7600.0),
        ("enable_thinking", True),
    ]:
        bad_cand = dict(good_cand, **{bad_key: bad_val})
        g_fail = evaluate_arena_v3_blind_gate(bad_cand, base, p_holm=0.012)
        assert g_fail["passed"] is False
        assert g_fail["verdict"] == "REJECT_CANDIDATE_GGUF"


def test_ag10_8block_report_and_sla(tmp_path: Path) -> None:
    report = build_arena_v3_report(
        meta_and_provenance={"source_dataset_dir": "data/arena_v3", "symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"]},
        execution_audit={"passes_ag04": True, "simulator": "QUEUE_2TICK_CONSERV"},
        feature_5role_scorecard=[{"feature_name": "ker20", "verdict": "KEEP_CORE"}],
        orthogonal_clustering={"passes_ag05": True, "max_vif": 2.1},
        strategy_firewall={"verdict": "QUALIFIED_WINNER", "pbo": 0.08, "spa_p": 0.01, "n_eff": 4.2},
        regime_stability_and_xrp={"passes_ag07": True, "classification": "UNIVERSAL"},
        dataset_factory_manifest={
            "passes_ag08": True,
            "passes_ag09": True,
            "selected_calibrator": "beta_abm",
            "non_entry_share_pct": 75.0,
            "numerical_faithfulness_errors": 0,
            "blind_rows_exported": 0,
        },
        runtime_sec=12.4,
        shm_peak_mb=48.2,
        intermediate_ssd_writes=0,
    )
    assert tuple(report.keys()) == ARENA_V3_REPORT_KEYS
    assert report["acceptance_gates"]["ARENA_V3_VERDICT"] == "PASS_ALL_10_GATES"
    assert report["acceptance_gates"]["passed_count"] == 10
    assert set(report["acceptance_gates"]["gates"].keys()) == {f"AG-{i:02d}" for i in range(1, 11)}

    written = write_arena_v3_report_atomic(report, tmp_path)
    assert written["json_path"].name == "Indicator_Arena_v3_Report.json"
    assert written["md_path"].name == "Indicator_Arena_v3_Report.md"
    loaded = json.loads(written["json_path"].read_text(encoding="utf-8"))
    assert tuple(loaded.keys()) == ARENA_V3_REPORT_KEYS
    assert "PASS_ALL_10_GATES" in written["md_path"].read_text(encoding="utf-8")

    # Verify blocked verdict if SLA fails
    blocked = build_arena_v3_report(
        meta_and_provenance={},
        execution_audit={"passes_ag04": True},
        feature_5role_scorecard=[],
        orthogonal_clustering={"passes_ag05": True},
        strategy_firewall={"verdict": "QUALIFIED_WINNER"},
        regime_stability_and_xrp={"passes_ag07": True},
        dataset_factory_manifest={"passes_ag08": True, "passes_ag09": True},
        runtime_sec=350.0,
        shm_peak_mb=100.0,
        intermediate_ssd_writes=0,
    )
    assert blocked["acceptance_gates"]["ARENA_V3_VERDICT"] == "BLOCKED_FAILED_GATES"
    assert "AG-10" in blocked["acceptance_gates"]["failed_gates"]


def test_e2e_cli_arena_v3_no_na_and_real_metrics(tmp_path: Path) -> None:
    from tests.test_arena_v3_zero_lookahead import _build_synthetic_archive

    ds_dir = tmp_path / "synthetic_arena_v3"
    out_dir = tmp_path / "out_report"
    scratch_dir = tmp_path / "ram_scratch"
    export_dir = tmp_path / "dataset_factory"
    _build_synthetic_archive(ds_dir, days=4)

    rep = run_cli_arena_v3(
        source_dataset_dir=ds_dir,
        out_dir=out_dir,
        scratch_dir=scratch_dir,
        export_datasets_dir=export_dir,
        step_minutes=15,
    )

    # All 8 canonical blocks present
    for key in ARENA_V3_REPORT_KEYS:
        assert key in rep

    # Strategy firewall has real numeric metrics (zero N/A)
    fw = rep["strategy_firewall"]
    assert isinstance(fw["pbo"], float)
    assert isinstance(fw["spa_p"], float)
    assert isinstance(fw["n_eff"], float)
    assert fw["n_strategies"] >= 10
    assert fw["verdict"] in ("QUALIFIED_WINNER", "NO_QUALIFIED_WINNER")
    assert isinstance(fw["best_strategy"]["dsr"], float)

    # Regime stability + 15d Blind + isolated XRP DynDCA
    reg = rep["regime_stability_and_xrp"]
    assert isinstance(reg["dev_stability"]["min_lowo_pf"], float)
    assert isinstance(reg["blind_holdout"]["blind_mainnet_ev_unc_bps"], float)
    assert isinstance(reg["blind_holdout"]["blind_pf"], float)
    assert reg["xrp_dyndca_gate"]["symbol"] == "XRPUSDT"

    # Dataset Factory (AG-08 + AG-09) real numeric metrics & files
    ds = rep["dataset_factory_manifest"]
    cal = ds["calibration"]
    sel_m = cal["selected_blind_metrics"]
    assert cal["selected_calibrator"] in ("beta_abm", "isotonic")
    assert isinstance(sel_m["bss"], float)
    assert isinstance(sel_m["logloss"], float)
    assert isinstance(sel_m["aece_10"], float)
    assert 70.0 <= float(ds["non_entry_share_pct"]) <= 80.0
    assert ds["numerical_faithfulness_errors"] == 0
    assert ds["blind_rows_exported"] == 0
    assert ds["local_llm_blind_gate"] == "PENDING_ORPO_TRAINING"
    assert rep["acceptance_gates"]["gates"]["AG-09"] is False
    assert ds["tabular_manifest"]["mean_concurrency"] != 3.0
    assert isinstance(rep["execution_audit"]["by_venue"]["BINGX_MAINNET"]["as_gap_15m_bps"], float)
    assert (export_dir / "tabular_meta_v3.parquet").is_file()
    assert (export_dir / "sft_chatml_v3.jsonl").is_file()
    assert (export_dir / "orpo_pairs_v3.jsonl").is_file()

    # Markdown contains zero N/A
    md_text = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "N/A" not in md_text
    assert Path(rep["json_path"]).is_file()


def test_batch_queue_2tick_matches_single_order_exact() -> None:
    from quantum_edge_core.evaluation.model_arena import (
        DualVenueExecutionSimulator,
        SimulatedOrderInputV3,
        simulate_queue_2tick_conserv_batch,
        summarize_queue_2tick_batch,
    )
    from quantum_edge_core.execution.venue_profile import build_venue_profile

    sim = DualVenueExecutionSimulator()
    venue = build_venue_profile("BINGX_MAINNET")
    spec = venue.get_spec("BNBUSDT")
    tick = float(spec.tick_size)
    spread = float(spec.typical_spread_bps)

    # 300 1m bars with clear dip (fill), funding boundary, and rally/drop scenarios
    n_bars = 300
    t_base = 1_760_000_000_000
    ts = t_base + np.arange(n_bars, dtype=np.int64) * 60_000
    close = np.full(n_bars, 600.0, dtype=np.float64)
    high = np.full(n_bars, 600.5, dtype=np.float64)
    low = np.full(n_bars, 599.5, dtype=np.float64)
    vol = np.full(n_bars, 100.0, dtype=np.float64)
    # Event 0 (start=0, LONG limit=599.0): dips to 598.8 at bar 2 (2-tick fill), hits TP=605.0 at bar 10
    low[2] = 598.8
    close[10:85] = 605.0
    high[10:85] = 605.5
    low[10:85] = 604.5
    # Event 1 (start=40, LONG limit=590.0): never fills (stays ~605) -> unfilled!
    # Event 2 (start=80, LONG limit=604.0): dips to 603.8 at bar 82 (fill), SL=600.0 & TP=608.0 TIE at bar 85 -> SL wins!
    low[82] = 603.8
    close[85:] = 601.0
    high[85:] = 601.5
    low[85:] = 600.5
    low[85] = 599.5
    high[85] = 609.0

    m_high = high.copy()
    m_low = low.copy()
    med_vol = np.full(n_bars, 100.0, dtype=np.float64)
    f_ts = np.array([ts[5]], dtype=np.int64)
    f_rt = np.array([0.0001], dtype=np.float64)

    orders = [
        SimulatedOrderInputV3(
            order_id="o0", window_id="w0", symbol="BNBUSDT", side="LONG", order_type="LIMIT",
            limit_price=599.0, sl_price=595.0, tp_price=605.0, margin_vst=200.0, leverage=10,
            risk_budget_vst=32.5, t0_ms=int(ts[0]), ttl_minutes=20,
        ),
        SimulatedOrderInputV3(
            order_id="o1", window_id="w1", symbol="BNBUSDT", side="LONG", order_type="LIMIT",
            limit_price=590.0, sl_price=585.0, tp_price=600.0, margin_vst=200.0, leverage=10,
            risk_budget_vst=32.5, t0_ms=int(ts[40]), ttl_minutes=20,
        ),
        SimulatedOrderInputV3(
            order_id="o2", window_id="w2", symbol="BNBUSDT", side="LONG", order_type="LIMIT",
            limit_price=604.0, sl_price=600.0, tp_price=608.0, margin_vst=200.0, leverage=10,
            risk_budget_vst=32.5, t0_ms=int(ts[80]), ttl_minutes=20,
        ),
    ]
    starts = np.array([0, 40, 80], dtype=np.int64)

    single_outs = []
    for o, s_i in zip(orders, starts):
        bars = [
            {"ts": int(ts[k]), "open": float(close[k]), "high": float(high[k]), "low": float(low[k]),
             "close": float(close[k]), "volume": float(vol[k]), "mark_high": float(m_high[k]), "mark_low": float(m_low[k])}
            for k in range(int(s_i), n_bars)
        ]
        single_outs.append(
            sim.simulate_queue_2tick_conserv(
                o, bars, [(int(f_ts[0]), float(f_rt[0]))],
                venue_mode="BINGX_MAINNET", median_60m_vol_1m=100.0, t_max_minutes=240,
            )
        )
    single_sum = summarize_queue_2tick_batch(single_outs)

    qtys = np.array([venue.quantize_qty("BNBUSDT", o.margin_vst * o.leverage / o.limit_price) for o in orders], dtype=np.float64)
    liqs = np.array([
        venue.calc_isolated_liquidation("BNBUSDT", o.side, o.limit_price, o.leverage, isolated_margin_vst=o.margin_vst, qty=q)[0]
        for o, q in zip(orders, qtys)
    ], dtype=np.float64)

    batch = simulate_queue_2tick_conserv_batch(
        ts_1m=ts, high_1m=high, low_1m=low, close_1m=close, vol_1m=vol,
        mark_high_1m=m_high, mark_low_1m=m_low, funding_ts=f_ts, funding_rate=f_rt,
        median_60m_vol_1m=med_vol, start_idx_1m=starts,
        t0_ms=np.array([o.t0_ms for o in orders], dtype=np.int64),
        sides=np.array([1, 1, 1], dtype=np.int8),
        limit_prices=np.array([o.limit_price for o in orders], dtype=np.float64),
        sl_prices=np.array([o.sl_price for o in orders], dtype=np.float64),
        tp_prices=np.array([o.tp_price for o in orders], dtype=np.float64),
        qtys=qtys, margins_vst=np.array([o.margin_vst for o in orders], dtype=np.float64),
        liq_prices=liqs, risk_budgets_vst=np.array([o.risk_budget_vst for o in orders], dtype=np.float64),
        tick_size=tick, spread_bps=spread, k_vol=0.10, ttl_minutes=20, t_max_minutes=240,
    )

    for idx, so in enumerate(single_outs):
        assert bool(batch["filled"][idx]) is bool(so["filled"])
        assert abs(float(batch["net_pnl_bps"][idx]) - float(so["net_pnl_bps"])) < 1e-3
        assert abs(float(batch["ev_15m_bps"][idx]) - float(so["ev_15m_bps"])) < 1e-3
        assert int(batch["sl_tp_tie"][idx]) == int(so["sl_tp_ties"])
    assert batch["summary"]["as_gap_15m_bps"] == single_sum["as_gap_15m_bps"]
    assert batch["summary"]["ev_unc_bps"] == single_sum["ev_unc_bps"]
    assert batch["summary"]["sl_tp_ties"] == 1
    assert batch["t1_ms"][1] == int(ts[40]) + 20 * 60_000


def test_real_xrp_dyndca_grid_1m_no_hardcoded_stub() -> None:
    from quantum_edge_core.evaluation.model_arena import simulate_xrp_dyndca_grid_1m

    n = 3000
    ts = 1_760_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    # First half: oscillating RANGE_CHOP; second half: sharp TREND_DOWN dump
    t = np.arange(n, dtype=np.float64)
    c = np.where(t < 1500, 0.80 + 0.006 * np.sin(t * 0.15), 0.80 - 0.00012 * (t - 1500))
    h = c + 0.003
    l = c - 0.003
    regs = np.where(t < 1500, "RANGE_CHOP", "TREND_DOWN")

    res = simulate_xrp_dyndca_grid_1m(ts, h, l, c, regs, cycle_bars=750)
    assert res["available"] is True
    assert res["n_cycles"] >= 3
    # Gated grid must strictly retain RANGE_CHOP turnover and reduce TREND_DOWN drawdown
    assert res["range_chop_revenue_retention_pct"] >= 99.0
    assert res["trend_shock_dd_change_pct"] < 0.0
    # Must NOT be the deleted hardcoded -45.0% / 92.0% stub values
    assert res["range_chop_revenue_retention_pct"] != 92.0
    assert res["trend_shock_dd_change_pct"] != -45.0


def test_strict_ag05_empty_and_no_proxy_or_ic_sign_leak() -> None:
    from quantum_edge_core.evaluation.indicator_arena import run_orthogonal_feature_selection

    rng = np.random.default_rng(7)
    n = 240
    df_noise = pd.DataFrame({f"n{i}": rng.normal(size=n) for i in range(6)})
    y_noise = rng.integers(0, 2, size=n)
    t0 = np.arange(n, dtype=np.int64) * 900_000
    t1 = t0 + 900_000
    res = run_orthogonal_feature_selection(df_noise, y_noise, t0, t1, random_state=42)
    if len(res["selected_features"]) < 2:
        assert res["passes_ag05"] is False
        assert res["failure_reason"] is not None

    # Verify zero _strat_ret proxy and zero full-Dev ic_sign leak in run_indicator_arena.py
    src = Path("tools/run_indicator_arena.py").read_text(encoding="utf-8")
    assert "def _strat_ret(" not in src
    assert "ic_sign =" not in src


def test_v31_tail_slippage_zero_breaches_and_xrp_gate_v2_midcycle() -> None:
    from quantum_edge_core.evaluation.model_arena import (
        build_passive_brackets_and_sizing,
        simulate_queue_2tick_conserv_batch,
        simulate_xrp_dyndca_grid_1m,
    )
    from quantum_edge_core.execution.venue_profile import build_venue_profile

    venue = build_venue_profile("BINGX_MAINNET")
    spec = venue.get_spec("BNBUSDT")
    br = build_passive_brackets_and_sizing(
        venue, "BNBUSDT", 600.0, atr_bps=40.0, side="LONG",
        passive_offset_bps=2.0, tp_mult=2.0, k_atr=1.25,
        risk_budget_vst=32.5, max_risk_ceiling_vst=42.0, k_vol_est=0.20,
    )
    # Inject a massive 520 bps (5.2%) 1m flash-crash wick hitting SL under STRESS k_vol=0.20
    n_bars = 40
    ts = 1_760_000_000_000 + np.arange(n_bars, dtype=np.int64) * 60_000
    close = np.full(n_bars, 600.0, dtype=np.float64)
    high = np.full(n_bars, 601.0, dtype=np.float64)
    low = np.full(n_bars, 599.0, dtype=np.float64)
    vol = np.full(n_bars, 200.0, dtype=np.float64)
    low[1] = float(br["limit_price"]) - 1.0  # 2-tick fill
    low[5] = 570.0  # 520 bps flash wick hitting SL
    high[5] = 601.2
    close[5:] = 585.0

    batch = simulate_queue_2tick_conserv_batch(
        ts_1m=ts, high_1m=high, low_1m=low, close_1m=close, vol_1m=vol,
        mark_high_1m=high, mark_low_1m=low,
        funding_ts=np.empty(0, dtype=np.int64), funding_rate=np.empty(0, dtype=np.float64),
        median_60m_vol_1m=vol, start_idx_1m=np.array([0], dtype=np.int64),
        t0_ms=np.array([ts[0]], dtype=np.int64), sides=np.array([1], dtype=np.int8),
        limit_prices=np.array([br["limit_price"]], dtype=np.float64),
        sl_prices=np.array([br["sl_price"]], dtype=np.float64),
        tp_prices=np.array([br["tp_price"]], dtype=np.float64),
        qtys=np.array([br["qty"]], dtype=np.float64),
        margins_vst=np.array([br["margin_vst"]], dtype=np.float64),
        liq_prices=np.array([br["liq_price"]], dtype=np.float64),
        risk_budgets_vst=np.array([32.5], dtype=np.float64),
        tick_size=float(spec.tick_size), spread_bps=6.0, k_vol=0.20,
    )
    assert bool(batch["filled"][0]) is True
    assert batch["summary"]["risk_cap_breaches"] == 0

    # XRP Gate v2: mid-cycle TREND_DOWN flicker inside RANGE_CHOP must NOT freeze open legs
    n_x = 2400
    tx = np.arange(n_x, dtype=np.float64)
    cx = np.where(tx < 1200, 0.80 + 0.008 * np.sin(tx * 0.12), 0.80 - 0.00018 * (tx - 1200))
    hx = cx + 0.003
    lx = cx - 0.003
    regs_x = np.where(tx < 1200, "RANGE_CHOP", "TREND_DOWN")
    # Inject brief TREND_DOWN flickers inside the RANGE_CHOP half while L1 is open
    regs_x[100:140] = "TREND_DOWN"
    regs_x[500:540] = "TREND_DOWN"
    xrp_res = simulate_xrp_dyndca_grid_1m(
        1_760_000_000_000 + np.arange(n_x, dtype=np.int64) * 60_000,
        hx, lx, cx, regs_x, cycle_bars=600,
    )
    assert xrp_res["passes_gate"] is True
    assert xrp_res["range_chop_revenue_retention_pct"] >= 80.0
    assert xrp_res["trend_shock_dd_change_pct"] < 0.0
    assert "base_net_pnl_vst" in xrp_res and "gated_net_pnl_vst" in xrp_res


def test_v31_1h_causality_and_offset_sweep(tmp_path: Path) -> None:
    from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore
    from tests.test_arena_v3_zero_lookahead import ONE_DAY_MS, _build_synthetic_archive
    from tools.run_indicator_arena import _build_v3_event_panel

    d_base = tmp_path / "ds_base"
    d_shock = tmp_path / "ds_shock"
    meta = _build_synthetic_archive(d_base, days=7)
    shock_ms = int(meta["eval_start_ms"]) + 5 * ONE_DAY_MS
    _build_synthetic_archive(d_shock, days=7, mutate_after_ms=shock_ms)

    s_base = CausalArenaDatasetStore(d_base)
    s_shock = CausalArenaDatasetStore(d_shock)
    p_base, fcols, eff_tf = _build_v3_event_panel(
        s_base, core_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"], timeframe="1h", sampling_mode="calendar"
    )
    p_shock, _, _ = _build_v3_event_panel(
        s_shock, core_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"], timeframe="1h", sampling_mode="calendar"
    )
    assert eff_tf == "1h"
    pre_b = p_base[p_base["t0_ms"] <= shock_ms].reset_index(drop=True)
    pre_s = p_shock[p_shock["t0_ms"] <= shock_ms].reset_index(drop=True)
    max_diff = float(np.max(np.abs(pre_b[fcols].to_numpy() - pre_s[fcols].to_numpy())))
    assert max_diff == 0.0, f"1h lookahead leak: {max_diff:.3e}"

    rep = run_cli_arena_v3(
        source_dataset_dir=d_base,
        out_dir=tmp_path / "out_1h",
        scratch_dir=tmp_path / "scratch_1h",
        export_datasets_dir=tmp_path / "exp_1h",
        timeframe="1h",
        passive_offset_bps=2.0,
        sampling_mode="calendar",
    )
    sweep = rep["execution_audit"]["offset_sweep"]
    assert set(sweep.keys()) == {"LIMIT_0.0bps", "LIMIT_2.0bps", "LIMIT_6.0bps", "MARKET"}
    assert rep["execution_audit"]["passes_ag04"] is True


def test_v32_non_overlapping_lock_s12_filter_and_blind_table(tmp_path: Path) -> None:
    from quantum_edge_core.evaluation.model_arena import apply_non_overlapping_symbol_lock
    from tests.test_arena_v3_zero_lookahead import _build_synthetic_archive

    # 1. Unit test: apply_non_overlapping_symbol_lock (1-pos/sym chronological lock, concurrent across symbols)
    t0 = 1_760_000_000_000
    df_ev = pd.DataFrame(
        [
            {"symbol": "BNBUSDT", "t0_ms": t0, "t1_ms": t0 + 3_600_000},            # keep (BNB busy until +60m)
            {"symbol": "BNBUSDT", "t0_ms": t0 + 1_800_000, "t1_ms": t0 + 5_400_000},  # drop (overlaps BNB)
            {"symbol": "LINKUSDT", "t0_ms": t0 + 1_800_000, "t1_ms": t0 + 5_400_000}, # keep (different symbol)
            {"symbol": "BNBUSDT", "t0_ms": t0 + 3_600_000, "t1_ms": t0 + 7_200_000},  # keep (t0 == prev t1)
            {"symbol": "LINKUSDT", "t0_ms": t0 + 3_000_000, "t1_ms": t0 + 6_000_000}, # drop (overlaps LINK)
        ]
    )
    locked = apply_non_overlapping_symbol_lock(df_ev, np.ones(len(df_ev), dtype=bool))
    assert locked.tolist() == [True, False, True, True, False]

    # Verify strict zero-overlap invariant per symbol
    kept = df_ev[locked].sort_values(["symbol", "t0_ms"])
    for _, grp in kept.groupby("symbol"):
        t0s = grp["t0_ms"].to_numpy()
        t1s = grp["t1_ms"].to_numpy()
        if len(t0s) > 1:
            assert np.all(t0s[1:] >= t1s[:-1])

    # 2. E2E Arena v3.2 verification on 7-day synthetic archive
    ds_dir = tmp_path / "ds_v32"
    _build_synthetic_archive(ds_dir, days=7)
    rep = run_cli_arena_v3(
        source_dataset_dir=ds_dir,
        out_dir=tmp_path / "out_v32",
        scratch_dir=tmp_path / "scratch_v32",
        export_datasets_dir=tmp_path / "exp_v32",
        timeframe="15m",
        passive_offset_bps=0.0,
        sampling_mode="calendar",
    )

    fw = rep["strategy_firewall"]
    assert 25.0 <= float(fw["s12_active_share_pct"]) <= 75.0
    assert isinstance(float(fw["s12_threshold"]), float)

    # Micro-sample exclusion tag consistency
    min_ev = int(fw["min_events_for_firewall"])
    by_name = fw["strategy_execution_stats"]
    assert "S11b_asym_btc_vol_veto_2_5R" in by_name
    assert "S12_meta_lgbm_beta_gated" in by_name
    assert by_name["S12_meta_lgbm_beta_gated"]["n_raw_events"] < by_name["S10_vol_veto_cluster6_2_0R"]["n_raw_events"]
    for sname, st in by_name.items():
        if int(st["n_trades"]) < min_ev:
            assert st["firewall_status"] == "LOW_SAMPLE_EXCLUDED_FROM_FIREWALL"
        else:
            assert st["firewall_status"] == "ELIGIBLE"

    # Dev stability reports raw stacked vs portfolio-locked MaxDD + isolated xrp_track_status
    reg = rep["regime_stability_and_xrp"]
    assert isinstance(float(reg["raw_stacked_max_dd_r"]), float)
    assert isinstance(float(reg["portfolio_locked_max_dd_r"]), float)
    assert float(reg["raw_stacked_max_dd_r"]) <= 0.0
    assert float(reg["portfolio_locked_max_dd_r"]) <= 0.0
    assert reg["xrp_track_status"] in ("PASS", "FAIL")

    # Locked Blind Holdout multi-strategy table present with S11/S11b/S12 visibility
    btable = reg["blind_holdout_table"]
    assert isinstance(btable, list) and len(btable) >= 1
    md_text = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "Locked Blind Holdout — Top Mass Strategies (1-Pos/Symbol Lock)" in md_text


def test_v33_4h_off_ohlcv_e2e_arena_zero_breaches_and_no_na(tmp_path: Path) -> None:
    import httpx
    from tests.test_arena_v3_zero_lookahead import ONE_DAY_MS, _build_synthetic_archive
    from tools.download_arena_dataset import augment_off_ohlcv_archive

    ds_dir = tmp_path / "ds_v33_4h"
    base_man = _build_synthetic_archive(ds_dir, days=10)
    eval_start = int(base_man["eval_start_ms"])
    eval_end = int(base_man["eval_end_ms"])
    start_1h = eval_start - 14 * ONE_DAY_MS
    n_hrs = int((eval_end - start_1h) // 3_600_000)

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.bybit.com/v5/market/kline" in url:
            sym = request.url.params.get("symbol", "BTCUSDT")
            base_px = 50_000.0 if sym == "BTCUSDT" else 140.0
            rows = [
                [
                    str(eval_end - (k + 1) * 3_600_000),
                    str(base_px),
                    str(base_px * 1.005),
                    str(base_px * 0.995),
                    str(base_px * (1.0 + 0.002 * np.sin(k * 0.25))),
                    "120.0",
                ]
                for k in range(min(n_hrs, 600))
            ]
            return httpx.Response(200, json={"result": {"list": rows}})
        if "deribit.com/api/v2/public/get_volatility_index_data" in url:
            s_t = int(request.url.params["start_timestamp"])
            e_t = int(request.url.params["end_timestamp"])
            ts_list = list(range((s_t // 3_600_000) * 3_600_000, e_t, 3_600_000))
            data = [[t, 52.0, 54.0, 50.0, 52.0 + 3.0 * np.sin(i * 0.15)] for i, t in enumerate(ts_list)]
            return httpx.Response(200, json={"result": {"data": data}})
        if "api.bybit.com/v5/market/account-ratio" in url:
            rows = [
                {
                    "timestamp": str(eval_end - (k + 1) * 3_600_000),
                    "buyRatio": str(0.50 + 0.08 * np.sin(k * 0.2)),
                    "sellRatio": str(0.50 - 0.08 * np.sin(k * 0.2)),
                }
                for k in range(min(n_hrs, 600))
            ]
            return httpx.Response(200, json={"result": {"list": rows}})
        return httpx.Response(404, json={})

    augment_off_ohlcv_archive(ds_dir, warmup_days=14, transport=httpx.MockTransport(_mock_handler), sleep_sec=0.0)

    rep = run_cli_arena_v3(
        source_dataset_dir=ds_dir,
        out_dir=tmp_path / "out_v33_4h",
        scratch_dir=tmp_path / "scratch_v33_4h",
        export_datasets_dir=tmp_path / "exp_v33_4h",
        timeframe="4h",
        passive_offset_bps=0.0,
        sampling_mode="calendar",
        factor_mode="off_ohlcv",
    )
    assert rep["meta_and_provenance"]["timeframe"] == "4h"
    assert rep["meta_and_provenance"]["factor_mode"] == "off_ohlcv"
    assert rep["meta_and_provenance"]["has_off_ohlcv"] is True
    assert rep["execution_audit"]["passes_ag04"] is True

    fw = rep["strategy_firewall"]
    by_name = fw["strategy_execution_stats"]
    assert "S01_spot_led_momentum_2_0R" in by_name
    assert "S03_funding_momentum_2_0R" in by_name
    assert "S04_oi_trend_confirm_2_0R" in by_name
    assert "S09_mom_no_long_in_trend_dn" in by_name
    assert "S10_mom_pullback_ladder_3step" in by_name
    assert "S11_mom_profit_pyramid_2step" in by_name
    assert "S12_meta_lgbm_off_ohlcv_beta" in by_name
    assert 25.0 <= float(fw["s12_active_share_pct"]) <= 75.0

    # Verify Entry Sizing & Ladder Ablation Table in JSON and Markdown
    sizing_ab = rep["execution_audit"]["sizing_ablation"]
    assert set(sizing_ab.keys()) == {
        "SINGLE_LIMIT_0.0bps",
        "PULLBACK_LADDER_3STEP",
        "PROFIT_PYRAMID_2STEP",
        "SINGLE_MARKET",
    }
    assert sizing_ab["PULLBACK_LADDER_3STEP"]["risk_cap_breaches"] == 0
    assert sizing_ab["PROFIT_PYRAMID_2STEP"]["risk_cap_breaches"] == 0

    md_text = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "N/A" not in md_text
    assert "Entry Sizing & Ladder Ablation" in md_text
    assert "S12_meta_lgbm_off_ohlcv_beta" in md_text

    # Causality check: +40% future shock after day 7 leaves expanded S01 & TREND_DOWN LONG-veto 0.00e+00 identical
    from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore
    from tools.run_indicator_arena import _build_v3_event_panel

    shock_ms = eval_start + 7 * ONE_DAY_MS
    ds_shock = tmp_path / "ds_v33_4h_shock"
    _build_synthetic_archive(ds_shock, days=10, mutate_after_ms=shock_ms)
    augment_off_ohlcv_archive(ds_shock, warmup_days=14, transport=httpx.MockTransport(_mock_handler), sleep_sec=0.0)
    st_a = CausalArenaDatasetStore(ds_dir)
    st_b = CausalArenaDatasetStore(ds_shock)
    p_a, _, _ = _build_v3_event_panel(
        st_a, core_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"], timeframe="4h", sampling_mode="calendar", factor_mode="off_ohlcv"
    )
    p_b, _, _ = _build_v3_event_panel(
        st_b, core_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"], timeframe="4h", sampling_mode="calendar", factor_mode="off_ohlcv"
    )
    pre_a = p_a[p_a["t0_ms"] <= shock_ms].reset_index(drop=True)
    pre_b = p_b[p_b["t0_ms"] <= shock_ms].reset_index(drop=True)
    assert pre_a["trig_spot_led"].tolist() == pre_b["trig_spot_led"].tolist()
    assert pre_a["primary_side"].tolist() == pre_b["primary_side"].tolist()
    assert pre_a["regime"].tolist() == pre_b["regime"].tolist()





