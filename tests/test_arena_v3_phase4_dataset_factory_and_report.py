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
    assert (export_dir / "tabular_meta_v3.parquet").is_file()
    assert (export_dir / "sft_chatml_v3.jsonl").is_file()
    assert (export_dir / "orpo_pairs_v3.jsonl").is_file()

    # Markdown contains zero N/A
    md_text = Path(rep["md_path"]).read_text(encoding="utf-8")
    assert "N/A" not in md_text
    assert Path(rep["json_path"]).is_file()

