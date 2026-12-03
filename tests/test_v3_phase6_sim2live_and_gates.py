import json
from pathlib import Path

import pytest

from quantum_edge_core.evaluation import SimToLiveCalibrationV3, evaluate_14_gate_acceptance_matrix
from quantum_edge_core.evaluation.acceptance_matrix import synthetic_healthy_profile
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge


@pytest.fixture
def calibration_evidence():
    return dict(
        sim_fill_rate=.70,
        live_fill_rate=.58,
        sim_slippage_bps=2.0,
        live_slippage_bps=7.0,
        sim_expectancy_bps=10.0,
        live_expectancy_bps=2.0,
        live_closed_trades=15,
        foreign_account_positions_seen=0,
        ws_updates_applied=1,
    )


def test_sim_to_live_calibration_pass_and_all_6_failure_injections(calibration_evidence):
    healthy = SimToLiveCalibrationV3(**calibration_evidence).evaluate()
    assert healthy["passed"]
    assert (healthy["fill_delta_pp"], healthy["slip_delta_bps"], healthy["ev_delta_bps"]) == (12.0, 5.0, 8.0)
    failures = [
        ("live_closed_trades", 14, "min_live_trades_ge_15"),
        ("foreign_account_positions_seen", 1, "zero_foreign_account_pollution"),
        ("ws_updates_applied", 0, "live_ws_active"),
        ("live_fill_rate", .57, "fill_rate_drift_le_12pp"),
        ("live_slippage_bps", 8.0, "slippage_drift_le_5bps"),
        ("live_expectancy_bps", 1.0, "expectancy_drift_le_8bps"),
    ]
    assert healthy["checks"] == {check: True for _, _, check in failures}
    for field, value, check in failures:
        result = SimToLiveCalibrationV3(**{**calibration_evidence, field: value}).evaluate()
        assert not result["passed"]
        assert [key for key, passed in result["checks"].items() if not passed] == [check]


def test_14_gate_acceptance_matrix_v3_all_14_single_gate_failure_injections():
    profile = synthetic_healthy_profile().model_copy(update={
        "max_sl_loss_vst": 42.0,
        "risk_cap_breaches_count": 0,
        "real_oi_active": True,
        "cvd_present": True,
        "ws_updates_applied": 1,
        "null_outcome_pnl_count": 0,
        "foreign_account_positions_seen": 0,
        "invalidation_discipline": .85,
        "hansen_spa_p": .01,
        "holm_p": .02,
        "sim_to_live_passed": True,
    })
    healthy = evaluate_14_gate_acceptance_matrix(profile)
    assert healthy.verdict == "GO_FOR_QE13_REAL" and healthy.real_trading_authorized
    assert healthy.total_gates == healthy.passed_count == 14
    assert healthy.failed_gate_ids == []
    assert "StandardizedPageHinkley(lambda_z=7.8)" in healthy.gates[12].threshold

    failures = [
        (1, "weekly_oauth_pct", 36.0),
        (2, "iecu_per_hour", 20_001.0),
        (3, "stage2_cache_hit_rate", .84),
        (4, "cloud_failure_rate", .01),
        (5, "local_p95_sec", 3.51),
        (6, "tick_path_ssd_writes", 1),
        (7, "max_sl_loss_vst", 43.0),
        (7, "risk_cap_breaches_count", 1),
        (8, "chaos_sigkill_and_cloud_outage_passed", False),
        (9, "real_oi_active", False),
        (9, "cvd_present", False),
        (9, "ws_updates_applied", 0),
        (10, "null_outcome_pnl_count", 1),
        (10, "foreign_account_positions_seen", 1),
        (11, "invalidation_discipline", .70),
        (12, "hansen_spa_p", .12),
        (12, "holm_p", .05),
        (12, "sim_to_live_passed", False),
        (13, "unhandled_page_hinkley_alerts", 1),
        (14, "uptime_7d_pct", 99.49),
    ]
    for gate_id, field, value in failures:
        report = evaluate_14_gate_acceptance_matrix(profile.model_copy(update={field: value}))
        assert report.verdict == "NO_GO" and not report.real_trading_authorized, field
        assert report.passed_count == 13 and report.failed_gate_ids == [gate_id], field


def test_hub_bridge_live_feed_health_reports_ws_updates_and_freshness():
    bridge = HubSnapshotBridge()
    assert bridge.get_live_feed_health(now_ts=100) == {
        "ws_updates_applied": 0,
        "symbols_tracked": [],
        "symbols_fresh": [],
        "symbols_stale": [],
        "max_snapshot_age_sec": None,
        "live_ws_active": False,
    }
    bridge.ingest_message("orderbook.BNBUSDT", {"bids": [[599, 2]], "asks": [[601, 3]]}, now_ts=100)
    fresh = bridge.get_live_feed_health(symbols=["BNB-USDT"], now_ts=115)
    assert fresh["live_ws_active"] and fresh["ws_updates_applied"] == 1
    assert fresh["symbols_tracked"] == fresh["symbols_fresh"] == ["BNBUSDT"]
    assert fresh["max_snapshot_age_sec"] == 15.0

    missing = bridge.get_live_feed_health(symbols=["BNBUSDT", "LINKUSDT"], now_ts=115)
    assert not missing["live_ws_active"] and missing["symbols_stale"] == ["LINKUSDT"]
    bridge.ingest_message("orderbook.LINKUSDT", {"bids": [[19, 2]], "asks": [[21, 3]]}, now_ts=116)
    mixed = bridge.get_live_feed_health(now_ts=116)
    assert mixed["live_ws_active"] and mixed["ws_updates_applied"] == 2
    assert mixed["symbols_fresh"] == ["LINKUSDT"] and mixed["symbols_stale"] == ["BNBUSDT"]
    assert mixed["max_snapshot_age_sec"] == 16.0
    assert not bridge.get_live_feed_health(now_ts=132)["live_ws_active"]


def test_systemd_units_v3_keep_real_trading_false_and_risk_25_40_flags():
    unit_dir = Path(__file__).resolve().parents[1] / "deploy" / "systemd"
    names = ("market-hub", "local-llm", "position-guard", "hybrid-orchestrator")
    units = {name: (unit_dir / f"qe-{name}.service").read_text() for name in names}
    for unit in units.values():
        assert {
            "Environment=REAL_TRADING=false", "Environment=QE_VENUE_ID=BINGX_VST",
            "Restart=on-failure", "NoNewPrivileges=true", "PrivateTmp=true",
        }.issubset(unit.splitlines())
        assert any(line.startswith("MemoryMax=") for line in unit.splitlines())
    assert 'Environment="MARKET_DATA_SYMBOLS=BNBUSDT,LINKUSDT,SUIUSDT,BTCUSDT"' in units["market-hub"]
    assert 'Environment="MARKET_DATA_ORDERBOOK_SYMBOLS=BNBUSDT,LINKUSDT,SUIUSDT"' in units["market-hub"]
    assert "WatchdogSec=30s" in units["position-guard"]
    orchestrator = units["hybrid-orchestrator"]
    for flag in (
        "WatchdogSec=30s", "--mode event-driven", "--dry-run", "--transport mock",
        "--trading-style arena_standard", "--min-risk-vst 25.0", "--max-risk-vst 40.0",
        "--max-leverage 50", "--limit-order-ttl-min 20.0", "--fail-on-foreign-positions",
    ):
        assert flag in orchestrator


def test_arena_cli_reports_measured_calibration_separately(tmp_path, capsys, calibration_evidence):
    from tools.run_model_arena import main

    evidence = tmp_path / "calibration.json"
    evidence.write_text(json.dumps({**calibration_evidence, "ws_updates_applied": 0}))
    assert main(["--synthetic", "--verify-acceptance-matrix", "--sim2live-json", str(evidence), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["synthetic_sim_to_live"]["passed"]
    assert not result["sim_to_live"]["passed"]
    assert not result["sim_to_live"]["checks"]["live_ws_active"]
    assert result["synthetic_acceptance_matrix"]["healthy"]["passed_count"] == 14
