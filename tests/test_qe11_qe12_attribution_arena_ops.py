def test_standardized_page_hinkley_monte_carlo_far_and_power():
    import numpy as np
    from quantum_edge_core.evaluation.alpha_attribution import StandardizedPageHinkley

    rng = np.random.default_rng(42)
    null = rng.normal(10, 20, (1000, 40))
    shifted = rng.normal(-14, 20, (1000, 40))
    for threshold in (7, 5):
        def alarm(values):
            return StandardizedPageHinkley(lambda_z=threshold).detect(values)

        far = np.mean([alarm(series).triggered for series in null])
        detections = [alarm(series) for series in shifted]
        power = np.mean([s.triggered for s in detections])
        assert power >= .95
        assert np.median([s.trade_index + 1 for s in detections if s.triggered]) <= 8
        if threshold == 5:
            # The former default exceeds the requested family-wise FAR.
            # Independently verify its measured rate against the reflected path.
            m = np.cumsum(-(null - 10) / 20 - .25, axis=1)
            ph = m - np.minimum.accumulate(np.minimum(m, 0), axis=1)
            assert far == (ph > 5).any(axis=1).mean() == .198
            continue
        assert far <= .07, f"lambda={threshold}, 40-trade FAR={far:.3f}, power={power:.3f}"


def test_page_hinkley_default_three_seeds():
    import numpy as np
    from quantum_edge_core.evaluation import AlphaAttributionEngine, StandardizedPageHinkley

    assert StandardizedPageHinkley().lambda_z == AlphaAttributionEngine().lambda_z == 7.8
    for seed in (42, 1337, 2026):
        rng = np.random.default_rng(seed)
        healthy = [StandardizedPageHinkley().detect(x) for x in rng.normal(10, 20, (1000, 40))]
        shifted = [StandardizedPageHinkley().detect(x) for x in rng.normal(-14, 20, (1000, 40))]
        delays = [signal.trade_index + 1 for signal in shifted if signal.triggered]
        assert sum(signal.triggered for signal in healthy) / len(healthy) <= .07, seed
        assert len(delays) / len(shifted) >= .95, seed
        assert np.median(delays) <= 9, seed


def test_moving_block_bootstrap_noninferiority_pass_and_fail():
    import numpy as np
    from quantum_edge_core.evaluation.alpha_attribution import moving_block_bootstrap_noninferiority

    values = np.repeat(np.random.default_rng(42).normal(.4, 1, 40), 5)
    passing = moving_block_bootstrap_noninferiority(values)
    failing = moving_block_bootstrap_noninferiority(values - 5)
    assert passing["noninferiority_passed"] and not failing["noninferiority_passed"]
    assert abs(passing["ci_lower_95_bps"] - failing["ci_lower_95_bps"] - 5) < 1e-9
    assert moving_block_bootstrap_noninferiority(values) == passing


def test_alpha_attribution_engine_and_hold_quality(tmp_path, monkeypatch):
    import json
    import sqlite3
    from quantum_edge_core.evaluation.alpha_attribution import AlphaAttributionEngine

    stamp = "2026-01-01T00:00:00Z"
    base = dict(symbol="BNBUSDT", side="LONG", entry_price=100, exit_price=101,
                notional_vst=1000, fees_vst=1, funding_vst=.5, slippage_bps=5,
                trigger_source="CUSUM", indicator_tags=["flow", "flow"], ts_utc=stamp)
    first = {**base, "trade_id": "a", "gross_pnl_vst": 12, "htf_status": "ALIGNED"}
    second = {**base, "trade_id": "b", "exit_price": 99, "gross_pnl_vst": -3,
              "htf_status": "COUNTER_TREND_UNSANCTIONED", "ts_utc": "2026-01-01T00:01:00Z"}
    holds = [dict(decision_id=str(i), symbol="BNBUSDT", roundtrip_cost_bps=3,
                  best_future_move_bps=move, ts_utc=stamp) for i, move in enumerate((17, 18))]
    journal, usage, orders = [tmp_path / name for name in ("journal.jsonl", "usage.db", "orders.db")]
    journal.write_text("\n".join(json.dumps(r) for r in [second, first, first, *holds]), encoding="utf-8")
    for path, sql in ((usage, "CREATE TABLE decision_audits(decision_id TEXT)"),
                      (orders, "CREATE TABLE orders(decision_id TEXT)")):
        with sqlite3.connect(path) as db:
            db.execute(sql)
        db.close()
    connect = sqlite3.connect
    def readonly(database, **kwargs):
        assert "mode=ro" in database and kwargs["uri"] is True
        return connect(database, **kwargs)
    monkeypatch.setattr(sqlite3, "connect", readonly)
    engine = AlphaAttributionEngine()
    trades, decisions = engine.load_from_runtime(usage, orders, journal)
    result = engine.evaluate(trades, decisions)
    assert result.total_trades == 2 and result.win_rate == .5
    assert result.net_pnl_vst == 5 and result.net_expectancy_bps == 25
    assert result.profit_factor == 2 and result.max_drawdown_vst == 5
    assert result.hold_quality == .5 and result.unsanctioned_countertrend_count == 1
    assert result.by_symbol["BNBUSDT"]["total_trades"] == 2
    assert result.by_indicator["flow"]["total_trades"] == 2
    assert result.by_trigger["CUSUM"]["net_pnl_vst"] == 5
    assert result.by_htf_status["ALIGNED"]["net_pnl_vst"] == 10



def test_blind_model_arena_4_arms_and_readonly_hermes_loader(tmp_path):
    from quantum_edge_core.evaluation.model_arena import (
        ARMS, CARBON, HERMES, HYBRID, HYDROGEN, BlindModelArena, load_hermes_standalone_readonly,
    )
    from tools.run_model_arena import synthetic_samples

    samples = synthetic_samples()
    archive = tmp_path / "hermes.jsonl"
    assert load_hermes_standalone_readonly(archive) == [] and not archive.exists()
    rows = [s for s in samples if s.arm_id == HERMES]
    archive.write_text("corrupt\n" + "\n".join(s.model_dump_json() for s in rows))
    before = (archive.stat().st_mtime_ns, archive.read_bytes())
    assert load_hermes_standalone_readonly(archive) == rows
    assert before == (archive.stat().st_mtime_ns, archive.read_bytes())
    extra = rows[0].model_copy(update={"window_id": "incomplete", "net_pnl_bps": 1e9})
    report = BlindModelArena().evaluate([*reversed(samples), extra])
    assert report.n_paired == 60 and report.unmatched_windows == 1
    assert set(report.arm_metrics) == set(ARMS)
    assert all(m.n_decisions == 60 for m in report.arm_metrics.values())
    assert report.noninferiority_hybrid_vs_carbon["noninferiority_passed"]
    assert report.noninferiority_hydrogen_vs_carbon["noninferiority_passed"]
    assert report.arm_metrics[HYBRID].est_weekly_oauth_pct <= 35
    assert report.arm_metrics[HYDROGEN].est_direct_api_usd_month < report.arm_metrics[CARBON].est_direct_api_usd_month
    assert report.recommended_24_7_arm == HYBRID
    short = BlindModelArena().evaluate(s for s in samples if s.window_id < "w0009")
    assert short.n_paired == 9 and short.noninferiority_hybrid_vs_carbon is None


def test_cli_eval_attribution_and_run_model_arena_synthetic_exit_zero(tmp_path, capsys):
    import json
    from tools import eval_attribution, run_model_arena

    assert eval_attribution.main(["--synthetic", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)
    target = tmp_path / "arena.md"
    assert run_model_arena.main(["--synthetic", "--verify-acceptance-matrix", "--json", "--out-md", str(target)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] and payload["n_paired"] == 60
    demo = payload["synthetic_acceptance_matrix"]
    assert demo["healthy"]["verdict"] == "GO_FOR_QE13_REAL" and demo["healthy"]["passed_count"] == 14
    assert demo["orphan_order"]["verdict"] == "NO_GO"
    assert "Hybrid vs Carbon" in target.read_text()

from quantum_edge_core.evaluation.acceptance_matrix import (
    evaluate_14_gate_acceptance_matrix, synthetic_healthy_profile,
)


def test_14_gate_acceptance_matrix_requires_all_14_gates_for_go():
    profile = synthetic_healthy_profile()
    evaluate = evaluate_14_gate_acceptance_matrix
    report = evaluate(profile)
    assert report.verdict == "GO_FOR_QE13_REAL" and report.real_trading_authorized
    assert report.total_gates == report.passed_count == 14 and report.failed_gate_ids == []
    violations = [
        ("weekly_oauth_pct", 38), ("iecu_per_hour", 20001), ("stage2_cache_hit_rate", .84),
        ("cloud_failure_rate", .01), ("local_p95_sec", 3.51), ("tick_path_ssd_writes", 1),
        ("orphan_orders", 1), ("chaos_sigkill_and_cloud_outage_passed", False),
        ("aci_coverage_80", .85), ("net_expectancy_bps", 0), ("active_decision_rate", .46),
        ("mbb_ci_lower_95_bps", -2.0), ("unhandled_page_hinkley_alerts", 1), ("ram_leak_detected", True),
    ]
    for number, (key, value) in enumerate(violations, start=1):
        bad = evaluate(profile.model_copy(update={key:value}))
        assert bad.verdict == "NO_GO" and not bad.real_trading_authorized
        assert bad.passed_count == 13 and bad.failed_gate_ids == [number]
    assert evaluate(profile.model_copy(update={"stress_mode":True, "weekly_oauth_pct":45})).real_trading_authorized

def test_sd_notify_af_unix_socket_and_systemd_units_safety_lock(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import socket
    from quantum_edge_core.ops.sd_notify import notify_ready, notify_watchdog, SystemdWatchdogHeartbeat

    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    monkeypatch.setenv("WATCHDOG_USEC", "30000000")
    monkeypatch.delenv("WATCHDOG_PID", raising=False)
    assert not notify_ready()
    assert 0 < SystemdWatchdogHeartbeat().interval_sec < 15
    for addr in [str(tmp_path / "notify"), f"@qe11-notify-{os.getpid()}"]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
            server.bind(addr.replace("@", "\0", 1) if addr.startswith("@") else addr)
            server.settimeout(1)
            monkeypatch.setenv("NOTIFY_SOCKET", addr)
            assert notify_ready() and server.recv(200) == b"READY=1"
            assert notify_watchdog() and server.recv(200) == b"WATCHDOG=1"
    root = Path(__file__).resolve().parents[1] / "deploy/systemd"
    for name, memory, cpu in [("market-hub", "1G", "150%"), ("local-llm", "6G", "200%"),
                              ("position-guard", "512M", "100%"), ("hybrid-orchestrator", "4G", "300%")]:
        lines = (root / f"qe-{name}.service").read_text().splitlines()
        assert {"Restart=on-failure", "Environment=REAL_TRADING=false",
                f"MemoryMax={memory}", f"CPUQuota={cpu}"}.issubset(lines)
        if name in ("position-guard", "hybrid-orchestrator"):
            assert {"Type=notify", "WatchdogSec=30s", "Environment=QE_VENUE_ID=BINGX_VST"}.issubset(lines)
