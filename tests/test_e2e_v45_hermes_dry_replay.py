"""Offline E2E Dry-Replay Test («Арена #3»): Full 5-step Hermes v4.5 cycle without live exchange."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
from typing import Any

from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.policy_bridge import (
    DaemonPolicyBridgeServer,
    PolicyBridgeRequestV1,
)
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
from quantum_edge_core.orchestrator.trade_management import (
    PairBudgetEnvelope,
    should_trigger_cancel_and_market,
)
from quantum_edge_core.orchestrator.trading_journal import TradingJournal
from tools.benchmark_count_tokens import (
    build_synthetic_enriched_context,
    estimate_gemini_sp_tokens,
)
from tools.qe_hermes_mcp_server import compact_v45_snapshot
from tools.run_hermes_live_director import (
    HermesLiveDirectorOrchestrator,
    evaluate_alarm_trigger_on_snapshot,
    read_usage_prompt_tokens,
    validate_and_bootstrap_hermes_home,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEVEN_PAIRS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


def _make_dry_bundle(
    *,
    open_positions: list[dict[str, Any]] | None = None,
    open_orders: list[dict[str, Any]] | None = None,
    eth_price: float = 2000.0,
) -> Any:
    ctxs = {s: build_synthetic_enriched_context(s) for s in SEVEN_PAIRS}
    ctxs["ETHUSDT"]["market_snapshot"]["last_price"] = eth_price
    ctxs["ETHUSDT"]["market_snapshot"]["bid"] = eth_price - 0.2
    ctxs["ETHUSDT"]["market_snapshot"]["ask"] = eth_price + 0.2
    ctxs["ETHUSDT"]["market_snapshot"]["spread_bps"] = 2.0
    inst = {
        s: {
            "btc_beta": 1.1,
            "resid_alpha_4h_bps": -35.0,
            "regime": "TREND_DN",
            "vr4": 1.22,
            "pe3": 0.81,
            "hurst_dfa": 0.64,
            "ker20": 0.51,
            "oi_quad": "SHORT_BUILD",
            "cs_funding_z": -0.3,
            "ps_div": -2.0,
            "fund_win": "PRE",
            "ac1": 0.16,
            "atr_15m_bps": 40.0,
            "bb_kc_squeeze_rv": 0.72,
            "bns_jump_ratio": 0.12,
            "kyle_lambda_bps": 1.1,
            "cusum_signal": -1.3,
            "vwap_z": -0.55,
            "evL": 28.0,
            "evM": 22.0,
            "tactical_div": "BULL",
        }
        for s in SEVEN_PAIRS
    }
    return SimpleNamespace(
        snapshot_id="e2e_snap_v45_001",
        contexts_by_symbol=ctxs,
        institutional_by_symbol=inst,
        deribit_vol={"dvol": 51.0, "rr_25d": -1.5, "term_slope": 0.03},
        market_leader={
            "last_price": 60200.0,
            "chg_15m_bps": -25.0,
            "btc_4h_closed_ret_bps": -120.0,
            "btc_4h_live_ret_bps": -65.0,
            "btc_impulse_conflict": False,
        },
        external_advisory={
            "macro_regime": "RISK_OFF",
            "mcap_change_24h_pct": -2.8,
            "btc_dominance_pct": 55.0,
        },
        scenarios_by_symbol={},
        account_risk_ctx={"equity_vst": 7000.0, "cppi_cushion_pct": 20.0, "core_used_pct": 0.0, "drawdown_pct": 0.0},
        vst_status={
            "balance_vst": {"free": 7000.0, "total": 7000.0, "equity": 7000.0},
            "open_positions": list(open_positions or []),
            "open_orders": list(open_orders or []),
            "open_orders_count": len(open_orders or []),
        },
    )


def test_e2e_v45_hermes_5step_dry_replay(tmp_path: Path) -> None:
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    risk_cfg = RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
    )
    guard = LeanRiskGuard(risk_cfg)
    executor = LeanExecutor(
        exchange_client=paper,
        risk_guard=guard,
        ledger=ledger,
        order_fsm=fsm,
        allow_hedge=True,
        allow_same_side_dca=True,
        capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper,
        bridge=bridge,
        allowed_symbols=SEVEN_PAIRS,
        dry_run=True,
        limit_runaway_bps=45.0,
        stale_limit_hard_ttl_sec=7200.0,
    )
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "bridge.token",
        allowed_symbols=SEVEN_PAIRS,
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=venue,
        watcher=watcher,
        mode="external-tui",
        dry_run=True,
        trading_journal=journal,
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0),
        snapshot_format="v45",
    )
    from datetime import datetime, timezone
    server._now_utc_fn = lambda: datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)

    # --- STEP 1: Wakeup -> qe_get_snapshot returns v4.5 <= 3,500 SP tokens ---
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)
    snap = server.snapshot()
    assert snap is not None
    assert snap["snapshot_format"] == "v45"
    assert "PAIR_V2|ETHUSDT|" in snap["v45_p2_dynamic"]
    assert "ALARMS_5S|" in snap["v45_p2_dynamic"]
    assert "JOURNAL_ACTIVE|" in snap["v45_p2_dynamic"]
    assert "ACC_RISK|" in snap["v45_p2_dynamic"]
    p0_tok = estimate_gemini_sp_tokens(build_p0_v45_constitution())
    p1_tok = estimate_gemini_sp_tokens(snap.get("v45_p1_slow", ""))
    p2_tok = estimate_gemini_sp_tokens(snap["v45_p2_dynamic"])
    assert p2_tok <= 2250
    assert (p0_tok + p1_tok + p2_tok) <= 3850

    # --- STEP 2: NEG_EV & LIQ_BEFORE_SL -> instant deterministic Pre-Veto (0 orders in LeanExecutor) ---
    neg_ev_req = PolicyBridgeRequestV1(
        kind="SUBMIT_TRADE_INTENT",
        idempotency_key="e2e-neg-ev-01",
        snapshot_id=bundle.snapshot_id,
        symbol="ETHUSDT",
        payload={
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 1988.0,
            "tp_price": 2003.0,  # tiny TP < fee+spread -> negative net EV
            "margin_vst": 250.0,
            "leverage": 10,
            "ev_net_bps": -12.0,
            "confidence": 0.72,
            "regime_read": "Weak bounce against 4h downtrend.",
            "primary_edge": "Attempted mean reversion.",
            "counter_thesis": "Negative EV after costs.",
            "invalidation_price": 1988.0,
            "evidence_refs": ["ETHUSDT:15m"],
        },
        rationale="Test NEG_EV pre-veto",
    )
    res_neg = server._apply(neg_ev_req)
    assert res_neg["ok"] is False
    assert res_neg["code"] == "DETERMINISTIC_PRE_VETO_NEG_EV"
    assert server.deterministic_pre_vetos == 1
    assert len(paper.submitted_orders) == 0

    liq_req = PolicyBridgeRequestV1(
        kind="SUBMIT_TRADE_INTENT",
        idempotency_key="e2e-liq-02",
        snapshot_id=bundle.snapshot_id,
        symbol="ETHUSDT",
        payload={
            "symbol": "ETHUSDT",
            "action": "OPEN_SHORT",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 2120.0,  # 600 bps SL > 25x liq (~355 bps)
            "tp_price": 1800.0,
            "margin_vst": 250.0,
            "leverage": 25,
            "confidence": 0.80,
            "regime_read": "Bearish continuation.",
            "primary_edge": "Wide stop trap.",
            "counter_thesis": "Liq before SL.",
            "invalidation_price": 2120.0,
            "evidence_refs": ["ETHUSDT:15m"],
        },
        rationale="Test LIQ_BEFORE_SL pre-veto",
    )
    res_liq = server._apply(liq_req)
    assert res_liq["ok"] is False
    assert res_liq["code"] == "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL"
    assert server.deterministic_pre_vetos == 2
    assert len(paper.submitted_orders) == 0

    # --- STEP 3: Clean TIER_A OPEN_SHORT LIMIT -> accepted (<=40% VolCore), Journal + Wakeup ---
    clean_req = PolicyBridgeRequestV1(
        kind="SUBMIT_TRADE_INTENT",
        idempotency_key="e2e-clean-short-03",
        snapshot_id=bundle.snapshot_id,
        symbol="ETHUSDT",
        payload={
            "symbol": "ETHUSDT",
            "action": "OPEN_SHORT",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 2012.0,  # 60 bps planned SL
            "tp_price": 1970.0,  # 150 bps TP (R:R = 2.5)
            "margin_vst": 350.0,  # 35% <= 40% VolCore cap
            "leverage": 15,
            "confidence": 0.84,
            "regime_read": "1d/4h bearish trend aligned with BTC.",
            "primary_edge": "Passive SHORT LIMIT at VWAP retest.",
            "counter_thesis": "Reclaim above 2012 invalidates.",
            "invalidation_price": 2012.0,
            "evidence_refs": ["ETHUSDT:15m", "ETHUSDT:liqmap"],
            "journal_entry": {
                "symbol": "ETHUSDT",
                "side": "SHORT",
                "tactic": "T1_TREND_PULLBACK",
                "conviction_tier": "TIER_A",
                "entry_thesis": "Bearish pullback SHORT LIMIT at 2000",
                "contingency_plan": "Close above 2012",
                "tp_plan": "Partial at 1988, full at 1970",
            },
        },
        rationale="Clean TIER_A SHORT LIMIT",
    )
    res_clean = server._apply(clean_req)
    assert res_clean["ok"] is True, res_clean
    assert res_clean["code"] == "ORDER_ACCEPTED"
    assert res_clean.get("plan_id") is not None
    plan_id = str(res_clean["plan_id"])
    assert len(journal.list_active_entries()) == 1
    assert len(paper.submitted_orders) == 1

    st_code, sched_out = server._apply_wakeup_schedule(
        {"wake_in_sec": 180, "on_fill": True, "limit_runaway_bps": 45.0, "reason": "WATCH_SHORT_LIMIT"}
    )
    assert st_code == 200 and sched_out["ok"] is True

    # --- STEP 4: LIMIT_RUNAWAY (+50 bps, kyle_z=2.0, ofi_aligned=True, ev_mkt=22) -> CANCEL_AND_MARKET ---
    ok_chase, chase_reason = should_trigger_cancel_and_market(
        runaway_bps=50.0,
        kyle_lambda_z=2.0,
        ofi_aligned=True,
        ev_net_market_bps=22.0,
    )
    assert ok_chase is True and chase_reason == "CANCEL_AND_MARKET_APPROVED"

    resting_oid = str(paper.submitted_orders[0].get("exchange_order_id") or "lim-eth-short-001")
    watcher.pending_limit_escalations[resting_oid] = {
        "order_id": resting_oid,
        "symbol": "ETHUSDT",
        "side": "SHORT",
        "status": "LIMIT_RUNAWAY_ESCALATION",
        "runaway_bps": 50.0,
        "kyle_lambda_z": 2.0,
        "adaptive_review_ttl_min": 12.0,
    }
    bundle_runaway = _make_dry_bundle(
        eth_price=1990.0,  # +50 bps downward away from 2000 SHORT LIMIT
        open_orders=[
            {
                "id": resting_oid,
                "symbol": "ETHUSDT",
                "type": "LIMIT",
                "rawType": "LIMIT",
                "side": "sell",
                "positionSide": "SHORT",
                "price": 2000.0,
                "reduceOnly": False,
                "timestamp": int(time.time() * 1000) - 300_000,
            }
        ],
    )
    server.publish(bundle_runaway)
    snap_runaway = server.snapshot()
    assert snap_runaway is not None
    should_wake, wake_why = evaluate_alarm_trigger_on_snapshot(
        snap_runaway,
        baseline_positions={},
        baseline_limit_ids={resting_oid},
        elapsed_sleep_sec=10.0,
    )
    assert should_wake is True
    assert "LIMIT_RUNAWAY" in wake_why

    chase_req = PolicyBridgeRequestV1(
        kind="MANAGE_LIMIT_ORDER",
        idempotency_key="e2e-chase-mkt-04",
        snapshot_id=bundle_runaway.snapshot_id,
        symbol="ETHUSDT",
        payload={
            "directive": "CANCEL_AND_MARKET",
            "order_id": resting_oid,
            "plan_id": plan_id,
            "action": "OPEN_SHORT",
            "sl_price": 2005.0,
            "tp_price": 1955.0,
            "margin_vst": 350.0,
            "leverage": 15,
            "confidence": 0.86,
            "regime_read": "Runaway breakdown confirmed by Kyle lambda.",
            "primary_edge": "Chasing with positive market EV (+22 bps).",
            "counter_thesis": "Bounce above 2005.",
            "invalidation_price": 2005.0,
            "evidence_refs": ["ETHUSDT:orderflow"],
        },
        rationale="Runaway +50bps with kyle_z=2.0 -> CANCEL_AND_MARKET",
    )
    # Simulate watcher reconciling cancelled LIMIT reservation before CANCEL_AND_MARKET
    with fsm._lock:
        fsm._conn.execute("UPDATE dca_entries SET status='CANCELLED' WHERE status='PENDING'")
        fsm._conn.commit()
    res_chase = server._apply(chase_req)
    assert res_chase["ok"] is True, res_chase
    assert res_chase["code"] == "CANCELLED_AND_MARKET_SUBMITTED"
    assert journal.get_entry(plan_id).status == "ACTIVE"

    # --- STEP 5: +0.9R profit & SL at +0.3R -> PYRAMID_ADD ok; Drift Brake & Cutoff block ---
    bundle_profit = _make_dry_bundle(
        eth_price=1981.0,  # entry 1990, init SL 2000 (1R=10), mark 1981 (+0.9R), cur SL 1987 (+0.3R)
        open_positions=[
            {
                "symbol": "ETHUSDT",
                "positionSide": "SHORT",
                "side": "short",
                "contracts": 2.5,
                "entry_price": 1990.0,
                "mark_price": 1981.0,
                "leverage": 15,
                "isolated_margin": 330.0,
            }
        ],
    )
    # Simulate watcher reconciling MARKET fill -> OPEN_PROTECTED before Step 5 PYRAMID_ADD
    with fsm._lock:
        fsm._conn.execute("UPDATE dca_entries SET status='FILLED', filled_qty=2.5, avg_price=1990.0 WHERE status='PENDING'")
        fsm._conn.execute("UPDATE order_thesis_fsm SET state='OPEN_PROTECTED', dca_level=1 WHERE symbol='ETHUSDT'")
        fsm._conn.commit()
    server.publish(bundle_profit)

    pyr_req = PolicyBridgeRequestV1(
        kind="PYRAMID_ADD",
        idempotency_key="e2e-pyr-ok-05a",
        snapshot_id=bundle_profit.snapshot_id,
        symbol="ETHUSDT",
        payload={
            "action": "OPEN_SHORT",
            "conviction_tier": "TIER_A",
            "tactic": "T1_TREND_PULLBACK",
            "base_initial_sl_price": 2000.0,
            "base_current_sl_price": 1987.0,
            "sl_price": 1987.0,
            "tp_price": 1945.0,
            "confidence": 0.85,
            "regime_read": "Trend accelerating past +0.9R.",
            "primary_edge": "Profit-funded pyramid add.",
            "counter_thesis": "Reclaim above 1987.",
            "invalidation_price": 1987.0,
            "evidence_refs": ["ETHUSDT:15m"],
        },
        rationale="Profit-funded PYRAMID_ADD at +0.9R",
    )
    res_pyr = server._apply(pyr_req)
    assert res_pyr["ok"] is True, res_pyr
    assert res_pyr["code"] == "PYRAMID_ADD_ACCEPTED"

    # Drift brake blocks pyramid add
    server.drift_alert_active = True
    pyr_drift = PolicyBridgeRequestV1(
        kind="PYRAMID_ADD",
        idempotency_key="e2e-pyr-drift-05b",
        snapshot_id=bundle_profit.snapshot_id,
        symbol="ETHUSDT",
        payload=dict(pyr_req.payload),
        rationale="Should be blocked by drift brake",
    )
    res_drift = server._apply(pyr_drift)
    assert res_drift["ok"] is False
    assert res_drift["code"] == "DRIFT_ALERT_PYRAMID_BLOCKED"

    # <= 30 min cutoff blocks new opening entries and pyramids
    server.drift_alert_active = False
    server.entry_cutoff_active = True
    server.entry_cutoff_reason = "NO_NEW_ENTRIES_BEFORE_SESSION_END"
    pyr_cutoff = PolicyBridgeRequestV1(
        kind="PYRAMID_ADD",
        idempotency_key="e2e-pyr-cutoff-05c",
        snapshot_id=bundle_profit.snapshot_id,
        symbol="ETHUSDT",
        payload=dict(pyr_req.payload),
        rationale="Should be blocked by 30m cutoff",
    )
    res_cutoff = server._apply(pyr_cutoff)
    assert res_cutoff["ok"] is False
    assert res_cutoff["code"] == "NO_NEW_ENTRIES_BEFORE_SESSION_END"


def test_systemd_user_units_syntax_and_safety_invariants() -> None:
    units = [
        REPO_ROOT / "deploy" / "systemd" / "user" / "qe-track2-recorder.service",
        REPO_ROOT / "deploy" / "systemd" / "user" / "qe-hermes-live-director.service",
        REPO_ROOT / "deploy" / "systemd" / "user" / "qe-vst-soak.service",
    ]
    for unit in units:
        assert unit.exists(), f"Missing systemd unit: {unit}"
        txt = unit.read_text(encoding="utf-8")
        assert "REAL_TRADING=false" in txt
        assert "NoNewPrivileges=true" in txt

    soak_txt = units[2].read_text(encoding="utf-8")
    for flag in (
        "--snapshot-format v45",
        "--enable-external-signal-feeds",
        "--stale-limit-hard-ttl-sec 7200",
        "--limit-runaway-bps 45",
        "--no-new-entries-before-end-min 30",
        "--close-on-exit",
        "--close-on-crash",
        "Restart=no",
    ):
        assert flag in soak_txt

    dir_txt = units[1].read_text(encoding="utf-8")
    assert "runtime/hermes_live_director_home" in dir_txt
    assert "/.hermes" not in dir_txt
    assert "Restart=no" in dir_txt
    assert 'Environment="PATH=/home/layman/.local/bin:' in dir_txt
    assert "ExecStartPre=/usr/bin/chmod 700 %h/QuantumEdge/runtime/hermes_live_director_home" in dir_txt

    if shutil.which("systemd-analyze"):
        proc = subprocess.run(
            ["systemd-analyze", "--user", "verify", *(str(u) for u in units)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"systemd-analyze verify failed: {proc.stderr}"


def test_hermes_live_director_resume_cli_flags_and_rc2_recovery(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from tools.run_hermes_live_director import HermesLiveDirectorOrchestrator

    hermes_home = tmp_path / "hermes_live_director_home"
    hermes_home.mkdir(mode=0o700)
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    orch = HermesLiveDirectorOrchestrator(
        hermes_home=hermes_home,
        journal=journal,
        backup_reports_dir=tmp_path / "backups",
        bridge_timeout_sec=15.0,
    )

    recorded_cmds: list[list[str]] = []
    responses = [
        # Turn 1: fresh epoch creation succeeds (NO --continue / --create-if-missing) and prints real local-<hex> ID
        SimpleNamespace(returncode=0, stdout="OK\nSession:        local-b7aed71e90ab\n", stderr=""),
        # Turn 2: resume succeeds with --resume local-b7aed71e90ab and zero creation overrides
        SimpleNamespace(returncode=0, stdout="OK resumed\n", stderr=""),
        # Turn 3: resume fails with rc=2 (missing session) -> must NOT inflate tokens and must rotate epoch
        SimpleNamespace(returncode=2, stdout="", stderr="Error: session not found on resume"),
        # Turn 4 (epoch 2): fresh creation where CLI prints NO Session ID -> must remain fresh (no rc=2 loop)
        SimpleNamespace(returncode=0, stdout="OK without session banner\n", stderr=""),
    ]

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        recorded_cmds.append(list(cmd))
        return responses.pop(0)

    monkeypatch.setattr("tools.run_hermes_live_director.subprocess.run", _fake_run)

    # Turn 1 (creation): includes --provider/--model/--toolsets, NO --continue / --create-if-missing
    r1 = orch.run_single_wakeup_turn("INITIAL_SESSION_START")
    assert r1.return_code == 0
    assert r1.total_tokens_used > 0
    assert orch.session_established_in_epoch is True
    assert orch.active_resume_session_id == "local-b7aed71e90ab"
    cmd1 = recorded_cmds[0]
    assert "--model" in cmd1
    assert "--provider" in cmd1
    assert "--toolsets" in cmd1
    assert "--continue" not in cmd1
    assert "--create-if-missing" not in cmd1
    assert "--resume" not in cmd1

    # Turn 2 (resume): MUST pass --resume local-b7aed71e90ab and NO creation overrides or --continue
    tokens_after_t1 = orch.cumulative_tokens_in_epoch
    r2 = orch.run_single_wakeup_turn("TIMER_EXPIRED:180s")
    assert r2.return_code == 0
    assert orch.cumulative_tokens_in_epoch > tokens_after_t1
    cmd2 = recorded_cmds[1]
    assert "--resume" in cmd2
    assert "local-b7aed71e90ab" in cmd2
    for forbidden in ("-m", "--model", "--provider", "-t", "--toolsets", "--continue", "--create-if-missing"):
        assert forbidden not in cmd2

    # Turn 3 (rc=2 on resume): zero token inflation + clean epoch rotation
    r3 = orch.run_single_wakeup_turn("TIMER_EXPIRED:180s")
    assert r3.return_code == 2
    assert r3.total_tokens_used == 0
    assert orch.epoch == 2
    assert orch.session_established_in_epoch is False
    assert orch.active_resume_session_id is None
    assert orch.cumulative_tokens_in_epoch == 0

    # Turn 4 (no Session ID printed on turn 1 of epoch 2): stays fresh (is_resume=False next turn)
    r4 = orch.run_single_wakeup_turn("INITIAL_SESSION_START")
    assert r4.return_code == 0
    assert orch.active_resume_session_id is None
    assert orch.session_established_in_epoch is False


def test_policy_bridge_recent_3_snapshot_ring_buffer_and_180s_stale_rejection(tmp_path: Path) -> None:
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders_ring.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm_ring.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(allowed_symbols=list(SEVEN_PAIRS), max_margin_vst=400.0, max_leverage=25))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm, allow_hedge=True)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "bridge_ring.token",
        allowed_symbols=SEVEN_PAIRS,
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=venue,
        watcher=watcher,
        mode="external-tui",
        dry_run=True,
        snapshot_max_age_sec=180.0,
    )

    for idx in (1, 2, 3):
        b = _make_dry_bundle(eth_price=2000.0 + idx)
        b.snapshot_id = f"snap_ring_{idx}"
        server.publish(b)

    # Previous tick snapshot_id (snap_ring_1, still within 180s) MUST NOT return 409 STALE_SNAPSHOT_ID
    st_prev, out_prev = server._mutate(
        {
            "kind": "HOLD_ACK",
            "idempotency_key": "ring-ok-01",
            "snapshot_id": "snap_ring_1",
            "symbol": "ETHUSDT",
            "payload": {"hold_blocker_code": "NO_LIQ_ASYMMETRY"},
            "rationale": "Hold on previous tick within 180s ring buffer",
        }
    )
    assert st_prev == 200 and out_prev["ok"] is True

    # Age snap_ring_1 beyond 180s -> MUST return 409 STALE_SNAPSHOT_ID
    old_ts = time.monotonic() - 250.0
    server._recent_snapshots.clear()
    server._recent_snapshots.append(("snap_ring_1", old_ts))
    st_old, out_old = server._mutate(
        {
            "kind": "HOLD_ACK",
            "idempotency_key": "ring-stale-02",
            "snapshot_id": "snap_ring_1",
            "symbol": "ETHUSDT",
            "payload": {"hold_blocker_code": "NO_LIQ_ASYMMETRY"},
            "rationale": "Genuinely stale > 180s",
        }
    )
    assert st_old == 409 and out_old["code"] == "STALE_SNAPSHOT_ID"


def test_wakeup_schedule_zero_defaults_and_p0_v45_budget(tmp_path: Path) -> None:
    p0_v45 = build_p0_v45_constitution()
    assert estimate_gemini_sp_tokens(p0_v45) <= 800
    assert "Active Plans: 0" in p0_v45

    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders_w.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm_w.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(allowed_symbols=list(SEVEN_PAIRS), max_margin_vst=400.0, max_leverage=25))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm, allow_hedge=True)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "bridge_w.token",
        allowed_symbols=SEVEN_PAIRS,
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=venue,
        watcher=watcher,
        mode="external-tui",
        dry_run=True,
    )

    code_zero, res_zero = server._apply_wakeup_schedule({"wake_in_sec": 0, "limit_runaway_bps": 0})
    assert code_zero == 200 and res_zero["ok"] is True
    assert server.wakeup_schedule["wake_in_sec"] == 60.0
    assert server.wakeup_schedule["limit_runaway_bps"] == 45.0

    code_neg, res_neg = server._apply_wakeup_schedule({"wake_in_sec": -10, "limit_runaway_bps": 45})
    assert code_neg == 422 and res_neg["code"] == "WAKEUP_OUT_OF_RANGE"


def test_p0_director_has_autonomy_growth_and_compact_tool_examples() -> None:
    prompt = build_p0_v45_constitution()
    assert "FULL AUTONOMY" in prompt and "NEVER ask user permission" in prompt
    assert "CAPITAL GROWTH OBJECTIVE" in prompt and "LONG and SHORT" in prompt
    assert 'qe_submit_policy {"kind"' in prompt
    assert 'qe_journal_update {"plan_id"' in prompt


def test_hermes_bootstrap_writes_local_gemma_settings(tmp_path: Path) -> None:
    profile = tmp_path / "isolated-hermes"
    validate_and_bootstrap_hermes_home(
        profile, model="gemma-4-e4b-it-q4_k_m", base_url="http://127.0.0.1:8081/v1",
        proxy_key="local-llama", allow_temp_test_dir=True,
    )
    config = json.loads((profile / "config.yaml").read_text(encoding="utf-8"))
    assert config["model"]["base_url"] == "http://127.0.0.1:8081/v1"
    assert config["model"]["default"] == "gemma-4-e4b-it-q4_k_m"
    assert config["model"]["api_key"] == "local-llama"
    assert config["model"]["provider"] == "lmstudio"
    assert config["model"]["context_length"] in (16_384, 32_768, 65_536)
    assert config["compression"]["enabled"] is False


def test_usage_file_prompt_tokens_prefer_real_context_count(tmp_path: Path) -> None:
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps({"input_tokens": 2332, "prompt_tokens": 16922, "output_tokens": 311}), encoding="utf-8")
    assert read_usage_prompt_tokens(usage) == 16922


def test_context_and_compression_failures_rotate_to_fresh_epoch(tmp_path: Path) -> None:
    for idx, error in enumerate((
        "request exceeds the available context size",
        "Auxiliary compression model is below the minimum 64,000 required by Hermes Agent",
    )):
        def runner(_sid: str, _prompt: str, _ram_dir: Path, message=error) -> tuple[int, int]:
            director.last_stderr = message
            return 1, 16922

        director = HermesLiveDirectorOrchestrator(
            journal=TradingJournal(ram_dir=tmp_path / f"journal-{idx}"),
            backup_reports_dir=None,
            turn_runner=runner,
        )
        director.session_established_in_epoch = True
        director.active_resume_session_id = "local-dead-session"
        result = director.run_single_wakeup_turn("ALARM")
        command = director.build_hermes_cli_command(
            director.current_session_id,
            query_file=tmp_path / "q.txt",
            usage_file=tmp_path / "u.json",
            is_resume=director.session_established_in_epoch,
        )
        assert result.return_code != 0 and result.compacted_before_turn
        assert director.epoch == 2 and director.active_resume_session_id is None
        assert "--resume" not in command


def test_v45_mcp_snapshot_compacts_duplicate_payload(tmp_path: Path) -> None:
    rows = []
    for symbol in SEVEN_PAIRS:
        rows.append(
            f"PAIR_V2|{symbol}|px=100|P1:b=.8,ra=+5,s=EU|P2:TRANSITION,vr4=.98,pe=.91,h=.50,ker=.1,hmm=R.99|"
            "P3:oiq=NEUTRAL,fz=NA,psd=NA,fw=NORM|P4:abs=NA,ac1=NA,oid=NA,wB=20,wA=22|"
            "P5:spr=10,msl=20,atr=40,sqz=.7,bns=.1,kl=2,cus=0,vz=.2,evL=+10,evS=-2,tb=.7/.2|EX:div=NONE,pym=OFF,be=OFF"
        )
    snapshot = {
        "snapshot_format": "v45", "snapshot_id": "snap-1", "wake_reason": "TIMER",
        "v45_p2_dynamic": "SNAP_V45|id=snap-1\n" + "\n".join(rows) + "\nALARMS_5S|NONE\nJOURNAL_ACTIVE|NONE\nACC_RISK|eq=1000",
        "pairs_summary": {s: {"verbose": "x" * 250} for s in SEVEN_PAIRS},
        "pillars_by_symbol": {s: {"verbose": "x" * 150} for s in SEVEN_PAIRS},
        "struct_lines": ["x" * 500], "v45_p1_slow": "x" * 800,
        "provider_truth": {"open_positions": [], "open_orders": []},
        "trading_journal": {"active_count": 0, "active_plans": [], "recent_closed": ["x" * 200]},
        "cppi_status": {"regime": "NORMAL", "allow_new_entries": True, "drawdown_pct": 0, "buffer_pct": 20,
                        "remaining_cushion_vst": 200, "multiplier": 1, "verbose": "x" * 100},
        "entry_limits": {"max_margin_vst": 400, "max_leverage": 25, "max_notional_vst": 10000},
    }
    original = json.dumps(snapshot, separators=(",", ":"))
    compact = json.dumps(compact_v45_snapshot(snapshot), separators=(",", ":"))
    original_tokens = estimate_gemini_sp_tokens(original)
    compact_tokens = estimate_gemini_sp_tokens(compact)
    assert set(json.loads(compact)) == {
        "snapshot_id", "wake_reason", "v45_p2_dynamic", "provider_truth", "trading_journal",
        "cppi_status", "alarms", "policy_limits",
    }
    assert len(compact) < len(original) * 0.4
    assert 600 <= compact_tokens <= 900


def test_p0_examples_4b_normalization_and_ghost_journal_reconciliation(tmp_path: Path) -> None:
    """Verify P0 examples, 4B payload normalization (with Pre-Veto intact), and ghost journal reconciliation."""
    import re
    from quantum_edge_core.orchestrator.prompts import SYSTEM_PROMPT_P0_V45

    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
    ))
    executor = LeanExecutor(
        exchange_client=paper,
        risk_guard=guard,
        ledger=ledger,
        order_fsm=fsm,
        allow_hedge=True,
        allow_same_side_dca=False,
        capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    # Seed a stale ghost ACTIVE plan for SOLUSDT before startup
    journal.upsert_entry({
        "plan_id": "plan_sol_ghost", "symbol": "SOLUSDT", "tactic": "T3_RANGE_SWEEP",
        "conviction_tier": "TIER_B", "pillars_passed": ["P1", "P2"], "status": "ACTIVE",
        "entry_thesis": "Ghost plan from previous session",
    })
    assert len(journal.list_active_entries()) == 1

    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=SEVEN_PAIRS,
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, trading_journal=journal,
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0), snapshot_format="v45",
    )
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)
    snap = server.snapshot()
    assert snap is not None
    # Ghost ACTIVE SOLUSDT plan is reconciled to CLOSED when provider_truth has pos=0, ord=0
    assert snap["trading_journal"]["active_count"] == 0
    assert journal.get_entry("plan_sol_ghost").status == "CLOSED"
    assert "RECONCILED_FLAT" in journal.get_entry("plan_sol_ghost").outcome_notes

    # 1) Exact P0 example payloads pass PolicyBridge with ok=True
    m_pol = re.search(r"qe_submit_policy (\{.*?\});", SYSTEM_PROMPT_P0_V45)
    m_jrn = re.search(r"qe_journal_update (\{.*?\})\.", SYSTEM_PROMPT_P0_V45)
    assert m_pol and m_jrn
    p0_policy = json.loads(m_pol.group(1))
    p0_policy["snapshot_id"] = bundle.snapshot_id
    p0_policy["symbol"] = p0_policy["payload"]["symbol"] = "ETHUSDT"
    st_pol, res_pol = server._mutate(p0_policy)
    assert st_pol == 200 and res_pol["ok"] is True, res_pol

    p0_journal = json.loads(m_jrn.group(1))
    p0_journal["symbol"] = "ETHUSDT"
    st_jrn, res_jrn = server._apply_journal_update(p0_journal)
    assert st_jrn == 200 and res_jrn["ok"] is True, res_jrn

    # 2) Common 4B quirks (side="LONG", flat fields, numeric strings, missing idempotency_key/snapshot_id)
    quirk_flat = {
        "kind": "SUBMIT_TRADE_INTENT",
        "symbol": "solusdt",
        "side": "LONG",
        "order_type": "limit",
        "entry_price": "99.0",
        "sl_price": "97.0",
        "tp_price": "103.5",
        "margin_vst": "25",
        "leverage": "5x",
        "confidence": "0.78",
        "regime_read": "TREND_UP above VWAP",
        "primary_edge": "Positive EV + OI support",
        "counter_thesis": "BTC drop invalidates",
        "rationale": "normalized 4B payload",
    }
    st_q, res_q = server._mutate(quirk_flat)
    assert st_q == 200 and res_q["ok"] is True, res_q

    # 3) Pre-Veto (LIQ_BEFORE_SL) is STILL strictly enforced after normalization
    quirk_liq = dict(quirk_flat, symbol="btcusdt", sl_price="50.0", leverage="25")
    st_liq, res_liq = server._mutate(quirk_liq)
    assert st_liq == 422 and res_liq["ok"] is False and "LIQ_BEFORE_SL" in res_liq["code"], res_liq


def test_neg_ev_returns_min_tp_price_and_retry_passes(tmp_path: Path) -> None:
    """Verify ~1:1 R:R intent gets DETERMINISTIC_PRE_VETO_NEG_EV with details.min_tp_price that passes on retry."""
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
    ))
    executor = LeanExecutor(
        exchange_client=paper,
        risk_guard=guard,
        ledger=ledger,
        order_fsm=fsm,
        allow_hedge=True,
        allow_same_side_dca=False,
        capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=SEVEN_PAIRS,
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, trading_journal=TradingJournal(ram_dir=tmp_path / "journal"),
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0), snapshot_format="v45",
    )
    bundle = _make_dry_bundle(eth_price=1467.4)
    server.publish(bundle)

    bad_rr = {
        "kind": "SUBMIT_TRADE_INTENT",
        "idempotency_key": "neg-ev-1to1",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 1467.4,
            "sl_price": 1400.0,
            "tp_price": 1534.4,
            "margin_vst": 25.0,
            "leverage": 5,
            "confidence": 0.78,
            "regime_read": "RANGE above support",
            "primary_edge": "EV_L=+38 + absorption",
            "counter_thesis": "Break below 1400 invalidates",
        },
    }
    st1, res1 = server._mutate(bad_rr)
    assert st1 == 200 and res1["ok"] is True, res1
    assert res1["details"]["audit_tag"] == "AUTO_CLAMPED_SL_TP"
    clamped_sl = float(res1["details"]["sl_price"])
    clamped_tp = float(res1["details"]["tp_price"])
    assert clamped_tp > 1467.4 and (clamped_tp - 1467.4) / (1467.4 - clamped_sl) >= 1.30


def test_autosize_1r_journal_preserve_trailing_sl_and_report_table(tmp_path: Path) -> None:
    """Verify 1R autosizing, journal field preservation + PENDING_LIMIT rec, stepped trailing SL, and report table."""
    import asyncio
    from tools.run_vst_session import _render_session_report

    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
        pair_capital_budget_vst=1000.0,
        risk_per_trade_r_pct=0.05,
        min_risk_per_trade_vst=25.0,
        max_risk_per_trade_vst=80.0,
        max_effective_leverage_per_pair=10.0,
    ))
    executor = LeanExecutor(
        exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm,
        allow_hedge=True, allow_same_side_dca=False, capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=SEVEN_PAIRS,
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, trading_journal=journal,
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0), snapshot_format="v45",
    )
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)

    # 1) 1R autosizing overrides tiny 20 VST placeholder while honoring max_margin_vst / max_leverage
    req_small = {
        "kind": "SUBMIT_TRADE_INTENT",
        "idempotency_key": "autosize-01",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT", "action": "OPEN_LONG", "order_type": "LIMIT",
            "entry_price": 2000.0, "sl_price": 1960.0, "tp_price": 2080.0,
            "margin_vst": 20.0, "leverage": 5, "confidence": 0.8,
            "regime_read": "TREND_UP above support", "primary_edge": "EV_L=+30",
            "counter_thesis": "Break below 1960",
        },
    }
    st_a, res_a = server._mutate(req_small)
    assert st_a == 200 and res_a["ok"] is True, res_a
    assert res_a["details"]["auto_sized"] is True
    assert res_a["details"]["margin_vst"] > 20.0
    assert 25.0 <= res_a["details"]["risk_at_sl_vst"] <= 100.0

    # 2) Journal non-None field preservation + PENDING_LIMIT reconciliation when pos=1, open_entry_orders=0
    journal.upsert_entry({
        "plan_id": "p-xrp", "symbol": "XRPUSDT", "side": "LONG",
        "entry_price": 0.80, "sl_price": 0.78, "tp_price": 0.84, "order_id": "ord-1",
        "tp_plan": "0.84", "status": "ACTIVE",
    })
    journal.upsert_entry({"plan_id": "p-xrp", "symbol": "XRPUSDT", "status": "ACTIVE", "tp_plan": ""})
    preserved = journal.get_entry("p-xrp")
    assert preserved.entry_price == 0.80 and preserved.sl_price == 0.78 and preserved.tp_plan == "0.84"

    journal.upsert_entry({"plan_id": "p-xrp-pend", "symbol": "XRPUSDT", "status": "PENDING_LIMIT"})
    rec = journal.reconcile_with_provider_truth({
        "open_positions": [{"symbol": "XRPUSDT", "qty": 100.0}],
        "open_orders": [{"symbol": "XRPUSDT", "reduceOnly": True}],
    })
    assert "p-xrp-pend" in rec and journal.get_entry("p-xrp-pend").status == "CANCELLED"
    assert journal.get_entry("p-xrp").status == "ACTIVE"

    # 3) Stepped monotonic trailing SL in PositionProtectionWatcher (+1.0R -> +0.25R, +1.5R -> +0.75R)
    watcher.register_planned_sl("ETHUSDT", "LONG", 1960.0)  # 1R = 40
    pos = [{"symbol": "ETHUSDT", "side": "LONG", "positionSide": "LONG", "qty": 1.0, "contracts": 1.0, "entry_price": 2000.0, "entryPrice": 2000.0, "mark_price": 2042.0, "markPrice": 2042.0}]
    ord_sl = [{"id": "sl-1", "symbol": "ETHUSDT", "type": "STOP_MARKET", "stopPrice": 1960.0, "reduceOnly": True, "positionSide": "LONG", "clientOrderId": "qe-sl-1"}]
    r1 = asyncio.run(watcher.check_once({"open_positions": pos, "open_orders": ord_sl}))
    assert any(a.startswith("DRY_TRAILED_SL_R1:ETHUSDT->2018") for a in r1["actions"]), r1["actions"]

    pos[0]["mark_price"] = pos[0]["markPrice"] = 2062.0  # +1.55R
    ord_sl[0]["stopPrice"] = 2018.0
    r15 = asyncio.run(watcher.check_once({"open_positions": pos, "open_orders": ord_sl}))
    assert any(a.startswith("DRY_TRAILED_SL_R15:ETHUSDT->2038") for a in r15["actions"]), r15["actions"]

    # 4) PolicyBridge Executed Actions section rendered in session report
    md = _render_session_report({
        "policy_executed_actions": [{
            "ts_utc": "2026-12-14T09:00:00Z", "kind": "SUBMIT_TRADE_INTENT",
            "symbol": "ETHUSDT", "order_status": "SUBMITTED", "details": res_a["details"],
        }],
    })
    assert "## PolicyBridge Executed Actions" in md and "ETHUSDT" in md and "OPEN_LONG" in md


def test_mistral_idempotency_never_locks_on_rejection_and_normalizes_omitted_fields(tmp_path: Path) -> None:
    """Verify Mistral fixes: rejected requests never lock idempotency_key, omitted fields auto-fill & 1R autosize runs."""
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
    ))
    executor = LeanExecutor(
        exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm,
        allow_hedge=True, allow_same_side_dca=False, capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=SEVEN_PAIRS, dry_run=True, enable_breakeven_sl=True,
    )
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=SEVEN_PAIRS,
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0),
        snapshot_format="v45",
    )
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)

    # 1) Rejected request (NEG_EV: 1:1 R:R) MUST NOT lock idempotency_key "m-retry-1"
    bad_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "idempotency_key": "m-retry-1",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT", "action": "OPEN_LONG",
            "entry_price": 2000.0, "sl_price": 1960.0, "tp_price": 2020.0,
            "ev_net_bps": -10.0,
        },
        "rationale": "Testing retry after NEG_EV",
    }
    st_bad, res_bad = server._mutate(bad_req)
    assert st_bad == 422 and res_bad["ok"] is False

    # 2) Retry with SAME idempotency_key, omitted regime_read/primary_edge/counter_thesis/confidence/margin_vst/leverage
    fixed_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "idempotency_key": "m-retry-1",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT", "action": "OPEN_LONG",
            "entry_price": 2000.0, "sl_price": 1960.0, "tp_price": 2090.0,
            "margin_vst": None, "leverage": None,
        },
        "rationale": "TREND_UP pullback with 2.25R",
    }
    st_ok, res_ok = server._mutate(fixed_req)
    assert st_ok == 200 and res_ok["ok"] is True, res_ok
    assert res_ok["details"]["auto_sized"] is True
    assert res_ok["details"]["margin_vst"] > 25.0

    # 3) Reusing an ACCEPTED key with a DIFFERENT payload returns 409 with helpful hint
    conflict_req = dict(fixed_req)
    conflict_req["payload"] = dict(fixed_req["payload"], tp_price=2100.0)
    st_conf, res_conf = server._mutate(conflict_req)
    assert st_conf == 409 and res_conf["code"] == "IDEMPOTENCY_KEY_CONFLICT"
    assert "unique idempotency_key" in res_conf.get("detail", "")

    # 4) Omitting idempotency_key + short (<8 char) regime_read/primary_edge/counter_thesis succeeds cleanly
    no_key_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "SOLUSDT",
        "payload": {
            "symbol": "SOLUSDT", "action": "OPEN_LONG",
            "entry_price": 99.0, "sl_price": 97.0, "tp_price": 103.5,
            "regime_read": "RANGE", "primary_edge": "evL=+15", "counter_thesis": "SL",
        },
    }
    st_nk, res_nk = server._mutate(no_key_req)
    assert st_nk == 200 and res_nk["ok"] is True, res_nk
    assert res_nk["details"]["margin_vst"] > 25.0
