"""Offline regressions for the VST pilot stabilization."""

import asyncio
import json

import pytest

from quantum_edge_core.contracts.optimization import RequestStatus, TransportChannel, UsageRecordV1
from quantum_edge_core.execution import bingx_vst_adapter
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher, reconcile_fills_by_cursor
from quantum_edge_core.execution.risk_guard import (
    LeanRiskGuard,
    RiskConfig,
    align_emergency_sl_beyond_hedge_trigger,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    DeterministicTradingOrchestrator,
    select_stage2_lock_escalation,
)
from quantum_edge_ml.model_router.backends.transport import LLMResponse
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from test_v4_stage4_hermes_dna_and_lock_routing import _make_3pair_bundle
from tools.run_vst_session import build_parser, run_persistent_session


@pytest.fixture
def execution(tmp_path, monkeypatch):
    monkeypatch.setenv("REAL_TRADING", "false")
    client = PaperExchangeClient()
    client._qe_sandbox_verified = True
    orders = OrderLedger(tmp_path / "orders.sqlite3")
    locks = LockLedgerV1(orders)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(allowed_symbols=("SUIUSDT","BNBUSDT"), trading_style="shark-lock-ddn", max_open_positions=6))
    executor = LeanExecutor(client, orders, guard, order_fsm=fsm, allow_hedge=True, margin_mode="CROSS")
    return client, orders, locks, HarnessBridge(executor, tmp_path / "journal")


def _watcher(execution, now, provider=None):
    client, orders, locks, bridge = execution
    return PositionProtectionWatcher(
        client, bridge, trading_style="shark-lock-ddn", margin_mode="CROSS",
        allowed_symbols=("SUIUSDT",), allow_hedge=True, order_ledger=orders, lock_ledger=locks,
        reconciliation_since_ms=now, market_data_provider=provider,
        lock_ddn_config=__import__("quantum_edge_core.lock_bot.ddn",fromlist=["LockDDNConfig"]).LockDDNConfig(allow_blind_single_leg_auto_hedge=True),
    )


def _market_and_status(now):
    market = dict(mark_price=.634, best_bid=.6339, best_ask=.6341, spread_bps=29.71,
                  atr_15m_bps=65, timestamp_ms=now)
    leg = dict(symbol="SUIUSDT", positionSide="LONG", contracts=39032, entry_price=.6405,
               mark_price=.634, leverage=50, unrealized_pnl=-250)
    return market, dict(open_positions=[leg], open_orders=[], balance_vst={"equity": 267405})


def test_watcher_isolates_reconcile_error_and_records_health_counters(execution, monkeypatch):
    now = 2_000_000
    market, status = _market_and_status(now)
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time", lambda: now / 1000)
    watcher = _watcher(execution, now, lambda: {"SUIUSDT": market})

    async def failed_reconcile():
        raise ValueError("untrusted provider detail")

    monkeypatch.setattr(watcher, "reconcile_all_pending_fills", failed_reconcile)
    result = asyncio.run(watcher.check_once(status))
    assert any(action.startswith("ADAPTIVE_HEDGE_STEP1") for action in result["actions"])
    assert (watcher.ticks_attempted, watcher.ticks_completed, watcher.ticks_failed, watcher.reconcile_errors) == (1, 1, 0, 1)
    assert watcher.last_error == "ValueError"
    assert "untrusted" not in str(watcher.last_error_frames)


def test_ccxt_bingx_linear_fill_without_trade_id_and_position_side_reconciles_and_quarantines_ambiguous(
    execution, monkeypatch,
):
    client, orders, locks, _ = execution
    now = 2_000_000
    orders.reserve("close", "decision", "SUIUSDT", "CLOSE_SHORT")
    orders.update_status("close", "FILLED", exchange_order_id="order-1")
    raw = [
        dict(id=None, timestamp=now, info=dict(orderId="order-1", volume=".5", price=".62", commission="-.01")),
        dict(id=None, timestamp=now, info=dict(orderId="order-1", volume=".7", price=".62", commission="-.01")),
        dict(id=None, timestamp=now, info=dict(orderId="foreign", volume=".3", price=".62", commission="-.01")),
    ]
    monkeypatch.setattr(client, "fetch_my_trades", lambda *args: raw, raising=False)
    rows = bingx_vst_adapter.fetch_vst_trade_fills(client, "SUIUSDT", since_ms=now)
    assert len(rows) == len({row["id"] for row in rows}) == 3
    for expected, quarantined in [(2, 1), (0, 0)]:
        out = reconcile_fills_by_cursor(locks, orders, "SUIUSDT", rows, [], {"SHORT": .64})
        assert out["fills_applied"] == expected
        assert out["new_quarantined_fills_count"] == quarantined
    assert {row["side"] for row in orders.list_closed_trades()} == {"SHORT"}
    with locks.transaction() as conn:
        conn.execute("UPDATE lock_groups SET lock_opened_ts_ms=0")
    later = 1_780_000_000_000
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time", lambda: later / 1000)
    market, status = _market_and_status(later)
    monkeypatch.setattr(client, "fetch_my_trades", lambda *args: [])
    watcher = _watcher(execution, later, lambda: {"SUIUSDT": market})
    assert not any("FORCE_EXIT" in tag for tag in asyncio.run(watcher.check_once(status))["actions"])


def test_watcher_receives_live_bbo_atr_and_triggers_step1_hedge_or_fails_closed_on_stale(execution, monkeypatch):
    now = 2_000_000
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time", lambda: now / 1000)
    market, status = _market_and_status(now)
    quotes = {}
    watcher = _watcher(execution, now, lambda: quotes)
    assert "STALE_OR_MISSING_BBO:SUIUSDT" in asyncio.run(watcher.check_once(status))["actions"]
    quotes["SUIUSDT"] = dict(market, timestamp_ms=now - 6_000)
    stale = asyncio.run(watcher.check_once(status))
    assert stale["market_lag_ms"]["SUIUSDT"] == 6_000
    assert "STALE_OR_MISSING_BBO:SUIUSDT" in stale["actions"]
    assert not execution[0].submitted_orders
    quotes["SUIUSDT"] = market
    result = asyncio.run(watcher.check_once(status))
    assert any(tag.startswith("ADAPTIVE_HEDGE_STEP1") for tag in result["actions"])
    order, = execution[0].submitted_orders
    assert order["type"] == "limit"
    assert order["params"]["postOnly"] is True
    assert order["params"]["positionSide"] == "SHORT"


@pytest.mark.parametrize(("old_bps", "trigger_bps", "expected"), [
    (47.44, 93.44, 186.88), (60.27, 92.59, 185.18), (104.57, 116.37, 232.74),
])
def test_emergency_sl_aligned_beyond_adaptive_hedge_trigger_in_shark_lock_ddn(old_bps, trigger_bps, expected):
    for side, sign in [("LONG", -1), ("SHORT", 1)]:
        adjusted, changed = align_emergency_sl_beyond_hedge_trigger(
            entry_price=100, sl_price=100 + sign * old_bps / 100, side=side,
            hedge_trigger_bps=trigger_bps,
        )
        assert changed and (adjusted - 100) * sign * 100 == pytest.approx(expected)
        assert align_emergency_sl_beyond_hedge_trigger(
            entry_price=100, sl_price=100 + sign * 3, side=side, hedge_trigger_bps=trigger_bps,
        ) == (100 + sign * 3, False)


def test_stage2_hold_escalation_eliminated_and_single_leg_ts0_not_expired(execution):
    _, _, locks, bridge = execution
    locks.ensure_lock_group("SUIUSDT", "LONG", 25_000, 0)
    snap = locks.compute_snapshot("SUIUSDT", .6194, 39_032, .6194, 0, 0, 1)
    bundle = _make_3pair_bundle(lock_snapshots={"SUIUSDT": snap})
    calls = []

    class ScreeningTransport:
        async def generate(self, request):
            calls.append(request.stage)
            assert request.stage == "stage1_screen"
            return LLMResponse(
                text=json.dumps(dict(market_regime_summary="Conflicting markets", action="HOLD",
                                     candidate_rationale="Higher timeframes conflict",
                                     hold_blocker_code="CONFLICTING_HTF_REGIME")),
                usage=UsageRecordV1(record_id=f"screen-{len(calls)}", decision_id=request.decision_id,
                                    stage=request.stage, transport=TransportChannel.GEMINI_INTERACTIONS,
                                    model_provider_id=request.model, request_status=RequestStatus.OK,
                                    latency_ms=1, timeout_ms=1000),
            )

    usage = UsageLedger(":memory:")
    orchestrator = DeterministicTradingOrchestrator(
        transport=ScreeningTransport(), ledger=usage, bridge=bridge, trading_style="shark-lock-ddn",
        allow_hedge=True, lock_ledger=locks,
    )
    async def cycles():
        for _ in range(10):
            audit = await orchestrator.run_decision_cycle(bundle, dry_run=True)
            assert audit.decision_payload["stage1_action"] == "HOLD"
            assert audit.decision_payload["stage1_blocker"] == "CONFLICTING_HTF_REGIME"
            assert audit.decision_payload["stage2_trigger_reason"] is None

    asyncio.run(cycles())
    assert calls == ["stage1_screen"] * 10
    usage.close()

    history = {}
    locked = {"SUIUSDT": dict(state="LOCK_RANGE_SCALP", lock_id="lock-1", lock_debt_vst=100)}
    assert select_stage2_lock_escalation(locked, now_ms=100, history=history)[0] == "SUIUSDT"
    assert select_stage2_lock_escalation(locked, now_ms=200, history=history) == (None, None)
    locked["SUIUSDT"]["lock_debt_vst"] = 125
    assert select_stage2_lock_escalation(locked, now_ms=300, history=history)[0] == "SUIUSDT"


def test_session_report_displays_effective_tier2_model_not_stale_default(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REAL_TRADING", "false")
    report_path = tmp_path / "session.md"
    events_path = tmp_path / "events.jsonl"
    args = build_parser().parse_args([
        "--tier2-model", "gemini-4-hydrogen-medium", "--transport", "mock", "--dry-run",
        "--duration-minutes", "0.01", "--cycle-interval-sec", "0.25",
        "--ledger-db", str(tmp_path / "usage.sqlite3"), "--order-ledger-db", str(tmp_path / "orders.sqlite3"),
        "--thesis-db", str(tmp_path / "thesis.sqlite3"), "--journal-path", str(tmp_path / "journal.jsonl"),
        "--session-summary-ram", str(tmp_path / "summary.json"), "--latest-session-ram", str(tmp_path / "latest.json"),
        "--shm-dir", str(tmp_path / "shm"), "--report-out", str(report_path), "--event-log-path", str(events_path),
    ])
    summary = asyncio.run(run_persistent_session(args))
    assert summary["model"] == summary["stage1_model"] == "gemini-4-hydrogen-medium"
    first_event = json.loads(events_path.read_text().splitlines()[0])
    assert first_event["event"] == "SESSION_START"
    assert first_event["tier2_model"] == "gemini-4-hydrogen-medium"
    assert "tier2_model=gemini-4-hydrogen-medium" in capsys.readouterr().out
    report = report_path.read_text()
    assert "TIER2_MODEL=gemini-4-hydrogen-medium" in report
    assert "EFFECTIVE_MODELS=gemini-4-hydrogen-medium" in report
    assert "gemini-4-carbon" not in report
