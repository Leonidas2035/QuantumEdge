"""Offline verification suite for Blocks 1-5:
  1. `reconcile_fills_by_cursor` string/JSON payload hardening & separated critic SL/EV brief;
  2. `HYBRID_VOL_CORE_PYRAMID_CPPI` (5 pillars, <=40% Vol Core, Profit Pyramid <=80%, CPPI brake);
  3. `LIMIT_RUNAWAY >= 45 bps` -> Alarm Wakeup -> `CANCEL_AND_MARKET` via PolicyBridge & MCP;
  4. Entry cutoff block `<= 30 min` before session end (6h to 30d sessions);
  5. `TradingJournal` RAM/backup lifecycle + Rolling Context Compaction (`>=50` wakeups / `>=75k` tokens);
  6. Deterministic 6-profile `run_management_arena.py` E2E run (`0` LLM calls).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any

import pytest

from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import (
    PositionProtectionWatcher,
    reconcile_fills_by_cursor,
)
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer
from quantum_edge_core.orchestrator.trade_management import (
    PairBudgetEnvelope,
    compute_core_position_plan,
    compute_cppi_multiplier,
    evaluate_limit_order_lifecycle,
    evaluate_orthogonal_pillars,
    evaluate_pyramid_add,
    evaluate_stepped_profit_protection,
    is_within_entry_cutoff_window,
)
from quantum_edge_core.orchestrator.trading_journal import TradingJournal
from quantum_edge_ml.model_router.deterministic_risk_context import (
    build_deterministic_risk_brief,
    format_deterministic_risk_brief,
)
from test_v4_stage4_hermes_dna_and_lock_routing import _make_3pair_bundle
from tools import qe_hermes_mcp_server as mcp
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_hermes_live_director import (
    HermesLiveDirectorOrchestrator,
    evaluate_alarm_trigger_on_snapshot,
    validate_and_bootstrap_hermes_home,
)
from tools.run_management_arena import PROFILE_IDS, VENUE_IDS, run_management_arena


def _build_paper_stack(tmp_path: Path) -> tuple[PaperExchangeClient, OrderLedger, LockLedgerV1, OrderThesisFSMStore, HarnessBridge, PositionProtectionWatcher]:
    os.environ["REAL_TRADING"] = "false"
    client = PaperExchangeClient()
    client._qe_sandbox_verified = True  # type: ignore[attr-defined]
    db_path = tmp_path / "orders.sqlite3"
    order_ledger = OrderLedger(db_path)
    lock_ledger = LockLedgerV1(order_ledger)
    order_fsm = OrderThesisFSMStore(db_path)
    risk_cfg = RiskConfig.for_qe_isolated_50x(symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"))
    risk_guard = LeanRiskGuard(risk_cfg)
    executor = LeanExecutor(
        client,
        order_ledger,
        risk_guard,
        order_fsm=order_fsm,
        limit_order_ttl_sec=7200.0,
    )
    bridge = HarnessBridge(executor, journal_path=tmp_path / "journal.jsonl")
    watcher = PositionProtectionWatcher(
        client,
        bridge,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        stale_limit_hard_ttl_sec=7200.0,
        limit_runaway_bps=45.0,
        enable_stepped_profit_protection=True,
        venue_profile=build_venue_profile("BINGX_VST"),
        order_fsm=order_fsm,
        order_ledger=order_ledger,
        lock_ledger=lock_ledger,
        dry_run=True,
    )
    return client, order_ledger, lock_ledger, order_fsm, bridge, watcher


def test_block1_reconcile_fills_handles_string_payloads_and_critic_separates_sl(tmp_path: Path) -> None:
    _, order_ledger, lock_ledger, order_fsm, _, _ = _build_paper_stack(tmp_path)
    now_ms = 1_785_000_000_000

    # 1) Stringified JSON payloads & stringified `info` / `fee` fields (exact 6h-soak crash vector)
    fills_json_str = json.dumps(
        [
            {
                "id": "fill-close-101",
                "order": "ord-9001",
                "timestamp": now_ms + 5000,
                "side": "sell",
                "amount": 2.0,
                "price": 612.0,
                "fee": json.dumps({"cost": "0.612", "currency": "VST"}),
                "info": json.dumps(
                    {
                        "positionSide": "LONG",
                        "orderId": "ord-9001",
                        "commission": "0.612",
                    }
                ),
            }
        ]
    )
    income_envelope_with_str_info = json.dumps(
        {
            "code": 0,
            "data": [
                {
                    "incomeType": "REALIZED_PNL",
                    "income": "24.0",
                    "time": now_ms + 5000,
                    "info": json.dumps({"orderId": "ord-9001", "incomeType": "REALIZED_PNL", "income": "24.0"}),
                },
                json.dumps(
                    {
                        "tranId": "fund-77",
                        "incomeType": "FUNDING_FEE",
                        "income": "-0.35",
                        "time": now_ms + 6000,
                        "positionSide": "LONG",
                        "info": "raw_non_json_string_must_not_crash",
                    }
                ),
            ],
        }
    )

    res = reconcile_fills_by_cursor(
        lock_ledger,
        order_ledger,
        "BNBUSDT",
        fills_json_str,
        income_envelope_with_str_info,
        avg_entry_by_side={"LONG": 600.0},
        order_fsm=order_fsm,
        session_start_ms=now_ms,
    )
    assert res["fills_applied"] == 1
    assert res["funding_applied"] == 1
    assert res["quarantined_fills_count"] == 0

    # Empty string `data: ""` envelope from BingX VST must also return 0 errors cleanly
    empty_res = reconcile_fills_by_cursor(
        lock_ledger,
        order_ledger,
        "BNBUSDT",
        "",
        {"code": 0, "data": ""},
        avg_entry_by_side={},
        session_start_ms=now_ms,
    )
    assert empty_res["fills_applied"] == 0 and empty_res["funding_applied"] == 0

    closed = order_ledger.list_closed_trades(symbols=["BNBUSDT"])
    assert any(r["trade_id"] == "fill:BNBUSDT:fill-close-101" and r["realized_net_pnl_vst"] == pytest.approx(24.0 - 0.612) for r in closed)

    # 2) Deterministic risk brief: requested_sl vs emergency_sl + net_r >= 1.0 + passes_ev_floor
    brief_ok = build_deterministic_risk_brief(
        "BNBUSDT",
        "LONG",
        entry_price=600.0,
        sl_price=596.4,  # 60 bps planned invalidation
        tp_price=612.0,  # 200 bps TP
        leverage=25,
        venue_id="BINGX_VST",
        emergency_sl_price=585.0,  # 250 bps wide emergency stop beyond hedge trigger
        scenario_eval={"passes_ev_floor": True},
    )
    assert brief_ok["requested_sl_price"] == pytest.approx(596.4)
    assert brief_ok["requested_sl_dist_bps"] == pytest.approx(60.0)
    assert brief_ok["emergency_sl_price"] == pytest.approx(585.0)
    assert brief_ok["emergency_sl_dist_bps"] == pytest.approx(250.0)
    assert brief_ok["has_separate_emergency_sl"] is True
    assert brief_ok["net_r_multiple"] >= 1.0
    assert brief_ok["positive_ev_after_costs"] is True
    formatted = format_deterministic_risk_brief(brief_ok)
    assert "requested_sl_price=596.4" in formatted and "emergency_sl_price=585.0" in formatted

    # Sub-1.0 net R-multiple or failed scenario_eval floor -> positive_ev_after_costs=False
    brief_low_r = build_deterministic_risk_brief(
        "BNBUSDT",
        "LONG",
        entry_price=600.0,
        sl_price=594.0,  # 100 bps SL
        tp_price=604.2,  # 70 bps TP -> positive gross gain, but net_r_multiple < 1.0
        leverage=25,
        venue_id="BINGX_MAINNET",
    )
    assert 0.0 < brief_low_r["net_r_multiple"] < 1.0
    assert brief_low_r["positive_ev_after_costs"] is False

    brief_floor_fail = build_deterministic_risk_brief(
        "BNBUSDT",
        "LONG",
        entry_price=600.0,
        sl_price=596.4,
        tp_price=612.0,
        leverage=25,
        venue_id="BINGX_MAINNET",
        scenario_eval={"passes_ev_floor": False},
    )
    assert brief_floor_fail["net_r_multiple"] >= 1.0
    assert brief_floor_fail["passes_ev_floor"] is False
    assert brief_floor_fail["positive_ev_after_costs"] is False


def test_block2_five_pillars_vol_core_pyramiding_and_cppi_brakes() -> None:
    env = PairBudgetEnvelope(pair_budget_vst=1000.0)
    venue = build_venue_profile("BINGX_MAINNET")

    # 1) 5 Orthogonal Conviction Pillars
    p_hold = evaluate_orthogonal_pillars(
        side="LONG",
        tactic="T1_TREND_PULLBACK",
        htf_1d_di_diff=-12.0,
        htf_4h_di_diff=-15.0,
        btc_4h_regime="DOWN",
        l2_imbalance=-0.10,
        cvd_delta=-50.0,
        ev_net_bps=12.0,
        net_r_multiple=1.8,
    )
    assert p_hold.score <= 2 and p_hold.conviction_tier == "HOLD"

    p_tier_c = evaluate_orthogonal_pillars(
        side="LONG",
        tactic="T1_TREND_PULLBACK",
        htf_aligned_override=True,
        orderflow_override=True,
        crowd_override=False,
        ev_math_override=True,
        vol_regime_override=False,
    )
    assert p_tier_c.score == 3 and p_tier_c.conviction_tier == "TIER_C"
    assert p_tier_c.max_margin_pct == pytest.approx(0.20)
    assert p_tier_c.pyramid_allowed is False

    p_tier_a = evaluate_orthogonal_pillars(
        side="LONG",
        tactic="T1_TREND_PULLBACK",
        htf_1d_di_diff=18.0,
        htf_4h_di_diff=22.0,
        btc_4h_regime="UP",
        btc_4h_ret_bps=85.0,
        l2_imbalance=0.14,
        cvd_delta=420.0,
        wall_support=True,
        oi_delta_pct=0.8,
        liq_magnet_aligned=True,
        funding_rate_bps=0.5,
        ev_net_bps=28.0,
        net_r_multiple=1.9,
        atr_ratio=1.1,
        hmm_up_prob=0.68,
        adx_15m=26.0,
    )
    assert p_tier_a.score == 5 and p_tier_a.conviction_tier == "TIER_A"
    assert p_tier_a.max_margin_pct == pytest.approx(0.40)
    assert p_tier_a.pyramid_allowed is True

    # 2) CPPI Drawdown Brake at <10%, 10..15%, 15..19.9%, >=20%
    c0 = compute_cppi_multiplier(envelope=env, drawdown_pct=6.5)
    c10 = compute_cppi_multiplier(envelope=env, drawdown_pct=12.0)
    c15 = compute_cppi_multiplier(envelope=env, drawdown_pct=17.5)
    c20 = compute_cppi_multiplier(envelope=env, drawdown_pct=20.5)
    assert (c0.multiplier, c0.regime) == (1.0, "NORMAL")
    assert (c10.multiplier, c10.regime) == (0.5, "CPPI_HALF")
    assert (c15.multiplier, c15.regime) == (0.25, "CPPI_QUARTER")
    assert (c20.multiplier, c20.regime, c20.allow_new_entries) == (0.0, "COOLDOWN_ONLY_REDUCE", False)

    # 3) Volatility-Targeted Core Sizing <= 40% margin & <= 1R, unaffected by wide emergency_sl
    core_1 = compute_core_position_plan(
        symbol="BNBUSDT",
        side="LONG",
        entry_price=600.0,
        requested_sl_price=596.4,  # 60 bps (< 145.8 bps 50x liq)
        tp_price=612.0,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
    )
    core_with_wide_emerg = compute_core_position_plan(
        symbol="BNBUSDT",
        side="LONG",
        entry_price=600.0,
        requested_sl_price=596.4,
        emergency_sl_price=570.0,  # 500 bps catastrophe stop must NOT distort core sizing
        tp_price=612.0,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
    )
    assert core_1.approved is True
    assert core_1.liq_before_sl is False
    assert core_1.margin_vst <= 400.0 + 1e-6
    assert core_1.margin_pct_of_budget <= 0.40 + 1e-6
    assert core_1.planned_risk_r <= 1.05
    assert core_1.qty == pytest.approx(core_with_wide_emerg.qty)

    # Wide requested_sl (140 bps) automatically steps down from 50x to safe leverage so liq_before_sl == False
    core_wide_sl = compute_core_position_plan(
        symbol="BNBUSDT",
        side="LONG",
        entry_price=600.0,
        requested_sl_price=591.6,  # 140 bps -> unsafe at 50x, safe at <=35x/25x
        tp_price=620.0,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
        preferred_leverage=50,
    )
    assert core_wide_sl.approved is True
    assert core_wide_sl.leverage < 50
    assert core_wide_sl.liq_before_sl is False

    # 4) Profit-Funded Pyramiding: rejected before +0.8R or before SL >= +0.25R; approved up to <=80% after both
    pyr_early = evaluate_pyramid_add(
        symbol="BNBUSDT",
        side="LONG",
        base_entry_price=600.0,
        base_initial_sl_price=594.0,  # 1R = $6.0
        base_current_sl_price=602.0,  # +0.33R SL
        base_qty=12.0,
        base_margin_vst=380.0,
        current_mark_price=603.0,  # +0.50R (< +0.80R)
        add_sl_price=602.0,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
    )
    assert pyr_early.approved is False and pyr_early.reject_reason == "BASE_LEG_BELOW_0_8R_PROFIT"

    pyr_unlocked_sl = evaluate_pyramid_add(
        symbol="BNBUSDT",
        side="LONG",
        base_entry_price=600.0,
        base_initial_sl_price=594.0,
        base_current_sl_price=600.5,  # +0.08R (< +0.25R)
        base_qty=12.0,
        base_margin_vst=380.0,
        current_mark_price=606.0,  # +1.0R
        add_sl_price=600.5,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
    )
    assert pyr_unlocked_sl.approved is False and pyr_unlocked_sl.reject_reason == "BASE_SL_NOT_LOCKED_AT_0_25R"

    pyr_ok = evaluate_pyramid_add(
        symbol="BNBUSDT",
        side="LONG",
        base_entry_price=600.0,
        base_initial_sl_price=594.0,  # 1R = $6.0
        base_current_sl_price=602.4,  # +0.40R locked profit (>= +0.25R)
        base_qty=15.0,
        base_margin_vst=400.0,  # 40% Core
        current_mark_price=606.0,  # +1.00R (>= +0.80R)
        add_sl_price=602.4,
        pillars=p_tier_a,
        cppi=c0,
        envelope=env,
        venue_profile=venue,
        preferred_leverage=25,
    )
    assert pyr_ok.approved is True
    assert pyr_ok.liq_before_sl is False
    assert 400.0 < pyr_ok.combined_margin_vst <= 800.0
    assert pyr_ok.combined_margin_pct <= 0.80 + 1e-6

    # Stepped profit protection at >= +0.7R
    stepped = evaluate_stepped_profit_protection(
        side="LONG",
        entry_price=600.0,
        current_mark_price=604.8,  # +0.80R on $6 SL
        initial_sl_price=594.0,
        current_sl_price=594.0,
        current_qty=10.0,
        partial_tp_done=False,
    )
    assert stepped.action == "PARTIAL_TP_AND_LOCK_SL"
    assert stepped.close_qty == pytest.approx(5.0)
    assert stepped.new_sl_price == pytest.approx(601.8)  # +0.30R


def test_block2_and_4_limit_runaway_alarm_wakeup_and_cancel_and_market(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, lock_ledger, _, bridge, watcher = _build_paper_stack(tmp_path)
    journal = TradingJournal(ram_dir=tmp_path / "ram_journal")
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "bridge.token",
        allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=build_venue_profile("BINGX_VST"),
        watcher=watcher,
        trading_journal=journal,
        dry_run=True,
    )
    bundle = _make_3pair_bundle()
    bundle.vst_status["open_positions"] = []
    bundle.vst_status["open_orders"] = []
    # Set BNBUSDT price to 600.0
    bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["last_price"] = 600.0
    bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["bid"] = 599.7
    bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["ask"] = 600.3
    server.publish(bundle)

    async def _bcall(route: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(mcp.bridge_call, route, payload)

    async def _run_scenario() -> None:
        await server.start()
        try:
            monkeypatch.setenv("QE_POLICY_BRIDGE_URL", f"http://127.0.0.1:{server.port}")
            monkeypatch.setenv("QE_POLICY_BRIDGE_TOKEN_FILE", str(server.token_file))

            # Verify MCP 4-tool schema stays strictly under 800 tokens
            assert estimate_gemini_sp_tokens(json.dumps(mcp.TOOLS, separators=(",", ":"))) < 800

            snap1 = await _bcall("/v1/snapshot")
            assert snap1["snapshot_id"] == bundle.snapshot_id

            # 1) Submit initial resting LIMIT entry + TradingJournal card
            sub_lim = await _bcall(
                "/v1/policy",
                {
                    "kind": "SUBMIT_TRADE_INTENT",
                    "idempotency_key": "lim-bnb-1",
                    "snapshot_id": snap1["snapshot_id"],
                    "symbol": "BNBUSDT",
                    "payload": {
                        "symbol": "BNBUSDT",
                        "action": "OPEN_LONG",
                        "order_type": "LIMIT",
                        "entry_price": 599.0,
                        "sl_price": 594.0,
                        "tp_price": 612.0,
                        "margin_vst": 250.0,
                        "leverage": 20,
                        "confidence": 0.85,
                        "regime_read": "Bullish 4h structure",
                        "primary_edge": "Orderflow + LiqMap magnet above",
                        "counter_thesis": "BTC 15m pullback risk",
                        "journal_entry": {
                            "plan_id": "plan-bnb-runaway-1",
                            "tactic": "T2_BREAKOUT_INTERCEPT",
                            "conviction_tier": "TIER_A",
                            "pillars_passed": [
                                "htf_leader_alignment",
                                "leading_orderflow",
                                "crowd_positioning",
                                "execution_ev_math",
                                "volatility_regime_fit",
                            ],
                            "entry_thesis": "Breakout pullback limit at 599.0",
                            "tp_plan": "50% at +0.7R, trail runner",
                            "contingency_plan": "If runaway >= 45 bps without fill -> CANCEL_AND_MARKET",
                        },
                    },
                    "rationale": "Place limit entry",
                },
            )
            assert sub_lim["ok"] is True and sub_lim["code"] == "ORDER_ACCEPTED"
            assert len(client.submitted_orders) == 1
            lim_oid = client.submitted_orders[0]["id"]

            # Schedule alarm wakeup with limit_runaway_bps=45
            sched_res = await _bcall(
                "/v1/wakeup",
                {
                    "wake_in_sec": 300.0,
                    "on_fill": True,
                    "limit_runaway_bps": 45.0,
                    "price_triggers": [{"symbol": "BNBUSDT", "op": ">=", "price": 615.0}],
                    "reason": "Wait for 599.0 fill or 45 bps runaway",
                },
            )
            assert sched_res["ok"] is True and sched_res["code"] == "WAKEUP_SCHEDULED"

            # Record resting limit on exchange status and advance age by 10 minutes (600s < 7200s hard-TTL)
            now_ms = int(time.time() * 1000)
            bundle.vst_status["open_orders"] = [
                {
                    "id": lim_oid,
                    "symbol": "BNBUSDT",
                    "side": "buy",
                    "positionSide": "LONG",
                    "type": "LIMIT",
                    "rawType": "LIMIT",
                    "price": 599.0,
                    "amount": 8.0,
                    "reduceOnly": False,
                    "timestamp": now_ms - 600_000,  # 10 min old: old 6m TTL would have killed it; 7200s keeps it alive!
                    "clientOrderId": "qe-director-lim1",
                }
            ]
            # Market moves up to 602.3 (+55.1 bps above 599.0 limit!) without filling
            bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["last_price"] = 602.3
            bundle.snapshot_id = "snap-runaway-2"
            watcher.update_market_data("BNBUSDT", {"mark_price": 602.3, "timestamp_ms": now_ms})
            w_res = await watcher.check_once(bundle.vst_status)
            assert not any("EXPIRED_STALE_LIMIT" in a or "DRY_WOULD_EXPIRE_LIMIT" in a for a in w_res["actions"])
            assert any(a.startswith(f"LIMIT_RUNAWAY:BNBUSDT:{lim_oid}:") for a in w_res["actions"])

            server.publish(bundle)
            snap2 = await _bcall("/v1/snapshot")
            assert "LIMIT_RUNAWAY" in snap2["wake_reason"]
            assert snap2["trading_journal"]["active_count"] == 1

            # 2) Alarm evaluator immediately wakes Hermes on LIMIT_RUNAWAY >= 45 bps (after just 4s of sleep)
            fired, wake_reason = evaluate_alarm_trigger_on_snapshot(
                snap2,
                baseline_positions={},
                baseline_limit_ids={lim_oid},
                elapsed_sleep_sec=4.0,
            )
            assert fired is True and wake_reason.startswith(f"LIMIT_RUNAWAY:BNBUSDT:{lim_oid}:")

            # 3) Hermes executes CANCEL_AND_MARKET via MANAGE_LIMIT_ORDER
            intercept_res = await _bcall(
                "/v1/policy",
                {
                    "kind": "MANAGE_LIMIT_ORDER",
                    "idempotency_key": "intercept-bnb-2",
                    "snapshot_id": snap2["snapshot_id"],
                    "symbol": "BNBUSDT",
                    "payload": {
                        "directive": "CANCEL_AND_MARKET",
                        "order_id": lim_oid,
                        "plan_id": "plan-bnb-runaway-1",
                        "symbol": "BNBUSDT",
                        "action": "OPEN_LONG",
                        "sl_price": 597.0,
                        "tp_price": 614.0,
                        "margin_vst": 250.0,
                        "leverage": 20,
                        "confidence": 0.86,
                        "regime_read": "Confirmed impulse breakout",
                        "primary_edge": "Runaway > 45 bps with remaining R:R > 1.8",
                        "counter_thesis": "Taker spread paid on entry",
                    },
                    "rationale": "Cancel unfilled limit and enter market on confirmed breakout",
                },
            )
            assert intercept_res["ok"] is True
            assert intercept_res["code"] == "CANCELLED_AND_MARKET_SUBMITTED"
            assert len(client.cancelled_orders) == 1 and client.cancelled_orders[0]["id"] == lim_oid
            assert len(client.submitted_orders) == 2
            assert client.submitted_orders[1]["type"] == "market"

            updated_plan = journal.get_entry("plan-bnb-runaway-1")
            assert updated_plan is not None
            assert updated_plan.status == "ACTIVE"
            assert updated_plan.order_type == "MARKET"

            # 4) Pure journal update via qe_journal_update causes 0 additional exchange orders
            j_upd = await _bcall(
                "/v1/journal",
                {
                    "plan_id": "plan-bnb-runaway-1",
                    "tp_plan": "Take 50% at 608.5 (+0.7R), lock SL at 604.2",
                    "outcome_notes": "Market intercept filled cleanly",
                },
            )
            assert j_upd["ok"] is True and j_upd["code"] == "JOURNAL_UPDATED"
            assert len(client.submitted_orders) == 2
        finally:
            await server.close()

    asyncio.run(_run_scenario())


def test_block2_session_end_entry_cutoff_blocks_new_entries_allows_closes(tmp_path: Path) -> None:
    # 1) Pure function verification for 6h (360m) and 30d (43,200m) sessions
    blocked_6h_early, _ = is_within_entry_cutoff_window(
        remaining_sec=45 * 60,
        no_new_entries_before_end_min=30.0,
        total_duration_sec=360 * 60,
    )
    blocked_6h_late, reason_late = is_within_entry_cutoff_window(
        remaining_sec=25 * 60,
        no_new_entries_before_end_min=30.0,
        total_duration_sec=360 * 60,
    )
    blocked_30d_late, _ = is_within_entry_cutoff_window(
        remaining_sec=18 * 60,
        no_new_entries_before_end_min=30.0,
        total_duration_sec=30 * 86_400,
    )
    assert blocked_6h_early is False
    assert blocked_6h_late is True and "NO_NEW_ENTRIES_BEFORE_SESSION_END" in reason_late
    assert blocked_30d_late is True

    # 2) PolicyBridge enforcement: blocks OPEN_LONG, allows CLOSE_LONG during final 30 minutes
    client, _, lock_ledger, _, bridge, watcher = _build_paper_stack(tmp_path)
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "cutoff.token",
        allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=build_venue_profile("BINGX_VST"),
        watcher=watcher,
        session_deadline_mono=time.monotonic() + 20 * 60,  # 20 min left (<= 30 min cutoff)
        session_duration_sec=6 * 3600,  # 6-hour session
        no_new_entries_before_end_min=30.0,
        dry_run=True,
    )
    bundle = _make_3pair_bundle(all_6_legs_occupied=False)
    bundle.vst_status["open_positions"] = [
        {
            "symbol": "BNBUSDT",
            "positionSide": "LONG",
            "side": "LONG",
            "contracts": 5.0,
            "entry_price": 600.0,
            "mark_price": 605.0,
            "unrealized_pnl": 25.0,
            "leverage": 20,
        }
    ]
    bundle.vst_status["open_orders"] = []
    server.publish(bundle)
    snap = server.snapshot()
    assert snap["entry_cutoff_active"] is True

    from quantum_edge_core.orchestrator.policy_bridge import PolicyBridgeRequestV1

    open_req = PolicyBridgeRequestV1(
        kind="SUBMIT_TRADE_INTENT",
        idempotency_key="cutoff-open-1",
        snapshot_id=bundle.snapshot_id,
        symbol="LINKUSDT",
        payload={
            "symbol": "LINKUSDT",
            "action": "OPEN_LONG",
            "order_type": "MARKET",
            "sl_price": 13.5,
            "tp_price": 15.0,
            "margin_vst": 100.0,
            "leverage": 10,
            "confidence": 0.85,
            "regime_read": "Bullish trend",
            "primary_edge": "Breakout setup",
            "counter_thesis": "Late session",
        },
        rationale="Attempt new entry inside 30m cutoff",
    )
    res_open = server._apply(open_req)
    assert res_open["ok"] is False
    assert res_open["code"] == "NO_NEW_ENTRIES_BEFORE_SESSION_END"
    assert len(client.submitted_orders) == 0

    close_req = PolicyBridgeRequestV1(
        kind="SUBMIT_TRADE_INTENT",
        idempotency_key="cutoff-close-1",
        snapshot_id=bundle.snapshot_id,
        symbol="BNBUSDT",
        payload={
            "symbol": "BNBUSDT",
            "action": "CLOSE_LONG",
            "order_type": "MARKET",
            "confidence": 0.90,
            "regime_read": "Session ending wind-down",
            "primary_edge": "Harvest profit before session end",
            "counter_thesis": "None",
        },
        rationale="Harvest profit inside cutoff window",
    )
    res_close = server._apply(close_req)
    assert res_close["ok"] is True and res_close["code"] == "ORDER_ACCEPTED"
    assert len(client.submitted_orders) == 1


def test_block4_trading_journal_lifecycle_isolated_home_and_rolling_compaction(tmp_path: Path) -> None:
    # Protect sentinel `.hermes` directory and verify isolated bootstrap refuses it
    fake_dot_hermes = tmp_path / ".hermes"
    fake_dot_hermes.mkdir()
    marker = fake_dot_hermes / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing profile"):
        validate_and_bootstrap_hermes_home(fake_dot_hermes, allow_temp_test_dir=True)
    assert marker.read_text(encoding="utf-8") == "untouched"

    iso_home = tmp_path / "hermes_live_director_test"
    boot = validate_and_bootstrap_hermes_home(
        iso_home,
        model="gemini-4-hydrogen-medium",
        allow_temp_test_dir=True,
    )
    assert boot["static_est_tokens"] <= 3000
    assert boot["mcp_schema_est_tokens"] < 800

    ram_journal_dir = tmp_path / "shm_journal"
    backup_dir = tmp_path / "reports_backup"
    journal = TradingJournal(ram_dir=ram_journal_dir, backup_dir=backup_dir)
    journal.upsert_entry(
        {
            "plan_id": "plan-sui-001",
            "symbol": "SUIUSDT",
            "side": "LONG",
            "tactic": "T1_TREND_PULLBACK",
            "conviction_tier": "TIER_A",
            "pillars_passed": [
                "htf_leader_alignment",
                "leading_orderflow",
                "crowd_positioning",
                "execution_ev_math",
                "volatility_regime_fit",
            ],
            "status": "ACTIVE",
            "market_context": {"px": 0.68, "regime": "UP", "adx15": 27.4},
            "entry_thesis": "4h trend pullback into demand zone",
            "order_type": "LIMIT",
            "tp_plan": "50% at 0.695, runner to 0.715",
            "contingency_plan": "Exit if 4h closes below 0.671",
        }
    )
    assert (ram_journal_dir / "trading_journal.json").is_file()
    assert (ram_journal_dir / "trading_journal.md").is_file()
    assert "plan-sui-001" in (ram_journal_dir / "trading_journal.md").read_text(encoding="utf-8")

    observed_prompts: list[tuple[str, str]] = []

    def _mock_hermes_runner(session_id: str, prompt: str, _ram_dir: Path) -> tuple[int, int]:
        observed_prompts.append((session_id, prompt))
        return 0, 26_000  # 3 turns * 26k = 78k tokens (>= 75k threshold)

    director = HermesLiveDirectorOrchestrator(
        hermes_home=iso_home,
        journal=journal,
        max_wakeups_before_compact=50,
        max_tokens_before_compact=75_000,
        backup_reports_dir=backup_dir,
        turn_runner=_mock_hermes_runner,
    )

    # Turns 1..3 run in epoch 1 (`qe-live-director-e001`), reaching 78k tokens after Turn 3
    r1 = director.run_single_wakeup_turn("INITIAL_SESSION_START")
    r2 = director.run_single_wakeup_turn("TIMER_EXPIRED:180s")
    r3 = director.run_single_wakeup_turn("PRICE_TRIGGER:SUIUSDT>=0.69")
    assert r1.session_id == r2.session_id == r3.session_id == "qe-live-director-e001"
    assert not r1.compacted_before_turn and not r3.compacted_before_turn

    # Turn 4 sees cumulative_tokens_in_epoch == 78,000 >= 75,000 -> compacts & rotates to e002!
    r4 = director.run_single_wakeup_turn("FILL_DETECTED:SUIUSDT:LONG:qty=500")
    assert r4.compacted_before_turn is True
    assert r4.session_id == "qe-live-director-e002"
    assert director.epoch == 2
    assert len(director.compaction_checkpoints) == 1
    assert (backup_dir / "trading_journal.json").is_file()
    assert (backup_dir / "trading_journal.md").is_file()
    # Fresh epoch prompt seamlessly embeds the active Trading Journal plan
    assert "BOOTSTRAP EPOCH #2" in observed_prompts[-1][1]
    assert "plan-sui-001" in observed_prompts[-1][1]

    # Also verify wakeup-count compaction (>= 50 wakeups when per-turn tokens are low; r4 was turn 1 of epoch 2)
    director.turn_runner = lambda sid, prm, _rd: (0, 200)
    for i in range(49):
        director.run_single_wakeup_turn(f"TICK_{i}")
    # Now wakeups_in_epoch == 50 (>= 50) -> next turn compacts & rotates to e003
    r_w50 = director.run_single_wakeup_turn("POST_50_WAKEUPS")
    assert r_w50.compacted_before_turn is True
    assert r_w50.session_id == "qe-live-director-e003"


def test_block3_and_5_management_arena_end_to_end_offline(tmp_path: Path) -> None:
    os.environ["REAL_TRADING"] = "false"
    dataset_dir = Path("data/arena_7d_7pairs")
    assert dataset_dir.is_dir(), "Historical 1m dataset data/arena_7d_7pairs must exist"

    out_dir = tmp_path / "mgmt_arena_test"
    report = run_management_arena(
        source_dataset_dir=dataset_dir,
        out_dir=out_dir,
        symbols=["BNBUSDT", "LINKUSDT"],
        scan_step_minutes=120,
        horizon_minutes=180,
    )
    assert report["llm_calls"] == 0
    assert report["real_trading"] is False
    assert report["signals_count"] >= 10
    assert (out_dir / "management_arena_report.json").is_file()
    assert (out_dir / "management_arena_leaderboard.md").is_file()

    for venue_id in VENUE_IDS:
        v_data = report["venues"][venue_id]
        assert v_data["winner_profile_id"] in PROFILE_IDS
        prof_ids = [r["profile_id"] for r in v_data["results"]]
        assert tuple(prof_ids) == PROFILE_IDS
        m5 = next(r for r in v_data["results"] if r["profile_id"] == "M5_HYBRID_CORE_PYRAMID_5P_CPPI")
        assert m5["liquidations_count"] == 0
