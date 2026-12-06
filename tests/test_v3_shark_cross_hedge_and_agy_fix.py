"""Offline execution and session checks for the VST-only CROSS profile."""
import asyncio
import json
from unittest.mock import Mock

import pytest

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.execution.bingx_vst_adapter import ensure_vst_margin_mode
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tests.test_qe09_local_llm_router_and_qlora import _CountingCloudTransport
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import build_parser

STYLE = "shark-cross-hedge"


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.setenv("REAL_TRADING", "false")
    cfg = RiskConfig(trading_style=STYLE, max_open_positions=6)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.db")
    executor = LeanExecutor(PaperExchangeClient(), OrderLedger(tmp_path / "orders.db"),
                            risk_guard=LeanRiskGuard(cfg), order_fsm=fsm, allow_hedge=True,
                            no_llm_loss_close=True, margin_mode="CROSS")
    yield HarnessBridge(executor, tmp_path / "journal.jsonl")
    fsm.close()


def position(side="LONG", pnl=-50):
    return dict(symbol="BNBUSDT", positionSide=side, contracts=2, leverage=50,
                mark_price=99, entry_price=100, unrealized_pnl=pnl)


def test_cross_margin_mode_set_idempotently_and_disables_isolated_liq_panic(bridge, monkeypatch):
    client = bridge.executor.exchange_client
    client.set_margin_mode = Mock(side_effect=RuntimeError("margin type not modified"))
    assert ensure_vst_margin_mode(client, "BNBUSDT", "CROSS")["status"] == "already_set"
    assert ensure_vst_margin_mode(client, "BNBUSDT", "CROSS")["status"] == "cached"
    client.set_margin_mode.assert_called_once_with("CROSSED", "BNB/USDT:USDT")
    watcher = PositionProtectionWatcher(client, bridge, margin_mode="CROSS", dry_run=True)
    monkeypatch.setattr(type(watcher.venue_profile), "calc_isolated_liquidation",
                        lambda *a, **kw: pytest.fail("isolated liquidation used in CROSS"))
    snap = {"open_positions": [position()], "open_orders": []}
    assert not asyncio.run(watcher.check_once(snap))["actions"]
    snap["open_positions"][0]["liquidation_price"] = 98.5
    assert "EMERGENCY_CLOSE_LONG:BNBUSDT" in asyncio.run(watcher.check_once(snap))["actions"]
    del snap["open_positions"][0]["liquidation_price"]
    snap["account_drawdown_pct"] = 35
    assert "EMERGENCY_CLOSE_LONG:BNBUSDT" in asyncio.run(watcher.check_once(snap))["actions"]


def test_dual_leg_fsm_and_risk_guard_allow_opposing_hedge_on_losing_leg(bridge):
    def enter(side):
        dec = TradeDecision(decision_id=side, action=f"OPEN_{side}", symbol="BNBUSDT",
                            sl_price=90 if side == "LONG" else 110, leverage=50, margin_vst=500,
                            order_type="MARKET", reason="hedge")
        return bridge.submit_decision(dec, 100, open_positions=[position()], open_orders=[])
    assert enter("SHORT").status == "SUBMITTED"
    assert enter("SHORT").error == "SAME_SIDE_LEG_ALREADY_OPEN"
    assert enter("LONG").error == "SAME_SIDE_LEG_ALREADY_OPEN"
    assert bridge.executor.order_fsm.has_active_thesis("BNBUSDT", "SHORT")


def test_shark_mode_bypasses_pre_llm_ev_and_htf_blocks_and_blocks_loss_close(bridge, tmp_path, monkeypatch):
    bundle = _make_4pair_bundle(open_positions=[position(pnl=-20)])
    bundle.contexts_by_symbol = {"BNBUSDT": bundle.contexts_by_symbol["SOLUSDT"]}
    bundle.market_leader = {"btc_4h_regime": "DOWN", "btc_4h_p_down": .95}
    hold = dict(market_regime_summary="Range", action="HOLD", hold_blocker_code="NEGATIVE_EV_NET",
                candidate_rationale="Negative EV", confidence=.8)
    close = dict(regime_read="Sideways range", primary_edge="adverse move", counter_thesis="reversal",
                 symbol="BNBUSDT", action="CLOSE_LONG", confidence=.8)
    with UsageLedger(tmp_path / "usage") as ledger, ThesisMemoryStore(tmp_path / "theses") as store:
        transport = _CountingCloudTransport(ledger, [json.dumps(hold), json.dumps(close)])
        assembler = PrefixContextAssembler(thesis_store=store, trading_style=STYLE)
        prompt = assembler.assemble_stage1(bundle=bundle, trigger_summary="test")
        assert "LONG=OPEN(uPnL=-20),SHORT=FREE" in prompt.p2_dynamic
        assert estimate_gemini_sp_tokens(prompt.p0_static + prompt.p1_slow) <= 8000
        orch = DeterministicTradingOrchestrator(transport=transport, ledger=ledger, bridge=bridge,
                assembler=assembler, trading_style=STYLE, allow_hedge=True, no_llm_loss_close=True)
        audit = asyncio.run(orch.run_decision_cycle(bundle))
        assert transport.stages[-1] == "stage2_drill"
        assert audit.validator_reason == "BLOCKED_NO_LOSS_CLOSE_SHARK"
        assert not bridge.executor.exchange_client.submitted_orders

        from quantum_edge_core.contracts.optimization import SymbolScenariosV1
        from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
        from quantum_edge_core.execution.risk_guard import HTFAlignmentVerdict

        # Flat account, two negative EV forecasts and an independently rejecting HTF gate.
        bundle.vst_status["open_positions"] = []
        pair = orch.evaluate_symbol_scenario(bundle, "BNBUSDT", {})
        bundle.scenarios_by_symbol = {"BNBUSDT": SymbolScenariosV1(symbol="BNBUSDT",
            long_eval=pair.long_eval.model_copy(update={"best_ev_bps": -50}),
            short_eval=pair.short_eval.model_copy(update={"best_ev_bps": -40}))}
        monkeypatch.setattr("quantum_edge_core.orchestrator.deterministic_orchestrator.evaluate_htf_alignment_gate",
                            lambda **kw: HTFAlignmentVerdict("REJECT_HTF_BETA_CONFLICT", 0, 1, True, "test"))
        orch.position_sizer = ConvictionPositionSizer()
        transport.replies.extend([json.dumps(hold), json.dumps(dict(close, action="OPEN_LONG",
                order_type="MARKET", entry_price=143, sl_price=132, tp_price=144.5))])
        audit = asyncio.run(orch.run_decision_cycle(bundle))
        assert audit.execution_result["status"] == "SUBMITTED"
        assert audit.decision_payload["sizing"]["notional_vst"] == 25000
        assert audit.decision_payload["htf_alignment"]["status"] == "REJECT_HTF_BETA_CONFLICT"


def test_shark_watcher_auto_hedge_and_fast_tp_harvest(bridge):
    client = bridge.executor.exchange_client
    watcher = PositionProtectionWatcher(client, bridge, allow_hedge=True, trading_style=STYLE,
                                        order_fsm=bridge.executor.order_fsm, margin_mode="CROSS",
                                        enable_breakeven_sl=False)
    snap = {"open_positions": [position()], "open_orders": [
        {"symbol":"BNBUSDT", "positionSide":"SHORT", "type":"LIMIT", "reduceOnly":False}]}
    assert not asyncio.run(watcher.check_once(snap))["actions"]
    # Exchange cancellation releases the pending SHORT reservation.
    bridge.executor.order_fsm.transition("BNBUSDT", "FLAT", side="SHORT", reason="CANCEL_CONFIRMED")
    snap["open_orders"] = []
    assert "AUTO_HEDGE_OPENED:BNBUSDT:SHORT" in asyncio.run(watcher.check_once(snap))["actions"]
    assert not asyncio.run(watcher.check_once(snap))["actions"]
    snap["open_positions"].append(position("SHORT", 38))
    assert "SHARK_TP_HARVEST:BNBUSDT:SHORT" in asyncio.run(watcher.check_once(snap))["actions"]
    opened, closed = client.submitted_orders
    assert opened["amount"] == closed["amount"] == 2
    assert opened["params"]["positionSide"] == closed["params"]["positionSide"] == "SHORT"
    assert "reduceOnly" not in opened["params"] and "reduceOnly" not in closed["params"]
    assert opened["params"]["hedged"] is True and closed["params"]["hedged"] is True
    assert opened["side"] == "sell" and closed["side"] == "buy"
    assert bridge.executor.last_is_reduce_only is True


def test_run_vst_session_cli_parses_shark_cross_hedge_defaults_cross_and_no_reuse_for_agy():
    parser = build_parser()
    args = parser.parse_args(["--live-vst", "--trading-style", STYLE, "--transport", "agy-direct",
                              "--model", "gemini-4-neon-high", "--duration-minutes", "240"])
    assert args.margin_mode == "CROSS" and args.max_open_legs == 6
    assert not args.reuse_session and not args.reuse_agy_session
    assert (args.shark_margin_vst, args.shark_tp_vst, args.auto_hedge_loss_vst, args.limit_order_ttl_min) == (500, 30, 45, 6)
    assert parser.parse_args([]).margin_mode == "ISOLATED"
