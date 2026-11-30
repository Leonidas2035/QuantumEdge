"""Offline regression coverage for Codex output accounting."""
import asyncio
import json

import pytest

from quantum_edge_core.contracts.optimization import RequestStatus
from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport, LLMRequest
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


def test_codex_direct_computes_nonzero_iecu_when_reasoning_tokens_omitted(tmp_path, monkeypatch):
    with UsageLedger(tmp_path / 'usage.sqlite') as ledger:
        transport = CodexDirectCliTransport(ledger, sandbox_cwd=tmp_path / 'cwd')
        req = LLMRequest(decision_id='d', stage='stage2_drill', model='default', system_instruction='s')

        async def success(*args):
            return '\n'.join(map(json.dumps, [
                {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{}'}},
                {'type': 'turn.completed', 'usage': {'input_tokens': 100, 'cached_input_tokens': 20, 'output_tokens': 30}},
            ]))

        monkeypatch.setattr(transport, '_invoke_subprocess', success)
        response = asyncio.run(transport.generate(req))
        assert response.usage.thinking_tokens == 0
        assert response.usage.output_tokens == 30
        assert response.usage.iecu == 231
        assert ledger.summarize()['cloud_iecu'] == 231

        async def timeout(*args):
            raise TimeoutError('timeout')

        monkeypatch.setattr(transport, '_invoke_subprocess', timeout)
        with pytest.raises(TimeoutError):
            asyncio.run(transport.generate(req))

        async def quota(*args):
            raise RuntimeError('usage limit')

        monkeypatch.setattr(transport, '_invoke_subprocess', quota)
        with pytest.raises(RuntimeError, match='quota'):
            asyncio.run(transport.generate(req))
        rows = ledger.fetch_usage_rows()
        assert [row['request_status'] for row in rows] == [RequestStatus.OK.value, RequestStatus.TIMEOUT.value, RequestStatus.QUOTA_REACHED.value]
        assert all(row['thinking_tokens'] is None and row['iecu'] is None for row in rows[1:])


def _entry(action, ident):
    from quantum_edge_core.contracts.lean import TradeDecision
    return TradeDecision(decision_id=ident, symbol='BNBUSDT', action=action, order_type='MARKET',
                         margin_vst=10, leverage=2, sl_price=95 if action == 'OPEN_LONG' else 105, reason='test')


def test_lean_executor_blocks_same_side_duplicate_before_exchange_and_allows_opposing_hedge(tmp_path, monkeypatch):
    from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
    monkeypatch.setattr('quantum_edge_core.execution.lean_executor.ensure_isolated_margin_and_leverage', lambda *a, **k: None)
    client = PaperExchangeClient()
    fsm = OrderThesisFSMStore(tmp_path / 'fsm.sqlite')
    executor = LeanExecutor(client, OrderLedger(tmp_path / 'orders.sqlite'), order_fsm=fsm, allow_hedge=True)
    assert executor.execute(_entry('OPEN_LONG', 'one'), 100, open_positions=[], open_orders=[]).status == 'SUBMITTED'
    assert executor.execute(_entry('OPEN_LONG', 'two'), 100, open_positions=[], open_orders=[]).status == 'REJECTED'
    assert len(client.submitted_orders) == 1
    assert executor.execute(_entry('OPEN_SHORT', 'three'), 100, open_positions=[], open_orders=[]).status == 'SUBMITTED'
    assert len(client.submitted_orders) == 2
    fsm.close()


def test_lean_executor_no_llm_loss_close_checks_exact_leg_pnl_before_submit(tmp_path):
    from quantum_edge_core.contracts.lean import TradeDecision
    from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger
    client = PaperExchangeClient()
    executor = LeanExecutor(client, OrderLedger(tmp_path / 'orders.sqlite'), no_llm_loss_close=True)
    positions = [{'symbol': 'BNBUSDT', 'positionSide': 'LONG', 'contracts': 1, 'unrealized_pnl': -25},
                 {'symbol': 'BNBUSDT', 'positionSide': 'SHORT', 'contracts': 2, 'unrealized_pnl': 42}]
    def close(side):
        return TradeDecision(decision_id='close-' + side, symbol='BNBUSDT', action='CLOSE_' + side, qty=1, reason='test')
    rejected = executor.execute(close('LONG'), 100, open_positions=positions, open_orders=[])
    assert rejected.error == 'HOLD_LOSING_POSITION_NO_LOSS_CLOSE' and not client.submitted_orders
    assert executor.execute(close('SHORT'), 100, open_positions=positions, open_orders=[]).status == 'SUBMITTED'
    assert client.submitted_orders[0]['params']['positionSide'] == 'SHORT'
    assert client.submitted_orders[0]['amount'] == 1


def test_fsm_side_aware_reconciliation_keeps_underwater_leg_when_opposing_winner_closes(tmp_path):
    from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore, OrderThesisState
    fsm = OrderThesisFSMStore(tmp_path / 'fsm.sqlite')
    for side in ('LONG', 'SHORT'):
        fsm.open_thesis(symbol='BNBUSDT', thesis_id=side, direction=side,
                        initial_state=OrderThesisState.OPEN_PROTECTED, allow_hedge=True)
    fsm.reconcile_with_exchange([{'symbol': 'BNBUSDT', 'positionSide': 'LONG', 'contracts': 1}],
        [{'symbol': 'BNBUSDT', 'positionSide': 'LONG', 'type': 'STOP_MARKET', 'reduceOnly': True}], allow_hedge=True)
    assert fsm.get_state('BNBUSDT', 'LONG') == OrderThesisState.OPEN_PROTECTED
    assert fsm.get_state('BNBUSDT', 'SHORT') == OrderThesisState.FLAT
    fsm.close()


def test_watcher_scalp_tp_harvest_closes_only_winning_leg_at_40_vst(monkeypatch):
    from types import SimpleNamespace
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    positions = [{'symbol': 'BNBUSDT', 'positionSide': side, 'contracts': 1, 'entry_price': 100,
                  'mark_price': 100, 'unrealized_pnl': pnl} for side, pnl in [('LONG', -30), ('SHORT', 42)]]
    monkeypatch.setattr('quantum_edge_core.execution.position_protection.fetch_vst_status', lambda client: {'open_positions': positions, 'open_orders': []})
    calls = []
    class Bridge:
        def submit_decision(self, decision, **kwargs):
            calls.append(decision.action)
            return SimpleNamespace(status='SUBMITTED')
    monkeypatch.setattr('quantum_edge_core.execution.position_protection.invalidate_vst_status_cache', lambda client: None)
    watcher = PositionProtectionWatcher(object(), Bridge(), allowed_symbols=['BNBUSDT'], allow_hedge=True, scalp_take_profit_vst=40, enable_breakeven_sl=False)
    result = asyncio.run(watcher.check_once())
    assert calls == ['CLOSE_SHORT']
    assert 'SCALP_TP_HARVEST_SHORT:BNBUSDT' in result['actions']
    asyncio.run(watcher.check_once())
    assert calls == ['CLOSE_SHORT']


def test_scalp_hedge_escalates_ev_4_7bps_and_preserves_p0_p1_prefix_hash(tmp_path):
    from types import SimpleNamespace
    from quantum_edge_core.contracts.optimization import ScreeningDecisionV1
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
    from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
    from tests.test_phase3_orchestrator import _make_4pair_bundle
    screen = ScreeningDecisionV1(action='HOLD', market_regime_summary='range', candidate_rationale='no clear edge', hold_blocker_code='NEGATIVE_EV_NET', confidence=0.9)
    scenario = {'long_eval': {'best_ev_bps': 4.7}, 'short_eval': {'best_ev_bps': -2}}
    assert ReasoningEffortRouter().should_escalate_to_cloud(screen=screen, scenarios_by_symbol={'BNBUSDT': scenario}, scalp_hedge_mode=True, min_ev_escalate_bps=1.5)[0]
    bundle = _make_4pair_bundle()
    store = ThesisMemoryStore(tmp_path / 'thesis.sqlite')
    a = PrefixContextAssembler(thesis_store=store)
    first = a.assemble_stage1(bundle=bundle, trigger_summary='test')
    a.trading_style = 'scalp-hedge'
    second = a.assemble_stage2(bundle=bundle, candidate_symbol=next(iter(bundle.contexts_by_symbol)), stage1_summary={})
    assert first.prefix_hash == second.prefix_hash
    assert 'EXEC_PROFILE_V1|style=SCALP_HEDGE' in second.p2_dynamic
    store.close()


def test_hedge_pending_reservation_survives_stale_snapshot(tmp_path):
    from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore, OrderThesisState
    fsm = OrderThesisFSMStore(tmp_path / 'fsm.sqlite')
    fsm.open_thesis(symbol='BNBUSDT', thesis_id='pending', direction='LONG', allow_hedge=True)
    fsm.reconcile_with_exchange([], [], allow_hedge=True)
    assert fsm.has_active_thesis('BNBUSDT', 'LONG')
    assert fsm.get_state('BNBUSDT', 'LONG') == OrderThesisState.PENDING_LIMIT
    with pytest.raises(ValueError):
        fsm.open_thesis(symbol='BNBUSDT', thesis_id='dup', direction='LONG', allow_hedge=True)
    fsm.close()


def test_scalp_profile_escalates_local_hold_to_cloud_stage2(tmp_path):
    import httpx
    from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger
    from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
    from quantum_edge_core.contracts.optimization import SymbolScenariosV1
    from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
    from tests.test_qe09_local_llm_router_and_qlora import _CountingCloudTransport
    from tests.test_phase3_orchestrator import _make_4pair_bundle
    bundle = _make_4pair_bundle()
    sym = next(iter(bundle.contexts_by_symbol))
    eng = ScenarioEngine()
    long = eng.evaluate(symbol=sym, direction='LONG', p_bull=.58, p_bear=.22, p_side=.2, live_spread_bps=1, funding_8h_bps=1, tp_bps=90, sl_bps=45)
    short = long.model_copy(update={'direction': 'SHORT', 'best_ev_bps': -1})
    long = long.model_copy(update={'best_ev_bps': 4.7})
    bundle.scenarios_by_symbol = {sym: SymbolScenariosV1(symbol=sym, long_eval=long, short_eval=short)}
    hold = {'market_regime_summary':'Sideways market', 'action':'HOLD', 'candidate_symbol':None,
            'hold_blocker_code':'NEGATIVE_EV_NET', 'candidate_rationale':'No clear edge', 'confidence':.9}
    reply = {'regime_read':'Range-bound market', 'primary_edge':'No valid edge', 'counter_thesis':'Possible breakout',
             'action':'HOLD', 'symbol':sym, 'hold_blocker_code':'NEGATIVE_EV_NET', 'confidence':.5}
    def respond(request):
        return httpx.Response(200, json={'choices':[{'message':{'content':json.dumps(hold)}}], 'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}})
    with UsageLedger(tmp_path / 'usage.sqlite') as ledger:
        store = ThesisMemoryStore(tmp_path / 'thesis.sqlite')
        local = LocalLlamaCppTransport(usage_ledger=ledger, http_transport=httpx.MockTransport(respond), vram_reader=lambda: 1000)
        cloud = _CountingCloudTransport(ledger, [json.dumps(reply)])
        bridge = HarnessBridge(LeanExecutor(PaperExchangeClient(), OrderLedger(tmp_path / 'orders.sqlite')), tmp_path / 'journal')
        assembler = PrefixContextAssembler(thesis_store=store, trading_style='scalp-hedge')
        orchestrator = DeterministicTradingOrchestrator(transport=cloud, ledger=ledger, bridge=bridge, assembler=assembler,
            local_transport=local, trading_style='scalp-hedge', min_ev_floor_bps=1.5)
        result = asyncio.run(orchestrator.run_decision_cycle(bundle, dry_run=True))
        assert cloud.stages == ['stage2_drill']
        assert result.decision_payload['escalation_reason'] == 'SCALP_EV_ESCALATION'
        asyncio.run(local.close())
        store.close()


def test_overnight_scalp_tp_accepts_90_and_preserves_default():
    from tools.run_vst_session import _resolve_scalp_tp_vst, build_parser

    args = build_parser().parse_args(["--trading-style", "scalp-hedge", "--scalp-tp-vst", "90"])
    assert _resolve_scalp_tp_vst(args.scalp_tp_vst, args.trading_style) == 90
    assert _resolve_scalp_tp_vst(None, "scalp-hedge") == 40
    assert _resolve_scalp_tp_vst(500, "scalp-hedge") == 500
    with pytest.raises(ValueError, match="between 30 and 500"):
        _resolve_scalp_tp_vst(500.01, "scalp-hedge")


def test_scalp_bridge_sizes_market_entry_against_existing_pair_notional(tmp_path):
    from quantum_edge_core.contracts.lean import TradeDecision
    from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
    from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
    from tools.run_vst_session import _ScalpSessionBridge

    venue = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x(symbols=("BNBUSDT",)))
    with OrderThesisFSMStore(tmp_path / "fsm.sqlite") as fsm:
        executor = LeanExecutor(venue, OrderLedger(tmp_path / "orders.sqlite"), guard,
                                order_fsm=fsm, allow_hedge=True)
        bridge = _ScalpSessionBridge(executor, tmp_path / "journal.jsonl")
        result = bridge.submit_decision(
            TradeDecision(decision_id="overnight-cap", symbol="BNBUSDT", action="OPEN_SHORT",
                          order_type="MARKET", qty=10_000, leverage=50, margin_vst=1000,
                          sl_price=101, reason="test"),
            current_price=100, open_positions_count=1, position_qty=400,
            open_positions=[{"symbol": "BNBUSDT", "positionSide": "LONG", "contracts": 400,
                             "mark_price": 100}], open_orders=[],
        )
    assert result.status == "SUBMITTED"
    assert venue.submitted_orders[0]["amount"] == 100
