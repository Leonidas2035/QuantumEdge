"""Offline checks for the first phase of pre-arena hardening."""
from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.contracts.optimization import ScreeningDecisionV1
from quantum_edge_core.execution.risk_guard import LeanRiskGuard
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_ml.model_router.backends.transport import _CodexThreadTotals, _compute_codex_turn_delta
from quantum_edge_core.execution.risk_guard import RiskConfig
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from hypothesis import given, settings, strategies as st


def test_codex_delta_iecu_and_reasoning_unmasking():
    usage, _ = _compute_codex_turn_delta(stream_usage={}, rollout_last_usage={
        "input_tokens": 40809, "cached_input_tokens": 36480,
        "output_tokens": 635, "reasoning_output_tokens": 220,
    }, prev_totals=_CodexThreadTotals(), is_resumed_turn=True)
    assert usage["output_tokens"] == 415
    assert usage["reasoning_tokens"] == 220
    assert usage["input_tokens"] - usage["cached_input_tokens"] + .05 * usage["cached_input_tokens"] + 5 * (usage["output_tokens"] + usage["reasoning_tokens"]) == 9328


def test_invalidation_escape_hatch_unblocks_no_loss_close(tmp_path, monkeypatch):
    decision = TradeDecision(decision_id="x", symbol="SUIUSDT", action="CLOSE_LONG", reason="invalidated")
    guard = LeanRiskGuard()
    args = dict(no_llm_loss_close=True, open_position_unrealized_pnl_vst=-25, allow_hedge=True)
    assert not guard.validate(decision, 1, 1, **args)[0]
    assert guard.validate(decision, 1, 1, thesis_invalidated=True, opposing_hedge_ev_bps=-2, **args)[0]
    assert guard.validate(decision, 1, 1, thesis_invalidated=True, opposing_hedge_ev_bps=9, **args)[0]
    from unittest.mock import MagicMock
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger
    client = MagicMock()
    client.create_order.return_value = {"id":"close", "status":"closed", "filled":10, "average":1}
    monkeypatch.setattr('quantum_edge_core.execution.lean_executor.ensure_isolated_margin_and_leverage', lambda *a, **k: None)
    ex = LeanExecutor(client, OrderLedger(tmp_path / 'orders.sqlite'), no_llm_loss_close=True)
    positions = [{"symbol":"SUIUSDT", "positionSide":"LONG", "contracts":10, "unrealized_pnl":-25}]
    assert ex.execute(decision, 1, open_positions=positions).status == 'REJECTED'
    client.create_order.assert_not_called()
    assert ex.execute(decision, 1, open_positions=positions, thesis_invalidated=True, opposing_hedge_ev_bps=-2).status != 'REJECTED'
    client.create_order.assert_called_once()



def test_gbnf_manage_open_position_and_mmr_leverage():
    schema = ScreeningDecisionV1.gbnf_json_schema(["SUIUSDT"], open_position_symbols=["SUIUSDT"])
    assert any(b["properties"]["stage1_action"]["const"] == "MANAGE_OPEN_POSITION" for b in schema["oneOf"])
    venue = build_venue_profile()
    leverage = venue.max_safe_leverage_for_sl("SUIUSDT", "LONG", .01)
    _, distance_pct, _ = venue.calc_isolated_liquidation("SUIUSDT", "LONG", 1, leverage)
    assert .01 <= .75 * distance_pct / 100 + 1e-7


@settings(max_examples=500, deadline=None)
@given(sl_bps=st.floats(min_value=25, max_value=200, allow_nan=False, allow_infinity=False),
       spread=st.floats(min_value=0, max_value=40, allow_nan=False, allow_infinity=False),
       side=st.sampled_from(["LONG", "SHORT"]))
def test_risk_budget_sizer_hypothesis_50x_invariants(sl_bps, spread, side):
    venue = build_venue_profile()
    d = TradeDecision(decision_id="size", symbol="SUIUSDT", action="OPEN_" + side,
        entry_price=100, sl_price=100 * (1 + (-1 if side == "LONG" else 1) * sl_bps / 10000), reason="test")
    result = ConvictionPositionSizer().size_order(decision=d, ctx={"market_snapshot": {"spread_bps": spread}},
        forecast=None, risk_config=RiskConfig(allowed_symbols=("BTCUSDT","BNBUSDT","LINKUSDT","SUIUSDT"), ), current_price=100, venue_profile=venue)
    print("SIZER_SL_LOSS=", result.est_loss_at_sl_vst)
    assert result.est_loss_at_sl_vst <= 42
    _, distance, _ = venue.calc_isolated_liquidation("SUIUSDT", side, 100, result.leverage)
    assert result.sl_dist_bps <= .75 * distance * 100 + .02


def test_lean_risk_guard_clamps_or_rejects_overbudget_and_mmr_liq_breach(tmp_path):
    from unittest.mock import MagicMock
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger
    client = MagicMock()
    ex = LeanExecutor(client, OrderLedger(tmp_path / 'orders.sqlite'), risk_guard=LeanRiskGuard(RiskConfig(allowed_symbols=('SUIUSDT',))))
    d = TradeDecision(decision_id='over', symbol='SUIUSDT', action='OPEN_LONG', entry_price=1,
                      sl_price=.98, margin_vst=1000, leverage=50, reason='test')
    result = ex.execute(d, 1, venue_profile=build_venue_profile(), live_spread_bps=28)
    assert result.status == 'SUBMITTED'
    amount = client.create_order.call_args.kwargs.get('amount')
    if amount is None:
        amount = client.create_order.call_args.args[3]
    assert amount * (.02 + .0024) <= 42
    client.create_order.reset_mock()
    bad = d.model_copy(update={'decision_id':'tight', 'sl_price':.999})
    assert ex.execute(bad, 1, venue_profile=build_venue_profile(), live_spread_bps=28).status == 'REJECTED'
    client.create_order.assert_not_called()


def test_closed_loop_pnl_reconciliation_updates_decision_audits(tmp_path, monkeypatch):
    import asyncio
    from datetime import datetime, timezone
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from quantum_edge_core.execution.order_ledger import OrderLedger
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_core.contracts.optimization import DecisionAuditV1, ThinkingLevel
    ledger = OrderLedger(tmp_path / 'orders.sqlite')
    with UsageLedger(tmp_path / 'usage.sqlite') as usage:
        usage.record_decision_audit(DecisionAuditV1(decision_id='entry', snapshot_id='s', context_hash='c', prefix_hash='p',
            model_provider_id='gpt-6.2-sol', thinking_level=ThinkingLevel.LOW, decision_payload={}, validator_passed=True))
        fills = [{'positionSide':'LONG', 'side':'sell', 'amount':100, 'price':1.5, 'timestamp':10000, 'fee':{'cost':1}, 'order':'exit'}]
        monkeypatch.setattr('quantum_edge_core.execution.position_protection.fetch_vst_trade_fills', lambda *a, **k: fills)
        monkeypatch.setattr('quantum_edge_core.execution.position_protection.fetch_vst_income_history', lambda *a, **k: [])
        watcher = PositionProtectionWatcher(object(), object(), order_ledger=ledger, usage_ledger=usage)
        rec = asyncio.run(watcher.reconcile_closed_trade_pnl({'symbol':'SUIUSDT','positionSide':'LONG','contracts':100,'entry_price':1}, decision_id='entry', opened_at_utc=datetime.fromtimestamp(0, timezone.utc).isoformat()))
        assert rec['realized_net_pnl_vst'] == 49
        assert ledger.list_closed_trades(symbols=['SUIUSDT'])[0]['realized_net_pnl_vst'] == 49
        assert ledger.list_closed_trades(symbols=['BNBUSDT']) == []
        row = usage._conn.execute('SELECT outcome_pnl_vst FROM decision_audits WHERE decision_id=?', ('entry',)).fetchone()
        assert row[0] == 49


def test_gbnf_manage_open_position_router_and_features(tmp_path):
    import asyncio, json
    from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
    from quantum_edge_ml.model_router.backends.transport import LLMResponse
    from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
    from quantum_edge_core.orchestrator.deterministic_orchestrator import serialize_stage2_candidate
    from test_phase3_orchestrator import _make_4pair_bundle
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
    screen = ScreeningDecisionV1(action='HOLD', market_regime_summary='range', candidate_rationale='no edge', confidence=.9, hold_blocker_code='NEGATIVE_EV_NET')
    router = ReasoningEffortRouter()
    assert not router.should_escalate_to_cloud(screen=screen, scalp_hedge_mode=True)[0]
    assert router.should_escalate_to_cloud(screen=screen, invalidation_breached=True, open_positions_count=1)[1] == 'INVALIDATION_BREACH_ESCALATION'
    engine = ScenarioEngine()
    args = dict(symbol='SUIUSDT', forecast={'barrier_probs':{'up_first':.6, 'down_first':.3,'neither':.1}}, live_spread_bps=28)
    assert engine.evaluate_from_bundle(**args, funding_8h_bps=4.0).long_eval.best_ev_bps < engine.evaluate_from_bundle(**args, funding_8h_bps=0.0).long_eval.best_ev_bps
    assert engine.evaluate_from_bundle(**args, funding_8h_bps=4.0).short_eval.best_ev_bps > engine.evaluate_from_bundle(**args, funding_8h_bps=0.0).short_eval.best_ev_bps
    transport = LocalLlamaCppTransport()
    captured = []
    async def generate(req):
        captured.append(req)
        return LLMResponse(text=screen.model_dump_json(), usage=None)
    transport.generate = generate
    asyncio.run(transport.infer_structured(decision_id='local', snapshot_id='s', stage='stage1_screen', system_prompt='test', user_payload='test', response_model=ScreeningDecisionV1, allowed_symbols=['SUIUSDT'], open_position_symbols=['SUIUSDT']))
    assert any(b['properties']['stage1_action']['const'] == 'MANAGE_OPEN_POSITION' for b in captured[0].response_schema['oneOf'])
    from quantum_edge_core.execution.analytics_enricher import compute_market_analytics
    from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
    bars = [[1000000000000+i*60000, 1, 1.02, .98, 1.001, 100] for i in range(20)]
    analytics = compute_market_analytics('SUIUSDT', {'15m':bars}, {'bids':[[.99,200]],'asks':[[1.01,100]]},
        {'oi_history': [[bars[i][0],1000+i] for i in range(5)]})
    assert analytics['liqmap']['used_real_oi'] is True
    ctx = {'market_snapshot':{'symbol':'SUIUSDT','last_price':1,'bid':.99,'ask':1.01,'spread_bps':200}, 'ohlcv_by_tf':{'15m':bars}, 'microstructure_and_liquidity':analytics}
    wire, _ = serialize_stage2_candidate(MarketContextSerializer(), ctx, include_images=False)
    meta = json.loads(next(line[5:] for line in wire.splitlines() if line.startswith('META:')))
    assert isinstance(meta['of']['cvd'], (int,float))
    bundle = _make_4pair_bundle()
    with ThesisMemoryStore(tmp_path / 'thesis.sqlite') as store:
        asm = PrefixContextAssembler(thesis_store=store, include_images=False, trading_style='arena_standard')
        s1 = asm.assemble_stage1(bundle=bundle, trigger_summary='test')
        s2 = asm.assemble_stage2(bundle=bundle, candidate_symbol='BTCUSDT', stage1_summary={'action':'DRILL_DOWN','candidate_symbol':'BTCUSDT'})
        tokens = [estimate_gemini_sp_tokens(s1.p0_static), estimate_gemini_sp_tokens(s1.p0_static)+estimate_gemini_sp_tokens(s1.p1_slow), estimate_gemini_sp_tokens(s2.p2_dynamic)]
        print('P1_TOKEN_METRICS=', tokens)
        assert tokens[0] >= 4096 and tokens[1] <= 7500 and tokens[2] >= 2050
        assert 'ARENA_STANDARD' in s2.p2_dynamic


def test_p1_g3_exact_sui34_and_link178_risk_budget_reproduction(monkeypatch):
    sizer = ConvictionPositionSizer()
    for symbol, spread, conviction, expected in [('SUIUSDT',28.32,.6971,35.4565), ('LINKUSDT',25.70,.5296,32.944)]:
        monkeypatch.setattr(sizer, 'compute_risk_score', lambda **kw: (1-conviction, {}))
        d = TradeDecision(decision_id=symbol, symbol=symbol, action='OPEN_LONG', entry_price=1,
            sl_price=.995, margin_vst=175, leverage=20, reason='historical conviction/spread reproduction')
        result = sizer.size_order(decision=d, ctx={'market_snapshot':{'spread_bps':spread}}, forecast=None,
            risk_config=RiskConfig(allowed_symbols=("BTCUSDT","BNBUSDT","LINKUSDT","SUIUSDT"), ), venue_profile=build_venue_profile())
        assert 25 <= result.est_loss_at_sl_vst <= 40
        assert abs(result.est_loss_at_sl_vst-expected) < .03
        assert 1 <= result.leverage <= 50 and result.notional_vst < 10000


def test_p1_g4_scripted_orchestrator_invalidation_cycle_executes_close_long(tmp_path, monkeypatch):
    import asyncio, json
    from dataclasses import replace
    from quantum_edge_core.contracts.optimization import TradeDecisionV2
    from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore, OrderThesisState
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
    from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_ml.model_router.backends.transport import LLMResponse
    from test_phase3_orchestrator import _make_4pair_bundle
    from tests.test_qe09_local_llm_router_and_qlora import _CountingCloudTransport
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
    pos = {'symbol':'SUIUSDT','positionSide':'LONG','contracts':100,'entry_price':.6696,'mark_price':.6684,'unrealized_pnl':-62.11}
    base = _make_4pair_bundle(open_positions=[pos])
    ctx = next(iter(base.contexts_by_symbol.values())).copy()
    ctx['market_snapshot'] = {'symbol':'SUIUSDT','bid':.6683,'ask':.6702,'last_price':.6684,'spread_bps':28.32}
    bundle = replace(base, contexts_by_symbol={'SUIUSDT':ctx})
    sc = ScenarioEngine().evaluate_from_bundle(symbol='SUIUSDT', forecast={}, live_spread_bps=28.32)
    bundle.scenarios_by_symbol = {'SUIUSDT':sc.model_copy(update={'short_eval':sc.short_eval.model_copy(update={'best_ev_bps':-27.5})})}
    store = ThesisMemoryStore(tmp_path/'thesis.sqlite')
    fsm = OrderThesisFSMStore(tmp_path/'fsm.sqlite')
    fsm.open_thesis(symbol='SUIUSDT', direction='LONG', thesis_id='entry', decision_id='entry', initial_state=OrderThesisState.OPEN_PROTECTED, allow_hedge=True)
    store.upsert_from_decision(decision_id='entry', snapshot_id='s', decision=TradeDecisionV2(symbol='SUIUSDT', action='OPEN_LONG', invalidation_price=.6685, regime_read='range regime', primary_edge='test edge',counter_thesis='breakdown',confidence=.8,margin_vst=10,leverage=10,sl_price=.66,tp_price=.69))
    with UsageLedger(tmp_path/'usage.sqlite') as usage:
        cloud = _CountingCloudTransport(usage, [json.dumps({'symbol':'SUIUSDT','action':'CLOSE_LONG','regime_read':'broken thesis','primary_edge':'invalidation breached','counter_thesis':'rebound','thesis_status':'INVALIDATED','confidence':.9})])
        local = _CountingCloudTransport(usage, [json.dumps({'action':'HOLD','market_regime_summary':'range','candidate_rationale':'no entry','hold_blocker_code':'NEGATIVE_EV_NET','confidence':.9})])
        paper = PaperExchangeClient()
        bridge = HarnessBridge(LeanExecutor(paper,OrderLedger(tmp_path/'orders.sqlite'),order_fsm=fsm,allow_hedge=True,no_llm_loss_close=True),tmp_path/'journal')
        orch = DeterministicTradingOrchestrator(transport=cloud,ledger=usage,bridge=bridge,assembler=PrefixContextAssembler(thesis_store=store),order_fsm=fsm,local_transport=local,trading_style='scalp-hedge',allow_hedge=True,no_llm_loss_close=True)
        result = asyncio.run(orch.run_decision_cycle(bundle, dry_run=False))
        assert result.decision_payload['escalation_reason'] == 'INVALIDATION_BREACH_ESCALATION'
        assert result.execution_result['status'] in ('SUBMITTED','FILLED')
        assert paper.submitted_orders[0]['params']['positionSide'] == 'LONG'
        assert paper.submitted_orders[0]['side'] == 'sell'
    fsm.close(); store.close()


def test_p1_g5_reconciliation_partial_exits_incomplete_income_and_process_restart(tmp_path, monkeypatch):
    import asyncio
    from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore, OrderThesisState
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_core.contracts.optimization import DecisionAuditV1, ThinkingLevel
    fills = [{'positionSide':'LONG','side':'sell','amount':40,'price':1.4,'timestamp':2000000000000,'fee':{'cost':.4}},
             {'positionSide':'LONG','side':'sell','amount':60,'price':1.6,'timestamp':2000000001000,'fee':{'cost':.6}}]
    monkeypatch.setattr('quantum_edge_core.execution.position_protection.fetch_vst_trade_fills', lambda *a, **k: fills)
    monkeypatch.setattr('quantum_edge_core.execution.position_protection.fetch_vst_income_history', lambda *a, **k: [])
    fsm_path, order_path, usage_path = [tmp_path/n for n in ('fsm.sqlite','orders.sqlite','usage.sqlite')]
    fsm = OrderThesisFSMStore(fsm_path)
    fsm.open_thesis(symbol='SUIUSDT',direction='LONG',thesis_id='entry',decision_id='entry',initial_state=OrderThesisState.OPEN_PROTECTED,allow_hedge=True)
    usage = UsageLedger(usage_path)
    usage.record_decision_audit(DecisionAuditV1(decision_id='entry',snapshot_id='s',context_hash='c',prefix_hash='p',model_provider_id='test',thinking_level=ThinkingLevel.LOW,decision_payload={},validator_passed=True))
    class Bridge:
        pass
    watcher = PositionProtectionWatcher(object(), Bridge(), allowed_symbols=['SUIUSDT'],order_fsm=fsm,order_ledger=OrderLedger(order_path),usage_ledger=usage,allow_hedge=True,enable_breakeven_sl=False)
    position = {'symbol':'SUIUSDT','positionSide':'LONG','contracts':100,'entry_price':1,'mark_price':1.5,'unrealized_pnl':50,'liquidation_price':.1}
    # Capture an owned position durably before restart without invoking protection actions.
    watcher.dry_run = False
    monkeypatch.setattr(watcher,'_quantize_price', lambda *a: 1)
    asyncio.run(watcher.check_once({'open_positions':[position],'open_orders':[{'symbol':'SUIUSDT','positionSide':'LONG','type':'STOP_MARKET','id':'sl'}]}))
    # The first partial exit must not replace the whole-leg quantity with the remainder.
    remaining = {**position, 'contracts':60, 'unrealized_pnl':18}
    asyncio.run(watcher.check_once({'open_positions':[remaining],'open_orders':[{'symbol':'SUIUSDT','positionSide':'LONG','type':'STOP_MARKET','id':'sl'}]}))
    fsm.close(); usage.close()
    fsm = OrderThesisFSMStore(fsm_path)
    with UsageLedger(usage_path) as usage:
        orders = OrderLedger(order_path)
        restarted = PositionProtectionWatcher(object(),Bridge(),allowed_symbols=['SUIUSDT'],order_fsm=fsm,order_ledger=orders,usage_ledger=usage,allow_hedge=True)
        asyncio.run(restarted.check_once({'open_positions':[],'open_orders':[]}))
        asyncio.run(restarted.check_once({'open_positions':[],'open_orders':[]}))
        rows = orders.list_closed_trades(['SUIUSDT'])
        assert len(rows) == 1
        assert abs(rows[0]['exit_price']-1.52)<1e-9
        assert rows[0]['fees_vst']==1 and abs(rows[0]['realized_net_pnl_vst']-51)<1e-9
        assert usage._conn.execute('SELECT outcome_pnl_vst FROM decision_audits').fetchone()[0] == rows[0]['realized_net_pnl_vst']
        fills[0]['fee'] = {}
        rec = asyncio.run(restarted.reconcile_closed_trade_pnl(position, decision_id='incomplete-fees', opened_at_utc='2026-12-01T00:00:00+00:00'))
        assert rec['fees_complete'] is False and rec['funding_history_available'] is False
        assert abs(rec['fees_vst']-.6)<1e-9
        assert abs(rec['realized_net_pnl_vst']-51.4)<1e-9
    fsm.close()
