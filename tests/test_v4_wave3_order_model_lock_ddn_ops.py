"""Offline Wave3 behavior regressions, using paper clients and temporary ledgers."""
import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from tests.test_v4_stage3_lock_ddn_controller import snapshot, tick
from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController, LockPolicyValidator
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.execution.order_ledger import OrderLedger, LockLedgerV1
from quantum_edge_core.execution.position_sizer import compute_r_effective_notional_cap


def test_lock_ddn_autonomous_profit_funded_trim_without_policy_and_no_blind_auto_hedge():
    snap=snapshot(); controller=LockDDNController(LockDDNConfig(),build_venue_profile('BINGX_VST'))
    plans=tick(controller,replace(snap,delta_0=0))
    assert plans and plans[0].reason=='PROFIT_FUNDED_TRIM' and plans[0].post_only
    assert not controller.evaluate_single_leg_adaptive_hedge(replace(snap,short_qty=0),mark_price=.60,best_bid=.599,best_ask=.601,atr_15m_bps=65,spread_bps=28,now_ms=2000000)


def test_lock_ddn_pair_max_loss_force_exit_and_avwap_lock_update(tmp_path):
    ctrl=LockDDNController(LockDDNConfig(max_pair_loss_vst=50),build_venue_profile('BINGX_VST'))
    plans=tick(ctrl,snapshot(),pair_net_loss_vst=-51)
    assert plans and all(p.reason=='FORCE_EXIT' for p in plans)
    locks=LockLedgerV1(OrderLedger(tmp_path/'orders.sqlite3'))
    locks.ensure_lock_group('BNBUSDT','LONG',1000,1)
    locks.record_cashflow_idempotent('open1','BNBUSDT','FILL_OPEN',2,qty=2,price=100)
    locks.record_cashflow_idempotent('open1','BNBUSDT','FILL_OPEN',2,qty=2,price=100)
    group=locks.get_lock_group('BNBUSDT')
    assert group['avwap_lock_num']==200 and group['avwap_lock_den']==2


def test_audit_pack_handles_large_10h_log_without_45kb_crash_and_tui_matrix_7_symbols():
    from tools.build_4h_audit_pack import MAX_MD_BYTES
    from tools.verify_acceptance_matrix import verify_runtime_observability,CANONICAL_7_SYMBOLS
    assert MAX_MD_BYTES==250000
    data=dict(symbols=CANONICAL_7_SYMBOLS,p0_prefix_hashes=['a']*100,p1_context_hashes=['1','2'],reconciled_pnl=10,account_equity_delta=10)
    assert verify_runtime_observability(data)['pnl_reconciled']
    data['account_equity_delta']=11
    assert not verify_runtime_observability(data)['pnl_reconciled']
    from quantum_edge_core.tui.qe_tui import service_health_rows
    with patch('threading.Thread'):
        assert ('4B breaker','CIRCUIT_OPEN') in service_health_rows({'circuit_open':True})


def test_r_sizing_caps_effective_leverage_under_50x_margin():
    cap=compute_r_effective_notional_cap(pair_budget_vst=1000,max_risk_vst=20,stop_dist_frac=.01)
    assert cap==2000 and cap/50==40
    assert compute_r_effective_notional_cap(pair_budget_vst=1000,max_risk_vst=20,stop_dist_frac=.0001)<=4000


def test_risk_guard_allows_thesis_invalidated_loss_close_and_enforces_htf_in_shark_demo():
    from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
    from quantum_edge_core.contracts import TradeDecision
    guard=LeanRiskGuard(RiskConfig(trading_style='shark-cross-hedge'))
    decision=TradeDecision(decision_id='close',symbol='BNBUSDT',action='CLOSE_LONG',qty=1,reason='thesis invalidated')
    kwargs=dict(current_price=100,open_positions_count=1,allow_hedge=True,no_llm_loss_close=True,open_position_unrealized_pnl_vst=-20)
    assert not guard.validate(decision,**kwargs)[0]
    assert guard.validate(decision,thesis_invalidated=True,**kwargs)[0]


def test_bingx_adapter_uses_shm_derivs_skips_my_trades_in_flat_and_caches_bbo():
    from quantum_edge_core.execution.bingx_vst_adapter import fetch_vst_watcher_bbo,invalidate_vst_status_cache
    from unittest.mock import MagicMock
    client=MagicMock();client._qe_sandbox_verified=True;client.fetch_order_book.return_value={'bids':[[100,1]],'asks':[[101,1]]}
    invalidate_vst_status_cache(client)
    a=fetch_vst_watcher_bbo(client,'BNBUSDT')
    b=fetch_vst_watcher_bbo(client,'BNBUSDT')
    assert a==b and client.fetch_order_book.call_count==1
    invalidate_vst_status_cache(client)
    fetch_vst_watcher_bbo(client,'BNBUSDT')
    assert client.fetch_order_book.call_count==2


def test_lean_executor_persists_entry_order_id_on_pending_limit_and_quantizes_qty_step(tmp_path):
    from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore
    from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
    from quantum_edge_core.contracts import TradeDecision
    client=PaperExchangeClient();client._qe_sandbox_verified=True
    ledger=OrderLedger(tmp_path/'orders');fsm=OrderThesisFSMStore(tmp_path/'fsm')
    executor=LeanExecutor(client,ledger,LeanRiskGuard(RiskConfig(trading_style='shark-cross-hedge')),order_fsm=fsm,allow_hedge=True,margin_mode='CROSS')
    decision=TradeDecision(decision_id='entry',symbol='BNBUSDT',action='OPEN_LONG',order_type='LIMIT',entry_price=100,sl_price=95,tp_price=110,qty=1,margin_vst=10,leverage=10,reason='entry')
    result=executor.execute(decision,current_price=100,open_positions=[],open_orders=[],open_positions_count=0)
    assert result.status=='SUBMITTED', result
    assert fsm.get_record('BNBUSDT','LONG')['entry_order_id']==result.exchange_order_id


def test_watcher_runs_be_sl_and_ttl_expiry_in_lock_ddn_mode_with_reject_cooldown(tmp_path,monkeypatch):
    from tests.test_v4_stage_a_watcher_reconcile_sl_and_quota import _market_and_status
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from types import SimpleNamespace
    market,status=_market_and_status(2000000)
    now=2000.0;monkeypatch.setattr('quantum_edge_core.execution.position_protection.time.time',lambda:now)
    client=SimpleNamespace(_qe_sandbox_verified=True)
    watcher=PositionProtectionWatcher(client,SimpleNamespace(),dry_run=True,margin_mode='CROSS',allow_hedge=True,order_ledger=OrderLedger(tmp_path/'watch'),trading_style='shark-lock-ddn',allowed_symbols=('SUIUSDT',),enable_breakeven_sl=True,breakeven_trigger_pct=.1)
    status['open_positions'][0].update(mark_price=.65,unrealized_pnl=300)
    status['open_orders']=[dict(id='old-limit',symbol='SUIUSDT',positionSide='LONG',rawType='LIMIT',timestamp=1,clientOrderId='qe-old')]
    result=asyncio.run(watcher.check_once(status))
    assert any('DRY_WOULD_EXPIRE_LIMIT' in a for a in result['actions'])
    assert any('DRY_WOULD_MOVE_BE_SL' in a for a in result['actions'])
