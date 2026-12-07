"""Offline controller and canonical watcher integration contracts."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from quantum_edge_core.execution.order_ledger import OrderLedger, LockLedgerV1
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController, LockPolicyValidator
from quantum_edge_core.lock_bot.state.account_state import AccountState
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig


def snapshot(ql=39032,qs=32786,mark=.6194):
    ledger=LockLedgerV1(OrderLedger(":memory:"))
    ledger.ensure_lock_group("SUIUSDT","LONG",25000,0,initial_state="LOCK_RANGE_SCALP")
    ledger.record_cashflow_idempotent("profit","SUIUSDT","FILL_CLOSE",1,gross_pnl_vst=193.92,fee_vst=12.64)
    return ledger.compute_snapshot("SUIUSDT",mark,ql,.6405,qs,.6311,28)


def policy(snap,**changes):
    return dict(symbol=snap.symbol,lock_id=snap.lock_id,sequence=1,expires_at_ms=10**12,
                mode="LOCK_TREND_UNLOCK",target_net_delta=.0,**changes)


def tick(ctrl,snap,now=1000000,**kw):
    params=dict(mark_price=.6194,best_bid=.6193,best_ask=.6195,now_ms=now,spread_bps=28)
    params.update(kw)
    return ctrl.evaluate_symbol_tick(snap,**params)


def test_all_7_lock_bot_audit_defects_eliminated():
    snap=snapshot()
    ctrl=LockDDNController(LockDDNConfig(),build_venue_profile("BINGX_VST"))
    assert 0<snap.delta_0<.2 and -1<snap.delta_g<1
    directive=policy(snap)
    plans=tick(ctrl,snap,policy=directive)
    assert plans and directive["target_net_delta"]==0
    assert plans[0].limit_price is not None and plans[0].post_only
    for action in ("OPEN_LONG","CLOSE_SHORT","OPEN_SHORT","CLOSE_LONG"):
        px=ctrl._post_only_price("SUIUSDT",action,.6194,.61931,.61949)
        assert px<=.61931 if action in ("OPEN_LONG","CLOSE_SHORT") else px>=.61949
    panic=tick(ctrl,snap,now=2000000,cross_risk_pct=46)
    assert panic[0].action=="OPEN_SHORT" and panic[0].qty==6246 and panic[0].order_type=="MARKET"
    reverse=tick(ctrl,replace(snap,long_qty=32786,short_qty=39032,delta_0=-snap.delta_0),now=2400000,cross_risk_pct=46)
    assert reverse[0].action=="OPEN_LONG"
    trim=tick(LockDDNController(LockDDNConfig(),ctrl.venue),snap,
              policy=policy(snap,trim_losing_leg_pct=.25,budget_from_realized_bank_vst=181.28))
    assert trim[0].is_losing_leg_trim and trim[0].bank_reserve_vst<=181.28 and trim[0].qty<=5978
    assert snap.lock_debt_vst>0
    state=AccountState(long_qty=100,short_qty=200,maintenance_margin=3)
    state.update_from_exchange(positions=[dict(positionSide="LONG",contracts=0)],
                               totals={"totalUnrealizedProfit":-50})
    assert state.long_qty==state.short_qty==0 and state.maintenance_margin==3 and state.unrealized_pnl==-50


def test_p_controller_deadband_hysteresis_reservation_bounded_reprice():
    snap=snapshot()
    ctrl=LockDDNController(LockDDNConfig(enable_autonomous_profit_trim=False),build_venue_profile("BINGX_VST"))
    for i in range(20):
        assert not tick(ctrl,replace(snap,delta_0=.11),now=1000000+i*5000)
    step=tick(ctrl,replace(snap,delta_0=.4),now=1200000)[0]
    assert .10<=step.qty*.6194/25000<=.25
    assert not tick(ctrl,replace(snap,delta_0=.4),now=1260000,pending_working_delta_0=-.4)
    assert not ctrl.rebal_active[snap.symbol]
    for count in range(4):
        verdict,px=ctrl.evaluate_working_order_reprice(symbol="SUIUSDT",action="OPEN_SHORT",
            current_limit_px=.60,best_bid=.6193,best_ask=.6195,atr_15m_bps=65,
            created_ts_ms=1000,last_reprice_ts_ms=1000+count*60000,reprice_count=count,now_ms=61000+count*60000)
        # At 240s TTL wins even if all reprices have been spent.
        assert verdict==("CANCEL_EXPIRED" if count==3 else "REPRICE")
        if px:
            assert px>=.6195
    assert ctrl.evaluate_working_order_reprice(symbol="SUIUSDT",action="OPEN_SHORT",
        current_limit_px=.60,best_bid=.6193,best_ask=.6195,atr_15m_bps=65,
        created_ts_ms=0,last_reprice_ts_ms=120000,reprice_count=3,now_ms=180000)==("KEEP",None)


def test_zero_market_orders_in_normal_lock_operations_and_anti_chasing():
    for mode in ("LOCK_RANGE_SCALP","LOCK_TREND_UNLOCK"):
        ctrl=LockDDNController(LockDDNConfig(),build_venue_profile("BINGX_VST"))
        snap=snapshot()
        orders=[]
        for i in range(500):
            directive=policy(snap)
            directive["mode"]=mode
            orders.extend(tick(ctrl,snap,now=1000000+i*5000,policy=directive))
        assert orders and all(p.order_type=="LIMIT" and p.post_only for p in orders)
    for venue,spread,gap in [("BINGX_VST",28,35),("BINGX_VST",40,45),("BINGX_MAINNET",1,15)]:
        ctrl=LockDDNController(LockDDNConfig(),build_venue_profile(venue))
        assert not ctrl._anti_chasing_ok("OPEN_SHORT",100,"SHORT",100,spread)
        assert ctrl._anti_chasing_ok("OPEN_SHORT",100*(1+gap/10000),"SHORT",100,spread)
        assert not ctrl._anti_chasing_ok("OPEN_LONG",100,"LONG",100,spread)
        assert ctrl._anti_chasing_ok("OPEN_LONG",100*(1-gap/10000),"LONG",100,spread)


def test_kill_switches_cannot_be_overridden_by_llm_policy():
    snap=snapshot()
    for venue,extra in [("BINGX_VST",dict(cross_risk_pct=46)),("BINGX_MAINNET",dict(cross_risk_pct=31)),
                         ("BINGX_VST",dict(min_liq_distance_pct=2.5)),("BINGX_VST",dict(velocity_bps_per_sec=55)),
                         ("BINGX_VST",dict(market_lag_ms=6000))]:
        ctrl=LockDDNController(LockDDNConfig(),build_venue_profile(venue))
        plans=tick(ctrl,snap,policy=dict(mode="PAUSE"),**extra)
        assert plans[0].reason=="PANIC_LOCK" and plans[0].action.startswith("OPEN_")
    for extra in (dict(funding_burn_24h_pct_eq=.4),dict(lock_age_hours=25)):
        plans=tick(LockDDNController(LockDDNConfig(),build_venue_profile("BINGX_VST")),snap,**extra)
        assert len(plans)==2 and all(p.reason=="FORCE_EXIT" and p.action.startswith("CLOSE_") for p in plans)
    for changes,reason in [(dict(sequence=0),"STALE_POLICY_SEQUENCE"),(dict(expires_at_ms=1),"POLICY_EXPIRED"),
        (dict(lock_id="wrong"),"POLICY_LOCK_MISMATCH"),
        (dict(trim_losing_leg_pct=.25,budget_from_realized_bank_vst=200),"TRIM_BUDGET_EXCEEDED"),
        (dict(mode="CLOSE_LOCK_PROFIT"),"EXIT_PROFIT_NOT_MET")]:
        directive=policy(snap)
        directive.update(changes)
        assert LockPolicyValidator.validate_policy(directive,snap,now_ms=100)==(False,reason)


def test_watcher_legacy_45_30_market_loop_removed_in_lock_ddn_mode_and_uses_adaptive_hedge(tmp_path,monkeypatch):
    monkeypatch.setenv("REAL_TRADING","false")
    now=2000000
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time",lambda:now/1000)
    client=PaperExchangeClient()
    client._qe_sandbox_verified=True
    orders=OrderLedger(tmp_path/"orders")
    locks=LockLedgerV1(orders)
    fsm=OrderThesisFSMStore(tmp_path/"fsm")
    guard=LeanRiskGuard(RiskConfig(trading_style="shark-cross-hedge",max_open_positions=6,allowed_symbols=("SUIUSDT",)))
    executor=LeanExecutor(client,orders,guard,order_fsm=fsm,allow_hedge=True,margin_mode="CROSS",no_llm_loss_close=True)
    bridge=HarnessBridge(executor,tmp_path/"journal")
    watcher=PositionProtectionWatcher(client,bridge,trading_style="shark-lock-ddn",margin_mode="CROSS",allow_hedge=True,
        order_ledger=orders,lock_ledger=locks,order_fsm=fsm,reconciliation_since_ms=now,
        allowed_symbols=("SUIUSDT",), lock_ddn_config=LockDDNConfig(allow_blind_single_leg_auto_hedge=True))
    primary=dict(symbol="SUIUSDT",positionSide="LONG",contracts=39032,entry_price=.6405,mark_price=.63896,leverage=50,unrealized_pnl=-60)
    market=dict(mark_price=.63896,best_bid=.6389,best_ask=.639,spread_bps=29.71,atr_15m_bps=65,ts_ms=now)
    status=dict(open_positions=[primary],open_orders=[],balance_vst={"equity":267405},market_data={"SUIUSDT":market})
    for pnl in (-60,40):
        primary["unrealized_pnl"]=pnl
        assert not asyncio.run(watcher.check_once(status))["actions"]
    market.update(mark_price=.634,best_bid=.6339,best_ask=.6341)
    primary["mark_price"]=.634
    result=asyncio.run(watcher.check_once(status))
    assert any(tag.startswith("ADAPTIVE_HEDGE_STEP1") for tag in result["actions"]), repr(result["actions"])
    submitted=client.submitted_orders[0]
    assert submitted["type"]=="limit" and submitted["amount"]==19516
    assert submitted["params"]["postOnly"] and submitted["params"]["positionSide"]=="SHORT"
    assert "reduceOnly" not in submitted["params"]
    assert not asyncio.run(watcher.check_once(status))["actions"]
    # A separate lock tests rejected trim reservation release.
    l=LockLedgerV1(OrderLedger(tmp_path/"trim-orders"))
    group=l.ensure_lock_group("SUIUSDT","LONG",25000,now)
    l.record_cashflow_idempotent("profit","SUIUSDT","FILL_CLOSE",now,gross_pnl_vst=200)
    directive=dict(symbol="SUIUSDT",lock_id=group["lock_id"],sequence=1,expires_at_ms=now+1000000,
        mode="LOCK_RANGE_SCALP",trim_losing_leg_pct=.25,budget_from_realized_bank_vst=200)
    l.set_lock_state("SUIUSDT","LOCK_RANGE_SCALP",policy_json=json.dumps(directive))
    rejected_executor=SimpleNamespace(execute=lambda *a,**kw:SimpleNamespace(status="REJECTED",exchange_order_id=None,error="test"))
    rejected_bridge=SimpleNamespace(executor=rejected_executor,_append_journal=lambda *a:None)
    w=PositionProtectionWatcher(client,rejected_bridge,trading_style="shark-lock-ddn",margin_mode="CROSS",
        allow_hedge=True,lock_ledger=l,reconciliation_since_ms=now,allowed_symbols=("SUIUSDT",))
    state=dict(status,open_positions=[dict(primary,mark_price=.6194),
                                    dict(primary,positionSide="SHORT",entry_price=.6311,mark_price=.6194)])
    state["market_data"]={"SUIUSDT":dict(market,mark_price=.6194,best_bid=.6193,best_ask=.6195)}
    r=asyncio.run(w.check_once(state))
    assert any("LOCK_ORDER_REJECTED" in tag for tag in r["actions"])
    assert l.get_lock_group("SUIUSDT")["reserved_bank_vst"]==0
