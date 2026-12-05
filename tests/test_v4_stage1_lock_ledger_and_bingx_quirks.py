import asyncio
from dataclasses import asdict
import math
from unittest.mock import Mock

import pytest
from hypothesis import given, settings, strategies as st

from quantum_edge_core.execution.order_ledger import OrderLedger, LockLedgerV1
from quantum_edge_core.execution.position_protection import reconcile_fills_by_cursor
from quantum_edge_core.execution.bingx_intent import _build_safe_bingx_wire_params, build_bingx_order_params
from quantum_edge_core.execution.bingx_vst_adapter import fetch_vst_positions_and_orders, move_vst_stop_loss

MAX_ERROR = 0.


def test_lock_ledger_sign_consistency_exact_sui_reference_and_restart_persistence(tmp_path):
    ledger = OrderLedger(tmp_path / "orders")
    locks = LockLedgerV1(ledger)
    locks.ensure_lock_group("SUIUSDT","LONG",25000,100)
    locks.record_cashflow_idempotent("initial","SUIUSDT","FILL_CLOSE",101,gross_pnl_vst=193.92,fee_vst=12.64)
    assert locks.reserve_bank("SUIUSDT",100)
    assert not locks.reserve_bank("SUIUSDT",100)
    locks.release_bank("SUIUSDT",100)
    assert locks.update_avwap_lock("SUIUSDT",.62,100) == .62
    q = locks.compute_profit_funded_trim_qty(losing_leg_qty=39032,entry_price=.6405,mark_price=.6194,
                                             bank_avail_vst=181.28,side="LONG",qty_step=1)
    assert q == 5978
    def snap(spread, slip, qty=39032):
        return locks.compute_snapshot("SUIUSDT",.6194,qty,.6405,32786,.6311,spread,exit_slip_bps=slip)
    before = [snap(28,2),snap(1,.5)]
    assert before[0].p_liq_vst == pytest.approx(-352.11554532)
    assert before[1].p_liq_vst == pytest.approx(-285.38944152)
    locks.record_cashflow_idempotent("trim","SUIUSDT","FILL_CLOSE",102,side="LONG",
        qty=q,price=.6194,gross_pnl_vst=-q*(.6405-.6194),fee_vst=q*.6194*.0002,is_losing_leg_trim=True)
    after = [snap(28,2,39032-q),snap(1,.5,39032-q)]
    assert after[0].p_liq_vst == pytest.approx(-345.08028524)
    assert after[1].p_liq_vst == pytest.approx(-283.90839644)
    group = locks.get_lock_group("SUIUSDT")
    reopened = LockLedgerV1(OrderLedger(tmp_path / "orders"))
    assert reopened.get_lock_group("SUIUSDT") == group
    with reopened.transaction() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
    assert locks.compute_cross_risk_pct({"SUIUSDT":dict(long_qty=39032,short_qty=32786,mark_price=.6194)},
                                       10000,{"SUIUSDT":.01}) == pytest.approx(4.670827266)


@settings(max_examples=300, deadline=None)
@given(ql=st.floats(1,1000),qs=st.floats(1,1000),price=st.floats(1,100),
       loss=st.floats(.001,2),bank=st.floats(25,500),alpha=st.floats(.6,.8),spread=st.floats(.5,40))
def test_profit_funded_trim_hypothesis_conservation(ql,qs,price,loss,bank,alpha,spread):
    global MAX_ERROR
    l = LockLedgerV1(OrderLedger(":memory:"))
    l.ensure_lock_group("SUIUSDT","LONG",10000,1)
    l.record_cashflow_idempotent("bank","SUIUSDT","FILL_CLOSE",2,gross_pnl_vst=bank)
    q=l.compute_profit_funded_trim_qty(losing_leg_qty=ql,entry_price=price+loss,mark_price=price,
                                       bank_avail_vst=bank,side="LONG",qty_step=.001,alloc_alpha=alpha)
    before=l.compute_snapshot("SUIUSDT",price,ql,price+loss,qs,price+1,spread)
    fee=q*price*.0002
    l.record_cashflow_idempotent("trim","SUIUSDT","FILL_CLOSE",3,gross_pnl_vst=-q*loss,fee_vst=fee,is_losing_leg_trim=True)
    after=l.compute_snapshot("SUIUSDT",price,ql-q,price+loss,qs,price+1,spread)
    err=abs(after.unrealized_total+after.realized_gross-before.unrealized_total-before.realized_gross)
    MAX_ERROR=max(MAX_ERROR,err)
    assert err <= 1e-9
    assert abs(after.p_mark_vst-before.p_mark_vst+fee) <= 1e-9
    assert after.lock_debt_vst >= 0 and after.realized_bank_avail_vst >= 0
    assert q <= min(.25*ql,alpha*bank/(loss+price*.0002))+1e-9
    if q:
        assert after.gross_notional_vst < before.gross_notional_vst
        assert after.est_exit_cost < before.est_exit_cost


def test_fill_cursor_reconciliation_fixes_0412_multi_harvest_gap_and_close_on_exit(tmp_path):
    orders=OrderLedger(tmp_path/"orders")
    l=LockLedgerV1(orders)
    net=0
    for symbol,n in [("SUIUSDT",10),("LINKUSDT",7)]:
        fills=[dict(id=str(i),timestamp=1000+i*5000,amount=2,price=99,side="buy",
                    info=dict(positionSide="SHORT",realizedPnl=2),fee=dict(cost=.1)) for i in range(n+1)]
        income=[dict(tranId="pos",time=2000,incomeType="FUNDING_FEE",income=3),
                dict(tranId="neg",time=3000,incomeType="FUNDING_FEE",income=-1)]
        r=reconcile_fills_by_cursor(l,orders,symbol,fills,income,{"SHORT":100})
        assert r["fills_applied"] == n+1
        assert reconcile_fills_by_cursor(l,orders,symbol,fills,income,{"SHORT":100})["fills_applied"] == 0
        net+=(n+1)*1.9+2
    assert sum(r["realized_net_pnl_vst"] for r in orders.list_closed_trades()) == pytest.approx(net,abs=.01)
    assert len(orders.list_closed_trades()) == 23


def test_bingx_hedge_mode_quirks_unfiltered_positions_no_109400_postonly_and_no_sl_stack():
    client=Mock(spec=["fetch_positions","fetch_open_orders","create_order","cancel_order"])
    client._qe_sandbox_verified=True
    client.fetch_positions.return_value=[dict(symbol="SUI/USDT:USDT",contracts=2,side=side,info={"positionSide":side.upper()}) for side in ("long","short")]
    client.fetch_open_orders.return_value=[]
    status=fetch_vst_positions_and_orders(client,fallback_symbols=("SUIUSDT",),cache_ttl_sec=0)
    client.fetch_positions.assert_called_once_with()
    assert len(status["open_positions"])==2
    for intent in ("close_long","close_short"):
        mapped=build_bingx_order_params(intent)
        wire=_build_safe_bingx_wire_params(mapped,"id","LIMIT",post_only=True)
        assert "reduceOnly" not in wire and wire["timeInForce"]=="PostOnly"
        assert mapped["reduceOnly"] is True
        assert _build_safe_bingx_wire_params(mapped,"id","LIMIT",immediate_or_cancel=True)["timeInForce"]=="IOC"
        mapped["hedged"]=False
        assert _build_safe_bingx_wire_params(mapped,"id","MARKET")["reduceOnly"]
    client.create_order.return_value={"id":"new"}
    move_vst_stop_loss(client,symbol="SUIUSDT",position_side="SHORT",contracts=2,
                       new_stop_price=110,old_order_ids=["sl1","sl2","sl3"])
    assert client.cancel_order.call_count==3
    assert "reduceOnly" not in client.create_order.call_args.args[-1]


def test_executor_and_watcher_cursor_survive_restart_and_partial_pages(tmp_path, monkeypatch):
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from quantum_edge_core.contracts.lean import TradeDecision
    from types import SimpleNamespace
    client=PaperExchangeClient()
    orders=OrderLedger(tmp_path/"orders")
    executor=LeanExecutor(client,orders)
    for side in ("LONG","SHORT"):
        decision=TradeDecision(decision_id=side,symbol="SUIUSDT",action=f"CLOSE_{side}",
                               order_type="LIMIT",entry_price=100,qty=1,reason="test")
        executor.execute(decision,100,post_only=True)
        assert executor.last_is_reduce_only
        params=client.submitted_orders[-1]["params"]
        assert "reduceOnly" not in params and params["timeInForce"]=="PostOnly"
        assert client.submitted_orders[-1]["side"] == ("sell" if side=="LONG" else "buy")
        assert params["positionSide"]==side
    fill=dict(id="f",order="paper-1",amount=1,price=100,timestamp=1001,side="sell",
              fee={"cost":.05},info={"positionSide":"LONG","realizedPnl":2})
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.fetch_vst_trade_fills",lambda *a,**kw:[fill])
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.fetch_vst_income_history",lambda *a,**kw:[])
    for _ in range(2):
        reopened=OrderLedger(tmp_path/"orders")
        watcher=PositionProtectionWatcher(client,SimpleNamespace(),allowed_symbols=["SUIUSDT"],
                    order_ledger=reopened,lock_ledger=LockLedgerV1(reopened),reconciliation_since_ms=1000)
        asyncio.run(watcher.reconcile_all_pending_fills())
    assert len(orders.list_closed_trades())==1


def test_bank_reservation_concurrent_and_pagination(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from quantum_edge_core.execution.bingx_vst_adapter import fetch_vst_trade_fills
    db=tmp_path/"orders"
    l=LockLedgerV1(OrderLedger(db))
    l.ensure_lock_group("SUIUSDT","LONG",10000,1)
    l.record_cashflow_idempotent("profit","SUIUSDT","FILL_CLOSE",2,gross_pnl_vst=100)
    def reserve(_):
        return LockLedgerV1(OrderLedger(db)).reserve_bank("SUIUSDT",70)
    with ThreadPoolExecutor(2) as pool:
        assert sum(pool.map(reserve,range(2)))==1
    client=Mock(spec=["fetch_my_trades"])
    client._qe_sandbox_verified=True
    client.fetch_my_trades.side_effect=[
        [dict(id="1",timestamp=1),dict(id="2",timestamp=2)],
        [dict(id="2",timestamp=2),dict(id="3",timestamp=3)],
        [dict(id="3",timestamp=3)]]
    assert len(fetch_vst_trade_fills(client,"SUIUSDT",since_ms=0,limit=2))==3
