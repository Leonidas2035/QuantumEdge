"""Offline Phase 2 hardening tests for XRPUSDT DynDCA v3 / v3.1 (zero network, zero live orders)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
from quantum_edge_core.dyn_dca_bot.main import MarketTick
from quantum_edge_core.orchestrator.regime_director import RegimeDirectiveV1, RegimeDirector
from tools.run_xrp_dca_hedge import build_service, render_session_report


class _MockTransport:
    async def generate(self, request):
        return SimpleNamespace(
            text=RegimeDirectiveV1(
                regime="ALLOW_BOTH_DCA", max_dca_levels=3, grid_spacing_mult=1.0, rationale="test"
            ).model_dump_json()
        )


class _MockExchange:
    """In-memory mock BingX exchange strictly for offline Phase 2 tests."""

    _qe_sandbox_verified = True

    def __init__(self) -> None:
        self.open_orders: list[dict] = []
        self.positions: list[dict] = []
        self.my_trades: list[dict] = []
        self.cancelled_ids: list[str] = []
        self.created_orders: list[dict] = []
        self._seq = 100
        self.mark = 0.8000

    def create_order(self, symbol=None, type=None, side=None, amount=None, price=None, params=None):
        params = dict(params or {})
        self._seq += 1
        oid = str(self._seq)
        t_low = str(type).lower()
        fill_px = float(price) if price is not None else float(self.mark)
        rec = {
            "id": oid,
            "symbol": symbol,
            "type": type,
            "rawType": type,
            "side": side,
            "amount": float(amount),
            "price": fill_px,
            "status": "closed" if t_low == "market" else "open",
            "filled": float(amount) if t_low == "market" else 0.0,
            "average": fill_px if t_low == "market" else None,
            "positionSide": params.get("positionSide"),
            "reduceOnly": bool(params.get("reduceOnly", False)),
            "clientOrderId": params.get("clientOrderId") or params.get("newClientOrderId"),
            "stopPrice": params.get("stopPrice") or (params.get("stopLoss") or {}).get("triggerPrice"),
        }
        self.created_orders.append(rec)
        if t_low != "market":
            self.open_orders.append(rec)
        return rec

    def cancel_order(self, order_id, symbol=None):
        oid = str(order_id)
        self.cancelled_ids.append(oid)
        self.open_orders = [o for o in self.open_orders if str(o.get("id")) != oid]
        return {"id": oid, "status": "canceled"}

    def fetch_order(self, order_id, symbol=None):
        oid = str(order_id)
        for o in self.created_orders:
            if str(o.get("id")) == oid:
                return dict(o)
        return {"id": oid, "status": "canceled", "filled": 0.0, "average": 0.0}

    def fetch_open_orders(self, symbol=None):
        return list(self.open_orders)

    def fetch_my_trades(self, symbol=None, since=None, limit=50):
        return list(self.my_trades)

    def tick(self, price: float = 0.8000) -> MarketTick:
        self.mark = float(price)
        bid, ask = round(price - 0.0001, 4), round(price + 0.0001, 4)
        bars = [{"open": price, "high": price, "low": price, "close": price, "volume": 100.0} for _ in range(30)]
        return MarketTick(
            price=price,
            bid=bid,
            ask=ask,
            positions=list(self.positions),
            orders=list(self.open_orders),
            book={"bids": [[bid, 100.0]], "asks": [[ask, 100.0]]},
            bars_1m=bars,
            bars_5m=bars,
            bars_15m=bars,
        )


def _make_cfg(**overrides) -> DynDCAConfig:
    kw = dict(
        symbol="XRPUSDT",
        capital_budget_vst=1000.0,
        leverage=10,
        base_margin_vst=100.0,
        enable_v3_regime_mirror=True,
        max_allowed_spread_bps=40.0,
        live_emergency_hedge_enabled=False,
    )
    kw.update(overrides)
    return DynDCAConfig(**kw).with_v3_preset(kw.get("v3_preset_name", "P4_baseline"))


def test_sigkill_partial_fill_recovery_adopts_650_xrp_and_protects(tmp_path: Path) -> None:
    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)

    # First service instance writes state mid-cycle before simulated SIGKILL
    svc1 = build_service(cfg, tmp_path, ex, director)
    svc1.planner.state.pending = {"client_id": "xrp-l1-old", "action": "OPEN_BASKET", "side": "LONG", "submitted_at": 1.0}
    svc1.planner.save_state()
    svc1.planner.close()
    svc1.fsm.close()

    # Exchange shows partial fill of 650 XRP + stale duplicate non-reduceOnly entry order
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 650.0, "entry_price": 0.8000, "unrealized_pnl": 0.0, "leverage": 10}]
    ex.open_orders = [
        {"id": "stale-dup-1", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 850.0, "price": 0.7990},
    ]

    # Fresh service after restart recovers from persisted SQLite + atomic JSON snapshot
    svc2 = build_service(cfg, tmp_path, ex, director)
    summary = asyncio.run(svc2.reconcile_on_startup_and_tick(ex.tick(0.8000), startup=True))
    assert summary["status"] == "PARTIAL_OR_SIGKILL_RECOVERED"
    assert summary["adopted_qty"] == 650.0
    assert svc2.planner.state.basket_qty == 650.0
    assert svc2.planner.state.basket_side == "LONG"
    assert "stale-dup-1" in ex.cancelled_ids
    # Verify protective TP & SL placed for EXACT live qty 650 XRP (0 duplicates; BingX Hedge Mode uses positionSide close without reduceOnly)
    tp_orders = [o for o in ex.created_orders if str(o["type"]).lower() == "limit" and o["side"] == "sell" and o["positionSide"] == "LONG"]
    sl_orders = [o for o in ex.created_orders if "STOP" in str(o["type"]).upper()]
    assert any(abs(o["amount"] - 650.0) < 1e-6 for o in tp_orders)
    assert any(abs(o["amount"] - 650.0) < 1e-6 for o in sl_orders)
    svc2.planner.close()
    svc2.fsm.close()


def test_sigkill_tp_hit_offline_sweeps_orphan_sl_and_dedups_reserve(tmp_path: Path) -> None:
    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)

    svc1 = build_service(cfg, tmp_path, ex, director)
    svc1.planner.state.basket_side = "LONG"
    svc1.planner.state.basket_qty = 1000.0
    svc1.planner.state.basket_avg_entry = 0.8000
    svc1.planner.state.dca_levels_filled = 1
    svc1.planner.state.v3_sl_order_id = "sl-orphan-1"
    svc1.planner.save_state()
    svc1.planner.close()
    svc1.fsm.close()

    # While dead, TP filled with +$12.50 gross - $0.50 fee = +$12.00 net, SL still lingering!
    ex.positions = []
    ex.open_orders = [
        {"id": "sl-orphan-1", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 1000.0, "price": 0.7664},
    ]
    ex.my_trades = [
        {"id": "fill-tp-999", "amount": 1000.0, "price": 0.8125, "fee": {"cost": 0.50}},
    ]

    svc2 = build_service(cfg, tmp_path, ex, director)
    res = asyncio.run(svc2.reconcile_on_startup_and_tick(ex.tick(0.8125), startup=True))
    assert res["closed_while_offline"] is True
    assert "sl-orphan-1" in ex.cancelled_ids
    assert float(svc2.reserve_ledger.reserve_balance_vst) == pytest.approx(12.00, abs=1e-4)
    assert svc2.planner.state.basket_side is None
    assert svc2.orphan_orders_swept == 1

    # Re-replay identical trade -> ReserveLedger MUST NOT double-credit!
    recorded_again = svc2._record_reserve_close(
        cycle_id=1, trade_ids=("fill-tp-999",), net_pnl_vst=12.00, fees_vst=0.50
    )
    assert recorded_again is False
    assert float(svc2.reserve_ledger.reserve_balance_vst) == pytest.approx(12.00, abs=1e-4)
    assert (tmp_path / "xrp_reserve_ledger.jsonl").is_file()
    svc2.planner.close()
    svc2.fsm.close()


def test_orphan_sweep_isolates_link_bnb_aave(tmp_path: Path) -> None:
    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    ex.open_orders = [
        {"id": "xrp-ghost-1", "symbol": "XRPUSDT", "positionSide": "SHORT", "type": "LIMIT", "reduceOnly": False, "amount": 500.0, "price": 0.81},
        {"id": "link-live-1", "symbol": "LINKUSDT", "positionSide": "LONG", "type": "LIMIT", "reduceOnly": False, "amount": 10.0, "price": 15.0},
        {"id": "bnb-live-1", "symbol": "BNBUSDT", "positionSide": "LONG", "type": "STOP_MARKET", "reduceOnly": True, "amount": 1.0, "price": 600.0},
    ]
    svc = build_service(cfg, tmp_path, ex, director)
    res = asyncio.run(svc.reconcile_on_startup_and_tick(ex.tick(0.80), startup=True))
    assert res["status"] == "ORPHAN_ORDERS_SWEPT"
    assert ex.cancelled_ids == ["xrp-ghost-1"]
    remaining_syms = {o["symbol"] for o in ex.open_orders}
    assert remaining_syms == {"LINKUSDT", "BNBUSDT"}
    svc.planner.close()
    svc.fsm.close()


def test_hard_1000_vst_budget_cap_blocks_excess(tmp_path: Path) -> None:
    cfg = _make_cfg(capital_budget_vst=1000.0)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    ok, _ = svc.planner.check_pair_budget_cap(
        used_margin_vst=400.0, pending_order_margin_vst=200.0, unrealized_pnl_vst=-150.0, additional_margin_vst=100.0
    )
    assert ok is True
    bad, reason = svc.planner.check_pair_budget_cap(
        used_margin_vst=500.0, pending_order_margin_vst=300.0, unrealized_pnl_vst=-180.0, additional_margin_vst=100.0
    )
    assert bad is False
    assert "PAIR_BUDGET_CAP_EXCEEDED" in reason
    svc.planner.close()
    svc.fsm.close()


def test_crisis_handover_persists_across_restart_and_refuses_live_hedge(tmp_path: Path) -> None:
    cfg = _make_cfg(max_pair_drawdown_vst=300.0, live_emergency_hedge_enabled=False)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 2000.0, "entry_price": 0.96, "unrealized_pnl": -320.0, "leverage": 10}]
    ex.open_orders = [
        {"id": "xrp-grid-2", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 500.0, "price": 0.78},
        {"id": "xrp-sl-1", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 2000.0, "price": 0.75},
    ]

    svc1 = build_service(cfg, tmp_path, ex, director)
    triggered = asyncio.run(svc1.evaluate_crisis_handover(ex.tick(0.80), atr_15m_bps=40.0))
    assert triggered is True
    assert svc1.planner.state.crisis_frozen is True
    # Entry cancelled, protective SL preserved!
    assert "xrp-grid-2" in ex.cancelled_ids
    assert "xrp-sl-1" not in ex.cancelled_ids

    handover_file = tmp_path / "xrp_crisis_handover.json"
    assert handover_file.is_file()
    payload = json.loads(handover_file.read_text(encoding="utf-8"))
    assert payload["live_emergency_hedge_enabled"] is False
    assert payload["crisis_frozen"] is True

    # Fail-closed live emergency hedge guard
    with pytest.raises(PermissionError):
        svc1.planner.refuse_live_emergency_hedge("PAIR_DD_BREACH")
    svc1.planner.close()
    svc1.fsm.close()

    # Freeze persists across restart until explicit token file clears it
    svc2 = build_service(cfg, tmp_path, ex, director)
    assert svc2.planner.state.crisis_frozen is True
    prop = svc2.planner.propose_v3_mirror(price=0.80, spread_bps=2.0, regime="RANGE_CHOP", atr_15m_bps=30.0, now_ts=1000.0)
    assert prop.reason == "V3_CRISIS_FROZEN"

    auth_file = tmp_path / "restart_auth.json"
    auth_file.write_text(json.dumps({"token": "hermes-approved-123"}), encoding="utf-8")
    assert svc2.try_clear_crisis_freeze(auth_file) is True
    assert svc2.planner.state.crisis_frozen is False
    svc2.planner.close()
    svc2.fsm.close()


def test_session_report_exit_flatten_pnl_and_rle(tmp_path: Path) -> None:
    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1000.0
    svc.planner.state.basket_avg_entry = 0.8000
    svc.planner.state.dca_levels_filled = 1
    svc.planner.save_state()
    for _ in range(32):
        svc.actions.append("V3_ACTIVE_CYCLE_RESTING")

    # Simulate timer-end exit flatten at +$6.23 net (approx exit price 0.80663 after 5bps fee)
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1000.0, "entry_price": 0.8000, "unrealized_pnl": 6.63, "leverage": 10}]
    res = asyncio.run(svc.close_all_and_flatten(ex.tick(0.80663)))
    assert res["exit_flatten_pnl_vst"] == pytest.approx(6.23, abs=0.05)

    md = render_session_report(svc, cfg, network=True)
    assert "- V3_ACTIVE_CYCLE_RESTING (x32)" in md
    assert md.count("V3_ACTIVE_CYCLE_RESTING") == 1
    assert "**Exit-Flatten Net VST:** `+6.2" in md
    assert "**Total Session Net VST:** `+6.2" in md
    assert "**Live Emergency Hedge Enabled:** `False`" in md
    svc.planner.close()
    svc.fsm.close()


def test_no_duplicate_stop_market_adopts_exchange_attached_sl(tmp_path: Path) -> None:
    cfg = _make_cfg(leverage=10, base_margin_vst=120.0)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1488.0
    svc.planner.state.basket_avg_entry = 0.8061
    svc.planner.state.dca_levels_filled = 1
    svc.planner.save_state()

    # Exact target SL for 420 bps below 0.8061 -> ~0.7722
    attached_sl = {
        "id": "2136947286868582400",
        "symbol": "XRPUSDT",
        "type": "STOP_MARKET",
        "rawType": "STOP_MARKET",
        "side": "sell",
        "positionSide": "LONG",
        "reduceOnly": True,
        "amount": 1488.0,
        "triggerPrice": 0.7722,
        "clientOrderId": None,
    }
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1488.0, "entry_price": 0.8061, "unrealized_pnl": 0.0, "leverage": 10}]
    ex.open_orders = [attached_sl]

    placed_new = asyncio.run(svc._ensure_v3_protective_sl(ex.tick(0.8061), refresh_orders=True))
    assert placed_new is False
    assert svc.planner.state.v3_sl_order_id == "2136947286868582400"
    assert svc.planner.state.v3_sl_qty == 1488.0
    assert len(ex.created_orders) == 0
    assert len(ex.open_orders) == 1
    svc.planner.close()
    svc.fsm.close()


def test_duplicate_stop_market_sweep_keeps_one_and_preserves_bnb(tmp_path: Path) -> None:
    cfg = _make_cfg(leverage=10, base_margin_vst=120.0)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1488.0
    svc.planner.state.basket_avg_entry = 0.8061
    svc.planner.state.dca_levels_filled = 1
    svc.planner.save_state()

    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1488.0, "entry_price": 0.8061, "unrealized_pnl": 0.0, "leverage": 10}]
    ex.open_orders = [
        {"id": "2136947286868582400", "symbol": "XRPUSDT", "rawType": "STOP_MARKET", "type": "STOP_MARKET", "side": "sell", "positionSide": "LONG", "reduceOnly": True, "amount": 1488.0, "triggerPrice": 0.7722, "clientOrderId": None},
        {"id": "2136947290479878144", "symbol": "XRPUSDT", "rawType": "STOP_MARKET", "type": "STOP_MARKET", "side": "sell", "positionSide": "LONG", "reduceOnly": True, "amount": 1488.0, "triggerPrice": 0.7722, "clientOrderId": "qe-be-xrpusdt-lad-1798322911"},
        {"id": "bnb-sl-999", "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "type": "STOP_MARKET", "side": "sell", "positionSide": "LONG", "reduceOnly": True, "amount": 2.0, "triggerPrice": 580.0, "clientOrderId": "qe-bnb-sl"},
    ]

    asyncio.run(svc.reconcile_on_startup_and_tick(ex.tick(0.8061), startup=False))
    xrp_stops = [o for o in ex.open_orders if o["symbol"] == "XRPUSDT" and "STOP" in str(o["rawType"]).upper()]
    assert len(xrp_stops) == 1
    assert xrp_stops[0]["id"] == "2136947290479878144"  # prefers order with clientOrderId on tie
    assert "2136947286868582400" in ex.cancelled_ids
    assert "bnb-sl-999" not in ex.cancelled_ids
    assert svc.orphan_orders_swept >= 1
    svc.planner.close()
    svc.fsm.close()


def test_foreign_margin_isolation_allows_l3_and_blocks_xrp_over_1000(tmp_path: Path) -> None:
    from quantum_edge_core.contracts.lean import TradeDecision

    cfg = _make_cfg(capital_budget_vst=1000.0, leverage=10, base_margin_vst=120.0)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    # Seed L1 genuinely through LeanExecutor / FSM
    l1_dec = TradeDecision(
        decision_id="xrp-l1-seed", symbol="XRPUSDT", action="OPEN_LONG", order_type="MARKET",
        entry_price=None, qty=1488.0, margin_vst=120.0, leverage=10, reason="V3_MIRROR_RANGE_CHOP", sl_price=0.7722,
    )
    r1 = svc.router.submit(l1_dec, price=0.8061, positions=[], orders=[], immediate_or_cancel=True)
    assert r1.status == "FILLED"
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1488.0
    svc.planner.state.basket_avg_entry = 0.8061
    svc.planner.state.basket_margin_used = 120.0
    svc.planner.state.dca_levels_filled = 1
    svc.planner.state.resting_grid_orders = [
        {"level": 2, "side": "LONG", "client_id": "xrp-l2", "order_id": "oid-l2", "price": 0.7990, "qty": 1877.0, "margin_vst": 150.0}
    ]
    svc.planner.save_state()

    # Heavy foreign margin on same VST account (>2,100 VST across AAVE/BNB/LINK!) + closing TP & SL on XRPUSDT
    ex.positions = [
        {"symbol": "AAVEUSDT", "positionSide": "LONG", "contracts": 30.0, "entry_price": 218.0, "initialMargin": 654.0, "unrealized_pnl": -12.0, "leverage": 10},
        {"symbol": "BNBUSDT", "positionSide": "LONG", "contracts": 12.0, "entry_price": 616.0, "initialMargin": 740.0, "unrealized_pnl": -5.0, "leverage": 10},
        {"symbol": "LINKUSDT", "positionSide": "SHORT", "contracts": 500.0, "entry_price": 14.74, "initialMargin": 737.0, "unrealized_pnl": 0.0, "leverage": 10},
        {"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1488.0, "entry_price": 0.8061, "initialMargin": 120.0, "unrealized_pnl": -5.8, "leverage": 10},
    ]
    ex.open_orders = [
        {"id": "oid-l2", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "buy", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1877.0, "price": 0.7990},
        {"id": "oid-tp", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1488.0, "price": 0.8166},
        {"id": "oid-sl", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 1488.0, "price": 0.7722},
    ]
    tick = ex.tick(0.8022)
    pos_m, pend_m, adv_u = svc.compute_xrp_scoped_margin(tick)
    assert pos_m == pytest.approx(120.0, abs=0.5)
    assert pend_m == pytest.approx(150.0, abs=1.0)  # excludes closing TP & SL!
    assert adv_u == pytest.approx(5.8, abs=0.1)
    ok_l3, _ = svc.planner.check_pair_budget_cap(
        used_margin_vst=pos_m, pending_order_margin_vst=pend_m, unrealized_pnl_vst=-adv_u, additional_margin_vst=180.0
    )
    assert ok_l3 is True

    # L3 actually passes through LeanExecutor without foreign-symbol CAPITAL_BUDGET_EXCEEDED!
    placed = asyncio.run(svc._ensure_v3_resting_grid_orders(tick, 60.0))
    assert placed == 1
    assert any(int(g["level"]) == 3 for g in svc.planner.state.resting_grid_orders)

    # Pushing XRP itself > 1,000 VST MUST still be blocked deterministically
    bad_xrp, bad_reason = svc.planner.check_pair_budget_cap(
        used_margin_vst=pos_m, pending_order_margin_vst=pend_m, unrealized_pnl_vst=-adv_u, additional_margin_vst=800.0
    )
    assert bad_xrp is False and "PAIR_BUDGET_CAP_EXCEEDED" in bad_reason
    svc.planner.close()
    svc.fsm.close()


def test_weekend_only_cme_window_and_pre_monday_flatten(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from unittest.mock import patch
    from quantum_edge_core.strategies.xrp_dca_hedge_engine import classify_cme_weekend_window

    assert classify_cme_weekend_window(datetime(2026, 12, 25, 20, 59, tzinfo=timezone.utc), 60) == "WEEKDAY_PAUSED"
    assert classify_cme_weekend_window(datetime(2026, 12, 25, 21, 0, tzinfo=timezone.utc), 60) == "OPEN_TRADING"
    assert classify_cme_weekend_window(datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc), 60) == "OPEN_TRADING"
    assert classify_cme_weekend_window(datetime(2026, 12, 27, 20, 5, tzinfo=timezone.utc), 60) == "PRE_MONDAY_FLATTEN"
    assert classify_cme_weekend_window(datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc), 60) == "WEEKDAY_PAUSED"

    # End-to-end PRE_MONDAY_FLATTEN closes open XRP position + cancels resting grid orders
    cfg = _make_cfg(weekend_only=True, weekend_flatten_lead_min=60)
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1000.0
    svc.planner.state.basket_avg_entry = 0.8000
    svc.planner.state.dca_levels_filled = 1
    svc.planner.state.resting_grid_orders = [{"level": 2, "side": "LONG", "order_id": "wk-g2", "price": 0.79, "qty": 1000.0}]
    svc.planner.save_state()
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1000.0, "entry_price": 0.8000, "unrealized_pnl": 2.0, "leverage": 10}]
    ex.open_orders = [{"id": "wk-g2", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "buy", "type": "LIMIT", "reduceOnly": False, "amount": 1000.0, "price": 0.79}]

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 27, 20, 5, tzinfo=timezone.utc)

    with patch("quantum_edge_core.dyn_dca_bot.main.datetime", _FixedDatetime):
        act = asyncio.run(svc.step(ex.tick(0.8020)))
    assert act == "WEEKEND_PRE_MONDAY_FLATTEN"
    assert svc.planner.state.basket_side is None
    assert "wk-g2" in ex.cancelled_ids
    svc.planner.close()
    svc.fsm.close()


def test_resilient_network_error_backoff_recovery_and_reconcile(tmp_path: Path) -> None:
    import ccxt
    from tools.run_xrp_dca_hedge import build_parser, run_resilient_tick_loop

    # Verify CLI defaults: --flatten-limit-sec == 20.0, --weekend-flatten-lead-min == 15
    parsed = build_parser().parse_args(["--dry-run"])
    assert parsed.flatten_limit_sec == pytest.approx(20.0)
    assert parsed.weekend_flatten_lead_min == 15

    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)

    # Seed an orphan XRPUSDT order on exchange to prove post-error recovery triggers reconcile_on_startup_and_tick
    ex.open_orders = [
        {"id": "xrp-net-orphan-1", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 500.0, "price": 0.78}
    ]

    attempts = {"n": 0}
    slept_backoffs: list[float] = []

    def _flaky_snapshot() -> MarketTick:
        attempts["n"] += 1
        if 2 <= attempts["n"] <= 4:
            # 3 consecutive ccxt.NetworkError("GET .../user/balance") mid-session (ticks after startup)!
            raise ccxt.NetworkError("bingx GET https://open-api-vst.bingx.com/openApi/swap/v2/user/balance")
        if attempts["n"] == 5:
            # Inject an orphan order that appeared during the 3-error outage so recovery must sweep it
            ex.open_orders.append(
                {"id": "xrp-outage-orphan-2", "symbol": "XRPUSDT", "positionSide": "SHORT", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 400.0, "price": 0.83}
            )
        return ex.tick(0.8000)

    async def _fast_backoff_sleep(sec: float) -> None:
        slept_backoffs.append(round(float(sec), 2))

    async def _drive() -> None:
        stop = asyncio.Event()
        deadline = asyncio.get_running_loop().time() + 120.0
        await run_resilient_tick_loop(
            svc,
            cfg,
            _flaky_snapshot,
            stop=stop,
            deadline=deadline,
            tick_interval_sec=0.001,
            network=True,
            max_ticks=2,
            backoff_sleep_fn=_fast_backoff_sleep,
        )

    asyncio.run(_drive())
    assert attempts["n"] == 5  # Tick 1 OK, Attempts 2..4 NetworkError, Attempt 5 recovered cleanly!
    assert svc.network_error_recoveries == 3
    assert slept_backoffs == [2.0, 5.0, 10.0]
    assert "xrp-net-orphan-1" in ex.cancelled_ids
    assert "xrp-outage-orphan-2" in ex.cancelled_ids
    assert svc.reconciliations_count >= 2

    md = render_session_report(svc, cfg, network=True)
    assert "**Network Error Recoveries:** `3`" in md
    svc.planner.close()
    svc.fsm.close()


def test_gentle_passive_limit_first_flatten_fill_and_timeout_market_fallback(tmp_path: Path) -> None:
    # --- Path A: Passive top-of-book LIMIT close fills (maker fee 2 bps, protective SL stays alive until filled, 0 orphans) ---
    dir_a = tmp_path / "limit_fill"
    dir_a.mkdir()
    cfg = _make_cfg()
    ex_a = _MockExchange()
    director_a = RegimeDirector(_MockTransport(), interval_sec=900)
    svc_a = build_service(cfg, dir_a, ex_a, director_a, flatten_limit_sec=0.30)
    svc_a.planner.state.basket_side = "LONG"
    svc_a.planner.state.basket_qty = 1000.0
    svc_a.planner.state.basket_avg_entry = 0.8000
    svc_a.planner.state.dca_levels_filled = 1
    svc_a.planner.state.resting_grid_orders = [{"level": 2, "side": "LONG", "order_id": "g2-a", "price": 0.7900, "qty": 1000.0}]
    svc_a.planner.state.resting_tp_order = {"order_id": "tp-a", "price": 0.8120, "qty": 1000.0, "side": "LONG"}
    svc_a.planner.state.v3_sl_order_id = "sl-a"
    svc_a.planner.save_state()

    ex_a.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1000.0, "entry_price": 0.8000, "unrealized_pnl": 6.0, "leverage": 10}]
    ex_a.open_orders = [
        {"id": "g2-a", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "buy", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1000.0, "price": 0.7900},
        {"id": "tp-a", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1000.0, "price": 0.8120},
        {"id": "sl-a", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 1000.0, "triggerPrice": 0.7664},
    ]

    sl_alive_during_limit_poll = {"alive": False}
    orig_fetch_a = ex_a.fetch_order

    def _fill_passive_limit_on_poll(order_id, symbol=None):
        # Verify protective SL is STILL open on exchange while passive LIMIT close is working!
        if any(str(o.get("id")) == "sl-a" for o in ex_a.open_orders):
            sl_alive_during_limit_poll["alive"] = True
        for o in ex_a.created_orders:
            if str(o.get("id")) == str(order_id) and str(o.get("type")).lower() == "limit":
                o["status"] = "closed"
                o["filled"] = float(o["amount"])
                o["average"] = float(o["price"])
                ex_a.open_orders = [x for x in ex_a.open_orders if str(x.get("id")) != str(order_id)]
        return orig_fetch_a(order_id, symbol)

    ex_a.fetch_order = _fill_passive_limit_on_poll  # type: ignore[method-assign]
    tick_a = ex_a.tick(0.8060)  # ask = 0.8061 -> gross = 1000 * (0.8061 - 0.8000) = +6.10, maker fee 2bps = 0.1612 -> net ~ +5.9388
    res_a = asyncio.run(svc_a.close_all_and_flatten(tick_a, flatten_limit_sec=0.25, poll_interval_sec=0.02))
    assert res_a["close_mode"] == "PASSIVE_LIMIT"
    assert sl_alive_during_limit_poll["alive"] is True
    assert not any(str(o.get("type")).lower() == "market" for o in ex_a.created_orders)
    assert len(ex_a.open_orders) == 0  # 0 orphan orders!
    assert "sl-a" in ex_a.cancelled_ids
    expected_maker_net = 1000.0 * (0.8061 - 0.8000) - 1000.0 * 0.8061 * 0.0002
    assert res_a["exit_flatten_pnl_vst"] == pytest.approx(expected_maker_net, abs=0.02)
    svc_a.planner.close()
    svc_a.fsm.close()

    # --- Path B: Passive LIMIT times out -> cancels unfilled LIMIT & executes reduceOnly MARKET fallback cleanly (0 orphans) ---
    dir_b = tmp_path / "market_fallback"
    dir_b.mkdir()
    ex_b = _MockExchange()
    director_b = RegimeDirector(_MockTransport(), interval_sec=900)
    svc_b = build_service(cfg, dir_b, ex_b, director_b, flatten_limit_sec=0.08)
    svc_b.planner.state.basket_side = "SHORT"
    svc_b.planner.state.basket_qty = 1000.0
    svc_b.planner.state.basket_avg_entry = 0.8000
    svc_b.planner.state.dca_levels_filled = 1
    svc_b.planner.state.resting_grid_orders = [{"level": 2, "side": "SHORT", "order_id": "g2-b", "price": 0.8100, "qty": 1000.0}]
    svc_b.planner.state.v3_sl_order_id = "sl-b"
    svc_b.planner.save_state()

    ex_b.positions = [{"symbol": "XRPUSDT", "positionSide": "SHORT", "contracts": 1000.0, "entry_price": 0.8000, "unrealized_pnl": 5.0, "leverage": 10}]
    ex_b.open_orders = [
        {"id": "g2-b", "symbol": "XRPUSDT", "positionSide": "SHORT", "side": "sell", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1000.0, "price": 0.8100},
        {"id": "sl-b", "symbol": "XRPUSDT", "positionSide": "SHORT", "side": "buy", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 1000.0, "triggerPrice": 0.8336},
    ]

    tick_b = ex_b.tick(0.7950)  # SHORT closed at market 0.7950 -> gross +5.00 - taker fee 5bps (0.3975) = +4.6025
    res_b = asyncio.run(svc_b.close_all_and_flatten(tick_b, flatten_limit_sec=0.06, poll_interval_sec=0.02))
    assert res_b["close_mode"] == "MARKET"
    lim_orders_b = [o for o in ex_b.created_orders if str(o.get("type")).lower() == "limit"]
    mkt_orders_b = [o for o in ex_b.created_orders if str(o.get("type")).lower() == "market"]
    assert len(lim_orders_b) == 1 and str(lim_orders_b[0]["id"]) in ex_b.cancelled_ids
    assert len(mkt_orders_b) == 1
    assert len(ex_b.open_orders) == 0  # 0 orphan orders!
    assert "sl-b" in ex_b.cancelled_ids
    expected_taker_net = 1000.0 * (0.8000 - 0.7950) - 1000.0 * 0.7950 * 0.0005
    assert res_b["exit_flatten_pnl_vst"] == pytest.approx(expected_taker_net, abs=0.02)
    svc_b.planner.close()
    svc_b.fsm.close()


def test_bingx_109500_transient_retry_in_loop_and_flatten_plus_109201_cancel_debounce(tmp_path: Path) -> None:
    import ccxt
    from quantum_edge_core.dyn_dca_bot.main import is_transient_network_error
    from tools.run_xrp_dca_hedge import run_resilient_tick_loop

    err_net_issue = ccxt.ExchangeError('bingx {"code":109500,"msg":"network issue, please retry later","data":{}}')
    err_sys_busy = ccxt.ExchangeError('bingx {"code":109500,"msg":"The current system is busy, please try again later"}')
    err_dup_1s = ccxt.ExchangeError('bingx {"code":109201,"msg":"The same order number is only allowed to be submitted once within 1 second."}')
    assert is_transient_network_error(err_net_issue) is True
    assert is_transient_network_error(err_sys_busy) is True
    assert is_transient_network_error(err_dup_1s) is True
    assert is_transient_network_error(ccxt.ExchangeError('bingx {"code":101204,"msg":"Insufficient margin"}')) is False

    # 1) Main tick loop survives ccxt.ExchangeError 109500 (both "network issue" and "system is busy")
    cfg = _make_cfg()
    ex = _MockExchange()
    director = RegimeDirector(_MockTransport(), interval_sec=900)
    svc = build_service(cfg, tmp_path, ex, director)
    snap_calls = {"n": 0}
    loop_sleeps: list[float] = []

    def _bingx_109500_snapshot() -> MarketTick:
        snap_calls["n"] += 1
        if snap_calls["n"] == 1:
            raise err_net_issue
        if snap_calls["n"] == 2:
            raise err_sys_busy
        return ex.tick(0.8000)

    async def _fast_sleep(sec: float) -> None:
        loop_sleeps.append(round(float(sec), 2))

    async def _run_loop() -> None:
        stop = asyncio.Event()
        await run_resilient_tick_loop(
            svc, cfg, _bingx_109500_snapshot,
            stop=stop, deadline=asyncio.get_running_loop().time() + 60.0,
            tick_interval_sec=0.001, network=True, max_ticks=1, backoff_sleep_fn=_fast_sleep,
        )

    asyncio.run(_run_loop())
    assert snap_calls["n"] == 3
    assert svc.network_error_recoveries == 2
    assert loop_sleeps == [2.0, 5.0]

    # 2) 1.2s per-order-id cancel debounce prevents duplicate cancel_order(oid) within 1 second (zero 109201!)
    ex.open_orders = [
        {"id": "dup-oid-777", "symbol": "XRPUSDT", "positionSide": "LONG", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 500.0, "price": 0.79}
    ]
    c1 = asyncio.run(svc._cancel_exchange_order_raw({"id": "dup-oid-777"}))
    c2 = asyncio.run(svc._cancel_resting_order({"order_id": "dup-oid-777"}, is_dca=False))
    c3 = asyncio.run(svc._cancel_exchange_order_raw({"id": "dup-oid-777"}))
    assert c1 is True and c2 is True and c3 is True
    assert ex.cancelled_ids.count("dup-oid-777") == 1  # sent to exchange strictly ONCE within 1.2s!

    # 3) close_all_and_flatten retries transient BingX 109500 on BOTH cancel_order AND create_order (backoff 1.5->3.0s)
    svc._reset_basket_preserving_session()
    svc.planner.state.basket_side = "LONG"
    svc.planner.state.basket_qty = 1000.0
    svc.planner.state.basket_avg_entry = 0.8000
    svc.planner.state.dca_levels_filled = 1
    svc.planner.state.resting_tp_order = {"order_id": "tp-109500", "price": 0.8120, "qty": 1000.0, "side": "LONG"}
    svc.planner.state.v3_sl_order_id = "sl-109500"
    svc.planner.save_state()
    ex.positions = [{"symbol": "XRPUSDT", "positionSide": "LONG", "contracts": 1000.0, "entry_price": 0.8000, "unrealized_pnl": 4.0, "leverage": 10}]
    ex.open_orders = [
        {"id": "tp-109500", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "LIMIT", "rawType": "LIMIT", "reduceOnly": False, "amount": 1000.0, "price": 0.8120},
        {"id": "sl-109500", "symbol": "XRPUSDT", "positionSide": "LONG", "side": "sell", "type": "STOP_MARKET", "rawType": "STOP_MARKET", "reduceOnly": True, "amount": 1000.0, "triggerPrice": 0.7664},
    ]

    orig_cancel = ex.cancel_order
    orig_create = ex.create_order
    cancel_flaky_count = {"n": 0}
    create_flaky_count = {"n": 0}
    flatten_sleeps: list[float] = []

    def _flaky_cancel(order_id, symbol=None):
        cancel_flaky_count["n"] += 1
        if cancel_flaky_count["n"] == 1:
            raise err_net_issue
        return orig_cancel(order_id, symbol)

    def _flaky_create(*args, **kwargs):
        create_flaky_count["n"] += 1
        if create_flaky_count["n"] <= 2:
            raise err_sys_busy
        return orig_create(*args, **kwargs)

    ex.cancel_order = _flaky_cancel  # type: ignore[method-assign]
    ex.create_order = _flaky_create  # type: ignore[method-assign]

    async def _fast_flatten_sleep(sec: float) -> None:
        flatten_sleeps.append(round(float(sec), 2))

    res_flat = asyncio.run(svc.close_all_and_flatten(ex.tick(0.8040), flatten_limit_sec=0.0, retry_sleep_fn=_fast_flatten_sleep))
    assert res_flat["status"] == "SESSION_FLATTENED"
    assert res_flat["exit_flatten_pnl_vst"] > 3.5
    assert flatten_sleeps == [1.5, 1.5, 3.0]  # 1 cancel retry (1.5s) + 2 close-submit retries (1.5s, 3.0s)
    assert svc.network_error_recoveries == 5
    assert len(ex.open_orders) == 0  # 0 orphans!
    # Notice tp-109500 was also present in tick.orders after _cancel_resting_tp, and 1.2s debounce prevented double cancel!
    assert ex.cancelled_ids.count("tp-109500") == 1
    svc.planner.close()
    svc.fsm.close()
