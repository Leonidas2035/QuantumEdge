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
