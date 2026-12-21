"""Offline unit tests for XRPUSDT DynDCA v3 (4-Year 1h Bar Simulator + Live Regime-Mirrored Bot).

Strictly offline: ZERO live network calls, REAL_TRADING=false, no @pytest.mark.asyncio.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np

from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
from quantum_edge_core.dyn_dca_bot.main import MarketTick
from quantum_edge_core.evaluation.model_arena import simulate_xrp_dyndca_grid_bar_v3
from quantum_edge_core.orchestrator.regime_director import RegimeDirector
from tools.run_xrp_dca_hedge import MockDirectorTransport, build_service


def test_v35_xrp_bar_simulator_sl_over_tp_no_samebar_tp_funding_short_mirror_and_vol_shock() -> None:
    """Verify simulate_xrp_dyndca_grid_bar_v3: SL>TP, no same-bar TP, 8h funding, SHORT-DCA & VOL_SHOCK pause."""
    n = 400
    base_ts = 1_700_000_000_000
    ts = base_ts + np.arange(n, dtype=np.int64) * 3_600_000
    c = np.empty(n, dtype=np.float64)
    regs = np.empty(n, dtype=object)

    # 1) RANGE_CHOP (0..120)
    t1 = np.arange(120)
    c[:120] = 1.00 + 0.02 * np.sin(2.0 * np.pi * t1 / 24.0)
    regs[:120] = "RANGE_CHOP"
    # 2) TREND_DOWN (120..260) -> activates SHORT-DCA!
    t2 = np.arange(140)
    c[120:260] = 1.00 - 0.25 * (t2 / 140.0) + 0.01 * np.sin(2.0 * np.pi * t2 / 20.0)
    regs[120:260] = "TREND_DOWN"
    # 3) VOL_SHOCK (260..300) -> pauses new cycles
    c[260:300] = 0.75 + 0.03 * np.sin(np.arange(40))
    regs[260:300] = "VOL_SHOCK"
    # 4) TREND_UP (300..400)
    t4 = np.arange(100)
    c[300:400] = 0.75 + 0.15 * (t4 / 100.0) + 0.01 * np.sin(2.0 * np.pi * t4 / 20.0)
    regs[300:400] = "TREND_UP"

    h = c * 1.005
    l = c * 0.995
    f_ts = ts[::8]
    f_r = np.full(len(f_ts), 0.0005, dtype=np.float64)

    res = simulate_xrp_dyndca_grid_bar_v3(
        ts, h, l, c, regs, bar_minutes=60, funding_ts=f_ts, funding_rate=f_r, spread_bps=28.0
    )
    assert res["available"] is True
    assert res["n_cycles"] > 0
    assert res["n_long_cycles"] > 0 and res["n_short_cycles"] > 0
    assert res["n_vol_shock_paused_bars"] > 0
    assert res["total_funding_cost_vst"] != 0.0

    # Pessimistic SL > TP same-bar precedence & TP blocked on L1 fill bar
    ts_s = base_ts + np.arange(20, dtype=np.int64) * 3_600_000
    c_s = np.full(20, 1.0, dtype=np.float64)
    h_s = np.full(20, 1.001, dtype=np.float64)
    l_s = np.full(20, 0.999, dtype=np.float64)
    # Bar 0: spikes high enough to hit TP (+5%) on exact L1 fill bar -> MUST NOT TP on bar 0!
    h_s[0] = 1.05
    # Bar 1: hits BOTH SL (-5%) and TP (+5%) -> pessimistic SL > TP MUST win!
    l_s[1] = 0.95
    h_s[1] = 1.05
    r_pess = simulate_xrp_dyndca_grid_bar_v3(
        ts_s, h_s, l_s, c_s, np.full(20, "RANGE_CHOP", dtype=object),
        bar_minutes=60, spread_bps=1.4, hard_sl_bps=420.0, cooldown_after_sl_min=2000,
    )
    assert r_pess["n_sl_exits"] == 1
    assert r_pess["n_tp_exits"] == 0
    assert r_pess["v3_total_pnl_vst"] < 0.0


class _MockV3Venue:
    """In-memory mock venue recording create_order / cancel_order calls for live v3 bot tests."""

    _qe_sandbox_verified = True

    def __init__(self) -> None:
        self.positions: dict[str, dict[str, Any]] = {}
        self.open_orders: dict[str, dict[str, Any]] = {}
        self.all_orders: dict[str, dict[str, Any]] = {}
        self.create_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[str] = []
        self._seq = 0

    def create_order(self, symbol=None, type=None, side=None, amount=None, price=None, params=None):
        self._seq += 1
        oid = f"ord-{self._seq}"
        p = dict(params or {})
        self.create_calls.append({"id": oid, "symbol": symbol, "type": type, "side": side, "amount": amount, "price": price, "params": p})
        pos_side = str(p.get("positionSide") or ("LONG" if side == "buy" else "SHORT")).upper()
        t_up = str(type or "").upper()
        if t_up == "STOP_MARKET":
            rec = {
                "id": oid, "symbol": "XRPUSDT", "type": "STOP_MARKET", "rawType": "STOP_MARKET",
                "side": side, "amount": float(amount), "stopPrice": float(p.get("stopPrice") or 0.0),
                "positionSide": pos_side, "status": "open", "reduceOnly": p.get("reduceOnly"),
                "clientOrderId": p.get("clientOrderId"), "info": {"type": "STOP_MARKET", "positionSide": pos_side, "stopPrice": str(p.get("stopPrice") or 0.0)},
            }
            self.open_orders[oid] = rec
            self.all_orders[oid] = rec
            return rec
        if t_up == "MARKET":
            is_close = (side == "sell" and pos_side == "LONG") or (side == "buy" and pos_side == "SHORT")
            fill_px = float(price or 1.0)
            coid = str(p.get("clientOrderId") or "")
            if is_close:
                self.positions.pop(pos_side, None)
            else:
                self.positions[pos_side] = {
                    "symbol": "XRPUSDT", "positionSide": pos_side, "contracts": float(amount),
                    "entry_price": fill_px, "mark_price": fill_px, "unrealized_pnl": 0.0, "leverage": 20,
                }
            rec = {"id": oid, "status": "closed", "filled": float(amount), "average": fill_px, "clientOrderId": coid}
            self.all_orders[oid] = rec
            return rec
        # LIMIT order: L1 fills immediately if reason starts with V3_MIRROR or OPEN_; L2/L3/TP rest open
        coid = str(p.get("clientOrderId") or "")
        is_close = (side == "sell" and pos_side == "LONG") or (side == "buy" and pos_side == "SHORT")
        if (not is_close) and (pos_side not in self.positions):
            # L1 immediate fill
            self.positions[pos_side] = {
                "symbol": "XRPUSDT", "positionSide": pos_side, "contracts": float(amount),
                "entry_price": float(price), "mark_price": float(price), "unrealized_pnl": 0.0, "leverage": 20,
            }
            rec = {"id": oid, "status": "closed", "filled": float(amount), "average": float(price), "clientOrderId": coid}
            self.all_orders[oid] = rec
            return rec
        # Resting L2/L3 or TP
        rec = {
            "id": oid, "symbol": "XRPUSDT", "type": "LIMIT", "rawType": "LIMIT", "side": side,
            "amount": float(amount), "price": float(price), "positionSide": pos_side,
            "status": "open", "reduceOnly": is_close, "clientOrderId": coid,
        }
        self.open_orders[oid] = rec
        self.all_orders[oid] = rec
        return rec

    def cancel_order(self, order_id: str, symbol: str = "XRP/USDT:USDT"):
        self.cancel_calls.append(str(order_id))
        if str(order_id) in self.open_orders:
            rec = self.open_orders.pop(str(order_id))
            rec["status"] = "canceled"
        return {"id": str(order_id), "status": "canceled"}

    def fetch_order(self, order_id: str, symbol: str = "XRP/USDT:USDT"):
        return self.all_orders.get(str(order_id), {"id": str(order_id), "status": "canceled", "filled": 0.0})

    def fetch_open_orders(self, symbol: str | None = None):
        return list(self.open_orders.values())


def _bars_for_regime(regime: str, px: float = 1.0) -> list[dict]:
    bars = []
    if regime == "RANGE_CHOP":
        for i in range(60):
            c = px * (1.0 + 0.001 * np.sin(i / 3.0))
            bars.append({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 100.0})
    elif regime == "TREND_DOWN":
        for i in range(60):
            c = px * (1.08 - 0.08 * (i / 59.0))
            bars.append({"open": c * 1.001, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": 100.0})
    elif regime == "VOL_SHOCK":
        for i in range(59):
            bars.append({"open": px, "high": px * 1.0005, "low": px * 0.9995, "close": px, "volume": 100.0})
        # Final bar huge volatility spike (> 2x baseline)
        bars.append({"open": px, "high": px * 1.06, "low": px * 0.94, "close": px, "volume": 500.0})
    return bars


def test_v35_xrp_live_bot_v3_mirror_regimes_grid_sl_resize_ttl_and_cooldown(tmp_path: Path) -> None:
    """Verify live DynDCAService in --v3-mirror mode: LONG/SHORT/VOL_SHOCK, P4 grid, Maker TP, atomic SL resize (0 reduceOnly), 48h TTL & 120m cooldown."""
    cfg = DynDCAConfig(
        capital_budget_vst=1000.0,
        leverage=20,
        base_margin_vst=120.0,
        max_allowed_spread_bps=35.0,
        enable_v3_regime_mirror=True,
        v3_max_levels=3,
        v3_level_weights=(1.0, 1.25, 1.50),
        v3_step_atr_mult=1.05,
        v3_step_spread_mult=2.2,
        v3_tp_min_bps=130.0,
        v3_hard_sl_bps=420.0,
        v3_cycle_ttl_minutes=2880,
        v3_cooldown_after_sl_minutes=120,
    )
    venue = _MockV3Venue()
    director = RegimeDirector(MockDirectorTransport(), interval_sec=900.0)
    service = build_service(cfg, tmp_path, venue, director)
    # Use 28 bps spread (bid=0.9986, ask=1.0014) -> step >= 2.2 * 28 = 61.6 bps
    bid, ask = 0.9986, 1.0014

    # 1) VOL_SHOCK when FLAT -> blocks starting a new cycle!
    t_shock = MarketTick(1.0, bid, ask, positions=[], orders=[], bars_15m=_bars_for_regime("VOL_SHOCK", 1.0))
    act_shock = asyncio.run(service.step(t_shock))
    assert act_shock == "V3_VOL_SHOCK_PAUSE"
    assert service.planner.state.basket_side is None

    # 2) RANGE_CHOP when FLAT -> opens LONG L1 via MARKET + immediately rests L2/L3 + PostOnly TP (>= 130 bps) + STOP_MARKET SL (NO reduceOnly!)
    t_range = MarketTick(1.0, bid, ask, positions=[], orders=[], bars_15m=_bars_for_regime("RANGE_CHOP", 1.0))
    act_open = asyncio.run(service.step(t_range))
    assert act_open == "OPEN_BASKET"
    assert str(venue.create_calls[0]["type"]).upper() == "MARKET"
    assert venue.create_calls[0]["price"] is None
    st = service.planner.state
    assert st.basket_side == "LONG"
    assert len(st.resting_grid_orders) == 2  # L2 (1.25x = 150 VST) & L3 (1.50x = 180 VST)
    assert st.resting_grid_orders[0]["margin_vst"] == 150.0
    assert st.resting_grid_orders[1]["margin_vst"] == 180.0
    assert st.resting_tp_order is not None
    assert st.resting_tp_order["price"] >= st.basket_avg_entry * 1.013  # >= 130 bps Maker TP
    sl_calls = [c for c in venue.create_calls if c["type"] == "STOP_MARKET"]
    assert len(sl_calls) == 1
    assert "reduceOnly" not in sl_calls[0]["params"]  # Hedge Mode NO reduceOnly!
    assert sl_calls[0]["params"]["positionSide"] == "LONG"

    # 3) VOL_SHOCK while cycle is ALREADY OPEN -> MUST NOT cancel resting L2/L3!
    t_open_shock = MarketTick(
        1.0, bid, ask,
        positions=list(venue.positions.values()),
        orders=list(venue.open_orders.values()),
        bars_15m=_bars_for_regime("VOL_SHOCK", 1.0),
    )
    act_mid = asyncio.run(service.step(t_open_shock))
    assert act_mid == "V3_ACTIVE_CYCLE_RESTING"
    assert len(service.planner.state.resting_grid_orders) == 2

    # 4) Simulate L2 fill -> atomic create-first/cancel-second SL resize covers full L1+L2 qty!
    l2 = service.planner.state.resting_grid_orders[0]
    venue.open_orders.pop(l2["order_id"], None)
    venue.all_orders[l2["order_id"]] = {"id": l2["order_id"], "status": "closed", "filled": l2["qty"], "average": l2["price"]}
    venue.positions["LONG"]["contracts"] += l2["qty"]
    t_l2 = MarketTick(
        l2["price"], l2["price"] - 0.001, l2["price"] + 0.001,
        positions=list(venue.positions.values()),
        orders=list(venue.open_orders.values()),
        bars_15m=_bars_for_regime("RANGE_CHOP", l2["price"]),
    )
    asyncio.run(service.step(t_l2))
    sl_calls_after = [c for c in venue.create_calls if c["type"] == "STOP_MARKET"]
    assert len(sl_calls_after) >= 2
    assert sl_calls_after[-1]["amount"] == venue.positions["LONG"]["contracts"]

    # 5) 48h Vertical TTL close
    service.planner.state.cycle_opened_ts = time.time() - (49 * 3600)
    t_ttl = MarketTick(
        1.0, bid, ask,
        positions=list(venue.positions.values()),
        orders=list(venue.open_orders.values()),
        bars_15m=_bars_for_regime("RANGE_CHOP", 1.0),
    )
    act_ttl = asyncio.run(service.step(t_ttl))
    assert act_ttl == "V3_CYCLE_TTL_48H"
    assert service.planner.state.basket_side is None

    # 6) TREND_DOWN when FLAT -> opens SHORT-DCA mirror!
    t_down = MarketTick(1.0, bid, ask, positions=[], orders=[], bars_15m=_bars_for_regime("TREND_DOWN", 1.0), btc_4h_bps=-95.0)
    act_short = asyncio.run(service.step(t_down))
    assert act_short == "OPEN_BASKET"
    assert service.planner.state.basket_side == "SHORT"

    # 7) External hard SL close -> triggers 120m post-SL cooldown!
    venue.positions.clear()
    t_after_sl = MarketTick(1.0, bid, ask, positions=[], orders=[], bars_15m=_bars_for_regime("RANGE_CHOP", 1.0))
    act_reset = asyncio.run(service.step(t_after_sl))
    assert act_reset == "EXCHANGE_POSITION_CLOSED_RESET"
    act_cd = asyncio.run(service.step(t_after_sl))
    assert act_cd == "V3_SL_COOLDOWN"

    service.planner.close()
    service.fsm.close()
