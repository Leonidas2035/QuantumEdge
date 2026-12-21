"""Arena v3.5 Phase 1 Offline Unit Tests: Risk Hierarchy, Portfolio Heat Cap, Spread-Aware Runaway,
Pre-Fill SL, 60/25/15% Ladder, batchOrders, Income Reconciliation & Telemetry.

100% offline, REAL_TRADING=false, zero network calls, no @pytest.mark.asyncio (uses asyncio.run).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from quantum_edge_core.execution.bingx_vst_adapter import (
    place_vst_batch_orders,
    reconcile_vst_income_breakdown,
)
from quantum_edge_core.execution.position_protection import (
    PlannedLadderProtection,
    PositionProtectionWatcher,
)
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.policy_bridge import (
    apply_directional_portfolio_heat_cap,
    build_quantized_ladder_bundle,
    compute_spread_aware_runaway_floor_bps,
    resolve_effective_risk_budget_vst,
)
from tools.run_vst_session import _render_session_report, poll_local_llm_metrics


class _FakeSandboxClient:
    """Strictly offline sandbox client mock (zero network calls)."""

    def __init__(self, *, fail_batch: bool = False) -> None:
        self.id = "bingx"
        self.urls = {"api": {"swap": "https://open-api-vst.bingx.com"}}
        self._qe_vst_sandbox_verified = True
        self.fail_batch = fail_batch
        self.calls: list[tuple[str, Any]] = []
        self._order_seq = 1000
        self.income_pages: dict[str, list[dict[str, Any]]] = {}

    def swapV2PrivatePostTradeBatchOrders(self, params: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("batchOrders", params))
        if self.fail_batch:
            raise RuntimeError("mock batchOrders unsupported")
        items = json.loads(params["batchOrders"])
        out_orders = []
        for _ in items:
            self._order_seq += 1
            out_orders.append({"orderId": str(self._order_seq)})
        return {"code": 0, "data": {"orders": out_orders}}

    def create_order(self, symbol: str, order_type: str, side: str, amount: float, price: float | None, params: dict[str, Any]) -> dict[str, Any]:
        self._order_seq += 1
        oid = str(self._order_seq)
        self.calls.append(("create_order", {"symbol": symbol, "type": order_type, "side": side, "amount": amount, "price": price, "params": dict(params), "id": oid}))
        return {"id": oid, "info": {"orderId": oid}}

    def cancel_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        self.calls.append(("cancel_order", {"order_id": str(order_id), "symbol": symbol}))
        return {"id": str(order_id), "status": "canceled"}

    def swapV2PrivateGetUserIncome(self, params: dict[str, Any]) -> dict[str, Any]:
        sym = str(params.get("symbol") or "")
        return {"code": 0, "data": list(self.income_pages.get(sym, []))}


def test_v35_p1_risk_hierarchy_no_silent_24_clamp_and_asia_open_085() -> None:
    # 1. Explicit CLI --max-risk-vst 75 is NOT clamped to 24.0 or 12.0!
    r_cli = resolve_effective_risk_budget_vst(
        allocated_budget_vst=10_000.0,
        cli_max_risk_vst=75.0,
        env_max_risk_vst=24.0,
        default_max_risk_vst=50.0,
        conviction_6=0.50,  # conv_mult = 1.0
        har_vol_bps=45.0,
        target_vol_bps=45.0,
        current_dd_pct=0.0,
        is_asia_open=False,
    )
    assert r_cli["source"] == "CLI"
    assert r_cli["hard_cap_vst"] == pytest.approx(200.0)
    assert r_cli["base_r_vst"] == pytest.approx(75.0)
    assert r_cli["effective_1r_vst"] == pytest.approx(75.0)

    # 2. ASIA_OPEN (20:00-24:00 UTC) applies smooth 0.85x (NOT blunt 0.50x -> 12.0!)
    r_asia = resolve_effective_risk_budget_vst(
        allocated_budget_vst=10_000.0,
        cli_max_risk_vst=75.0,
        conviction_6=0.50,
        is_asia_open=True,
        asia_open_mult=0.85,
    )
    assert r_asia["sess_mult"] == pytest.approx(0.85)
    assert r_asia["effective_1r_vst"] == pytest.approx(63.75)

    # 3. Hard Safety Cap (2% of allocated = $200) dominates over excessive CLI $500
    r_cap = resolve_effective_risk_budget_vst(
        allocated_budget_vst=10_000.0,
        cli_max_risk_vst=500.0,
        conviction_6=0.50,
    )
    assert r_cap["base_r_vst"] == pytest.approx(200.0)
    assert r_cap["effective_1r_vst"] == pytest.approx(200.0)

    # 4. Priority: Env overrides Default when CLI is None
    r_env = resolve_effective_risk_budget_vst(
        allocated_budget_vst=10_000.0,
        cli_max_risk_vst=None,
        env_max_risk_vst=60.0,
        default_max_risk_vst=50.0,
        conviction_6=0.50,
    )
    assert r_env["source"] == "ENV"
    assert r_env["base_r_vst"] == pytest.approx(60.0)


def test_v35_p1_directional_portfolio_heat_cap_scales_and_vetoes() -> None:
    # Base 1R = $50, heat_cap_r = 1.8 -> max directional heat = $90
    # 1st entry (open=0): full $50 approved
    h1 = apply_directional_portfolio_heat_cap(
        requested_risk_vst=50.0, base_r_vst=50.0, open_same_side_risk_vst=0.0, min_risk_vst=12.0, heat_cap_r=1.8
    )
    assert h1["vetoed"] is False
    assert h1["scaled_down"] is False
    assert h1["effective_1r_vst"] == pytest.approx(50.0)

    # 2nd correlated same-side entry (open=$50): scaled down cleanly to remaining $40
    h2 = apply_directional_portfolio_heat_cap(
        requested_risk_vst=50.0, base_r_vst=50.0, open_same_side_risk_vst=50.0, min_risk_vst=12.0, heat_cap_r=1.8
    )
    assert h2["vetoed"] is False
    assert h2["scaled_down"] is True
    assert h2["effective_1r_vst"] == pytest.approx(40.0)

    # 3rd correlated same-side entry (open=$85, remaining=$5 < min_risk=$12): VETOED cleanly!
    h3 = apply_directional_portfolio_heat_cap(
        requested_risk_vst=50.0, base_r_vst=50.0, open_same_side_risk_vst=85.0, min_risk_vst=12.0, heat_cap_r=1.8
    )
    assert h3["vetoed"] is True
    assert h3["code"] == "PORTFOLIO_HEAT_CAP_EXCEEDED"
    assert h3["effective_1r_vst"] == 0.0


def test_v35_p1_quantized_ladder_bundle_60_25_15_and_70_20_10() -> None:
    venue = build_venue_profile("BINGX_VST")
    for weights in ((0.60, 0.25, 0.15), (0.70, 0.20, 0.10)):
        for sym, px, sp in (("BNBUSDT", 450.0, 21.0), ("LINKUSDT", 7.80, 25.5), ("AAVEUSDT", 93.5, 28.0)):
            for side in ("LONG", "SHORT"):
                bundle = build_quantized_ladder_bundle(
                    venue=venue,
                    symbol=sym,
                    side=side,
                    ref_price=px,
                    sl_dist_bps=70.0,
                    effective_1r_vst=60.0,
                    observed_spread_bps=sp,
                    weights=weights,
                    tp_r_mult=1.5,  # wide spread (>10 bps) must enforce min_tp_r >= 1.75!
                )
                assert len(bundle.steps) == 3
                assert bundle.worst_sl_loss_vst <= 60.0 * 1.02
                assert bundle.total_qty > 0.0
                assert bundle.safe_leverage >= 1
                # Verify wide-spread min_tp_r >= 1.75
                tp_dist_bps = abs(bundle.struct_tp_price - px) / px * 10_000.0
                assert tp_dist_bps >= 70.0 * 1.70
                # Monotonic step prices (LONG descending, SHORT ascending)
                if side == "LONG":
                    assert bundle.steps[0].price >= bundle.steps[1].price >= bundle.steps[2].price > bundle.shared_sl_price
                else:
                    assert bundle.steps[0].price <= bundle.steps[1].price <= bundle.steps[2].price < bundle.shared_sl_price


def test_v35_p1_spread_aware_runaway_kyle_z_and_cooldown() -> None:
    # 1. LINKUSDT 19.3 bps drift at 25.5 bps VST spread -> floor >= 45.9 bps -> NO false runaway!
    floor_link = compute_spread_aware_runaway_floor_bps(
        cli_runaway_bps=45.0,
        observed_spread_bps=25.5,
        atr_15m_bps=30.0,
    )
    assert floor_link >= 45.9
    assert 19.3 < floor_link

    # 2. Real kyle_lambda_z propagation + 90s per-order cooldown in PositionProtectionWatcher
    cli = _FakeSandboxClient()
    bridge_stub = SimpleNamespace(executor=SimpleNamespace(allow_same_side_dca=False))
    watcher = PositionProtectionWatcher(
        cli,
        bridge_stub,
        allowed_symbols=["LINKUSDT"],
        limit_runaway_bps=45.0,
        dry_run=True,
    )
    watcher.update_market_data("LINKUSDT", {"mark_price": 7.773, "spread_bps": 25.5, "atr_15m_bps": 28.0, "kyle_lambda_z": 1.85})
    assert watcher._market_data_cache["LINKUSDT"]["kyle_lambda_z"] == pytest.approx(1.85)

    # Simulate two consecutive 5s ticks with 19.3 bps drift -> ZERO runaway actions
    import time as _time
    now_ms = int(_time.time() * 1000) - 60_000
    ord_19 = {
        "id": "2134817517311365120",
        "symbol": "LINKUSDT",
        "type": "LIMIT",
        "rawType": "LIMIT",
        "side": "sell",
        "positionSide": "SHORT",
        "price": 7.773,
        "mark_price": 7.758,  # ~19.3 bps away
        "reduceOnly": False,
        "timestamp": now_ms,
    }
    status_19 = {"open_positions": [], "open_orders": [ord_19]}
    orig_fetch = __import__("quantum_edge_core.execution.position_protection", fromlist=["fetch_vst_status"]).fetch_vst_status
    import quantum_edge_core.execution.position_protection as pp_mod

    pp_mod.fetch_vst_status = lambda *a, **k: status_19
    try:
        r1 = asyncio.run(watcher.check_once())
        assert not any("LIMIT_RUNAWAY" in str(a) for a in r1.get("actions", []))

        # Now drift jumps to 60 bps (> floor 45.9 bps) -> emits ONCE with real kyle_z=1.85, suppressed on next tick within 90s!
        ord_60 = dict(ord_19, mark_price=7.726)  # ~60.5 bps away
        status_60 = {"open_positions": [], "open_orders": [ord_60]}
        pp_mod.fetch_vst_status = lambda *a, **k: status_60
        r2 = asyncio.run(watcher.check_once())
        runaways_2 = [str(a) for a in r2.get("actions", []) if "LIMIT_RUNAWAY" in str(a)]
        assert len(runaways_2) == 1
        assert "kyle_z=1.85" in runaways_2[0]

        # Immediate next tick at same 60 bps -> suppressed by 90s cooldown!
        r3 = asyncio.run(watcher.check_once())
        assert not any("LIMIT_RUNAWAY" in str(a) for a in r3.get("actions", []))
    finally:
        pp_mod.fetch_vst_status = orig_fetch


def test_v35_p1_batch_orders_hedge_mode_and_prefill_sl_create_first_cancel_second(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REAL_TRADING", "false")
    # 1. batchOrders primary: Hedge Mode positionSide, PostOnly, ZERO reduceOnly
    cli_ok = _FakeSandboxClient(fail_batch=False)
    steps = [
        {"price": 447.0, "qty": 6.0},
        {"price": 446.0, "qty": 2.5},
        {"price": 445.0, "qty": 1.5},
    ]
    res_ok = place_vst_batch_orders(cli_ok, symbol="BNBUSDT", side="LONG", steps=steps, post_only=True, decision_id="lad01")
    assert res_ok["mode"] == "batchOrders"
    assert res_ok["orders_submitted"] == 3
    for item in res_ok["payload"]:
        assert item["positionSide"] == "LONG"
        assert item["timeInForce"] == "PostOnly"
        assert "reduceOnly" not in item

    # 2. Automatic sequential fallback when batchOrders fails
    cli_fb = _FakeSandboxClient(fail_batch=True)
    res_fb = place_vst_batch_orders(cli_fb, symbol="BNBUSDT", side="LONG", steps=steps, post_only=True, decision_id="lad02")
    assert res_fb["mode"] == "sequential_fallback"
    assert res_fb["orders_submitted"] == 3
    create_calls = [c for c in cli_fb.calls if c[0] == "create_order"]
    assert len(create_calls) == 3
    for _, cinfo in create_calls:
        assert cinfo["params"]["positionSide"] == "LONG"
        assert "reduceOnly" not in cinfo["params"]

    # 3. Pre-fill SL registration + 1 -> 2 -> 3 fill growth create-first, cancel-second + +0.60R cancel of steps 2-3
    cli_w = _FakeSandboxClient(fail_batch=False)
    bridge_stub = SimpleNamespace(executor=SimpleNamespace(allow_same_side_dca=False))
    watcher = PositionProtectionWatcher(cli_w, bridge_stub, allowed_symbols=["BNBUSDT"], dry_run=False)
    plan = watcher.register_planned_ladder(
        ladder_id="lad01",
        symbol="BNBUSDT",
        side="LONG",
        sl_price=444.0,
        tp_price=453.0,
        expected_total_qty=10.0,
        entry_ref_price=447.0,
        ttl_ladder_min=60.0,
        step_order_ids=("s1", "s2", "s3"),
    )
    assert isinstance(plan, PlannedLadderProtection)
    assert watcher._planned_sl_by_pos[("BNBUSDT", "LONG")] == pytest.approx(444.0)

    # Step 1 fills (qty=6.0), no SL yet -> places SL for 6.0 (create-first, 0 reduceOnly)
    sync1 = watcher.sync_ladder_sl_create_first_cancel_second(
        symbol="BNBUSDT", side="LONG", live_qty=6.0, mark_price=447.2,
        open_orders=[
            {"id": "s2", "symbol": "BNBUSDT", "rawType": "LIMIT", "positionSide": "LONG", "reduceOnly": False},
            {"id": "s3", "symbol": "BNBUSDT", "rawType": "LIMIT", "positionSide": "LONG", "reduceOnly": False},
        ],
    )
    assert sync1["sl_result"] is not None
    sl1_id = sync1["sl_result"]["new_order_id"]
    assert sync1["cancelled_step_ids"] == []

    # Step 2 fills (qty grows 6.0 -> 8.5): MUST create new SL for 8.5 FIRST, THEN cancel sl1_id!
    cli_w.calls.clear()
    sync2 = watcher.sync_ladder_sl_create_first_cancel_second(
        symbol="BNBUSDT", side="LONG", live_qty=8.5, mark_price=446.1,
        open_orders=[
            {"id": sl1_id, "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "positionSide": "LONG", "amount": 6.0},
            {"id": "s3", "symbol": "BNBUSDT", "rawType": "LIMIT", "positionSide": "LONG", "reduceOnly": False},
        ],
    )
    assert sync2["sl_result"] is not None
    assert sync2["sl_result"]["old_cancelled"] is True
    assert cli_w.calls[0][0] == "create_order"
    assert cli_w.calls[1][0] == "cancel_order"
    assert cli_w.calls[1][1]["order_id"] == sl1_id
    assert "reduceOnly" not in cli_w.calls[0][1]["params"]
    assert cli_w.calls[0][1]["params"]["workingType"] == "MARK_PRICE"

    # Price moves >= +0.60R in favor (447 + 0.65 * 3.0 = 448.95) -> auto-cancels remaining resting step s3!
    sl2_id = sync2["sl_result"]["new_order_id"]
    sync3 = watcher.sync_ladder_sl_create_first_cancel_second(
        symbol="BNBUSDT", side="LONG", live_qty=8.5, mark_price=449.0,
        open_orders=[
            {"id": sl2_id, "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "positionSide": "LONG", "amount": 8.5},
            {"id": "s3", "symbol": "BNBUSDT", "rawType": "LIMIT", "positionSide": "LONG", "reduceOnly": False},
        ],
    )
    assert sync3["sl_result"] is None  # SL already covers 8.5 -> zero redundant SL calls!
    assert sync3["cancelled_step_ids"] == ["s3"]


def test_v35_p1_income_reconciliation_be_counter_and_local_llm_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REAL_TRADING", "false")
    cli = _FakeSandboxClient()
    cli.income_pages["BNB-USDT"] = [
        {"tranId": "t1", "incomeType": "REALIZED_PNL", "income": "-40.0", "time": 1_797_810_000_000},
        {"tranId": "t1", "incomeType": "REALIZED_PNL", "income": "-40.0", "time": 1_797_810_000_000},  # duplicate tranId
        {"tranId": "t2", "incomeType": "FUNDING_FEE", "income": "-1.5", "time": 1_797_812_000_000},
        {"tranId": "t3", "incomeType": "COMMISSION", "income": "-4.4666", "time": 1_797_813_000_000},
    ]
    rec = reconcile_vst_income_breakdown(
        cli, ["BNBUSDT"], since_ms=1_797_800_000_000, account_equity_delta_vst=-31.9042
    )
    assert rec["tran_count"] == 3
    assert rec["realized_trade_pnl_vst"] == pytest.approx(-40.0)
    assert rec["funding_net_vst"] == pytest.approx(-1.5)
    assert rec["fees_vst"] == pytest.approx(-4.4666)
    assert rec["scoped_net_income_vst"] == pytest.approx(-45.9666)
    assert rec["foreign_account_drift_vst"] == pytest.approx(14.0624, abs=1e-3)

    # Local LLM /metrics polling (mocked httpx transport, fail-soft on down port)
    def _mock_llm(request: httpx.Request) -> httpx.Response:
        if ":8081/metrics" in str(request.url):
            return httpx.Response(200, text="llamacpp:prompt_tokens_total 12500\nllamacpp:tokens_predicted_total 980\n")
        return httpx.Response(503, text="unavailable")

    llm_tel = poll_local_llm_metrics(transport=httpx.MockTransport(_mock_llm))
    assert llm_tel["total_prompt_tokens"] == 12500
    assert llm_tel["total_predicted_tokens"] == 980
    assert llm_tel["endpoints"]["http://127.0.0.1:8081"]["status"] == "OK_METRICS"
    assert llm_tel["endpoints"]["http://127.0.0.1:8082"]["status"] == "UNAVAILABLE"

    # WATCHER_BE_MOVES counts BOTH MOVED_BE_SL and WATCHER_BE_ prefixes
    md = _render_session_report({
        "watcher_actions": ["WATCHER_BE_R060:AAVEUSDT->93.22", "MOVED_BE_SL:BNBUSDT->447.0"],
        "income_reconciliation": rec,
        "local_llm_telemetry": llm_tel,
        "symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
    })
    assert "WATCHER_BE_MOVES=2" in md
    assert "REALIZED_TRADE_PNL_VST=-40.0" in md
    assert "FOREIGN_ACCOUNT_DRIFT_VST=14.0624" in md
    assert "LOCAL_LLM_PROMPT_TOKENS=12500" in md
