"""Phase 3 offline verification: Promoted Structural Indicators (4 modules) + Agent Playbook + Path 1 Polish."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import types
from unittest.mock import patch

from quantum_edge_core.execution.analytics_enricher import (
    compute_market_analytics,
    compute_promoted_structural_v3,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.chart_renderer import render_tactical_pair_chart_webp
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer, LocalCpuRiskCritic
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    format_macro_global_v45,
    format_pair_v2_wire,
)
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
import tools.qe_hermes_mcp_server as mcp_server
from tools.run_hermes_live_director import (
    HermesLiveDirectorOrchestrator,
    evaluate_alarm_trigger_on_snapshot,
)

HOUR_MS = 3_600_000


def _build_synthetic_weekend_and_shelf_bars(base_px: float = 8.00) -> dict[str, list[list[float]]]:
    """Build closed 1h, 4h, 15m, 5m bars covering CME Fri 21:00..Sun 21:00 UTC + Monday reclaim + shelves + exhaustion."""
    # Start Thu 2026-01-01 12:00 UTC -> 90 closed 1h bars reaching Mon 2026-01-05 05:00 UTC
    t0 = int(datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    bars_1h: list[list[float]] = []
    for i in range(90):
        ts = t0 + i * HOUR_MS
        o = base_px
        c = base_px + (0.02 if i % 2 == 0 else -0.015)
        h = max(o, c) + 0.04
        l = min(o, c) - 0.04
        # Confirmed swing high shelf above price at i = 15 (left=8, right=5 -> confirmed at i = 20)
        if i == 15:
            h = base_px * 1.032
        # Confirmed swing low shelf below price at i = 28 (confirmed at i = 33)
        if i == 28:
            l = base_px * 0.968
        # CME Weekend: Fri 2026-01-02 21:00 UTC (i=33) .. Sun 2026-01-04 20:00 UTC (i=80)
        if 33 <= i <= 80:
            h = min(h, base_px * 1.012)
            l = max(l, base_px * 0.988)
            if i == 45:
                h = base_px * 1.012
            if i == 60:
                l = base_px * 0.988
        # Mon 01:00 UTC (i=85): sweep below wk_lo (0.988 * base_px) by > 15 bps and close back inside -> RECL_L!
        if i == 85:
            l = base_px * 0.984
            c = base_px * 0.994
        # Final bar (i=89): spike upper wick above outer band -> EXH_TOP caution while staying < shelf 1.032
        if i == 89:
            o = base_px * 1.004
            h = base_px * 1.026
            l = base_px * 1.002
            c = base_px * 1.007
        bars_1h.append([float(ts), round(o, 5), round(h, 5), round(l, 5), round(c, 5), 1500.0 + i * 10.0])

    # Aggregate 1h -> 4h
    bars_4h: list[list[float]] = []
    for k in range(0, len(bars_1h) - 3, 4):
        chunk = bars_1h[k : k + 4]
        bars_4h.append([
            chunk[0][0],
            chunk[0][1],
            max(x[2] for x in chunk),
            min(x[3] for x in chunk),
            chunk[-1][4],
            sum(x[5] for x in chunk),
        ])

    last_ts = int(bars_1h[-1][0])
    last_c = bars_1h[-1][4]
    bars_15m = [
        [float(last_ts - (60 - j) * 900_000), last_c * 0.998, last_c * 1.003, last_c * 0.996, last_c, 400.0 + j]
        for j in range(60)
    ]
    bars_5m = [
        [float(last_ts - (60 - j) * 300_000), last_c * 0.999, last_c * 1.002, last_c * 0.997, last_c, 180.0 + j]
        for j in range(60)
    ]
    return {"1h": bars_1h, "4h": bars_4h, "15m": bars_15m, "5m": bars_5m}


def test_token_budgets_and_agent_structural_playbook_prompts() -> None:
    p0 = build_p0_v45_constitution()
    p0_tokens = estimate_gemini_sp_tokens(p0)
    mcp_tokens = estimate_gemini_sp_tokens(json.dumps(mcp_server.TOOLS, ensure_ascii=True, separators=(",", ":")))

    assert p0_tokens <= 800, f"P0_V45 exceeded 800 SP tokens: {p0_tokens}"
    assert p0_tokens <= 785, f"P0_V45 exceeded target 785 SP tokens: {p0_tokens}"
    assert mcp_tokens < 800, f"MCP TOOLS exceeded 800 SP tokens: {mcp_tokens}"

    # Verify all 5 operational rules, 3/3 owned slots, BTC-gated dispersion & 4 promoted structural modules in P0_V45
    assert "directional coherence" not in p0.lower()
    assert "3/3 owned slots" in p0
    assert "Cross-pair dispersion ALLOWED in BTC RANGE" in p0
    assert "|btc_4h|<40bp" in p0 and "|btc_4h|>=40bp" in p0
    assert "ev>=+8bp" in p0
    assert "btcSw4h" in p0
    assert "shlf" in p0 and "TP magnet" in p0
    assert "wk" in p0 and "RECL_L/RECL_S" in p0 and "WMid" in p0
    assert "xc" in p0 and "EXIT_CAUTION_ONLY" in p0
    assert "POSITION_ADVERSE_REVIEW (-0.65R mark)" in p0
    assert "ra4h>+50bp" in p0 and "ra4h<-50bp" in p0

    # Verify Local CPU Critic (:8082) system prompt understands structural_v3 & unblocks cross-pair/EV
    captured: list[dict] = []
    critic = LocalCpuRiskCritic(base_url="http://127.0.0.1:8082/v1")
    with patch("httpx.Client.post") as mock_post:
        mock_resp = types.SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": '{"verdict":"APPROVE","size_mult":1.0,"reason":"ok"}'}}]},
        )
        def _side_post(url, json=None, **kw):
            captured.append(json)
            return mock_resp
        mock_post.side_effect = _side_post
        res = critic.evaluate_trade_sync(
            symbol="LINKUSDT", action="OPEN_LONG", entry_price=8.0, sl_price=7.88, tp_price=8.24,
            spread_bps=22.0, atr_15m_bps=45.0,
        )
    assert res["verdict"] == "APPROVE"
    sys_msg = captured[0]["messages"][0]["content"]
    assert "3/3 concurrent owned slots" in sys_msg
    assert "shlf is a TP magnet" in sys_msg
    assert "btcSw4h" in sys_msg
    assert "EXIT_CAUTION_ONLY" in sys_msg
    assert "NEVER reject ev_net>=+8bps vs VST spread" in sys_msg
    assert "BTC RANGE (|btc_4h|<40bps & btcSw4h==NEUT) cross-pair opposite directions" in sys_msg
    assert "BTC IMPULSE (|btc_4h|>=40bps or btcSw4h in {BULL,BEAR})" in sys_msg
    assert "resid_alpha_4h_bps>+50bps" in sys_msg and "resid_alpha_4h_bps<-50bps" in sys_msg


def test_enricher_to_pair_v2_wire_to_webp_chart_roundtrip(tmp_path: Path) -> None:
    ohlcv = _build_synthetic_weekend_and_shelf_bars(8.00)
    btc_ohlcv = _build_synthetic_weekend_and_shelf_bars(95_000.0)
    # Force strong bullish BTC 4h trend so btc_swing_4h == BULL
    for idx, row in enumerate(btc_ohlcv["4h"]):
        drift = 1.0 + 0.004 * idx
        row[1] *= drift
        row[2] *= drift * 1.003
        row[3] *= drift * 0.998
        row[4] *= drift * 1.002

    now_after_close = ohlcv["1h"][-1][0] + 2 * HOUR_MS
    analytics = compute_market_analytics(
        symbol="LINKUSDT",
        ohlcv_by_tf=ohlcv,
        orderbook={"bids": [[8.04, 500.0]], "asks": [[8.06, 480.0]], "tick_size": 0.001},
        derivatives={"open_interest": 25_000_000.0, "funding_rate": 0.0001},
        ticker={"spread_bps": 22.0},
        btc_ohlcv_4h=btc_ohlcv["4h"],
        now_ms=now_after_close,
    )
    sv3 = analytics["structural_v3"]

    # 1) Strictly ONLY the 4 promoted modules (zero pruned Wick50 / FVG / GoTrendRibbon / M_fast keys!)
    forbidden_pruned_keys = {"w50", "wick50", "fvg", "bull_fvg", "bear_fvg", "ribbon", "osc_m_fast", "alt_swing_regime"}
    assert not any(any(fk in k.lower() for fk in forbidden_pruned_keys) for k in sv3.keys())
    assert sv3["btc_swing_4h"] == "BULL"
    assert sv3["shlf_s_px"] is not None and sv3["shlf_s_dist_bps"] > 0
    assert sv3["shlf_l_px"] is not None and sv3["shlf_l_dist_bps"] > 0
    assert sv3["wk_state"] in ("ARMED", "SWEPT_LO", "RECL_L", "EXH_TOP") or sv3["wk_lo"] is not None
    assert sv3["exit_caution_role"] == "EXIT_CAUTION_ONLY"
    assert len(sv3["active_short_shelves"]) >= 1
    assert len(sv3["active_long_shelves"]) >= 1

    # Fail-soft on short candle history
    short_sv3 = compute_promoted_structural_v3("LINKUSDT", {"1h": ohlcv["1h"][:5]}, now_ms=now_after_close)
    assert short_sv3["shlf_s_px"] is None and short_sv3["exit_caution"] == "NONE"

    # 2) Compact MACRO_GLOBAL + PAIR_V2 wire formatting (added tokens <= 18 SP tokens)
    macro_line = format_macro_global_v45(
        market_leader={"chg_4h_bps": 140.0, "chg_1h_bps": 35.0},
        btc_swing_4h=sv3["btc_swing_4h"],
    )
    assert "|btcSw4h=BULL|" in macro_line

    base_ctx = {
        "market_snapshot": {"last_price": ohlcv["1h"][-1][4], "spread_bps": 22.0},
        "microstructure_and_liquidity": {"liqmap": analytics["liqmap"], "orderflow": analytics["orderflow"]},
        "structural_levels": analytics["structural_levels"],
    }
    wire_without_st = format_pair_v2_wire("LINKUSDT", base_ctx)
    ctx_with_st = dict(base_ctx, ohlcv_by_tf=ohlcv, structural_v3=sv3)
    wire_with_st = format_pair_v2_wire("LINKUSDT", ctx_with_st)
    assert "|shlf=" in wire_with_st and "wk=" in wire_with_st
    st_seg = next(seg for seg in wire_with_st.split("|") if seg.startswith("shlf="))
    assert estimate_gemini_sp_tokens("|" + st_seg) <= 18, f"ST wire segment too long: {st_seg}"
    assert wire_without_st != wire_with_st

    # 3) Actual WebP rendering round-trip (> 5 KB valid RIFF..WEBP with promoted overlays)
    chart_res = render_tactical_pair_chart_webp(
        "LINKUSDT",
        ctx_with_st,
        position={"symbol": "LINKUSDT", "side": "LONG", "entry_price": 8.00, "sl_price": 7.88, "tp_price": 8.24},
        out_ram_dir=tmp_path / "charts",
    )
    webp_bytes = chart_res["webp_bytes"]
    assert webp_bytes[:4] == b"RIFF" and webp_bytes[8:12] == b"WEBP"
    assert len(webp_bytes) > 5120, f"Expected WebP > 5 KB, got {len(webp_bytes)} bytes"
    assert "shlf_s_px" in chart_res["visible_levels"]
    assert "wk_hi" in chart_res["visible_levels"]


def test_policy_bridge_cross_pair_dispersion_and_sl_hit_pnl_deduplication(tmp_path: Path) -> None:
    paper = PaperExchangeClient()
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        max_margin_vst=800.0, max_leverage=25, max_notional_per_pair_vst=20_000.0,
        max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        dry_run=True,
    )
    venue = build_venue_profile("BINGX_VST")
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "tok", allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, allocated_budget_vst=10_000.0,
    )
    server.journal.ram_dir = tmp_path / "journal"
    server.journal.json_path = server.journal.ram_dir / "trading_journal.json"
    server.journal.md_path = server.journal.ram_dir / "trading_journal.md"
    server.journal.ram_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_link = _build_synthetic_weekend_and_shelf_bars(15.0)
    ohlcv_aave = _build_synthetic_weekend_and_shelf_bars(120.0)
    server._bundle = types.SimpleNamespace(
        snapshot_id="snap-p3",
        contexts_by_symbol={
            "LINKUSDT": {"market_snapshot": {"last_price": 15.0, "spread_bps": 20.0}, "ohlcv_by_tf": ohlcv_link},
            "AAVEUSDT": {"market_snapshot": {"last_price": 120.0, "spread_bps": 22.0}, "ohlcv_by_tf": ohlcv_aave},
        },
        scenarios_by_symbol={},
        forecasts_by_symbol={},
        vst_status={
            "open_positions": [
                {"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "contracts": 3.0, "entry_price": 122.0, "mark_price": 120.0}
            ],
            "open_orders": [],
        },
    )
    import time as _t
    server._snapshot = {"snapshot_id": "snap-p3", "policy_seq_by_symbol": {}}
    server._published_at = _t.monotonic()
    server._recent_snapshots.append(("snap-p3", server._published_at))

    # 1) Cross-pair dispersion: AAVEUSDT SHORT is open -> LINKUSDT OPEN_LONG accepted cleanly!
    st_open, res_open = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "p3-link-long-1", "snapshot_id": "snap-p3", "symbol": "LINKUSDT",
        "payload": {
            "symbol": "LINKUSDT", "action": "OPEN_LONG", "order_type": "MARKET",
            "entry_price": 15.0, "sl_price": 14.70, "tp_price": 15.60, "confidence": 0.82,
            "regime_read": "Leader reclaim", "primary_edge": "S2_SWEEP_REVERSAL", "counter_thesis": "Lose 14.70",
        },
        "rationale": "Cross-pair leader LONG against AAVE SHORT",
    })
    assert st_open == 200 and res_open["ok"] is True, res_open
    plan_id = res_open["plan_id"]
    plan = server.journal.get_entry(plan_id)
    assert plan is not None and plan.qty is not None and plan.qty > 0
    opened_qty = float(plan.qty)
    opened_ts = datetime.fromisoformat(str(plan.opened_utc).replace("Z", "+00:00")).timestamp()

    # 2) Stale historical fill BEFORE plan.opened_utc -> MUST be ignored!
    server.record_exchange_close(
        "LINKUSDT", "LONG", -66.29, "SL_HIT", closed_at_ts=opened_ts - 120.0,
        close_id="fill:LINKUSDT:old-99", order_id="ord-old-99", close_qty=opened_qty,
    )
    assert server.agent_realized_pnl_vst == 0.0

    # 3) Overlapping SL_HIT (-47.17 VST for 100% opened_qty) + race CLOSE_LONG (-66.29 VST) + duplicate trade_id:
    #    MUST attribute strictly -47.17 VST ONCE (never -113.46 VST!)
    server.record_exchange_close(
        "LINKUSDT", "LONG", -47.17, "SL_HIT", closed_at_ts=opened_ts + 45.0,
        close_id="fill:LINKUSDT:sl-101", order_id="ord-sl-101", close_qty=opened_qty,
    )
    # Duplicate close_id replay
    server.record_exchange_close(
        "LINKUSDT", "LONG", -47.17, "SL_HIT", closed_at_ts=opened_ts + 45.0,
        close_id="fill:LINKUSDT:sl-101", order_id="ord-sl-101", close_qty=opened_qty,
    )
    # Overlapping race CLOSE_LONG fill exceeding 100% of plan's opened_qty
    server.record_exchange_close(
        "LINKUSDT", "LONG", -66.29, "MANUAL_CLOSE", closed_at_ts=opened_ts + 46.0,
        close_id="fill:LINKUSDT:man-102", order_id="ord-man-102", close_qty=opened_qty,
    )
    # Synchronous 0.0 DIRECTOR_CLOSE placeholder
    server.record_symbol_close("LINKUSDT", 0.0, side="LONG", now_ts=opened_ts + 46.5)

    closed_plan = server.journal.get_entry(plan_id)
    assert closed_plan is not None and closed_plan.status == "CLOSED"
    assert "realized_pnl_vst=-47.17" in closed_plan.outcome_notes, closed_plan.outcome_notes
    assert abs(server.agent_realized_pnl_vst - (-47.17)) < 1e-4


def test_watcher_adverse_review_dust_tail_autoclose_and_exit_caution_wake(tmp_path: Path) -> None:
    paper = PaperExchangeClient()
    paper._qe_sandbox_verified = True
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        max_margin_vst=800.0, max_leverage=25, max_notional_per_pair_vst=20_000.0,
        max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper,
        bridge=bridge,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        dry_run=False,
        enable_breakeven_sl=True,
        adverse_review_r_threshold=-0.50,
        adverse_review_cooldown_sec=300.0,
        min_live_notional_dust_vst=25.0,
        exit_caution_min_r=0.50,
        exit_caution_cooldown_sec=300.0,
    )

    # 1) Dust-tail auto-close (< $25 notional after partial exit): 2.0 AAVE -> 0.1 AAVE ($9.44 < $25)
    watcher.register_planned_sl("AAVEUSDT", "LONG", 92.0)
    aave_sl = [{"id": "sl-aave-1", "symbol": "AAVEUSDT", "type": "STOP_MARKET", "stopPrice": 92.0, "reduceOnly": True, "positionSide": "LONG", "clientOrderId": "qe-sl-aave"}]
    # Tick 1: healthy 2.0 AAVE ($190 notional) records peak qty
    asyncio.run(watcher.check_once({
        "open_positions": [{"symbol": "AAVEUSDT", "side": "LONG", "positionSide": "LONG", "qty": 2.0, "contracts": 2.0, "entry_price": 94.0, "mark_price": 94.4}],
        "open_orders": aave_sl,
    }))
    # Tick 2: partial exit leaves 0.1 AAVE @ 94.40 = $9.44 notional (< $25) -> auto-closes dust & cancels leftover SL!
    cancelled_ids: list[str] = []
    with patch("quantum_edge_core.execution.position_protection.cancel_vst_order_by_id", side_effect=lambda _c, _s, oid: cancelled_ids.append(str(oid)) or {"cancelled": True}):
        r_dust = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "AAVEUSDT", "side": "LONG", "positionSide": "LONG", "qty": 0.1, "contracts": 0.1, "entry_price": 94.0, "mark_price": 94.4}],
            "open_orders": aave_sl,
        }))
    assert any(a.startswith("DUST_TAIL_AUTO_CLOSE:AAVEUSDT:LONG:qty=0.1:notional=9.44") for a in r_dust["actions"]), r_dust["actions"]
    assert "sl-aave-1" in cancelled_ids

    # 2) EXIT_CAUTION_REVIEW + earlier +0.60R BE+ lock at +0.65R mark profit (mark=8.13 on entry=8.00, sl=7.80 -> 1R=0.20)
    watcher.register_planned_sl("LINKUSDT", "LONG", 7.80)  # entry 8.00 -> 1R = 0.20
    link_sl = [{"id": "sl-link-1", "symbol": "LINKUSDT", "type": "STOP_MARKET", "stopPrice": 7.80, "reduceOnly": True, "positionSide": "LONG", "clientOrderId": "qe-sl-link"}]
    watcher.update_market_data("LINKUSDT", {"timestamp_ms": 1_800_000_000_000, "structural_v3": {"exit_caution": "EXH_TOP"}})
    moved_be_prices: list[float] = []
    with patch(
        "quantum_edge_core.execution.position_protection.move_vst_stop_loss",
        side_effect=lambda _c, *, new_stop_price, **kw: moved_be_prices.append(float(new_stop_price)) or {"id": "sl-be-1"},
    ), patch("quantum_edge_core.execution.position_protection.get_symbol_tick_size", return_value=0.001):
        r_xc = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "LINKUSDT", "side": "LONG", "positionSide": "LONG", "qty": 50.0, "contracts": 50.0, "entry_price": 8.00, "mark_price": 8.13}],
            "open_orders": link_sl,
        }))
    assert "EXIT_CAUTION_REVIEW:LINKUSDT:LONG:EXH_TOP" in r_xc["actions"]
    assert "EXIT_CAUTION_REVIEW:LINKUSDT:LONG:EXH_TOP" in watcher.active_watcher_alarms
    assert any(a.startswith("BE_PLUS_MOVED:LINKUSDT->") for a in r_xc["actions"]), r_xc["actions"]
    assert len(moved_be_prices) == 1 and 8.008 <= moved_be_prices[0] < 8.13

    trig_xc, reason_xc = evaluate_alarm_trigger_on_snapshot(
        {
            "alarms": watcher.active_watcher_alarms,
            "provider_truth": {"open_positions": [], "open_orders": []},
            "wakeup_schedule": {"wake_in_sec": 300},
        },
        baseline_positions={},
        baseline_limit_ids=set(),
        elapsed_sleep_sec=5.0,
    )
    assert trig_xc is True and reason_xc == "EXIT_CAUTION_REVIEW:LINKUSDT:LONG:EXH_TOP"

    director = HermesLiveDirectorOrchestrator(hermes_home=tmp_path, director_cli="agy", screener_url="http://127.0.0.1:8081/v1")
    esc, route, _ = director.should_escalate_to_cloud(reason_xc, {})
    assert esc is True and route == "BYPASS_EVENT"


def test_3_of_3_owned_slots_unblocked_and_acc_risk_slots_tag(tmp_path: Path) -> None:
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler

    paper = PaperExchangeClient()
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        max_margin_vst=800.0, max_leverage=25, max_notional_per_pair_vst=20_000.0,
        max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"), dry_run=True,
    )
    venue = build_venue_profile("BINGX_VST")
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "tok", allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, allocated_budget_vst=10_000.0, cli_max_risk_vst=50.0,
    )
    assert server.max_concurrent_positions == 3
    assert server.portfolio_heat_cap_r == 3.0

    # 2 same-side SHORT positions already open (AAVEUSDT + LINKUSDT, $50 1R each -> $100 open directional heat)
    bundle = types.SimpleNamespace(
        snapshot_id="snap-3slots",
        contexts_by_symbol={
            "BNBUSDT": {"market_snapshot": {"last_price": 600.0, "spread_bps": 4.0}, "ohlcv_by_tf": _build_synthetic_weekend_and_shelf_bars(600.0)},
            "LINKUSDT": {"market_snapshot": {"last_price": 15.0, "spread_bps": 20.0}, "ohlcv_by_tf": _build_synthetic_weekend_and_shelf_bars(15.0)},
            "AAVEUSDT": {"market_snapshot": {"last_price": 120.0, "spread_bps": 22.0}, "ohlcv_by_tf": _build_synthetic_weekend_and_shelf_bars(120.0)},
        },
        scenarios_by_symbol={},
        forecasts_by_symbol={},
        vst_status={
            "open_positions": [
                {"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "contracts": 20.0, "entry_price": 120.0, "mark_price": 119.5},
                {"symbol": "LINKUSDT", "side": "SHORT", "positionSide": "SHORT", "contracts": 160.0, "entry_price": 15.0, "mark_price": 14.9},
            ],
            "open_orders": [],
        },
    )
    asm = PrefixContextAssembler(snapshot_format="v45")
    assembled = asm.assemble_v45_snapshot(
        bundle=bundle,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        trigger_summary="TEST_3SLOTS",
    )
    assert "|slots=2/3" in assembled.p2_dynamic

    import time as _t
    server._bundle = bundle
    server._snapshot = {"snapshot_id": "snap-3slots", "policy_seq_by_symbol": {}}
    server._published_at = _t.monotonic()
    server._recent_snapshots.append(("snap-3slots", server._published_at))

    # 3rd owned pair (BNBUSDT SHORT) MUST be accepted cleanly (3/3 slots filled, zero PORTFOLIO_HEAT_CAP_EXCEEDED!)
    st_3rd, res_3rd = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "slot3-bnb-short", "snapshot_id": "snap-3slots", "symbol": "BNBUSDT",
        "payload": {
            "symbol": "BNBUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT",
            "entry_price": 600.0, "sl_price": 606.0, "tp_price": 588.0, "confidence": 0.82,
            "regime_read": "BTC impulse BEAR", "primary_edge": "S1_VWAP_PULLBACK", "counter_thesis": "Reclaim 606",
        },
        "rationale": "3rd owned slot aligned with BTC BEAR impulse",
    })
    assert st_3rd == 200 and res_3rd["ok"] is True, res_3rd


def test_post_overnight_flat_timer_reset_r065_adverse_ra4h_guard_and_limit_autocancel(tmp_path: Path) -> None:
    from quantum_edge_core.orchestrator.trading_journal import TradingJournal

    paper = PaperExchangeClient()
    paper._qe_sandbox_verified = True
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        max_margin_vst=800.0, max_leverage=25, max_notional_per_pair_vst=20_000.0,
        max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper,
        bridge=bridge,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        dry_run=False,
        flat_time_stop_min=180.0,
        flat_time_stop_max_abs_r=0.25,
    )
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    watcher.trading_journal = journal

    # --- Fix 2a: Default adverse_review_r_threshold == -0.65 (no trigger at -0.55R, triggers at -0.68R) ---
    assert watcher.adverse_review_r_threshold == -0.65
    fake_now = {"t": 1_800_000_000.0}
    watcher.register_planned_sl("AAVEUSDT", "SHORT", 102.0)  # entry 100.0 -> 1R = 2.0
    aave_sl = [{"id": "sl-a1", "symbol": "AAVEUSDT", "type": "STOP_MARKET", "stopPrice": 102.0, "reduceOnly": True, "positionSide": "SHORT", "clientOrderId": "qe-sl-a1"}]

    with patch("quantum_edge_core.execution.position_protection.time.time", side_effect=lambda: fake_now["t"]):
        # -0.55R (mark=101.10): MUST NOT emit POSITION_ADVERSE_REVIEW
        r_55 = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "qty": 1.0, "contracts": 1.0, "entry_price": 100.0, "mark_price": 101.10}],
            "open_orders": aave_sl,
        }))
        assert not any(a.startswith("POSITION_ADVERSE_REVIEW:") for a in r_55["actions"])

        # -0.68R (mark=101.36): MUST emit POSITION_ADVERSE_REVIEW:AAVEUSDT:SHORT:-0.68R
        r_68 = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "qty": 1.0, "contracts": 1.0, "entry_price": 100.0, "mark_price": 101.36}],
            "open_orders": aave_sl,
        }))
        assert "POSITION_ADVERSE_REVIEW:AAVEUSDT:SHORT:-0.68R" in r_68["actions"]

        # --- Fix 1: Open -> close to flat -> open new position on same symbol 300m later -> timer resets to 0m! ---
        fake_now["t"] += 1200.0  # +20m: close to flat
        asyncio.run(watcher.check_once({"open_positions": [], "open_orders": []}))
        assert ("AAVEUSDT", "SHORT") not in watcher._pos_first_seen_ts
        assert ("AAVEUSDT", "SHORT") not in watcher._pos_age_meta

        # +300m later: fresh AAVEUSDT SHORT opened (< 1m old, -0.07R within |uPnL| < 0.25R) -> MUST NOT fire FLAT_TIME_STOP_CLOSE!
        fake_now["t"] += 300.0 * 60.0
        watcher.register_planned_sl("AAVEUSDT", "SHORT", 102.0)
        r_fresh = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "qty": 1.0, "contracts": 1.0, "entry_price": 100.0, "mark_price": 100.14}],
            "open_orders": aave_sl,
        }))
        assert not any("FLAT_TIME_STOP" in a for a in r_fresh["actions"]), r_fresh["actions"]

        # Also test position replacement WITHOUT an observed flat tick (new entry_price > 5 bps + journal opened_utc)
        fake_now["t"] += 200.0 * 60.0
        new_open_iso = datetime.fromtimestamp(fake_now["t"] - 30.0, tz=timezone.utc).isoformat()
        journal.upsert_entry({
            "plan_id": "plan-aave-fresh2", "symbol": "AAVEUSDT", "side": "SHORT",
            "tactic": "S1_VWAP_PULLBACK", "status": "ACTIVE", "opened_utc": new_open_iso,
        }, owner="system")
        r_rep = asyncio.run(watcher.check_once({
            "open_positions": [{"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "qty": 1.0, "contracts": 1.0, "entry_price": 101.0, "mark_price": 101.10}],
            "open_orders": aave_sl,
        }))
        assert not any("FLAT_TIME_STOP" in a for a in r_rep["actions"]), r_rep["actions"]

        # --- Fix 3: Deterministic Auto-Cancel for Runaway (> 65 bps) & Stale (> 20m) Entry LIMITs ---
        # Clear positions; test (a) 70 bps runaway BNBUSDT LIMIT, (b) 21m stale LINKUSDT LIMIT,
        # while preserving reduceOnly SL/TP and foreign XRPUSDT LIMIT!
        journal.upsert_entry({"plan_id": "p-bnb-lim", "symbol": "BNBUSDT", "status": "PENDING_LIMIT", "order_id": "oid-bnb-run70"}, owner="system")
        journal.upsert_entry({"plan_id": "p-link-lim", "symbol": "LINKUSDT", "status": "PENDING_LIMIT", "order_id": "oid-link-stale21"}, owner="system")
        cancelled_limit_calls: list[tuple[str, str]] = []
        with patch(
            "quantum_edge_core.execution.position_protection.cancel_vst_order_by_id",
            side_effect=lambda _c, sym_c, oid_c: cancelled_limit_calls.append((sym_c, str(oid_c))) or {"cancelled": True},
        ):
            r_lim = asyncio.run(watcher.check_once({
                "open_positions": [
                    {"symbol": "AAVEUSDT", "side": "SHORT", "positionSide": "SHORT", "qty": 1.0, "contracts": 1.0, "entry_price": 101.0, "mark_price": 101.10},
                ],
                "open_orders": [
                    # 1) Owned BNBUSDT entry LIMIT 70 bps runaway (age 2m) -> AUTO_CANCELLED_RUNAWAY_LIMIT
                    {
                        "id": "oid-bnb-run70", "clientOrderId": "qe-bnb-1", "symbol": "BNBUSDT",
                        "type": "LIMIT", "rawType": "LIMIT", "side": "buy", "positionSide": "LONG",
                        "price": 600.0, "mark_price": 604.25, "reduceOnly": False,
                        "timestamp": (fake_now["t"] - 120.0) * 1000.0,
                    },
                    # 2) Owned LINKUSDT entry LIMIT 21m old (runaway only 10 bps) -> AUTO_CANCELLED_STALE_LIMIT
                    {
                        "id": "oid-link-stale21", "clientOrderId": "qe-link-1", "symbol": "LINKUSDT",
                        "type": "LIMIT", "rawType": "LIMIT", "side": "buy", "positionSide": "LONG",
                        "price": 15.00, "mark_price": 15.015, "reduceOnly": False,
                        "timestamp": (fake_now["t"] - 21.0 * 60.0) * 1000.0,
                    },
                    # 3) Owned AAVEUSDT reduceOnly STOP_MARKET (25m old) -> MUST NOT be auto-cancelled!
                    {
                        "id": "sl-a1", "clientOrderId": "qe-sl-a1", "symbol": "AAVEUSDT",
                        "type": "STOP_MARKET", "rawType": "STOP_MARKET", "side": "buy", "positionSide": "SHORT",
                        "stopPrice": 103.0, "reduceOnly": True,
                        "timestamp": (fake_now["t"] - 25.0 * 60.0) * 1000.0,
                    },
                    # 4) External XRPUSDT entry LIMIT (90 bps runaway, 45m old) -> MUST NOT be touched!
                    {
                        "id": "oid-xrp-ext", "clientOrderId": "qe-xrp-grid", "symbol": "XRPUSDT",
                        "type": "LIMIT", "rawType": "LIMIT", "side": "buy", "positionSide": "LONG",
                        "price": 0.7800, "mark_price": 0.7950, "reduceOnly": False,
                        "timestamp": (fake_now["t"] - 45.0 * 60.0) * 1000.0,
                    },
                ],
            }))

    assert any(a.startswith("AUTO_CANCELLED_RUNAWAY_LIMIT:BNBUSDT:oid-bnb-run70:") for a in r_lim["actions"]), r_lim["actions"]
    assert any(a.startswith("AUTO_CANCELLED_STALE_LIMIT:LINKUSDT:oid-link-stale21:21.0m") for a in r_lim["actions"]), r_lim["actions"]
    assert ("BNBUSDT", "oid-bnb-run70") in cancelled_limit_calls
    assert ("LINKUSDT", "oid-link-stale21") in cancelled_limit_calls
    assert all(oid_c not in ("sl-a1", "oid-xrp-ext") for (_s, oid_c) in cancelled_limit_calls)
    assert "oid-bnb-run70" not in watcher.pending_limit_escalations
    assert "oid-link-stale21" not in watcher.pending_limit_escalations
    assert journal.get_entry("p-bnb-lim").status == "CANCELLED"
    assert journal.get_entry("p-link-lim").status == "CANCELLED"

    # --- Fix 2b: PolicyBridge deterministic resid_alpha_4h leader/laggard guard ---
    venue = build_venue_profile("BINGX_VST")
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "tok2", allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, allocated_budget_vst=10_000.0,
    )
    bundle_ra = types.SimpleNamespace(
        snapshot_id="snap-ra4h",
        contexts_by_symbol={
            "AAVEUSDT": {
                "market_snapshot": {"last_price": 120.0, "spread_bps": 20.0},
                "institutional_features": {"resid_alpha_4h_bps": 85.0},
                "ohlcv_by_tf": _build_synthetic_weekend_and_shelf_bars(120.0),
            },
            "LINKUSDT": {
                "market_snapshot": {"last_price": 15.0, "spread_bps": 20.0},
                "institutional_features": {"resid_alpha_4h_bps": -45.0},
                "ohlcv_by_tf": _build_synthetic_weekend_and_shelf_bars(15.0),
            },
        },
        scenarios_by_symbol={},
        forecasts_by_symbol={},
        vst_status={"open_positions": [], "open_orders": []},
    )
    import time as _t
    server._bundle = bundle_ra
    server._snapshot = {"snapshot_id": "snap-ra4h", "policy_seq_by_symbol": {}}
    server._published_at = _t.monotonic()
    server._recent_snapshots.append(("snap-ra4h", server._published_at))

    # Shorting relative leader AAVEUSDT (ra4h = +85.0 > +50.0) -> REJECTED with CONTRA_RESID_ALPHA_LEADER_LAGGARD!
    st_bad, res_bad = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "ra-short-leader", "snapshot_id": "snap-ra4h", "symbol": "AAVEUSDT",
        "payload": {
            "symbol": "AAVEUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT",
            "entry_price": 120.0, "sl_price": 122.0, "tp_price": 116.0, "confidence": 0.80,
            "regime_read": "Fade leader", "primary_edge": "S1_VWAP_PULLBACK", "counter_thesis": "Squeeze",
        },
        "rationale": "Short leader test",
    })
    assert st_bad == 422 and res_bad["ok"] is False and res_bad["code"] == "CONTRA_RESID_ALPHA_LEADER_LAGGARD", res_bad

    # Shorting relative laggard LINKUSDT (ra4h = -45.0 <= +50.0) -> ACCEPTED!
    st_good, res_good = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "ra-short-laggard", "snapshot_id": "snap-ra4h", "symbol": "LINKUSDT",
        "payload": {
            "symbol": "LINKUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT",
            "entry_price": 15.0, "sl_price": 15.25, "tp_price": 14.50, "confidence": 0.82,
            "regime_read": "Short laggard", "primary_edge": "S1_VWAP_PULLBACK", "counter_thesis": "Reclaim 15.25",
        },
        "rationale": "Short laggard test",
    })
    assert st_good == 200 and res_good["ok"] is True, res_good
