"""Offline unit tests for XRPUSDT Adaptive Daily-ATR 30-Slot Ping-Pong v4 (Phase 1 Core)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from quantum_edge_core.strategies.xrp_pingpong import (
    DeterministicRiskWatcher,
    HermesAuthorization,
    HermesRestartAuthorization,
    ReserveLedger,
    RiskMode,
    SlotManager,
    SlotState,
    WallAwareBookAnalyzer,
    XrpPingPongConfig,
    apply_safe_recenter,
    build_daily_atr_grid,
    build_exposure_verification_table,
    calculate_emergency_hedge,
    compute_min_exit_price_for_net_profit,
    compute_net_pnl_usd,
    compute_slot_tp_price,
    make_client_order_id,
    reconcile_virtual_slots_to_exchange,
    should_recenter,
    slot_qty_xrp,
    validate_margin_budget,
)
from quantum_edge_core.strategies.xrp_pingpong.simulator import (
    simulate_pingpong_bars,
    verify_daily_atr_zero_lookahead,
)


def test_algebraic_exit_prices_and_fees_funding() -> None:
    # Exact spec verification: P_e=0.8000, Q=375, f=2bps, F=0, T=1.00
    long_px = compute_min_exit_price_for_net_profit(
        "LONG", 375, "0.8000", target_net_profit_usd="1.00", entry_fee_rate="0.0002", exit_fee_rate="0.0002"
    )
    short_px = compute_min_exit_price_for_net_profit(
        "SHORT", 375, "0.8000", target_net_profit_usd="1.00", entry_fee_rate="0.0002", exit_fee_rate="0.0002"
    )
    assert long_px == Decimal("0.8030")
    assert short_px == Decimal("0.7970")
    long_net = compute_net_pnl_usd("LONG", 375, "0.8000", long_px)
    short_net = compute_net_pnl_usd("SHORT", 375, "0.8000", short_px)
    assert long_net >= Decimal("1.00")
    assert short_net >= Decimal("1.00")
    assert abs(float(long_net) - 1.004775) < 1e-6
    assert abs(float(short_net) - 1.005225) < 1e-6

    # Taker exit fee & positive funding push minimum TP further out
    long_taker_fund = compute_min_exit_price_for_net_profit(
        "LONG", 375, "0.8000", target_net_profit_usd="1.00", entry_fee_rate="0.0002", exit_fee_rate="0.0005", funding_cost="0.25"
    )
    assert long_taker_fund > long_px
    assert compute_net_pnl_usd("LONG", 375, "0.8000", long_taker_fund, exit_fee_rate="0.0005", funding_cost="0.25") >= Decimal("1.00")

    # Negative funding (received) reduces required TP distance
    long_neg_fund = compute_min_exit_price_for_net_profit(
        "LONG", 375, "0.8000", target_net_profit_usd="1.00", funding_cost="-0.30"
    )
    assert long_neg_fund < long_px

    # Coupled TP respects >= 1 grid step
    tp_coupled = compute_slot_tp_price(
        "LONG", 375, "0.8000", "0.0040", target_net_profit_usd="1.00", couple_tp_to_grid_step=True
    )
    assert tp_coupled == Decimal("0.8040")


def test_dynamic_sizing_exposure_table_and_budget_guard() -> None:
    assert slot_qty_xrp("0.80", slot_notional_usd="300.0", qty_step="1") == Decimal("375")
    assert slot_qty_xrp("3.00", slot_notional_usd="300.0", qty_step="1") == Decimal("100")
    assert slot_qty_xrp("0.50", slot_notional_usd="300.0", qty_step="1") == Decimal("600")

    rows = build_exposure_verification_table()
    assert len(rows) == 6
    assert all(r["opt_a_within_cap"] for r in rows)
    assert any(not r["hist_within_cap"] for r in rows)  # 1,500 XRP breaches 5x budget cap immediately

    ok = validate_margin_budget(0.80, 375, 15, 15, leverage=50.0, pair_budget_vst=1000.0)
    assert ok["within_cap"] is True
    assert abs(ok["effective_leverage_side"] - 4.5) < 1e-6

    blocked_lev = validate_margin_budget(0.80, 1500, 15, 0, leverage=50.0, pair_budget_vst=1000.0)
    assert blocked_lev["within_cap"] is False
    assert "EFFECTIVE_LEVERAGE_SIDE_EXCEEDED" in str(blocked_lev["blocking_reason"])

    blocked_margin = validate_margin_budget(
        0.80, 375, 5, 5, pair_budget_vst=1000.0, exchange_margin_required=400.0, max_margin_budget_frac=0.35
    )
    assert blocked_margin["within_cap"] is False
    assert "REQUIRED_MARGIN_EXCEEDS_CAP" in str(blocked_margin["blocking_reason"])

    blocked_dd = validate_margin_budget(
        0.80, 375, 2, 2, pair_budget_vst=1000.0, unrealized_drawdown=-301.0, max_pair_drawdown_vst=300.0
    )
    assert blocked_dd["within_cap"] is False
    assert "MAX_PAIR_DRAWDOWN_BREACHED" in str(blocked_dd["blocking_reason"])


def test_daily_atr_zero_lookahead_and_grid_non_crossing() -> None:
    n = 60
    ts = np.arange(n, dtype=np.int64) * 86_400_000
    close = 0.80 + 0.01 * np.sin(np.arange(n) * 0.3)
    high = close + 0.03
    low = close - 0.03
    as_of = int(ts[30]) + 43_200_000  # midday of bar 30 (only bars <= 29 are closed!)
    diff = verify_daily_atr_zero_lookahead(ts, high, low, close, as_of_ts_ms=as_of, atr_period=14, perturb_factor=1.40)
    assert diff == 0.0

    cfg = XrpPingPongConfig.from_venue_profile("BINGX_MAINNET")
    grid = build_daily_atr_grid(0.8000, 0.06, 1.4, cfg)
    assert len(grid.long_levels) == 15
    assert len(grid.short_levels) == 15
    assert max(l.entry_price for l in grid.long_levels) < min(s.entry_price for s in grid.short_levels)
    assert grid.step_bps >= cfg.min_step_bps


def test_wall_aware_l15_filter_stale_spoof_and_no_size_increase() -> None:
    an = WallAwareBookAnalyzer(wall_multiplier=3.0, max_book_age_ms=3000, min_wall_persistence_updates=2)
    bids = [(0.8000 - i * 0.0001, 100.0) for i in range(15)]
    asks = [(0.8001 + i * 0.0001, 100.0) for i in range(15)]
    # Add persistent bid wall at level 5 (0.7995)
    bids[5] = (0.7995, 600.0)
    an.analyze_orderbook_l15(bids, asks, ts_ms=1000, now_ms=1100)
    res2 = an.analyze_orderbook_l15(bids, asks, ts_ms=2000, now_ms=2100)
    assert res2.largest_bid_wall is not None
    assert res2.largest_bid_wall.persistence_updates >= 2

    # Front-run snap within 0.35 * step, NEVER increases qty above $300
    dec = an.allow_grid_level(
        Decimal("0.7992"), "LONG", res2, grid_step_abs=Decimal("0.0040"), requested_qty=Decimal("500"), slot_notional_usd=Decimal("300")
    )
    assert dec.allowed is True
    assert dec.snapped_front_run is True
    assert dec.adjusted_price == Decimal("0.7996")
    assert dec.adjusted_qty * dec.adjusted_price <= Decimal("300")

    # Stale book rejected
    stale = an.analyze_orderbook_l15(bids, asks, ts_ms=1000, now_ms=9000)
    assert an.allow_grid_level(Decimal("0.7990"), "LONG", stale).allowed is False

    # Extreme adverse ask imbalance blocks LONG
    imbalanced_asks = [(0.8001 + i * 0.0001, 2000.0) for i in range(15)]
    imb = an.analyze_orderbook_l15(bids, imbalanced_asks, ts_ms=3000, now_ms=3100)
    assert an.allow_grid_level(Decimal("0.7990"), "LONG", imb).allowed is False


def test_slot_fsm_dedup_roundtrip_reconcile_and_safe_recenter() -> None:
    mgr = SlotManager(15, 15)
    assert len(mgr.slots) == 30
    cid = make_client_order_id("XRP-LONG-01", 1, "entry")
    assert cid == "xrp-pp-XRP-LONG-01-c1-e"

    mgr.assign_level("XRP-LONG-01", entry_price=Decimal("0.8000"), target_qty=Decimal("375"))
    assert mgr.submit_entry_order("XRP-LONG-01") == cid

    # Partial fills + duplicate trade_id dedup
    assert mgr.apply_entry_fill("XRP-LONG-01", trade_id="t1", fill_qty="175", fill_price="0.8000", fee_usd="0.028") is True
    assert mgr.apply_entry_fill("XRP-LONG-01", trade_id="t1", fill_qty="175", fill_price="0.8000", fee_usd="0.028") is False
    assert mgr.slots["XRP-LONG-01"].state == SlotState.PARTIALLY_FILLED
    assert mgr.apply_entry_fill("XRP-LONG-01", trade_id="t2", fill_qty="200", fill_price="0.8000", fee_usd="0.032") is True
    assert mgr.slots["XRP-LONG-01"].state == SlotState.OPEN

    # Pending entry on slot 02
    mgr.assign_level("XRP-LONG-02", entry_price=Decimal("0.7960"), target_qty=Decimal("376"))
    mgr.submit_entry_order("XRP-LONG-02")

    # Virtual-to-exchange Hedge Mode invariant
    rec_ok = reconcile_virtual_slots_to_exchange(mgr.slots.values(), exchange_long_qty=375.0, exchange_short_qty=0.0)
    assert rec_ok["ok"] is True
    rec_bad = reconcile_virtual_slots_to_exchange(mgr.slots.values(), exchange_long_qty=300.0, exchange_short_qty=0.0)
    assert rec_bad["ok"] is False

    # Safe recenter MUST preserve OPEN slot XRP-LONG-01 untouched and cancel pending XRP-LONG-02
    cfg = XrpPingPongConfig.from_venue_profile("BINGX_MAINNET")
    new_grid = build_daily_atr_grid(0.8500, 0.05, 1.4, cfg)
    assert should_recenter(0.85, build_daily_atr_grid(0.80, 0.05, 1.4, cfg), now_ts_sec=1000.0, last_recenter_ts_sec=0.0, crisis_frozen=False, config=cfg) is True
    rc = apply_safe_recenter(mgr, new_grid, max_concurrent_open_per_side=15)
    assert rc["preserved_open"] == 1
    assert rc["cancelled_pending"] == 1
    assert mgr.slots["XRP-LONG-01"].state == SlotState.OPEN
    assert mgr.slots["XRP-LONG-01"].avg_entry_price == Decimal("0.8000")

    # Crash recovery round-trip
    restored = SlotManager.from_dict(mgr.to_dict())
    assert restored.slots["XRP-LONG-01"].state == SlotState.OPEN
    assert "t1" in restored.slots["XRP-LONG-01"].seen_trade_ids

    # Exit requires confirmed fill before CLOSED
    restored.submit_exit_order("XRP-LONG-01", tp_price="0.8040")
    assert restored.slots["XRP-LONG-01"].state == SlotState.EXIT_PENDING
    applied, closed, net = restored.apply_exit_fill("XRP-LONG-01", trade_id="t3", fill_qty="375", fill_price="0.8040", fee_usd="0.060", closed_ts_sec=500.0)
    assert applied is True and closed is True
    assert net > Decimal("1.00")
    assert restored.slots["XRP-LONG-01"].state == SlotState.CLOSED

    # Cooldown gate on re-arm
    ok_cd, reason = restored.can_rearm(
        "XRP-LONG-01", now_ts_sec=520.0, rearm_cooldown_sec=60.0, spread_bps=1.4, max_entry_spread_bps=40.0,
        atr_valid=True, book_fresh=True, budget_ok=True, crisis_frozen=False
    )
    assert ok_cd is False and reason == "COOLDOWN_ACTIVE"


def test_reserve_ledger_isolation_dedup_and_authorization() -> None:
    ledger = ReserveLedger()
    assert ledger.record_cycle_close(cycle_id=1, slot_id="XRP-LONG-01", trade_ids=("t1", "t2"), realized_net_pnl="1.25", fees_vst="0.12") is True
    assert ledger.record_cycle_close(cycle_id=1, slot_id="XRP-LONG-01", trade_ids=("t1", "t2"), realized_net_pnl="1.25", fees_vst="0.12") is False
    # Losses NEVER subtracted from reserve
    assert ledger.record_cycle_close(cycle_id=2, slot_id="XRP-SHORT-01", trade_ids=("t3",), realized_net_pnl="-50.00", fees_vst="0.30") is True
    assert ledger.reserve_balance_vst == Decimal("1.25")
    assert ledger.trading_losses_excluded_vst == Decimal("-50.00")

    with pytest.raises(PermissionError):
        ledger.withdraw("1.00", None)
    auth = HermesAuthorization(token="hermes-ok-1", reason="redeploy", approved_amount=Decimal("1.00"))
    with pytest.raises(PermissionError):
        ledger.withdraw("1.20", auth)
    assert ledger.withdraw("1.00", auth) == Decimal("1.00")
    assert ledger.reserve_balance_vst == Decimal("0.25")


def test_risk_watcher_symmetric_hedge_and_dd_circuit_breaker() -> None:
    cfg = XrpPingPongConfig.from_venue_profile("BINGX_MAINNET")
    assert cfg.live_emergency_hedge_enabled is False

    # Net LONG crash -> SHORT 50% hedge, blocked live by default flag
    h_long = calculate_emergency_hedge(3000, 1000, hedge_ratio=0.50, qty_step=Decimal("1"), live_emergency_hedge_enabled=False)
    assert h_long.hedge_side == "SHORT" and h_long.hedge_qty == Decimal("1000") and h_long.executable is False

    # Net SHORT squeeze -> LONG 50% hedge
    h_short = calculate_emergency_hedge(500, 2500, hedge_ratio=0.50, qty_step=Decimal("1"), allow_simulation=True)
    assert h_short.hedge_side == "LONG" and h_short.hedge_qty == Decimal("1000") and h_short.executable is True

    # L15 + ATR breakout triggers CRISIS_HANDOVER
    w = DeterministicRiskWatcher(cfg)
    ev = w.evaluate(
        ts_ms=1000, current_price=0.70, grid_center=0.80, long_15_price=0.75, short_15_price=0.85, daily_atr=0.05,
        long_open_qty=3000, short_open_qty=1000, avg_entry_long=0.78, avg_entry_short=0.82,
        pair_pnl_vst=-120.0, reserve_balance_vst=25.0, allow_simulation_hedge=True,
    )
    assert ev.crisis_triggered is True and ev.mode == RiskMode.CRISIS_HANDOVER
    assert ev.crisis_snapshot is not None
    assert w.authorize_restart(HermesRestartAuthorization(token="t", reason="r", atr_stabilized=False)) is False
    assert w.authorize_restart(HermesRestartAuthorization(token="t", reason="r", atr_stabilized=True)) is True

    # Hard -300 VST DD breaker triggers even inside L15 grid
    ev_dd = w.evaluate(
        ts_ms=2000, current_price=0.79, grid_center=0.80, long_15_price=0.75, short_15_price=0.85, daily_atr=0.05,
        long_open_qty=2000, short_open_qty=2000, avg_entry_long=0.80, avg_entry_short=0.80,
        pair_pnl_vst=-305.0, reserve_balance_vst=50.0,
    )
    assert ev_dd.crisis_triggered is True and ev_dd.hard_dd_breached is True


def test_simulator_conservative_no_same_bar_fill_and_tp() -> None:
    cfg = XrpPingPongConfig.from_venue_profile("BINGX_MAINNET", simulate_crisis_hedge=True)
    # Daily bars for ATR warmup
    d_ts = np.arange(20, dtype=np.int64) * 86_400_000
    d_h = np.full(20, 0.84)
    d_l = np.full(20, 0.78)
    d_c = np.full(20, 0.80)

    # Bar 0 touches BOTH entry and TP for inner levels; bar 1 stays strictly inside entry..TP gap (0.8000 -> 0.8000? no, use 0.7950 < LONG-01 TP)
    base_ts = int(d_ts[-1]) + 86_400_000
    # 1) Volatile bar 0 + quiet bar 1 where price stays near 0.7950 (below LONG-01 TP) -> 0 cycles if only bar 0 had the spike?
    #    Test directly: single-level spike (only LONG-01 at ~0.7952 filled on bar 0, bar 1 stays at 0.7950)
    ts_same = np.array([base_ts, base_ts + 60_000], dtype=np.int64)
    c_same = np.array([0.8000, 0.7950])
    h_same = np.array([0.8040, 0.7955])  # touches LONG-01 TP (0.8000) ONLY on bar 0!
    l_same = np.array([0.7945, 0.7945])  # fills LONG-01 (0.7952) on bar 0!
    res_same = simulate_pingpong_bars(
        ts_same, h_same, l_same, c_same, daily_ts_open_ms=d_ts, daily_high=d_h, daily_low=d_l, daily_close=d_c, config=cfg, bar_minutes=1
    )
    assert res_same["available"] is True
    assert res_same["completed_cycles"] == 0
    assert abs(res_same["reconciliation_check_pnl_diff"]) < 1e-4

    # 2) Same entry on bar 0, TP actually reached on bar 1 (t+1) -> completes cleanly!
    h_next = np.array([0.8000, 0.8010])
    l_next = np.array([0.7945, 0.7990])
    c_next = np.array([0.8000, 0.8005])
    res_next = simulate_pingpong_bars(
        ts_same, h_next, l_next, c_next, daily_ts_open_ms=d_ts, daily_high=d_h, daily_low=d_l, daily_close=d_c, config=cfg, bar_minutes=1
    )
    assert res_next["completed_cycles"] == 1
    assert res_next["reserve_accumulated_vst"] >= 1.00
    assert abs(res_next["reconciliation_check_pnl_diff"]) < 1e-4


def test_geometric_grid_monotonic_spacing_and_ticks() -> None:
    cfg = XrpPingPongConfig.from_venue_profile(
        "BINGX_MAINNET", min_step_bps=45.0, max_step_bps=180.0, grid_geo_growth=1.15
    )
    grid = build_daily_atr_grid(1.0000, 0.05, 1.4, cfg)
    assert len(grid.long_levels) == 15
    assert len(grid.short_levels) == 15
    long_gaps = [
        float(grid.long_levels[i - 1].entry_price - grid.long_levels[i].entry_price)
        for i in range(1, len(grid.long_levels))
    ]
    short_gaps = [
        float(grid.short_levels[i].entry_price - grid.short_levels[i - 1].entry_price)
        for i in range(1, len(grid.short_levels))
    ]
    # Geometric gaps strictly grow outward (allowing 1 tick quantization noise)
    assert long_gaps[-1] > long_gaps[0] * 3.0
    assert short_gaps[-1] > short_gaps[0] * 3.0
    assert max(l.entry_price for l in grid.long_levels) < min(s.entry_price for s in grid.short_levels)


def test_htf_regime_zero_lookahead_and_counter_trend_cap() -> None:
    from quantum_edge_core.strategies.xrp_pingpong.simulator import verify_htf_regime_zero_lookahead

    n = 40
    ts = np.arange(n, dtype=np.int64) * 4 * 3_600_000
    close = np.linspace(0.70, 1.10, n)
    high = close + 0.02
    low = close - 0.02
    as_of = int(ts[28]) + 2 * 3_600_000  # mid-bar
    assert verify_htf_regime_zero_lookahead(ts, high, low, close, as_of_ts_ms=as_of, perturb_factor=1.40) == 0.0

    # Simulator enforces counter_trend_max_open_slots=0 during sustained TREND_UP
    cfg = XrpPingPongConfig.from_venue_profile("BINGX_MAINNET", counter_trend_max_open_slots=0, max_open_slots_per_side=8)
    base_ts = int(ts[29]) + 4 * 3_600_000
    d_ts = np.array([base_ts - (25 - k) * 86_400_000 for k in range(25)], dtype=np.int64)
    d_c = np.full(25, 0.80)
    t_1m = np.array([base_ts + i * 60_000 for i in range(5)], dtype=np.int64)
    c_1m = np.full(5, 1.10)
    h_1m = np.array([1.10, 1.20, 1.20, 1.20, 1.20])
    l_1m = np.full(5, 1.09)
    # Build sharply rising closed 4h bars ending before base_ts
    c4 = np.linspace(0.70, 1.10, 30)
    c4[-1] = 1.10
    c4[-2] = 0.90  # massive bullish breakout bar (> 1.0 * ATR_4h)
    ts4 = np.array([base_ts - (30 - k) * 4 * 3_600_000 for k in range(30)], dtype=np.int64)
    res = simulate_pingpong_bars(
        t_1m, h_1m, l_1m, c_1m,
        daily_ts_open_ms=d_ts, daily_high=d_c + 0.04, daily_low=d_c - 0.04, daily_close=d_c,
        xrp_4h_ts_open_ms=ts4, xrp_4h_high=c4 + 0.01, xrp_4h_low=c4 - 0.01, xrp_4h_close=c4,
        config=cfg, bar_minutes=1,
    )
    assert res["max_loaded_short_slots"] == 0
    assert res["trend_gate_blocks"] > 0


def test_profit_funded_trim_bank_isolation_and_soft_derisk() -> None:
    # ReserveLedger split: 60% immutable reserve, 40% trim_bank
    ledger = ReserveLedger(trim_allocation_frac=Decimal("0.40"))
    ledger.record_cycle_close(cycle_id=1, slot_id="XRP-LONG-01", trade_ids=("t1",), realized_net_pnl="10.00")
    assert ledger.reserve_balance_vst == Decimal("6.00")
    assert ledger.trim_bank_vst == Decimal("4.00")
    ledger.debit_trim_bank("3.00", slot_id="XRP-SHORT-01", cycle_id=1)
    assert ledger.trim_bank_vst == Decimal("1.00")
    assert ledger.reserve_balance_vst == Decimal("6.00")  # immutable!
    with pytest.raises(ValueError):
        ledger.debit_trim_bank("2.00", slot_id="XRP-SHORT-02", cycle_id=1)

    # RiskWatcher soft de-risk triggers BEFORE hard DD breach
    cfg = XrpPingPongConfig.from_venue_profile(
        "BINGX_MAINNET", soft_derisk_drawdown_vst=140.0, max_pair_drawdown_vst=350.0
    )
    w = DeterministicRiskWatcher(cfg)
    ev = w.evaluate(
        ts_ms=1000, current_price=0.79, grid_center=0.80, long_15_price=0.70, short_15_price=0.90,
        daily_atr=0.05, long_open_qty=2000, short_open_qty=500, avg_entry_long=0.81, avg_entry_short=0.82,
        pair_pnl_vst=-160.0, reserve_balance_vst=20.0, allow_simulation_hedge=True,
    )
    assert ev.mode == RiskMode.SOFT_DERISK
    assert ev.crisis_triggered is False
    assert ev.hedge_instruction is not None and ev.hedge_instruction.hedge_side == "SHORT"
