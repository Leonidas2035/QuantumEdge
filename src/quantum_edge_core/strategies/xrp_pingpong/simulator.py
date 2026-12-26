"""Conservative event-driven simulator for XRPUSDT Adaptive Daily-ATR 30-Slot Ping-Pong v4."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import Any

import numpy as np

from .config import XrpPingPongConfig
from .grid_engine import (
    DAY_MS,
    build_daily_atr_grid,
    compute_closed_daily_atr,
    precompute_closed_daily_atr_arrays,
)
from .math_model import compute_slot_tp_price, slot_qty_xrp
from .risk_watcher import calculate_emergency_hedge


def verify_daily_atr_zero_lookahead(
    daily_ts_open_ms: np.ndarray,
    daily_high: np.ndarray,
    daily_low: np.ndarray,
    daily_close: np.ndarray,
    *,
    as_of_ts_ms: int,
    atr_period: int = 14,
    bar_duration_ms: int = DAY_MS,
    perturb_factor: float = 1.40,
) -> float:
    """Perturb all daily bars whose close > as_of_ts_ms by +40% and return max abs ATR diff."""
    base = compute_closed_daily_atr(
        daily_ts_open_ms,
        daily_high,
        daily_low,
        daily_close,
        as_of_ts_ms=as_of_ts_ms,
        atr_period=atr_period,
        bar_duration_ms=bar_duration_ms,
    )
    future_mask = (np.asarray(daily_ts_open_ms, dtype=np.int64) + int(bar_duration_ms)) > int(as_of_ts_ms)
    h2 = np.array(daily_high, dtype=np.float64, copy=True)
    l2 = np.array(daily_low, dtype=np.float64, copy=True)
    c2 = np.array(daily_close, dtype=np.float64, copy=True)
    h2[future_mask] *= float(perturb_factor)
    l2[future_mask] *= float(perturb_factor)
    c2[future_mask] *= float(perturb_factor)
    pert = compute_closed_daily_atr(
        daily_ts_open_ms,
        h2,
        l2,
        c2,
        as_of_ts_ms=as_of_ts_ms,
        atr_period=atr_period,
        bar_duration_ms=bar_duration_ms,
    )
    return abs(float(base.daily_atr) - float(pert.daily_atr))


@dataclass
class _FastSlot:
    slot_id: str
    side: int  # 1 = LONG, -1 = SHORT
    level_idx: int
    state: int  # 0=READY/PENDING, 1=OPEN, 2=COOLDOWN
    entry_px: float = 0.0
    qty: float = 0.0
    tp_px: float = 0.0
    entry_fee: float = 0.0
    funding_cost: float = 0.0
    entry_bar: int = -1
    cooldown_until_ms: int = 0


def _compute_queue_buffer(price: float, spread_bps: float, tick_size: float, is_mainnet: bool) -> float:
    if is_mainnet:
        return 2.0 * tick_size
    return price * (0.5 * spread_bps / 10_000.0)


def _assign_grid_to_slots(
    slots: list[_FastSlot],
    center_px: float,
    daily_atr: float,
    spread_bps: float,
    cfg: XrpPingPongConfig,
    *,
    tick_f: float,
    maker_f: float,
    only_idle: bool,
) -> tuple[float, float, float, float]:
    """Build quantized Daily-ATR grid and assign levels to idle slots, preserving OPEN slots."""
    grid = build_daily_atr_grid(center_px, daily_atr, spread_bps, cfg)
    step_abs = grid.step_abs
    l_map = {lvl.level_index: lvl for lvl in grid.long_levels}
    s_map = {lvl.level_index: lvl for lvl in grid.short_levels}
    for sl in slots:
        if only_idle and sl.state == 1:
            continue
        lvl = l_map.get(sl.level_idx) if sl.side == 1 else s_map.get(sl.level_idx)
        if lvl is None:
            sl.state = 2
            sl.cooldown_until_ms = 2**62
            continue
        sl.entry_px = float(lvl.entry_price)
        sl.qty = float(lvl.qty)
        sl.tp_px = float(
            compute_slot_tp_price(
                "LONG" if sl.side == 1 else "SHORT",
                lvl.qty,
                lvl.entry_price,
                step_abs,
                target_net_profit_usd=cfg.target_net_profit_usd,
                entry_fee_rate=cfg.maker_fee_rate,
                exit_fee_rate=cfg.maker_fee_rate,
                funding_cost=0.0,
                tick_size=cfg.tick_size,
                couple_tp_to_grid_step=cfg.couple_tp_to_grid_step,
            )
        )
        sl.entry_fee = 0.0
        sl.funding_cost = 0.0
        if sl.state != 1:
            sl.state = 0
    return float(grid.center_price), float(grid.step_abs), float(grid.long_15_price), float(grid.short_15_price)


def simulate_pingpong_bars(
    ts_ms: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    daily_ts_open_ms: np.ndarray,
    daily_high: np.ndarray,
    daily_low: np.ndarray,
    daily_close: np.ndarray,
    funding_ts_ms: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    config: XrpPingPongConfig,
    bar_minutes: int = 1,
    spread_bps_override: float | None = None,
) -> dict[str, Any]:
    """Run conservative event-driven simulation of XRPUSDT Adaptive Daily-ATR 30-Slot Ping-Pong.

    Fill discipline:
      - LONG entry fills iff `low <= entry_px - queue_buffer`
      - SHORT entry fills iff `high >= entry_px + queue_buffer`
      - TP exit eligible strictly starting next bar `t+1` (NO same-bar entry + TP)
      - Exact 8h funding applied to open LONG/SHORT inventory using real funding timestamps/rates
      - Crisis handover freezes grid, optionally applies symmetric 50% net-inventory hedge,
        waits cooldown + ATR stabilization (or TTL), and unwinds at bar close + taker + half-spread
    """
    n = len(ts_ms)
    if n < 2:
        return {"available": False, "reason": "INSUFFICIENT_BARS"}

    ts = np.asarray(ts_ms, dtype=np.int64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)

    spread_bps = float(config.typical_spread_bps if spread_bps_override is None else spread_bps_override)
    is_mainnet = spread_bps <= 5.0
    half_spread_rate = spread_bps / 20_000.0
    maker_f = float(config.maker_fee_rate)
    taker_f = float(config.taker_fee_rate)
    tick_f = float(config.tick_size)
    qty_step_f = float(config.qty_step)
    dd_limit = abs(float(config.max_pair_drawdown_vst))
    rearm_cd_ms = int(float(config.rearm_cooldown_sec) * 1000.0)
    recenter_cd_ms = int(float(config.recenter_cooldown_sec) * 1000.0)
    bar_ms = int(bar_minutes) * 60_000

    # Scale crisis cooldown to bar timeframe (default 720 bars on 1m = 12h)
    crisis_cd_ms = int(config.crisis_cooldown_bars) * 60_000 if bar_minutes == 1 else max(bar_ms, int(config.crisis_cooldown_bars) * 60_000)
    crisis_ttl_ms = 3 * crisis_cd_ms
    bars_4h = max(1, (4 * 60) // max(1, bar_minutes))

    d_close_ts, d_atr = precompute_closed_daily_atr_arrays(
        daily_ts_open_ms, daily_high, daily_low, daily_close, atr_period=config.atr_period
    )
    if len(d_close_ts) == 0:
        return {"available": False, "reason": "NO_DAILY_ATR_BARS"}

    f_ts = np.asarray(funding_ts_ms, dtype=np.int64) if funding_ts_ms is not None else np.zeros(0, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64) if funding_rate is not None else np.zeros(0, dtype=np.float64)
    f_idx = int(np.searchsorted(f_ts, int(ts[0]), side="right")) if len(f_ts) > 0 else 0
    f_len = len(f_ts)

    d_idx = int(np.searchsorted(d_close_ts, int(ts[0]), side="right")) - 1
    d_len = len(d_close_ts)

    # Pre-initialize slots
    slots: list[_FastSlot] = []
    for i in range(1, config.long_slot_count + 1):
        slots.append(_FastSlot(slot_id=f"XRP-LONG-{i:02d}", side=1, level_idx=i, state=0))
    for i in range(1, config.short_slot_count + 1):
        slots.append(_FastSlot(slot_id=f"XRP-SHORT-{i:02d}", side=-1, level_idx=i, state=0))

    # Locate first valid daily ATR bar
    start_bar = 0
    while start_bar < n:
        while d_idx + 1 < d_len and d_close_ts[d_idx + 1] <= ts[start_bar]:
            d_idx += 1
        if d_idx >= 0 and d_atr[d_idx] > 0.0:
            break
        start_bar += 1
    if start_bar >= n:
        return {"available": False, "reason": "NO_VALID_ATR_IN_WINDOW"}

    cur_atr = float(d_atr[d_idx])
    grid_center, step_abs, l15_px, s15_px = _assign_grid_to_slots(
        slots, float(c[start_bar]), cur_atr, spread_bps, config, tick_f=tick_f, maker_f=maker_f, only_idle=False
    )
    last_recenter_ms = int(ts[start_bar])

    # Accounting accumulators
    net_realized_cycle_pnl = 0.0
    crisis_unwind_pnl = 0.0
    gross_pnl_total = 0.0
    fees_total = 0.0
    funding_cost_total = 0.0
    reserve_balance = 0.0
    session_losses = 0.0
    gross_win_sum = 0.0
    gross_loss_sum = 0.0
    completed_cycles = 0
    cycle_dur_sum_min = 0.0
    recenter_count = 0
    crisis_count = 0
    crisis_dd_triggers = 0
    crisis_l15_triggers = 0
    budget_blocks = 0
    trend_gate_blocks = 0

    max_gross_exposure = 0.0
    max_abs_net_exposure = 0.0
    peak_equity = 0.0
    max_drawdown = 0.0

    # Crisis state
    in_crisis = False
    crisis_start_ms = 0
    crisis_entry_atr = 0.0
    hedge_side = 0  # 1=LONG, -1=SHORT, 0=NONE
    hedge_qty = 0.0
    hedge_entry_px = 0.0
    hedge_entry_fee = 0.0
    hedge_funding = 0.0

    for i in range(start_bar, n):
        t_cur = int(ts[i])
        hi = float(h[i])
        lo = float(l[i])
        cl = float(c[i])

        # Advance closed Daily ATR strictly causally
        while d_idx + 1 < d_len and d_close_ts[d_idx + 1] <= t_cur:
            d_idx += 1
        if d_idx >= 0 and d_atr[d_idx] > 0.0:
            cur_atr = float(d_atr[d_idx])

        # 1) Exact 8h funding settlement for timestamps <= t_cur
        if f_idx < f_len and f_ts[f_idx] <= t_cur:
            while f_idx < f_len and f_ts[f_idx] <= t_cur:
                fr = float(f_r[f_idx])
                if fr != 0.0:
                    for sl in slots:
                        if sl.state == 1:
                            # Positive funding rate: LONG pays (+cost), SHORT receives (-cost)
                            fc = sl.qty * cl * fr * (1.0 if sl.side == 1 else -1.0)
                            sl.funding_cost += fc
                            funding_cost_total += fc
                    if hedge_qty > 0.0 and hedge_side != 0:
                        hfc = hedge_qty * cl * fr * (1.0 if hedge_side == 1 else -1.0)
                        hedge_funding += hfc
                        funding_cost_total += hfc
                f_idx += 1

        # 2) If in CRISIS_HANDOVER: wait cooldown + ATR stabilization (or TTL), then unwind honestly
        if in_crisis:
            # Track equity during crisis for true MaxDD
            l_q = 0.0
            s_q = 0.0
            upnl = 0.0
            for sl in slots:
                if sl.state == 1:
                    if sl.side == 1:
                        l_q += sl.qty
                        upnl += sl.qty * (cl - sl.entry_px) - sl.entry_fee - sl.funding_cost
                    else:
                        s_q += sl.qty
                        upnl += sl.qty * (sl.entry_px - cl) - sl.entry_fee - sl.funding_cost
            if hedge_qty > 0.0:
                if hedge_side == 1:
                    l_q += hedge_qty
                    upnl += hedge_qty * (cl - hedge_entry_px) - hedge_entry_fee - hedge_funding
                else:
                    s_q += hedge_qty
                    upnl += hedge_qty * (hedge_entry_px - cl) - hedge_entry_fee - hedge_funding
            gross_exp = (l_q + s_q) * cl
            net_exp = abs(l_q - s_q) * cl
            if gross_exp > max_gross_exposure:
                max_gross_exposure = gross_exp
            if net_exp > max_abs_net_exposure:
                max_abs_net_exposure = net_exp
            eq = net_realized_cycle_pnl + crisis_unwind_pnl + upnl
            if eq > peak_equity:
                peak_equity = eq
            dd = peak_equity - eq
            if dd > max_drawdown:
                max_drawdown = dd

            elapsed = t_cur - crisis_start_ms
            atr_ok = (cur_atr <= crisis_entry_atr * float(config.crisis_atr_recover_mult))
            if (elapsed >= crisis_cd_ms and atr_ok) or elapsed >= crisis_ttl_ms:
                # Unwind all open crisis slots & hedge at bar close + taker fee + half-spread
                batch_net = 0.0
                for sl in slots:
                    if sl.state == 1:
                        exit_px = cl * (1.0 - half_spread_rate) if sl.side == 1 else cl * (1.0 + half_spread_rate)
                        ex_fee = sl.qty * exit_px * taker_f
                        gross = sl.qty * (exit_px - sl.entry_px) if sl.side == 1 else sl.qty * (sl.entry_px - exit_px)
                        net = gross - sl.entry_fee - ex_fee - sl.funding_cost
                        gross_pnl_total += gross
                        fees_total += ex_fee
                        batch_net += net
                        sl.state = 2
                        sl.entry_fee = 0.0
                        sl.funding_cost = 0.0
                        sl.cooldown_until_ms = t_cur + rearm_cd_ms
                if hedge_qty > 0.0:
                    exit_px = cl * (1.0 - half_spread_rate) if hedge_side == 1 else cl * (1.0 + half_spread_rate)
                    ex_fee = hedge_qty * exit_px * taker_f
                    gross = hedge_qty * (exit_px - hedge_entry_px) if hedge_side == 1 else hedge_qty * (hedge_entry_px - exit_px)
                    net = gross - hedge_entry_fee - ex_fee - hedge_funding
                    gross_pnl_total += gross
                    fees_total += ex_fee
                    batch_net += net
                    hedge_qty = 0.0
                    hedge_side = 0
                    hedge_entry_fee = 0.0
                    hedge_funding = 0.0

                crisis_unwind_pnl += batch_net
                if batch_net >= 0.0:
                    gross_win_sum += batch_net
                else:
                    gross_loss_sum += batch_net

                # Reset crisis session DD tracker and recenter grid cleanly
                session_losses = 0.0
                in_crisis = False
                grid_center, step_abs, l15_px, s15_px = _assign_grid_to_slots(
                    slots, cl, cur_atr, spread_bps, config, tick_f=tick_f, maker_f=maker_f, only_idle=False
                )
                last_recenter_ms = t_cur
                recenter_count += 1
            continue

        # 3) Normal trading bar: check TP exits FIRST (only for slots opened strictly before bar i)
        open_long_cnt = 0
        open_short_cnt = 0
        open_long_qty = 0.0
        open_short_qty = 0.0
        open_upnl = 0.0

        # Compute 4h shock return for optional trend-gated conservative ablation
        trend_shock_dir = 0
        if config.trend_gate_enabled and i >= bars_4h:
            ret_4h_bps = (cl / max(float(c[i - bars_4h]), 1e-9) - 1.0) * 10_000.0
            if ret_4h_bps <= -float(config.trend_shock_ret_4h_bps):
                trend_shock_dir = -1
            elif ret_4h_bps >= float(config.trend_shock_ret_4h_bps):
                trend_shock_dir = 1

        for sl in slots:
            if sl.state == 1:
                if i > sl.entry_bar:
                    qbuf = _compute_queue_buffer(sl.tp_px, spread_bps, tick_f, is_mainnet)
                    tp_hit = (hi >= sl.tp_px + qbuf) if sl.side == 1 else (lo <= sl.tp_px - qbuf)
                    if tp_hit:
                        ex_fee = sl.qty * sl.tp_px * maker_f
                        gross = sl.qty * (sl.tp_px - sl.entry_px) if sl.side == 1 else sl.qty * (sl.entry_px - sl.tp_px)
                        net = gross - sl.entry_fee - ex_fee - sl.funding_cost
                        gross_pnl_total += gross
                        fees_total += ex_fee
                        net_realized_cycle_pnl += net
                        if net > 0.0:
                            reserve_balance += net
                            gross_win_sum += net
                        else:
                            session_losses += net
                            gross_loss_sum += net
                        completed_cycles += 1
                        cycle_dur_sum_min += float(i - sl.entry_bar) * float(bar_minutes)
                        sl.state = 2
                        sl.entry_fee = 0.0
                        sl.funding_cost = 0.0
                        sl.cooldown_until_ms = t_cur + rearm_cd_ms
                        continue
                if sl.side == 1:
                    open_long_cnt += 1
                    open_long_qty += sl.qty
                    open_upnl += sl.qty * (cl - sl.entry_px) - sl.entry_fee - sl.funding_cost
                else:
                    open_short_cnt += 1
                    open_short_qty += sl.qty
                    open_upnl += sl.qty * (sl.entry_px - cl) - sl.entry_fee - sl.funding_cost
            elif sl.state == 2 and t_cur >= sl.cooldown_until_ms:
                sl.state = 0

        # 4) Entry fills on pending READY slots (strictly no same-bar TP since entry_bar=i)
        max_side_notional = float(config.max_effective_leverage_side) * float(config.pair_budget_vst)
        for sl in slots:
            if sl.state != 0:
                continue
            if sl.side == 1:
                if open_long_cnt >= config.max_concurrent_open_per_side:
                    continue
                if trend_shock_dir == -1 and open_long_cnt >= config.max_counter_trend_open_slots:
                    trend_gate_blocks += 1
                    continue
                if (open_long_qty + sl.qty) * sl.entry_px > max_side_notional:
                    budget_blocks += 1
                    continue
                qbuf = _compute_queue_buffer(sl.entry_px, spread_bps, tick_f, is_mainnet)
                if lo <= sl.entry_px - qbuf:
                    sl.state = 1
                    sl.entry_bar = i
                    sl.entry_fee = sl.qty * sl.entry_px * maker_f
                    sl.funding_cost = 0.0
                    fees_total += sl.entry_fee
                    open_long_cnt += 1
                    open_long_qty += sl.qty
                    open_upnl += sl.qty * (cl - sl.entry_px) - sl.entry_fee
            else:
                if open_short_cnt >= config.max_concurrent_open_per_side:
                    continue
                if trend_shock_dir == 1 and open_short_cnt >= config.max_counter_trend_open_slots:
                    trend_gate_blocks += 1
                    continue
                if (open_short_qty + sl.qty) * sl.entry_px > max_side_notional:
                    budget_blocks += 1
                    continue
                qbuf = _compute_queue_buffer(sl.entry_px, spread_bps, tick_f, is_mainnet)
                if hi >= sl.entry_px + qbuf:
                    sl.state = 1
                    sl.entry_bar = i
                    sl.entry_fee = sl.qty * sl.entry_px * maker_f
                    sl.funding_cost = 0.0
                    fees_total += sl.entry_fee
                    open_short_cnt += 1
                    open_short_qty += sl.qty
                    open_upnl += sl.qty * (sl.entry_px - cl) - sl.entry_fee

        # 5) Exposure & Equity/DD tracking
        gross_exp = (open_long_qty + open_short_qty) * cl
        net_exp = abs(open_long_qty - open_short_qty) * cl
        if gross_exp > max_gross_exposure:
            max_gross_exposure = gross_exp
        if net_exp > max_abs_net_exposure:
            max_abs_net_exposure = net_exp

        eq = net_realized_cycle_pnl + crisis_unwind_pnl + open_upnl
        if eq > peak_equity:
            peak_equity = eq
        dd = peak_equity - eq
        if dd > max_drawdown:
            max_drawdown = dd

        # 6) Deterministic RiskWatcher Crisis Check
        pair_pnl_excl_reserve = session_losses + open_upnl
        l15_breach = cl < l15_px or cl > s15_px
        atr_breakout = cur_atr > 0.0 and abs(cl - grid_center) > cur_atr * float(config.k_atr_crisis)
        hard_dd = pair_pnl_excl_reserve <= -dd_limit
        if (l15_breach and atr_breakout) or hard_dd:
            crisis_count += 1
            if hard_dd:
                crisis_dd_triggers += 1
            if l15_breach and atr_breakout:
                crisis_l15_triggers += 1
            in_crisis = True
            crisis_start_ms = t_cur
            crisis_entry_atr = cur_atr
            # Cancel pending entries immediately
            for sl in slots:
                if sl.state == 0:
                    sl.state = 2
                    sl.cooldown_until_ms = t_cur + crisis_cd_ms
            if config.simulate_crisis_hedge:
                h_inst = calculate_emergency_hedge(
                    open_long_qty,
                    open_short_qty,
                    hedge_ratio=config.hedge_ratio,
                    qty_step=config.qty_step,
                    live_emergency_hedge_enabled=False,
                    allow_simulation=True,
                )
                if h_inst.executable and float(h_inst.hedge_qty) > 0.0:
                    hedge_side = 1 if h_inst.hedge_side == "LONG" else -1
                    hedge_qty = float(h_inst.hedge_qty)
                    hedge_entry_px = cl * (1.0 + half_spread_rate) if hedge_side == 1 else cl * (1.0 - half_spread_rate)
                    hedge_entry_fee = hedge_qty * hedge_entry_px * taker_f
                    fees_total += hedge_entry_fee
            continue

        # 7) Safe Auto-Recentering (never cancels OPEN slots!)
        if (
            cur_atr > 0.0
            and (t_cur - last_recenter_ms) >= recenter_cd_ms
            and abs(cl - grid_center) >= cur_atr * float(config.k_recenter)
        ):
            grid_center, step_abs, l15_px, s15_px = _assign_grid_to_slots(
                slots, cl, cur_atr, spread_bps, config, tick_f=tick_f, maker_f=maker_f, only_idle=True
            )
            last_recenter_ms = t_cur
            recenter_count += 1

    # End-of-window mark-to-market unwind (strictly honest!)
    last_cl = float(c[-1])
    open_end_pnl = 0.0
    for sl in slots:
        if sl.state == 1:
            exit_px = last_cl * (1.0 - half_spread_rate) if sl.side == 1 else last_cl * (1.0 + half_spread_rate)
            ex_fee = sl.qty * exit_px * taker_f
            gross = sl.qty * (exit_px - sl.entry_px) if sl.side == 1 else sl.qty * (sl.entry_px - exit_px)
            net = gross - sl.entry_fee - ex_fee - sl.funding_cost
            gross_pnl_total += gross
            fees_total += ex_fee
            open_end_pnl += net
            if net >= 0.0:
                gross_win_sum += net
            else:
                gross_loss_sum += net
    if hedge_qty > 0.0:
        exit_px = last_cl * (1.0 - half_spread_rate) if hedge_side == 1 else last_cl * (1.0 + half_spread_rate)
        ex_fee = hedge_qty * exit_px * taker_f
        gross = hedge_qty * (exit_px - hedge_entry_px) if hedge_side == 1 else hedge_qty * (hedge_entry_px - exit_px)
        net = gross - hedge_entry_fee - ex_fee - hedge_funding
        gross_pnl_total += gross
        fees_total += ex_fee
        open_end_pnl += net
        if net >= 0.0:
            gross_win_sum += net
        else:
            gross_loss_sum += net

    total_net_pnl = net_realized_cycle_pnl + crisis_unwind_pnl + open_end_pnl
    pf = (gross_win_sum / abs(gross_loss_sum)) if gross_loss_sum < 0.0 else (99.99 if gross_win_sum > 0.0 else 0.0)
    calmar = (total_net_pnl / max_drawdown) if max_drawdown > 0.0 else 0.0
    avg_dur_min = (cycle_dur_sum_min / completed_cycles) if completed_cycles > 0 else 0.0

    # Budget breach check for historical fixed ablation
    hist_max_side_eff_lev = max_gross_exposure / max(float(config.pair_budget_vst), 1e-9)

    return {
        "available": True,
        "venue_id": config.venue_id,
        "spread_bps": spread_bps,
        "bars": int(n - start_bar),
        "net_realized_pnl": round(net_realized_cycle_pnl, 2),
        "crisis_unwind_pnl": round(crisis_unwind_pnl, 2),
        "open_end_pnl": round(open_end_pnl, 2),
        "open_or_crisis_unwind_pnl": round(crisis_unwind_pnl + open_end_pnl, 2),
        "total_net_pnl": round(total_net_pnl, 2),
        "gross_pnl": round(gross_pnl_total, 2),
        "fees": round(fees_total, 2),
        "funding": round(funding_cost_total, 2),
        "profit_factor": round(pf, 3),
        "max_drawdown_vst": round(max_drawdown, 2),
        "calmar": round(calmar, 3),
        "max_gross_exposure_usd": round(max_gross_exposure, 2),
        "max_abs_net_exposure_usd": round(max_abs_net_exposure, 2),
        "max_gross_eff_lev_vs_budget": round(hist_max_side_eff_lev, 2),
        "completed_cycles": int(completed_cycles),
        "avg_cycle_duration_min": round(avg_dur_min, 1),
        "reserve_accumulated_vst": round(reserve_balance, 2),
        "recenter_count": int(recenter_count),
        "crisis_handover_count": int(crisis_count),
        "crisis_dd_triggers": int(crisis_dd_triggers),
        "crisis_l15_triggers": int(crisis_l15_triggers),
        "budget_blocks": int(budget_blocks),
        "trend_gate_blocks": int(trend_gate_blocks),
        "reconciliation_check_pnl_diff": round(total_net_pnl - (gross_pnl_total - fees_total - funding_cost_total), 6),
    }
