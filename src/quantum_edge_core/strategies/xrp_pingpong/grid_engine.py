"""Causal closed-candle Daily ATR grid engine and safe auto-recentering protocol."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Sequence

import numpy as np

from .config import XrpPingPongConfig
from .math_model import quantize_price_ceil, quantize_price_floor, slot_qty_xrp


DAY_MS = 86_400_000
HOUR4_MS = 4 * 3_600_000


def _compute_ema_series(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (float(max(1, period)) + 1.0)
    cur = float(values[0])
    out[0] = cur
    for i in range(1, n):
        cur = cur + alpha * (float(values[i]) - cur)
        out[i] = cur
    return out


def _compute_wilder_atr_series(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return atr
    prev_c = np.empty_like(close)
    prev_c[0] = close[0]
    prev_c[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    p = max(1, int(period))
    if n >= p:
        cur = float(np.mean(tr[:p]))
        atr[p - 1] = cur
        alpha = 1.0 / float(p)
        for i in range(p, n):
            cur = cur + alpha * (float(tr[i]) - cur)
            atr[i] = cur
    return atr


def precompute_closed_htf_regime_arrays(
    xrp_4h_ts_open_ms: np.ndarray,
    xrp_4h_high: np.ndarray,
    xrp_4h_low: np.ndarray,
    xrp_4h_close: np.ndarray,
    *,
    btc_4h_ts_open_ms: np.ndarray | None = None,
    btc_4h_high: np.ndarray | None = None,
    btc_4h_low: np.ndarray | None = None,
    btc_4h_close: np.ndarray | None = None,
    ema_fast: int = 8,
    ema_slow: int = 21,
    atr_period: int = 14,
    k_trend: float = 1.0,
    btc_breakout_k: float = 1.5,
    bar_duration_ms: int = HOUR4_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly causal `(close_ts_ms, regime_code)` arrays (`1=TREND_UP, -1=TREND_DOWN, 0=RANGE`).

    Only CLOSED 4h bars (`ts_open + bar_duration_ms <= t0`) are ever visible at `t0`.
    """
    ts = np.asarray(xrp_4h_ts_open_ms, dtype=np.int64)
    h = np.asarray(xrp_4h_high, dtype=np.float64)
    l = np.asarray(xrp_4h_low, dtype=np.float64)
    c = np.asarray(xrp_4h_close, dtype=np.float64)
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)

    close_ts = ts + int(bar_duration_ms)
    ef = _compute_ema_series(c, ema_fast)
    es = _compute_ema_series(c, ema_slow)
    atr = _compute_wilder_atr_series(h, l, c, atr_period)
    ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret[1:] = c[1:] - c[:-1]

    has_btc = (
        btc_4h_ts_open_ms is not None
        and btc_4h_high is not None
        and btc_4h_low is not None
        and btc_4h_close is not None
        and len(btc_4h_ts_open_ms) > 1
    )
    if has_btc:
        b_close_ts = np.asarray(btc_4h_ts_open_ms, dtype=np.int64) + int(bar_duration_ms)
        b_h = np.asarray(btc_4h_high, dtype=np.float64)
        b_l = np.asarray(btc_4h_low, dtype=np.float64)
        b_c = np.asarray(btc_4h_close, dtype=np.float64)
        b_atr = _compute_wilder_atr_series(b_h, b_l, b_c, atr_period)
        b_ret = np.zeros(len(b_c), dtype=np.float64)
        b_ret[1:] = b_c[1:] - b_c[:-1]
    else:
        b_close_ts = np.zeros(0, dtype=np.int64)
        b_atr = np.zeros(0, dtype=np.float64)
        b_ret = np.zeros(0, dtype=np.float64)

    reg = np.zeros(n, dtype=np.int8)
    warmup = max(int(ema_slow), int(atr_period))
    b_idx = -1
    b_len = len(b_close_ts)
    for i in range(n):
        t_cl = int(close_ts[i])
        while b_idx + 1 < b_len and int(b_close_ts[b_idx + 1]) <= t_cl:
            b_idx += 1
        if i < warmup or atr[i] <= 0.0:
            continue
        x_up = ef[i] > es[i] and ret[i] > (float(k_trend) * atr[i])
        x_dn = ef[i] < es[i] and ret[i] < (-float(k_trend) * atr[i])
        btc_up = False
        btc_dn = False
        if b_idx >= atr_period and b_atr[b_idx] > 0.0:
            btc_up = b_ret[b_idx] > (float(btc_breakout_k) * b_atr[b_idx]) and ret[i] > 0.0
            btc_dn = b_ret[b_idx] < (-float(btc_breakout_k) * b_atr[b_idx]) and ret[i] < 0.0
        if x_up or btc_up:
            reg[i] = 1
        elif x_dn or btc_dn:
            reg[i] = -1
    return close_ts, reg


def compute_closed_htf_regime(
    xrp_4h_ts_open_ms: Sequence[int] | np.ndarray,
    xrp_4h_high: Sequence[float] | np.ndarray,
    xrp_4h_low: Sequence[float] | np.ndarray,
    xrp_4h_close: Sequence[float] | np.ndarray,
    *,
    as_of_ts_ms: int,
    btc_4h_ts_open_ms: Sequence[int] | np.ndarray | None = None,
    btc_4h_high: Sequence[float] | np.ndarray | None = None,
    btc_4h_low: Sequence[float] | np.ndarray | None = None,
    btc_4h_close: Sequence[float] | np.ndarray | None = None,
    ema_fast: int = 8,
    ema_slow: int = 21,
    atr_period: int = 14,
    k_trend: float = 1.0,
    btc_breakout_k: float = 1.5,
    bar_duration_ms: int = HOUR4_MS,
) -> str:
    """Point-in-time closed-candle HTF regime: `TREND_UP`, `TREND_DOWN`, or `RANGE`."""
    ts = np.asarray(xrp_4h_ts_open_ms, dtype=np.int64)
    mask = (ts + int(bar_duration_ms)) <= int(as_of_ts_ms)
    if int(np.sum(mask)) == 0:
        return "RANGE"
    b_kw: dict[str, np.ndarray] = {}
    if btc_4h_ts_open_ms is not None and btc_4h_high is not None and btc_4h_low is not None and btc_4h_close is not None:
        bts = np.asarray(btc_4h_ts_open_ms, dtype=np.int64)
        bm = (bts + int(bar_duration_ms)) <= int(as_of_ts_ms)
        if int(np.sum(bm)) > 0:
            b_kw = {
                "btc_4h_ts_open_ms": bts[bm],
                "btc_4h_high": np.asarray(btc_4h_high, dtype=np.float64)[bm],
                "btc_4h_low": np.asarray(btc_4h_low, dtype=np.float64)[bm],
                "btc_4h_close": np.asarray(btc_4h_close, dtype=np.float64)[bm],
            }
    _, reg = precompute_closed_htf_regime_arrays(
        ts[mask],
        np.asarray(xrp_4h_high, dtype=np.float64)[mask],
        np.asarray(xrp_4h_low, dtype=np.float64)[mask],
        np.asarray(xrp_4h_close, dtype=np.float64)[mask],
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        atr_period=atr_period,
        k_trend=k_trend,
        btc_breakout_k=btc_breakout_k,
        bar_duration_ms=bar_duration_ms,
        **b_kw,
    )
    code = int(reg[-1]) if len(reg) > 0 else 0
    return "TREND_UP" if code == 1 else ("TREND_DOWN" if code == -1 else "RANGE")


@dataclass(frozen=True)
class DailyAtrSnapshot:
    """Strict closed-candle Daily ATR snapshot."""

    as_of_ts_ms: int
    last_closed_bar_open_ms: int
    last_closed_bar_close_ms: int
    atr_period: int
    closed_bars_used: int
    daily_atr: float
    valid: bool


@dataclass(frozen=True)
class GridLevel:
    slot_id: str
    side: str
    level_index: int
    entry_price: Decimal
    qty: Decimal


@dataclass(frozen=True)
class GridSnapshot:
    """Full 15L + 15S bilateral quantized Daily-ATR grid."""

    as_of_ts_ms: int
    center_price: Decimal
    daily_atr: float
    atr_1d_bps: float
    step_bps: float
    step_abs: Decimal
    long_levels: tuple[GridLevel, ...]
    short_levels: tuple[GridLevel, ...]
    long_15_price: Decimal
    short_15_price: Decimal


def compute_closed_daily_atr(
    daily_ts_open_ms: Sequence[int] | np.ndarray,
    daily_high: Sequence[float] | np.ndarray,
    daily_low: Sequence[float] | np.ndarray,
    daily_close: Sequence[float] | np.ndarray,
    *,
    as_of_ts_ms: int,
    atr_period: int = 14,
    bar_duration_ms: int = DAY_MS,
) -> DailyAtrSnapshot:
    """Compute Wilder ATR strictly from CLOSED Daily candles (`ts_open + bar_duration_ms <= as_of_ts_ms`)."""
    ts = np.asarray(daily_ts_open_ms, dtype=np.int64)
    high = np.asarray(daily_high, dtype=np.float64)
    low = np.asarray(daily_low, dtype=np.float64)
    close = np.asarray(daily_close, dtype=np.float64)

    closed_mask = (ts + int(bar_duration_ms)) <= int(as_of_ts_ms)
    n_closed = int(np.sum(closed_mask))
    if n_closed < max(2, int(atr_period)):
        last_open = int(ts[closed_mask][-1]) if n_closed > 0 else 0
        return DailyAtrSnapshot(
            as_of_ts_ms=int(as_of_ts_ms),
            last_closed_bar_open_ms=last_open,
            last_closed_bar_close_ms=last_open + int(bar_duration_ms) if last_open else 0,
            atr_period=int(atr_period),
            closed_bars_used=n_closed,
            daily_atr=0.0,
            valid=False,
        )

    h = high[closed_mask]
    l = low[closed_mask]
    c = close[closed_mask]
    t = ts[closed_mask]

    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

    p = int(atr_period)
    atr = float(np.mean(tr[:p]))
    alpha = 1.0 / float(p)
    for val in tr[p:]:
        atr = atr + alpha * (float(val) - atr)

    last_open = int(t[-1])
    return DailyAtrSnapshot(
        as_of_ts_ms=int(as_of_ts_ms),
        last_closed_bar_open_ms=last_open,
        last_closed_bar_close_ms=last_open + int(bar_duration_ms),
        atr_period=p,
        closed_bars_used=n_closed,
        daily_atr=float(atr),
        valid=bool(np.isfinite(atr) and atr > 0.0),
    )


def precompute_closed_daily_atr_arrays(
    daily_ts_open_ms: np.ndarray,
    daily_high: np.ndarray,
    daily_low: np.ndarray,
    daily_close: np.ndarray,
    *,
    atr_period: int = 14,
    bar_duration_ms: int = DAY_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(daily_close_ts_ms, wilder_atr_at_close)` strictly causal for fast simulation lookup.

    For any timestamp `t`, `idx = searchsorted(daily_close_ts_ms, t, side='right') - 1` yields the
    exact ATR from `compute_closed_daily_atr(..., as_of_ts_ms=t)`.
    """
    ts = np.asarray(daily_ts_open_ms, dtype=np.int64)
    h = np.asarray(daily_high, dtype=np.float64)
    l = np.asarray(daily_low, dtype=np.float64)
    c = np.asarray(daily_close, dtype=np.float64)
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    close_ts = ts + int(bar_duration_ms)
    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

    p = int(atr_period)
    atr = np.zeros(n, dtype=np.float64)
    if n >= p:
        cur = float(np.mean(tr[:p]))
        atr[p - 1] = cur
        alpha = 1.0 / float(p)
        for i in range(p, n):
            cur = cur + alpha * (float(tr[i]) - cur)
            atr[i] = cur
    return close_ts, atr


def build_daily_atr_grid(
    center_price: float | Decimal,
    daily_atr: float,
    live_spread_bps: float,
    config: XrpPingPongConfig,
    *,
    as_of_ts_ms: int = 0,
) -> GridSnapshot:
    """Build quantized non-crossing 15L + 15S bilateral Daily-ATR grid."""
    center = Decimal(str(center_price))
    if center <= 0:
        raise ValueError(f"center_price must be positive, got {center_price}")
    if daily_atr <= 0:
        raise ValueError(f"daily_atr must be positive, got {daily_atr}")

    center_f = float(center)
    atr_1d_bps = (float(daily_atr) / center_f) * 10_000.0
    lower_bps = max(float(config.min_step_bps), float(config.spread_step_mult) * max(0.0, float(live_spread_bps)))
    upper_bps = max(lower_bps, float(config.max_step_bps))
    step_bps = min(upper_bps, max(lower_bps, float(config.k_step) * atr_1d_bps))
    step_rate = Decimal(str(step_bps)) / Decimal("10000")
    step_abs = quantize_price_ceil(center * step_rate, config.tick_size)
    geo = Decimal(str(config.grid_geo_growth))

    long_levels: list[GridLevel] = []
    seen_long: set[Decimal] = set()
    cum_long_rate = Decimal("0")
    for i in range(1, config.long_slot_count + 1):
        cum_long_rate += step_rate * (geo ** (i - 1))
        raw_px = center * (Decimal("1") - cum_long_rate)
        if raw_px <= config.tick_size:
            break
        px = quantize_price_floor(raw_px, config.tick_size)
        if px >= center or px in seen_long:
            continue
        seen_long.add(px)
        q = slot_qty_xrp(
            px,
            slot_notional_usd=config.slot_notional_usd,
            qty_step=config.qty_step,
            fixed_slot_qty_xrp=config.fixed_slot_qty_xrp,
        )
        long_levels.append(
            GridLevel(
                slot_id=f"XRP-LONG-{i:02d}",
                side="LONG",
                level_index=i,
                entry_price=px,
                qty=q,
            )
        )

    short_levels: list[GridLevel] = []
    seen_short: set[Decimal] = set()
    cum_short_rate = Decimal("0")
    for i in range(1, config.short_slot_count + 1):
        cum_short_rate += step_rate * (geo ** (i - 1))
        raw_px = center * (Decimal("1") + cum_short_rate)
        px = quantize_price_ceil(raw_px, config.tick_size)
        if px <= center or px in seen_short:
            continue
        seen_short.add(px)
        q = slot_qty_xrp(
            px,
            slot_notional_usd=config.slot_notional_usd,
            qty_step=config.qty_step,
            fixed_slot_qty_xrp=config.fixed_slot_qty_xrp,
        )
        short_levels.append(
            GridLevel(
                slot_id=f"XRP-SHORT-{i:02d}",
                side="SHORT",
                level_index=i,
                entry_price=px,
                qty=q,
            )
        )

    if not long_levels or not short_levels:
        raise ValueError("Grid quantization yielded empty side levels")
    if max(lvl.entry_price for lvl in long_levels) >= min(lvl.entry_price for lvl in short_levels):
        raise ValueError("Grid levels crossed after quantization")

    return GridSnapshot(
        as_of_ts_ms=int(as_of_ts_ms),
        center_price=center,
        daily_atr=float(daily_atr),
        atr_1d_bps=float(atr_1d_bps),
        step_bps=float(step_bps),
        step_abs=step_abs,
        long_levels=tuple(long_levels),
        short_levels=tuple(short_levels),
        long_15_price=long_levels[-1].entry_price,
        short_15_price=short_levels[-1].entry_price,
    )


def should_recenter(
    current_price: float,
    grid: GridSnapshot,
    *,
    now_ts_sec: float,
    last_recenter_ts_sec: float,
    crisis_frozen: bool,
    config: XrpPingPongConfig,
) -> bool:
    """True when price drifted >= k_recenter * Daily ATR, cooldown elapsed, and NOT crisis-frozen."""
    if crisis_frozen or grid.daily_atr <= 0.0:
        return False
    if (float(now_ts_sec) - float(last_recenter_ts_sec)) < float(config.recenter_cooldown_sec):
        return False
    return abs(float(current_price) - float(grid.center_price)) >= (float(grid.daily_atr) * float(config.k_recenter))


def apply_safe_recenter(
    slot_manager: object,
    new_grid: GridSnapshot,
    *,
    max_concurrent_open_per_side: int = 15,
    can_place_fn: Callable[[GridLevel], bool] | None = None,
) -> dict[str, int]:
    """Safely apply a new grid: preserve OPEN/PARTIALLY_FILLED/EXIT_PENDING slots untouched!

    Cancels only eligible unfilled ORDER_PENDING/READY slots and re-arms idle slots up to cap.
    """
    from .slot_fsm import SlotState

    level_map: dict[str, GridLevel] = {lvl.slot_id: lvl for lvl in (*new_grid.long_levels, *new_grid.short_levels)}
    preserved_open = 0
    cancelled_pending = 0
    rearmed = 0

    open_counts = {"LONG": 0, "SHORT": 0}
    for slot in slot_manager.slots.values():  # type: ignore[attr-defined]
        if slot.state in (SlotState.PARTIALLY_FILLED, SlotState.OPEN, SlotState.EXIT_PENDING):
            open_counts[slot.side] = open_counts.get(slot.side, 0) + 1
            preserved_open += 1

    for slot in slot_manager.slots.values():  # type: ignore[attr-defined]
        if slot.state in (SlotState.PARTIALLY_FILLED, SlotState.OPEN, SlotState.EXIT_PENDING, SlotState.FROZEN, SlotState.DISABLED, SlotState.ERROR):
            continue
        if slot.state == SlotState.ORDER_PENDING:
            slot_manager.cancel_pending_entry(slot.slot_id, reason="SAFE_RECENTER")  # type: ignore[attr-defined]
            cancelled_pending += 1
        lvl = level_map.get(slot.slot_id)
        if lvl is None:
            continue
        if open_counts.get(lvl.side, 0) >= max_concurrent_open_per_side:
            continue
        if can_place_fn is not None and not can_place_fn(lvl):
            continue
        slot_manager.assign_level(slot.slot_id, entry_price=lvl.entry_price, target_qty=lvl.qty)  # type: ignore[attr-defined]
        rearmed += 1

    return {
        "preserved_open": preserved_open,
        "cancelled_pending": cancelled_pending,
        "rearmed": rearmed,
    }
