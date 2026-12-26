"""Decimal-safe math model for dynamic sizing, algebraic Maker TP, budget, and Hedge Mode reconciliation."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Iterable, Literal, Mapping, Sequence


Side = Literal["LONG", "SHORT"]


def _d(value: Decimal | float | int | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def floor_to_step(value: Decimal | float | int | str, step: Decimal | float | int | str) -> Decimal:
    """Floor a non-negative quantity/value to an exact exchange step."""
    v = _d(value)
    s = _d(step)
    if s <= 0:
        raise ValueError(f"step must be positive, got {s}")
    if v <= 0:
        return Decimal("0")
    units = (v / s).to_integral_value(rounding=ROUND_FLOOR)
    return units * s


def quantize_price_ceil(price: Decimal | float | int | str, tick_size: Decimal | float | str) -> Decimal:
    p = _d(price)
    t = _d(tick_size)
    if t <= 0:
        raise ValueError(f"tick_size must be positive, got {t}")
    units = (p / t).to_integral_value(rounding=ROUND_CEILING)
    return units * t


def quantize_price_floor(price: Decimal | float | int | str, tick_size: Decimal | float | str) -> Decimal:
    p = _d(price)
    t = _d(tick_size)
    if t <= 0:
        raise ValueError(f"tick_size must be positive, got {t}")
    units = (p / t).to_integral_value(rounding=ROUND_FLOOR)
    return units * t


def slot_qty_xrp(
    price: Decimal | float | int | str,
    *,
    slot_notional_usd: Decimal | float | int | str = Decimal("300.0"),
    qty_step: Decimal | float | int | str = Decimal("1"),
    fixed_slot_qty_xrp: Decimal | float | int | str | None = None,
) -> Decimal:
    """Compute exact Decimal XRP slot quantity using Option A dynamic $300 notional (or fixed override)."""
    step = _d(qty_step)
    if step <= 0:
        raise ValueError(f"qty_step must be positive, got {step}")
    if fixed_slot_qty_xrp is not None:
        fq = floor_to_step(fixed_slot_qty_xrp, step)
        return max(step, fq)
    px = _d(price)
    if px <= 0:
        raise ValueError(f"price must be positive, got {px}")
    notional = _d(slot_notional_usd)
    if notional <= 0:
        raise ValueError(f"slot_notional_usd must be positive, got {notional}")
    raw = notional / px
    q = floor_to_step(raw, step)
    return max(step, q)


def validate_margin_budget(
    price: Decimal | float,
    slot_qty: Decimal | float,
    active_long_slots: int,
    active_short_slots: int,
    *,
    leverage: float = 50.0,
    pair_budget_vst: float = 1000.0,
    max_effective_leverage_side: float = 5.0,
    exchange_margin_required: float | None = None,
    max_margin_budget_frac: float = 0.35,
    unrealized_drawdown: float = 0.0,
    max_pair_drawdown_vst: float = 300.0,
) -> dict[str, Any]:
    """Validate strategy margin/leverage exposure against the isolated pair budget."""
    px = float(price)
    qty = float(slot_qty)
    lev = max(1.0, float(leverage))
    budget = float(pair_budget_vst)
    long_notional = max(0, int(active_long_slots)) * qty * px
    short_notional = max(0, int(active_short_slots)) * qty * px
    net_notional = long_notional - short_notional
    gross_notional = long_notional + short_notional
    side_max_notional = max(long_notional, short_notional)
    effective_leverage_side = (side_max_notional / budget) if budget > 0 else float("inf")
    indicative_margin_side = side_max_notional / lev
    indicative_margin_gross = gross_notional / lev
    req_margin = float(exchange_margin_required) if exchange_margin_required is not None else indicative_margin_gross

    blocking_reason: str | None = None
    if effective_leverage_side > float(max_effective_leverage_side) + 1e-12:
        blocking_reason = (
            f"EFFECTIVE_LEVERAGE_SIDE_EXCEEDED({effective_leverage_side:.2f}x>{max_effective_leverage_side:.2f}x)"
        )
    elif req_margin > float(max_margin_budget_frac) * budget + 1e-12:
        blocking_reason = (
            f"REQUIRED_MARGIN_EXCEEDS_CAP({req_margin:.2f}>{max_margin_budget_frac * budget:.2f})"
        )
    elif float(unrealized_drawdown) <= -abs(float(max_pair_drawdown_vst)):
        blocking_reason = (
            f"MAX_PAIR_DRAWDOWN_BREACHED({unrealized_drawdown:.2f}<=-{abs(max_pair_drawdown_vst):.2f})"
        )

    return {
        "long_notional": round(long_notional, 6),
        "short_notional": round(short_notional, 6),
        "net_notional": round(net_notional, 6),
        "gross_notional": round(gross_notional, 6),
        "effective_leverage_side": round(effective_leverage_side, 6),
        "indicative_margin_side": round(indicative_margin_side, 6),
        "indicative_margin_gross": round(indicative_margin_gross, 6),
        "exchange_margin_required": round(req_margin, 6),
        "pair_budget_vst": round(budget, 6),
        "within_cap": blocking_reason is None,
        "blocking_reason": blocking_reason,
    }


def compute_net_pnl_usd(
    side: Side,
    qty: Decimal | float | str,
    entry_price: Decimal | float | str,
    exit_price: Decimal | float | str,
    *,
    entry_fee_rate: Decimal | float | str = Decimal("0.0002"),
    exit_fee_rate: Decimal | float | str = Decimal("0.0002"),
    funding_cost: Decimal | float | str = Decimal("0"),
) -> Decimal:
    """Exact Decimal realized net PnL (signed funding_cost: positive=paid, negative=received)."""
    q = _d(qty)
    pe = _d(entry_price)
    px = _d(exit_price)
    fe = _d(entry_fee_rate)
    fx = _d(exit_fee_rate)
    fc = _d(funding_cost)
    side_u = side.upper()
    if side_u == "LONG":
        gross = q * (px - pe)
    elif side_u == "SHORT":
        gross = q * (pe - px)
    else:
        raise ValueError(f"Unsupported side: {side!r}")
    fees = q * pe * fe + q * px * fx
    return gross - fees - fc


def compute_min_exit_price_for_net_profit(
    side: Side,
    qty: Decimal | float | str,
    entry_price: Decimal | float | str,
    *,
    target_net_profit_usd: Decimal | float | str = Decimal("1.00"),
    entry_fee_rate: Decimal | float | str = Decimal("0.0002"),
    exit_fee_rate: Decimal | float | str = Decimal("0.0002"),
    funding_cost: Decimal | float | str = Decimal("0"),
    tick_size: Decimal | float | str = Decimal("0.0001"),
) -> Decimal:
    """Algebraic minimum exit price quantized strictly in profit-preserving direction.

    LONG uses ROUND_CEILING, SHORT uses ROUND_FLOOR so realized net PnL >= target_net_profit_usd.
    """
    q = _d(qty)
    pe = _d(entry_price)
    target = _d(target_net_profit_usd)
    fe = _d(entry_fee_rate)
    fx = _d(exit_fee_rate)
    fc = _d(funding_cost)
    if q <= 0 or pe <= 0:
        raise ValueError("qty and entry_price must be positive")
    side_u = side.upper()
    if side_u == "LONG":
        denom = q * (Decimal("1") - fx)
        if denom <= 0:
            raise ValueError("exit_fee_rate >= 1 is invalid")
        raw = (target + q * pe * (Decimal("1") + fe) + fc) / denom
        return quantize_price_ceil(raw, tick_size)
    if side_u == "SHORT":
        denom = q * (Decimal("1") + fx)
        raw = (q * pe * (Decimal("1") - fe) - target - fc) / denom
        if raw <= 0:
            raise ValueError("Computed SHORT exit price is non-positive")
        return quantize_price_floor(raw, tick_size)
    raise ValueError(f"Unsupported side: {side!r}")


def compute_slot_tp_price(
    side: Side,
    qty: Decimal | float | str,
    entry_price: Decimal | float | str,
    grid_step_abs: Decimal | float | str,
    *,
    target_net_profit_usd: Decimal | float | str = Decimal("1.00"),
    entry_fee_rate: Decimal | float | str = Decimal("0.0002"),
    exit_fee_rate: Decimal | float | str = Decimal("0.0002"),
    funding_cost: Decimal | float | str = Decimal("0"),
    tick_size: Decimal | float | str = Decimal("0.0001"),
    couple_tp_to_grid_step: bool = True,
) -> Decimal:
    """Compute final slot Maker TP price (optionally coupled to >= 1 grid step)."""
    pe = _d(entry_price)
    px_min = compute_min_exit_price_for_net_profit(
        side,
        qty,
        pe,
        target_net_profit_usd=target_net_profit_usd,
        entry_fee_rate=entry_fee_rate,
        exit_fee_rate=exit_fee_rate,
        funding_cost=funding_cost,
        tick_size=tick_size,
    )
    if not couple_tp_to_grid_step:
        return px_min
    step_abs = max(Decimal("0"), _d(grid_step_abs))
    side_u = side.upper()
    if side_u == "LONG":
        step_tp = quantize_price_ceil(pe + step_abs, tick_size)
        return max(px_min, step_tp)
    step_tp = quantize_price_floor(pe - step_abs, tick_size)
    return min(px_min, step_tp)


def build_exposure_verification_table(
    prices: Sequence[float] = (0.50, 0.80, 1.00, 1.50, 2.00, 3.00),
    *,
    slot_notional_usd: float = 300.0,
    fixed_slot_qty_xrp: float = 1500.0,
    slots_per_side: int = 15,
    pair_budget_vst: float = 1000.0,
    leverage: float = 50.0,
    qty_step: Decimal = Decimal("1"),
    max_effective_leverage_side: float = 5.0,
) -> list[dict[str, Any]]:
    """Build Option A ($300 dynamic) vs Historical Fixed (1,500 XRP) exposure verification rows."""
    rows: list[dict[str, Any]] = []
    for p in prices:
        px = Decimal(str(p))
        q_opt = slot_qty_xrp(px, slot_notional_usd=slot_notional_usd, qty_step=qty_step)
        q_fix = slot_qty_xrp(px, fixed_slot_qty_xrp=fixed_slot_qty_xrp, qty_step=qty_step)
        side_notional_opt = float(q_opt * px * slots_per_side)
        side_notional_fix = float(q_fix * px * slots_per_side)
        opt_eff_lev = side_notional_opt / pair_budget_vst
        fix_eff_lev = side_notional_fix / pair_budget_vst
        rows.append(
            {
                "price_usd": float(px),
                "opt_a_slot_qty": int(q_opt),
                "opt_a_slot_notional": round(float(q_opt * px), 2),
                "opt_a_side_notional_15": round(side_notional_opt, 2),
                "opt_a_gross_notional_30": round(side_notional_opt * 2.0, 2),
                "opt_a_eff_lev_side": round(opt_eff_lev, 2),
                "opt_a_ind_margin_gross_50x": round(side_notional_opt * 2.0 / leverage, 2),
                "opt_a_within_cap": opt_eff_lev <= max_effective_leverage_side + 1e-12,
                "hist_slot_qty": int(q_fix),
                "hist_side_notional_15": round(side_notional_fix, 2),
                "hist_gross_notional_30": round(side_notional_fix * 2.0, 2),
                "hist_eff_lev_side": round(fix_eff_lev, 2),
                "hist_ind_margin_gross_50x": round(side_notional_fix * 2.0 / leverage, 2),
                "hist_within_cap": fix_eff_lev <= max_effective_leverage_side + 1e-12,
            }
        )
    return rows


def reconcile_virtual_slots_to_exchange(
    slots: Iterable[Any],
    exchange_long_qty: float,
    exchange_short_qty: float,
    *,
    exchange_long_avg: float = 0.0,
    exchange_short_avg: float = 0.0,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify BingX Hedge Mode aggregate position invariant against 30 independent virtual slots."""
    long_qty = 0.0
    short_qty = 0.0
    long_val = 0.0
    short_val = 0.0

    for slot in slots:
        state_val = slot.state.value if hasattr(slot.state, "value") else str(slot.state)
        if state_val not in ("PARTIALLY_FILLED", "OPEN", "EXIT_PENDING", "FROZEN"):
            continue
        open_q = max(0.0, float(slot.filled_qty) - float(slot.exit_filled_qty))
        if open_q <= 0.0:
            continue
        side_u = str(slot.side).upper()
        if side_u == "LONG":
            long_qty += open_q
            long_val += open_q * float(slot.avg_entry_price)
        elif side_u == "SHORT":
            short_qty += open_q
            short_val += open_q * float(slot.avg_entry_price)

    avg_entry_long = (long_val / long_qty) if long_qty > 0 else 0.0
    avg_entry_short = (short_val / short_qty) if short_qty > 0 else 0.0
    long_diff = long_qty - float(exchange_long_qty)
    short_diff = short_qty - float(exchange_short_qty)
    errors: list[str] = []
    if abs(long_diff) > tol:
        errors.append(f"LONG_QTY_MISMATCH(virtual={long_qty:.6f},exchange={float(exchange_long_qty):.6f})")
    if abs(short_diff) > tol:
        errors.append(f"SHORT_QTY_MISMATCH(virtual={short_qty:.6f},exchange={float(exchange_short_qty):.6f})")

    return {
        "ok": not errors,
        "net_long_qty": round(long_qty, 8),
        "net_short_qty": round(short_qty, 8),
        "net_inventory_qty": round(long_qty - short_qty, 8),
        "avg_entry_long": round(avg_entry_long, 8),
        "avg_entry_short": round(avg_entry_short, 8),
        "exchange_long_avg": round(float(exchange_long_avg), 8),
        "exchange_short_avg": round(float(exchange_short_avg), 8),
        "long_diff": round(long_diff, 8),
        "short_diff": round(short_diff, 8),
        "errors": errors,
    }
