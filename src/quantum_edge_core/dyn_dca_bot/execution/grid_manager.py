"""Directional profit targets and net basket trailing rules."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from math import isfinite

from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig


class GridManager:
    def __init__(self, config: DynDCAConfig) -> None:
        self.config = config

    def take_profit_price(self, average_entry: float, side: str, tick_size: float) -> float:
        offset = self.config.total_tp_pct / 100
        if side not in ("LONG", "SHORT") or not all(
            isfinite(value) and value > 0 for value in (offset, average_entry, tick_size)
        ):
            raise ValueError("Invalid take-profit inputs")
        sign = 1 if side == "LONG" else -1
        tick = Decimal(str(tick_size))
        rate = (Decimal(str(self.config.base_profit_pct)) + Decimal(str(self.config.funding_comp_pct))) / 100
        raw = Decimal(str(average_entry)) * (1 + sign * rate)
        rounding = ROUND_CEILING if side == "LONG" else ROUND_FLOOR
        target = float((raw / tick).to_integral_value(rounding=rounding) * tick)
        if target <= 0 or sign * (target - average_entry) <= 0:
            raise ValueError("NO_LOSS_TP_VIOLATION")
        return target

    def trailing_take_profit(
        self, net_pnl: float, leg_net_pnl: float, peak: float | None,
    ) -> tuple[float | None, bool]:
        if net_pnl >= self.config.target_net_tp_vst and leg_net_pnl >= 0:
            peak = max(peak if peak is not None else net_pnl, net_pnl)
        close = (
            peak is not None and net_pnl >= self.config.target_net_tp_vst
            and leg_net_pnl >= 0 and peak - net_pnl >= self.config.trailing_pullback_vst
        )
        return peak, close
