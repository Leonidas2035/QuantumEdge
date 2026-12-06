import structlog
from typing import List, Dict, Any, Optional
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from quantum_edge_core.dyn_dca_bot.strategy.volatility_oracle import OracleState, MarketRegime

logger = structlog.get_logger(__name__)

class DCAEngine:
    def __init__(self, grid_spacing_pct: float, gamma: float, magnet_tolerance_pct: float = 0.1,
                 tick_size: float = 0.0001):
        self.grid_spacing_pct = grid_spacing_pct
        self.gamma = gamma
        self.magnet_tolerance_pct = magnet_tolerance_pct
        self.tick_size = tick_size

    def spacing_bps(self, level: int, multiplier: float = 1, yang_zhang_bps: float = 0) -> float:
        return max(self.grid_spacing_pct * 100, 1.35 * yang_zhang_bps) * multiplier * self.gamma ** level

    def magnet_price(self, math_price: float, walls: Dict[str, List[Dict[str, Any]]], side: str) -> float:
        tick = Decimal(str(self.tick_size))
        buy = side == "buy"
        price = Decimal(str(math_price))
        for wall in walls.get("bid_walls" if buy else "ask_walls", []):
            wall_price = Decimal(str(wall["price"]))
            if abs(price - wall_price) / price * 100 <= self.magnet_tolerance_pct:
                price = wall_price + tick if buy else wall_price - tick
                break
        rounding = ROUND_FLOOR if buy else ROUND_CEILING
        return float((price / tick).to_integral_value(rounding=rounding) * tick)

    def calculate_next_order(
        self, 
        current_price: float, 
        average_entry: float, 
        step_index: int, 
        oracle_state: OracleState,
        walls: Dict[str, List[Dict[str, Any]]],
        side: str = "buy"
    ) -> Optional[float]:
        """
        Розраховує ідеальну ціну для наступного усереднення з урахуванням L2 плит.
        """
        # Якщо на ринку FLASH_CRASH, блокуємо ордер до заспокоєння ринку
        if oracle_state.regime == MarketRegime.FLASH_CRASH:
            logger.warning("Flash Crash detected! Delaying grid placement.")
            return None
            
        expanded_step_pct = self.spacing_bps(step_index, oracle_state.multiplier) / 100
        
        if side == "buy":
            math_price = average_entry * (1 - (expanded_step_pct / 100.0))
        else:
            math_price = average_entry * (1 + (expanded_step_pct / 100.0))

        return self.magnet_price(math_price, walls, side)
