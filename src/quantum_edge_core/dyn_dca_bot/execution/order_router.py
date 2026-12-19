"""Route all DynDCA orders through the canonical execution bridge."""
from quantum_edge_core.contracts.lean import OrderResult, TradeDecision
from quantum_edge_core.execution.harness_bridge import HarnessBridge


class OrderRouter:
    def __init__(self, bridge: HarnessBridge) -> None:
        self.bridge = bridge

    def submit(self, decision: TradeDecision, *, price: float, positions: list[dict],
               orders: list[dict], level_limit: int | None = None,
               immediate_or_cancel: bool = False,
               allow_concurrent_dca_grid: bool = False,
               protective_close: bool = False) -> OrderResult:
        return self.bridge.submit_decision(
            decision, price, open_positions_count=len(positions),
            open_positions=positions, open_orders=orders, dca_level_limit=level_limit,
            immediate_or_cancel=immediate_or_cancel,
            allow_concurrent_dca_grid=allow_concurrent_dca_grid,
            protective_close=protective_close,
        )
