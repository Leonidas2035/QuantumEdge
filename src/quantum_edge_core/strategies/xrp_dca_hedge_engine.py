"""XRP DCA and hedge decisions with durable basket state."""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from quantum_edge_core.orchestrator.regime_director import RegimeDirectiveV1
from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
from quantum_edge_core.dyn_dca_bot.execution.grid_manager import GridManager
from quantum_edge_core.dyn_dca_bot.strategy.dca_engine import DCAEngine
from quantum_edge_core.execution.venue_profile import build_venue_profile

Side = Literal['LONG', 'SHORT']


@dataclass(slots=True)
class BasketState:
    basket_side: Side | None = None
    dca_levels_filled: int = 0
    basket_qty: float = 0.0
    basket_avg_entry: float = 0.0
    basket_margin_used: float = 0.0
    hedge_active: bool = False
    hedge_side: Side | None = None
    hedge_qty: float = 0.0
    hedge_entry: float = 0.0
    hedge_margin_used: float = 0.0
    realized_cycle_pnl_vst: float = 0.0
    last_entry: float = 0.0
    trailing_peak_vst: float | None = None
    entry_costs_vst: float = 0.0
    hedge_entry_costs_vst: float = 0.0
    pending: dict | None = None
    last_absorption_id: str | None = None


@dataclass(frozen=True, slots=True)
class TradeProposal:
    action: str
    reason: str
    side: Side | None = None
    margin_vst: float = 0.0
    qty: float = 0.0
    grid_step_bps: float = 0.0


class XrpDcaHedgePlanner:
    """Proposes trades and records confirmed fills supplied by the session."""
    def __init__(self, state_path: Path | str, *, capital_budget_vst: float = 1000.0,
                 leverage: int = 20, base_margin_vst: float = 120.0,
                 target_net_tp_vst: float = 12.0, trailing_pullback_vst: float = 3.0,
                 base_step_bps: float = 45.0, max_allowed_spread_bps: float = 12.0,
                 hurst_entry_max: float = 0.52,
                 config: DynDCAConfig | None = None) -> None:
        self.config = config or DynDCAConfig(
            capital_budget_vst=capital_budget_vst, leverage=leverage, base_margin_vst=base_margin_vst,
            target_net_tp_vst=target_net_tp_vst, trailing_pullback_vst=trailing_pullback_vst,
            grid_spacing_pct=base_step_bps / 100, max_allowed_spread_bps=max_allowed_spread_bps,
            hurst_entry_max=hurst_entry_max,
        )
        capital_budget_vst = self.config.capital_budget_vst
        leverage = self.config.leverage
        base_margin_vst = self.config.base_margin_vst
        target_net_tp_vst = self.config.target_net_tp_vst
        trailing_pullback_vst = self.config.trailing_pullback_vst
        base_step_bps = self.config.grid_spacing_pct * 100
        max_allowed_spread_bps = self.config.max_allowed_spread_bps
        max_leverage = min(50, build_venue_profile("BINGX_VST").get_spec("XRPUSDT").max_leverage)
        if self.config.symbol != 'XRPUSDT' or not 1 <= leverage <= max_leverage or not 0 < self.config.hedge_ratio <= .6:
            raise ValueError(f'DynDCA requires XRPUSDT, leverage up to {max_leverage} and hedge ratio up to 0.60')
        if not 0 < self.config.max_spread_grid_ratio <= 1:
            raise ValueError('max_spread_grid_ratio must be in (0, 1]')
        if len(self.config.safety_margins_vst) != 3 or any(
            not math.isfinite(m) or m <= 0 for m in self.config.safety_margins_vst
        ):
            raise ValueError('Three positive safety margins are required')
        if not math.isfinite(self.config.gamma) or self.config.gamma < 1:
            raise ValueError('Gamma must be finite and at least one')
        if not math.isfinite(self.config.hurst_entry_max) or not 0.0 < self.config.hurst_entry_max < 1.0:
            raise ValueError('hurst_entry_max must be finite and in (0, 1)')
        self.grid = GridManager(self.config)
        self.dca = DCAEngine(self.config.grid_spacing_pct, self.config.gamma)
        numeric = (capital_budget_vst, base_margin_vst, target_net_tp_vst, trailing_pullback_vst, base_step_bps, max_allowed_spread_bps)
        if any(not math.isfinite(x) or x <= 0 for x in numeric) or leverage <= 0:
            raise ValueError('budget, sizing and leverage must be positive and finite')
        self.capital_budget_vst, self.leverage = capital_budget_vst, leverage
        self.base_margin_vst, self.target_net_tp_vst = base_margin_vst, target_net_tp_vst
        self.trailing_pullback_vst, self.base_step_bps = trailing_pullback_vst, base_step_bps
        self.max_allowed_spread_bps = max_allowed_spread_bps
        path = Path(state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('CREATE TABLE IF NOT EXISTS xrp_planner_state (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
        self._conn.commit()
        row = self._conn.execute('SELECT payload FROM xrp_planner_state WHERE id=1').fetchone()
        self.state = BasketState(**json.loads(row[0])) if row else BasketState()

    def save_state(self) -> None:
        self._conn.execute('INSERT INTO xrp_planner_state VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload',
                           (json.dumps(asdict(self.state)),))
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def propose(self, *, price: float, spread_bps: float, hurst: float, ofi: float,
                bullish_absorption: bool, bearish_absorption: bool, long_liq_sweep: bool = False,
                short_liq_sweep: bool = False, yang_zhang_bps: float = 0.0,
                grid_spacing_mult: float = 1.0, basket_unrealized_pnl: float = 0.0,
                hedge_unrealized_pnl: float = 0.0, est_close_fees: float = 0.0,
                hedge_close_fees: float | None = None, absorption_id: str | None = None,
                directive: RegimeDirectiveV1) -> TradeProposal:
        values = (price, spread_bps, hurst, ofi, yang_zhang_bps, grid_spacing_mult,
                  basket_unrealized_pnl, hedge_unrealized_pnl, est_close_fees)
        if any(not math.isfinite(x) for x in values) or price <= 0 or spread_bps < 0 or est_close_fees < 0:
            return TradeProposal('HOLD', 'INVALID_MARKET_DATA')
        state = self.state
        if state.pending:
            return TradeProposal('HOLD', 'ORDER_RECONCILIATION_REQUIRED')
        step = self.dca.spacing_bps(max(0, state.dca_levels_filled - 1),
            max(1.0, grid_spacing_mult) * directive.grid_spacing_mult, yang_zhang_bps)
        hedge_net = hedge_unrealized_pnl - (est_close_fees if hedge_close_fees is None else hedge_close_fees) - state.hedge_entry_costs_vst
        if state.hedge_active and hedge_net > 0:
            reverse = bullish_absorption if state.hedge_side == 'SHORT' else bearish_absorption
            if hurst < .48 or reverse or hedge_net >= 12:
                return TradeProposal('CLOSE_HEDGE', 'PROFITABLE_HEDGE_EXIT', state.hedge_side, qty=state.hedge_qty, grid_step_bps=step)
        leg_net = basket_unrealized_pnl - est_close_fees - state.entry_costs_vst
        net = leg_net + state.realized_cycle_pnl_vst
        if state.basket_side and not state.hedge_active:
            peak, close = self.grid.trailing_take_profit(net, leg_net, state.trailing_peak_vst)
            if peak != state.trailing_peak_vst:
                state.trailing_peak_vst = peak
                self.save_state()
            if close:
                return TradeProposal('CLOSE_BASKET', 'TRAILING_TAKE_PROFIT', state.basket_side, qty=state.basket_qty, grid_step_bps=step)
        if spread_bps > self.max_allowed_spread_bps or spread_bps > self.config.max_spread_grid_ratio * step:
            return TradeProposal('HOLD', 'SPREAD_TOO_WIDE', grid_step_bps=step)
        used = state.basket_margin_used + state.hedge_margin_used
        pair_cap = self.config.pair_margin_cap_vst
        margin_cap = .96 * pair_cap
        if state.basket_side and not state.hedge_active and state.dca_levels_filled >= 3 and basket_unrealized_pnl < 0 and hurst > .58:
            breakout = ofi <= -.30 if state.basket_side == 'LONG' else ofi >= .30
            if breakout:
                side: Side = 'SHORT' if state.basket_side == 'LONG' else 'LONG'
                margin = min(self.config.hedge_ratio * state.basket_qty * price / self.leverage,
                             self.config.hedge_ratio * state.basket_margin_used, margin_cap - used)
                if margin > 0:
                    qty = margin * self.leverage / price
                    return TradeProposal('OPEN_HEDGE', 'TREND_BREAKOUT', side, margin, qty, step)
                return TradeProposal('HOLD', 'HEDGE_BUDGET_EXCEEDED', grid_step_bps=step)
        if directive.regime in ('HEDGE_ONLY', 'PAUSE_VOLATILITY'):
            return TradeProposal('HOLD', 'DIRECTOR_RESTRICTS_ENTRY', grid_step_bps=step)
        if state.basket_side is None:
            if hurst >= self.config.hurst_entry_max:
                return TradeProposal('HOLD', 'HURST_ENTRY_FILTER', grid_step_bps=step)
            side = 'LONG' if bullish_absorption or long_liq_sweep else 'SHORT' if bearish_absorption or short_liq_sweep else None
            if not side or (directive.regime == 'LONG_DCA_ONLY' and side != 'LONG') or (directive.regime == 'SHORT_DCA_ONLY' and side != 'SHORT'):
                return TradeProposal('HOLD', 'NO_ALLOWED_ENTRY', grid_step_bps=step)
            margin = self.base_margin_vst
            if margin > .6 * pair_cap:
                return TradeProposal('HOLD', 'CAPITAL_BUDGET_EXCEEDED', grid_step_bps=step)
            return TradeProposal('OPEN_BASKET', 'ABSORPTION_OR_SWEEP', side, margin, margin * self.leverage / price, step)
        if hurst > .55:
            return TradeProposal('HOLD', 'DCA_FROZEN_HIGH_HURST', grid_step_bps=step)
        if state.hedge_active or state.dca_levels_filled >= min(4, directive.max_dca_levels) or hurst > self.config.hurst_entry_max:
            return TradeProposal('HOLD', 'DCA_LEVEL_OR_REGIME_LIMIT', grid_step_bps=step)
        if directive.regime == 'LONG_DCA_ONLY' and state.basket_side != 'LONG' or directive.regime == 'SHORT_DCA_ONLY' and state.basket_side != 'SHORT':
            return TradeProposal('HOLD', 'DIRECTOR_RESTRICTS_ENTRY', grid_step_bps=step)
        absorbed = bullish_absorption if state.basket_side == 'LONG' else bearish_absorption
        adverse = (state.last_entry - price) / state.last_entry * 10000 if state.last_entry > 0 and state.basket_side == 'LONG' else (price - state.last_entry) / state.last_entry * 10000 if state.last_entry > 0 else 0
        fresh = absorption_id is None or absorption_id != state.last_absorption_id
        if absorbed and fresh and adverse >= step and state.dca_levels_filled in (1, 2, 3):
            margin = self.config.safety_margins_vst[state.dca_levels_filled - 1]
            if used + margin <= margin_cap and state.basket_margin_used + margin <= .6 * pair_cap:
                return TradeProposal('ADD_DCA', 'ADVERSE_MOVE_AND_ABSORPTION', state.basket_side, margin, margin * self.leverage / price, step)
            return TradeProposal('HOLD', 'CAPITAL_BUDGET_EXCEEDED', grid_step_bps=step)
        return TradeProposal('HOLD', 'WAIT_FOR_SETUP', grid_step_bps=step)
