"""Offline XRP DCA/hedge proposal planner with durable state.

Execution is intentionally not wired: the canonical executor currently rejects
same-side DCA entries. Never use proposals as confirmed fills.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from quantum_edge_core.orchestrator.regime_director import RegimeDirectiveV1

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


@dataclass(frozen=True, slots=True)
class TradeProposal:
    action: str
    reason: str
    side: Side | None = None
    margin_vst: float = 0.0
    qty: float = 0.0
    grid_step_bps: float = 0.0


class XrpDcaHedgePlanner:
    """Produces proposals only; caller must reconcile fills and perform risk checks."""
    def __init__(self, state_path: Path | str, *, capital_budget_vst: float = 1000.0,
                 leverage: int = 20, base_margin_vst: float = 120.0,
                 target_net_tp_vst: float = 12.0, trailing_pullback_vst: float = 3.0,
                 base_step_bps: float = 45.0, max_allowed_spread_bps: float = 12.0) -> None:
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
                directive: RegimeDirectiveV1) -> TradeProposal:
        values = (price, spread_bps, hurst, ofi, yang_zhang_bps, grid_spacing_mult,
                  basket_unrealized_pnl, hedge_unrealized_pnl, est_close_fees)
        if any(not math.isfinite(x) for x in values) or price <= 0 or spread_bps < 0 or est_close_fees < 0:
            return TradeProposal('HOLD', 'INVALID_MARKET_DATA')
        state = self.state
        step = max(self.base_step_bps, 1.35 * yang_zhang_bps) * max(1.0, grid_spacing_mult) * directive.grid_spacing_mult
        if state.hedge_active and hedge_unrealized_pnl > est_close_fees:
            reverse = bullish_absorption if state.hedge_side == 'SHORT' else bearish_absorption
            if hurst < .48 or reverse or hedge_unrealized_pnl - est_close_fees >= 12:
                return TradeProposal('CLOSE_HEDGE', 'PROFITABLE_HEDGE_EXIT', state.hedge_side, qty=state.hedge_qty, grid_step_bps=step)
        net = basket_unrealized_pnl + state.realized_cycle_pnl_vst - est_close_fees
        if state.basket_side and not state.hedge_active and net >= self.target_net_tp_vst:
            previous_peak = state.trailing_peak_vst
            if previous_peak is None or net > previous_peak:
                state.trailing_peak_vst = net
                self.save_state()
            elif previous_peak - net >= self.trailing_pullback_vst:
                return TradeProposal('CLOSE_BASKET', 'TRAILING_TAKE_PROFIT', state.basket_side, qty=state.basket_qty, grid_step_bps=step)
        if spread_bps > self.max_allowed_spread_bps or spread_bps > .35 * step:
            return TradeProposal('HOLD', 'SPREAD_TOO_WIDE', grid_step_bps=step)
        used = state.basket_margin_used + state.hedge_margin_used
        margin_cap = min(self.capital_budget_vst, self.capital_budget_vst * .96)
        if state.basket_side and not state.hedge_active and state.dca_levels_filled >= 3 and basket_unrealized_pnl < 0 and hurst > .58:
            breakout = ofi <= -.30 if state.basket_side == 'LONG' else ofi >= .30
            if breakout:
                side: Side = 'SHORT' if state.basket_side == 'LONG' else 'LONG'
                qty = .6 * state.basket_qty
                margin = qty * price / self.leverage
                if margin <= .6 * state.basket_margin_used and used + margin <= margin_cap:
                    return TradeProposal('OPEN_HEDGE', 'TREND_BREAKOUT', side, margin, qty, step)
                return TradeProposal('HOLD', 'HEDGE_BUDGET_EXCEEDED', grid_step_bps=step)
        if directive.regime in ('HEDGE_ONLY', 'PAUSE_VOLATILITY'):
            return TradeProposal('HOLD', 'DIRECTOR_RESTRICTS_ENTRY', grid_step_bps=step)
        if state.basket_side is None:
            if hurst >= .52:
                return TradeProposal('HOLD', 'HURST_ENTRY_FILTER', grid_step_bps=step)
            side = 'LONG' if bullish_absorption or long_liq_sweep else 'SHORT' if bearish_absorption or short_liq_sweep else None
            if not side or (directive.regime == 'LONG_DCA_ONLY' and side != 'LONG') or (directive.regime == 'SHORT_DCA_ONLY' and side != 'SHORT'):
                return TradeProposal('HOLD', 'NO_ALLOWED_ENTRY', grid_step_bps=step)
            margin = self.base_margin_vst
            if used + margin > margin_cap:
                return TradeProposal('HOLD', 'CAPITAL_BUDGET_EXCEEDED', grid_step_bps=step)
            return TradeProposal('OPEN_BASKET', 'ABSORPTION_OR_SWEEP', side, margin, margin * self.leverage / price, step)
        if hurst > .55:
            return TradeProposal('HOLD', 'DCA_FROZEN_HIGH_HURST', grid_step_bps=step)
        if state.dca_levels_filled >= min(4, directive.max_dca_levels) or hurst > .52:
            return TradeProposal('HOLD', 'DCA_LEVEL_OR_REGIME_LIMIT', grid_step_bps=step)
        if directive.regime == 'LONG_DCA_ONLY' and state.basket_side != 'LONG' or directive.regime == 'SHORT_DCA_ONLY' and state.basket_side != 'SHORT':
            return TradeProposal('HOLD', 'DIRECTOR_RESTRICTS_ENTRY', grid_step_bps=step)
        absorbed = bullish_absorption if state.basket_side == 'LONG' else bearish_absorption
        adverse = (state.last_entry - price) / state.last_entry * 10000 if state.last_entry > 0 and state.basket_side == 'LONG' else (price - state.last_entry) / state.last_entry * 10000 if state.last_entry > 0 else 0
        if absorbed and adverse >= step and state.dca_levels_filled in (1, 2, 3):
            margin = self.base_margin_vst * (1, 4/3, 5/3)[state.dca_levels_filled - 1]
            if used + margin <= margin_cap and state.basket_margin_used + margin <= .6 * self.capital_budget_vst:
                return TradeProposal('ADD_DCA', 'ADVERSE_MOVE_AND_ABSORPTION', state.basket_side, margin, margin * self.leverage / price, step)
            return TradeProposal('HOLD', 'CAPITAL_BUDGET_EXCEEDED', grid_step_bps=step)
        return TradeProposal('HOLD', 'WAIT_FOR_SETUP', grid_step_bps=step)
