"""XRP DCA and hedge decisions with durable basket state."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


def classify_cme_weekend_window(now_utc: datetime, flatten_lead_min: int = 60) -> str:
    """Classify UTC timestamp against the 48h CME weekend window (Fri 21:00 -> Sun 21:00 UTC).

    Returns:
      - ``OPEN_TRADING``: inside ``[Fri 21:00 UTC, Sun (21:00 - flatten_lead_min) UTC)``
      - ``PRE_MONDAY_FLATTEN``: inside ``[Sun (21:00 - flatten_lead_min) UTC, Sun 21:00 UTC)``
      - ``WEEKDAY_PAUSED``: outside the CME weekend window
    """
    dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    minute_of_week = dt.weekday() * 1440 + dt.hour * 60 + dt.minute
    fri_21 = 4 * 1440 + 21 * 60  # 6900
    sun_21 = 6 * 1440 + 21 * 60  # 9900
    lead = max(0, min(1440, int(flatten_lead_min)))
    flat_start = sun_21 - lead
    if fri_21 <= minute_of_week < flat_start:
        return "OPEN_TRADING"
    if flat_start <= minute_of_week < sun_21:
        return "PRE_MONDAY_FLATTEN"
    return "WEEKDAY_PAUSED"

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
    resting_grid_orders: list[dict] = field(default_factory=list)
    resting_tp_order: dict | None = None
    cycle_opened_ts: float = 0.0
    sl_cooldown_until_ts: float = 0.0
    v3_step_bps: float = 0.0
    v3_sl_order_id: str | None = None
    v3_sl_qty: float = 0.0
    v3_sl_price: float = 0.0
    v3_sl_client_id: str | None = None
    v3_tp_client_id: str | None = None
    cycle_id: int = 1
    soft_derisk_done: bool = False
    crisis_frozen: bool = False
    crisis_reason: str | None = None
    crisis_triggered_ts: float = 0.0
    session_realized_pnl_vst: float = 0.0
    session_fees_vst: float = 0.0
    consecutive_sl_timestamps: list[float] = field(default_factory=list)
    seen_trade_ids: list[str] = field(default_factory=list)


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
        if not math.isfinite(self.config.dca_freeze_hurst) or not 0.0 < self.config.dca_freeze_hurst < 1.0:
            raise ValueError('dca_freeze_hurst must be finite and in (0, 1)')
        if not math.isfinite(self.config.hedge_trigger_adverse_pct) or self.config.hedge_trigger_adverse_pct <= 0:
            raise ValueError('hedge_trigger_adverse_pct must be positive and finite')
        if not math.isfinite(self.config.entry_order_ttl_sec) or self.config.entry_order_ttl_sec <= 0:
            raise ValueError('entry_order_ttl_sec must be positive and finite')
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
        self.state_path = path
        self.snapshot_json_path = path.with_suffix(".state.json")
        self._conn = sqlite3.connect(path)
        self._conn.execute('PRAGMA journal_mode=WAL')
        self._conn.execute('CREATE TABLE IF NOT EXISTS xrp_planner_state (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
        self._conn.commit()
        row = self._conn.execute('SELECT payload FROM xrp_planner_state WHERE id=1').fetchone()
        if row:
            self.state = BasketState(**json.loads(row[0]))
        elif self.snapshot_json_path.is_file():
            self.state = BasketState(**json.loads(self.snapshot_json_path.read_text(encoding='utf-8')))
        else:
            self.state = BasketState()

    def save_state(self) -> None:
        payload = json.dumps(asdict(self.state), sort_keys=True)
        self._conn.execute('INSERT INTO xrp_planner_state VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload',
                           (payload,))
        self._conn.commit()
        # Atomic JSON mirror (temp + fsync + os.replace) for SIGKILL crash safety
        fd, tmp_name = tempfile.mkstemp(prefix='.xrp_state_', suffix='.tmp', dir=str(self.snapshot_json_path.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.snapshot_json_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def check_pair_budget_cap(
        self,
        *,
        used_margin_vst: float,
        pending_order_margin_vst: float,
        unrealized_pnl_vst: float,
        additional_margin_vst: float = 0.0,
    ) -> tuple[bool, str]:
        """Deterministic pre-order budget guard: used + pending + add + |min(0, uPnL)| <= pair_margin_cap_vst."""
        cap = float(self.config.pair_margin_cap_vst)
        dd_drag = abs(min(0.0, float(unrealized_pnl_vst)))
        projected = float(used_margin_vst) + float(pending_order_margin_vst) + float(additional_margin_vst) + dd_drag
        if projected > cap + 1e-9:
            return False, f"PAIR_BUDGET_CAP_EXCEEDED({projected:.2f}>{cap:.2f})"
        return True, "OK"

    def refuse_live_emergency_hedge(self, reason: str = "CRISIS_HANDOVER") -> None:
        """Fail-closed guard preventing live emergency hedge while LIVE_EMERGENCY_HEDGE_ENABLED=False."""
        if not bool(self.config.live_emergency_hedge_enabled):
            raise PermissionError(
                f"Live emergency hedge blocked (LIVE_EMERGENCY_HEDGE_ENABLED=False, reason={reason})"
            )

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
        freeze_hurst = self.config.dca_freeze_hurst
        adverse_from_avg_pct = 0.0
        if state.basket_side and state.basket_avg_entry > 0:
            if state.basket_side == 'LONG':
                adverse_from_avg_pct = (state.basket_avg_entry - price) / state.basket_avg_entry * 100.0
            else:
                adverse_from_avg_pct = (price - state.basket_avg_entry) / state.basket_avg_entry * 100.0
        hedge_ready = (
            state.dca_levels_filled >= 3
            or adverse_from_avg_pct >= self.config.hedge_trigger_adverse_pct
        )
        if state.basket_side and not state.hedge_active and hedge_ready and basket_unrealized_pnl < 0 and hurst > freeze_hurst:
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
        if hurst > freeze_hurst:
            return TradeProposal('HOLD', 'DCA_FROZEN_HIGH_HURST', grid_step_bps=step)
        if state.hedge_active or state.dca_levels_filled >= min(4, directive.max_dca_levels):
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

    def plan_resting_grid_levels(
        self,
        *,
        bid: float,
        ask: float,
        tick_size: float,
        yang_zhang_bps: float = 0.0,
        grid_spacing_mult: float = 1.0,
        directive: RegimeDirectiveV1,
        walls: dict | None = None,
    ) -> list[dict]:
        """Compute deterministic passive L2-L4 resting limit levels for the open basket."""
        state = self.state
        if not state.basket_side or state.basket_qty <= 0 or state.basket_avg_entry <= 0 or state.hedge_active:
            return []
        max_levels = min(4, max(1, int(directive.max_dca_levels)))
        side = state.basket_side
        buy = side == 'LONG'
        order_side = 'buy' if buy else 'sell'
        pair_cap = self.config.pair_margin_cap_vst
        basket_cap = 0.60 * pair_cap
        occupied_levels = {int(o.get('level', 0)) for o in state.resting_grid_orders}
        existing_margin = sum(float(o.get('margin_vst', 0.0)) for o in state.resting_grid_orders)
        projected_basket_margin = state.basket_margin_used + existing_margin
        projected_count = state.dca_levels_filled + len(state.resting_grid_orders)
        anchor = state.last_entry if state.last_entry > 0 else state.basket_avg_entry
        mult = max(1.0, float(grid_spacing_mult)) * float(directive.grid_spacing_mult)
        planned: list[dict] = []
        cum_offset_pct = 0.0
        for lvl in (2, 3, 4):
            if lvl > max_levels:
                break
            step_bps = self.dca.spacing_bps(lvl - 2, mult, yang_zhang_bps)
            cum_offset_pct += step_bps / 100.0
            if lvl <= state.dca_levels_filled or lvl in occupied_levels:
                continue
            if projected_count >= max_levels:
                break
            margin = float(self.config.safety_margins_vst[lvl - 2])
            if projected_basket_margin + margin > basket_cap or projected_basket_margin + state.hedge_margin_used + margin > 0.96 * pair_cap:
                break
            raw_px = anchor * (1.0 - cum_offset_pct / 100.0) if buy else anchor * (1.0 + cum_offset_pct / 100.0)
            if raw_px <= 0:
                continue
            if self.config.enable_magnet_effect and walls:
                mag_px = self.dca.magnet_price(raw_px, walls, order_side)
            else:
                mag_px = self.dca.magnet_price(raw_px, {}, order_side)
            # Clamp strictly passive on the losing side of current top-of-book
            if buy:
                passive_px = min(mag_px, round(bid - tick_size, 8))
            else:
                passive_px = max(mag_px, round(ask + tick_size, 8))
            if passive_px <= 0:
                continue
            planned.append({
                'level': lvl,
                'side': side,
                'price': passive_px,
                'margin_vst': margin,
                'qty': margin * self.leverage / passive_px,
                'step_bps': step_bps,
            })
            projected_basket_margin += margin
            projected_count += 1
        return planned

    def compute_v3_step_bps(self, *, atr_15m_bps: float, spread_bps: float) -> float:
        """Adaptive spread-protected P4 grid step: max(1.05 * atr_15m_bps, 2.2 * spread_bps)."""
        return max(
            float(self.config.v3_step_atr_mult) * max(0.0, float(atr_15m_bps)),
            float(self.config.v3_step_spread_mult) * max(0.0, float(spread_bps)),
            20.0,
        )

    def propose_v3_mirror(
        self,
        *,
        price: float,
        spread_bps: float,
        regime: str,
        atr_15m_bps: float,
        now_ts: float,
    ) -> TradeProposal:
        """XRPUSDT DynDCA v3 Regime-Mirrored proposal (P4_sp22_tp130_sl420_cd120).

        - RANGE_CHOP / TREND_UP -> LONG cycle; TREND_DOWN -> SHORT cycle;
        - VOL_SHOCK -> block ONLY starting a new cycle (never freezes active legs!);
        - 48h vertical TTL -> CLOSE_BASKET;
        - 120m post-SL cooldown -> HOLD(V3_SL_COOLDOWN).
        """
        if not math.isfinite(price) or price <= 0.0 or not math.isfinite(spread_bps) or spread_bps < 0.0:
            return TradeProposal('HOLD', 'INVALID_MARKET_DATA')
        state = self.state
        if state.pending:
            return TradeProposal('HOLD', 'ORDER_RECONCILIATION_REQUIRED')
        step_bps = self.compute_v3_step_bps(atr_15m_bps=atr_15m_bps, spread_bps=spread_bps)
        reg = str(regime or 'RANGE_CHOP').upper()

        # Open cycle management: check 48h vertical TTL (L2/L3 & TP & SL rest on exchange)
        if state.basket_side is not None and state.basket_qty > 0.0:
            ttl_sec = max(60.0, float(self.config.v3_cycle_ttl_minutes) * 60.0)
            if state.cycle_opened_ts > 0.0 and (float(now_ts) - state.cycle_opened_ts) >= ttl_sec:
                return TradeProposal(
                    'CLOSE_BASKET',
                    'V3_CYCLE_TTL_48H',
                    state.basket_side,
                    qty=state.basket_qty,
                    grid_step_bps=step_bps,
                )
            return TradeProposal('HOLD', 'V3_ACTIVE_CYCLE_RESTING', grid_step_bps=step_bps)

        # Flat: enforce crisis freeze, post-SL cooldown, and VOL_SHOCK new-cycle pause
        if state.crisis_frozen:
            return TradeProposal('HOLD', 'V3_CRISIS_FROZEN', grid_step_bps=step_bps)
        if state.sl_cooldown_until_ts > float(now_ts):
            return TradeProposal('HOLD', 'V3_SL_COOLDOWN', grid_step_bps=step_bps)
        if reg == 'VOL_SHOCK':
            return TradeProposal('HOLD', 'V3_VOL_SHOCK_PAUSE', grid_step_bps=step_bps)
        if spread_bps > self.max_allowed_spread_bps:
            return TradeProposal('HOLD', 'SPREAD_TOO_WIDE', grid_step_bps=step_bps)

        side: Side = 'SHORT' if reg == 'TREND_DOWN' else 'LONG'
        weights = self.config.v3_level_weights or (1.0, 1.25, 1.50)
        margin = float(self.base_margin_vst) * float(weights[0])
        if margin > 0.60 * self.config.pair_margin_cap_vst:
            return TradeProposal('HOLD', 'CAPITAL_BUDGET_EXCEEDED', grid_step_bps=step_bps)
        return TradeProposal(
            'OPEN_BASKET',
            f'V3_MIRROR_{reg}',
            side,
            margin_vst=margin,
            qty=margin * self.leverage / price,
            grid_step_bps=step_bps,
        )

    def plan_v3_resting_grid_levels(
        self,
        *,
        bid: float,
        ask: float,
        tick_size: float,
        step_bps: float,
    ) -> list[dict]:
        """Compute deterministic passive L2-L3 resting limit levels (1.25x / 1.50x) for an open v3 cycle."""
        state = self.state
        if not state.basket_side or state.basket_qty <= 0 or state.basket_avg_entry <= 0:
            return []
        max_levels = max(1, min(3, int(self.config.v3_max_levels)))
        weights = self.config.v3_level_weights or (1.0, 1.25, 1.50)
        side = state.basket_side
        buy = side == 'LONG'
        occupied = {int(o.get('level', 0)) for o in state.resting_grid_orders}
        anchor = state.last_entry if state.last_entry > 0 else state.basket_avg_entry
        eff_step = max(float(step_bps), float(state.v3_step_bps or 0.0), 20.0)
        planned: list[dict] = []
        for lvl in range(2, max_levels + 1):
            if lvl <= state.dca_levels_filled or lvl in occupied:
                continue
            w = float(weights[lvl - 1]) if (lvl - 1) < len(weights) else 1.50
            margin = float(self.base_margin_vst) * w
            offset_frac = ((lvl - 1) * eff_step) / 10_000.0
            raw_px = anchor * (1.0 - offset_frac) if buy else anchor * (1.0 + offset_frac)
            if raw_px <= 0:
                continue
            q_px = round(math.floor(raw_px / tick_size) * tick_size, 8) if buy else round(math.ceil(raw_px / tick_size) * tick_size, 8)
            passive_px = min(q_px, round(bid - tick_size, 8)) if buy else max(q_px, round(ask + tick_size, 8))
            if passive_px <= 0:
                continue
            planned.append({
                'level': lvl,
                'side': side,
                'price': passive_px,
                'margin_vst': margin,
                'qty': margin * self.leverage / passive_px,
                'step_bps': eff_step,
            })
        return planned
