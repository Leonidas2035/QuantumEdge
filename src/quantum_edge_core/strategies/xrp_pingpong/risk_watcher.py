"""Pure deterministic 5s RiskWatcher & symmetric HERMES_HANDOVER (ZERO LLM imports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from .config import XrpPingPongConfig
from .math_model import floor_to_step


class RiskMode(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    ENTRY_FREEZE = "ENTRY_FREEZE"
    SOFT_DERISK = "SOFT_DERISK"
    GRID_FREEZE = "GRID_FREEZE"
    CRISIS_HANDOVER = "CRISIS_HANDOVER"


@dataclass(frozen=True)
class EmergencyHedgeInstruction:
    basis: str
    net_qty_before: Decimal
    hedge_side: Literal["LONG", "SHORT", "NONE"]
    hedge_qty: Decimal
    executable: bool
    reason: str


@dataclass(frozen=True)
class HermesCrisisSnapshot:
    ts_ms: int
    trigger_reason: str
    current_price: float
    grid_center: float
    long_15_price: float
    short_15_price: float
    daily_atr: float
    atr_breakout_ratio: float
    long_open_qty: float
    short_open_qty: float
    net_open_qty: float
    avg_entry_long: float
    avg_entry_short: float
    pair_pnl_vst: float
    reserve_balance_vst: float
    hedge_instruction: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HermesRestartAuthorization:
    token: str
    reason: str
    atr_stabilized: bool


@dataclass(frozen=True)
class RiskEvaluation:
    mode: RiskMode
    grid_level_15_breached: bool
    atr_breakout: bool
    hard_dd_breached: bool
    crisis_triggered: bool
    trigger_reason: str
    hedge_instruction: EmergencyHedgeInstruction | None
    crisis_snapshot: HermesCrisisSnapshot | None


def calculate_emergency_hedge(
    long_open_qty: Decimal | float | str,
    short_open_qty: Decimal | float | str,
    *,
    hedge_ratio: float = 0.50,
    qty_step: Decimal | float | str = Decimal("1"),
    live_emergency_hedge_enabled: bool = False,
    allow_simulation: bool = False,
) -> EmergencyHedgeInstruction:
    """Symmetric net-inventory 50% emergency hedge (replaces historical short-only hedge)."""
    lq = Decimal(str(long_open_qty))
    sq = Decimal(str(short_open_qty))
    step = Decimal(str(qty_step))
    net_qty = lq - sq
    executable = bool(live_emergency_hedge_enabled or allow_simulation)

    if abs(net_qty) < step:
        return EmergencyHedgeInstruction(
            basis="SYMMETRIC_NET_50PCT",
            net_qty_before=net_qty,
            hedge_side="NONE",
            hedge_qty=Decimal("0"),
            executable=False,
            reason="DELTA_NEUTRAL",
        )

    hedge_side: Literal["LONG", "SHORT"] = "SHORT" if net_qty > 0 else "LONG"
    hedge_qty = floor_to_step(abs(net_qty) * Decimal(str(hedge_ratio)), step)
    if hedge_qty <= 0:
        return EmergencyHedgeInstruction(
            basis="SYMMETRIC_NET_50PCT",
            net_qty_before=net_qty,
            hedge_side="NONE",
            hedge_qty=Decimal("0"),
            executable=False,
            reason="BELOW_QTY_STEP",
        )

    return EmergencyHedgeInstruction(
        basis="SYMMETRIC_NET_50PCT",
        net_qty_before=net_qty,
        hedge_side=hedge_side,
        hedge_qty=hedge_qty,
        executable=executable,
        reason="SIMULATED_HEDGE_READY" if allow_simulation and not live_emergency_hedge_enabled else (
            "LIVE_HEDGE_ENABLED" if live_emergency_hedge_enabled else "BLOCKED_BY_LIVE_SAFETY_FLAG"
        ),
    )


class DeterministicRiskWatcher:
    """Pure deterministic watcher governing risk modes and HERMES_HANDOVER freeze/restart."""

    def __init__(self, config: XrpPingPongConfig) -> None:
        self.config = config
        self.mode: RiskMode = RiskMode.NORMAL
        self.last_crisis_snapshot: HermesCrisisSnapshot | None = None

    def evaluate(
        self,
        *,
        ts_ms: int,
        current_price: float,
        grid_center: float,
        long_15_price: float,
        short_15_price: float,
        daily_atr: float,
        long_open_qty: float,
        short_open_qty: float,
        avg_entry_long: float,
        avg_entry_short: float,
        pair_pnl_vst: float,
        reserve_balance_vst: float,
        allow_simulation_hedge: bool = False,
    ) -> RiskEvaluation:
        if self.mode == RiskMode.CRISIS_HANDOVER:
            return RiskEvaluation(
                mode=RiskMode.CRISIS_HANDOVER,
                grid_level_15_breached=False,
                atr_breakout=False,
                hard_dd_breached=pair_pnl_vst <= -abs(self.config.max_pair_drawdown_vst),
                crisis_triggered=False,
                trigger_reason="ALREADY_IN_CRISIS_HANDOVER",
                hedge_instruction=None,
                crisis_snapshot=self.last_crisis_snapshot,
            )

        l15_breach = float(current_price) < float(long_15_price) or float(current_price) > float(short_15_price)
        atr_ratio = (abs(float(current_price) - float(grid_center)) / float(daily_atr)) if daily_atr > 0 else 0.0
        atr_breakout = atr_ratio > float(self.config.k_atr_crisis)
        dd_limit = abs(float(self.config.max_pair_drawdown_vst))
        hard_dd = float(pair_pnl_vst) <= -dd_limit
        crisis_triggered = (l15_breach and atr_breakout) or hard_dd

        if crisis_triggered:
            reasons: list[str] = []
            if l15_breach and atr_breakout:
                reasons.append(f"L15_AND_ATR_BREAKOUT(ratio={atr_ratio:.2f}>{self.config.k_atr_crisis:.2f})")
            if hard_dd:
                reasons.append(f"HARD_DD_BREACH({pair_pnl_vst:.2f}<=-{dd_limit:.2f})")
            reason = "|".join(reasons)
            hedge = calculate_emergency_hedge(
                long_open_qty,
                short_open_qty,
                hedge_ratio=self.config.hedge_ratio,
                qty_step=self.config.qty_step,
                live_emergency_hedge_enabled=self.config.live_emergency_hedge_enabled,
                allow_simulation=allow_simulation_hedge,
            )
            snap = HermesCrisisSnapshot(
                ts_ms=int(ts_ms),
                trigger_reason=reason,
                current_price=float(current_price),
                grid_center=float(grid_center),
                long_15_price=float(long_15_price),
                short_15_price=float(short_15_price),
                daily_atr=float(daily_atr),
                atr_breakout_ratio=float(atr_ratio),
                long_open_qty=float(long_open_qty),
                short_open_qty=float(short_open_qty),
                net_open_qty=float(long_open_qty - short_open_qty),
                avg_entry_long=float(avg_entry_long),
                avg_entry_short=float(avg_entry_short),
                pair_pnl_vst=float(pair_pnl_vst),
                reserve_balance_vst=float(reserve_balance_vst),
                hedge_instruction={
                    "basis": hedge.basis,
                    "net_qty_before": str(hedge.net_qty_before),
                    "hedge_side": hedge.hedge_side,
                    "hedge_qty": str(hedge.hedge_qty),
                    "executable": hedge.executable,
                    "reason": hedge.reason,
                },
            )
            self.mode = RiskMode.CRISIS_HANDOVER
            self.last_crisis_snapshot = snap
            return RiskEvaluation(
                mode=RiskMode.CRISIS_HANDOVER,
                grid_level_15_breached=l15_breach,
                atr_breakout=atr_breakout,
                hard_dd_breached=hard_dd,
                crisis_triggered=True,
                trigger_reason=reason,
                hedge_instruction=hedge,
                crisis_snapshot=snap,
            )

        soft_dd = self.config.soft_derisk_drawdown_vst
        if soft_dd is not None and float(pair_pnl_vst) <= -abs(float(soft_dd)):
            self.mode = RiskMode.SOFT_DERISK
            hedge = calculate_emergency_hedge(
                long_open_qty,
                short_open_qty,
                hedge_ratio=self.config.hedge_ratio,
                qty_step=self.config.qty_step,
                live_emergency_hedge_enabled=self.config.live_emergency_hedge_enabled,
                allow_simulation=allow_simulation_hedge,
            )
            return RiskEvaluation(
                mode=RiskMode.SOFT_DERISK,
                grid_level_15_breached=l15_breach,
                atr_breakout=atr_breakout,
                hard_dd_breached=False,
                crisis_triggered=False,
                trigger_reason=f"SOFT_DERISK_DD({pair_pnl_vst:.2f}<=-{abs(float(soft_dd)):.2f})",
                hedge_instruction=hedge,
                crisis_snapshot=None,
            )

        dd_frac = (max(0.0, -float(pair_pnl_vst)) / dd_limit) if dd_limit > 0 else 0.0
        if dd_frac >= self.config.grid_freeze_dd_frac or l15_breach:
            self.mode = RiskMode.GRID_FREEZE
            reason = "GRID_FREEZE_THRESHOLD"
        elif dd_frac >= self.config.entry_freeze_dd_frac:
            self.mode = RiskMode.ENTRY_FREEZE
            reason = "ENTRY_FREEZE_THRESHOLD"
        elif dd_frac >= self.config.warning_dd_frac:
            self.mode = RiskMode.WARNING
            reason = "WARNING_DRAWDOWN"
        else:
            self.mode = RiskMode.NORMAL
            reason = "OK"

        return RiskEvaluation(
            mode=self.mode,
            grid_level_15_breached=l15_breach,
            atr_breakout=atr_breakout,
            hard_dd_breached=hard_dd,
            crisis_triggered=False,
            trigger_reason=reason,
            hedge_instruction=None,
            crisis_snapshot=None,
        )

    def authorize_restart(self, auth: HermesRestartAuthorization | None) -> bool:
        """Exit CRISIS_HANDOVER ONLY with explicit HermesRestartAuthorization + stabilized ATR."""
        if self.mode != RiskMode.CRISIS_HANDOVER:
            return True
        if auth is None or not str(auth.token).strip() or not auth.atr_stabilized:
            return False
        self.mode = RiskMode.NORMAL
        return True
