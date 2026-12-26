"""Independent 30-slot finite state machine with idempotent client order IDs and fill dedup."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any


class SlotState(str, Enum):
    DISABLED = "DISABLED"
    READY = "READY"
    ORDER_PENDING = "ORDER_PENDING"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    OPEN = "OPEN"
    EXIT_PENDING = "EXIT_PENDING"
    CLOSED = "CLOSED"
    ERROR = "ERROR"
    FROZEN = "FROZEN"


def make_client_order_id(slot_id: str, cycle_id: int, leg: str) -> str:
    """Generate deterministic idempotent client order ID: xrp-pp-{slot_id}-c{cycle_id}-{e|x}."""
    leg_c = "e" if str(leg).lower().startswith("e") else "x"
    return f"xrp-pp-{slot_id}-c{int(cycle_id)}-{leg_c}"


@dataclass
class SlotRecord:
    slot_id: str
    side: str
    level_index: int
    state: SlotState = SlotState.READY
    cycle_id: int = 1
    entry_price: Decimal = Decimal("0")
    target_qty: Decimal = Decimal("0")
    filled_qty: Decimal = Decimal("0")
    avg_entry_price: Decimal = Decimal("0")
    target_tp_price: Decimal = Decimal("0")
    exit_filled_qty: Decimal = Decimal("0")
    avg_exit_price: Decimal = Decimal("0")
    entry_client_order_id: str | None = None
    exit_client_order_id: str | None = None
    entry_fees: Decimal = Decimal("0")
    exit_fees: Decimal = Decimal("0")
    accrued_funding: Decimal = Decimal("0")
    last_realized_net_pnl: Decimal = Decimal("0")
    last_closed_ts_sec: float = -1e18
    last_error: str | None = None
    seen_trade_ids: set[str] = field(default_factory=set)

    @property
    def open_qty(self) -> Decimal:
        return max(Decimal("0"), self.filled_qty - self.exit_filled_qty)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "side": self.side,
            "level_index": self.level_index,
            "state": self.state.value,
            "cycle_id": self.cycle_id,
            "entry_price": str(self.entry_price),
            "target_qty": str(self.target_qty),
            "filled_qty": str(self.filled_qty),
            "avg_entry_price": str(self.avg_entry_price),
            "target_tp_price": str(self.target_tp_price),
            "exit_filled_qty": str(self.exit_filled_qty),
            "avg_exit_price": str(self.avg_exit_price),
            "entry_client_order_id": self.entry_client_order_id,
            "exit_client_order_id": self.exit_client_order_id,
            "entry_fees": str(self.entry_fees),
            "exit_fees": str(self.exit_fees),
            "accrued_funding": str(self.accrued_funding),
            "last_realized_net_pnl": str(self.last_realized_net_pnl),
            "last_closed_ts_sec": float(self.last_closed_ts_sec),
            "last_error": self.last_error,
            "seen_trade_ids": sorted(self.seen_trade_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotRecord:
        return cls(
            slot_id=str(data["slot_id"]),
            side=str(data["side"]),
            level_index=int(data["level_index"]),
            state=SlotState(str(data["state"])),
            cycle_id=int(data["cycle_id"]),
            entry_price=Decimal(str(data["entry_price"])),
            target_qty=Decimal(str(data["target_qty"])),
            filled_qty=Decimal(str(data["filled_qty"])),
            avg_entry_price=Decimal(str(data["avg_entry_price"])),
            target_tp_price=Decimal(str(data["target_tp_price"])),
            exit_filled_qty=Decimal(str(data["exit_filled_qty"])),
            avg_exit_price=Decimal(str(data["avg_exit_price"])),
            entry_client_order_id=data.get("entry_client_order_id"),
            exit_client_order_id=data.get("exit_client_order_id"),
            entry_fees=Decimal(str(data["entry_fees"])),
            exit_fees=Decimal(str(data["exit_fees"])),
            accrued_funding=Decimal(str(data["accrued_funding"])),
            last_realized_net_pnl=Decimal(str(data["last_realized_net_pnl"])),
            last_closed_ts_sec=float(data.get("last_closed_ts_sec", -1e18)),
            last_error=data.get("last_error"),
            seen_trade_ids=set(data.get("seen_trade_ids") or ()),
        )


class SlotManager:
    """Manages 30 independent virtual Ping-Pong slots with strict transitions & dedup."""

    def __init__(self, long_slot_count: int = 15, short_slot_count: int = 15) -> None:
        self.slots: dict[str, SlotRecord] = {}
        for i in range(1, long_slot_count + 1):
            sid = f"XRP-LONG-{i:02d}"
            self.slots[sid] = SlotRecord(slot_id=sid, side="LONG", level_index=i)
        for i in range(1, short_slot_count + 1):
            sid = f"XRP-SHORT-{i:02d}"
            self.slots[sid] = SlotRecord(slot_id=sid, side="SHORT", level_index=i)

    def assign_level(self, slot_id: str, *, entry_price: Decimal, target_qty: Decimal) -> SlotRecord:
        s = self.slots[slot_id]
        if s.state not in (SlotState.READY, SlotState.CLOSED):
            raise ValueError(f"Cannot assign level to slot {slot_id} in state {s.state}")
        s.entry_price = Decimal(str(entry_price))
        s.target_qty = Decimal(str(target_qty))
        s.state = SlotState.READY
        return s

    def submit_entry_order(self, slot_id: str) -> str:
        s = self.slots[slot_id]
        if s.state != SlotState.READY:
            raise ValueError(f"Slot {slot_id} must be READY to submit entry, got {s.state}")
        if s.entry_client_order_id is not None:
            raise ValueError(f"Slot {slot_id} already has an active entry order")
        cid = make_client_order_id(slot_id, s.cycle_id, "e")
        s.entry_client_order_id = cid
        s.state = SlotState.ORDER_PENDING
        return cid

    def cancel_pending_entry(self, slot_id: str, *, reason: str = "") -> None:
        s = self.slots[slot_id]
        if s.state != SlotState.ORDER_PENDING:
            raise ValueError(f"Cannot cancel entry for {slot_id} in state {s.state}")
        s.entry_client_order_id = None
        s.state = SlotState.READY
        if reason:
            s.last_error = reason

    def apply_entry_fill(
        self,
        slot_id: str,
        *,
        trade_id: str,
        fill_qty: Decimal | float | str,
        fill_price: Decimal | float | str,
        fee_usd: Decimal | float | str = Decimal("0"),
    ) -> bool:
        """Apply an entry fill (deduplicated by trade_id). Returns False if duplicate."""
        s = self.slots[slot_id]
        tid = str(trade_id)
        if tid in s.seen_trade_ids:
            return False
        if s.state not in (SlotState.ORDER_PENDING, SlotState.PARTIALLY_FILLED):
            raise ValueError(f"Cannot apply entry fill to {slot_id} in state {s.state}")
        fq = Decimal(str(fill_qty))
        fp = Decimal(str(fill_price))
        fee = Decimal(str(fee_usd))
        if fq <= 0 or fp <= 0:
            raise ValueError("fill_qty and fill_price must be positive")

        prev_q = s.filled_qty
        new_q = prev_q + fq
        s.avg_entry_price = ((prev_q * s.avg_entry_price) + (fq * fp)) / new_q
        s.filled_qty = new_q
        s.entry_fees += fee
        s.seen_trade_ids.add(tid)

        if s.filled_qty >= s.target_qty:
            s.state = SlotState.OPEN
            s.entry_client_order_id = None
        else:
            s.state = SlotState.PARTIALLY_FILLED
        return True

    def submit_exit_order(self, slot_id: str, *, tp_price: Decimal | float | str) -> str:
        s = self.slots[slot_id]
        if s.state not in (SlotState.OPEN, SlotState.PARTIALLY_FILLED):
            raise ValueError(f"Cannot submit exit for {slot_id} in state {s.state}")
        if s.exit_client_order_id is not None:
            raise ValueError(f"Slot {slot_id} already has an active exit order")
        s.target_tp_price = Decimal(str(tp_price))
        cid = make_client_order_id(slot_id, s.cycle_id, "x")
        s.exit_client_order_id = cid
        s.state = SlotState.EXIT_PENDING
        return cid

    def apply_exit_fill(
        self,
        slot_id: str,
        *,
        trade_id: str,
        fill_qty: Decimal | float | str,
        fill_price: Decimal | float | str,
        fee_usd: Decimal | float | str = Decimal("0"),
        closed_ts_sec: float = 0.0,
    ) -> tuple[bool, bool, Decimal]:
        """Apply exit fill (deduplicated). Returns `(applied, fully_closed, realized_net_pnl)`."""
        s = self.slots[slot_id]
        tid = str(trade_id)
        if tid in s.seen_trade_ids:
            return False, False, Decimal("0")
        if s.state != SlotState.EXIT_PENDING:
            raise ValueError(f"Cannot apply exit fill to {slot_id} in state {s.state}")
        fq = Decimal(str(fill_qty))
        fp = Decimal(str(fill_price))
        fee = Decimal(str(fee_usd))
        if fq <= 0 or fp <= 0:
            raise ValueError("fill_qty and fill_price must be positive")

        prev_xq = s.exit_filled_qty
        new_xq = prev_xq + fq
        s.avg_exit_price = ((prev_xq * s.avg_exit_price) + (fq * fp)) / new_xq
        s.exit_filled_qty = new_xq
        s.exit_fees += fee
        s.seen_trade_ids.add(tid)

        if s.exit_filled_qty >= s.filled_qty:
            if s.side == "LONG":
                gross = s.filled_qty * (s.avg_exit_price - s.avg_entry_price)
            else:
                gross = s.filled_qty * (s.avg_entry_price - s.avg_exit_price)
            net_pnl = gross - s.entry_fees - s.exit_fees - s.accrued_funding
            s.last_realized_net_pnl = net_pnl
            s.last_closed_ts_sec = float(closed_ts_sec)
            s.state = SlotState.CLOSED
            s.entry_client_order_id = None
            s.exit_client_order_id = None
            return True, True, net_pnl
        return True, False, Decimal("0")

    def can_rearm(
        self,
        slot_id: str,
        *,
        now_ts_sec: float,
        rearm_cooldown_sec: float,
        spread_bps: float,
        max_entry_spread_bps: float,
        atr_valid: bool,
        book_fresh: bool,
        budget_ok: bool,
        crisis_frozen: bool,
    ) -> tuple[bool, str]:
        """Strict re-arm gate requiring reconciliation, cooldown, fresh book, ATR, budget, and non-crisis."""
        s = self.slots[slot_id]
        if crisis_frozen:
            return False, "CRISIS_FROZEN"
        if s.state not in (SlotState.CLOSED, SlotState.READY):
            return False, f"INVALID_STATE({s.state.value})"
        if s.state == SlotState.CLOSED and (float(now_ts_sec) - s.last_closed_ts_sec) < float(rearm_cooldown_sec):
            return False, "COOLDOWN_ACTIVE"
        if not atr_valid:
            return False, "INVALID_ATR"
        if not book_fresh:
            return False, "STALE_BOOK"
        if float(spread_bps) > float(max_entry_spread_bps):
            return False, f"SPREAD_TOO_WIDE({spread_bps:.2f}>{max_entry_spread_bps:.2f})"
        if not budget_ok:
            return False, "BUDGET_OR_DD_BLOCKED"
        return True, "OK"

    def prepare_next_cycle(self, slot_id: str) -> SlotRecord:
        s = self.slots[slot_id]
        if s.state != SlotState.CLOSED:
            raise ValueError(f"Slot {slot_id} must be CLOSED to start next cycle, got {s.state}")
        s.cycle_id += 1
        s.filled_qty = Decimal("0")
        s.avg_entry_price = Decimal("0")
        s.target_tp_price = Decimal("0")
        s.exit_filled_qty = Decimal("0")
        s.avg_exit_price = Decimal("0")
        s.entry_fees = Decimal("0")
        s.exit_fees = Decimal("0")
        s.accrued_funding = Decimal("0")
        s.entry_client_order_id = None
        s.exit_client_order_id = None
        s.state = SlotState.READY
        return s

    def freeze_all(self, *, reason: str = "CRISIS_HANDOVER") -> None:
        for s in self.slots.values():
            if s.state == SlotState.ORDER_PENDING:
                s.entry_client_order_id = None
            if s.state in (SlotState.READY, SlotState.ORDER_PENDING, SlotState.CLOSED):
                s.state = SlotState.FROZEN
                s.last_error = reason

    def close_slot_for_trim(
        self,
        slot_id: str,
        *,
        trade_id: str,
        exit_price: Decimal | float | str,
        fee_usd: Decimal | float | str = Decimal("0"),
        closed_ts_sec: float = 0.0,
    ) -> Decimal:
        """Close a single worst losing open slot via profit-funded reduceOnly trim."""
        s = self.slots[slot_id]
        if s.state not in (SlotState.OPEN, SlotState.EXIT_PENDING):
            raise ValueError(f"Cannot trim slot {slot_id} in state {s.state}")
        if s.state == SlotState.OPEN:
            self.submit_exit_order(slot_id, tp_price=exit_price)
        applied, closed, net_pnl = self.apply_exit_fill(
            slot_id,
            trade_id=trade_id,
            fill_qty=s.open_qty,
            fill_price=exit_price,
            fee_usd=fee_usd,
            closed_ts_sec=closed_ts_sec,
        )
        if not applied or not closed:
            raise ValueError(f"Trim fill did not close slot {slot_id}")
        s.last_error = "PROFIT_FUNDED_TRIM"
        return net_pnl

    def to_dict(self) -> dict[str, Any]:
        return {"slots": {sid: rec.to_dict() for sid, rec in self.slots.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotManager:
        mgr = cls(long_slot_count=0, short_slot_count=0)
        raw_slots = data.get("slots") or {}
        for sid, rec_d in raw_slots.items():
            mgr.slots[str(sid)] = SlotRecord.from_dict(rec_d)
        return mgr
