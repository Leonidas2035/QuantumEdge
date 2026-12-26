"""Isolated append-only ReserveLedger (100% positive realized PnL, never absorbs losses)."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Sequence


@dataclass(frozen=True)
class HermesAuthorization:
    """Explicit authorization required to withdraw/re-deploy funds from ReserveLedger."""

    token: str
    reason: str
    approved_amount: Decimal


@dataclass(frozen=True)
class ReserveEntry:
    cycle_id: int
    slot_id: str
    trade_ids: tuple[str, ...]
    realized_net_pnl: Decimal
    fees_vst: Decimal
    funding_vst: Decimal
    credited_vst: Decimal
    ts_ms: int


@dataclass
class ReserveLedger:
    """Append-only profit vault protecting immutable realized PnL and optional separate trim_bank_vst."""

    reserve_balance_vst: Decimal = Decimal("0")
    trim_allocation_frac: Decimal = Decimal("0")
    trim_bank_vst: Decimal = Decimal("0")
    trim_debits_vst: Decimal = Decimal("0")
    trim_closes_count: int = 0
    total_realized_cycles: int = 0
    total_fees_vst: Decimal = Decimal("0")
    total_funding_vst: Decimal = Decimal("0")
    trading_losses_excluded_vst: Decimal = Decimal("0")
    entries: list[ReserveEntry] = field(default_factory=list)
    _seen_keys: set[tuple[int, str]] = field(default_factory=set)

    def record_cycle_close(
        self,
        *,
        cycle_id: int,
        slot_id: str,
        trade_ids: Sequence[str],
        realized_net_pnl: Decimal | float | str,
        fees_vst: Decimal | float | str = Decimal("0"),
        funding_vst: Decimal | float | str = Decimal("0"),
        ts_ms: int = 0,
    ) -> bool:
        """Record a reconciled slot cycle close. Deduplicates `(cycle_id, slot_id)`.

        Positive net PnL is split between `trim_bank_vst` (`trim_allocation_frac`) and immutable
        `reserve_balance_vst` (`1 - trim_allocation_frac`). Negative net PnL is NEVER subtracted
        from `reserve_balance_vst`!
        """
        key = (int(cycle_id), str(slot_id))
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)

        net = Decimal(str(realized_net_pnl))
        fees = Decimal(str(fees_vst))
        fund = Decimal(str(funding_vst))

        if net > 0:
            to_trim = net * Decimal(str(self.trim_allocation_frac))
            credited = net - to_trim
            self.trim_bank_vst += to_trim
        else:
            credited = Decimal("0")
            if net < 0:
                self.trading_losses_excluded_vst += net
        self.reserve_balance_vst += credited
        self.total_realized_cycles += 1
        self.total_fees_vst += fees
        self.total_funding_vst += fund
        self.entries.append(
            ReserveEntry(
                cycle_id=key[0],
                slot_id=key[1],
                trade_ids=tuple(str(t) for t in trade_ids),
                realized_net_pnl=net,
                fees_vst=fees,
                funding_vst=fund,
                credited_vst=credited,
                ts_ms=int(ts_ms),
            )
        )
        return True

    def debit_trim_bank(
        self,
        amount: Decimal | float | str,
        *,
        slot_id: str,
        cycle_id: int,
        ts_ms: int = 0,
    ) -> Decimal:
        """Debit ONLY `trim_bank_vst` to fund closing a losing slot. NEVER touches `reserve_balance_vst`."""
        amt = Decimal(str(amount))
        if amt <= 0:
            raise ValueError("Trim debit amount must be positive")
        if amt > self.trim_bank_vst:
            raise ValueError(f"Trim debit {amt} exceeds trim_bank_vst {self.trim_bank_vst}")
        self.trim_bank_vst -= amt
        self.trim_debits_vst += amt
        self.trim_closes_count += 1
        return amt

    def withdraw(self, amount: Decimal | float | str, auth: HermesAuthorization | None) -> Decimal:
        """Withdraw reserve balance ONLY with explicit valid HermesAuthorization."""
        if auth is None or not str(auth.token).strip():
            raise PermissionError("ReserveLedger withdrawal requires explicit HermesAuthorization token")
        amt = Decimal(str(amount))
        if amt <= 0:
            raise ValueError("Withdrawal amount must be positive")
        if amt > Decimal(str(auth.approved_amount)):
            raise PermissionError("Requested withdrawal exceeds HermesAuthorization.approved_amount")
        if amt > self.reserve_balance_vst:
            raise ValueError("Requested withdrawal exceeds reserve_balance_vst")
        self.reserve_balance_vst -= amt
        return amt

    def to_dict(self) -> dict[str, Any]:
        return {
            "reserve_balance_vst": str(self.reserve_balance_vst),
            "trim_allocation_frac": str(self.trim_allocation_frac),
            "trim_bank_vst": str(self.trim_bank_vst),
            "trim_debits_vst": str(self.trim_debits_vst),
            "trim_closes_count": self.trim_closes_count,
            "total_realized_cycles": self.total_realized_cycles,
            "total_fees_vst": str(self.total_fees_vst),
            "total_funding_vst": str(self.total_funding_vst),
            "trading_losses_excluded_vst": str(self.trading_losses_excluded_vst),
            "entries": [
                {
                    "cycle_id": e.cycle_id,
                    "slot_id": e.slot_id,
                    "trade_ids": list(e.trade_ids),
                    "realized_net_pnl": str(e.realized_net_pnl),
                    "fees_vst": str(e.fees_vst),
                    "funding_vst": str(e.funding_vst),
                    "credited_vst": str(e.credited_vst),
                    "ts_ms": e.ts_ms,
                }
                for e in self.entries
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReserveLedger:
        ledger = cls(
            reserve_balance_vst=Decimal(str(data.get("reserve_balance_vst", "0"))),
            trim_allocation_frac=Decimal(str(data.get("trim_allocation_frac", "0"))),
            trim_bank_vst=Decimal(str(data.get("trim_bank_vst", "0"))),
            trim_debits_vst=Decimal(str(data.get("trim_debits_vst", "0"))),
            trim_closes_count=int(data.get("trim_closes_count", 0)),
            total_realized_cycles=int(data.get("total_realized_cycles", 0)),
            total_fees_vst=Decimal(str(data.get("total_fees_vst", "0"))),
            total_funding_vst=Decimal(str(data.get("total_funding_vst", "0"))),
            trading_losses_excluded_vst=Decimal(str(data.get("trading_losses_excluded_vst", "0"))),
        )
        for row in data.get("entries") or []:
            e = ReserveEntry(
                cycle_id=int(row["cycle_id"]),
                slot_id=str(row["slot_id"]),
                trade_ids=tuple(str(t) for t in row.get("trade_ids", ())),
                realized_net_pnl=Decimal(str(row["realized_net_pnl"])),
                fees_vst=Decimal(str(row["fees_vst"])),
                funding_vst=Decimal(str(row["funding_vst"])),
                credited_vst=Decimal(str(row["credited_vst"])),
                ts_ms=int(row.get("ts_ms", 0)),
            )
            ledger.entries.append(e)
            ledger._seen_keys.add((e.cycle_id, e.slot_id))
        return ledger
