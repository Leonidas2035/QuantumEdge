"""RAM-First Trading Journal for Persistent Hermes Director Sessions.

Stores active and completed trade plans as both structured JSON
(`trading_journal.json`) and human/LLM-readable Markdown (`trading_journal.md`)
in `/dev/shm/quantumedge/journal` with optional durable backups in `reports/`
during Rolling Context Compaction checkpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import uuid
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

JournalTactic = Literal[
    "T1_TREND_PULLBACK",
    "T2_BREAKOUT_INTERCEPT",
    "T3_RANGE_SWEEP",
]
JournalConvictionTier = Literal["TIER_A", "TIER_B", "TIER_C"]
JournalStatus = Literal[
    "PENDING_LIMIT",
    "ACTIVE",
    "PYRAMIDED",
    "CLOSED",
    "CANCELLED",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class JournalEntry(BaseModel):
    """Structured trade management card maintained across Hermes sleep/wakeup cycles."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(min_length=1, max_length=96)
    symbol: str = Field(min_length=3, max_length=20)
    tactic: JournalTactic = "T1_TREND_PULLBACK"
    conviction_tier: JournalConvictionTier = "TIER_B"
    pillars_passed: list[str] = Field(default_factory=list)
    status: JournalStatus = "PENDING_LIMIT"
    market_context: dict[str, Any] | str = Field(default_factory=dict)
    entry_thesis: str = Field(default="", max_length=600)
    order_type: Literal["LIMIT", "MARKET"] = "LIMIT"
    tp_plan: str = Field(default="", max_length=400)
    contingency_plan: str = Field(default="", max_length=600)
    outcome_notes: str = Field(default="", max_length=600)
    updated_at_utc: str = Field(default_factory=_utc_now_iso)
    side: Literal["LONG", "SHORT"] | None = None
    entry_price: float | None = None
    sl_price: float | None = None
    tp_price: float | None = None
    order_id: str | None = None


class TradingJournal:
    """Thread/process-safe RAM-first Trading Journal with Markdown rendering & compaction backups."""

    def __init__(
        self,
        ram_dir: Path | str | None = None,
        *,
        backup_dir: Path | str | None = None,
    ) -> None:
        base = Path(ram_dir) if ram_dir is not None else get_ram_tmp_dir("journal")
        base.mkdir(parents=True, exist_ok=True)
        self.ram_dir = base
        self.json_path = base / "trading_journal.json"
        self.md_path = base / "trading_journal.md"
        self.backup_dir = Path(backup_dir) if backup_dir is not None else None
        self._entries: dict[str, JournalEntry] = {}
        self._compaction_history: list[dict[str, Any]] = []
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.json_path.is_file():
            return
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for item in raw.get("entries") or []:
            if isinstance(item, Mapping):
                try:
                    entry = JournalEntry.model_validate(dict(item))
                    self._entries[entry.plan_id] = entry
                except Exception:
                    continue
        if isinstance(raw.get("compaction_history"), list):
            self._compaction_history = list(raw["compaction_history"])[-50:]

    def _persist(self, *, sync_backup: bool = False) -> None:
        ordered = sorted(
            self._entries.values(),
            key=lambda e: e.updated_at_utc,
            reverse=True,
        )
        payload = {
            "schema": "QE_TRADING_JOURNAL_V1",
            "updated_at_utc": _utc_now_iso(),
            "active_count": sum(
                1 for e in ordered if e.status in ("PENDING_LIMIT", "ACTIVE", "PYRAMIDED")
            ),
            "total_count": len(ordered),
            "entries": [e.model_dump(mode="json") for e in ordered],
            "compaction_history": self._compaction_history[-25:],
        }
        json_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        md_text = self.render_markdown()
        _atomic_write(self.json_path, json_text)
        _atomic_write(self.md_path, md_text)
        if sync_backup and self.backup_dir is not None:
            self.backup_to_reports(self.backup_dir)

    def upsert_entry(self, entry: JournalEntry | Mapping[str, Any]) -> JournalEntry:
        if isinstance(entry, JournalEntry):
            validated = entry.model_copy(update={"updated_at_utc": _utc_now_iso()})
        else:
            data = dict(entry)
            plan_id = str(data.get("plan_id") or "").strip()
            existing = self._entries.get(plan_id) if plan_id else None
            if existing is not None:
                prev = existing.model_dump(mode="json")
                for keep_none in ("entry_price", "sl_price", "tp_price", "order_id", "side"):
                    if data.get(keep_none) is None and prev.get(keep_none) is not None:
                        data[keep_none] = prev[keep_none]
                for keep_str in ("tp_plan", "entry_thesis", "contingency_plan", "outcome_notes"):
                    if not str(data.get(keep_str) or "").strip() and str(prev.get(keep_str) or "").strip():
                        data[keep_str] = prev[keep_str]
            data["symbol"] = str(data.get("symbol") or "").strip().upper()
            data["updated_at_utc"] = _utc_now_iso()
            validated = JournalEntry.model_validate(data)
        self._entries[validated.plan_id] = validated
        self._persist()
        return validated

    def update_entry(self, plan_id: str, **updates: Any) -> JournalEntry:
        existing = self._entries.get(plan_id)
        if existing is None:
            raise KeyError(f"Unknown journal plan_id: {plan_id!r}")
        merged = existing.model_dump(mode="json")
        for key, val in updates.items():
            if val is not None and key in JournalEntry.model_fields:
                if key in ("tp_plan", "entry_thesis", "contingency_plan", "outcome_notes", "order_id", "side") and isinstance(val, str) and not val.strip() and merged.get(key):
                    continue
                merged[key] = val
        merged["updated_at_utc"] = _utc_now_iso()
        updated = JournalEntry.model_validate(merged)
        self._entries[plan_id] = updated
        self._persist()
        return updated

    def get_entry(self, plan_id: str) -> JournalEntry | None:
        return self._entries.get(plan_id)

    def find_active_by_symbol(self, symbol: str) -> list[JournalEntry]:
        sym_u = str(symbol or "").strip().upper()
        return [
            e
            for e in self.list_active_entries()
            if e.symbol.upper() == sym_u
        ]

    def list_active_entries(self) -> list[JournalEntry]:
        return sorted(
            (
                e
                for e in self._entries.values()
                if e.status in ("PENDING_LIMIT", "ACTIVE", "PYRAMIDED")
            ),
            key=lambda e: e.updated_at_utc,
            reverse=True,
        )

    def list_all_entries(self) -> list[JournalEntry]:
        return sorted(
            self._entries.values(),
            key=lambda e: e.updated_at_utc,
            reverse=True,
        )

    def reconcile_with_provider_truth(
        self,
        status: Mapping[str, Any] | None,
        *,
        grace_sec: float = 0.0,
    ) -> list[str]:
        """Mark stale ACTIVE/PENDING_LIMIT/PYRAMIDED plans CANCELLED when exchange shows pos=0 and ord=0."""
        if not isinstance(status, Mapping):
            return []
        if "open_positions" not in status or "open_orders" not in status:
            return []
        active_pos_syms: set[str] = set()
        for pos in status.get("open_positions") or []:
            if isinstance(pos, Mapping):
                sym = str(pos.get("symbol") or "").strip().upper()
                qty = pos.get("qty", pos.get("contracts", pos.get("positionAmt", 0)))
                try:
                    if sym and abs(float(qty or 0)) > 0:
                        active_pos_syms.add(sym)
                except (TypeError, ValueError):
                    if sym:
                        active_pos_syms.add(sym)
        active_entry_order_syms: set[str] = set()
        all_order_syms: set[str] = set()
        for order in status.get("open_orders") or []:
            if isinstance(order, Mapping):
                sym = str(order.get("symbol") or "").strip().upper()
                if sym:
                    all_order_syms.add(sym)
                    is_ro = bool(order.get("reduceOnly") or order.get("ro"))
                    if not is_ro:
                        active_entry_order_syms.add(sym)

        now_dt = datetime.now(timezone.utc)
        reconciled: list[str] = []
        for entry in list(self.list_active_entries()):
            sym = entry.symbol.strip().upper()
            if entry.status == "PENDING_LIMIT":
                if sym in active_entry_order_syms:
                    continue
                note = f"RECONCILED_FLAT_PENDING: 0 open non-reduceOnly entry orders for {sym}"
            else:
                if sym in active_pos_syms or sym in all_order_syms:
                    continue
                note = f"RECONCILED_FLAT: provider_truth pos=0, ord=0 for {sym}"
            if grace_sec > 0.0:
                try:
                    updated_dt = datetime.fromisoformat(entry.updated_at_utc)
                    if updated_dt.tzinfo is None:
                        updated_dt = updated_dt.replace(tzinfo=timezone.utc)
                    if (now_dt - updated_dt).total_seconds() < grace_sec:
                        continue
                except (TypeError, ValueError):
                    pass
            merged = entry.model_dump(mode="json")
            merged["status"] = "CANCELLED"
            merged["outcome_notes"] = note
            merged["updated_at_utc"] = _utc_now_iso()
            self._entries[entry.plan_id] = JournalEntry.model_validate(merged)
            reconciled.append(entry.plan_id)
        if reconciled:
            self._persist()
        return reconciled

    def compact_for_snapshot(
        self,
        *,
        max_active: int = 5,
        max_recent_closed: int = 2,
    ) -> dict[str, Any]:
        """Compact representation bounded for `/v1/snapshot` (< 12 KB budget)."""
        active = self.list_active_entries()
        closed = [
            e
            for e in self.list_all_entries()
            if e.status in ("CLOSED", "CANCELLED")
        ]
        active_cards = [
            {
                "plan_id": e.plan_id,
                "symbol": e.symbol,
                "side": e.side,
                "status": e.status,
                "tactic": e.tactic,
                "tier": e.conviction_tier,
                "pillars": e.pillars_passed,
                "order_type": e.order_type,
                "entry_px": e.entry_price,
                "sl_px": e.sl_price,
                "tp_px": e.tp_price,
                "order_id": e.order_id,
                "thesis": e.entry_thesis[:140],
                "tp_plan": e.tp_plan[:110],
                "contingency": e.contingency_plan[:160],
                "updated_at": e.updated_at_utc,
            }
            for e in active[:max_active]
        ]
        recent_closed = [
            {
                "plan_id": e.plan_id,
                "symbol": e.symbol,
                "status": e.status,
                "outcome": e.outcome_notes[:120],
            }
            for e in closed[:max_recent_closed]
        ]
        return {
            "active_count": len(active),
            "closed_count": len(closed),
            "compaction_epochs": len(self._compaction_history),
            "active_plans": active_cards,
            "recent_closed": recent_closed,
        }

    def render_markdown(self) -> str:
        active = self.list_active_entries()
        closed = [
            e
            for e in self.list_all_entries()
            if e.status in ("CLOSED", "CANCELLED")
        ]
        lines: list[str] = [
            "# QuantumEdge Live Trading Journal",
            "",
            f"- **Updated UTC:** `{_utc_now_iso()}`",
            f"- **Active Plans:** `{len(active)}` | **Completed/Cancelled:** `{len(closed)}` | **Compaction Checkpoints:** `{len(self._compaction_history)}`",
            "",
            "## 1. Active Trade Plans (`PENDING_LIMIT` / `ACTIVE` / `PYRAMIDED`)",
        ]
        if not active:
            lines.append("_No active trade plans._")
        else:
            for e in active:
                ctx_str = (
                    json.dumps(e.market_context, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(e.market_context, Mapping)
                    else str(e.market_context)
                )
                lines.extend(
                    [
                        f"### `{e.plan_id}` — `{e.symbol}` ({e.side or 'N/A'} | `{e.status}` | `{e.order_type}`)",
                        f"- **Tactic / Conviction:** `{e.tactic}` | `{e.conviction_tier}` (`{len(e.pillars_passed)}/5`: `{','.join(e.pillars_passed)}`)",
                        f"- **Levels:** entry=`{e.entry_price}` | sl=`{e.sl_price}` | tp=`{e.tp_price}` | order_id=`{e.order_id}`",
                        f"- **Market Context:** `{ctx_str[:260]}`",
                        f"- **Entry Thesis:** {e.entry_thesis}",
                        f"- **TP Plan:** {e.tp_plan}",
                        f"- **Contingency Plan (Plan B & Runaway):** {e.contingency_plan}",
                        f"- **Notes:** {e.outcome_notes or '-'} _(updated `{e.updated_at_utc}`)_",
                        "",
                    ]
                )

        lines.append("## 2. Recent Completed / Cancelled Plans")
        if not closed:
            lines.append("_No closed plans yet._")
        else:
            lines.extend(
                [
                    "| Plan ID | Symbol | Status | Tactic | Tier | Outcome Notes | Updated UTC |",
                    "|---|---|---|---|---|---|---|",
                ]
            )
            for e in closed[:15]:
                notes_clean = e.outcome_notes.replace("|", "/").replace("\n", " ")[:120]
                lines.append(
                    f"| `{e.plan_id}` | `{e.symbol}` | `{e.status}` | `{e.tactic}` | `{e.conviction_tier}` | {notes_clean} | `{e.updated_at_utc}` |"
                )
        lines.append("")
        return "\n".join(lines)

    def backup_to_reports(self, target_dir: Path | str | None = None) -> dict[str, str]:
        dest = Path(target_dir) if target_dir is not None else self.backup_dir
        if dest is None:
            raise ValueError("No backup target directory specified")
        dest.mkdir(parents=True, exist_ok=True)
        if not self.json_path.is_file():
            self._persist()
        out_json = dest / "trading_journal.json"
        out_md = dest / "trading_journal.md"
        shutil.copy2(self.json_path, out_json)
        shutil.copy2(self.md_path, out_md)
        return {"json_path": str(out_json), "md_path": str(out_md)}

    def record_compaction_checkpoint(
        self,
        *,
        epoch: int,
        previous_session_id: str,
        next_session_id: str,
        wakeups_count: int,
        cumulative_tokens: int,
        reason: str,
        backup_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Persist state & optional durable backup before rotating Hermes context window."""
        rec = {
            "epoch": int(epoch),
            "ts_utc": _utc_now_iso(),
            "previous_session_id": previous_session_id,
            "next_session_id": next_session_id,
            "wakeups_count": int(wakeups_count),
            "cumulative_tokens": int(cumulative_tokens),
            "active_plans_preserved": len(self.list_active_entries()),
            "reason": reason,
        }
        self._compaction_history.append(rec)
        self._persist(sync_backup=(backup_dir is None and self.backup_dir is not None))
        if backup_dir is not None:
            rec["backup_paths"] = self.backup_to_reports(backup_dir)
        elif self.backup_dir is not None:
            rec["backup_paths"] = {
                "json_path": str(self.backup_dir / "trading_journal.json"),
                "md_path": str(self.backup_dir / "trading_journal.md"),
            }
        return rec


__all__ = [
    "JournalConvictionTier",
    "JournalEntry",
    "JournalStatus",
    "JournalTactic",
    "TradingJournal",
]
