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
from typing import Any, Callable, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

JournalTactic = Literal[
    "S1_VWAP_PULLBACK",
    "S2_SWEEP_REVERSAL",
    "S3_RANGE_EXTREME",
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
    # Wave 1: Immutable execution truth & post-trade telemetry (system-owned)
    avg_fill_price: float | None = None
    qty: float | None = None
    margin_vst: float | None = None
    leverage: int | None = None
    risk_1r_vst: float | None = None
    initial_sl: float | None = None
    live_sl: float | None = None
    live_tp: float | None = None
    opened_utc: str | None = None
    mfe_r: float = 0.0
    mae_r: float = 0.0
    exit_cause: str = Field(default="", max_length=120)
    result_r: float | None = None
    mfe_capture_pct: float | None = None
    # Semantic / LLM-enrichable fields
    lesson: str = Field(default="", max_length=300)
    hourly_directive: str = Field(default="", max_length=240)
    notes: str = Field(default="", max_length=400)
    invalidation_trigger: str = Field(default="", max_length=240)
    regime_read: str = Field(default="", max_length=300)
    counter_thesis: str = Field(default="", max_length=300)
    # Wave 2 DeepResearch sync & thesis-decay tracking
    pos_rev: int = 0
    peak_mfe_ts_ms: int | None = None
    partial_tp_pct_done: float = 0.0
    active_alarms: list[str] = Field(default_factory=list)
    strategy_epoch_id: str = Field(default="", max_length=32)


IMMUTABLE_EXECUTION_FIELDS: frozenset[str] = frozenset({
    "entry_price",
    "avg_fill_price",
    "qty",
    "margin_vst",
    "leverage",
    "risk_1r_vst",
    "initial_sl",
    "live_sl",
    "live_tp",
    "order_id",
    "side",
    "opened_utc",
})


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

    def upsert_entry(
        self,
        entry: JournalEntry | Mapping[str, Any],
        *,
        owner: Literal["system", "llm"] = "system",
    ) -> JournalEntry:
        if isinstance(entry, JournalEntry):
            validated = entry.model_copy(update={"updated_at_utc": _utc_now_iso()})
        else:
            data = dict(entry)
            plan_id = str(data.get("plan_id") or "").strip()
            existing = self._entries.get(plan_id) if plan_id else None
            if existing is not None:
                prev = existing.model_dump(mode="json")
                if owner == "llm":
                    # Strict write ownership: LLM can NEVER overwrite non-None execution truth
                    for imm_key in IMMUTABLE_EXECUTION_FIELDS:
                        if prev.get(imm_key) is not None:
                            data[imm_key] = prev[imm_key]
                    for keep_sys in ("mfe_r", "mae_r", "exit_cause", "result_r", "mfe_capture_pct"):
                        if prev.get(keep_sys) not in (None, "", 0.0) and data.get(keep_sys) in (None, "", 0.0):
                            data[keep_sys] = prev[keep_sys]
                else:
                    for keep_none in IMMUTABLE_EXECUTION_FIELDS:
                        if data.get(keep_none) is None and prev.get(keep_none) is not None:
                            data[keep_none] = prev[keep_none]
                # Preserve existing non-None SL/TP across partial updates from BOTH system and llm
                for keep_px in ("sl_price", "tp_price"):
                    if data.get(keep_px) is None and prev.get(keep_px) is not None:
                        data[keep_px] = prev[keep_px]
                for keep_str in (
                    "tp_plan", "entry_thesis", "contingency_plan", "outcome_notes",
                    "lesson", "hourly_directive", "notes", "invalidation_trigger",
                    "regime_read", "counter_thesis",
                ):
                    if not str(data.get(keep_str) or "").strip() and str(prev.get(keep_str) or "").strip():
                        data[keep_str] = prev[keep_str]
            data["symbol"] = str(data.get("symbol") or "").strip().upper()
            data["updated_at_utc"] = _utc_now_iso()
            validated = JournalEntry.model_validate(data)
        self._entries[validated.plan_id] = validated
        self._persist()
        return validated

    def update_entry(
        self,
        plan_id: str,
        *,
        owner: Literal["system", "llm"] = "system",
        **updates: Any,
    ) -> JournalEntry:
        existing = self._entries.get(plan_id)
        if existing is None:
            raise KeyError(f"Unknown journal plan_id: {plan_id!r}")
        merged = existing.model_dump(mode="json")
        for key, val in updates.items():
            if val is not None and key in JournalEntry.model_fields:
                if owner == "llm" and key in IMMUTABLE_EXECUTION_FIELDS and merged.get(key) is not None:
                    continue
                if key in (
                    "tp_plan", "entry_thesis", "contingency_plan", "outcome_notes",
                    "order_id", "side", "lesson", "hourly_directive", "notes",
                    "invalidation_trigger", "regime_read", "counter_thesis",
                ) and isinstance(val, str) and not val.strip() and merged.get(key):
                    continue
                merged[key] = val
        if owner == "system" and any(k in updates for k in ("live_sl", "status", "partial_tp_pct_done")):
            merged["pos_rev"] = int(merged.get("pos_rev") or 0) + 1
        merged["updated_at_utc"] = _utc_now_iso()
        updated = JournalEntry.model_validate(merged)
        self._entries[plan_id] = updated
        self._persist()
        return updated

    def find_latest_active(self, symbol: str, side: str | None = None) -> JournalEntry | None:
        sym_u = str(symbol or "").strip().upper()
        side_u = str(side or "").strip().upper() if side else None
        candidates = [
            e for e in self._entries.values()
            if e.symbol == sym_u and e.status in ("PENDING_LIMIT", "ACTIVE", "PYRAMIDED")
            and (side_u is None or e.side is None or e.side == side_u)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda e: e.updated_at_utc, reverse=True)
        return candidates[0]

    def sync_from_watcher(
        self,
        symbol: str,
        *,
        side: str | None = None,
        avg_fill_price: float | None = None,
        qty: float | None = None,
        live_sl: float | None = None,
        mark_price: float | None = None,
        status: JournalStatus | None = None,
    ) -> JournalEntry | None:
        """System-owned 5s Watcher sync: updates fill/SL/MFE/MAE without wiping thesis fields."""
        entry = self.find_latest_active(symbol, side=side)
        if entry is None:
            return None
        updates: dict[str, Any] = {}
        if avg_fill_price is not None and avg_fill_price > 0:
            updates["avg_fill_price"] = round(float(avg_fill_price), 8)
            if entry.entry_price is None:
                updates["entry_price"] = round(float(avg_fill_price), 8)
        if qty is not None and qty > 0:
            updates["qty"] = round(float(qty), 8)
        if live_sl is not None and live_sl > 0:
            updates["live_sl"] = round(float(live_sl), 8)
            updates["sl_price"] = round(float(live_sl), 8)
        if status is not None:
            updates["status"] = status
        ref_entry = avg_fill_price or entry.avg_fill_price or entry.entry_price
        ref_sl = entry.initial_sl or entry.sl_price or live_sl
        eff_side = (side or entry.side or "").upper()
        if (
            mark_price is not None
            and mark_price > 0
            and ref_entry is not None
            and ref_sl is not None
            and abs(float(ref_entry) - float(ref_sl)) > 1e-9
            and eff_side in ("LONG", "SHORT")
        ):
            r_dist = abs(float(ref_entry) - float(ref_sl))
            cur_r = (
                (float(mark_price) - float(ref_entry)) / r_dist
                if eff_side == "LONG"
                else (float(ref_entry) - float(mark_price)) / r_dist
            )
            if cur_r > entry.mfe_r:
                updates["mfe_r"] = round(cur_r, 3)
                updates["peak_mfe_ts_ms"] = int(datetime.now(timezone.utc).timestamp() * 1000)
            if cur_r < entry.mae_r:
                updates["mae_r"] = round(cur_r, 3)
        if not updates:
            return entry
        return self.update_entry(entry.plan_id, owner="system", **updates)

    def format_jpos_lines(self, max_active: int = 4) -> list[str]:
        """Render compact JPOS lines (<= 120 SP tokens per active trade) for v45_p2_dynamic."""
        out: list[str] = []
        for e in self.list_active_entries()[: max(0, int(max_active))]:
            s_ch = (e.side or "?")[:1].upper()
            alm = ",".join(e.active_alarms[:3]) if e.active_alarms else "NONE"
            ep = f"|ep={e.strategy_epoch_id}" if e.strategy_epoch_id else ""
            out.append(
                f"JPOS|{e.symbol}:{s_ch}:rev={e.pos_rev}:st={e.status[:6]}"
                f":px={e.avg_fill_price or e.entry_price}:sl={e.live_sl or e.sl_price}:tp={e.live_tp or e.tp_price}"
                f":mfe={e.mfe_r:+.2f}R:ptp={int(round(e.partial_tp_pct_done * 100))}%:alm={alm}{ep}"
            )
        return out

    def recent_lessons(self, limit: int = 3) -> list[str]:
        closed = [
            e for e in sorted(self._entries.values(), key=lambda x: x.updated_at_utc, reverse=True)
            if e.status in ("CLOSED", "CANCELLED") and (e.lesson.strip() or e.outcome_notes.strip())
        ]
        out: list[str] = []
        for e in closed[: max(0, int(limit))]:
            txt = (e.lesson.strip() or e.outcome_notes.strip())[:72]
            r_tag = f"{e.result_r:+.1f}R" if e.result_r is not None else e.status[:3]
            out.append(f"{e.symbol}({r_tag}):{txt}")
        return out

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
        on_position_closed: Callable[[JournalEntry], None] | None = None,
    ) -> list[str]:
        """Reconcile stale plans when exchange shows pos=0 and ord=0.

        Unfilled `PENDING_LIMIT` entries become `CANCELLED`; previously filled
        `ACTIVE` / `PYRAMIDED` positions become `CLOSED` (`RECONCILED_FLAT`).
        """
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
        closed_entries: list[JournalEntry] = []
        for entry in list(self.list_active_entries()):
            sym = entry.symbol.strip().upper()
            was_filled_pos = entry.status in ("ACTIVE", "PYRAMIDED")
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
            if was_filled_pos:
                merged["status"] = "CLOSED"
                merged["exit_cause"] = str(merged.get("exit_cause") or "RECONCILED_FLAT")
            else:
                merged["status"] = "CANCELLED"
            merged["outcome_notes"] = note
            merged["pos_rev"] = int(merged.get("pos_rev") or 0) + 1
            merged["updated_at_utc"] = _utc_now_iso()
            validated = JournalEntry.model_validate(merged)
            self._entries[entry.plan_id] = validated
            reconciled.append(entry.plan_id)
            if was_filled_pos:
                closed_entries.append(validated)
        if reconciled:
            self._persist()
        if on_position_closed is not None:
            for c_ent in closed_entries:
                try:
                    on_position_closed(c_ent)
                except Exception:
                    pass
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

    def _merge_from_disk(self) -> None:
        """Merge newer/missing entries from shared `trading_journal.json` so multi-process writers never wipe each other."""
        if not self.json_path.is_file():
            return
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        except Exception:
            return
        disk_entries = raw.get("entries")
        items: list[Mapping[str, Any]] = []
        if isinstance(disk_entries, list):
            items = [x for x in disk_entries if isinstance(x, Mapping)]
        elif isinstance(disk_entries, Mapping):
            items = [x for x in disk_entries.values() if isinstance(x, Mapping)]
        for payload in items:
            try:
                disk_ent = JournalEntry.model_validate(dict(payload))
            except Exception:
                continue
            mem_ent = self._entries.get(disk_ent.plan_id)
            if mem_ent is None or str(disk_ent.updated_at_utc) >= str(mem_ent.updated_at_utc):
                self._entries[disk_ent.plan_id] = disk_ent

    def render_markdown(self) -> str:
        self._merge_from_disk()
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
        self._merge_from_disk()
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
