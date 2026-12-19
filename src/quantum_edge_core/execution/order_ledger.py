"""SQLite WAL OrderLedger and OrderThesisFSMStore for idempotent orders & thesis lifecycle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import math
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

from quantum_edge_core.execution.storage_policy import (
    CANONICAL_SSD_DURABLE_PATHS,
    apply_sqlite_wal_pragmas,
)


_ACTION_SHORT = {
    "OPEN_LONG": "ol",
    "OPEN_SHORT": "os",
    "CLOSE_LONG": "cl",
    "CLOSE_SHORT": "cs",
    "HOLD": "hd",
}


def _utc_now(now_utc: datetime | None = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _utc_now_iso(now_utc: datetime | None = None) -> str:
    return _utc_now(now_utc).isoformat()


def _norm_symbol(symbol: str) -> str:
    s = str(symbol or "").strip().split(":")[0]
    return s.replace("/", "").replace("-", "").upper()


class OrderThesisState(str, Enum):
    """Canonical lifecycle states for an execution thesis per symbol."""

    FLAT = "FLAT"
    PENDING_LIMIT = "PENDING_LIMIT"
    OPEN_UNPROTECTED = "OPEN_UNPROTECTED"
    OPEN_PROTECTED = "OPEN_PROTECTED"
    CLOSING = "CLOSING"
    RECONCILING = "RECONCILING"


ALLOWED_FSM_TRANSITIONS: dict[OrderThesisState, frozenset[OrderThesisState]] = {
    OrderThesisState.FLAT: frozenset(
        {
            OrderThesisState.PENDING_LIMIT,
            OrderThesisState.OPEN_UNPROTECTED,
            OrderThesisState.OPEN_PROTECTED,
            OrderThesisState.RECONCILING,
        }
    ),
    OrderThesisState.PENDING_LIMIT: frozenset(
        {
            OrderThesisState.FLAT,
            OrderThesisState.OPEN_UNPROTECTED,
            OrderThesisState.OPEN_PROTECTED,
            OrderThesisState.RECONCILING,
        }
    ),
    OrderThesisState.OPEN_UNPROTECTED: frozenset(
        {
            OrderThesisState.OPEN_PROTECTED,
            OrderThesisState.CLOSING,
            OrderThesisState.FLAT,
            OrderThesisState.RECONCILING,
        }
    ),
    OrderThesisState.OPEN_PROTECTED: frozenset(
        {
            OrderThesisState.OPEN_UNPROTECTED,
            OrderThesisState.CLOSING,
            OrderThesisState.FLAT,
            OrderThesisState.RECONCILING,
        }
    ),
    OrderThesisState.CLOSING: frozenset(
        {
            OrderThesisState.FLAT,
            OrderThesisState.RECONCILING,
            OrderThesisState.OPEN_UNPROTECTED,
            OrderThesisState.OPEN_PROTECTED,
        }
    ),
    OrderThesisState.RECONCILING: frozenset(
        {
            OrderThesisState.FLAT,
            OrderThesisState.PENDING_LIMIT,
            OrderThesisState.OPEN_UNPROTECTED,
            OrderThesisState.OPEN_PROTECTED,
            OrderThesisState.CLOSING,
        }
    ),
}


class OrderLedger:
    """Tracks order lifecycle in SQLite WAL to prevent duplicate submissions on retry/timeout."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
            apply_sqlite_wal_pragmas(self._memory_conn)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        apply_sqlite_wal_pragmas(conn)
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS orders (
                        client_order_id TEXT PRIMARY KEY,
                        decision_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        action TEXT NOT NULL,
                        status TEXT NOT NULL,
                        exchange_order_id TEXT,
                        error TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute("""CREATE TABLE IF NOT EXISTS closed_trades (
                    trade_id TEXT PRIMARY KEY, decision_id TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
                    entry_order_id TEXT, exit_order_id TEXT, entry_price REAL, exit_price REAL, qty REAL,
                    notional_vst REAL, gross_pnl_vst REAL, fees_vst REAL, funding_vst REAL, slippage_bps REAL,
                    realized_net_pnl_vst REAL NOT NULL, exit_reason TEXT, mfe_bps REAL, mae_bps REAL,
                    opened_at_utc TEXT, closed_at_utc TEXT NOT NULL)""")
                cols = {r[1] for r in conn.execute("PRAGMA table_info(orders)")}
                for name in ("filled_qty", "avg_price"):
                    if name not in cols:
                        conn.execute(f"ALTER TABLE orders ADD COLUMN {name} REAL")
                conn.commit()
            finally:
                if self._memory_conn is None:
                    conn.close()

    def record_closed_trade(self, rec: Mapping[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                columns = [r[1] for r in conn.execute("PRAGMA table_info(closed_trades)")]
                conn.execute("INSERT OR IGNORE INTO closed_trades (" + ",".join(columns) + ") VALUES (" + ",".join("?" for _ in columns) + ")", [rec.get(k) for k in columns])
                conn.commit()
            finally:
                if self._memory_conn is None:
                    conn.close()

    def list_closed_trades(self, symbols: Sequence[str] | None = None, since_utc: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if symbols is not None:
            if not symbols:
                return []
            clauses.append("symbol IN (" + ",".join("?" for _ in symbols) + ")")
            params.extend(symbols)
        if since_utc:
            clauses.append("closed_at_utc >= ?")
            params.append(since_utc)
        with self._lock:
            conn = self._connect()
            try:
                return [dict(r) for r in conn.execute("SELECT * FROM closed_trades" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY closed_at_utc", params)]
            finally:
                if self._memory_conn is None:
                    conn.close()

    @staticmethod
    def make_client_order_id(decision_id: str, symbol: str, action: str) -> str:
        """Build a deterministic BingX-safe clientOrderId (prefix 'qe-', <= 36 chars)."""
        sym_clean = re.sub(r"[^A-Za-z0-9]", "", symbol).lower()[:8] or "sym"
        act_code = _ACTION_SHORT.get(
            action.upper(),
            re.sub(r"[^A-Za-z0-9]", "", action).lower()[:3] or "act",
        )
        digest = hashlib.sha256(
            f"{decision_id}|{symbol.upper()}|{action.upper()}".encode("utf-8")
        ).hexdigest()[:16]
        coid = f"qe-{sym_clean}-{act_code}-{digest}"
        return coid[:36]

    def reserve(
        self,
        client_order_id: str,
        decision_id: str,
        symbol: str,
        action: str,
    ) -> bool:
        """Atomically reserve client_order_id as PENDING. Returns False if already present."""
        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO orders (
                        client_order_id, decision_id, symbol, action,
                        status, exchange_order_id, error, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, 'PENDING', NULL, NULL, ?, ?)
                    """,
                    (client_order_id, decision_id, symbol, action, now, now),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False
            finally:
                if self._memory_conn is None:
                    conn.close()

    def update_status(
        self,
        client_order_id: str,
        status: str,
        exchange_order_id: str | None = None,
        error: str | None = None,
        *,
        filled_qty: float | None = None,
        avg_price: float | None = None,
    ) -> None:
        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE orders
                    SET status = ?,
                        exchange_order_id = COALESCE(?, exchange_order_id),
                        error = ?, filled_qty = COALESCE(?, filled_qty), avg_price = COALESCE(?, avg_price),
                        updated_at = ?
                    WHERE client_order_id = ?
                    """,
                    (status, exchange_order_id, error, filled_qty, avg_price, now, client_order_id),
                )
                conn.commit()
            finally:
                if self._memory_conn is None:
                    conn.close()

    def get(self, client_order_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM orders WHERE client_order_id = ?",
                    (client_order_id,),
                ).fetchone()
                return dict(row) if row is not None else None
            finally:
                if self._memory_conn is None:
                    conn.close()


class OrderThesisFSMStore:
    """SQLite WAL state machine enforcing single-active-thesis per symbol & exchange reconciliation."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path if db_path is not None else CANONICAL_SSD_DURABLE_PATHS["lean_orders"]
        self.db_path = str(raw_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.db_path,
            timeout=15.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            apply_sqlite_wal_pragmas(self._conn)
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS order_thesis_fsm (
                    symbol TEXT PRIMARY KEY,
                    thesis_id TEXT,
                    decision_id TEXT,
                    direction TEXT,
                    state TEXT NOT NULL,
                    entry_order_id TEXT,
                    client_order_id TEXT,
                    limit_expires_at_utc TEXT,
                    reason TEXT,
                    opened_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            # Preserve legacy symbol-only rows while allowing a separate record per leg.
            pk = [r[1] for r in self._conn.execute("PRAGMA table_info(order_thesis_fsm)") if r[5]]
            if pk == ["symbol"]:
                self._conn.execute("ALTER TABLE order_thesis_fsm RENAME TO order_thesis_fsm_legacy")
                self._conn.execute("""CREATE TABLE order_thesis_fsm (
                    symbol TEXT NOT NULL, thesis_id TEXT, decision_id TEXT,
                    direction TEXT NOT NULL DEFAULT '', state TEXT NOT NULL,
                    entry_order_id TEXT, client_order_id TEXT, limit_expires_at_utc TEXT,
                    reason TEXT, opened_at_utc TEXT, updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY(symbol, direction))""")
                self._conn.execute("""INSERT INTO order_thesis_fsm
                    SELECT symbol, thesis_id, decision_id, COALESCE(direction, ''), state,
                    entry_order_id, client_order_id, limit_expires_at_utc, reason,
                    opened_at_utc, updated_at_utc FROM order_thesis_fsm_legacy""")
                self._conn.execute("DROP TABLE order_thesis_fsm_legacy")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_order_thesis_fsm_state ON order_thesis_fsm(state, limit_expires_at_utc)"
            )
            columns = {r[1] for r in self._conn.execute("PRAGMA table_info(order_thesis_fsm)")}
            for name in ("dca_level", "max_dca_levels"):
                if name not in columns:
                    self._conn.execute(f"ALTER TABLE order_thesis_fsm ADD COLUMN {name} INTEGER NOT NULL DEFAULT 1")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS dca_entries (
                    client_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, direction TEXT NOT NULL,
                    margin REAL NOT NULL, leverage INTEGER NOT NULL, status TEXT NOT NULL,
                    order_id TEXT, filled_qty REAL NOT NULL DEFAULT 0, avg_price REAL
                )
            """)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> OrderThesisFSMStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get_record(self, symbol: str, side: str | None = None) -> dict[str, Any] | None:
        sym = _norm_symbol(symbol)
        with self._lock:
            query = "SELECT * FROM order_thesis_fsm WHERE symbol = ?"
            args: tuple[Any, ...] = (sym,)
            if side is not None:
                query += " AND direction = ?"
                args += (side.upper(),)
            query += " ORDER BY (state != 'FLAT') DESC LIMIT 1"
            row = self._conn.execute(query, args).fetchone()
            if row is None:
                return None
            record = dict(row)
            fills = self._conn.execute("""
                SELECT order_id, filled_qty, avg_price FROM dca_entries
                WHERE symbol=? AND direction=? AND status='FILLED' ORDER BY rowid
            """, (sym, record["direction"])).fetchall()
            if fills:
                qty = sum(fill["filled_qty"] for fill in fills)
                record["dca_filled_qty"] = qty
                record["dca_avg_price"] = sum(fill["filled_qty"] * fill["avg_price"] for fill in fills) / qty
                record["dca_order_ids"] = [fill["order_id"] for fill in fills if fill["order_id"]]
            return record

    def get_state(self, symbol: str, side: str | None = None) -> OrderThesisState:
        rec = self.get_record(symbol, side)
        if rec is None:
            return OrderThesisState.FLAT
        return OrderThesisState(rec["state"])

    def has_active_thesis(self, symbol: str, side: str | None = None) -> bool:
        with self._lock:
            sql = "SELECT 1 FROM order_thesis_fsm WHERE symbol=? AND state != 'FLAT'"
            args: tuple[Any, ...] = (_norm_symbol(symbol),)
            if side is not None:
                sql += " AND direction IN (?, '')"
                args += (side.upper(),)
            return self._conn.execute(sql + " LIMIT 1", args).fetchone() is not None

    def open_thesis(
        self,
        *,
        symbol: str,
        thesis_id: str,
        direction: str,
        initial_state: OrderThesisState | str = OrderThesisState.PENDING_LIMIT,
        decision_id: str | None = None,
        entry_order_id: str | None = None,
        client_order_id: str | None = None,
        ttl_sec: float = 1200.0,
        now_utc: datetime | None = None,
        replace_pending_limit: bool = False,
        max_open_legs: int | None = None,
        observed_legs: set[tuple[str, str]] | None = None,
        allow_hedge: bool = False,
        allow_same_side_dca: bool = False,
        max_dca_levels: int = 4,
        capital_budget_vst: float | None = None,
        entry_margin_vst: float = 0.0,
        leverage: int = 1,
        position_margins: Mapping[tuple[str, str], float] | None = None,
        open_entry_margin: float = 0.0,
        allow_concurrent_dca_grid: bool = False,
    ) -> dict[str, Any]:
        """Open an active thesis on a FLAT symbol (raises ValueError if another thesis is active)."""
        sym = _norm_symbol(symbol)
        target = OrderThesisState(initial_state)
        if target not in ALLOWED_FSM_TRANSITIONS[OrderThesisState.FLAT]:
            raise ValueError(
                f"Illegal initial thesis state from FLAT for {sym}: {target.value}"
            )
        now = _utc_now(now_utc)
        now_iso = now.isoformat()
        exp_iso = (
            (now + timedelta(seconds=max(0.0, float(ttl_sec)))).isoformat()
            if target == OrderThesisState.PENDING_LIMIT
            else None
        )
        dir_norm = str(direction or "").strip().upper() or "LONG"

        if allow_same_side_dca and not allow_hedge:
            raise ValueError("DCA requires side-aware thesis tracking")
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM order_thesis_fsm WHERE symbol = ? AND state != 'FLAT' "
                + ("AND direction IN (?, '') " if allow_hedge else "") + "LIMIT 1",
                (sym, dir_norm) if allow_hedge else (sym,),
            ).fetchone()
            if row is not None:
                cur_state = OrderThesisState(row["state"])
                if cur_state != OrderThesisState.FLAT:
                    if allow_same_side_dca and row["direction"] == dir_norm:
                        if row["dca_level"] >= min(max_dca_levels, row["max_dca_levels"]):
                            raise ValueError("MAX_DCA_LEVELS_REACHED")
                        if cur_state not in (OrderThesisState.OPEN_PROTECTED, OrderThesisState.OPEN_UNPROTECTED):
                            raise ValueError("DCA_LEG_NOT_OPEN")
                    elif replace_pending_limit and not allow_hedge and cur_state == OrderThesisState.PENDING_LIMIT:
                        if row['direction'] != dir_norm:
                            self._conn.execute("DELETE FROM order_thesis_fsm WHERE symbol=? AND direction=?", (sym, row['direction']))
                    else:
                        self._conn.rollback()
                        raise ValueError(
                            f"SINGLE_ACTIVE_THESIS_VIOLATION: {sym} already in state {cur_state.value} "
                            f"(thesis_id={row['thesis_id']})"
                        )
            if max_open_legs is not None:
                occupied = set(observed_legs or ())
                occupied.update((r[0], r[1]) for r in self._conn.execute(
                    "SELECT symbol, direction FROM order_thesis_fsm WHERE state != 'FLAT'"
                ))
                if len(occupied) >= max_open_legs:
                    raise ValueError("MAX_OPEN_POSITIONS_REACHED")
            if capital_budget_vst is not None and allow_same_side_dca:
                if not client_order_id or entry_margin_vst <= 0:
                    raise ValueError("DCA_RESERVATION_DATA_MISSING")
                if allow_concurrent_dca_grid and row is not None and row["direction"] == dir_norm:
                    other_pending = self._conn.execute(
                        "SELECT 1 FROM dca_entries WHERE status = 'PENDING' AND (symbol != ? OR direction != ?)",
                        (sym, dir_norm),
                    ).fetchone()
                    if other_pending:
                        raise ValueError("DCA_ENTRY_RECONCILIATION_REQUIRED")
                    pending_rows = self._conn.execute(
                        "SELECT margin FROM dca_entries WHERE status = 'PENDING' AND symbol = ? AND direction = ?",
                        (sym, dir_norm),
                    ).fetchall()
                    pending_count = len(pending_rows)
                    if row["dca_level"] + pending_count >= min(max_dca_levels, row["max_dca_levels"]):
                        raise ValueError("MAX_DCA_LEVELS_REACHED")
                    pending_margin = sum(float(r["margin"]) for r in pending_rows)
                    effective_open_margin = max(float(open_entry_margin), pending_margin)
                else:
                    if self._conn.execute("SELECT 1 FROM dca_entries WHERE status = 'PENDING'").fetchone():
                        raise ValueError("DCA_ENTRY_RECONCILIATION_REQUIRED")
                    effective_open_margin = float(open_entry_margin)
                committed = dict(position_margins or {})
                for leg in self._conn.execute("""
                    SELECT symbol, direction, SUM(margin) AS margin FROM dca_entries
                    WHERE status = 'FILLED' GROUP BY symbol, direction
                """):
                    key = (leg["symbol"], leg["direction"])
                    committed[key] = max(committed.get(key, 0), leg["margin"])
                projected = sum(committed.values()) + effective_open_margin + entry_margin_vst
                if not 0 < projected <= capital_budget_vst:
                    raise ValueError("CAPITAL_BUDGET_EXCEEDED")
                self._conn.execute(
                    "INSERT INTO dca_entries(client_id,symbol,direction,margin,leverage,status) VALUES (?,?,?,?,?,'PENDING')",
                    (client_order_id, sym, dir_norm, entry_margin_vst, leverage),
                )
                if row is not None:
                    return dict(row)
            elif allow_same_side_dca and row is not None:
                self._conn.execute("""
                    UPDATE order_thesis_fsm SET dca_level=dca_level+1, entry_order_id=?,
                        client_order_id=?, updated_at_utc=? WHERE symbol=? AND direction=?
                """, (entry_order_id, client_order_id, now_iso, sym, dir_norm))
                return dict(self._conn.execute(
                    "SELECT * FROM order_thesis_fsm WHERE symbol=? AND direction=?", (sym, dir_norm)
                ).fetchone())
            self._conn.execute(
                """
                INSERT INTO order_thesis_fsm (
                    symbol, thesis_id, decision_id, direction, state,
                    entry_order_id, client_order_id, limit_expires_at_utc,
                    reason, opened_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, direction) DO UPDATE SET
                    thesis_id = excluded.thesis_id,
                    decision_id = excluded.decision_id,
                    direction = excluded.direction,
                    state = excluded.state,
                    entry_order_id = excluded.entry_order_id,
                    client_order_id = excluded.client_order_id,
                    limit_expires_at_utc = excluded.limit_expires_at_utc,
                    reason = excluded.reason,
                    opened_at_utc = excluded.opened_at_utc,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    sym,
                    str(thesis_id),
                    decision_id or str(thesis_id),
                    dir_norm,
                    target.value,
                    entry_order_id,
                    client_order_id,
                    exp_iso,
                    "OPEN_THESIS",
                    now_iso,
                    now_iso,
                ),
            )
            self._conn.execute("""
                UPDATE order_thesis_fsm SET dca_level=?, max_dca_levels=? WHERE symbol=? AND direction=?
            """, (0 if capital_budget_vst is not None else 1,
                  max_dca_levels if allow_same_side_dca else 1, sym, dir_norm))
            self._conn.commit()
            out = self._conn.execute(
                "SELECT * FROM order_thesis_fsm WHERE symbol = ? AND direction = ?", (sym, dir_norm)
            ).fetchone()
            return dict(out) if out is not None else {}

    def dca_entry(self, client_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM dca_entries WHERE client_id=?", (client_id,)).fetchone()
            return dict(row) if row else None

    def settle_dca_entry(
        self, client_id: str, *, order_id: str | None = None, filled_qty: float = 0,
        avg_price: float | None = None, terminal: bool = False,
    ) -> None:
        """Settle once using confirmed venue facts. A partial live order remains reserved."""
        if not math.isfinite(filled_qty) or filled_qty < 0:
            raise ValueError("Invalid fill quantity")
        if filled_qty and (avg_price is None or not math.isfinite(avg_price) or avg_price <= 0):
            raise ValueError("Invalid fill price")
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            entry = self._conn.execute("SELECT * FROM dca_entries WHERE client_id=?", (client_id,)).fetchone()
            if entry is None or entry["status"] != "PENDING":
                return
            if not terminal:
                if order_id:
                    self._conn.execute("UPDATE dca_entries SET order_id=? WHERE client_id=?", (order_id, client_id))
                return
            key = (entry["symbol"], entry["direction"])
            if filled_qty > 0 and avg_price is not None:
                self._conn.execute("""
                    UPDATE dca_entries SET status='FILLED', order_id=COALESCE(?,order_id),
                        filled_qty=?, avg_price=?, margin=? WHERE client_id=?
                """, (order_id, filled_qty, avg_price, filled_qty * avg_price / entry["leverage"], client_id))
                self._conn.execute("""
                    UPDATE order_thesis_fsm SET dca_level=dca_level+1,
                        state=CASE WHEN state IN ('PENDING_LIMIT','RECONCILING') THEN 'OPEN_UNPROTECTED' ELSE state END,
                        entry_order_id=COALESCE(?,entry_order_id), updated_at_utc=?
                    WHERE symbol=? AND direction=?
                """, (order_id, _utc_now_iso(), *key))
            elif filled_qty == 0:
                self._conn.execute("UPDATE dca_entries SET status='REJECTED' WHERE client_id=?", (client_id,))
                self._conn.execute("""
                    UPDATE order_thesis_fsm SET state='FLAT' WHERE symbol=? AND direction=? AND dca_level=0
                """, key)

    def release_dca_leg(self, symbol: str, side: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute("""
                UPDATE dca_entries SET status='CLOSED' WHERE symbol=? AND direction=? AND status='FILLED'
            """, (_norm_symbol(symbol), side))
            self._conn.execute("""
                UPDATE order_thesis_fsm SET state='FLAT', dca_level=0, updated_at_utc=?
                WHERE symbol=? AND direction=?
            """, (_utc_now_iso(), _norm_symbol(symbol), side))

    def attach_order_id(
        self,
        symbol: str,
        side: str | None,
        entry_order_id: str | None,
        *,
        now_utc: datetime | None = None,
    ) -> bool:
        """Persist exchange entry_order_id onto an active FSM leg (including PENDING_LIMIT)."""
        if not entry_order_id:
            return False
        sym = _norm_symbol(symbol)
        now_iso = _utc_now_iso(now_utc)
        with self._lock, self._conn:
            if side is not None:
                cur = self._conn.execute(
                    """
                    UPDATE order_thesis_fsm
                    SET entry_order_id = ?, updated_at_utc = ?
                    WHERE symbol = ? AND direction = ?
                    """,
                    (str(entry_order_id), now_iso, sym, side.upper()),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE order_thesis_fsm
                    SET entry_order_id = ?, updated_at_utc = ?
                    WHERE symbol = ? AND state != 'FLAT'
                    """,
                    (str(entry_order_id), now_iso, sym),
                )
            return cur.rowcount > 0

    def transition(
        self,
        symbol: str,
        target_state: OrderThesisState | str,
        *,
        reason: str = "",
        entry_order_id: str | None = None,
        now_utc: datetime | None = None,
        side: str | None = None,
    ) -> dict[str, Any]:
        """Validate and persist state transition according to ALLOWED_FSM_TRANSITIONS."""
        sym = _norm_symbol(symbol)
        dst = OrderThesisState(target_state)
        now_iso = _utc_now_iso(now_utc)

        with self._lock:
            query = "SELECT * FROM order_thesis_fsm WHERE symbol = ?"
            args: tuple[Any, ...] = (sym,)
            if side is not None:
                query += " AND direction = ?"
                args += (side.upper(),)
            row = self._conn.execute(query + " ORDER BY (state != 'FLAT') DESC LIMIT 1", args).fetchone()
            cur = OrderThesisState(row["state"]) if row is not None else OrderThesisState.FLAT
            if dst not in ALLOWED_FSM_TRANSITIONS[cur]:
                raise ValueError(
                    f"Illegal FSM transition for {sym}: {cur.value} -> {dst.value}"
                )
            prev_thesis_id = row["thesis_id"] if row is not None else None
            exp_iso = (
                None
                if dst != OrderThesisState.PENDING_LIMIT
                else (row["limit_expires_at_utc"] if row is not None else None)
            )
            if row is None:
                self._conn.execute(
                    """
                    INSERT INTO order_thesis_fsm (
                        symbol, thesis_id, decision_id, direction, state,
                        entry_order_id, client_order_id, limit_expires_at_utc,
                        reason, opened_at_utc, updated_at_utc
                    ) VALUES (?, NULL, NULL, ?, ?, ?, NULL, ?, ?, ?, ?)
                    """,
                    (sym, side.upper() if side else '', dst.value, entry_order_id, exp_iso, reason, now_iso, now_iso),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE order_thesis_fsm
                    SET state = ?,
                        entry_order_id = COALESCE(?, entry_order_id),
                        limit_expires_at_utc = ?,
                        reason = ?,
                        updated_at_utc = ?
                    WHERE symbol = ? AND direction = ?
                    """,
                    (dst.value, entry_order_id, exp_iso, reason, now_iso, sym, row['direction']),
                )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM order_thesis_fsm WHERE symbol = ? AND direction = ?", (sym, row['direction'] if row is not None else (side.upper() if side else ''))
            ).fetchone()
            res = dict(updated) if updated is not None else {"symbol": sym, "state": dst.value}
            res["previous_state"] = cur.value
            res["previous_thesis_id"] = prev_thesis_id
            return res

    def list_expired_pending_limits(
        self, now_utc: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Return all PENDING_LIMIT records whose TTL has elapsed."""
        now_iso = _utc_now_iso(now_utc)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM order_thesis_fsm
                WHERE state = ?
                  AND limit_expires_at_utc IS NOT NULL
                  AND limit_expires_at_utc <= ?
                ORDER BY limit_expires_at_utc ASC
                """,
                (OrderThesisState.PENDING_LIMIT.value, now_iso),
            ).fetchall()
            return [dict(r) for r in rows]

    def _reconcile_legs(self, positions: Sequence[Mapping[str, Any]], orders: Sequence[Mapping[str, Any]],
                        allowed_symbols: Sequence[str] | None, *, now_utc: datetime | None) -> list[dict[str, Any]]:
        allowed = {_norm_symbol(s) for s in allowed_symbols} if allowed_symbols is not None else None
        def key(obj: Mapping[str, Any]) -> tuple[str, str]:
            sym = _norm_symbol(str(obj.get('symbol') or ''))
            side = str(obj.get('positionSide') or obj.get('side') or '').upper()
            return sym, side if side in ('LONG', 'SHORT') else ''
        pos = {key(p) for p in positions if float(p.get('contracts') or 0) > 0}
        by_leg: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
        unknown: set[str] = set()
        for order in orders:
            sym, side = key(order)
            if not side:
                unknown.add(sym)
            else:
                by_leg.setdefault((sym, side), []).append(order)
        with self._lock:
            rows = [dict(r) for r in self._conn.execute("SELECT * FROM order_thesis_fsm WHERE state != 'FLAT'")]
            reserved_legs = {tuple(row) for row in self._conn.execute(
                "SELECT symbol,direction FROM dca_entries WHERE status='PENDING'"
            )}
        keys = pos | set(by_leg) | {(r['symbol'], r['direction']) for r in rows}
        events: list[dict[str, Any]] = []
        for sym, side in sorted(keys):
            if not sym or side not in ('LONG', 'SHORT') or (allowed is not None and sym not in allowed):
                continue
            rec = self.get_record(sym, side)
            cur = OrderThesisState(rec['state']) if rec else OrderThesisState.FLAT
            leg_orders = by_leg.get((sym, side), [])
            has_sl = any('STOP' in str(o.get('rawType') or o.get('type') or '').upper() and 'PROFIT' not in str(o.get('rawType') or o.get('type') or '').upper() for o in leg_orders)
            has_entry = any(o.get('reduceOnly') is not True and str(o.get('rawType') or o.get('type') or '').upper() == 'LIMIT' for o in leg_orders)
            if (sym, side) in pos:
                dst = OrderThesisState.OPEN_PROTECTED if has_sl else OrderThesisState.OPEN_UNPROTECTED
            elif has_entry:
                dst = OrderThesisState.PENDING_LIMIT
            elif sym in unknown:
                continue
            else:
                if (sym, side) in reserved_legs:
                    continue
                if cur == OrderThesisState.RECONCILING and rec and rec.get('reason') == 'SUBMISSION_OUTCOME_UNKNOWN':
                    continue
                # A submitted order can be absent from a stale exchange snapshot.
                # Retain its reservation until its TTL has elapsed.
                if cur == OrderThesisState.PENDING_LIMIT and rec and rec.get('limit_expires_at_utc') and rec['limit_expires_at_utc'] > _utc_now_iso(now_utc):
                    continue
                dst = OrderThesisState.FLAT
            if cur == dst:
                continue
            if dst not in ALLOWED_FSM_TRANSITIONS[cur]:
                self.transition(sym, OrderThesisState.RECONCILING, side=side, reason='RECONCILE_INTERMEDIATE', now_utc=now_utc)
            self.transition(sym, dst, side=side, reason=f'RECONCILED:{cur.value}->{dst.value}', now_utc=now_utc)
            events.append({'symbol': sym, 'side': side, 'thesis_id': rec.get('thesis_id') if rec else None,
                           'from_state': cur.value, 'to_state': dst.value,
                           'expired_thesis': cur == OrderThesisState.PENDING_LIMIT and dst == OrderThesisState.FLAT,
                           'closed_position': cur in (OrderThesisState.OPEN_PROTECTED, OrderThesisState.OPEN_UNPROTECTED, OrderThesisState.CLOSING) and dst == OrderThesisState.FLAT})
        return events

    def reconcile_with_exchange(
        self,
        open_positions: Sequence[Mapping[str, Any]],
        open_orders: Sequence[Mapping[str, Any]],
        allowed_symbols: Sequence[str] | None = None,
        *,
        now_utc: datetime | None = None,
        allow_hedge: bool = False,
    ) -> list[dict[str, Any]]:
        """Reconcile SQLite FSM state against live/mock exchange positions and orders."""
        if allow_hedge:
            return self._reconcile_legs(open_positions, open_orders, allowed_symbols, now_utc=now_utc)
        allowed_set = (
            {_norm_symbol(s) for s in allowed_symbols if str(s).strip()}
            if allowed_symbols is not None
            else None
        )

        pos_by_sym: dict[str, Mapping[str, Any]] = {}
        for p in open_positions or []:
            sym = _norm_symbol(str(p.get("symbol") or ""))
            if not sym or (allowed_set is not None and sym not in allowed_set):
                continue
            if float(p.get("contracts") or 0.0) > 0:
                pos_by_sym[sym] = p

        orders_by_sym: dict[str, list[Mapping[str, Any]]] = {}
        for o in open_orders or []:
            sym = _norm_symbol(str(o.get("symbol") or ""))
            if not sym or (allowed_set is not None and sym not in allowed_set):
                continue
            orders_by_sym.setdefault(sym, []).append(o)

        with self._lock:
            tracked_rows = self._conn.execute(
                "SELECT * FROM order_thesis_fsm WHERE state != ?",
                (OrderThesisState.FLAT.value,),
            ).fetchall()
        tracked_syms = {
            _norm_symbol(r["symbol"])
            for r in tracked_rows
            if allowed_set is None or _norm_symbol(r["symbol"]) in allowed_set
        }

        all_syms = sorted(tracked_syms | set(pos_by_sym.keys()) | set(orders_by_sym.keys()))
        events: list[dict[str, Any]] = []

        for sym in all_syms:
            cur_rec = self.get_record(sym)
            cur_state = (
                OrderThesisState(cur_rec["state"])
                if cur_rec is not None
                else OrderThesisState.FLAT
            )
            cur_thesis_id = cur_rec.get("thesis_id") if cur_rec is not None else None
            sym_orders = orders_by_sym.get(sym) or []

            has_pos = sym in pos_by_sym
            has_sl = any(
                "STOP" in str(o.get("rawType") or o.get("type") or "").upper()
                and "PROFIT" not in str(o.get("rawType") or o.get("type") or "").upper()
                for o in sym_orders
            )
            has_entry_limit = any(
                o.get("reduceOnly") is not True
                and str(o.get("rawType") or o.get("type") or "").upper() == "LIMIT"
                for o in sym_orders
            )

            if has_pos:
                desired = (
                    OrderThesisState.OPEN_PROTECTED
                    if has_sl
                    else OrderThesisState.OPEN_UNPROTECTED
                )
            elif has_entry_limit:
                desired = OrderThesisState.PENDING_LIMIT
            else:
                desired = OrderThesisState.FLAT

            if cur_state == desired:
                continue

            if desired not in ALLOWED_FSM_TRANSITIONS[cur_state]:
                self.transition(
                    sym,
                    OrderThesisState.RECONCILING,
                    reason="RECONCILE_INTERMEDIATE",
                    now_utc=now_utc,
                )
            self.transition(
                sym,
                desired,
                reason=f"RECONCILED:{cur_state.value}->{desired.value}",
                now_utc=now_utc,
            )
            events.append(
                {
                    "symbol": sym,
                    "thesis_id": cur_thesis_id,
                    "from_state": cur_state.value,
                    "to_state": desired.value,
                    "expired_thesis": (
                        cur_state == OrderThesisState.PENDING_LIMIT
                        and desired == OrderThesisState.FLAT
                    ),
                    "closed_position": (
                        cur_state
                        in (
                            OrderThesisState.OPEN_PROTECTED,
                            OrderThesisState.OPEN_UNPROTECTED,
                            OrderThesisState.CLOSING,
                        )
                        and desired == OrderThesisState.FLAT
                    ),
                }
            )
        return events


__all__ = [
    "ALLOWED_FSM_TRANSITIONS",
    "OrderLedger",
    "OrderThesisFSMStore",
    "OrderThesisState",
]

# Lock accounting shares OrderLedger's connection and transaction boundary.
LOCK_GROUPS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lock_groups (
 symbol TEXT PRIMARY KEY, lock_id TEXT NOT NULL, state TEXT NOT NULL, primary_side TEXT,
 initial_primary_notional_vst REAL NOT NULL, lock_opened_ts_ms INTEGER,
 realized_gross_vst REAL DEFAULT 0, realized_bank_vst REAL DEFAULT 0,
 reserved_bank_vst REAL DEFAULT 0, cumulative_fees_vst REAL DEFAULT 0,
 cumulative_funding_signed_vst REAL DEFAULT 0, avwap_lock_num REAL DEFAULT 0,
 avwap_lock_den REAL DEFAULT 0, last_trim_side TEXT, last_trim_price REAL,
 last_step_ts_ms INTEGER, last_trim_ts_ms INTEGER, policy_seq INTEGER DEFAULT 0,
 policy_json TEXT, policy_expires_at_ms INTEGER, updated_at_utc TEXT,
 last_reconciled_ts_ms INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS lock_cashflow_events (
 event_uid TEXT PRIMARY KEY, symbol TEXT NOT NULL, lock_id TEXT NOT NULL,
 event_kind TEXT CHECK(event_kind IN ('FILL_OPEN','FILL_CLOSE','FUNDING_FEE','TRADING_FEE')),
 side TEXT, qty REAL, price REAL, gross_pnl_vst REAL, fee_vst REAL,
 funding_signed_vst REAL, order_id TEXT, ts_ms INTEGER, recorded_at_utc TEXT);
CREATE INDEX IF NOT EXISTS idx_lock_cf_symbol_ts ON lock_cashflow_events(symbol,ts_ms);
"""


@dataclass(frozen=True, slots=True)
class LockAccountingSnapshot:
    symbol: str
    lock_id: str
    state: str
    initial_primary_notional_vst: float
    long_qty: float
    long_avg: float
    long_upnl: float
    short_qty: float
    short_avg: float
    short_upnl: float
    unrealized_total: float
    realized_gross: float
    funding_signed: float
    fees_cum: float
    est_exit_cost: float
    p_mark_vst: float
    p_liq_vst: float
    lock_debt_vst: float
    realized_bank_avail_vst: float
    delta_0: float
    delta_g: float
    lock_gap_bps: float
    avwap_lock: float | None
    gross_notional_vst: float
    policy_seq: int
    policy_expires_at_ms: int | None


class LockLedgerV1:
    """Persistent signed cashflows. Fees are positive costs, funding is signed income."""

    def __init__(self, order_ledger: OrderLedger):
        self.orders = order_ledger
        with self.transaction() as conn:
            for statement in LOCK_GROUPS_SCHEMA_SQL.split(";"):
                if statement.strip():
                    conn.execute(statement)

    @contextmanager
    def transaction(self):
        with self.orders._lock:
            conn = self.orders._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                if self.orders._memory_conn is None:
                    conn.close()

    @staticmethod
    def _finite(*values):
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Lock accounting requires finite values")

    def ensure_lock_group(self, symbol, primary_side, initial_primary_notional_vst, now_ms, initial_state="SINGLE_LEG"):
        self._finite(initial_primary_notional_vst, now_ms)
        if initial_primary_notional_vst < 0 or primary_side not in ("LONG", "SHORT"):
            raise ValueError("Invalid primary leg")
        with self.transaction() as conn:
            conn.execute("""INSERT OR IGNORE INTO lock_groups
                (symbol,lock_id,state,primary_side,initial_primary_notional_vst,lock_opened_ts_ms,updated_at_utc)
                VALUES (?,?,?,?,?,?,?)""", (symbol, uuid.uuid4().hex, initial_state, primary_side,
                                           initial_primary_notional_vst, now_ms, _utc_now_iso()))
        return self.get_lock_group(symbol)

    def get_lock_group(self, symbol):
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM lock_groups WHERE symbol=?", (symbol,)).fetchone()
            return dict(row) if row else None

    def set_lock_state(self, symbol, state, *, policy_seq=None, policy_json=None,
                       policy_expires_at_ms=None, last_step_ts_ms=None):
        with self.transaction() as conn:
            conn.execute("""UPDATE lock_groups SET state=?, policy_seq=COALESCE(?,policy_seq),
                policy_json=COALESCE(?,policy_json), policy_expires_at_ms=COALESCE(?,policy_expires_at_ms),
                last_step_ts_ms=COALESCE(?,last_step_ts_ms), updated_at_utc=? WHERE symbol=?""",
                (state, policy_seq, policy_json, policy_expires_at_ms, last_step_ts_ms, _utc_now_iso(), symbol))

    def reserve_bank(self, symbol, amount_vst):
        self._finite(amount_vst)
        if amount_vst < 0:
            raise ValueError("Negative reservation")
        with self.transaction() as conn:
            return conn.execute("""UPDATE lock_groups SET reserved_bank_vst=reserved_bank_vst+?
                WHERE symbol=? AND ? <= MAX(0,realized_bank_vst-reserved_bank_vst)""",
                (amount_vst, symbol, amount_vst)).rowcount == 1

    def release_bank(self, symbol, amount_vst):
        self._finite(amount_vst)
        if amount_vst < 0:
            raise ValueError("Negative release")
        with self.transaction() as conn:
            conn.execute("UPDATE lock_groups SET reserved_bank_vst=MAX(0,reserved_bank_vst-?) WHERE symbol=?",
                         (amount_vst, symbol))

    def record_cashflow_idempotent(self, event_uid, symbol, event_kind, ts_ms, side=None,
                                  qty=0., price=0., gross_pnl_vst=0., fee_vst=0.,
                                  funding_signed_vst=0., order_id=None, is_losing_leg_trim=False,
                                  *, closed_trade=None):
        """Requires ensure_lock_group first. Optional closed_trade is committed atomically."""
        self._finite(qty, price, gross_pnl_vst, fee_vst, funding_signed_vst, ts_ms)
        if qty < 0 or price < 0:
            raise ValueError("Negative fill")
        with self.transaction() as conn:
            group = conn.execute("SELECT * FROM lock_groups WHERE symbol=?", (symbol,)).fetchone()
            if group is None:
                raise ValueError("Call ensure_lock_group before recording cashflows")
            inserted = conn.execute("INSERT INTO lock_cashflow_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(event_uid) DO NOTHING",
                (event_uid, symbol, group["lock_id"], event_kind, side, qty, price, gross_pnl_vst,
                 abs(fee_vst), funding_signed_vst, order_id, ts_ms, _utc_now_iso())).rowcount
            if not inserted:
                return False
            gross = gross_pnl_vst if event_kind == "FILL_CLOSE" else 0
            net = gross - abs(fee_vst)
            bank_delta = net if event_kind == "FILL_CLOSE" and (net > 0 or is_losing_leg_trim) else 0
            avwap_num_delta = (float(qty) * float(price)) if (event_kind == "FILL_OPEN" and qty > 0 and price > 0) else 0.0
            avwap_den_delta = float(qty) if (event_kind == "FILL_OPEN" and qty > 0 and price > 0) else 0.0
            conn.execute("""UPDATE lock_groups SET realized_gross_vst=realized_gross_vst+?,
                cumulative_fees_vst=cumulative_fees_vst+?,
                cumulative_funding_signed_vst=cumulative_funding_signed_vst+?,
                realized_bank_vst=MAX(0,realized_bank_vst+?),
                avwap_lock_num=avwap_lock_num+?,
                avwap_lock_den=avwap_lock_den+?,
                last_reconciled_ts_ms=MAX(last_reconciled_ts_ms,?), updated_at_utc=? WHERE symbol=?""",
                (gross, abs(fee_vst), funding_signed_vst, bank_delta, avwap_num_delta, avwap_den_delta, ts_ms, _utc_now_iso(), symbol))
            if is_losing_leg_trim:
                conn.execute("""UPDATE lock_groups SET last_trim_side=?,last_trim_price=?,last_trim_ts_ms=?
                    WHERE symbol=?""", (side, price, ts_ms, symbol))
            if closed_trade:
                columns = list(closed_trade)
                conn.execute("INSERT OR IGNORE INTO closed_trades (" + ",".join(columns) +
                             ") VALUES (" + ",".join("?" for _ in columns) + ")", list(closed_trade.values()))
            return True

    def update_avwap_lock(self, symbol, typical_price, bar_volume):
        self._finite(typical_price, bar_volume)
        if typical_price <= 0 or bar_volume < 0:
            raise ValueError("Invalid VWAP sample")
        with self.transaction() as conn:
            conn.execute("""UPDATE lock_groups SET avwap_lock_num=avwap_lock_num+?,
                avwap_lock_den=avwap_lock_den+? WHERE symbol=?""",
                (typical_price * bar_volume, bar_volume, symbol))
            row = conn.execute("SELECT avwap_lock_num,avwap_lock_den FROM lock_groups WHERE symbol=?", (symbol,)).fetchone()
            return row[0] / row[1] if row and row[1] else None

    def compute_snapshot(self, symbol, mark_price, long_qty, long_avg, short_qty, short_avg,
                         spread_bps, taker_fee_bps=5., exit_slip_bps=2.):
        self._finite(mark_price, long_qty, long_avg, short_qty, short_avg, spread_bps, taker_fee_bps, exit_slip_bps)
        if mark_price <= 0 or min(long_qty, short_qty, taker_fee_bps, exit_slip_bps) < 0:
            raise ValueError("Invalid snapshot")
        g = self.get_lock_group(symbol)
        if g is None:
            raise ValueError("Unknown lock")
        ul = (mark_price-long_avg)*long_qty if long_qty > 0 and long_avg > 0 else 0.
        us = (short_avg-mark_price)*short_qty if short_qty > 0 and short_avg > 0 else 0.
        nl, ns = long_qty*mark_price, short_qty*mark_price
        cost = (nl+ns)*(taker_fee_bps+.5*max(0.,spread_bps)+exit_slip_bps)/10000
        pm = ul+us+g["realized_gross_vst"]+g["cumulative_funding_signed_vst"]-g["cumulative_fees_vst"]
        return LockAccountingSnapshot(symbol,g["lock_id"],g["state"],g["initial_primary_notional_vst"],
            long_qty,long_avg,ul,short_qty,short_avg,us,ul+us,g["realized_gross_vst"],
            g["cumulative_funding_signed_vst"],g["cumulative_fees_vst"],cost,pm,pm-cost,max(0.,cost-pm),
            max(0.,g["realized_bank_vst"]-g["reserved_bank_vst"]),
            (nl-ns)/max(g["initial_primary_notional_vst"],1e-9),(nl-ns)/max(nl+ns,1e-9),
            (long_avg-short_avg)/mark_price*10000 if long_qty and short_qty else 0.,
            g["avwap_lock_num"]/g["avwap_lock_den"] if g["avwap_lock_den"] else None,
            nl+ns,g["policy_seq"],g["policy_expires_at_ms"])

    @staticmethod
    def compute_cross_risk_pct(positions_by_symbol, cross_equity_vst, mmr_by_symbol, closing_fee_rate=.0005):
        LockLedgerV1._finite(cross_equity_vst, closing_fee_rate)
        for symbol, position in positions_by_symbol.items():
            LockLedgerV1._finite(position["long_qty"], position["short_qty"], position["mark_price"], mmr_by_symbol[symbol])
            if min(position["long_qty"], position["short_qty"], position["mark_price"], mmr_by_symbol[symbol]) < 0:
                raise ValueError("Negative cross exposure")
        if cross_equity_vst <= 0:
            raise ValueError("Positive cross equity required")
        return sum((p["long_qty"]+p["short_qty"])*p["mark_price"]*
                   (mmr_by_symbol[sym]+closing_fee_rate) for sym,p in positions_by_symbol.items())/cross_equity_vst*100

    @staticmethod
    def compute_profit_funded_trim_qty(*, losing_leg_qty, entry_price, mark_price, bank_avail_vst,
                                      side, qty_step, min_bank_vst=25., alloc_alpha=.70,
                                      max_trim_frac=.25, maker_fee_bps=2.):
        LockLedgerV1._finite(losing_leg_qty, entry_price, mark_price, bank_avail_vst, qty_step,
                             min_bank_vst, alloc_alpha, max_trim_frac, maker_fee_bps)
        if min_bank_vst < 0 or maker_fee_bps < 0 or not .6 <= alloc_alpha <= .8 or not 0 <= max_trim_frac <= .25 or qty_step <= 0 or side not in ("LONG","SHORT"):
            raise ValueError("Invalid trim policy")
        if bank_avail_vst < min_bank_vst or losing_leg_qty <= 0 or mark_price <= 0:
            return 0.
        unit = max(0.,(entry_price-mark_price)*(1 if side=="LONG" else -1))+mark_price*maker_fee_bps/10000
        if unit <= 0:
            return 0.
        q = min(max_trim_frac*losing_leg_qty,alloc_alpha*bank_avail_vst/unit)
        return float((Decimal(str(q))/Decimal(str(qty_step))).to_integral_value(rounding=ROUND_FLOOR)*Decimal(str(qty_step)))
