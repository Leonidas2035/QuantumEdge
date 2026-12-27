"""3-Layer PrefixContextAssembler for Gemini 4 Implicit Caching, SQLite WAL ThesisMemoryStore, and RAM SnapshotStore."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping

from quantum_edge_core.contracts.optimization import ForecastBundleV1, TradeDecisionV2
from quantum_edge_core.execution.market_context_serializer import (
    MarketContextSerializer,
    resolve_tf_hierarchy,
)
from quantum_edge_core.execution.risk_guard import RiskConfig
from quantum_edge_core.execution.storage_policy import (
    CANONICAL_SSD_DURABLE_PATHS,
    apply_sqlite_wal_pragmas,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    extract_account_risk_limits,
    format_btc_leader_line,
    format_btc_liqmap_line,
    format_external_advisory_line,
    format_forecast_for_prompt,
    format_market_feature_line,
    format_scenario_line,
    leg_availability,
    format_tactical_indicators_line,
    serialize_stage2_candidate,
)
from quantum_edge_core.execution.analytics_enricher import format_struct_v1_line
from quantum_edge_core.orchestrator.prompts import (
    SHARK_CROSS_HEDGE_ADDENDUM,
    build_p0_static_prefix,
    build_p0_v45_constitution,
)
from quantum_edge_ml.model_router.backends.transport import ImageAttachment
from quantum_edge_ml.model_router.router.cache import ImplicitCacheEvictionMonitor

THESIS_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS theses (
    thesis_id               TEXT PRIMARY KEY,
    symbol                  TEXT NOT NULL,
    direction               TEXT NOT NULL,
    opened_at_utc           TEXT NOT NULL,
    evidence_refs_json      TEXT NOT NULL,
    invalidation_json       TEXT NOT NULL,
    target_zones_json       TEXT NOT NULL,
    confidence              REAL NOT NULL,
    position_state          TEXT NOT NULL, -- ACTIVE | CLOSED | INVALIDATED | EXPIRED
    last_confirmed_seq      INTEGER NOT NULL,
    expires_at_utc          TEXT NOT NULL,
    summary_text            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_theses_state ON theses(position_state, opened_at_utc);
"""


_LOCK_STATE_CODES: dict[str, str] = {
    "SINGLE_LEG": "SL",
    "SL": "SL",
    "LOCK_RANGE_SCALP": "RS",
    "RS": "RS",
    "LOCK_TREND_UNLOCK": "TU",
    "TU": "TU",
    "PANIC_LOCK": "PL",
    "PL": "PL",
    "EXITING": "EX",
    "CLOSE_LOCK_PROFIT": "EX",
    "EX": "EX",
    "RECONCILING": "RC",
    "RC": "RC",
    "FLAT": "FL",
    "FL": "FL",
}


def _fmt_compact(val: Any, decimals: int = 2, *, strip_leading_zero: bool = True) -> str:
    if val is None:
        return "na"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "na"
    if num == 0.0:
        return "0"
    if abs(num) >= 100:
        return f"{num:.0f}"
    if abs(num) >= 10:
        s = f"{num:.1f}".rstrip("0").rstrip(".")
        return s
    s = f"{num:.{decimals}f}".rstrip("0").rstrip(".")
    if strip_leading_zero:
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
    return s


def format_lock_state_wire(
    snap: Any,
    *,
    vwap_d: float | None = None,
    vwap_z: float | None = None,
    avwap_lock: float | None = None,
    funding_8h_bps: float | None = None,
) -> str:
    """Render compact LOCK_STATE wire line (<= 300 ASCII chars, <= 80 SP tokens)."""
    get = (lambda k, d=None: snap.get(k, d)) if isinstance(snap, Mapping) else (lambda k, d=None: getattr(snap, k, d))
    sym = str(get("symbol", "UNKNOWN")).upper()
    raw_st = str(get("state", "FL")).upper()
    st = _LOCK_STATE_CODES.get(raw_st, "FL")
    lq = _fmt_compact(get("long_qty", 0.0), 2)
    lp = _fmt_compact(get("long_avg", get("long_avg_px", 0.0)), 4)
    lu = _fmt_compact(get("long_upnl", 0.0), 1)
    sq = _fmt_compact(get("short_qty", 0.0), 2)
    sp = _fmt_compact(get("short_avg", get("short_avg_px", 0.0)), 4)
    su = _fmt_compact(get("short_upnl", 0.0), 1)
    d0 = _fmt_compact(get("delta_0", 0.0), 2)
    dg = _fmt_compact(get("delta_g", 0.0), 2)
    pliq = _fmt_compact(get("p_liq_vst", 0.0), 1)
    bank = _fmt_compact(get("realized_bank_avail_vst", 0.0), 1)
    vw = _fmt_compact(vwap_d if vwap_d is not None else get("vwap_d", 0.0), 4)
    vz = _fmt_compact(vwap_z if vwap_z is not None else get("vwap_z", 0.0), 2)
    avw = _fmt_compact(avwap_lock if avwap_lock is not None else get("avwap_lock", 0.0), 4)
    f8h = _fmt_compact(funding_8h_bps if funding_8h_bps is not None else get("funding_8h_bps", 0.0), 1)
    return f"LOCK_STATE|{sym}|{st}|{lq},{lp},{lu}|{sq},{sp},{su}|{d0},{dg}|{pliq},{bank}|{vw},{vz},{avw}|{f8h}"


def format_acc_risk_wire(account_risk_ctx: Mapping[str, Any]) -> str:
    """Render compact ACC_RISK wire line (<= 65 SP tokens)."""
    eq = _fmt_compact(account_risk_ctx.get("equity_vst", account_risk_ctx.get("eq", 0.0)), 1)
    av = _fmt_compact(account_risk_ctx.get("avail_vst", account_risk_ctx.get("avail", 0.0)), 1)
    cr = _fmt_compact(account_risk_ctx.get("cross_risk_pct", account_risk_ctx.get("cr", 0.0)), 1)
    liq = _fmt_compact(account_risk_ctx.get("min_liq_distance_pct", account_risk_ctx.get("liqMin")), 1)
    dd = _fmt_compact(account_risk_ctx.get("drawdown_pct", account_risk_ctx.get("dd", 0.0)), 1)
    f24 = _fmt_compact(account_risk_ctx.get("funding_24h_vst", account_risk_ctx.get("f24h", 0.0)), 1)
    locks = int(account_risk_ctx.get("active_locks", account_risk_ctx.get("locks", 0)) or 0)
    return f"ACC_RISK|eq={eq}|avail={av}|cr={cr}%|liqMin={liq}|dd={dd}%|f24h={f24}|locks={locks}"


class ResyncMode(str, Enum):
    """Stateful checkpoint/delta synchronization mode."""

    CACHE_HIT = "CACHE_HIT"
    LOCAL_RECONSTRUCT = "LOCAL_RECONSTRUCT"
    RESYNC = "RESYNC"


class ThesisMemoryStore:
    """Append-only SQLite WAL store for active trading theses (<= 800 tokens in P1)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        is_mem = str(db_path) == ":memory:"
        self.db_path = (
            Path(":memory:")
            if is_mem
            else (
                Path(db_path)
                if db_path is not None
                else CANONICAL_SSD_DURABLE_PATHS["thesis_memory"]
            )
        )
        if not is_mem:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:" if is_mem else str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if not is_mem:
                apply_sqlite_wal_pragmas(self._conn)
            self._conn.executescript(THESIS_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ThesisMemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _close_active_locked(
        self,
        symbol: str,
        side: str | None = None,
        *,
        new_state: str = "CLOSED",
        exclude_thesis_id: str | None = None,
    ) -> int:
        sym = str(symbol or "").strip().upper()
        side_norm = str(side).strip().upper() if side else None
        state_norm = str(new_state or "CLOSED").strip().upper()
        clauses = ["position_state = 'ACTIVE'", "symbol = ?"]
        params: list[Any] = [state_norm, sym]
        if side_norm and side_norm in ("LONG", "SHORT"):
            clauses.append("direction = ?")
            params.append(side_norm)
        if exclude_thesis_id:
            clauses.append("thesis_id != ?")
            params.append(str(exclude_thesis_id))
        cur = self._conn.execute(
            f"UPDATE theses SET position_state = ? WHERE {' AND '.join(clauses)}",
            params,
        )
        return int(cur.rowcount)

    def close_active_for_leg(
        self,
        symbol: str,
        side: str | None = None,
        *,
        new_state: str = "CLOSED",
    ) -> int:
        """Close/invalidate all prior ACTIVE theses for ``(symbol, side)`` to prevent phantom ACTIVE leaks."""
        with self._lock:
            updated = self._close_active_locked(symbol, side, new_state=new_state)
            self._conn.commit()
            return updated

    def upsert_from_decision(
        self,
        *,
        decision_id: str,
        decision: TradeDecisionV2,
        snapshot_id: str,
        seq: int = 0,
        ttl_hours: int = 12,
    ) -> None:
        _ = snapshot_id
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=ttl_hours)
        state = "ACTIVE"
        t_status_u = str(getattr(decision, "thesis_status", "") or "").upper()
        if decision.action in ("CLOSE_LONG", "CLOSE_SHORT") or t_status_u == "CLOSED":
            state = "CLOSED"
        elif t_status_u == "INVALIDATED":
            state = "INVALIDATED"
        direction = (
            "LONG"
            if "LONG" in decision.action
            else ("SHORT" if "SHORT" in decision.action else "FLAT")
        )
        sym_norm = str(decision.symbol or "").strip().upper()
        leg_side = direction if direction in ("LONG", "SHORT") else None
        with self._lock:
            if state in ("CLOSED", "INVALIDATED"):
                self._close_active_locked(
                    sym_norm,
                    leg_side,
                    new_state=state,
                    exclude_thesis_id=decision_id,
                )
            elif decision.action in ("OPEN_LONG", "OPEN_SHORT") and leg_side is not None:
                self._close_active_locked(
                    sym_norm,
                    leg_side,
                    new_state="CLOSED",
                    exclude_thesis_id=decision_id,
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO theses (
                    thesis_id, symbol, direction, opened_at_utc, evidence_refs_json,
                    invalidation_json, target_zones_json, confidence, position_state,
                    last_confirmed_seq, expires_at_utc, summary_text
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    decision_id,
                    sym_norm,
                    direction,
                    now.isoformat(),
                    json.dumps(decision.evidence_refs, sort_keys=True),
                    json.dumps(
                        {"invalidation_price": decision.invalidation_price, "sl": decision.sl_price},
                        sort_keys=True,
                    ),
                    json.dumps(
                        {"tp": decision.tp_price, "entry": decision.entry_price},
                        sort_keys=True,
                    ),
                    float(decision.confidence),
                    state,
                    seq,
                    expires.isoformat(),
                    f"{decision.primary_edge} | CT:{decision.counter_thesis}"[:260],
                ),
            )
            self._conn.commit()

    def get_active_invalidation(self, symbol: str, side: str | None = None) -> float | None:
        with self._lock:
            row = self._conn.execute("SELECT invalidation_json FROM theses WHERE symbol=? AND position_state='ACTIVE' " + ("AND direction=? " if side else "") + "ORDER BY opened_at_utc DESC LIMIT 1", (symbol, side) if side else (symbol,)).fetchone()
        value = json.loads(row[0]).get("invalidation_price") if row else None
        return float(value) if value is not None and float(value) > 0 else None

    def compact_expired(self, now_utc: datetime | None = None) -> int:
        """Expire stale ACTIVE theses during hourly RESYNC without breaking intra-hour append-only."""
        now_iso = (now_utc or datetime.now(timezone.utc)).isoformat()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE theses SET position_state = 'EXPIRED' WHERE position_state = 'ACTIVE' AND expires_at_utc <= ?",
                (now_iso,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def mark_expired_by_symbol(
        self,
        symbol: str,
        *,
        thesis_id: str | None = None,
        new_state: str = "EXPIRED",
    ) -> int:
        """Mark phantom ACTIVE theses as EXPIRED/CLOSED upon stale-limit cancel or FSM reconciliation."""
        sym = str(symbol or "").strip().upper()
        state_norm = str(new_state or "EXPIRED").strip().upper()
        with self._lock:
            if thesis_id:
                cur = self._conn.execute(
                    "UPDATE theses SET position_state = ? WHERE position_state = 'ACTIVE' AND (thesis_id = ? OR symbol = ?)",
                    (state_norm, str(thesis_id), sym),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE theses SET position_state = ? WHERE position_state = 'ACTIVE' AND symbol = ?",
                    (state_norm, sym),
                )
            self._conn.commit()
            return int(cur.rowcount)

    def render_append_only_block(self, max_active: int = 4, max_closed: int = 3) -> str:
        """Render deterministic append-only block (new active entries strictly at the tail)."""
        with self._lock:
            active = self._conn.execute(
                "SELECT * FROM theses WHERE position_state='ACTIVE' ORDER BY opened_at_utc ASC LIMIT ?",
                (max_active,),
            ).fetchall()
            closed = self._conn.execute(
                "SELECT * FROM theses WHERE position_state!='ACTIVE' ORDER BY opened_at_utc DESC LIMIT ?",
                (max_closed,),
            ).fetchall()
        rows = list(reversed(closed)) + list(active)
        if not rows:
            return "THESIS_MEMORY_V1:EMPTY"
        lines = ["THESIS_MEMORY_V1|id,sym,dir,state,conf,inv,tgt,summary"]
        for r in rows:
            lines.append(
                f"{r['thesis_id']}|{r['symbol']}|{r['direction']}|{r['position_state']}|"
                f"{r['confidence']:.2f}|{r['invalidation_json']}|{r['target_zones_json']}|{r['summary_text']}"
            )
        return "\n".join(lines)

    def max_rowid(self) -> int:
        """Return monotonic SQLite rowid watermark for checkpointing P1 without clock drift."""
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM theses").fetchone()
            return int(row[0]) if row is not None else 0

    def render_intra_hour_delta_block(self, *, since_rowid: int, max_rows: int = 12) -> str:
        """Render theses inserted/updated AFTER the current P1 checkpoint for P2 injection."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM theses WHERE rowid > ? ORDER BY rowid ASC LIMIT ?",
                (int(since_rowid), int(max_rows)),
            ).fetchall()
        if not rows:
            return ""
        lines = ["INTRA_HOUR_THESIS_DELTA|id,sym,dir,state,conf,inv,tgt,summary"]
        for r in rows:
            lines.append(
                f"{r['thesis_id']}|{r['symbol']}|{r['direction']}|{r['position_state']}|"
                f"{r['confidence']:.2f}|{r['invalidation_json']}|{r['target_zones_json']}|{r['summary_text']}"
            )
        return "\n".join(lines)


@dataclass(slots=True)
class CheckpointState:
    """In-RAM checkpoint state for hourly P1 macro prefix stability."""

    snapshot_id: str
    hour_bucket: int
    base_seq: int
    last_seq: int
    base_hash: str
    p1_text: str
    regime_signature: str
    thesis_watermark: int = 0


class SnapshotStore:
    """RAM-only Checkpoint/Delta state machine + ImplicitCacheEvictionMonitor."""

    def __init__(
        self,
        max_consecutive_misses: int = 3,
        eviction_monitor: ImplicitCacheEvictionMonitor | None = None,
    ) -> None:
        self._checkpoint: CheckpointState | None = None
        self.eviction_monitor = eviction_monitor or ImplicitCacheEvictionMonitor(
            max_consecutive_stage2_misses=max_consecutive_misses
        )

    @property
    def max_consecutive_misses(self) -> int:
        return self.eviction_monitor.max_consecutive_stage2_misses

    def resolve_mode(
        self,
        *,
        now_ts: float,
        current_seq: int,
        regime_signature: str,
        expected_base_hash: str | None = None,
    ) -> ResyncMode:
        hour_bucket = int(now_ts // 3600)
        cp = self._checkpoint
        if cp is None:
            return ResyncMode.RESYNC
        if cp.hour_bucket != hour_bucket or cp.regime_signature != regime_signature:
            return ResyncMode.RESYNC
        if current_seq < cp.last_seq:
            return ResyncMode.RESYNC
        if expected_base_hash and expected_base_hash != cp.base_hash:
            return ResyncMode.RESYNC
        if self.eviction_monitor.alert_active:
            return ResyncMode.RESYNC
        if current_seq > cp.last_seq:
            return ResyncMode.LOCAL_RECONSTRUCT
        return ResyncMode.CACHE_HIT

    def commit_checkpoint(
        self,
        *,
        snapshot_id: str,
        now_ts: float,
        seq: int,
        p1_text: str,
        regime_signature: str,
        thesis_watermark: int = 0,
    ) -> CheckpointState:
        b_hash = hashlib.sha256(p1_text.encode("utf-8")).hexdigest()[:16]
        self._checkpoint = CheckpointState(
            snapshot_id=snapshot_id,
            hour_bucket=int(now_ts // 3600),
            base_seq=seq,
            last_seq=seq,
            base_hash=b_hash,
            p1_text=p1_text,
            regime_signature=regime_signature,
            thesis_watermark=int(thesis_watermark),
        )
        self.eviction_monitor.reset_misses()
        return self._checkpoint

    def advance_seq(self, seq: int) -> None:
        if self._checkpoint is not None:
            self._checkpoint.last_seq = max(self._checkpoint.last_seq, seq)

    def observe_cache_result(
        self,
        cache_read_tokens: int | None,
        *,
        prompt_tokens: int | None = None,
        stage: str = "stage2_drill",
    ) -> bool:
        """Delegate cache observation to the single ImplicitCacheEvictionMonitor."""
        if self._checkpoint is None:
            return False
        return self.eviction_monitor.observe(
            prompt_tokens, cache_read_tokens, stage=stage
        )

    @property
    def current(self) -> CheckpointState | None:
        return self._checkpoint


_SP_TOKEN_ESTIMATOR: Any = None


def estimate_sp_tokens_pessimistic(text: str) -> int:
    """Pessimistic SentencePiece estimator (split_digits=True: each digit & symbol = 1 token)."""
    if not text:
        return 0
    toks = 0
    for m in re.finditer(r"[0-9]|[A-Za-z_]+|[^\sA-Za-z0-9_]", text):
        s = m.group(0)
        toks += 1 if len(s) == 1 else max(1, (len(s) + 3) // 4)
    return toks


def format_flow_v1_line(
    symbol: str,
    ctx: Mapping[str, Any] | None = None,
    *,
    flow_obj: Any | None = None,
) -> str:
    """Render canonical V5 FLOW_V1 wire line (~91 SP)."""
    from quantum_edge_core.contracts.optimization import MicrostructureFlowV1

    if isinstance(flow_obj, MicrostructureFlowV1):
        return flow_obj.to_compact_prompt_line()
    micro = (ctx or {}).get("microstructure_and_liquidity") or {}
    of = micro.get("orderflow") or {}
    metrics = of.get("metrics") if isinstance(of.get("metrics"), Mapping) else {}
    src = flow_obj if isinstance(flow_obj, Mapping) else {**metrics, **of}
    vpin_pct = float(src.get("vpin_pct") if src.get("vpin_pct") is not None else 50.0)
    vpin_pct = max(0.0, min(100.0, vpin_pct))
    tier = str(src.get("vpin_tier") or ("H" if vpin_pct >= 85.0 else ("M" if vpin_pct >= 50.0 else "L")))
    if tier not in ("L", "M", "H"):
        tier = "M"
    abs_side = str(src.get("absorption_side") or "NONE").upper()
    if abs_side not in ("NONE", "BID", "ASK"):
        abs_side = "NONE"
    model = MicrostructureFlowV1(
        symbol=str(symbol).upper(),
        signal_feed_source="BINGX_MAINNET_WS",
        ofi5_z=float(src.get("ofi5_z") or 0.0),
        imbalance_weighted=max(
            -1.0, min(1.0, float(src.get("imbalance_weighted", src.get("imbalance", 0.0)) or 0.0))
        ),
        cvd_usd_5m=float(src.get("cvd_usd_5m", src.get("cvd_usd_window", 0.0)) or 0.0),
        cvd_ratio_60s=max(-1.0, min(1.0, float(src.get("cvd_ratio_60s") or 0.0))),
        cvd_z_5m=float(src.get("cvd_z_5m", src.get("z_cvd_5m", 0.0)) or 0.0),
        vpin_pct=vpin_pct,
        vpin_tier=tier,  # type: ignore[arg-type]
        hawkes_ratio=max(0.0, float(src.get("hawkes_ratio") or 1.0)),
        absorption_score=max(0.0, min(1.0, float(src.get("absorption_score") or 0.0))),
        absorption_side=abs_side,  # type: ignore[arg-type]
        nearest_bid_wall_px=src.get("nearest_bid_wall_px"),
        nearest_bid_wall_age_sec=src.get("nearest_bid_wall_age_sec"),
        nearest_ask_wall_px=src.get("nearest_ask_wall_px"),
        nearest_ask_wall_age_sec=src.get("nearest_ask_wall_age_sec"),
    )
    return model.to_compact_prompt_line()


def format_feat_v1_line(
    symbol: str,
    feat_obj: Any | None = None,
    ctx: Mapping[str, Any] | None = None,
    *,
    btc_4h_bps: float | None = None,
) -> str:
    """Render canonical V5 FEAT_V1 wire line (~83 SP)."""
    micro = (ctx or {}).get("microstructure_and_liquidity") or {}
    mf = micro.get("market_features") or {}
    if isinstance(feat_obj, Mapping):
        src = {**mf, **feat_obj}
    elif feat_obj is not None and hasattr(feat_obj, "model_dump"):
        src = {**mf, **feat_obj.model_dump()}
    else:
        src = dict(mf)
    derivs = (ctx or {}).get("derivatives") or {}
    oi = src.get("oi_current", derivs.get("open_interest"))
    oi_str = f"{float(oi) / 1e6:.1f}M" if oi is not None and float(oi) > 0 else "NA"
    d1h = src.get("oi_delta_1h_pct")
    d4h = src.get("oi_delta_4h_pct")
    quad = str(src.get("oi_price_quadrant") or "NEUTRAL")
    fz = float(src.get("funding_z", derivs.get("funding_z", 0.0)) or 0.0)
    real_oi = "Y" if bool(src.get("liqmap_used_real_oi", False)) else "N"
    beta = float(src.get("beta_to_btc", 1.0) or 1.0)
    corr = float(src.get("corr_to_btc", 0.0) or 0.0)
    ra4h = float(src.get("resid_alpha_4h_bps", 0.0) or 0.0)
    b4 = float(btc_4h_bps if btc_4h_bps is not None else (src.get("btc_4h_bps") or 0.0))
    return (
        f"FEAT_V1|{str(symbol).upper()}"
        f"|oi={oi_str}"
        f"|d1h={f'{float(d1h):+.1f}%' if d1h is not None else 'NA'}"
        f"|d4h={f'{float(d4h):+.1f}%' if d4h is not None else 'NA'}"
        f"|quad={quad}"
        f"|fz={fz:+.1f}"
        f"|real_oi={real_oi}"
        f"|b={beta:.2f}"
        f"|c={corr:.2f}"
        f"|ra4h={ra4h:+.0f}"
        f"|btc4h={b4:+.0f}"
    )


def format_forecast_v1_line(symbol: str, forecast: Any | None = None) -> str:
    """Render canonical V5 FORECAST_V1 wire line (~122 SP)."""
    if forecast is None:
        return f"FORECAST_V1|{str(symbol).upper()}|15m|reg=NA|vol=NA|q=NA|tb=NA|mfe=NA|mae=NA|aci=NA"
    fc = forecast.model_dump() if hasattr(forecast, "model_dump") else dict(forecast)
    rp = fc.get("regime_probs") or {}
    q = fc.get("return_quantiles_bps") or {}
    bp = fc.get("barrier_probs") or {}
    mfe = fc.get("expected_mfe_bps") or {}
    mae = fc.get("expected_mae_bps") or {}
    aci = fc.get("aci_interval_bps") or fc.get("conformal_interval_bps")
    vol = fc.get("cond_vol_bps", 0.0)
    reg_s = f"{float(rp.get('UP', 0.33)):.2f}/{float(rp.get('RANGE', 0.34)):.2f}/{float(rp.get('DOWN', 0.33)):.2f}"
    q_s = f"{float(q.get('q10', 0.0)):+.0f}/{float(q.get('q50', 0.0)):+.0f}/{float(q.get('q90', 0.0)):+.0f}"
    tb_s = f"{float(bp.get('up_first', 0.33)):.2f}/{float(bp.get('down_first', 0.33)):.2f}/{float(bp.get('neither', 0.34)):.2f}"
    mfe_s = f"{float(mfe.get('q50', 0.0)):.0f}/{float(mfe.get('q90', 0.0)):.0f}"
    mae_s = f"{float(mae.get('q50', 0.0)):.0f}/{float(mae.get('q90', 0.0)):.0f}"
    if isinstance(aci, (list, tuple)) and len(aci) == 2:
        aci_s = f"{float(aci[0]):+.0f},{float(aci[1]):+.0f}"
    else:
        aci_s = f"{float(q.get('q10', -20.0)):+.0f},{float(q.get('q90', 20.0)):+.0f}"
    return (
        f"FORECAST_V1|{str(symbol).upper()}|15m"
        f"|reg={reg_s}"
        f"|vol={float(vol):.0f}"
        f"|q={q_s}"
        f"|tb={tb_s}"
        f"|mfe={mfe_s}"
        f"|mae={mae_s}"
        f"|aci={aci_s}"
    )


def format_scen_v1_line(symbol: str, scen: Any | None = None) -> str:
    """Render canonical V5 SCEN_V1 wire line (~74 SP) from BarrierScenarioV2 or SymbolScenariosV1."""
    sym_u = str(symbol).upper()
    if scen is None:
        return f"SCEN_V1|{sym_u}|L:NA|S:NA|best=NONE|pass=N"
    if hasattr(scen, "long_eval") and hasattr(scen, "short_eval"):
        le, se = scen.long_eval, scen.short_eval
        l_rec = "LIM" if str(le.recommended_order_type).upper().startswith("LIM") else "MKT"
        s_rec = "LIM" if str(se.recommended_order_type).upper().startswith("LIM") else "MKT"
        l_tau = getattr(le, "expected_hold_hours", 1.0)
        s_tau = getattr(se, "expected_hold_hours", 1.0)
        l_ptp = getattr(le, "p_hit_tp", getattr(le, "p_win", 0.5))
        s_ptp = getattr(se, "p_hit_tp", getattr(se, "p_win", 0.5))
        best_side, best_rec, best_ev, best_pass = (
            ("L", l_rec, float(le.best_ev_bps), bool(le.passes_ev_floor))
            if float(le.best_ev_bps) >= float(se.best_ev_bps)
            else ("S", s_rec, float(se.best_ev_bps), bool(se.passes_ev_floor))
        )
        return (
            f"SCEN_V1|{sym_u}"
            f"|L:{l_rec},ev={float(le.best_ev_bps):+.1f},pTP={float(l_ptp):.2f},tau={float(l_tau):.1f}h"
            f"|S:{s_rec},ev={float(se.best_ev_bps):+.1f},pTP={float(s_ptp):.2f},tau={float(s_tau):.1f}h"
            f"|best={best_side}:{best_rec}({best_ev:+.1f})"
            f"|pass={'Y' if best_pass else 'N'}"
        )
    if isinstance(scen, Mapping):
        l_ev = float(scen.get("ev_long_bps", 0.0))
        s_ev = float(scen.get("ev_short_bps", 0.0))
        best_side, best_ev = ("L", l_ev) if l_ev >= s_ev else ("S", s_ev)
        return (
            f"SCEN_V1|{sym_u}"
            f"|L:LIM,ev={l_ev:+.1f},pTP=.50,tau=1.0h"
            f"|S:LIM,ev={s_ev:+.1f},pTP=.50,tau=1.0h"
            f"|best={best_side}:LIM({best_ev:+.1f})"
            f"|pass={'Y' if best_ev >= 8.0 else 'N'}"
        )
    # Single BarrierScenarioV2
    d_tag = "L" if str(getattr(scen, "direction", "LONG")).upper() == "LONG" else "S"
    rec = "LIM" if str(getattr(scen, "recommended_order_type", "LIMIT")).upper().startswith("LIM") else "MKT"
    return (
        f"SCEN_V1|{sym_u}"
        f"|{d_tag}:{rec},ev={float(scen.best_ev_bps):+.1f},pTP={float(scen.p_hit_tp):.2f},tau={float(scen.expected_hold_hours):.1f}h"
        f"|best={d_tag}:{rec}({float(scen.best_ev_bps):+.1f})"
        f"|pass={'Y' if scen.passes_ev_floor else 'N'}"
    )


def format_liqmap_src_line(symbol: str, liq: Mapping[str, Any] | None, *, mmr: float = 0.005) -> str:
    """Render canonical V5 LIQMAP_SRC wire line (~84 SP)."""
    sym_u = str(symbol).upper()
    lm = liq or {}
    used_oi = "Y" if bool(lm.get("used_real_oi", False)) else "N"
    eff_mmr = float((lm.get("meta") or {}).get("tier1_mmr", mmr))

    def _fz(zone: Any, skew: float | None = None) -> str:
        if not isinstance(zone, Mapping):
            return "NA"
        tier_raw = str(zone.get("pava_tier") or "")
        tier = "T1" if "TIER1" in tier_raw else ("T2" if "TIER2" in tier_raw else "T3")
        conf = zone.get("calibrated_confidence", zone.get("confidence"))
        conf_s = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "NA"
        sk_s = f",sk={skew:+.2f}" if skew is not None else ""
        return f"{float(zone['price']):g}({float(zone.get('dist_pct', 0.0)):+.2f}%,{tier},{conf_s}{sk_s})"

    sk_val = lm.get("liq_skew")
    sk_f = float(sk_val) if isinstance(sk_val, (int, float)) else None
    swp = str(lm.get("sweep_reclaim_signal") or "NONE")
    return (
        f"LIQMAP_SRC|{sym_u}"
        f"|src=SYNTH_V2(oi={used_oi},mmr={eff_mmr:.3f})"
        f"|L={_fz(lm.get('nearest_long_liq'), sk_f)}"
        f"|S={_fz(lm.get('nearest_short_liq'))}"
        f"|swp={swp}"
    )


def format_risk_brief_line(
    symbol: str,
    side: str,
    order_type: str,
    *,
    entry_px: float,
    sl_px: float,
    eff_sl_px: float,
    tp_px: float,
    liq_px: float,
    c_win_bps: float,
    c_lose_bps: float,
    net_r: float,
    ev_ok: bool,
    qty: float,
    margin_vst: float,
    leverage: int,
) -> str:
    """Render canonical V5 RISK_BRIEF wire line (~108 SP) for CPU Adversarial Critic (:8082)."""
    s_tag = "L" if str(side).upper().startswith("L") else "S"
    o_tag = "LIM" if str(order_type).upper().startswith("LIM") else "MKT"
    sl_bps = abs(sl_px - entry_px) / max(entry_px, 1e-9) * 10_000.0
    esl_bps = abs(eff_sl_px - entry_px) / max(entry_px, 1e-9) * 10_000.0
    tp_bps = abs(tp_px - entry_px) / max(entry_px, 1e-9) * 10_000.0
    liq_bps = abs(liq_px - entry_px) / max(entry_px, 1e-9) * 10_000.0
    return (
        f"RISK_BRIEF|{str(symbol).upper()}:{s_tag}|{o_tag}"
        f"|e={entry_px:g}"
        f"|sl={sl_px:g}({sl_bps:.0f})"
        f"|eSL={eff_sl_px:g}({esl_bps:.0f})"
        f"|tp={tp_px:g}({tp_bps:.0f})"
        f"|liq={liq_px:g}({liq_bps:.0f})"
        f"|cW={c_win_bps:.0f}|cL={c_lose_bps:.0f}"
        f"|netR={net_r:.2f}"
        f"|evOK={'Y' if ev_ok else 'N'}"
        f"|qty={qty:g}|m={margin_vst:.1f}|{int(leverage)}x"
    )


def _estimate_sp_tokens_cached(text: str) -> int:
    """Module-level cached Gemini SentencePiece token estimator (avoids hot-path import lock)."""
    global _SP_TOKEN_ESTIMATOR
    if _SP_TOKEN_ESTIMATOR is None:
        try:
            from tools.benchmark_count_tokens import estimate_gemini_sp_tokens

            _SP_TOKEN_ESTIMATOR = estimate_gemini_sp_tokens
        except Exception:
            _SP_TOKEN_ESTIMATOR = lambda s: max(1, len(s) // 4) if s else 0
    return int(_SP_TOKEN_ESTIMATOR(text))


@dataclass(frozen=True, slots=True)
class RecentCycleRecord:
    """Compact RAM entry for intra-session decision continuity when reuse_session=False."""

    ts_epoch: float
    symbol: str
    action: str
    rsi_15m: float | None = None
    ev_bps: float | None = None
    blocker: str | None = None


class RecentDecisionMemory:
    """Thread-safe RAM ring buffer of the last 3-5 orchestrator cycles rendered strictly in P2."""

    def __init__(self, maxlen: int = 5) -> None:
        self.maxlen = max(1, int(maxlen))
        self._records: deque[RecentCycleRecord] = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def record(
        self,
        *,
        symbol: str,
        action: str,
        rsi_15m: float | None = None,
        ev_bps: float | None = None,
        blocker: str | None = None,
        ts_epoch: float | None = None,
    ) -> None:
        now_e = float(time.time() if ts_epoch is None else ts_epoch)
        rec = RecentCycleRecord(
            ts_epoch=now_e,
            symbol=str(symbol or "NONE").strip().upper(),
            action=str(action or "HOLD").strip().upper(),
            rsi_15m=float(rsi_15m) if rsi_15m is not None else None,
            ev_bps=float(ev_bps) if ev_bps is not None else None,
            blocker=str(blocker).strip().upper() if blocker else None,
        )
        with self._lock:
            self._records.append(rec)

    def to_p2_block(self, now_ts: float | None = None) -> str:
        with self._lock:
            items = list(self._records)
        if not items:
            return ""
        ref_ts = float(time.time() if now_ts is None else now_ts)
        lines = ["RECENT_CYCLES:"]
        for it in items:
            dt_sec = max(0.0, ref_ts - it.ts_epoch)
            age_s = (
                f"-{max(1, int(round(dt_sec / 60.0)))}m"
                if dt_sec >= 60.0
                else f"-{int(round(dt_sec))}s"
            )
            parts: list[str] = []
            if it.rsi_15m is not None:
                parts.append(f"rsi={it.rsi_15m:.1f}")
            if it.ev_bps is not None:
                parts.append(f"ev={it.ev_bps:+.1f}bps")
            if it.blocker and it.blocker != "NONE":
                parts.append(f"blocker={it.blocker}")
            detail = f" ({', '.join(parts)})" if parts else ""
            lines.append(f"{age_s} {it.symbol}: {it.action}{detail}")
        return "\n".join(lines)


def _compute_last_rsi_steps_from_bars(bars: Sequence[Any], steps: int = 3, period: int = 14) -> list[float]:
    closes: list[float] = []
    for b in bars:
        if isinstance(b, Mapping) and b.get("close") is not None:
            closes.append(float(b["close"]))
        elif isinstance(b, (list, tuple)) and len(b) >= 5:
            closes.append(float(b[4]))
    if len(closes) < period + 1:
        return []
    alpha = 1.0 / float(period)
    avg_g = 0.0
    avg_l = 0.0
    rsi_series: list[float] = []
    for idx in range(1, len(closes)):
        diff = closes[idx] - closes[idx - 1]
        g = diff if diff > 0.0 else 0.0
        l_val = -diff if diff < 0.0 else 0.0
        if idx == 1:
            avg_g, avg_l = g, l_val
        else:
            avg_g = (1.0 - alpha) * avg_g + alpha * g
            avg_l = (1.0 - alpha) * avg_l + alpha * l_val
        den = avg_g + avg_l
        rsi_series.append(50.0 if den <= 1e-12 else 100.0 * (avg_g / den))
    return rsi_series[-steps:]


def format_trajectory_v1_line(
    symbol: str,
    *,
    rsi_steps: Sequence[float] = (),
    cvd_steps: Sequence[float] = (),
    oi4h_steps: Sequence[float] = (),
) -> str:
    """Render compact ~15-20 SP-token 3-step trajectory line for P2."""
    sym_u = str(symbol or "").strip().upper()
    if not sym_u or (not rsi_steps and not cvd_steps and not oi4h_steps):
        return ""
    chunks = [f"TRAJ_V1|{sym_u}"]
    if rsi_steps:
        r_ints = [int(round(float(x))) for x in rsi_steps[-3:]]
        delta = r_ints[-1] - r_ints[0]
        delta_sfx = f"({delta:+d})" if len(r_ints) >= 2 else ""
        chunks.append(f"rsi15={'->'.join(str(v) for v in r_ints)}{delta_sfx}")
    if cvd_steps:
        c_vals = [float(x) for x in cvd_steps[-3:]]
        chunks.append(f"cvd60={'->'.join(f'{v:+.2f}' for v in c_vals)}")
    if oi4h_steps:
        o_vals = [float(x) for x in oi4h_steps[-3:]]
        chunks.append(f"oi4h={'->'.join(f'{v:+.1f}%' for v in o_vals)}")
    return "|".join(chunks) if len(chunks) > 1 else ""


def _v45_f(val: Any, fmt: str = ".2f", default: str = "NA") -> str:
    if val is None:
        return default
    try:
        num = float(val)
        if num != num:  # NaN check
            return default
        return format(num, fmt)
    except (TypeError, ValueError):
        return default


def _v45_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_macro_global_v45(
    *,
    market_leader: Mapping[str, Any] | None = None,
    external_advisory: Any = None,
    deribit_vol: Mapping[str, Any] | None = None,
    session: str = "US",
    btc_swing_4h: str | None = None,
) -> str:
    """Render compact P1 MACRO_GLOBAL line for Hermes v4.5 (updated 1x/hour)."""
    ml = market_leader if isinstance(market_leader, Mapping) else {}
    btc_4h_closed = ml.get("btc_4h_closed_ret_bps", ml.get("ret_4h_bps", ml.get("chg_4h_bps")))
    btc_4h_live = ml.get("btc_4h_live_ret_bps", ml.get("ret_1h_bps", ml.get("chg_1h_bps")))
    conflict = ml.get("btc_4h_conflict")
    if conflict is None:
        if btc_4h_closed is not None and btc_4h_live is not None:
            try:
                c_val = float(btc_4h_closed)
                l_val = float(btc_4h_live)
                conflict = (c_val * l_val < 0.0) and (abs(c_val) >= 40.0) and (abs(l_val) >= 40.0)
            except (TypeError, ValueError):
                conflict = False
        else:
            conflict = False
    conflict_flag = "Y" if bool(conflict) else "N"

    dv = deribit_vol if isinstance(deribit_vol, Mapping) else {}
    dvol = _v45_f(dv.get("dvol"), ".1f")
    rr25 = _v45_f(dv.get("rr_25d", dv.get("rr25")), "+.1f")
    term = _v45_f(dv.get("term_slope", dv.get("term")), "+.2f")

    cg_reg = _v45_get(external_advisory, "macro_regime", _v45_get(external_advisory, "regime"))
    cg_mcap = _v45_get(external_advisory, "mcap_change_24h_pct", _v45_get(external_advisory, "mcap_24h_pct"))
    cg_btcd = _v45_get(external_advisory, "btc_dominance_pct", _v45_get(external_advisory, "btc_dom"))
    if cg_reg or cg_mcap is not None:
        cg_str = f"{str(cg_reg or 'NEUT')[:8]}/{_v45_f(cg_mcap, '+.1f')}%/btcd={_v45_f(cg_btcd, '.1f')}"
    else:
        cg_str = "NA"

    sw_raw = str(btc_swing_4h or ml.get("btc_swing_4h") or "").strip().upper()
    sw_part = f"|btcSw4h={sw_raw}" if sw_raw in ("BULL", "BEAR", "NEUT") else ""

    return (
        f"MACRO_GLOBAL|btc4h_c={_v45_f(btc_4h_closed, '+.0f')}bp"
        f"|btc4h_l={_v45_f(btc_4h_live, '+.0f')}bp"
        f"|CONFLICT={conflict_flag}"
        f"{sw_part}"
        f"|dvol={dvol}|rr25={rr25}|term={term}"
        f"|cg={cg_str}|sess={str(session or 'US').upper()}"
    )


def format_p1_mac_v45(
    symbol: str,
    ctx: Mapping[str, Any],
    *,
    serializer: MarketContextSerializer | None = None,
    cutoff_ms: float | None = None,
) -> str:
    """Render compact 1-line hourly P1_MAC summary (1d/4h/1h DI, adx_14, swH/swL, PAVA LiqMap).

    Strictly omits raw 30-bar 1d/4h DELTA_BPS_V1 tables.
    """
    from quantum_edge_core.execution.analytics_enricher import closed_analytics_bars

    sym_u = str(symbol or "").strip().upper()
    ser = serializer or MarketContextSerializer()
    ohlcv = ctx.get("ohlcv_by_tf") or {}
    di_parts: list[str] = []
    adx_val: float | None = None
    sw_h: float | None = None
    sw_l: float | None = None

    tf_ms_map = {"1d": 86_400_000, "4h": 14_400_000, "1h": 3_600_000}
    for tf in ("1d", "4h", "1h"):
        raw_bars = ohlcv.get(tf) or []
        bars = closed_analytics_bars(raw_bars, tf_ms_map[tf], now_ms=cutoff_ms) if raw_bars else []
        if not bars:
            bars = list(raw_bars)
        if bars:
            prof = ser.build_structural_profile(tf, bars)
            di_d = prof.get("di_diff")
            di_parts.append(f"{tf}:{_v45_f(di_d, '+.0f')}")
            if tf == "4h" or (adx_val is None and prof.get("adx14") is not None):
                if prof.get("adx14") is not None:
                    adx_val = float(prof["adx14"])
            if tf in ("4h", "1h"):
                tail_b = bars[-20:]
                highs: list[float] = []
                lows: list[float] = []
                for b in tail_b:
                    if isinstance(b, Mapping):
                        highs.append(float(b.get("high", 0.0)))
                        lows.append(float(b.get("low", 0.0)))
                    elif isinstance(b, (list, tuple)) and len(b) >= 4:
                        highs.append(float(b[2]))
                        lows.append(float(b[3]))
                hi = max(highs, default=0.0)
                lo = min(lows, default=0.0)
                if hi > 0 and sw_h is None:
                    sw_h = hi
                if lo > 0 and sw_l is None:
                    sw_l = lo
        else:
            di_parts.append(f"{tf}:NA")

    liq = (ctx.get("microstructure_and_liquidity") or {}).get("liqmap") or {}
    near_l = liq.get("nearest_long_liq") if isinstance(liq, Mapping) else None
    near_s = liq.get("nearest_short_liq") if isinstance(liq, Mapping) else None
    l_str = (
        f"{_v45_f(near_l.get('price'), '.4g')}({_v45_f(near_l.get('calibrated_confidence', near_l.get('confidence')), '.2f')})"
        if isinstance(near_l, Mapping) and near_l.get("price") is not None
        else "NA"
    )
    s_str = (
        f"{_v45_f(near_s.get('price'), '.4g')}({_v45_f(near_s.get('calibrated_confidence', near_s.get('confidence')), '.2f')})"
        if isinstance(near_s, Mapping) and near_s.get("price") is not None
        else "NA"
    )
    return (
        f"P1_MAC|{sym_u}|di={','.join(di_parts)}"
        f"|adx={_v45_f(adx_val, '.0f')}"
        f"|swH={_v45_f(sw_h, '.5g')}|swL={_v45_f(sw_l, '.5g')}"
        f"|liq=L:{l_str},S:{s_str}"
    )


def _utc_session_v45(ts_val: float) -> str:
    """Always return a valid trading session (ASIA / EU / US); never OFF."""
    hour = datetime.fromtimestamp(ts_val, timezone.utc).hour
    if hour < 7:
        return "ASIA"
    if hour < 13:
        return "EU"
    return "US"


def _fmt_equity_compact(val: Any) -> str:
    if val is None:
        return "NA"
    try:
        num = float(val)
        if num != num:
            return "NA"
        if abs(num) >= 10_000.0:
            return f"{num / 1000.0:.1f}k"
        return f"{num:.0f}"
    except (TypeError, ValueError):
        return "NA"


def _extract_atr_and_vwap_z_from_bars(bars: Sequence[Any]) -> tuple[float | None, float | None]:
    """Causal fallback for atr_15m_bps and vwap_z directly from 15m OHLCV bars."""
    if not bars or len(bars) < 5:
        return None, None
    highs: list[float] = []
    lows: list[float] = []
    closes: list[float] = []
    vols: list[float] = []
    for b in bars[-40:]:
        if isinstance(b, Mapping):
            h, l_v, c, v = b.get("high"), b.get("low"), b.get("close"), b.get("volume", 1.0)
        elif isinstance(b, (list, tuple)) and len(b) >= 6:
            h, l_v, c, v = b[2], b[3], b[4], b[5]
        else:
            continue
        if h is not None and l_v is not None and c is not None and float(c) > 0:
            highs.append(float(h))
            lows.append(float(l_v))
            closes.append(float(c))
            vols.append(max(float(v or 1.0), 1e-9))
    if len(closes) < 5:
        return None, None
    trs: list[float] = []
    for i in range(1, len(closes)):
        tr = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        trs.append(tr)
    atr_slice = trs[-14:]
    atr_bps = (sum(atr_slice) / len(atr_slice)) / closes[-1] * 10_000.0 if atr_slice else None

    typ = [(h + l_v + c) / 3.0 for h, l_v, c in zip(highs, lows, closes)]
    tot_v = sum(vols)
    vwap = sum(t * v for t, v in zip(typ, vols)) / max(tot_v, 1e-9)
    var = sum(v * (t - vwap) ** 2 for t, v in zip(typ, vols)) / max(tot_v, 1e-9)
    std = var ** 0.5
    vwap_z = (closes[-1] - vwap) / std if std > 1e-12 else 0.0
    return (round(atr_bps, 2) if atr_bps is not None else None), round(vwap_z, 3)


def _format_hmm_compact(forecast: Any) -> str:
    if forecast is None:
        return "NA"
    rp = _v45_get(forecast, "regime_probs")
    if isinstance(rp, Mapping) and rp:
        p_u = float(rp.get("TREND_UP", rp.get("UP", 0.0)) or 0.0)
        p_d = float(rp.get("TREND_DOWN", rp.get("DOWN", 0.0)) or 0.0)
        p_r = float(rp.get("RANGE", rp.get("SIDEWAYS", 0.0)) or 0.0)
        best_lbl, best_p = max((("U", p_u), ("D", p_d), ("R", p_r)), key=lambda x: x[1])
        if best_p > 0.0:
            return f"{best_lbl}.{min(99, int(round(best_p * 100))):02d}"
    hmm_u = _v45_get(forecast, "hmm_prob_up", _v45_get(forecast, "p_up"))
    hmm_d = _v45_get(forecast, "hmm_prob_down", _v45_get(forecast, "p_down"))
    if hmm_u is not None or hmm_d is not None:
        return f"{_v45_f(hmm_u, '.2f')}/{_v45_f(hmm_d, '.2f')}"
    return "NA"


def _format_tb_compact(forecast: Any) -> str:
    if forecast is None:
        return "NA"
    bp = _v45_get(forecast, "barrier_probs")
    if isinstance(bp, Mapping) and bp:
        tb_u = bp.get("up_first", bp.get("p_up", bp.get("up")))
        tb_d = bp.get("down_first", bp.get("p_down", bp.get("down")))
        if tb_u is not None or tb_d is not None:
            return f"{_v45_f(tb_u, '.2f')}/{_v45_f(tb_d, '.2f')}"
    tb_u = _v45_get(forecast, "tb_prob_up", _v45_get(forecast, "p_up_tb"))
    tb_d = _v45_get(forecast, "tb_prob_down", _v45_get(forecast, "p_dn_tb"))
    if tb_u is not None or tb_d is not None:
        return f"{_v45_f(tb_u, '.2f')}/{_v45_f(tb_d, '.2f')}"
    return "NA"


def _extract_l2_wall_bps(ctx: Mapping[str, Any], last_px: Any) -> tuple[float | None, float | None]:
    if not last_px:
        return None, None
    try:
        px = float(last_px)
        if px <= 0.0:
            return None, None
    except (TypeError, ValueError):
        return None, None
    ob = ctx.get("orderbook") or {}
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    w_bid: float | None = None
    w_ask: float | None = None
    if bids:
        try:
            top_b = max(bids[:15], key=lambda x: float(x[1]) if isinstance(x, (list, tuple)) and len(x) >= 2 else 0.0)
            w_bid = round((px - float(top_b[0])) / px * 10_000.0, 1)
        except Exception:
            w_bid = None
    if asks:
        try:
            top_a = max(asks[:15], key=lambda x: float(x[1]) if isinstance(x, (list, tuple)) and len(x) >= 2 else 0.0)
            w_ask = round((float(top_a[0]) - px) / px * 10_000.0, 1)
        except Exception:
            w_ask = None
    return w_bid, w_ask


def _v45_px(val: Any) -> str:
    """Format a price compactly without scientific notation (e.g. 60200, 618.5, 14.75, 0.6712)."""
    if val is None:
        return "NA"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "NA"
    if not math.isfinite(v) or v <= 0:
        return "NA"
    if v >= 1000.0:
        return f"{v:.0f}"
    if v >= 100.0:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    if v >= 10.0:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if v >= 1.0:
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _v45_c(val: Any, fmt: str = ".2f") -> str:
    """Compact numeric formatter stripping redundant leading 0 and trailing 0s."""
    s = _v45_f(val, fmt)
    if s == "NA":
        return s
    if "." in s:
        s = s.rstrip("0").rstrip(".")
        if s in ("", "+", "-"):
            return "0"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("+0."):
        return "+" + s[2:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _parse_ohlcv_rows(raw_bars: Any, limit: int = 32) -> list[tuple[float, float, float, float, float]]:
    parsed: list[tuple[float, float, float, float, float]] = []
    for bar in list(raw_bars or [])[-limit:]:
        try:
            if isinstance(bar, Mapping):
                o = float(bar.get("open", 0.0))
                h = float(bar.get("high", 0.0))
                l_val = float(bar.get("low", 0.0))
                c = float(bar.get("close", 0.0))
                v = float(bar.get("volume", 0.0))
            elif isinstance(bar, (list, tuple)) and len(bar) >= 5:
                o = float(bar[1])
                h = float(bar[2])
                l_val = float(bar[3])
                c = float(bar[4])
                v = float(bar[5]) if len(bar) >= 6 else 0.0
            else:
                continue
            if c > 0 and h >= l_val > 0:
                parsed.append((o, h, l_val, c, max(0.0, v)))
        except (TypeError, ValueError):
            continue
    return parsed


def _compute_p4_orderflow(
    ctx: Mapping[str, Any],
    inst: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Compute live P4 orderflow (cvd5, absorption, ac1) from hub/orderflow with OHLCV fallback."""
    micro = ctx.get("microstructure_and_liquidity") or {}
    of_sec = micro.get("orderflow") or {}
    of_m = of_sec.get("metrics") or {}

    def _f(v: Any) -> float | None:
        if v is None:
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    cvd5 = _f(inst.get("cvd5", of_m.get("cvd5_norm", of_m.get("cvd_norm"))))
    absorb = _f(inst.get("absorb", inst.get("absorption_score", of_m.get("absorption_score"))))
    ac1 = _f(inst.get("ac1", inst.get("trade_sign_ac1", of_m.get("trade_sign_ac1"))))

    ohlcv = ctx.get("ohlcv_by_tf") or {}
    bars = _parse_ohlcv_rows(ohlcv.get("5m") or ohlcv.get("1m") or ohlcv.get("15m") or [], limit=24)
    if not bars:
        return cvd5, absorb, ac1

    if cvd5 is None:
        recent = bars[-6:]
        num = 0.0
        den = 0.0
        for o, h, l_val, c, v in recent:
            rng = max(h - l_val, 1e-9)
            vol_w = v if v > 0 else 1.0
            clv = (2.0 * c - h - l_val) / rng
            num += clv * vol_w
            den += vol_w
        if den > 0:
            cvd5 = max(-1.0, min(1.0, num / den))

    if absorb is None:
        vols = [b[4] for b in bars]
        mean_v = (sum(vols) / len(vols)) if vols else 0.0
        o, h, l_val, c, v = bars[-1]
        rng = max(h - l_val, 1e-9)
        body_ratio = min(1.0, abs(c - o) / rng)
        rel_vol = (v / mean_v) if mean_v > 0 else 1.0
        absorb = max(0.0, min(1.0, (rel_vol / (rel_vol + 1.0)) * (1.0 - 0.65 * body_ratio)))

    if ac1 is None and len(bars) >= 4:
        signs = [1.0 if b[3] >= b[0] else -1.0 for b in bars[-12:]]
        pairs = len(signs) - 1
        if pairs >= 2:
            ac1 = max(-1.0, min(1.0, sum(signs[i] * signs[i + 1] for i in range(pairs)) / pairs))

    return cvd5, absorb, ac1


def _format_htf_segment(ctx: Mapping[str, Any]) -> str:
    """Build compact distinct HTF range levels: |HTF:h1=<6h lo/hi>,h4=<48h lo/hi>,d1=<24h lo/hi>."""
    ohlcv = ctx.get("ohlcv_by_tf") or {}
    parts: list[str] = []

    b1h = _parse_ohlcv_rows(ohlcv.get("1h") or [], limit=48)
    b4h = _parse_ohlcv_rows(ohlcv.get("4h") or [], limit=24)
    b1d = _parse_ohlcv_rows(ohlcv.get("1d") or [], limit=4)

    if b1h:
        h1_win = b1h[-6:]
        parts.append(f"h1={_v45_px(min(x[2] for x in h1_win))}/{_v45_px(max(x[1] for x in h1_win))}")
    if b4h:
        h4_win = b4h[-12:]
        parts.append(f"h4={_v45_px(min(x[2] for x in h4_win))}/{_v45_px(max(x[1] for x in h4_win))}")
    elif len(b1h) >= 12:
        h4_win = b1h[-48:]
        parts.append(f"h4={_v45_px(min(x[2] for x in h4_win))}/{_v45_px(max(x[1] for x in h4_win))}")
    if b1d:
        parts.append(f"d1={_v45_px(b1d[-1][2])}/{_v45_px(b1d[-1][1])}")
    elif len(b1h) >= 6:
        d1_win = b1h[-24:]
        parts.append(f"d1={_v45_px(min(x[2] for x in d1_win))}/{_v45_px(max(x[1] for x in d1_win))}")

    return ("|HTF:" + ",".join(parts)) if parts else ""


def _format_t5m_segment(ctx: Mapping[str, Any], last_px: Any) -> str:
    """Build compact 5m tactical market-structure & price-level wire segment (T5M).

    Gives local 8B/4B reasoning models exact intraday levels so SL/TP placement
    never collapses onto entry price:
      |T5M:vwap=<px>,ema9=<px>,bb=<lo>/<hi>,sw=<lo>/<hi>,m5=<dir>:<ret15>bps:<UDUD>,obB=<pct>%
    """
    ohlcv = ctx.get("ohlcv_by_tf") or {}
    raw_bars = ohlcv.get("5m") or ohlcv.get("15m") or []
    parsed: list[tuple[float, float, float, float, float]] = []
    for bar in raw_bars[-24:]:
        try:
            if isinstance(bar, Mapping):
                o = float(bar.get("open", 0.0))
                h = float(bar.get("high", 0.0))
                l_val = float(bar.get("low", 0.0))
                c = float(bar.get("close", 0.0))
                v = float(bar.get("volume", 0.0))
            elif isinstance(bar, (list, tuple)) and len(bar) >= 5:
                o = float(bar[1])
                h = float(bar[2])
                l_val = float(bar[3])
                c = float(bar[4])
                v = float(bar[5]) if len(bar) >= 6 else 0.0
            else:
                continue
            if c > 0 and h >= l_val > 0:
                parsed.append((o, h, l_val, c, max(0.0, v)))
        except (TypeError, ValueError):
            continue

    ob = ctx.get("orderbook") or {}
    bids = ob.get("bids") or []
    asks = ob.get("asks") or []
    ob_bid_pct: str = "NA"
    if bids and asks:
        try:
            bid_vol = sum(float(x[1]) for x in bids[:10] if isinstance(x, (list, tuple)) and len(x) >= 2)
            ask_vol = sum(float(x[1]) for x in asks[:10] if isinstance(x, (list, tuple)) and len(x) >= 2)
            tot_vol = bid_vol + ask_vol
            if tot_vol > 0:
                ob_bid_pct = f"{int(round(bid_vol / tot_vol * 100.0))}%"
        except (TypeError, ValueError):
            ob_bid_pct = "NA"

    if not parsed and ob_bid_pct == "NA":
        return ""

    if not parsed:
        return f"|T5M:ob={ob_bid_pct}"

    window = parsed[-20:]
    closes = [x[3] for x in window]
    n = len(closes)

    # Rolling 20-bar VWAP (fallback to structural_levels or mean close)
    vol_sum = sum(x[4] for x in window)
    if vol_sum > 0:
        vwap = sum(((x[1] + x[2] + x[3]) / 3.0) * x[4] for x in window) / vol_sum
    else:
        struct = ctx.get("structural_levels") or (ctx.get("microstructure_and_liquidity") or {}).get("structural_levels") or {}
        vwap_val = (struct.get("vwap_metrics") or {}).get("vwap")
        vwap = float(vwap_val) if isinstance(vwap_val, (int, float)) and vwap_val > 0 else (sum(closes) / n)

    # 9-period EMA on 5m closes
    alpha = 2.0 / 10.0
    ema9 = closes[0]
    for c in closes[1:]:
        ema9 = alpha * c + (1.0 - alpha) * ema9

    # 20-bar Bollinger Band (mean +/- 2*std)
    mean_c = sum(closes) / n
    var_c = sum((c - mean_c) ** 2 for c in closes) / max(1, n)
    std_c = math.sqrt(max(0.0, var_c))
    bb_lo = max(0.0, mean_c - 2.0 * std_c)
    bb_hi = mean_c + 2.0 * std_c

    # 12-bar (~1h of 5m) swing low/high
    sw_slice = parsed[-12:]
    sw_lo = min(x[2] for x in sw_slice)
    sw_hi = max(x[1] for x in sw_slice)

    # Last 3-bar (~15m) return and last 4 candle direction string
    base_c = closes[max(0, n - 4)]
    ret15 = int(round((closes[-1] / base_c - 1.0) * 10_000.0)) if base_c > 0 else 0
    m5_dir = "U" if ret15 >= 8 else ("D" if ret15 <= -8 else "F")
    ud_str = "".join("U" if x[3] >= x[0] else "D" for x in parsed[-4:])

    ref_px = float(last_px) if isinstance(last_px, (int, float)) and last_px > 0 else closes[-1]
    e9_bps = int(round((ema9 / ref_px - 1.0) * 10_000.0)) if ref_px > 0 else 0
    bb_lo_bps = int(round((bb_lo / ref_px - 1.0) * 10_000.0)) if ref_px > 0 else 0
    bb_hi_bps = int(round((bb_hi / ref_px - 1.0) * 10_000.0)) if ref_px > 0 else 0

    ob_part = f",ob={ob_bid_pct.rstrip('%')}" if ob_bid_pct != "NA" else ""
    return (
        f"|T5M:vw={_v45_px(vwap)},e9={e9_bps:+d},"
        f"bb={bb_lo_bps}/{bb_hi_bps},"
        f"sw={_v45_px(sw_lo)}/{_v45_px(sw_hi)},"
        f"m5={m5_dir}{ret15:+d}:{ud_str}{ob_part}"
    )


def _fmt_ref_px(val: float) -> str:
    if val >= 1000.0:
        return f"{val:.1f}".rstrip("0").rstrip(".")
    if val >= 10.0:
        return f"{val:.2f}".rstrip("0").rstrip(".")
    if val >= 1.0:
        return f"{val:.3f}".rstrip("0").rstrip(".")
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _parse_strat_wire_meta(strategist_line: str | None) -> tuple[set[str], str]:
    """Extract (avoid_symbols, bias) from a STRAT_1H|... wire line."""
    avoid: set[str] = set()
    bias = ""
    if not strategist_line:
        return avoid, bias
    for part in str(strategist_line).strip().split("|"):
        if part.startswith("avoid="):
            raw = part.split("=", 1)[1].strip()
            if raw and raw.upper() != "NONE":
                avoid = {s.strip().upper() for s in raw.split(",") if s.strip()}
        elif part.startswith("bias="):
            bias = part.split("=", 1)[1].strip().upper()
    return avoid, bias


def build_ref_brackets_line(
    bundle: Any,
    *,
    institutional_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    avoid_symbols: Sequence[str] | set[str] = (),
    allowed_symbols: Sequence[str] | set[str] | None = None,
    occupied_symbols: Sequence[str] | set[str] = (),
    strat_bias: str = "",
    max_pairs: int = 3,
    rr_target: float = 1.35,
) -> str | None:
    """Build compact deterministic SL/TP brackets for tradable (allowed, non-avoided, non-occupied) pairs."""
    from quantum_edge_core.execution.venue_profile import build_venue_profile

    contexts = getattr(bundle, "contexts_by_symbol", None) or {}
    scenarios = getattr(bundle, "scenarios_by_symbol", None) or {}
    inst_map = institutional_by_symbol or getattr(bundle, "institutional_by_symbol", None) or {}
    if not contexts:
        return None
    avoid_set = {str(s).strip().upper() for s in (avoid_symbols or ()) if str(s).strip()}
    allowed_set = (
        {str(s).strip().upper() for s in allowed_symbols if str(s).strip()}
        if allowed_symbols is not None
        else None
    )
    occupied_set = {str(s).strip().upper() for s in (occupied_symbols or ()) if str(s).strip()}
    bias_u = str(strat_bias or "").strip().upper()
    venue = build_venue_profile("BINGX_VST")

    candidates: list[tuple[float, str, str, float, float, float, float | None, float | None]] = []
    for sym in sorted(contexts.keys()):
        sym_u = str(sym).upper()
        if allowed_set is not None and sym_u not in allowed_set:
            continue
        if sym_u in avoid_set or sym_u in occupied_set:
            continue
        ctx = contexts.get(sym)
        if not isinstance(ctx, Mapping):
            continue
        market = ctx.get("market_snapshot") or {}
        px = float(market.get("last_price") or 0.0)
        if px <= 0.0:
            continue
        spec = venue.get_spec(sym_u)
        spread_bps = float(market.get("spread_bps") or spec.typical_spread_bps or 5.0)
        if spread_bps > 30.0:
            continue
        raw_bid = market.get("best_bid") or market.get("bid") or market.get("bid_price")
        raw_ask = market.get("best_ask") or market.get("ask") or market.get("ask_price")
        try:
            best_bid = float(raw_bid) if raw_bid is not None and float(raw_bid) > 0 else None
        except (TypeError, ValueError):
            best_bid = None
        try:
            best_ask = float(raw_ask) if raw_ask is not None and float(raw_ask) > 0 else None
        except (TypeError, ValueError):
            best_ask = None
        micro = ctx.get("microstructure_and_liquidity") or {}
        inst = micro.get("institutional_features") or inst_map.get(sym) or {}
        structural = ctx.get("structural_levels") or {}
        atr_bps = float(
            (inst.get("atr_15m_bps") if isinstance(inst, Mapping) else None)
            or structural.get("atr_15m_bps")
            or 40.0
        )
        sc = scenarios.get(sym)
        l_ev = getattr(getattr(sc, "long_eval", None), "best_ev_bps", None) if sc is not None else None
        s_ev = getattr(getattr(sc, "short_eval", None), "best_ev_bps", None) if sc is not None else None
        l_val = float(l_ev) if isinstance(l_ev, (int, float)) else -999.0
        s_val = float(s_ev) if isinstance(s_ev, (int, float)) else -999.0
        best_ev = max(l_val, s_val)
        if best_ev > 0.0:
            side_code = "L" if l_val >= s_val else "S"
        elif bias_u.startswith("BULL"):
            side_code = "L"
        elif bias_u.startswith("BEAR"):
            side_code = "S"
        else:
            side_code = "L" if l_val >= s_val else "S"
        candidates.append((best_ev, sym_u, side_code, px, spread_bps, atr_bps, best_bid, best_ask))

    if not candidates:
        return None
    if not scenarios and not bias_u:
        return None

    limit = max(1, int(max_pairs))
    chosen: list[tuple[float, str, str, float, float, float, float | None, float | None]] = []
    btc_row = next((c for c in candidates if c[1] == "BTCUSDT"), None)
    if btc_row is not None:
        chosen.append(btc_row)
    remaining = [c for c in candidates if c[1] != "BTCUSDT"]
    remaining.sort(key=lambda x: (-x[0], x[4], x[1]))
    for row in remaining:
        if len(chosen) >= limit:
            break
        chosen.append(row)

    items: list[str] = []
    for _ev, sym, side_code, px, spread_bps, atr_bps, best_bid, best_ask in chosen:
        if spread_bps > 10.0:
            # Wide-spread alts (e.g. BNB/LINK/AAVE at 21-30bps): >=2.5x spread SL and 1.75R-2.0R passive LIMIT TP
            sl_dist_bps = max(2.5 * spread_bps, 0.90 * atr_bps, 26.0) * 1.02
            eff_rr = max(rr_target, 1.80)
        else:
            # Tight-spread pairs (<=10bps): 1.35R micro-scalp target
            sl_dist_bps = max(1.85 * spread_bps, 0.85 * atr_bps, 26.0) * 1.05
            eff_rr = rr_target
        # LIMIT_0.0bps top-of-book passive pricing (best_bid for LONG, best_ask for SHORT)
        if side_code == "L" and best_bid is not None:
            e_q = venue.quantize_price(sym, best_bid, rounding_mode="FLOOR")
        elif side_code == "S" and best_ask is not None:
            e_q = venue.quantize_price(sym, best_ask, rounding_mode="CEIL")
        else:
            e_q = venue.quantize_price(sym, px, rounding_mode="NEAREST")
        sl_dist = e_q * (sl_dist_bps / 10_000.0)
        cost_bps = spread_bps + 10.0
        min_tp_bps = max(eff_rr * sl_dist_bps, spread_bps + 12.0, 1.02 * (sl_dist_bps + cost_bps) + cost_bps)
        min_tp_dist = e_q * (min_tp_bps / 10_000.0)
        if side_code == "L":
            sl_q = venue.quantize_price(sym, max(e_q - sl_dist, e_q * 0.5), rounding_mode="FLOOR")
            real_risk = max(e_q - sl_q, sl_dist)
            tp_dist = max(eff_rr * real_risk, min_tp_dist)
            tp_q = venue.quantize_price(sym, e_q + tp_dist, rounding_mode="CEIL")
            rr_eff = (tp_q - e_q) / max(e_q - sl_q, 1e-12)
        else:
            sl_q = venue.quantize_price(sym, e_q + sl_dist, rounding_mode="CEIL")
            real_risk = max(sl_q - e_q, sl_dist)
            tp_dist = max(eff_rr * real_risk, min_tp_dist)
            tp_q = venue.quantize_price(sym, max(e_q - tp_dist, e_q * 0.1), rounding_mode="FLOOR")
            rr_eff = (e_q - tp_q) / max(sl_q - e_q, 1e-12)
        items.append(
            f"{sym}:{side_code}(e={_fmt_ref_px(e_q)},sl={_fmt_ref_px(sl_q)},tp={_fmt_ref_px(tp_q)},rr={rr_eff:.2f})"
        )
    return "REF_BRACKETS|" + "|".join(items) if items else None


def format_pair_v2_wire(
    symbol: str,
    ctx: Mapping[str, Any],
    *,
    forecast: Any = None,
    features: Any = None,
    scenario: Any = None,
    institutional: Mapping[str, Any] | None = None,
    session: str = "US",
    position_hint: Mapping[str, Any] | None = None,
) -> str:
    """Render compact 5-pillar Hermes v4.5 PAIR_V2 wire line using Arena v2.0 winners.

    Strictly omits PRUNE features (rsi_14, bb_pct_b, macd_hist, OHLCV vpin_proxy,
    imbalance_full, noisy comp_sig with |score|<40). Keeps `vwap_z` as sole location
    anchor and enforces Role Lock `EX:div=EXIT_CAUTION_ONLY(...)`.
    """
    from quantum_edge_core.market_data.institutional_features import compute_funding_window_state

    sym_u = str(symbol or "").strip().upper()
    snap = ctx.get("market_snapshot") or {}
    micro = ctx.get("microstructure_and_liquidity") or {}
    inst = dict(institutional or micro.get("institutional_features") or {})
    mf = features if features is not None else micro.get("market_features")
    of_sec = micro.get("orderflow") or {}
    of_m = of_sec.get("metrics") or {}
    struct = ctx.get("structural_levels") or micro.get("structural_levels") or {}
    vwap_m = struct.get("vwap_metrics") or {}
    bars_15m = (ctx.get("ohlcv_by_tf") or {}).get("15m") or []

    last_px = snap.get("last_price")
    # Pillar 1: Macro/Beta (support both beta_to_btc and btc_beta)
    btc_beta = inst.get("btc_beta")
    if btc_beta is None:
        btc_beta = inst.get("beta_to_btc", _v45_get(mf, "beta_to_btc", _v45_get(mf, "btc_beta")))
    if btc_beta is None and sym_u == "BTCUSDT":
        btc_beta = 1.0
    ra4h = inst.get("resid_alpha_4h_bps")
    if ra4h is None:
        ra4h = _v45_get(mf, "resid_alpha_4h_bps", 0.0 if sym_u == "BTCUSDT" else None)
    eff_session = str(session or "US").upper()
    if eff_session == "OFF":
        eff_session = "US"

    # Pillar 2: Regime Physics
    reg = str(inst.get("regime", _v45_get(mf, "regime_label", "TRANSITION")) or "TRANSITION").upper()
    if reg not in ("TREND_UP", "TREND_DN", "RANGE", "TRANSITION", "NOISE"):
        reg = "TREND_UP" if "UP" in reg else ("TREND_DN" if "DOWN" in reg or "DN" in reg else "TRANSITION")
    vr4 = inst.get("vr4", inst.get("variance_ratio_4"))
    pe3 = inst.get("pe3", inst.get("perm_entropy_3"))
    h_dfa = inst.get("hurst_dfa", inst.get("h_dfa"))
    ker20 = inst.get("ker20", inst.get("ker_20"))
    hmm_str = _format_hmm_compact(forecast)

    # Pillar 3: Crowd / Positioning
    oi_quad = inst.get("oi_quad", inst.get("oi_price_quadrant"))
    oi_quad_str = str(oi_quad) if oi_quad else "NA"
    raw_fr = (ctx.get("derivatives") or {}).get("funding_rate")
    funding_8h_bps = float(raw_fr) * 10_000.0 if isinstance(raw_fr, (int, float)) else 0.0
    cs_fz = inst.get("cs_funding_z", inst.get("funding_z"))
    if cs_fz is None and isinstance(raw_fr, (int, float)):
        cs_fz = round(funding_8h_bps, 2)
    ps_div = inst.get("ps_div", inst.get("perp_spot_div_bps"))
    fund_win = inst.get("fund_win", inst.get("funding_window_phase"))
    if not fund_win or str(fund_win).upper() == "NA":
        try:
            fund_win = compute_funding_window_state(time.time(), funding_8h_bps).get("state", "NORM")
        except Exception:
            fund_win = "NORM"
    fund_win_str = str(fund_win)

    # Pillar 4: Microstructure (live orderflow cvd5/abs/ac1 with OHLCV fallback; honest wB/wA when L2 absent)
    l2_src = str(of_m.get("l2_source", inst.get("l2_source", "")) or "").upper()
    has_track2_l2 = l2_src in ("TRACK2_LIVE", "LIVE_L2", "WS_L2") or bool(inst.get("has_track2_l2"))
    cvd5, absorb, ac1 = _compute_p4_orderflow(ctx, inst)
    oi_depth2 = inst.get("oi_depth2", inst.get("oi_to_depth2_ratio")) if has_track2_l2 or inst.get("oi_depth2") is not None else None
    w_bid = inst.get("wB", inst.get("bid_wall_bps"))
    w_ask = inst.get("wA", inst.get("ask_wall_bps"))
    if (w_bid is None or w_ask is None) and has_track2_l2:
        ob_wb, ob_wa = _extract_l2_wall_bps(ctx, last_px)
        w_bid = w_bid if w_bid is not None else ob_wb
        w_ask = w_ask if w_ask is not None else ob_wa
    elif (w_bid is None or w_ask is None) and (ctx.get("orderbook") or {}).get("bids") and (ctx.get("orderbook") or {}).get("asks"):
        if str(snap.get("source") or "").lower() != "synthetic":
            ob_wb, ob_wa = _extract_l2_wall_bps(ctx, last_px)
            w_bid = w_bid if w_bid is not None else ob_wb
            w_ask = w_ask if w_ask is not None else ob_wa

    # Pillar 5: Execution / Vol / EV
    spr_bps = snap.get("spread_bps")
    bar_atr, bar_vz = (None, None)
    atr_15m = inst.get("atr_15m_bps", struct.get("atr_15m_bps", _v45_get(mf, "atr_15m_bps", _v45_get(forecast, "cond_vol_bps"))))
    vwap_z = inst.get("vwap_z", vwap_m.get("vwap_z", _v45_get(mf, "vwap_z")))
    if (atr_15m is None or vwap_z is None) and bars_15m:
        bar_atr, bar_vz = _extract_atr_and_vwap_z_from_bars(bars_15m)
        if atr_15m is None:
            atr_15m = bar_atr
        if vwap_z is None:
            vwap_z = bar_vz
    min_sl = inst.get("min_sl_bps")
    if min_sl is None and atr_15m is not None:
        try:
            min_sl = round(max(15.0, float(atr_15m) * 0.9), 1)
        except (TypeError, ValueError):
            min_sl = None
    sqz = inst.get("bb_kc_squeeze_rv", inst.get("rv_ratio", inst.get("squeeze_rv")))
    bns = inst.get("bns_jump_ratio", inst.get("jump_ratio", inst.get("bns_jump")))
    kl = inst.get("kyle_lambda_bps", inst.get("kyle_lambda"))
    cus = inst.get("cusum_signal", inst.get("signal", inst.get("cusum")))

    # Dual-direction EV (evL = LONG best EV bps, evS = SHORT best EV bps)
    long_ev_obj = _v45_get(scenario, "long_eval")
    short_ev_obj = _v45_get(scenario, "short_eval")
    if long_ev_obj is not None or short_ev_obj is not None:
        ev_l = _v45_get(long_ev_obj, "best_ev_bps", _v45_get(long_ev_obj, "ev_net_limit_filled_bps"))
        ev_s = _v45_get(short_ev_obj, "best_ev_bps", _v45_get(short_ev_obj, "ev_net_limit_filled_bps"))
    else:
        ev_l = _v45_get(scenario, "best_ev_bps", _v45_get(scenario, "ev_net_limit_bps", inst.get("evL")))
        ev_s = _v45_get(scenario, "ev_net_market_bps", inst.get("evS", inst.get("evM")))
    tb_str = _format_tb_compact(forecast)

    # Optional strong comp_sig ONLY when |score| >= 40 (noisy <40 pruned per Arena v2.0)
    comp = micro.get("composite_signal") or {}
    comp_score = comp.get("score")
    comp_part = ""
    if comp_score is not None:
        try:
            if abs(float(comp_score)) >= 40.0:
                comp_part = f",cs={str(comp.get('signal') or '')[:1]}{int(round(float(comp_score)))}"
        except (TypeError, ValueError):
            pass

    # Role-Locked Exit / Management hints
    div_state = str(inst.get("tactical_div", "NONE") or "NONE").upper()
    pos_h = position_hint if isinstance(position_hint, Mapping) else {}
    pym_state = str(pos_h.get("pym", "OFF") or "OFF").upper()
    be_state = str(pos_h.get("be", "OFF") or "OFF").upper()

    t5m_part = _format_t5m_segment(ctx, last_px)
    htf_part = _format_htf_segment(ctx)

    p3_fields = [f"oiq={oi_quad_str}", f"fz={_v45_c(cs_fz, '+.1f')}"]
    oi_1h = inst.get("oi_delta_1h_pct") if isinstance(inst, Mapping) else None
    if oi_1h is None and isinstance(micro, Mapping):
        oi_1h = micro.get("oi_delta_1h_pct")
    if isinstance(oi_1h, (int, float)) and math.isfinite(float(oi_1h)):
        p3_fields.append(f"oi1h={float(oi_1h):+.1f}%")
    if ps_div is not None:
        p3_fields.append(f"psd={_v45_f(ps_div, '+.0f')}")
    p3_fields.append(f"fw={fund_win_str}")

    p4_fields: list[str] = []
    if cvd5 is not None:
        p4_fields.append(f"cvd5={_v45_c(cvd5, '+.1f')}")
    if absorb is not None:
        p4_fields.append(f"abs={_v45_c(absorb, '.1f')}")
    if ac1 is not None:
        p4_fields.append(f"ac1={_v45_c(ac1, '+.1f')}")
    if oi_depth2 is not None:
        p4_fields.append(f"oid={_v45_c(oi_depth2, '.1f')}")
    p4_fields.append(f"wB={_v45_f(w_bid, '.0f')}")
    p4_fields.append(f"wA={_v45_f(w_ask, '.0f')}")
    p4_body = ",".join(p4_fields)

    ex_tail = (
        ""
        if (pym_state == "OFF" and be_state == "OFF")
        else f",pym={pym_state},be={be_state}"
    )
    st_v3_part = _format_structural_v3_segment(sym_u, ctx)

    return (
        f"PAIR_V2|{sym_u}|px={_v45_px(last_px)}"
        f"|P1:b={_v45_c(btc_beta, '.1f')},ra={_v45_f(ra4h, '+.0f')},s={eff_session}"
        f"|P2:{reg},vr4={_v45_f(vr4, '.2f')},pe={_v45_c(pe3, '.1f')},h={_v45_c(h_dfa, '.1f')},ker={_v45_c(ker20, '.1f')},hmm={hmm_str}"
        f"|P3:{','.join(p3_fields)}"
        f"|P4:{p4_body}"
        f"|P5:spr={_v45_c(spr_bps, '.1f')},msl={_v45_f(min_sl, '.0f')},atr={_v45_f(atr_15m, '.0f')},sqz={_v45_c(sqz, '.1f')},bns={_v45_c(bns, '.1f')},kl={_v45_c(kl, '.1f')},cus={_v45_c(cus, '+.1f')},vz={_v45_f(vwap_z, '+.2f')},evL={_v45_f(ev_l, '+.0f')},evS={_v45_f(ev_s, '+.0f')},tb={tb_str}{comp_part}"
        f"{t5m_part}{htf_part}{st_v3_part}"
        f"|EX:div=EXIT_CAUTION_ONLY({div_state}){ex_tail}"
    )


def _resolve_structural_v3_from_ctx(
    symbol: str,
    ctx: Mapping[str, Any] | None,
    *,
    btc_ctx: Mapping[str, Any] | None = None,
    allow_compute: bool = False,
) -> dict[str, Any]:
    """Return pre-attached `structural_v3` (or fail-soft compute when `allow_compute=True`)."""
    if not isinstance(ctx, Mapping):
        return {}
    micro = ctx.get("microstructure_and_liquidity") or {}
    sv3 = ctx.get("structural_v3") or (micro.get("structural_v3") if isinstance(micro, Mapping) else None)
    if isinstance(sv3, Mapping) and sv3:
        return dict(sv3)
    if not allow_compute:
        return {}
    ohlcv = ctx.get("ohlcv_by_tf")
    if not isinstance(ohlcv, Mapping) or not (ohlcv.get("1h") or ohlcv.get("4h")):
        return {}
    try:
        from quantum_edge_core.execution.analytics_enricher import compute_promoted_structural_v3

        btc_4h = ((btc_ctx.get("ohlcv_by_tf") or {}).get("4h") if isinstance(btc_ctx, Mapping) else None)
        return compute_promoted_structural_v3(symbol, ohlcv, btc_ohlcv_4h=btc_4h)
    except Exception:
        return {}


def _format_structural_v3_segment(symbol: str, ctx: Mapping[str, Any]) -> str:
    """Render ultra-compact promoted structural token tail (`<= 18` SP tokens) ONLY when available."""
    sv3 = _resolve_structural_v3_from_ctx(symbol, ctx, allow_compute=False)
    if not sv3:
        return ""
    tokens: list[str] = []

    sd = sv3.get("shlf_s_dist_bps")
    ld = sv3.get("shlf_l_dist_bps")
    has_s = isinstance(sd, (int, float)) and math.isfinite(float(sd)) and float(sd) > 0
    has_l = isinstance(ld, (int, float)) and math.isfinite(float(ld)) and float(ld) > 0
    if has_s and has_l:
        tokens.append(f"shlf={int(round(float(sd)))}/{int(round(float(ld)))}")
    elif has_s:
        tokens.append(f"shlf=+{int(round(float(sd)))}")
    elif has_l:
        tokens.append(f"shlf=-{int(round(float(ld)))}")

    wk_st = str(sv3.get("wk_state") or "").strip().upper()
    if wk_st and wk_st not in ("INACTIVE", "NONE"):
        tokens.append(f"wk={wk_st}")

    xc = str(sv3.get("exit_caution") or "NONE").strip().upper()
    if xc and xc != "NONE":
        tokens.append(f"xc={xc}")

    return f"|{' '.join(tokens)}" if tokens else ""


@dataclass(slots=True)
class AssembledPrompt:
    """3-layer assembled prompt with byte-stable P0+P1 prefix hashes."""

    p0_static: str
    p1_slow: str
    p2_dynamic: str
    images: list[ImageAttachment] = field(default_factory=list)
    prefix_hash: str = ""
    context_hash: str = ""
    p0_prefix_hash: str = ""
    p1_context_hash: str = ""
    resync_mode: ResyncMode = ResyncMode.RESYNC
    estimated_p2_tokens: int = 0


class PrefixContextAssembler:
    """3-layer (P0/P1/P2) prompt assembler optimized for Gemini 4 Implicit Caching."""

    MIN_P0_TOKENS = 4_096
    MIN_P2_S2_TOKENS = 2_050

    def __init__(
        self,
        serializer: MarketContextSerializer | None = None,
        thesis_store: ThesisMemoryStore | None = None,
        snapshot_store: SnapshotStore | None = None,
        *,
        include_images: bool = False,
        extra_reference_playbook: str = "",
        risk_limits: RiskConfig | Mapping[str, Any] | None = None,
        trading_style: str = 'standard',
        persona: Literal['default', 'hermes'] = 'default',
        allow_hedge: bool = False,
        no_llm_loss_close: bool = False,
        scalp_tp_vst: float | None = None,
        min_ev_floor_bps: float = 8.0,
        recent_memory: RecentDecisionMemory | None = None,
        snapshot_format: Literal["v45", "legacy"] = "legacy",
    ) -> None:
        self.serializer = serializer or MarketContextSerializer()
        self.thesis_store = thesis_store or ThesisMemoryStore()
        self.snapshot_store = snapshot_store or SnapshotStore()
        self.include_images = include_images
        self.risk_limits = risk_limits
        self.trading_style = trading_style
        self.persona = persona
        self.recent_memory = recent_memory
        self.snapshot_format: Literal["v45", "legacy"] = snapshot_format
        self._traj_history: dict[str, deque[dict[str, float | None]]] = {}
        self._traj_last_snap_by_sym: dict[str, str] = {}
        self._session_tag = ""
        self._macro_bucket: int | None = None
        self._macro_text = ""
        self._v45_macro_bucket: int | None = None
        self._v45_p1_text = ""
        self.last_resync_mode: ResyncMode | None = None
        if snapshot_format == "v45":
            self.p0_static = build_p0_v45_constitution()
        else:
            self.p0_static = build_p0_static_prefix(
                extra_reference_playbook=extra_reference_playbook, persona=persona
            )
            if trading_style == "shark-cross-hedge":
                self.p0_static += "\n" + SHARK_CROSS_HEDGE_ADDENDUM

    @staticmethod
    def _leg_status_line(bundle: Any) -> str:
        legs = leg_availability(bundle)
        return "LEGS_AVAIL|" + "|".join(
            f"{sym}:LONG={legs[sym, 'LONG']},SHORT={legs[sym, 'SHORT']}"
            for sym in sorted(bundle.contexts_by_symbol)
        )

    def _build_p1_slow(self, contexts_by_symbol: dict[str, dict[str, Any]], *, cutoff_ms: float | None = None) -> str:
        from quantum_edge_core.execution.analytics_enricher import closed_analytics_bars
        parts: list[str] = [
            "=== P1_4H_MACRO_LAYER ===",
            # Retain the wire namespace in the prefix as a stable schema only.
            # Live nearest zones must be read from the matching P2 records.
            "MACRO_LIQ|schema=near_L,near_S,strong|values=P2|refresh=EVERY_CYCLE",
        ]
        for sym in sorted(contexts_by_symbol.keys()):
            ctx = contexts_by_symbol[sym]
            ohlcv = ctx.get("ohlcv_by_tf") or {}
            strat_tfs, _ = resolve_tf_hierarchy(ohlcv)
            for tf in strat_tfs:
                if tf not in ("4h", "1d", "1w"):
                    continue
                bars = closed_analytics_bars(ohlcv.get(tf) or [], {"4h": 14400000, "1d": 86400000, "1w": 604800000}[tf], now_ms=cutoff_ms)
                if bars:
                    prof = self.serializer.build_structural_profile(tf, bars)
                    parts.append(
                        f"MACRO|{sym}|{tf}|"
                        + self.serializer.encode_structural_profile_wire(prof)
                    )
        return "\n".join(parts)

    def _dynamic_macro_context(self, contexts_by_symbol: dict[str, dict[str, Any]]) -> str:
        parts: list[str] = []
        for sym in sorted(contexts_by_symbol):
            ctx = contexts_by_symbol[sym]
            liq = (ctx.get("microstructure_and_liquidity") or {}).get("liqmap") or {}
            if liq.get("status") == "OK":
                top_liq = {
                    "near_L": liq.get("nearest_long_liq"),
                    "near_S": liq.get("nearest_short_liq"),
                    "strong": liq.get("strongest_zone"),
                }
                provenance_keys = {"source_type","pava_tier","actionable","calibrated_confidence"}
                top_liq = {key: ({k:v for k,v in zone.items() if k not in provenance_keys}
                                 if isinstance(zone, Mapping) else zone) for key,zone in top_liq.items()}
                parts.append(
                    f"MACRO_LIQ|{sym}|"
                    + json.dumps(top_liq, separators=(",", ":"), sort_keys=True)
                )
        parts.append("=== P2_THESIS_MEMORY ===")
        parts.append(self.thesis_store.render_append_only_block())
        return "\n".join(parts)

    def _ensure_p1(
        self,
        bundle: Any,
        *,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
        now_ts: float | None = None,
    ) -> tuple[str, ResyncMode]:
        ts_val = time.time() if now_ts is None else now_ts
        mode = self.snapshot_store.resolve_mode(
            now_ts=ts_val,
            current_seq=current_seq,
            regime_signature=regime_signature,
        )
        if mode == ResyncMode.RESYNC or self.snapshot_store.current is None:
            self.thesis_store.compact_expired()
            watermark = (
                self.thesis_store.max_rowid()
                if hasattr(self.thesis_store, "max_rowid")
                else 0
            )
            bucket = int(ts_val // 14400)
            if self._macro_bucket != bucket:
                self._macro_text = self._build_p1_slow(bundle.contexts_by_symbol, cutoff_ms=bucket * 14400000)
                self._macro_bucket = bucket
            p1_text = self._macro_text
            self.snapshot_store.commit_checkpoint(
                snapshot_id=bundle.snapshot_id,
                now_ts=ts_val,
                seq=current_seq,
                p1_text=p1_text,
                regime_signature=regime_signature,
                thesis_watermark=watermark,
            )
            return p1_text, ResyncMode.RESYNC
        if mode == ResyncMode.LOCAL_RECONSTRUCT:
            self.snapshot_store.advance_seq(current_seq)
        return self.snapshot_store.current.p1_text, mode

    def _record_and_format_trajectory(
        self,
        symbol: str,
        ctx: Mapping[str, Any],
        feat_obj: Any | None,
        *,
        snapshot_id: str,
    ) -> str:
        sym_u = str(symbol or "").strip().upper()
        ohlcv = ctx.get("ohlcv_by_tf") or {}
        bars_15m = ohlcv.get("15m") or []
        bar_rsis = _compute_last_rsi_steps_from_bars(bars_15m, steps=3, period=14)
        cur_rsi: float | None = bar_rsis[-1] if bar_rsis else None
        if cur_rsi is None:
            ind = ctx.get("indicators") or (ctx.get("market_snapshot") or {}).get("indicators") or {}
            if ind.get("rsi_15m") is not None:
                cur_rsi = float(ind["rsi_15m"])

        micro = ctx.get("microstructure_and_liquidity") or {}
        of_sec = micro.get("orderflow") or {}
        of_metrics = of_sec.get("metrics") or {}
        raw_cvd = (
            of_metrics.get("cvd_ratio_60s")
            if of_metrics.get("cvd_ratio_60s") is not None
            else (
                of_sec.get("imbalance")
                if of_sec.get("imbalance") is not None
                else of_sec.get("cvd_or_delta")
            )
        )
        cur_cvd: float | None = float(raw_cvd) if raw_cvd is not None else None

        raw_oi4h: Any = None
        if feat_obj is not None:
            raw_oi4h = (
                feat_obj.get("oi_delta_4h_pct")
                if isinstance(feat_obj, Mapping)
                else getattr(feat_obj, "oi_delta_4h_pct", None)
            )
        if raw_oi4h is None:
            mf_dict = micro.get("market_features") or {}
            raw_oi4h = mf_dict.get("oi_delta_4h_pct")
        cur_oi4h: float | None = float(raw_oi4h) if raw_oi4h is not None else None

        buf = self._traj_history.setdefault(sym_u, deque(maxlen=3))
        if self._traj_last_snap_by_sym.get(sym_u) != str(snapshot_id):
            buf.append({"rsi15": cur_rsi, "cvd60": cur_cvd, "oi4h": cur_oi4h})
            self._traj_last_snap_by_sym[sym_u] = str(snapshot_id)

        hist_rsis = [float(x["rsi15"]) for x in buf if x.get("rsi15") is not None]
        rsi_steps = hist_rsis if len(hist_rsis) >= len(bar_rsis) and len(hist_rsis) >= 2 else (bar_rsis or hist_rsis)
        cvd_steps = [float(x["cvd60"]) for x in buf if x.get("cvd60") is not None]
        oi4h_steps = [float(x["oi4h"]) for x in buf if x.get("oi4h") is not None]
        return format_trajectory_v1_line(
            sym_u,
            rsi_steps=rsi_steps,
            cvd_steps=cvd_steps,
            oi4h_steps=oi4h_steps,
        )

    def _intra_hour_thesis_delta(self) -> str:
        cp = self.snapshot_store.current
        if cp is None or not hasattr(self.thesis_store, "render_intra_hour_delta_block"):
            return ""
        return self.thesis_store.render_intra_hour_delta_block(
            since_rowid=cp.thesis_watermark
        )

    def assemble_v45_snapshot(
        self,
        *,
        bundle: Any,
        trigger_summary: str = "HEARTBEAT",
        forecasts_by_symbol: Mapping[str, Any] | None = None,
        institutional_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
        deribit_vol: Mapping[str, Any] | None = None,
        alarms_5s: Sequence[str] = (),
        journal_cards: Sequence[Mapping[str, Any]] = (),
        recent_lessons: Sequence[str] = (),
        strategist_line: str | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
        position_hints_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
        allowed_symbols: Sequence[str] | set[str] | None = None,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
        now_ts: float | None = None,
    ) -> AssembledPrompt:
        """Assemble cache-compatible 3-layer Hermes v4.5 snapshot (<= 3,500 SP tokens across 7 pairs).

        Budgets:
          - P0 (Static Constitution): <= 800 SP tokens (byte-stable)
          - P1 (Slow Macro, 1x/hour): <= 750 SP tokens (`MACRO_GLOBAL` + 7x `P1_MAC`)
          - P2 (Dynamic Tail): <= 1,950 SP tokens (7x `PAIR_V2` + `ALARMS_5S` + `JOURNAL_ACTIVE` + `ACC_RISK`)
        """
        ts_val = time.time() if now_ts is None else float(now_ts)
        session = _utc_session_v45(ts_val)
        p0_v45 = build_p0_v45_constitution()

        mode = self.snapshot_store.resolve_mode(
            now_ts=ts_val,
            current_seq=current_seq,
            regime_signature=regime_signature,
        )
        hour_bucket = int(ts_val // 3600)
        if mode == ResyncMode.RESYNC or self._v45_macro_bucket != hour_bucket or not self._v45_p1_text:
            btc_ctx_p1 = (bundle.contexts_by_symbol or {}).get("BTCUSDT")
            btc_sv3_p1 = _resolve_structural_v3_from_ctx("BTCUSDT", btc_ctx_p1, allow_compute=True)
            p1_lines = [
                format_macro_global_v45(
                    market_leader=getattr(bundle, "market_leader", None),
                    external_advisory=getattr(bundle, "external_advisory", None),
                    deribit_vol=deribit_vol,
                    session=session,
                    btc_swing_4h=btc_sv3_p1.get("btc_swing_4h"),
                )
            ]
            cutoff_ms = float(hour_bucket * 3_600_000)
            for sym in sorted(bundle.contexts_by_symbol.keys()):
                p1_lines.append(
                    format_p1_mac_v45(
                        sym,
                        bundle.contexts_by_symbol[sym],
                        serializer=self.serializer,
                        cutoff_ms=cutoff_ms,
                    )
                )
            p1_slow = "\n".join(p1_lines)
            self._v45_p1_text = p1_slow
            self._v45_macro_bucket = hour_bucket
            self.snapshot_store.commit_checkpoint(
                snapshot_id=str(getattr(bundle, "snapshot_id", "v45")),
                now_ts=ts_val,
                seq=current_seq,
                p1_text=p1_slow,
                regime_signature=regime_signature,
                thesis_watermark=0,
            )
            resync_mode = ResyncMode.RESYNC
        else:
            p1_slow = self._v45_p1_text
            if mode == ResyncMode.LOCAL_RECONSTRUCT:
                self.snapshot_store.advance_seq(current_seq)
            resync_mode = mode

        self.last_resync_mode = resync_mode
        p2_lines: list[str] = [
            f"SNAP_V45|id={getattr(bundle, 'snapshot_id', 'na')}|mode={resync_mode.value}|trig={str(trigger_summary)[:40]}"
        ]
        feats_map = getattr(bundle, "features_by_symbol", None) or {}
        scens_map = getattr(bundle, "scenarios_by_symbol", None) or {}
        inst_map = institutional_by_symbol or {}
        fc_map = forecasts_by_symbol or {}
        pos_hints = position_hints_by_symbol or {}
        allowed_set = (
            {str(s).strip().upper() for s in allowed_symbols if str(s).strip()}
            if allowed_symbols is not None
            else None
        )
        vst_st_occ = getattr(bundle, "vst_status", None) or {}
        occupied_state_by_sym: dict[str, str] = {}
        for p in (vst_st_occ.get("open_positions") or []):
            if not isinstance(p, Mapping):
                continue
            psym = str(p.get("symbol") or "").strip().upper()
            pqty = float(p.get("contracts") or p.get("qty") or 0.0)
            if psym and pqty > 0 and (allowed_set is None or psym in allowed_set):
                pside = str(p.get("positionSide") or p.get("side") or "LONG").strip().upper()
                occupied_state_by_sym[psym] = f"IN_POS_{'SHORT' if 'SHORT' in pside else 'LONG'}"
        for o in (vst_st_occ.get("open_orders") or []):
            if not isinstance(o, Mapping):
                continue
            osym = str(o.get("symbol") or "").strip().upper()
            if osym and not o.get("reduceOnly") and not o.get("ro") and (allowed_set is None or osym in allowed_set):
                occupied_state_by_sym.setdefault(osym, "PENDING_ORD")

        for sym in sorted(bundle.contexts_by_symbol.keys()):
            ctx = bundle.contexts_by_symbol[sym]
            sym_u = str(sym).upper()
            line = format_pair_v2_wire(
                sym,
                ctx,
                forecast=fc_map.get(sym),
                features=feats_map.get(sym),
                scenario=scens_map.get(sym),
                institutional=inst_map.get(sym),
                session=session,
                position_hint=pos_hints.get(sym),
            )
            if allowed_set is not None and sym_u not in allowed_set:
                line = f"{line}|STATE=ANCHOR_RO"
            elif sym_u in occupied_state_by_sym:
                line = f"{line}|STATE={occupied_state_by_sym[sym_u]}"
            p2_lines.append(line)

        strat_avoid, strat_bias = _parse_strat_wire_meta(strategist_line)
        ref_brackets_line = build_ref_brackets_line(
            bundle,
            institutional_by_symbol=inst_map,
            avoid_symbols=strat_avoid,
            allowed_symbols=allowed_set,
            occupied_symbols=set(occupied_state_by_sym.keys()),
            strat_bias=strat_bias,
            max_pairs=3,
        )
        if ref_brackets_line:
            p2_lines.append(ref_brackets_line)

        if alarms_5s:
            compact_alarms = ";".join(str(a)[:48] for a in list(alarms_5s)[:4])
            p2_lines.append(f"ALARMS_5S|{compact_alarms}")
        else:
            p2_lines.append("ALARMS_5S|NONE")

        if journal_cards:
            j_items: list[str] = []
            for card in list(journal_cards)[:4]:
                if isinstance(card, Mapping):
                    c_sym = str(card.get("symbol") or "").upper()
                    c_side = str(card.get("side") or "")[:1].upper()
                    c_st = str(card.get("status") or "OPEN")[:6].upper()
                    c_r = _v45_f(card.get("unrealized_r", card.get("pnl_r")), "+.1f", "0.0")
                    j_items.append(f"{c_sym}:{c_side}:{c_st}:{c_r}R")
            p2_lines.append("JOURNAL_ACTIVE|" + (";".join(j_items) if j_items else "NONE"))
        else:
            p2_lines.append("JOURNAL_ACTIVE|NONE")

        if recent_lessons:
            compact_lessons = ";".join(str(x)[:72] for x in list(recent_lessons)[:3])
            p2_lines.append(f"JOURNAL_LESSONS|{compact_lessons}")

        if strategist_line and str(strategist_line).strip():
            s_line = str(strategist_line).strip()
            if not s_line.startswith("STRAT_1H|"):
                s_line = f"STRAT_1H|{s_line}"
            p2_lines.append(s_line[:420])

        acc = account_risk_ctx if isinstance(account_risk_ctx, Mapping) else (getattr(bundle, "account_risk_ctx", None) or {})
        vst_st = getattr(bundle, "vst_status", None) or {}
        bal = vst_st.get("balance_vst") or {}
        eq_val = acc.get("equity_vst", bal.get("equity", bal.get("total", bal.get("free"))))
        pair_cap = acc.get("pair_cap_vst", 1000.0)
        cppi_cush = acc.get("cppi_cushion_pct", acc.get("remaining_cushion_pct", 20.0))
        core_used = acc.get("core_used_pct", 0.0)
        dd_pct = acc.get("drawdown_pct", 0.0)
        raw_open_pos = vst_st.get("open_positions") or []
        raw_open_ord = vst_st.get("open_orders") or []
        if allowed_set is not None:
            n_pos = sum(1 for p in raw_open_pos if isinstance(p, Mapping) and str(p.get("symbol") or "").upper() in allowed_set and float(p.get("contracts") or p.get("qty") or 0.0) > 0)
            n_ord = sum(1 for o in raw_open_ord if isinstance(o, Mapping) and str(o.get("symbol") or "").upper() in allowed_set)
            max_slots = max(1, len(allowed_set))
        else:
            n_pos = len(raw_open_pos)
            n_ord = int(vst_st.get("open_orders_count", len(raw_open_ord)))
            max_slots = 3
        p2_lines.append(
            f"ACC_RISK|eq={_fmt_equity_compact(eq_val)}|pair_cap={_v45_f(pair_cap, '.0f')}|cppi={_v45_f(cppi_cush, '.1f')}%|core={_v45_f(core_used, '.0f')}%|dd={_v45_f(dd_pct, '.1f')}%|pos={n_pos}|ord={n_ord}|slots={n_pos}/{max_slots}"
        )
        p2_lines.append("OUT:JSON_ONLY")

        p2_dynamic = "\n".join(p2_lines)
        # Keep v45_p2_dynamic compact by trimming REF_BRACKETS from 3 -> 2 pairs if over 2,240 SP tokens,
        # but NEVER drop below 2 tradable pairs (e.g. BTCUSDT + top non-avoided alt).
        if ref_brackets_line and _estimate_sp_tokens_cached(p2_dynamic) > 2240:
            ref_idx = p2_lines.index(ref_brackets_line)
            parts = ref_brackets_line.split("|")
            if len(parts) - 1 > 2:
                p2_lines[ref_idx] = "|".join(parts[:3])
                p2_dynamic = "\n".join(p2_lines)
        prefix_hash = hashlib.sha256((p0_v45 + "\n" + p1_slow).encode("utf-8")).hexdigest()[:16]
        context_hash = hashlib.sha256((prefix_hash + "\n" + p2_dynamic).encode("utf-8")).hexdigest()[:16]
        return AssembledPrompt(
            p0_static=p0_v45,
            p1_slow=p1_slow,
            p2_dynamic=p2_dynamic,
            images=[],
            prefix_hash=prefix_hash,
            p0_prefix_hash=hashlib.sha256(p0_v45.encode("utf-8")).hexdigest()[:16],
            p1_context_hash=hashlib.sha256(p1_slow.encode("utf-8")).hexdigest()[:16],
            context_hash=context_hash,
            resync_mode=resync_mode,
            estimated_p2_tokens=_estimate_sp_tokens_cached(p2_dynamic),
        )

    def assemble_stage1(
        self,
        *,
        bundle: Any,
        trigger_summary: str,
        forecasts_by_symbol: dict[str, dict[str, Any] | ForecastBundleV1] | None = None,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
        now_ts: float | None = None,
        lock_snapshots: Mapping[str, Any] | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
        recent_memory: RecentDecisionMemory | None = None,
    ) -> AssembledPrompt:
        if self.snapshot_format == "v45":
            return self.assemble_v45_snapshot(
                bundle=bundle,
                trigger_summary=trigger_summary,
                forecasts_by_symbol=forecasts_by_symbol,
                account_risk_ctx=account_risk_ctx,
                current_seq=current_seq,
                regime_signature=regime_signature,
                now_ts=now_ts,
            )
        p1_slow, resync_mode = self._ensure_p1(
            bundle,
            current_seq=current_seq,
            regime_signature=regime_signature,
            now_ts=now_ts,
        )
        self.last_resync_mode = resync_mode
        p2_parts: list[str] = [
            "=== P2_STAGE1_DYNAMIC_SCREENING ===",
            json.dumps(
                {
                    "snapshot_id": bundle.snapshot_id,
                    "resync_mode": resync_mode.value,
                    "trigger": trigger_summary,
                    "account": {
                        "free_vst": (bundle.vst_status.get("balance_vst") or {}).get("free"),
                        "open_pos": bundle.vst_status.get("open_positions", []),
                        "open_ord_cnt": bundle.vst_status.get("open_orders_count", 0),
                        "risk_limits": extract_account_risk_limits(bundle, self.risk_limits),
                    },
                },
                separators=(",", ":"),
                sort_keys=True,
            ),
        ]
        p2_parts.append(self._dynamic_macro_context(bundle.contexts_by_symbol))
        if self.trading_style in ("shark-cross-hedge", "shark-lock-ddn"):
            p2_parts.append(self._leg_status_line(bundle))
        acc_risk = account_risk_ctx if account_risk_ctx is not None else getattr(bundle, "account_risk_ctx", None)
        if isinstance(acc_risk, Mapping) and acc_risk:
            p2_parts.append(format_acc_risk_wire(acc_risk))
        locks_map = lock_snapshots if lock_snapshots is not None else getattr(bundle, "lock_snapshots", None)
        if isinstance(locks_map, Mapping):
            for l_sym in sorted(locks_map.keys()):
                l_snap = locks_map[l_sym]
                if l_snap is not None:
                    p2_parts.append(format_lock_state_wire(l_snap))
        if self.persona == "hermes":
            hour = datetime.fromtimestamp(time.time() if now_ts is None else now_ts, timezone.utc).hour
            session = "ASIA" if hour < 7 else "EU" if hour < 13 else "US" if hour < 21 else "OFF"
            self._session_tag = f"SESSION|{session}"
            p2_parts.append(self._session_tag)
        intra_delta = self._intra_hour_thesis_delta()
        if intra_delta:
            p2_parts.append(intra_delta)
        eff_recent = recent_memory if recent_memory is not None else self.recent_memory
        if eff_recent is not None:
            recent_blk = eff_recent.to_p2_block(now_ts=now_ts)
            if recent_blk:
                p2_parts.append(recent_blk)
        btc_line = format_btc_leader_line(getattr(bundle, "market_leader", None))
        if btc_line:
            p2_parts.append(btc_line)
        btc_liqmap_line = format_btc_liqmap_line(getattr(bundle, "market_leader", None))
        if btc_liqmap_line:
            p2_parts.append(btc_liqmap_line)
        ext_line = format_external_advisory_line(getattr(bundle, "external_advisory", None))
        if ext_line:
            p2_parts.append(ext_line)
        for sym in sorted(bundle.contexts_by_symbol.keys()):
            ctx = bundle.contexts_by_symbol[sym]
            snap = ctx.get("market_snapshot") or {}
            micro = ctx.get("microstructure_and_liquidity") or {}
            fc_fmt = format_forecast_for_prompt((forecasts_by_symbol or {}).get(sym))
            row: dict[str, Any] = {
                "sym": sym,
                "last": snap.get("last_price"),
                "spr_bps": snap.get("spread_bps"),
                "of_imb10": (micro.get("orderflow") or {}).get("imbalance"),
                "cvd": (micro.get("orderflow") or {}).get("cvd_or_delta"),
                "funding": (ctx.get("derivatives") or {}).get("funding_rate"),
            }
            comp_sec = micro.get("composite_signal") or {}
            if comp_sec.get("signal") is not None:
                row["comp_sig"] = comp_sec.get("signal")
            if comp_sec.get("score") is not None:
                row["comp_score"] = comp_sec.get("score")
            if not isinstance(fc_fmt, str):
                row["forecast"] = fc_fmt
            p2_parts.append(
                "PAIR_SUM|" + json.dumps(row, separators=(",", ":"), sort_keys=True)
            )
            if isinstance(fc_fmt, str):
                p2_parts.append(fc_fmt)
            feat_obj = (getattr(bundle, "features_by_symbol", None) or {}).get(sym)
            feat_line = format_market_feature_line(feat_obj)
            if feat_line:
                p2_parts.append(feat_line)
            scen_line = format_scenario_line(
                (getattr(bundle, "scenarios_by_symbol", None) or {}).get(sym)
            )
            if scen_line:
                p2_parts.append(scen_line)
            traj_line = self._record_and_format_trajectory(
                sym, ctx, feat_obj, snapshot_id=bundle.snapshot_id
            )
            if traj_line:
                p2_parts.append(traj_line)
            tac_line = format_tactical_indicators_line(self.serializer, sym, ctx)
            if tac_line:
                p2_parts.append(tac_line)
            bars_5m = (ctx.get("ohlcv_by_tf") or {}).get("5m") or []
            if bars_5m:
                p2_parts.append(
                    self.serializer.encode_ohlcv_delta_bps(sym, "5m", bars_5m, tail=10)
                )
        p2_parts.append("OUTPUT_CONTRACT: Return ONLY valid JSON matching STAGE1_SCHEMA.")
        images = (
            [self.serializer.render_screening_grid_webp(bundle.contexts_by_symbol, tf="15m")]
            if self.include_images
            else []
        )
        return self._finalize(p1_slow, "\n".join(p2_parts), images, resync_mode)

    def assemble_stage2(
        self,
        *,
        bundle: Any,
        candidate_symbol: str,
        stage1_summary: dict[str, Any],
        forecast: dict[str, Any] | ForecastBundleV1 | None = None,
        lock_snapshots: Mapping[str, Any] | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
        recent_memory: RecentDecisionMemory | None = None,
        now_ts: float | None = None,
    ) -> AssembledPrompt:
        p1_slow = (
            self.snapshot_store.current.p1_text
            if self.snapshot_store.current is not None
            else self._build_p1_slow(bundle.contexts_by_symbol)
        )
        sym = candidate_symbol.upper()
        cand_ctx = bundle.contexts_by_symbol[sym]
        cand_text, images = serialize_stage2_candidate(
            self.serializer,
            cand_ctx,
            include_images=self.include_images,
            ohlcv_tail=25,
        )
        fc_fmt = format_forecast_for_prompt(forecast)
        s2_header: dict[str, Any] = {
            "snapshot_id": bundle.snapshot_id,
            "candidate": sym,
            "stage1": stage1_summary,
            "account": {
                "free_vst": (bundle.vst_status.get("balance_vst") or {}).get("free"),
                "open_pos": bundle.vst_status.get("open_positions", []),
                "open_orders": bundle.vst_status.get("open_orders", []),
                "risk_limits": extract_account_risk_limits(bundle, self.risk_limits),
            },
        }
        if not isinstance(fc_fmt, str):
            s2_header["forecast"] = fc_fmt

        p2_parts = [
            "=== P2_STAGE2_DEEP_DRILLDOWN ===",
            json.dumps(s2_header, separators=(",", ":"), sort_keys=True),
        ]
        if self.trading_style == 'arena_standard':
            p2_parts.append('EXEC_PROFILE_V1|style=ARENA_STANDARD|risk_budget_vst=25..40|no_loss_close=NO|invalidation_exit=REQUIRED|prefer_limit=YES|note=Close or reduce IMMEDIATELY upon invalidation_price breach; never wait passively for exchange STOP_MARKET.')
        if self.trading_style == 'scalp-hedge':
            p2_parts.append('EXEC_PROFILE_V1|style=SCALP_HEDGE|target_net_tp_vst=30..50|no_loss_close=CONDITIONAL|invalidation_escape=YES|hedge_on_setup_flip=YES|prefer_limit=YES|note=Harvest 30-50 VST profits quickly; Close invalidated legs if no positive EV hedge exists; open opposing hedge leg when setup flips.')
        p2_parts.append(self._dynamic_macro_context(bundle.contexts_by_symbol))
        if self.trading_style in ("shark-cross-hedge", "shark-lock-ddn"):
            p2_parts.append(self._leg_status_line(bundle))
        acc_risk = account_risk_ctx if account_risk_ctx is not None else getattr(bundle, "account_risk_ctx", None)
        if isinstance(acc_risk, Mapping) and acc_risk:
            p2_parts.append(format_acc_risk_wire(acc_risk))
        locks_map = lock_snapshots if lock_snapshots is not None else getattr(bundle, "lock_snapshots", None)
        if isinstance(locks_map, Mapping):
            for l_sym in sorted(locks_map.keys()):
                l_snap = locks_map[l_sym]
                if l_snap is not None:
                    p2_parts.append(format_lock_state_wire(l_snap))
        if self.persona == "hermes" and self._session_tag:
            p2_parts.append(self._session_tag)
        intra_delta = self._intra_hour_thesis_delta()
        if intra_delta:
            p2_parts.append(intra_delta)
        eff_recent = recent_memory if recent_memory is not None else self.recent_memory
        if eff_recent is not None:
            recent_blk = eff_recent.to_p2_block(now_ts=now_ts)
            if recent_blk:
                p2_parts.append(recent_blk)
        btc_line = format_btc_leader_line(getattr(bundle, "market_leader", None))
        if btc_line:
            p2_parts.append(btc_line)
        btc_liqmap_line = format_btc_liqmap_line(getattr(bundle, "market_leader", None))
        if btc_liqmap_line:
            p2_parts.append(btc_liqmap_line)
        ext_line = format_external_advisory_line(getattr(bundle, "external_advisory", None))
        if ext_line:
            p2_parts.append(ext_line)
        if isinstance(fc_fmt, str):
            p2_parts.append(fc_fmt)
        feat_obj = (getattr(bundle, "features_by_symbol", None) or {}).get(sym)
        feat_line = format_market_feature_line(feat_obj)
        if feat_line:
            p2_parts.append(feat_line)
        scen_line = format_scenario_line(
            (getattr(bundle, "scenarios_by_symbol", None) or {}).get(sym)
        )
        if scen_line:
            p2_parts.append(scen_line)
        traj_line = self._record_and_format_trajectory(
            sym, cand_ctx, feat_obj, snapshot_id=bundle.snapshot_id
        )
        if traj_line:
            p2_parts.append(traj_line)
        liq = (cand_ctx.get("microstructure_and_liquidity") or {}).get("liqmap") or {}
        if liq.get("source_type"):
            tiers = ",".join(f"{key}={(liq.get(key) or {}).get('pava_tier','UNAVAILABLE')}"
                             for key in ("nearest_long_liq","nearest_short_liq"))
            p2_parts.append(f"LIQMAP_SRC|source_type={liq['source_type']}|{tiers}")
        levels = cand_ctx.get("structural_levels") or (cand_ctx.get("microstructure_and_liquidity") or {}).get("structural_levels")
        if levels:
            p2_parts.append(format_struct_v1_line(sym,levels.get("vwap_metrics") or {},levels.get("avwap_lock"),
                                                levels.get("vbp_swings") or {},levels.get("hedge_trigger_bps")))
        p2_parts.append(cand_text)
        p2_parts.append("OUTPUT_CONTRACT: Return ONLY valid JSON matching STAGE2_SCHEMA.")
        return self._finalize(p1_slow, "\n".join(p2_parts), images, ResyncMode.CACHE_HIT)

    def _build_v5_p1_macro(
        self,
        bundle: Any,
        *,
        bucket: int,
    ) -> str:
        """Byte-stable 4h V5 P1 macro block (~1,000-1,500 SP across 7 pairs; zero dynamic timestamps)."""
        from quantum_edge_core.execution.analytics_enricher import closed_analytics_bars

        cutoff_ms = float(bucket * 14_400_000)
        lines: list[str] = ["=== P1_4H_MACRO_V5 ==="]
        for sym in sorted(bundle.contexts_by_symbol.keys()):
            ohlcv = (bundle.contexts_by_symbol[sym].get("ohlcv_by_tf") or {})
            for tf in ("4h", "1d"):
                step = 14_400_000 if tf == "4h" else 86_400_000
                bars = closed_analytics_bars(ohlcv.get(tf) or [], step, now_ms=cutoff_ms)
                if bars:
                    prof = self.serializer.build_structural_profile(tf, bars)
                    lines.append(
                        f"MACRO|{sym}|{tf}|" + self.serializer.encode_structural_profile_wire(prof)
                    )
        return "\n".join(lines)

    def assemble_v5_stage1(
        self,
        *,
        bundle: Any,
        forecasts_by_symbol: Mapping[str, Any] | None = None,
        flow_by_symbol: Mapping[str, Any] | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
        now_ts: float | None = None,
    ) -> AssembledPrompt:
        """Canonical V5 Stage-1 assembler:
        - P0 (build_p0_v5_prefix) >= 4,096 SP, byte-stable
        - P0 + P1 strictly in [4,096, 7,500] SP with zero P1 -> P2 spillover
        - P2_S1 <= 3,200 SP (7 pairs x FLOW+FEAT+FORECAST+SCEN + header; ZERO comp_sig:null, ZERO DELTA_BPS_V1!)
        """
        from quantum_edge_core.orchestrator.prompts import build_p0_v5_prefix

        ts_val = time.time() if now_ts is None else float(now_ts)
        bucket = int(ts_val // 14_400)
        p0_v5 = build_p0_v5_prefix()
        if self._macro_bucket != bucket or not self._macro_text.startswith("=== P1_4H_MACRO_V5 ==="):
            self._macro_text = self._build_v5_p1_macro(bundle, bucket=bucket)
            self._macro_bucket = bucket
        p1_v5 = self._macro_text
        # Hard guard: keep P0+P1 <= 7,500 SP strictly without pushing lines into P2
        p0_tok = estimate_sp_tokens_pessimistic(p0_v5 + "\n")
        if p0_tok + estimate_sp_tokens_pessimistic(p1_v5) > 7500:
            rem = max(0, 7500 - p0_tok)
            kept: list[str] = []
            for ln in p1_v5.splitlines():
                lt = estimate_sp_tokens_pessimistic(ln + "\n")
                if rem - lt < 0:
                    break
                kept.append(ln)
                rem -= lt
            p1_v5 = "\n".join(kept)

        btc_line = format_btc_leader_line(getattr(bundle, "market_leader", None))
        ext_line = format_external_advisory_line(getattr(bundle, "external_advisory", None))
        acc_risk = account_risk_ctx if account_risk_ctx is not None else getattr(bundle, "account_risk_ctx", None)
        acc_line = format_acc_risk_wire(acc_risk) if isinstance(acc_risk, Mapping) and acc_risk else "ACC_RISK|eq=NA|dd=0%"
        btc_4h_bps = float((getattr(bundle, "market_leader", None) or {}).get("chg_4h_bps") or 0.0)

        p2_lines: list[str] = ["=== P2_V5_STAGE1 ==="]
        if btc_line:
            p2_lines.append(btc_line)
        if ext_line:
            p2_lines.append(ext_line)
        p2_lines.append(acc_line)

        for sym in sorted(bundle.contexts_by_symbol.keys()):
            ctx = bundle.contexts_by_symbol[sym]
            p2_lines.append(format_flow_v1_line(sym, ctx, flow_obj=(flow_by_symbol or {}).get(sym)))
            feat_obj = (getattr(bundle, "features_by_symbol", None) or {}).get(sym)
            p2_lines.append(format_feat_v1_line(sym, feat_obj, ctx, btc_4h_bps=btc_4h_bps))
            p2_lines.append(format_forecast_v1_line(sym, (forecasts_by_symbol or {}).get(sym)))
            p2_lines.append(format_scen_v1_line(sym, (getattr(bundle, "scenarios_by_symbol", None) or {}).get(sym)))

        p2_v5 = "\n".join(p2_lines)
        p0_hash = hashlib.sha256(p0_v5.encode("utf-8")).hexdigest()[:16]
        p1_hash = hashlib.sha256(p1_v5.encode("utf-8")).hexdigest()[:16]
        prefix_hash = hashlib.sha256((p0_v5 + "\n" + p1_v5).encode("utf-8")).hexdigest()[:16]
        context_hash = hashlib.sha256((prefix_hash + "\n" + p2_v5).encode("utf-8")).hexdigest()[:16]
        return AssembledPrompt(
            p0_static=p0_v5,
            p1_slow=p1_v5,
            p2_dynamic=p2_v5,
            images=[],
            prefix_hash=prefix_hash,
            p0_prefix_hash=p0_hash,
            p1_context_hash=p1_hash,
            context_hash=context_hash,
            resync_mode=ResyncMode.CACHE_HIT if current_seq > 0 else ResyncMode.RESYNC,
            estimated_p2_tokens=estimate_sp_tokens_pessimistic(p2_v5),
        )

    def assemble_v5_stage2(
        self,
        *,
        bundle: Any,
        candidate_symbol: str,
        forecast: Any | None = None,
        flow_obj: Any | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> AssembledPrompt:
        """Canonical V5 Stage-2 assembler: 1 pair x 6 wire lines + L2_TOP15 + 25-bar OHLCV_TICK_V1 (>= 2,050 SP)."""
        from quantum_edge_core.orchestrator.prompts import build_p0_v5_prefix

        ts_val = time.time() if now_ts is None else float(now_ts)
        bucket = int(ts_val // 14_400)
        p0_v5 = build_p0_v5_prefix()
        if self._macro_bucket != bucket or not self._macro_text.startswith("=== P1_4H_MACRO_V5 ==="):
            self._macro_text = self._build_v5_p1_macro(bundle, bucket=bucket)
            self._macro_bucket = bucket
        p1_v5 = self._macro_text
        sym = candidate_symbol.upper()
        ctx = bundle.contexts_by_symbol[sym]
        micro = ctx.get("microstructure_and_liquidity") or {}
        btc_4h_bps = float((getattr(bundle, "market_leader", None) or {}).get("chg_4h_bps") or 0.0)
        acc_risk = account_risk_ctx if account_risk_ctx is not None else getattr(bundle, "account_risk_ctx", None)

        p2_lines: list[str] = [f"=== P2_V5_STAGE2|{sym} ==="]
        if isinstance(acc_risk, Mapping) and acc_risk:
            p2_lines.append(format_acc_risk_wire(acc_risk))
        p2_lines.append(format_flow_v1_line(sym, ctx, flow_obj=flow_obj))
        p2_lines.append(format_feat_v1_line(sym, (getattr(bundle, "features_by_symbol", None) or {}).get(sym), ctx, btc_4h_bps=btc_4h_bps))
        p2_lines.append(format_forecast_v1_line(sym, forecast))
        p2_lines.append(format_scen_v1_line(sym, (getattr(bundle, "scenarios_by_symbol", None) or {}).get(sym)))
        levels = ctx.get("structural_levels") or micro.get("structural_levels") or {}
        p2_lines.append(
            format_struct_v1_line(
                sym,
                levels.get("vwap_metrics") or {},
                levels.get("avwap_lock"),
                levels.get("vbp_swings") or {},
                levels.get("hedge_trigger_bps"),
            )
            + (f"|atr15={float(levels['atr_15m_bps']):.0f}" if levels.get("atr_15m_bps") is not None else "")
        )
        p2_lines.append(format_liqmap_src_line(sym, micro.get("liqmap")))
        cand_text, images = serialize_stage2_candidate(
            self.serializer, ctx, include_images=self.include_images, ohlcv_tail=25
        )
        p2_lines.append(cand_text)
        p2_v5 = "\n".join(p2_lines)
        p0_hash = hashlib.sha256(p0_v5.encode("utf-8")).hexdigest()[:16]
        p1_hash = hashlib.sha256(p1_v5.encode("utf-8")).hexdigest()[:16]
        prefix_hash = hashlib.sha256((p0_v5 + "\n" + p1_v5).encode("utf-8")).hexdigest()[:16]
        context_hash = hashlib.sha256((prefix_hash + "\n" + p2_v5).encode("utf-8")).hexdigest()[:16]
        return AssembledPrompt(
            p0_static=p0_v5,
            p1_slow=p1_v5,
            p2_dynamic=p2_v5,
            images=images,
            prefix_hash=prefix_hash,
            p0_prefix_hash=p0_hash,
            p1_context_hash=p1_hash,
            context_hash=context_hash,
            resync_mode=ResyncMode.CACHE_HIT,
            estimated_p2_tokens=estimate_sp_tokens_pessimistic(p2_v5),
        )

    def observe_cache_result(
        self,
        cache_read_tokens: int | None,
        *,
        prompt_tokens: int | None = None,
        stage: str = "stage2_drill",
    ) -> bool:
        return self.snapshot_store.observe_cache_result(
            cache_read_tokens, prompt_tokens=prompt_tokens, stage=stage
        )

    def upsert_thesis(
        self,
        *,
        decision_id: str,
        decision: TradeDecisionV2,
        snapshot_id: str,
    ) -> None:
        self.thesis_store.upsert_from_decision(
            decision_id=decision_id,
            decision=decision,
            snapshot_id=snapshot_id,
        )

    def _finalize(
        self,
        p1_slow: str,
        p2_dynamic: str,
        images: list[ImageAttachment],
        resync_mode: ResyncMode,
    ) -> AssembledPrompt:
        if self.persona == "hermes":
            remaining = 7500 - _estimate_sp_tokens_cached(self.p0_static + "\n")
            if remaining < 0:
                raise ValueError("Hermes P0 exceeds the 7500-token prefix budget")
            # Keep complete macro/thesis lines. Overflow stays visible in the dynamic tail.
            lines = p1_slow.splitlines(keepends=True)
            for index, line in enumerate(lines):
                remaining -= _estimate_sp_tokens_cached(line)
                if remaining < 0:
                    p1_slow = "".join(lines[:index]).rstrip("\n")
                    p2_dynamic = "".join(lines[index:]) + "\n" + p2_dynamic
                    break
        prefix_hash = hashlib.sha256(
            (self.p0_static + "\n" + p1_slow).encode("utf-8")
        ).hexdigest()[:16]
        context_hash = hashlib.sha256(
            (prefix_hash + "\n" + p2_dynamic).encode("utf-8")
        ).hexdigest()[:16]
        est_img_toks = sum(im.token_budget for im in images)
        est_p2_toks = len(p2_dynamic) // 3 + est_img_toks
        return AssembledPrompt(
            p0_static=self.p0_static,
            p1_slow=p1_slow,
            p2_dynamic=p2_dynamic,
            images=images,
            prefix_hash=prefix_hash,
            p0_prefix_hash=hashlib.sha256(self.p0_static.encode("utf-8")).hexdigest()[:16],
            p1_context_hash=hashlib.sha256(p1_slow.encode("utf-8")).hexdigest()[:16],
            context_hash=context_hash,
            resync_mode=resync_mode,
            estimated_p2_tokens=est_p2_toks,
        )


# Compatible alias per Phase 4 specification
PrefixPromptAssembler = PrefixContextAssembler

__all__ = [
    "AssembledPrompt",
    "CheckpointState",
    "PrefixContextAssembler",
    "PrefixPromptAssembler",
    "RecentCycleRecord",
    "RecentDecisionMemory",
    "ResyncMode",
    "SnapshotStore",
    "THESIS_SCHEMA_SQL",
    "ThesisMemoryStore",
    "estimate_sp_tokens_pessimistic",
    "format_acc_risk_wire",
    "format_feat_v1_line",
    "format_flow_v1_line",
    "format_forecast_v1_line",
    "format_liqmap_src_line",
    "format_lock_state_wire",
    "format_macro_global_v45",
    "format_p1_mac_v45",
    "format_pair_v2_wire",
    "format_risk_brief_line",
    "format_scen_v1_line",
    "format_trajectory_v1_line",
]
