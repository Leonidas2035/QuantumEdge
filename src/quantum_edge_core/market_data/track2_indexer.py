"""Isolated RAM-first Track-2 Microstructure Indexer (Arena v3.0 Phase 1, AG-03).

Streams real ``track2_chunk_*.parquet`` files (and optional ``replay.jsonl`` archives)
using ``polars`` when installed or zero-copy ``pyarrow`` streaming otherwise.

Protocol & Hygiene Guarantees:
  - Handles the real live schema ``['ts_ms', 'channel', 'payload_json']`` as well as
    flat schemas carrying ``exchange_ts_ms`` / ``local_recv_ts_ms`` / ``symbol`` / ``trade_id``.
  - Drops packets whose network lag ``local_recv_ts_ms - exchange_ts_ms > 5_000 ms``.
  - Deduplicates trade prints strictly by string ``trade_id`` (preserves IDs > 2^53).
  - Never forward-fills L2 across Track-1 60d archives.
  - Marks any symbol/segment with ``< 50`` rows as ``INSUFFICIENT_SAMPLE_N_LT_50``.
  - Emits immutable ``track2_manifest.json`` with ``track2_sha256``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

MAX_NETWORK_LAG_MS = 5_000
MIN_QUALIFIED_SAMPLE_ROWS = 50
DEFAULT_TRACK2_INDEX_DIR = Path("/dev/shm/quantumedge/arena_v3/track2_indexed")

HAS_POLARS = importlib.util.find_spec("polars") is not None


def _utc_date_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _extract_symbol_from_payload(channel: str, payload: dict[str, Any]) -> str:
    raw = payload.get("symbol") or payload.get("sym")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().replace("-", "").replace("/", "").upper()
    ccy = payload.get("currency")
    if isinstance(ccy, str) and ccy.strip():
        return f"{ccy.strip().upper()}USDT"
    ch_u = channel.upper()
    for base in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "SOLUSDT", "XRPUSDT"):
        if base in ch_u:
            return base
    return "GLOBAL"


def _normalize_row(raw: dict[str, Any], *, default_channel: str = "unknown") -> dict[str, Any] | None:
    """Normalize either real chunk rows (ts_ms, channel, payload_json) or flat rows."""
    channel = str(raw.get("channel") or default_channel)
    payload_raw = raw.get("payload_json")
    payload: dict[str, Any] = {}
    if isinstance(payload_raw, str) and payload_raw:
        try:
            decoded = json.loads(payload_raw)
            if isinstance(decoded, dict):
                payload = decoded
        except Exception:
            payload = {}
    elif isinstance(raw.get("payload"), dict):
        payload = dict(raw["payload"])

    local_ts_raw = raw.get("local_recv_ts_ms")
    if local_ts_raw is None:
        local_ts_raw = raw.get("ts_ms")
    if local_ts_raw is None:
        return None
    try:
        local_ts_ms = int(local_ts_raw)
    except (TypeError, ValueError):
        return None

    ex_ts_raw = raw.get("exchange_ts_ms")
    if ex_ts_raw is None:
        ex_ts_raw = payload.get("ts_ms") or payload.get("exchange_ts_ms") or payload.get("ts")
    exchange_ts_ms: int | None = None
    if ex_ts_raw is not None:
        try:
            cand = int(ex_ts_raw)
            if cand > 0:
                exchange_ts_ms = cand
        except (TypeError, ValueError):
            exchange_ts_ms = None

    symbol = raw.get("symbol")
    if isinstance(symbol, str) and symbol.strip():
        sym_norm = symbol.strip().replace("-", "").replace("/", "").upper()
    else:
        sym_norm = _extract_symbol_from_payload(channel, payload)

    raw_tid = raw.get("trade_id")
    if raw_tid is None:
        raw_tid = payload.get("trade_id") or payload.get("t")
    trade_id = str(raw_tid) if raw_tid is not None and str(raw_tid) != "" else None

    if payload_raw is None:
        payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    else:
        payload_json = str(payload_raw)

    return {
        "symbol": sym_norm,
        "date_utc": _utc_date_str(exchange_ts_ms if exchange_ts_ms is not None else local_ts_ms),
        "channel": channel,
        "local_recv_ts_ms": local_ts_ms,
        "exchange_ts_ms": exchange_ts_ms if exchange_ts_ms is not None else local_ts_ms,
        "lag_ms": (local_ts_ms - exchange_ts_ms) if exchange_ts_ms is not None else 0,
        "trade_id": trade_id or "",
        "payload_json": payload_json,
    }


def _iter_parquet_rows(path: Path) -> list[dict[str, Any]]:
    if HAS_POLARS:
        import polars as pl  # type: ignore[import-not-found]

        return pl.read_parquet(path).to_dicts()
    table = pq.read_table(path)
    return table.to_pylist()


def _iter_replay_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            ctxs = obj.get("contexts_by_symbol")
            if isinstance(ctxs, dict):
                rec_ts = obj.get("ts_ms")
                if rec_ts is None and isinstance(obj.get("recorded_utc"), str):
                    try:
                        rec_ts = int(
                            datetime.fromisoformat(obj["recorded_utc"].replace("Z", "+00:00")).timestamp() * 1000
                        )
                    except Exception:
                        rec_ts = None
                for sym, ctx in ctxs.items():
                    if not isinstance(ctx, dict):
                        continue
                    ob = ctx.get("orderbook") or {}
                    rows.append(
                        {
                            "symbol": str(sym).upper(),
                            "channel": "replay_bundle_ob",
                            "local_recv_ts_ms": rec_ts or ob.get("timestamp") or 0,
                            "exchange_ts_ms": ob.get("timestamp") or rec_ts or 0,
                            "payload": {"symbol": str(sym).upper(), "orderbook_levels": len(ob.get("bids") or [])},
                        }
                    )
            else:
                rows.append(obj)
    return rows


class Track2MicrostructureIndexer:
    """Zero-copy RAM-first Track-2 chunk & replay indexer (no Track-1 forward-fill)."""

    def __init__(
        self,
        *,
        max_lag_ms: int = MAX_NETWORK_LAG_MS,
        min_qualified_rows: int = MIN_QUALIFIED_SAMPLE_ROWS,
    ) -> None:
        self.max_lag_ms = int(max_lag_ms)
        self.min_qualified_rows = int(min_qualified_rows)
        self.backend = "polars" if HAS_POLARS else "pyarrow"

    def index_directory(
        self,
        source_dir: Path | str,
        out_dir: Path | str | None = None,
        *,
        include_replay_jsonl: bool = True,
        max_chunks: int | None = None,
    ) -> dict[str, Any]:
        src = Path(source_dir)
        dst = Path(out_dir) if out_dir is not None else DEFAULT_TRACK2_INDEX_DIR
        dst.mkdir(parents=True, exist_ok=True)

        chunk_files = sorted(src.glob("track2_chunk_*.parquet"))
        if max_chunks is not None:
            chunk_files = chunk_files[: max(0, int(max_chunks))]
        replay_files = sorted(src.glob("*replay*.jsonl")) if include_replay_jsonl else []

        partitions: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        seen_trade_ids: set[tuple[str, str]] = set()
        dropped_high_lag = 0
        dropped_dup_trades = 0
        total_rows = 0

        def _ingest(raw_rows: list[dict[str, Any]], default_channel: str) -> None:
            nonlocal dropped_high_lag, dropped_dup_trades, total_rows
            for raw in raw_rows:
                rec = _normalize_row(raw, default_channel=default_channel)
                if rec is None:
                    continue
                if rec["lag_ms"] > self.max_lag_ms:
                    dropped_high_lag += 1
                    continue
                if rec["trade_id"]:
                    t_key = (rec["symbol"], rec["trade_id"])
                    if t_key in seen_trade_ids:
                        dropped_dup_trades += 1
                        continue
                    seen_trade_ids.add(t_key)
                partitions[(rec["symbol"], rec["date_utc"])].append(rec)
                total_rows += 1

        for cf in chunk_files:
            _ingest(_iter_parquet_rows(cf), "track2_chunk")
        for rf in replay_files:
            _ingest(_iter_replay_jsonl_rows(rf), "replay_jsonl")

        schema = pa.schema(
            [
                ("symbol", pa.string()),
                ("date_utc", pa.string()),
                ("channel", pa.string()),
                ("local_recv_ts_ms", pa.int64()),
                ("exchange_ts_ms", pa.int64()),
                ("lag_ms", pa.int64()),
                ("trade_id", pa.string()),
                ("payload_json", pa.string()),
            ]
        )

        files_meta: dict[str, dict[str, Any]] = {}
        sym_stats: dict[str, dict[str, Any]] = {}
        for (sym, date_utc), rows in sorted(partitions.items()):
            rows.sort(key=lambda r: (r["exchange_ts_ms"], r["local_recv_ts_ms"]))
            part_dir = dst / f"symbol={sym}" / f"date_utc={date_utc}"
            part_dir.mkdir(parents=True, exist_ok=True)
            out_file = part_dir / "part-0.parquet"
            table = pa.Table.from_pylist(rows, schema=schema)
            pq.write_table(table, out_file)
            rel_name = str(out_file.relative_to(dst))
            sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
            min_ts = int(rows[0]["exchange_ts_ms"])
            max_ts = int(rows[-1]["exchange_ts_ms"])
            row_cnt = len(rows)
            seg_status = "QUALIFIED" if row_cnt >= self.min_qualified_rows else "INSUFFICIENT_SAMPLE_N_LT_50"
            files_meta[rel_name] = {
                "sha256": sha,
                "rows": row_cnt,
                "min_ts_ms": min_ts,
                "max_ts_ms": max_ts,
                "status": seg_status,
            }
            cur = sym_stats.get(sym)
            if cur is None:
                sym_stats[sym] = {
                    "min_ts_ms": min_ts,
                    "max_ts_ms": max_ts,
                    "row_count": row_cnt,
                }
            else:
                cur["min_ts_ms"] = min(cur["min_ts_ms"], min_ts)
                cur["max_ts_ms"] = max(cur["max_ts_ms"], max_ts)
                cur["row_count"] += row_cnt

        symbol_overlap_windows = {
            sym: {
                **st,
                "status": (
                    "QUALIFIED"
                    if st["row_count"] >= self.min_qualified_rows
                    else "INSUFFICIENT_SAMPLE_N_LT_50"
                ),
            }
            for sym, st in sorted(sym_stats.items())
        }

        manifest: dict[str, Any] = {
            "schema": "QE_TRACK2_INDEX_V3",
            "backend": self.backend,
            "source_dir": str(src),
            "chunks_indexed": len(chunk_files),
            "replay_files_indexed": len(replay_files),
            "total_rows": total_rows,
            "dropped_high_lag_count": dropped_high_lag,
            "dropped_duplicate_trades_count": dropped_dup_trades,
            "max_lag_ms": self.max_lag_ms,
            "min_qualified_rows": self.min_qualified_rows,
            "symbol_overlap_windows": symbol_overlap_windows,
            "files": files_meta,
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["track2_sha256"] = hashlib.sha256(canonical).hexdigest()
        (dst / "track2_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return manifest


__all__ = [
    "DEFAULT_TRACK2_INDEX_DIR",
    "HAS_POLARS",
    "MAX_NETWORK_LAG_MS",
    "MIN_QUALIFIED_SAMPLE_ROWS",
    "Track2MicrostructureIndexer",
]
