#!/usr/bin/env python3
"""Read-Only Track-2 Signal Feed Recorder (RAM-First -> Periodic Archive Flush).

Strictly READ-ONLY (`REAL_TRADING=false`, zero private keys, zero `ccxt.bingx`):
  1. Subscribes to public L2/trade messages from `MarketDataHub` ZMQ (`tcp://127.0.0.1:5555`).
  2. Periodically polls public Bybit V5 OI/Spot + Deribit DVOL/25d-RR via `PublicSignalFeedClient`.
  3. Buffers events in RAM (`/dev/shm/quantumedge/track2_buf/`) and flushes compact
     Parquet/JSONL chunks to `data/track2_live_archive/` every 15 min or on SIGTERM.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir  # noqa: E402
from quantum_edge_core.market_data.external_signal_feeds import (  # noqa: E402
    PublicSignalFeedClient,
)

REAL_TRADING: bool = False
DEFAULT_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "LINKUSDT",
    "AAVEUSDT",
)


class Track2SignalFeedRecorder:
    """RAM-buffered read-only recorder for Track-2 L2/trade + external public signal feeds."""

    def __init__(
        self,
        *,
        symbols: Sequence[str] = DEFAULT_SYMBOLS,
        zmq_endpoint: str = "tcp://127.0.0.1:5555",
        ram_buf_dir: Path | str | None = None,
        archive_dir: Path | str | None = None,
        flush_interval_sec: float = 900.0,
        poll_interval_sec: float = 60.0,
        signal_client: PublicSignalFeedClient | None = None,
        zmq_message_provider: Callable[[], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        if REAL_TRADING:
            raise RuntimeError("Track2SignalFeedRecorder must remain strictly read-only")
        self.symbols = tuple(str(s).strip().upper() for s in symbols if str(s).strip())
        self.zmq_endpoint = str(zmq_endpoint)
        self.ram_buf_dir = (
            Path(ram_buf_dir)
            if ram_buf_dir is not None
            else (get_ram_tmp_dir() / "track2_buf")
        )
        self.archive_dir = (
            Path(archive_dir)
            if archive_dir is not None
            else (REPO_ROOT / "data" / "track2_live_archive")
        )
        self.flush_interval_sec = max(1.0, float(flush_interval_sec))
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.signal_client = signal_client or PublicSignalFeedClient()
        self.zmq_message_provider = zmq_message_provider

        self.ram_buf_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

        self._buffer: list[dict[str, Any]] = []
        self._ram_spool_path = self.ram_buf_dir / "track2_spool.jsonl"
        self._last_flush_ts = time.monotonic()
        self._stop_requested = False
        self.flushed_files: list[Path] = []
        self.records_ingested: int = 0

    def request_stop(self) -> None:
        self._stop_requested = True

    def ingest_record(self, channel: str, payload: dict[str, Any]) -> None:
        """Append a single read-only signal record to RAM buffer + RAM spool."""
        rec = {
            "ts_ms": int(time.time() * 1000),
            "channel": str(channel),
            "payload": payload,
        }
        self._buffer.append(rec)
        self.records_ingested += 1
        with self._ram_spool_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")

    async def poll_public_feeds_once(self) -> int:
        """Fetch public Bybit OI/Spot + Deribit DVOL/25d-RR snapshots (read-only)."""
        count = 0
        try:
            dvol = await asyncio.to_thread(
                self.signal_client.fetch_deribit_forward_signals, "BTC"
            )
            if dvol is not None:
                payload = (
                    dvol.to_dict()
                    if hasattr(dvol, "to_dict")
                    else (dvol if isinstance(dvol, dict) else dvol.__dict__)
                )
                self.ingest_record("deribit_vol", payload)
                count += 1
        except Exception:
            pass

        for sym in self.symbols:
            try:
                oi = await asyncio.to_thread(
                    self.signal_client.fetch_oi_history_15m, sym, 4
                )
                if oi:
                    self.ingest_record("bybit_oi_15m", {"symbol": sym, "rows": oi})
                    count += 1
            except Exception:
                pass
            try:
                spot = await asyncio.to_thread(self.signal_client.fetch_spot_price, sym)
                if spot is not None:
                    payload = (
                        spot.to_dict()
                        if hasattr(spot, "to_dict")
                        else (spot if isinstance(spot, dict) else spot.__dict__)
                    )
                    self.ingest_record("public_spot", payload)
                    count += 1
            except Exception:
                pass
        return count

    def drain_zmq_once(self) -> int:
        """Read available L2/trade messages from injectable provider or non-blocking ZMQ."""
        count = 0
        if self.zmq_message_provider is not None:
            for msg in self.zmq_message_provider():
                if isinstance(msg, dict):
                    self.ingest_record(str(msg.get("channel") or "hub_l2"), msg)
                    count += 1
            return count

        try:
            import zmq  # type: ignore
        except Exception:
            return 0

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVTIMEO, 100)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.connect(self.zmq_endpoint)
            for _ in range(64):
                try:
                    raw = sock.recv_string(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                try:
                    obj = json.loads(raw)
                except Exception:
                    obj = {"raw": raw[:512]}
                self.ingest_record("hub_zmq", obj if isinstance(obj, dict) else {"data": obj})
                count += 1
        finally:
            sock.close()
        return count

    def flush_to_archive(self, *, tag: str | None = None) -> Path | None:
        """Flush buffered RAM records into a compact Parquet (or JSONL fallback) chunk."""
        if not self._buffer:
            return None
        ts_label = tag or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        records = list(self._buffer)
        self._buffer.clear()
        self._last_flush_ts = time.monotonic()

        # Clear RAM spool after taking snapshot in memory
        if self._ram_spool_path.exists():
            try:
                self._ram_spool_path.unlink()
            except OSError:
                pass

        out_path = self.archive_dir / f"track2_chunk_{ts_label}.jsonl"
        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n")
        os.replace(tmp_path, out_path)

        # Optional Parquet mirror if pyarrow is installed
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            pq_path = self.archive_dir / f"track2_chunk_{ts_label}.parquet"
            table = pa.Table.from_pylist(
                [
                    {
                        "ts_ms": int(r["ts_ms"]),
                        "channel": str(r["channel"]),
                        "payload_json": json.dumps(r["payload"], separators=(",", ":"), sort_keys=True),
                    }
                    for r in records
                ]
            )
            pq.write_table(table, pq_path, compression="snappy")
        except Exception:
            pass

        self.flushed_files.append(out_path)
        return out_path

    async def run_async(self, *, duration_sec: float | None = None) -> dict[str, Any]:
        """Run bounded or continuous recording loop; flushes cleanly on exit/SIGTERM."""
        start_mono = time.monotonic()
        last_poll = -1e9
        try:
            while not self._stop_requested:
                now_mono = time.monotonic()
                if duration_sec is not None and (now_mono - start_mono) >= float(duration_sec):
                    break
                self.drain_zmq_once()
                if (now_mono - last_poll) >= self.poll_interval_sec:
                    await self.poll_public_feeds_once()
                    last_poll = now_mono
                if (now_mono - self._last_flush_ts) >= self.flush_interval_sec:
                    self.flush_to_archive()
                if duration_sec is not None and (time.monotonic() - start_mono) >= float(duration_sec):
                    break
                await asyncio.sleep(min(0.25, float(duration_sec or 0.25)))
        finally:
            self.flush_to_archive(tag=f"final_{int(time.time())}")
            try:
                self.signal_client.close()
            except Exception:
                pass
        return {
            "real_trading": REAL_TRADING,
            "records_ingested": self.records_ingested,
            "flushed_files": [str(p) for p in self.flushed_files],
            "ram_buf_dir": str(self.ram_buf_dir),
            "archive_dir": str(self.archive_dir),
        }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-Only Track-2 Signal Feed Recorder")
    p.add_argument("--zmq-endpoint", default="tcp://127.0.0.1:5555")
    p.add_argument("--ram-buf-dir", default=None)
    p.add_argument("--archive-dir", default=str(REPO_ROOT / "data" / "track2_live_archive"))
    p.add_argument("--flush-interval-sec", type=float, default=900.0)
    p.add_argument("--poll-interval-sec", type=float, default=60.0)
    p.add_argument("--dry-run-seconds", type=float, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    rec = Track2SignalFeedRecorder(
        zmq_endpoint=args.zmq_endpoint,
        ram_buf_dir=args.ram_buf_dir,
        archive_dir=args.archive_dir,
        flush_interval_sec=args.flush_interval_sec,
        poll_interval_sec=args.poll_interval_sec,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        rec.request_stop()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    summary = asyncio.run(rec.run_async(duration_sec=args.dry_run_seconds))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
