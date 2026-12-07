"""Observe cloud quota, transport usage, cache efficiency and local GPU memory."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
import subprocess
import time

from . import DEFAULT_SHM, PanelData, display, read_rows, snapshot


def database_stamp(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def latest_db() -> Path | None:
    return max(Path("runtime").glob("usage_ledger*.sqlite3"), default=None,
               key=lambda p: max(database_stamp(p), database_stamp(Path(str(p) + "-wal"))))


def gpu_rows() -> list[tuple]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=1, check=True)
        rows = []
        for line in result.stdout.splitlines():
            name, used, total, temp, util = [s.strip() for s in line.split(",")]
            mem = float(used)
            rows.append((name, used, total, f"{mem / 7372:.1%}", temp, util,
                         "within" if mem <= 4.50 * 1024 else "above"))
        if rows:
            return rows
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return [("unavailable", None, None, None, None, None, None)]


def censored_p95(rows):
    observations = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["request_status"] in ("ok", "timeout"):
            censored = bool(row["is_censored"])
            duration = min(row["latency_ms"], row["timeout_ms"]) if censored else row["latency_ms"]
            observations[duration][int(censored)] += 1
    at_risk = sum(sum(group) for group in observations.values())
    survival = 1.0
    for duration, (observed, censored) in sorted(observations.items()):
        survival *= 1 - observed / at_risk
        if survival <= 0.05 + 1e-12:
            return duration
        at_risk -= observed + censored
    return None


@lru_cache(maxsize=2)
def usage_panels(path, db_stamp, wal_stamp, minute, cap):
    now = datetime.fromtimestamp(minute * 60 + 59, timezone.utc)
    since = now - timedelta(days=7)
    rows = read_rows(path, """SELECT ts_utc,transport,request_status,provider_input_tokens,
        output_tokens,thinking_tokens,cache_read_tokens,iecu,is_censored,latency_ms,timeout_ms
        FROM usage_records WHERE ts_utc >= ? ORDER BY ts_utc""", (since.isoformat(),))
    groups = defaultdict(list)
    aliases = {"agy_cli_proxy": "agy_direct", "gemini_interactions": "gemini_direct",
               "gemini_openai_compat": "gemini_direct"}
    for row in rows or []:
        groups[aliases.get(row["transport"], row["transport"])].append(row)
    transports = []
    cloud_iecu = input_tokens = output_tokens = 0
    for channel in sorted({"local_llamacpp", "agy_direct", "gemini_direct"} | groups.keys()):
        group = groups[channel]
        native = [r for r in group if r["request_status"] == "ok" and r["provider_input_tokens"] is not None]
        inputs = sum(r["provider_input_tokens"] for r in native)
        cache = sum(r["cache_read_tokens"] or 0 for r in native)
        local = channel == "local_llamacpp"
        iecu = 0.0 if local else sum(r["iecu"] or 0.0 for r in native)
        if not local:
            cloud_iecu += iecu
            input_tokens += inputs
            output_tokens += sum((r["output_tokens"] or 0) + (r["thinking_tokens"] or 0) for r in native)
        transports.append((channel, len(group), iecu, cache,
                           sum(r["request_status"] != "ok" for r in group) / len(group) if group else None,
                           cache / inputs if inputs else None,
                           sum(bool(r["cache_read_tokens"]) for r in native) / len(native) if native else None,
                           censored_p95(group)))
    # A one-hour minimum keeps a single new request from implying an infinite rate.
    hours = None
    if rows:
        try:
            first = datetime.fromisoformat(rows[0]["ts_utc"])
            hours = max(1.0, min(168.0, (now - first).total_seconds() / 3600))
        except (TypeError, ValueError):
            pass
    rate = cloud_iecu / hours if hours else None
    monthly_factor = 720 / hours / 1e6 if hours else None
    gauge = [("cloud_iecu (last 7d)", cloud_iecu if rows is not None else None),
             ("Weekly cap (IECU)", cap),
             ("Weekly quota consumed", f"{cloud_iecu / cap:.2%}" if rows is not None else None),
             ("IECU/hour (1h min observation)", rate),
             ("Projected weekly quota (target 35–45%)", f"{rate * 168 / cap:.2%}" if rate is not None else None)]
    for model, pin, pout in [("Carbon", 4, 20), ("Hydrogen", 1.5, 7.5)]:
        cost = (input_tokens * pin + output_tokens * pout) * monthly_factor if monthly_factor else None
        gauge.append((f"{model} estimated $/30d (${pin}/${pout} per M tokens)", cost))
    return gauge, transports


from .qe_tui import DEFAULT_SHM, service_health_rows


def build(args) -> list[PanelData]:
    path = args.ledger_db or latest_db()
    session, _ = snapshot(args.shm_dir, "session_live")
    gauge, transports = usage_panels(path, database_stamp(path) if path else 0,
                                     database_stamp(Path(str(path) + "-wal")) if path else 0,
                                     int(time.time() // 60), args.weekly_quota_iecu_cap)
    return [
        ("24/7 quota and cost", ("Metric", "Value"),
         [("Session", session.get("status")), ("Ledger", path)] + service_health_rows(session) + gauge),
        ("Transport and cache", ("Transport", "Reqs", "IECU", "Cache read tokens", "Failure rate",
                                 "CacheTokenFraction", "CacheRequestHitRate", "Censored p95 ms"), transports),
        ("RTX hardware / VRAM", ("GPU", "Used MiB", "Total MiB", "% of 7372 MiB", "Temp °C",
                                 "Util %", "Mode A ≤ 4.50 GiB"), gpu_rows()),
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--ledger-db", type=Path)
    parser.add_argument("--shm-dir", type=Path, default=DEFAULT_SHM)
    parser.add_argument("--weekly-quota-iecu-cap", type=float, default=9630000)
    args = parser.parse_args(argv)
    if not args.weekly_quota_iecu_cap > 0:
        parser.error("weekly quota cap must be positive")
    return display(lambda: build(args), args.once, 1)


if __name__ == "__main__":
    raise SystemExit(main())
