"""Dependency-free systemd notifications and supervision of the VST paper runner."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import socket
import sys
import threading
import time
from collections.abc import Callable


def sd_notify(state: str) -> bool:
    """Send one UTF-8 datagram to systemd. Outside systemd this is a no-op."""
    address = os.environ.get("NOTIFY_SOCKET", "")
    if address.startswith("@"):
        address = "\0" + address[1:]
    elif not address.startswith("/"):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            sock.sendto(state.encode(), address)
        return True
    except (OSError, ValueError):
        return False


def notify_ready() -> bool:
    return sd_notify("READY=1")


def notify_status(msg: str) -> bool:
    return sd_notify("STATUS=" + " ".join(msg.splitlines()))


def notify_watchdog() -> bool:
    return sd_notify("WATCHDOG=1")


def notify_stopping() -> bool:
    return sd_notify("STOPPING=1")


class SystemdWatchdogHeartbeat:
    """Send watchdog pulses only while the supervised work remains healthy."""

    def __init__(self) -> None:
        try:
            timeout = float(os.environ.get("WATCHDOG_USEC", "0")) / 1_000_000
            owner = int(os.environ.get("WATCHDOG_PID", str(os.getpid())))
        except ValueError:
            timeout, owner = 0, 0
        self.interval_sec = min(20.0, timeout / 3) if (
            owner == os.getpid() and math.isfinite(timeout) and timeout > 0
        ) else 0.0

    def run(self, stop: threading.Event, healthy: Callable[[], bool]) -> None:
        while self.interval_sec and not stop.wait(self.interval_sec):
            if healthy():
                notify_watchdog()

    async def run_async(self, stop: asyncio.Event, healthy: Callable[[], bool]) -> None:
        while self.interval_sec and not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                if healthy():
                    notify_watchdog()


async def _serve(role: str, argv: list[str]) -> None:
    from quantum_edge_core.market_data.shm_store import ShmSnapshotStore

    monitor = SystemdWatchdogHeartbeat()
    interval = min(5.0, monitor.interval_sec or 5.0)
    if role == "guard":
        if os.environ.get("REAL_TRADING", "").lower() != "false":
            raise SystemExit("The paper position guard requires REAL_TRADING=false")
        ready = False
        while True:
            # Each check owns its in-memory paper ledger. A failed or wedged
            # guard cannot keep sending heartbeats via an unrelated timer.
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "tools.qe_harness_cli", "protect-once",
                "--dry-run", "--order-ledger-db", ":memory:",
            )
            if await process.wait():
                raise RuntimeError("Paper position protection check failed")
            if not ready:
                sd_notify("READY=1\nSTATUS=Independent paper position guard completed its first check")
                ready = True
            notify_watchdog()
            await asyncio.sleep(interval)

    from tools.run_vst_session import build_parser, run_persistent_session

    args = build_parser().parse_args(argv)
    if not args.dry_run or args.live_vst or os.getenv("REAL_TRADING", "").lower() != "false":
        raise SystemExit("The supervised runner requires --dry-run and REAL_TRADING=false")
    store = ShmSnapshotStore(args.shm_dir)
    started = time.monotonic()
    ready = False
    session = asyncio.create_task(run_persistent_session(args))
    try:
        while not session.done():
            _, stale, age = store.read_latest("positions_guard", max_age_sec=35)
            if not stale and time.monotonic() - age >= started:
                if not ready:
                    sd_notify("READY=1\nSTATUS=VST runner completed a position protection check")
                    ready = True
                notify_watchdog()
            await asyncio.wait({session}, timeout=interval)
        result = await session
        if result.get("session_status") == "CRASHED":
            raise RuntimeError("VST paper session crashed")
    finally:
        if not session.done():
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)
        notify_stopping()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("guard", "orchestrator"))
    args, rest = parser.parse_known_args()
    asyncio.run(_serve(args.role, rest))


if __name__ == "__main__":
    main()
