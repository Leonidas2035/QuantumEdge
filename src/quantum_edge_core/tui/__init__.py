"""Read-only display helpers for the QuantumEdge terminal dashboards."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Callable

DEFAULT_SHM = Path("/dev/shm/quantum_edge")
PanelData = tuple[str, tuple[str, ...], list[tuple]]
MISSING = "—"


def json_object(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, UnicodeError):
        return {}


def snapshot(directory: Path, key: str) -> tuple[dict, float | None]:
    envelope = json_object(directory / (key + ".json"))
    data = envelope.get("data")
    if not isinstance(data, dict):
        return {}, None
    try:
        age = max(0.0, time.time() - float(envelope["ts_epoch"]))
    except (KeyError, TypeError, ValueError):
        age = None
    return data, age


def read_rows(path: Path | None, sql: str, params: tuple = ()) -> list[dict] | None:
    if path is None:
        return None
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        # A closed WAL database can otherwise acquire empty sidecars on read.
        # Live databases must use the shared WAL index to see committed frames.
        if not Path(str(path) + "-wal").exists():
            uri += "&immutable=1"
        elif not Path(str(path) + "-shm").exists():
            return None
        with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, params)]
    except (OSError, sqlite3.Error):
        return None


def cell(value: Any) -> str:
    if value is None or value == "":
        return MISSING
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def display(build: Callable[[], list[PanelData]], once: bool, hz: int) -> int:
    try:
        from rich.console import Console, Group
        from rich.layout import Layout
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        try:
            while True:
                if not once and sys.stdout.isatty():
                    print("\033[2J\033[H", end="")
                for title, columns, rows in build():
                    print(title, " | ".join(columns), sep="\n")
                    for row in rows:
                        print(" | ".join(map(cell, row)))
                if once:
                    return 0
                time.sleep(1 / hz)
        except KeyboardInterrupt:
            return 0

    console = Console()
    if once and not console.is_terminal:
        # Piped reports have no terminal viewport and should retain full labels.
        console.width = max(160, console.width)
    def panels():
        result = []
        for title, columns, rows in build():
            table = Table(expand=True)
            for name in columns:
                table.add_column(name)
            for row in rows:
                table.add_row(*(Text(cell(v)) for v in row))
            result.append(Panel(table, title=title))
        return result

    if once:
        console.print(Group(*panels()))
        return 0
    def layout():
        # Fit whole panels within the viewport. On shorter terminals, rotate
        # through pages so the lower rows remain accessible during live use.
        pages = [[]]
        used_height = 0
        for panel in panels():
            height = len(console.render_lines(panel, console.options))
            if pages[-1] and used_height + height > console.height:
                pages.append([])
                used_height = 0
            pages[-1].append((panel, height))
            used_height += height
        page = int(time.monotonic() // 6) % len(pages)
        root = Layout()
        root.split_column(*(Layout(panel, size=height) for panel, height in pages[page]))
        return root
    try:
        with Live(layout(), console=console, refresh_per_second=hz, screen=True) as live:
            while True:
                time.sleep(1 / hz)
                live.update(layout())
    except KeyboardInterrupt:
        return 0
