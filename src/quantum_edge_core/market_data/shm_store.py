"""Atomic latest-value snapshots shared between local processes on tmpfs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

DEFAULT_SHM_DIR = Path("/dev/shm/quantumedge")


def _is_ram_path(path: Path) -> bool:
    """Check the deepest enclosing Linux mount, including bind mounts."""
    path = path.resolve()
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields, _, details = line.partition(" - ")
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields.split()[4]))
        if path.is_relative_to(mount):
            mounts.append((len(mount.parts), details.split()[0]))
    return bool(mounts and max(mounts)[1] in {"tmpfs", "ramfs"})


class ShmSnapshotStore:
    def __init__(self, base_dir: str | Path = DEFAULT_SHM_DIR):
        self.base_dir = Path(base_dir)
        self._ready = False
        self.snapshot_status: dict[str, str] = {}

    @staticmethod
    def _key(key: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", key):
            raise ValueError("Invalid snapshot key")
        return key

    def write_atomic(self, key: str, payload: dict[str, Any]) -> Path:
        key = self._key(key)
        if not self._ready:
            if self.base_dir == DEFAULT_SHM_DIR and not os.access(self.base_dir.parent, os.W_OK):
                if not _is_ram_path(Path(tempfile.gettempdir())):
                    raise OSError("No RAM-backed snapshot directory available")
                self.base_dir = get_ram_tmp_dir("shm_snapshots")
            if not _is_ram_path(self.base_dir):
                raise OSError("Snapshot directory requires a tmpfs or ramfs mount")
            self.base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._ready = True
        target = self.base_dir / f"{key}.json"
        tmp = self.base_dir / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        # O_EXCL prevents following a pre-existing temporary-file symlink.
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"ts_monotonic": time.monotonic(), "ts_epoch": time.time(),
                           "data": payload}, fh, allow_nan=False, separators=(",", ":"))
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        return target

    def read_latest(self, key: str, *, max_age_sec: float = 15.0) -> tuple[dict[str, Any] | None, bool, float]:
        try:
            key = self._key(key)
            directory = self.base_dir
            if directory == DEFAULT_SHM_DIR and not directory.exists():
                directory = Path("/dev/shm/quantum_edge")
            obj = json.loads((directory / f"{key}.json").read_bytes())
            age = time.monotonic() - float(obj["ts_monotonic"])
            if not isinstance(obj["data"], dict) or not math.isfinite(age) or age < 0:
                raise ValueError("Invalid snapshot")
            self.snapshot_status[key] = "STALE" if age > max_age_sec else "FRESH"
            return obj["data"], age > max_age_sec, age
        except FileNotFoundError:
            self.snapshot_status[key] = "MISSING"
            return None, True, math.inf
        except (ValueError, TypeError, KeyError, OSError):
            self.snapshot_status[key] = "CORRUPT"
            return None, True, math.inf

    def list_keys(self) -> list[str]:
        return sorted(p.stem for p in self.base_dir.glob("*.json")
                      if re.fullmatch(r"[A-Za-z0-9_-]{1,160}", p.stem))

    def write_market_snapshot(self, symbol: str, snapshot: dict[str, Any]) -> Path:
        return self.write_atomic("market_" + symbol.upper(), snapshot)
