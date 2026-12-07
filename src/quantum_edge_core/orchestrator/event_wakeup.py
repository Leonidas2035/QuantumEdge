"""Admission debounce for the existing event-driven runner; no second event gate."""
from __future__ import annotations

import re


def admit_wakeup(trigger: str, state: dict, *, now: float,
                 min_wakeup_interval_sec: float = 180.0, bar_sec: int = 900) -> bool:
    """Global spacing plus per-bar reason dedup; only two emergency reasons bypass."""
    reasons = tuple(sorted(set(re.sub(r"\([^)]*\)", "", r.strip())
                               for r in trigger.split(",") if r.strip())))
    emergency = {"EMERGENCY_LIQ_PROXIMITY", "LOCK_DEEP_DRAWDOWN"}
    if any(r.split(":")[-1] in emergency for r in reasons):
        state["last_wakeup"] = now
        return True
    bucket = int(now // bar_sec)
    if state.get("bar") != bucket:
        state.update(bar=bucket, seen=set())
    if now - state.get("last_wakeup", -float("inf")) < min_wakeup_interval_sec:
        return False
    novel = set(reasons) - state["seen"]
    if not novel:
        return False
    state["seen"].update(reasons)
    state["last_wakeup"] = now
    return True
