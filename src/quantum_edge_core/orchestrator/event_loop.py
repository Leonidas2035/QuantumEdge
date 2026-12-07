"""Poll RAM telemetry and dispatch coalesced triggers to the session's decision pipeline."""
from __future__ import annotations

import asyncio
import inspect
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from quantum_edge_core.market_data.shm_store import ShmSnapshotStore
from quantum_edge_core.market_data.wakeup_gate import EventDrivenWakeupGate, ShadowWakeupLogger


@dataclass
class EventLoopStats:
    ticks_evaluated: int = 0
    wake_events_fired: int = 0
    cycles_triggered: int = 0
    urgent_bypasses: int = 0
    shadow_suppressed: int = 0


class EventDrivenTradingLoop:
    def __init__(
        self, *, orchestrator, prefetch, shm_store: ShmSnapshotStore, symbols: Sequence[str],
        tick_provider: Callable | None = None, hub_bridge=None,
        wakeup_gate: EventDrivenWakeupGate | None = None, poll_tick_sec: float = 1.0,
        shadow_mode: bool = False, max_cycles: int | None = None,
        fallback_poll_interval_sec: float = 300.0, dry_run: bool = True,
        max_silence_fallback_sec: float = 900.0,
    ):
        self.orchestrator = orchestrator
        self.prefetch = prefetch
        self.store = shm_store
        self.symbols = tuple(symbols)
        self.tick_provider = tick_provider
        self.bridge = hub_bridge
        self.gate = wakeup_gate or EventDrivenWakeupGate(
            shadow_mode=shadow_mode,
            shadow_logger=ShadowWakeupLogger(shm_store.base_dir / "wakeup_shadow_log.jsonl"),
        )
        self._guard_version = None
        self.shadow_mode = self.gate.shadow_mode = shadow_mode
        self.poll_tick_sec = max(0.001, poll_tick_sec)
        self.max_cycles = max_cycles
        self.fallback_interval = max(0.001, fallback_poll_interval_sec)
        self.dry_run = dry_run
        self.stats = EventLoopStats()
        self.max_silence_fallback_sec = max(180.0, max_silence_fallback_sec)
        self.last_cycle: float | None = None
        self.last_triggers: dict[str, list[str]] = {}
        self._seen: dict[str, Any] = {}

    async def _snapshots(self):
        if self.tick_provider is not None:
            result = self.tick_provider()
            return await result if inspect.isawaitable(result) else result
        result = {}
        for symbol in self.symbols:
            snapshot, stale, _ = self.store.read_latest(f"market_{symbol}")
            if stale:
                snapshot = self.bridge.get_fresh_snapshot(symbol) if self.bridge is not None else None
            if snapshot:
                result[symbol] = snapshot
        return result

    async def poll_trigger(self, now: float | None = None) -> str | None:
        """Evaluate one poll; the persistent runner owns its existing cycle and cleanup."""
        now = time.time() if now is None else now
        if self.last_cycle is None:
            self.last_cycle = now
        events = []
        due = await self.gate.poll_deadline(now)
        if due:
            events.append(due)
        snapshots = await self._snapshots()
        guard, stale, _ = self.store.read_latest("positions_guard", max_age_sec=60)
        urgent_symbols = set()
        if guard and not stale and guard.get("updated_at") != self._guard_version:
            self._guard_version = guard.get("updated_at")
            urgent_symbols.update(sym for sym in self.symbols if sym in (guard.get("invalidated_symbols") or ()))
        for sym in self.symbols:
            snapshot = snapshots.get(sym, {})
            if sym not in self.symbols or not isinstance(snapshot, Mapping):
                continue
            stamp = snapshot.get("updated_at", snapshot.get("timestamp", snapshot.get("ts_sec")))
            if stamp is None and self.tick_provider is None:
                stamp = snapshot
            if sym not in urgent_symbols and stamp is not None and self._seen.get(sym) == stamp:
                continue
            self._seen[sym] = stamp
            try:
                price = float(snapshot.get("price") or snapshot.get("last_price") or 0)
            except (ValueError, TypeError, OverflowError):
                price = 0.0
            if not math.isfinite(price):
                price = 0.0
            if price <= 0 and sym not in urgent_symbols:
                continue
            fields = ("spread_bps", "atr_15m_bps", "nearest_liq_dist_bps", "nearest_liq_usd",
                      "intensity", "cvd_zscore_5m", "imbalance_top10", "hmm_regime_delta",
                      "thesis_invalidated", "position_r_multiple", "is_trade", "hawkes_ratio", "ofi_1s", "cvd_ratio_60s")
            snapshot = dict(snapshot)
            flow = snapshot.get("orderflow") or {}
            liq = snapshot.get("liqmap") or {}
            snapshot.update({k: v for k, v in liq.items() if k in fields})
            if "imbalance_top10" in flow:
                snapshot["imbalance_top10"] = flow["imbalance_top10"]
            for key in ("cvd_ratio_60s", "ofi_1s"):
                if key in flow:
                    snapshot[key] = flow[key]
            metrics = {k: snapshot[k] for k in fields if snapshot.get(k) is not None}
            for source, dest in (("z_cvd_5m", "cvd_zscore_5m"), ("hmm_delta_p", "hmm_regime_delta"),
                                 ("r", "position_r_multiple")):
                if source in snapshot:
                    metrics[dest] = snapshot[source]
            try:
                for key, value in metrics.items():
                    if key in ("is_trade", "thesis_invalidated"):
                        metrics[key] = value is True
                    else:
                        metrics[key] = float(value)
                        if not math.isfinite(metrics[key]):
                            raise ValueError
            except (TypeError, ValueError, OverflowError):
                if sym not in urgent_symbols:
                    continue
                metrics = {}
            if sym in urgent_symbols:
                metrics["thesis_invalidated"] = True
            event = await self.gate.evaluate_tick(symbol=sym, price=price, ts_sec=now, **metrics)
            self.stats.ticks_evaluated += 1
            if event:
                events.append(event)
        reasons = []
        for event in events:
            self.stats.wake_events_fired += 1
            self.stats.urgent_bypasses += int(event.urgent_bypass)
            for sym in event.symbols:
                self.last_triggers[sym] = [r for r in event.triggers if r.startswith((sym + ":", "GLOBAL:"))]
            if self.shadow_mode:
                self.stats.shadow_suppressed += 1
            else:
                reasons.extend(event.triggers)
        if self.shadow_mode and now - self.last_cycle >= self.fallback_interval:
            reasons.append("SCHEDULED_POLL")
        if not reasons and now - self.last_cycle >= self.max_silence_fallback_sec:
            reasons.append("SILENCE_FALLBACK_POLL")
        if reasons:
            self.last_cycle = now
            self.stats.cycles_triggered += 1
        self.store.write_atomic("wakeup_state", {**asdict(self.stats), "shadow_mode": self.shadow_mode,
                                               "last_triggers": self.last_triggers})
        return ",".join(dict.fromkeys(reasons)) if reasons else None

    async def step(self, now: float | None = None):
        trigger = await self.poll_trigger(now)
        if trigger:
            bundle = await self.prefetch.fetch_all()
            audit = await self.orchestrator.run_decision_cycle(bundle, trigger_summary=trigger, dry_run=self.dry_run)
            self.store.write_atomic("session_live", {"runner_mode": "event-driven", "trigger": trigger,
                "decision_id": getattr(audit, "decision_id", None), "stats": asdict(self.stats)})
            return audit
        return None

    async def run(self):
        while self.max_cycles is None or self.stats.cycles_triggered < self.max_cycles:
            await self.step()
            if self.max_cycles is None or self.stats.cycles_triggered < self.max_cycles:
                await asyncio.sleep(self.next_delay())
        return self.stats

    def next_delay(self):
        deadline = self.gate.pending_deadline
        return self.poll_tick_sec if deadline is None else max(0.001, min(self.poll_tick_sec, deadline - time.time()))
