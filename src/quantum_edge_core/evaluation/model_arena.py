"""Offline, paired-window comparison of recorded decisions from four model arms."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
import re
from typing import Literal, get_args

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .alpha_attribution import moving_block_bootstrap_noninferiority

ArenaArmId = Literal["arm_a_carbon", "arm_b_hydrogen", "arm_c_hybrid_4b_cloud", "arm_d_hermes_standalone"]
ARMS = get_args(ArenaArmId)
CARBON, HYDROGEN, HYBRID, HERMES = ARMS


class ArenaDecisionSample(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    window_id: str = Field(min_length=1)
    arm_id: ArenaArmId
    symbol: str = Field(min_length=1)
    action: str = Field(min_length=1)
    net_pnl_bps: float
    iecu: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    is_hold: bool
    hold_correct: bool


def load_hermes_standalone_readonly(log_path: str | Path) -> list[ArenaDecisionSample]:
    """Read a supplied JSONL export. Skip malformed rows and other arms."""
    import json
    records = []
    try:
        with Path(log_path).open("rb") as stream:
            for line in stream:
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        continue
                    obj.setdefault("arm_id", HERMES)
                    sample = ArenaDecisionSample.model_validate(obj)
                    if sample.arm_id == HERMES:
                        records.append(sample)
                except ValueError:
                    continue
    except OSError:
        return []
    return records


class ArenaArmMetrics(BaseModel):
    n_decisions: int
    active_trade_rate: float
    net_expectancy_bps: float
    profit_factor: float | None
    sharpe_proxy: float | None
    hold_quality: float | None
    mean_iecu: float
    est_weekly_oauth_pct: float
    est_direct_api_usd_month: float
    p95_latency_ms: float


class ArenaReportV1(BaseModel):
    n_paired: int
    unmatched_windows: int
    decisions_per_week: int
    arm_metrics: dict[ArenaArmId, ArenaArmMetrics]
    noninferiority_hybrid_vs_carbon: dict | None
    noninferiority_hydrogen_vs_carbon: dict | None
    recommended_24_7_arm: ArenaArmId | None

    def to_markdown(self) -> str:
        rows = [
            "# Blind model arena", "",
            f"Paired observations: {self.n_paired}. Incomplete windows excluded: {self.unmatched_windows}.",
            f"Estimates assume {self.decisions_per_week} decisions/week, a 30-day month and 10.384% quota per million IECU.",
            "Direct API equivalents use Carbon $4/$20 or Hydrogen $1.50/$7.50 per million input/output tokens. Hybrid and standalone use Carbon-equivalent pricing.",
            "",
            "| Arm | Decisions | Active | Net bps | PF | Sharpe proxy | HOLD quality | Mean IECU | Quota/wk | $/30d | p95 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        def fmt(x):
            return "—" if x is None else f"{x:.3f}"
        for arm, m in self.arm_metrics.items():
            rows.append(f"| {arm} | {m.n_decisions} | {m.active_trade_rate:.1%} | {m.net_expectancy_bps:.2f} | "
                        f"{fmt(m.profit_factor)} | {fmt(m.sharpe_proxy)} | {fmt(m.hold_quality)} | {m.mean_iecu:.1f} | "
                        f"{m.est_weekly_oauth_pct:.2f}% | {m.est_direct_api_usd_month:.2f} | {m.p95_latency_ms:.1f} |")
        for label, result in (("Hybrid vs Carbon", self.noninferiority_hybrid_vs_carbon),
                              ("Hydrogen vs Carbon", self.noninferiority_hydrogen_vs_carbon)):
            verdict = ("PASS" if result["noninferiority_passed"] else "FAIL") if result else "insufficient pairs"
            rows.append(f"\n{label} noninferiority: {verdict}.")
        rows.append(f"\nRecommended 24/7 arm: {self.recommended_24_7_arm or 'insufficient evidence'}.")
        return "\n".join(rows) + "\n"


class BlindModelArena:
    """Score recorded outcomes on identical window/symbol pairs, in chronological ID order."""

    def __init__(self, *, decisions_per_week: int = 2016):
        if decisions_per_week < 1:
            raise ValueError("decisions_per_week must be positive")
        self.decisions_per_week = decisions_per_week

    def _metrics(self, samples, arm):
        pnl = np.array([s.net_pnl_bps for s in samples])
        holds = [s for s in samples if s.is_hold]
        std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
        loss = -float(pnl[pnl < 0].sum())
        mean_iecu = float(np.mean([s.iecu for s in samples]))
        weekly_iecu = mean_iecu * self.decisions_per_week
        # Both tariffs price output at five times input, as in the usage ledger.
        unit_price = 1.50 if arm == HYDROGEN else 4.0
        return ArenaArmMetrics(
            n_decisions=len(samples), active_trade_rate=1 - len(holds) / len(samples),
            net_expectancy_bps=float(pnl.mean()), profit_factor=float(pnl[pnl > 0].sum()) / loss if loss else None,
            sharpe_proxy=float(pnl.mean()) / std if std else None,
            hold_quality=sum(s.hold_correct for s in holds) / len(holds) if holds else None,
            mean_iecu=mean_iecu, est_weekly_oauth_pct=weekly_iecu / 1e6 * 10.384,
            est_direct_api_usd_month=weekly_iecu * (30 / 7) / 1e6 * unit_price,
            p95_latency_ms=float(np.percentile([s.latency_ms for s in samples], 95)),
        )

    def evaluate(self, samples: Iterable[ArenaDecisionSample]) -> ArenaReportV1:
        grouped = defaultdict(dict)
        for sample in samples:
            key = (sample.window_id, sample.symbol)
            if sample.arm_id in grouped[key]:
                raise ValueError(f"Duplicate arm observation for {key}: {sample.arm_id}")
            grouped[key][sample.arm_id] = sample
        # Resample time windows, keeping simultaneous symbols together.
        windows = defaultdict(list)
        for (window_id, _), group in grouped.items():
            windows[window_id].append(group)
        def chronological(value):
            return tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", value))
        paired = [windows[k] for k in sorted(windows, key=chronological)
                  if all(len(group) == len(ARMS) for group in windows[k])]
        shared = [group for window in paired for group in window]
        metrics = {arm: self._metrics([window[arm] for window in shared], arm) for arm in ARMS if shared}
        tests = {}
        recommended = None
        eligible = [CARBON] if metrics else []
        for arm in (HYBRID, HYDROGEN, HERMES):
            differences = []
            for key in sorted(windows, key=chronological):
                groups = windows[key]
                if all(arm in g and CARBON in g for g in groups):
                    differences.append(np.mean([g[arm].net_pnl_bps - g[CARBON].net_pnl_bps for g in groups]))
            if len(differences) >= 10:
                tests[arm] = moving_block_bootstrap_noninferiority(differences)
                if tests[arm]["noninferiority_passed"] and arm in metrics:
                    eligible.append(arm)
        if len(paired) >= 10:
            within_budget = [arm for arm in eligible if metrics[arm].est_weekly_oauth_pct <= 35]
            if within_budget:
                recommended = min(within_budget, key=lambda arm: (
                    metrics[arm].est_weekly_oauth_pct, metrics[arm].est_direct_api_usd_month,
                    -metrics[arm].net_expectancy_bps,
                ))
        return ArenaReportV1(n_paired=len(paired), unmatched_windows=len(windows) - len(paired),
                            decisions_per_week=self.decisions_per_week, arm_metrics=metrics,
                            noninferiority_hybrid_vs_carbon=tests.get(HYBRID),
                            noninferiority_hydrogen_vs_carbon=tests.get(HYDROGEN),
                            recommended_24_7_arm=recommended)
