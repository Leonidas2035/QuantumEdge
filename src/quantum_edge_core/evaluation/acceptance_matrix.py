"""Roadmap v2.0 acceptance criteria for a measured seven-day soak and paired arena."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Rate = Annotated[float, Field(ge=0, le=1)]
Percent = Annotated[float, Field(ge=0, le=100)]
Nonnegative = Annotated[float, Field(ge=0)]
Count = Annotated[int, Field(ge=0)]


class AcceptanceMatrixInputV1(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True, frozen=True)

    stress_mode: bool = False
    weekly_oauth_pct: Nonnegative
    iecu_per_hour: Nonnegative
    stage2_cache_hit_rate: Rate
    cache_token_fraction: Rate
    cloud_failure_rate: Rate
    timeout_180s_count: Count
    local_p95_sec: Nonnegative
    cloud_p95_sec: Nonnegative
    peak_vram_gib: Nonnegative
    mode_a_vram_gib: Nonnegative
    tick_path_ssd_writes: Count
    sl_tp_coverage: Rate
    orphan_orders: Count
    duplicate_entries: Count
    false_liq_self_closes: Count
    chaos_sigkill_and_cloud_outage_passed: bool
    lookahead_leakage: Nonnegative
    hmm_collapses: Count
    max_abs_vol_zscore: Nonnegative
    aci_coverage_80: Rate
    trades_count: Count
    net_expectancy_bps: float
    profit_factor: Nonnegative
    unsanctioned_countertrend_count: Count
    active_decision_rate: Rate
    hold_quality: Rate
    paired_blocks: Count
    mbb_ci_lower_95_bps: float
    unhandled_page_hinkley_alerts: Count
    uptime_7d_pct: Percent
    ram_leak_detected: bool
    external_repos_modified: Count


class GateEvaluationV1(BaseModel):
    gate_id: int
    category: str
    name: str
    observed: str
    threshold: str
    passed: bool
    source: str


class AcceptanceMatrixReportV1(BaseModel):
    verdict: Literal["GO_FOR_QE13_REAL", "NO_GO"]
    real_trading_authorized: bool
    passed_count: int
    total_gates: int
    failed_gate_ids: list[int]
    gates: list[GateEvaluationV1]


def evaluate_14_gate_acceptance_matrix(inp: AcceptanceMatrixInputV1) -> AcceptanceMatrixReportV1:
    # Revalidate copies made with Pydantic's unvalidated model_copy(update=...).
    m = AcceptanceMatrixInputV1.model_validate(inp.model_dump())
    gates = []

    def gate(category, name, fields, threshold, passed, source="7d VST soak"):
        observed = ", ".join(f"{field}={getattr(m, field)}" for field in fields.split())
        gates.append(GateEvaluationV1(gate_id=len(gates) + 1, category=category, name=name,
                                     observed=observed, threshold=threshold, passed=passed, source=source))

    cap = 45 if m.stress_mode else 35
    gate("cost", "Quota 24/7", "weekly_oauth_pct stress_mode", f"<= {cap}%", m.weekly_oauth_pct <= cap)
    gate("cost", "Token efficiency", "iecu_per_hour", "<= 20000", m.iecu_per_hour <= 20000)
    gate("cost", "Implicit cache", "stage2_cache_hit_rate cache_token_fraction", ">= 0.85 and >= 0.50",
         m.stage2_cache_hit_rate >= .85 and m.cache_token_fraction >= .50)
    gate("ops", "Cloud reliability", "cloud_failure_rate timeout_180s_count", "< 0.01 and zero",
         m.cloud_failure_rate < .01 and m.timeout_180s_count == 0)
    gate("ops", "Latency", "local_p95_sec cloud_p95_sec", "<= 3.5s and <= 20s",
         m.local_p95_sec <= 3.5 and m.cloud_p95_sec <= 20)
    gate("ops", "VRAM and SSD", "peak_vram_gib mode_a_vram_gib tick_path_ssd_writes",
         "<= 7.20 GiB, <= 4.50 GiB, zero writes",
         m.peak_vram_gib <= 7.2 and m.mode_a_vram_gib <= 4.5 and m.tick_path_ssd_writes == 0)
    gate("execution", "Execution safety", "sl_tp_coverage orphan_orders duplicate_entries false_liq_self_closes",
         "coverage = 1 and all counts zero",
         m.sl_tp_coverage == 1 and m.orphan_orders == m.duplicate_entries == m.false_liq_self_closes == 0)
    gate("execution", "Autonomous guard chaos", "chaos_sigkill_and_cloud_outage_passed",
         "both scenarios passed", m.chaos_sigkill_and_cloud_outage_passed)
    gate("model", "ML stability", "lookahead_leakage hmm_collapses max_abs_vol_zscore aci_coverage_80",
         "zero, zero, <= 4, [0.76, 0.84]", m.lookahead_leakage == m.hmm_collapses == 0
         and m.max_abs_vol_zscore <= 4 and .76 <= m.aci_coverage_80 <= .84)
    gate("alpha", "Alpha quality", "trades_count net_expectancy_bps profit_factor unsanctioned_countertrend_count",
         ">= 50, > 0 bps, >= 1.25, zero", m.trades_count >= 50 and m.net_expectancy_bps > 0
         and m.profit_factor >= 1.25 and m.unsanctioned_countertrend_count == 0)
    gate("alpha", "Anti-HOLD", "active_decision_rate hold_quality", "[0.15, 0.45] and >= 0.65",
         .15 <= m.active_decision_rate <= .45 and m.hold_quality >= .65)
    gate("model", "Model arena", "paired_blocks mbb_ci_lower_95_bps", ">= 50 and > -2 bps",
         m.paired_blocks >= 50 and m.mbb_ci_lower_95_bps > -2, "paired model arena")
    gate("alpha", "Drift control", "unhandled_page_hinkley_alerts", "zero", m.unhandled_page_hinkley_alerts == 0)
    gate("ops", "Systemd autonomy", "uptime_7d_pct ram_leak_detected external_repos_modified",
         ">= 99.5%, no leak, zero modifications", m.uptime_7d_pct >= 99.5
         and not m.ram_leak_detected and m.external_repos_modified == 0)
    failed = [g.gate_id for g in gates if not g.passed]
    passed = len(gates) - len(failed)
    authorized = passed == 14
    return AcceptanceMatrixReportV1(verdict="GO_FOR_QE13_REAL" if authorized else "NO_GO",
                                    real_trading_authorized=authorized, passed_count=passed,
                                    total_gates=len(gates), failed_gate_ids=failed, gates=gates)


def synthetic_healthy_profile() -> AcceptanceMatrixInputV1:
    """Illustrative complete fixture for the CLI demo, never a substitute for soak measurements."""
    return AcceptanceMatrixInputV1(
        weekly_oauth_pct=30, iecu_per_hour=17000, stage2_cache_hit_rate=.90, cache_token_fraction=.55,
        cloud_failure_rate=.005, timeout_180s_count=0, local_p95_sec=3, cloud_p95_sec=18,
        peak_vram_gib=7, mode_a_vram_gib=4.4, tick_path_ssd_writes=0, sl_tp_coverage=1,
        orphan_orders=0, duplicate_entries=0, false_liq_self_closes=0, chaos_sigkill_and_cloud_outage_passed=True,
        lookahead_leakage=0, hmm_collapses=0, max_abs_vol_zscore=3, aci_coverage_80=.80,
        trades_count=60, net_expectancy_bps=3, profit_factor=1.4, unsanctioned_countertrend_count=0,
        active_decision_rate=.30, hold_quality=.75, paired_blocks=60, mbb_ci_lower_95_bps=-1,
        unhandled_page_hinkley_alerts=0, uptime_7d_pct=99.9, ram_leak_detected=False, external_repos_modified=0,
    )
