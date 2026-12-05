"""Offline attribution, paired strategy evaluation and soak acceptance."""
from .acceptance_matrix import (
    AcceptanceMatrixInputV1,
    AcceptanceMatrixReportV1,
    GateEvaluationV1,
    SimToLiveCalibrationV3,
    evaluate_14_gate_acceptance_matrix,
)
from .alpha_attribution import (
    AlphaAttributionEngine,
    AttributionSummaryV1,
    DriftSignal,
    HoldDecisionInput,
    StandardizedPageHinkley,
    TradeRecordInput,
    moving_block_bootstrap_noninferiority,
)
from .model_arena import (
    ArenaArmId,
    ArenaDecisionSample,
    ArenaReportV1,
    BlindModelArena,
    SimulatedOrderInputV3, SimulatedTradeOutcomeV3, DualVenueExecutionSimulator,
    ArenaArmConfig, ArenaIsolationHarness, IsolationCertificateV3, ArenaCheckpointStore,
    run_arena_v3, ArenaArmIdV3, Rolling5hQuotaTracker, QuotaCircuitBreakerTriggered, evaluate_deterministic_baseline, build_default_arena_arms_v3,
    load_hermes_standalone_readonly,
)

__all__ = [
    "AcceptanceMatrixInputV1", "AcceptanceMatrixReportV1", "GateEvaluationV1", "SimToLiveCalibrationV3",
    "evaluate_14_gate_acceptance_matrix", "AlphaAttributionEngine", "AttributionSummaryV1",
    "DriftSignal", "HoldDecisionInput", "StandardizedPageHinkley", "TradeRecordInput",
    "moving_block_bootstrap_noninferiority", "ArenaArmId", "ArenaDecisionSample",
    "SimulatedOrderInputV3", "SimulatedTradeOutcomeV3", "DualVenueExecutionSimulator",
    "ArenaArmConfig", "ArenaIsolationHarness", "IsolationCertificateV3", "ArenaCheckpointStore",
    "run_arena_v3", "ArenaArmIdV3", "Rolling5hQuotaTracker", "QuotaCircuitBreakerTriggered", "evaluate_deterministic_baseline", "build_default_arena_arms_v3",
    "ArenaReportV1", "BlindModelArena", "load_hermes_standalone_readonly",
]

from .alpha_attribution import moving_block_bootstrap_superiority, holm_bonferroni_adjust, hansen_spa_test
from .model_arena import ArenaArmMetricsV3, ArenaWinnerReportV3, compute_arm_metrics_v3, evaluate_arena_v3_results, render_arena_winner_report_md
from .model_arena import (
    HonestMakerQueueSimulator,
    LockAblationArmSpec,
    LockStressScenarioResult,
    MakerQueueConfig,
    MakerQueueFillResult,
    run_5arm_lock_ablation_on_dataset,
    run_lock_stress_suite_v4,
)
__all__ += [
    'moving_block_bootstrap_superiority', 'holm_bonferroni_adjust', 'hansen_spa_test',
    'ArenaArmMetricsV3', 'ArenaWinnerReportV3', 'compute_arm_metrics_v3', 'evaluate_arena_v3_results', 'render_arena_winner_report_md',
    'MakerQueueConfig', 'MakerQueueFillResult', 'HonestMakerQueueSimulator',
    'LockStressScenarioResult', 'run_lock_stress_suite_v4',
    'LockAblationArmSpec', 'run_5arm_lock_ablation_on_dataset',
]
