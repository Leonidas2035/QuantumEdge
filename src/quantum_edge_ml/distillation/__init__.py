"""Offline teacher-to-student QLoRA distillation package for QuantumEdge (QE-09)."""

from quantum_edge_ml.distillation.qlora_pipeline import (
    DISTILLATION_SYSTEM_PROMPT,
    QLoRAConfig,
    check_live_local_llm_paused,
    export_distillation_jsonl,
    run_offline_qlora_and_export_gguf,
)

__all__ = [
    "DISTILLATION_SYSTEM_PROMPT",
    "QLoRAConfig",
    "check_live_local_llm_paused",
    "export_distillation_jsonl",
    "run_offline_qlora_and_export_gguf",
]
