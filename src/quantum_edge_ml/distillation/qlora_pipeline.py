"""Offline teacher-to-student QLoRA distillation pipeline for RTX 4060 8 GB (QE-09).

Exports verified frontier ``Gemini 4`` ``decision_audits`` from ``UsageLedger`` into
ChatML JSONL and fine-tunes ``Qwen3.5-4B`` via Unsloth NF4 QLoRA -> ``Q4_K_M`` GGUF,
strictly guarded against concurrent execution while live ``llama-server`` holds VRAM.
"""

from __future__ import annotations

import json
import socket
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DISTILLATION_SYSTEM_PROMPT = (
    "You are QuantumEdge Local Fintech LLM (4B Q4). Analyze structured derivatives, "
    "microstructure, net expected value (EV_net_bps), and HTF regime signals, and emit "
    "strictly valid causal JSON without <think> tags."
)


@dataclass(slots=True)
class QLoRAConfig:
    """RTX 4060 8 GB Mode-F (~6.20 GiB <= 7,372 MiB) Unsloth NF4 QLoRA configuration."""

    base_model_id: str = "unsloth/Qwen3.5-4B-unsloth-bnb-4bit"
    max_seq_length: int = 4096
    lora_r: int = 16
    lora_alpha: int = 32
    learning_rate: float = 1e-4
    num_train_epochs: int = 2
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_vram_mib: int = 7372
    live_server_host: str = "127.0.0.1"
    live_server_port: int = 8081
    output_dir: Path = Path("runtime/distillation/qwen35_4b_qlora")
    gguf_quantization_method: str = "q4_k_m"


def _load_journal_outcomes(journal_path: Path | None) -> tuple[set[str], dict[str, float]]:
    """Return ``(rejected_decision_ids, realized_pnl_by_decision_id)`` from trade journal JSONL."""
    rejected: set[str] = set()
    pnl_map: dict[str, float] = {}
    if journal_path is None or not Path(journal_path).is_file():
        return rejected, pnl_map
    try:
        for raw in Path(journal_path).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            dec_id = str(
                rec.get("decision_id")
                or (rec.get("decision") or {}).get("decision_id")
                or ""
            ).strip()
            if not dec_id:
                continue
            st = str(
                rec.get("status")
                or (rec.get("result") or {}).get("status")
                or ""
            ).upper()
            if st in ("REJECTED", "ERROR", "UNKNOWN"):
                rejected.add(dec_id)
            for pnl_key in ("outcome_pnl_vst", "realized_pnl_vst", "realized_pnl", "pnl"):
                if rec.get(pnl_key) is not None:
                    try:
                        pnl_map[dec_id] = float(rec[pnl_key])
                    except (TypeError, ValueError):
                        pass
                    break
    except Exception:
        return rejected, pnl_map
    return rejected, pnl_map


def export_distillation_jsonl(
    ledger_db: Path,
    out_jsonl: Path,
    *,
    min_samples: int = 250,
    journal_path: Path | None = None,
    winner_model_filter: str | None = None,
    require_positive_or_disciplined_outcome: bool = False,
) -> dict[str, Any]:
    """Export verified teacher ``decision_audits`` from ``UsageLedger`` into ChatML JSONL."""
    db_file = Path(ledger_db)
    target_file = Path(out_jsonl)
    if not db_file.is_file():
        return {
            "exported_count": 0,
            "meets_min_samples": False,
            "written": False,
            "out_path": str(target_file),
        }

    rejected_ids, journal_pnl = _load_journal_outcomes(journal_path)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    chatml_lines: list[str] = []
    try:
        rows = conn.execute(
            """
            SELECT
                decision_id, ts_utc, snapshot_id, context_hash, prefix_hash,
                model_provider_id, agy_alias, thinking_level, complexity_score,
                usage_record_ids, decision_json, validator_passed, validator_reason,
                execution_json, outcome_pnl_vst, outcome_mfe_bps, outcome_mae_bps
            FROM decision_audits
            WHERE validator_passed = 1
            ORDER BY ts_utc ASC
            """
        ).fetchall()

        for r in rows:
            if winner_model_filter is not None and r["model_provider_id"] != winner_model_filter:
                continue
            exec_obj = {}
            dec_id = str(r["decision_id"])
            if dec_id in rejected_ids:
                continue

            val_reason = str(r["validator_reason"] or "")
            if (
                val_reason.startswith("CYCLE_ERROR")
                or val_reason.startswith("SYMBOL_OUT_OF_SCOPE")
                or val_reason == "LOCAL_STAGE1_FAST_HOLD"
                or "VETO" in val_reason
            ):
                continue

            try:
                dec_payload = json.loads(r["decision_json"])
            except Exception:
                continue
            if not isinstance(dec_payload, dict):
                continue
            if str(dec_payload.get("action") or "").upper() == "CYCLE_ERROR":
                continue

            if r["execution_json"]:
                try:
                    exec_obj = json.loads(r["execution_json"])
                except Exception:
                    exec_obj = {}
                if isinstance(exec_obj, dict):
                    ex_st = str(exec_obj.get("status") or "").upper()
                    if ex_st in ("REJECTED", "ERROR", "UNKNOWN"):
                        continue

            pnl_val = r["outcome_pnl_vst"]
            if pnl_val is None and dec_id in journal_pnl:
                pnl_val = journal_pnl[dec_id]
            if require_positive_or_disciplined_outcome:
                if not _positive_or_disciplined(dec_payload,exec_obj,pnl_val):
                    continue
            elif pnl_val is not None and float(pnl_val) < 0.0:
                continue

            user_ctx = {
                "snapshot_id": r["snapshot_id"],
                "context_hash": r["context_hash"],
                "prefix_hash": r["prefix_hash"],
                "teacher_model": r["model_provider_id"],
                "thinking_level": r["thinking_level"],
                "complexity_score": r["complexity_score"],
                "scenario_eval": dec_payload.get("scenario_eval"),
                "htf_alignment": dec_payload.get("htf_alignment"),
            }
            assistant_clean = {
                k: v
                for k, v in dec_payload.items()
                if k
                not in {
                    "sizing",
                    "scenario_eval",
                    "htf_alignment",
                    "critic_verdict",
                    "stage1_backend",
                    "escalation_reason",
                }
            }
            record = {
                "decision_id": dec_id,
                "messages": [
                    {"role": "system", "content": DISTILLATION_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(user_ctx, ensure_ascii=False, sort_keys=True),
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            assistant_clean, ensure_ascii=False, sort_keys=True
                        ),
                    },
                ],
            }
            chatml_lines.append(json.dumps(record, ensure_ascii=False))
    finally:
        conn.close()

    exported_count = len(chatml_lines)
    meets_min = exported_count >= int(min_samples)
    written = False
    if exported_count > 0:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_text("\n".join(chatml_lines) + "\n", encoding="utf-8")
        written = True

    return {
        "exported_count": exported_count,
        "meets_min_samples": meets_min,
        "written": written,
        "out_path": str(target_file),
    }


def _positive_or_disciplined(decision, execution, pnl):
    import math
    profitable=pnl is not None and math.isfinite(float(pnl)) and float(pnl)>0
    held=decision.get('action')=='HOLD' and (execution.get('hold_correct') is True or decision.get('hold_correct') is True)
    disciplined=(execution.get('exit_reason')=='LLM_CLOSE' and
        (execution.get('invalidation_breached') is True or decision.get('thesis_status')=='INVALIDATED'))
    return profitable or held or disciplined


def export_arena_winner_distillation_jsonl(checkpoint_jsonl: Path, out_jsonl: Path, *, winner_arm_id: str, venue_id='BINGX_MAINNET'):
    if venue_id not in ('BINGX_MAINNET','BINGX_VST'):
        raise ValueError('unknown venue')
    lines=[]; skipped=0
    for line in Path(checkpoint_jsonl).read_text().splitlines():
        row=json.loads(line)
        import hashlib
        trace_path=Path(str(checkpoint_jsonl)+'.traces')/(hashlib.sha256(row['window_id'].encode()).hexdigest()+'.json')
        if trace_path.is_file(): row={**json.loads(trace_path.read_text()),**row}
        outcome=row.get('outcomes_mainnet' if venue_id=='BINGX_MAINNET' else 'outcomes_vst') or {}
        decision=row.get('decision_payload') or row.get('decision')
        context=row.get('causal_input') or row.get('user_context')
        verified=row.get('validator_passed') in (True,1)
        owned=row.get('arm_id')==winner_arm_id
        if not verified or not owned or not isinstance(decision,dict) or context is None or any(status in ('REJECTED','ERROR','UNKNOWN') for status in (row.get('execution_status'),row.get('status'),outcome.get('status'))) or not _positive_or_disciplined(decision,{**outcome,**{k:row[k] for k in ('hold_correct','invalidation_breached') if k in row}},outcome.get('realized_net_pnl_vst')):
            skipped+=1;continue
        record=dict(window_id=row['window_id'],arm_id=winner_arm_id,messages=[{'role':'system','content':DISTILLATION_SYSTEM_PROMPT},{'role':'user','content':json.dumps(context,sort_keys=True,allow_nan=False)},{'role':'assistant','content':json.dumps(decision,sort_keys=True,allow_nan=False)}])
        lines.append(json.dumps(record,sort_keys=True,allow_nan=False))
    target=Path(out_jsonl);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text('\n'.join(lines)+('\n' if lines else ''))
    return dict(exported_count=len(lines),skipped_count=skipped,written=True,out_path=str(target))


def check_live_local_llm_paused(
    host: str = "127.0.0.1",
    port: int = 8081,
    timeout_sec: float = 0.5,
) -> bool:
    """Return ``True`` iff no live ``llama-server`` is listening on ``host:port``."""
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout_sec)):
            return False
    except OSError:
        return True


def run_offline_qlora_and_export_gguf(
    dataset_jsonl: Path,
    cfg: QLoRAConfig | None = None,
    *,
    skip_live_check: bool = False,
) -> Path:
    """Run Unsloth NF4 QLoRA fine-tuning and export ``Q4_K_M`` GGUF (offline window only)."""
    eff_cfg = cfg or QLoRAConfig()
    if not skip_live_check and not check_live_local_llm_paused(
        host=eff_cfg.live_server_host,
        port=eff_cfg.live_server_port,
    ):
        raise RuntimeError("LIVE_LLAMA_SERVER_RUNNING_PAUSE_REQUIRED")

    ds_path = Path(dataset_jsonl)
    if not ds_path.is_file():
        raise FileNotFoundError(f"Distillation dataset not found: {ds_path}")

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OPTIONAL_QLORA_DEPS_MISSING: install unsloth, trl, and datasets in a dedicated offline training environment."
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=eff_cfg.base_model_id,
        max_seq_length=eff_cfg.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=eff_cfg.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=eff_cfg.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    raw_ds = load_dataset("json", data_files=str(ds_path), split="train")

    def _format_batch(examples: dict[str, Any]) -> dict[str, list[str]]:
        texts = [
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            for msgs in examples["messages"]
        ]
        return {"text": texts}

    formatted_ds = raw_ds.map(_format_batch, batched=True)
    out_dir = Path(eff_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        max_seq_length=eff_cfg.max_seq_length,
        dataset_text_field="text",
        per_device_train_batch_size=eff_cfg.per_device_batch_size,
        gradient_accumulation_steps=eff_cfg.gradient_accumulation_steps,
        learning_rate=eff_cfg.learning_rate,
        num_train_epochs=eff_cfg.num_train_epochs,
        logging_steps=10,
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=formatted_ds,
        args=sft_args,
    )
    trainer.train()

    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method=eff_cfg.gguf_quantization_method,
    )
    return gguf_dir


@dataclass(slots=True)
class ORPOTrainingProfile:
    """RTX 4060 8 GB Arena v3.0 QLoRA/ORPO profile (never merges into 4-bit NF4)."""

    base_model_id: str = "unsloth/Qwen3.5-4B-unsloth-bnb-4bit"
    method: str = "ORPO"
    max_seq_length: int = 2048
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    orpo_beta: float = 0.1
    learning_rate: float = 5e-5
    num_train_epochs: int = 2
    estimated_vram_gib: float = 6.0
    requires_cloud_burst: bool = False
    merge_in_system_ram_bf16: bool = True
    use_imatrix_q4_k_m: bool = True
    live_server_host: str = "127.0.0.1"
    live_server_port: int = 8081
    output_dir: Path = Path("runtime/distillation/qwen35_4b_orpo")


def validate_hardware_fit(
    profile: ORPOTrainingProfile,
    available_vram_gib: float = 8.0,
) -> dict[str, Any]:
    """Validate whether an ORPO/QLoRA profile fits local GPU VRAM or requires cloud burst."""
    reasons: list[str] = []
    model_low = str(profile.base_model_id).lower()
    method_up = str(profile.method).strip().upper()
    est_vram = float(profile.estimated_vram_gib)
    avail = float(available_vram_gib)

    if "8b" in model_low:
        reasons.append("MODEL_8B_EXCEEDS_8GB_TRAIN_BUDGET")
    if "gemma-4-e4b" in model_low or "vlm" in model_low:
        reasons.append("VLM_OR_GEMMA4_E4B_REQUIRES_CLOUD_BURST")
    if method_up == "GRPO":
        reasons.append("GRPO_MULTI_ROLLOUT_REQUIRES_CLOUD_BURST")
    if est_vram > avail - 0.8:
        reasons.append(f"ESTIMATED_VRAM_{est_vram:.2f}G_EXCEEDS_SAFE_HEADROOM_{avail - 0.8:.2f}G")
    if not bool(profile.merge_in_system_ram_bf16):
        reasons.append("FORBIDDEN_4BIT_NF4_MERGE_MUST_USE_SYSTEM_RAM_BF16")

    needs_cloud = bool(
        profile.requires_cloud_burst
        or any(r != "FORBIDDEN_4BIT_NF4_MERGE_MUST_USE_SYSTEM_RAM_BF16" for r in reasons)
    )
    fits_local = (not needs_cloud) and bool(profile.merge_in_system_ram_bf16)
    return {
        "fits_local_gpu": fits_local,
        "requires_cloud_burst": needs_cloud,
        "estimated_vram_gib": est_vram,
        "available_vram_gib": avail,
        "merge_in_system_ram_bf16": bool(profile.merge_in_system_ram_bf16),
        "use_imatrix_q4_k_m": bool(profile.use_imatrix_q4_k_m),
        "reasons": reasons,
    }


def run_offline_qlora_orpo_and_export_gguf(
    orpo_jsonl: Path,
    cfg: ORPOTrainingProfile | None = None,
    *,
    skip_live_check: bool = False,
) -> Path:
    """Run Unsloth NF4 QLoRA + ORPO training and export bf16-merged Q4_K_M GGUF."""
    eff_cfg = cfg or ORPOTrainingProfile()
    hw = validate_hardware_fit(eff_cfg, available_vram_gib=8.0)
    if not hw["fits_local_gpu"]:
        raise RuntimeError(f"HARDWARE_FIT_FAILED: {','.join(hw['reasons'])}")

    if not skip_live_check and not check_live_local_llm_paused(
        host=eff_cfg.live_server_host,
        port=eff_cfg.live_server_port,
    ):
        raise RuntimeError("LIVE_LLAMA_SERVER_RUNNING_PAUSE_REQUIRED")

    ds_path = Path(orpo_jsonl)
    if not ds_path.is_file():
        raise FileNotFoundError(f"ORPO dataset not found: {ds_path}")

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from trl import ORPOConfig, ORPOTrainer  # type: ignore[import-not-found]
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "OPTIONAL_QLORA_ORPO_DEPS_MISSING: install unsloth, trl, and datasets in a dedicated offline training environment."
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=eff_cfg.base_model_id,
        max_seq_length=eff_cfg.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=eff_cfg.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=eff_cfg.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    raw_ds = load_dataset("json", data_files=str(ds_path), split="train")
    out_dir = Path(eff_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orpo_args = ORPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        beta=eff_cfg.orpo_beta,
        max_length=eff_cfg.max_seq_length,
        per_device_train_batch_size=eff_cfg.per_device_batch_size,
        gradient_accumulation_steps=eff_cfg.gradient_accumulation_steps,
        learning_rate=eff_cfg.learning_rate,
        num_train_epochs=eff_cfg.num_train_epochs,
        logging_steps=10,
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    )
    trainer = ORPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=raw_ds,
        args=orpo_args,
    )
    trainer.train()

    gguf_dir = out_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method="q4_k_m",
    )
    return gguf_dir


__all__ = [
    "DISTILLATION_SYSTEM_PROMPT",
    "ORPOTrainingProfile",
    "QLoRAConfig",
    "check_live_local_llm_paused",
    "export_distillation_jsonl",
    "export_arena_winner_distillation_jsonl",
    "run_offline_qlora_and_export_gguf",
    "run_offline_qlora_orpo_and_export_gguf",
    "validate_hardware_fit",
]
