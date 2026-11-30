# QE_V2_P4_QE09_LOCAL_4B_FINTECH_LLM_RTX4060_LLAMACPP_AND_QLORA_PIPELINE_V1

## 1. Executive Summary & Read-Only Host Inventory (`ARTLINE-PC`)
Реалізовано **Phase 4 / Stage QE-09** Дорожньої карти розвитку QuantumEdge Hybrid v2.0 — повний продакшн-контур локальної ~4B Q4 Fintech LLM (`Qwen3.5-4B-Q4_K_M.gguf` через `llama-server` на `127.0.0.1:8081`), дворівневу гібридну маршрутизацію `Local Stage-1 + Cloud Stage-2 + Local Adversarial Critic` та офлайн-пайплайн дистиляції `QLoRA -> GGUF Q4_K_M`:
- **Гілка:** `feat/qe-v2-09-local-fintech-llm-rtx4060` (від `origin/feat/qe-v2-07-08-cv-scenario-tsfm`, `BASE_SHA=77c42f54f0a9b550603402b7a87fa7623a162bf0`).
- **Read-Only Інвентаризація `ARTLINE-PC` (0 інсталяцій, 0 завантажень ваг):**
  - **GPU (`nvidia-smi`):** `NVIDIA GeForce RTX 4060, 8188 MiB, 649 MiB` (~7,539 MiB вільного VRAM — достатньо для Mode A `~4.19 GiB <= 7.20 GiB` / `7,372 MiB` під час live-торгівлі або Mode F `~6.20 GiB` під час офлайн QLoRA за умови паузи `llama-server`).
  - **Бінарник `llama-server`:** `NONE` (`LLAMA_SERVER_INSTALLED=false`).
  - **Локальні `.gguf` у `models/`:** `NONE` (наявні лише легкі дерева `manifest.json`, `model_down.json`, `model_up.json`, `xgboost_alpha.json`).
  - **Пакети `.venv`:** `httpx=True`, `unsloth=False`, `trl=False`, `datasets=False`, `peft=False`, `bitsandbytes=False`, `torch=False`.
- **Дотримання правил дедуплікації:** перевикористано [`ScreeningDecisionV1`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/optimization.py), розширено IN-PLACE [`ReasoningEffortRouter`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/reasoning_router.py) і [`UsageLedger`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/usage_ledger.py), а [`LocalLlamaCppTransport`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/backends/local_llamacpp.py) побудовано поверх канонічного `LLMTransport` (`test_zero_duplication_guards.py` — `5 passed`).

---

## 2. Контракт `CritiqueVerdictV1`, `UsageLedger` (`iecu = 0.0`) та `LocalLlamaCppTransport`
- **[`src/quantum_edge_core/contracts/optimization.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/optimization.py)** (із реекспортом у [`lean.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/lean.py) та [`contracts/__init__.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/__init__.py)):
  - додано `TransportChannel.LOCAL_LLAMACPP = "local_llamacpp"` і `stage="adversarial_critic"` у `UsageRecordV1`;
  - зафіксовано інваріант нульової хмарної квоти: при `transport == TransportChannel.LOCAL_LLAMACPP` властивість `UsageRecordV1.iecu` **завжди повертає `0.0`**;
  - додано `CritiqueVerdictV1` (`approved: bool`, `severity: Literal["PASS", "WARN", "VETO_DATA_CONFLICT"]`, `counter_thesis_risk` із автообрізанням `@field_validator(..., mode="before")` до 400 символів, `suggested_size_mult: float = Field(default=1.0, ge=0.25, le=1.0)`).
- **[`src/quantum_edge_ml/model_router/usage_ledger.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/usage_ledger.py):** у `UsageLedger.summarize()` додано `local_requests_count`, `cloud_requests_count`, `local_cache_read_tokens` і `cloud_iecu` зі 100% зворотною сумісністю всіх існуючих полів.
- **[`src/quantum_edge_ml/model_router/backends/local_llamacpp.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/backends/local_llamacpp.py):**
  - `LocalLlamaCppTransport(LLMTransport)` формує POST `/chat/completions` із `temperature=0.1`, `top_p=0.9`, `cache_prompt=True`, `chat_template_kwargs={"enable_thinking": False}` та строгим GBNF `response_format={"type": "json_schema", "json_schema": {"name": ..., "strict": True, "schema": ...}}`;
  - контролює стелю VRAM `check_vram_headroom_mib()` (`<= 7,372 MiB`, fail-soft `(-1, True)` без GPU), `/health` через `health_check()`, виявляє/очищає витоки `<think>...</think>`, парсить `usage.prompt_tokens`, `usage.completion_tokens` і `timings.cache_n` (KV-cache reuse у `llama-server`) у `UsageLedger` із `iecu=0.0` (та `NULL` токенними полями при помилках/таймаутах);
  - надає типізований хелпер `infer_structured(..., response_model=...)`.

---

## 3. Гібридна Маршрутизація `ReasoningEffortRouter` та Дворівнева Оркестрація
- **[`src/quantum_edge_ml/model_router/reasoning_router.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/model_router/reasoning_router.py) (IN-PLACE):**
  - збережено гістерезис `±0.05` на порогах `0.30 / 0.65 / 0.85` і модельні стелі (`D = [0.64, 0.67, 0.63, 0.72, 0.62, 0.58, 0.92]` дає `[medium, medium, medium, high, high, medium, high]` для `gemini-4-carbon` та `xhigh` на фінальному кроці для `gemini-4-neon`);
  - додано детермінований гейт `should_escalate_to_cloud()` (`SCHEDULED_MACRO_SYNC`, `LOCAL_STAGE1_CANDIDATE`, `LOCAL_POSITION_ALERT`, `LOW_CONF_HIGH_EV_ESCALATION`, інакше `(False, "LOCAL_STAGE1_SUFFICIENT_HOLD")`).
- **[`src/quantum_edge_core/orchestrator/deterministic_orchestrator.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/deterministic_orchestrator.py):**
  - **Крок 1 (Local-First Stage-1 + Fail-Soft Cloud Fallback):** при активному `local_transport` Stage-1 виконується локально; при `should_escalate_to_cloud() == False` повертається миттєвий `HOLD` (`validator_reason="LOCAL_STAGE1_FAST_HOLD"`, **`0` хмарних запитів і `0.0` хмарних IECU**). При помилці підключення або таймауті `local_transport` цикл прозоро переключається на хмарний `self.transport` (`stage1_backend="cloud_fallback"`).
  - **Крок 2 (Cloud Stage-2):** викликається виключно при ескалації (після `ScenarioEngine` negative-EV pre-filter).
  - **Крок 3 (Post-Stage-2 Local Adversarial Critic):** при `enable_adversarial_critic=True` для `OPEN_LONG`/`OPEN_SHORT` перевіряє рішення через `CritiqueVerdictV1`:
    - `PASS` → `1.0x` без змін;
    - `WARN` → масштабує `margin_vst` / `qty` / `sizing` на `suggested_size_mult` (`0.25..1.0`);
    - `VETO_DATA_CONFLICT` → блокує ордер до `LeanExecutor` (`validator_passed=False`, `validator_reason="LOCAL_CRITIC_VETO_DATA_CONFLICT"`, 0 ордерів на біржі);
    - при таймауті критика — fail-soft `critic_verdict={"status": "UNAVAILABLE"}` із переходом до `LeanRiskGuard`.
- **Токенні бюджети префіксного кешу:** `P0 = 5,086 >= 4,096`, `P1 = 1,720`, `P0 + P1 = 6,806 <= 7,500`, `P2_S2 = 4,086 >= 2,050`.

---

## 4. Офлайн `QLoRA`-Дистиляція та Інструкція Запуску на RTX 4060 8 GB
- **[`src/quantum_edge_ml/distillation/qlora_pipeline.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/distillation/qlora_pipeline.py):**
  - `QLoRAConfig`: `unsloth/Qwen3.5-4B-unsloth-bnb-4bit`, `max_seq_length=4096`, `lora_r=16`, `lora_alpha=32`, `learning_rate=1e-4`, `per_device_batch_size=1`, `gradient_accumulation_steps=8`, `max_vram_mib=7372`, експорт у `q4_k_m`;
  - `export_distillation_jsonl()`: читає реальні колонки `decision_audits` із `UsageLedger`, фільтрує невалідні (`validator_passed=0`), ветовані, помилкові та збиткові/відхилені за `journal_path` записи і формує чистий ChatML JSONL (`system`, `user`, `assistant`);
  - `check_live_local_llm_paused()` + `run_offline_qlora_and_export_gguf()`: блокує старт навчання з `RuntimeError("LIVE_LLAMA_SERVER_RUNNING_PAUSE_REQUIRED")`, доки порт `127.0.0.1:8081` зайнятий живим `llama-server`.
- **Одноразовий Runbook для запуску локальної моделі на `ARTLINE-PC` (поза межами цього PR):**
  1. Скомпілювати `llama-server` з CUDA для RTX 4060 (`cmake -B build -DGGML_CUDA=ON && cmake --build build --target llama-server -j`) та покласти `Qwen3.5-4B-Q4_K_M.gguf` у `/home/layman/QuantumEdge/models/Qwen3.5-4B-Q4_K_M.gguf`.
  2. Запустити локальний сервер через [`deploy/scripts/start_local_llm.sh`](file:///home/layman/QuantumEdge/deploy/scripts/start_local_llm.sh) (`--n-gpu-layers 99 --ctx-size 8192 --parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256 --slot-prompt-similarity 0.50 --cache-ram 2048 --chat-template-kwargs '{"enable_thinking": false}' --metrics --no-webui`).
  3. Перевірити живий гейт: `.venv/bin/python tools/eval_local_screener.py --live-url http://127.0.0.1:8081/v1`.
  4. Підключити до VST-сесії: `.venv/bin/python tools/run_vst_session.py --live-vst --local-llm-url http://127.0.0.1:8081/v1 --enable-local-critic` (моніторинг `local_reqs`/`cloud_reqs` і `cloud_iecu` доступний у консолі та [`tools/qe_briefing.py`](file:///home/layman/QuantumEdge/tools/qe_briefing.py)).

---

## 5. Результати Офлайн-Оцінки Скринера (`tools/eval_local_screener.py --mock`)
Вивід команди `.venv/bin/python tools/eval_local_screener.py --mock` на 20 синтетичних кейсах (6 трендових кандидатів + 14 шумових HOLD):
```text
EVAL_LOCAL_SCREENER | mode=MOCK | cases=20 | json_validity_rate=1.00 | think_tag_leaks=0 | candidate_recall=1.00 | noise_filter_rate=1.00 | latency_p95_ms=0.23 | vram_used_mib=4290 | cloud_iecu=0.0 | GATE_PASS=True
```

---

## 6. Підсумки Верифікації (26-File Offline Regression Suite)
- **`compileall`:** `.venv/bin/python -m compileall -q src/quantum_edge_core src/quantum_edge_ml tools/eval_local_screener.py tools/run_vst_session.py tools/qe_briefing.py tests/test_qe09_local_llm_router_and_qlora.py` → **`PASS`**.
- **Тести QE-09 ([`tests/test_qe09_local_llm_router_and_qlora.py`](file:///home/layman/QuantumEdge/tests/test_qe09_local_llm_router_and_qlora.py)):** **`6 passed`** (`0 failed`).
- **Повний 26-файловий регресійний прогін (`--hypothesis-seed=42`):** **`200 passed in 62.90s`** (`TOTAL_FAILED=0`), включно з [`tests/test_zero_duplication_guards.py`](file:///home/layman/QuantumEdge/tests/test_zero_duplication_guards.py) (`5 passed`).
