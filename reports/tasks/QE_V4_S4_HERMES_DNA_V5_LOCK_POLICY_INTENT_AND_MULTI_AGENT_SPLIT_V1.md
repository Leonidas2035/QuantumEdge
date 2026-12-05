# QE_V4_S4_HERMES_DNA_V5_LOCK_POLICY_INTENT_AND_MULTI_AGENT_SPLIT_V1

**Task ID:** `QE_V4_S4_HERMES_DNA_V5_LOCK_POLICY_INTENT_AND_MULTI_AGENT_SPLIT_V1`  
**Project:** QuantumEdge Hybrid + Hermes v4.0 — Stage 4 (`HERMES_CORE_DNA_V5` in P0, `LockPolicyIntentV1`, Compact `LOCK_STATE`/`ACC_RISK` Wire Format, 6/6 Paralysis Removal via `Stage2_lock` & Tier-1/Tier-2 Multi-Agent Split)  
**Branch:** `feat/qe-v4-hermes-lock-unwind`  
**Base SHA:** `829340d7e6cb90a292f4881dd23303ae055f3486`  
**Mode:** `STAGE_4_HERMES_DNA_V5_LOCK_INTENT_AND_MULTI_AGENT_ROUTING_OFFLINE_VERIFIED`  
**Date (UTC):** `2026-12-05`

---

## 1. Executive Summary & Architectural Objective

Stage 4 integrates the distilled Hermes strategic intelligence layer and multi-agent Tier-1 -> Tier-2 routing directly into QuantumEdge Hybrid v4.0 on top of the Stage 1–3 deterministic lock accounting and 5-second `LockDDNController`:
- Added `LockPolicyIntentV1` Pydantic v2 contract (`extra="ignore"`, `allow_inf_nan=False`), extended `ScreeningDecisionV1` (`MANAGE_LOCK`) and `TradeDecisionV2` (`SET_LOCK_POLICY` + `lock_policy`), and re-exported them cleanly from `quantum_edge_core.contracts`.
- Upgraded `HERMES_CORE_DNA_V5` in P0 (`src/quantum_edge_core/orchestrator/prompts.py`) with compact JSON Schema serialization so `P0_HERMES = 5,828 SP` (`4,096..5,900` SP) and `P0 + P1 = 7,078 SP` (`<= 7,500` SP) with 100% byte-identical `prefix_hash` between Stage-1 and Stage-2.
- Implemented compact wire serializers `format_lock_state_wire()` (`75 SP`, `88 ASCII chars` on SUI 39,032-coin lock) and `format_acc_risk_wire()` (`<= 65 SP`) in `PrefixContextAssembler`.
- Eliminated the 6/6 occupied-legs paralysis via `select_stage2_lock_escalation()` in `DeterministicTradingOrchestrator` and wired `ReasoningEffortRouter.select_tier2_model_and_effort()` (default `gemini-4-carbon` MEDIUM -> automatic escalation to `gemini-4-neon` HIGH on deep lock `>= 150 VST`, `cross_risk_pct >= 15%`, `btc_impulse_conflict`, or `complexity >= 0.65`).
- Verified with `compileall` (PASS), 41/41 targeted tests (PASS), and 318/318 active core tests across 46 test files (`TOTAL_FAILED=0`, `test_zero_duplication_guards.py` PASS).

---

## 2. Contracts (`LockPolicyIntentV1`, `MANAGE_LOCK`, `SET_LOCK_POLICY`)

- `src/quantum_edge_core/contracts/optimization.py`:
  - Implemented `LockPolicyIntentV1` with strict bounds (`sequence >= 1`, `expires_at_ms > 0`, `target_net_delta in [-0.70, +0.70]`, `max_hedge_ratio in [0.50, 1.25]`, `scalp_chunk_pct in [0.10, 0.30]`, `trim_losing_leg_pct in [0.0, 0.25]`, `profit_trim_alloc_ratio in [0.50, 0.85]`, `trail_winning_leg_bps in [15.0, 250.0]`, `exit_profit_target_vst in [0.0, 500.0]`, `rationale` 8..220 chars).
  - Semantic `@model_validator(mode="after")`:
    - `PANIC_LOCK` enforces `target_net_delta = 0.0` and `max_hedge_ratio = 1.0`.
    - `LOCK_RANGE_SCALP` rejects `|target_net_delta| > 0.25` and `scalp_upper_limit <= scalp_lower_limit`.
    - `LOCK_TREND_UNLOCK` requires explicit `trail_winning_leg_bps`.
    - `trim_losing_leg_pct > 0.0` requires `budget_from_realized_bank_vst > 0.0`.
  - Extended `ScreeningDecisionV1.action` with `"MANAGE_LOCK"` (requiring `candidate_symbol`).
  - Extended `TradeDecisionV2.action` with `"SET_LOCK_POLICY"` and optional `lock_policy: LockPolicyIntentV1 | None = None`.
- Re-exported `LockPolicyIntentV1` in `src/quantum_edge_core/contracts/lean.py` and `src/quantum_edge_core/contracts/__init__.py`.

---

## 3. `HERMES_CORE_DNA_V5` P0 Budget & Compact `LOCK_STATE` / `ACC_RISK` Wire

- `src/quantum_edge_core/orchestrator/prompts.py`:
  - Distilled `HERMES_CORE_DNA_V5` (`517 SP` tokens, well under the `<= 900 SP` addendum cap): AI Sovereignty, Trade-or-Justify, `btc_4h_closed`/`btc_4h_live`/`conflict`, Anti-Knife Gate, 365-day PAVA LiqMap (`0–1%`: 87–92%, `1–2%`: 67–73%, `>2%`), Composite calibration, UTC sessions (`ASIA 00–07`, `EU 07–13`, `US 13–21`), 5-step Lock Unwind math (`P_liq`, `LockDebt`, `RealizedBank`, `delta_0`/`delta_g`, Profit-Funded Trim, Anti-Chasing), wire legends, and 3-line Ukrainian output contract (`Режим/Рішення/План`).
  - Added `_compact_json_schema()` to strip cosmetic `title`/`description`/`default` keys and fold nullable `anyOf`, keeping `P0_DEFAULT = 5,310 SP`, `P0_HERMES = 5,828 SP`, and `P0 + P1 = 7,078 SP <= 7,500 SP`.
- `src/quantum_edge_core/orchestrator/prefix_context_assembler.py`:
  - Added `format_lock_state_wire()` and `format_acc_risk_wire()`.
  - Measured on SUI reference lock (`39,032` LONG / `32,786` SHORT): `LOCK_STATE|SUIUSDT|RS|39032,.6405,-824|32786,.6311,384|.15,.09|-352,181|.625,-.85,.635|1` -> **88 ASCII chars**, **75 SP tokens** (`<= 80 SP` & `<= 300 chars`).
  - Wired `LOCK_STATE` and `ACC_RISK` into P2 of `assemble_stage1()` and `assemble_stage2()`, preserving 100% byte-identical `P0 + P1` and `prefix_hash`.

---

## 4. 6/6 Paralysis Removal (`Stage2_lock`) & Tier-2 Multi-Agent Split

- `src/quantum_edge_ml/model_router/reasoning_router.py`:
  - Added `ReasoningEffortRouter.select_tier2_model_and_effort()`: defaults to `gemini-4-carbon` (`ThinkingLevel.MEDIUM`, `DEFAULT_CARBON_MEDIUM`) and escalates to `gemini-4-neon` (`ThinkingLevel.HIGH`, `ESCALATE_NEON_HIGH_DEEP_LOCK_OR_CONFLICT`) when `lock_debt_vst >= 150.0`, `cross_risk_pct >= 15.0`, `is_lock_management and btc_impulse_conflict`, or `complexity_score >= 0.65`.
- `src/quantum_edge_core/orchestrator/deterministic_orchestrator.py`:
  - Added `lock_snapshots` and `account_risk_ctx` to `PreFetchedBundle` (preserved in `scoped_bundle`).
  - Added `select_stage2_lock_escalation()` checking `policy_expired`, `bank_ready >= 25.0`, `debt_high >= 100.0`, and `btc_impulse_conflict` for any non-`FLAT` lock symbol.
  - In `run_decision_cycle()`, `shark-lock-ddn` and `MANAGE_LOCK` escalate to Stage-2 regardless of `LEGS_AVAIL == 0` (6/6 legs occupied), route via `select_tier2_model_and_effort()`, validate `SET_LOCK_POLICY` via `LockPolicyValidator.validate_policy()`, and persist the policy into `LockLedgerV1` + `LockDDNController`.
- `tools/run_vst_session.py`:
  - Added `--trading-style shark-lock-ddn`, `--tier2-model`, `--tier2-escalation-model`, and `--deep-lock-escalation-vst` (default `150.0`), sharing a single `LockLedgerV1` and `watcher.lock_ddn_controller` between `PositionProtectionWatcher` and `DeterministicTradingOrchestrator`.

---

## 5. Offline Verification Results

1. **Bytecode Compilation (`compileall`):**
   - `PYTHONPATH=src:. .venv/bin/python -m compileall -q src/quantum_edge_core/contracts src/quantum_edge_core/orchestrator src/quantum_edge_ml/model_router/reasoning_router.py tools/run_vst_session.py` -> **PASS** (exit 0).
2. **Targeted Stage 4 + Regression + Duplication Guards (`pytest`):**
   - Files: `tests/test_v4_stage4_hermes_dna_and_lock_routing.py`, `tests/test_v4_stage3_lock_ddn_controller.py`, `tests/test_v4_stage2_market_data_and_gates.py`, `tests/test_v4_stage1_lock_ledger_and_bingx_quirks.py`, `tests/test_v3_hermes_token_diet_and_terra_split.py`, `tests/test_phase4_prefix_cache.py`, `tests/test_zero_duplication_guards.py`.
   - Result: **41 passed, 0 failed** in 4.34s (`--hypothesis-seed=42`).
3. **Full Active Core Regression (46 test files):**
   - Command: `REAL_TRADING=false PYTHONPATH=src:. timeout -k 5s 300s .venv/bin/python -m pytest -o addopts='' -q "${core[@]}" -k 'not TestDynDCAOrderRouterFailClosed' --hypothesis-seed=42`
   - Result: **318 passed, 1 skipped, 1 deselected, `TOTAL_FAILED=0`** in 76.92s.

---

## 6. Files Changed, Hygiene & Next Gate

**Modified / Created Files (strictly within `ALLOWED_WRITE_SCOPE`):**
- `src/quantum_edge_core/contracts/optimization.py`
- `src/quantum_edge_core/contracts/lean.py`
- `src/quantum_edge_core/contracts/__init__.py`
- `src/quantum_edge_core/orchestrator/prompts.py`
- `src/quantum_edge_core/orchestrator/prefix_context_assembler.py`
- `src/quantum_edge_core/orchestrator/deterministic_orchestrator.py`
- `src/quantum_edge_ml/model_router/reasoning_router.py`
- `tools/run_vst_session.py`
- `tests/test_v4_stage4_hermes_dna_and_lock_routing.py`
- `reports/tasks/QE_V4_S4_HERMES_DNA_V5_LOCK_POLICY_INTENT_AND_MULTI_AGENT_SPLIT_V1.md`

**Safety & Operational Hygiene:**
- `/home/layman/.hermes` 100% untouched during coding.
- `REAL_TRADING=false`, `LIVE_READS=0`, `LIVE_WRITES=0`, `PROVIDER_GETS=0`, `PROVIDER_MUTATIONS=0`, `SERVICE_RESTARTS=0`, `AGY_CLI_CALLS=0`, `CODEX_CLI_CALLS=0`.

**Next Gate:** `QE_V4_S5_HONEST_MAKER_QUEUE_SIM_6_STRESS_SCENARIOS_AND_AB_ABLATION` (Stage 5: `HonestMakerQueueSimulator`, 6 stress scenarios, and 5-arm A/B ablation).
