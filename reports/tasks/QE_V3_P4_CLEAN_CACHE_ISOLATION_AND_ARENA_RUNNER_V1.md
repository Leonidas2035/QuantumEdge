# QE V3 P4 — final clean-cache arena verification

Verdict: **PASS** for P4-G1..P4-G4 under the requested offline verification. Native provider execution was not authorized or performed.

Phase base: `05adab810d3daebeab667aa3a183777770d2895d`. P4C-1 base for this closure: `518bfa8c5e5829e7508a9fcd6f6b8ab6e8cbd084`. Branch: `feat/qe-v3-p4-clean-cache-arena-engine`. The earlier P4/P4B partial implementation was completed in P4C-1; P4C-2 adds CLI and final verification only.

## Acceptance gates

| Gate | Verdict | Evidence |
|---|---|---|
| P4-G1 | PASS | Existing five-record contamination, bound transport/salt, local mock KV erase and fresh-resume isolation tests pass. CLI dry-mock produces clean certificates for baseline/Codex/AGY. Real Arm 0 certificate confirms five initially empty tables and clean RAM environment; KV erasure is not required for No-LLM. |
| P4-G2 | PASS | Independent manifest/file verification and frozen-window validation use dataset SHA `6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9`; actual smoke certificate dataset_hash_match=true. All 38 archive file hashes unchanged. |
| P4-G3 | PASS | Runtime SQLite, model caches and transport workspaces remain in RAM under /dev/shm/quantumedge/arena/<run_id>/. Six High presets and split quota pools are tested. Shared llama lock is at the deliberately cross-run /dev/shm/quantumedge/arena/llama_slots.lock. |
| P4-G4 | PASS | Existing 20-window quota/resume equivalence test plus CLI exit-75 checkpoint test pass. Real Arm 0 completes 160 windows at 0 IECU. One full core invocation: 256 passed, 1 skipped, 1 deselected, 0 failed. |

## CLI change

Preserved --synthetic, --samples-jsonl, --hermes-log, --verify-acceptance-matrix, --json and --out-md. Added dataset mode with run/arm selection, exact per-arm model overrides, thinking level, local URL, resume, quota, window cap, dry mocks, output and checkpoint directories. Auto run IDs use UTC and microseconds. Resume requires an explicit run ID; invalid quota/window limits and malformed overrides reject before execution.

Dataset mode prints compact JSON, writes effective arm configs into the run summary for auditing, and returns exit 75 with run_id, arm_id, checkpoint_dir and PAUSED_QUOTA_75 on a quota breaker. Model override `arm_codex_sol_high=custom-sol-slug` and default high thinking were verified through the real CLI subprocess. The CLI quota test completes one 15-IECU mock window, saves its checkpoint, then pauses before the next window.

The underlying P4C-1 conservative reservation and checkpoint recovery semantics remain unchanged: failed requests without decisions stay pending; completed result rows are durable before usage settlement. Readonly Hermes exports still use the legacy samples/import mode. Real LLM arms were not executed in this task, and the independent-window baseline does not establish portfolio performance or real provider CLI compatibility.

## Real 160-window Arm 0 smoke

Executed exactly this command against the read-only archive:

```bash
PYTHONPATH=src:. .venv/bin/python tools/run_model_arena.py --dataset-dir /home/layman/QuantumEdge/data/arena_7d_live --run-id p4_arm0_real160 --arms arm_0_no_llm_baseline --out-dir /dev/shm/quantumedge/arena_p4_smoke_out --checkpoint-dir /dev/shm/quantumedge/arena_p4_smoke_ckpt
```

The process completed with exit 0; actual causal LocalForecastProvider/ScenarioEngine computation ran across all windows without a model transport. Checkpoint has exactly 160 distinct window IDs.

| Measurement | Value |
|---|---:|
| Status | COMPLETED |
| Windows | 160 |
| Orders generated | 114 |
| Mainnet filled | 97 |
| VST filled | 97 |
| IECU | 0.0 |
| Nonfinite values in summary/checkpoint outcomes | 0 |
| Dataset hash match | true |
| Clean-cache verified | true |
| Archive files compared bytewise by SHA-256 | 38, unchanged |

Filled means a non-TTL_EXPIRED simulator outcome, including a residual position valued at horizon. Artifacts: `/dev/shm/quantumedge/arena_p4_smoke_out/p4_arm0_real160/{isolation_certificates.json,arena_v3_run_summary.json}`; checkpoint: `/dev/shm/quantumedge/arena_p4_smoke_ckpt/p4_arm0_real160/arm_0_no_llm_baseline.jsonl`. These artifacts are not committed.

## Verification

`compileall` and `git diff --check`: PASS.

Targeted command:

```bash
PYTHONPATH=src:. timeout -k 5s 90s .venv/bin/pytest tests/test_v3_phase4_clean_cache_arena.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_zero_duplication_guards.py -v --hypothesis-seed=42
```

Result: **25 passed, 7 warnings in 8.64s**. This includes the two new CLI subprocess tests, legacy CLI/arena acceptance tests and AST guards.

Exactly one complete 35-file active-core invocation:

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_v3_phase2_causal_dataset.py tests/test_v3_phase3_execution_simulator.py tests/test_v3_phase4_clean_cache_arena.py tests/test_zero_duplication_guards.py -k "not TestDynDCAOrderRouterFailClosed" -v --durations=10 --hypothesis-seed=42
```

Result: **256 passed, 1 skipped, 1 deselected, 7 warnings in 71.74s**. As agreed, the legacy hanging decision_guards file was not selected and the obsolete DynDCA class was deselected. Warnings are the existing Hypothesis ignore warning and Python fork/multithread deprecation warnings from the cross-process quota test. No full-suite rerun was performed.

Only tools/run_model_arena.py, tests/test_v3_phase4_clean_cache_arena.py and this report are changed in P4C-2. Core source, real dataset and pre-existing untracked reports are preserved. No real provider/exchange call, AGY execution, package installation, bot launch or service restart was performed. Git push and Drive synchronization are the authorized external writes.

Next gate: `QE_V3_P5_STATISTICAL_SELECTION_AND_QLORA_EXPORT`.
