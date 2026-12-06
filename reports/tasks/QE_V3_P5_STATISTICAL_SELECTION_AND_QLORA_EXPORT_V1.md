# QE V3 P5 — Statistical Selection and QLoRA Export

TASK=QE_V3_P5_STATISTICAL_SELECTION_AND_QLORA_EXPORT
FINAL_VERDICT=PASS
BASE_SHA=ada44cbe8412ab5f45ef004545a435e98f3ca7b1
TARGET_BRANCH=feat/qe-v3-p5-statistical-selection

## Acceptance gates

| Gate | Result | Evidence |
|---|---|---|
| P5-G1 | PASS | Consistent SPA with Bartlett HAC variance and common moving-block resamples; one-sided centered-null superiority; step-down Holm. Noise SPA p=0.5708858228354329, zero Holm rejections; injected-alpha SPA p=0.0001999600079984003, maximum target Holm p=0.0009998000399920016. |
| P5-G2 | PASS | Winner fixture selects the superior arm and prioritizes the noninferior hybrid over a more expensive second arm; lower CI exceeds -2 bps and weekly OAuth estimate is below 35%. Equal-alpha and risk-breach fixtures return no winner. |
| P5-G3 | PASS | Separate Mainnet/VST metric models, risk-budget R-multiples, fill/active rates, labelled HOLD quality, invalidation discipline, latency, risk breaches, quota/API estimates; four regime and three symbol breakdowns. |
| P5-G4 | PASS | Markdown/JSON winner reports and strict ChatML export; CLI E2E on 12 synthetic windows; legacy QE-09/QE-11 and P4 compatibility tests; full active-core regression: 261 passed, 1 skipped, 1 deselected, 0 failed. |

## Statistical protocol

The reference test uses `np.random.RandomState(42).normal(0, 20, (180, 5))` (MT19937). The alpha fixture adds +6.5 bps to column 0 and +6.1 bps to column 3 of that same sample. Bootstrap settings are seed=42, overlapping block length=5, 5,000 draws, alpha=0.05. SPA p-values use the plus-one correction; finite input and at least ten observations are required. These are deterministic test fixtures, not evidence of a winning production model.

| Measurement | Value |
|---|---:|
| Noise SPA statistic | 0.9459767521430307 |
| Noise SPA consistent p | 0.5708858228354329 |
| Noise Holm rejections | 0 |
| Injected-alpha SPA statistic | 4.859628694215139 |
| Injected-alpha SPA consistent p | 0.0001999600079984003 |
| Maximum Holm p for injected arms | 0.0009998000399920016 |

All comparisons and selection use the chronological common intersection of window IDs, with matching T0 timestamps. Duplicated window IDs and nonfinite telemetry fail validation. Fewer than ten common windows yields `insufficient_paired_windows`, without fabricating significance. Winner selection requires verified isolation, global SPA rejection, individual Holm rejection, positive paired alpha, the specified profit-factor/activity/discipline thresholds and zero risk-cap breaches.

## Metric conventions and reports

PnL and expectancy include zero-PnL HOLD and TTL windows; win rate, R-multiples and excursions use filled trades. Per-window Sharpe uses sample standard deviation. Drawdown percentage starts from configurable initial equity (default 1,000 VST); Calmar proxy is net PnL divided by maximum drawdown. Undefined profit factor, Calmar and Sharpe use JSON null instead of infinity. HOLD quality and invalidation discipline remain null when there are no explicit labels or breach observations, with explanatory selection notes.

Native outcome `r_multiple` is retained when a legacy checkpoint lacks an explicit risk budget; no arbitrary risk budget is inferred. Untyped legacy LLM orders are not assumed to be LIMIT orders, and the report notes that their LIMIT fill rate is unavailable. Unknown model tariff estimates remain null. OAuth and API projections use the requested 378 weekly and 1,620 monthly decision factors; API tariffs come from the canonical usage ledger mapping.

`Arena_Winner_Report.md` and `arena_winner_report.json` contain venue metrics, Holm/SPA/noninferiority results, regime/symbol attribution, finalists and selection notes. Existing synthetic CLI modes and acceptance-matrix output remain compatible.

## Verified teacher export

`export_distillation_jsonl()` retains its previous defaults. Opt-in strict filtering requires a validated decision, the selected teacher model when provided, and positive net PnL, explicitly correct HOLD, or an LLM_CLOSE supported by invalidation evidence. Rejected executions and blind losing SL traces are excluded. The test exports exactly the three qualifying examples while excluding a loss, rejected entry and different teacher.

The arena checkpoint exporter applies the same policy and additionally requires the selected arm and recorded causal input. The runner captures actual teacher request prefixes/tail and validated decision metadata in atomic per-window `.jsonl.traces/` sidecars. Existing canonical checkpoint rows remain unchanged, preserving P4's byte-equivalent resumed/continuous results. Exports read only sidecars belonging to committed checkpoint rows. Historical sparse checkpoints without causal inputs and validation evidence are skipped rather than converted into invented training inputs.

The 12-window mock CLI run intentionally produces no winner (SPA p=1). It writes an empty, explicitly named `*_NO_WINNER_sft.jsonl` alongside the reports. A nonempty training file requires a qualified winner/finalist and verified qualifying traces. No training or provider execution was performed.

## Verification

- Compileall: PASS for evaluation, QLoRA pipeline, arena CLI and new tests.
- Targeted suite: 36 passed, 7 warnings in 11.84 s.
- Full 36-file active-core suite: executed exactly once; 261 passed, 1 skipped, 1 deselected, 7 warnings in 74.87 s; exit 0.
- `test_zero_duplication_guards.py`: all five guards PASS.
- Warnings concern the existing Hypothesis collection exclusion and multiprocessing fork from a multithreaded P4 test; no failures or timeout occurred.

Targeted command:

```bash
PYTHONPATH=src:. timeout -k 5s 90s .venv/bin/pytest tests/test_v3_phase5_statistical_selection.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_v3_phase4_clean_cache_arena.py tests/test_zero_duplication_guards.py -v --hypothesis-seed=42
```

Full regression command (one invocation):

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_v3_phase2_causal_dataset.py tests/test_v3_phase3_execution_simulator.py tests/test_v3_phase4_clean_cache_arena.py tests/test_v3_phase5_statistical_selection.py tests/test_zero_duplication_guards.py -k "not TestDynDCAOrderRouterFailClosed" -v --durations=10 --hypothesis-seed=42
```

## Scope and operational status

Seven scoped files only are included in the Phase 5 commit. Five pre-existing untracked legacy reports are preserved. No dataset, SQLite database, checkpoint or generated SFT artifact is staged. No exchange/provider requests, AGY calls, service restarts, dependency installation, secret reads or writes to the real dataset were performed. Report synchronization uses the authorized `tools/sync_report_to_gdrive.sh` workflow; the implementation is pushed only to `feat/qe-v3-p5-statistical-selection`.

NEXT_GATE=QE_V3_P6_SIM2LIVE_CALIBRATION_AND_14GATE_MATRIX_V3
