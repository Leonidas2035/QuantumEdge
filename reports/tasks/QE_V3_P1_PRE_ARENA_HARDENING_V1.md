# QE V3 P1 — final P1C gate verification

Verdict: PASS for the scoped active-core gates, based on one complete core run plus targeted verification of fixes. No claim is made that bare repository pytest is green.

Original base: `eb5648ad13d26d62fc869df6c16bb72abcdc076f`. P1C base: `55673238d4f027826f500578334b0a7533c48a67`. Branch: `feat/qe-v3-p1-pre-arena-hardening`.

## Acceptance gates

| Gate | Final status | Evidence |
|---|---|---|
| P1-G1 | PASS, active core | 234 unique active-core tests verified passing across the complete run and targeted repair verification; one pre-existing module skip. Legacy DynDCA case excluded as described below. AST guards: 5 passed. |
| P1-G2 | PASS | Codex transport: 6 passed. Equality is per-turn; strictly increasing input permits cumulative fallback. Both rollout and cumulative turn-34 accounting produce 9328.0 IECU, 415 visible output, 220 reasoning. |
| P1-G3 | PASS | Seed 42, 500 generated sizing cases: maximum estimated SL loss 33.79 VST. Normalized reproductions with SUI spread 28.32 / conviction .6971 and LINK spread 25.70 / conviction .5296 verify approx. 35.46 / 32.94 VST and safe leverage <=50. These reproduce the specified sizing inputs, not a historical market replay. |
| P1-G4 | PASS | Scripted SUI LONG .6684 <= .6685 invalidation, underwater -62.11, opposing EV -27.5: local HOLD escalates via INVALIDATION_BREACH_ESCALATION; real stores, bridge, executor and guard execute CLOSE_LONG against an offline paper exchange. |
| P1-G5 | PASS, offline scenarios | Two exits (40 at 1.4; 60 at 1.6) reconcile VWAP 1.52, total exit fees 1.0, gross 52 / net 51; empty income is fail-soft. New watcher/FSM/ledger instances restore a persisted whole-leg snapshot after partial reduction and reconcile FLAT with one closed_trade and non-NULL audit outcome. Repeated check is idempotent. Missing fee data is explicitly flagged as incomplete; the resulting net remains an estimate rather than a claim of complete exchange accounting. Causal OI and numeric META CVD checks pass. |
| P1-G6 | PASS | Local GBNF management branch, confident HOLD policy, exhaustion penalties, and prefix thresholds pass; scoped commit and push requested. |

## Measurements

| Metric | Value |
|---|---:|
| CODEX_TURN34_IECU | 9328.0 |
| 500-case maximum estimated SL loss | 33.79 VST |
| P0 SP estimate | 5161 |
| P0 + P1 SP estimate | 6881 |
| P2 stage-2 SP estimate | 4178 |

Tokens are repository-local `estimate_gemini_sp_tokens` estimates on the existing four-pair fixture, without provider calls. All tests are offline/mocked; these gates do not establish live fill-history completeness for arbitrary venue histories.

## Bare pytest hang diagnosis

`PYTHONPATH=src:. timeout 60s .venv/bin/pytest --collect-only -q` completed. Collection includes active core and legacy supervisor/scalper tests; no hermes_agent or .hypothesis test nodes were collected (the latter emits an ignore warning).

Isolated diagnostic command:

```bash
PYTHONPATH=src:. timeout -k 3s 25s .venv/bin/pytest tests/test_decision_guards.py -v --durations=10 -o addopts=''
```

It timed out with exit 124 at `test_decision_guards_float_price`. This legacy test enters `ai_scalper_bot.run_bot.BotEngine.run()` with `running=True`, repeatedly returned static depth/trade data and unbounded MagicMock command-bus/logger objects. Its only intended exit is a StopLoopException from mocked telemetry, which is not reached. There is no test deadline or finite tick source. Repeated mock/log accumulation explains the earlier memory-growth symptom; the diagnostic intentionally did not reproduce a full 9 GB allocation. This loop is unrelated to P1 canonical execution. No legacy source/test was edited.

`test_dashboard_api.py` (2 tests) and `test_dataset_collector.py` (4 tests) completed separately under short timeouts, ruling out the immediately preceding files as the isolated hang source.

## One complete core invocation and repair verification

Exact single complete core invocation (32 files):

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_zero_duplication_guards.py -v --durations=10 --hypothesis-seed=42
```

It completed in 61.71 seconds: **230 passed, 5 failed, 1 skipped**. This initial result is retained here; it was not a clean run and was not repeated.

Four failures were in `tests/test_phase5_wakeup_and_protection.py`. A P1 import-edit error had inserted the two fill-history function names into the orphan-cancellation argument list, invoking the wrong function with `entry_only`. Corrected the call back to `cancel_vst_open_orders`. Targeted verification of the entire protection test file plus P1/Codex/AST tests completed: **37 passed**. Thus all four active-core failures from the complete run are fixed and verified.

The fifth failure is outside P1 core scope: `tests/test_bingx_intent_and_safety.py::TestDynDCAOrderRouterFailClosed::test_reduce_only_error_does_not_retry_without_reduce_only` patches `dyn_dca_bot.execution.order_router.ccxt.bingx`, but that legacy attribute no longer exists after canonical routing migration. The test fails before execution. DynDCA is forbidden scope, so it was neither edited nor counted as a passing active-core test. The other 14 tests in that mixed file are verified with:

```bash
PYTHONPATH=src:. timeout -k 3s 30s .venv/bin/pytest tests/test_bingx_intent_and_safety.py -k 'not TestDynDCAOrderRouterFailClosed' -v --durations=10 --hypothesis-seed=42
```

Final aggregate: **234 unique active-core tests passing, 0 outstanding active-core failures; one pre-existing module skipped; one obsolete DynDCA case explicitly excluded**. This is an aggregate of the complete run and targeted reruns, not a second clean full-core invocation. The rest of the bare-repository legacy suite is outside this verification.

`compileall` and `git diff --check` passed. P1C modified only transport usage-boundary logic, watcher reconciliation/cancellation, two authorized test files and this report. Existing untracked reports are preserved and excluded from staging. No live exchange/provider operation, AGY call, bot launch or service restart was performed by P1C. Report synchronization and git push are the explicitly authorized external writes.
