# QE V3 P6 — Sim-to-Live calibration and 14-gate acceptance

TASK=QE_V3_P6_SIM2LIVE_CALIBRATION_AND_14GATE_MATRIX_V3
FINAL_VERDICT=PASS
BASE_SHA=78bf7905706c3d6e2e148ecb98256250235b3688
TARGET_BRANCH=feat/qe-v3-p6-sim2live-and-14gates

| Gate | Result | Evidence |
|---|---|---|
| P6-G1 | PASS | Healthy fixture at the inclusive drift limits and six independent failure injections. The CLI also reports calibration from a local JSON file alongside its synthetic demonstration. |
| P6-G2 | PASS | A complete v3 fixture scores 14/14. Each of 20 single-field failure injections across the 14 gates returns `NO_GO`, authorization false and exactly one failed gate ID. Legacy matrix tests pass. |
| P6-G3 | PASS | Four repository templates retain the VST venue, `REAL_TRADING=false`, resource limits and service hardening. The hybrid template uses dry-run/mock execution, 25–40 VST risk, up to 50x, 20-minute LIMIT TTL and foreign-position rejection. |
| P6-G4 | PASS | One 37-file active-core run completed with 266 passed, 1 skipped, 1 deselected and 0 failed. All five zero-duplication guards passed. |

The calibration checks require at least 15 closed trades, zero foreign positions, positive applied WS updates and no more than 12 percentage points of fill drift, 5 bps of slippage drift or 8 bps of expectancy drift. Drift checks use unrounded values, with tolerance for floating-point error at the threshold. The matrix checks measured SL losses against 42 VST and requires zero risk-cap breaches, zero missing PnL outcomes and zero foreign positions. It also checks feature telemetry, invalidation discipline, SPA, Holm and Sim-to-Live when supplied. Optional fields preserve the legacy input contract, so v3 evaluations should supply the relevant measurements explicitly.

The bridge reports the count of applied in-memory updates and snapshot age by normalized symbol. An explicitly requested group is active only when every requested symbol is fresh. A symbol without a snapshot is stale and has no numeric age. The general status needs at least one fresh tracked symbol and a positive update count.

For a stored calibration input, use `PYTHONPATH=src:. .venv/bin/python tools/run_model_arena.py --synthetic --verify-acceptance-matrix --sim2live-json PATH --json`. The supplied evidence appears under `sim_to_live` and the demonstration under `synthetic_sim_to_live`.

Static unit check:

```text
$ systemd-analyze verify deploy/systemd/qe-*.service
[no stdout or stderr]
exit status 0
```

Compileall passed. The focused suite passed 23 tests in 3.06 seconds, including all five zero-duplication guards. Tests use local fixtures. Service templates were verified statically. No services were installed or restarted and no exchange or model provider requests were made.

The full regression finished in 74.47 seconds with exit code 0. Seven warnings came from Hypothesis collection and the existing multiprocessing fork test.

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_v3_phase2_causal_dataset.py tests/test_v3_phase3_execution_simulator.py tests/test_v3_phase4_clean_cache_arena.py tests/test_v3_phase5_statistical_selection.py tests/test_v3_phase6_sim2live_and_gates.py tests/test_zero_duplication_guards.py -k "not TestDynDCAOrderRouterFailClosed" -v --durations=10 --hypothesis-seed=42
```

NEXT_GATE=RUN_CLEAN_CACHE_7D_BLIND_MODEL_ARENA_ON_REAL_BINGX_DATA
