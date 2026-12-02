# QE V3 P3 — Dual-venue execution simulator

Verdict: PASS. Base `461e0948c9aca551b9e532287a75a6cc2d5a80ed`; branch `feat/qe-v3-p3-dual-venue-simulator`.

## Acceptance gates

| Gate | Status | Evidence |
|---|---|---|
| P3-G1 | PASS | LIMIT requires one-tick pass-through OR touch with sufficient 5% participation volume; insufficient shallow touch expires. TTL excludes bars at/after the deadline. LONG and SHORT tests pass; five-bar adverse selection is verified. |
| P3-G2 | PASS | Explicit LIQ > SL > manual close > TP. LIMIT cannot TP on its fill bar; MARKET can. Mark-only breaches trigger exact canonical SUI 50x isolated liquidation for both sides, with price error <1e-6 and net loss equal to isolated margin. |
| P3-G3 | PASS | 100 distinct sized orders, each on MAINNET and VST (200 stop outcomes), maximum loss **37.255180216724874 VST**, no risk-cap breach. Real-data smoke: 10 windows / 60 outcomes, zero NaN/inf, dataset hashes unchanged. Full core: **244 passed, 1 skipped, 1 deselected, 0 failed**. |

## Implementation

Appended SimulatedOrderInputV3, SimulatedTradeOutcomeV3 and DualVenueExecutionSimulator to canonical model_arena.py and re-exported them from evaluation. Existing BlindModelArena behaviour remains intact, including QE-11 regression tests. No extra executor, risk guard, exchange client, transport or provider path was introduced.

Both contracts ignore unknown fields and reject nonfinite numeric values. `simulate_dual_venue(order, future_1m_bars, funding_events, manual_close_ts_ms=...)` returns a mapping keyed by `BINGX_MAINNET` and `BINGX_VST`. It materializes iterable inputs once, giving both profiles the same underlying path. `simulate_single_venue(..., venue_id=...)` accepts phase-2 pandas DataFrames or mapping sequences.

Each venue uses canonical quantity quantization, tick size, fees, spread and MMR liquidation math. Actual filled notional is qty times fill price. Entry/exit slippage follows the requested bar-range formulas; reported slippage_bps is their sum. Positive funding is a LONG expense and a SHORT income. Entry and exit funding timestamps are inclusive. Empty paths, zero quantized quantity and unfilled LIMITs yield TTL_EXPIRED with zero costs/PnL and absent fill/exit prices.

Bar inputs must be finite and strictly increasing at or after t0. Missing/NaN optional mark extrema fall back to traded low/high; populated Mark extrema take precedence for liquidation and also participate in stop detection. The simulator never reads future data for a trading decision: it receives an already fixed order and uses the path solely to evaluate execution.

MFE/MAE are nonnegative excursion magnitudes measured over visited bars including the full exit bar. Five-minute adverse selection follows the specified fill_idx+5 convention, even when the simulated trade exits sooner. OPEN_AT_HORIZON records hypothetical liquidation of residual exposure at final close with spread and taker costs; its status preserves that the trading rules did not close it naturally.

LIQUIDATION sets net PnL to exactly -isolated_margin as specified; gross PnL, fees and funding are still reported separately and therefore do not algebraically sum to that liquidation-net convention. The risk ceiling is a diagnostic, not a PnL clamp: only SL losses above the configured ceiling set risk_cap_breached. The 100-order invariant covers the seeded representative sample (55–80 bps stops, both sides and three symbols), not all conceivable gap paths. An extreme-gap flag uses open-to-previous-close gap >3 times prior 14-bar ATR at stop exit, where prior bars exist; it never suppresses the breach flag or clips a loss.

## Verification

`compileall` and `git diff --check`: PASS.

```bash
PYTHONPATH=src:. timeout -k 5s 90s .venv/bin/pytest tests/test_v3_phase3_execution_simulator.py tests/test_zero_duplication_guards.py -v --hypothesis-seed=42
```

Result: **11 passed**. Six simulator tests cover LIMIT pass/touch/TTL, mirrored sides, pessimistic ordering, mark-price liquidation, funding/fees, manual/horizon exits and the 100-order risk sample. The measured maximum was independently printed by the targeted risk test after its risk_budget input was aligned to the sizing conviction.

Read-only smoke used the first 10 verified frozen windows from `/home/layman/QuantumEdge/data/arena_7d_live`, three symbols per window and both venues. It supplied actual `slice_future_1m_bars()` DataFrames and funding events from phase 2. Dataset identity: `6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9`.

| Smoke result | Count |
|---|---:|
| Windows | 10 |
| Outcomes | 60 |
| FILLED_CLOSED | 54 |
| TTL_EXPIRED | 4 |
| OPEN_AT_HORIZON | 2 |
| SL exits | 34 |
| TP exits | 20 |
| SL risk-cap breaches | 0 |
| Nonfinite outputs | 0 |

Before/after SHA-256 maps of **all files** in the dataset directory matched. No dataset file was created, edited or deleted.

Exactly one complete active-core run:

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_v3_phase2_causal_dataset.py tests/test_v3_phase3_execution_simulator.py tests/test_zero_duplication_guards.py -k "not TestDynDCAOrderRouterFailClosed" -v --durations=10 --hypothesis-seed=42
```

Result: **244 passed, 1 skipped, 1 deselected, 1 warning in 66.29 seconds**. The skipped legacy module and deselected obsolete DynDCA class are the pre-approved exclusions. The warning is the existing Hypothesis directory-ignore warning. No full-suite repeat was needed.

Only the four authorized source/test/report files are included in this change. Existing untracked reports are preserved. No live market reads/writes, LLM provider calls, AGY execution, installs or service restarts were performed. Git push and report synchronization are the explicitly authorized external writes.

Next gate: `QE_V3_P4_CLEAN_CACHE_ISOLATION_AND_ARENA_RUNNER`.
