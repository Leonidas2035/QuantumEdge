# Wave 1C — LiqMap v2, Orderflow v2 and TSFM retirement

## 1. Status
TASK=QE_V4_WAVE1C_LIQMAP_V2_ORDERFLOW_V2_AND_TSFM_REMOVAL
FINAL_VERDICT=PASS
BASE_SHA=af64948ff599190e863fdfb560408084019c95b0
TARGET_BRANCH=feat/qe-v4-wave1-hub-shm-gate-liqmap
COMPILEALL_STATUS=PASS
FOCUSED_PYTEST=18 passed
FULL_ACTIVE_PYTEST=321 passed, 1 skipped, 1 deselected
TOTAL_FAILED=0
COLLECTION_ERRORS=0
ZERO_DUPLICATION_GUARDS_PASS=PASS
GIT_PUSHED=true
SERVICE_RESTARTS=0
LIVE_READS=0
LIVE_WRITES=0
REAL_TRADING=false

## 2. LiqMap v2
Implemented tick-size quantization with decimal HALF_UP and dynamic fallback precision, symbol-dependent leverage mixes, directional gap-aware level removal, last-three-bar swept weights and normalized intensity metadata, causal OI lookup with negative-delta suppression and positive-delta scaling. Regime defaults now use 48 bars and shift 12. Backtest default horizon is 12, and symbol/tick parameters are accepted by backtest/build interfaces. Sweeps are a synthetic heuristic, not exchange liquidation observations.

## 3. Orderflow and analytics
Implemented USD delta/ratio, tick-aware iceberg/spoof matching, explicit iceberg ratio threshold, bounded ten-second absorption groups and causal spike/reclaim detection. Analytics forwards symbol/tick metadata, preserves sweep metadata and adds two-percent liquidation skew, wall obstruction and symmetric squeeze heuristics. CompositeSignal is disabled by default and remains available via explicit opt-in. Legacy squeeze percentile uses nanpercentile.

## 4. TSFM retirement and approved reader cleanup
Deleted tsfm_shadow.py and benchmark_tsfm_shadow.py, removed ShadowTSFMChallenger and pipeline calls/reexports, and made forecast disagreement fields optional and absent from the compact forecast prompt. Removed tests dedicated to the retired adapters, retaining CV/scenario coverage.

The owner explicitly expanded scope for two surgical compatibility edits. deterministic_orchestrator.py removes only the TSFM import, constructor dependency, stored attribute and evaluation block. reasoning_router.py changes only the disagreement conversion to float(... or 0.0), preserving all weights, thresholds and routing logic. A regression verifies that null disagreement yields exactly the same complexity score as zero. No files in Wave 2 or Wave 3 were modified.

## 5. Verification
Compileall src/ and tools/: PASS. Focused Wave1C + preserved Wave1B + zero-duplication guards: 18 passed, one existing Hypothesis collection warning, 2.49 seconds. The earlier allowed-module verification passed 41 tests; retired TSFM-only tests were removed while CV/scenario tests remain.

Full active regression: **321 passed, 1 skipped, 1 deselected, 7 warnings in 68.03 seconds**. TOTAL_FAILED=0; COLLECTION_ERRORS=0. Command uses REAL_TRADING=false, PYTHONPATH=src:., .venv/bin/pytest -o addopts='', --hypothesis-seed=42 and test_phase*.py, test_qe*.py, test_v3_*.py, test_v4_*.py, test_analytics_enrichment.py, test_zero_duplication_guards.py, plus tools/liqmap/test_liqmap.py, tools/orderflow/test_orderflow.py and tools/composite_signal/test_composite.py. Existing active-core exclusions remain TestDynDCAOrderRouterFailClosed and test_delta_bps_uniform_error_bound_hypothesis; legacy ai_scalper_bot is outside these patterns. Compatibility updates in tests/test_qe06a_safety_venue_fsm.py assert the canonical seven-pair list; tests/test_qe10_event_gate_shm_and_tui.py initializes the new per-symbol Hub state in its constructor-free fixture; the advisory test checks minute age and unconditional basis removal. This compatibility subset passes 15 tests.

All provider data used by these tests is synthetic or mocked; local in-process IPC tests do not contact an exchange or cloud provider.

## 6. Delivery and limitations
Only allowed Wave1C files, the two explicitly approved reader files, tests and this report are staged. Pre-existing untracked reports remain untouched and uncommitted. Running services were not restarted. Git publication and the requested report upload are delivery operations, separate from the offline runtime verification.

LiqMap and absorption remain heuristics, not live liquidation/hidden-order observations. Tick-size quantization preserves the price-grid precision but cannot improve the underlying price-bin resolution. The sweep window is three input candles, representing three hours for the normal hourly input; callers using other timeframes must interpret it accordingly. Live data-feed correctness and strategy performance require a separately authorized runtime probe. This task does not merge the parallel Wave 2/3 branches or start a soak.
