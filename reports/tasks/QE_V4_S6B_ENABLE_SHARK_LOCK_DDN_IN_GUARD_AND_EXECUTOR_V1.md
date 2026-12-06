# QE_V4_S6B_ENABLE_SHARK_LOCK_DDN_IN_GUARD_AND_EXECUTOR_V1

**Task ID:** `QE_V4_S6B_ENABLE_SHARK_LOCK_DDN_IN_GUARD_AND_EXECUTOR_V1`  
**Branch:** `feat/qe-v4-hermes-lock-unwind`  
**Base SHA:** `0044d4820cdeee6e1d7855579e7dec451db00eae`  
**Date (UTC):** `2026-12-06`

## Summary
- Enabled `trading_style="shark-lock-ddn"` alongside `"shark-cross-hedge"` in:
  1. `src/quantum_edge_core/execution/risk_guard.py` (`RiskConfig.shark_demo` — strictly locked to `REAL_TRADING=false` / BingX VST Demo Sandbox).
  2. `src/quantum_edge_core/execution/lean_executor.py` (CROSS + side-aware FSM enforcement for both shark modes).
- Added unit test `test_shark_lock_ddn_enabled_in_risk_guard_and_lean_executor` in `tests/test_v4_stage6_hub_and_rollout.py` verifying `shark_demo == True` when `REAL_TRADING=false`, `shark_demo == False` when `REAL_TRADING=true`, and `LeanExecutor` CROSS/FSM validation.
- Verification: `compileall` PASS, targeted pytest `20 passed, 0 failed` in 2.82s (`test_zero_duplication_guards.py` PASS).
- Note on live session: the 4-hour live VST demo session `v4_s6_live_20261205_2304` (started at 01:04 local time on `shark-lock-ddn`, `400 VST x 25x = 10,000 VST`, `REAL_TRADING=false`) is already actively running (`ws_updates=33`, `cache=302,724/440,243`, `2` open positions, `5` open orders), so a second duplicate process was intentionally not launched to prevent port `:5555` and exchange order conflicts.
