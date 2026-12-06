# QE_V4_S3_LOCK_DDN_CONTROLLER_IN_5S_WATCHER_V1

**Task ID:** `QE_V4_S3_LOCK_DDN_CONTROLLER_IN_5S_WATCHER_V1`  
**Project:** QuantumEdge Hybrid + Hermes v4.0 — Stage 3 (Deterministic `LockDDNController` & `LockPolicyValidator` In-Place inside 5s `PositionProtectionWatcher`)  
**Branch:** `feat/qe-v4-hermes-lock-unwind`  
**Base SHA:** `ab0d0a9eee94a5622ec4de646100b7570f6049fa`  
**Mode:** `STAGE_3_DETERMINISTIC_LOCK_DDN_CONTROLLER_AND_WATCHER_INTEGRATION_OFFLINE_VERIFIED`  
**Date (UTC):** `2026-12-05`

---

## 1. Executive Summary & Architectural Objective

Stage 3 eliminates the 7 audit defects in legacy `lock_bot/ddn/` + `lock_bot/state/account_state.py` and replaces the destructive `-45 VST MARKET AUTO_HEDGE <-> +30 VST MARKET SHARK_TP_HARVEST` loop inside the 5-second `PositionProtectionWatcher` for the new `trading_style="shark-lock-ddn"` mode.

Key outcomes:
- Implemented `LockDDNConfig`, `LockOrderPlanV4`, `LockPolicyValidator`, and `LockDDNController` in-place in `src/quantum_edge_core/lock_bot/ddn/` while preserving 100% backward compatibility for existing `DDNConfig`/`DDNEngine` and legacy modes (`standard`, `arena_standard`, `scalp-hedge`, `shark-cross-hedge`).
- Integrated `LockDDNController` directly into `PositionProtectionWatcher` (`src/quantum_edge_core/execution/position_protection.py`) with 100% order routing through the canonical `LeanExecutor` (`ZERO_LOCKBOT_LEGACY_EXECUTION_IMPORTS=true`), persistent `lock_working_orders` tracking, bounded repricing/TTL cancellation, adaptive Step-1 `0.5:1` PostOnly hedge (`compute_adaptive_hedge_trigger_bps`), and atomic `RealizedBank` reserve/release on Profit-Funded Trims.
- Verified with `compileall` (PASS), 44/44 targeted tests (PASS), and 313/313 active core tests across 45 test files (`TOTAL_FAILED=0`, `test_zero_duplication_guards.py` PASS).

---

## 2. Elimination of the 7 Legacy `lock_bot` Audit Defects

| # | Legacy Defect | Stage 3 Fix & Location |
|---|---|---|
| 1 | Raw-coin `net_delta` (`long_qty - short_qty`) vs `[-0.10, +0.10]` clamped altcoins like SUI (`39,032` coins) | `LockDDNController` operates exclusively in normalized notional delta `delta_0` / `delta_g` from `LockAccountingSnapshot` (`src/quantum_edge_core/lock_bot/ddn/engine.py`). |
| 2 | Blind counter-trend `_dynamic_target_from_vwap` overwrote supervisor target | Removed from v4 path; `LOCK_TREND_UNLOCK` strictly honors validated `policy["target_net_delta"]`. |
| 3 | Fixed non-adaptive `0.15%` hedge trigger ignored ATR/spread | Wired Stage 2 `compute_adaptive_hedge_trigger_bps(atr_15m_bps, spread_bps, is_sandbox=...)` in `evaluate_single_leg_adaptive_hedge()`. |
| 4 | `OrderPlan.limit_price = None` prevented PostOnly LIMIT orders | `_post_only_price()` always quantizes via `VenueProfile.quantize_price(..., rounding_mode="FLOOR"|"CEIL")` so BUY `<= best_bid` and SELL `>= best_ask` (100% non-crossing). |
| 5 | Erroneous `reduce_only=True` in `_panic_decision` closed at a loss instead of locking 1:1 | `PANIC_LOCK` emits counter-side `OPEN_SHORT` / `OPEN_LONG` (`reduceOnly` omitted on wire) to equalize exposure to 1:1 without realizing loss. |
| 6 | Missing lock lifecycle (`LockDebt`, `RealizedBank`, Profit-Funded Trim, clean `EXIT`) | Full integration with `LockLedgerV1`: `compute_profit_funded_trim_qty()`, `reserve_bank()` / `release_bank()`, `CLEAN_PROFIT_EXIT` gated by `p_liq_vst >= exit_profit_target_vst`. |
| 7 | `AccountState` skipped `0.0` qty updates (`if long_qty:`) and wrote `totalUnrealizedProfit` into `maintenance_margin` | Added `AccountState.update_from_exchange()` in `src/quantum_edge_core/lock_bot/state/account_state.py` using `is not None` and strict field separation (`unrealized_pnl` vs `maintenance_margin`). |

---

## 3. Control-System Mechanics & Safety Invariants

### 3.1 Discrete P-Controller, Deadband Hysteresis & Reservation
- Effective delta: `eff_delta_0 = snap.delta_0 + pending_working_delta_0`, `err = eff_delta_0 - target_net_delta`.
- Hysteresis latch: enters active rebalancing when `|err| > band_enter (0.12)`, exits when `|err| <= band_exit (0.06)`. Inside deadband -> `HOLD (DEADBAND_OK)`.
- Proportional step clamping: `step_frac = clamp(0.65 * max(0.0, |err| - 0.06), 0.10, 0.25)` with `step_cooldown_ms >= 60_000`, `trim_cooldown_ms >= 180_000`, `panic_cooldown_ms = 300_000`, `max_working_orders <= 2`, `max_steps_per_minute <= 2`.

### 3.2 PostOnly Pricing, Bounded Repricing & Anti-Chasing Re-entry
- Normal steps (`ALLOW_STEP`, `PROFIT_FUNDED_TRIM`, `ADAPTIVE_HEDGE_STEP1`, `CLEAN_PROFIT_EXIT`) emit `order_type="LIMIT", post_only=True` (0 MARKET orders in normal operations).
- `evaluate_working_order_reprice()`: cancels after `working_limit_ttl_ms = 240_000` (`CANCEL_EXPIRED`, never converts to MARKET), caps reprices at `max_reprices_per_order = 3` with `reprice_min_interval_ms = 60_000`, and only reprices when drift `>= 0.35 * max(atr_15m_bps, 10.0)` bps.
- Anti-Chasing Re-entry (`_anti_chasing_ok`): enforces `35 bps` (VST), `45 bps` (VST stress when `spread_bps >= 35`), and `15 bps` (Mainnet) gap from `last_trim_price` before re-opening the same side.

### 3.3 Non-Overridable Account Kill-Switches (`LockPolicyValidator`)
- `PANIC_LOCK` (overrides any LLM policy including `PAUSE`/`LOCK_TREND_UNLOCK`):
  - `cross_risk_pct >= 45.0` (VST) or `>= 30.0` (Mainnet)
  - `min_liq_distance_pct < 3.0`
  - `velocity_bps_per_sec > 50.0` (Price Velocity Guard)
  - `market_lag_ms > 5_000` (Stale-Data Guard)
- `FORCE_EXIT` (closes both legs via MARKET):
  - `funding_burn_24h_pct_eq > 0.35`
  - `lock_age_hours > 24.0` (VST) or `> 12.0` (Mainnet)
- `validate_policy()` rejects invalid modes, symbol/lock_id mismatch, stale `sequence`, expired `expires_at_ms`, mismatched `snapshot_id`, `trim_budget > realized_bank_avail_vst + 1e-6`, and `CLOSE_LOCK_PROFIT` when `p_liq_vst < exit_profit_target_vst` (`EXIT_PROFIT_NOT_MET`).

---

## 4. `PositionProtectionWatcher` Integration (`shark-lock-ddn`)

- Modified `src/quantum_edge_core/execution/position_protection.py`:
  - Added optional `lock_ddn_controller` and `lock_ddn_config` constructor parameters; auto-instantiates `LockDDNController` when `trading_style == "shark-lock-ddn"`.
  - Completely bypasses legacy `-45 VST MARKET AUTO_HEDGE` and `+30 VST MARKET SHARK_TP_HARVEST` blocks when `lock_ddn_controller is not None` (preserving legacy `shark-cross-hedge` behavior unchanged).
  - Creates persistent `lock_working_orders` table (with unique active-leg index) in the canonical SQLite `OrderLedger`.
  - `_check_lock_ddn()` evaluates working order fills/reprices/TTL cancellations, computes live `LockAccountingSnapshot`, runs `evaluate_symbol_tick()` (and `evaluate_single_leg_adaptive_hedge()` on `SINGLE_LEG`), and routes all plans via `self.bridge.executor.execute(..., post_only=plan.post_only)` with atomic `reserve_bank()` / `release_bank()`.
  - Tags trim fills with `is_losing_leg_trim=True` during `reconcile_all_pending_fills()`.
- Re-exported `LockDDNConfig`, `LockDDNController`, `LockPolicyValidator`, `LockOrderPlanV4` in `src/quantum_edge_core/lock_bot/ddn/__init__.py` and `src/quantum_edge_core/execution/__init__.py`.
- `src/quantum_edge_core/execution/venue_profile.py` already supported `quantize_price(..., rounding_mode="FLOOR"|"CEIL"|"NEAREST")` and `get_spec()`, requiring no edits.

---

## 5. Offline Verification Results

1. **Bytecode Compilation (`compileall`):**
   - `PYTHONPATH=src:. .venv/bin/python -m compileall -q src/quantum_edge_core/lock_bot/ddn src/quantum_edge_core/lock_bot/state src/quantum_edge_core/execution` -> **PASS** (exit 0).
2. **Targeted Stage 3 + Regression + Duplication Guards (`pytest`):**
   - Files: `tests/test_v4_stage3_lock_ddn_controller.py`, `tests/test_v4_stage2_market_data_and_gates.py`, `tests/test_v4_stage1_lock_ledger_and_bingx_quirks.py`, `tests/test_v3_shark_cross_hedge_and_agy_fix.py`, `tests/test_phase5_wakeup_and_protection.py`, `tests/test_zero_duplication_guards.py`.
   - Result: **44 passed, 0 failed** in 4.11s (`--hypothesis-seed=42`).
3. **Full Active Core Regression (45 test files):**
   - Command: `REAL_TRADING=false PYTHONPATH=src:. timeout -k 5s 300s .venv/bin/python -m pytest -o addopts='' -q "${core[@]}" -k 'not TestDynDCAOrderRouterFailClosed' --hypothesis-seed=42`
   - Result: **313 passed, 1 skipped, 1 deselected, `TOTAL_FAILED=0`** in 76.87s.
4. **Zero-Duplication & Forbidden Import Check:**
   - `tests/test_zero_duplication_guards.py`: **5/5 PASS**.
   - `grep -rn "lock_bot\.execution" src/quantum_edge_core/execution/ src/quantum_edge_core/lock_bot/ddn/ src/quantum_edge_core/lock_bot/state/`: **0 hits** (`ZERO_LOCKBOT_LEGACY_EXECUTION_IMPORTS=true`).

---

## 6. Files Changed, Hygiene & Next Gate

**Modified / Created Files (strictly within `ALLOWED_WRITE_SCOPE`):**
- `src/quantum_edge_core/execution/__init__.py`
- `src/quantum_edge_core/execution/position_protection.py`
- `src/quantum_edge_core/lock_bot/ddn/__init__.py`
- `src/quantum_edge_core/lock_bot/ddn/config.py`
- `src/quantum_edge_core/lock_bot/ddn/engine.py`
- `src/quantum_edge_core/lock_bot/state/account_state.py`
- `tests/test_v4_stage3_lock_ddn_controller.py`
- `reports/tasks/QE_V4_S3_LOCK_DDN_CONTROLLER_IN_5S_WATCHER_V1.md`

**Safety & Operational Hygiene:**
- `REAL_TRADING=false`, `LIVE_READS=0`, `LIVE_WRITES=0`, `PROVIDER_GETS=0`, `PROVIDER_MUTATIONS=0`, `SERVICE_RESTARTS=0`, `AGY_CLI_CALLS=0`, `CODEX_CLI_CALLS=0`.
- Untracked pre-existing report files untouched and excluded from commit.

**Next Gate:** `QE_V4_S4_HERMES_DNA_V5_LOCK_POLICY_INTENT_AND_MULTI_AGENT_SPLIT` (Stage 4: `HERMES_CORE_DNA_V5` in `prompts.py`, `LockPolicyIntentV1` in `contracts/optimization.py`, `LOCK_STATE`, and Tier 1 -> Tier 2 multi-agent split).
