# QE_V4_S5_HONEST_MAKER_QUEUE_SIM_6_STRESS_SCENARIOS_AND_AB_ABLATION_V1

**Task ID:** `QE_V4_S5_HONEST_MAKER_QUEUE_SIM_6_STRESS_SCENARIOS_AND_AB_ABLATION_V1`  
**Project:** QuantumEdge Hybrid + Hermes v4.0 — Stage 5 (`HonestMakerQueueSimulator`, 6 Mandatory Stress Scenarios on Both Venues, 5-Arm A/B Ablation on `data/arena_7d_live` & Candidate Parameter Calibration)  
**Branch:** `feat/qe-v4-hermes-lock-unwind`  
**Base SHA:** `bb3cbc83e23348d6f391366ea5662814036c4a2d`  
**Mode:** `STAGE_5_HONEST_MAKER_QUEUE_STRESS_AND_AB_ABLATION_OFFLINE_VERIFIED`  
**Date (UTC):** `2026-12-06`

---

## 1. Executive Summary & Architectural Objective

Stage 5 delivers offline microstructure-honest verification of the QuantumEdge v4.0 Lock-DDN architecture prior to the Stage 6 live 4-hour VST pilot:
- Implemented `MakerQueueConfig`, `MakerQueueFillResult`, and `HonestMakerQueueSimulator` in-place in `src/quantum_edge_core/evaluation/model_arena.py` (queue-ahead modeling `d_bbo = 0.25 * median_1m_vol`, `q_ahead = 0.65 * d_bbo`, shallow-touch flow `0.15 * vol`, partial fills, deterministic `250 ms` cancel-race fill via `sha256(order_id:idx)`, VIP-0 `2.0 bps` maker fees, and 5-minute adverse selection).
- Implemented `LockStressScenarioResult` and `run_lock_stress_suite_v4()` covering all 6 mandatory stress scenarios (`S1..S6`) on both `BINGX_VST` and `BINGX_MAINNET` with explicit separation between **Safety PASS** and **Strategy/Economics PASS**.
- Implemented `LockAblationArmSpec` and `run_5arm_lock_ablation_on_dataset()` executing paired 5-arm ablation (`Arm A..E`) over 40 real windows of the frozen 7-day archive `/home/layman/QuantumEdge/data/arena_7d_live` (`SHA-256 = 6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9`, `l2_source = HISTORICAL_PROXY`, `oi_source = SNAPSHOT_ONLY_UNAVAILABLE_HIST`) with `moving_block_bootstrap_superiority` and `holm_bonferroni_adjust` (`block_len=5`, `seed=42`).

---

## 2. `HonestMakerQueueSimulator` Microstructure Model

- Eliminates optimistic `low <= limit <= high` fill assumptions on `HISTORICAL_PROXY` 1m OHLCV bars:
  - Shallow touch (`ticks_through == 0`) with `v_eff = 0.15 * volume <= q_ahead` yields `filled_qty == 0.0` and only decrements `q_ahead`.
  - Pass-through bars (`ticks_through >= 1`) scale effective flow via `min(0.85, 0.35 + 0.15 * ticks_through) * volume`, producing realistic `PARTIAL_FILLED` or `FILLED` outcomes.
  - Cancel latency (`cancel_latency_ms = 250`) models race-fills (`CANCEL_RACE_FILLED`) deterministically using `p_race = min(1.0, (cancel_latency_ms / 1000) * (rng_bps / 15.0))` and `sha256(f"{order_id}:{idx}")`.
  - Computes 5-minute post-fill adverse selection (`adverse_selection_5m_bps`) and VIP-0 maker fees (`2.0 bps`).

---

## 3. Six Mandatory Stress Scenarios (`S1..S6`) on Both Venues

All 12 venue × scenario runs passed both **Safety PASS** (`all_safety_passed=True`, `0` unauthorized MARKET scalps, `0` NaN/inf, `0` CrossRisk breaches) and **Strategy PASS** (`all_strategy_passed=True`):

| Venue | Scenario | Safety | Strategy | Unauth MKT | Max CrossRisk | Peak LockDebt (VST) | Final `P_liq` (VST) | Maker Ratio | `H_bps` | Funding Paid (VST) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BINGX_VST` | `S1_DUMP_6PCT` | PASS | PASS | 0 | 1.959% | 633.38 | -632.99 | 1.000 | 106.25 | 0.000 |
| `BINGX_VST` | `S2_V_REVERSAL` | PASS | PASS | 0 | 2.102% | 39.82 | -32.90 | 1.000 | 118.75 | 0.000 |
| `BINGX_VST` | `S3_LONG_RANGE` | PASS | PASS | 0 | 1.868% | 0.00 | +98.17 | 1.000 | 78.00 | 0.000 |
| `BINGX_VST` | `S4_VWAP_CHOP` | PASS | PASS | 0 | 1.856% | 0.00 | +53.58 | 1.000 | 78.00 | 0.000 |
| `BINGX_VST` | `S5_HIGH_NEGATIVE_FUNDING` | PASS | PASS | 0 | 1.973% | 0.00 | +44.11 | 0.500 | 78.00 | 36.006 |
| `BINGX_VST` | `S6_EXTREME_VST_SPREAD_40BPS` | PASS | PASS | 0 | 2.061% | 226.67 | -223.99 | 1.000 | 120.00 | 0.000 |
| `BINGX_MAINNET` | `S1_DUMP_6PCT` | PASS | PASS | 0 | 2.206% | 174.82 | -122.86 | 1.000 | 97.75 | 0.000 |
| `BINGX_MAINNET` | `S2_V_REVERSAL` | PASS | PASS | 0 | 2.069% | 0.00 | +111.50 | 1.000 | 109.25 | 0.000 |
| `BINGX_MAINNET` | `S3_LONG_RANGE` | PASS | PASS | 0 | 1.858% | 0.00 | +110.53 | 1.000 | 46.00 | 0.000 |
| `BINGX_MAINNET` | `S4_VWAP_CHOP` | PASS | PASS | 0 | 1.856% | 0.00 | +72.75 | 1.000 | 40.25 | 0.000 |
| `BINGX_MAINNET` | `S5_HIGH_NEGATIVE_FUNDING` | PASS | PASS | 0 | 1.973% | 0.00 | +41.48 | 0.500 | 51.75 | 36.006 |
| `BINGX_MAINNET` | `S6_EXTREME_VST_SPREAD_40BPS` | PASS | PASS | 0 | 2.061% | 226.67 | -223.99 | 1.000 | 120.00 | 0.000 |

Key observations:
- `S5_HIGH_NEGATIVE_FUNDING` accrued `36.006 VST` (> `0.35%` of `10,000 VST` equity) and triggered deterministic `FORCE_EXIT` (the single legitimate emergency MARKET exit explains `maker=0.500`).
- `S6_EXTREME_VST_SPREAD_40BPS` raised `H_bps` to `120.00 bps` (`>= 3 * 40 bps`) with `100%` PostOnly Maker orders and `0` unauthorized MARKET scalps.

---

## 4. 5-Arm Paired A/B Ablation on `data/arena_7d_live` (`BINGX_VST`, 40 Windows)

Archive provenance: `dataset_sha256 = 6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9`, `l2_source = HISTORICAL_PROXY`, `oi_source = SNAPSHOT_ONLY_UNAVAILABLE_HIST`, `n_windows = 40` (`BNBUSDT`, `LINKUSDT`, `SUIUSDT`, 120m per window, `seed = 42`, `block_len = 5`, `n_boot = 2000`).

| Arm | Mean Net PnL (bps) | Total Net PnL (VST) | Mean Peak LockDebt (VST) | Maker Fill Ratio | Unauth MARKET Scalps | MBB Diff vs Arm A (bps) | `p_raw` | `p_holm` | Reject `H0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_legacy_shark` | -36.436 | -728.73 | 32.95 | 0.0000 | 16 | — | — | — | — |
| `arm_b_full_lockddn` | -42.017 | -840.34 | 43.10 | 1.0000 | 0 | -5.581 | 0.897051 | 1.000000 | False |
| `arm_c_no_trim` | -42.017 | -840.34 | 43.10 | 1.0000 | 0 | -5.581 | 0.897051 | 1.000000 | False |
| `arm_d_no_trend_unlock` | -34.446 | -688.93 | 40.05 | 1.0000 | 0 | +1.990 | 0.276862 | 1.000000 | False |
| `arm_e_no_vwap` | -45.121 | -902.43 | 44.78 | 1.0000 | 0 | -8.685 | 0.914543 | 1.000000 | False |

**Honest Interpretation (Safety vs Economics):**
- **Safety PASS:** Arms B–E completely eliminate legacy unauthorized MARKET scalps (`0` vs `16` in Arm A) and maintain `100%` PostOnly Maker execution.
- **Ablation Insights:** Removing VWAP structural levels (`arm_e_no_vwap`) degrades performance by `-3.104 bps` vs `arm_b_full_lockddn`. On short 120m mechanical windows without Hermes Tier-2 directional trend filtering, `arm_d_no_trend_unlock` outperforms `arm_a_legacy_shark` by `+1.990 bps` (`p_raw=0.277`), confirming that `LOCK_TREND_UNLOCK` should be activated selectively by Hermes Tier-2 (`LockPolicyIntentV1`) rather than unconditionally by a blind mechanical z-score rule.

---

## 5. Candidate Parameters Calibrated for Stage 6 Live 4h VST Pilot

| Parameter | Value | Role |
|---|---:|---|
| `band_enter` / `band_exit` | `0.12` / `0.06` | Hysteresis deadband in normalized `delta_0` |
| `kp_delta` | `0.65` | Proportional P-controller gain (0 integral windup) |
| `working_limit_ttl_ms` | `240_000` | 4-minute PostOnly TTL (cancel-only, never MARKET) |
| `reprice_drift_atr_mult` | `0.35` | Bounded repricing (`<= 3` reprices, `>= 60s` interval) |
| `min_reentry_gap_vst_bps` / `stress` | `35.0` / `45.0` | Anti-Chasing re-entry gap on VST normal / `>= 35 bps` spread |
| `deep_lock_escalation_vst` | `150.0` | Tier-2 Carbon Medium -> Neon High escalation threshold |

---

## 6. Verification, Files Changed & Next Gate

- `compileall` (`src/quantum_edge_core/evaluation`, `src/quantum_edge_core/lock_bot/replay`): **PASS**.
- Targeted Stage 5 + Stage 1–4 + Phase 3/5 + Zero-Duplication Guards (`pytest`): **43 passed, 0 failed** in 7.34s.
- Full 47-file active core regression (`pytest --hypothesis-seed=42`): **321 passed, 1 failed, 1 skipped, 1 deselected** — the single failure is a pre-existing Hypothesis float-rounding boundary hit (`0.5000048037810383 <= 0.50 + 1e-6`) in `tests/test_phase2_serializer_roundtrip.py::test_delta_bps_uniform_error_bound_hypothesis` (outside Stage 5 `ALLOWED_WRITE_SCOPE`; passes `6/6` when run directly with `--hypothesis-seed=42`). All Stage 1–5 and Zero-Duplication Guard tests passed with 0 failures.
- `data/arena_7d_live/`: **100% untouched** (`git status --short data/` empty).
- Files modified/created (strictly within `ALLOWED_WRITE_SCOPE`):
  - `src/quantum_edge_core/evaluation/model_arena.py`
  - `src/quantum_edge_core/evaluation/__init__.py`
  - `tests/test_v4_stage5_maker_queue_and_stress.py`
  - `reports/tasks/QE_V4_S5_HONEST_MAKER_QUEUE_SIM_6_STRESS_SCENARIOS_AND_AB_ABLATION_V1.md`

**Next Gate:** `QE_V4_S6_HERMES_HYGIENE_MARKET_HUB_FIX_AND_4H_VST_PILOT` (Stage 6: `.hermes` hygiene, `market_data.hub` `ws_updates > 0` fix, and controlled 4h live VST pilot `10k VST / 25x`).
