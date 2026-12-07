# QE_V4_WAVE2_FORECAST_SCENARIO_PREFIX_ROUTER — Wave 2 Engineering Report

- **Task ID**: `QE_V4_WAVE2_FORECAST_SCENARIO_PREFIX_ROUTER`
- **Project**: QuantumEdge Hybrid v4.0 — Wave 2 (`ForecastPipeline`, `ScenarioEngine v2`, Prefix/Thesis Memory & Resilient LLM Routing)
- **Host**: `ARTLINE-PC`
- **Isolated Worktree**: `/home/layman/QuantumEdge-wave2`
- **Main Repo (Untouched)**: `/home/layman/QuantumEdge` (`feat/qe-v4-wave1-hub-shm-gate-liqmap`)
- **Base Branch / Commit**: `feat/qe-12-4fix-hardening-and-systemd-v1` (`4a2eac1cd000384caa7ac067de02879862916e20`)
- **Target Branch**: `feat/qe-v4-wave2-forecast-prefix-router`
- **Execution Mode**: `WAVE_2_ISOLATED_WORKTREE_OFFLINE_VERIFIED` (`0` live exchange calls, `0` external HTTP calls, `0` live LLM/AGY/Codex calls, `0` service restarts)

---

## 1. Root-Cause Audit Summary (11-Module Code Review & 10h Soak Forensics)

Forensic analysis of the 10-hour live soak (`qe12_soak48h`) and static audit across the Forecasting, Context Assembly, and Model Routing planes identified 7 structural defects resolved in Wave 2:

1. **Phantom Positive `EV` on Symmetric Random Walks (`scenario_engine.py`)**:
   - `ForecastPipeline` trained Triple-Barrier probabilities (`up_first` / `down_first`) against symmetric `1σ / 1σ` barriers, whereas `ScenarioEngine` multiplied those symmetric hit probabilities against asymmetric `TP / SL ≈ 2:1` (`1.8×ATR` vs `0.9×ATR`). On a pure zero-mean random walk (`p_up = 0.45, p_dn = 0.45`, `TP = 90 bps, SL = 45 bps`), `0.45 * 90 - 0.45 * 45 = +20.25 bps` manufactured fictitious gross edge instead of `0.0 bps`.
2. **Inverted `SHORT` `MFE/MAE` Excursions, Funding Sign Bug & Manual Probability Distortion (`scenario_engine.py`, `deterministic_orchestrator.py`)**:
   - `y_mfe_bps` measures upside excursion while `y_mae_bps` measures downside excursion, yet `ScenarioEngine.evaluate_from_bundle()` assigned `tp = mfe_75` and `sl = |mae_75|` to **both** `LONG` and `SHORT`. On a strong bullish distribution (`mfe = 150, mae = -30`), `SHORT` received a bogus `5:1` payoff ratio from upside price movement.
   - `funding_cost = max(0.0, funding_8h_bps) * (hold_hours / 8.0)` (plus `abs(funding_rate)` in `deterministic_orchestrator.py`) penalized `SHORT` for positive funding that `SHORT` actually receives as a rebate and erased negative funding.
   - Manual `adjusted()` shifts mutated calibrated probabilities, and `c_out` assumed taker-plus-half-spread exit on both `TP` and `SL` even for passive `LIMIT` take-profit fills.
3. **Cold `ACI-CQR` Intervals & Redundant Every-Cycle 12-Tree Retraining (`pipeline.py`)**:
   - `fit_from_ohlcv()` instantiated an empty `AdaptiveConformalCalibrator()`, leaving `len(aci.scores) < 20` on live cycles (uncalibrated `q10/q90` intervals) while retraining 12 LightGBM models every cycle on only 8 base OHLCV features without seeing `CausalHMM`, `RSI-14`, rolling `VWAP`, `BTC` leader returns, `CVD`, `imbalance`, `ΔOI`, or `funding_rate`.
4. **`ACTIVE` Thesis Leak in `ThesisMemoryStore` & Stateless Inter-Cycle Amnesia (`prefix_context_assembler.py`, `deterministic_orchestrator.py`)**:
   - `CLOSE_SHORT` / `CLOSE_LONG` inserted a new `CLOSED` row in `theses.sqlite3` without closing prior `ACTIVE` rows on `(symbol, side)`.
   - Hot-path `_finalize()` executed a dynamic `from tools.benchmark_count_tokens import estimate_gemini_sp_tokens` import per call, `StatelessStagePromptAssembler` duplicated prompt construction, and `reuse_session=False` lacked compact multi-cycle indicator trajectories and recent blocker memory in `P2`.
5. **Unbounded Cloud Stage-1 Fallback & Blocking `nvidia-smi` Subprocess (`local_llamacpp.py`, `deterministic_orchestrator.py`)**:
   - When local `llama-server` (`:8081`) went offline, 467/467 consecutive `ConnectError` attempts triggered 100% cloud Stage-1 fallback (`8.02M IECU`), while synchronous `subprocess.run(["nvidia-smi", ...])` ran inside `async def generate()`.
6. **55% Dead Weights in `ReasoningEffortRouter` (`reasoning_router.py`)**:
   - `tsfm_disagreement` (`0.15`), disabled `composite_signal` (`0.25`), and VST-saturated `liq_risk` (`0.15`) kept `complexity_score` pinned near `~0.18`, preventing Stage-2 deep-thinking escalation, while `MANAGE_OPEN_POSITION` escalated even at `open_positions_count == 0`.
7. **Transient `empty conversation id` Failures on Fresh AGY CLI Calls (`transport.py`)**:
   - Fresh (`--print` without `--resume`) calls had no short backoff retry on `failed to start conversation: backend returned an empty conversation id`.

---

## 2. Phase A — `ScenarioEngine v2` & `ForecastPipeline` Enhancements

### 2.1 `ScenarioEngine v2` (`src/quantum_edge_ml/forecasting/scenario_engine.py`)
- **Phantom-Free 7-Quantile Expected Return & Martingale Barrier Win Probability**:
  - Added `_quantile_expected_return_bps(return_quantiles_bps, direction)` using symmetric trapezoidal weights `W = (0.075, 0.10, 0.20, 0.25, 0.20, 0.10, 0.075)` (`sum = 1.000`) over `(q05, q10, q25, q50, q75, q90, q95)` (`x_i = q_i` for `LONG`, `x_i = -q_{1-i}` for `SHORT`). Any symmetric zero-mean distribution yields `mu_dir_bps == 0.0` identically.
  - Added Brownian drift barrier probability `_martingale_barrier_win_prob(mu_bps, sigma_bps, tp_bps, sl_bps)` satisfying `p_hit_tp * TP - (1 - p_hit_tp) * SL == 0.0` at `mu_bps == 0.0` for any `TP/SL` ratio.
- **Direction-Aware `MFE/MAE` Excursions**:
  - `LONG`: `tp_bps = max(mfe_75, 1.8 * atr, min_tp)`, `sl_bps = max(mae_75, 0.9 * atr, 20.0)`.
  - `SHORT`: `tp_bps = max(mae_75, 1.8 * atr, min_tp)`, `sl_bps = max(mfe_75, 0.9 * atr, 20.0)`.
- **Signed Funding & Passive Maker `TP` Exit**:
  - Signed funding cost: `signed_funding = +funding_8h_bps` for `LONG` and `-funding_8h_bps` for `SHORT` (also removed `abs(...)` in `DeterministicTradingOrchestrator.evaluate_symbol_scenario()`).
  - Weighted exit cost (`maker_tp_exit: bool = True` default): `c_out = p_tp_weight * maker + (1 - p_tp_weight) * (0.5 * spr + taker + slip)`, preserving `maker_tp_exit=False` backward compatibility.
  - Removed manual `adjusted()` probability distortion.

### 2.2 `ForecastPipeline` (`src/quantum_edge_ml/forecasting/pipeline.py`)
- **Chronological Purged `ACI-CQR` Warm-Up & Online Calibration**:
  - `fit_from_ohlcv()` reserves a chronological calibration tail `cal_n = min(40, valid_n // 4)` separated by purge gap `horizon_steps` when `valid_n >= 100`, fits `q10/q90` calibration trees on `[:valid_n - cal_n - horizon_steps]`, warms `AdaptiveConformalCalibrator` across the calibration tail (`len(aci.scores) == 39 >= 20` on cycle #1), and then fits the final `MultiHeadLGBMForecaster` on `[:valid_n]`.
  - Added `update_aci_online(y_true_bps, raw_q10_bps, raw_q90_bps) -> float` for closed-bar conformal updates.
- **Thread-Safe `ForecastModelCache`**:
  - Caches trained `ForecastPipeline` instances by `(symbol.upper(), horizon, horizon_steps)` with configurable `ttl_sec = 3600.0` (wired into `LocalForecastProvider`), cutting per-pair cycle latency from `1380.77 ms` (cold 12-tree fit) to `47.54 ms` (warm `predict_bundle()`).
- **19 Strictly Backward-Looking Causal Features (`FEATURE_NAMES`)**:
  - Expanded from 8 to 19 causal features: 8 base OHLCV features + normalized Wilder `rsi_14`, 20-bar rolling `dist_from_vwap_bps`, causal `hmm_p_up`, `hmm_p_down`, `hmm_entropy`, and optional exogenous columns (`btc_ret_3`, `btc_ret_12`, `imbalance_top10`, `cvd_ratio_60s`, `oi_delta_4h`, `funding_rate` with forward-only `ffill().fillna(0.0)` and `max_diff == 0.0` before future shocks).

---

## 3. Phase B — `ThesisMemoryStore` Fix, `PrefixContextAssembler` & `P2` Trajectory Memory

1. **Zero `ACTIVE` Thesis Leaks (`prefix_context_assembler.py`)**:
   - Added `ThesisMemoryStore.close_active_for_leg(symbol, side=None, *, new_state="CLOSED") -> int` and `:memory:` SQLite support.
   - `upsert_from_decision()` automatically closes all prior `ACTIVE` rows for `(symbol, side)` upon `CLOSE_LONG`/`CLOSE_SHORT`, `INVALIDATED`/`CLOSED`, or re-opening the same leg (`OPEN_LONG`/`OPEN_SHORT`), while leaving opposite scalp-hedge legs untouched.
2. **Hot-Path Token Estimator & Zero Prompt-Assembler Duplication**:
   - Replaced per-call dynamic import in `_finalize()` with module-level cached `_estimate_sp_tokens_cached()`.
   - Converted `StatelessStagePromptAssembler` in `deterministic_orchestrator.py` into a thin delegation wrapper around `PrefixContextAssembler` + `_NullThesisMemoryStore`.
3. **`RecentDecisionMemory` & `TRAJ_V1` Strictly in `P2` (7-Pair Prefix Budget Preserved)**:
   - Added thread-safe `RecentDecisionMemory(maxlen=5)` rendering compact `RECENT_CYCLES:` lines (`-9m BNBUSDT: HOLD (rsi=40.2, ev=+2.1bps, blocker=NEGATIVE_EV_NET)`) and `format_trajectory_v1_line()` (`TRAJ_V1|LINKUSDT|rsi15=40->51->60(+20)|cvd60=-0.20->+0.10->+0.42|oi4h=+0.2%->+1.4%`) strictly inside `P2`, wired into `DeterministicTradingOrchestrator.run_decision_cycle()`.
   - Measured 7-pair SentencePiece token budget:
     - **Stage-1 (7 pairs)**: `P0 = 5,310`, `P1 = 43` (`P0 + P1 = 5,353 <= 7,500`), `P2 = 3,456` (`< 3,500`).
     - **Stage-2 (7 pairs)**: `P0 = 5,310`, `P1 = 43` (`P0 + P1 = 5,353`), `P2 = 4,060`.
     - `p0_prefix_hash`, `p1_context_hash`, and combined `prefix_hash` remain 100% byte-identical across intra-hour cycles.

---

## 4. Phase C — Resilient Local/Cloud LLM Routing & Transport Hardening

1. **`LocalLlamaCppTransport` Circuit Breaker & Async Cached VRAM Probe (`local_llamacpp.py`)**:
   - Added 3-strike / 30s cooldown Circuit Breaker (`cb_failure_threshold=3`, `cb_cooldown_sec=30.0`, injectable `clock_fn`): opens after 3 consecutive connection/timeout/5xx failures, fast-fails with `RuntimeError("LOCAL_LLM_CIRCUIT_OPEN")` (0 network calls, 0 ledger writes while open), and probes in `HALF_OPEN` after 30s.
   - Replaced synchronous hot-path `nvidia-smi` calls with `check_vram_headroom_mib_async()` (`vram_cache_ttl_sec=30.0` + `asyncio.to_thread`).
   - Removed magic `req.timeout_sec != 90.0` branching in favor of explicit `local_stage1_timeout_sec: float = 12.0` from the orchestrator.
   - Added cloud Stage-1 quota protection in `DeterministicTradingOrchestrator`: `forbid_stage1_cloud_fallback: bool = False` and `stage1_cloud_fallback_min_interval_sec: float = 600.0` (throttles cloud fallback during local `:8081` outages to at most 1 call per 10 minutes, returning safe `HOLD` with `LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED`).
2. **`ReasoningEffortRouter` 100%-Live 5-Factor Calibration (`reasoning_router.py`)**:
   - Replaced dead weights with 5 live normalized factors (`sum = 1.00`): `regime_entropy (0.20)`, `vol_anomaly (0.20)`, `exposure_and_lock_debt (0.25)`, `htf_vs_orderflow_conflict (0.20)`, `spread_vs_atr_ratio (0.15)`.
   - Fixed `should_escalate_to_cloud()` to honor `has_underwater_position` (`LOCAL_UNDERWATER_POSITION_ALERT`) and `scalp_hedge_mode`, and to block phantom `MANAGE_OPEN_POSITION` escalations when `open_positions_count == 0` and `candidate_symbol` is empty (`NO_OPEN_POSITION_TO_MANAGE`).
3. **`AgyDirectCliTransport` Fresh Empty-Conversation-ID Retry (`transport.py`)**:
   - Added up to 2 short backoff retries (`empty_conv_id_backoff_sec = (1.5, 3.0)`, injectable `sleep_fn`) on fresh (non-`--resume`) requests failing with `empty conversation id` / `failed to start conversation`, recording each attempt in `UsageLedger` linked via `retry_of`.

---

## 5. Offline Verification Metrics (`compileall` & `pytest`)

- **Worktree Test Isolation Fix (`tests/conftest.py`)**:
  - Removed hardcoded `sys.path.insert(0, "/home/layman/QuantumEdge/src")` shadowing `ROOT / "src"`, ensuring git worktrees always test their own `src/` tree first.
- **Static Bytecode Compilation**:
  - `/home/layman/QuantumEdge/.venv/bin/python -m compileall -q src/ tools/ tests/test_v4_wave2_forecast_prefix_router.py` -> **PASS (`0` errors)**.
- **Targeted Wave 2 & Guard Suites**:
  - `tests/test_v4_wave2_forecast_prefix_router.py` (`7/7` passed)
  - `tests/test_phase6_forecast_and_router.py` (`10/10` passed)
  - `tests/test_phase4_prefix_cache.py` (`8/8` passed)
  - `tests/test_phase1_usage_ledger_and_transport.py` (`11/11` passed)
  - `tests/test_zero_duplication_guards.py` (`5/5` passed)
  - **Combined Targeted Run**: **`41 passed, 0 failed` (`10.87s`)**.
- **Full Active QuantumEdge Hybrid Regression Suite**:
  - `test_phase*.py`, `test_qe0*.py`, `test_qe1*.py`, `test_v3_*.py`, `test_v4_*.py`, `test_zero_duplication_guards.py`, `test_codex_direct_transport.py`, `test_lean_execution_core.py`, `test_scalp_hedge_profile.py`, `test_live_vst_fixes.py`, `test_analytics_enrichment.py`, `test_sync_report_to_gdrive.py` -> **`332 passed, 0 failed`**.

---

## 6. Worktree Isolation, Scope Compliance & Next Gate

- **Allowed Scope Compliance**: All modifications reside exclusively inside `/home/layman/QuantumEdge-wave2` within the authorized Wave 2 file list; `tsfm_shadow.py` was preserved untouched for Wave 1C.
- **Main Repository Integrity**: `/home/layman/QuantumEdge` (`feat/qe-v4-wave1-hub-shm-gate-liqmap` with uncommitted Wave 1 work) remained 100% untouched (`0` reads/writes/mutations).
- **Next Gate**: Ready for merge coordination and `WAVE_3_4STATE_ORDER_MODEL_LOCK_DDN_AND_OBSERVABILITY`.
