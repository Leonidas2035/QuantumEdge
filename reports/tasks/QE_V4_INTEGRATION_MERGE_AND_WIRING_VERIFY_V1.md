# QuantumEdge v4 integrated release

## 1. Provenance and safety

TASK=QE_V4_INTEGRATION_MERGE_AND_WIRING_VERIFY_V1
TARGET_BRANCH=feat/qe-v4-integrated-release
FINAL_VERDICT=PASS
COMPILEALL_STATUS=PASS
ZERO_DUPLICATION_GUARDS_PASS=PASS
TOTAL_FAILED=0
FULL_ACTIVE_PYTEST=370 passed, 2 skipped, 2 deselected
WAVE1_SHA=a3b785ed7b919b0ba9f2a7bed4eef53540dcdbf4
WAVE23_SHA=1571e60403793797365baec4c5b16cec802163cc
REAL_TRADING=false
LIVE_READS=0
LIVE_WRITES=0
PROVIDER_GETS=0
PROVIDER_MUTATIONS=0
SERVICE_RESTARTS=0

Created the release branch from the Wave1 tip and merged Wave23 with --no-ff. The Wave23 history includes Wave2 base 44762a291c2fa8bd765775e98f6f2b9e0f98c144. No installation, live exchange request, external HTTP request, model invocation, service restart or main-branch publication occurred. Git push and requested report upload are delivery operations.

## 2. Conflict resolution

Conflicts were confined to forecasting/pipeline.py and model_router/reasoning_router.py. The final pipeline is based on the Wave23 implementation, preserving its complete causal feature builder, trained-state HMM use, chronological purged warm ACI calibration, last-raw-quantile tracking and ForecastModelCache. Only the retired ShadowTSFMChallenger class, parameters, calls and result fields were removed. An initial conflict-resolution candidate omitted feature methods; the combined tests caught this and it was replaced before committing.

The router retains Wave2 weights, exposure/debt features, HTF/orderflow conflict and spread-to-ATR normalization. The obsolete TSFM disagreement contribution is absent. Wave1's optional legacy contract fields remain compatible. The orchestrator auto-merge preserves Wave1 TSFM cleanup and Wave23 four-state risk/HTF changes. No TSFM runtime module was resurrected.

## 3. Runner and deployment wiring

run_vst_session.py defaults to BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, BNBUSDT, LINKUSDT and AAVEUSDT and uses /dev/shm/quantumedge. Its HubSnapshotBridge uses the SHM store and the SHM-first constructor default; the socket endpoint remains available for compatibility.

Added optional CLI pair-capital-budget-vst, risk-per-trade-r-pct, max-effective-leverage-per-pair and max-pair-loss-vst. The first three are passed to the existing RiskConfig, and the loss cap to LockDDNConfig. The controller is explicitly configured with blind single-leg autohedging disabled and autonomous profit trim enabled. The runner keeps the legacy optional budget default for compatibility; production service configuration opts into the new caps.

Repository systemd units now share the seven-pair universe and canonical SHM path. The soak command explicitly uses pair budget 1000 VST, risk fraction .02, effective leverage cap 4, pair loss cap 50 VST, and capacity for fourteen legs. REAL_TRADING=false and BINGX_VST remain explicit. These are repository unit files only: installed user units and running services are unchanged. This task does not start the soak.

## 4. Verification

Compileall src/ tools/: PASS. systemd-analyze --user verify on the three repository units: PASS (exit 0). The dedicated integration test parses the actual systemd ExecStart through the real runner parser and checks canonical symbols, SHM, budgets and sandbox lock; it also verifies the retained Wave2 forecast API. Independent forecast/router/CV/scenario subset: 20 passed.

Final combined offline suite: **370 passed, 2 skipped, 2 deselected, 7 warnings in 105.18 seconds**. Zero failures and zero collection errors. Patterns cover test_phase*, test_qe*, test_v3_*, test_v4_*, analytics, lean, BingX, full-context and zero-duplication guards plus liqmap/orderflow/composite tool suites. Existing exclusions: TestDynDCAOrderRouterFailClosed and test_delta_bps_uniform_error_bound_hypothesis. Legacy ai_scalper_bot is outside the active patterns. REAL_TRADING=false, PYTHONPATH=src:., Hypothesis seed 42, no pytest-asyncio marker introduced.

## 5. Worktree cleanup and publication

Before cleanup, Wave2 and Wave3 worktrees were verified clean and their branch tips recorded. Removal uses git worktree remove without --force or git clean, after the merge is committed and both source histories are reachable from the release branch. Source branches are retained. Pre-existing untracked reports in the primary checkout are neither staged nor deleted.

Merge commit: 8e4bc16. Both source SHAs were verified as ancestors of the merge commit. Both clean temporary worktrees were removed successfully without force; git worktree list now contains only the primary checkout. Source branches remain available. The release is published only to origin/feat/qe-v4-integrated-release; pre-existing untracked reports remain in place.

## 6. Deployment boundary

This release is offline verified. Runtime order fills, live seven-pair feed health, 48h profitability, REST quotas and systemd recovery are not certified by a mocked regression. A separately authorized rollout must install the updated units and run the soak. SHM provenance/cross-venue protections, optional R-risk caps, single-writer execution, watcher shutdown, lock reservation and kill-switch invariants remain in the merged code.
