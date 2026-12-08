# Shark 7-pair hotfix and 15-minute VST canary

TASK=QE_V4_HOTFIX_SHARK_7PAIR_GATE_AND_CANARY15M_TERRA
FINAL_VERDICT=PARTIAL
BASE_SHA=d64d5ceebdf9fc37587fae39799766f80f86964d
HOTFIX_SHA=85766e0
REAL_TRADING=false
AGY_CLI_CALLS=0
SERVICE_RESTARTS=0

The VST shark gate accepts nonempty subsets of the canonical seven symbols, plus legacy SUI, and permits up to max(6, 2 × symbol count) legs. The systemd command's seven pairs, fourteen legs and R-limit arguments pass the real startup validation. Unsupported/empty universes and excess leg counts are rejected. RiskConfig, LeanExecutor and OrderThesisFSMStore had no additional fixed six-leg cap. Warm-start errors are logged by the warm-start module with provider code/message when available; the historical AAVE error cannot be identified further because its original message was not logged. Running services were not restarted.

Offline verification: compileall PASS; targeted pytest 20 passed, one Hypothesis warning; zero-duplication guards PASS. Hotfix committed and pushed on the authorized integration branch.

The first launch was stopped immediately after its header showed the default escalation model gemini-4-neon, contrary to the Terra-only requirement. Independent status thereafter showed sandbox FLAT. The completed launch explicitly selected gpt-6.1-terra for both tier-2 model options. No AGY transport was used. Both attempts started from sandbox FLAT. The completed session used seven pairs, including XRP, as authorized by the FLAT branch of the task.

Canary session /dev/shm/quantumedge/qe_hotfix_canary_V4np0P: 900 seconds configured, 5 cycles, exit code 0, no traceback. Watcher attempts/runs/errors: 174/174/0; reconciliation errors 0. All 5 decisions HOLD (2 CONFLICTING_HTF_REGIME, 3 NO_LIQ_ASYMMETRY), execution SKIPPED_HOLD; orders, closed_trades, order_thesis_fsm and lock_working_orders each 0 rows. No live order fill or order management path was exercised.

Usage groups (stage / transport / model / effort / status / count / mean latency ms / cache read tokens / IECU):
- stage1_screen / local_llamacpp / qwen3.5-4b-q4_k_m / low / error / 5 / 26.08 / NULL / 0; local HTTP 400 on all five attempts.
- stage1_screen / codex_direct / gpt-6.1-terra / low / ok / 2 / 6052.18 / 0 / 63324.
- stage2_drill / codex_direct / gpt-6.1-terra / medium / ok / 2 / 9088.03 / 0 / 77265.

UsageLedger contains 2 distinct prefix hashes, not one. Last reported REST call count: 193; this is runner telemetry and does not include the separate pre/post status checks. Console EV values ranged from -56.6 to +55.6 bps, with no +140 bps value observed; correctness of every scenario EV was not independently proven. Post-run BingX VST status reported zero open positions and zero open orders; equity 261593.7039 VST, unchanged from initial status.

Verdict PARTIAL: execution and cleanup completed, but local Stage 1 failed 5/5 requests, prefix hash changed, and no order path was exercised. Do not infer 48-hour soak readiness from this canary. Investigate local llama HTTP 400 and prefix drift before the next gate. Runtime report: reports/soak_48h/qe_v4_canary15m_terra.md.
