# Wave 3 — execution, deterministic lock control and observability

## 1. Scope and safety

TASK=QE_V4_WAVE3_4STATE_ORDER_MODEL_LOCK_DDN_AND_OBSERVABILITY
BASE_SHA=44762a291c2fa8bd765775e98f6f2b9e0f98c144
TARGET_BRANCH=feat/qe-v4-wave3-order-model-lock-ddn-ops
FINAL_VERDICT=PASS
ZERO_DUPLICATION_GUARDS_PASS=PASS
COMPILEALL_STATUS=PASS
TOTAL_FAILED=0
WORKTREE=/home/layman/QuantumEdge-wave3
REAL_TRADING=false
LIVE_READS=0
LIVE_WRITES=0
PROVIDER_GETS=0
PROVIDER_MUTATIONS=0
SERVICE_RESTARTS=0
AGY_CLI_CALLS=0
CODEX_CLI_CALLS=0

Continued the existing uncommitted Wave 3 worktree from the specified Wave 2 base. All project writes, compileall and tests were performed inside this worktree. No source or runtime files in the primary checkout or Wave 2 worktree were edited. No live exchange, external HTTP, model call, package installation or service restart was performed. Requested report synchronization and Git publication are delivery operations.

## 2. Four-state risk, sizing and execution

The risk/order flow distinguishes CLEAN_ENTRY, ADVERSE_DECISION, ACTIVE_LOCK and LOCK_UNWIND. It removes the unconditional demo loss-close override, permits thesis-invalidated exits, and retains the loss-close rule for intact theses. An adverse decision without an attractive opposing hedge can also exit. HTF rejection applies in demo as well as normal modes.

Optional pair capital budgets cap effective leverage at four by default. R-sized notional is the minimum of capital times effective leverage, risk budget divided by stop plus round-trip costs, and configured notional cap. The 1,000 VST / 20 VST / 1% example yields 2,000 VST notional and 40 VST margin at 50x. Legacy sizing without a configured pair budget remains supported.

LeanExecutor honors explicit no_llm_loss_close=False, clamps demo entries when venue metadata is supplied, quantizes instrument quantities/prices, persists actual fill quantities/averages, and attaches exchange order IDs even to PENDING_LIMIT FSM records. The attachment method is implemented in the existing OrderThesisFSMStore inside order_ledger.py, without another execution class.

## 3. Adapter, watcher, LockDDN and ledger

BingX context reads reuse fresh SHM derivatives, avoid private fill downloads for flat symbols, cache watcher BBO for 2.5 seconds and cache leverage by instrument/position side. Status-cache locking surrounds only cache access, not network requests. Income symbols are normalized through compact symbols; defaults use the canonical seven pairs.

The watcher no longer returns before shared maintenance in DDN mode. TTL expiry, orphan protective-order cleanup, FSM/thesis reconciliation and single-leg BE-SL execute before DDN plans. Active two-leg locks are excluded from BE movement. Missing decision IDs in exchange-reconstructed FSM records no longer violate the reconciliation table constraint. DDN health preserves market-lag telemetry after the shared maintenance path.

Lock plans use no fixed TP, open-leg catastrophe SL at 12%, and a 60-second rejection cooldown per symbol/action; emergency operations retain their bypass. The watcher tracks two-leg-to-one-leg transitions, emits ORPHAN_HEDGE_DETECTED, resets the group to SINGLE_LEG and suppresses another automatic hedge for that orphan during the process lifetime. A profitable remaining single leg triggers shared BE protection immediately even below the ordinary profit threshold. DDN uses only cursor reconciliation, preventing a second legacy accounting path from duplicating closures.

Blind single-leg adaptive hedging defaults off, with explicit configuration/policy opt-in. Account panic switches stay active. Two-leg locks without a policy can autonomously reserve profit for loss trimming, respecting bank minimum, allocation, quarter-leg cap, maker cost, cooldowns and working-order reservations. Clean profit exit uses at least 10 VST. Pair loss caps produce FORCE_EXIT.

Fill accounting uses order-linked REALIZED_PNL income when available, distributed proportionally over the order's fills in the reconciliation batch; exact fill realizedPNL is the next choice, then known entry-price calculation. Ambiguous income without order attribution is not assigned speculatively. This batch attribution assumes a complete set of partial fills for an order; a future exchange integration audit should verify pagination completeness. FILL_OPEN updates AVWAP numerator/denominator in the same idempotent cashflow transaction, so replayed fills do not double count it.

## 4. Audit pack, TUI and acceptance matrix

Audit Markdown defaults to 250,000 bytes; --max-md-bytes 0 disables the limit. Exceeding an explicit limit produces an accurate error instead of silently discarding trades or missed opportunities. Routine STAGE1_FAST_HOLD runs can be compacted while retaining every decision ID and timestamp. The large-report regression verifies decisions at both ends remain present above 45 KB.

Both dashboards prefer /dev/shm/quantumedge with legacy read fallback. A cached background thread probes the three user services with individual 0.5-second subprocess timeouts; drawing does not block on systemctl. The local breaker is displayed as OK/CIRCUIT_OPEN from RAM session telemetry. The canonical pair matrix has BTC, ETH, SOL, XRP, BNB, LINK and AAVE.

The acceptance matrix now has 14 gates. The additional gates require canonical symbols plus one stable P0 prefix hash, and reconciled PnL within 0.01 VST of equity delta. P1 context-hash rotations are reported independently; they are not treated as P0 drift. Missing required observability fails the added gates. Synthetic dry fixtures explicitly supply all observations and remain identifiable as synthetic.

## 5. Offline validation

Interpreter: /home/layman/QuantumEdge/.venv/bin/python; workdir: /home/layman/QuantumEdge-wave3; REAL_TRADING=false; PYTHONPATH=src:.; Hypothesis seed 42.

Compileall src/ and tools/: PASS.
Targeted regression: 46 passed, one Hypothesis collection warning, 3.88 seconds. Includes Wave 3 behavioral tests, Stage 3, audit pack, execution core, protection and zero-duplication guards.

Full active regression: **326 passed, 1 skipped, 2 deselected, 7 warnings in 90.68 seconds**. TOTAL_FAILED=0. Patterns: test_phase*, test_qe0*, test_qe1*, test_v3_*, test_v4_*, test_lean_*, test_bingx_*, test_full_context_* and zero-duplication guards. Exclusions: TestDynDCAOrderRouterFailClosed and test_delta_bps_uniform_error_bound_hypothesis. Legacy ai_scalper_bot is outside these active patterns. The latest focused Wave 3 run also passes 8 tests after the final shared maintenance assertions.

Compatibility tests for obsolete SUI examples now specify their allowed symbol explicitly; tests requiring historical automatic hedging opt in. The old demo HTF-bypass expectation is replaced by rejection. The acceptance test expects 14 gates. Isolated worktree launcher tests execute a temporary copy of the identical launcher with the shared test interpreter, preserving production launcher files and avoiding a second environment.

## 6. Delivery and limits

All changes are confined to the task allowlist in the isolated worktree. No new exchange adapter, executor or risk-guard class was introduced. The primary checkout's pending Wave 1C work and the Wave 2 checkout are left untouched. This is offline certification, not deployment or authorization to start a soak. Market availability, actual exchange fills, and recovery under service restarts require a separate authorized runtime probe. No 48h trading session was started.
