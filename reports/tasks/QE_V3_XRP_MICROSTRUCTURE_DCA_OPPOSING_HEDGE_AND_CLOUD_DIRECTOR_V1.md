# XRP microstructure DCA and cloud director

Status: **PARTIAL; execution blocked**. The requested same-side DCA additions are incompatible with the canonical executor: `LeanExecutor.execute` rejects same-side positions/orders and `OrderThesisFSMStore.open_thesis` rejects a second active side. Those files are outside this task's allowed write scope. No direct CCXT, duplicate executor, guard bypass, exchange or provider calls were used. `tools/xrp_hft_daemon.py` is absent in this checkout; the legacy DCA router directly submits orders and was not reused.

Implemented independent offline components: microstructure feature calculations, durable proposal-only planner, asynchronous directive scheduler using the canonical transport, bounded background local reporter, and a CLI which fails closed before reading market data or trading. The planner only produces proposals and persists caller-supplied state: it does not execute orders, confirm fills, enforce a shared capital budget at submission, reconcile after restart, or monitor a real position. It must not be treated as a trading engine.

The Hurst calculation is a lagged price-displacement/variogram estimate, not the requested R/S estimator; its toy tests do not establish predictive reliability. The director and reporter are standalone and not wired to a session. Thresholds and PnL in the planner are estimates, not guaranteed realized net profit.

Verification: requested compileall passed; targeted offline suite **28 passed, one Hypothesis configuration warning**, including zero-duplication guards. Existing untracked canary and V2 session reports were left untouched. No agy calls.

Next gate: authorize a narrow canonical executor/FSM/risk-guard extension for same-side DCA with atomic budget/fill reconciliation; complete and test the session and R/S method offline before any separately authorized live preflight.
