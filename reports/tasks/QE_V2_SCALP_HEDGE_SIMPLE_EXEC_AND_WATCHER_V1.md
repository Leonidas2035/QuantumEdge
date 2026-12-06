# Scalp-hedge execution and watcher

The opt-in `--trading-style scalp-hedge` profile enables side-aware order reservations and reconciliation, same-side duplicate checks, side-specific LLM loss-close rejection, a per-leg profit watcher, local screening escalation and a P2 profile directive. The default remains `standard`. The existing Codex IECU fix was left unchanged.

The executor reserves a leg before provider submission and retains unknown outcomes for reconciliation. Emergency watcher closes explicitly bypass the LLM loss-close guard. Legacy FSM rows migrate to a `(symbol, direction)` primary key; existing untracked canary report was untouched.

Validation: compileall passed; requested nine-file offline pytest run: **63 passed, one Hypothesis configuration warning**, including zero-duplication guards. There were no agy, exchange, or provider calls.

Limitations: the watcher threshold uses reported unrealized PnL; fees, slippage and final execution can change realized net profit. Position and order checks depend on the supplied exchange snapshot. The existing adapter can fall back to per-symbol order requests, which may fail without indicating snapshot incompleteness; stale or incomplete snapshots and concurrent external order writers require operator review before live use. A previously unknown submission remains reserved until operator reconciliation or affirmative position/order evidence. The 3-hour VST test was not run and requires separate provider and exchange authorization.
