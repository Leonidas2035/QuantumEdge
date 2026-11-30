# Codex IECU fix and scalp-hedge profile

Status: PARTIAL. For successful Codex calls whose output usage omits a separate reasoning counter, the reported aggregate output count is retained and `thinking_tokens` is set to zero for accounting, so IECU counts the aggregate once. This zero represents an accounting convention, not a measurement that no reasoning occurred. Errors, quota exhaustion and timeouts retain unknown token values.

Validation: requested compileall passed; requested eight-file offline pytest run passed (48 tests, one Hypothesis configuration warning). No agy, provider, or exchange calls were made.

The scalp-hedge profile is not implemented or enabled. `LeanExecutor.execute` calls `risk_guard.validate` without side-specific PnL, submits exchange orders before recording `open_thesis`, and suppresses FSM failures. The FSM and reconciliation use symbol-only identity and the orchestrator's position lookup returns the first leg. Enabling opposing positions without changing the canonical executor would therefore allow orders before side-aware duplicate checks and would leave lifecycle records inconsistent. `src/quantum_edge_core/execution/lean_executor.py` is outside the owner's allowed write scope; side-aware executor integration and offline tests require expanding that scope. The existing untracked canary report was left untouched.

Next gate: extend the authorized write scope for the executor and relevant tests, complete side-aware lifecycle and protection work, and verify it offline before considering any separately authorized VST run.
