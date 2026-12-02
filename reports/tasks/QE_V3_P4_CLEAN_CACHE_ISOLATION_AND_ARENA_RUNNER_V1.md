# QE V3 P4 — partial implementation

Base `05adab810d3daebeab667aa3a183777770d2895d`; branch `feat/qe-v3-p4-clean-cache-arena-engine`. Verdict: PARTIAL. Do not run a model arena from this change.

Added optional local-transport seed and temperature, asynchronous fail-closed KV slot erasure, RAM arm directories with isolated SQLite stores and a certificate, a deterministic baseline function, preset arm metadata, and elementary append-only checkpoint / quota primitives. Local HTTP slot erasure and separate empty arm databases were tested; a dataset hash string mismatch rejects initialization. The hash passed to the harness must currently be independently verified by the caller.

The implementation is incomplete: no `run_arena_v3`, CLI integration, Claude adapter, transport-level session salt isolation, quota resume, cross-process checkpoint locking or persisted rolling 5h quota accounting. The baseline has not been exercised across the 160 real windows. The new APIs have not been re-exported from evaluation. Current isolation certificate does not establish that a transport is bound to its arm directory or that another concurrent run cannot use llama slots. The specified Arm A five-record contamination test, resumed 20-window equivalence and dry-mock CLI end-to-end tests remain outstanding.

`compileall` passed. Targeted P4 primitives, zero-duplication guards and existing Codex transport tests: 14 passed. The full 35-file regression and real 160-window smoke have not been run. Archive files were not touched; no provider, exchange, AGY or service-restart calls were made. Existing untracked reports remain untouched.

## P4B continuation — PARTIAL

Added optional independent manifest and file SHA-256 verification to the isolation harness; the legacy string-only reset remains supported and is not independently verified unless `dataset_store` is supplied. Added `assert_isolated_cwd` to Codex, a locked append/read for checkpoint JSONL, and persistent per-pool rolling five-hour quota logs with `fcntl.flock`; concurrent offline writes and separate pool totals are covered. Exported the currently implemented arena primitives. Added `thinking_level`, `quota_pool` and `cloud_model` configuration fields, but the six requested high-model arms and their transport binding are not wired.

Remaining blockers: `run_arena_v3` and CLI integration, Claude adapter, real transport/session binding, whole-arm llama lock, atomic coordination of quota with checkpoint, quota-driven resume, and 160-window baseline smoke. Five-hour tracker checks and writes are separate operations and therefore do not guarantee a concurrent hard quota. No claim of PASS or readiness for Arena is made.

`compileall`: PASS. Final focused regression: 16 passed (P4 primitive tests, Codex transport, zero-duplication guards). The full 35-file regression and the real archive smoke remain unrun; 0 real LLM or exchange calls, 0 AGY calls. Existing untracked reports are untouched.

## P4C-1

Status: PASS for the P4C-1 targeted scope, based on `7805c4144aacbe8ad26901ce8d054423a84aa016`. CLI integration, real160 smoke and the broad core regression remain deferred to P4C-2.

Implemented transport binding checks and salt certificates for Codex/AGY, explicit session reset on binding, and a stateless fail-closed Claude CLI adapter. Claude subprocess execution is not live-tested; absent binaries reject construction. The six canonical High presets and compatibility aliases carry separate Codex/AGY quota pools. Existing Hermes recorded-sample import remains available; attempting to execute the readonly preset without supplied recorded samples fails closed rather than launching Hermes.

Added exclusive whole-arm and whole-hybrid-slot locks (RAM), async-friendly lock acquisition, atomic quota reserve/settlement and persisted per-pool rolling totals. The engine reserves the remaining allowance conservatively before a model window, then records actual known usage; an over-reservation actual charge is recorded and trips the breaker, never truncated. Unknown usage or interrupted requests retain the reservation. A completed window is durably checkpointed before settlement; resume idempotently settles committed reservations. This is a recoverable ordering across two journals, not a two-file atomic filesystem transaction. Quota ceilings govern reservations; they cannot guarantee an external provider never reports more usage than reserved. Legacy direct `record()` remains an accounting-only API; the engine uses atomic reservations.

`run_arena_v3` now verifies dataset file/manifest hashes, restores checkpoints after fresh arm isolation, binds transports, computes causal forecasts/scenarios, routes through canonical orchestrator/sizer/guard, evaluates OPEN orders on both venues and writes summary/certificates. Dataset/configuration/dry-mock mismatches reject resume. Flat independent windows currently store invalidation/timely-close flags as false; this is not a persistent-portfolio management experiment. Baseline and dry-mock paths are wired, and actual model calls remain unexecuted under the safety locks.

Verification: `compileall` PASS; requested P4/Codex/AST command **21 passed in 3.90 seconds**, 0 failed. Tests include five usage/audit/order/thesis records in Arm A followed by clean Arm B and bound transport certificate, local HTTP slot erasure, six High presets, cross-process quota contention (six processes / 30 IECU requests / 100 ceiling -> exactly three reservations, total 90), and quota pause after completed window 12 followed by only windows 13–20. Resume creates a new salt and yields byte-identical canonical result rows to a continuous run; only random reservation UUID bookkeeping is excluded from that result comparison. Tests emitted the existing Hypothesis ignore warning plus six Python fork/multithread deprecation warnings.

No CLI edits, no real160 smoke, no 35-file suite, no real archive access, no AGY execution, no provider/exchange calls or service restarts were performed. Existing untracked reports are preserved. Only the five P4C-1 source/test/report files are staged. Next: `QE_V3_P4C2_CLI_REAL160_SMOKE_AND_35FILE_REGRESSION`.
