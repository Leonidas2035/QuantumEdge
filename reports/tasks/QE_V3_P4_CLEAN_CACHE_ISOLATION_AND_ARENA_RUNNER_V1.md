# QE V3 P4 — partial implementation

Base `05adab810d3daebeab667aa3a183777770d2895d`; branch `feat/qe-v3-p4-clean-cache-arena-engine`. Verdict: PARTIAL. Do not run a model arena from this change.

Added optional local-transport seed and temperature, asynchronous fail-closed KV slot erasure, RAM arm directories with isolated SQLite stores and a certificate, a deterministic baseline function, preset arm metadata, and elementary append-only checkpoint / quota primitives. Local HTTP slot erasure and separate empty arm databases were tested; a dataset hash string mismatch rejects initialization. The hash passed to the harness must currently be independently verified by the caller.

The implementation is incomplete: no `run_arena_v3`, CLI integration, Claude adapter, transport-level session salt isolation, quota resume, cross-process checkpoint locking or persisted rolling 5h quota accounting. The baseline has not been exercised across the 160 real windows. The new APIs have not been re-exported from evaluation. Current isolation certificate does not establish that a transport is bound to its arm directory or that another concurrent run cannot use llama slots. The specified Arm A five-record contamination test, resumed 20-window equivalence and dry-mock CLI end-to-end tests remain outstanding.

`compileall` passed. Targeted P4 primitives, zero-duplication guards and existing Codex transport tests: 14 passed. The full 35-file regression and real 160-window smoke have not been run. Archive files were not touched; no provider, exchange, AGY or service-restart calls were made. Existing untracked reports remain untouched.
