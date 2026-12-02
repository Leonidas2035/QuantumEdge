# QE V3 P1 / P1B pre-arena hardening

Verdict: PARTIAL. Base `eb5648ad13d26d62fc869df6c16bb72abcdc076f`; branch `feat/qe-v3-p1-pre-arena-hardening`.

## Implementation

Preserved the existing P1 worktree. Connected venue, spread and exact-leg invalidation context from orchestrator through the canonical executor. Writer-side clamp bounds margin, leverage and explicit quantity; its implementation stays in allowed `lean_executor.py`, with delegation to a guard clamp if one is available. No new executor or guard class was introduced. Execution audit includes the decision after the writer clamp.

Added active thesis invalidation lookup, arena and conditional scalp profile directives, historical L2 proxy instructions, local GBNF management symbols, scenario exhaustion penalties, numeric META CVD, causal OI alignment with five valid observations, and RAM cache reset methods. Foreign positions can fail session startup; account equity delta and symbol/session-scoped realized PnL are distinct report fields.

Added closed-trade storage, decision outcome updates, rate-limited fail-soft sandbox fills/income readers, and watcher OPEN-to-FLAT reconciliation with pending retries. Matching uses symbol, side, time and closed quantity. No account balance delta is substituted for trade PnL. This is not verified against live exchange responses; limited history, incomplete fees/funding, multiple partial exits and process restart reconciliation still require additional coverage before arena use.

## Acceptance gates

| Gate | Status | Evidence / limits |
|---|---|---|
| P1-G1 | FAIL | AST guards pass; complete regression has not passed. |
| P1-G2 | PASS (offline) | Synthetic turn 34: 40,809 input, 36,480 cached, 415 visible output, 220 reasoning, 9,328.0 IECU. |
| P1-G3 | PARTIAL | 500 seeded generated cases: largest estimated loss 33.79 VST; writer clamp and spread-floor rejection tested. Exact historical SUI/LINK reproduction is not established. |
| P1-G4 | PARTIAL | Exact-leg breach computed in orchestrator; executor and guard escape tested. A complete scripted orchestrator invalidation cycle needs more coverage. |
| P1-G5 | PARTIAL | Mock watcher reconciliation populates both tables and scoped symbol filtering works; live/restart/partial-fill completeness not proven. Numeric CVD and real causal OI checks pass. |
| P1-G6 | PARTIAL | Local transport management schema, HOLD router policy, exhaustion and token gates tested; full regression remains unresolved. |

## Measurements

| Metric | Value |
|---|---:|
| Turn 34 IECU | 9328.0 |
| Seed-42 500-case maximum estimated SL loss | 33.79 VST |
| P0 estimated SP tokens | 5161 |
| P0 + P1 estimated SP tokens | 6881 |
| Stage-2 P2 estimated SP tokens | 4178 |

Token counts use the repository's local `estimate_gemini_sp_tokens` approximation and the existing four-pair test fixture, not a provider token endpoint.

## Verification and unresolved regression

`compileall` passed. P1 tests plus zero-duplication guards: 12 passed. The three affected scalp/sizer/local-router regression files pass after minimal intentional assertion updates (26 tests).

The full pytest command was invoked exactly once. It reported at least two failure markers, then made no observable progress for over five minutes while memory grew to roughly 9 GB. SIGINT did not terminate it; SIGTERM ended it with exit code 143. No completed full-suite summary or reliable total failure count is available. It was not rerun.

A separate seven-file regression run identified five failures. Four sizing/router expectations were updated within the permitted test scope and verified by targeted reruns. One Codex reuse test remains incompatible: its unscoped JSONL fixture supplies input_tokens=100 on both turns but expects cache_read_tokens=80 on the second; the requested cumulative fallback yields delta input 0 and clamps cache to 0. `tests/test_codex_direct_transport.py` was not edited because P1B only permits existing-test changes for sizing/router/P0 behaviour. Resolve fixture scope or approve an explicit policy before claiming zero regressions.

The worktree contains pre-existing untracked reports; these are preserved and excluded from staging. Therefore a completely clean `git status` is not expected. No bot launches, service restarts or direct provider/exchange operations were performed by this continuation. Tests use mocks for the targeted P1 paths. Do not advance to P2 on the basis of this partial verification.
