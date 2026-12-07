# QE-12: core hardening and rootless systemd

## 1. Verdict and scope

```text
TASK=QE_12_CORE_4FIX_HARDENING_AND_SYSTEMD_USER_V1
FINAL_VERDICT=PASS
BASE_SHA=22d44d0889e9a4844cf5640ac77b1e8e904b0558
TARGET_BRANCH=feat/qe-12-4fix-hardening-and-systemd-v1
FIX1_SYSTEMD_USER_VERIFY_PASS=true
FIX1_SD_NOTIFY_WATCHDOG_WIRED=true
FIX1_CHAOS_SIGKILL_LLAMA_SEC=6.383
FIX1_CHAOS_SIGKILL_HUB_SEC=10.706
FIX2_PREFIX_HASH_DRIFT_ROOT_CAUSE=HOURLY_P1_MACRO_LIQMAP_THESIS_CHECKPOINT
FIX2_PREFIX_HASH_STABLE_VERIFIED=true
FIX3_SIGTERM_FLAT_VERIFIED_RETRY_READY=true
FIX4_WAKEUP_DEBOUNCE_AND_FLAT_REST_REDUCED=true
USER_LINGER_ENABLED=true
SOAK_SERVICE_LEFT_STOPPED_FOR_AUDIT=true
AGY_CLI_CALLS=0
CODEX_CLI_CALLS=0
LIVE_EXCHANGE_WRITES=0
REAL_TRADING=false
DOT_HERMES_UNTOUCHED=true
ZERO_DUPLICATION_GUARDS_PASS=PASS
COMPILEALL_STATUS=PASS
TARGETED_PYTEST=36 passed; compatibility follow-up 18 passed
FULL_ACTIVE_PYTEST=355 passed, 1 skipped, 2 deselected (52 active files, 86.61s)
TOTAL_FAILED=0
GDRIVE_SYNC_STATUS=SYNCED
```

Source changes remain inside the authorized scope. The actual prefix builder is
`prefix_context_assembler.py`. The existing event detector lives outside scope in
`market_data/wakeup_gate.py`; the authorized `orchestrator/event_wakeup.py` contains
only admission debounce, wired into the canonical runner, not a duplicate gate.
No installs into `.venv`, sudo, trading launch, or private exchange queries occurred.
Current stray exchange orders are UNKNOWN: the historical report is not current status.

## 2. Forensic evidence and prefix correction

Read-only query of the pilot UsageLedger confirms eleven distinct combined hashes,
with first uses on consecutive UTC hourly boundaries. This is an hourly checkpoint
policy, not evidence of random dictionary ordering or a timestamp leaking into P0.

| Combined hash | First recorded UTC | Last recorded UTC | Usage records |
|---|---|---|---:|
| `b73f0f1f79dc8fdf` | 2026-12-06T20:39:58.229688+00:00 | 2026-12-06T20:59:30.915971+00:00 | 37 |
| `527973f650d8cd98` | 2026-12-06T21:00:05.389039+00:00 | 2026-12-06T21:59:31.345109+00:00 | 133 |
| `d2fa2170933a6f54` | 2026-12-06T22:00:08.912345+00:00 | 2026-12-06T22:58:50.603491+00:00 | 136 |
| `ae9f707e85cda8cb` | 2026-12-06T23:00:06.931109+00:00 | 2026-12-06T23:59:47.448018+00:00 | 104 |
| `3d387fa8457d3ac3` | 2026-12-07T00:00:10.050491+00:00 | 2026-12-07T00:59:07.123107+00:00 | 113 |
| `3aeb41d24c771374` | 2026-12-07T01:00:06.890742+00:00 | 2026-12-07T02:00:30.434976+00:00 | 102 |
| `85663350913580ef` | 2026-12-07T02:00:34.397506+00:00 | 2026-12-07T02:59:08.939962+00:00 | 120 |
| `cb7402b77fb26b4c` | 2026-12-07T03:00:07.460358+00:00 | 2026-12-07T03:59:56.310944+00:00 | 107 |
| `268a32907db7631f` | 2026-12-07T04:00:00.298023+00:00 | 2026-12-07T04:58:54.598094+00:00 | 119 |
| `12ae1770987d52f1` | 2026-12-07T05:00:08.159743+00:00 | 2026-12-07T05:58:04.727188+00:00 | 103 |
| `7258d3b1ff628db2` | 2026-12-07T06:00:07.223463+00:00 | 2026-12-07T06:34:56.740507+00:00 | 59 |

The old P1 rebuilt structural profiles on hourly/regime/cache-eviction resync and
included LiqMap `near_L`, `near_S`, `strong` (complete nearest/strongest zone objects)
and append-only thesis memory. Profile wire fields were `tf,n,hi,lo,last,vwap,
ema20_bps,ema50_bps,atr14_bps,ret_full_bps` plus `rsi,mh,mc,bb,bw,adx,di,div`.
Those are the hashed changing inputs; the ledger alone cannot identify the exact
byte delta of each historical request because raw prompt bytes were not retained.

`prefix_context_assembler.py:491` now keeps only closed 4h/1d/1w macro bars at a
UTC four-hour checkpoint. LiqMap and current thesis memory move to P2. A static `MACRO_LIQ|schema=...|values=P2`
descriptor remains in P1 for wire-format compatibility; it contains no market values.
Regime changes, sequence resync and eviction no longer regenerate P1 inside the
same four-hour bucket. Sorting remains deterministic. `p0_prefix_hash` is static;
`p1_context_hash` tracks macro content; the original `prefix_hash` still accurately
hashes P0+P1 and is used by transports. The report explicitly labels stability as
P0 stability and retains combined hashes. It does NOT claim that all P0+P1 bytes
remain unchanged forever or that cache-hit rate has been measured live.

## 3. Shutdown and FLAT verification

`tools/run_vst_session.py:538` installs admission control around the one existing
LeanExecutor. SIGINT/SIGTERM immediately close admission, stop the watcher, notify
STOPPING, and interrupt the foreground await. The runner closes bridge listeners,
awaits the watcher, then drains synchronous in-flight executor calls before cleanup.
No thread carrying an exchange write is abandoned by cancelling `to_thread`.

`verify_exit_flat` (`:561`) performs up to three cancel-all / close both sides /
cancel-orphans / uncached status passes, with two-second retry spacing. Protective
STOP/TP orders are included (`entry_only=False`); installed CCXT BingX linear swap
uses the current open-orders endpoint without an order-type filter. Each close
uses the canonical executor with `protective_close=True`. Unknown side or partial
order inventory cannot yield a positive verification. Adapter status now carries
`status_complete=False` when fallback order enumeration fails.

Reports expose `EXIT_FLAT_VERIFIED`, attempts/retries, residual counts and margin.
Unverified cleanup yields `EXIT_NOT_FLAT` and CLI exit code 2. The soak unit does
not restart automatically after such a failure. Offline tests exercise an actual
SIGTERM and an overlapping writer with a conditional orphan surviving pass one;
pass two clears it. No live liquidation was performed. An unavailable exchange,
hung network operation, SIGKILL or exhausted systemd stop deadline cannot be made
an unconditional FLAT guarantee; the software reports failure rather than success.
`TimeoutStopSec=45s` remains the specified hard operational limit.

## 4. Wakeups, REST budget and watchdog

The canonical runner admits ordinary wakeups at most once every 180 seconds and
deduplicates the same symbol/reason on a 15m bar, stripping changing numeric reason
annotations. Only exact `EMERGENCY_LIQ_PROXIMITY` and `LOCK_DEEP_DRAWDOWN` reasons
bypass admission. Emergency position protection remains independent at five seconds.
The existing detector itself is unchanged; all session-runner triggers pass through
the admission function. This caps ordinary decision cycles at 20/hour.

FLAT idle polling already defaulted to 25 seconds; the new unit explicitly uses 20.
Positions OR pending orders now keep the DDN watcher at five seconds (previously
its DDN path checked positions only). Historical fills/funding are reconciled on
position-quantity changes and at least every 60 seconds, not every protection tick;
final reconciliation is unconditional. Cross status can share a three-second RAM
snapshot with prefetch; mutation invalidation clears it, cleanup always requests
fresh status. No new ticker/order-book adapter was introduced.

Exact conditional REST model for three symbols, one fill page and one income page
per symbol, with three calls for balance/positions/orders:

| Regime, unchanged exposure | Old calls/hour | New calls/hour | Reduction |
|---|---:|---:|---:|
| ACTIVE at 5s (3 status + 6 reconcile calls/tick) | 6480 | 2520 | 3960 (61.11%) |
| FLAT at 20s (same assumptions) | 1620 | 900 | 720 (44.44%) |
| FLAT at existing 25s default | 1296 | 792 | 504 (38.89%) |

These are analytical component counts, not a live measured projection of the
29,160-call pilot counter. Exposure changes, pages, retries, BBO refreshes and cache
hits alter totals. Reducing 444 cycles/10h to <=200 saves >=244 prefetch batches per
10h, i.e. 24.4*C calls/hour for C uncached calls per batch. The observed ~2916/hour
cannot honestly be replaced by a single exact post-fix number without another soak.
Offline checks verify fourfold idle cadence reduction and shared-status cache hits.

READY/STATUS are emitted after startup; the watchdog runs in the same asyncio loop
at <=20s intervals and sends pulses only with recent successfully completed watcher
checks. An event-loop stall or stale/failed watcher stops heartbeats. STOPPING is
sent before cleanup. AF_UNIX datagram tests cover all three notification states.

## 5. Rootless deployment and chaos evidence

`deploy/scripts/install_user_systemd.sh` copies exactly three units into
`~/.config/systemd/user`, reloads and verifies them, prints linger, and neither
enables nor starts trading. Verification passed; `Linger=yes`.

- Local LLM: real SIGKILL of service PID 3371941; systemd restarted PID 3372574;
  `/health` returned `ok` after 6.383s, within 20s. Final service state active.
- Market Hub: port 5555 was initially occupied by a manual terminal Hub, started
  concurrently after preflight. The service was safely stopped after bind failures.
  Following the owner's instruction to continue, the port was handed over to the
  user service. Real SIGKILL of PID 3400379 restarted PID 3400687; a fresh RAM
  `hub_health` with `status=receiving` confirmed WS recovery in 10.706s, within 20s.
  Final service state active, NRestarts=1.
- VST soak: inactive throughout; no trades launched. It requires both data/LLM
  units, locks REAL_TRADING=false and BINGX_VST, uses Type=notify, watchdog 90s,
  SIGTERM and stop timeout 45s. No enable/start operation was issued for it.

The port collision is resolved and both chaos tests passed. Do not launch the
soak before the module-by-module audit. Units were installed but not enabled at login.
Useful operator commands:

```bash
systemctl --user status qe-local-llm.service qe-market-hub.service qe-vst-soak.service
journalctl --user -fu qe-market-hub.service
systemctl --user stop qe-local-llm.service qe-market-hub.service
```

## 6. Verification and artifacts

- Compileall and shell syntax: PASS.
- Targeted pytest: 36 passed in 24.27s; compatibility follow-up 18 passed in 2.86s.
- Final full active core: **355 passed, 1 skipped, 2 deselected**, 52 files, 86.61s.
  The initial full run detected one historical marker assertion; the static wire
  descriptor restored compatibility without putting live values back into P1.
  The complete final run then passed after the last source change.
- Active selection: `test_agy_openai_proxy.py`, `test_analytics_enrichment.py`,
  `test_bingx_intent_and_safety.py`, `test_bingx_vst_harness_cli.py`,
  `test_codex_direct_transport.py`, `test_full_context_and_bridge.py`,
  `test_lean_execution_core.py`, `test_live_vst_fixes.py`, `test_phase*.py`,
  `test_qe*.py`, `test_scalp_hedge_profile.py`, `test_sync_report_to_gdrive.py`,
  `test_v3_*.py`, `test_v4_*.py`, `test_zero_duplication_guards.py`.
  Exclusions: `TestDynDCAOrderRouterFailClosed` and
  `test_delta_bps_uniform_error_bound_hypothesis`; Hypothesis seed 42,
  `REAL_TRADING=false`, `PYTHONPATH=src:.`, `-o addopts=''`.
  Unmaintained legacy tests outside this active selection were not represented as run.
- No tests use live trading/provider calls or `pytest.mark.asyncio`.
- AST zero-duplication guard is included in both targeted and full regression.
- RAM evidence: `/dev/shm/quantumedge/qe12_targeted.log`, `qe12_full.log`,
  `qe12_llm_chaos.json`, `qe12_hub_chaos.json`, `qe12_prefix_forensic.json`.
- Only the twelve authorized source/unit/test/report files are staged for the task commit.
  Pre-existing reports remain untouched. The final commit SHA is provided in the handoff.
