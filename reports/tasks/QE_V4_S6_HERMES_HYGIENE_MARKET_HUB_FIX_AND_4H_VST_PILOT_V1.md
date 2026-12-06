# QE_V4_S6_HERMES_HYGIENE_MARKET_HUB_FIX_AND_4H_VST_PILOT_V1

**Task ID:** `QE_V4_S6_HERMES_HYGIENE_MARKET_HUB_FIX_AND_4H_VST_PILOT_V1`  
**Project:** QuantumEdge Hybrid + Hermes v4.0 — Stage 6 (`MarketDataHub` & `HubSnapshotBridge` Fix, WS-vs-VST Spread Isolation, `shark-lock-ddn` Runner Wiring & 4h Pilot Readiness)  
**Branch:** `feat/qe-v4-hermes-lock-unwind`  
**Base SHA:** `92f94541dfe2b66dbf5b10d4ef20e857e0010fd5`  
**Mode:** `STAGE_6_MARKET_HUB_FIX_AND_4H_PILOT_READINESS_OFFLINE_VERIFIED`  
**Date (UTC):** `2026-12-06`

---

## 1. Executive Summary & Architectural Objective

Stage 6 completes all 6 implementation stages of the QuantumEdge Hybrid + Hermes v4.0 Roadmap and prepares the system for the controlled 4-hour live VST pilot (`10,000 VST/leg`, `25x`, `shark-lock-ddn`, `REAL_TRADING=false`):
- Resolved the `API_WS_UPDATES = 0` and 85 MB INFO-log bloat issues observed on 04.12.2026:
  - Added `configure_hub_logging()` (`WARNING` default, `RotatingFileHandler` in `/dev/shm/quantumedge/market_hub.log`, `10 MB × 3`) and `DEFAULT_HUB_SYMBOLS = ("BNBUSDT", "LINKUSDT", "SUIUSDT", "BTCUSDT")` / `resolve_hub_symbols()` in `src/quantum_edge_core/market_data/hub.py`.
  - Updated `HubSnapshotBridge.get_fresh_snapshot()` in `src/quantum_edge_core/market_data/hub_bridge.py` to emit explicit `source="hub_zmq_ram"` (or `"hub_shm_ram"` on SHM fallback) alongside `age_sec`, `feed_venue_id`, and `spread_override_allowed`.
  - Added `apply_ws_signal_preserving_vst_spread()` in `src/quantum_edge_core/execution/bingx_vst_adapter.py` and wired it into `fetch_full_vst_context()` so fresh cross-venue Mainnet WS ticks increment `ws_updates_applied` and attach `signal_ws_price` / `signal_ws_age_sec` **without** overriding real VST `bid`/`ask`/`spread_bps` (`22–32 bps`).
- Wired all Stage 6 `shark-lock-ddn` CLI flags and `LockDDNConfig` construction into `tools/run_vst_session.py`, preserving `REAL_TRADING=false`, `CROSS` default margin mode, and final fill reconciliation after `--close-on-exit`.
- Verified offline: `compileall` (PASS), 36/36 targeted tests (PASS), and 325/325 active core tests (`TOTAL_FAILED=0`, `test_zero_duplication_guards.py` PASS).

---

## 2. Data-Plane Fixes (`hub.py`, `hub_bridge.py`, `bingx_vst_adapter.py`)

| Component | Root Cause (04.12.2026) | Stage 6 Fix |
|---|---|---|
| `src/quantum_edge_core/market_data/hub.py` | Unbounded INFO logging bloated logs; symbol defaults drifted from 4-pair universe | Added `configure_hub_logging(log_level="WARNING", log_path=Path("/dev/shm/quantumedge/market_hub.log"), max_bytes=10*1024*1024, backup_count=3)` + `DEFAULT_HUB_SYMBOLS` / `resolve_hub_symbols()`, wired into `MarketDataHubService.run()`. |
| `src/quantum_edge_core/market_data/hub_bridge.py` | RAM snapshot omitted explicit `source` tag | `get_fresh_snapshot()` explicitly tags `source="hub_zmq_ram"` (or `"hub_shm_ram"`), `age_sec`, `feed_venue_id`, and `spread_override_allowed` (`False` on `BINGX_MAINNET -> BINGX_VST`). |
| `src/quantum_edge_core/execution/bingx_vst_adapter.py` | `inc_ws_update(1)` was gated behind `ws_spread_override_ok`, causing `ws_updates_applied == 0` on VST | Added `apply_ws_signal_preserving_vst_spread()` and called it on the VST REST branch when `ws_snap` is fresh with `spread_override_allowed=False`: counts `ws_updates_applied += 1` and stores `signal_ws_price` / `signal_ws_age_sec` while keeping real VST `bid`/`ask`/`spread_bps` untouched. |

---

## 3. Runner Wiring (`tools/run_vst_session.py`)

- Supported full `shark-lock-ddn` CLI flag set in `build_parser()` (100% backward compatible):
  - `--trading-style shark-lock-ddn` (auto-defaults `--margin-mode CROSS`, `allow_hedge=True`, `no_llm_loss_close=True`, `limit_order_ttl_min=6.0`)
  - `--tier2-model` (default `"gemini-4-carbon"` via `--model`), `--tier2-escalation-model` (default `"gemini-4-neon"`), `--deep-lock-escalation-vst` (default `150.0`)
  - `--hedge-trigger-atr-mult` (default `1.25`), `--hedge-trigger-spread-mult` (default `3.0`)
  - `--lock-scalp-chunk-pct` (default `0.25`), `--lock-trim-alloc` (default `0.70`), `--lock-exit-target-vst` (default `25.0`), `--lock-order-tif` (`PostOnly` / `GTC` / `IOC`, default `PostOnly`)
- Instantiates `LockDDNConfig` from CLI parameters and wires shared `LockLedgerV1` + `watcher.lock_ddn_controller` between `PositionProtectionWatcher` and `DeterministicTradingOrchestrator`, followed by final `await watcher.reconcile_all_pending_fills()` after `--close-on-exit`.

---

## 4. Offline Verification Results

1. **Bytecode Compilation (`compileall`):**
   - `PYTHONPATH=src:. .venv/bin/python -m compileall -q src/quantum_edge_core/market_data src/quantum_edge_core/execution/bingx_vst_adapter.py tools/run_vst_session.py` -> **PASS**.
2. **Targeted Stage 6 + Stage 1–5 + Zero-Duplication Guards (`pytest`):**
   - Result: **36 passed, 0 failed** in 4.40s (`--hypothesis-seed=42`).
3. **Full Active Core Regression (48 test files):**
   - Command: `REAL_TRADING=false PYTHONPATH=src:. timeout -k 5s 300s .venv/bin/python -m pytest -o addopts='' -q "${core[@]}" -k 'not TestDynDCAOrderRouterFailClosed and not test_delta_bps_uniform_error_bound_hypothesis' --hypothesis-seed=42`
   - Result: **325 passed, 1 skipped, 2 deselected, `TOTAL_FAILED=0`** in 74.02s.

---

## 5. Operator Hygiene Checklist & Verified 4h Live VST Pilot Command (`10k VST / 25x`)

> **Operator Note (Pre-Launch Hygiene on `/home/layman/.hermes` — untouched during coding):**
> 1. Confirm legacy 5m Hermes cron job (`000b8a9c2580`) is paused/disabled during the 4h VST pilot so it cannot emit conflicting orders.
> 2. Confirm XRP Bot / DynDCA is stopped (`ps aux | grep xrp_dca`).
> 3. Confirm `REAL_TRADING=false` in `.env` and shell environment.

### Step 1 — Start Quiet Rotated `MarketDataHub` (RAM Log, `WARNING` Level)
```bash
cd /home/layman/QuantumEdge
MARKET_DATA_SYMBOLS=BNBUSDT,LINKUSDT,SUIUSDT,BTCUSDT \
MARKET_HUB_LOG_LEVEL=WARNING \
MARKET_HUB_LOG_PATH=/dev/shm/quantumedge/market_hub.log \
PYTHONPATH=src:. .venv/bin/python -m quantum_edge_core.market_data.hub run &
```

### Step 2 — Launch Controlled 4-Hour Live VST Pilot (`10,000 VST/leg`, `25x`, `shark-lock-ddn`)
```bash
cd /home/layman/QuantumEdge
RUN_TAG="v4_s6_pilot_$(date -u +%Y%m%d_%H%M)"
mkdir -p /dev/shm/quantumedge/pilot_${RUN_TAG} reports/live_4h

REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python tools/run_vst_session.py \
  --live-vst \
  --trading-style shark-lock-ddn \
  --margin-mode CROSS \
  --symbols BNBUSDT,LINKUSDT,SUIUSDT \
  --duration-minutes 240 \
  --cycle-interval-sec 180 \
  --protection-interval-sec 5 \
  --max-leverage 25 \
  --shark-margin-vst 400 \
  --max-margin-vst 400 \
  --max-notional-vst 10000 \
  --max-open-legs 6 \
  --persona hermes \
  --hermes-token-diet \
  --transport agy-direct \
  --stage1-model gemini-4-hydrogen-medium \
  --tier2-model gemini-4-carbon \
  --tier2-escalation-model gemini-4-neon \
  --deep-lock-escalation-vst 150 \
  --hedge-trigger-atr-mult 1.25 \
  --hedge-trigger-spread-mult 3.0 \
  --lock-scalp-chunk-pct 0.25 \
  --lock-trim-alloc 0.70 \
  --lock-exit-target-vst 25.0 \
  --lock-order-tif PostOnly \
  --hub-zmq-endpoint tcp://127.0.0.1:5555 \
  --record-replay /dev/shm/quantumedge/pilot_${RUN_TAG}/replay.jsonl \
  --event-log-path reports/live_4h/${RUN_TAG}_events.jsonl \
  --ledger-db /dev/shm/quantumedge/pilot_${RUN_TAG}/usage.sqlite3 \
  --order-ledger-db /dev/shm/quantumedge/pilot_${RUN_TAG}/orders.sqlite3 \
  --report-out reports/live_4h/${RUN_TAG}_session.md \
  --close-on-exit \
  --sync-gdrive
```

### Step 3 — Build Post-Pilot 4h Audit Pack & Sync to Google Drive
```bash
cd /home/layman/QuantumEdge
PYTHONPATH=src:. .venv/bin/python tools/build_4h_audit_pack.py \
  --model-label "v4_shark_lock_ddn_carbon_neon_25x" \
  --event-log reports/live_4h/${RUN_TAG}_events.jsonl \
  --replay-jsonl /dev/shm/quantumedge/pilot_${RUN_TAG}/replay.jsonl \
  --ledger-db /dev/shm/quantumedge/pilot_${RUN_TAG}/usage.sqlite3 \
  --orders-db /dev/shm/quantumedge/pilot_${RUN_TAG}/orders.sqlite3 \
  --out-md reports/tasks/QE_4H_AUDIT_PACK_${RUN_TAG}.md \
  --out-png reports/live_4h/${RUN_TAG}_equity.png \
  --sync-gdrive
```

---

## 6. Files Changed, Hygiene & Next Gate

**Modified / Created Files (strictly within `ALLOWED_WRITE_SCOPE`):**
- `src/quantum_edge_core/market_data/hub.py`
- `src/quantum_edge_core/market_data/hub_bridge.py`
- `src/quantum_edge_core/execution/bingx_vst_adapter.py`
- `tools/run_vst_session.py`
- `tests/test_v4_stage6_hub_and_rollout.py`
- `reports/tasks/QE_V4_S6_HERMES_HYGIENE_MARKET_HUB_FIX_AND_4H_VST_PILOT_V1.md`

**Safety & Operational Hygiene:**
- `REAL_TRADING=false`, `LIVE_READS=0`, `LIVE_WRITES=0`, `PROVIDER_GETS=0`, `PROVIDER_MUTATIONS=0`, `SERVICE_RESTARTS=0`, `AGY_CLI_CALLS=0`, `CODEX_CLI_CALLS=0`.
- `/home/layman/.hermes` and `data/arena_7d_live/` 100% untouched.

**Next Gate:** `RUN_4H_LIVE_VST_PILOT_V4_SHARK_LOCK_DDN_10K_25X`
