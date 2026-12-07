# Wave 1B — Hub v2, SHM-First, Wakeup Gate, CoinGecko

## 1. Verdict and scope

TASK=QE_V4_WAVE1B_HUB_V2_GATE_AND_COINGECKO
FINAL_VERDICT=PASS
TARGET_BRANCH=feat/qe-v4-wave1-hub-shm-gate-liqmap
BASE_SHA=4a2eac1cd000384caa7ac067de02879862916e20
COMPILEALL_STATUS=PASS
TARGETED_PYTEST=37 passed, 1 warning in 3.28s
ZERO_DUPLICATION_GUARDS_PASS=PASS
TOTAL_FAILED=0
REAL_TRADING=false
SERVICE_RESTARTS=0
LIVE_READS=0
LIVE_WRITES=0
PROVIDER_GETS=0
PROVIDER_MUTATIONS=0
NEXT_GATE=WAVE_1C_LIQMAP_V2_ORDERFLOW_V2_AND_TSFM_REMOVAL

This completes Wave 1B offline implementation, preserving and including the previous uncommitted Phase B. It does not certify live API behavior or deploy/restart the running Hub. Git publication and the requested report upload are the only authorized remote operations performed for delivery.

## 2. MarketDataHub v2

`market_data/config.py` defines BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, BNBUSDT, LINKUSDT, AAVEUSDT as canonical defaults. Explicit environment symbol overrides remain respected. QuestDB defaults off; explicit configuration or `run --enable-questdb` enables it. The legacy orderbook synthetic publisher is no longer started; market.depth, market.walls and market.metrics publications are removed from the active service. Existing dormant aggregator implementation remains for compatibility.

`warm_start.py` uses injectable native BingX v3 klines, 120 one-minute bars, sorted by exchange timestamp. Bars remain in RAM even with QuestDB disabled. Contract metadata supplies tick/quantity increments; missing metadata is not replaced by invented precision.

The canonical microstructure calculator now maintains per-symbol USD CVD over 10/60 seconds, dimensionless flow ratio, existing one-second OFI/top-10 imbalance, tick-aware absorption and top-15 wall lifetime. Wall thresholds are USD 50,000 for BTC/ETH and USD 15,000 for alts. Persistence is exposed as elapsed seconds; consumers can reject walls younger than five seconds. Absorption is a bounded heuristic, not proof of hidden liquidity.

Derivatives refresh every 30 seconds: one premiumIndex batch plus seven concurrent symbol-specific openInterest requests. OI history is bounded to 360 one-minute samples, sufficient for four-hour comparisons; insufficient history returns null deltas. Failures log and preserve last available derivative data with its timestamp. These calls were mocked during verification.

## 3. SHM-First bridge

Canonical storage is `/dev/shm/quantumedge/market_<SYMBOL>.json`, written atomically. Legacy `/dev/shm/quantum_edge` is a read-only fallback when the canonical directory is absent. Snapshot state distinguishes FRESH, STALE, MISSING and CORRUPT without changing the tuple interface.

The preserved Phase B defaults to SHM when a store is supplied, without starting a ZMQ subscriber. Health uses freshness of every requested SHM symbol. Producer snapshots carry BINGX_MAINNET provenance (MOCK in explicit mock mode), normalized exchange milliseconds, tick/quantity increments and nested orderflow/derivs. Unknown provenance remains unknown rather than being falsely promoted to a trusted feed. Tests retain original Phase B coverage and validate the producer-to-SHM path.

## 4. Wakeup and macro intelligence

CUSUM rejects nonfinite prices and single-tick log jumps above 0.15 before changing its reference or variance. The LINK 7.67 -> 2797.86 regression verifies unchanged state. Synthetic depth subscription was removed. Global cooldown is 180 seconds, per-symbol cooldown 300 seconds; only CRITICAL events bypass the global restriction. Runner admission uses the canonical gate, retaining the configurable minimum with a 180-second floor.

The event loop forwards nested orderflow and liqmap metrics. CVD ratio provides a dimensionless anomaly input alongside the existing z-score. After 900 seconds without a decision it emits SILENCE_FALLBACK_POLL even outside shadow mode.

CoinGecko now makes only `/api/v3/global` requests with a 900-second default TTL. No `/simple/price` request or basis calculation remains. The compact macro line contains age in minutes, capitalization/change, BTC/ETH dominance, daily volume and regime. Legacy input parameters/asset mapping remain compatible but asset snapshots are empty.

## 5. Offline verification

Executed from the project root:

```bash
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python -m compileall -q src/ tools/
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/pytest -o addopts='' tests/test_v4_wave1_hub_shm_gate_liqmap.py tests/test_qe05_coingecko_external_intel.py tests/test_phase5_wakeup_and_protection.py tests/test_v4_stage6_hub_and_rollout.py tests/test_zero_duplication_guards.py -q --hypothesis-seed=42
```

Result: **37 passed**, zero failed; one existing Hypothesis collection warning. Coverage includes native warmstart injection, canonical symbols, disabled synthetic publisher/QuestDB, USD microstructure, derivative batch, atomic SHM publication, freshness/provenance, outlier/global/critical gate behavior, silence fallback and global-only CoinGecko. Existing subscriber test uses the real `depth.*` topic instead of the removed synthetic topic. Compileall and whitespace checks pass. This is targeted regression, not a claim of a complete repository suite run.

## 6. Delivery and boundaries

Only the allowed source/test files plus this report are staged. Pre-existing untracked reports remain untouched and uncommitted; thus full worktree cleanliness is not claimed. No service restart, exchange access, model call, installation or access to forbidden profiles/data was performed. Running services continue their previously loaded code; application of these changes requires a separate authorized rollout. Wave 1C (LiqMap tools, orderflow detector changes and TSFM removal) remains explicitly deferred.
