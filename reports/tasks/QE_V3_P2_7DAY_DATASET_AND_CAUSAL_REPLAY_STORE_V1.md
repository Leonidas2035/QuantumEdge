# QE V3 P2 — 7-day dataset and causal replay store

Verdict: PASS. Base `e5065582c15c888b158779a9bb2d79cfcfa5ac74`; branch `feat/qe-v3-p2-7day-causal-dataset`.

## Gates and measurements

| Gate | Result | Evidence |
|---|---|---|
| P2-G1 | PASS | Single public download, 36 Parquet files: 24 OHLCV, 4 Mark, 4 Funding, 4 OI, plus manifest and frozen windows. All timestamps monotonic, 0 duplicates, 0 missing evaluation bars, maximum missing percentage 0.0%. Data excluded from Git. |
| P2-G2 | PASS | Future/unclosed-bar perturbation (+40% prices, 10x volume) yields identical t0 bundles, bundle SHA, causal features and independently fitted ForecastPipeline outputs (StickyCausalHMM, StabilizedGJRGARCH, MultiHeadLGBM). Maximum difference 0.00e+00. |
| P2-G3 | PASS | HISTORICAL_PROXY L2; empty bids/asks/layers; CLV volume-pressure proxy; MARK_PROXY index; no invented historical OI or whale walls. |
| P2-G4 | PASS | 160 frozen windows, 40 each BULL/BEAR/RANGE/HIGH_VOL; global minimum gap 1,800,000 ms. Deterministic ordering, gzip mtime=0 and sequence/bundle SHA validation. Active-core regression 238 passed, 1 skipped, 1 deselected, 0 failed. |

Dataset directory: `/home/layman/QuantumEdge/data/arena_7d_live`.
Evaluation: **2026-11-25 21:00:00 UTC through 2026-12-02 21:00:00 UTC**, 168 hours; end aligned to five minutes.

Dataset SHA-256: `6ee7f517e17bd658723091dd416e17f1c1967991ab22012493cb0af2dfd773b9`.
Frozen sequence SHA-256: `e568e6783a320163ce367163daf5dd3d264a514d5c546a0fb20b4312b3d64671`.
Frozen gzip SHA-256: `44cd37e13d01fa843174f86b8d457f715e2db665fb162e69c6228dc3e83e9fcf`.

| Timeframe | Configured warmup bars | Archived rows per symbol | Fully closed evaluation bars per symbol |
|---|---:|---:|---:|
| 1m | 400 | 10480 | 10080 |
| 5m | 350 | 2366 | 2016 |
| 15m | 350 | 1022 | 672 |
| 1h | 320 | 488 | 168 |
| 4h | 150 | 193 | 41 |
| 1d | 100 | 108 | 6 |

The explicit requested warmup schedule is used; 4h/1d warmups are 150/100, not 300. Higher-timeframe boundary bars are stored but never supplied to decisions until fully closed.

Each symbol has 10480 Mark rows and 22 funding events including the pre-evaluation event. OI source for all four symbols: `SNAPSHOT_ONLY_UNAVAILABLE_HIST` (one downloaded current snapshot per symbol). Snapshot-only OI is never injected into historical bundles. Limiter telemetry: 128 public REST calls, 0 rate-limit retries; CCXT load_markets bootstrap is outside this counter. No private exchange calls, provider mutations, AGY calls, installs or service restarts.

## Implementation and causal boundaries

Preserved MarketSnapshotRecorder/MarketReplayReader. Added RAM-loaded CausalArenaDatasetStore, frozen ArenaWindowSpecV3 and EventDrivenReplayFilter in the same module. Decision bars obey `open_ts + step <= t0`; funding and historical OI obey event timestamp <=t0. Future 1m bars and aligned Mark high/low are exposed only through a separate simulator method. Store checks file hashes when present in the manifest; frozen-window loading validates dataset identity, sequence hash and every rebuilt bundle hash.

Spread proxies use canonical VenueProfile specifications with a clipped causal ATR multiplier. The event filter uses closed-bar BTC changes, causal rolling 48-hour ATR quantiles, symmetric CUSUM and prior-volume medians. Selection is deterministic ex-post stratification; the chosen set uses whole-evaluation event scores, while each selected model input remains strictly causal. Therefore the selected set is a curated evaluation sample, not a deployable online selection policy.

## Mark timestamp correction — no second download

The installed CCXT BingX parser maps Mark klines to `closeTime`, e.g. minute-end `...59999`, whereas ordinary OHLCV uses open time. Initial validation detected apparent 100% Mark alignment gaps. Added explicit normalization of inclusive minute-end timestamps to minute-open milliseconds and an offline regression assertion. Applied this correction locally to the already downloaded four Mark files, recomputed their hashes and the manifest, and rebuilt frozen windows without any further exchange requests. Original downloaded Mark Parquet hashes are retained as provenance in manifest metadata. The preliminary unnormalized archive identity was `cb98af809db424d75c49e698b3ca2c5d4649e55d5824747dfd3ccf3fda746fbf`; it is superseded by the normalized identity above.

## Verification and operations

`compileall` passed. Before public downloading, the requested P2 tests and AST guards passed (9 tests). After timestamp normalization they were rerun as a targeted verification. The sole authorized real downloader invocation was:

```bash
PYTHONPATH=src:. .venv/bin/python tools/download_arena_dataset.py --symbols BNBUSDT,LINKUSDT,SUIUSDT,BTCUSDT --days 7 --out-dir /home/layman/QuantumEdge/data/arena_7d_live --freeze-windows
```

Exactly one complete active-core invocation:

```bash
PYTHONPATH=src:. timeout -k 5s 180s .venv/bin/pytest tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase0_foundation.py tests/test_phase1_usage_ledger_and_transport.py tests/test_phase2_serializer_roundtrip.py tests/test_phase3_orchestrator.py tests/test_phase4_prefix_cache.py tests/test_phase5_wakeup_and_protection.py tests/test_phase6_forecast_and_router.py tests/test_phase7_universe_and_50x_risk.py tests/test_phase8_direct_cli_sizer_and_runner.py tests/test_phase9_tf_1d_indicators_and_console.py tests/test_qe04_market_data_infra_and_briefing.py tests/test_qe05_coingecko_external_intel.py tests/test_qe06a_safety_venue_fsm.py tests/test_qe06b_features_hmm_gjr_htf.py tests/test_qe07_qe08_cv_scenario_tsfm.py tests/test_qe09_local_llm_router_and_qlora.py tests/test_qe10_event_gate_shm_and_tui.py tests/test_qe11_qe12_attribution_arena_ops.py tests/test_qe_config.py tests/test_qe_config_loader.py tests/test_qe_paths.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_phase1_hardening.py tests/test_v3_phase2_causal_dataset.py tests/test_zero_duplication_guards.py -k "not TestDynDCAOrderRouterFailClosed" -v --durations=10 --hypothesis-seed=42
```

Result: **238 passed, 1 skipped, 1 deselected, 1 warning in 66.49 seconds**. As requested, the legacy hanging decision_guards file is absent and the obsolete DynDCA case is deselected. No full-suite rerun was performed after the localized Mark-timestamp correction; its final code is covered by the targeted P2/AST rerun. The warning is the existing Hypothesis directory-ignore warning.

The downloader refuses to overwrite a nonempty archive directory. All final data-file hashes and monotonicity were checked locally; frozen bundles were rebuilt and verified. `.gitignore` already excluded data/; added global *.parquet coverage. Only the six scoped source/test/report/ignore files are staged; no downloaded artifacts or pre-existing untracked reports are included.
