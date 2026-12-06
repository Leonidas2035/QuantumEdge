# Arena hotfix and local 4B solo verification

TASK=QE_V3_ARENA_HOTFIX_AND_LOCAL_4B_SOLO_ARM
FINAL_VERDICT=PASS
BASE_SHA=e51c6f7ee288d6aec37773e341b107edb2e6444f
TARGET_BRANCH=feat/qe-v3-p6-sim2live-and-14gates

## Changes

- The runner atomically reserves 80,000 IECU per cloud window, checks the arm budget and settles actual usage through the existing locked quota tracker. Unsettled reservations older than 900 seconds cease contributing to the rolling total. Actual settled usage retains its five-hour accounting window. Old journals remain readable.
- Each independent replay window explicitly transitions active FSM legs through RECONCILING to FLAT. Normal exchange reconciliation preserves pending LIMIT reservations until TTL, which prevented it from serving as an independent-window reset.
- `arm_local_4b_solo` uses the same seeded, temperature-zero LocalLlamaCppTransport for Stage-1 and Stage-2, with quota pool `none` and cloud budget zero. It holds the whole-arm llama lock, verifies slot erasure and binds its isolated RAM directory/session salt. Stage-2 receives the canonical TradeDecisionV2 JSON schema, at least 512 output tokens and explicit order geometry instructions.
- `--stratified-sample N` selects the first N windows of each of the four regimes and sorts them chronologically. Insufficient buckets raise an error.

## Verification

Compileall passed. The final targeted command completed with **25 passed, 0 failed, 7 warnings in 11.16 seconds**. The warnings concern existing Hypothesis collection configuration and multiprocessing fork behavior.

```bash
PYTHONPATH=src:. .venv/bin/pytest tests/test_v3_phase4_clean_cache_arena.py tests/test_v3_phase5_statistical_selection.py tests/test_zero_duplication_guards.py -v --hypothesis-seed=42
```

New offline coverage checks reservation expiry and settlement, repeated same-symbol FSM entries after reset, and a structured local Stage-2 response through the dual-venue simulator and Markdown report. The fixed 80k reservation causes the existing 15-IECU CLI quota fixture to pause before its first request, so its assertion now expects no completed window.

## Live local E2E

The synthetic dataset and artifacts live under `/dev/shm/quantumedge/local_solo/`. The fixture contains deterministic trend/oscillation OHLCV and synthetic bucket labels with five windows per regime. Its SHA-256 is `5ca15603e8a5beb3dc6803a9a5d0319e458d419b2077512932a870fedcef9358`.

The local server was initially unavailable. The repository launcher started Qwen3.5-4B, but its slot erase endpoint returned HTTP 501 with `This server does not support slots action. Start it with --slot-save-path`. The test-owned server was restarted with a RAM slot-save directory and a 32,768-token context. Isolation and KV erasure then passed. The test-owned server was stopped with SIGTERM after completion.

The baseline completed 20 windows. Local inference completed 19 windows before a Stage-2 OPEN_SHORT failed the canonical TP/entry/SL geometry validator. Explicit geometry guidance was added to the local Stage-2 system instruction and the final unfinished window was resumed successfully. Checkpoints contain 20 unique window IDs. The first 19 windows retain their original inference results and the last window uses the added guidance.

```bash
PYTHONPATH=src:. .venv/bin/python tools/run_model_arena.py \
  --dataset-dir /dev/shm/quantumedge/local_solo/dataset \
  --run-id local_solo_live20 \
  --arms arm_0_no_llm_baseline,arm_local_4b_solo \
  --stratified-sample 5 --resume-arena \
  --out-dir /dev/shm/quantumedge/local_solo/out \
  --checkpoint-dir /dev/shm/quantumedge/local_solo/ckpt
```

| Measurement | Local 4B solo |
|---|---:|
| Completed windows | 20/20 |
| BULL / BEAR / RANGE / HIGH_VOL | 5 / 5 / 5 / 5 |
| Accepted OPEN decisions | 10 |
| Mainnet fills | 9 |
| VST fills | 9 |
| Mainnet net PnL VST | 269.6418381538708 |
| VST net PnL VST | 135.93695589044844 |
| VST profit factor | 5.462982144649391 |
| Mainnet maximum drawdown VST | 0.0 |
| VST maximum drawdown VST | 27.94846771603966 |
| Risk-cap breaches, both venues | 0 |
| Cloud IECU | 0.0 |
| SINGLE_ACTIVE_THESIS_VIOLATION occurrences in traces | 0 |

Both `Arena_Winner_Report.md` and `arena_winner_report.json` were generated in `/dev/shm/quantumedge/local_solo/out/local_solo_live20/`. The baseline generated and filled 20 simulated orders on each venue. Rejected local entries include spread-floor and HTF failures. The reported PnL measures the synthetic verification fixture. This run verifies the execution chain and does not establish market alpha.

No cloud CLI or exchange was called during this task. The real 7-day dataset and earlier arm checkpoints were preserved. Only the five authorized source/test/report files are included in the hotfix commit.
