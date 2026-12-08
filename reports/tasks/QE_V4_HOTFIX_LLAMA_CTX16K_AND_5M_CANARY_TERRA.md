# Local LLM 16K context and five-minute VST canary

TASK=QE_V4_HOTFIX_LLAMA_CTX16K_AND_5M_CANARY_TERRA
FINAL_VERDICT=PASS
BASE_SHA=3f22e2df20caf9782870df0925be194af7e04b38
CODE_SHA=ecfb871
REAL_TRADING=false
AGY_CLI_CALLS=0
SOAK_SERVICE_STILL_STOPPED=true

The llama-server launch now specifies --ctx-size 16384, --parallel 1, q8_0 keys and values, retaining its pre-launch VRAM guard. Only qe-local-llm.service was restarted. Its journal confirms n_slots=1 and n_ctx_slot=16384. GPU used 3917 MiB after restart and 3874 MiB after canary, below the 7372 MiB ceiling. Local health returned ok; MarketDataHub remained active; qe-vst-soak remained inactive.

For codex-direct the parser and telemetry now default unspecified tier2 and escalation models to --model; explicit selections remain respected. Other transports retain their existing escalation default. The repository and installed soak unit select codex-direct gpt-6.1-terra, medium reasoning, low stage1, medium stage2 and reused session while retaining VST, seven symbols, fourteen legs, capital/risk caps and close-on-exit. The soak was not started.

Offline validation: compileall PASS, bash -n PASS, systemd-analyze --user verify PASS, targeted pytest 17 passed with one Hypothesis collection warning, including zero-duplication guards. Code changes were committed and pushed before the live probe.

The live five-minute BingX VST event-driven canary used all seven authorized symbols and fail-on-foreign-positions. Both pre- and post-session independent exchange reads reported zero positions and zero orders; start/end equity 261593.7039 VST. The session completed with two cycles, watcher 54 runs, zero watcher/reconciliation errors, and exit FLAT verified on the first cleanup attempt. Both decisions were HOLD; orders table contained zero orders, so this probe does not validate fill or live position-management paths.

UsageLedger groups (stage / transport / model / status / count / mean latency ms / mean provider input tokens / sum cache read / sum IECU):
- stage1_screen / local_llamacpp / qwen3.5-4b-q4_k_m / ok / 2 / 3435.90 / 8784.5 / 304 / 0.0.
- stage2_drill / codex_direct / gpt-6.1-terra / ok / 2 / 9462.71 / 32640 / 29824 / 39392.2.

Cloud stage1 fallback count=0; local stage1 errors=0; distinct UsageLedger prefix hashes=1. Configured context now accommodates the observed local stage1 requests, unlike the previous 8192-token configuration, but no claim is made for all possible future context sizes. The 5-minute probe is insufficient to establish 48-hour stability or profitability. Runtime artifacts: /dev/shm/quantumedge/qe_ctx16_canary_w79rPY and reports/soak_48h/qe_v4_canary5m_ctx16k.md.
