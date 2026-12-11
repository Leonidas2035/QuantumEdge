# Snapshot v4.5 vs Legacy — Paired Local LLM A/B Ablation

- **Generated UTC:** `2026-12-11T16:02:35.201368+00:00`
- **Mode:** `LIVE_LOCAL_DUAL` (`gpu_8081_up=True`, `cpu_8082_up=True`, `REAL_TRADING=false`, `cloud_tokens=0`)
- **Cases:** `12` total (`4` clean trades, `8` bad/trap trades)

## Legacy vs v4.5 Comparison

| Metric | Legacy | Hermes v4.5 | Delta / Target |
|---|---:|---:|---:|
| SP Tokens (7 pairs avg) | 12127 | 3187 | **-73.7%** (<= 3,500) |
| CPU `:8082` Latency p50 / p95 (ms) | 13689.8 / 13736.0 | 3775.3 / 6133.8 | lower is better |
| GPU `:8081` Latency p50 / p95 (ms) | 2637.0 / 2673.0 | 1008.6 / 1017.9 | UP |
| Overall Veto Rate (%) | 100.0% | 33.3% | — |
| **False-Veto Rate on Clean Trades (%)** | 100.0% | **0.0%** | Target <= 12.0% |
| LLM-only Trap Recall (`Qwen3.5-4B` only, %) | 100.0% | 50.0% | LLM only |
| **Pipeline Combined Trap Recall (Python Pre-Veto + Qwen3.5-4B, %)** | 100.0% | **100.0%** | **Target = 100.0%** |
