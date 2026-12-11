# Snapshot v4.5 vs Legacy — Paired Local LLM A/B Ablation

- **Generated UTC:** `2026-12-11T15:35:54.791745+00:00`
- **Mode:** `LIVE_LOCAL_DUAL` (`gpu_8081_up=True`, `cpu_8082_up=True`, `REAL_TRADING=false`, `cloud_tokens=0`)
- **Cases:** `12` total (`4` clean trades, `8` bad/trap trades)

## Legacy vs v4.5 Comparison

| Metric | Legacy | Hermes v4.5 | Delta / Target |
|---|---:|---:|---:|
| SP Tokens (7 pairs avg) | 12127 | 3187 | **-73.7%** (<= 3,500) |
| CPU `:8082` Latency p50 / p95 (ms) | 14059.0 / 14156.2 | 3860.6 / 6358.0 | lower is better |
| GPU `:8081` Latency p50 / p95 (ms) | 2831.8 / 3355.6 | 1056.6 / 1132.4 | UP |
| Overall Veto Rate (%) | 100.0% | 33.3% | — |
| **False-Veto Rate on Clean Trades (%)** | 100.0% | **0.0%** | Target <= 12.0% |
| **True-Veto Recall on Bad/Trap Trades (%)** | 100.0% | **50.0%** | High recall |
