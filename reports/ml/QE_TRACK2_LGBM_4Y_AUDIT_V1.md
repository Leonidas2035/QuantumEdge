# QuantumEdge Track 2 — 4-Year Institutional 1h Triple-Barrier LightGBM Audit

- **Verdict:** `REJECTED_NO_EDGE` (`promoted=False`)
- **Core symbols:** `BNBUSDT,LINKUSDT,AAVEUSDT` (Anchor: `BTCUSDT`, `XRPUSDT` strictly isolated)
- **Horizon:** `12h` | **Zero-Lookahead max diff:** `0.00e+00`
- **Split:** DEV `91448` rows (2022-01-01 → 2025-09-23) | PURGE `216` | BLIND `32460` rows (2025-09-26 → 2026-12-21)
- **Selected Orthogonal Features (29):** `cos_dow, btc_dvol_z_72h, sin_dow, sin_hour, cos_hour, btc_dvol, vol_ratio_4h_24h, funding_8h_bps, btc_rv_24h_bps, oi_delta_4h_pct, rv_24h_bps, basis_bps, resid_alpha_4h_bps, oi_delta_1h_pct, funding_z_72h, oi_delta_24h_pct, btc_ret_24h, oi_price_quadrant, ls_ratio_delta_4h, ema20_50_spread_bps, ls_ratio_log, ret_1h, basis_delta_4h, eth_btc_dvol_spread, resid_alpha_24h_bps, btc_ret_4h, basis_z_72h, btc_ret_1h, ls_ratio_z_72h`

## Blind Evaluation Summary
| Head | Calibrator | BSS | LogLoss (Base) | AECE_10 | PBO | SPA p | Mainnet n | Mainnet PF | Mainnet Exp (bps) | VST n | VST PF | VST Exp (bps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LONG | beta | 0.0042 | 0.49936 (0.50142) | 0.018 | 0.1333 | 1.0 | 0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 |
| SHORT | beta | 0.00575 | 0.53203 (0.53501) | 0.02305 | 0.1333 | 0.05547 | 0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 |

## Promotion Gates
| Gate | Passed |
|---|---|
| `zero_lookahead` | `PASS` |
| `long_bss_gt_002` | `FAIL` |
| `long_logloss_beats_base` | `PASS` |
| `long_aece_le_006` | `PASS` |
| `long_pbo_lt_025` | `PASS` |
| `long_spa_p_lt_005` | `FAIL` |
| `long_mainnet_pf_ge_115` | `FAIL` |
| `long_mainnet_trades_ge_40` | `FAIL` |
| `short_bss_gt_002` | `FAIL` |
| `short_logloss_beats_base` | `PASS` |
| `short_aece_le_006` | `PASS` |
| `short_pbo_lt_025` | `PASS` |
| `short_spa_p_lt_005` | `FAIL` |
| `short_mainnet_pf_ge_115` | `FAIL` |
| `short_mainnet_trades_ge_40` | `FAIL` |

## Per-Epoch Dataset Breakdown
| Epoch | Rows | LONG TP Rate | SHORT TP Rate | Mean SL (bps) |
|---|---:|---:|---:|---:|
| `E1_2022_BEAR` | 19700 | 0.2116 | 0.2424 | 161.74 |
| `E2_2023_RECOVERY` | 26280 | 0.2031 | 0.2157 | 123.51 |
| `E3_2024_ETF_HALVING` | 26352 | 0.206 | 0.2211 | 153.73 |
| `E4_2025_2026_LATE` | 51792 | 0.2047 | 0.222 | 137.76 |
