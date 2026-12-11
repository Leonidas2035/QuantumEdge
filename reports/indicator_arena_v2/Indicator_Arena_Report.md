# QuantumEdge Indicator Arena v2.0 — Statistical Audit & Verdict Report

- **Generated UTC:** `2026-12-11T15:06:44.606200+00:00`
- **Dataset:** `data/arena_7d_7pairs` (`sha256=6baab88b258cf3c1...`)
- **Samples Evaluated:** `1806` causal symbol-bar observations across `ETHUSDT,SOLUSDT,XRPUSDT,BNBUSDT,LINKUSDT,AAVEUSDT`
- **Indicators Audited:** `23` Track-1 OHLCV/Funding + `10` Track-2 L2/Tape (`TRACK2_REQUIRED`, zero fabricated L2)
- **Multiple Testing Control:** Benjamini-Hochberg FDR (`q=0.05`), Holm-Bonferroni, Deflated Sharpe Ratio (`DSR >= 0.95`), Hansen SPA (`p=0.1656686626746507`)

## 1. Master Indicator Verdict Table

| Indicator | Family | Role | Provenance | Peak IC @ Horizon | ICIR | tau_1/2 (m) | Plane | VIF | BH FDR (q) | DSR | Mainnet LIM/MKT (bps) | VST LIM/MKT (bps) | Veto Tail (bps) | Verdict |
|---|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|:---:|
| `btc_beta` | `Legacy` | `Sizing` | `TRACK1_OHLCV_ONLY` | `+0.3837 @ 720m` | `+0.16` | `720.0` | `HERMES_SNAPSHOT` | `1.26` | `FAIL (0.0755)` | `0.01` | `-2.4 / -9.2` | `-2.4 / -32.9` | `+30.8` | **KEEP** |
| `vr4` | `Institutional_Physics` | `Sizing` | `TRACK1_OHLCV_ONLY` | `+0.2918 @ 720m` | `+0.66` | `720.0` | `HERMES_SNAPSHOT` | `1.81` | `FAIL (0.2514)` | `0.77` | `+12.3 / +5.5` | `+12.3 / -18.6` | `+1.8` | **REFACTOR** |
| `pe3` | `Institutional_Physics` | `Risk-Veto` | `TRACK1_OHLCV_ONLY` | `+0.2759 @ 720m` | `-0.06` | `720.0` | `HERMES_SNAPSHOT` | `1.51` | `FAIL (0.2514)` | `0.12` | `+3.0 / -3.8` | `+3.0 / -27.2` | `-50.6` | **REFACTOR** |
| `funding_rate_bps` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `-0.2681 @ 720m` | `-0.03` | `720.0` | `HERMES_SNAPSHOT` | `2.05` | `FAIL (0.2514)` | `0.00` | `-5.4 / -12.2` | `-5.4 / -36.0` | `-4.3` | **REFACTOR** |
| `atr_15m_bps` | `Legacy` | `Sizing` | `TRACK1_OHLCV_ONLY` | `-0.2669 @ 720m` | `-0.11` | `720.0` | `HERMES_SNAPSHOT` | `4.66` | `FAIL (0.2514)` | `0.00` | `-3.1 / -9.9` | `-3.1 / -33.7` | `+226.2` | **KEEP** |
| `bb_kc_squeeze_rv` | `Institutional_Vol` | `Sizing` | `TRACK1_OHLCV_ONLY` | `-0.2195 @ 720m` | `-0.33` | `720.0` | `HERMES_SNAPSHOT` | `1.66` | `FAIL (0.3749)` | `0.02` | `-0.4 / -7.2` | `-0.4 / -31.1` | `+16.0` | **ADD** |
| `ema20_50_spread` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.2082 @ 720m` | `-0.63` | `720.0` | `HERMES_SNAPSHOT` | `5.64` | `FAIL (0.3906)` | `0.00` | `-9.3 / -16.2` | `-9.3 / -40.1` | `-23.6` | **REFACTOR** |
| `kyle_lambda_bps` | `Institutional_Micro` | `Risk-Veto` | `TRACK1_OHLCV_ONLY` | `-0.1117 @ 720m` | `-0.39` | `720.0` | `HERMES_SNAPSHOT` | `1.64` | `FAIL (0.7627)` | `0.03` | `+0.6 / -6.2` | `+0.6 / -30.1` | `+85.6` | **ADD** |
| `cs_funding_z` | `Institutional_Deriv` | `Entry` | `TRACK1_OHLCV_ONLY` | `-0.1034 @ 720m` | `-0.63` | `720.0` | `HERMES_SNAPSHOT` | `1.78` | `FAIL (0.7627)` | `0.01` | `-1.8 / -8.7` | `-1.8 / -32.6` | `-23.6` | **REFACTOR** |
| `vwap_z` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0975 @ 720m` | `-0.64` | `720.0` | `HERMES_SNAPSHOT` | `7.44` | `FAIL (0.7627)` | `0.00` | `-3.2 / -10.0` | `-3.2 / -33.9` | `+2.0` | **REFACTOR** |
| `bns_jump_ratio` | `Institutional_Vol` | `Risk-Veto` | `TRACK1_OHLCV_ONLY` | `-0.0963 @ 60m` | `-0.54` | `200.1` | `HERMES_SNAPSHOT` | `1.08` | `FAIL (0.1849)` | `0.63` | `+8.6 / +1.8` | `+8.6 / -22.1` | `-31.6` | **REFACTOR** |
| `di_diff` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0963 @ 720m` | `-1.04` | `720.0` | `HERMES_SNAPSHOT` | `4.22` | `FAIL (0.7627)` | `0.06` | `+1.8 / -5.0` | `+1.8 / -28.7` | `+5.9` | **REFACTOR** |
| `adx_14` | `Legacy` | `Sizing` | `TRACK1_OHLCV_ONLY` | `+0.0879 @ 240m` | `+0.30` | `556.8` | `HERMES_SNAPSHOT` | `1.75` | `FAIL (0.6242)` | `0.00` | `-11.5 / -18.4` | `-11.5 / -42.1` | `+101.2` | **KEEP** |
| `rsi_14` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0715 @ 720m` | `-0.90` | `720.0` | `HERMES_SNAPSHOT` | `5.52` | `FAIL (0.8095)` | `0.00` | `-10.6 / -17.5` | `-10.6 / -41.2` | `+4.2` | **PRUNE** |
| `resid_alpha_4h_bps` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0679 @ 15m` | `+0.58` | `24.9` | `HERMES_SNAPSHOT` | `1.75` | `FAIL (0.0755)` | `0.01` | `-1.2 / -8.0` | `-1.2 / -32.0` | `+9.8` | **REFACTOR** |
| `bns_signed_jump` | `Institutional_Vol` | `Entry` | `TRACK1_OHLCV_ONLY` | `-0.0616 @ 1m` | `-0.70` | `3.3` | `HERMES_SNAPSHOT` | `1.81` | `FAIL (0.0755)` | `0.02` | `-0.8 / -7.6` | `-0.8 / -31.4` | `+25.5` | **REFACTOR** |
| `hurst_dfa` | `Institutional_Physics` | `Sizing` | `TRACK1_OHLCV_ONLY` | `+0.0604 @ 15m` | `+0.01` | `24.5` | `HERMES_SNAPSHOT` | `2.09` | `FAIL (0.0755)` | `0.00` | `-14.4 / -21.2` | `-14.4 / -45.1` | `-18.9` | **REFACTOR** |
| `bb_pct_b` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0574 @ 720m` | `-0.91` | `720.0` | `HERMES_SNAPSHOT` | `10.65` | `FAIL (0.8410)` | `0.00` | `-4.5 / -11.3` | `-4.5 / -35.1` | `+24.6` | **PRUNE** |
| `ker20` | `Institutional_Physics` | `Entry` | `TRACK1_OHLCV_ONLY` | `+0.0479 @ 240m` | `+0.62` | `493.1` | `HERMES_SNAPSHOT` | `1.50` | `FAIL (0.7837)` | `0.01` | `-1.8 / -8.6` | `-1.8 / -32.4` | `+68.1` | **REFACTOR** |
| `macd_hist` | `Legacy` | `Entry` | `TRACK1_OHLCV_ONLY` | `-0.0376 @ 720m` | `-0.62` | `720.0` | `HERMES_SNAPSHOT` | `3.60` | `FAIL (0.8851)` | `0.00` | `-6.8 / -13.6` | `-6.8 / -37.4` | `+11.0` | **PRUNE** |
| `vpin_proxy` | `Institutional_Micro` | `Risk-Veto` | `TRACK1_OHLCV_ONLY` | `-0.0326 @ 1m` | `-0.35` | `4.4` | `HERMES_SNAPSHOT` | `1.04` | `FAIL (0.3749)` | `0.01` | `-1.9 / -8.8` | `-1.9 / -32.6` | `-15.6` | **PRUNE** |
| `cusum_signal` | `Institutional_Micro` | `Entry` | `TRACK1_OHLCV_ONLY` | `-0.0324 @ 720m` | `-0.20` | `720.0` | `HERMES_SNAPSHOT` | `1.03` | `FAIL (0.8851)` | `0.40` | `+4.9 / -1.9` | `+4.9 / -25.7` | `-15.5` | **REFACTOR** |
| `funding_window_flag` | `Institutional_Deriv` | `Risk-Veto` | `TRACK1_OHLCV_ONLY` | `+0.0000 @ 1m` | `+0.00` | `0.0` | `HERMES_SNAPSHOT` | `1.00` | `FAIL (1.0000)` | `0.29` | `+4.1 / -2.8` | `+4.1 / -26.6` | `+0.0` | **PRUNE** |
| `mlofi_l1_l5` | `Institutional_L2` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `stoikov_microprice_drift` | `Institutional_L2` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `orderbook_absorption` | `Institutional_L2` | `Exit` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `hawkes_intensity_ratio` | `Institutional_Tape` | `Risk-Veto` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `ob_slope_depletion` | `Institutional_L2` | `Risk-Veto` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `trade_sign_ac1` | `Institutional_Tape` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `oi_price_quadrant` | `Institutional_Deriv` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `HERMES_SNAPSHOT` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `oi_to_depth2_fragility` | `Institutional_L2` | `Risk-Veto` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `HERMES_SNAPSHOT` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `perp_spot_divergence` | `Institutional_Cross` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `HERMES_SNAPSHOT` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |
| `cross_exchange_lead_lag` | `Institutional_Cross` | `Entry` | `TRACK2_REQUIRED` | `N/A` | `N/A` | `N/A` | `5S_WATCHER_ONLY` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | **TRACK2_REQUIRED** |

## 2. Detected Multicollinearity Duplicates (`|Spearman rho| >= 0.75`)

| Feature A | Feature B | Spearman rho |
|---|---|---:|
| `bb_pct_b` | `vwap_z` | `+0.8955` |
| `rsi_14` | `bb_pct_b` | `+0.8884` |
| `rsi_14` | `vwap_z` | `+0.8379` |
| `bb_pct_b` | `macd_hist` | `+0.7841` |

## 3. Verdict Distribution Summary

- **ADD (`2`):** `bb_kc_squeeze_rv, kyle_lambda_bps`
- **KEEP (`3`):** `btc_beta, atr_15m_bps, adx_14`
- **REFACTOR (`13`):** `vr4, pe3, funding_rate_bps, ema20_50_spread, cs_funding_z, vwap_z, bns_jump_ratio, di_diff, resid_alpha_4h_bps, bns_signed_jump, hurst_dfa, ker20, cusum_signal`
- **PRUNE (`5`):** `rsi_14, bb_pct_b, macd_hist, vpin_proxy, funding_window_flag`
- **TRACK2_REQUIRED (`10`):** `mlofi_l1_l5, stoikov_microprice_drift, orderbook_absorption, hawkes_intensity_ratio, ob_slope_depletion, trade_sign_ac1, oi_price_quadrant, oi_to_depth2_fragility, perp_spot_divergence, cross_exchange_lead_lag`
