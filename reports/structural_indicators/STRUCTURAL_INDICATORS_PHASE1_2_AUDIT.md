# Native Structural Indicators Engine (Phase 1) & 3-Round Offline Tuning Audit (Phase 2)

- **Generated (UTC):** `2026-12-27T19:58:25.103049+00:00`
- **Phase 1–2 Verdict:** **`PARTIAL_PROMOTE_ONLY`**
- **AG-02 Zero-Lookahead Perturbation Max Diff (+40% price / 10x vol):** `0.00e+00`
- **Runtime Dependency:** `100% Native Python/NumPy/Pandas` (`0` TradingView / Pine dependencies)

## 1. Round 1 — Orthogonality (`max |rho|`, `VIF`) & Standalone Physics on `DEV (2022–2024)`

| Asset Group | Feature | Max `|rho|` vs QE | Closest QE Feature | VIF | Collinear Flag |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `BTC` | `m1_shelf_magnet_asym` | `0.521` | `qe_vwap_z` | `1.58` | `NO` |
| `BTC` | `m1_near_short_dist_bps` | `0.616` | `qe_atr_bps` | `2.40` | `NO` |
| `BTC` | `m2_wk_reclaim_sig` | `0.064` | `qe_bb_pct_b` | `1.01` | `NO` |
| `BTC` | `m3_w50_touch_dir` | `0.122` | `qe_bb_pct_b` | `1.03` | `NO` |
| `BTC` | `m4_fvg_in_zone` | `0.089` | `qe_ema20_50_spread` | `1.07` | `NO` |
| `BTC` | `m5_swing_regime` | `0.760` | `qe_ema20_50_spread` | `3.59` | `YES` |
| `BTC` | `m5_swing_exh_caution` | `0.552` | `qe_rsi_14` | `2.43` | `NO` |
| `BTC` | `m6_ribbon_align` | `0.917` | `qe_ema20_50_spread` | `5.48` | `YES` |
| `BTC` | `m6_osc_m_fast` | `0.974` | `qe_rsi_14` | `55.98` | `YES` |
| `ALTS` | `m1_shelf_magnet_asym` | `0.524` | `qe_vwap_z` | `1.56` | `NO` |
| `ALTS` | `m1_near_short_dist_bps` | `0.619` | `qe_atr_bps` | `2.34` | `NO` |
| `ALTS` | `m2_wk_reclaim_sig` | `0.073` | `qe_bb_pct_b` | `1.01` | `NO` |
| `ALTS` | `m3_w50_touch_dir` | `0.107` | `qe_bb_pct_b` | `1.02` | `NO` |
| `ALTS` | `m4_fvg_in_zone` | `0.123` | `qe_ema20_50_spread` | `1.10` | `NO` |
| `ALTS` | `m5_swing_regime` | `0.800` | `qe_ema20_50_spread` | `3.85` | `YES` |
| `ALTS` | `m5_swing_exh_caution` | `0.498` | `qe_rsi_14` | `2.08` | `NO` |
| `ALTS` | `m6_ribbon_align` | `0.918` | `qe_ema20_50_spread` | `6.35` | `YES` |
| `ALTS` | `m6_osc_m_fast` | `0.972` | `qe_rsi_14` | `54.01` | `YES` |

### Standalone Structural Physics (`DEV 2022–2024`)
| Group | Shelf 0–1% 24h Hit% | Shelf x2+ 24h Hit% | Wknd Reclaim->WMid% | Wick50 MFE-MAE (bps) | FVG MFE-MAE (bps) | 4h Swing PF | 4h Ribbon PF | Exh 35% Trim DD Saved (bps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC` | 71.1% | 42.5% | 59.5% (n=84) | -42.3 | -8.3 | 1.052 | 1.018 | +23.2 |
| `ALTS` | 72.4% | 39.3% | 55.7% (n=325) | -31.7 | +13.6 | 1.019 | 1.015 | +47.4 |

## 2. Round 2 — `DEV` Multi-Pass Tuning & 5-Component Statistical Firewall

| Group | Trials | Selected DEV Winner | Playbook | DEV Trades | DEV PF | DEV Net PnL | PurgedCV SR | PBO (<0.25) | DSR (>=0.95) | SPA p | Holm p |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC` | 29 | `Playbook_C_Weekend_Sweep_Tactical_sw12_30_k1.05` | `Playbook_C_Weekend_Sweep_Tactical` | 39 | 1.152 | +113.64 | +0.035 | `0.167` | `0.136` | `0.7711` | `1.0000` |
| `ALTS` | 29 | `Playbook_C_Weekend_Sweep_Tactical_sw10_21_k0.85` | `Playbook_C_Weekend_Sweep_Tactical` | 112 | 1.293 | +673.68 | +0.043 | `0.091` | `0.448` | `0.2339` | `1.0000` |

## 3. Round 3 — Frozen `BLIND OOS` Validation (`2025–2026` 4Y 1h & `355d 1m BLIND 35%`)

| Group | Window | Venue / Order Mode | Trades | WR% | PF | Net PnL (VST) | Avg bps | MaxDD | LIMIT vs MARKET Gain |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC` | `4Y_1H_BLIND_2025_2026` | `BINGX_MAINNET_LIMIT` | 23 | 39.1% | **0.904** | **-42.18** | -8.76 | 129.27 | — |
| `BTC` | `4Y_1H_BLIND_2025_2026` | `BINGX_VST_LIMIT` | 23 | 39.1% | **0.816** | **-89.08** | -16.26 | 143.09 | — |
| `BTC` | `4Y_1H_BLIND_2025_2026` | `BINGX_VST_MARKET` | 25 | 40.0% | **0.582** | **-259.66** | -58.99 | 307.18 | — |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_LIMIT` | 5 | 20.0% | **0.477** | **-60.79** | -57.08 | 116.22 | +9.00 |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_MARKET` | 5 | 20.0% | **0.424** | **-69.79** | -62.29 | 121.14 | — |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_STRESS_LIMIT` | 5 | 20.0% | **0.460** | **-65.16** | -61.50 | 120.58 | +11.24 |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_STRESS_MARKET` | 5 | 20.0% | **0.400** | **-76.40** | -68.09 | 127.32 | — |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_VST_LIMIT` | 5 | 20.0% | **0.463** | **-64.24** | -60.71 | 119.66 | +11.00 |
| `BTC` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_VST_MARKET` | 5 | 20.0% | **0.404** | **-75.24** | -67.15 | 126.19 | — |
| `ALTS` | `4Y_1H_BLIND_2025_2026` | `BINGX_MAINNET_LIMIT` | 79 | 32.9% | **0.623** | **-701.37** | -41.88 | 757.79 | — |
| `ALTS` | `4Y_1H_BLIND_2025_2026` | `BINGX_VST_LIMIT` | 72 | 27.8% | **0.427** | **-1122.46** | -81.35 | 1122.46 | — |
| `ALTS` | `4Y_1H_BLIND_2025_2026` | `BINGX_VST_MARKET` | 89 | 30.3% | **0.413** | **-1512.93** | -85.58 | 1574.06 | — |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_LIMIT` | 18 | 27.8% | **0.278** | **-292.34** | -79.26 | 292.34 | +16.78 |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_MARKET` | 20 | 30.0% | **0.320** | **-309.12** | -79.66 | 309.11 | — |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_STRESS_LIMIT` | 18 | 27.8% | **0.269** | **-304.59** | -82.68 | 304.59 | +27.15 |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_MAINNET_STRESS_MARKET` | 20 | 30.0% | **0.297** | **-331.74** | -84.97 | 331.74 | — |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_VST_LIMIT` | 18 | 27.8% | **0.213** | **-330.00** | -94.78 | 330.00 | +70.35 |
| `ALTS` | `355D_1M_BLIND_OOS_35PCT` | `BINGX_VST_MARKET` | 20 | 25.0% | **0.214** | **-400.35** | -106.00 | 400.34 | — |

## 4. Final Per-Indicator Promotion Matrix for Phase 3 Agent Integration

| Module | `BTC` Verdict | `ALTS` Verdict |
| :--- | :--- | :--- |
| `M1_UnmitigatedLiquidityShelves` | **`PROMOTE_ENTRY_AND_TP`** | **`PROMOTE_ENTRY_AND_TP`** |
| `M2_CmeWeekendRangeTracker` | **`PROMOTE_ENTRY_AND_TP`** | **`PROMOTE_ENTRY_AND_TP`** |
| `M3_AnomalousWick50Levels` | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** |
| `M4_CausalFvgZones` | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** |
| `M5_GlobalSwingChannel_Regime` | **`PROMOTE_REGIME_GATE`** | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** |
| `M5_GlobalSwingExhaustion` | **`PROMOTE_EXIT_CAUTION_ONLY`** | **`PROMOTE_EXIT_CAUTION_ONLY`** |
| `M6_GoTrendRibbon` | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** | **`PRUNE_COLLINEAR_OR_NO_OOS_EDGE`** |
| `M6_OscillatorDivergences` | **`PROMOTE_EXIT_CAUTION_ONLY`** | **`PROMOTE_EXIT_CAUTION_ONLY`** |
