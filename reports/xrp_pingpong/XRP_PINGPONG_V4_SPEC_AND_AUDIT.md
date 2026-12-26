# XRPUSDT Adaptive Daily-ATR 30-Slot Bilateral Ping-Pong v4 — Spec & Offline Audit

- **Generated (UTC):** `2026-12-26T20:23:05.325809+00:00`
- **Phase 1 Verdict:** **`NO_EDGE_NEEDS_CALIBRATION`**
- **Daily ATR Zero-Lookahead Diff (+40% future bar perturbation):** `0.00e+00`
- **Safety Flags:** `REAL_TRADING=false`, `LIVE_EXECUTION_ENABLED=False`, `LIVE_EMERGENCY_HEDGE_ENABLED=False`
- **L2 Backtest Source:** `HISTORICAL_PROXY` (offline L2 absent; wall gating neutralized honestly)

## 1. Parameter Provenance (Historical vs Option A vs Proposed Calibratable)

| Parameter | Value | Category | Notes |
| :--- | :--- | :--- | :--- |
| `long_slot_count / short_slot_count` | 15 / 15 (30 total) | `HISTORICAL_BASELINE` | Bilateral 30-slot Ping-Pong topology (XRP-LONG-01..15, XRP-SHORT-01..15). |
| `pair_budget_vst` | 1000.0 VST | `HISTORICAL_BASELINE` | Allocated strategy risk/margin budget on BingX VST. |
| `target_net_profit_usd` | $1.00 net + fees + funding | `HISTORICAL_BASELINE` | Minimum algebraic net profit per completed Maker-Maker slot cycle. |
| `reserve_credit_pct` | 100% of positive realized net PnL | `HISTORICAL_BASELINE` | Append-only ReserveLedger; never absorbs trading losses; withdrawal requires HermesAuthorization. |
| `slot_notional_usd` | 300.0 USD (dynamic qty = floor(300 / P)) | `APPROVED_OPTION_A` | Replaces historical fixed 1,500 XRP slot so exposure stays constant across $0.50-$3.00. |
| `max_effective_leverage_side` | 5.0x vs $1,000 budget | `APPROVED_OPTION_A` | 15 x $300 = $4,500 = 4.5x side notional; blocks expansion above 5.0x. |
| `hedge_basis` | SYMMETRIC_NET_50PCT | `APPROVED_OPTION_A` | Replaces one-sided short-only hedge: hedges 50% of abs(long_open_qty - short_open_qty). |
| `crisis_trigger_boundary` | grid_level_15_breached AND atr_breakout > 1.25 * ATR_1D | `APPROVED_OPTION_A` | Replaces orderbook tick-15 trigger with outer grid boundary + Daily ATR breakout. |
| `max_pair_drawdown_vst` | 300.0 VST (-30% of $1,000 budget) | `APPROVED_OPTION_A` | Hard CROSS-margin drawdown circuit breaker excluding protected ReserveLedger. |
| `atr_period` | 14 (closed Daily candles only) | `PROPOSED_OPTION_A` | Calibratable Wilder Daily ATR lookback period (strictly ts_close <= t0). |
| `k_step` | 0.08 | `PROPOSED_OPTION_A` | Calibratable grid spacing factor; 15 levels cover 1.20 * ATR_1D per side. |
| `min_step_bps / max_step_bps` | 38.0 / 120.0 bps | `PROPOSED_OPTION_A` | Min 38 bps guarantees Maker-Maker TP >= $1.00 net on $300 slot. |
| `spread_step_mult` | 1.5 | `PROPOSED_OPTION_A` | Ensures step >= 1.5 * live_spread_bps (e.g. >= 42 bps on 28 bps VST spread). |
| `k_recenter` | 0.65 | `PROPOSED_OPTION_A` | Safe auto-recenter trigger distance as fraction of Daily ATR. |
| `rearm_cooldown_sec` | 60.0 s | `PROPOSED_OPTION_A` | Minimum cooldown after CLOSED reconciliation before a slot may re-arm. |
| `wall_multiplier` | 3.0x median top-15 depth | `PROPOSED_OPTION_A` | Orderbook L15 wall detection threshold relative to median level size. |

## 2. Exact Option A Exposure Verification (`$0.50` – `$3.00`)

| XRP Price | Opt A Qty | Opt A Side (15) | Opt A Gross (30) | Opt A Eff Lev | Opt A 50x Margin | Within Cap | Hist Qty (1500) | Hist Side (15) | Hist Eff Lev | Hist Within Cap |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `$0.50` | 600 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $11,250 | 11.25x | NO |
| `$0.80` | 375 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $18,000 | 18.00x | NO |
| `$1.00` | 300 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $22,500 | 22.50x | NO |
| `$1.50` | 200 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $33,750 | 33.75x | NO |
| `$2.00` | 150 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $45,000 | 45.00x | NO |
| `$3.00` | 100 | $4,500 | $9,000 | 4.50x | $180.00 | YES | 1500 | $67,500 | 67.50x | NO |

## 3. Exact Algebraic Maker TP Verification (`P=0.8000, Q=375, f=2 bps, T=$1.00`)

- **LONG:** `P_x = 0.8030` (`ROUND_CEILING`) -> realized net = **`$1.00477500`** (>= `$1.00`)
- **SHORT:** `P_x = 0.7970` (`ROUND_FLOOR`) -> realized net = **`$1.00522500`** (>= `$1.00`)

## 4. BingX Hedge Mode Virtual-Slot Accounting Note

BingX Perpetual Futures Hedge Mode exposes 2 aggregate position records (`LONG`, `SHORT`) per symbol. 
This engine maps 30 persistent virtual slots (`XRP-LONG-01..15`, `XRP-SHORT-01..15`) onto those 2 aggregate sides via 
`reconcile_virtual_slots_to_exchange()`, enforcing `sum(open slot filled_qty) == exchange_side_qty` per side.

## 5. 355d Native 1m BingX Audit (`DEV 65% / 72h purge / BLIND OOS 35%`)

### BINGX_MAINNET (1.4 bps)
*Benchmark `DynDCA v3 P4`:* Total Net PnL `+617.0` | PF `1.04` | MaxDD `2227.4`

| Config | Window | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Gross | Fees | Funding | PF | MaxDD | Calmar | Cycles | Avg Dur (m) | Reserve | Recenters | Crises (DD/L15) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `option_a_baseline` | `FULL_355D` | +5125.41 | -6719.59 | **-1594.18** | -1048.53 | 545.37 | +0.28 | 0.763 | 1898.50 | -0.840 | 4030 | 804.9 | 5132.11 | 285 | 21 (21/0) |
| `option_a_baseline` | `DEV_65PCT` | +3658.87 | -4975.39 | **-1316.51** | -926.55 | 395.01 | -5.04 | 0.736 | 1482.07 | -0.888 | 2911 | 881.3 | 3665.57 | 221 | 15 (15/0) |
| `option_a_baseline` | `BLIND_OOS_35PCT` | +1363.60 | -1866.32 | **-502.72** | -352.92 | 143.99 | +5.80 | 0.731 | 886.03 | -0.567 | 1046 | 582.0 | 1363.60 | 59 | 6 (6/0) |
| `option_a_conservative` | `FULL_355D` | +5042.03 | -6309.31 | **-1267.29** | -726.60 | 540.55 | +0.14 | 0.799 | 1650.29 | -0.768 | 4012 | 778.0 | 5048.92 | 290 | 20 (19/1) |
| `option_a_conservative` | `DEV_65PCT` | +3524.33 | -4791.90 | **-1267.56** | -880.55 | 390.49 | -3.48 | 0.736 | 1332.60 | -0.951 | 2883 | 834.0 | 3531.22 | 226 | 15 (14/1) |
| `option_a_conservative` | `BLIND_OOS_35PCT` | +1384.84 | -1782.31 | **-397.47** | -249.16 | 144.21 | +4.10 | 0.777 | 764.35 | -0.520 | 1049 | 538.6 | 1384.84 | 62 | 6 (6/0) |
| `historical_fixed_1500` | `FULL_355D` | +11079.49 | -34017.03 | **-22937.54** | -13169.27 | 9794.92 | -26.65 | 0.367 | 22959.44 | -0.999 | 10228 | 52.7 | 11079.49 | 193 | 99 (99/0) |
| `historical_fixed_1500` | `DEV_65PCT` | +8518.13 | -26276.45 | **-17758.32** | -10020.01 | 7778.81 | -40.50 | 0.376 | 19298.64 | -0.920 | 7801 | 54.5 | 8518.13 | 145 | 75 (75/0) |
| `historical_fixed_1500` | `BLIND_OOS_35PCT` | +2364.66 | -7517.04 | **-5152.37** | -3338.62 | 1818.06 | -4.30 | 0.317 | 5450.25 | -0.945 | 2233 | 46.9 | 2364.66 | 47 | 23 (23/0) |

### BINGX_VST (28 bps)
*Benchmark `DynDCA v3 P4`:* Total Net PnL `-346.6` | PF `0.98` | MaxDD `2488.3`

| Config | Window | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Gross | Fees | Funding | PF | MaxDD | Calmar | Cycles | Avg Dur (m) | Reserve | Recenters | Crises (DD/L15) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `option_a_baseline` | `FULL_355D` | +3272.28 | -6101.00 | **-2828.73** | -2479.40 | 350.07 | -0.74 | 0.537 | 2981.38 | -0.949 | 2443 | 1189.3 | 3276.97 | 289 | 19 (18/1) |
| `option_a_baseline` | `DEV_65PCT` | +2318.33 | -4556.75 | **-2238.42** | -1990.22 | 254.90 | -6.70 | 0.509 | 2345.99 | -0.954 | 1743 | 1306.5 | 2323.02 | 226 | 14 (13/1) |
| `option_a_baseline` | `BLIND_OOS_35PCT` | +872.37 | -1671.75 | **-799.38** | -704.21 | 91.26 | +3.91 | 0.522 | 992.47 | -0.805 | 639 | 898.0 | 872.37 | 59 | 5 (5/0) |
| `option_a_conservative` | `FULL_355D` | +2881.89 | -5634.16 | **-2752.27** | -2445.52 | 303.46 | +3.29 | 0.512 | 2942.25 | -0.935 | 2137 | 1468.7 | 2886.58 | 294 | 17 (16/1) |
| `option_a_conservative` | `DEV_65PCT` | +2015.51 | -4232.20 | **-2216.68** | -1998.33 | 221.18 | -2.82 | 0.477 | 2256.70 | -0.982 | 1532 | 1591.7 | 2020.20 | 230 | 13 (12/1) |
| `option_a_conservative` | `BLIND_OOS_35PCT` | +858.07 | -1595.54 | **-737.47** | -647.01 | 89.64 | +0.82 | 0.538 | 995.99 | -0.740 | 619 | 917.4 | 858.07 | 60 | 5 (5/0) |
| `historical_fixed_1500` | `FULL_355D` | +3913.71 | -37473.26 | **-33559.55** | -29174.50 | 4398.43 | -13.37 | 0.131 | 33560.46 | -1.000 | 3623 | 169.1 | 3923.48 | 200 | 94 (94/0) |
| `historical_fixed_1500` | `DEV_65PCT` | +2860.62 | -29907.17 | **-27046.55** | -23664.35 | 3405.35 | -23.15 | 0.129 | 27794.66 | -0.973 | 2632 | 182.3 | 2870.30 | 151 | 71 (71/0) |
| `historical_fixed_1500` | `BLIND_OOS_35PCT` | +965.83 | -7182.69 | **-6216.86** | -5345.54 | 883.39 | -12.06 | 0.135 | 6440.05 | -0.965 | 900 | 136.2 | 965.83 | 49 | 22 (22/0) |

## 6. 4-Year Multi-Cycle 1h Audit (`2022–2026` + Real 8h Funding)

### BINGX_MAINNET (1.4 bps)
| Config | Epoch | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Fees | Funding | PF | MaxDD | Cycles | Crises |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `option_a_baseline` | `E1_2022_BEAR` | +7974.70 | -9370.63 | **-1395.93** | 704.21 | +2.00 | 0.856 | 2096.34 | 4820 | 29 |
| `option_a_baseline` | `E2_2023_RECOVERY` | +6420.56 | -8046.09 | **-1625.53** | 721.03 | -43.38 | 0.798 | 2800.54 | 5020 | 24 |
| `option_a_baseline` | `E3_2024_ETF_HALVING` | +6900.83 | -12690.28 | **-5789.45** | 727.65 | -46.30 | 0.544 | 6609.06 | 4736 | 34 |
| `option_a_baseline` | `E4_2025_2026_INSTITUTIONAL` | +13049.30 | -18486.59 | **-5437.28** | 1324.25 | -51.32 | 0.706 | 5883.47 | 9186 | 55 |
| `option_a_baseline` | `FULL_4Y_TOTAL` | +34277.72 | -48297.93 | **-14020.21** | 3462.38 | -137.97 | 0.712 | 14520.63 | 23681 | 142 |
| `option_a_conservative` | `E1_2022_BEAR` | +6258.58 | -8167.67 | **-1909.09** | 546.41 | +12.52 | 0.766 | 2428.13 | 3894 | 26 |
| `option_a_conservative` | `E2_2023_RECOVERY` | +5031.30 | -5091.62 | **-60.31** | 540.75 | -45.38 | 0.988 | 1236.04 | 3993 | 20 |
| `option_a_conservative` | `E3_2024_ETF_HALVING` | +5929.54 | -8192.07 | **-2262.53** | 561.68 | -5.70 | 0.724 | 3245.53 | 4017 | 27 |
| `option_a_conservative` | `E4_2025_2026_INSTITUTIONAL` | +11237.21 | -15562.41 | **-4325.20** | 1104.71 | -35.02 | 0.722 | 4828.97 | 7942 | 49 |
| `option_a_conservative` | `FULL_4Y_TOTAL` | +28556.37 | -36588.42 | **-8032.06** | 2748.54 | -70.49 | 0.781 | 8507.90 | 19874 | 122 |
| `historical_fixed_1500` | `E1_2022_BEAR` | +6013.93 | -22759.60 | **-16745.67** | 2314.86 | +30.66 | 0.284 | 16868.04 | 5558 | 67 |
| `historical_fixed_1500` | `E2_2023_RECOVERY` | +6484.89 | -19645.51 | **-13160.63** | 2326.34 | -92.41 | 0.348 | 13406.47 | 5950 | 48 |
| `historical_fixed_1500` | `E3_2024_ETF_HALVING` | +6311.74 | -37693.28 | **-31381.54** | 3378.11 | -217.61 | 0.248 | 33708.16 | 5917 | 67 |
| `historical_fixed_1500` | `E4_2025_2026_INSTITUTIONAL` | +8555.20 | -121012.81 | **-112457.61** | 14583.98 | -400.47 | 0.117 | 112761.85 | 7888 | 218 |
| `historical_fixed_1500` | `FULL_4Y_TOTAL` | +27331.15 | -201225.52 | **-173894.37** | 22606.58 | -672.06 | 0.183 | 174230.39 | 25302 | 400 |

### BINGX_VST (28 bps)
| Config | Epoch | Realized Cycles PnL | Crisis/End Unwind | Total Net PnL | Fees | Funding | PF | MaxDD | Cycles | Crises |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `option_a_baseline` | `E1_2022_BEAR` | +6341.51 | -11207.11 | **-4865.60** | 574.99 | +7.79 | 0.566 | 5183.79 | 3706 | 30 |
| `option_a_baseline` | `E2_2023_RECOVERY` | +4950.96 | -7635.94 | **-2684.98** | 548.89 | -28.32 | 0.649 | 3557.04 | 3683 | 22 |
| `option_a_baseline` | `E3_2024_ETF_HALVING` | +5677.06 | -12735.11 | **-7058.05** | 593.75 | -22.02 | 0.446 | 7542.02 | 3712 | 33 |
| `option_a_baseline` | `E4_2025_2026_INSTITUTIONAL` | +9496.81 | -18102.54 | **-8605.73** | 976.57 | -45.78 | 0.525 | 8823.09 | 6401 | 52 |
| `option_a_baseline` | `FULL_4Y_TOTAL` | +26406.94 | -49402.87 | **-22995.93** | 2681.55 | -87.17 | 0.535 | 23243.79 | 17437 | 137 |
| `option_a_conservative` | `E1_2022_BEAR` | +5052.57 | -7903.67 | **-2851.10** | 434.64 | +14.17 | 0.639 | 3053.19 | 3021 | 25 |
| `option_a_conservative` | `E2_2023_RECOVERY` | +3922.20 | -4565.56 | **-643.35** | 399.20 | -43.40 | 0.859 | 1398.71 | 2930 | 16 |
| `option_a_conservative` | `E3_2024_ETF_HALVING` | +4736.19 | -8241.33 | **-3505.13** | 441.85 | +0.28 | 0.575 | 4120.09 | 3051 | 26 |
| `option_a_conservative` | `E4_2025_2026_INSTITUTIONAL` | +8114.20 | -14637.62 | **-6523.43** | 784.70 | -37.13 | 0.554 | 6935.14 | 5445 | 45 |
| `option_a_conservative` | `FULL_4Y_TOTAL` | +21880.37 | -34996.51 | **-13116.13** | 2054.22 | -62.52 | 0.625 | 13512.36 | 14457 | 112 |
| `historical_fixed_1500` | `E1_2022_BEAR` | +4803.18 | -24553.60 | **-19750.42** | 1955.64 | +43.65 | 0.196 | 19867.99 | 4455 | 65 |
| `historical_fixed_1500` | `E2_2023_RECOVERY` | +4599.02 | -19237.89 | **-14638.88** | 1768.71 | -124.87 | 0.258 | 14837.33 | 4210 | 47 |
| `historical_fixed_1500` | `E3_2024_ETF_HALVING` | +4531.15 | -40881.67 | **-36350.52** | 2788.20 | -230.93 | 0.185 | 37811.65 | 4249 | 68 |
| `historical_fixed_1500` | `E4_2025_2026_INSTITUTIONAL` | +6036.82 | -133889.89 | **-127853.07** | 11900.64 | -408.11 | 0.080 | 128008.94 | 5523 | 215 |
| `historical_fixed_1500` | `FULL_4Y_TOTAL` | +19998.90 | -218376.44 | **-198377.55** | 18427.43 | -710.79 | 0.129 | 198543.02 | 18479 | 395 |

## 7. Phase 1 Go/No-Go Gate & Root-Cause Breakdown

- **Gate Verdict:** **`NO_EDGE_NEEDS_CALIBRATION`**
- `Option A Baseline (355d 1m Mainnet)`: Net=`-1594.18` (>617? `False`), PF=`0.763` (>=1.20? `False`), MaxDD=`1898.50` (<=1500? `False`), Blind OOS=`-502.72` (>0? `False`)
- `Option A Conservative (355d 1m Mainnet)`: Net=`-1267.29` (>617? `False`), PF=`0.799` (>=1.20? `False`), MaxDD=`1650.29` (<=1500? `False`), Blind OOS=`-397.47` (>0? `False`)

### Root-Cause Decomposition (`Option A Baseline, 355d 1m Mainnet`)
- Cycle realized PnL (gross-maker): **`+5125.41`** across `4030` completed cycles (`Reserve=5132.11`)
- Crisis / End-of-window unwind cost: **`-6719.59`** across `21` crises (`DD=21`, `L15+ATR=0`)
- Total Fees Paid: **`545.37`** | Total Funding Paid (+=cost): **`+0.28`**
- Accounting Identity Check (`total - (gross - fees - funding)`): `0.000000`
