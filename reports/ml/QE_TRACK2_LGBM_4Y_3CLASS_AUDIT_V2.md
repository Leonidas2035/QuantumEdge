# QuantumEdge Track 2 — 4Y 3-Class (SL / TIMEOUT / TP) LightGBM Matrix Audit v2

- **Verdict:** `REJECTED_NO_EDGE_DIAGNOSTIC_READY` (`promoted=False`)
- **DEV-OOF Selected Config:** `12h_all_bars` (`horizon=12h`, `event_filter=none`)
- **Core symbols:** `BNBUSDT,LINKUSDT,AAVEUSDT` (Anchor: `BTCUSDT`, `XRPUSDT` isolated)
- **Zero-Lookahead max diff:** `0.00e+00`

## 4-Config Blind Scorecard (Non-Overlapping 1-Pos/Symbol)
| Config | Head | SL% / TO% / TP% | MC-BSS | LogLoss (Base) | AECE_TP | PBO | SPA p | MN n / WR / PF / EV / DD_R | VST n / WR / PF / EV / DD_R |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `12h_all_bars` | LONG | 54.21/25.73/20.06 | 0.02323 | 0.98015 (1.00371) | 0.01662 | 0.0 | 0.61519 | 1822 / 40.0% / 0.9005 / -7.093 / 152.082 | 1822 / 38.8% / 0.789 / -16.1 / 284.292 |
| `12h_all_bars` | SHORT | 51.01/26.35/22.65 | 0.01621 | 1.01322 (1.03159) | 0.01979 | 0.0 | 0.66667 | 675 / 38.1% / 0.8976 / -6.175 / 56.956 | 675 / 37.0% / 0.7652 / -15.374 / 109.683 |
| `12h_causal_events` | LONG | 54.56/25.43/20.0 | 0.01934 | 0.9812 (1.0011) | 0.01168 | 0.0 | 1.0 | 380 / 36.3% / 0.7886 / -18.196 / 60.094 | 380 / 35.5% / 0.703 / -27.148 / 81.533 |
| `12h_causal_events` | SHORT | 50.78/26.78/22.44 | 0.01482 | 1.01609 (1.03351) | 0.02606 | 0.0 | 0.13493 | 3 / 33.3% / 0.3151 / -75.803 / 1.546 | 3 / 33.3% / 0.2763 / -84.103 / 1.628 |
| `24h_all_bars` | LONG | 63.69/8.23/28.08 | 0.00955 | 0.83194 (0.84953) | 0.01337 | 0.2 | 0.07696 | 7 / 57.1% / 1.6231 / 51.384 / 1.999 | 7 / 57.1% / 1.4763 / 40.97 / 2.063 |
| `24h_all_bars` | SHORT | 60.73/8.19/31.07 | 0.00376 | 0.85965 (0.87126) | 0.02476 | 0.3333 | 0.41229 | 131 / 37.4% / 1.0134 / 1.149 / 25.686 | 131 / 37.4% / 0.9094 / -8.253 / 31.492 |
| `24h_causal_events` | LONG | 64.01/8.03/27.95 | 0.00657 | 0.83203 (0.84453) | 0.01413 | 0.1333 | 0.03648 | 214 / 37.4% / 0.9049 / -6.289 / 14.288 | 214 / 37.4% / 0.7822 / -15.54 / 30.839 |
| `24h_causal_events` | SHORT | 60.49/8.41/31.1 | 0.00196 | 0.86658 (0.87625) | 0.0214 | 0.3333 | 0.0065 | 0 / 0.0% / 0.0 / 0.0 / 0.0 | 0 / 0.0% / 0.0 / 0.0 / 0.0 |

## Winning Config (`12h_all_bars`) Top-10 Features (Gain)
- **LONG:** sin_dow(1002.6), cos_dow(980.36), rv_24h_bps(706.4), btc_dvol(599.86), sin_hour(551.73), btc_rv_24h_bps(510.79), ema20_50_spread_bps(401.0), cos_hour(380.17), vol_ratio_4h_24h(328.18), btc_dvol_z_72h(268.12)
- **SHORT:** sin_dow(945.57), cos_dow(675.68), rv_24h_bps(627.13), vol_ratio_4h_24h(464.02), btc_dvol_z_72h(447.76), btc_dvol(446.32), btc_rv_24h_bps(438.79), sin_hour(367.58), ema20_50_spread_bps(342.37), eth_btc_dvol_spread(336.92)

## Winning Config (`12h_all_bars`) Per-Symbol Blind Breakdown
| Symbol | Head | MC-BSS | LogLoss | MN n | MN PF | MN EV_bps | VST PF | VST EV_bps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BNBUSDT` | LONG | 0.0301 | 0.979 | 777 | 0.8972 | -5.24 | 0.7456 | -14.249 |
| `BNBUSDT` | SHORT | 0.01533 | 1.01919 | 345 | 0.7454 | -11.9 | 0.5968 | -21.004 |
| `LINKUSDT` | LONG | 0.02629 | 0.97477 | 488 | 0.8659 | -10.301 | 0.7644 | -19.291 |
| `LINKUSDT` | SHORT | 0.01552 | 1.0149 | 200 | 0.9897 | -0.694 | 0.8619 | -9.975 |
| `AAVEUSDT` | LONG | 0.01324 | 0.98666 | 557 | 0.9275 | -6.868 | 0.8408 | -15.885 |
| `AAVEUSDT` | SHORT | 0.01781 | 1.00556 | 130 | 1.0068 | 0.584 | 0.9036 | -8.741 |
