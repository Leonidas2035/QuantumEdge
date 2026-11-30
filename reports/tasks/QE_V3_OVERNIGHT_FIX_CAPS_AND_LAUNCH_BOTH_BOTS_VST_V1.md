# Overnight BingX VST launch

The scalp TP accepts 30–500 VST and retains the 40 VST scalp-profile default. The overnight runner uses a 90 VST unrealized-PnL trigger. Actual net PnL depends on fees, funding and fills. Scalp entry quantity respects the symbol's remaining notional allocation, including existing legs and entry orders.

XRP accepts 50x while retaining the 20x default. At 50x, the emergency stop distance is 1.52%, within the existing 1.60% guard. The full 600 VST basket and 360 VST hedge target 48,000 VST of notional. XRP retains a 50,000 VST per-pair cap and uses a 4,000 VST portfolio margin budget for the shared account. The VST spread gate uses a 35 bps absolute ceiling and a 0.85 spread-to-grid ratio. The signed VST response exposed working-order leverage in the form `50X`. Normalizing it lets XRP count the other bot's working order at its venue-reported leverage. Shared exposure is checked against snapshots, with atomic reservations inside the XRP ledger.

Compileall passed. The targeted suite passed 30 tests with one Hypothesis configuration warning. The VST preflight verified `open-api-vst.bingx.com`, an XRP contract size of 1 and a 19.31 bps spread. The account had no open positions or orders at preflight. Local llama-server returned `health=ok` and Codex login was available.

| Session | Detached PID | Health evidence |
| --- | ---: | --- |
| BNB / LINK / SUI | 258531 | First cycle completed. Local Stage-1 and Codex Stage-2 both returned OK. A SUI long limit order at 25,380 VST sized notional was submitted. |
| XRP DynDCA | 260143 | Restarted gracefully on the same state directory after working-order leverage normalization. The 25.73 bps startup spread passed to signal evaluation, which returned `HURST_ENTRY_FILTER`. |

Both processes use `REAL_TRADING=false` and are scheduled for 600 minutes. BNB/LINK/SUI uses Codex reuse and Local Stage-1. XRP uses the mock director against the real VST demo market and account. Health verification covers startup and the initial decisions. The first SUI order was reported as submitted. The two session reports and logs are runtime artifacts.
