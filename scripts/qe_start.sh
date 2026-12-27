#!/usr/bin/env bash
set -euo pipefail

# QuantumEdge Hybrid Terminal Launcher (STRICTLY SANDBOX / BINGX VST DEMO ONLY)
REPO_DIR="/home/layman/QuantumEdge"
cd "$REPO_DIR"
export PATH="/home/layman/.local/bin:$PATH"
export REAL_TRADING=false
export QE_VENUE_ID=BINGX_VST

MODE="hermes-local"
AGY_MODEL="gemini-helium-medium"
DURATION_MIN="240"
MISSION_PROMPT=""
NO_CRITIC=0
SYMBOLS="BNBUSDT,LINKUSDT,AAVEUSDT"
ANCHOR_SYMBOLS="BTCUSDT"
ALLOCATED_BUDGET_VST="10000"
MAX_RISK_VST="50"
ENTRY_MECHANICS="single"
PORTFOLIO_HEAT_CAP_R="3.0"
CLOUD_CANDLE_TF="30m"
CLOUD_STARTUP_DELAY_SEC="120"
NO_NEW_ENTRIES_CUTOFF_MIN=""

usage() {
  cat <<'EOF'
Usage: scripts/qe_start.sh [--mode hermes-local|local-3model|cloud-hybrid|agy-cloud|hybrid-helium-webp] [--model gemini-helium-medium] [--cloud-candle-tf 15m|30m] [--cloud-startup-delay-sec 120] [--duration-min 240] [--symbols BNBUSDT,LINKUSDT,AAVEUSDT] [--anchor-symbols BTCUSDT] [--allocated-budget-vst 10000] [--prompt "..."] [--no-critic]

Modes:
  hermes-local       (Default, recommended) GPU :8081 Director + CPU :8082 Critic ONLY (no :8083 vision strategist; saves ~10 GiB RAM)
  local-3model       GPU :8081 Director + CPU :8082 Critic + CPU :8083 Vision Strategist (0% cloud quota)
  cloud-hybrid       GPU :8081 Director + CPU :8082 Critic + agy-cli gemini-4-hydrogen-high Strategist
  agy-cloud          Direct agy CLI (gemini-helium-medium) on 5m candle close (:00:05, :05:05, ... UTC); local LLMs off blocking path
  hybrid-helium-webp 2-Local + 1-Cloud 3-phase: 120s local recon -> forced kickoff -> sleep until ALARM or UTC candle close + 15s
Options:
  --model <ID>                 Model ID for agy-cloud / hybrid-helium-webp (default: gemini-helium-medium)
  --cloud-candle-tf <15m|30m>  UTC candle-close cadence for hybrid-helium-webp (default: 30m)
  --cloud-startup-delay-sec N  Local recon warmup seconds before forced Cloud kickoff (default: 120)
  --symbols <CSV>              Owned tradable symbols (default: BNBUSDT,LINKUSDT,AAVEUSDT)
  --anchor-symbols <CSV>       Read-only anchor symbols (default: BTCUSDT; never tradable/cancelled/closed)
  --allocated-budget-vst <N>   Isolated virtual budget in VST for ACC_RISK/DD/CPPI (default: 10000)
  --no-critic                  Skip CPU Critic (:8082) — run GPU Director (:8081) alone for A/B comparison
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --model)
      AGY_MODEL="${2:-gemini-helium-medium}"
      shift 2
      ;;
    --duration-min)
      DURATION_MIN="${2:-240}"
      shift 2
      ;;
    --symbols)
      SYMBOLS="${2:-BNBUSDT,LINKUSDT,AAVEUSDT}"
      shift 2
      ;;
    --anchor-symbols)
      ANCHOR_SYMBOLS="${2:-BTCUSDT}"
      shift 2
      ;;
    --allocated-budget-vst)
      ALLOCATED_BUDGET_VST="${2:-10000}"
      shift 2
      ;;
    --max-risk-vst)
      MAX_RISK_VST="${2:-50}"
      shift 2
      ;;
    --entry-mechanics)
      ENTRY_MECHANICS="${2:-single}"
      shift 2
      ;;
    --portfolio-heat-cap-r)
      PORTFOLIO_HEAT_CAP_R="${2:-3.0}"
      shift 2
      ;;
    --cloud-candle-tf)
      CLOUD_CANDLE_TF="${2:-30m}"
      shift 2
      ;;
    --cloud-startup-delay-sec)
      CLOUD_STARTUP_DELAY_SEC="${2:-120}"
      shift 2
      ;;
    --no-new-entries-before-end-min)
      NO_NEW_ENTRIES_CUTOFF_MIN="${2:-}"
      shift 2
      ;;
    --prompt)
      MISSION_PROMPT="${2:-}"
      shift 2
      ;;
    --no-critic)
      NO_CRITIC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  hermes-local|local-3model|cloud-hybrid|agy-cloud|hybrid-helium-webp) ;;
  *)
    echo "ERROR: Invalid --mode '$MODE' (expected hermes-local | local-3model | cloud-hybrid | agy-cloud | hybrid-helium-webp)" >&2
    exit 2
    ;;
esac

if [ "$MODE" = "agy-cloud" ]; then
  NO_CRITIC=1
fi

RUN_DIR="/dev/shm/quantumedge/qe_hermes_hybrid_4h"
REP_DIR="$REPO_DIR/reports/hermes_hybrid_4h"
HERMES_DIR="$REPO_DIR/runtime/hermes_live_director_home"
TOKEN_FILE="/dev/shm/quantumedge/policy_bridge.token"

wait_health() {
  local port="$1"
  local label="$2"
  for i in $(seq 1 60); do
    if curl -sf --max-time 2 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[OK] ${label} (:${port}) healthy (${i}s)"
      return 0
    fi
    sleep 1
  done
  echo "ERROR: ${label} (:${port}) did not become healthy within 60s." >&2
  return 1
}

echo "[1/5] Ensuring required local LLM services for mode=${MODE} (no_critic=${NO_CRITIC})..."
if [ "$MODE" = "agy-cloud" ]; then
  echo "[OK] mode=agy-cloud: local LLMs (:8081/:8082/:8083) stay off the blocking trading path."
elif [ "$NO_CRITIC" -eq 1 ]; then
  systemctl --user start qe-local-llm-gpu.service
  wait_health 8081 "GPU Director LLM"
else
  systemctl --user start qe-local-llm-gpu.service qe-local-llm-cpu.service
  wait_health 8081 "GPU Director LLM"
  wait_health 8082 "CPU Risk Critic LLM"
fi

if [ "$MODE" = "local-3model" ]; then
  systemctl --user start qe-local-llm-vision-cpu.service
  wait_health 8083 "CPU Vision Strategist LLM"
fi

echo "[2/5] Stopping any stale daemon/director processes..."
bash "$REPO_DIR/scripts/qe_stop.sh" --bot-only >/dev/null 2>&1 || true
if ss -tln 2>/dev/null | grep -q ":8765 "; then
  echo "ERROR: Port :8765 is still occupied after cleanup." >&2
  exit 1
fi

echo "[3/5] Verifying owned BingX VST symbols (${SYMBOLS}) are FLAT (ignoring external bots)..."
VST_RAW=$(REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. .venv/bin/python tools/qe_harness_cli.py status)
VST_CHECK=$(printf '%s' "$VST_RAW" | OWNED_SYMBOLS="$SYMBOLS" .venv/bin/python -c '
import json, os, sys
st = json.load(sys.stdin)
owned = {s.strip().upper() for s in os.environ.get("OWNED_SYMBOLS", "").split(",") if s.strip()}
owned_pos = [p for p in (st.get("open_positions") or []) if str(p.get("symbol") or "").upper() in owned and float(p.get("contracts") or 0) > 0]
owned_ords = [o for o in (st.get("open_orders") or []) if str(o.get("symbol") or "").upper() in owned]
ext_pos = [str(p.get("symbol") or "").upper() for p in (st.get("open_positions") or []) if str(p.get("symbol") or "").upper() not in owned and float(p.get("contracts") or 0) > 0]
eq = (st.get("balance_vst") or {}).get("equity")
print(json.dumps({"owned_pos": len(owned_pos), "owned_ords": len(owned_ords), "ignored_external_pos": ext_pos, "account_equity": eq}))
')
echo "  VST Status (owned scope): $VST_CHECK"
POS_CNT=$(printf '%s' "$VST_CHECK" | .venv/bin/python -c 'import json,sys; d=json.load(sys.stdin); print(d["owned_pos"]+d["owned_ords"])')
if [ "${POS_CNT:-0}" -ne 0 ]; then
  echo "ERROR: Owned symbols (${SYMBOLS}) are not FLAT ($VST_CHECK). Run scripts/qe_stop.sh first." >&2
  exit 1
fi

mkdir -p "$RUN_DIR" "$REP_DIR/journal_backup" "$HERMES_DIR"
chmod 700 "$HERMES_DIR"
rm -f "$TOKEN_FILE" "$RUN_DIR/daemon.log" "$RUN_DIR/director.log" "$RUN_DIR/events.jsonl" \
  "$RUN_DIR/trading_journal.json" "$RUN_DIR/trading_journal.md" \
  /dev/shm/quantumedge/journal/trading_journal.json /dev/shm/quantumedge/journal/trading_journal.md

DAEMON_DURATION=$((DURATION_MIN + 5))
if [ -z "$NO_NEW_ENTRIES_CUTOFF_MIN" ]; then
  NO_NEW_ENTRIES_CUTOFF_MIN=$(( DURATION_MIN / 5 ))
  if [ "$NO_NEW_ENTRIES_CUTOFF_MIN" -lt 3 ]; then
    NO_NEW_ENTRIES_CUTOFF_MIN=3
  elif [ "$NO_NEW_ENTRIES_CUTOFF_MIN" -gt 15 ]; then
    NO_NEW_ENTRIES_CUTOFF_MIN=15
  fi
fi
CRITIC_ARGS=()
if [ "$NO_CRITIC" -eq 0 ]; then
  CRITIC_ARGS=(
    --enable-local-critic
    --local-critic-url http://127.0.0.1:8082/v1
    --local-critic-model qwen3.5-4b
    --local-critic-timeout-sec 8.0
  )
else
  CRITIC_ARGS=()
fi
STRAT_ARGS=()
if [ "$MODE" = "local-3model" ]; then
  STRAT_ARGS=(
    --enable-hourly-strategist
    --strategist-transport local-vision-http
    --strategist-url http://127.0.0.1:8083/v1
    --strategist-cooldown-sec 1800
  )
elif [ "$MODE" = "cloud-hybrid" ]; then
  STRAT_ARGS=(
    --enable-hourly-strategist
    --strategist-transport agy-cli
    --strategist-model gemini-4-hydrogen-high
    --strategist-cooldown-sec 3300
  )
fi

# Compute Shark leg capacity dynamically from owned SYMBOLS: max(6, 2 * count(SYMBOLS))
SYM_COUNT=$(echo "$SYMBOLS" | tr ',' '\n' | sed '/^[[:space:]]*$/d' | wc -l | tr -d ' ')
MAX_OPEN_LEGS=$(( SYM_COUNT * 2 ))
if [ "$MAX_OPEN_LEGS" -lt 6 ]; then
  MAX_OPEN_LEGS=6
fi

echo "[4/5] Launching QE Daemon (detached, duration=${DAEMON_DURATION}m, mode=${MODE}, symbols=${SYMBOLS}, max_open_legs=${MAX_OPEN_LEGS})..."
setsid -f env REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. \
  .venv/bin/python -u -m tools.run_vst_session \
    --live-vst --mode event-driven --director-mode external-tui \
    --policy-bridge-port 8765 --policy-bridge-token-file "$TOKEN_FILE" \
    --tier2-max-charts-per-turn 2 \
    --trading-style shark-lock-ddn --margin-mode CROSS \
    --symbols "$SYMBOLS" \
    --anchor-symbols "$ANCHOR_SYMBOLS" \
    --allocated-budget-vst "$ALLOCATED_BUDGET_VST" \
    --duration-minutes "$DAEMON_DURATION" --cycle-interval-sec 60 --min-wakeup-interval-sec 30 \
    --protection-interval-sec 5 --protection-idle-interval-sec 10 \
    --max-leverage 25 --shark-margin-vst 400 --max-margin-vst 800 --max-notional-vst 20000 --max-open-legs "$MAX_OPEN_LEGS" \
    --pair-capital-budget-vst 2000 --risk-per-trade-r-pct 0.05 --max-risk-vst "$MAX_RISK_VST" --max-effective-leverage-per-pair 10 --max-pair-loss-vst 200 \
    --entry-mechanics "$ENTRY_MECHANICS" --portfolio-heat-cap-r "$PORTFOLIO_HEAT_CAP_R" \
    --snapshot-format v45 --enable-external-signal-feeds \
    --stale-limit-hard-ttl-sec 7200 --limit-runaway-bps 45 --no-new-entries-before-end-min "$NO_NEW_ENTRIES_CUTOFF_MIN" \
    --enable-coingecko --hub-zmq-endpoint tcp://127.0.0.1:5555 --shm-dir /dev/shm/quantumedge \
    "${CRITIC_ARGS[@]}" \
    "${STRAT_ARGS[@]}" \
    --journal-path "$RUN_DIR/trading_journal.json" \
    --record-replay "$RUN_DIR/replay.jsonl" \
    --event-log-path "$RUN_DIR/events.jsonl" \
    --ledger-db "$RUN_DIR/usage.sqlite3" \
    --order-ledger-db "$RUN_DIR/orders.sqlite3" \
    --thesis-db "$RUN_DIR/theses.sqlite3" \
    --report-out "$REP_DIR/qe_hermes_hybrid_4h_session.md" \
    --close-on-exit --close-on-crash \
    > "$RUN_DIR/daemon.log" 2>&1 < /dev/null

sleep 1
DAEMON_PID=$(pgrep -n -f '[t]ools.run_vst_session' || true)
if [ -z "$DAEMON_PID" ]; then
  echo "ERROR: QE Daemon failed to start. Tail of daemon.log:" >&2
  tail -n 40 "$RUN_DIR/daemon.log" >&2 || true
  exit 1
fi
echo "$DAEMON_PID" > "$RUN_DIR/daemon.pid"

for i in $(seq 1 45); do
  if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
    echo "ERROR: QE Daemon PID $DAEMON_PID exited before :8765 became ready." >&2
    tail -n 50 "$RUN_DIR/daemon.log" >&2 || true
    exit 1
  fi
  if [ -s "$TOKEN_FILE" ] && ss -tln 2>/dev/null | grep -q ":8765 "; then
    echo "[OK] Policy Bridge :8765 READY (${i}s)"
    break
  fi
  if [ "$i" -eq 45 ]; then
    echo "ERROR: Policy Bridge :8765 did not become ready within 45s." >&2
    exit 1
  fi
  sleep 1
done

DIR_EXTRA=()
if [ -n "$MISSION_PROMPT" ]; then
  DIR_EXTRA=(--mission-prompt "$MISSION_PROMPT")
elif [ "$MODE" = "agy-cloud" ] || [ "$MODE" = "hybrid-helium-webp" ]; then
  DIR_EXTRA=(--mission-prompt "Up to ${SYM_COUNT}/${SYM_COUNT} concurrent owned slots permitted (1 per owned symbol when ev>=+8bp). BTC RANGE (|btc_4h|<40bp & btcSw4h=NEUT): cross-pair LONG+SHORT allowed; BTC IMPULSE (|btc_4h|>=40bp or btcSw4h=BULL/BEAR): align entries with BTC direction unless verified wk=RECL_L/RECL_S sweep-reclaim.")
fi

if [ "$MODE" = "agy-cloud" ] || [ "$MODE" = "hybrid-helium-webp" ]; then
  echo "[5/5] Launching AGY Cloud Director (mode=${MODE}, model=${AGY_MODEL}, 5m candle close +5s, detached, duration=${DURATION_MIN}m)..."
  AGY_WS="/dev/shm/quantumedge/agy_director_ws"
  mkdir -p "$AGY_WS" /dev/shm/quantumedge/charts
  chmod 700 "$AGY_WS"
  SCREENER_ARGS=()
  MAX_WAKEUPS_COMPACT=12
  MAX_TOKENS_COMPACT=80000
  if [ "$MODE" = "hybrid-helium-webp" ]; then
    MAX_WAKEUPS_COMPACT=6
    MAX_TOKENS_COMPACT=220000
    SCREENER_ARGS=(
      --screener-url http://127.0.0.1:8081/v1
      --screener-model gemma-4-e4b-it-q4_k_m
      --cloud-heartbeat-sec 1800
      --tier2-max-charts-per-turn 2
      --cloud-startup-delay-sec "$CLOUD_STARTUP_DELAY_SEC"
      --local-recon-interval-sec 60
      --default-wake-sec 180
      --critic-prebrief-url http://127.0.0.1:8082/v1
      --cloud-candle-tf "$CLOUD_CANDLE_TF"
      --cloud-candle-buffer-sec 15
      --cloud-min-gap-after-kickoff-sec 180
      --cloud-alarm-cooldown-sec 300
      --cloud-candle-coalesce-sec 180
      --screener-ev-override-bps 40.0
    )
  fi
  setsid -f env REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. \
    .venv/bin/python -u -m tools.run_hermes_live_director \
      --director-cli agy \
      --agy-bin /home/layman/.local/bin/agy \
      --agy-workdir "$AGY_WS" \
      --model "$AGY_MODEL" \
      --bridge-port 8765 \
      --token-file "$TOKEN_FILE" \
      --duration-minutes "$DURATION_MIN" \
      --poll-interval-sec 5 \
      --candle-align-sec 300 \
      --candle-close-delay-sec 5 \
      --max-wakeups-before-compact "$MAX_WAKEUPS_COMPACT" \
      --max-tokens-before-compact "$MAX_TOKENS_COMPACT" \
      --journal-ram-dir "$RUN_DIR" \
      --journal-backup-dir "$REP_DIR/journal_backup" \
      --symbols "$SYMBOLS" \
      --anchor-symbols "$ANCHOR_SYMBOLS" \
      "${SCREENER_ARGS[@]}" \
      "${DIR_EXTRA[@]}" \
      > "$RUN_DIR/director.log" 2>&1 < /dev/null
else
  echo "[5/5] Launching Hermes Live Director (detached, duration=${DURATION_MIN}m)..."
  REAL_TRADING=false HERMES_HOME="$HERMES_DIR" PYTHONPATH=src:. \
    .venv/bin/python -u -m tools.run_hermes_live_director \
      --hermes-home "$HERMES_DIR" \
      --hermes-bin /home/layman/.local/bin/hermes \
      --provider lmstudio \
      --model ministral-3-8b-reasoning \
      --base-url http://127.0.0.1:8081/v1 \
      --context-length 16384 \
      --bridge-port 8765 \
      --token-file "$TOKEN_FILE" \
      --journal-ram-dir "$RUN_DIR" \
      --journal-backup-dir "$REP_DIR/journal_backup" \
      --check-only >/dev/null

  setsid -f env REAL_TRADING=false QE_VENUE_ID=BINGX_VST HERMES_HOME="$HERMES_DIR" PYTHONPATH=src:. \
    .venv/bin/python -u -m tools.run_hermes_live_director \
      --hermes-home "$HERMES_DIR" \
      --hermes-bin /home/layman/.local/bin/hermes \
      --provider lmstudio \
      --model ministral-3-8b-reasoning \
      --base-url http://127.0.0.1:8081/v1 \
      --context-length 16384 \
      --bridge-port 8765 \
      --token-file "$TOKEN_FILE" \
      --duration-minutes "$DURATION_MIN" \
      --poll-interval-sec 5 \
      --max-wakeups-before-compact 2 \
      --max-tokens-before-compact 10500 \
      --journal-ram-dir "$RUN_DIR" \
      --journal-backup-dir "$REP_DIR/journal_backup" \
      --symbols "$SYMBOLS" \
      --anchor-symbols "$ANCHOR_SYMBOLS" \
      "${DIR_EXTRA[@]}" \
      > "$RUN_DIR/director.log" 2>&1 < /dev/null
fi

sleep 1
DIRECTOR_PID=$(pgrep -n -f '[t]ools.run_hermes_live_director' || true)
echo "${DIRECTOR_PID:-}" > "$RUN_DIR/director.pid"

echo ""
echo "=== QuantumEdge Pilot STARTED (mode=${MODE}) ==="
if [ "$MODE" = "hybrid-helium-webp" ]; then
  echo "  Schedule:     Warmup=${CLOUD_STARTUP_DELAY_SEC}s (:8081+:8082) -> Forced Cloud Kickoff -> Sleep until ALARM or ${CLOUD_CANDLE_TF}+15s"
fi
echo "  DAEMON_PID:   ${DAEMON_PID}"
echo "  DIRECTOR_PID: ${DIRECTOR_PID:-unknown}"
echo "  Daemon log:   ${RUN_DIR}/daemon.log"
echo "  Director log: ${RUN_DIR}/director.log"
echo "  Events JSONL: ${RUN_DIR}/events.jsonl"
echo "  Status cmd:   scripts/qe_status.sh"
echo "  Stop cmd:     scripts/qe_stop.sh [--all]"
