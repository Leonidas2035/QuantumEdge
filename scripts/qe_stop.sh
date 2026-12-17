#!/usr/bin/env bash
set -euo pipefail

# QuantumEdge Clean Shutdown Script (Bot-Only or Full Stack + All Local LLMs)
REPO_DIR="/home/layman/QuantumEdge"
cd "$REPO_DIR"
export REAL_TRADING=false
export QE_VENUE_ID=BINGX_VST

STOP_ALL=0
OWNED_SYMBOLS="BNBUSDT,LINKUSDT,AAVEUSDT"
while [ $# -gt 0 ]; do
  case "$1" in
    --all)
      STOP_ALL=1
      shift
      ;;
    --bot-only)
      STOP_ALL=0
      shift
      ;;
    --symbols)
      OWNED_SYMBOLS="${2:-BNBUSDT,LINKUSDT,AAVEUSDT}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: scripts/qe_stop.sh [--bot-only | --all]"
      echo "  --bot-only (default) Stop Hermes Director + QE Daemon (flatten VST via --close-on-exit) and free :8765"
      echo "  --all                Also stop all local LLM systemd services (:8081, :8082, :8083) and free VRAM/RAM"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

RUN_DIR="/dev/shm/quantumedge/qe_hermes_hybrid_4h"
TOKEN_FILE="/dev/shm/quantumedge/policy_bridge.token"

echo "[1/3] Sending SIGTERM to Hermes Director & QE Daemon..."
for pidfile in "$RUN_DIR/director.pid" "$RUN_DIR/daemon.pid"; do
  if [ -s "$pidfile" ]; then
    pid=$(cat "$pidfile" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  fi
done
pkill -TERM -f '[t]ools.run_hermes_live_director' 2>/dev/null || true
pkill -TERM -f '[t]ools.run_vst_session' 2>/dev/null || true
pkill -TERM -f '[q]e_hermes_mcp_server' 2>/dev/null || true

for i in $(seq 1 15); do
  if ! pgrep -f '[t]ools.run_hermes_live_director|[t]ools.run_vst_session|[q]e_hermes_mcp_server' >/dev/null 2>&1 \
      && ! ss -tln 2>/dev/null | grep -q ":8765 "; then
    break
  fi
  sleep 1
done

if pgrep -f '[t]ools.run_hermes_live_director|[t]ools.run_vst_session|[q]e_hermes_mcp_server' >/dev/null 2>&1 \
    || ss -tln 2>/dev/null | grep -q ":8765 "; then
  echo "  Force-cleaning leftover bot processes..."
  pkill -KILL -f '[t]ools.run_hermes_live_director' 2>/dev/null || true
  pkill -KILL -f '[t]ools.run_vst_session' 2>/dev/null || true
  pkill -KILL -f '[q]e_hermes_mcp_server' 2>/dev/null || true
  sleep 1
fi
rm -f "$RUN_DIR/director.pid" "$RUN_DIR/daemon.pid" "$TOKEN_FILE"

echo "[2/3] Verifying port :8765 is free and owned symbols (${OWNED_SYMBOLS}) are FLAT (external bots untouched)..."
if ss -tln 2>/dev/null | grep -q ":8765 "; then
  echo "WARNING: Port :8765 is still listening!" >&2
else
  echo "  [OK] Port :8765 FREE"
fi

REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. .venv/bin/python tools/qe_harness_cli.py status | OWNED_SYMBOLS="$OWNED_SYMBOLS" .venv/bin/python -c '
import json, os, sys
st = json.load(sys.stdin)
owned = {s.strip().upper() for s in os.environ.get("OWNED_SYMBOLS", "").split(",") if s.strip()}
owned_pos = [p for p in (st.get("open_positions") or []) if str(p.get("symbol") or "").upper() in owned and float(p.get("contracts") or 0) > 0]
owned_ords = [o for o in (st.get("open_orders") or []) if str(o.get("symbol") or "").upper() in owned]
print("  [VST OWNED]", json.dumps({
    "sandbox": st.get("sandbox"),
    "owned_symbols": sorted(owned),
    "owned_open_positions": len(owned_pos),
    "owned_open_orders": len(owned_ords),
    "account_equity_vst": (st.get("balance_vst") or {}).get("equity"),
}))
' || true

if [ "$STOP_ALL" -eq 1 ]; then
  echo "[3/3] Stopping ALL local LLM systemd services (:8083, :8082, :8081)..."
  systemctl --user stop qe-local-llm-vision-cpu.service qe-local-llm-cpu.service qe-local-llm-gpu.service 2>/dev/null || true
  sleep 2
  for p in 8765 8081 8082 8083; do
    if ss -tln 2>/dev/null | grep -q ":${p} "; then
      echo "  [WARN] Port :${p} still listening"
    else
      echo "  [OK] Port :${p} FREE"
    fi
  done
  echo "--- GPU VRAM ---"
  nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv 2>/dev/null || true
  echo "--- Host RAM ---"
  free -h
else
  echo "[3/3] Bot stopped (local LLM services kept warm; use --all to stop LLMs too)."
fi
