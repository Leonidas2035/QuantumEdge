#!/usr/bin/env bash
set -euo pipefail

# QuantumEdge Clean Shutdown Script (Bot-Only or Full Stack + All Local LLMs)
REPO_DIR="/home/layman/QuantumEdge"
cd "$REPO_DIR"
export REAL_TRADING=false
export QE_VENUE_ID=BINGX_VST

STOP_ALL=0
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

echo "[2/3] Verifying port :8765 is free and BingX VST is FLAT..."
if ss -tln 2>/dev/null | grep -q ":8765 "; then
  echo "WARNING: Port :8765 is still listening!" >&2
else
  echo "  [OK] Port :8765 FREE"
fi

REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. .venv/bin/python tools/qe_harness_cli.py status | .venv/bin/python -c '
import json, sys
st = json.load(sys.stdin)
print("  [VST]", json.dumps({
    "sandbox": st.get("sandbox"),
    "equity_vst": (st.get("balance_vst") or {}).get("equity"),
    "open_positions": int(st.get("open_positions_count", len(st.get("open_positions") or []))),
    "open_orders": int(st.get("open_orders_count", len(st.get("open_orders") or []))),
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
