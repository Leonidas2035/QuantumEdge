#!/usr/bin/env bash
set -euo pipefail

# Direct Hermes Agent Terminal CLI connected to 100% local GPU LLM (:8081) + QuantumEdge MCP Bridge (:8765)
REPO_DIR="/home/layman/QuantumEdge"
HERMES_DIR="$REPO_DIR/runtime/hermes_live_director_home"
HERMES_BIN="/home/layman/.local/bin/hermes"
TOKEN_FILE="/dev/shm/quantumedge/policy_bridge.token"

export PATH="/home/layman/.local/bin:$PATH"
export REAL_TRADING=false
export QE_VENUE_ID=BINGX_VST
export HERMES_HOME="$HERMES_DIR"

if ! curl -sf --max-time 2 http://127.0.0.1:8081/health >/dev/null 2>&1; then
  echo "ERROR: Local GPU LLM (:8081) is not running. Start it with: scripts/qe_start.sh" >&2
  exit 1
fi

if ! ss -tln 2>/dev/null | grep -q ":8765 " || [ ! -s "$TOKEN_FILE" ]; then
  echo "ERROR: QuantumEdge Policy Bridge (:8765) is not reachable. Run scripts/qe_start.sh first." >&2
  exit 1
fi

if [ ! -x "$HERMES_BIN" ]; then
  echo "ERROR: Hermes CLI not found at $HERMES_BIN" >&2
  exit 1
fi

if [ $# -gt 0 ]; then
  PROMPT_TEXT="$*"
  TMP_PROMPT=$(mktemp /dev/shm/quantumedge/qe_hermes_prompt.XXXXXX.txt)
  trap 'rm -f "$TMP_PROMPT"' EXIT
  printf '%s\n' "$PROMPT_TEXT" > "$TMP_PROMPT"
  exec "$HERMES_BIN" chat \
    --provider lmstudio \
    --model ministral-3-8b-reasoning \
    --toolsets quantumedge_bridge \
    --query-file "$TMP_PROMPT" \
    --oneshot
else
  exec "$HERMES_BIN" chat \
    --provider lmstudio \
    --model ministral-3-8b-reasoning \
    --toolsets quantumedge_bridge
fi
