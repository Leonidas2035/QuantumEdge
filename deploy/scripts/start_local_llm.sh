#!/usr/bin/env bash
# Launch local ~4B Q4 Fintech LLM (Qwen3.5-4B-Q4_K_M.gguf) via llama-server
# Tuned for NVIDIA RTX 4060 8 GB VRAM (Mode A ~4.19 GiB <= 7.20 GiB ceiling).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${LLAMA_SERVER_BIN:-}" ]]; then
    if [[ -x "${HOME}/.local/bin/llama-server" ]]; then
        LLAMA_SERVER_BIN="${HOME}/.local/bin/llama-server"
    else
        LLAMA_SERVER_BIN="$(command -v llama-server || echo /usr/local/bin/llama-server)"
    fi
fi
if [[ -d "${HOME}/.local/lib/llama-cpp" ]]; then
    export LD_LIBRARY_PATH="${HOME}/.local/lib/llama-cpp${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
QE_LOCAL_GGUF="${QE_LOCAL_GGUF:-${REPO_ROOT}/models/Qwen3.5-4B-Q4_K_M.gguf}"
QE_LOCAL_HOST="${QE_LOCAL_HOST:-127.0.0.1}"
QE_LOCAL_PORT="${QE_LOCAL_PORT:-8081}"
QE_LOCAL_ALIAS="${QE_LOCAL_ALIAS:-qwen3.5-4b-q4_k_m}"
QE_MAX_PRE_VRAM_MIB="${QE_MAX_PRE_VRAM_MIB:-2800}"

PRINT_ONLY=0
if [[ "${1:-}" == "--print-cmd" || "${1:-}" == "--dry-run" ]]; then
    PRINT_ONLY=1
fi

CMD=(
    "${LLAMA_SERVER_BIN}"
    --host "${QE_LOCAL_HOST}"
    --port "${QE_LOCAL_PORT}"
    --model "${QE_LOCAL_GGUF}"
    --alias "${QE_LOCAL_ALIAS}"
    --n-gpu-layers 99
    --ctx-size 8192
    --parallel 1
    --flash-attn on
    --cache-type-k q8_0
    --cache-type-v q8_0
    --cache-reuse 256
    --slot-prompt-similarity 0.50
    --cache-ram 2048
    --chat-template-kwargs '{"enable_thinking": false}'
    --metrics
    --no-webui
)

if [[ "${PRINT_ONLY}" -eq 1 ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -x "${LLAMA_SERVER_BIN}" ]]; then
    echo "ERROR: llama-server binary not found at '${LLAMA_SERVER_BIN}'. Set LLAMA_SERVER_BIN." >&2
    exit 1
fi

if [[ ! -f "${QE_LOCAL_GGUF}" ]]; then
    echo "ERROR: GGUF weights not found at '${QE_LOCAL_GGUF}'. Set QE_LOCAL_GGUF." >&2
    exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    USED_MIB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
    if [[ -n "${USED_MIB}" && "${USED_MIB}" -gt "${QE_MAX_PRE_VRAM_MIB}" ]]; then
        echo "ERROR: Pre-launch GPU VRAM usage (${USED_MIB} MiB) exceeds safe headroom (${QE_MAX_PRE_VRAM_MIB} MiB) for Mode A (~4.19 GiB)." >&2
        exit 1
    fi
fi

exec "${CMD[@]}"
