#!/usr/bin/env bash
set -euo pipefail

# QuantumEdge Read-Only Terminal Status Dashboard
REPO_DIR="/home/layman/QuantumEdge"
cd "$REPO_DIR"
export REAL_TRADING=false
export QE_VENUE_ID=BINGX_VST

RUN_DIR="/dev/shm/quantumedge/qe_hermes_hybrid_4h"
TOKEN_FILE="/dev/shm/quantumedge/policy_bridge.token"

echo "==================== QUANTUMEDGE STATUS ($(date -u '+%Y-%m-%d %H:%M:%SZ')) ===================="
echo "--- Ports & Endpoints ---"
for pair in "8765:PolicyBridge" "8081:GPU-Director" "8082:CPU-Critic" "8083:CPU-Vision"; do
  port="${pair%%:*}"
  name="${pair#*:}"
  if ss -tln 2>/dev/null | grep -q ":${port} "; then
    if [ "$port" = "8765" ]; then
      echo "  :${port} (${name}) -> LISTENING"
    else
      st=$(curl -sf --max-time 2 "http://127.0.0.1:${port}/health" 2>/dev/null || echo "UNHEALTHY")
      echo "  :${port} (${name}) -> LISTENING ($st)"
    fi
  else
    echo "  :${port} (${name}) -> DOWN"
  fi
done

echo "--- Bot Processes ---"
for label in daemon director; do
  pf="$RUN_DIR/${label}.pid"
  if [ -s "$pf" ]; then
    pid=$(cat "$pf")
    if kill -0 "$pid" 2>/dev/null; then
      echo "  ${label}: ALIVE (PID=${pid})"
    else
      echo "  ${label}: STALE PID FILE (PID=${pid})"
    fi
  else
    echo "  ${label}: NOT RUNNING"
  fi
done

echo "--- GPU VRAM & Host RAM ---"
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | awk '{print "  GPU: "$0}' || true
free -h | awk 'NR==2 {print "  RAM: total="$2" used="$3" free="$4" avail="$7}'

if ss -tln 2>/dev/null | grep -q ":8765 " && [ -s "$TOKEN_FILE" ]; then
  echo "--- Live :8765 Snapshot (STRAT_1H / REF_BRACKETS / ACC_RISK) ---"
  TOKEN=$(cat "$TOKEN_FILE")
  curl -sf --max-time 3 -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8765/v1/snapshot 2>/dev/null | .venv/bin/python -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for ln in str(d.get("v45_p2_dynamic") or "").splitlines():
    if ln.startswith(("STRAT_1H|", "REF_BRACKETS|", "ACC_RISK|")):
        print(" ", ln)
pt = d.get("provider_truth") or {}
print("  TRUTH:", json.dumps({"open_positions": len(pt.get("open_positions") or []), "open_orders": len(pt.get("open_orders") or [])}))
' || true
fi

if [ -s "$RUN_DIR/agy_usage.jsonl" ]; then
  echo "--- AGY Cloud Token & Cache Telemetry (agy_usage.jsonl) ---"
  .venv/bin/python -c '
import json, sys
rows = []
for ln in open(sys.argv[1], encoding="utf-8"):
    ln = ln.strip()
    if not ln:
        continue
    try:
        rows.append(json.loads(ln))
    except Exception:
        continue
if rows:
    sum_fresh = sum(int(r.get("fresh_input_tokens") if r.get("fresh_input_tokens") is not None else r.get("input_tokens") or 0) for r in rows)
    sum_cache = sum(int(r.get("cache_read_tokens") or 0) for r in rows)
    sum_prompt = sum_fresh + sum_cache
    sum_out = sum(int(r.get("output_tokens") or 0) for r in rows)
    sum_think = sum(int(r.get("thinking_tokens") or 0) for r in rows)
    avg_hit = (100.0 * sum_cache / sum_prompt) if sum_prompt > 0 else 0.0
    last = rows[-1]
    print(" ", json.dumps({
        "turns": len(rows),
        "model": last.get("model"),
        "conversation_id": last.get("conversation_id"),
        "sum_prompt_tokens": sum_prompt,
        "sum_cache_read_tokens": sum_cache,
        "avg_cache_hit_pct": round(avg_hit, 2),
        "sum_fresh_input_tokens": sum_fresh,
        "sum_output_tokens": sum_out,
        "sum_thinking_tokens": sum_think,
    }))
' "$RUN_DIR/agy_usage.jsonl" || true
fi

if [ -s "$RUN_DIR/screener_routing.jsonl" ] || [ -s "$RUN_DIR/quota_burn_summary.json" ] || [ -s "$RUN_DIR/agy_usage.jsonl" ] || [ -s "$RUN_DIR/runtime_phase_state.json" ]; then
  echo "--- HYBRID QUOTA-BURN SUMMARY ---"
  .venv/bin/python -c '
import json, pathlib, sys
run_dir = pathlib.Path(sys.argv[1])
def _load_jsonl(p):
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out
scr = _load_jsonl(run_dir / "screener_routing.jsonl")
agy = _load_jsonl(run_dir / "agy_usage.jsonl")
skipped = sum(1 for r in scr if r.get("decision") == "SKIP_HOLD")
escalated = sum(1 for r in scr if r.get("decision") == "ESCALATE_CLOUD")
qb_path = run_dir / "quota_burn_summary.json"
qb = json.loads(qb_path.read_text(encoding="utf-8")) if qb_path.exists() else None
ps_path = run_dir / "runtime_phase_state.json"
ps = json.loads(ps_path.read_text(encoding="utf-8")) if ps_path.exists() else {}
recon_cands = ps.get("last_recon_candidates") or []
if not recon_cands:
    dos_path = run_dir / "local_recon_dossier.json"
    if dos_path.exists():
        try:
            dos = json.loads(dos_path.read_text(encoding="utf-8"))
            recon_cands = [
                {"symbol": c.get("symbol"), "bias": c.get("bias"), "confidence": c.get("confidence")}
                for c in (dos.get("recon_candidates") or [])[:4]
                if isinstance(c, dict)
            ]
        except Exception:
            pass
print(" ", json.dumps({
    "phase": ps.get("phase"),
    "kickoff_done": ps.get("kickoff_done"),
    "cloud_candle_tf": ps.get("cloud_candle_tf"),
    "next_candle_wake_utc": ps.get("next_candle_wake_utc"),
    "last_cloud_reason": ps.get("last_cloud_reason"),
    "recon_candidates": recon_cands,
    "screener_decisions": len(scr),
    "screener_skipped_hold": skipped,
    "screener_escalated_cloud": escalated,
    "cloud_skip_rate_pct": round(100.0 * skipped / len(scr), 1) if scr else 0.0,
    "cloud_turns_recorded": len(agy),
    "quota_exhausted_at_utc": qb.get("quota_exhausted_at_utc") if isinstance(qb, dict) else None,
}, ensure_ascii=False))
' "$RUN_DIR" || true
fi

if [ -s "$RUN_DIR/events.jsonl" ]; then
  echo "--- Last 5 CPU Critic (:8082) Verdicts ---"
  grep -E "LOCAL_CRITIC_VERDICT|LOCAL_CRITIC_VETO" "$RUN_DIR/events.jsonl" 2>/dev/null | tail -n 5 | sed 's/^/  /' || echo "  (none yet)"
  echo "--- Last 15 Key Events ---"
  grep -E "ORDER_ACCEPTED|LOCAL_CRITIC|AUTO_CLAMPED_SL_TP|FILL_DETECTED|STRATEGIST_PLAN|SESSION_START|SESSION_END" "$RUN_DIR/events.jsonl" 2>/dev/null | tail -n 15 | sed 's/^/  /' || echo "  (none yet)"
fi

echo "--- BingX VST Equity & Positions ---"
REAL_TRADING=false QE_VENUE_ID=BINGX_VST PYTHONPATH=src:. .venv/bin/python tools/qe_harness_cli.py status | .venv/bin/python -c '
import json, sys
st = json.load(sys.stdin)
print(" ", json.dumps({
    "sandbox": st.get("sandbox"),
    "equity_vst": (st.get("balance_vst") or {}).get("equity"),
    "open_positions_count": int(st.get("open_positions_count", len(st.get("open_positions") or []))),
    "open_orders_count": int(st.get("open_orders_count", len(st.get("open_orders") or []))),
    "open_positions": st.get("open_positions_symbols") or [],
    "open_orders": st.get("open_orders_symbols") or [],
}, ensure_ascii=False))
' || true
