#!/usr/bin/env python3
"""Persistent Single-Process RAM-First BingX VST Session Runner (Phase 9 Live Console).

Holds a single long-lived instance of:
  - AgyDirectCliTransport (default, zero HTTP proxy, fail-soft --resume) or agy-proxy / mock
  - PrefixContextAssembler + RAM SnapshotStore (stable prefix_hash across cycles)
  - SQLite WAL ThesisMemoryStore + UsageLedger + OrderLedger
  - LocalForecastProvider (in-RAM CausalHMM + EGARCH + LightGBM + ACI)
  - ConvictionPositionSizer + ReasoningEffortRouter + DeterministicTradingOrchestrator
  - Background 5-second PositionProtectionWatcher (0 LLM tokens, scoped to --symbols)
  - Real-time foreground console dashboard + graceful Ctrl+C + Markdown report export
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import faulthandler
import json
import hashlib
import math
import os
import signal
import threading
import subprocess
import sys
import time
import logging
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_core.contracts.lean import OrderResult, TradeDecision
from quantum_edge_core.contracts.optimization import (
    DecisionAuditV1,
    RequestStatus,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats,
    BingXRestRateLimiter,
    OhlcvRamTtlCache,
    cancel_vst_open_orders,
    create_bingx_vst_client,
    fetch_vst_status,
    fetch_vst_watcher_bbo,
)
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from quantum_edge_core.orchestrator.hourly_strategist import HourlyStrategist
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer
from quantum_edge_core.orchestrator.trading_journal import TradingJournal
from quantum_edge_core.market_data.config import CANONICAL_7_SYMBOLS
from quantum_edge_core.market_data.shm_store import DEFAULT_SHM_DIR, ShmSnapshotStore
from quantum_edge_core.orchestrator.event_loop import EventDrivenTradingLoop
from quantum_edge_core.ops.sd_notify import sd_notify, notify_stopping, SystemdWatchdogHeartbeat
from quantum_edge_core.market_data.replay_store import MarketSnapshotRecorder
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
from quantum_edge_core.execution.harness_bridge import (
    HarnessBridge,
    PaperExchangeClient,
)
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.contracts.optimization import ThinkingLevel
from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.execution.risk_guard import (
    QUANTUMEDGE_DEFAULT_UNIVERSE,
    LeanRiskGuard,
    RiskConfig,
)
from quantum_edge_core.execution.storage_policy import (
    CANONICAL_SSD_DURABLE_PATHS,
    get_ram_tmp_dir,
)
from quantum_edge_core.external_intel import CoinGeckoIntelClient
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    DeterministicTradingOrchestrator,
    LocalForecastProvider,
    PreFetchCoordinator,
    scope_vst_status_to_symbols,
)
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    SnapshotStore,
    ThesisMemoryStore,
)
from quantum_edge_core.orchestrator.trade_management import is_within_entry_cutoff_window
from quantum_edge_ml.model_router.backends.transport import (
    AgyDirectCliTransport,
    AgyProxyTransport,
    CodexDirectCliTransport,
    ImageAttachment,
    LLMRequest,
    LLMResponse,
    LLMTransport,
)
from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tools.qe_harness_cli import (
    DEFAULT_JOURNAL_PATH,
    DEFAULT_LEDGER_DB,
    DEFAULT_USAGE_LEDGER_DB,
    _build_offline_mock_bundle,
)


class _SessionMockTransport(LLMTransport):
    """Deterministic in-memory mock transport for multi-cycle persistent session tests."""

    def __init__(self, ledger: UsageLedger, default_symbol: str = "BNBUSDT") -> None:
        super().__init__(ledger)
        self.default_symbol = default_symbol
        self.calls: int = 0

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self.calls += 1
        rec_id = f"sessmock-{uuid.uuid4().hex[:10]}"
        in_chars = len(req.system_instruction) + len(req.combined_user_text)
        txt = json.dumps(
            {
                "market_regime_summary": f"{self.default_symbol} persistent session mock hold.",
                "action": "HOLD",
                "candidate_symbol": self.default_symbol,
                "hold_blocker_code": "NO_LIQ_ASYMMETRY",
                "candidate_rationale": "Session mock fast Stage-1 HOLD.",
                "estimated_edge_bps": 8.0,
            }
        )
        usage = UsageRecordV1(
            record_id=rec_id,
            decision_id=req.decision_id,
            stage=req.stage,
            transport=TransportChannel.AGY_CLI_PROXY,
            model_provider_id=req.model,
            agy_alias=f"{req.model}-low",
            thinking_level=req.thinking_level,
            request_status=RequestStatus.OK,
            provider_input_tokens=max(1, in_chars // 4),
            cache_read_tokens=0,
            output_tokens=40,
            thinking_tokens=80,
            total_tokens=max(1, in_chars // 4) + 120,
            input_chars=in_chars,
            output_chars=len(txt),
            latency_ms=4.0,
            timeout_ms=req.timeout_sec * 1000.0,
            prefix_hash=req.prefix_hash,
            context_hash=req.context_hash,
            snapshot_id=req.snapshot_id,
        )
        self.ledger.record_usage(usage)
        return LLMResponse(text=txt, usage=usage)

    async def count_tokens(
        self, model: str, text_parts: list[str], images: list[ImageAttachment] | None = None
    ) -> dict[str, int]:
        return {"text_tokens": 0, "image_tokens_media_res": 0, "total_tokens": 0}

    async def close(self) -> None:
        return None


def _derive_regime_signature(
    forecasts: dict[str, Any],
    contexts_by_symbol: dict[str, dict[str, Any]] | None = None,
    serializer: MarketContextSerializer | None = None,
) -> str:
    """Derive stable 1d/4h DI-direction signature to avoid 15m HMM RESYNC churn."""
    if contexts_by_symbol:
        ser = serializer or MarketContextSerializer()
        tags: list[str] = []
        for sym in sorted(contexts_by_symbol.keys()):
            ohlcv = (contexts_by_symbol[sym] or {}).get("ohlcv_by_tf") or {}
            signs: list[str] = []
            for tf in ("1d", "4h"):
                bars = ohlcv.get(tf) or []
                if bars:
                    prof = ser.build_structural_profile(tf, bars)
                    signs.append("UP" if float(prof.get("di_diff") or 0.0) >= 0.0 else "DOWN")
            if not signs:
                tags.append(f"{sym}:RANGE")
            elif len(set(signs)) == 1:
                tags.append(f"{sym}:{signs[0]}")
            else:
                tags.append(f"{sym}:MIXED")
        return ",".join(tags) if tags else "STEADY"

    if not forecasts:
        return "STEADY"
    tags = []
    for sym in sorted(forecasts.keys()):
        fc = forecasts[sym]
        rp = fc.regime_probs if hasattr(fc, "regime_probs") else (fc.get("regime_probs") or {})
        if rp:
            best_k, best_v = max(rp.items(), key=lambda kv: float(kv[1]))
            dom = str(best_k) if float(best_v) >= 0.55 else "MIXED"
        else:
            dom = "RANGE"
        tags.append(f"{sym}:{dom}")
    return ",".join(tags)


def _compute_equity_breakdown(
    vst_status: dict[str, Any],
    *,
    default_leverage: int = 50,
) -> dict[str, float | None]:
    """Compute free, locked-in-LIMIT-orders, and effective total VST equity."""
    bal = (vst_status or {}).get("balance_vst") or {}

    def _f(v: Any) -> float | None:
        if v is None or v == "":
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    free_vst = _f(bal.get("free"))
    total_raw = _f(bal.get("total"))
    used_raw = _f(bal.get("used"))

    lev_fallback = max(1, int(default_leverage))
    open_orders_est_margin = 0.0
    for ord_obj in (vst_status or {}).get("open_orders") or []:
        if ord_obj.get("reduceOnly") is True:
            continue
        raw_t = str(ord_obj.get("rawType") or ord_obj.get("type") or "").upper()
        if raw_t != "LIMIT":
            continue
        px = _f(ord_obj.get("price")) or _f(ord_obj.get("triggerPrice")) or 0.0
        amt = _f(ord_obj.get("amount")) or 0.0
        o_lev = _f(ord_obj.get("leverage")) or lev_fallback
        if px > 0 and amt > 0:
            open_orders_est_margin += (px * amt) / max(1.0, float(o_lev))

    eff_used = max(used_raw or 0.0, open_orders_est_margin)
    if free_vst is not None:
        total_eff = round(max(total_raw or 0.0, free_vst + eff_used), 4)
    else:
        total_eff = total_raw

    return {
        "total_vst": total_eff,
        "free_vst": round(free_vst, 4) if free_vst is not None else None,
        "used_vst": round(eff_used, 4),
        "open_orders_est_margin_vst": round(open_orders_est_margin, 4),
    }


def _format_tf_indicator_snippet(serializer: MarketContextSerializer, ctx: dict[str, Any], tf: str) -> str:
    bars = ((ctx or {}).get("ohlcv_by_tf") or {}).get(tf) or []
    if not bars:
        return f"{tf}:N/A"
    p = serializer.build_structural_profile(tf, bars)
    return (
        f"{tf}[adx={p['adx14']},di={p['di_diff']},rsi={p['rsi14']},"
        f"mc={p['macd_cross']},div={p['rsi_div']}/{p['macd_div']}]"
    )


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(target)


def _atomic_write_ram_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)


def _append_durable_event(
    event_log_path: Path | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    if event_log_path is None:
        return
    event_log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "event": event_type,
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    with event_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _session_model_fields(args: argparse.Namespace, local_model: str | None = None) -> dict[str, Any]:
    tier2 = getattr(args, "tier2_model", None) or args.model
    return {
        "model": tier2,
        "stage1_model": getattr(args, "stage1_model", None) or local_model or tier2,
        "tier2_model": tier2,
        "tier2_escalation_model": getattr(args, "tier2_escalation_model", None) or (args.model if getattr(args, "transport", None) == "codex-direct" else "gemini-4-neon"),
        "effective_models": [],
    }


def poll_local_llm_metrics(
    urls: Sequence[str] = ("http://127.0.0.1:8081", "http://127.0.0.1:8082"),
    *,
    timeout_sec: float = 1.5,
    transport: Any | None = None,
) -> dict[str, Any]:
    """Read-only best-effort /metrics (or /health fallback) poll of local llama-server endpoints."""
    import httpx

    out: dict[str, Any] = {}
    tot_prompt_tok = 0.0
    tot_pred_tok = 0.0
    try:
        with httpx.Client(transport=transport, timeout=max(0.2, float(timeout_sec))) as cli:
            for base in urls:
                b = str(base).rstrip("/")
                entry: dict[str, Any] = {"status": "UNAVAILABLE"}
                try:
                    r = cli.get(f"{b}/metrics")
                    if r.status_code == 200 and r.text:
                        entry["status"] = "OK_METRICS"
                        for raw_l in r.text.splitlines():
                            line = raw_l.strip()
                            if not line or line.startswith("#"):
                                continue
                            parts = line.split()
                            if len(parts) < 2:
                                continue
                            metric_k, metric_v = parts[0], parts[1]
                            try:
                                fv = float(metric_v)
                            except ValueError:
                                continue
                            if "prompt_tokens_total" in metric_k:
                                entry["prompt_tokens_total"] = int(fv)
                                tot_prompt_tok += fv
                            elif "tokens_predicted_total" in metric_k:
                                entry["tokens_predicted_total"] = int(fv)
                                tot_pred_tok += fv
                            elif "requests_processing" in metric_k:
                                entry["requests_processing"] = int(fv)
                        out[b] = entry
                        continue
                except Exception:
                    pass
                try:
                    rh = cli.get(f"{b}/health")
                    if rh.status_code == 200:
                        entry["status"] = "OK_HEALTH"
                except Exception:
                    pass
                out[b] = entry
    except Exception:
        pass
    return {
        "endpoints": out,
        "total_prompt_tokens": int(tot_prompt_tok),
        "total_predicted_tokens": int(tot_pred_tok),
    }


def _render_session_report(summary: dict[str, Any]) -> str:
    u = summary.get("usage_summary") or {}
    api = summary.get("api_stats") or {}
    cycles = summary.get("cycles") or []
    errors = summary.get("errors") or []
    watcher_actions = summary.get("watcher_actions") or []
    be_moves = sum(1 for a in watcher_actions if ("MOVED_BE_SL" in str(a) or "WATCHER_BE_" in str(a)))
    trades_submitted = sum(
        1
        for c in cycles
        if str(c.get("execution_status") or "") not in ("", "SKIPPED_HOLD", "ERROR", "QUOTA_REACHED", "REJECTED")
    )
    director_orders = int(summary.get("policy_bridge_orders_submitted") or 0)
    event_path = summary.get("event_log_path")
    if event_path and not director_orders:
        try:
            with Path(event_path).open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    ev_name = str(ev.get("event") or ev.get("event_type") or "")
                    if ev_name == "ORDER_ACCEPTED":
                        director_orders += 1
                    elif (
                        ev_name == "DIRECTOR_MUTATION"
                        and ev.get("ok") is True
                        and ev.get("order_status") in {"SUBMITTED", "FILLED", "UNKNOWN"}
                    ):
                        director_orders += 1
        except (OSError, ValueError, TypeError):
            pass
    trades_submitted += director_orders
    start_eq = summary.get("start_equity_vst")
    cur_eq = summary.get("current_equity_vst", summary.get("end_equity_vst"))
    net_pnl = (
        round(float(cur_eq) - float(start_eq), 4)
        if (start_eq is not None and cur_eq is not None)
        else None
    )
    scoped_realized = summary.get("scoped_realized_pnl_vst")
    scoped_unrealized = float(summary.get("scoped_unrealized_pnl_vst") or 0.0)
    scoped_net = (
        round(float(scoped_realized) + scoped_unrealized, 4)
        if scoped_realized is not None
        else None
    )
    display_net_pnl = scoped_net if scoped_net is not None else net_pnl
    acct_eq_delta = summary.get("account_equity_delta_vst")
    if acct_eq_delta is None:
        acct_eq_delta = net_pnl
    sess_status = summary.get("session_status") or summary.get("status") or "IN_PROGRESS"
    last_upd = summary.get("updated_utc") or summary.get("finished_utc") or summary.get("started_utc")

    elapsed_sec = float(summary.get("elapsed_sec") or 0.0)
    elapsed_h = max(elapsed_sec, 60.0) / 3600.0
    sum_iecu = float(u.get("sum_iecu") or 0.0)
    iecu_1h = round(sum_iecu / elapsed_h, 1) if sum_iecu > 0 else 0.0
    iecu_5h = round(iecu_1h * 5.0, 1)
    iecu_24h = round(iecu_1h * 24.0, 1)

    lines = [
        "# QuantumEdge Persistent VST Session Report",
        "",
        "## 1. Session Summary",
        "```text",
        f"SESSION_STATUS={sess_status}",
        f"START_UTC={summary.get('started_utc')}",
        f"LAST_UPDATE_UTC={last_upd}",
        f"START_EQUITY_VST={start_eq}",
        f"CURRENT_OR_END_EQUITY_VST={cur_eq}",
        f"END_EQUITY_TOTAL_VST={summary.get('end_equity_total_vst', cur_eq)}",
        f"END_BALANCE_FREE_VST={summary.get('end_balance_free_vst')}",
        f"PREFIX_HASH_SCOPE={summary.get('prefix_hash_scope', 'P0_STATIC')}",
        f"P1_CONTEXT_HASHES={summary.get('p1_context_hashes', [])}",
        f"EXIT_FLAT_VERIFIED={str((summary.get('exit_cleanup') or {}).get('exit_flat_verified', False)).lower()}",
        f"EXIT_FLAT_RETRIES={(summary.get('exit_cleanup') or {}).get('retries', 0)}",
        f"OPEN_ORDERS_LOCKED_MARGIN_VST={summary.get('open_orders_locked_margin_vst', 0.0)}",
        f"EST_TRUE_PNL_VST={display_net_pnl}",
        f"NET_PNL_VST={display_net_pnl}",
        f"SCOPED_REALIZED_PNL_VST={scoped_realized}",
        f"SCOPED_UNREALIZED_PNL_VST={round(scoped_unrealized, 4)}",
        f"SCOPED_NET_PNL_VST={scoped_net}",
        f"ACCOUNT_EQUITY_DELTA_VST={acct_eq_delta}",
        f"REALIZED_TRADE_PNL_VST={(summary.get('income_reconciliation') or {}).get('realized_trade_pnl_vst')}",
        f"FUNDING_NET_VST={(summary.get('income_reconciliation') or {}).get('funding_net_vst')}",
        f"FEES_VST={(summary.get('income_reconciliation') or {}).get('fees_vst')}",
        f"FOREIGN_ACCOUNT_DRIFT_VST={(summary.get('income_reconciliation') or {}).get('foreign_account_drift_vst')}",
        f"LOCAL_LLM_PROMPT_TOKENS={(summary.get('local_llm_telemetry') or {}).get('total_prompt_tokens', 0)}",
        f"LOCAL_LLM_PREDICTED_TOKENS={(summary.get('local_llm_telemetry') or {}).get('total_predicted_tokens', 0)}",
        f"CYCLES_COMPLETED={summary.get('cycles_count', len(cycles))}",
        f"CYCLE_ERRORS={summary.get('cycle_errors_count', len(errors))}",
        f"TRADES_SUBMITTED={trades_submitted}",
        f"WATCHER_ATTEMPTS={summary.get('watcher_attempts', 0)}",
        f"WATCHER_RUNS={summary.get('watcher_runs', 0)}",
        f"WATCHER_ERRORS={summary.get('watcher_errors', 0)}",
        f"WATCHER_RECONCILE_ERRORS={summary.get('watcher_reconcile_errors', 0)}",
        f"WATCHER_QUARANTINED_FILLS={summary.get('watcher_quarantined_fills', 0)}",
        f"WATCHER_LAST_TICK_TS_MS={summary.get('watcher_last_tick_ts_ms', 0)}",
        f"WATCHER_LAST_ERROR={summary.get('watcher_last_error')}",
        f"STAGE1_MODEL={summary.get('stage1_model')}",
        f"TIER2_MODEL={summary.get('tier2_model')}",
        f"TIER2_ESCALATION_MODEL={summary.get('tier2_escalation_model')}",
        f"EFFECTIVE_MODELS={','.join(summary.get('effective_models') or [])}",
        f"WATCHER_BE_MOVES={be_moves}",
        f"USAGE_LEDGER_IECU={sum_iecu}",
        f"USAGE_LEDGER_INPUT_TOKENS={u.get('sum_provider_input_tokens', 0)}",
        f"API_REST_CALLS={api.get('rest_calls_total', 0)}",
        f"API_CACHE_HITS={api.get('rest_cache_hits', 0)}",
        f"API_WS_UPDATES={api.get('ws_updates_applied', 0)}",
        f"API_RL_RETRIES={api.get('rate_limit_retries', 0)}",
        "```",
        f"- **Mode / Transport / Model:** `{'DRY_RUN' if summary.get('dry_run') else 'LIVE_VST'}` / `{summary.get('transport')}` / `{summary.get('model')}` (reuse_session=`{summary.get('reuse_session')}`)",
        f"- Persona `{summary.get('persona', 'default')}`, stage1_effort=`{summary.get('stage1_effort')}`, stage2_effort=`{summary.get('stage2_effort')}`, cache_hit_pct=`{summary.get('cache_hit_pct')}`",
        f"- **Trading style / scalp TP:** `{summary.get('trading_style', 'standard')}` / `{summary.get('scalp_tp_vst')}` VST",
        f"- **Universe:** `{','.join(summary.get('symbols') or [])}` | **P0 Prefix Hash Stable:** `{summary.get('prefix_hash_stable')}` (`{summary.get('unique_prefix_hashes')}`)",
    ]
    ext_adv = summary.get("external_advisory") if isinstance(summary.get("external_advisory"), dict) else None
    if ext_adv:
        lines.append(
            f"- **External Intel (CoinGecko):** `status={ext_adv.get('status')}` | `regime={ext_adv.get('macro_regime_tag')}` "
            f"| `btcd={ext_adv.get('btc_dominance_pct')}%` | `mcap={ext_adv.get('total_market_cap_usd_b')}B` "
            f"(`{ext_adv.get('market_cap_change_24h_pct')}%`) | `age={ext_adv.get('age_sec', 0.0)}s`"
        )
    lines += [
        "",
        "## 2. UsageLedger Telemetry",
        f"- Total Requests: `{u.get('total_requests', 0)}` (failures=`{u.get('failure_rate', 0.0)}`)",
        f"- Provider Input Tokens: `{u.get('sum_provider_input_tokens', 0)}` | Cache Read Tokens: `{u.get('sum_cache_read_tokens', 0)}`",
        f"- Visible Output Tokens: `{u.get('sum_output_tokens', 0)}` | Thinking Tokens: `{u.get('sum_thinking_tokens', 0)}`",
        f"- Sum IECU: `{sum_iecu}` | Latency p95 (ms): `{u.get('latency_imputed_p95_ms')}`",
        f"- **IECU Projections:** `1h≈{iecu_1h}` | `5h≈{iecu_5h}` | `24h≈{iecu_24h}`",
        f"- **ApiBudgetStats:** `rest_calls={api.get('rest_calls_total', 0)}`, `cache_hits={api.get('rest_cache_hits', 0)}`, `ws_updates={api.get('ws_updates_applied', 0)}`, `rl_retries={api.get('rate_limit_retries', 0)}`",
    ]
    drt = summary.get("dual_router_telemetry")
    if isinstance(drt, dict) and drt:
        lines += [
            "",
            "## 2B. 3-Tier Router Telemetry",
            f"- **GPU Tier (`{drt.get('gpu_url')}`, `{drt.get('gpu_model')}`):** calls=`{drt.get('gpu_calls', 0)}` | p50=`{drt.get('gpu_p50_ms')}`ms | p95=`{drt.get('gpu_p95_ms')}`ms | peak_vram=`{drt.get('peak_vram_mib', 0.0)}` MiB",
            f"- **CPU Tier (`{drt.get('cpu_url')}`, `{drt.get('cpu_model')}`):** calls=`{drt.get('cpu_calls', 0)}` | p50=`{drt.get('cpu_p50_ms')}`ms | p95=`{drt.get('cpu_p95_ms')}`ms",
            f"- **Cloud Tier (`{drt.get('cloud_url')}`, `{drt.get('cloud_model')}`):** calls=`{drt.get('cloud_calls', 0)}` | p50=`{drt.get('cloud_p50_ms')}`ms | p95=`{drt.get('cloud_p95_ms')}`ms",
            f"- **Safety & Savings:** deterministic_local_vetos=`{drt.get('deterministic_local_vetos', 0)}` (saved cloud calls) | fail_closed_events=`{drt.get('fail_closed_events', 0)}`",
        ]
    lines += [
        "",
        "## 3. Cycle Log",
        "| # | UTC | BTC_15m/4h | Action | Symbol | Type | Entry/SL/TP | Risk/Conv | Notional | ExecStatus | OpenPos | uPnL | Think | IECU_cum |",
        "|---:|---|---|---|---|---|---|---|---:|---|---:|---:|---|---:|",
    ]
    for c in cycles:
        sz = c.get("sizing") if isinstance(c.get("sizing"), dict) else {}
        rc = f"{sz.get('risk_score')}/{sz.get('conviction')}" if sz else "-"
        notional = sz.get("notional_vst", "-") if sz else "-"
        esl_tp = (
            f"{c.get('entry_price') or '-'} / {c.get('sl_price') or '-'} / {c.get('tp_price') or '-'}"
        )
        lines.append(
            f"| {c.get('cycle')} | `{c.get('ts_utc', '-')}` | `{c.get('btc_pulse', '-')}` | "
            f"`{c.get('action')}` | `{c.get('symbol')}` | `{c.get('order_type') or '-'}` | "
            f"`{esl_tp}` | `{rc}` | `{notional}` | `{c.get('execution_status')}` | "
            f"{c.get('open_positions_count', 0)} | {c.get('unrealized_pnl_vst', 0.0)} | "
            f"`{c.get('thinking_level')}` | {c.get('iecu_cum', '-')} |"
        )

    lines.extend(["", "## 4. Full Thesis & Decision Chronology"])
    if not cycles:
        lines.append("- No cycles recorded yet.")
    for c in cycles:
        sz = c.get("sizing") if isinstance(c.get("sizing"), dict) else {}
        lines.extend(
            [
                f"### Cycle #{c.get('cycle')} (`{c.get('decision_id')}` — `{c.get('action')}` `{c.get('symbol')}`)",
                f"- **Regime Read:** {c.get('regime_read') or 'N/A'}",
                f"- **Primary Edge:** {c.get('primary_edge') or 'N/A'}",
                f"- **Counter Thesis:** {c.get('counter_thesis') or 'N/A'}",
                f"- **Hold Blocker / Validator:** `blocker={c.get('hold_blocker_code')}` | `passed={c.get('validator_passed')}` (`{c.get('validator_reason')}`)",
                f"- **Sizing Components:** `{json.dumps(sz.get('components'), sort_keys=True) if sz.get('components') else 'N/A'}`",
            ]
        )

    lines.extend(["", "## 5. PositionProtectionWatcher Actions & Exit Cleanup"])
    if watcher_actions:
        for act in watcher_actions:
            lines.append(f"- `{act}`")
    else:
        lines.append("- No watcher mutations triggered.")
    lines.append(f"- **Exit Cleanup:** `{json.dumps(summary.get('exit_cleanup') or {}, sort_keys=True)}`")

    policy_actions = list(summary.get("policy_executed_actions") or [])
    lines.extend(["", "## PolicyBridge Executed Actions"])
    if not policy_actions:
        lines.append("- No PolicyBridge trade mutations executed.")
    else:
        lines.append("| UTC | Kind | Symbol | Action | Entry / SL / TP | Margin / Lev | Order ID | Status |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for pa in policy_actions:
            d = pa.get("details") if isinstance(pa.get("details"), dict) else pa
            esl_tp = f"{d.get('entry_price') or '-'} / {d.get('sl_price') or '-'} / {d.get('tp_price') or '-'}"
            m_lev = f"{d.get('margin_vst') or '-'} / {d.get('leverage') or '-'}x"
            oid = d.get("exchange_order_id") or pa.get("order_id") or "-"
            act = d.get("action") or pa.get("action") or "-"
            lines.append(
                f"| `{pa.get('ts_utc', '-')}` | `{pa.get('kind', '-')}` | `{pa.get('symbol', '-')}` | "
                f"`{act}` | `{esl_tp}` | `{m_lev}` | `{oid}` | `{pa.get('order_status') or pa.get('code') or '-'}` |"
            )

    lines.extend(["", "## 6. Cycle Errors, Rate-Limit Retries & Crash Traceback"])
    lines.append(f"- **Total Cycle Errors:** `{len(errors)}` | **BingX Rate-Limit Retries:** `{api.get('rate_limit_retries', 0)}`")
    for err in errors:
        lines.extend(
            [
                f"- **Cycle #{err.get('cycle')} (`{err.get('ts_utc')}`, quota=`{err.get('is_quota')}`):** `{err.get('error')}`",
                "```text",
                str(err.get("traceback") or "").strip(),
                "```",
            ]
        )
    if summary.get("fatal_traceback"):
        lines.extend(
            [
                "- **Fatal Crash Traceback:**",
                "```text",
                str(summary.get("fatal_traceback")).strip(),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


_render_session_markdown = _render_session_report


def _build_codex_transport(args: argparse.Namespace, ledger: UsageLedger) -> CodexDirectCliTransport:
    if args.model == "gemini-4-carbon":
        args.model = "default"
    return CodexDirectCliTransport(
        ledger, codex_bin=getattr(args, "codex_bin", None),
        reasoning_effort_override=getattr(args, "codex_reasoning_effort", None),
        stage1_reasoning_effort=getattr(args, "codex_stage1_effort", None),
        stage2_reasoning_effort=getattr(args, "codex_stage2_effort", None),
        compact_output=getattr(args, "hermes_token_diet", False),
        max_session_turns=16 if getattr(args, "hermes_token_diet", False) else 30,
        reuse_session=bool(getattr(args, "reuse_session", False)),
    )


def _resolve_scalp_tp_vst(value: float | None, style: str) -> float | None:
    if value is None:
        return 40.0 if style == "scalp-hedge" else None
    if not 30.0 <= value <= 500.0:
        raise ValueError("scalp-tp-vst must be between 30 and 500")
    return value


class _ScalpSessionBridge(HarnessBridge):
    """Apply the session's per-symbol cap to actual entry quantity before submission."""

    def submit_decision(self, decision, current_price, open_positions_count=0, position_qty=None, **kwargs):
        trade = decision if isinstance(decision, TradeDecision) else TradeDecision.model_validate(decision)
        if trade.action in ("OPEN_LONG", "OPEN_SHORT"):
            ref = (trade.entry_price or current_price) if trade.order_type == "LIMIT" else max(
                trade.entry_price or 0.0, current_price,
            )
            cap = self.executor.risk_guard.config.max_notional_per_pair_vst
            try:
                existing = sum(
                    abs(float(pos["contracts"])) * max(float(pos.get("mark_price") or ref), ref)
                    for pos in kwargs.get("open_positions") or [] if pos["symbol"] == trade.symbol
                )
                pending = sum(
                    max(0, float(order["amount"]) - float(order.get("filled") or 0)) * float(order["price"])
                    for order in kwargs.get("open_orders") or [] if order["symbol"] == trade.symbol
                    and str(order.get("reduceOnly")).lower() != "true"
                )
                available = min(trade.margin_vst * (trade.leverage or 1), cap - existing - pending)
                qty = math.floor(available / ref * 1_000_000) / 1_000_000
            except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
                qty = 0
            if qty <= 0 or not math.isfinite(ref) or ref <= 0:
                result = OrderResult(
                    client_order_id=self.executor.ledger.make_client_order_id(trade.decision_id, trade.symbol, trade.action),
                    symbol=trade.symbol, action=trade.action, status="REJECTED", error="SCALP_PAIR_NOTIONAL_UNAVAILABLE",
                )
                self._append_journal(trade, result)
                return result
            trade = trade.model_copy(update={"qty": qty})
        return super().submit_decision(trade, current_price, open_positions_count, position_qty, **kwargs)


def install_submission_barrier(executor, shutdown_event):
    """Close admission immediately, then drain in-flight executor calls before cleanup.

    Cancelling asyncio.to_thread does not stop its thread. The lock is therefore
    held by the synchronous executor, not the awaiting coroutine.
    """
    lock = threading.Lock()
    execute = executor.execute

    def guarded(*args, **kwargs):
        with lock:
            if shutdown_event.is_set():
                raise RuntimeError("SESSION_SHUTTING_DOWN")
            return execute(*args, **kwargs)

    def drain():
        with lock:
            pass

    executor.execute = guarded
    return execute, drain


async def verify_exit_flat(client, symbols, execute, *, retry_delay_sec=2.0):
    """Three cancel/close/cancel/verify passes; never claim FLAT on an API error."""
    result = dict(executed=True, exit_flat_verified=False, attempts=0, retries=0,
                  closed_symbols=[], cancelled_orders={}, errors=[])
    for attempt in range(1, 4):
        result.update(attempts=attempt, retries=attempt - 1)
        try:
            for sym in symbols:
                cancelled = await asyncio.to_thread(cancel_vst_open_orders, client, sym, entry_only=False)
                result["cancelled_orders"][sym] = result["cancelled_orders"].get(sym, 0) + cancelled.get("cancelled_count", 0)
            raw_status = await asyncio.to_thread(fetch_vst_status, client, fallback_symbols=symbols)
            if raw_status.get("status_complete") is False:
                raise RuntimeError("INCOMPLETE_EXCHANGE_STATUS")
            status = scope_vst_status_to_symbols(raw_status, symbols)
            for pos in status.get("open_positions") or []:
                side = str(pos.get("positionSide") or pos.get("side") or "").upper()
                if side not in ("LONG", "SHORT"):
                    raise ValueError("Unknown position side during exit")
                qty = float(pos.get("contracts") or 0)
                if qty <= 0:
                    continue
                dec = TradeDecision(decision_id="sess-exit-" + uuid.uuid4().hex,
                    symbol=pos["symbol"], action="CLOSE_" + side, order_type="MARKET",
                    qty=qty, reason="Session shutdown cleanup")
                await asyncio.to_thread(execute, dec,
                    current_price=float(pos.get("mark_price") or pos.get("entry_price") or 0),
                    open_positions_count=len(status.get("open_positions") or []),
                    position_qty=qty, open_positions=status.get("open_positions", []),
                    open_orders=status.get("open_orders", []), protective_close=True)
                result["closed_symbols"].append(pos["symbol"])
            for sym in symbols:
                await asyncio.to_thread(cancel_vst_open_orders, client, sym, entry_only=False)
            raw_status = await asyncio.to_thread(fetch_vst_status, client, fallback_symbols=symbols)
            if raw_status.get("status_complete") is False:
                raise RuntimeError("INCOMPLETE_EXCHANGE_STATUS")
            status = scope_vst_status_to_symbols(raw_status, symbols)
            margin = _compute_equity_breakdown(status, default_leverage=1)["open_orders_est_margin_vst"]
            result.update(open_positions_count=len(status.get("open_positions") or []),
                          open_orders_count=len(status.get("open_orders") or []),
                          open_orders_locked_margin_vst=margin)
            if not result["open_positions_count"] and not result["open_orders_count"] and margin == 0:
                result["exit_flat_verified"] = True
                break
        except Exception as exc:
            result["errors"].append(type(exc).__name__)
        if attempt < 3:
            await asyncio.sleep(retry_delay_sec)
    return result


def validate_shark_startup(args, symbols):
    """Validate the scoped VST hedge universe and leg capacity before startup."""
    allowed = set(CANONICAL_7_SYMBOLS) | {"SUIUSDT"}
    if getattr(args, "margin_mode", "ISOLATED") != "CROSS" or not symbols or not set(symbols) <= allowed:
        raise ValueError("Shark requires CROSS and a nonempty supported VST universe")
    max_allowed_legs = max(6, 2 * len(set(symbols)))
    if not (0 < args.shark_margin_vst <= args.max_margin_vst and args.shark_tp_vst > 0
            and args.auto_hedge_loss_vst >= 0 and 1 <= args.max_open_legs <= max_allowed_legs):
        raise ValueError(
            f"Invalid Shark sizing or protection settings "
            f"(shark_margin_vst={args.shark_margin_vst}, max_margin_vst={args.max_margin_vst}, "
            f"shark_tp_vst={args.shark_tp_vst}, auto_hedge_loss_vst={args.auto_hedge_loss_vst}, "
            f"max_open_legs={args.max_open_legs} > max_allowed={max_allowed_legs} for {len(set(symbols))} symbols)"
        )


_EXT_SIGNAL_ERR_LOGGED = False


def _enrich_bundle_v45_signals(
    bundle: Any,
    *,
    signal_client: Any | None = None,
    drift_detector: Any | None = None,
) -> bool:
    """Fail-soft v4.5 enrichment: institutional_features + PublicSignalFeedClient + PageHinkley drift.

    Strictly preserves execution-venue VST `spread_bps` (Signal Feed != Execution Feed).
    Returns `drift_alert_active` bool.
    """
    global _EXT_SIGNAL_ERR_LOGGED
    from quantum_edge_core.market_data.institutional_features import (
        classify_anti_retail_interaction,
        compute_bb_kc_squeeze,
        compute_bns_semivariance_and_jump,
        compute_cross_sectional_funding_z,
        compute_cusum_bar_trigger,
        compute_funding_window_state,
        compute_kyle_lambda_and_vpin_proxy,
        compute_oi_price_quadrant,
        compute_perp_spot_divergence,
        compute_regime_physics,
    )

    inst_by_sym: dict[str, dict[str, Any]] = {}
    funding_map: dict[str, float] = {}
    for sym, ctx in (bundle.contexts_by_symbol or {}).items():
        fr = (ctx.get("derivatives") or {}).get("funding_rate")
        if isinstance(fr, (int, float)):
            funding_map[sym] = float(fr)
    cs_fz_map = compute_cross_sectional_funding_z(funding_map) if len(funding_map) >= 2 else {}
    now_sec = time.time()

    deribit_vol: dict[str, Any] | None = None
    if signal_client is not None:
        try:
            dv = signal_client.fetch_deribit_forward_signals("BTC")
            if dv is not None:
                deribit_vol = dv.to_dict() if hasattr(dv, "to_dict") else dict(dv.__dict__)
        except Exception as exc:
            if not _EXT_SIGNAL_ERR_LOGGED:
                _EXT_SIGNAL_ERR_LOGGED = True
                print(f"[SIGNAL_FEED_WARN] PublicSignalFeedClient Deribit failed: {type(exc).__name__}: {exc}", flush=True)
            deribit_vol = None

    feats_map = getattr(bundle, "features_by_symbol", None) or {}
    drift_active = False
    for sym, ctx in (bundle.contexts_by_symbol or {}).items():
        bars_15m = (ctx.get("ohlcv_by_tf") or {}).get("15m") or []
        closes = [
            float(b["close"]) if isinstance(b, dict) else float(b[4])
            for b in bars_15m
            if (isinstance(b, dict) and b.get("close") is not None) or (isinstance(b, (list, tuple)) and len(b) >= 5)
        ]
        fr_raw = funding_map.get(sym)
        funding_8h_bps = float(fr_raw) * 10_000.0 if fr_raw is not None else 0.0
        try:
            fwin = compute_funding_window_state(now_sec, funding_8h_bps)
        except Exception:
            fwin = {"state": "NORM"}
        mf = feats_map.get(sym)
        row: dict[str, Any] = {
            "cs_funding_z": cs_fz_map.get(sym, round(funding_8h_bps, 2) if fr_raw is not None else None),
            "fund_win": fwin.get("state", "NORM") if isinstance(fwin, dict) else "NORM",
            "beta_to_btc": (getattr(mf, "beta_to_btc", None) if mf is not None else (1.0 if sym == "BTCUSDT" else None)),
            "resid_alpha_4h_bps": (getattr(mf, "resid_alpha_4h_bps", None) if mf is not None else (0.0 if sym == "BTCUSDT" else None)),
        }
        if len(closes) >= 20:
            try:
                phys = compute_regime_physics(closes)
                row.update(
                    regime=phys.get("regime"),
                    vr4=phys.get("vr4"),
                    pe3=phys.get("pe3"),
                    hurst_dfa=phys.get("hurst_dfa"),
                    ker20=phys.get("ker20"),
                )
            except Exception:
                pass
            try:
                bns = compute_bns_semivariance_and_jump(closes)
                row["bns_jump_ratio"] = bns.get("jump_ratio")
            except Exception:
                pass
            try:
                rets_bps = [
                    (closes[i] - closes[i - 1]) / max(closes[i - 1], 1e-9) * 10_000.0
                    for i in range(1, len(closes))
                ]
                cus = compute_cusum_bar_trigger(rets_bps)
                row["cusum_signal"] = cus.get("signal", 0)
            except Exception:
                pass
        if len(bars_15m) >= 20:
            try:
                kl = compute_kyle_lambda_and_vpin_proxy(bars_15m)
                row["kyle_lambda_bps"] = kl.get("kyle_lambda_bps")
            except Exception:
                pass
            try:
                sqz = compute_bb_kc_squeeze(bars_15m)
                row["bb_kc_squeeze_rv"] = sqz.get("rv_ratio")
            except Exception:
                pass
        if signal_client is not None:
            try:
                oi_rows = signal_client.fetch_oi_history_15m(sym, limit=4)
                if len(oi_rows) >= 2 and len(closes) >= 2:
                    oi_delta_pct = (
                        (float(oi_rows[-1].get("open_interest", oi_rows[-1].get("oi"))) - float(oi_rows[0].get("open_interest", oi_rows[0].get("oi"))))
                        / max(float(oi_rows[0].get("open_interest", oi_rows[0].get("oi"))), 1e-9)
                        * 100.0
                    )
                    px_delta_pct = (closes[-1] - closes[-2]) / max(closes[-2], 1e-9) * 100.0
                    row["oi_quad"] = compute_oi_price_quadrant(px_delta_pct, oi_delta_pct)
            except Exception as exc:
                if not _EXT_SIGNAL_ERR_LOGGED:
                    _EXT_SIGNAL_ERR_LOGGED = True
                    print(f"[SIGNAL_FEED_WARN] PublicSignalFeedClient OI({sym}) failed: {type(exc).__name__}: {exc}", flush=True)
            try:
                spot_q = signal_client.fetch_spot_price(sym)
                last_p = (ctx.get("market_snapshot") or {}).get("last_price")
                if spot_q is not None and last_p:
                    sp_px = float(getattr(spot_q, "price", 0.0) or 0.0)
                    if sp_px > 0.0:
                        psd = compute_perp_spot_divergence(float(last_p), sp_px)
                        row["ps_div"] = psd.get("basis_bps") if isinstance(psd, dict) else psd
            except Exception:
                pass
        if "oi_quad" not in row and mf is not None and getattr(mf, "oi_delta_1h_pct", None) is not None and len(closes) >= 5:
            try:
                px_1h_pct = (closes[-1] - closes[-5]) / max(closes[-5], 1e-9) * 100.0
                row["oi_quad"] = compute_oi_price_quadrant(px_1h_pct, float(mf.oi_delta_1h_pct))
            except Exception:
                pass
        try:
            row["anti_retail"] = classify_anti_retail_interaction(
                regime=str(row.get("regime") or "TRANSITION"),
                oi_quadrant=str(row.get("oi_quad") or "NEUTRAL"),
                funding_z=float(row.get("cs_funding_z") or 0.0),
                kyle_lambda_z=0.0,
            )
        except Exception:
            pass
        inst_by_sym[sym] = row
        micro = ctx.setdefault("microstructure_and_liquidity", {})
        micro["institutional_features"] = row

    if drift_detector is not None:
        try:
            drift_active = bool(getattr(drift_detector, "drift_detected", False))
        except Exception:
            drift_active = False

    for attr_name, attr_val in (
        ("institutional_by_symbol", inst_by_sym),
        ("deribit_vol", deribit_vol),
        ("drift_alert_active", drift_active),
    ):
        try:
            setattr(bundle, attr_name, attr_val)
        except AttributeError:
            pass
    return drift_active


async def run_persistent_session(
    args: argparse.Namespace,
    *,
    transport_override: LLMTransport | None = None,
    exchange_client_override: Any | None = None,
    dual_router_override: Any | None = None,
) -> dict[str, Any]:
    """Execute a persistent RAM-First multi-cycle VST session in a single Python process."""
    with contextlib.suppress(Exception):
        faulthandler.enable()
    started_utc = datetime.now(timezone.utc).isoformat()
    symbols = tuple(s.strip().upper() for s in str(args.symbols).split(",") if s.strip())
    runner_mode = getattr(args, "mode", "polling")
    director_mode = getattr(args, "director_mode", "internal-llm")
    external_director = director_mode == "external-tui"
    policy_port = getattr(args, "policy_bridge_port", 0)
    if type(policy_port) is not int or not 0 <= policy_port <= 65535 or (external_director and not policy_port):
        raise ValueError("External director requires a valid nonzero policy bridge port")
    trading_style = getattr(args, 'trading_style', 'standard')
    allow_hedge = bool(getattr(args, 'allow_hedge', False) or trading_style in ('scalp-hedge', 'shark-cross-hedge', 'shark-lock-ddn'))
    no_llm_loss_close = bool(getattr(args, 'no_llm_loss_close', False) or trading_style in ('scalp-hedge', 'shark-cross-hedge', 'shark-lock-ddn'))
    scalp_tp_vst = _resolve_scalp_tp_vst(getattr(args, "scalp_tp_vst", None), trading_style)
    min_ev_floor_bps = getattr(args, 'min_ev_floor_bps', None)
    if min_ev_floor_bps is None:
        min_ev_floor_bps = 1.5 if trading_style == 'scalp-hedge' else 8.0
    shm = ShmSnapshotStore(getattr(args, "shm_dir", DEFAULT_SHM_DIR))
    dry_run = not bool(args.live_vst)
    if external_director and not dry_run and trading_style != "shark-lock-ddn":
        raise ValueError("Live VST external director requires shark-lock-ddn")
    reuse_session = bool(getattr(args, "reuse_session", False) or (
        args.transport == "agy-direct" and getattr(args, "reuse_agy_session", False)
    ))
    event_log_arg = getattr(args, "event_log_path", None)
    event_log_path = Path(event_log_arg) if event_log_arg is not None else None
    report_out_arg = getattr(args, "report_out", None)
    report_out_path = Path(report_out_arg) if report_out_arg is not None else None
    gdrive_every_n = max(0, int(getattr(args, "gdrive_sync_every_cycles", 6)))
    quota_cooldown_sec = max(0.0, float(getattr(args, "quota_cooldown_sec", 900.0)))

    session_started_utc = datetime.now(timezone.utc).isoformat()
    usage_ledger = UsageLedger(args.ledger_db)
    order_ledger = OrderLedger(args.order_ledger_db)
    risk_cfg = RiskConfig.for_qe_isolated_50x(
        symbols=symbols,
        max_margin_vst=args.max_margin_vst,
        max_leverage=args.max_leverage,
        max_open_positions=args.max_open_positions,
        max_notional_per_pair_vst=min(args.max_notional_vst, args.max_margin_vst * args.max_leverage)
        if trading_style == "scalp-hedge" else args.max_notional_vst,
    )
    if not 0 < args.min_risk_vst <= args.max_risk_vst:
        raise ValueError("risk budgets must be positive and ordered")
    shark = trading_style in ("shark-cross-hedge", "shark-lock-ddn")
    margin_mode = getattr(args, "margin_mode", "ISOLATED")
    if shark:
        validate_shark_startup(args, symbols)
        risk_cfg.trading_style = trading_style
        if not risk_cfg.shark_demo:
            raise ValueError("Shark requires REAL_TRADING=false")
        risk_cfg.shark_margin_vst = args.shark_margin_vst
        risk_cfg.max_open_positions = args.max_open_legs
    risk_cfg.min_risk_per_trade_vst = args.min_risk_vst
    risk_cfg.max_risk_per_trade_vst = args.max_risk_vst
    risk_cfg.pair_capital_budget_vst = getattr(args, "pair_capital_budget_vst", None)
    risk_cfg.risk_per_trade_r_pct = getattr(args, "risk_per_trade_r_pct", .02)
    risk_cfg.max_effective_leverage_per_pair = getattr(args, "max_effective_leverage_per_pair", 4.)
    risk_guard = LeanRiskGuard(risk_cfg)

    thesis_db_path = args.thesis_db
    if thesis_db_path is None:
        if args.transport == "mock" and dry_run:
            thesis_db_path = get_ram_tmp_dir("sessions") / f"mock_thesis_{uuid.uuid4().hex[:6]}.sqlite3"
        else:
            thesis_db_path = CANONICAL_SSD_DURABLE_PATHS["thesis_memory"]
    thesis_store = ThesisMemoryStore(thesis_db_path)

    if exchange_client_override is not None:
        ex_client = exchange_client_override
    elif not dry_run:
        ex_client = create_bingx_vst_client()
    else:
        class _SessionOfflinePaperClient(PaperExchangeClient):
            _qe_sandbox_verified = True

            def fetch_balance(self) -> dict[str, Any]:
                return {"VST": {"free": 10000.0, "total": 10000.0, "used": 0.0}}

            def fetch_positions(self) -> list[dict[str, Any]]:
                return []

            def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
                return []

        ex_client = _SessionOfflinePaperClient()

    eff_cloud_proxy_url = str(
        getattr(args, "cloud_proxy_url", None)
        or getattr(args, "proxy_url", None)
        or os.environ.get("QE_LLM_CLOUD_URL")
        or os.environ.get("AGY_PROXY_URL")
        or "http://127.0.0.1:8045/v1"
    ).strip()

    if external_director:
        transport: LLMTransport = _SessionMockTransport(usage_ledger)
    elif transport_override is not None:
        transport = transport_override
    elif args.transport == "mock":
        transport = _SessionMockTransport(
            usage_ledger, default_symbol=symbols[0] if symbols else "BNBUSDT"
        )
    elif args.transport == "agy-proxy":
        transport = AgyProxyTransport(
            usage_ledger,
            base_url=eff_cloud_proxy_url,
            record_to_ledger=True,
            preserve_explicit_model_alias=True,
        )
    elif args.transport == "codex-direct":
        transport = _build_codex_transport(args, usage_ledger)
    elif args.transport == "gemini-direct":
        from quantum_edge_ml.model_router.backends.google_gemini import GeminiDirectClient
        transport = GeminiDirectClient(usage_ledger)
    else:
        transport = AgyDirectCliTransport(
            usage_ledger,
            reuse_session=reuse_session,
            record_to_ledger=True,
            pass_json_schema=True,
            preserve_explicit_model_alias=True,
        )

    limit_ttl_sec = max(0.0, float(getattr(args, "limit_order_ttl_min", 20.0)) * 60.0)
    hub_ep = getattr(args, "hub_zmq_endpoint", None)
    venue_profile = build_venue_profile(
        "BINGX_VST",
        signal_feed_venue="BINGX_MAINNET" if (runner_mode == "event-driven" or (hub_ep and not dry_run)) else "BINGX_VST",
    )
    order_fsm = OrderThesisFSMStore(args.order_ledger_db)
    executor = LeanExecutor(
        ex_client,
        order_ledger,
        risk_guard,
        order_fsm=order_fsm,
        limit_order_ttl_sec=limit_ttl_sec,
        allow_hedge=allow_hedge,
        no_llm_loss_close=no_llm_loss_close, margin_mode=margin_mode,
    )
    bridge_type = _ScalpSessionBridge if trading_style == "scalp-hedge" else HarnessBridge
    bridge = bridge_type(executor, journal_path=args.journal_path)
    snapshot_store = SnapshotStore()
    serializer = MarketContextSerializer()
    persona = getattr(args, "persona", "default")
    effort1 = effort2 = None
    if args.transport == "codex-direct":
        effort1 = getattr(args, "codex_stage1_effort", None) or getattr(args, "codex_reasoning_effort", None)
        effort2 = getattr(args, "codex_stage2_effort", None) or getattr(args, "codex_reasoning_effort", None)
    snapshot_format = str(getattr(args, "snapshot_format", "v45") or "v45")
    if snapshot_format not in ("v45", "legacy"):
        snapshot_format = "v45"
    enable_ext_signal_feeds = getattr(args, "enable_external_signal_feeds", None)
    if enable_ext_signal_feeds is None:
        enable_ext_signal_feeds = (snapshot_format == "v45")
    signal_feed_client: Any | None = None
    if enable_ext_signal_feeds and not dry_run:
        try:
            from quantum_edge_core.market_data.external_signal_feeds import PublicSignalFeedClient

            signal_feed_client = PublicSignalFeedClient(timeout_sec=4.0)
        except Exception:
            signal_feed_client = None

    assembler = PrefixContextAssembler(
        persona=persona,
        serializer=serializer,
        thesis_store=thesis_store,
        snapshot_store=snapshot_store,
        include_images=False,
        risk_limits=risk_cfg,
        trading_style=trading_style,
        snapshot_format=snapshot_format,
    )
    forecast_provider = LocalForecastProvider(refit_interval_sec=900.0)
    position_sizer = ConvictionPositionSizer()
    enable_dual_local = bool(
        not external_director
        and (getattr(args, "enable_dual_local_router", False) or dual_router_override is not None)
    )
    local_llm_url = None if external_director else getattr(args, "local_llm_url", None)
    local_critic_url = str(getattr(args, "local_critic_url", "http://127.0.0.1:8082/v1"))
    local_gpu_model = str(getattr(args, "local_gpu_model", "gemma-4-e4b-it-q4_k_m"))
    local_cpu_model = str(getattr(args, "local_cpu_model", "qwen3.5-4b"))
    local_llm_model = str(
        local_gpu_model if enable_dual_local else getattr(args, "local_llm_model", "qwen3.5-4b-q4_k_m")
    )
    enable_local_critic = bool(getattr(args, "enable_local_critic", False) or enable_dual_local)
    dual_router: Any | None = None
    if enable_dual_local:
        if dual_router_override is not None:
            dual_router = dual_router_override
        else:
            from quantum_edge_ml.model_router.dual_local_router import (
                DualLocalModelRouter,
                DualLocalRouterConfig,
            )

            dual_cfg = DualLocalRouterConfig(
                gpu_url=str(local_llm_url or os.environ.get("QE_LLM_GPU_URL") or "http://127.0.0.1:8081/v1"),
                cpu_url=str(local_critic_url or os.environ.get("QE_LLM_CPU_URL") or "http://127.0.0.1:8082/v1"),
                dual_enabled=True,
                gpu_model=local_gpu_model,
                cpu_model=local_cpu_model,
                cloud_model=str(getattr(args, "tier2_model", None) or args.model),
                cloud_url=eff_cloud_proxy_url,
            )
            dual_router = DualLocalModelRouter(
                config=dual_cfg,
                ledger=usage_ledger,
                cloud_transport=transport,
            )
        local_transport: LocalLlamaCppTransport | None = dual_router.gpu_transport
    else:
        local_transport = (
            LocalLlamaCppTransport(
                base_url=str(local_llm_url),
                model_name=local_llm_model,
                usage_ledger=usage_ledger,
            )
            if local_llm_url
            else None
        )
    lock_ledger = LockLedgerV1(order_ledger)
    model_fields = _session_model_fields(args, local_llm_model if local_transport is not None else None)
    if external_director:
        model_fields.update(model="external-tui", stage1_model=None, tier2_model=None, tier2_escalation_model=None)
    tier2_model = model_fields["tier2_model"]
    tier2_escalation_model = model_fields["tier2_escalation_model"]
    effort_router = ReasoningEffortRouter(model_id=tier2_model or args.model)

    def refresh_effective_models() -> None:
        model_fields["effective_models"] = sorted({
            row["model_provider_id"] for row in usage_ledger.fetch_usage_rows(since_utc=session_started_utc)
            if row["model_provider_id"]
        })
    deep_lock_escalation_vst = float(getattr(args, "deep_lock_escalation_vst", 150.0))
    lock_ddn_cfg = None
    if trading_style == "shark-lock-ddn":
        from quantum_edge_core.lock_bot.ddn import LockDDNConfig

        lock_ddn_cfg = LockDDNConfig(
            allow_blind_single_leg_auto_hedge=False,
            enable_autonomous_profit_trim=True,
            max_pair_loss_vst=getattr(args, "max_pair_loss_vst", None),
            max_step_frac=min(0.25, max(0.10, float(getattr(args, "lock_scalp_chunk_pct", 0.25)))),
            alloc_alpha=float(getattr(args, "lock_trim_alloc", 0.70)),
            exit_profit_target_vst=float(getattr(args, "lock_exit_target_vst", 25.0)),
        )
    stale_limit_hard_ttl_sec = float(getattr(args, "stale_limit_hard_ttl_sec", 7200.0))
    limit_runaway_bps = float(getattr(args, "limit_runaway_bps", 45.0))
    no_new_entries_before_end_min = float(getattr(args, "no_new_entries_before_end_min", 30.0))
    watcher = PositionProtectionWatcher(
        ex_client,
        bridge,
        allowed_symbols=symbols,
        interval_sec=float(args.protection_interval_sec),
        idle_interval_sec=float(getattr(args, "protection_idle_interval_sec", 25.0)),
        limit_order_ttl_sec=limit_ttl_sec,
        stale_limit_hard_ttl_sec=stale_limit_hard_ttl_sec,
        limit_runaway_bps=limit_runaway_bps,
        enable_stepped_profit_protection=bool(getattr(args, "enable_stepped_profit", False)),
        enable_breakeven_sl=bool(getattr(args, "enable_breakeven_sl", True)),
        breakeven_trigger_pct=float(getattr(args, "be_trigger_pct", 0.50)),
        breakeven_offset_pct=float(getattr(args, "be_offset_pct", 0.20)),
        venue_profile=venue_profile,
        order_fsm=order_fsm,
        thesis_store=thesis_store,
        order_ledger=order_ledger, usage_ledger=usage_ledger,
        lock_ledger=lock_ledger,
        lock_ddn_config=lock_ddn_cfg,
        reconciliation_since_ms=int(datetime.fromisoformat(session_started_utc).timestamp()*1000),
        dry_run=dry_run,
        allow_hedge=allow_hedge, scalp_take_profit_vst=args.shark_tp_vst if shark else scalp_tp_vst,
        trading_style=trading_style, margin_mode=margin_mode,
        auto_hedge_loss_vst=args.auto_hedge_loss_vst if shark else 0,
    )
    orchestrator = DeterministicTradingOrchestrator(
        transport=transport,
        ledger=usage_ledger,
        assembler=assembler,
        bridge=bridge,
        effort_router=effort_router,
        position_sizer=position_sizer,
        order_fsm=order_fsm,
        venue_profile=venue_profile,
        local_transport=local_transport,
        dual_local_router=dual_router,
        enable_local_stage1=local_transport is not None and not getattr(args, "stage1_model", None),
        enable_adversarial_critic=bool(enable_local_critic and (dual_router is not None or local_transport is not None)),
        model_id=tier2_model or args.model,
        stage1_model_id=getattr(args, "stage1_model", None),
        stage1_thinking_override=ThinkingLevel(effort1) if effort1 else None,
        stage2_thinking_override=ThinkingLevel(effort2) if effort2 else None,
        hermes_token_diet=getattr(args, "hermes_token_diet", False),
        stage1_timeout_sec=args.stage1_timeout,
        stage2_timeout_sec=args.stage2_timeout,
        trading_style=trading_style, allow_hedge=allow_hedge, no_llm_loss_close=no_llm_loss_close,
        scalp_tp_vst=scalp_tp_vst, min_ev_floor_bps=min_ev_floor_bps,
        enable_stage0_prefilter=bool(getattr(args, "enable_stage0_prefilter", True)),
        stage0_min_ev_floor_bps=float(getattr(args, "stage0_min_ev_floor_bps", 8.0)),
        lock_ledger=lock_ledger,
        lock_ddn_controller=watcher.lock_ddn_controller,
        tier2_escalation_model_id=tier2_escalation_model,
        deep_lock_escalation_vst=deep_lock_escalation_vst,
    )
    watcher_error_classes: dict[str, str] = {}
    watcher_actions: list[str] = []
    session_api_stats = ApiBudgetStats()
    session_ohlcv_cache = OhlcvRamTtlCache()
    session_rate_limiter = (
        BingXRestRateLimiter(stats=session_api_stats) if not dry_run else None
    )

    hub_bridge: HubSnapshotBridge | None = None
    if hub_ep or runner_mode == "event-driven":
        hub_bridge = HubSnapshotBridge(
            endpoint=str(hub_ep or "tcp://127.0.0.1:5555"),
            shm_store=shm,
            venue_profile=venue_profile,
            feed_venue_id="BINGX_MAINNET",
        )
        if hub_ep:
            hub_bridge.start_background()

    atr_by_symbol: dict[str, tuple[float, int]] = {}
    rest_bbo_attempts: dict[str, float] = {}

    def observe_market_contexts(contexts) -> None:
        now_ms = int(time.time() * 1000)
        for symbol, ctx in contexts.items():
            atr = (ctx.get("structural_levels") or {}).get("atr_15m_bps")
            if atr is None:
                continue
            atr_by_symbol[symbol] = (atr, now_ms)
            snap = ctx.get("market_snapshot") or {}
            book = ctx.get("orderbook") or {}
            if snap.get("source") != "hub_ws_ram" and book.get("timestamp") and book.get("bids") and book.get("asks"):
                bid, ask = float(book["bids"][0][0]), float(book["asks"][0][0])
                if not 0 < bid < ask:
                    continue
                watcher.update_market_data(symbol, {
                    "atr_15m_bps": atr, "timestamp_ms": book["timestamp"], "source": "vst_rest",
                    "atr_observed_at_ms": now_ms,
                    "best_bid": bid, "best_ask": ask, "spread_bps": (ask - bid) / ((bid + ask) / 2) * 10_000,
                })

    def watcher_market_data():
        result = {}
        now_ms = int(time.time() * 1000)
        for symbol in watcher.active_market_symbols:
            atr, atr_observed_at = atr_by_symbol.get(symbol, (None, 0))
            if now_ms - atr_observed_at > 1_200_000:
                continue
            hub = hub_bridge.get_fresh_snapshot(symbol, watcher.max_market_lag_ms / 1000) if hub_bridge else None
            if (hub and hub.get("spread_override_allowed") and hub.get("bids") and hub.get("asks") and
                    str(hub.get("last_topic") or "").startswith("market.depth.") and
                    0 < float(hub["bid"]) < float(hub["ask"]) and
                    0 <= now_ms - int(hub.get("timestamp") or 0) <= watcher.max_market_lag_ms):
                quote = {
                    "best_bid": hub["bid"], "best_ask": hub["ask"], "source": "vst_ws",
                    "spread_bps": hub["spread_bps"], "timestamp_ms": hub["timestamp"],
                }
            elif not dry_run and time.monotonic() - rest_bbo_attempts.get(symbol, -math.inf) >= 4.5:
                rest_bbo_attempts[symbol] = time.monotonic()
                try:
                    quote = fetch_vst_watcher_bbo(
                        ex_client, symbol, rate_limiter=session_rate_limiter, stats=session_api_stats,
                    )
                except Exception as exc:
                    logging.getLogger(__name__).warning("VST watcher BBO unavailable for %s (%s)",
                                                        symbol, type(exc).__name__)
                    continue
                quote["source"] = "vst_rest"
            else:
                continue
            bid, ask = quote.get("best_bid", 0), quote.get("best_ask", 0)
            if 0 < bid < ask:
                result[symbol] = dict(quote, atr_15m_bps=atr, mark_price=(bid + ask) / 2,
                                      atr_observed_at_ms=atr_observed_at)
        return result

    if trading_style == "shark-lock-ddn":
        watcher.market_data_provider = watcher_market_data

    from quantum_edge_core.evaluation.alpha_attribution import StandardizedPageHinkley

    policy_executed_actions: list[dict[str, Any]] = []

    def _handle_bridge_event(kind: str, payload: dict[str, Any]) -> None:
        _append_durable_event(event_log_path, kind, payload)
        if kind == "DIRECTOR_MUTATION" and payload.get("ok") is True and payload.get("kind") in (
            "SUBMIT_TRADE_INTENT",
            "PYRAMID_ADD",
            "MANAGE_LIMIT_ORDER",
        ):
            policy_executed_actions.append({
                "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **payload,
            })

    drift_detector = StandardizedPageHinkley()
    shared_cpu_llm_lock = asyncio.Lock()
    strategist_transport = str(getattr(args, "strategist_transport", "local-vision-http") or "local-vision-http")
    strategist_model = str(getattr(args, "strategist_model", "") or (
        "gemini-4-hydrogen-high" if strategist_transport == "agy-cli" else "ministral-3-8b-instruct-vision"
    ))
    hourly_strategist = (
        HourlyStrategist(
            transport=strategist_transport,
            url=str(getattr(args, "strategist_url", "http://127.0.0.1:8083/v1") or "http://127.0.0.1:8083/v1"),
            model=strategist_model,
            cooldown_sec=float(getattr(args, "strategist_cooldown_sec", None) or (3300.0 if strategist_transport == "agy-cli" else 1800.0)),
            include_charts=bool(getattr(args, "strategist_include_charts", True)),
            cpu_llm_lock=shared_cpu_llm_lock,
        )
        if getattr(args, "enable_hourly_strategist", False)
        else None
    )
    strategist_task: asyncio.Task[Any] | None = None
    bridge_critic_url = (
        str(getattr(args, "local_critic_url", "") or "").strip()
        if (getattr(args, "enable_local_critic", False) or getattr(args, "enable_hourly_strategist", False))
        else ""
    )
    policy_bridge = DaemonPolicyBridgeServer(
        port=policy_port, token_file=getattr(args, "policy_bridge_token_file", "/dev/shm/quantumedge/policy_bridge.token"),
        allowed_symbols=symbols, bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue_profile,
        watcher=watcher, mode=director_mode, dry_run=dry_run,
        snapshot_max_age_sec=max(15, min(180, float(args.cycle_interval_sec) * 1.5)),
        event_sink=_handle_bridge_event,
        snapshot_format=snapshot_format,
        assembler=assembler,
        trading_journal=TradingJournal(ram_dir=args.journal_path.parent),
        local_critic_url=bridge_critic_url,
        local_critic_model=str(getattr(args, "local_critic_model", "qwen3.5-4b") or "qwen3.5-4b"),
        local_critic_timeout_sec=float(getattr(args, "local_critic_timeout_sec", 8.0) or 8.0),
        hourly_strategist=hourly_strategist,
        cpu_llm_lock=shared_cpu_llm_lock,
        allocated_budget_vst=getattr(args, "allocated_budget_vst", None),
        entry_mechanics=str(getattr(args, "entry_mechanics", "single") or "single"),
        cli_max_risk_vst=getattr(args, "max_risk_vst", None),
        portfolio_heat_cap_r=float(getattr(args, "portfolio_heat_cap_r", 1.8) or 1.8),
        cli_limit_runaway_bps=limit_runaway_bps,
        anchor_symbols=tuple(s.strip().upper() for s in str(getattr(args, "anchor_symbols", "BTCUSDT") or "BTCUSDT").split(",") if s.strip()),
        tier2_max_charts_per_turn=int(getattr(args, "tier2_max_charts_per_turn", 2) or 2),
    ) if policy_port else None
    watcher.event_sink = _handle_bridge_event
    if policy_bridge is not None:
        watcher.trading_journal = policy_bridge.journal
        watcher.on_exchange_close = policy_bridge.record_exchange_close
        policy_bridge.emit_effective_risk_config()

    replay_arg = getattr(args, "record_replay", None)
    replay_recorder: MarketSnapshotRecorder | None = None
    if replay_arg:
        r_target = None if str(replay_arg) == "AUTO_RAM" else Path(str(replay_arg))
        replay_recorder = MarketSnapshotRecorder(path=r_target)

    latest_session_path = (
        Path(getattr(args, "latest_session_ram"))
        if getattr(args, "latest_session_ram", None) is not None
        else get_ram_tmp_dir("sessions") / "latest_session.json"
    )

    stop_requested = asyncio.Event()
    shutdown_admission = threading.Event()
    cleanup_execute, drain_submissions = install_submission_barrier(executor, shutdown_admission)
    main_task = asyncio.current_task()
    shutdown_started = False

    def request_shutdown(_sig=None, _frame=None):
        nonlocal shutdown_started
        shutdown_admission.set()
        stop_requested.set()
        watcher.stop()
        notify_stopping()
        if not shutdown_started:
            shutdown_started = True
            main_task.cancel()

    old_handlers: dict[int, Any] = {}
    init_status = await asyncio.to_thread(
        fetch_vst_status,
        ex_client,
        fallback_symbols=symbols,
        rate_limiter=session_rate_limiter,
        stats=session_api_stats,
    )
    if args.fail_on_foreign_positions and any(p.get("symbol") not in symbols for p in init_status.get("open_positions", [])):
        raise ValueError("FOREIGN_POSITIONS_PRESENT")
    start_eq_bd = _compute_equity_breakdown(init_status, default_leverage=args.max_leverage)
    start_equity_vst = start_eq_bd["total_vst"]
    cur_eq_bd: dict[str, float | None] = dict(start_eq_bd)
    _append_durable_event(
        event_log_path,
        "SESSION_START",
        {
            "mode": "DRY_RUN" if dry_run else "LIVE_VST",
            "transport": args.transport,
            "director_mode": director_mode,
            **model_fields,
            "reuse_session": reuse_session,
            "symbols": list(symbols),
            "start_equity_vst": start_equity_vst,
            "duration_minutes": float(args.duration_minutes),
            "quota_cooldown_sec": quota_cooldown_sec,
        },
    )
    print(
        f"[START] QuantumEdge VST Session | mode={'DRY_RUN' if dry_run else 'LIVE_VST'} "
        f"| transport={args.transport} | stage1_model={model_fields['stage1_model']} "
        f"| tier2_model={tier2_model} | tier2_escalation_model={tier2_escalation_model} | effective_models=pending "
        f"| reuse_session={reuse_session} | style={trading_style} | scalp_tp_vst={scalp_tp_vst} "
        f"| persona={persona} stage1_effort={effort1 or 'low'} stage2_effort={effort2 or 'router'} cache_hit_pct=N/A "
        f"| symbols={','.join(symbols)} | TFs=1d/4h(P1)+1h/15m/5m(P2) "
        f"| cap={args.max_margin_vst} VST x {args.max_leverage}x | start_equity={start_equity_vst} VST",
        flush=True,
    )

    def record_watcher_error(kind: str) -> None:
        error = watcher.last_error or "UNKNOWN"
        if watcher_error_classes.get(kind) != error:
            watcher_error_classes[kind] = error
            with contextlib.suppress(OSError):
                _append_durable_event(event_log_path, "WATCHER_ERROR", {
                    "kind": kind, "error_class": error, "traceback": watcher.last_error_frames,
                    "attempt": watcher.ticks_attempted,
                })

    async def _watcher_loop() -> None:
        nonlocal last_completed_tick
        while not watcher._stop.is_set():
            tick_started = time.monotonic()
            try:
                prior_reconcile_errors = watcher.reconcile_errors
                res = await watcher.check_once()
                last_completed_tick = time.monotonic()
                if watcher.reconcile_errors != prior_reconcile_errors:
                    record_watcher_error("reconcile")
                watcher.touch_feed_heartbeat()
                new_acts = res.get("actions") or []
                with contextlib.suppress(OSError, ValueError, TypeError):
                    invalidated = {
                        action.split(":")[1] for action in new_acts
                        if action.startswith(("EMERGENCY_CLOSE_LONG:", "EMERGENCY_CLOSE_SHORT:"))
                    }
                    shm.write_atomic("positions_guard", {
                        **res, "updated_at": time.time(), "invalidated_symbols": sorted(invalidated),
                        "order_states": {sym: order_fsm.get_state(sym).value for sym in symbols},
                        "recent_actions": (watcher_actions + new_acts)[-20:],
                    })
                if new_acts:
                    watcher_actions.extend(new_acts)
                    _append_durable_event(
                        event_log_path,
                        "WATCHER_ACTION",
                        {
                            "actions": new_acts,
                            "watcher_mode": res.get("watcher_mode"),
                            "open_positions": res.get("open_positions"),
                        },
                    )
            except Exception:
                record_watcher_error("tick")
            try:
                await asyncio.wait_for(watcher._stop.wait(), timeout=max(0.1, watcher.next_sleep_sec - (time.monotonic() - tick_started)))
            except asyncio.TimeoutError:
                continue

    last_completed_tick = time.monotonic()
    watcher_task = None
    watchdog_task = None
    cycles: list[dict[str, Any]] = []
    errors_log: list[dict[str, Any]] = []
    fatal_traceback: str | None = None
    duration_sec = max(0.0, float(args.duration_minutes) * 60.0)
    t_start_mono = time.monotonic()
    deadline = math.inf if getattr(args, "run_until_stopped", False) else t_start_mono + duration_sec
    cg_flag = getattr(args, "enable_coingecko", None)
    enable_coingecko = (
        bool(cg_flag)
        if cg_flag is not None
        else (not external_director and not dry_run and str(getattr(args, "transport", "")) != "mock")
    )
    cg_ttl_sec = float(getattr(args, "coingecko_ttl_sec", 900.0))
    ext_intel_client = CoinGeckoIntelClient(ttl_sec=cg_ttl_sec) if enable_coingecko else None
    last_external_advisory: dict[str, Any] | None = None
    anchor_raw = str(getattr(args, "anchor_symbols", "") or "")
    anchor_symbols = [s.strip().upper() for s in anchor_raw.split(",") if s.strip()]
    fetch_symbols = list(dict.fromkeys([*symbols, *anchor_symbols]))
    prefetch = PreFetchCoordinator(
        ex_client,
        symbols=fetch_symbols,
        risk_config=risk_cfg,
        include_btc_leader=bool(getattr(args, "include_btc_leader", True)),
        include_live_btc=persona == "hermes",
        ohlcv_cache=session_ohlcv_cache,
        market_bridge=hub_bridge,
        replay_recorder=replay_recorder,
        rate_limiter=session_rate_limiter,
        api_stats=session_api_stats,
        external_intel_client=ext_intel_client,
        market_context_observer=observe_market_contexts if trading_style == "shark-lock-ddn" else None,
    )
    dispatcher = None
    pairs = {}
    market_leader = {}
    if runner_mode == "event-driven" and not external_director:
        dispatcher = EventDrivenTradingLoop(
            orchestrator=orchestrator, prefetch=prefetch, shm_store=shm, hub_bridge=hub_bridge,
            symbols=symbols, poll_tick_sec=getattr(args, "wakeup_tick_sec", 2.0),
            shadow_mode=getattr(args, "wakeup_shadow_mode", False),
            fallback_poll_interval_sec=float(args.cycle_interval_sec), dry_run=dry_run,
        )
    if dispatcher is not None:
        dispatcher.gate.global_min_wakeup_interval_sec = max(180.0, float(getattr(args, "min_wakeup_interval_sec", 180.0)))
    seq = 0
    cycle_errors_count = 0
    quota_stopped = False
    unhandled_crash = False
    exit_cleanup: dict[str, Any] = {
        "executed": False,
        "crash_preserved": False,
        "closed_symbols": [],
        "cancelled_orders": {},
    }

    def _build_snapshot_dict(
        *,
        sess_status: str,
        cur_eq: Any,
        upnl_val: float,
        open_pos: list[Any],
        open_ord: list[Any],
        usage_snap: dict[str, Any],
        api_snap: dict[str, int],
        finished: str | None = None,
    ) -> dict[str, Any]:
        protected_positions = []
        for position in open_pos:
            pos = dict(position)
            side = str(pos.get("positionSide") or pos.get("side") or "").upper()
            entry = float(pos.get("entry_price") or pos.get("entryPrice") or 0)
            leverage = float(pos.get("leverage") or 0)
            pos["p_liq"] = pos.get("liquidation_price") or pos.get("liquidationPrice")
            pos["d_guard"] = watcher.max_liq_distance_pct
            if side in ("LONG", "SHORT") and entry > 0 and leverage > 0:
                synthetic, _, guard = venue_profile.calc_isolated_liquidation(
                    str(pos.get("symbol")), side, entry, leverage,
                    isolated_margin_vst=pos.get("isolated_margin") or pos.get("initialMargin") or pos.get("margin"),
                    qty=float(pos.get("contracts") or 0) or None,
                )
                pos["p_liq"] = pos["p_liq"] or synthetic
                pos["d_guard"] = min(watcher.max_liq_distance_pct, guard)
            protected_positions.append(pos)
        ph_list = [c["p0_prefix_hash"] for c in cycles if c.get("p0_prefix_hash")]
        return {
            "status": sess_status,
            "session_status": sess_status,
            "runner_mode": runner_mode,
            "director_mode": director_mode,
            "venue_id": "BINGX_VST",
            "pairs": pairs,
            "market_leader": market_leader,
            "started_utc": started_utc,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "finished_utc": finished,
            "elapsed_sec": round(time.monotonic() - t_start_mono, 2),
            "duration_sec": duration_sec,
            "dry_run": dry_run,
            "transport": args.transport,
            "trading_style": trading_style, "margin_mode": margin_mode,
            "scalp_tp_vst": scalp_tp_vst,
            **model_fields,
            "reuse_session": reuse_session,
            "symbols": list(symbols),
            "scoped_realized_pnl_vst": sum(r["realized_net_pnl_vst"] for r in order_ledger.list_closed_trades(symbols=symbols, since_utc=session_started_utc)),
            "scoped_unrealized_pnl_vst": upnl_val,
            "account_equity_delta_vst": cur_eq - start_equity_vst if cur_eq is not None and start_equity_vst is not None else None,
            "start_equity_vst": start_equity_vst,
            "current_equity_vst": cur_eq,
            "end_equity_vst": cur_eq,
            "unrealized_pnl_vst": upnl_val,
            "open_positions": protected_positions,
            "open_orders": open_ord,
            "cycles_count": len(cycles),
            "cycle_errors_count": cycle_errors_count,
            "quota_stopped": quota_stopped,
            "unhandled_crash": unhandled_crash,
            "prefix_hash_stable": len(set(ph_list)) <= 1 if ph_list else False,
            "unique_prefix_hashes": sorted(set(ph_list)),
            "prefix_hash_scope": "P0_STATIC",
            "p1_context_hashes": sorted({c["p1_context_hash"] for c in cycles if c.get("p1_context_hash")}),
            "combined_prefix_hashes": sorted({c["prefix_hash"] for c in cycles if c.get("prefix_hash")}),
            "cycles": list(cycles),
            "errors": list(errors_log),
            "fatal_traceback": fatal_traceback,
            "watcher_attempts": watcher.ticks_attempted,
            "watcher_runs": watcher.ticks_completed,
            "watcher_errors": watcher.ticks_failed,
            "watcher_reconcile_errors": watcher.reconcile_errors,
            "watcher_quarantined_fills": watcher.quarantined_fills_total,
            "watcher_last_error": watcher.last_error,
            "watcher_last_tick_ts_ms": watcher.last_tick_ts_ms,
            "watcher_mode": watcher.last_mode,
            "watcher_actions": list(watcher_actions),
            "exit_cleanup": exit_cleanup,
            "usage_summary": usage_snap,
            "persona": persona, "stage1_effort": effort1 or "low", "stage2_effort": effort2 or "router",
            "cache_hit_pct": (round(100 * usage_snap.get("cache_token_fraction", 0), 2)
                              if usage_snap.get("sum_provider_input_tokens") else None),
            "cloud_cache_hit_pct": usage_snap.get("cloud_cache_hit_pct", 0.0),
            "local_kv_reuse_pct": usage_snap.get("local_kv_reuse_pct", 0.0),
            "cloud_iecu_per_hour": usage_snap.get("cloud_iecu_per_hour", 0.0),
            "stage0_prefilter_holds": int(getattr(orchestrator, "stage0_prefilter_holds_total", 0)),
            "stage1_escalation_rate_pct": (
                round(
                    100.0
                    * int(getattr(orchestrator, "stage1_escalations_total", 0))
                    / max(int(getattr(orchestrator, "stage1_cycles_total", 0)), 1),
                    2,
                )
                if int(getattr(orchestrator, "stage1_cycles_total", 0)) > 0
                else 0.0
            ),
            "critic_false_veto_rate_pct": 0.0,
            "api_stats": api_snap,
            "external_advisory": last_external_advisory,
            "external_intel_stats": ext_intel_client.stats if ext_intel_client is not None else {},
            "dual_router_telemetry": (
                dual_router.telemetry_snapshot() if dual_router is not None else None
            ),
            "policy_executed_actions": list(policy_executed_actions),
        }

    async def _flush_incremental_outputs(
        snap_payload: dict[str, Any], *, sync_gdrive_now: bool = False
    ) -> None:
        with contextlib.suppress(Exception):
            ram_snap = dict(snap_payload)
            ram_snap["cycles"] = (snap_payload.get("cycles") or [])[-10:]
            ram_snap["watcher_actions"] = (snap_payload.get("watcher_actions") or [])[-20:]
            _atomic_write_ram_json(latest_session_path, ram_snap)
            shm.write_atomic("session_live", ram_snap)
            if dispatcher is None:
                shm.write_atomic("wakeup_state", {"runner_mode": "polling", "last_triggers": {}})
        if report_out_path is not None:
            _atomic_write_text(report_out_path, _render_session_report(snap_payload))
            if sync_gdrive_now and getattr(args, "sync_gdrive", False):
                sync_script = ROOT / "tools" / "sync_report_to_gdrive.sh"
                if sync_script.is_file():
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            subprocess.run,
                            [str(sync_script), str(report_out_path)],
                            check=False,
                        )

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, request_shutdown)
        except (ValueError, RuntimeError):
            pass

    try:
        if policy_bridge is not None:
            await policy_bridge.start()
        watcher_task = asyncio.create_task(_watcher_loop())
        watchdog_task = asyncio.create_task(SystemdWatchdogHeartbeat().run_async(
            stop_requested, lambda: watcher.ticks_completed > 0 and
            not watcher_task.done() and time.monotonic() - last_completed_tick < 60))
        sd_notify("READY=1\nSTATUS=QE VST session running")
        while not stop_requested.is_set():
            trigger = None
            if dispatcher is not None:
                if time.monotonic() >= deadline:
                    break
                trigger = await dispatcher.poll_trigger()
                if trigger is None:
                    try:
                        await asyncio.wait_for(stop_requested.wait(), min(dispatcher.next_delay(), max(0, deadline - time.monotonic())))
                    except asyncio.TimeoutError:
                        pass
                    continue
            seq += 1
            cycle_action_cursor = len(watcher_actions)
            try:
                if not dry_run or exchange_client_override is not None:
                    bundle = await prefetch.fetch_all(include_analytics=True)
                else:
                    bundle = _build_offline_mock_bundle(symbols)
                watcher.touch_feed_heartbeat()

                forecasts = await asyncio.to_thread(forecast_provider.build_forecasts, bundle)
                drift_active = False
                if snapshot_format == "v45":
                    drift_active = await asyncio.to_thread(
                        _enrich_bundle_v45_signals,
                        bundle,
                        signal_client=signal_feed_client,
                        drift_detector=drift_detector,
                    )
                for symbol, forecast in forecasts.items():
                    bundle.scenarios_by_symbol[symbol] = orchestrator.evaluate_symbol_scenario(bundle, symbol, forecast)
                regime_sig = _derive_regime_signature(
                    forecasts, bundle.contexts_by_symbol, serializer
                )
                in_entry_cutoff, cutoff_reason = is_within_entry_cutoff_window(
                    deadline - time.monotonic(),
                    no_new_entries_before_end_min,
                    total_duration_sec=duration_sec,
                )
                if policy_bridge is not None:
                    policy_bridge.entry_cutoff_active = in_entry_cutoff
                    policy_bridge.entry_cutoff_reason = cutoff_reason if in_entry_cutoff else None
                    policy_bridge.drift_alert_active = drift_active
                    policy_bridge.publish(bundle, forecasts_by_symbol=forecasts)
                    if hourly_strategist is not None and (strategist_task is None or strategist_task.done()):
                        strat_trigger = hourly_strategist.should_trigger_scheduled()
                        if strat_trigger is not None:
                            async def _run_strat_bg(b_ref=bundle, s_ref=policy_bridge.snapshot() or {}, trig=strat_trigger) -> None:
                                try:
                                    res_s = await hourly_strategist.consult_async(
                                        bundle=b_ref,
                                        snapshot=s_ref,
                                        journal=policy_bridge.journal,
                                        trigger=trig,
                                        local_critic=policy_bridge.local_critic,
                                    )
                                    print(f"[STRATEGIST] trigger={trig} code={res_s.get('code')} conv={res_s.get('conversation_id')} err={res_s.get('error')}", flush=True)
                                except Exception as exc:
                                    print(f"[STRATEGIST] trigger={trig} fail_open={type(exc).__name__}: {exc}", flush=True)
                            strategist_task = asyncio.create_task(_run_strat_bg())
                    shm.write_atomic("director_snapshot", policy_bridge.snapshot())
                if external_director:
                    audit = DecisionAuditV1(
                        decision_id=f"snapshot-{bundle.snapshot_id}", snapshot_id=bundle.snapshot_id,
                        context_hash="", prefix_hash="", model_provider_id="external-tui",
                        thinking_level=ThinkingLevel.LOW, decision_payload={"action": "DIRECTOR_WAIT"},
                        validator_passed=True, validator_reason="SNAPSHOT_PUBLISHED",
                        execution_result={"status": "SKIPPED_HOLD"},
                    )
                elif in_entry_cutoff and not (bundle.vst_status.get("open_positions") or []):
                    audit = DecisionAuditV1(
                        decision_id=f"cutoff-{bundle.snapshot_id}",
                        snapshot_id=bundle.snapshot_id,
                        context_hash="",
                        prefix_hash="",
                        model_provider_id="deterministic-cutoff",
                        thinking_level=ThinkingLevel.LOW,
                        decision_payload={"action": "HOLD", "hold_blocker_code": "ACTIVE_POSITION_ON_TRACK"},
                        validator_passed=True,
                        validator_reason=cutoff_reason,
                        execution_result={"status": "SKIPPED_HOLD", "reason": cutoff_reason},
                    )
                else:
                    audit = await orchestrator.run_decision_cycle(
                        bundle,
                        trigger_summary=trigger or f"SESSION_CYCLE_{seq}",
                        forecasts_by_symbol=forecasts or None,
                        dry_run=dry_run,
                        current_seq=seq,
                        regime_signature=regime_sig,
                    )
                resync_mode_val = (
                    assembler.last_resync_mode.value
                    if assembler.last_resync_mode is not None
                    else "UNKNOWN"
                )
                # Codex sends changed P0/P1 sections in the resumed turn.
                if (resync_mode_val == "RESYNC" and hasattr(transport, "reset_session")
                        and not isinstance(transport, CodexDirectCliTransport)):
                    transport.reset_session()

                dp = audit.decision_payload
                exec_res = audit.execution_result or {}
                if dp.get("cloud_fail_closed") or str(audit.validator_reason or "").startswith("CLOUD_ARBITER_UNAVAILABLE_FAIL_CLOSED"):
                    _append_durable_event(
                        event_log_path,
                        "CLOUD_ARBITER_FAIL_CLOSED",
                        {
                            "cycle": seq,
                            "decision_id": audit.decision_id,
                            "reason": audit.validator_reason,
                            "cloud_error": dp.get("cloud_error"),
                        },
                    )
                elif str(audit.validator_reason or "").startswith("DETERMINISTIC_RISK_BRIEF_VETO"):
                    _append_durable_event(
                        event_log_path,
                        "DUAL_ROUTER_DETERMINISTIC_VETO",
                        {
                            "cycle": seq,
                            "decision_id": audit.decision_id,
                            "symbol": dp.get("symbol"),
                            "reason": audit.validator_reason,
                            "risk_brief": dp.get("deterministic_risk_brief"),
                        },
                    )
                sizing = dp.get("sizing")
                usage_snap = usage_ledger.summarize()
                refresh_effective_models()

                elapsed_s = round(time.monotonic() - t_start_mono, 1)
                now_utc_str = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
                print(
                    f"[{now_utc_str}] Cycle #{seq} ({elapsed_s}s/{round(duration_sec, 1)}s) "
                    f"| resync={resync_mode_val} | prefix_hash={audit.prefix_hash}",
                    flush=True,
                )
                market_leader = bundle.market_leader or {}
                ml = bundle.market_leader
                if isinstance(ml, dict) and ml.get("px") is not None:
                    print(
                        f"  BTC_LDR  | px={ml.get('px')} 15m={ml.get('chg_15m_bps')}bps "
                        f"1h={ml.get('chg_1h_bps')}bps 4h={ml.get('chg_4h_bps')}bps "
                        f"rsi15m={ml.get('rsi14_15m')} mc15m={ml.get('macd_15m')} trend={ml.get('trend')}",
                        flush=True,
                    )
                for sym in sorted(bundle.contexts_by_symbol.keys()):
                    ctx = bundle.contexts_by_symbol[sym]
                    snap = ctx.get("market_snapshot") or {}
                    s_1d = _format_tf_indicator_snippet(serializer, ctx, "1d")
                    s_4h = _format_tf_indicator_snippet(serializer, ctx, "4h")
                    fc = forecasts.get(sym)
                    feature = bundle.features_by_symbol.get(sym)
                    scenario = bundle.scenarios_by_symbol.get(sym)
                    pairs[sym] = {
                        "price": snap.get("last_price"), "spread_bps": snap.get("spread_bps"),
                        "trend_1d": s_1d, "trend_4h": s_4h, "hmm": fc.regime_probs if fc else None,
                        "vol_zscore": fc.vol_zscore if fc else None,
                        "beta_to_btc": getattr(feature, "beta_to_btc", None),
                        "ev_net_long": scenario.long_eval.best_ev_bps if scenario else None,
                        "ev_net_short": scenario.short_eval.best_ev_bps if scenario else None,
                    }
                    fc_txt = (
                        f"U={fc.regime_probs.get('UP', 0):.2f}/R={fc.regime_probs.get('RANGE', 0):.2f}/D={fc.regime_probs.get('DOWN', 0):.2f}"
                        if fc is not None
                        else "N/A"
                    )
                    print(
                        f"  PAIR     | {sym}: px={snap.get('last_price')} spr={snap.get('spread_bps')}bps "
                        f"| {s_1d} {s_4h} | FC:{fc_txt}",
                        flush=True,
                    )
                print(
                    f"  DECISION | action={dp.get('action')} sym={dp.get('symbol')} type={dp.get('order_type')} "
                    f"entry={dp.get('entry_price')} sl={dp.get('sl_price')} tp={dp.get('tp_price')} "
                    f"| think={audit.thinking_level.value} val={audit.validator_passed} ({audit.validator_reason})",
                    flush=True,
                )
                print(
                    f"  THESIS   | reg={dp.get('regime_read') or ''} | edge={dp.get('primary_edge') or ''} "
                    f"| ctr={dp.get('counter_thesis') or ''}",
                    flush=True,
                )
                if isinstance(sizing, dict):
                    print(
                        f"  SIZING   | ConvictionPositionSizer risk={sizing.get('risk_score')} conv={sizing.get('conviction')} "
                        f"| notional={sizing.get('notional_vst')} VST | margin={sizing.get('margin_vst')} x {sizing.get('leverage')}x "
                        f"| est_sl_loss={sizing.get('est_loss_at_sl_vst')} VST",
                        flush=True,
                    )
                pre_scoped = scope_vst_status_to_symbols(bundle.vst_status, symbols)
                if not dry_run and exec_res.get("status") not in (None, "SKIPPED_HOLD", "REJECTED"):
                    raw_post = await asyncio.to_thread(
                        fetch_vst_status, ex_client, fallback_symbols=symbols
                    )
                    post_scoped = scope_vst_status_to_symbols(raw_post, symbols)
                else:
                    post_scoped = pre_scoped
                upnl_sum = round(
                    sum(float(p.get("unrealized_pnl") or 0.0) for p in post_scoped.get("open_positions") or []),
                    4,
                )
                recent_prot = watcher_actions[cycle_action_cursor:]
                prot_suffix = f" | prot={','.join(recent_prot)}" if recent_prot else ""
                print(
                    f"  EXEC     | status={exec_res.get('status')} order_id={exec_res.get('exchange_order_id')} "
                    f"| pre_pos={pre_scoped.get('open_positions_count', 0)}/post_pos={post_scoped.get('open_positions_count', 0)} "
                    f"pre_ord={pre_scoped.get('open_orders_count', 0)}/post_ord={post_scoped.get('open_orders_count', 0)} "
                    f"uPnL={upnl_sum}{prot_suffix}",
                    flush=True,
                )
                print(
                    f"  LEDGER   | UsageLedger reqs={usage_snap.get('total_requests', 0)} "
                    f"(local={usage_snap.get('local_requests_count', 0)}/cloud={usage_snap.get('cloud_requests_count', 0)}) "
                    f"fail={usage_snap.get('failure_rate', 0.0)} "
                    f"| in={usage_snap.get('sum_provider_input_tokens', 0)} cache={usage_snap.get('sum_cache_read_tokens', 0)} "
                    f"out={usage_snap.get('sum_output_tokens', 0)} think={usage_snap.get('sum_thinking_tokens', 0)} "
                    f"| IECU={usage_snap.get('sum_iecu', 0.0)} cloud_iecu={usage_snap.get('cloud_iecu', usage_snap.get('sum_iecu', 0.0))} "
                    f"p95={usage_snap.get('latency_imputed_p95_ms')}ms",
                    flush=True,
                )
                api_snap = session_api_stats.snapshot()
                print(
                    f"  API      | rest_calls={api_snap['rest_calls_total']} cache_hits={api_snap['rest_cache_hits']} "
                    f"ws_updates={api_snap['ws_updates_applied']} rl_retries={api_snap['rate_limit_retries']} "
                    f"| watcher_mode={watcher.last_mode}",
                    flush=True,
                )
                ext_adv = getattr(bundle, "external_advisory", None)
                if isinstance(ext_adv, dict) and ext_adv:
                    last_external_advisory = dict(ext_adv)
                    ext_stats = ext_intel_client.stats if ext_intel_client is not None else {}
                    mcap_val = ext_adv.get("total_market_cap_usd_b")
                    mcap_b = f"{float(mcap_val):.0f}B" if isinstance(mcap_val, (int, float)) else "-"
                    mcap_chg = ext_adv.get("market_cap_change_24h_pct")
                    mcap_chg_s = f"({float(mcap_chg):+.1f}%)" if isinstance(mcap_chg, (int, float)) else ""
                    btcd = ext_adv.get("btc_dominance_pct")
                    btcd_s = f"{float(btcd):.1f}%" if isinstance(btcd, (int, float)) else "-"
                    print(
                        f"  EXT_INT  | src={ext_adv.get('source', 'coingecko')} st={ext_adv.get('status', 'UNAVAILABLE')} "
                        f"reg={ext_adv.get('macro_regime_tag', 'NEUTRAL')} mcap={mcap_b}{mcap_chg_s} btcd={btcd_s} "
                        f"age={float(ext_adv.get('age_sec') or 0.0):.0f}s "
                        f"hits={ext_stats.get('cache_hits', 0)} http={ext_stats.get('http_calls', 0)} err={ext_stats.get('errors', 0)}",
                        flush=True,
                    )

                ml_dict = bundle.market_leader if isinstance(bundle.market_leader, dict) else {}
                htf_info = dp.get("htf_alignment") if isinstance(dp.get("htf_alignment"), dict) else {}
                htf_status_str = str(htf_info.get("status") or "-")
                feats_map = getattr(bundle, "features_by_symbol", None) or {}
                feat_summary_dict: dict[str, dict[str, Any]] = {}
                feat_chunks: list[str] = []
                for sym_f in sorted(feats_map.keys()):
                    fo = feats_map[sym_f]
                    fd = fo.model_dump(mode="json") if hasattr(fo, "model_dump") else dict(fo)
                    feat_summary_dict[sym_f] = fd
                    roi_ch = "Y" if fd.get("liqmap_used_real_oi") else "N"
                    feat_chunks.append(
                        f"{sym_f}:beta={float(fd.get('beta_to_btc', 1.0)):.2f},"
                        f"ra4h={float(fd.get('resid_alpha_4h_bps', 0.0)):+.1f}bps,real_oi={roi_ch}"
                    )
                if feat_chunks or htf_status_str != "-":
                    scens_map = getattr(bundle, "scenarios_by_symbol", None) or {}
                    ev_chunks: list[str] = []
                    for sym_s in sorted(scens_map.keys()):
                        sc_o = scens_map[sym_s]
                        ev_chunks.append(
                            f"{sym_s}({sc_o.long_eval.best_ev_bps:+.1f}/{sc_o.short_eval.best_ev_bps:+.1f})"
                        )
                    ev_sfx = (" | EV(L/S)=" + ",".join(ev_chunks)) if ev_chunks else ""
                    print(
                        f"  FEAT_HTF | htf_status={htf_status_str} | " + " | ".join(feat_chunks) + ev_sfx,
                        flush=True,
                    )

                btc_pulse_str = (
                    f"{ml_dict.get('chg_15m_bps', 0)}/{ml_dict.get('chg_4h_bps', 0)}"
                    if ml_dict
                    else "-"
                )
                cycle_rec = {
                    "cycle": seq,
                    "ts_utc": now_utc_str,
                    "decision_id": audit.decision_id,
                    "snapshot_id": audit.snapshot_id,
                    "prefix_hash": audit.prefix_hash,
                    "p0_prefix_hash": hashlib.sha256(assembler.p0_static.encode()).hexdigest()[:16],
                    "p1_context_hash": (assembler.snapshot_store.current.base_hash if assembler.snapshot_store.current else ""),
                    "context_hash": audit.context_hash,
                    "resync_mode": resync_mode_val,
                    "btc_pulse": btc_pulse_str,
                    "action": dp.get("action"),
                    "symbol": dp.get("symbol"),
                    "order_type": dp.get("order_type"),
                    "entry_price": dp.get("entry_price"),
                    "sl_price": dp.get("sl_price"),
                    "tp_price": dp.get("tp_price"),
                    "confidence": dp.get("confidence"),
                    "hold_blocker_code": dp.get("hold_blocker_code"),
                    "htf_alignment": htf_info or None,
                    "market_features": feat_summary_dict,
                    "regime_read": dp.get("regime_read"),
                    "primary_edge": dp.get("primary_edge"),
                    "counter_thesis": dp.get("counter_thesis"),
                    "thinking_level": audit.thinking_level.value,
                    "complexity_score": audit.complexity_score,
                    "validator_passed": audit.validator_passed,
                    "validator_reason": audit.validator_reason,
                    "execution_status": exec_res.get("status"),
                    "open_positions_count": post_scoped.get("open_positions_count", 0),
                    "unrealized_pnl_vst": upnl_sum,
                    "iecu_cum": usage_snap.get("sum_iecu", 0.0),
                    "sizing": sizing,
                    "forecast_symbols": sorted(forecasts.keys()),
                }
                cycles.append(cycle_rec)
                cur_eq_bd = _compute_equity_breakdown(
                    bundle.vst_status, default_leverage=args.max_leverage
                )
                cur_eq_live = cur_eq_bd["total_vst"] if cur_eq_bd["total_vst"] is not None else start_equity_vst
                _append_durable_event(
                    event_log_path,
                    "CYCLE_COMPLETE",
                    {
                        "cycle": cycle_rec,
                        "current_equity_vst": cur_eq_live,
                        "usage_summary": usage_snap,
                        "api_stats": api_snap,
                        "external_advisory": last_external_advisory,
                    },
                )
                snap_inc = _build_snapshot_dict(
                    sess_status="IN_PROGRESS",
                    cur_eq=cur_eq_live,
                    upnl_val=upnl_sum,
                    open_pos=post_scoped.get("open_positions", []),
                    open_ord=post_scoped.get("open_orders", []),
                    usage_snap=usage_snap,
                    api_snap=api_snap,
                )
                await _flush_incremental_outputs(
                    snap_inc,
                    sync_gdrive_now=(gdrive_every_n > 0 and (seq % gdrive_every_n == 0)),
                )
            except Exception as cycle_exc:
                cycle_errors_count += 1
                is_quota = AgyDirectCliTransport._is_quota_error(cycle_exc) or (
                    isinstance(transport, AgyDirectCliTransport) and transport._is_burst_error(cycle_exc)
                )
                err_tb = traceback.format_exc()
                err_ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
                print(
                    f"[ERROR] Cycle #{seq} failed (quota={is_quota}): {cycle_exc}",
                    flush=True,
                )
                if hasattr(transport, "reset_session"):
                    transport.reset_session()
                err_rec = {
                    "cycle": seq,
                    "ts_utc": err_ts,
                    "is_quota": is_quota,
                    "error": str(cycle_exc)[:300],
                    "traceback": err_tb,
                }
                errors_log.append(err_rec)
                cycles.append(
                    {
                        "cycle": seq,
                        "ts_utc": err_ts,
                        "decision_id": None,
                        "snapshot_id": None,
                        "prefix_hash": "",
                        "context_hash": "",
                        "resync_mode": "ERROR",
                        "btc_pulse": "-",
                        "action": "CYCLE_ERROR",
                        "symbol": None,
                        "thinking_level": "N/A",
                        "complexity_score": None,
                        "validator_passed": False,
                        "validator_reason": str(cycle_exc)[:180],
                        "execution_status": "QUOTA_REACHED" if is_quota else "ERROR",
                        "open_positions_count": 0,
                        "unrealized_pnl_vst": 0.0,
                        "iecu_cum": usage_ledger.summarize().get("sum_iecu", 0.0),
                        "sizing": None,
                        "forecast_symbols": [],
                    }
                )
                _append_durable_event(event_log_path, "CYCLE_ERROR", err_rec)
                err_snap = _build_snapshot_dict(
                    sess_status="IN_PROGRESS",
                    cur_eq=start_equity_vst,
                    upnl_val=0.0,
                    open_pos=[],
                    open_ord=[],
                    usage_snap=usage_ledger.summarize(),
                    api_snap=session_api_stats.snapshot(),
                )
                await _flush_incremental_outputs(err_snap, sync_gdrive_now=False)

                if is_quota:
                    rem_after_q = deadline - time.monotonic()
                    if quota_cooldown_sec > 0.0 and rem_after_q > quota_cooldown_sec:
                        print(
                            f"[WARN] Quota reached on Cycle #{seq}; waiting {quota_cooldown_sec}s cooldown "
                            "(PositionProtectionWatcher stays ACTIVE)...",
                            flush=True,
                        )
                        _append_durable_event(
                            event_log_path,
                            "QUOTA_COOLDOWN_WAIT",
                            {
                                "cycle": seq,
                                "cooldown_sec": quota_cooldown_sec,
                                "remaining_sec": round(rem_after_q, 2),
                            },
                        )
                        try:
                            await asyncio.wait_for(
                                stop_requested.wait(), timeout=quota_cooldown_sec
                            )
                        except asyncio.TimeoutError:
                            pass
                        if stop_requested.is_set():
                            break
                        continue
                    quota_stopped = True
                    stop_requested.set()
                    break

            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or stop_requested.is_set():
                break
            if dispatcher is not None:
                continue
            sleep_for = min(float(args.cycle_interval_sec), remaining)
            if sleep_for <= 0.0:
                break
            try:
                await asyncio.wait_for(stop_requested.wait(), timeout=sleep_for)
            except asyncio.TimeoutError:
                pass
            if stop_requested.is_set():
                break
            if time.monotonic() >= deadline and len(cycles) >= 1:
                if len(cycles) == 1 and float(args.duration_minutes) > 0:
                    continue
                break
    except asyncio.CancelledError:
        if not shutdown_started:
            raise
    except KeyboardInterrupt:
        stop_requested.set()
    except BaseException:
        unhandled_crash = True
        fatal_traceback = traceback.format_exc()
        _append_durable_event(
            event_log_path,
            "FATAL_CRASH",
            {"traceback": fatal_traceback},
        )
        raise
    finally:
        exit_was_requested = stop_requested.is_set()
        shutdown_admission.set()
        stop_requested.set()
        shutdown_started = True
        notify_stopping()
        watcher.stop()
        if policy_bridge is not None:
            await policy_bridge.stop_accepting()
        # Do not cancel a to_thread writer: wait until it physically completes.
        if watcher_task is not None:
            await asyncio.gather(watcher_task, return_exceptions=True)
        await asyncio.to_thread(drain_submissions)
        if watchdog_task is not None:
            await watchdog_task
        if dispatcher is not None:
            dispatcher.gate.shadow_logger.close()

        if hub_bridge is not None:
            with contextlib.suppress(Exception):
                await hub_bridge.stop()
        if replay_recorder is not None:
            with contextlib.suppress(Exception):
                replay_recorder.close()

        should_close_on_exit = (
            not dry_run
            and watcher_task is not None
            and bool(args.close_on_exit)
            and (not unhandled_crash or bool(getattr(args, "close_on_crash", False)))
        )
        if not dry_run and bool(args.close_on_exit) and not should_close_on_exit:
            exit_cleanup["crash_preserved"] = True
            print(
                "[WARN] Crash exit: leaving positions & exchange SL/TP untouched (pass --close-on-crash to force close).",
                flush=True,
            )

        if should_close_on_exit:
            exit_cleanup.update(await verify_exit_flat(ex_client, symbols, cleanup_execute))
            _append_durable_event(event_log_path, "EXIT_FLAT_VERIFICATION", exit_cleanup)

        if not dry_run:
            try:
                await watcher.reconcile_all_pending_fills()
            except Exception as exc:
                errors_log.append({"error": f"FINAL_RECONCILE_FAILED: {exc}"})
        end_status = await asyncio.to_thread(
            fetch_vst_status,
            ex_client,
            fallback_symbols=symbols,
            rate_limiter=session_rate_limiter,
            stats=session_api_stats,
        )
        end_eq_bd = _compute_equity_breakdown(end_status, default_leverage=args.max_leverage)
        end_equity_vst = end_eq_bd["total_vst"]
        end_scoped = scope_vst_status_to_symbols(end_status, symbols)
        usage_summary = usage_ledger.summarize()
        refresh_effective_models()
        if dual_router is not None:
            with contextlib.suppress(Exception):
                await dual_router.close()
        elif local_transport is not None:
            with contextlib.suppress(Exception):
                await local_transport.close()
        if dual_router is None:
            await transport.close()
        order_fsm.close()
        thesis_store.close()
        usage_ledger.close()
        if policy_bridge is not None:
            await policy_bridge.close()
        for sig, prev in old_handlers.items():
            with contextlib.suppress(Exception):
                signal.signal(sig, prev)

    prefix_hashes = [c["p0_prefix_hash"] for c in cycles if c.get("p0_prefix_hash")]
    prefix_hash_stable = len(set(prefix_hashes)) <= 1 if prefix_hashes else False
    final_api_stats = session_api_stats.snapshot()

    if exit_cleanup.get("executed") and not exit_cleanup.get("exit_flat_verified"):
        final_session_status = "EXIT_NOT_FLAT"
    elif unhandled_crash:
        final_session_status = "CRASHED"
    elif quota_stopped:
        final_session_status = "STOPPED_BY_QUOTA"
    elif exit_was_requested:
        final_session_status = "STOPPED_BY_SIGNAL"
    else:
        final_session_status = "COMPLETED"

    ram_path = (
        Path(args.session_summary_ram)
        if args.session_summary_ram is not None
        else get_ram_tmp_dir("sessions") / f"session_{int(time.time())}_{uuid.uuid4().hex[:6]}.json"
    )
    ram_path.parent.mkdir(parents=True, exist_ok=True)
    finished_utc = datetime.now(timezone.utc).isoformat()
    summary = _build_snapshot_dict(
        sess_status=final_session_status,
        cur_eq=end_equity_vst,
        upnl_val=round(
            sum(float(p.get("unrealized_pnl") or 0.0) for p in end_scoped.get("open_positions") or []),
            4,
        ),
        open_pos=end_scoped.get("open_positions", []),
        open_ord=end_scoped.get("open_orders", []),
        usage_snap=usage_summary,
        api_snap=final_api_stats,
        finished=finished_utc,
    )
    if not dry_run:
        try:
            from quantum_edge_core.execution.bingx_vst_adapter import reconcile_vst_income_breakdown

            since_ms_inc = int(datetime.fromisoformat(session_started_utc).timestamp() * 1000)
            eq_delta = (
                float(end_equity_vst) - float(start_equity_vst)
                if (end_equity_vst is not None and start_equity_vst is not None)
                else None
            )
            summary["income_reconciliation"] = await asyncio.to_thread(
                reconcile_vst_income_breakdown,
                ex_client,
                symbols,
                since_ms=since_ms_inc,
                account_equity_delta_vst=eq_delta,
            )
        except Exception as inc_exc:
            summary["income_reconciliation"] = {"errors": [f"{type(inc_exc).__name__}:{inc_exc}"]}
    if director_mode == "external-tui" and not dry_run:
        with contextlib.suppress(Exception):
            summary["local_llm_telemetry"] = await asyncio.to_thread(poll_local_llm_metrics)
    summary["ram_summary_path"] = str(ram_path)
    summary["latest_session_ram_path"] = str(latest_session_path)
    summary["replay_path"] = str(replay_recorder.path) if replay_recorder is not None else None
    summary["event_log_path"] = str(event_log_path) if event_log_path is not None else None
    summary["end_equity_total_vst"] = end_eq_bd["total_vst"]
    summary["end_balance_free_vst"] = end_eq_bd["free_vst"]
    summary["open_orders_locked_margin_vst"] = end_eq_bd["open_orders_est_margin_vst"]

    _append_durable_event(
        event_log_path,
        "SESSION_END",
        {
            "session_status": final_session_status,
            "cycles_count": len(cycles),
            "cycle_errors_count": cycle_errors_count,
            "end_equity_vst": end_equity_vst,
            "usage_summary": usage_summary,
            "api_stats": final_api_stats,
            "exit_cleanup": exit_cleanup,
        },
    )
    ram_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    await _flush_incremental_outputs(summary, sync_gdrive_now=True)
    if report_out_path is not None:
        summary["report_out"] = str(report_out_path)

    print(
        f"[END] Session finished | status={final_session_status} | cycles={len(cycles)} | prefix_hash_stable={prefix_hash_stable} "
        f"| end_equity={end_equity_vst} VST | IECU={usage_summary.get('sum_iecu', 0.0)}",
        flush=True,
    )
    return summary


class _SessionParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        values = super().parse_args(args, namespace)
        if values.persona is None:
            values.persona = "hermes" if values.hermes_token_diet else "default"
        diet_codex = values.hermes_token_diet and values.transport == "codex-direct"
        if values.reuse_session is None:
            values.reuse_session = diet_codex
        if diet_codex:
            values.codex_stage1_effort = values.codex_stage1_effort or values.codex_reasoning_effort or "low"
            values.codex_stage2_effort = values.codex_stage2_effort or values.codex_reasoning_effort or "medium"
        shark = values.trading_style in ("shark-cross-hedge", "shark-lock-ddn")
        if values.margin_mode is None:
            values.margin_mode = "CROSS" if shark else "ISOLATED"
        if values.limit_order_ttl_min is None:
            values.limit_order_ttl_min = 6.0 if shark else 20.0
        if getattr(values, "tier2_model", None) is None:
            values.tier2_model = values.model or "gemini-4-carbon"
        if getattr(values, "tier2_escalation_model", None) is None:
            values.tier2_escalation_model = values.model if values.transport == "codex-direct" else "gemini-4-neon"
        return values


def build_parser() -> argparse.ArgumentParser:
    parser = _SessionParser(
        prog="run_vst_session",
        description="Persistent RAM-First single-process BingX VST Session Runner",
    )
    parser.add_argument("--mode", choices=("polling", "event-driven"), default="polling")
    parser.add_argument("--wakeup-shadow-mode", action="store_true")
    parser.add_argument("--wakeup-tick-sec", type=float, default=2.0)
    parser.add_argument("--shm-dir", type=Path, default=DEFAULT_SHM_DIR)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run offline/paper session without exchange mutations (default)",
    )
    mode_grp.add_argument(
        "--live-vst",
        action="store_true",
        default=False,
        help="Execute against BingX VST sandbox",
    )
    parser.add_argument("--run-until-stopped", action="store_true", help="Run continuously until SIGTERM or SIGINT")
    parser.add_argument("--duration-minutes", type=float, default=15.0, help="Session duration in minutes (default: 15.0)")
    parser.add_argument("--cycle-interval-sec", type=float, default=180.0, help="Seconds between decision cycles (default: 180.0)")
    parser.add_argument("--protection-interval-sec", type=float, default=5.0, help="PositionProtectionWatcher active interval in seconds (default: 5.0)")
    parser.add_argument("--min-wakeup-interval-sec", type=float, default=180.0)
    parser.add_argument("--protection-idle-interval-sec", type=float, default=25.0, help="PositionProtectionWatcher FLAT idle interval in seconds (default: 25.0)")
    parser.add_argument("--pair-capital-budget-vst", type=float, default=None)
    parser.add_argument("--risk-per-trade-r-pct", type=float, default=.02)
    parser.add_argument("--max-effective-leverage-per-pair", type=float, default=4.)
    parser.add_argument("--max-pair-loss-vst", type=float, default=None)
    parser.add_argument("--symbols", default=",".join(CANONICAL_7_SYMBOLS), help="Comma-separated canonical seven-pair universe")
    parser.add_argument("--model", default="gemini-4-carbon", help="Canonical Gemini 4 model (default: gemini-4-carbon)")
    parser.add_argument("--stage1-model", default=None, help="Optional separate screening model (defaults to --model)")
    parser.add_argument("--tier2-model", default=None, help="Optional Tier-2 default model (defaults to --model / gemini-4-carbon)")
    parser.add_argument("--tier2-escalation-model", default=None, help="Tier-2 escalation model (codex: --model; otherwise gemini-4-neon)")
    parser.add_argument("--deep-lock-escalation-vst", type=float, default=150.0, help="LockDebt VST threshold for Tier-2 Neon High escalation (default: 150.0)")
    parser.add_argument("--hedge-trigger-atr-mult", type=float, default=1.25, help="Adaptive hedge trigger ATR multiplier (default: 1.25)")
    parser.add_argument("--hedge-trigger-spread-mult", type=float, default=3.0, help="Adaptive hedge trigger spread multiplier (default: 3.0)")
    parser.add_argument("--lock-scalp-chunk-pct", type=float, default=0.25, help="Lock DDN max step fraction per scalp chunk (default: 0.25)")
    parser.add_argument("--lock-trim-alloc", type=float, default=0.70, help="Profit-Funded Trim RealizedBank allocation ratio (default: 0.70)")
    parser.add_argument("--lock-exit-target-vst", type=float, default=25.0, help="Clean profit exit target P_liq in VST (default: 25.0)")
    parser.add_argument("--lock-order-tif", choices=("PostOnly", "GTC", "IOC"), default="PostOnly", help="Lock DDN normal order timeInForce (default: PostOnly)")
    parser.add_argument('--min-risk-vst', type=float, default=25.0)
    parser.add_argument('--max-risk-vst', type=float, default=40.0)
    parser.add_argument('--fail-on-foreign-positions', action='store_true')
    parser.add_argument('--anchor-symbols', default='BTCUSDT', help='Comma-separated read-only anchor symbols (default: BTCUSDT; never tradable/cancelled/closed)')
    parser.add_argument('--allocated-budget-vst', type=float, default=10000.0, help='Isolated virtual budget in VST for ACC_RISK/DD/CPPI (default: 10000.0)')
    parser.add_argument('--trading-style' , choices=('standard', 'arena_standard', 'scalp-hedge', 'shark-cross-hedge', 'shark-lock-ddn'), default='standard')
    parser.add_argument('--allow-hedge', action='store_true')
    parser.add_argument('--no-llm-loss-close', action='store_true')
    parser.add_argument('--scalp-tp-vst', type=float, default=None)
    parser.add_argument('--min-ev-floor-bps', type=float, default=None)
    parser.add_argument('--stage0-min-ev-floor-bps', type=float, default=8.0, help='Stage-0 deterministic pre-filter EV floor in bps (default: 8.0)')
    parser.add_argument('--enable-stage0-prefilter', action=argparse.BooleanOptionalAction, default=True, help='Enable/disable Stage-0 deterministic pre-filter (default: enabled)')
    parser.add_argument('--force-macro-sync-sec', type=float, default=3600.0, help='Hourly macro sync interval in seconds (default: 3600.0)')
    parser.add_argument("--transport", choices=("mock", "agy-proxy", "agy-direct", "codex-direct", "gemini-direct"), default="agy-direct", help="LLM transport (default: agy-direct)")
    parser.add_argument("--codex-bin", default=None)
    parser.add_argument("--persona", choices=("default", "hermes"))
    parser.add_argument("--hermes-token-diet", action="store_true")
    parser.add_argument("--codex-stage1-effort", choices=("low", "medium", "high"))
    parser.add_argument("--codex-stage2-effort", choices=("low", "medium", "high"))
    parser.add_argument("--codex-reasoning-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8045/v1", help="Proxy URL if --transport agy-proxy")
    parser.add_argument(
        "--cloud-proxy-url",
        default=os.environ.get("QE_LLM_CLOUD_URL") or os.environ.get("AGY_PROXY_URL") or "http://127.0.0.1:8045/v1",
        help="AGY Cloud Proxy URL for hydrogen-medium (default: QE_LLM_CLOUD_URL / AGY_PROXY_URL / http://127.0.0.1:8045/v1)",
    )
    parser.add_argument(
        "--snapshot-format",
        choices=("v45", "legacy"),
        default="v45",
        help="Prompt/bridge snapshot format: compact 5-pillar Hermes v4.5 (<=3500 SP tok) or legacy (default: v45)",
    )
    ext_sig_grp = parser.add_mutually_exclusive_group()
    ext_sig_grp.add_argument(
        "--enable-external-signal-feeds",
        dest="enable_external_signal_feeds",
        action="store_true",
        default=None,
        help="Enable read-only Bybit OI/Spot + Deribit DVOL/25d-RR signal feeds (default: auto-enabled on v45)",
    )
    ext_sig_grp.add_argument(
        "--no-external-signal-feeds",
        dest="enable_external_signal_feeds",
        action="store_false",
        help="Disable external public signal feeds",
    )
    parser.add_argument(
        "--enable-dual-local-router",
        action="store_true",
        default=False,
        help="Enable 3-tier DualLocalModelRouter (GPU Gemma-4 + CPU Qwen3.5 + Cloud hydrogen-medium)",
    )
    parser.add_argument("--local-llm-url", default=None, help="Optional local GPU llama-server URL (e.g. http://127.0.0.1:8081/v1) for 0-IECU Stage-1/Vision")
    parser.add_argument("--local-critic-url", default="http://127.0.0.1:8082/v1", help="Local CPU llama-server URL for text-only Adversarial Critic / Operator (default: http://127.0.0.1:8082/v1)")
    parser.add_argument("--local-critic-model", default="qwen3.5-4b", help="Local CPU Adversarial Risk Critic model alias (default: qwen3.5-4b)")
    parser.add_argument("--local-critic-timeout-sec", type=float, default=8.0, help="Local CPU Adversarial Risk Critic HTTP timeout in seconds (default: 8.0)")
    parser.add_argument("--enable-hourly-strategist", action="store_true", default=False, help="Enable the hourly strategy planner")
    parser.add_argument("--strategist-transport", choices=("local-vision-http", "agy-cli"), default="local-vision-http")
    parser.add_argument("--strategist-url", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--strategist-model", default=None, help="Defaults to Ministral local vision, or gemini-4-hydrogen-high for agy-cli")
    parser.add_argument("--strategist-include-charts", action="store_true", default=True, help="Attach multi-TF WebP charts to Hourly Cloud Strategist (default: True)")
    parser.add_argument("--strategist-cooldown-sec", type=float, default=None, help="Strategist cooldown (default: 1800 local, 3300 agy-cli)")
    parser.add_argument("--local-gpu-model", default="gemma-4-e4b-it-q4_k_m", help="Local GPU model alias for Stage-1 / Vision (default: gemma-4-e4b-it-q4_k_m)")
    parser.add_argument("--local-cpu-model", default="qwen3.5-4b", help="Local CPU model alias for Adversarial Critic / Operator (default: qwen3.5-4b)")
    parser.add_argument("--local-llm-model", default="qwen3.5-4b-q4_k_m", help="Legacy single local llama-server model alias (default: qwen3.5-4b-q4_k_m)")
    parser.add_argument("--enable-local-critic", action="store_true", default=False, help="Enable post-Stage-2 local Adversarial Critic when --local-llm-url or --enable-dual-local-router is set")
    reuse_grp = parser.add_mutually_exclusive_group()
    reuse_grp.add_argument("--reuse-session", dest="reuse_session", action="store_true", default=None, help="Reuse CLI history with agy-direct or codex-direct (Codex persists session files)")
    reuse_grp.add_argument("--no-reuse-session", dest="reuse_session", action="store_false", help="Start a fresh CLI session for each request (default)")
    parser.add_argument("--reuse-agy-session", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--max-margin-vst", type=float, default=1000.0)
    parser.add_argument("--max-leverage", type=int, default=50)
    parser.add_argument("--max-open-positions", type=int, default=3)
    parser.add_argument("--max-notional-vst", type=float, default=50_000.0)
    parser.add_argument("--stage1-timeout", type=float, default=90.0)
    parser.add_argument("--stage2-timeout", type=float, default=150.0)
    parser.add_argument("--be-trigger-pct", type=float, default=0.50, help="Breakeven SL trigger move pct (default: 0.50)")
    parser.add_argument("--be-offset-pct", type=float, default=0.20, help="Breakeven SL lock offset pct (default: 0.20)")
    parser.add_argument("--margin-mode", choices=("ISOLATED", "CROSS"))
    parser.add_argument("--max-open-legs", type=int, default=6)
    parser.add_argument("--shark-margin-vst", type=float, default=500.0)
    parser.add_argument("--shark-tp-vst", type=float, default=30.0)
    parser.add_argument("--auto-hedge-loss-vst", type=float, default=45.0)
    parser.add_argument("--limit-order-ttl-min", type=float, default=None, help="Cancel unfilled entry LIMIT orders older than N minutes (default: 20.0, 0=disabled)")
    parser.add_argument("--stale-limit-hard-ttl-sec", type=float, default=7200.0, help="Emergency hard-TTL in seconds for managed resting LIMIT orders (default: 7200.0)")
    parser.add_argument("--limit-runaway-bps", type=float, default=45.0, help="Price runaway threshold in bps from resting LIMIT order triggering wakeup/escalation (default: 45.0)")
    parser.add_argument("--entry-mechanics", choices=("single", "ladder_60_25_15", "ladder_70_20_10"), default="single", help="Entry execution mechanic (default: single)")
    parser.add_argument("--portfolio-heat-cap-r", type=float, default=1.8, help="Max correlated same-side portfolio heat in R multiples (default: 1.8)")
    parser.add_argument("--no-new-entries-before-end-min", type=float, default=30.0, help="Block new opening entries within N minutes before session end (default: 30.0, supports 6h-30d sessions)")
    parser.add_argument("--enable-stepped-profit", action="store_true", default=False, help="Enable stepped partial TP (+0.7R) and SL trailing in watcher")
    parser.add_argument("--no-breakeven-sl", dest="enable_breakeven_sl", action="store_false", default=True, help="Disable deterministic breakeven SL move in watcher")
    parser.add_argument("--director-mode", choices=("internal-llm", "external-tui"), default="internal-llm")
    parser.add_argument("--policy-bridge-port", type=int, default=0)
    parser.add_argument("--policy-bridge-token-file", default="/dev/shm/quantumedge/policy_bridge.token")
    parser.add_argument("--tier2-max-charts-per-turn", type=int, default=2, help="Max Tier-2 WebP charts served per director turn (default: 2)")
    parser.add_argument("--no-btc-leader", dest="include_btc_leader", action="store_false", default=True, help="Disable read-only BTC_LEADER pulse in PreFetchCoordinator")
    cg_grp = parser.add_mutually_exclusive_group()
    cg_grp.add_argument("--enable-coingecko", dest="enable_coingecko", action="store_true", default=None, help="Enable CoinGecko global market intelligence (default: auto-enabled on --live-vst)")
    cg_grp.add_argument("--no-coingecko", dest="enable_coingecko", action="store_false", help="Disable CoinGecko global market intelligence")
    parser.add_argument("--coingecko-ttl-sec", type=float, default=900.0, help="RAM TTL in seconds for CoinGecko external advisory (default: 600.0)")
    parser.add_argument("--hub-zmq-endpoint", default=None, help="Optional MarketDataHub ZMQ PUB endpoint (e.g. tcp://127.0.0.1:5555) for WS-First RAM snapshots")
    parser.add_argument("--record-replay", nargs="?", const="AUTO_RAM", default=None, help="Record PreFetchedBundles via RAM-buffered MarketSnapshotRecorder")
    parser.add_argument("--latest-session-ram", type=Path, default=None, help=argparse.SUPPRESS)
    exit_grp = parser.add_mutually_exclusive_group()
    exit_grp.add_argument("--close-on-exit", dest="close_on_exit", action="store_true", default=True, help="Close scoped positions & cancel orders on clean exit/SIGINT/SIGTERM (default)")
    exit_grp.add_argument("--keep-positions-on-exit", dest="close_on_exit", action="store_false", help="Leave scoped positions open on exit")
    parser.add_argument("--close-on-crash", action="store_true", default=False, help="Allow --close-on-exit even on unhandled exception crash")
    parser.add_argument("--ledger-db", type=Path, default=DEFAULT_USAGE_LEDGER_DB)
    parser.add_argument("--order-ledger-db", type=Path, default=DEFAULT_LEDGER_DB)
    parser.add_argument("--thesis-db", type=Path, default=None)
    parser.add_argument("--journal-path", type=Path, default=DEFAULT_JOURNAL_PATH)
    parser.add_argument("--session-summary-ram", type=Path, default=None, help="Output JSON path in /dev/shm/quantumedge/sessions")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional Markdown report output path (updated incrementally after every cycle)")
    parser.add_argument("--event-log-path", type=Path, default=None, help="Optional durable SSD JSONL event log path (flushed + fsynced after every event)")
    parser.add_argument("--quota-cooldown-sec", type=float, default=900.0, help="Cooldown sleep on QUOTA_REACHED when remaining time permits (default: 900.0s, 0=abort immediately)")
    parser.add_argument("--gdrive-sync-every-cycles", type=int, default=6, help="Periodic fail-soft Google Drive sync interval in cycles when --sync-gdrive is set (default: 6)")
    parser.add_argument("--sync-gdrive", action="store_true", default=False, help="Sync --report-out to Google Drive periodically and on exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = asyncio.run(run_persistent_session(args))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 2 if summary.get("session_status") == "EXIT_NOT_FLAT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
