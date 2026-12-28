"""Authenticated loopback interface to the running QuantumEdge VST daemon."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import threading
import time
import uuid
from typing import Any, Literal, Mapping

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.contracts.optimization import HoldBlockerCode, LockPolicyIntentV1, TradeDecisionV2
from quantum_edge_core.execution.analytics_enricher import closed_analytics_bars, format_struct_v1_line
from quantum_edge_core.execution.bingx_vst_adapter import (
    cancel_vst_order_by_id,
    is_vst_sandbox_client,
)
from quantum_edge_core.execution.venue_profile import VenueProfile
from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
from quantum_edge_core.execution.order_ledger import OrderThesisState
from quantum_edge_core.execution.risk_guard import (
    align_emergency_sl_beyond_hedge_trigger,
    compute_adaptive_hedge_trigger_bps,
)
from quantum_edge_core.lock_bot.ddn import LockPolicyValidator
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    format_acc_risk_wire,
    format_lock_state_wire,
)
from quantum_edge_core.orchestrator.trade_management import (
    PairBudgetEnvelope,
    compute_cppi_multiplier,
    evaluate_limit_order_lifecycle,
    evaluate_orthogonal_pillars,
    evaluate_pyramid_add,
    is_within_entry_cutoff_window,
)
from quantum_edge_core.orchestrator.trading_journal import JournalEntry, TradingJournal
from quantum_edge_ml.model_router.deterministic_risk_context import build_deterministic_risk_brief
from quantum_edge_ml.model_router.dual_local_router import evaluate_deterministic_pre_veto

SNAPSHOT_MAX_BYTES = 12_000
MAX_BODY = 16_384


class PolicyBridgeRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal[
        "SET_LOCK_POLICY",
        "SUBMIT_TRADE_INTENT",
        "MANAGE_LIMIT_ORDER",
        "PYRAMID_ADD",
        "HOLD_ACK",
        "SET_ENTRIES_PAUSED",
    ]
    idempotency_key: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.:-]+$")
    snapshot_id: str = Field(min_length=1, max_length=64)
    symbol: str = Field(default="", max_length=20)
    payload: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=220)


class PolicyBridgeResponseV1(BaseModel):
    ok: bool
    code: str
    order_status: str | None = None
    detail: str | None = None
    guard_reason: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    plan_id: str | None = None
    details: dict[str, Any] | None = None


def _encode(obj: dict) -> bytes:
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _number(value):
    return round(value, 8) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", raw, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


class LocalCpuRiskCritic:
    """Optional CPU Adversarial Risk Critic (:8082 qwen3.5-4b) guarded by shared cpu_llm_lock.

    Strictly fail-open on timeout, HTTP error, or malformed JSON. Triggers ONLY on
    OPEN_LONG, OPEN_SHORT, and PYRAMID_ADD (never on HOLD/CLOSE/MOVE_SL/CANCEL).
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str = "qwen3.5-4b",
        timeout_sec: float = 8.0,
        cpu_llm_lock: asyncio.Lock | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.model = str(model or "qwen3.5-4b").strip()
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.cpu_llm_lock = cpu_llm_lock if cpu_llm_lock is not None else asyncio.Lock()
        self._thread_lock = threading.Lock()
        self._transport = transport
        self.stats: dict[str, int] = {
            "total": 0,
            "approved": 0,
            "downsized": 0,
            "vetoed": 0,
            "errors": 0,
        }

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _build_trade_prompt(
        self,
        *,
        symbol: str,
        action: str,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        spread_bps: float,
        atr_15m_bps: float,
        btc_context: str,
        htf_line: str,
        p4_line: str,
        rationale: str = "",
        pair_wire: str = "",
        btc_wire: str = "",
        strat_line: str = "",
        risk_vst: float | None = None,
        order_type: str = "LIMIT",
        mark_price: float | None = None,
        entry_vs_mark_bps: float | None = None,
        rr: float | None = None,
        ev_net_long_bps: float | None = None,
        ev_net_short_bps: float | None = None,
        htf_1h: str = "",
        t5m: str = "",
        p4_imbalance: float | str | None = None,
        primary_edge: str = "",
    ) -> str:
        sl_bps = abs(entry_price - sl_price) / max(entry_price, 1e-9) * 10_000.0
        tp_bps = abs(tp_price - entry_price) / max(entry_price, 1e-9) * 10_000.0
        eff_rr = float(rr) if rr is not None else (tp_bps / max(sl_bps, 1e-6))
        side_dir = "LONG" if "LONG" in str(action or "").upper() else ("SHORT" if "SHORT" in str(action or "").upper() else str(action))
        eff_mark = float(mark_price) if (mark_price is not None and float(mark_price) > 0) else entry_price
        eff_evm = (
            float(entry_vs_mark_bps)
            if entry_vs_mark_bps is not None
            else ((entry_price - eff_mark) / max(eff_mark, 1e-9) * 10_000.0)
        )
        side_ev = ev_net_long_bps if side_dir == "LONG" else ev_net_short_bps
        payload_facts = {
            "symbol": symbol,
            "action": action,
            "order_type": order_type,
            "entry_price": round(entry_price, 6),
            "mark_price": round(eff_mark, 6),
            "entry_vs_mark_bps": round(eff_evm, 2),
            "sl_price": round(sl_price, 6),
            "tp_price": round(tp_price, 6),
            "rr": round(eff_rr, 2),
            "spread_bps": round(spread_bps, 2),
            "ev_net_long_bps": round(float(ev_net_long_bps), 2) if isinstance(ev_net_long_bps, (int, float)) else "NA",
            "ev_net_short_bps": round(float(ev_net_short_bps), 2) if isinstance(ev_net_short_bps, (int, float)) else "NA",
            "htf_1h": htf_1h or htf_line or "NA",
            "t5m": t5m or "NA",
            "p4_imbalance": p4_imbalance if p4_imbalance is not None else "NA",
            "primary_edge": (primary_edge or rationale or "NA")[:80],
        }
        risk_tag = f" risk_vst={float(risk_vst):.2f}" if risk_vst is not None else ""
        btc_block = btc_wire or btc_context or "NA"
        return (
            "You are the Adversarial Risk Critic for QuantumEdge perpetual futures. Do NOT rubber-stamp!\n"
            f"Evaluate STRICTLY the submitted {side_dir} ({action}, side_ev_bps={side_ev if side_ev is not None else 'NA'}) using these MANDATORY rules:\n"
            "1. VETO if: (a) requested side has ev_net < -5.0 bps, OR (b) spread_bps > 30.0, OR "
            "(c) LIMIT chases wrong side of mark (entry_vs_mark_bps > +15 for LONG or < -15 for SHORT), OR "
            "(d) direct triple-conflict (HTF + T5M + P4 all oppose the trade) or dominant opposing wall trap.\n"
            "2. DOWNSIZE (size_mult=0.5) if: ev_net is marginal (-5.0 .. +2.0 bps) with spread_bps >= 20.0, OR counter-HTF reversal (BTC trend is INFORMATIONAL context only; counter-trend reversal scalps are allowed when T5M/P4 confirm).\n"
            "3. APPROVE (size_mult=1.0) ONLY when geometry + spread + at least 2 market pillars support the trade. Note: ev_net ALREADY deducts Mainnet costs—NEVER penalize ev_net >= +8 bps against demo VST spread_bps, NEVER veto cross-pair opposite directions on different symbols, and NEVER VETO due to missing/NA optional fields.\n"
            f"FACTS_JSON: {json.dumps(payload_facts, separators=(',', ':'))}\n"
            f"ORDER: {symbol} {action} {order_type} ({side_dir}) entry={entry_price} mark={eff_mark} (d={eff_evm:+.1f}bps) "
            f"sl={sl_price} ({sl_bps:.1f}bps) tp={tp_price} ({tp_bps:.1f}bps) R:R={eff_rr:.2f} atr15m={atr_15m_bps:.1f}bps{risk_tag}\n"
            f"BTC: {btc_block}" + (f" | {btc_context}" if btc_wire and btc_context else "") + "\n"
            f"TARGET_WIRE: {pair_wire or 'NA'}\n"
            f"HTF: {htf_line or 'NA'} | P4: {p4_line or 'NA'} | STRAT_1H: {strat_line or 'NONE'}\n"
            'Respond STRICT JSON ONLY: {"verdict":"APPROVE"|"DOWNSIZE"|"VETO","size_mult":1.0|0.5|0.0,"reason":"<=18 words"}'
        )

    def _parse_verdict(self, raw_content: str) -> dict[str, Any]:
        obj = _extract_json_object(raw_content)
        if not isinstance(obj, dict):
            raise ValueError(f"Unparseable critic JSON: {raw_content[:120]!r}")
        verdict = str(obj.get("verdict") or "APPROVE").strip().upper()
        if verdict not in ("APPROVE", "DOWNSIZE", "VETO"):
            raise ValueError(f"Invalid critic verdict: {verdict!r}")
        raw_mult = obj.get("size_mult")
        if raw_mult is None:
            size_mult = 0.0 if verdict == "VETO" else (0.5 if verdict == "DOWNSIZE" else 1.0)
        else:
            size_mult = float(raw_mult)
        if verdict == "VETO":
            size_mult = 0.0
        elif verdict == "DOWNSIZE":
            size_mult = min(0.75, max(0.25, size_mult if size_mult > 0 else 0.5))
        else:
            size_mult = 1.0
        reason = str(obj.get("reason") or verdict)[:180]
        return {"verdict": verdict, "size_mult": size_mult, "reason": reason, "error": False}

    def _call_chat_sync(self, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Strict adversarial JSON risk critic for perpetual futures (up to 3/3 concurrent owned slots, 1 per symbol). VETO if side ev_net<-5bps, spread>30bps, LIMIT chases mark (>+15bps LONG / <-15bps SHORT), HTF+T5M+P4 triple-conflict, counter-BTC entry during BTC IMPULSE (|btc_4h|>=40bps or btcSw4h in {BULL,BEAR}) without verified wk=RECL_L/RECL_S sweep-reclaim, OPEN_SHORT on a relative leader (resid_alpha_4h_bps>+50bps unless wk=RECL_S), or OPEN_LONG on a relative laggard (resid_alpha_4h_bps<-50bps unless wk=RECL_L). DOWNSIZE (0.5) if ev_net in [-5,+2]bps with spread>=20bps. APPROVE when geometry+spread+>=2 pillars align (prefer SHORT when ra4h<=+20bps, LONG when ra4h>=-20bps). BTC-gated dispersion: in BTC RANGE (|btc_4h|<40bps & btcSw4h==NEUT) cross-pair opposite directions (LONG ra4h>0 + SHORT ra4h<0 across different symbols) are ALLOWED; in BTC IMPULSE require BTC alignment unless wk=RECL_L/RECL_S. Structural v3 rules: shlf is a TP magnet (NOT blind support), wk RECL_L/RECL_S targets WMid, btcSw4h is BTC 4h macro anchor, xc (EXH_TOP/BOT, B_DIV/S_DIV) is EXIT_CAUTION_ONLY (never an entry signal). ev_net is Mainnet-real: NEVER reject ev_net>=+8bps vs VST spread, NEVER veto solely for NA optional fields. Output JSON only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
        }
        client_kwargs: dict[str, Any] = {"timeout": self.timeout_sec}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        with httpx.Client(**client_kwargs) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("Empty choices from local CPU critic")
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or msg.get("reasoning_content") or "")

    def evaluate_trade_sync(
        self,
        *,
        symbol: str,
        action: str,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        spread_bps: float,
        atr_15m_bps: float,
        btc_context: str = "",
        htf_line: str = "",
        p4_line: str = "",
        rationale: str = "",
        pair_wire: str = "",
        btc_wire: str = "",
        strat_line: str = "",
        risk_vst: float | None = None,
        order_type: str = "LIMIT",
        mark_price: float | None = None,
        entry_vs_mark_bps: float | None = None,
        rr: float | None = None,
        ev_net_long_bps: float | None = None,
        ev_net_short_bps: float | None = None,
        htf_1h: str = "",
        t5m: str = "",
        p4_imbalance: float | str | None = None,
        primary_edge: str = "",
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"verdict": "APPROVE", "size_mult": 1.0, "reason": "CRITIC_DISABLED", "error": False}
        prompt = self._build_trade_prompt(
            symbol=symbol,
            action=action,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            spread_bps=spread_bps,
            atr_15m_bps=atr_15m_bps,
            btc_context=btc_context,
            htf_line=htf_line,
            p4_line=p4_line,
            rationale=rationale,
            pair_wire=pair_wire,
            btc_wire=btc_wire,
            strat_line=strat_line,
            risk_vst=risk_vst,
            order_type=order_type,
            mark_price=mark_price,
            entry_vs_mark_bps=entry_vs_mark_bps,
            rr=rr,
            ev_net_long_bps=ev_net_long_bps,
            ev_net_short_bps=ev_net_short_bps,
            htf_1h=htf_1h,
            t5m=t5m,
            p4_imbalance=p4_imbalance,
            primary_edge=primary_edge,
        )
        t0 = time.monotonic()
        self.stats["total"] += 1
        try:
            with self._thread_lock:
                raw = self._call_chat_sync(prompt)
            res = self._parse_verdict(raw)
            res["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            if res["verdict"] == "VETO":
                self.stats["vetoed"] += 1
            elif res["verdict"] == "DOWNSIZE":
                self.stats["downsized"] += 1
            else:
                self.stats["approved"] += 1
            return res
        except Exception as exc:
            self.stats["errors"] += 1
            return {
                "verdict": "APPROVE",
                "size_mult": 1.0,
                "reason": f"FAIL_OPEN:{type(exc).__name__}:{str(exc)[:80]}",
                "error": True,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

    async def evaluate_trade_async(self, **kwargs: Any) -> dict[str, Any]:
        async with self.cpu_llm_lock:
            return await asyncio.to_thread(self.evaluate_trade_sync, **kwargs)

    def precheck_candidates(
        self,
        *,
        active_positions: list[dict[str, Any]],
        top_setups: list[dict[str, Any]],
        btc_context: str = "",
    ) -> list[dict[str, Any]]:
        """Lightweight precheck of active positions + top 2-3 setups for Hourly Strategist dossier."""
        if not self.enabled:
            return []
        notes: list[dict[str, Any]] = []
        items: list[tuple[str, dict[str, Any]]] = (
            [("ACTIVE_POS", p) for p in list(active_positions or [])[:3]]
            + [("CANDIDATE", s) for s in list(top_setups or [])[:3]]
        )
        for tag, item in items:
            sym = str(item.get("symbol") or "").upper()
            if not sym:
                continue
            ev_l = item.get("evL")
            ev_s = item.get("evS")
            intended_dir = str(item.get("direction") or item.get("side") or "").upper()
            if intended_dir not in ("LONG", "SHORT"):
                if isinstance(ev_l, (int, float)) and isinstance(ev_s, (int, float)):
                    intended_dir = "LONG" if float(ev_l) >= float(ev_s) else "SHORT"
                elif isinstance(ev_l, (int, float)):
                    intended_dir = "LONG"
                elif isinstance(ev_s, (int, float)):
                    intended_dir = "SHORT"
                else:
                    intended_dir = "LONG"
            ev_chosen = item.get("ev_chosen")
            if ev_chosen is None:
                ev_chosen = ev_l if intended_dir == "LONG" else ev_s
            focused_item = {
                "symbol": sym,
                "direction": intended_dir,
                "ev_chosen_bps": ev_chosen,
                **{k: v for k, v in item.items() if k not in ("evL", "evS") and v is not None},
            }
            prompt = (
                "You are the Adversarial Risk Critic prechecking a symbol for the Chief Strategist. "
                f"Evaluate ONLY the intended direction {intended_dir} (ev_chosen_bps={ev_chosen}); "
                "do NOT cite the opposite direction's EV.\n"
                f"TYPE={tag} SYMBOL={sym} DIR={intended_dir} BTC={btc_context or 'NA'} DATA={json.dumps(focused_item, default=str)[:360]}\n"
                'Respond STRICT JSON ONLY: {"verdict":"APPROVE"|"DOWNSIZE"|"VETO","size_mult":1.0|0.5|0.0,"reason":"<=18 words"}'
            )
            t0 = time.monotonic()
            try:
                with self._thread_lock:
                    raw = self._call_chat_sync(prompt)
                parsed = self._parse_verdict(raw)
                parsed["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                notes.append({"type": tag, "symbol": sym, "direction": intended_dir, "ev_chosen_bps": ev_chosen, **parsed})
            except Exception as exc:
                notes.append({
                    "type": tag,
                    "symbol": sym,
                    "direction": intended_dir,
                    "ev_chosen_bps": ev_chosen,
                    "verdict": "APPROVE",
                    "size_mult": 1.0,
                    "reason": f"FAIL_OPEN:{type(exc).__name__}",
                    "error": True,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                })
        return notes

    async def precheck_candidates_async(
        self,
        *,
        active_positions: list[dict[str, Any]],
        top_setups: list[dict[str, Any]],
        btc_context: str = "",
    ) -> list[dict[str, Any]]:
        async with self.cpu_llm_lock:
            return await asyncio.to_thread(
                self.precheck_candidates,
                active_positions=active_positions,
                top_setups=top_setups,
                btc_context=btc_context,
            )


@dataclass(frozen=True, slots=True)
class LadderStepPlan:
    step_index: int
    weight: float
    price: float
    qty: float
    notional_vst: float


@dataclass(frozen=True, slots=True)
class LadderOrderBundle:
    symbol: str
    side: Literal["LONG", "SHORT"]
    weights: tuple[float, float, float]
    steps: tuple[LadderStepPlan, ...]
    shared_sl_price: float
    struct_tp_price: float
    weighted_avg_entry: float
    total_qty: float
    total_notional_vst: float
    safe_leverage: int
    worst_sl_loss_vst: float


def resolve_effective_risk_budget_vst(
    *,
    allocated_budget_vst: float = 10_000.0,
    pair_budget_vst: float | None = None,
    cli_max_risk_vst: float | None = None,
    env_max_risk_vst: float | None = None,
    default_max_risk_vst: float = 50.0,
    hard_cap_pct: float = 0.02,
    conviction_6: float = 0.65,
    har_vol_bps: float = 45.0,
    target_vol_bps: float = 45.0,
    current_dd_pct: float = 0.0,
    cppi_floor_dd: float = 0.15,
    is_asia_open: bool = False,
    asia_open_mult: float = 0.85,
) -> dict[str, float]:
    """Explicit priority hierarchy: Hard Safety Cap > Explicit CLI > Env > Default + VolTarget + CPPI.

    Hard Safety Cap = ``hard_cap_pct`` (default 2.0%) of ``allocated_budget_vst`` (e.g. $200 on $10,000).
    """
    cap_basis = float(allocated_budget_vst) if float(allocated_budget_vst) > 0.0 else float(pair_budget_vst or 10_000.0)
    hard_cap = max(10.0, cap_basis * float(hard_cap_pct))
    if cli_max_risk_vst is not None and float(cli_max_risk_vst) > 0.0:
        base_r = min(hard_cap, float(cli_max_risk_vst))
        source = "CLI"
    elif env_max_risk_vst is not None and float(env_max_risk_vst) > 0.0:
        base_r = min(hard_cap, float(env_max_risk_vst))
        source = "ENV"
    else:
        base_r = min(hard_cap, float(default_max_risk_vst))
        source = "DEFAULT"

    vol_scalar = max(0.60, min(1.30, float(target_vol_bps) / max(float(har_vol_bps), 15.0)))
    conv_mult = 0.75 + 0.50 * max(0.0, min(1.0, float(conviction_6)))
    cppi_cushion = max(0.0, 1.0 - max(0.0, float(current_dd_pct)) / max(float(cppi_floor_dd), 1e-6))
    sess_mult = min(1.0, max(0.10, float(asia_open_mult))) if is_asia_open else 1.0
    eff_r = min(hard_cap, base_r * vol_scalar * conv_mult * cppi_cushion * sess_mult)
    return {
        "hard_cap_vst": round(hard_cap, 2),
        "base_r_vst": round(base_r, 2),
        "vol_scalar": round(vol_scalar, 3),
        "conv_mult": round(conv_mult, 3),
        "cppi_cushion": round(cppi_cushion, 3),
        "sess_mult": round(sess_mult, 2),
        "effective_1r_vst": round(eff_r, 2),
        "source": source,
    }


def apply_directional_portfolio_heat_cap(
    *,
    requested_risk_vst: float,
    base_r_vst: float,
    open_same_side_risk_vst: float,
    min_risk_vst: float = 12.0,
    heat_cap_r: float = 3.0,
) -> dict[str, Any]:
    """Enforce correlated Net Directional Portfolio Heat Cap across same-side positions & resting entries."""
    cap_r = max(0.5, min(5.0, float(heat_cap_r)))
    max_heat_vst = cap_r * max(0.0, float(base_r_vst))
    used_vst = max(0.0, float(open_same_side_risk_vst))
    remaining_heat = max(0.0, max_heat_vst - used_vst)
    req_r = max(0.0, float(requested_risk_vst))
    if remaining_heat < float(min_risk_vst):
        return {
            "vetoed": True,
            "code": "PORTFOLIO_HEAT_CAP_EXCEEDED",
            "effective_1r_vst": 0.0,
            "remaining_heat_vst": round(remaining_heat, 2),
            "max_heat_vst": round(max_heat_vst, 2),
            "open_same_side_risk_vst": round(used_vst, 2),
            "heat_cap_r": round(cap_r, 2),
            "scaled_down": False,
        }
    eff_r = min(req_r, remaining_heat)
    return {
        "vetoed": False,
        "code": None,
        "effective_1r_vst": round(eff_r, 2),
        "remaining_heat_vst": round(remaining_heat, 2),
        "max_heat_vst": round(max_heat_vst, 2),
        "open_same_side_risk_vst": round(used_vst, 2),
        "heat_cap_r": round(cap_r, 2),
        "scaled_down": eff_r + 1e-6 < req_r,
    }


def compute_spread_aware_runaway_floor_bps(
    *,
    cli_runaway_bps: float,
    observed_spread_bps: float,
    atr_15m_bps: float,
    spread_mult: float = 1.8,
    atr_mult: float = 0.75,
) -> float:
    """Eliminates false LIMIT_RUNAWAY alerts when VST spread (22-28 bps) exceeds static 15 bps."""
    return round(
        max(
            float(cli_runaway_bps),
            float(spread_mult) * max(0.0, float(observed_spread_bps)),
            float(atr_mult) * max(0.0, float(atr_15m_bps)),
        ),
        2,
    )


def build_quantized_ladder_bundle(
    *,
    venue: VenueProfile,
    symbol: str,
    side: Literal["LONG", "SHORT"],
    ref_price: float,
    sl_dist_bps: float,
    effective_1r_vst: float,
    observed_spread_bps: float,
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    offsets_sl_mult: tuple[float, float, float] = (0.0, 0.30, 0.60),
    tp_r_mult: float = 2.0,
    max_leverage_cap: int = 50,
    safety_factor: float = 0.75,
) -> LadderOrderBundle:
    """Exact tick/step-quantized 60/25/15% (or 70/20/10%) ladder respecting 1R worst-case SL cap."""
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"Ladder weights must sum to 1.0, got {weights}")
    spec = venue.get_spec(symbol)
    side_u: Literal["LONG", "SHORT"] = "LONG" if str(side).upper() == "LONG" else "SHORT"
    d_sign = 1.0 if side_u == "LONG" else -1.0
    eff_spread = max(float(observed_spread_bps), float(spec.typical_spread_bps))
    min_tp_r = 1.75 if eff_spread > 10.0 else 1.30
    eff_tp_r = max(float(tp_r_mult), min_tp_r)
    tail_buf_bps = 8.0 if venue.is_sandbox else 5.0

    px_round = "FLOOR" if side_u == "LONG" else "CEIL"
    tp_round = "CEIL" if side_u == "LONG" else "FLOOR"
    sl_round = "LONG_SL" if side_u == "LONG" else "SHORT_SL"

    step_prices = [
        float(
            venue.quantize_price(
                symbol,
                float(ref_price) * (1.0 - d_sign * float(m) * (float(sl_dist_bps) / 10_000.0)),
                rounding_mode=px_round,
            )
        )
        for m in offsets_sl_mult
    ]
    sl_px = float(
        venue.quantize_price(
            symbol,
            float(ref_price) * (1.0 - d_sign * (float(sl_dist_bps) / 10_000.0)),
            rounding_mode=sl_round,
        )
    )
    tp_px = float(
        venue.quantize_price(
            symbol,
            float(ref_price) * (1.0 + d_sign * eff_tp_r * (float(sl_dist_bps) / 10_000.0)),
            rounding_mode=tp_round,
        )
    )

    avg_full = sum(float(w) * float(p) for w, p in zip(weights, step_prices))
    sl_eff = sl_px * (1.0 - d_sign * (0.5 * eff_spread + tail_buf_bps) / 10_000.0)
    maker_r = float(venue.maker_fee_bps) / 10_000.0
    taker_r = float(venue.taker_fee_bps) / 10_000.0
    loss_per_unit = d_sign * (avg_full - sl_eff) + avg_full * maker_r + sl_eff * taker_r
    if loss_per_unit <= 0.0:
        raise ValueError("Invalid bracket geometry: non-positive loss_per_unit")

    raw_q_tot = float(effective_1r_vst) / loss_per_unit
    step_plans: list[LadderStepPlan] = []
    for idx, (w, px_i) in enumerate(zip(weights, step_prices), start=1):
        q_i = float(venue.quantize_qty(symbol, raw_q_tot * float(w)))
        if q_i <= 0.0:
            q_i = float(spec.min_qty)
        step_plans.append(
            LadderStepPlan(
                step_index=idx,
                weight=float(w),
                price=px_i,
                qty=q_i,
                notional_vst=round(q_i * px_i, 4),
            )
        )

    tot_qty = sum(s.qty for s in step_plans)
    tot_not = sum(s.notional_vst for s in step_plans)
    w_avg = (tot_not / tot_qty) if tot_qty > 0.0 else float(ref_price)

    # Re-evaluate worst-case SL loss on exact quantized quantities; trim step 1 if quantized sum > 1.02 * 1R
    worst_loss = sum(
        s.qty * (d_sign * (s.price - sl_eff) + s.price * maker_r + sl_eff * taker_r)
        for s in step_plans
    )
    if worst_loss > float(effective_1r_vst) * 1.02 and len(step_plans) > 0:
        scale_down = (float(effective_1r_vst) * 1.00) / max(worst_loss, 1e-9)
        trimmed: list[LadderStepPlan] = []
        for s in step_plans:
            q_new = float(venue.quantize_qty(symbol, s.qty * scale_down))
            trimmed.append(
                LadderStepPlan(
                    step_index=s.step_index,
                    weight=s.weight,
                    price=s.price,
                    qty=q_new,
                    notional_vst=round(q_new * s.price, 4),
                )
            )
        step_plans = [s for s in trimmed if s.qty > 0.0] or trimmed
        tot_qty = sum(s.qty for s in step_plans)
        tot_not = sum(s.notional_vst for s in step_plans)
        w_avg = (tot_not / tot_qty) if tot_qty > 0.0 else float(ref_price)
        worst_loss = sum(
            s.qty * (d_sign * (s.price - sl_eff) + s.price * maker_r + sl_eff * taker_r)
            for s in step_plans
        )

    sl_frac_avg = abs(w_avg - sl_px) / max(w_avg, 1e-9)
    safe_lev = int(
        venue.max_safe_leverage_for_sl(
            symbol,
            side_u,
            sl_frac_avg,
            safety_factor=float(safety_factor),
            max_leverage_cap=int(max_leverage_cap),
        )
    )
    return LadderOrderBundle(
        symbol=symbol.upper(),
        side=side_u,
        weights=(float(weights[0]), float(weights[1]), float(weights[2])),
        steps=tuple(step_plans),
        shared_sl_price=sl_px,
        struct_tp_price=tp_px,
        weighted_avg_entry=round(w_avg, 8),
        total_qty=round(tot_qty, 8),
        total_notional_vst=round(tot_not, 4),
        safe_leverage=max(1, safe_lev),
        worst_sl_loss_vst=round(worst_loss, 4),
    )


class DaemonPolicyBridgeServer:
    """Serialize director mutations in the same event loop as the watcher."""

    def __init__(
        self,
        *,
        port,
        token_file,
        allowed_symbols,
        bridge,
        lock_ledger,
        venue_profile,
        watcher,
        mode="external-tui",
        dry_run=True,
        snapshot_max_age_sec=90,
        event_sink=None,
        trading_journal: TradingJournal | None = None,
        budget_envelope: PairBudgetEnvelope | None = None,
        session_deadline_mono: float = math.inf,
        session_duration_sec: float | None = None,
        no_new_entries_before_end_min: float = 30.0,
        drift_alert_active: bool = False,
        snapshot_format: Literal["v45", "legacy"] = "v45",
        assembler: PrefixContextAssembler | None = None,
        local_critic_url: str = "",
        local_critic_model: str = "qwen3.5-4b",
        local_critic_timeout_sec: float = 8.0,
        cpu_llm_lock: asyncio.Lock | None = None,
        local_critic: LocalCpuRiskCritic | None = None,
        hourly_strategist: Any = None,
        enforce_strategist_ttl: bool = True,
        allocated_budget_vst: float | None = None,
        symbol_cooldown_sec: float = 1800.0,
        flip_flop_cooldown_sec: float = 2700.0,
        symbol_loss_brake_count: int = 2,
        symbol_loss_pause_sec: float = 5400.0,
        entry_mechanics: str = "single",
        cli_max_risk_vst: float | None = None,
        portfolio_heat_cap_r: float = 3.0,
        cli_limit_runaway_bps: float | None = None,
        anchor_symbols: tuple[str, ...] = ("BTCUSDT",),
        tier2_max_charts_per_turn: int = 2,
        tier2_chart_ram_dir: str | Path = "/dev/shm/quantumedge/charts",
        max_concurrent_positions: int | None = None,
    ):
        self.port = port
        self.token_file = Path(token_file)
        self.allowed_symbols = frozenset(allowed_symbols)
        self.bridge = bridge
        self.ledger = lock_ledger
        self.venue = venue_profile
        self.watcher = watcher
        self.mode = mode
        self.dry_run = dry_run
        self.snapshot_max_age_sec = max(float(snapshot_max_age_sec), 180.0) if float(snapshot_max_age_sec) >= 30 else float(snapshot_max_age_sec)
        self.event_sink = event_sink
        self.journal = trading_journal or TradingJournal()
        self.budget_envelope = budget_envelope or PairBudgetEnvelope()
        self.session_deadline_mono = float(session_deadline_mono)
        self.session_duration_sec = session_duration_sec
        self.no_new_entries_before_end_min = float(no_new_entries_before_end_min)
        self.drift_alert_active = bool(drift_alert_active)
        self.snapshot_format: Literal["v45", "legacy"] = snapshot_format
        self._v45_assembler = assembler or PrefixContextAssembler(snapshot_format="v45")
        if self.watcher is not None and getattr(self.watcher, "trading_journal", None) is None:
            try:
                self.watcher.trading_journal = self.journal
            except Exception:
                pass
        self.deterministic_pre_vetos: int = 0
        self.cpu_llm_lock: asyncio.Lock = cpu_llm_lock if cpu_llm_lock is not None else asyncio.Lock()
        self.local_critic: LocalCpuRiskCritic | None = (
            local_critic
            if local_critic is not None
            else (
                LocalCpuRiskCritic(
                    base_url=local_critic_url,
                    model=local_critic_model,
                    timeout_sec=local_critic_timeout_sec,
                    cpu_llm_lock=self.cpu_llm_lock,
                )
                if str(local_critic_url or "").strip()
                else None
            )
        )
        self.hourly_strategist: Any = hourly_strategist
        self.enforce_strategist_ttl: bool = bool(enforce_strategist_ttl)
        self.allocated_budget_vst: float | None = (
            float(allocated_budget_vst)
            if allocated_budget_vst is not None and float(allocated_budget_vst) > 0
            else None
        )
        self.symbol_cooldown_sec: float = max(0.0, float(symbol_cooldown_sec))
        self.flip_flop_cooldown_sec: float = max(0.0, float(flip_flop_cooldown_sec))
        self.symbol_loss_brake_count: int = max(1, int(symbol_loss_brake_count))
        self.symbol_loss_pause_sec: float = max(0.0, float(symbol_loss_pause_sec))
        self._agent_realized_pnl_vst: float = 0.0
        self._symbol_last_close_ts: dict[str, float] = {}
        self._symbol_last_close_side: dict[str, str] = {}
        self._symbol_consec_losses: dict[str, int] = {}
        self._symbol_loss_pause_until: dict[str, float] = {}
        # Alias attributes for exchange-close telemetry & introspection
        self._last_close_ts_by_symbol = self._symbol_last_close_ts
        self._last_close_side_by_symbol = self._symbol_last_close_side
        self._consecutive_losses_by_symbol = self._symbol_consec_losses
        self._recorded_close_ids: set[str] = set()
        self._recorded_close_order_ids: set[str] = set()
        self._plan_close_ledger: dict[str, dict[str, Any]] = {}
        self._recent_exchange_closes: dict[str, tuple[float, float, int, str]] = {}
        self._now_utc_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
        if hasattr(watcher, "on_exchange_close") and getattr(watcher, "on_exchange_close", None) is None:
            watcher.on_exchange_close = self.record_exchange_close
        self._last_norm_notes: list[str] = []
        self._last_chart_meta: dict[str, Any] = {}
        owned_count = len(self.allowed_symbols)
        self.max_concurrent_positions: int = (
            max(1, int(max_concurrent_positions))
            if max_concurrent_positions is not None
            else (owned_count if 1 <= owned_count <= 5 else 3)
        )
        self.anchor_symbols: frozenset[str] = frozenset(str(s).strip().upper() for s in (anchor_symbols or ()) if str(s).strip())
        self.tier2_max_charts_per_turn: int = max(0, int(tier2_max_charts_per_turn))
        self.tier2_chart_ram_dir: Path = Path(tier2_chart_ram_dir)
        self._tier2_chart_cache: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
        self._tier2_turn_chart_counts: dict[str, int] = {}
        self.tier2_charts_served: int = 0
        self.entries_paused = False
        self.entry_cutoff_active = False
        self.entry_cutoff_reason: str | None = None
        self.wake_reason: str = "INITIAL_BOOT"
        self.entry_mechanics: str = str(entry_mechanics or "single").strip().lower()
        if self.entry_mechanics not in ("single", "ladder_60_25_15", "ladder_70_20_10"):
            self.entry_mechanics = "single"
        self.cli_max_risk_vst: float | None = (
            float(cli_max_risk_vst) if (cli_max_risk_vst is not None and float(cli_max_risk_vst) > 0.0) else None
        )
        self.portfolio_heat_cap_r: float = max(
            0.5,
            min(float(max(3, self.max_concurrent_positions)), float(portfolio_heat_cap_r)),
        )
        self.cli_limit_runaway_bps: float = float(
            cli_limit_runaway_bps
            if cli_limit_runaway_bps is not None
            else (getattr(watcher, "limit_runaway_bps", 45.0) or 45.0)
        )
        self.wakeup_schedule: dict[str, Any] = {
            "wake_in_sec": 60.0,
            "on_fill": True,
            "limit_runaway_bps": round(self.cli_limit_runaway_bps, 2),
            "price_triggers": [],
            "reason": "DEFAULT_CYCLE_SLEEP",
            "scheduled_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._start_equity_vst: float | None = None
        self._peak_equity_vst: float | None = None
        self._startup_journal_reconciled = False
        self._server = None
        self._token_fd = None
        self._token = ""
        self._connections: set[asyncio.StreamWriter] = set()
        self._bundle = None
        self._snapshot: dict | None = None
        self._published_at = 0.0
        self._recent_snapshots: deque[tuple[str, float]] = deque(maxlen=3)
        self._forecasts_by_symbol: dict[str, Any] = {}
        self._last_equity_vst: float | None = None
        self._started_at = time.monotonic()
        self._mutations: deque[float] = deque()
        self._last_order_status_timestamp = 0
        self._results: OrderedDict[str, tuple[float, bytes, int, dict]] = OrderedDict()

    async def start(self):
        if (os.environ.get("REAL_TRADING", "false").lower() != "false"
                or not self.venue.is_sandbox
                or not is_vst_sandbox_client(self.bridge.executor.exchange_client)
                or (self.dry_run and not isinstance(self.bridge.executor.exchange_client, PaperExchangeClient))):
            raise ValueError("POLICY_BRIDGE_REQUIRES_VST")
        self.token_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.token_file, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
                raise ValueError("UNSAFE_POLICY_TOKEN_FILE")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.fchmod(fd, 0o600)
            self._server = await asyncio.start_server(
                self._handle_connection, "127.0.0.1", self.port, limit=MAX_BODY, start_serving=False,
            )
            self._token = secrets.token_hex(32)
            os.ftruncate(fd, 0)
            os.write(fd, (self._token + "\n").encode("ascii"))
            await self._server.start_serving()
        except BaseException:
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()
            os.close(fd)
            raise
        self._token_fd = fd
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop_accepting(self):
        if self._server is not None:
            self._server.close()
            for writer in tuple(self._connections):
                writer.close()
            await self._server.wait_closed()

    async def close(self):
        await self.stop_accepting()
        if self._token_fd is not None:
            # Keep the lock inode stable across restarts and invalidate the old token.
            os.ftruncate(self._token_fd, 0)
            os.close(self._token_fd)
            self._token_fd = None
        self._token = ""

    def _check_entry_cutoff(self) -> tuple[bool, str | None]:
        if self.entry_cutoff_active:
            return True, self.entry_cutoff_reason or "NO_NEW_ENTRIES_BEFORE_SESSION_END"
        if math.isfinite(self.session_deadline_mono):
            rem = self.session_deadline_mono - time.monotonic()
            blocked, reason = is_within_entry_cutoff_window(
                rem,
                self.no_new_entries_before_end_min,
                total_duration_sec=self.session_duration_sec,
            )
            if blocked:
                return True, reason
        return False, None

    def health(self):
        cutoff_on, _ = self._check_entry_cutoff()
        return {
            "ok": True, "mode": self.mode, "venue": "BINGX_VST", "real_trading": False,
            "watcher_runs": self.watcher.ticks_completed,
            "uptime_sec": round(time.monotonic() - self._started_at, 1),
            "entries_paused": self.entries_paused,
            "entry_cutoff_active": cutoff_on,
            "dry_run": self.dry_run,
            "tier2_charts_served": self.tier2_charts_served,
        }

    def _position_status(self):
        latest = self.watcher.latest_vst_status
        if latest and 0 <= int(time.time() * 1000) - latest[0] <= 15_000:
            return latest[1]
        return self._bundle.vst_status if (self.dry_run and self._bundle is not None) else None

    def _lock(self, symbol, status, mark, spread):
        group = self.ledger.get_lock_group(symbol)
        if not group or group["state"] == "FLAT" or not mark or mark <= 0:
            return None
        positions = status.get("open_positions") or []
        legs = {}
        for side in ("LONG", "SHORT"):
            qty = notional = 0.0
            for pos in positions:
                if pos.get("symbol") != symbol or str(pos.get("positionSide") or pos.get("side")).upper() != side:
                    continue
                leg_qty = float(pos.get("contracts") or 0)
                qty += leg_qty
                notional += leg_qty * float(pos.get("entry_price") or pos.get("entryPrice") or 0)
            legs[side] = (qty, notional / qty if qty else 0.0)
        return self.ledger.compute_snapshot(symbol, mark, *legs["LONG"], *legs["SHORT"], spread or 0)

    def _extract_resid_alpha_4h_and_wk_state(
        self,
        symbol: str,
        ctx: Mapping[str, Any] | None,
        trade_payload: Mapping[str, Any] | None = None,
    ) -> tuple[float | None, str]:
        """Extract causal resid_alpha_4h_bps & weekend reclaim state (fail-soft None when absent)."""
        sym_u = str(symbol or "").strip().upper()
        tp = trade_payload if isinstance(trade_payload, Mapping) else {}
        ctx_m = ctx if isinstance(ctx, Mapping) else {}
        micro = ctx_m.get("microstructure_and_liquidity") if isinstance(ctx_m.get("microstructure_and_liquidity"), Mapping) else {}

        ra_candidates: list[Any] = [
            tp.get("resid_alpha_4h_bps"),
            (ctx_m.get("institutional_features") or {}).get("resid_alpha_4h_bps") if isinstance(ctx_m.get("institutional_features"), Mapping) else None,
            (micro.get("institutional_features") or {}).get("resid_alpha_4h_bps") if isinstance(micro.get("institutional_features"), Mapping) else None,
            (ctx_m.get("market_features") or {}).get("resid_alpha_4h_bps") if isinstance(ctx_m.get("market_features"), Mapping) else None,
            (micro.get("market_features") or {}).get("resid_alpha_4h_bps") if isinstance(micro.get("market_features"), Mapping) else None,
        ]
        if self._bundle is not None:
            f_obj = (getattr(self._bundle, "features_by_symbol", None) or {}).get(sym_u)
            if f_obj is not None:
                ra_candidates.append(f_obj.get("resid_alpha_4h_bps") if isinstance(f_obj, Mapping) else getattr(f_obj, "resid_alpha_4h_bps", None))
            i_obj = (getattr(self._bundle, "institutional_by_symbol", None) or {}).get(sym_u)
            if isinstance(i_obj, Mapping):
                ra_candidates.append(i_obj.get("resid_alpha_4h_bps"))
        if isinstance(self._snapshot, Mapping):
            ps = (self._snapshot.get("pairs_summary") or {}).get(sym_u)
            if isinstance(ps, Mapping):
                ra_candidates.append(ps.get("resid_alpha_4h_bps"))

        ra_val: float | None = None
        for cand in ra_candidates:
            num = _number(cand)
            if num is not None and math.isfinite(float(num)):
                ra_val = float(num)
                break

        sv3 = ctx_m.get("structural_v3") if isinstance(ctx_m.get("structural_v3"), Mapping) else (
            micro.get("structural_v3") if isinstance(micro.get("structural_v3"), Mapping) else {}
        )
        wk_raw = tp.get("wk_state") or (sv3.get("wk_state") if isinstance(sv3, Mapping) else "") or ""
        return ra_val, str(wk_raw).strip().upper()

    @property
    def agent_realized_pnl_vst(self) -> float:
        return self._agent_realized_pnl_vst

    def record_exchange_close(
        self,
        symbol: str,
        side: str | None = None,
        realized_pnl_vst: float = 0.0,
        close_reason: str = "RECONCILED_FLAT",
        closed_at_ts: float | None = None,
        *,
        close_id: str | None = None,
        order_id: str | None = None,
        close_qty: float | None = None,
    ) -> None:
        """Unified hook for exchange-reconciled position closures (`RECONCILED_FLAT` / cursor fills).

        Deduplicates close fills by `close_id` / `order_id` and scopes realized PnL strictly
        to the active plan's opened time window and opened quantity so overlapping `CLOSE_LONG` +
        `SL_HIT` fills can never double-count `realized_pnl_vst`.
        """
        sym_u = str(symbol or "").strip().upper()
        if not sym_u or sym_u not in self.allowed_symbols:
            return
        cid = str(close_id).strip() if (close_id and str(close_id).strip()) else ""
        oid = str(order_id).strip() if (order_id and str(order_id).strip()) else ""
        if cid:
            if cid in self._recorded_close_ids:
                return

        ts = time.time() if closed_at_ts is None else float(closed_at_ts)
        pnl = float(realized_pnl_vst or 0.0)
        c_qty = float(close_qty) if (close_qty is not None and float(close_qty) > 0.0) else None
        side_u = str(side or "").strip().upper() if side and str(side).strip().upper() in ("LONG", "SHORT") else None
        reason_u = str(close_reason or "RECONCILED_FLAT").strip() or "RECONCILED_FLAT"

        # Locate matching journal plan FIRST to enforce opened time-window & opened-qty scoping
        target = self.journal.find_latest_active(sym_u, side=side_u)
        if target is None or target.status == "PENDING_LIMIT":
            target = None
            for cand in self.journal.list_all_entries():
                if cand.symbol.upper() == sym_u and (side_u is None or cand.side == side_u):
                    if cand.status in ("ACTIVE", "PYRAMIDED", "CLOSED") and "RECONCILED_FLAT_PENDING" not in cand.outcome_notes:
                        target = cand
                        break

        # Guard 1: Reject stale historical exchange fills executed BEFORE this plan opened
        if target is not None and target.opened_utc and closed_at_ts is not None:
            try:
                opened_ts = datetime.fromisoformat(str(target.opened_utc).replace("Z", "+00:00")).timestamp()
                if ts < (opened_ts - 5.0):
                    return
            except Exception:
                pass

        eff_pnl = pnl
        is_verified_fill = bool(cid or oid) and reason_u not in ("RECONCILED_FLAT", "DIRECTOR_CLOSE")

        if target is not None and target.status != "PENDING_LIMIT":
            pledger = self._plan_close_ledger.setdefault(
                target.plan_id,
                {
                    "seen_close_ids": set(),
                    "seen_order_ids": set(),
                    "closed_qty": 0.0,
                    "realized_pnl_vst": 0.0,
                    "unverified_est_pnl": 0.0,
                    "has_verified_fill": False,
                    "full_close_attributed": False,
                    "exit_cause": "",
                },
            )
            if cid and cid in pledger["seen_close_ids"]:
                return
            if oid and c_qty is None and oid in pledger["seen_order_ids"]:
                return

            # Zero-PnL placeholder from synchronous DIRECTOR_CLOSE or duplicate RECONCILED_FLAT must not overwrite verified fill PnL
            if not is_verified_fill and pledger["has_verified_fill"]:
                if cid:
                    self._recorded_close_ids.add(cid)
                self._symbol_last_close_ts[sym_u] = ts
                if side_u:
                    self._symbol_last_close_side[sym_u] = side_u
                return

            plan_qty = float(target.qty or 0.0)
            if is_verified_fill:
                # Remove any prior unverified RECONCILED_FLAT placeholder PnL before applying verified fill(s)
                unver = float(pledger.get("unverified_est_pnl") or 0.0)
                if unver != 0.0:
                    self._agent_realized_pnl_vst = round(self._agent_realized_pnl_vst - unver, 6)
                    pledger["realized_pnl_vst"] = round(float(pledger["realized_pnl_vst"]) - unver, 6)
                    pledger["unverified_est_pnl"] = 0.0

                if plan_qty > 0.0 and c_qty is not None:
                    rem_qty = max(0.0, plan_qty - float(pledger["closed_qty"]))
                    if rem_qty <= max(1e-8, plan_qty * 0.005):
                        if cid:
                            self._recorded_close_ids.add(cid)
                        return
                    if c_qty > rem_qty:
                        eff_pnl = round(pnl * (rem_qty / c_qty), 6)
                        eff_qty = rem_qty
                    else:
                        eff_pnl = pnl
                        eff_qty = c_qty
                    pledger["closed_qty"] = float(pledger["closed_qty"]) + eff_qty
                elif pledger["full_close_attributed"]:
                    # Overlapping CLOSE_LONG + SL_HIT without per-fill qty: block double attribution
                    if cid:
                        self._recorded_close_ids.add(cid)
                    return
                else:
                    pledger["full_close_attributed"] = True

                pledger["has_verified_fill"] = True
                pledger["realized_pnl_vst"] = round(float(pledger["realized_pnl_vst"]) + eff_pnl, 6)
                pledger["exit_cause"] = reason_u
            else:
                # Unverified estimate (RECONCILED_FLAT or DIRECTOR_CLOSE 0.0)
                prev_unver = float(pledger.get("unverified_est_pnl") or 0.0)
                eff_pnl = round(pnl - prev_unver, 6)
                pledger["unverified_est_pnl"] = pnl
                pledger["realized_pnl_vst"] = round(float(pledger["realized_pnl_vst"]) + eff_pnl, 6)
                if not pledger["exit_cause"] or reason_u != "DIRECTOR_CLOSE":
                    pledger["exit_cause"] = reason_u

            if cid:
                pledger["seen_close_ids"].add(cid)
                self._recorded_close_ids.add(cid)
            if oid:
                pledger["seen_order_ids"].add(oid)
                self._recorded_close_order_ids.add(oid)

            self._agent_realized_pnl_vst = round(self._agent_realized_pnl_vst + eff_pnl, 6)
            total_plan_pnl = round(float(pledger["realized_pnl_vst"]), 2)
            eff_cause = str(pledger["exit_cause"] or reason_u)
        else:
            if cid:
                self._recorded_close_ids.add(cid)
            if oid:
                self._recorded_close_order_ids.add(oid)
            prev_rec = self._recent_exchange_closes.get(sym_u)
            if (
                prev_rec is not None
                and abs(ts - prev_rec[0]) <= 90.0
                and cid
                and prev_rec[3] == "RECONCILED_FLAT"
                and reason_u != "RECONCILED_FLAT"
            ):
                _, prev_pnl, prev_losses_before, _ = prev_rec
                self._agent_realized_pnl_vst = round(self._agent_realized_pnl_vst - prev_pnl + pnl, 6)
                base_losses = prev_losses_before
            else:
                base_losses = self._symbol_consec_losses.get(sym_u, 0)
                self._agent_realized_pnl_vst = round(self._agent_realized_pnl_vst + pnl, 6)
            total_plan_pnl = round(pnl, 2)
            eff_cause = reason_u

        prev_rec_loss = self._recent_exchange_closes.get(sym_u)
        if prev_rec_loss is not None and abs(ts - prev_rec_loss[0]) <= 90.0 and prev_rec_loss[3] in ("RECONCILED_FLAT", "DIRECTOR_CLOSE") and is_verified_fill:
            base_losses = prev_rec_loss[2]
        else:
            base_losses = self._symbol_consec_losses.get(sym_u, 0)

        self._symbol_last_close_ts[sym_u] = ts
        if side_u:
            self._symbol_last_close_side[sym_u] = side_u

        if total_plan_pnl < 0.0:
            losses = base_losses + 1
            self._symbol_consec_losses[sym_u] = losses
            if losses >= self.symbol_loss_brake_count:
                self._symbol_loss_pause_until[sym_u] = ts + self.symbol_loss_pause_sec
        elif total_plan_pnl > 0.0:
            self._symbol_consec_losses[sym_u] = 0
            self._symbol_loss_pause_until.pop(sym_u, None)

        self._recent_exchange_closes[sym_u] = (ts, total_plan_pnl, base_losses, eff_cause)

        if target is not None and target.status != "PENDING_LIMIT":
            if not side_u and target.side in ("LONG", "SHORT"):
                self._symbol_last_close_side[sym_u] = target.side
            res_r: float | None = None
            if target.risk_1r_vst and float(target.risk_1r_vst) > 0:
                res_r = round(total_plan_pnl / float(target.risk_1r_vst), 2)
            note = f"{eff_cause} | realized_pnl_vst={total_plan_pnl:+.2f}"
            try:
                self.journal.update_entry(
                    target.plan_id,
                    owner="system",
                    status="CLOSED",
                    exit_cause=eff_cause,
                    outcome_notes=note,
                    **({"result_r": res_r} if res_r is not None else {}),
                )
            except Exception:
                pass

    def record_symbol_close(
        self,
        symbol: str,
        realized_pnl_vst: float = 0.0,
        *,
        side: str | None = None,
        close_reason: str = "DIRECTOR_CLOSE",
        now_ts: float | None = None,
    ) -> None:
        """Backward-compatible wrapper around `record_exchange_close`."""
        self.record_exchange_close(
            symbol=symbol,
            side=side,
            realized_pnl_vst=realized_pnl_vst,
            close_reason=close_reason,
            closed_at_ts=now_ts,
        )

    def compute_virtual_equity_vst(self, status: Mapping[str, Any]) -> float | None:
        """Compute isolated virtual equity from allocated_budget_vst + owned PnL (immune to external bots)."""
        if self.allocated_budget_vst is None:
            balance = status.get("balance_vst") or {}
            return _number(balance.get("equity", balance.get("total")))
        owned_upnl = 0.0
        for p in (status.get("open_positions") or []):
            if not isinstance(p, Mapping):
                continue
            psym = str(p.get("symbol") or "").strip().upper()
            if psym not in self.allowed_symbols:
                continue
            try:
                owned_upnl += float(p.get("unrealized_pnl") or 0.0)
            except (TypeError, ValueError):
                pass
        return round(self.allocated_budget_vst + self._agent_realized_pnl_vst + owned_upnl, 4)

    def _build_provider_truth(self, status: Mapping[str, Any], price_by_sym: Mapping[str, float | None]) -> dict[str, Any]:
        now_ts = time.time()
        runaway_thresh = float(self.wakeup_schedule.get("limit_runaway_bps") or 45.0)
        hard_ttl = float(
            self.watcher.stale_limit_hard_ttl_sec
            if getattr(self.watcher, "stale_limit_hard_ttl_sec", None) is not None
            else getattr(self.watcher, "limit_order_ttl_sec", 7200.0)
        )
        pos_out = []
        for p in (status.get("open_positions") or []):
            sym = str(p.get("symbol") or "").upper()
            if sym not in self.allowed_symbols:
                continue
            qty = float(p.get("contracts") or 0.0)
            if qty <= 0:
                continue
            pos_out.append({
                "symbol": sym,
                "side": str(p.get("positionSide") or p.get("side") or "").upper(),
                "qty": _number(qty),
                "entry_px": _number(p.get("entry_price") or p.get("entryPrice")),
                "mark_px": _number(p.get("mark_price") or p.get("markPrice") or price_by_sym.get(sym)),
                "upnl": _number(p.get("unrealized_pnl")),
                "lev": _number(p.get("leverage")),
                "liq_px": _number(p.get("liquidation_price") or p.get("liquidationPrice")),
            })
        ord_out = []
        for o in (status.get("open_orders") or [])[:12]:
            sym = str(o.get("symbol") or "").upper()
            if sym not in self.allowed_symbols:
                continue
            oid = str(o.get("id") or "")
            otype = str(o.get("rawType") or o.get("type") or "").upper()
            px = _number(o.get("price"))
            mark_px = price_by_sym.get(sym)
            pos_side = str(o.get("positionSide") or "").upper()
            w_side = str(o.get("side") or "").lower()
            dir_side = pos_side if pos_side in ("LONG", "SHORT") else ("LONG" if w_side == "buy" else "SHORT")
            ts_raw = o.get("timestamp")
            age_s = 0.0
            if isinstance(ts_raw, (int, float)) and ts_raw > 0:
                ts_sec = ts_raw / 1000.0 if ts_raw > 1e11 else float(ts_raw)
                age_s = round(max(0.0, now_ts - ts_sec), 1)
            runaway_bps = None
            if otype == "LIMIT" and not o.get("reduceOnly") and px and mark_px:
                lv = evaluate_limit_order_lifecycle(
                    order_id=oid,
                    symbol=sym,
                    side=dir_side,
                    limit_price=px,
                    current_mark_price=mark_px,
                    order_age_sec=age_s,
                    stale_limit_hard_ttl_sec=hard_ttl,
                    limit_runaway_bps=runaway_thresh,
                )
                runaway_bps = lv.runaway_bps
            ord_out.append({
                "id": oid,
                "symbol": sym,
                "side": dir_side,
                "type": otype,
                "px": px,
                "stop_px": _number(o.get("stopPrice") or o.get("triggerPrice")),
                "amt": _number(o.get("amount")),
                "ro": bool(o.get("reduceOnly")),
                "age_s": age_s,
                "runaway_bps": runaway_bps,
            })
        return {"open_positions": pos_out, "open_orders": ord_out}

    def emit_effective_risk_config(self) -> dict[str, Any]:
        """Emit a single structured EFFECTIVE_RISK_CONFIG event at startup."""
        guard = self.bridge.executor.risk_guard
        alloc_b = float(self.allocated_budget_vst or 10_000.0)
        pair_b = float(getattr(guard.config, "pair_capital_budget_vst", None) or self.budget_envelope.pair_budget_vst or 2000.0)
        cli_max_r = self.cli_max_risk_vst
        if cli_max_r is None:
            cfg_max_r = getattr(guard.config, "max_risk_per_trade_vst", None)
            cli_max_r = float(cfg_max_r) if (cfg_max_r is not None and float(cfg_max_r) > 0.0) else None
        env_raw = os.environ.get("QE_MAX_RISK_PER_TRADE_VST")
        env_max_r = float(env_raw) if (env_raw and env_raw.strip()) else None
        resolved = resolve_effective_risk_budget_vst(
            allocated_budget_vst=alloc_b,
            pair_budget_vst=pair_b,
            cli_max_risk_vst=cli_max_r,
            env_max_risk_vst=env_max_r,
            default_max_risk_vst=50.0,
        )
        cfg_payload = {
            "allocated_budget_vst": round(alloc_b, 2),
            "hard_cap_vst": resolved["hard_cap_vst"],
            "base_r_vst": resolved["base_r_vst"],
            "risk_source": resolved["source"],
            "max_margin_vst": round(float(getattr(guard.config, "max_margin_vst", 800.0) or 800.0), 2),
            "pair_capital_budget_vst": round(pair_b, 2),
            "portfolio_heat_cap_r": round(self.portfolio_heat_cap_r, 2),
            "entry_mechanics": self.entry_mechanics,
            "runaway_floor_policy": {
                "cli_runaway_bps": round(self.cli_limit_runaway_bps, 2),
                "spread_mult": 1.8,
                "atr_mult": 0.75,
            },
        }
        if self.event_sink is not None:
            try:
                self.event_sink("EFFECTIVE_RISK_CONFIG", cfg_payload)
            except Exception:
                pass
        print(f"EFFECTIVE_RISK_CONFIG {json.dumps(cfg_payload, sort_keys=True)}", flush=True)
        return cfg_payload

    def _effective_runaway_floor_bps(self, symbol: str | None = None) -> float:
        """Compute spread- and ATR-aware LIMIT_RUNAWAY floor in bps (never shrinks to static 15 bps)."""
        max_spread = 0.0
        max_atr = 0.0
        bundle = self._bundle
        if bundle is not None and isinstance(getattr(bundle, "contexts_by_symbol", None), Mapping):
            syms = [symbol.upper()] if symbol else sorted(self.allowed_symbols)
            for s in syms:
                ctx = bundle.contexts_by_symbol.get(s)
                if not isinstance(ctx, Mapping):
                    continue
                sp = float((ctx.get("market_snapshot") or {}).get("spread_bps") or 0.0)
                if sp > max_spread:
                    max_spread = sp
                ohlcv15 = ((ctx.get("ohlcv_by_tf") or {}).get("15m")) or []
                if len(ohlcv15) >= 2:
                    try:
                        prof = MarketContextSerializer.build_structural_profile("15m", ohlcv15)
                        atr_b = float(prof.get("atr_bps") or 0.0)
                        if atr_b > max_atr:
                            max_atr = atr_b
                    except Exception:
                        pass
        if max_spread <= 0.0 and self.venue is not None and (bundle is not None or symbol is not None):
            syms = [symbol.upper()] if symbol else sorted(self.allowed_symbols)
            for s in syms:
                try:
                    sp = float(self.venue.get_spec(s).typical_spread_bps)
                    if sp > max_spread:
                        max_spread = sp
                except Exception:
                    pass
        return compute_spread_aware_runaway_floor_bps(
            cli_runaway_bps=self.cli_limit_runaway_bps,
            observed_spread_bps=max_spread,
            atr_15m_bps=max_atr,
            spread_mult=1.8,
            atr_mult=0.75,
        )

    def _estimate_open_same_side_risk_vst(
        self,
        *,
        side: str,
        status: Mapping[str, Any],
        default_risk_vst: float,
    ) -> float:
        """Sum estimated risk_at_sl_vst across open positions + resting entry orders on the same side."""
        side_u = str(side or "").upper()
        if side_u not in ("LONG", "SHORT"):
            return 0.0
        # Map journal risk_1r_vst by (symbol, side) when available
        journal_risk: dict[tuple[str, str], float] = {}
        if self.journal is not None and hasattr(self.journal, "list_active_entries"):
            try:
                for entry in self.journal.list_active_entries():
                    s_u = str(getattr(entry, "symbol", "") or "").upper()
                    sd_u = str(getattr(entry, "side", "") or "").upper()
                    r1 = getattr(entry, "risk_1r_vst", None)
                    if s_u in self.allowed_symbols and sd_u == side_u and r1 is not None and float(r1) > 0:
                        journal_risk[(s_u, sd_u)] = float(r1)
            except Exception:
                pass

        counted_syms: set[str] = set()
        total_risk = 0.0
        for p in (status.get("open_positions") or []):
            if not isinstance(p, Mapping):
                continue
            psym = str(p.get("symbol") or "").upper()
            pside = str(p.get("positionSide") or p.get("side") or "").upper()
            qty = float(p.get("contracts") or 0.0)
            if psym not in self.allowed_symbols or pside != side_u or qty <= 0.0:
                continue
            counted_syms.add(psym)
            if (psym, side_u) in journal_risk:
                total_risk += journal_risk[(psym, side_u)]
            else:
                en_px = float(p.get("entry_price") or p.get("entryPrice") or p.get("mark_price") or 0.0)
                sl_px = getattr(self.watcher, "_planned_sl_by_pos", {}).get((psym, side_u))
                if en_px > 0 and sl_px and float(sl_px) > 0:
                    total_risk += abs(en_px - float(sl_px)) * qty
                else:
                    total_risk += float(default_risk_vst)

        for o in (status.get("open_orders") or []):
            if not isinstance(o, Mapping):
                continue
            osym = str(o.get("symbol") or "").upper()
            if osym not in self.allowed_symbols or osym in counted_syms:
                continue
            if o.get("reduceOnly") is True:
                continue
            otype = str(o.get("rawType") or o.get("type") or "").upper()
            if otype != "LIMIT":
                continue
            pos_side = str(o.get("positionSide") or "").upper()
            w_side = str(o.get("side") or "").lower()
            odir = pos_side if pos_side in ("LONG", "SHORT") else ("LONG" if w_side == "buy" else "SHORT")
            if odir != side_u:
                continue
            counted_syms.add(osym)
            total_risk += journal_risk.get((osym, side_u), float(default_risk_vst))

        return round(total_risk, 4)

    def publish(self, bundle, *, forecasts_by_symbol: Mapping[str, Any] | None = None):
        """Publish one coherent market cycle. All subsequent GET requests are RAM-only."""
        now = datetime.now(timezone.utc)
        status = bundle.vst_status
        positions = status.get("open_positions") or []
        orders = status.get("open_orders") or []
        btc = bundle.market_leader or {}
        btc_4h_reg = str(btc.get("btc_4h_regime") or ("UP" if float(btc.get("btc_4h_closed_ret_bps") or 0) >= 60 else "DOWN" if float(btc.get("btc_4h_closed_ret_bps") or 0) <= -60 else "RANGE"))
        btc_4h_bps = float(btc.get("btc_4h_live_ret_bps") or btc.get("btc_4h_closed_ret_bps") or btc.get("chg_4h_bps") or 0.0)

        pairs, lock_lines, struct_lines, sequences, lock_ids = {}, [], [], {}, {}
        pillars_by_symbol: dict[str, dict[str, Any]] = {}
        price_by_sym: dict[str, float | None] = {}
        exposure, liq_distances = {}, []

        for symbol in sorted(self.allowed_symbols & bundle.contexts_by_symbol.keys()):
            ctx = bundle.contexts_by_symbol[symbol]
            snap = ctx.get("market_snapshot") or {}
            px, spread = _number(snap.get("last_price")), _number(snap.get("spread_bps"))
            price_by_sym[symbol] = px
            micro = ctx.get("microstructure_and_liquidity") or {}
            ohlcv_map = ctx.get("ohlcv_by_tf") or {}
            profile = MarketContextSerializer.build_structural_profile("15m", ohlcv_map.get("15m") or [])
            prof_4h = MarketContextSerializer.build_structural_profile("4h", ohlcv_map.get("4h") or []) if ohlcv_map.get("4h") else {}
            prof_1d = MarketContextSerializer.build_structural_profile("1d", ohlcv_map.get("1d") or []) if ohlcv_map.get("1d") else {}
            # Propagate live kyle_lambda_z, spread_bps, atr_15m_bps & mark_price into watcher cache
            if hasattr(self.watcher, "update_market_data"):
                inst_f = ctx.get("institutional_features") or {}
                flow_v1 = ctx.get("flow_v1") or (micro.get("orderflow") or {}).get("metrics") or {}
                kyle_z_val = (
                    inst_f.get("kyle_lambda_z")
                    if inst_f.get("kyle_lambda_z") is not None
                    else (
                        flow_v1.get("kyle_lambda_z")
                        if flow_v1.get("kyle_lambda_z") is not None
                        else (ctx.get("microstructure") or {}).get("kyle_lambda_z")
                    )
                )
                try:
                    self.watcher.update_market_data(
                        symbol,
                        {
                            "mark_price": float(px or 0.0),
                            "spread_bps": float(spread or 0.0),
                            "atr_15m_bps": float(profile.get("atr_bps") or 0.0),
                            **({"kyle_lambda_z": float(kyle_z_val)} if kyle_z_val is not None else {}),
                        },
                    )
                except Exception:
                    pass
            zones = (micro.get("liqmap") or {}).get("zones") or []
            nearest = {}
            for zone in zones:
                side, distance = zone.get("side") or zone.get("type"), _number(zone.get("dist_pct"))
                if distance is not None and side in ("LONG_LIQ", "SHORT_LIQ"):
                    nearest[side] = min(abs(distance), nearest.get(side, math.inf))
            scenario = bundle.scenarios_by_symbol.get(symbol)
            legs = [p for p in positions if p.get("symbol") == symbol and float(p.get("contracts") or 0) > 0]
            notionals = {"LONG": 0.0, "SHORT": 0.0}
            for pos in legs:
                side = str(pos.get("positionSide") or pos.get("side")).upper()
                mark = float(pos.get("mark_price") or pos.get("markPrice") or px or 0)
                if side in notionals and mark > 0:
                    notionals[side] += float(pos["contracts"]) * mark
                    liq = float(pos.get("liquidation_price") or pos.get("liquidationPrice") or 0)
                    if liq > 0:
                        liq_distances.append(abs(mark - liq) / mark * 100)
            exposure[symbol] = dict(mark_price=1, long_qty=notionals["LONG"], short_qty=notionals["SHORT"])

            ev_l = _number(scenario.long_eval.best_ev_bps) if scenario else None
            ev_s = _number(scenario.short_eval.best_ev_bps) if scenario else None
            imb_val = float((ctx.get("microstructure") or {}).get("imbalance_top10") or (micro.get("orderflow") or {}).get("imbalance") or 0.0)
            cvd_val = float((micro.get("orderflow") or {}).get("cvd_or_delta") or 0.0)
            dom_side = "LONG" if (ev_l or 0.0) >= (ev_s or 0.0) and float(prof_4h.get("di_diff") or profile.get("di_diff") or 0.0) >= 0 else "SHORT"
            dom_ev = float((ev_l if dom_side == "LONG" else ev_s) or 0.0)
            p_assess = evaluate_orthogonal_pillars(
                side=dom_side,
                tactic="T1_TREND_PULLBACK" if float(profile.get("adx14") or 20.0) >= 20.0 else "T3_RANGE_SWEEP",
                htf_1d_di_diff=prof_1d.get("di_diff"),
                htf_4h_di_diff=prof_4h.get("di_diff", profile.get("di_diff")),
                btc_4h_regime=btc_4h_reg,
                btc_4h_ret_bps=btc_4h_bps,
                l2_imbalance=imb_val,
                cvd_delta=cvd_val,
                liq_magnet_aligned=bool(nearest.get("SHORT_LIQ" if dom_side == "LONG" else "LONG_LIQ", 99.0) <= 2.5),
                ev_net_bps=dom_ev,
                net_r_multiple=1.6 if dom_ev > 5.0 else 0.8,
                adx_15m=float(profile.get("adx14") or 20.0),
            )
            pillars_by_symbol[symbol] = {
                "bias": dom_side,
                "score": p_assess.score,
                "tier": p_assess.conviction_tier,
                "passed": p_assess.pillars_passed,
            }
            pairs[symbol] = dict(
                px=px, spr_bps=spread, rsi15=_number(profile.get("rsi14")), adx15=_number(profile.get("adx14")),
                di15=_number(profile.get("di_diff")), imb10=_number(imb_val),
                cvd=_number(cvd_val),
                ev_l_bps=ev_l,
                ev_s_bps=ev_s,
                liq_dn_pct=nearest.get("LONG_LIQ"), liq_up_pct=nearest.get("SHORT_LIQ"),
                pillars_score=p_assess.score,
                conviction_tier=p_assess.conviction_tier,
                open_legs=[str(p.get("positionSide") or pos.get("side")).upper() for pos in legs for p in [pos]
                           if str(p.get("positionSide") or p.get("side")).upper() in notionals],
                pending_orders=sum(o.get("symbol") == symbol for o in orders),
            )
            levels = ctx.get("structural_levels") or {}
            lock = self._lock(symbol, status, px, spread)
            vwap = levels.get("vwap_metrics") or {}
            struct_lines.append(format_struct_v1_line(
                symbol, vwap, lock.avwap_lock if lock else levels.get("avwap_lock"),
                levels.get("vbp_swings") or {}, levels.get("hedge_trigger_bps"),
            ))
            if lock is not None:
                lock_lines.append(format_lock_state_wire(lock, vwap_d=vwap.get("vwap_d"), vwap_z=vwap.get("vwap_z")))
                sequences[symbol], lock_ids[symbol] = lock.policy_seq, lock.lock_id

        balance = status.get("balance_vst") or {}
        equity = self.compute_virtual_equity_vst(status)
        if equity is not None and equity > 0:
            if self._start_equity_vst is None:
                self._start_equity_vst = equity
            self._peak_equity_vst = max(self._peak_equity_vst or equity, equity)

        dd_pct = 0.0
        if equity is not None and self._peak_equity_vst and self._peak_equity_vst > 0:
            dd_pct = max(0.0, (self._peak_equity_vst - equity) / self._peak_equity_vst * 100.0)
        cppi_state = compute_cppi_multiplier(envelope=self.budget_envelope, drawdown_pct=dd_pct)

        cross_risk = self.ledger.compute_cross_risk_pct(
            exposure, equity, {symbol: self.venue.get_spec(symbol).tier1_mmr for symbol in exposure},
        ) if equity and equity > 0 else None
        risk = dict(bundle.account_risk_ctx or {})
        risk.update(equity_vst=equity, avail_vst=balance.get("free"), cross_risk_pct=cross_risk,
                    min_liq_distance_pct=min(liq_distances, default=None), active_locks=len(lock_lines))

        provider_truth = self._build_provider_truth(status, price_by_sym)
        snapshot = dict(
            snapshot_id=bundle.snapshot_id, ts_utc=now.isoformat(), age_sec=0,
            session_utc="ASIA" if now.hour < 7 else "EU" if now.hour < 13 else "US" if now.hour < 21 else "OFF",
            btc_leader={
                "last_price": _number(btc.get("last_price", btc.get("px"))),
                **{key: _number(btc.get(key)) for key in ("chg_15m_bps", "btc_4h_closed_ret_bps", "btc_4h_live_ret_bps")},
                "btc_impulse_conflict": bool(btc.get("btc_impulse_conflict")),
            },
            entry_limits=dict(max_margin_vst=self.bridge.executor.risk_guard.config.max_margin_vst,
                              max_leverage=self.bridge.executor.risk_guard.config.max_leverage,
                              max_notional_vst=self.bridge.executor.risk_guard.config.max_notional_per_pair_vst),
            acc_risk_wire=format_acc_risk_wire(risk), lock_states_wire=lock_lines, struct_lines=struct_lines,
            pairs_summary=pairs, policy_seq_by_symbol=sequences, lock_id_by_symbol=lock_ids,
            provider_truth=provider_truth,
            cppi_status=cppi_state.to_dict(),
            pillars_by_symbol=pillars_by_symbol,
        )
        if len(_encode(snapshot)) > SNAPSHOT_MAX_BYTES - 512:
            # Trim verbose pillar lists before failing budget check on large 7-pair snapshots
            snapshot["pillars_by_symbol"] = {
                k: {"score": v["score"], "tier": v["tier"]} for k, v in pillars_by_symbol.items()
            }
        if len(_encode(snapshot)) > SNAPSHOT_MAX_BYTES - 512:
            raise ValueError("SNAPSHOT_BUDGET_EXCEEDED")
        self._bundle, self._snapshot, self._published_at = bundle, snapshot, time.monotonic()
        self._last_equity_vst = equity
        if forecasts_by_symbol is not None:
            self._forecasts_by_symbol = dict(forecasts_by_symbol)
        elif getattr(bundle, "forecasts_by_symbol", None):
            self._forecasts_by_symbol = dict(getattr(bundle, "forecasts_by_symbol"))
        self._recent_snapshots.append((str(bundle.snapshot_id), self._published_at))

    def snapshot(self):
        if self._snapshot is None:
            return None
        cutoff_on, cutoff_reason = self._check_entry_cutoff()
        live_status = self._position_status()
        if isinstance(live_status, Mapping):
            def _on_journal_pos_closed(closed_entry: Any) -> None:
                sym_j = str(getattr(closed_entry, "symbol", "") or "").upper()
                if sym_j in self.allowed_symbols and sym_j not in self._recent_exchange_closes:
                    self.record_exchange_close(
                        sym_j,
                        getattr(closed_entry, "side", None),
                        0.0,
                        "RECONCILED_FLAT",
                        close_id=f"jrec-{getattr(closed_entry, 'plan_id', sym_j)}",
                    )

            was_startup_reconciled = self._startup_journal_reconciled
            self.journal.reconcile_with_provider_truth(
                live_status,
                grace_sec=0.0 if not was_startup_reconciled else 60.0,
                on_position_closed=(_on_journal_pos_closed if was_startup_reconciled else None),
            )
            self._startup_journal_reconciled = True
        price_map = {
            sym: (info or {}).get("px")
            for sym, info in (self._snapshot.get("pairs_summary") or {}).items()
        }
        provider_truth = (
            self._build_provider_truth(live_status, price_map)
            if isinstance(live_status, Mapping)
            else self._snapshot.get("provider_truth", {"open_positions": [], "open_orders": []})
        )
        escalations = list(getattr(self.watcher, "pending_limit_escalations", {}).values())
        eff_wake_reason = self.wake_reason
        if escalations and "LIMIT_RUNAWAY" not in eff_wake_reason:
            top = escalations[0]
            eff_wake_reason = (
                f"LIMIT_RUNAWAY:{top.get('symbol')}:{top.get('order_id')}:"
                f"{top.get('runaway_bps')}bps:kyle_z={top.get('kyle_lambda_z', 0.0)}:"
                f"ttl={top.get('adaptive_review_ttl_min', 12.0)}m"
            )

        v45_fields: dict[str, Any] = {"snapshot_format": self.snapshot_format, "drift_alert_active": self.drift_alert_active}
        if self.snapshot_format == "v45" and self._bundle is not None:
            alarms_5s = [
                f"{e.get('status', 'ALARM')}:{e.get('symbol')}:{e.get('order_id')}:"
                f"{e.get('runaway_bps', 0.0)}bps:kz={e.get('kyle_lambda_z', 0.0)}:ttl={e.get('adaptive_review_ttl_min', 12.0)}m"
                for e in escalations[:4]
            ]
            for d_alm in list(getattr(self.watcher, "active_decay_alarms", []) or [])[:4]:
                if d_alm not in alarms_5s:
                    alarms_5s.append(str(d_alm))
            for w_alm in list(getattr(self.watcher, "active_watcher_alarms", []) or [])[:4]:
                if w_alm not in alarms_5s:
                    alarms_5s.append(str(w_alm))
            j_cards = [
                {
                    "symbol": e.symbol,
                    "side": e.side,
                    "status": e.status,
                    "unrealized_r": getattr(e, "unrealized_r", 0.0),
                }
                for e in self.journal.list_active_entries()[:4]
            ]
            live_bal = (live_status.get("balance_vst") or {}) if isinstance(live_status, Mapping) else {}
            if self.allocated_budget_vst is not None and isinstance(live_status, Mapping):
                real_equity = self.compute_virtual_equity_vst(live_status)
            elif self.allocated_budget_vst is not None:
                real_equity = (self.allocated_budget_vst + self._agent_realized_pnl_vst)
            else:
                real_equity = live_bal.get("equity", live_bal.get("total", live_bal.get("free", self._last_equity_vst)))
            live_dd_pct = float((self._snapshot.get("cppi_status") or {}).get("drawdown_pct", 0.0) or 0.0)
            live_cushion_pct = float((self._snapshot.get("cppi_status") or {}).get("buffer_pct", 20.0) or 20.0)
            if isinstance(real_equity, (int, float)) and float(real_equity) > 0:
                if self._start_equity_vst is None:
                    self._start_equity_vst = float(real_equity)
                base_peak = max(float(self._peak_equity_vst or 0.0), float(self.allocated_budget_vst or 0.0), float(real_equity))
                self._peak_equity_vst = base_peak
                live_dd_pct = round(max(0.0, (base_peak - float(real_equity)) / base_peak * 100.0), 4)
                live_cppi = compute_cppi_multiplier(envelope=self.budget_envelope, drawdown_pct=live_dd_pct)
                live_cushion_pct = float(live_cppi.to_dict().get("buffer_pct", live_cushion_pct))
            v45_prompt = self._v45_assembler.assemble_v45_snapshot(
                bundle=self._bundle,
                trigger_summary=eff_wake_reason[:40],
                forecasts_by_symbol=self._forecasts_by_symbol or getattr(self._bundle, "forecasts_by_symbol", None),
                institutional_by_symbol=getattr(self._bundle, "institutional_by_symbol", None),
                deribit_vol=getattr(self._bundle, "deribit_vol", None),
                alarms_5s=alarms_5s,
                journal_cards=j_cards,
                recent_lessons=self.journal.recent_lessons(3),
                strategist_line=(
                    self.hourly_strategist.compact_wire_line()
                    if self.hourly_strategist is not None and hasattr(self.hourly_strategist, "compact_wire_line")
                    else None
                ),
                allowed_symbols=self.allowed_symbols,
                account_risk_ctx={
                    "equity_vst": real_equity,
                    "pair_cap_vst": self.budget_envelope.pair_budget_vst,
                    "cppi_cushion_pct": live_cushion_pct,
                    "drawdown_pct": live_dd_pct,
                },
            )
            v45_fields["v45_p1_slow"] = v45_prompt.p1_slow
            v45_fields["v45_p2_dynamic"] = v45_prompt.p2_dynamic
            v45_fields["v45_p0_prefix_hash"] = v45_prompt.p0_prefix_hash

        out = dict(
            self._snapshot,
            **v45_fields,
            age_sec=round(time.monotonic() - self._published_at, 2),
            entries_paused=self.entries_paused,
            entry_cutoff_active=cutoff_on,
            entry_cutoff_reason=cutoff_reason,
            wake_reason=eff_wake_reason,
            wakeup_schedule=dict(self.wakeup_schedule),
            alarms=list(getattr(self.watcher, "active_watcher_alarms", []) or []),
            limit_escalations=escalations,
            provider_truth=provider_truth,
            trading_journal=self.journal.compact_for_snapshot(max_active=4, max_recent_closed=2),
            watcher_health=dict(
                attempts=self.watcher.ticks_attempted,
                completed=self.watcher.ticks_completed,
                errors=self.watcher.ticks_failed,
                reconcile_errors=self.watcher.reconcile_errors,
                quarantined_fills=self.watcher.quarantined_fills_total,
            ),
        )
        if len(_encode(out)) > SNAPSHOT_MAX_BYTES:
            out["trading_journal"] = self.journal.compact_for_snapshot(max_active=2, max_recent_closed=0)
        if len(_encode(out)) > SNAPSHOT_MAX_BYTES and "v45_p1_slow" in out:
            out.pop("v45_p1_slow", None)
        return out

    def _sync_journal_from_payload(
        self,
        *,
        symbol: str,
        payload: Mapping[str, Any],
        default_status: str,
        default_order_type: str = "LIMIT",
        side: str | None = None,
        order_id: str | None = None,
        execution_truth: Mapping[str, Any] | None = None,
        opening: bool = True,
    ) -> str | None:
        exec_t = dict(execution_truth or {})
        j_card = payload.get("journal_entry")
        if not opening:
            plan_id = payload.get("plan_id")
            target = (
                self.journal.get_entry(plan_id.strip())
                if isinstance(plan_id, str) and plan_id.strip()
                else self.journal.find_latest_active(symbol, side=side)
            )
            if target is not None:
                existing_pledger = self._plan_close_ledger.get(target.plan_id) or {}
                if not existing_pledger.get("has_verified_fill"):
                    self.journal.update_entry(
                        target.plan_id,
                        owner="system",
                        status=default_status,
                        order_type=default_order_type,
                        order_id=order_id or target.order_id,
                        exit_cause=str(exec_t.get("exit_cause") or "DIRECTOR_CLOSE"),
                        outcome_notes=payload.get("outcome_notes") or f"Closed via PolicyBridge ({default_status})",
                    )
                return target.plan_id
            return None

        merged: dict[str, Any] = dict(j_card) if isinstance(j_card, Mapping) else {}
        if not merged.get("plan_id") and isinstance(payload.get("plan_id"), str) and payload["plan_id"].strip():
            merged["plan_id"] = payload["plan_id"].strip()
        existing_active = self.journal.find_latest_active(symbol, side=side)
        if not merged.get("plan_id"):
            if existing_active is not None and default_status == "PYRAMIDED":
                merged["plan_id"] = existing_active.plan_id
            else:
                merged["plan_id"] = f"auto-{symbol.lower()}-{int(time.time())}-{uuid.uuid4().hex[:4]}"
        merged["symbol"] = symbol
        merged["status"] = default_status
        merged["order_type"] = default_order_type
        if not merged.get("tactic"):
            valid_tactics = (
                "S1_VWAP_PULLBACK",
                "S2_SWEEP_REVERSAL",
                "S3_RANGE_EXTREME",
                "T1_TREND_PULLBACK",
                "T2_BREAKOUT_INTERCEPT",
                "T3_RANGE_SWEEP",
            )
            short_map = {
                "S1": "S1_VWAP_PULLBACK",
                "S2": "S2_SWEEP_REVERSAL",
                "S3": "S3_RANGE_EXTREME",
            }
            chosen_tactic: str | None = None
            for src_val in (payload.get("tactic"), payload.get("primary_edge"), payload.get("rationale")):
                s_up = str(src_val or "").strip().upper()
                if not s_up:
                    continue
                for vt in valid_tactics:
                    if vt in s_up:
                        chosen_tactic = vt
                        break
                if chosen_tactic:
                    break
                if s_up in short_map:
                    chosen_tactic = short_map[s_up]
                    break
            if chosen_tactic:
                merged["tactic"] = chosen_tactic
        if side in ("LONG", "SHORT"):
            merged["side"] = side
        if order_id:
            merged["order_id"] = order_id
        for k in (
            "entry_price", "avg_fill_price", "qty", "margin_vst", "leverage",
            "risk_1r_vst", "initial_sl", "live_sl", "live_tp", "sl_price", "tp_price", "opened_utc",
        ):
            if exec_t.get(k) is not None:
                merged[k] = exec_t[k]
            elif k in ("entry_price", "sl_price", "tp_price") and payload.get(k) is not None and merged.get(k) is None:
                merged[k] = payload[k]
        if not str(merged.get("entry_thesis") or "").strip():
            merged["entry_thesis"] = str(payload.get("primary_edge") or payload.get("rationale") or "")[:600]
        if not str(merged.get("counter_thesis") or "").strip():
            merged["counter_thesis"] = str(payload.get("counter_thesis") or "")[:300]
        if not str(merged.get("regime_read") or "").strip():
            merged["regime_read"] = str(payload.get("regime_read") or "")[:300]
        if not str(merged.get("tp_plan") or "").strip() and merged.get("live_tp") is not None:
            merged["tp_plan"] = str(merged["live_tp"])
        if not str(merged.get("contingency_plan") or "").strip() and merged.get("initial_sl") is not None:
            merged["contingency_plan"] = f"SL={merged['initial_sl']} | {merged.get('counter_thesis') or 'invalidation'}"
        entry = self.journal.upsert_entry(merged, owner="system")
        return entry.plan_id

    @staticmethod
    def _is_protective_order(order: Mapping[str, Any] | None) -> bool:
        """Return True if an exchange order is protective or reduceOnly (NEVER cancellable by MANAGE_LIMIT_ORDER)."""
        if not isinstance(order, Mapping):
            return False
        if bool(order.get("reduceOnly")):
            return True
        raw_t = str(order.get("rawType") or order.get("type") or "").strip().upper()
        if raw_t and raw_t != "LIMIT":
            return True
        return False

    def _cancel_resting_limit(self, symbol: str, order_id: str, status: dict[str, Any]) -> tuple[bool, str]:
        executor = self.bridge.executor
        client = executor.exchange_client
        orders = list(status.get("open_orders") or [])
        target = next(
            (o for o in orders if str(o.get("id") or "") == str(order_id) and str(o.get("symbol") or "").upper() == symbol),
            None,
        )
        if target is not None and self._is_protective_order(target):
            raw_t = str(target.get("rawType") or target.get("type") or "UNKNOWN").upper()
            return (
                False,
                f"PROTECTIVE_ORDER_CANCEL_FORBIDDEN: order {order_id!r} on {symbol} is {raw_t} (reduceOnly={bool(target.get('reduceOnly'))})",
            )
        if target is None and not isinstance(client, PaperExchangeClient):
            return False, f"Resting LIMIT order {order_id!r} not found on {symbol}"
        order_side = str((target or {}).get("positionSide") or "").upper()
        if isinstance(client, PaperExchangeClient):
            client.cancel_order(str(order_id), symbol)
        else:
            res = cancel_vst_order_by_id(client, symbol, str(order_id))
            if not res.get("cancelled"):
                return False, f"Exchange refused cancel for order {order_id}: {res}"
        if isinstance(status.get("open_orders"), list):
            status["open_orders"] = [o for o in status["open_orders"] if str(o.get("id") or "") != str(order_id)]
        getattr(self.watcher, "pending_limit_escalations", {}).pop(str(order_id), None)
        if executor.order_fsm is not None:
            try:
                fsm_side = order_side if (executor.allow_hedge and order_side in ("LONG", "SHORT")) else None
                if executor.order_fsm.get_state(symbol, fsm_side) == OrderThesisState.PENDING_LIMIT:
                    executor.order_fsm.transition(
                        symbol,
                        OrderThesisState.FLAT,
                        reason=f"DIRECTOR_CANCEL_LIMIT:{order_id}",
                        **({"side": fsm_side} if fsm_side else {}),
                    )
            except Exception:
                pass
        return True, "CANCELLED"

    def evaluate_strategist_ttl(self, now_utc: datetime | None = None) -> tuple[str, float, bool]:
        """Evaluate Hourly Strategist freshness TTL when enabled.

        <= 75m: NOMINAL (plan.risk_mult)
        75-120m: CONSERVATIVE_DEGRADED (plan.risk_mult * 0.5)
        > 120m: HARD_EXPIRED_SAFE_HOLD (0.0 -> pause new entries; closes/protection remain active)
        """
        strat = self.hourly_strategist
        if strat is None or not self.enforce_strategist_ttl:
            return "DISABLED", 1.0, True
        plan = getattr(strat, "last_plan", None)
        last_utc_str = getattr(strat, "last_consult_utc", None)
        if plan is None or not last_utc_str:
            return "LOCAL_FALLBACK_OPEN", 0.75, True
        base_mult = float(getattr(plan, "risk_mult", 1.0) or 1.0)
        try:
            last_dt = datetime.fromisoformat(str(last_utc_str))
            now = now_utc or datetime.now(timezone.utc)
            age_min = max(0.0, (now - last_dt).total_seconds() / 60.0)
        except Exception:
            return "LOCAL_FALLBACK_OPEN", 0.75, True
        if age_min > 120.0:
            return "LOCAL_FALLBACK_OPEN", 0.75, True
        if age_min > 75.0:
            return "CONSERVATIVE_DEGRADED", round(base_mult * 0.5, 4), True
        return "NOMINAL", base_mult, True

    def validate_monotonic_sl_edit(
        self,
        *,
        symbol: str,
        side: str,
        requested_sl: float,
        atr_15m_px: float = 0.0,
    ) -> tuple[bool, str]:
        from quantum_edge_core.execution.position_protection import check_monotonic_sl_update

        active = self.journal.find_latest_active(symbol, side=side)
        live_sl = (active.live_sl or active.sl_price) if active is not None else None
        tick = float(self.venue.get_spec(symbol).tick_size)
        return check_monotonic_sl_update(
            side, live_sl, float(requested_sl), tick_size=tick, atr_15m_px=atr_15m_px
        )

    def _submit_validated_trade_payload(
        self,
        *,
        req: PolicyBridgeRequestV1,
        trade_payload: dict[str, Any],
        ctx: Mapping[str, Any],
        status: dict[str, Any],
        ref: float,
        spread: float | None,
        dca_level_limit: int | None = None,
    ) -> dict[str, Any]:
        def result(ok, code, order_status=None, detail=None, plan_id=None, details=None):
            return PolicyBridgeResponseV1(
                ok=ok, code=code, order_status=order_status,
                detail=detail, guard_reason=detail, plan_id=plan_id, details=details,
            ).model_dump(exclude_none=True)

        clean_payload = {
            k: v for k, v in trade_payload.items()
            if k in TradeDecisionV2.model_fields
        }
        intent = TradeDecisionV2.model_validate(clean_payload)
        if req.symbol.upper() not in self.allowed_symbols:
            return result(
                False,
                "SYMBOL_OUTSIDE_AGENT_SCOPE",
                detail=f"{req.symbol.upper()} is outside owned allowed_symbols {sorted(self.allowed_symbols)}",
            )
        if intent.symbol != req.symbol or intent.action not in ("OPEN_LONG", "OPEN_SHORT", "CLOSE_LONG", "CLOSE_SHORT"):
            return result(False, "TRADE_INTENT_NOT_ALLOWED", detail="action must be OPEN_LONG, OPEN_SHORT, CLOSE_LONG, or CLOSE_SHORT matching symbol")
        opening = intent.action.startswith("OPEN_")
        if opening:
            if self.entries_paused:
                return result(False, "ENTRIES_PAUSED", detail="New entries are currently paused by operator/director")
            cutoff_on, cutoff_reason = self._check_entry_cutoff()
            if cutoff_on:
                return result(False, "NO_NEW_ENTRIES_BEFORE_SESSION_END", detail=cutoff_reason)
        if not self.dry_run and self.watcher.latest_vst_status and self.watcher.latest_vst_status[0] <= self._last_order_status_timestamp:
            return result(False, "WAIT_FOR_ACCOUNT_REFRESH", detail="Wait for next 5s watcher status refresh before submitting another mutation")
        side = intent.action.split("_", 1)[1]
        _, qty = DeterministicTradingOrchestrator._find_open_position(status, req.symbol, side)
        if not opening and not qty:
            return result(False, "POSITION_NOT_FOUND", detail=f"No open {side} position on {req.symbol} to close")
        executor = self.bridge.executor
        guard = executor.risk_guard
        decision_id = "director-" + hashlib.sha256(req.idempotency_key.encode()).hexdigest()[:24]
        ok, reason = DeterministicTradingOrchestrator._post_validate_trade(intent, ctx, shark=guard.config.shark_demo)
        if not ok:
            return result(False, reason.split("(", 1)[0], detail=reason)
        decision = intent.to_lean_decision_dict(decision_id, active_position_side=side)
        legs = [p for p in status.get("open_positions") or [] if p.get("symbol") == req.symbol]
        auto_sized = False
        auto_clamped_sl_tp = False
        clamp_notes: list[str] = []
        risk_at_sl_vst: float | None = None
        critic_audit: dict[str, Any] | None = None
        if opening:
            ttl_state, ttl_risk_mult, ttl_allow_new_entries = self.evaluate_strategist_ttl()
            active_plan = getattr(self.hourly_strategist, "last_plan", None)
            explicit_flat = active_plan is not None and (
                getattr(active_plan, "risk_posture", None) == "FLAT_ONLY"
                or getattr(active_plan, "market_regime_bias", None) == "FLAT_ONLY"
            )
            if not ttl_allow_new_entries or explicit_flat:
                return result(
                    False,
                    "STRATEGIST_FLAT_ONLY",
                    detail="Active Hourly Strategist directive explicitly requires FLAT_ONLY",
                    details={"ttl_state": ttl_state, "risk_mult": ttl_risk_mult},
                )
            avoid_list = {
                str(s).strip().upper()
                for s in (getattr(active_plan, "avoid_symbols", None) or [])
                if str(s).strip()
            }
            if req.symbol.upper() in avoid_list:
                return result(
                    False,
                    "STRATEGIST_AVOID_SYMBOL",
                    detail=f"Active Hourly Strategist directive avoids {req.symbol.upper()}",
                    details={"avoid_symbols": sorted(avoid_list)},
                )
            # Enforce per-symbol 30m post-close cooldown, 45m flip-flop lock, & 2-loss 90m brake
            now_wall = time.time()
            sym_u = req.symbol.upper()
            pause_until = self._symbol_loss_pause_until.get(sym_u, 0.0)
            if pause_until > now_wall:
                rem_min = round((pause_until - now_wall) / 60.0, 1)
                return result(
                    False,
                    "SYMBOL_LOSS_BRAKE_ACTIVE",
                    detail=f"{sym_u} paused for {rem_min}m after {self._symbol_consec_losses.get(sym_u, 0)} consecutive losses",
                )
            last_close_ts = self._symbol_last_close_ts.get(sym_u, 0.0)
            last_close_side = self._symbol_last_close_side.get(sym_u)
            if (
                self.flip_flop_cooldown_sec > 0
                and last_close_ts > 0
                and last_close_side
                and last_close_side != side
                and (now_wall - last_close_ts) < self.flip_flop_cooldown_sec
            ):
                rem_min = round((self.flip_flop_cooldown_sec - (now_wall - last_close_ts)) / 60.0, 1)
                return result(
                    False,
                    "FLIP_FLOP_COOLDOWN_ACTIVE",
                    detail=f"{sym_u} directional flip-flop {last_close_side}->{side} locked ({rem_min}m remaining of 45m lock)",
                )
            if self.symbol_cooldown_sec > 0 and last_close_ts > 0 and (now_wall - last_close_ts) < self.symbol_cooldown_sec:
                rem_min = round((self.symbol_cooldown_sec - (now_wall - last_close_ts)) / 60.0, 1)
                return result(
                    False,
                    "SYMBOL_COOLDOWN_ACTIVE",
                    detail=f"{sym_u} post-close cooldown active ({rem_min}m remaining)",
                )
            # Fast duplicate-leg / pending-order & max_concurrent_positions=3 check BEFORE calling CPU Critic (:8082)
            if dca_level_limit is None:
                same_side_open = any(
                    float(p.get("contracts") or 0.0) > 0
                    and (
                        not executor.allow_hedge
                        or str(p.get("positionSide") or p.get("side") or "").upper() == side
                    )
                    for p in legs
                )
                if same_side_open:
                    return result(
                        False,
                        "SAME_SIDE_LEG_ALREADY_OPEN",
                        detail=f"Position already open on {sym_u} ({side})",
                    )
                pending_same_entry = any(
                    str(o.get("symbol") or "").upper() == sym_u
                    and not bool(o.get("reduceOnly"))
                    and str(o.get("rawType") or o.get("type") or "").upper() == "LIMIT"
                    and (
                        not executor.allow_hedge
                        or not str(o.get("positionSide") or "").strip()
                        or str(o.get("positionSide") or "").upper() == side
                    )
                    for o in (status.get("open_orders") or [])
                    if isinstance(o, Mapping)
                )
                if pending_same_entry:
                    return result(
                        False,
                        "SAME_SIDE_LEG_ALREADY_OPEN",
                        detail=f"Pending non-reduceOnly entry LIMIT order already open on {sym_u} ({side})",
                    )
            if not legs:
                open_syms = {
                    str(p.get("symbol") or "").upper()
                    for p in (status.get("open_positions") or [])
                    if float(p.get("contracts") or 0.0) > 0 and str(p.get("symbol") or "").upper() in self.allowed_symbols
                }
                if len(open_syms) >= self.max_concurrent_positions and sym_u not in open_syms:
                    return result(
                        False,
                        "MAX_CONCURRENT_POSITIONS_REACHED",
                        detail=f"Max concurrent positions ({self.max_concurrent_positions}) already active: {sorted(open_syms)}",
                    )
            entry = decision.get("entry_price") if intent.order_type == "LIMIT" else ref
            entry = entry or ref
            if not (intent.sl_price < entry < intent.tp_price if side == "LONG"
                    else intent.tp_price < entry < intent.sl_price):
                return result(
                    False,
                    "INVALID_ENTRY_BRACKET",
                    detail=f"Invalid {side} bracket around entry={entry}: sl_price={intent.sl_price}, tp_price={intent.tp_price}",
                )
            # Deterministic resid_alpha_4h leader/laggard guard (fail-soft when resid_alpha_4h_bps is None)
            if dca_level_limit is None:
                ra4h_val, wk_st_u = self._extract_resid_alpha_4h_and_wk_state(req.symbol, ctx, trade_payload)
                if ra4h_val is not None:
                    if side == "SHORT" and ra4h_val > 50.0 and wk_st_u not in ("RECL_S", "RECLAIMED_SHORT"):
                        self.deterministic_pre_vetos += 1
                        return result(
                            False,
                            "CONTRA_RESID_ALPHA_LEADER_LAGGARD",
                            detail=(
                                f"CONTRA_RESID_ALPHA_LEADER_LAGGARD: refusing OPEN_SHORT on relative leader "
                                f"{req.symbol} (resid_alpha_4h_bps={ra4h_val:+.1f} > +50.0 bps; wk={wk_st_u or 'NONE'})"
                            ),
                            details={"resid_alpha_4h_bps": round(ra4h_val, 2), "side": side, "wk_state": wk_st_u or "NONE"},
                        )
                    if side == "LONG" and ra4h_val < -50.0 and wk_st_u not in ("RECL_L", "RECLAIMED_LONG"):
                        self.deterministic_pre_vetos += 1
                        return result(
                            False,
                            "CONTRA_RESID_ALPHA_LEADER_LAGGARD",
                            detail=(
                                f"CONTRA_RESID_ALPHA_LEADER_LAGGARD: refusing OPEN_LONG on relative laggard "
                                f"{req.symbol} (resid_alpha_4h_bps={ra4h_val:+.1f} < -50.0 bps; wk={wk_st_u or 'NONE'})"
                            ),
                            details={"resid_alpha_4h_bps": round(ra4h_val, 2), "side": side, "wk_state": wk_st_u or "NONE"},
                        )
            # Deterministic AUTO_CLAMP_SL_TP & tight-spread MARKET promotion
            live_spread_bps = (
                float(spread)
                if spread is not None and float(spread) >= 0.0
                else float(self.venue.get_spec(req.symbol).typical_spread_bps)
            )
            if live_spread_bps > 32.0:
                self.deterministic_pre_vetos += 1
                return result(
                    False,
                    "DETERMINISTIC_PRE_VETO_TOXIC_SPREAD",
                    detail=f"DETERMINISTIC_PRE_VETO_TOXIC_SPREAD: live_spread_bps={live_spread_bps:.1f} > 32.0",
                    details={"live_spread_bps": round(live_spread_bps, 2), "max_spread_bps": 32.0},
                )
            auto_clamped_sl_tp = bool(self._last_norm_notes)
            clamp_notes: list[str] = list(self._last_norm_notes)
            if str(decision.get("order_type") or intent.order_type).upper() == "LIMIT" and req.symbol.upper() == "BTCUSDT" and live_spread_bps <= 6.0 and ref is not None and float(ref) > 0.0:
                decision["order_type"] = "MARKET"
                decision["entry_price"] = None
                entry = float(ref)
                auto_clamped_sl_tp = True
                clamp_notes.append("PROMOTED_TO_MARKET_TIGHT_SPREAD")
            # Passive LIMIT price sanity BEFORE CPU Critic (:8082)
            if str(decision.get("order_type") or intent.order_type).upper() == "LIMIT" and ref is not None and float(ref) > 0.0:
                lim_tol_bps = max(live_spread_bps, 8.0)
                if side == "LONG" and float(entry) > float(ref) * (1.0 + lim_tol_bps / 10_000.0):
                    return result(
                        False,
                        "LIMIT_BUY_ABOVE_MARKET",
                        detail=f"LIMIT_BUY_ABOVE_MARKET: entry={entry} > mark={ref} + {lim_tol_bps:.1f}bps tolerance",
                    )
                if side == "SHORT" and float(entry) < float(ref) * (1.0 - lim_tol_bps / 10_000.0):
                    return result(
                        False,
                        "LIMIT_SELL_BELOW_MARKET",
                        detail=f"LIMIT_SELL_BELOW_MARKET: entry={entry} < mark={ref} - {lim_tol_bps:.1f}bps tolerance",
                    )
            # Hard deterministic negative-EV pre-veto BEFORE CPU Critic (:8082)
            ev_long_live: float | None = None
            ev_short_live: float | None = None
            if self._bundle is not None:
                scen_obj = (getattr(self._bundle, "scenarios_by_symbol", None) or {}).get(req.symbol)
                if scen_obj is not None:
                    ev_long_live = _number(getattr(getattr(scen_obj, "long_eval", None), "best_ev_bps", None))
                    ev_short_live = _number(getattr(getattr(scen_obj, "short_eval", None), "best_ev_bps", None))
            if (ev_long_live is None or ev_short_live is None) and self._snapshot is not None:
                psum = ((self._snapshot.get("pairs_summary") or {}).get(req.symbol) or {})
                if ev_long_live is None:
                    ev_long_live = _number(psum.get("ev_l_bps"))
                if ev_short_live is None:
                    ev_short_live = _number(psum.get("ev_s_bps"))
            side_ev_check: float | None = _number(trade_payload.get("ev_net_bps"))
            if side_ev_check is None and isinstance(trade_payload.get("scenario_eval"), Mapping):
                side_ev_check = _number(trade_payload["scenario_eval"].get("ev_net_bps"))
            if side_ev_check is None:
                side_ev_check = ev_long_live if side == "LONG" else ev_short_live
            try:
                neg_ev_floor = float(os.environ.get("QE_PRE_VETO_MIN_EV_BPS", "-12.0"))
            except (TypeError, ValueError):
                neg_ev_floor = -12.0
            if side_ev_check is not None and float(side_ev_check) < neg_ev_floor:
                self.deterministic_pre_vetos += 1
                return result(
                    False,
                    "DETERMINISTIC_PRE_VETO_NEGATIVE_EV",
                    detail=f"DETERMINISTIC_PRE_VETO_NEGATIVE_EV: {req.symbol} {side} ev_net_bps={float(side_ev_check):.2f} < {neg_ev_floor:.1f}",
                    details={"ev_net_bps": round(float(side_ev_check), 2), "min_ev_floor_bps": neg_ev_floor, "side": side},
                )
            micro_ctx = ctx.get("microstructure_and_liquidity") or {}
            inst_ctx = micro_ctx.get("institutional_features") or {}
            struct_ctx = ctx.get("structural_levels") or micro_ctx.get("structural_levels") or {}
            raw_atr_bps = _number(inst_ctx.get("atr_15m_bps")) or _number(struct_ctx.get("atr_15m_bps")) or 0.0
            eff_atr_15m_bps = min(max(0.0, float(raw_atr_bps)), 250.0)
            wide_spread = live_spread_bps > 10.0
            if wide_spread:
                min_sl_bps = max(2.5 * live_spread_bps, 0.90 * eff_atr_15m_bps, 26.0)
            else:
                min_sl_bps = max(1.8 * live_spread_bps, 0.85 * eff_atr_15m_bps, 25.0)
            eff_sl = float(intent.sl_price)
            eff_tp = float(intent.tp_price)
            sl_dist_bps = abs(float(entry) - eff_sl) / float(entry) * 10_000.0
            min_sl_dist = float(entry) * (min_sl_bps / 10_000.0)
            max_sl_dist = max(2.0 * min_sl_dist, (0.015 if wide_spread else 0.0085) * float(entry))
            if sl_dist_bps + 1e-6 < min_sl_bps:
                raw_min_sl = (
                    float(entry) * (1.0 - min_sl_bps / 10_000.0)
                    if side == "LONG"
                    else float(entry) * (1.0 + min_sl_bps / 10_000.0)
                )
                min_sl_price = self.venue.quantize_price(
                    req.symbol,
                    max(raw_min_sl, 1e-8),
                    "FLOOR" if side == "LONG" else "CEIL",
                )
                if sl_dist_bps + 1e-6 < 0.60 * min_sl_bps:
                    self.deterministic_pre_vetos += 1
                    cmp_op = "<=" if side == "LONG" else ">="
                    return result(
                        False,
                        "THESIS_TOO_TIGHT_FOR_SPREAD",
                        detail=(
                            f"THESIS_TOO_TIGHT_FOR_SPREAD: requested sl_dist={sl_dist_bps:.1f}bps < "
                            f"0.60 * min_sl_bps ({0.60 * min_sl_bps:.1f}bps). Set sl_price {cmp_op} {min_sl_price} and retry."
                        ),
                        details={
                            "min_sl_price": float(min_sl_price),
                            "min_sl_bps": round(min_sl_bps, 2),
                            "requested_sl_dist_bps": round(sl_dist_bps, 2),
                        },
                    )
                eff_sl = float(min_sl_price)
                decision["sl_price"] = eff_sl
                auto_clamped_sl_tp = True
                clamp_notes.append(f"SL:{intent.sl_price}->{eff_sl}(min_sl_bps={min_sl_bps:.1f})")
            elif abs(float(entry) - eff_sl) > max_sl_dist:
                # Preserve hard LIQ_BEFORE_SL pre-veto when explicit leverage is provided
                if intent.leverage is not None:
                    req_lev_chk = int(intent.leverage)
                    raw_brief = build_deterministic_risk_brief(
                        symbol=req.symbol,
                        side=side,
                        entry_price=float(entry),
                        sl_price=eff_sl,
                        tp_price=eff_tp,
                        leverage=req_lev_chk,
                        venue_id=self.venue.venue_id,
                        observed_spread_bps=live_spread_bps,
                    )
                    if raw_brief.get("liq_before_sl"):
                        self.deterministic_pre_vetos += 1
                        return result(
                            False,
                            "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL",
                            detail=f"DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL: requested sl={eff_sl} breaches {req_lev_chk}x liquidation distance",
                        )
                raw_max_sl = (
                    float(entry) - max_sl_dist
                    if side == "LONG"
                    else float(entry) + max_sl_dist
                )
                max_sl_price = self.venue.quantize_price(
                    req.symbol,
                    max(raw_max_sl, 1e-8),
                    "CEIL" if side == "LONG" else "FLOOR",
                )
                eff_sl = float(max_sl_price)
                decision["sl_price"] = eff_sl
                auto_clamped_sl_tp = True
                clamp_notes.append(f"SL_CAPPED_MAX:{intent.sl_price}->{eff_sl}")

            eff_lev = int(intent.leverage or guard.config.max_leverage or 25)
            sl_frac = max(abs(float(entry) - eff_sl) / float(entry), 1e-6)

            # Transparent Risk Priority Hierarchy: Hard Safety Cap (2% allocated) > Explicit CLI > Env > Default (50 VST)
            alloc_budget = float(self.allocated_budget_vst or 10_000.0)
            pair_budget = float(
                getattr(guard.config, "pair_capital_budget_vst", None)
                or self.budget_envelope.pair_budget_vst
                or 2000.0
            )
            cli_max_r = self.cli_max_risk_vst
            if cli_max_r is None:
                cfg_max_r = getattr(guard.config, "max_risk_per_trade_vst", None)
                cli_max_r = float(cfg_max_r) if (cfg_max_r is not None and float(cfg_max_r) > 0.0) else None
            env_risk_raw = os.environ.get("QE_MAX_RISK_PER_TRADE_VST")
            try:
                env_max_r = float(env_risk_raw) if (env_risk_raw and env_risk_raw.strip()) else None
            except (TypeError, ValueError):
                env_max_r = None

            now_utc = self._now_utc_fn()
            asia_open_window = 20 <= int(now_utc.hour) < 24
            try:
                asia_mult = min(1.0, max(0.10, float(os.environ.get("QE_ASIA_OPEN_RISK_MULT", "0.85"))))
            except (TypeError, ValueError):
                asia_mult = 0.85

            # Extract causal DD % and conviction for smooth VolTarget + CPPI sizing
            cppi_dd_pct = 0.0
            if self._peak_equity_vst and self._peak_equity_vst > 0 and self._last_equity_vst is not None:
                cppi_dd_pct = max(0.0, (self._peak_equity_vst - self._last_equity_vst) / self._peak_equity_vst)
            conv_val = float(intent.confidence) if intent.confidence is not None else 0.65
            risk_res = resolve_effective_risk_budget_vst(
                allocated_budget_vst=alloc_budget,
                pair_budget_vst=pair_budget,
                cli_max_risk_vst=cli_max_r,
                env_max_risk_vst=env_max_r,
                default_max_risk_vst=50.0,
                hard_cap_pct=0.02,
                conviction_6=conv_val,
                har_vol_bps=45.0,
                target_vol_bps=45.0,
                current_dd_pct=cppi_dd_pct,
                cppi_floor_dd=0.15,
                is_asia_open=asia_open_window,
                asia_open_mult=asia_mult,
            )
            base_r_vst = float(risk_res["base_r_vst"])
            max_risk_cap = float(risk_res["effective_1r_vst"])
            if asia_open_window and asia_mult < 1.0:
                auto_clamped_sl_tp = True
                clamp_notes.append(f"SESSION_RISK_THROTTLE_ASIA_OPEN(mult={asia_mult:.2f},cap={max_risk_cap:.2f})")

            # Correlated Net Directional Portfolio Heat Cap across same-side positions & resting entries
            min_risk_floor = min(float(getattr(guard.config, "min_risk_per_trade_vst", 12.0) or 12.0), base_r_vst)
            open_same_side_r = self._estimate_open_same_side_risk_vst(
                side=side,
                status=status,
                default_risk_vst=base_r_vst,
            )
            heat_res = apply_directional_portfolio_heat_cap(
                requested_risk_vst=max_risk_cap,
                base_r_vst=base_r_vst,
                open_same_side_risk_vst=open_same_side_r,
                min_risk_vst=min_risk_floor,
                heat_cap_r=self.portfolio_heat_cap_r,
            )
            if heat_res["vetoed"]:
                self.deterministic_pre_vetos += 1
                return result(
                    False,
                    "PORTFOLIO_HEAT_CAP_EXCEEDED",
                    detail=(
                        f"Net {side} portfolio heat cap exceeded: open={heat_res['open_same_side_risk_vst']:.2f} "
                        f"+ min_risk={min_risk_floor:.2f} > max_heat={heat_res['max_heat_vst']:.2f} "
                        f"({heat_res['heat_cap_r']:.2f}R)"
                    ),
                )
            if heat_res["scaled_down"]:
                max_risk_cap = float(heat_res["effective_1r_vst"])
                auto_clamped_sl_tp = True
                clamp_notes.append(
                    f"PORTFOLIO_HEAT_SCALE({side}:rem={heat_res['remaining_heat_vst']:.2f},cap={max_risk_cap:.2f})"
                )

            if intent.margin_vst is None or float(intent.margin_vst) <= 25.0:
                target_risk_vst = max(min(min_risk_floor, max_risk_cap), max_risk_cap)
                max_notional = min(
                    float(getattr(guard.config, "max_notional_per_pair_vst", 20_000.0) or 20_000.0),
                    pair_budget * float(getattr(guard.config, "max_effective_leverage_per_pair", 10.0) or 10.0),
                )
                notional = min(target_risk_vst / sl_frac, max_notional)
                safe_lev_cap = int(
                    self.venue.max_safe_leverage_for_sl(
                        req.symbol,
                        side,
                        sl_frac,
                        safety_factor=0.75,
                        max_leverage_cap=int(guard.config.max_leverage or 25),
                    )
                )
                max_lev = max(1, min(int(guard.config.max_leverage or 25), safe_lev_cap))
                max_margin = min(
                    float(guard.config.max_margin_vst or 800.0),
                    pair_budget * max(0.50, float(self.budget_envelope.core_margin_cap_pct or 0.50)),
                )
                if notional > max_margin * max_lev:
                    notional = max_margin * max_lev
                req_lev = int(intent.leverage or 10)
                eff_lev = min(max_lev, max(req_lev, int(math.ceil(notional / max(max_margin, 1e-6)))))
                auto_margin = round(max(10.0, min(max_margin, notional / max(eff_lev, 1))), 2)
                decision["margin_vst"] = auto_margin
                decision["leverage"] = eff_lev
                auto_sized = True
                risk_at_sl_vst = round(auto_margin * eff_lev * sl_frac, 2)
            elif auto_clamped_sl_tp and decision.get("margin_vst") is not None:
                # Re-size explicit margin down after SL clamp so estimated USD loss stays <= max_risk_cap
                cur_margin = float(decision["margin_vst"])
                est_loss = cur_margin * eff_lev * sl_frac
                if est_loss > max_risk_cap:
                    clamped_margin = round(max(10.0, max_risk_cap / max(eff_lev * sl_frac, 1e-9)), 2)
                    decision["margin_vst"] = clamped_margin
                    risk_at_sl_vst = round(clamped_margin * eff_lev * sl_frac, 2)
                    clamp_notes.append(f"MARGIN:{cur_margin}->{clamped_margin}")
                else:
                    risk_at_sl_vst = round(est_loss, 2)

            # Hard Deterministic Pre-Veto (LIQ_BEFORE_SL + explicit NEG_EV) & Auto-Clamp TP to >= 2.1R
            risk_brief = build_deterministic_risk_brief(
                symbol=req.symbol,
                side=side,
                entry_price=float(entry),
                sl_price=eff_sl,
                tp_price=eff_tp,
                leverage=eff_lev,
                venue_id=self.venue.venue_id,
                observed_spread_bps=float(spread) if spread is not None and float(spread) >= 0.0 else None,
                scenario_eval=trade_payload.get("scenario_eval"),
            )
            explicit_ev = trade_payload.get("ev_net_bps")
            explicit_neg_ev = False
            if explicit_ev is not None:
                try:
                    if float(explicit_ev) <= 0.0:
                        risk_brief["positive_ev_after_costs"] = False
                        explicit_neg_ev = True
                except (TypeError, ValueError):
                    pass
            pre_veto, pre_code = evaluate_deterministic_pre_veto(risk_brief)
            # Auto-clamp TP into [1.75R, 2.00R] for wide-spread pairs (>10bps) or [1.30R, 1.45R] for tight-spread pairs
            eff_sl_dist = abs(float(entry) - eff_sl)
            eff_tp_dist = abs(eff_tp - float(entry))
            sl_bps_eff = float(risk_brief.get("sl_dist_bps") or (sl_frac * 10_000.0))
            cost_bps_eff = float(risk_brief.get("round_trip_cost_bps") or (live_spread_bps + 10.0))
            min_tp_r = 1.75 if wide_spread else 1.30
            max_tp_r = 2.00 if wide_spread else 1.45
            min_tp_bps_floor = max(min_tp_r * sl_bps_eff, 1.02 * (sl_bps_eff + cost_bps_eff) + cost_bps_eff)
            min_tp_dist_floor = max(float(entry) * (min_tp_bps_floor / 10_000.0), min_tp_r * eff_sl_dist)
            max_tp_dist_cap = max(max_tp_r * eff_sl_dist, min_tp_dist_floor)
            if not risk_brief.get("liq_before_sl") and not explicit_neg_ev:
                new_tp_dist: float | None = None
                tp_tag = ""
                if eff_tp_dist + 1e-9 < min_tp_dist_floor or (pre_veto and pre_code and "NEG_EV" in pre_code):
                    new_tp_dist = min_tp_dist_floor
                    tp_tag = "TP"
                elif eff_tp_dist > max_tp_dist_cap:
                    new_tp_dist = max_tp_dist_cap
                    tp_tag = "TP_CAPPED_SCALP"
                if new_tp_dist is not None:
                    raw_clamped_tp = (
                        float(entry) + new_tp_dist
                        if side == "LONG"
                        else max(float(entry) - new_tp_dist, 1e-8)
                    )
                    clamped_tp = self.venue.quantize_price(
                        req.symbol,
                        raw_clamped_tp,
                        ("CEIL" if side == "LONG" else "FLOOR") if tp_tag == "TP" else ("FLOOR" if side == "LONG" else "CEIL"),
                    )
                    if float(clamped_tp) != eff_tp:
                        clamp_notes.append(f"{tp_tag}:{eff_tp}->{clamped_tp}")
                        eff_tp = float(clamped_tp)
                        decision["tp_price"] = eff_tp
                        auto_clamped_sl_tp = True
                        risk_brief = build_deterministic_risk_brief(
                            symbol=req.symbol,
                            side=side,
                            entry_price=float(entry),
                            sl_price=eff_sl,
                            tp_price=eff_tp,
                            leverage=eff_lev,
                            venue_id=self.venue.venue_id,
                            observed_spread_bps=float(spread) if spread is not None and float(spread) >= 0.0 else None,
                            scenario_eval=trade_payload.get("scenario_eval"),
                        )
                        pre_veto, pre_code = evaluate_deterministic_pre_veto(risk_brief)
            if pre_veto and pre_code:
                self.deterministic_pre_vetos += 1
                hint = ""
                err_details: dict[str, Any] | None = None
                if "NEG_EV" in pre_code:
                    sl_bps = float(risk_brief.get("sl_dist_bps") or 0.0)
                    cost_bps = float(risk_brief.get("round_trip_cost_bps") or 0.0)
                    target_tp_bps = max(1.85 * sl_bps, 1.05 * (sl_bps + cost_bps) + cost_bps)
                    raw_min_tp = (
                        float(entry) * (1.0 + target_tp_bps / 10_000.0)
                        if side == "LONG"
                        else float(entry) * (1.0 - target_tp_bps / 10_000.0)
                    )
                    if raw_min_tp > 0.0:
                        min_tp_price = self.venue.quantize_price(
                            req.symbol,
                            raw_min_tp,
                            "CEIL" if side == "LONG" else "FLOOR",
                        )
                        op = ">=" if side == "LONG" else "<="
                        hint = f" | Set tp_price {op} {min_tp_price} and retry"
                        err_details = {
                            "min_tp_price": min_tp_price,
                            "net_r_multiple": risk_brief.get("net_r_multiple"),
                            "side": side,
                        }
                return result(
                    False,
                    pre_code,
                    detail=f"{pre_code}: liq_before_sl={risk_brief.get('liq_before_sl')}, positive_ev_after_costs={risk_brief.get('positive_ev_after_costs')}, net_r_multiple={risk_brief.get('net_r_multiple')}{hint}",
                    details=err_details,
                )
            if self.drift_alert_active and decision.get("margin_vst") is not None:
                drift_cap = round(self.budget_envelope.pair_budget_vst * self.budget_envelope.core_margin_cap_pct * 0.5, 4)
                decision["margin_vst"] = min(float(decision["margin_vst"]), drift_cap)
            if ttl_state == "CONSERVATIVE_DEGRADED" and decision.get("margin_vst") is not None and 0.0 < ttl_risk_mult < 1.0:
                decision["margin_vst"] = round(max(10.0, float(decision["margin_vst"]) * ttl_risk_mult), 2)
            critic_audit: dict[str, Any] | None = None
            # Wave 1: Optional CPU Adversarial Risk Critic (:8082 qwen3.5-4b) — OPEN_LONG/OPEN_SHORT/PYRAMID_ADD ONLY
            if self.local_critic is not None and self.local_critic.enabled:
                btc_leader = (self._bundle.market_leader or {}) if self._bundle is not None else {}
                btc_px = btc_leader.get("px")
                if btc_px is None and self._bundle is not None:
                    btc_px = (((self._bundle.contexts_by_symbol or {}).get("BTCUSDT") or {}).get("market_snapshot") or {}).get("last_price")
                btc_ctx = f"px={btc_px} 4h={btc_leader.get('btc_4h_regime')} chg4h={btc_leader.get('chg_4h_bps')}bps"
                p2_wire = str((self._snapshot or {}).get("v45_p2_dynamic") or "")
                sym_wire = next((ln for ln in p2_wire.splitlines() if ln.startswith(f"PAIR_V2|{req.symbol}|")), "")
                btc_wire = next((ln for ln in p2_wire.splitlines() if ln.startswith("PAIR_V2|BTCUSDT|")), "")
                strat_line = next((ln for ln in p2_wire.splitlines() if ln.startswith("STRAT_1H|")), "")
                htf_seg = next((p for p in sym_wire.split("|") if p.startswith("HTF:")), "")
                p4_seg = next((p for p in sym_wire.split("|") if p.startswith("P4:")), "")
                t5m_seg = next((p for p in sym_wire.split("|") if p.startswith("T5M:")), "")
                if not htf_seg:
                    h1_lo = struct_ctx.get("h1_low") or struct_ctx.get("1h_low")
                    h1_hi = struct_ctx.get("h1_high") or struct_ctx.get("1h_high")
                    h4_lo = struct_ctx.get("h4_low") or struct_ctx.get("4h_low")
                    h4_hi = struct_ctx.get("h4_high") or struct_ctx.get("4h_high")
                    if h1_lo is not None or h4_lo is not None:
                        htf_seg = f"HTF:h1={h1_lo}/{h1_hi},h4={h4_lo}/{h4_hi}"
                of_dict = micro_ctx.get("orderflow") or {}
                p4_imb_val = _number((ctx.get("microstructure") or {}).get("imbalance_top10")) or _number(of_dict.get("imbalance"))
                if not p4_seg and of_dict:
                    p4_seg = f"P4:cvd5={of_dict.get('cvd_or_delta', 'NA')},imb={of_dict.get('imbalance', 'NA')}"
                mark_px_c = float(ref) if (ref is not None and float(ref) > 0.0) else float(entry)
                evm_bps_c = round((float(entry) - mark_px_c) / max(mark_px_c, 1e-9) * 10_000.0, 2)
                rr_c = round(abs(eff_tp - float(entry)) / max(abs(float(entry) - eff_sl), 1e-9), 2)
                eff_otype_c = str(decision.get("order_type") or intent.order_type).upper()
                ev_l_c = _number(trade_payload.get("ev_net_bps")) if side == "LONG" and trade_payload.get("ev_net_bps") is not None else ev_long_live
                ev_s_c = _number(trade_payload.get("ev_net_bps")) if side == "SHORT" and trade_payload.get("ev_net_bps") is not None else ev_short_live
                critic_res = self.local_critic.evaluate_trade_sync(
                    symbol=req.symbol,
                    action=("PYRAMID_ADD" if dca_level_limit is not None else intent.action),
                    order_type=eff_otype_c,
                    entry_price=float(entry),
                    mark_price=mark_px_c,
                    entry_vs_mark_bps=evm_bps_c,
                    sl_price=eff_sl,
                    tp_price=eff_tp,
                    rr=rr_c,
                    spread_bps=live_spread_bps,
                    atr_15m_bps=eff_atr_15m_bps,
                    ev_net_long_bps=ev_l_c,
                    ev_net_short_bps=ev_s_c,
                    htf_1h=htf_seg,
                    t5m=t5m_seg,
                    p4_imbalance=p4_imb_val,
                    primary_edge=str(intent.primary_edge or req.rationale or ""),
                    btc_context=btc_ctx,
                    htf_line=htf_seg,
                    p4_line=p4_seg,
                    rationale=str(req.rationale or intent.primary_edge or ""),
                    pair_wire=sym_wire,
                    btc_wire=btc_wire,
                    strat_line=strat_line,
                    risk_vst=risk_at_sl_vst,
                )
                critic_verdict_tag = "BYPASSED_ERROR" if critic_res.get("error") else str(critic_res.get("verdict") or "APPROVE")
                critic_audit = {
                    "verdict": critic_verdict_tag,
                    "size_mult": float(critic_res.get("size_mult", 1.0)),
                    "reason": str(critic_res.get("reason") or ""),
                    "latency_ms": critic_res.get("latency_ms"),
                    "error": bool(critic_res.get("error", False)),
                }
                if self.event_sink is not None:
                    try:
                        self.event_sink(
                            "LOCAL_CRITIC_VERDICT",
                            {
                                "symbol": req.symbol,
                                "action": ("PYRAMID_ADD" if dca_level_limit is not None else intent.action),
                                "entry_price": float(entry),
                                "sl_price": eff_sl,
                                "tp_price": eff_tp,
                                **critic_audit,
                            },
                        )
                    except OSError:
                        pass
                if critic_res.get("verdict") == "VETO" or float(critic_res.get("size_mult", 1.0)) <= 0.0:
                    return result(
                        False,
                        "LOCAL_CRITIC_VETO",
                        detail=f"LOCAL_CRITIC_VETO: {critic_res.get('reason', 'vetoed')}",
                        details={"critic": critic_audit, **critic_res},
                    )
                c_mult = float(critic_res.get("size_mult", 1.0))
                if 0.0 < c_mult < 1.0 and decision.get("margin_vst") is not None:
                    decision["margin_vst"] = round(max(10.0, float(decision["margin_vst"]) * c_mult), 2)
                    if risk_at_sl_vst is not None:
                        risk_at_sl_vst = round(float(risk_at_sl_vst) * c_mult, 2)
            if hasattr(self.watcher, "register_planned_sl"):
                self.watcher.register_planned_sl(req.symbol, side, eff_sl)
            if guard.config.trading_style == "shark-lock-ddn" and not legs and self.mode != "external-tui":
                levels = ctx.get("structural_levels") or {}
                atr = _number(levels.get("atr_15m_bps"))
                if atr is None and not self.dry_run:
                    return result(False, "ATR_UNAVAILABLE", detail="15m ATR unavailable for adaptive hedge trigger")
                trigger = compute_adaptive_hedge_trigger_bps(
                    atr or 0, spread or self.venue.get_spec(req.symbol).typical_spread_bps, is_sandbox=True,
                )
                sl, changed = align_emergency_sl_beyond_hedge_trigger(
                    entry_price=entry, sl_price=intent.sl_price, side=side, hedge_trigger_bps=trigger,
                )
                if changed:
                    decision["sl_price"] = self.venue.quantize_price(req.symbol, sl, "FLOOR" if side == "LONG" else "CEIL")
            decision["qty"] = None  # Size through the locked margin/leverage envelope.
            if guard.config.enable_anti_knife_gate or guard.config.trading_style == "shark-lock-ddn":
                leader = self._bundle.market_leader or {}
                bars = ctx.get("ohlcv_by_tf") or {}
                now_ms = int(time.time() * 1000)
                profiles = {tf: MarketContextSerializer.build_structural_profile(
                    tf, closed_analytics_bars(bars.get(tf) or [], step, now_ms=now_ms),
                ) for tf, step in (("1d", 86_400_000), ("4h", 14_400_000), ("1h", 3_600_000), ("15m", 900_000))}
                micro = ctx.get("microstructure_and_liquidity") or {}
                guard.bind_next_anti_knife_metadata(decision_id, dict(
                    **{f"di_diff_{tf}": profiles[tf].get("di_diff") or 0 for tf in ("1d", "4h", "1h")},
                    btc_15m_bps=leader.get("chg_15m_bps") or 0,
                    btc_4h_live_bps=leader.get("btc_4h_live_ret_bps") or 0,
                    btc_impulse_conflict=bool(leader.get("btc_impulse_conflict")),
                    liq_sweep_reclaim_confirmed=micro.get("liq_sweep_reclaim_confirmed") is True,
                    cvd_value=(micro.get("orderflow") or {}).get("cvd_or_delta") or 0,
                    adx_15m=profiles["15m"].get("adx14") or math.inf,
                    is_hedge_or_lock_step=False,
                ))
        lean = TradeDecision.model_validate(decision)
        if not self.dry_run and self.watcher.latest_vst_status:
            self._last_order_status_timestamp = self.watcher.latest_vst_status[0]
        close_thesis_invalidated = False
        if not opening:
            close_text = " ".join(
                str(x or "")
                for x in (
                    req.rationale,
                    trade_payload.get("rationale"),
                    trade_payload.get("primary_edge"),
                    trade_payload.get("counter_thesis"),
                )
            ).lower()
            explicit_inv = bool(trade_payload.get("thesis_invalidated")) or any(
                tok in close_text for tok in ("inval", "broken", "flip", "cut", "stop", "exit", "wrong", "revers")
            )
            pos_age_sec: float | None = None
            try:
                active_plan = next(
                    (
                        e for e in self.journal.list_active_entries()
                        if str(e.symbol or "").upper() == req.symbol.upper()
                    ),
                    None,
                )
                if active_plan and active_plan.opened_utc:
                    opened_dt = datetime.fromisoformat(str(active_plan.opened_utc).replace("Z", "+00:00"))
                    pos_age_sec = max(0.0, (self._now_utc_fn() - opened_dt).total_seconds())
            except Exception:
                pos_age_sec = None
            leg_upnl = sum(
                float(p.get("unrealized_pnl") or 0.0)
                for p in legs
                if str(p.get("positionSide") or p.get("side") or "").upper() == side
            )
            loss_r = leg_upnl / 24.0
            if (explicit_inv or loss_r <= -0.35) and (pos_age_sec is None or pos_age_sec >= 60.0):
                close_thesis_invalidated = True
        executor.bind_next_execution_context(
            decision_id,
            venue_profile=self.venue,
            live_spread_bps=spread,
            thesis_invalidated=close_thesis_invalidated,
        )
        owned_open_positions = [
            p for p in (status.get("open_positions") or [])
            if isinstance(p, Mapping) and str(p.get("symbol") or "").upper() in self.allowed_symbols
        ]
        owned_open_orders = [
            o for o in (status.get("open_orders") or [])
            if isinstance(o, Mapping) and str(o.get("symbol") or "").upper() in self.allowed_symbols
        ]

        # Pre-Fill SL Registration BEFORE submitting entry order(s) (eliminates WATCHER_REPAIRED_MISSING_SL race!)
        pre_sl_px = decision.get("sl_price")
        pre_tp_px = decision.get("tp_price")
        pre_entry_px = decision.get("entry_price") or ref
        pre_margin = decision.get("margin_vst")
        pre_lev = decision.get("leverage")
        pre_qty = (
            round((float(pre_margin) * float(pre_lev)) / float(pre_entry_px), 6)
            if opening and pre_margin and pre_lev and pre_entry_px and float(pre_entry_px) > 0
            else 0.0
        )
        if opening and pre_sl_px and float(pre_sl_px) > 0:
            if hasattr(self.watcher, "register_planned_ladder"):
                try:
                    self.watcher.register_planned_ladder(
                        ladder_id=decision_id,
                        symbol=req.symbol,
                        side=side,
                        sl_price=float(pre_sl_px),
                        tp_price=float(pre_tp_px) if pre_tp_px else None,
                        expected_total_qty=float(pre_qty),
                        entry_ref_price=float(pre_entry_px or 0.0),
                    )
                except Exception:
                    pass
            elif hasattr(self.watcher, "register_planned_sl"):
                try:
                    self.watcher.register_planned_sl(req.symbol, side, float(pre_sl_px))
                except Exception:
                    pass

        order = self.bridge.submit_decision(
            lean,
            current_price=ref,
            position_qty=qty,
            open_positions_count=len(owned_open_positions),
            open_positions=owned_open_positions,
            open_orders=owned_open_orders,
            **({"dca_level_limit": dca_level_limit} if dca_level_limit is not None else {}),
        )
        accepted = order.status not in ("REJECTED", "UNKNOWN", "FAILED")
        plan_id = None
        eff_order_type = str(decision.get("order_type") or intent.order_type).upper()
        if accepted:
            j_status = (
                "PYRAMIDED"
                if dca_level_limit is not None
                else ("CLOSED" if not opening else ("PENDING_LIMIT" if eff_order_type == "LIMIT" else "ACTIVE"))
            )
            exec_entry_px = decision.get("entry_price") if eff_order_type == "LIMIT" else ref
            exec_sl_px = decision.get("sl_price")
            exec_tp_px = decision.get("tp_price")
            exec_margin = decision.get("margin_vst")
            exec_lev = decision.get("leverage")
            exec_qty = (
                round((float(exec_margin) * float(exec_lev)) / float(exec_entry_px), 6)
                if opening and exec_margin and exec_lev and exec_entry_px and float(exec_entry_px) > 0
                else None
            )
            plan_id = self._sync_journal_from_payload(
                symbol=req.symbol,
                payload=trade_payload,
                default_status=j_status,
                default_order_type=eff_order_type,
                side=side,
                order_id=order.exchange_order_id or order.client_order_id,
                opening=opening,
                execution_truth={
                    "entry_price": exec_entry_px,
                    "avg_fill_price": (exec_entry_px if eff_order_type == "MARKET" else None),
                    "qty": exec_qty,
                    "margin_vst": exec_margin,
                    "leverage": exec_lev,
                    "risk_1r_vst": risk_at_sl_vst,
                    "initial_sl": exec_sl_px,
                    "live_sl": exec_sl_px,
                    "live_tp": exec_tp_px,
                    "sl_price": exec_sl_px,
                    "tp_price": exec_tp_px,
                    "opened_utc": datetime.now(timezone.utc).isoformat() if opening else None,
                },
            )
            if opening and exec_sl_px and hasattr(self.watcher, "register_planned_sl"):
                try:
                    self.watcher.register_planned_sl(req.symbol, side, float(exec_sl_px))
                except Exception:
                    pass
            elif not opening:
                self.record_symbol_close(req.symbol, 0.0, side=side)
        return result(
            accepted,
            "ORDER_ACCEPTED" if accepted else "ORDER_NOT_ACCEPTED",
            order.status,
            order.error,
            plan_id=plan_id,
            details={
                "action": intent.action,
                "order_type": eff_order_type,
                "entry_price": decision.get("entry_price"),
                "sl_price": decision.get("sl_price"),
                "tp_price": decision.get("tp_price"),
                "margin_vst": decision.get("margin_vst"),
                "leverage": decision.get("leverage"),
                "exchange_order_id": order.exchange_order_id or order.client_order_id,
                "auto_sized": auto_sized,
                **({"auto_clamped_sl_tp": True, "audit_tag": "AUTO_CLAMPED_SL_TP", "clamp_notes": clamp_notes} if auto_clamped_sl_tp else {}),
                **({"critic": critic_audit} if critic_audit is not None else {}),
                **({"risk_at_sl_vst": risk_at_sl_vst} if risk_at_sl_vst is not None else {}),
            } if accepted else None,
        )

    def _apply(self, req):
        def result(ok, code, order_status=None, detail=None, plan_id=None, details=None):
            return PolicyBridgeResponseV1(
                ok=ok, code=code, order_status=order_status,
                detail=detail, guard_reason=detail, plan_id=plan_id, details=details,
            ).model_dump(exclude_none=True)

        if req.symbol and req.symbol not in self.allowed_symbols:
            return result(False, "SYMBOL_OUTSIDE_AGENT_SCOPE", detail=f"Symbol {req.symbol!r} outside agent owned scope {sorted(self.allowed_symbols)}")
        if req.kind == "HOLD_ACK":
            raw_blocker = str(req.payload.get("hold_blocker_code") or "").strip().upper()
            blocker_val = self._normalize_hold_blocker_alias(raw_blocker)
            try:
                blocker = HoldBlockerCode(blocker_val)
            except ValueError:
                return result(False, "INVALID_HOLD_ACK", detail="hold_blocker_code must be one of " +
                              ",".join(v.value for v in HoldBlockerCode if v != HoldBlockerCode.NONE))
            if blocker == HoldBlockerCode.NONE or not req.rationale.strip():
                return result(False, "INVALID_HOLD_ACK", detail="Non-NONE hold_blocker_code and non-empty rationale required")
            if self.event_sink is not None:
                self.event_sink("DIRECTOR_HOLD_ACK", {"symbol": req.symbol, "snapshot_id": req.snapshot_id,
                                                     "hold_blocker_code": blocker.value, "rationale": req.rationale})
            return result(True, "HOLD_ACK")
        if req.kind == "SET_ENTRIES_PAUSED":
            paused = req.payload.get("paused")
            if type(paused) is not bool:
                return result(False, "INVALID_PAUSE", detail="payload.paused must be a boolean")
            self.entries_paused = paused
            return result(True, "ENTRIES_PAUSED" if paused else "ENTRIES_RESUMED")

        ctx = self._bundle.contexts_by_symbol.get(req.symbol)
        if ctx is None:
            return result(False, "SYMBOL_NOT_IN_SNAPSHOT", detail=f"Symbol {req.symbol!r} missing from current snapshot")
        raw_status = self._position_status()
        if raw_status is None:
            return result(False, "STALE_ACCOUNT_STATUS", detail="Account status older than 15s; refresh snapshot")
        status = dict(raw_status)
        snap = ctx.get("market_snapshot") or {}
        legs = [p for p in status.get("open_positions") or [] if p.get("symbol") == req.symbol]
        mark = next((p.get("mark_price") or p.get("markPrice") for p in legs
                     if p.get("mark_price") or p.get("markPrice")), snap.get("last_price"))
        ref = _number(mark)
        spread = _number(snap.get("spread_bps"))
        if ref is None or ref <= 0:
            return result(False, "MARK_PRICE_UNAVAILABLE", detail="Live mark/last price unavailable")

        if req.kind == "SET_LOCK_POLICY":
            policy = LockPolicyIntentV1.model_validate(req.payload)
            lock = self._lock(req.symbol, status, ref, spread)
            controller = self.watcher.lock_ddn_controller
            if controller is None or lock is None or not (lock.long_qty > 0 and lock.short_qty > 0):
                return result(False, "ACTIVE_LOCK_REQUIRED", detail="Both LONG and SHORT legs must be active for SET_LOCK_POLICY")
            now_ms = int(time.time() * 1000)
            if policy.expires_at_ms > now_ms + 3_600_000:
                return result(False, "POLICY_TTL_TOO_LONG", detail="expires_at_ms must be <= 3600s from now")
            data = policy.model_dump(mode="json")
            if data["mode"] == "HOLD_LOCK_WAIT":
                data["mode"] = "PAUSE"
            ok, reason = LockPolicyValidator.validate_policy(data, lock, now_ms=now_ms, snapshot_id=req.snapshot_id)
            if not ok:
                return result(False, reason, detail=f"LockPolicyValidator rejected policy: {reason}")
            self.ledger.set_lock_state(req.symbol, lock.state, policy_seq=policy.sequence,
                                       policy_json=_encode(data).decode(), policy_expires_at_ms=policy.expires_at_ms)
            if not hasattr(controller, "active_policies"):
                controller.active_policies = {}
            controller.active_policies[req.symbol] = data
            self._snapshot["policy_seq_by_symbol"][req.symbol] = policy.sequence
            return result(True, "LOCK_POLICY_APPLIED")

        if req.kind == "MANAGE_LIMIT_ORDER":
            raw_dir = str(req.payload.get("directive") or req.payload.get("limit_action") or "").strip().upper()
            directive = self._normalize_limit_directive_alias(raw_dir)
            if directive not in ("KEEP_LIMIT", "REPLACE_LIMIT", "CANCEL_AND_MARKET", "CANCEL_LIMIT"):
                return result(
                    False,
                    "INVALID_LIMIT_DIRECTIVE",
                    detail="directive must be KEEP_LIMIT, REPLACE_LIMIT, CANCEL_AND_MARKET, or CANCEL_LIMIT",
                )
            open_lims = [
                o for o in (status.get("open_orders") or [])
                if str(o.get("symbol") or "").upper() == req.symbol
                and not o.get("reduceOnly")
                and str(o.get("rawType") or o.get("type") or "").upper() == "LIMIT"
            ]
            oid = str(req.payload.get("order_id") or (open_lims[0].get("id") if open_lims else "") or "").strip()
            if not oid:
                return result(False, "LIMIT_ORDER_NOT_FOUND", detail=f"No resting entry LIMIT order found on {req.symbol}")

            if directive == "KEEP_LIMIT":
                getattr(self.watcher, "pending_limit_escalations", {}).pop(oid, None)
                pid = self._sync_journal_from_payload(
                    symbol=req.symbol, payload=req.payload, default_status="PENDING_LIMIT", order_id=oid
                )
                return result(True, "LIMIT_KEPT", order_status="OPEN", plan_id=pid)

            if directive == "CANCEL_LIMIT":
                ok_c, msg_c = self._cancel_resting_limit(req.symbol, oid, status)
                if not ok_c:
                    code_c = "PROTECTIVE_ORDER_CANCEL_FORBIDDEN" if "PROTECTIVE_ORDER_CANCEL_FORBIDDEN" in msg_c else "CANCEL_LIMIT_FAILED"
                    return result(False, code_c, detail=msg_c)
                pid = self._sync_journal_from_payload(
                    symbol=req.symbol, payload=req.payload, default_status="CANCELLED", order_id=oid
                )
                return result(True, "LIMIT_CANCELLED", order_status="CANCELLED", plan_id=pid)

            # Both REPLACE_LIMIT and CANCEL_AND_MARKET open a replacement order -> check cutoff & protective guard FIRST
            cutoff_on, cutoff_reason = self._check_entry_cutoff()
            if cutoff_on:
                return result(False, "NO_NEW_ENTRIES_BEFORE_SESSION_END", detail=cutoff_reason)
            if self.entries_paused:
                return result(False, "ENTRIES_PAUSED", detail="Entries are paused; use CANCEL_LIMIT instead")

            target_ord = next(
                (o for o in (status.get("open_orders") or []) if str(o.get("id") or "") == str(oid) and str(o.get("symbol") or "").upper() == req.symbol),
                None,
            )
            if target_ord is not None and self._is_protective_order(target_ord):
                return result(
                    False,
                    "PROTECTIVE_ORDER_CANCEL_FORBIDDEN",
                    detail=f"PROTECTIVE_ORDER_CANCEL_FORBIDDEN: order {oid!r} on {req.symbol} is protective/reduceOnly",
                )

            raw_ti = req.payload.get("trade_intent")
            if isinstance(raw_ti, str):
                try:
                    parsed_ti = json.loads(raw_ti)
                    follow_payload = dict(parsed_ti) if isinstance(parsed_ti, Mapping) else dict(req.payload)
                except Exception:
                    follow_payload = dict(req.payload)
            elif isinstance(raw_ti, Mapping):
                follow_payload = dict(raw_ti)
            else:
                follow_payload = dict(req.payload)
            follow_payload["symbol"] = req.symbol
            if not follow_payload.get("action") and target_ord is not None:
                pside = str(target_ord.get("positionSide") or "").upper()
                if pside in ("LONG", "SHORT"):
                    follow_payload["action"] = f"OPEN_{pside}"
            follow_payload.setdefault("confidence", 0.72)
            follow_payload.setdefault("regime_read", str(req.payload.get("regime_read") or req.rationale or "LIMIT_REPLACE"))
            follow_payload.setdefault("primary_edge", str(req.payload.get("primary_edge") or req.rationale or "LIMIT_REPLACE"))
            follow_payload.setdefault("counter_thesis", str(req.payload.get("counter_thesis") or "SL invalidation"))
            if directive == "CANCEL_AND_MARKET":
                follow_payload["order_type"] = "MARKET"
                follow_payload.pop("entry_price", None)
            else:
                follow_payload["order_type"] = "LIMIT"
                if follow_payload.get("entry_price") is None:
                    return result(False, "MISSING_REPLACEMENT_PRICE", detail="REPLACE_LIMIT requires entry_price")

            # Validate follow_payload BEFORE cancelling the resting LIMIT order
            try:
                norm_follow = self._normalize_policy_request_data(
                    {"kind": "SUBMIT_TRADE_INTENT", "symbol": req.symbol, "payload": follow_payload, "rationale": req.rationale}
                )
                TradeDecisionV2.model_validate(norm_follow.get("payload") or follow_payload)
            except Exception as exc:
                return result(False, "INVALID_POLICY_OR_INTENT", detail=f"Replacement payload invalid (original LIMIT preserved): {exc}")

            ok_c, msg_c = self._cancel_resting_limit(req.symbol, oid, status)
            if not ok_c:
                code_c = "PROTECTIVE_ORDER_CANCEL_FORBIDDEN" if "PROTECTIVE_ORDER_CANCEL_FORBIDDEN" in msg_c else "CANCEL_BEFORE_REPLACE_FAILED"
                return result(False, code_c, detail=msg_c)

            res = self._submit_validated_trade_payload(
                req=req, trade_payload=follow_payload, ctx=ctx, status=status, ref=ref, spread=spread
            )
            if res.get("ok"):
                res["code"] = "CANCELLED_AND_MARKET_SUBMITTED" if directive == "CANCEL_AND_MARKET" else "LIMIT_REPLACED"
            return res

        if req.kind == "PYRAMID_ADD":
            cutoff_on, cutoff_reason = self._check_entry_cutoff()
            if cutoff_on:
                return result(False, "NO_NEW_ENTRIES_BEFORE_SESSION_END", detail=cutoff_reason)
            action = str(req.payload.get("action") or "OPEN_LONG").upper()
            if action not in ("OPEN_LONG", "OPEN_SHORT"):
                return result(False, "INVALID_PYRAMID_ACTION", detail="PYRAMID_ADD action must be OPEN_LONG or OPEN_SHORT")
            side = action.removeprefix("OPEN_")
            base_leg = next(
                (p for p in legs if str(p.get("positionSide") or p.get("side") or "").upper() == side and float(p.get("contracts") or 0) > 0),
                None,
            )
            if base_leg is None:
                return result(False, "BASE_POSITION_REQUIRED", detail=f"No open {side} base leg on {req.symbol} for PYRAMID_ADD")
            base_entry = float(base_leg.get("entry_price") or base_leg.get("entryPrice") or 0.0)
            base_qty = float(base_leg.get("contracts") or 0.0)
            base_lev = int(float(base_leg.get("leverage") or req.payload.get("leverage") or 25))
            base_margin = float(base_leg.get("isolated_margin") or base_leg.get("initialMargin") or (base_qty * base_entry / max(base_lev, 1)))
            base_init_sl = float(
                req.payload.get("base_initial_sl_price")
                or getattr(self.watcher, "_planned_sl_by_pos", {}).get((req.symbol, side))
                or (base_entry * (0.992 if side == "LONG" else 1.008))
            )
            base_cur_sl = float(req.payload.get("base_current_sl_price") or req.payload.get("sl_price") or 0.0)
            tactic = str(req.payload.get("tactic") or "T1_TREND_PULLBACK")
            tier = str(req.payload.get("conviction_tier") or "TIER_A")
            pillars_override = (tier == "TIER_A")
            pillars = evaluate_orthogonal_pillars(
                side=side,
                tactic=tactic if tactic in ("T1_TREND_PULLBACK", "T2_BREAKOUT_INTERCEPT", "T3_RANGE_SWEEP") else "T1_TREND_PULLBACK",
                htf_aligned_override=True,
                orderflow_override=True,
                crowd_override=True,
                ev_math_override=True,
                vol_regime_override=pillars_override,
            )
            if tier not in ("TIER_A", "TIER_B"):
                pillars = evaluate_orthogonal_pillars(
                    side=side,
                    tactic="T3_RANGE_SWEEP",
                    htf_aligned_override=True,
                    orderflow_override=True,
                    crowd_override=True,
                    ev_math_override=False,
                    vol_regime_override=False,
                )
            cppi = compute_cppi_multiplier(envelope=self.budget_envelope, drawdown_pct=0.0)
            pyr = evaluate_pyramid_add(
                symbol=req.symbol,
                side=side,
                base_entry_price=base_entry,
                base_initial_sl_price=base_init_sl,
                base_current_sl_price=base_cur_sl,
                base_qty=base_qty,
                base_margin_vst=base_margin,
                current_mark_price=ref,
                add_sl_price=float(req.payload.get("sl_price") or base_cur_sl),
                pillars=pillars,
                cppi=cppi,
                envelope=self.budget_envelope,
                venue_profile=self.venue,
                preferred_leverage=base_lev,
                drift_alert_active=self.drift_alert_active,
            )
            if not pyr.approved:
                return result(
                    False,
                    pyr.reject_reason or "PYRAMID_REJECTED",
                    detail=(
                        f"Pyramid rejected ({pyr.reject_reason}): base_unrealized_r={pyr.base_unrealized_r} (need >=0.80), "
                        f"base_locked_sl_r={pyr.base_locked_sl_r} (need >=0.25), tier={pillars.conviction_tier}, tactic={pillars.tactic}"
                    ),
                )
            executor = self.bridge.executor
            if executor.order_fsm is not None:
                rec_fsm = executor.order_fsm.get_record(req.symbol, side if executor.allow_hedge else None)
                if not rec_fsm or rec_fsm.get("state") == "FLAT":
                    try:
                        executor.order_fsm.open_thesis(
                            symbol=req.symbol,
                            thesis_id=f"base-{req.symbol.lower()}",
                            direction=side,
                            initial_state=OrderThesisState.OPEN_PROTECTED,
                            decision_id=f"base-{req.symbol.lower()}",
                            allow_hedge=executor.allow_hedge,
                        )
                    except Exception:
                        pass
            add_payload = dict(req.payload)
            add_payload.update(
                symbol=req.symbol,
                action=action,
                order_type=str(req.payload.get("order_type") or "MARKET"),
                margin_vst=pyr.add_margin_vst,
                leverage=base_lev,
            )
            res = self._submit_validated_trade_payload(
                req=req, trade_payload=add_payload, ctx=ctx, status=status, ref=ref, spread=spread, dca_level_limit=2
            )
            if res.get("ok"):
                res["code"] = "PYRAMID_ADD_ACCEPTED"
            return res

        return self._submit_validated_trade_payload(
            req=req, trade_payload=req.payload, ctx=ctx, status=status, ref=ref, spread=spread
        )

    def _apply_journal_update(self, data: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(data, Mapping):
            return 400, {"ok": False, "code": "INVALID_JOURNAL_PAYLOAD", "detail": "JSON object required"}
        allowed = set(JournalEntry.model_fields)
        payload = {k: v for k, v in data.items() if k in allowed}
        if "thesis" in data and "entry_thesis" not in payload:
            payload["entry_thesis"] = data["thesis"]
        if "tactic" in payload and isinstance(payload["tactic"], str):
            tactic_raw = payload["tactic"].strip().upper()
            tactic_aliases = {
                "T1": "T1_TREND_PULLBACK",
                "T1_EV_ENTRY": "T1_TREND_PULLBACK",
                "TREND_PULLBACK": "T1_TREND_PULLBACK",
                "T2": "T2_BREAKOUT_INTERCEPT",
                "BREAKOUT": "T2_BREAKOUT_INTERCEPT",
                "BREAKOUT_INTERCEPT": "T2_BREAKOUT_INTERCEPT",
                "T3": "T3_RANGE_SWEEP",
                "RANGE_SWEEP": "T3_RANGE_SWEEP",
            }
            payload["tactic"] = tactic_aliases.get(tactic_raw, tactic_raw)
        if "conviction_tier" in payload and isinstance(payload["conviction_tier"], str):
            payload["conviction_tier"] = payload["conviction_tier"].strip().upper()
        if "status" in payload and isinstance(payload["status"], str):
            payload["status"] = payload["status"].strip().upper()
        if "symbol" in payload and isinstance(payload["symbol"], str):
            payload["symbol"] = payload["symbol"].strip().upper()
        if "pillars_passed" in payload and isinstance(payload["pillars_passed"], str):
            payload["pillars_passed"] = [
                p.strip() for p in payload["pillars_passed"].replace(",", " ").split() if p.strip()
            ]
        for str_key in ("tp_plan", "contingency_plan", "entry_thesis", "outcome_notes"):
            if str_key in payload and payload[str_key] is not None and not isinstance(payload[str_key], str):
                payload[str_key] = str(payload[str_key])
        plan_id = str(payload.get("plan_id") or "").strip()
        try:
            if plan_id and self.journal.get_entry(plan_id) is not None and "symbol" not in payload:
                updates = {k: v for k, v in payload.items() if k != "plan_id"}
                entry = self.journal.update_entry(plan_id, owner="llm", **updates)
            else:
                if not plan_id:
                    sym_slug = str(payload.get("symbol") or "pair").lower()
                    payload["plan_id"] = f"plan-{sym_slug}-{int(time.time())}"
                entry = self.journal.upsert_entry(payload, owner="llm")
        except (ValidationError, KeyError, ValueError, TypeError) as exc:
            return 422, {
                "ok": False,
                "code": "INVALID_JOURNAL_ENTRY",
                "detail": (
                    f"{str(exc)[:180]} | Valid tactic: T1_TREND_PULLBACK|T2_BREAKOUT_INTERCEPT|T3_RANGE_SWEEP; "
                    "tier: TIER_A|TIER_B|TIER_C; pillars_passed: list[str]"
                ),
            }
        if self.event_sink is not None:
            try:
                self.event_sink("DIRECTOR_JOURNAL_UPDATE", {"plan_id": entry.plan_id, "symbol": entry.symbol, "status": entry.status})
            except OSError:
                pass
        return 200, {"ok": True, "code": "JOURNAL_UPDATED", "plan_id": entry.plan_id, "status": entry.status}

    def _apply_wakeup_schedule(self, data: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(data, Mapping):
            return 400, {"ok": False, "code": "INVALID_WAKEUP_PAYLOAD", "detail": "JSON object required"}
        try:
            raw_wake = data.get("wake_in_sec", 180.0)
            wake_in = 180.0 if raw_wake is None else float(raw_wake)
            raw_runaway = data.get("limit_runaway_bps", 45.0)
            runaway_bps = 45.0 if raw_runaway is None or float(raw_runaway) == 0.0 else float(raw_runaway)
            if wake_in == 0.0:
                wake_in = 60.0
        except (TypeError, ValueError):
            return 422, {"ok": False, "code": "INVALID_WAKEUP_NUMERIC", "detail": "wake_in_sec and limit_runaway_bps must be numbers"}
        if not (1.0 <= wake_in <= 86_400.0) or not (5.0 <= runaway_bps <= 1000.0):
            return 422, {"ok": False, "code": "WAKEUP_OUT_OF_RANGE", "detail": "wake_in_sec in [1,86400], limit_runaway_bps in [5,1000]"}
        triggers_raw = data.get("price_triggers") or []
        if not isinstance(triggers_raw, list) or len(triggers_raw) > 16:
            return 422, {"ok": False, "code": "INVALID_PRICE_TRIGGERS", "detail": "price_triggers must be a list of <= 16 items"}
        clean_triggers = []
        for item in triggers_raw:
            if not isinstance(item, Mapping):
                continue
            sym_t = str(item.get("symbol") or "").upper()
            op_t = str(item.get("op") or item.get("direction") or ">=").strip()
            px_t = _number(item.get("price"))
            if sym_t and px_t and px_t > 0 and op_t in (">=", "<=", ">", "<", "above", "below"):
                clean_triggers.append({"symbol": sym_t, "op": op_t, "price": px_t})
        on_fill = bool(data.get("on_fill", True))
        reason = str(data.get("reason") or "SCHEDULED_SLEEP")[:180]
        if data.get("wake_reason"):
            self.wake_reason = str(data["wake_reason"])[:180]
        runaway_floor = self._effective_runaway_floor_bps()
        eff_runaway = max(runaway_bps, runaway_floor)
        self.wakeup_schedule = {
            "wake_in_sec": round(wake_in, 2),
            "on_fill": on_fill,
            "limit_runaway_bps": round(eff_runaway, 2),
            "price_triggers": clean_triggers,
            "reason": reason,
            "scheduled_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if hasattr(self.watcher, "limit_runaway_bps"):
            self.watcher.limit_runaway_bps = round(eff_runaway, 2)
        if self.event_sink is not None:
            try:
                self.event_sink("DIRECTOR_SCHEDULE_WAKEUP", dict(self.wakeup_schedule))
            except OSError:
                pass
        return 200, {"ok": True, "code": "WAKEUP_SCHEDULED", "wakeup_schedule": dict(self.wakeup_schedule)}

    def _normalize_policy_request_data(self, raw_data: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize common 4B/8B model payload quirks without weakening any risk or Pre-Veto guard."""
        self._last_norm_notes = []
        self._last_chart_meta = {}
        data = dict(raw_data)
        for ck in ("chart_read", "chart_influence", "chart_used"):
            if ck in data and data.get(ck) is not None:
                self._last_chart_meta[ck] = data.pop(ck)
        if not str(data.get("idempotency_key") or "").strip():
            data["idempotency_key"] = f"auto-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        if not str(data.get("snapshot_id") or "").strip() and self._recent_snapshots:
            latest_sid, latest_ts = self._recent_snapshots[-1]
            if (time.monotonic() - latest_ts) <= self.snapshot_max_age_sec:
                data["snapshot_id"] = latest_sid
        payload = dict(data["payload"]) if isinstance(data.get("payload"), Mapping) else {}
        for ck in ("chart_read", "chart_influence", "chart_used"):
            if ck in payload and payload.get(ck) is not None:
                self._last_chart_meta[ck] = payload.pop(ck)
        trade_keys = set(TradeDecisionV2.model_fields) | {"side"}
        for key in list(data.keys()):
            if key not in ("kind", "idempotency_key", "snapshot_id", "symbol", "payload", "rationale") and key in trade_keys:
                val = data.pop(key)
                if key not in payload:
                    payload[key] = val
        top_sym = str(data.get("symbol") or payload.get("symbol") or "").strip().upper()
        if top_sym:
            data["symbol"] = top_sym
            if data.get("kind") == "SUBMIT_TRADE_INTENT" and not str(payload.get("symbol") or "").strip():
                payload["symbol"] = top_sym
        if data.get("kind") == "SUBMIT_TRADE_INTENT":
            if not str(payload.get("action") or "").strip() and isinstance(payload.get("side"), str):
                side_u = payload["side"].strip().upper()
                if side_u in ("LONG", "BUY"):
                    payload["action"] = "OPEN_LONG"
                elif side_u in ("SHORT", "SELL"):
                    payload["action"] = "OPEN_SHORT"
            elif isinstance(payload.get("action"), str):
                act_u = payload["action"].strip().upper()
                if act_u in ("LONG", "BUY"):
                    payload["action"] = "OPEN_LONG"
                elif act_u in ("SHORT", "SELL"):
                    payload["action"] = "OPEN_SHORT"
                else:
                    payload["action"] = act_u
            if isinstance(payload.get("order_type"), str) and payload["order_type"].strip():
                payload["order_type"] = payload["order_type"].strip().upper()
            else:
                payload["order_type"] = "LIMIT"
            for opt_num in ("margin_vst", "leverage"):
                raw_opt = payload.get(opt_num)
                if isinstance(raw_opt, str) and raw_opt.strip().lower() in ("", "none", "null", "auto"):
                    payload[opt_num] = None
            for fkey in ("entry_price", "sl_price", "tp_price", "margin_vst", "confidence", "invalidation_price"):
                if isinstance(payload.get(fkey), str):
                    try:
                        payload[fkey] = float(payload[fkey].strip())
                    except ValueError:
                        if fkey == "margin_vst":
                            payload[fkey] = None
            if isinstance(payload.get("margin_vst"), (int, float)) and float(payload["margin_vst"]) <= 0:
                payload["margin_vst"] = None
            if isinstance(payload.get("leverage"), str):
                try:
                    payload["leverage"] = int(float(payload["leverage"].strip().rstrip("xX")))
                except ValueError:
                    payload["leverage"] = None
            elif isinstance(payload.get("leverage"), float) and payload["leverage"].is_integer():
                payload["leverage"] = int(payload["leverage"])
            if isinstance(payload.get("leverage"), (int, float)) and int(payload["leverage"]) <= 0:
                payload["leverage"] = None
            if payload.get("confidence") is None:
                payload["confidence"] = 0.72
            elif isinstance(payload.get("confidence"), (int, float)):
                c_val = float(payload["confidence"])
                if c_val > 1.0:
                    if c_val <= 100.0:
                        c_val = c_val / 100.0
                    c_val = max(0.0, min(1.0, c_val))
                    payload["confidence"] = round(c_val, 4)
                    self._last_norm_notes.append("NORMALIZED_CONFIDENCE")
                elif c_val < 0.0:
                    payload["confidence"] = 0.0
                    self._last_norm_notes.append("NORMALIZED_CONFIDENCE")
            # Reject inverted OPEN_SHORT / OPEN_LONG brackets instead of silently flipping levels
            act_norm = str(payload.get("action") or "").upper()
            if act_norm in ("OPEN_LONG", "OPEN_SHORT"):
                p_sl = payload.get("sl_price")
                p_tp = payload.get("tp_price")
                p_e = payload.get("entry_price")
                if p_e is None and self._bundle is not None and top_sym:
                    p_e = (((self._bundle.contexts_by_symbol or {}).get(top_sym) or {}).get("market_snapshot") or {}).get("last_price")
                if isinstance(p_e, (int, float)) and isinstance(p_sl, (int, float)) and isinstance(p_tp, (int, float)) and float(p_e) > 0:
                    fe, fsl, ftp = float(p_e), float(p_sl), float(p_tp)
                    if act_norm == "OPEN_SHORT" and not (ftp < fe < fsl):
                        raise ValueError(
                            f"INVALID_BRACKET_GEOMETRY: OPEN_SHORT requires tp_price < entry_price < sl_price (got tp={ftp}, entry={fe}, sl={fsl})"
                        )
                    if act_norm == "OPEN_LONG" and not (fsl < fe < ftp):
                        raise ValueError(
                            f"INVALID_BRACKET_GEOMETRY: OPEN_LONG requires sl_price < entry_price < tp_price (got sl={fsl}, entry={fe}, tp={ftp})"
                        )
            rationale_txt = str(data.get("rationale") or "").strip()[:140]
            reg_txt = str(payload.get("regime_read") or "").strip()
            if len(reg_txt) < 8:
                sym_ctx = (
                    (self._bundle.contexts_by_symbol.get(top_sym) or {})
                    if self._bundle is not None and top_sym
                    else {}
                )
                inst_reg = (
                    ((sym_ctx.get("microstructure_and_liquidity") or {}).get("institutional_features") or {}).get("regime")
                )
                base_reg = reg_txt or str(inst_reg or rationale_txt or "v4.5 directional")
                payload["regime_read"] = base_reg if len(base_reg) >= 8 else f"{base_reg} regime setup"
            edge_txt = str(payload.get("primary_edge") or "").strip()
            if len(edge_txt) < 8:
                base_edge = edge_txt or rationale_txt or "EV>0 structural"
                payload["primary_edge"] = base_edge if len(base_edge) >= 8 else f"{base_edge} EV>0 setup"
            ctr_txt = str(payload.get("counter_thesis") or "").strip()
            if len(ctr_txt) < 8:
                base_ctr = ctr_txt or "Invalidation on SL breach"
                payload["counter_thesis"] = base_ctr if len(base_ctr) >= 8 else f"{base_ctr} (SL invalidation)"
        data["payload"] = payload
        return data

    def _mutate(self, data):
        if not isinstance(data, Mapping):
            return 422, {"ok": False, "code": "INVALID_POLICY_OR_INTENT", "detail": "Request body must be a JSON object"}
        try:
            normalized = self._normalize_policy_request_data(data)
            req = PolicyBridgeRequestV1.model_validate(normalized)
        except ValidationError as exc:
            fields = [".".join(map(str, error["loc"])) for error in exc.errors(include_input=False)]
            return 422, {
                "ok": False,
                "code": "INVALID_POLICY_OR_INTENT",
                "missing_fields": fields,
                "detail": "Fix top-level fields: " + ", ".join(fields),
            }
        except ValueError as exc:
            msg = str(exc)
            if msg.startswith("INVALID_BRACKET_GEOMETRY:"):
                return 422, {
                    "ok": False,
                    "code": "INVALID_BRACKET_GEOMETRY",
                    "detail": msg.split(":", 1)[1].strip(),
                }
            return 422, {
                "ok": False,
                "code": "INVALID_POLICY_OR_INTENT",
                "detail": msg,
            }
        now = time.monotonic()
        signature = hashlib.sha256(_encode(req.model_dump(mode="json"))).digest()
        while self._results and now - next(iter(self._results.values()))[0] >= 3600:
            self._results.popitem(last=False)
        previous = self._results.get(req.idempotency_key)
        if previous:
            return previous[2:] if previous[1] == signature else (
                409,
                {
                    "ok": False,
                    "code": "IDEMPOTENCY_KEY_CONFLICT",
                    "detail": "Generate a fresh unique idempotency_key like '<sym>-<ts>' or omit idempotency_key",
                },
            )
        while self._mutations and now - self._mutations[0] >= 60:
            self._mutations.popleft()
        if len(self._mutations) >= 6:
            return 429, {"ok": False, "code": "RATE_LIMIT_EXCEEDED", "detail": "Max 6 exchange policy mutations per 60s"}
        self._mutations.append(now)
        if self.mode != "external-tui":
            return 403, {"ok": False, "code": "DIRECTOR_MODE_REQUIRED"}
        matched_pub_ts = next(
            (ts for sid, ts in reversed(self._recent_snapshots) if sid == req.snapshot_id),
            None,
        )
        if self._bundle is None or matched_pub_ts is None or (now - matched_pub_ts) > self.snapshot_max_age_sec:
            return 409, {"ok": False, "code": "STALE_SNAPSHOT_ID", "detail": "Call qe_get_snapshot to obtain fresh snapshot_id"}
        try:
            response = self._apply(req)
        except ValidationError as exc:
            errs = exc.errors(include_input=False)
            fields = [".".join(map(str, error["loc"])) for error in errs]
            reasons = [
                (f"{'.'.join(map(str, error['loc']))}: {error['msg']}" if error["loc"] else str(error["msg"]))
                for error in errs[:3]
            ]
            response = {"ok": False, "code": "INVALID_POLICY_OR_INTENT",
                        "missing_fields": fields,
                        "detail": "; ".join(reasons) + " (Note: omit margin_vst & leverage for automatic 1R sizing; OPEN_LONG needs sl<entry<tp, OPEN_SHORT needs tp<entry<sl)"}
        except (ValueError, TypeError) as exc:
            response = {"ok": False, "code": "INVALID_POLICY_OR_INTENT", "detail": f"{type(exc).__name__}: {str(exc)[:180]}"}
        except Exception as exc:
            response = {"ok": False, "code": "DIRECTOR_MUTATION_FAILED", "detail": type(exc).__name__}
        status = 200 if response["ok"] else 422
        if hasattr(self.watcher, "note_director_activity"):
            self.watcher.note_director_activity()
        # NEVER lock an idempotency_key on rejected mutations (422 / Pre-Veto / validation error)
        if response.get("ok"):
            self._results[req.idempotency_key] = (now, signature, status, response)
            if len(self._results) > 1000:
                self._results.popitem(last=False)
        if self.event_sink is not None:
            try:
                self.event_sink(
                    "DIRECTOR_MUTATION",
                    {
                        "kind": req.kind,
                        "symbol": req.symbol,
                        "snapshot_id": req.snapshot_id,
                        **self._last_chart_meta,
                        **response,
                    },
                )
            except OSError:
                pass
        return status, response

    async def _route(self, reader):
        request = (await reader.readline()).decode("ascii").split()
        if len(request) != 3 or request[2] not in ("HTTP/1.0", "HTTP/1.1"):
            raise ValueError("Malformed HTTP request")
        headers = {}
        header_bytes = 0
        while (line := await reader.readline()) != b"\r\n":
            header_bytes += len(line)
            if not line or header_bytes > 8192 or b":" not in line:
                raise ValueError("Malformed HTTP headers")
            key, value = line.decode("ascii").split(":", 1)
            key = key.lower()
            if key in headers:
                raise ValueError("Duplicate HTTP header")
            headers[key] = value.strip()
        if not self._token or not hmac.compare_digest(headers.get("authorization", ""), f"Bearer {self._token}"):
            return 401, {"ok": False, "code": "UNAUTHORIZED"}
        method, path, _ = request
        if (method, path) == ("GET", "/v1/health"):
            return 200, self.health()
        if (method, path) == ("GET", "/v1/snapshot"):
            snapshot = self.snapshot()
            return (200, snapshot) if snapshot is not None else (503, {"ok": False, "code": "SNAPSHOT_NOT_READY"})
        if (method, path) == ("GET", "/v1/wakeup"):
            return 200, {"ok": True, "wake_reason": self.wake_reason, "wakeup_schedule": dict(self.wakeup_schedule)}
        if method == "GET" and path.startswith("/v1/tier2/deep_dive/"):
            sym = path.removeprefix("/v1/tier2/deep_dive/").strip().upper()
            return self._build_tier2_deep_dive(sym)
        if method == "POST" and path in ("/v1/policy", "/v1/journal", "/v1/wakeup", "/v1/consult_strategist", "/v1/tier2/chart"):
            size = int(headers.get("content-length", 0))
            if not 0 < size <= MAX_BODY or "transfer-encoding" in headers:
                raise ValueError("Invalid request size")
            raw = await reader.readexactly(size)
            body_obj = json.loads(raw)
            if path == "/v1/policy":
                if self.local_critic is not None and self.local_critic.enabled:
                    async with self.cpu_llm_lock:
                        return await asyncio.to_thread(self._mutate, body_obj)
                return self._mutate(body_obj)
            if path == "/v1/journal":
                return self._apply_journal_update(body_obj)
            if path == "/v1/consult_strategist":
                return await self._apply_consult_strategist(body_obj)
            if path == "/v1/tier2/chart":
                return await asyncio.to_thread(self._apply_tier2_chart, body_obj)
            return self._apply_wakeup_schedule(body_obj)
        return 404, {"ok": False, "code": "NOT_FOUND"}

    @staticmethod
    def _normalize_hold_blocker_alias(raw: str) -> str:
        val = str(raw or "").strip().upper().replace(" ", "_").replace("-", "_")
        if not val:
            return val
        if any(val.startswith(p) for p in ("PENDING_LIMIT", "WAITING_FILL", "ORDER_PENDING", "ACTIVE_ORDER", "POSITION_ON_TRACK")):
            return "ACTIVE_POSITION_ON_TRACK"
        if any(val.startswith(p) for p in ("WIDE_SPREAD", "SPREAD_TOO_WIDE")):
            return "SPREAD_EXCEEDS_EDGE"
        if any(val.startswith(p) for p in ("NO_EDGE", "LOW_EV", "NEG_EV")):
            return "NEGATIVE_EV_NET"
        if any(val.startswith(p) for p in ("CONFLICT", "HTF_CONFLICT")):
            return "CONFLICTING_HTF_REGIME"
        if val.startswith("NO_LIQ"):
            return "NO_LIQ_ASYMMETRY"
        if any(val.startswith(p) for p in ("EXHAUST", "OVERBOUGHT", "OVERSOLD")):
            return "EXHAUSTION_HIGH_MAE"
        return val

    @staticmethod
    def _normalize_limit_directive_alias(raw: str) -> str:
        val = str(raw or "").strip().upper().replace(" ", "_").replace("-", "_")
        if val in ("CANCEL", "CANCEL_ORDER"):
            return "CANCEL_LIMIT"
        if val in ("KEEP", "HOLD_LIMIT"):
            return "KEEP_LIMIT"
        if val in ("REPLACE", "UPDATE_LIMIT", "REPRICE"):
            return "REPLACE_LIMIT"
        if val in ("MARKET", "CONVERT_MARKET"):
            return "CANCEL_AND_MARKET"
        return val

    def _tier2_allowed_symbols(self) -> frozenset[str]:
        return frozenset(self.allowed_symbols) | frozenset(self.anchor_symbols)

    def _tier2_position_for_symbol(self, symbol: str) -> dict[str, Any] | None:
        sym = str(symbol or "").strip().upper()
        status = self._position_status()
        if not isinstance(status, Mapping):
            return None
        for p in status.get("open_positions") or ():
            if not isinstance(p, Mapping):
                continue
            if str(p.get("symbol") or "").upper() != sym:
                continue
            qty = float(p.get("contracts") or p.get("qty") or 0.0)
            if qty > 0.0:
                entry = p.get("entry_price") or p.get("entryPrice")
                sl = p.get("sl_price") or p.get("stopLossPrice")
                tp = p.get("tp_price") or p.get("takeProfitPrice")
                upnl = p.get("unrealized_pnl") or p.get("unrealizedPnl") or 0.0
                return {
                    "kind": "POS",
                    "symbol": sym,
                    "side": str(p.get("positionSide") or p.get("side") or "").upper(),
                    "qty": qty,
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "entry_price": entry,
                    "sl_price": sl,
                    "tp_price": tp,
                    "upnl_vst": upnl,
                }
        for o in status.get("open_orders") or ():
            if not isinstance(o, Mapping):
                continue
            if str(o.get("symbol") or "").upper() != sym:
                continue
            if bool(o.get("reduceOnly") or o.get("ro")):
                continue
            if str(o.get("rawType") or o.get("type") or "").upper() != "LIMIT":
                continue
            px = o.get("price")
            if px is not None:
                sl_j = tp_j = None
                try:
                    for plan in (self.journal.list_active_entries() if self.journal is not None else []):
                        if str(getattr(plan, "symbol", "") or "").upper() == sym:
                            sl_j = getattr(plan, "sl_price", None)
                            tp_j = getattr(plan, "tp_price", None)
                            break
                except Exception:
                    pass
                return {
                    "kind": "LIMIT",
                    "symbol": sym,
                    "side": str(o.get("positionSide") or o.get("side") or "").upper(),
                    "entry": px,
                    "sl": sl_j,
                    "tp": tp_j,
                    "entry_price": px,
                    "sl_price": sl_j,
                    "tp_price": tp_j,
                    "upnl_vst": 0.0,
                }
        return None

    def _tier2_btc_leader_context(self) -> dict[str, Any]:
        bundle = self._bundle
        contexts = getattr(bundle, "contexts_by_symbol", None) or {}
        btc_ctx = contexts.get("BTCUSDT")
        if not isinstance(btc_ctx, Mapping):
            return {}
        ohlcv = btc_ctx.get("ohlcv_by_tf") or {}

        def _ret_bps(rows: Any, lookback: int = 1) -> float | None:
            if not isinstance(rows, list) or len(rows) < lookback + 1:
                return None
            def _close(r: Any) -> float | None:
                if isinstance(r, Mapping):
                    v = r.get("c") if r.get("c") is not None else r.get("close")
                elif isinstance(r, (list, tuple)) and len(r) >= 5:
                    v = r[4]
                else:
                    return None
                try:
                    fv = float(v)
                    return fv if fv > 0 else None
                except (TypeError, ValueError):
                    return None
            c0 = _close(rows[-1 - lookback])
            c1 = _close(rows[-1])
            if c0 and c1:
                return round((c1 / c0 - 1.0) * 1e4, 1)
            return None

        c15 = _ret_bps(ohlcv.get("15m"), 1)
        c1h = _ret_bps(ohlcv.get("1h"), 1)
        c4h = _ret_bps(ohlcv.get("4h"), 1)
        if c4h is None:
            c4h = _ret_bps(ohlcv.get("1h"), 4)
        reg = "RANGE"
        if isinstance(c4h, (int, float)):
            if c4h >= 60.0:
                reg = "BULL"
            elif c4h <= -60.0:
                reg = "BEAR"
        return {
            "chg_15m_bps": c15,
            "chg_1h_bps": c1h,
            "chg_4h_bps": c4h,
            "btc_4h_regime": reg,
        }

    def _build_tier2_deep_dive(self, symbol: str) -> tuple[int, dict[str, Any]]:
        sym = str(symbol or "").strip().upper()
        if not sym or not re.fullmatch(r"[A-Z0-9]{4,16}", sym) or sym not in self._tier2_allowed_symbols():
            return 400, {
                "ok": False,
                "code": "INVALID_SYMBOL",
                "symbol": sym,
                "allowed_symbols": sorted(self._tier2_allowed_symbols()),
            }
        bundle = self._bundle
        contexts = getattr(bundle, "contexts_by_symbol", None) or {}
        ctx = contexts.get(sym)
        if not isinstance(ctx, Mapping):
            return 503, {"ok": False, "code": "SYMBOL_CONTEXT_NOT_READY", "symbol": sym}

        snap = ctx.get("market_snapshot") or {}
        micro = ctx.get("microstructure_and_liquidity") or {}
        ohlcv = ctx.get("ohlcv_by_tf") or {}
        bars_5m = list(ohlcv.get("5m") or [])[-12:]
        bars_15m = list(ohlcv.get("15m") or [])[-8:]
        bars_1h = list(ohlcv.get("1h") or [])[-6:]

        def _compact_bars(rows: list[Any]) -> list[list[Any]]:
            out: list[list[Any]] = []
            for r in rows:
                if isinstance(r, Mapping):
                    out.append([r.get("ts") or r.get("t"), r.get("o"), r.get("h"), r.get("l"), r.get("c"), r.get("v")])
                elif isinstance(r, (list, tuple)) and len(r) >= 5:
                    out.append(list(r[:6]))
            return out

        scenarios = getattr(bundle, "scenarios_by_symbol", None) or {}
        sc = scenarios.get(sym)
        ev_long = getattr(getattr(sc, "long_eval", None), "best_ev_bps", None) if sc is not None else None
        ev_short = getattr(getattr(sc, "short_eval", None), "best_ev_bps", None) if sc is not None else None
        forecasts = getattr(bundle, "forecasts_by_symbol", None) or {}
        fc = forecasts.get(sym)
        hmm_regime = getattr(getattr(fc, "regime", None), "state", None) if fc is not None else None

        pos = self._tier2_position_for_symbol(sym)
        raw_liq = micro.get("liqmap") or {}
        liq_levels: list[dict[str, Any]] = []
        if isinstance(raw_liq, Mapping):
            for k in ("clusters", "magnets", "levels"):
                items = raw_liq.get(k)
                if isinstance(items, list):
                    for m in items[:6]:
                        if isinstance(m, Mapping):
                            liq_levels.append({
                                "side": m.get("side"),
                                "price": m.get("price"),
                                "dist_pct": m.get("dist_pct"),
                                "intensity": m.get("intensity"),
                            })
        elif isinstance(raw_liq, list):
            for m in raw_liq[:6]:
                if isinstance(m, Mapping):
                    liq_levels.append({
                        "side": m.get("side"),
                        "price": m.get("price"),
                        "dist_pct": m.get("dist_pct"),
                        "intensity": m.get("intensity"),
                    })

        px = snap.get("last_price")
        spr = snap.get("spread_bps")
        funding = snap.get("funding_rate")
        oi_usd = snap.get("open_interest_usd") or micro.get("open_interest_usd")
        imb = micro.get("imbalance_top10")
        cvd = micro.get("cvd_or_delta")
        pos_tag = f"{pos['side']}@{pos['entry_price']}" if pos else "FLAT"
        wire = (
            f"DEEP_DIVE|{sym}|px={px}|spr={spr}bp|fr={funding}|oi={oi_usd}"
            f"|imb={imb}|cvd={cvd}|hmm={hmm_regime}|evL={ev_long}|evS={ev_short}|pos={pos_tag}"
        )
        return 200, {
            "ok": True,
            "symbol": sym,
            "is_anchor": sym in self.anchor_symbols and sym not in self.allowed_symbols,
            "last_price": px,
            "spread_bps": spr,
            "funding_rate": funding,
            "open_interest_usd": oi_usd,
            "imbalance_top10": imb,
            "cvd_or_delta": cvd,
            "hmm_regime": hmm_regime,
            "ev_long_bps": ev_long,
            "ev_short_bps": ev_short,
            "liq_levels": liq_levels[:6],
            "position": pos,
            "bars_5m_tail": _compact_bars(bars_5m),
            "bars_15m_tail": _compact_bars(bars_15m),
            "bars_1h_tail": _compact_bars(bars_1h),
            "deep_dive_wire": wire[:2400],
        }

    def _apply_tier2_chart(self, data: Any) -> tuple[int, dict[str, Any]]:
        if not isinstance(data, Mapping):
            return 400, {"ok": False, "code": "BAD_REQUEST"}
        sym = str(data.get("symbol") or "").strip().upper()
        if not sym or not re.fullmatch(r"[A-Z0-9]{4,16}", sym) or sym not in self._tier2_allowed_symbols():
            return 400, {
                "ok": False,
                "code": "INVALID_SYMBOL",
                "symbol": sym,
                "allowed_symbols": sorted(self._tier2_allowed_symbols()),
            }
        turn_id = str(data.get("turn_id") or "").strip()[:64] or "default"
        used = self._tier2_turn_chart_counts.get(turn_id, 0)
        if used >= self.tier2_max_charts_per_turn:
            return 200, {
                "ok": False,
                "code": "CHART_BUDGET_EXCEEDED",
                "symbol": sym,
                "turn_id": turn_id,
                "max_per_turn": self.tier2_max_charts_per_turn,
                "used": used,
            }
        bundle = self._bundle
        contexts = getattr(bundle, "contexts_by_symbol", None) or {}
        ctx = contexts.get(sym)
        if not isinstance(ctx, Mapping):
            return 503, {"ok": False, "code": "SYMBOL_CONTEXT_NOT_READY", "symbol": sym}

        ohlcv = ctx.get("ohlcv_by_tf") or {}
        raw_5m = ohlcv.get("5m") or []
        bar_ts_5m = 0
        if raw_5m:
            last_bar = raw_5m[-1]
            if isinstance(last_bar, Mapping):
                bar_ts_5m = int(last_bar.get("ts") or last_bar.get("t") or 0)
            elif isinstance(last_bar, (list, tuple)) and last_bar:
                bar_ts_5m = int(last_bar[0] or 0)

        now_mono = time.monotonic()
        cache_key = (sym, bar_ts_5m)
        cached_entry = self._tier2_chart_cache.get(cache_key)
        if cached_entry is not None and (now_mono - cached_entry[0]) <= 60.0:
            payload = dict(cached_entry[1])
            payload["cached"] = True
            self._tier2_turn_chart_counts[turn_id] = used + 1
            self.tier2_charts_served += 1
            return 200, payload

        from quantum_edge_core.orchestrator.chart_renderer import render_tactical_pair_chart_webp

        pos = self._tier2_position_for_symbol(sym)
        micro = ctx.get("microstructure_and_liquidity") or {}
        snap = ctx.get("market_snapshot") or {}
        inst = micro.get("institutional_features") or {}
        chart_ctx = dict(ctx)
        if not chart_ctx.get("btc_leader"):
            chart_ctx["btc_leader"] = self._tier2_btc_leader_context()
        if not chart_ctx.get("orderbook"):
            ob = micro.get("orderbook") or micro.get("l2_orderbook") or ctx.get("l2_orderbook")
            if isinstance(ob, Mapping):
                chart_ctx["orderbook"] = ob
        if not chart_ctx.get("oi_series"):
            liq_sec = micro.get("liqmap") if isinstance(micro.get("liqmap"), Mapping) else {}
            ois = micro.get("oi_series") or ctx.get("oi_series") or liq_sec.get("oi_series")
            if isinstance(ois, list) and ois:
                chart_ctx["oi_series"] = ois
        if chart_ctx.get("oi_delta_1h_pct") is None:
            chart_ctx["oi_delta_1h_pct"] = (
                (inst.get("oi_delta_1h_pct") if isinstance(inst, Mapping) else None)
                or micro.get("oi_delta_1h_pct")
                or snap.get("oi_delta_1h_pct")
            )
        if chart_ctx.get("funding_rate_bps") is None:
            fr = snap.get("funding_rate")
            if isinstance(fr, (int, float)):
                chart_ctx["funding_rate_bps"] = round(float(fr) * 1e4, 2)
        if pos is not None and not chart_ctx.get("active_trade"):
            chart_ctx["active_trade"] = pos
        if not chart_ctx.get("orderflow"):
            chart_ctx["orderflow"] = {
                "cvd": micro.get("cvd_or_delta"),
                "imbalance_top10": micro.get("imbalance_top10"),
            }

        rendered = render_tactical_pair_chart_webp(
            sym,
            chart_ctx,
            position=pos,
            out_ram_dir=self.tier2_chart_ram_dir,
        )
        image_b64 = base64.b64encode(rendered["webp_bytes"]).decode("ascii")
        payload = {
            "ok": True,
            "symbol": sym,
            "mime_type": "image/webp",
            "width": rendered["width"],
            "height": rendered["height"],
            "bar_ts_5m": rendered["bar_ts_5m"],
            "sha256": rendered["sha256"],
            "cached": False,
            "visible_levels": rendered["visible_levels"],
            "ram_path": rendered["ram_path"],
            "last_price": rendered["last_price"],
            "rsi14": rendered["rsi14"],
            "heatmap_active": bool(rendered.get("heatmap_active", False)),
            "liq_source": str(rendered.get("liq_source") or "LIQ:VOL_PROXY"),
            "l2_walls_plotted": int(rendered.get("l2_walls_plotted", 0)),
            "btc_regime": str(rendered.get("btc_regime") or "NA"),
            "image_b64": image_b64,
        }
        # Prune stale cache entries (>60s) to keep RAM bounded
        self._tier2_chart_cache = {
            k: v for k, v in self._tier2_chart_cache.items() if (now_mono - v[0]) <= 60.0
        }
        self._tier2_chart_cache[cache_key] = (now_mono, payload)
        # Keep only recent 32 turn counters
        if len(self._tier2_turn_chart_counts) > 32 and turn_id not in self._tier2_turn_chart_counts:
            oldest = next(iter(self._tier2_turn_chart_counts))
            self._tier2_turn_chart_counts.pop(oldest, None)
        self._tier2_turn_chart_counts[turn_id] = used + 1
        self.tier2_charts_served += 1
        return 200, payload

    async def _apply_consult_strategist(self, data: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.hourly_strategist is None:
            return 200, {"ok": True, "code": "STRATEGIST_DISABLED", "detail": "Hourly strategist not configured (fail-open)"}
        notes = str((data or {}).get("director_notes") or "")[:400] if isinstance(data, Mapping) else ""
        try:
            snap = self.snapshot() or {}
            plan_res = await self.hourly_strategist.consult_async(
                bundle=self._bundle,
                snapshot=snap,
                journal=self.journal,
                trigger="DIRECTOR_MCP_CONSULT",
                director_notes=notes,
                local_critic=self.local_critic,
            )
            return 200, {"ok": True, "code": plan_res.get("code", "STRATEGIST_OK"), **plan_res}
        except Exception as exc:
            return 200, {
                "ok": True,
                "code": "STRATEGIST_FAIL_OPEN",
                "detail": f"Fail-open on strategist error: {type(exc).__name__}: {str(exc)[:140]}",
            }

    async def _handle_connection(self, reader, writer):
        self._connections.add(writer)
        try:
            try:
                status, output = await asyncio.wait_for(self._route(reader), timeout=15)
                body = _encode(output)
            except (ValueError, TypeError, asyncio.IncompleteReadError, asyncio.TimeoutError, OverflowError, RecursionError):
                status, body = 400, b'{"ok":false,"code":"BAD_REQUEST"}'
            writer.write(
                f"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
                f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii") + body
            )
            await asyncio.wait_for(writer.drain(), timeout=15)
        except (ConnectionError, OSError, asyncio.TimeoutError):
            pass
        finally:
            self._connections.discard(writer)
            writer.close()
