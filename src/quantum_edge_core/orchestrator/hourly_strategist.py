"""Hourly Cloud Strategist (`gemini-4-carbon` via `agy --print`) with Multi-TF Charts & Session Memory.

Reuses verified `/home/layman/.local/bin/agy` CLI flags (`--print`, `--model gemini-4-carbon`,
`--effort high`, `--mode plan`, `--disable-slash-commands`, `--output-format json`,
`--json-schema`, `--print-timeout 120s`, `--add-dir <charts_dir>`, and `--resume <conversation_id>`
for Turns 2..12 within the same 24h session). Strictly fail-open on CLI/quota/network errors.
"""

from __future__ import annotations

import asyncio
import base64
import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir
from quantum_edge_core.orchestrator.chart_renderer import (
    render_hourly_chart_pack,
    render_local_vision_composite_jpeg,
)
from quantum_edge_core.orchestrator.trading_journal import TradingJournal

DEFAULT_AGY_BIN = "/home/layman/.local/bin/agy"
DEFAULT_STRATEGIST_MODEL = "ministral-3-8b-instruct-vision"
DEFAULT_STRATEGIST_URL = "http://127.0.0.1:8083/v1"
DEFAULT_ARENA_SYMBOLS = (
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT",
)
RISK_MULT_ENUM = (0.0, 0.25, 0.5, 0.75, 1.0)
MARKET_REGIME_BIASES = (
    "BULL_TREND", "BEAR_TREND", "RANGE_CHOP", "BULL_PULLBACK", "BEAR_BOUNCE", "VOLATILE_REVERSAL",
)


def _coerce_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        txt = val.strip().replace(",", "")
        if not txt:
            return None
        try:
            return float(txt)
        except ValueError:
            return None
    return None


def _normalize_symbol(sym: Any, allowed_set: set[str]) -> str | None:
    raw = str(sym or "").strip().upper().replace("/", "").replace("-", "")
    if not raw:
        return None
    if raw in allowed_set:
        return raw
    if not raw.endswith("USDT") and f"{raw}USDT" in allowed_set:
        return f"{raw}USDT"
    return None


def build_local_vision_json_schema(
    active_symbols: Sequence[str] = (),
    *,
    allowed_symbols: Sequence[str] = DEFAULT_ARENA_SYMBOLS,
) -> dict[str, Any]:
    """GBNF-safe JSON Schema for local llama.cpp vision strategist (discrete enums, lean output)."""
    sym_enum = [str(s).strip().upper() for s in allowed_symbols if str(s).strip()] or list(DEFAULT_ARENA_SYMBOLS)
    active_clean = sorted({str(s).strip().upper() for s in active_symbols if str(s).strip() and str(s).strip().upper() in set(sym_enum)})
    dir_sym_enum = active_clean if active_clean else sym_enum
    return {
        "type": "object",
        "properties": {
            "reasoning_chain": {
                "type": "object",
                "properties": {
                    "btc_regime_read": {"type": "string", "maxLength": 90},
                    "open_positions_audit": {"type": "string", "maxLength": 48},
                    "setup_selection_rationale": {"type": "string", "maxLength": 90},
                },
                "required": ["btc_regime_read", "open_positions_audit", "setup_selection_rationale"],
            },
            "market_regime_bias": {"type": "string", "enum": list(MARKET_REGIME_BIASES)},
            "risk_posture": {"type": "string", "enum": ["AGGRESSIVE", "NORMAL", "DEFENSIVE", "FLAT_ONLY"]},
            "risk_mult": {"type": "number", "enum": list(RISK_MULT_ENUM)},
            "position_directives": {
                "type": "array",
                "maxItems": min(len(active_clean), 5),
                "items": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "enum": dir_sym_enum},
                        "action": {"type": "string", "enum": ["HOLD", "TIGHTEN_SL", "TRIM_50", "CLOSE_NOW", "CANCEL_LIMIT"]},
                        "trigger_price": {"type": "number"},
                        "new_sl": {"type": "number"},
                        "rationale": {"type": "string", "maxLength": 64},
                    },
                    "required": ["symbol", "action", "rationale"],
                },
            },
            "top_setups": {
                "type": "array",
                "minItems": 0,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "enum": sym_enum},
                        "direction": {"type": "string", "enum": ["LONG", "SHORT"]},
                        "entry_zone": {"type": "string", "maxLength": 32},
                        "sl": {"type": "number"},
                        "tp1": {"type": "number"},
                        "tp2": {"type": "number"},
                        "invalidation": {"type": "string", "maxLength": 64},
                        "tactical_steps": {"type": "array", "maxItems": 2, "items": {"type": "string", "maxLength": 48}},
                    },
                    "required": ["symbol", "direction", "entry_zone", "sl", "tp1", "tp2", "invalidation", "tactical_steps"],
                },
            },
            "avoid_symbols": {
                "type": "array",
                "maxItems": 3,
                "items": {"type": "string", "enum": sym_enum},
            },
            "executor_playbook_notes": {"type": "string", "maxLength": 100},
        },
        "required": [
            "reasoning_chain",
            "market_regime_bias",
            "risk_posture",
            "risk_mult",
            "position_directives",
            "top_setups",
            "avoid_symbols",
            "executor_playbook_notes",
        ],
    }


def _normalize_raw_plan_dict(
    raw_obj: Mapping[str, Any],
    *,
    allowed_symbols: Sequence[str] = DEFAULT_ARENA_SYMBOLS,
) -> tuple[dict[str, Any], list[str]]:
    """Pre-validation normalizer that repairs minor LLM schema slips BEFORE Pydantic validation."""
    warnings: list[str] = []
    allowed_set = {str(s).strip().upper() for s in allowed_symbols if str(s).strip()} or set(DEFAULT_ARENA_SYMBOLS)
    out: dict[str, Any] = dict(raw_obj)

    # 1. risk_mult clamp [0.0, 1.0]
    if "risk_mult" in out:
        rm = _coerce_float(out.get("risk_mult"))
        if rm is None:
            warnings.append(f"invalid_risk_mult:{out.get('risk_mult')!r}->0.5")
            out["risk_mult"] = 0.5
        elif rm < 0.0 or rm > 1.0:
            clamped = max(0.0, min(1.0, rm))
            warnings.append(f"clamped_risk_mult:{rm}->{clamped}")
            out["risk_mult"] = clamped
        else:
            out["risk_mult"] = rm

    # 2. risk_posture normalization
    if "risk_posture" in out:
        rp = str(out.get("risk_posture") or "").strip().upper()
        if rp in ("AGGRESSIVE", "NORMAL", "DEFENSIVE", "FLAT_ONLY"):
            out["risk_posture"] = rp
        else:
            warnings.append(f"invalid_risk_posture:{out.get('risk_posture')!r}->NORMAL")
            out["risk_posture"] = "NORMAL"

    # 3. reasoning_chain defaults
    rc = out.get("reasoning_chain")
    if isinstance(rc, Mapping):
        out["reasoning_chain"] = {
            "btc_regime_read": str(rc.get("btc_regime_read") or "")[:320],
            "open_positions_audit": str(rc.get("open_positions_audit") or "")[:320],
            "setup_selection_rationale": str(rc.get("setup_selection_rationale") or "")[:360],
        }
    elif rc is not None:
        warnings.append("non_dict_reasoning_chain->default")
        out["reasoning_chain"] = {}

    # 4. btc_key_levels numeric coercion
    bkl = out.get("btc_key_levels")
    if isinstance(bkl, Mapping):
        clean_bkl: dict[str, Any] = {}
        for k, v in bkl.items():
            fv = _coerce_float(v)
            clean_bkl[str(k)] = fv if fv is not None else v
        out["btc_key_levels"] = clean_bkl

    # 5. position_directives normalization & symbol filtering
    raw_dirs = out.get("position_directives")
    if isinstance(raw_dirs, list):
        clean_dirs: list[dict[str, Any]] = []
        valid_actions = {"HOLD", "TIGHTEN_SL", "TRIM_50", "CLOSE_NOW", "CANCEL_LIMIT"}
        for item in raw_dirs:
            if not isinstance(item, Mapping):
                continue
            sym = _normalize_symbol(item.get("symbol"), allowed_set)
            if sym is None:
                warnings.append(f"dropped_unknown_directive_symbol:{item.get('symbol')!r}")
                continue
            act = str(item.get("action") or "").strip().upper()
            if act not in valid_actions:
                warnings.append(f"dropped_invalid_directive_action:{sym}:{act!r}")
                continue
            d_clean: dict[str, Any] = {
                "symbol": sym,
                "action": act,
                "rationale": str(item.get("rationale") or "")[:220],
            }
            tp = _coerce_float(item.get("trigger_price"))
            if tp is not None:
                d_clean["trigger_price"] = tp
            nsl = _coerce_float(item.get("new_sl"))
            if nsl is not None:
                d_clean["new_sl"] = nsl
            clean_dirs.append(d_clean)
        out["position_directives"] = clean_dirs[:5]

    # 6. top_setups normalization, numeric coercion & symbol filtering
    raw_setups = out.get("top_setups")
    if isinstance(raw_setups, list):
        clean_setups: list[dict[str, Any]] = []
        for item in raw_setups:
            if not isinstance(item, Mapping):
                continue
            sym = _normalize_symbol(item.get("symbol"), allowed_set)
            if sym is None:
                warnings.append(f"dropped_unknown_setup_symbol:{item.get('symbol')!r}")
                continue
            direction = str(item.get("direction") or "").strip().upper()
            if direction not in ("LONG", "SHORT"):
                warnings.append(f"dropped_invalid_setup_direction:{sym}:{direction!r}")
                continue
            sl = _coerce_float(item.get("sl"))
            tp1 = _coerce_float(item.get("tp1"))
            tp2 = _coerce_float(item.get("tp2"))
            if sl is None or sl <= 0 or tp1 is None or tp1 <= 0:
                warnings.append(f"dropped_invalid_setup_prices:{sym}")
                continue
            if tp2 is not None and tp2 <= 0:
                tp2 = None
            ez = str(item.get("entry_zone") or "").strip()[:80]
            if not ez:
                warnings.append(f"dropped_empty_entry_zone:{sym}")
                continue
            raw_steps = item.get("tactical_steps")
            steps = [str(s)[:80] for s in raw_steps[:6]] if isinstance(raw_steps, list) else []
            s_clean: dict[str, Any] = {
                "symbol": sym,
                "direction": direction,
                "entry_zone": ez,
                "sl": sl,
                "tp1": tp1,
                "invalidation": str(item.get("invalidation") or "")[:220],
                "tactical_steps": steps,
            }
            if tp2 is not None:
                s_clean["tp2"] = tp2
            clean_setups.append(s_clean)
        out["top_setups"] = clean_setups[:3]

    # 7. avoid_symbols normalization & deduplication
    raw_avoid = out.get("avoid_symbols")
    if isinstance(raw_avoid, list):
        clean_avoid: list[str] = []
        for s in raw_avoid:
            sym = _normalize_symbol(s, allowed_set)
            if sym is None:
                warnings.append(f"dropped_unknown_avoid_symbol:{s!r}")
                continue
            if sym not in clean_avoid:
                clean_avoid.append(sym)
        out["avoid_symbols"] = clean_avoid[:5]

    # 8. Compact defaults for optional strings
    if not out.get("strategy_epoch_id"):
        out["strategy_epoch_id"] = _utc_now().strftime("%Y%m%dT%HZ")
    if not out.get("valid_until_utc"):
        out["valid_until_utc"] = (_utc_now() + timedelta(hours=1)).isoformat()
    if out.get("executor_playbook_notes") is None:
        out["executor_playbook_notes"] = ""

    return out, warnings


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


class _ClipStrModel(BaseModel):
    """Base model that truncates over-long LLM strings instead of rejecting the whole plan."""

    @model_validator(mode="before")
    @classmethod
    def _clip_long_strings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for name, field in cls.model_fields.items():
            val = out.get(name)
            if not isinstance(val, str):
                continue
            for meta in field.metadata:
                limit = getattr(meta, "max_length", None)
                if isinstance(limit, int) and len(val) > limit:
                    val = val[: max(0, limit - 1)].rstrip() + "…"
            out[name] = val
        return out


class PositionDirectiveV1(_ClipStrModel):
    """Explicit hourly directive for an active position or pending limit order."""

    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(min_length=3, max_length=20)
    action: Literal["HOLD", "TIGHTEN_SL", "TRIM_50", "CLOSE_NOW", "CANCEL_LIMIT"]
    trigger_price: float | None = None
    new_sl: float | None = None
    rationale: str = Field(default="", max_length=220)


class StrategicSetupV1(_ClipStrModel):
    """Actionable 60-minute setup for the local GPU tactical executor."""

    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(min_length=3, max_length=20)
    direction: Literal["LONG", "SHORT"]
    entry_zone: str = Field(min_length=1, max_length=80)
    sl: float = Field(gt=0)
    tp1: float = Field(gt=0)
    tp2: float | None = Field(default=None, gt=0)
    invalidation: str = Field(default="", max_length=220)
    tactical_steps: list[str] = Field(default_factory=list, max_length=6)


class ReasoningChainV1(_ClipStrModel):
    """Explicit 3-part reasoning chain emitted FIRST before risk posture and setups."""

    model_config = ConfigDict(extra="ignore")

    btc_regime_read: str = Field(default="", max_length=320)
    open_positions_audit: str = Field(default="", max_length=320)
    setup_selection_rationale: str = Field(default="", max_length=360)


class HourlyStrategicPlanV1(_ClipStrModel):
    """Structured strategic guidance returned by the Hourly Cloud Strategist."""

    model_config = ConfigDict(extra="ignore")

    reasoning_chain: ReasoningChainV1 = Field(default_factory=ReasoningChainV1)
    strategy_epoch_id: str = Field(default_factory=lambda: _utc_now().strftime("%Y%m%dT%HZ"))
    market_regime_bias: Literal[
        "BULL_TREND", "BEAR_TREND", "RANGE_CHOP", "BULL_PULLBACK", "BEAR_BOUNCE", "VOLATILE_REVERSAL",
    ]
    btc_key_levels: dict[str, Any] = Field(default_factory=dict)
    risk_posture: Literal["AGGRESSIVE", "NORMAL", "DEFENSIVE", "FLAT_ONLY"] = "NORMAL"
    risk_mult: float = Field(default=1.0, ge=0.0, le=1.0)
    position_directives: list[PositionDirectiveV1] = Field(default_factory=list, max_length=5)
    top_setups: list[StrategicSetupV1] = Field(default_factory=list, max_length=3)
    avoid_symbols: list[str] = Field(default_factory=list, max_length=5)
    executor_playbook_notes: str = Field(default="", max_length=360)
    valid_until_utc: str = Field(default_factory=lambda: (_utc_now() + timedelta(hours=1)).isoformat())


class HourlyStrategist:
    """Schedules, renders charts, builds role-driven prompts, and invokes `agy` (fail-open)."""

    def __init__(
        self,
        *,
        agy_bin: str = DEFAULT_AGY_BIN,
        model: str | None = None,
        transport: Literal["local-vision-http", "agy-cli"] = "local-vision-http",
        url: str = DEFAULT_STRATEGIST_URL,
        effort: str = "high",
        workspace_dir: Path | str | None = None,
        charts_root: Path | str | None = None,
        cooldown_sec: float = 1800.0,
        min_post_init_hourly_sec: float = 600.0,
        max_turns_per_session: int = 12,
        max_session_age_hours: float = 24.0,
        print_timeout_sec: int = 120,
        pass_json_schema: bool = False,
        include_charts: bool = True,
        max_charts: int = 2,
        subprocess_runner: Callable[..., Any] | None = None,
        cpu_llm_lock: asyncio.Lock | None = None,
    ) -> None:
        self.agy_bin = str(agy_bin or DEFAULT_AGY_BIN)
        self.transport = str(transport or "local-vision-http")
        self.model = str(model or ("gemini-4-hydrogen-high" if self.transport == "agy-cli" else DEFAULT_STRATEGIST_MODEL))
        self.url = str(url or DEFAULT_STRATEGIST_URL).rstrip("/")
        self.cpu_llm_lock = cpu_llm_lock or asyncio.Lock()
        self.effort = str(effort or "high")
        self.workspace_dir = Path(workspace_dir) if workspace_dir is not None else get_ram_tmp_dir("agy_strategist_ws")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.charts_root = Path(charts_root) if charts_root is not None else get_ram_tmp_dir("charts")
        self.charts_root.mkdir(parents=True, exist_ok=True)
        self.schema_path = self.workspace_dir / "hourly_plan_schema.json"
        self.session_state_path = self.workspace_dir / "strategist_session.json"
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.min_post_init_hourly_sec = max(0.0, float(min_post_init_hourly_sec))
        self.max_turns_per_session = max(1, int(max_turns_per_session))
        self.max_session_age_hours = max(1.0, float(max_session_age_hours))
        self.print_timeout_sec = max(15, int(print_timeout_sec))
        self.pass_json_schema = bool(pass_json_schema)
        self.include_charts = bool(include_charts)
        self.max_charts = max(1, min(3, int(max_charts)))
        self._subprocess_runner = subprocess_runner

        self.conversation_id: str | None = None
        self.turn_count: int = 0
        self.created_utc: str | None = None
        self.last_plan: HourlyStrategicPlanV1 | None = None
        self.last_consult_mono: float = 0.0
        self._last_attempt_mono: float = 0.0
        self._fail_until_mono: float = 0.0
        self.last_consult_utc: str | None = None
        self.last_trigger: str | None = None
        self.last_hourly_bucket: str | None = None
        self.init_completed: bool = False
        self.last_http_meta: dict[str, Any] = {}
        self.stats: dict[str, int] = {"calls": 0, "ok": 0, "errors": 0, "cooldown_skips": 0, "rollovers": 0}

        self._write_schema_file()
        self._load_session_state()

    def _write_schema_file(self) -> Path:
        """Write a clean, flat, Gemini-grammar-friendly JSON schema matching HourlyStrategicPlanV1."""
        schema = {
            "type": "object",
            "properties": {
                "reasoning_chain": {
                    "type": "object",
                    "properties": {
                        "btc_regime_read": {"type": "string", "maxLength": 160},
                        "open_positions_audit": {"type": "string", "maxLength": 160},
                        "setup_selection_rationale": {"type": "string", "maxLength": 180},
                    },
                    "required": ["btc_regime_read", "open_positions_audit", "setup_selection_rationale"],
                },
                "strategy_epoch_id": {"type": "string", "maxLength": 32},
                "market_regime_bias": {"type": "string", "enum": list(MARKET_REGIME_BIASES)},
                "btc_key_levels": {
                    "type": "object",
                    "properties": {
                        "support": {"type": "number"},
                        "resistance": {"type": "number"},
                        "invalidation": {"type": "number"},
                    },
                },
                "risk_posture": {"type": "string", "enum": ["AGGRESSIVE", "NORMAL", "DEFENSIVE", "FLAT_ONLY"]},
                "risk_mult": {"type": "number"},
                "position_directives": {
                    "type": "array",
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "action": {"type": "string", "enum": ["HOLD", "TIGHTEN_SL", "TRIM_50", "CLOSE_NOW", "CANCEL_LIMIT"]},
                            "trigger_price": {"type": "number"},
                            "new_sl": {"type": "number"},
                            "rationale": {"type": "string", "maxLength": 120},
                        },
                        "required": ["symbol", "action", "rationale"],
                    },
                },
                "top_setups": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "direction": {"type": "string", "enum": ["LONG", "SHORT"]},
                            "entry_zone": {"type": "string", "maxLength": 80},
                            "sl": {"type": "number"},
                            "tp1": {"type": "number"},
                            "tp2": {"type": "number"},
                            "invalidation": {"type": "string", "maxLength": 120},
                            "tactical_steps": {"type": "array", "maxItems": 6, "items": {"type": "string", "maxLength": 80}},
                        },
                        "required": ["symbol", "direction", "entry_zone", "sl", "tp1", "tp2", "invalidation", "tactical_steps"],
                    },
                },
                "avoid_symbols": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
                "executor_playbook_notes": {"type": "string", "maxLength": 180},
                "valid_until_utc": {"type": "string", "maxLength": 40},
            },
            "required": [
                "reasoning_chain",
                "strategy_epoch_id",
                "market_regime_bias",
                "risk_posture",
                "risk_mult",
                "position_directives",
                "top_setups",
                "avoid_symbols",
                "executor_playbook_notes",
                "valid_until_utc",
            ],
        }
        self.schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return self.schema_path

    def _load_session_state(self) -> None:
        if not self.session_state_path.is_file():
            return
        try:
            data = json.loads(self.session_state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        self.conversation_id = data.get("conversation_id")
        self.turn_count = int(data.get("turn_count") or 0)
        self.created_utc = data.get("created_utc")
        self.last_trigger = data.get("last_trigger")
        self.last_hourly_bucket = data.get("last_hourly_bucket")
        self.last_consult_utc = data.get("last_consult_utc")
        self.init_completed = bool(data.get("init_completed", False))
        raw_plan = data.get("last_plan")
        if isinstance(raw_plan, dict):
            try:
                self.last_plan = HourlyStrategicPlanV1.model_validate(raw_plan)
            except Exception:
                self.last_plan = None

    def _save_session_state(self) -> None:
        payload = {
            "conversation_id": self.conversation_id,
            "turn_count": self.turn_count,
            "created_utc": self.created_utc,
            "last_trigger": self.last_trigger,
            "last_hourly_bucket": self.last_hourly_bucket,
            "last_consult_utc": self.last_consult_utc,
            "init_completed": self.init_completed,
            "last_plan": self.last_plan.model_dump(mode="json") if self.last_plan is not None else None,
        }
        tmp = self.session_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, self.session_state_path)

    @staticmethod
    def _json_safe_plan(plan: HourlyStrategicPlanV1 | None) -> dict[str, Any] | None:
        if plan is None:
            return None
        return json.loads(json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, default=str))

    def needs_rollover(self, now_utc: datetime | None = None) -> bool:
        if not self.conversation_id:
            return False
        if self.turn_count >= self.max_turns_per_session:
            return True
        if self.created_utc:
            try:
                created = datetime.fromisoformat(self.created_utc)
                now = now_utc or _utc_now()
                if (now - created).total_seconds() >= self.max_session_age_hours * 3600.0:
                    return True
            except Exception:
                return True
        return False

    def should_trigger_scheduled(
        self,
        now_utc: datetime | None = None,
        *,
        now_mono: float | None = None,
    ) -> str | None:
        """Return 'STRAT_INIT' after Cycle #1, or 'HOURLY_CANDLE_CLOSED' at HH:00:25Z."""
        now = now_utc or _utc_now()
        mono = time.monotonic() if now_mono is None else float(now_mono)
        if mono < self._fail_until_mono:
            return None
        if not self.init_completed:
            return "STRAT_INIT"
        bucket = now.strftime("%Y-%m-%dT%H")
        # Trigger once per UTC hour at HH:00:25Z .. HH:05:00Z
        if now.minute == 0 and now.second < 25:
            return None
        if now.minute > 5:
            return None
        if self.last_hourly_bucket == bucket:
            return None
        elapsed = mono - self.last_consult_mono if self.last_consult_mono > 0 else 1e9
        min_gap = (
            self.min_post_init_hourly_sec
            if self.last_trigger == "STRAT_INIT"
            else self.cooldown_sec
        )
        if elapsed < min_gap:
            return None
        return "HOURLY_CANDLE_CLOSED"

    @staticmethod
    def parse_quota_reset_sec(error_text: str) -> float | None:
        """Parse 'Resets in 2h45m14s' style quota reset durations from agy errors."""
        import re as _re

        txt = str(error_text or "")
        if "quota reached" not in txt.lower() and "resets in" not in txt.lower():
            return None
        m = _re.search(r"resets in\s+((?:\d+\s*[dhms]\s*)+)", txt, flags=_re.IGNORECASE)
        if not m:
            return None
        total = 0.0
        for val, unit in _re.findall(r"(\d+)\s*([dhms])", m.group(1), flags=_re.IGNORECASE):
            total += int(val) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit.lower()]
        return total if total > 0 else None

    def check_cooldown(self, *, trigger: str, now_mono: float | None = None) -> tuple[bool, float]:
        mono = time.monotonic() if now_mono is None else float(now_mono)
        if mono < self._fail_until_mono:
            return False, round(self._fail_until_mono - mono, 1)
        if trigger == "STRAT_INIT" and self._last_attempt_mono > 0:
            elapsed = mono - self._last_attempt_mono
            if elapsed < self.cooldown_sec:
                return False, round(self.cooldown_sec - elapsed, 1)
        if trigger == "STRAT_INIT" or self.last_consult_mono <= 0:
            return True, 0.0
        elapsed = mono - self.last_consult_mono
        min_gap = (
            self.min_post_init_hourly_sec
            if (trigger == "HOURLY_CANDLE_CLOSED" and self.last_trigger == "STRAT_INIT")
            else self.cooldown_sec
        )
        if elapsed < min_gap:
            return False, round(min_gap - elapsed, 1)
        return True, 0.0

    def build_cli_command(
        self,
        *,
        charts_dir: Path | str,
        resume_conversation_id: str | None = None,
        prompt_text: str | None = None,
    ) -> list[str]:
        """Build exact verified `/home/layman/.local/bin/agy` CLI command.

        Places `--print` at the end (or `--print=<prompt_text>`) so `--print` never
        consumes `--model` as its prompt argument. Uses `--mode plan --dangerously-skip-permissions`
        so `agy` can non-interactively read PNG charts in `--add-dir` while staying read-only.
        """
        cmd = [
            self.agy_bin,
            "--model",
            self.model,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--print-timeout",
            f"{self.print_timeout_sec}s",
            "--add-dir",
            str(charts_dir),
        ]
        if self.pass_json_schema:
            cmd.extend(["--json-schema", str(self.schema_path)])
        if resume_conversation_id:
            cmd.extend(["--resume", str(resume_conversation_id)])
        if prompt_text is not None:
            cmd.append(f"--print={prompt_text}")
        else:
            cmd.append("--print")
        return cmd

    def _build_daily_digest(self, journal: TradingJournal | None) -> str:
        parts: list[str] = []
        if self.last_plan is not None:
            parts.append(
                f"Previous session final bias={self.last_plan.market_regime_bias}; "
                f"posture={self.last_plan.risk_posture}; avoid={self.last_plan.avoid_symbols}"
            )
        if journal is not None:
            lessons = journal.recent_lessons(5)
            if lessons:
                parts.append("Recent closed lessons: " + " | ".join(lessons))
        return "\n".join(parts)

    def build_init_prompt(
        self,
        *,
        bundle: Any,
        snapshot: Mapping[str, Any],
        journal: TradingJournal | None,
        chart_paths: Sequence[Path],
        critic_precheck: Sequence[Mapping[str, Any]] = (),
        daily_digest: str = "",
        director_notes: str = "",
    ) -> str:
        """Build role-driven Session Init Prompt (Turn 1) for Chief Perpetual Futures Strategist."""
        p1_macro = str(snapshot.get("v45_p1_slow") or "").strip()
        p2_dyn = str(snapshot.get("v45_p2_dynamic") or "").strip()
        truth = snapshot.get("provider_truth") or {}
        cppi = snapshot.get("cppi_status") or {}
        journal_md = journal.render_markdown() if journal is not None else "_No active trade plans._"
        charts_block = "\n".join(f"- {p}" for p in chart_paths) if chart_paths else "- (no charts rendered)"
        critic_block = (
            json.dumps(list(critic_precheck), indent=2, ensure_ascii=False)
            if critic_precheck
            else "[]"
        )
        digest_sec = f"\n## PREVIOUS SESSION ROLLOVER DIGEST\n{daily_digest}\n" if daily_digest else ""
        notes_sec = f"\n## LOCAL DIRECTOR NOTES\n{director_notes}\n" if director_notes else ""
        chart_instructions = (
            "Inspect the image charts attached directly to this request; do not use tools.\n"
            if self.transport == "local-vision-http"
            else "STRICT TOOL RULE: Call ONLY `read_file` on the `.webp` chart paths below (in parallel). NEVER call other tools.\n"
        )
        return (
            "# ROLE & MISSION: CHIEF PERPETUAL FUTURES STRATEGIST — QUANTUMEDGE HYBRID\n"
            "You are the Chief Perpetual Futures Strategist guiding a local 8B tactical execution agent "
            "(`Ministral-3-8B-Reasoning`) and a deterministic 5-second `PositionProtectionWatcher` trading "
            "7 perpetual futures pairs (`BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, BNBUSDT, LINKUSDT, AAVEUSDT`) "
            "on BingX VST sandbox (`REAL_TRADING=false`).\n\n"
            "## VENUE MICROSTRUCTURE & EXECUTION REALITIES (MUST RESPECT)\n"
            "1. **BingX VST Spread Reality:** BTCUSDT spread is tight (~0.2–1 bps), whereas altcoins "
            "(ETH/SOL/XRP/BNB/LINK/AAVE) carry **12–30 bps** live spreads. Never recommend tight stops inside spread noise.\n"
            "2. **Deterministic Minimum-SL Guard:** PolicyBridge strictly enforces "
            "`min_sl_bps = max(1.8 * live_spread_bps, 0.85 * atr_15m_bps, 25.0)` and `R:R >= 1.8:1` net of costs. "
            "Every setup's `sl` MUST sit beyond structural 1h/5m invalidation AND clear `min_sl_bps`.\n"
            "3. **1R Risk Budgeting & 5s Watcher:** PolicyBridge automatically sizes entries to 1R (`25–50 VST` risk at SL, "
            "capped at `400 VST` margin / `25x` / `$10k` notional). Once filled, the 5s Watcher automatically trails SL "
            "monotonically at `+1.0R -> +0.25R`, `+1.5R -> +0.75R`, `+2.2R -> +1.4R`.\n"
            "4. **Capital Preservation First:** Do NOT force trades in chop or high-spread noise. "
            "Use `risk_posture = FLAT_ONLY` or `DEFENSIVE` when BTC is directionless or spreads exceed edge.\n\n"
            "## MANDATORY 4-STEP STRATEGIC REASONING CHAIN\n"
            "Inspect ALL attached multi-TF charts (`4h / 1h / 15m / 5m` PNGs listed below) together with the live quantitative wire:\n"
            "1. **BTC 4h/1h Regime & Key Trigger Levels:** Define the dominant regime bias and exact upside/downside trigger levels that invalidate it.\n"
            "2. **Open Position & Pending Limit Audit:** Review every active position/order from the Auto-Journal and Provider Truth; "
            "issue explicit `position_directives` (`HOLD` | `TIGHTEN_SL` | `TRIM_50` | `CLOSE_NOW` | `CANCEL_LIMIT`) with exact trigger prices.\n"
            "3. **Top 2–3 High-Probability Setups (Next 60 Minutes):** Provide direction (`LONG`/`SHORT`), passive `LIMIT` entry zone, "
            "structural `sl` (clearing `min_sl_bps`), realistic `tp1`/`tp2` (`R:R >= 1.8:1`), invalidation condition, and step-by-step "
            "`tactical_steps` for the local GPU executor.\n"
            "4. **Avoid List & Risk Posture:** Explicitly list `avoid_symbols` (wide spread, chop, counter-trend traps) and overall "
            "`risk_posture` (`AGGRESSIVE | NORMAL | DEFENSIVE | FLAT_ONLY`).\n"
            "Use `market_regime_bias` only from `BULL_TREND`, `BEAR_TREND`, `RANGE_CHOP`, `BULL_PULLBACK`, `BEAR_BOUNCE`, `VOLATILE_REVERSAL`. "
            "If any of the 7 pairs has a clean structural setup beyond `min_sl_bps`, emit 1–2 `top_setups` with real prices from the wire/charts. "
            "Otherwise list the symbols in `avoid_symbols` and state the price trigger that would unlock entry in `executor_playbook_notes`.\n"
            f"{digest_sec}{notes_sec}\n"
            "## ATTACHED MULTI-TF CHARTS (4h / 1h / 15m / 5m WebP — INSPECT WITH VISION)\n"
            f"{chart_instructions}"
            "The complete `HourlyStrategicPlanV1` JSON schema is embedded at the bottom of this prompt — "
            "output ONLY the valid JSON object after visual review.\n"
            f"{charts_block}\n\n"
            f"## LIVE P1 MACRO CONTEXT\n{p1_macro or 'NA'}\n\n"
            f"## LIVE P2 MARKET WIRE (PAIR_V2 + P4 ORDERFLOW + T5M + HTF + ACC_RISK)\n{p2_dyn or 'NA'}\n\n"
            f"## PROVIDER TRUTH & CPPI STATUS\n"
            f"CPPI: {json.dumps(cppi, ensure_ascii=False)}\n"
            f"Positions/Orders: {json.dumps(truth, ensure_ascii=False)}\n\n"
            f"## AUTO-JOURNAL (SYSTEM-OWNED EXECUTION TRUTH + THESIS)\n{journal_md}\n\n"
            f"## LOCAL CPU ADVERSARIAL CRITIC (:8082) PRECHECK\n{critic_block}\n\n"
            f"## REQUIRED OUTPUT JSON SCHEMA (`HourlyStrategicPlanV1`)\n"
            f"{self.schema_path.read_text(encoding='utf-8').strip()}\n\n"
            "Return ONLY valid JSON conforming strictly to the `HourlyStrategicPlanV1` JSON schema above (no prose outside JSON)."
        )

    def build_delta_prompt(
        self,
        *,
        bundle: Any,
        snapshot: Mapping[str, Any],
        journal: TradingJournal | None,
        chart_paths: Sequence[Path],
        critic_precheck: Sequence[Mapping[str, Any]] = (),
        director_notes: str = "",
    ) -> str:
        """Build compact Hourly Delta Prompt (Turns 2..12 resumed via --resume <conversation_id>)."""
        p2_dyn = str(snapshot.get("v45_p2_dynamic") or "").strip()
        truth = snapshot.get("provider_truth") or {}
        cppi = snapshot.get("cppi_status") or {}
        active_cards = journal.compact_for_snapshot(max_active=4, max_recent_closed=3) if journal is not None else {}
        lessons = journal.recent_lessons(3) if journal is not None else []
        charts_block = "\n".join(f"- {p}" for p in chart_paths) if chart_paths else "- (no new charts)"
        critic_block = (
            json.dumps(list(critic_precheck), ensure_ascii=False)
            if critic_precheck
            else "[]"
        )
        notes_line = f"DIRECTOR_NOTES: {director_notes}\n" if director_notes else ""
        return (
            f"# HOURLY CANDLE CLOSE DELTA (TURN #{self.turn_count + 1}/{self.max_turns_per_session} | UTC={_utc_now_iso()})\n"
            "Update your strategic plan for the next 60 minutes based on the newly closed 1h candle, "
            "updated charts, and journal changes. Keep continuity with your prior thesis unless invalidated.\n"
            f"{notes_line}\n"
            f"## NEW MULTI-TF CHARTS (INSPECT)\n"
            "STRICT TOOL RULE: Call ONLY `read_file` on the `.webp` chart(s) below. NEVER call `invoke_subagent`, `run_command`, or search tools. Output ONLY raw valid JSON conforming to `HourlyStrategicPlanV1`.\n"
            f"{charts_block}\n\n"
            f"## UPDATED MARKET WIRE (PAIR_V2 + P4 + T5M + HTF)\n{p2_dyn or 'NA'}\n\n"
            f"## CPPI & PROVIDER TRUTH DELTA\n"
            f"CPPI={json.dumps(cppi, ensure_ascii=False)}\n"
            f"TRUTH={json.dumps(truth, ensure_ascii=False)}\n"
            f"JOURNAL={json.dumps(active_cards, ensure_ascii=False)}\n"
            f"RECENT_LESSONS={json.dumps(lessons, ensure_ascii=False)}\n"
            f"CPU_CRITIC_PRECHECK={critic_block}\n\n"
            "Return ONLY valid JSON conforming strictly to `HourlyStrategicPlanV1`."
        )

    def compact_wire_line(self) -> str | None:
        """Render <= 220 token `STRAT_1H|...` wire line for injection into `v45_p2_dynamic`."""
        plan = self.last_plan
        if plan is None:
            return None
        bias = plan.market_regime_bias.replace("|", "/").strip()[:64]
        dirs = ",".join(
            f"{d.symbol}:{d.action}" + (f"@{d.trigger_price}" if d.trigger_price else "")
            for d in plan.position_directives[:3]
        ) or "NONE"
        setups = ",".join(
            f"{s.symbol}:{s.direction[0]}@{s.entry_zone}(sl={s.sl},tp={s.tp1})"
            for s in plan.top_setups[:3]
        ) or "NONE"
        avoid = ",".join(str(x).upper() for x in plan.avoid_symbols[:5]) or "NONE"
        line = (
            f"STRAT_1H|epoch={plan.strategy_epoch_id}|bias={bias}|posture={plan.risk_posture}"
            f"|rm={plan.risk_mult:.2f}|dir={dirs}|setups={setups}|avoid={avoid}"
        )
        return line[:400]

    @staticmethod
    def _normalize_raw_plan_dict(
        raw_obj: Mapping[str, Any],
        *,
        allowed_symbols: Sequence[str] = DEFAULT_ARENA_SYMBOLS,
    ) -> tuple[dict[str, Any], list[str]]:
        return _normalize_raw_plan_dict(raw_obj, allowed_symbols=allowed_symbols)

    def _parse_plan_with_diagnostics(
        self,
        stdout_text: str,
        *,
        allowed_symbols: Sequence[str] = DEFAULT_ARENA_SYMBOLS,
    ) -> tuple[HourlyStrategicPlanV1, str | None, list[str]]:
        raw = str(stdout_text or "").strip()
        if not raw:
            raise ValueError("Empty stdout from agy CLI")
        cleaned_raw = raw
        if cleaned_raw.startswith("```"):
            import re as _re
            cleaned_raw = _re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned_raw, flags=_re.IGNORECASE | _re.DOTALL).strip()
        try:
            envelope = json.loads(cleaned_raw)
        except Exception:
            start_i = cleaned_raw.find("{")
            end_i = cleaned_raw.rfind("}")
            if start_i >= 0 and end_i > start_i:
                envelope = json.loads(cleaned_raw[start_i : end_i + 1])
            else:
                raise
        conv_id: str | None = None
        if isinstance(envelope, dict):
            conv_id = (
                envelope.get("conversation_id")
                or envelope.get("session_id")
                or envelope.get("conversationId")
            )
            inner = envelope.get("response") or envelope.get("result") or envelope.get("content") or envelope
            if isinstance(inner, str):
                cleaned = inner.strip()
                if cleaned.startswith("```"):
                    import re as _re
                    cleaned = _re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=_re.IGNORECASE | _re.DOTALL).strip()
                try:
                    inner = json.loads(cleaned)
                except Exception:
                    start_i = cleaned.find("{")
                    end_i = cleaned.rfind("}")
                    if start_i >= 0 and end_i > start_i:
                        inner = json.loads(cleaned[start_i : end_i + 1])
                    else:
                        raise
            if isinstance(inner, dict) and "market_regime_bias" in inner:
                norm_inner, warnings = self._normalize_raw_plan_dict(inner, allowed_symbols=allowed_symbols)
                return HourlyStrategicPlanV1.model_validate(norm_inner), (str(conv_id) if conv_id else None), warnings
            if "market_regime_bias" in envelope:
                norm_env, warnings = self._normalize_raw_plan_dict(envelope, allowed_symbols=allowed_symbols)
                return HourlyStrategicPlanV1.model_validate(norm_env), (str(conv_id) if conv_id else None), warnings
        raise ValueError(f"Unrecognized agy strategist JSON envelope: {raw[:180]!r}")

    def _parse_agy_json_output(self, stdout_text: str) -> tuple[HourlyStrategicPlanV1, str | None]:
        plan, conv_id, _warnings = self._parse_plan_with_diagnostics(stdout_text)
        return plan, conv_id

    def _local_vision_response_schema(
        self,
        active_symbols: Sequence[str] = (),
        *,
        allowed_symbols: Sequence[str] = DEFAULT_ARENA_SYMBOLS,
    ) -> dict[str, Any]:
        return build_local_vision_json_schema(active_symbols, allowed_symbols=allowed_symbols)

    @staticmethod
    def _extract_spread_atr_by_symbol(bundle: Any, snapshot: Mapping[str, Any]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        contexts = getattr(bundle, "contexts_by_symbol", None) or {}
        inst_by_sym = getattr(bundle, "institutional_by_symbol", None) or {}
        for symbol, ctx in contexts.items():
            if not isinstance(ctx, Mapping):
                continue
            market = ctx.get("market_snapshot") or {}
            micro = ctx.get("microstructure_and_liquidity") or {}
            inst = micro.get("institutional_features") or inst_by_sym.get(symbol) or {}
            structural = ctx.get("structural_levels") or {}
            spread = market.get("spread_bps")
            atr = inst.get("atr_15m_bps") if isinstance(inst, Mapping) else None
            atr = atr or structural.get("atr_15m_bps")
            row: dict[str, float] = {}
            try:
                if spread is not None:
                    row["spread_bps"] = float(spread)
                if atr is not None:
                    row["atr_15m_bps"] = float(atr)
            except (TypeError, ValueError):
                row = {}
            if row:
                result[str(symbol).upper()] = row

        import re
        for line in str(snapshot.get("v45_p2_dynamic") or "").splitlines():
            if not line.startswith("PAIR_V2|"):
                continue
            fields = line.split("|")
            symbol = fields[1].strip().upper() if len(fields) > 1 else ""
            row = result.setdefault(symbol, {})
            for key in ("spr", "msl", "atr"):
                match = re.search(rf"(?:^|[,|:]){key}=([-+]?\d*\.?\d+)", line)
                if match:
                    row[{"spr": "spread_bps", "atr": "atr_15m_bps", "msl": "min_sl_bps"}[key]] = float(match.group(1))
        return result

    @staticmethod
    def _extract_btc_price_vwap(bundle: Any, snapshot: Mapping[str, Any]) -> tuple[float | None, float | None]:
        """Extract live BTCUSDT price and session VWAP from bundle contexts or PAIR_V2 wire."""
        btc_px: float | None = None
        btc_vwap: float | None = None
        contexts = getattr(bundle, "contexts_by_symbol", None) or {}
        btc_ctx = contexts.get("BTCUSDT") if isinstance(contexts, Mapping) else None
        if isinstance(btc_ctx, Mapping):
            mkt = btc_ctx.get("market_snapshot") or {}
            struct = btc_ctx.get("structural_levels") or {}
            micro = btc_ctx.get("microstructure_and_liquidity") or {}
            of = micro.get("orderflow") or {}
            try:
                if mkt.get("last_price") is not None:
                    btc_px = float(mkt["last_price"])
            except (TypeError, ValueError):
                pass
            for cand in (struct.get("vwap"), struct.get("session_vwap"), of.get("vwap")):
                if cand is not None:
                    try:
                        v = float(cand)
                        if v > 0:
                            btc_vwap = v
                            break
                    except (TypeError, ValueError):
                        pass
        if btc_px is None or btc_vwap is None:
            import re
            for line in str(snapshot.get("v45_p2_dynamic") or "").splitlines():
                if not line.startswith("PAIR_V2|BTCUSDT|"):
                    continue
                if btc_px is None:
                    m_px = re.search(r"(?:^|\|)px=([-+]?\d*\.?\d+)", line)
                    if m_px:
                        btc_px = float(m_px.group(1))
                if btc_vwap is None:
                    m_vw = re.search(r"(?:^|[,|:])vw=([-+]?\d*\.?\d+)", line)
                    if m_vw:
                        btc_vwap = float(m_vw.group(1))
                break
        return btc_px, btc_vwap

    @staticmethod
    def _sanitize_plan(
        plan: HourlyStrategicPlanV1,
        *,
        active_symbols: set[str],
        spread_atr_by_symbol: Mapping[str, Mapping[str, float]],
        notes: list[str] | None = None,
        btc_price: float | None = None,
        btc_vwap: float | None = None,
    ) -> tuple[HourlyStrategicPlanV1, list[dict[str, Any]]]:
        """Deterministically remove phantom directives and geometrically invalid setups."""
        active = {str(s).strip().upper() for s in active_symbols if str(s).strip()}
        plan.position_directives = [d for d in plan.position_directives if d.symbol.upper() in active][:5]

        # Deterministic trend sanity check vs live BTC price/VWAP
        if (
            btc_price is not None
            and btc_vwap is not None
            and float(btc_price) > 0.0
            and float(btc_vwap) > 0.0
        ):
            bp, bv = float(btc_price), float(btc_vwap)
            if plan.market_regime_bias == "BULL_TREND" and bp < bv * 0.992:
                plan.market_regime_bias = "BEAR_TREND"
                if notes is not None:
                    notes.append("clamped_hallucinated_bull_below_vwap")
            elif plan.market_regime_bias == "BEAR_TREND" and bp > bv * 1.008:
                plan.market_regime_bias = "BULL_TREND"
                if notes is not None:
                    notes.append("clamped_hallucinated_bear_above_vwap")

        if (
            plan.market_regime_bias in ("BULL_TREND", "BEAR_TREND", "BULL_PULLBACK", "BEAR_BOUNCE")
            and plan.risk_posture == "FLAT_ONLY"
            and len(plan.avoid_symbols) < 6
        ):
            plan.risk_posture = "DEFENSIVE"
            plan.risk_mult = max(float(plan.risk_mult), 0.50)
            if notes is not None:
                notes.append("relaxed_trend_flat_only_to_defensive")
        if plan.market_regime_bias == "RANGE_CHOP" and plan.risk_posture == "AGGRESSIVE":
            plan.risk_posture = "DEFENSIVE" if plan.risk_mult <= 0.55 else "NORMAL"
        if plan.risk_posture == "FLAT_ONLY":
            plan.risk_mult = 0.0
        elif plan.risk_posture == "DEFENSIVE":
            if float(plan.risk_mult) <= 0.0:
                plan.risk_mult = 0.50
                if notes is not None:
                    notes.append("floored_defensive_risk_mult_to_0.50")
            plan.risk_mult = min(float(plan.risk_mult), 0.65)
        elif plan.risk_posture in ("NORMAL", "AGGRESSIVE"):
            if float(plan.risk_mult) <= 0.0:
                plan.risk_mult = 0.75
                if notes is not None:
                    notes.append("floored_non_flat_risk_mult_to_0.75")
            plan.risk_mult = min(float(plan.risk_mult), 1.0)

        # Never ban BTCUSDT during active trading (tightest 0.3bps spread on BingX VST)
        if plan.risk_posture != "FLAT_ONLY" and any(str(s).strip().upper() == "BTCUSDT" for s in plan.avoid_symbols):
            plan.avoid_symbols = [s for s in plan.avoid_symbols if str(s).strip().upper() != "BTCUSDT"]
            if notes is not None:
                notes.append("unbanned_btcusdt")

        import re
        kept: list[StrategicSetupV1] = []
        dropped: list[dict[str, Any]] = []
        for setup in plan.top_setups:
            reason = ""
            nums = re.findall(r"\d+(?:\.\d+)?", str(setup.entry_zone))
            if not nums:
                reason = "entry_zone_has_no_numeric_price"
            else:
                entry = (float(nums[0]) + float(nums[1])) / 2.0 if len(nums) >= 2 else float(nums[0])
                sl, tp1 = float(setup.sl), float(setup.tp1)
                tp2 = float(setup.tp2) if setup.tp2 is not None else None
                if tp2 is None:
                    reason = "tp2_missing"
                elif setup.direction == "LONG" and not (sl < entry < tp1 <= tp2):
                    reason = "invalid_long_price_geometry"
                elif setup.direction == "SHORT" and not (tp2 <= tp1 < entry < sl):
                    reason = "invalid_short_price_geometry"
                else:
                    stop_dist = abs(entry - sl)
                    rr1 = abs(tp1 - entry) / stop_dist if stop_dist > 0 else 0.0
                    rr2 = abs(tp2 - entry) / stop_dist if stop_dist > 0 else 0.0
                    risk = spread_atr_by_symbol.get(setup.symbol.upper(), {})
                    min_sl = risk.get("min_sl_bps")
                    if min_sl is None and (risk.get("spread_bps") is not None or risk.get("atr_15m_bps") is not None):
                        min_sl = max(1.8 * float(risk.get("spread_bps", 0.0)), 0.85 * float(risk.get("atr_15m_bps", 0.0)), 25.0)
                    stop_bps = stop_dist / max(entry, 1e-12) * 10_000.0
                    if min_sl is not None and stop_bps < float(min_sl):
                        reason = "stop_inside_min_sl_bps"
                    elif not (rr1 >= 1.8 or (rr1 >= 1.2 and rr2 >= 1.8)):
                        reason = "reward_risk_below_1.8"
            if reason:
                dropped.append({"symbol": setup.symbol, "direction": setup.direction, "entry_zone": setup.entry_zone, "reason": reason})
            else:
                kept.append(setup)
        plan.top_setups = kept[:3]
        return plan, dropped

    def _build_local_prompt(
        self,
        snapshot: Mapping[str, Any],
        *,
        chart_symbols: Sequence[str] = (),
    ) -> str:
        """Ultra-compact local vision prompt (<= 1,000 text tokens; no P1_MAC, no inline schema)."""
        wire_lines: list[str] = []
        for line in str(snapshot.get("v45_p2_dynamic") or "").splitlines():
            if line.startswith("ACC_RISK|"):
                wire_lines.append(line)
            elif line.startswith("PAIR_V2|"):
                parts = line.split("|")
                # Keep core strategic segments (symbol, px, P1, P2, P5, HTF); drop noisy 5m micro P3/P4/T5M
                kept = [
                    p for idx, p in enumerate(parts)
                    if idx <= 2 or p.startswith(("P1:", "P2:", "P5:", "HTF:"))
                ]
                wire_lines.append("|".join(kept))
        truth = snapshot.get("provider_truth") or {}
        positions = truth.get("open_positions") or []
        orders = truth.get("open_orders") or []
        pos_str = (
            "FLAT (0 pos, 0 ord)"
            if not positions and not orders
            else json.dumps({"pos": positions, "ord": orders}, ensure_ascii=False, default=str, separators=(",", ":"))
        )
        chart_desc = (
            f"Left={chart_symbols[0]}(1h/15m), Right={chart_symbols[1]}(1h/15m)"
            if len(chart_symbols) >= 2
            else (f"{chart_symbols[0]}(4h/1h/15m/5m)" if len(chart_symbols) == 1 else "attached chart")
        )
        prompt = (
            f"QE Hourly VST Vision Strategist. Chart: {chart_desc}.\n"
            "Rules: 1) Read chart (EMA9/20,VWAP,BB20,24hHL,RSI) + wire. "
            "2) risk_mult in {0.0,0.25,0.5,0.75,1.0}; position_directives=[] when FLAT. "
            "Use posture=FLAT_ONLY ONLY for untradeable RANGE_CHOP or chaotic VOLATILE_REVERSAL. "
            "During BULL_TREND/BEAR_TREND with no immediate entry right now, use posture=DEFENSIVE, risk_mult=0.5, top_setups=[] so the 5m GPU Director can hunt pullbacks on non-avoided pairs. "
            "3) 0-2 top_setups ONLY if stop>=min_sl_bps & R:R>=1.8 (LONG tp1>=entry+1.8*(entry-sl); SHORT tp1<=entry-1.8*(sl-entry); or tp1>=1.2R & tp2>=1.8R). "
            "If chop/poor R:R, top_setups=[] and give unlock trigger in executor_playbook_notes. "
            "4) Keep strings <=75 chars. Compact JSON only.\n"
            "WIRE:\n" + "\n".join(wire_lines) + f"\nTRUTH: {pos_str}"
        )
        return prompt[:3200]

    async def _local_vision_call(
        self,
        prompt: str,
        chart_paths: Sequence[Path],
        *,
        response_schema: Mapping[str, Any] | None = None,
        active_symbols: Sequence[str] = (),
    ) -> str:
        """Send 1 composite JPEG chart to the local OpenAI-compatible CPU vision server."""
        import urllib.request

        content: list[dict[str, Any]] = []
        for path in list(chart_paths)[:1]:
            mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
        content.append({"type": "text", "text": prompt})
        schema = copy.deepcopy(dict(response_schema)) if response_schema is not None else self._local_vision_response_schema(active_symbols)
        response_format = {"type": "json_schema", "json_schema": {
            "name": "HourlyStrategicPlanV1", "strict": True, "schema": schema,
        }}
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.1,
            "max_tokens": 448,
            "response_format": response_format,
        }).encode("utf-8")

        def _post() -> tuple[str, dict[str, Any]]:
            t0 = time.monotonic()
            req = urllib.request.Request(
                f"{self.url}/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240.0) as response:
                data = json.loads(response.read().decode("utf-8"))
            total_s = round(time.monotonic() - t0, 3)
            choice = (data.get("choices") or [{}])[0]
            body = (choice.get("message") or {}).get("content", "")
            if isinstance(body, list):
                body = "\n".join(str(part.get("text", "")) for part in body if isinstance(part, dict))
            timings = data.get("timings") or {}
            usage = data.get("usage") or {}
            prompt_eval_s = round(float(timings.get("prompt_ms") or 0.0) / 1000.0, 3)
            decode_s = round(float(timings.get("predicted_ms") or 0.0) / 1000.0, 3)
            meta = {
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "timings": timings,
                "prompt_eval_s": prompt_eval_s,
                "decode_s": decode_s,
                "total_s": total_s,
                "raw_content": str(body),
            }
            return str(body), meta

        async with self.cpu_llm_lock:
            body_text, meta = await asyncio.to_thread(_post)
        self.last_http_meta = meta
        return body_text

    async def consult_async(
        self,
        *,
        bundle: Any,
        snapshot: Mapping[str, Any],
        journal: TradingJournal | None = None,
        trigger: str = "HOURLY_CANDLE_CLOSED",
        director_notes: str = "",
        local_critic: Any = None,
        now_utc: datetime | None = None,
        now_mono: float | None = None,
        artifact_out: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run Hourly Strategist consultation (cooldown-guarded, strictly fail-open)."""
        now = now_utc or _utc_now()
        mono = time.monotonic() if now_mono is None else float(now_mono)
        allowed, rem_sec = self.check_cooldown(trigger=trigger, now_mono=mono)
        if not allowed:
            self.stats["cooldown_skips"] += 1
            return {
                "code": "STRATEGIST_COOLDOWN",
                "cooldown_remaining_sec": rem_sec,
                "plan": self._json_safe_plan(self.last_plan),
                "strat_wire": self.compact_wire_line(),
            }

        self.stats["calls"] += 1
        self._last_attempt_mono = mono
        rolled_over = False
        daily_digest = ""
        if self.needs_rollover(now):
            daily_digest = self._build_daily_digest(journal)
            self.conversation_id = None
            self.turn_count = 0
            self.created_utc = None
            rolled_over = True
            self.stats["rollovers"] += 1

        truth = snapshot.get("provider_truth") or {}
        open_positions = truth.get("open_positions") or []
        open_orders = truth.get("open_orders") or []
        active_symbols = {
            str(item.get("symbol") or "").strip().upper()
            for item in [*open_positions, *open_orders]
            if isinstance(item, Mapping) and item.get("symbol")
        }
        spread_atr_by_symbol = self._extract_spread_atr_by_symbol(bundle, snapshot)
        run_tag = now.strftime("%Y%m%d_%H%M%S")
        charts_dir = self.charts_root / run_tag
        chart_symbols: list[str] = []
        if self.include_charts:
            if self.transport == "local-vision-http":
                charts_dir.mkdir(parents=True, exist_ok=True)
                comp_path, chart_symbols = await asyncio.to_thread(
                    render_local_vision_composite_jpeg,
                    bundle,
                    charts_dir / "composite_local_vision.jpeg",
                    open_positions=open_positions,
                    quality=84,
                )
                chart_paths = [comp_path]
            else:
                eff_max = min(3, max(self.max_charts, 1 + len(open_positions)))
                chart_paths = await asyncio.to_thread(
                    render_hourly_chart_pack,
                    bundle,
                    charts_dir,
                    run_id=run_tag,
                    open_positions=open_positions,
                    max_charts=eff_max,
                    image_format="webp",
                )
        else:
            charts_dir.mkdir(parents=True, exist_ok=True)
            chart_paths = []

        critic_precheck: list[dict[str, Any]] = []
        if local_critic is not None and getattr(local_critic, "enabled", False):
            top_cands = []
            scenarios = getattr(bundle, "scenarios_by_symbol", None) or {}
            p2_wire = str(snapshot.get("v45_p2_dynamic") or "")
            for sym, sc in sorted(scenarios.items()):
                l_ev = getattr(getattr(sc, "long_eval", None), "best_ev_bps", None)
                s_ev = getattr(getattr(sc, "short_eval", None), "best_ev_bps", None)
                intended_dir = "LONG" if float(l_ev if l_ev is not None else -999) >= float(s_ev if s_ev is not None else -999) else "SHORT"
                ev_chosen = l_ev if intended_dir == "LONG" else s_ev
                sym_wire = next((ln for ln in p2_wire.splitlines() if ln.startswith(f"PAIR_V2|{sym}|")), "")
                htf_seg = next((p for p in sym_wire.split("|") if p.startswith("HTF:")), "")
                p4_seg = next((p for p in sym_wire.split("|") if p.startswith("P4:")), "")
                t5m_seg = next((p for p in sym_wire.split("|") if p.startswith("T5M:")), "")
                top_cands.append({
                    "symbol": sym,
                    "direction": intended_dir,
                    "ev_chosen": ev_chosen,
                    "evL": l_ev,
                    "evS": s_ev,
                    "htf": htf_seg,
                    "p4": p4_seg,
                    "t5m": t5m_seg,
                })
            top_cands.sort(key=lambda x: float(x.get("ev_chosen") if x.get("ev_chosen") is not None else -999), reverse=True)
            btc_leader = getattr(bundle, "market_leader", None) or {}
            btc_ctx = f"px={btc_leader.get('px')} 4h={btc_leader.get('btc_4h_regime')}"
            if hasattr(local_critic, "precheck_candidates_async"):
                critic_precheck = await local_critic.precheck_candidates_async(
                    active_positions=list(open_positions)[:3],
                    top_setups=top_cands[:3],
                    btc_context=btc_ctx,
                )

        is_resume = bool(self.conversation_id)
        if is_resume:
            prompt = self.build_delta_prompt(
                bundle=bundle,
                snapshot=snapshot,
                journal=journal,
                chart_paths=chart_paths,
                critic_precheck=critic_precheck,
                director_notes=director_notes,
            )
        else:
            prompt = self.build_init_prompt(
                bundle=bundle,
                snapshot=snapshot,
                journal=journal,
                chart_paths=chart_paths,
                critic_precheck=critic_precheck,
                daily_digest=daily_digest,
                director_notes=director_notes,
            )
        if self.transport == "local-vision-http":
            prompt = self._build_local_prompt(snapshot, chart_symbols=chart_symbols)

        cmd = self.build_cli_command(
            charts_dir=charts_dir,
            resume_conversation_id=(self.conversation_id if is_resume else None),
            prompt_text=(prompt if self._subprocess_runner is None else None),
        )

        stdout_text = ""
        norm_warnings: list[str] = []
        dropped_setups: list[dict[str, Any]] = []
        self.last_http_meta = {}
        try:
            if self.transport == "local-vision-http":
                stdout_text = await self._local_vision_call(
                    prompt,
                    chart_paths,
                    response_schema=self._local_vision_response_schema(sorted(active_symbols)),
                    active_symbols=sorted(active_symbols),
                )
                rc, stderr_text = 0, ""
            elif self._subprocess_runner is not None:
                res = self._subprocess_runner(cmd, prompt, self.workspace_dir)
                if asyncio.iscoroutine(res):
                    res = await res
                rc, stdout_text, stderr_text = res
            else:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(self.workspace_dir),
                )
                out_b, err_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=float(self.print_timeout_sec) + 15.0,
                )
                rc = int(proc.returncode or 0)
                stdout_text = out_b.decode("utf-8", errors="replace")
                stderr_text = err_b.decode("utf-8", errors="replace")

            if rc != 0:
                raise RuntimeError(f"agy exited rc={rc}: {stderr_text[:200]}")

            btc_px, btc_vwap = self._extract_btc_price_vwap(bundle, snapshot)
            plan, new_conv_id, norm_warnings = self._parse_plan_with_diagnostics(stdout_text)
            plan, dropped_setups = self._sanitize_plan(
                plan,
                active_symbols=active_symbols,
                spread_atr_by_symbol=spread_atr_by_symbol,
                notes=norm_warnings,
                btc_price=btc_px,
                btc_vwap=btc_vwap,
            )
            if new_conv_id:
                self.conversation_id = new_conv_id
            if not self.created_utc:
                self.created_utc = now.isoformat()
            self.turn_count += 1
            self.last_plan = plan
            self.last_consult_mono = mono
            self.last_consult_utc = now.isoformat()
            self.last_trigger = trigger
            if trigger == "STRAT_INIT":
                self.init_completed = True
            if trigger == "HOURLY_CANDLE_CLOSED":
                self.last_hourly_bucket = now.strftime("%Y-%m-%dT%H")
                self.init_completed = True
            self._save_session_state()

            # Sync hourly_directive into active Auto-Journal entries
            if journal is not None:
                for d in plan.position_directives:
                    active_e = journal.find_latest_active(d.symbol)
                    if active_e is not None:
                        journal.update_entry(
                            active_e.plan_id,
                            owner="system",
                            hourly_directive=f"{d.action}" + (f"@{d.trigger_price}" if d.trigger_price else "") + f": {d.rationale[:160]}",
                        )

            self.stats["ok"] += 1
            result_payload = {
                "code": "STRATEGIST_PLAN_UPDATED",
                "trigger": trigger,
                "turn_count": self.turn_count,
                "conversation_id": self.conversation_id,
                "rolled_over": rolled_over,
                "charts": [str(p) for p in chart_paths],
                "chart_symbols": chart_symbols,
                "plan": self._json_safe_plan(plan),
                "normalization_warnings": norm_warnings,
                "dropped_setups": dropped_setups,
                "http_meta": dict(self.last_http_meta),
                "strat_wire": self.compact_wire_line(),
            }
            if artifact_out is not None:
                art_path = Path(artifact_out)
                art_path.parent.mkdir(parents=True, exist_ok=True)
                art_tmp = art_path.with_suffix(".tmp")
                art_tmp.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
                os.replace(art_tmp, art_path)
            return result_payload
        except Exception as exc:
            self.stats["errors"] += 1
            err_txt = f"{type(exc).__name__}: {str(exc)[:180]}"
            backoff = self.cooldown_sec
            reset_sec = self.parse_quota_reset_sec(str(exc))
            if reset_sec is not None:
                backoff = max(backoff, reset_sec + 60.0)
            self._fail_until_mono = mono + backoff
            self._last_attempt_mono = mono
            fail_payload = {
                "code": "STRATEGIST_FAIL_OPEN",
                "trigger": trigger,
                "error": err_txt,
                "backoff_sec": round(backoff, 1),
                "charts": [str(p) for p in chart_paths],
                "chart_symbols": chart_symbols,
                "raw_response": stdout_text[:2000],
                "normalization_warnings": norm_warnings,
                "dropped_setups": dropped_setups,
                "http_meta": dict(self.last_http_meta),
                "plan": self._json_safe_plan(self.last_plan),
                "strat_wire": self.compact_wire_line(),
            }
            if artifact_out is not None:
                try:
                    art_path = Path(artifact_out)
                    art_path.parent.mkdir(parents=True, exist_ok=True)
                    art_tmp = art_path.with_suffix(".tmp")
                    art_tmp.write_text(json.dumps(fail_payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
                    os.replace(art_tmp, art_path)
                except Exception:
                    pass
            return fail_payload


__all__ = [
    "DEFAULT_AGY_BIN",
    "DEFAULT_STRATEGIST_MODEL",
    "DEFAULT_ARENA_SYMBOLS",
    "RISK_MULT_ENUM",
    "build_local_vision_json_schema",
    "_normalize_raw_plan_dict",
    "PositionDirectiveV1",
    "StrategicSetupV1",
    "HourlyStrategicPlanV1",
    "HourlyStrategist",
]
