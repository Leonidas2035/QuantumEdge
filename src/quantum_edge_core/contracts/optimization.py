"""Optimization Master Roadmap v1.0 canonical Pydantic v2 contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _normalize_trading_symbol(value: str) -> str:
    """Normalize and validate an exchange symbol like 'BTCUSDT' or 'AVAXUSDT'."""
    cleaned = value.strip().upper()
    if not (4 <= len(cleaned) <= 20) or not cleaned.isalnum():
        raise ValueError(
            f"Invalid trading symbol {value!r}: expected 4..20 alphanumeric characters."
        )
    return cleaned


class TransportChannel(str, Enum):
    """Supported LLM transport channels for QuantumEdge."""

    GEMINI_INTERACTIONS = "gemini_interactions"
    GEMINI_OPENAI_COMPAT = "gemini_openai_compat"
    AGY_CLI_PROXY = "agy_cli_proxy"
    CODEX_DIRECT = "codex_direct"
    CLAUDE_DIRECT = "claude_direct"
    LOCAL_LLAMACPP = "local_llamacpp"


class RequestStatus(str, Enum):
    """Normalized request outcome status."""

    OK = "ok"
    TIMEOUT = "timeout"
    ERROR = "error"
    QUOTA_REACHED = "quota_reached"
    CLIENT_DISCONNECTED = "client_disconnected"


class ThinkingLevel(str, Enum):
    """Reasoning effort levels for Gemini 4 models."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"  # Supported ONLY on gemini-4-neon and gemini-4-hydrogen


class UsageRecordV1(BaseModel):
    """Unified token, latency, and cache-efficiency telemetry record.

    All native token counters default to ``None`` (UNKNOWN) — never ``0`` on
    errors or timeouts.
    """

    model_config = ConfigDict(extra="ignore")

    record_id: str
    ts_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decision_id: str
    stage: Literal[
        "stage1_screen",
        "stage2_drill",
        "adversarial_critic",
        "single_shot",
        "shadow_ab",
        "proxy_legacy",
    ]
    transport: TransportChannel
    model_provider_id: str
    agy_alias: str | None = None
    thinking_level: ThinkingLevel | None = None
    request_status: RequestStatus
    error_code: str | None = None
    retry_of: str | None = None

    # Native counters: None means UNKNOWN (NEVER 0 on errors/timeouts)
    logical_input_tokens: int | None = None
    provider_input_tokens: int | None = None
    cache_read_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    tool_use_tokens: int | None = None
    total_tokens: int | None = None

    input_chars: int = 0
    output_chars: int = 0
    latency_ms: float
    timeout_ms: float
    is_censored: bool = False  # True when request_status == TIMEOUT
    num_turns: int = 1

    # Hashes for prefix cache audit and reproducibility
    prefix_hash: str | None = None
    context_hash: str | None = None
    snapshot_id: str | None = None
    interaction_id: str | None = None

    @property
    def fresh_input_tokens(self) -> int | None:
        """Uncached input tokens billed at full input rate."""
        if self.provider_input_tokens is None:
            return None
        cached = self.cache_read_tokens or 0
        return max(0, self.provider_input_tokens - cached)

    @property
    def iecu(self) -> float | None:
        """Input-Equivalent Compute Units: 0.0 for local_llamacpp; fresh + 0.05*cached + 5.0*(output+thinking) for cloud."""
        if self.transport == TransportChannel.LOCAL_LLAMACPP:
            return 0.0
        fresh = self.fresh_input_tokens
        if fresh is None or self.output_tokens is None or self.thinking_tokens is None:
            return None
        cached = self.cache_read_tokens or 0
        return float(fresh) + 0.05 * float(cached) + 5.0 * float(self.output_tokens + self.thinking_tokens)


class DecisionAuditV1(BaseModel):
    """End-to-end audit record linking decision, context hashes, usage, and PnL outcome."""

    model_config = ConfigDict(extra="ignore")

    decision_id: str
    ts_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    snapshot_id: str
    context_hash: str
    prefix_hash: str
    model_provider_id: str
    agy_alias: str | None = None
    thinking_level: ThinkingLevel
    complexity_score: float | None = None
    usage_record_ids: list[str] = Field(default_factory=list)
    decision_payload: dict[str, Any]
    validator_passed: bool
    validator_reason: str | None = None
    execution_result: dict[str, Any] | None = None
    outcome_pnl_vst: float | None = None
    outcome_mfe_bps: float | None = None
    outcome_mae_bps: float | None = None
    outcome_exit_reason: str | None = None
    outcome_fees_vst: float | None = None


class HoldBlockerCode(str, Enum):
    """Explicit Trade-or-Justify blocker codes required whenever action == 'HOLD'."""

    NONE = "NONE"
    SPREAD_EXCEEDS_EDGE = "SPREAD_EXCEEDS_EDGE"
    CONFLICTING_HTF_REGIME = "CONFLICTING_HTF_REGIME"
    NO_LIQ_ASYMMETRY = "NO_LIQ_ASYMMETRY"
    ACTIVE_POSITION_ON_TRACK = "ACTIVE_POSITION_ON_TRACK"
    EXHAUSTION_HIGH_MAE = "EXHAUSTION_HIGH_MAE"
    NEGATIVE_EV_NET = "NEGATIVE_EV_NET"


def _truncate_str_400(value: Any) -> Any:
    if isinstance(value, str) and len(value) > 400:
        return value[:397] + "..."
    return value


class ScreeningDecisionV1(BaseModel):
    """Stage 1 (low thinking): cross-asset pair screening contract."""

    model_config = ConfigDict(extra="ignore")

    market_regime_summary: str = Field(..., max_length=400)
    action: Literal["HOLD", "DRILL_DOWN", "MANAGE_OPEN_POSITION", "MANAGE_LOCK"]
    candidate_symbol: str | None = None
    hold_blocker_code: HoldBlockerCode = HoldBlockerCode.NONE
    candidate_rationale: str = Field(..., max_length=400)
    estimated_edge_bps: float = Field(0.0, ge=-500.0, le=2000.0)
    thesis_status: Literal["NEW", "CONFIRMED", "WEAKENED", "INVALIDATED"] = "CONFIRMED"
    confidence: float = Field(default=0.80, ge=0.0, le=1.0)

    @classmethod
    def gbnf_json_schema(cls, allowed_symbols: Sequence[str] | None = None, *, open_position_symbols: Sequence[str] | None = None) -> dict[str, Any]:
        """Encode the local action/symbol relationship during constrained decoding."""
        symbol = {"type": "string", "minLength": 4, "maxLength": 20, "pattern": "^[A-Z0-9]+$"}
        if allowed_symbols is not None:
            symbol = {"type": "string", "enum": list(dict.fromkeys(
                _normalize_trading_symbol(value) for value in allowed_symbols
            ))}
        branches = []
        active = list(dict.fromkeys(_normalize_trading_symbol(value) for value in (open_position_symbols or ())))
        if allowed_symbols is not None:
            active = [value for value in active if value in symbol["enum"]]
        for action in ("DRILL_DOWN", "HOLD", "MANAGE_OPEN_POSITION"):
            if action == "MANAGE_OPEN_POSITION" and not active:
                continue
            drill = action != "HOLD"
            if drill and symbol.get("enum") == []:
                continue  # There is no legal candidate in an empty universe.
            props = {
                "stage1_action": {"const": action},
                "candidate_symbol": ({"type": "string", "enum": active} if action == "MANAGE_OPEN_POSITION" else symbol) if drill else {"type": "null"},
                "hold_blocker_code": {"const": "NONE"} if drill else {
                    "type": "string", "enum": [code.value for code in HoldBlockerCode if code != HoldBlockerCode.NONE]},
                "market_regime_summary": {"type": "string", "maxLength": 90},
                "candidate_rationale": {"type": "string", "maxLength": 90},
                "thesis_status": {"type": "string", "enum": ["NEW", "CONFIRMED", "WEAKENED", "INVALIDATED"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            }
            branches.append({"type": "object", "properties": props, "required": list(props),
                             "additionalProperties": False})
        return {"title": cls.__name__, "oneOf": branches}

    @model_validator(mode="before")
    @classmethod
    def _coerce_stage1_action_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "action" not in data and "stage1_action" in data:
            copied = dict(data)
            copied["action"] = copied["stage1_action"]
            return copied
        return data

    @property
    def stage1_action(self) -> Literal["HOLD", "DRILL_DOWN", "MANAGE_OPEN_POSITION", "MANAGE_LOCK"]:
        return self.action

    @field_validator("market_regime_summary", "candidate_rationale", mode="before")
    @classmethod
    def _truncate_text_fields(cls, value: Any) -> Any:
        return _truncate_str_400(value)

    @field_validator("candidate_symbol")
    @classmethod
    def _normalize_candidate_symbol(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        return _normalize_trading_symbol(cleaned)

    @model_validator(mode="after")
    def _validate_candidate(self) -> ScreeningDecisionV1:
        if self.action in ("DRILL_DOWN", "MANAGE_OPEN_POSITION", "MANAGE_LOCK") and not self.candidate_symbol:
            raise ValueError(
                "candidate_symbol is required for DRILL_DOWN / MANAGE_OPEN_POSITION / MANAGE_LOCK."
            )
        if self.action == "HOLD" and self.hold_blocker_code == HoldBlockerCode.NONE:
            raise ValueError(
                "Trade-or-Justify: HOLD requires an explicit hold_blocker_code != NONE."
            )
        return self


class LockPolicyIntentV1(BaseModel):
    """Supervisor policy intent consumed by 5s LockDDNController."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    symbol: str = Field(..., min_length=4, max_length=20)
    lock_id: str = Field(..., min_length=1, max_length=64)
    sequence: int = Field(..., ge=1)
    snapshot_id: str = Field(..., min_length=1, max_length=64)
    expires_at_ms: int = Field(..., gt=0)
    mode: Literal[
        "LOCK_RANGE_SCALP",
        "LOCK_TREND_UNLOCK",
        "PANIC_LOCK",
        "CLOSE_LOCK_PROFIT",
        "HOLD_LOCK_WAIT",
    ]
    target_net_delta: float = Field(0.0, ge=-0.70, le=0.70)
    max_hedge_ratio: float = Field(1.0, ge=0.50, le=1.25)
    scalp_chunk_pct: float = Field(0.15, ge=0.10, le=0.30)
    scalp_upper_limit: float | None = Field(default=None, gt=0)
    scalp_lower_limit: float | None = Field(default=None, gt=0)
    trim_losing_leg_pct: float = Field(0.0, ge=0.0, le=0.25)
    trim_price_limit: float | None = Field(default=None, gt=0)
    budget_from_realized_bank_vst: float = Field(0.0, ge=0.0)
    profit_trim_alloc_ratio: float = Field(0.70, ge=0.50, le=0.85)
    trail_winning_leg_bps: float | None = Field(default=None, ge=15.0, le=250.0)
    be_protect_price: float | None = Field(default=None, gt=0)
    exit_profit_target_vst: float = Field(25.0, ge=0.0, le=500.0)
    rationale: str = Field(..., min_length=8, max_length=220)

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        return _normalize_trading_symbol(value)

    @model_validator(mode="after")
    def _validate_policy_semantics(self) -> LockPolicyIntentV1:
        if self.mode == "PANIC_LOCK":
            self.target_net_delta = 0.0
            self.max_hedge_ratio = 1.0
        elif self.mode == "LOCK_RANGE_SCALP":
            if abs(self.target_net_delta) > 0.25:
                raise ValueError("LOCK_RANGE_SCALP requires |target_net_delta| <= 0.25.")
            if (
                self.scalp_upper_limit is not None
                and self.scalp_lower_limit is not None
                and self.scalp_upper_limit <= self.scalp_lower_limit
            ):
                raise ValueError("scalp_upper_limit must be strictly greater than scalp_lower_limit.")
        elif self.mode == "LOCK_TREND_UNLOCK":
            if self.trail_winning_leg_bps is None:
                raise ValueError("LOCK_TREND_UNLOCK requires trail_winning_leg_bps.")
        if self.trim_losing_leg_pct > 0.0 and self.budget_from_realized_bank_vst <= 0.0:
            raise ValueError("trim_losing_leg_pct > 0 requires budget_from_realized_bank_vst > 0.")
        return self


class TradeDecisionV2(BaseModel):
    """Stage 2 causal decision schema (reasoning fields strictly precede action)."""

    model_config = ConfigDict(extra="ignore")

    # 1. Causal analysis (strictly BEFORE action)
    regime_read: str = Field(..., min_length=8, max_length=400)
    primary_edge: str = Field(..., min_length=8, max_length=400)
    counter_thesis: str = Field(..., min_length=4, max_length=400)
    invalidation_price: float | None = Field(default=None, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_hold_blocker(cls, value: Any) -> Any:
        if isinstance(value, dict) and value.get("action") == "HOLD":
            # Repair raw provider codes while keeping typed callers subject to validation.
            blocker = value.get("hold_blocker_code", "NONE")
            if type(blocker) is str and blocker == "NONE":
                return {**value, "hold_blocker_code": "NEGATIVE_EV_NET"}
        return value

    @field_validator("regime_read", "primary_edge", "counter_thesis", mode="before")
    @classmethod
    def _truncate_reasoning_fields(cls, value: Any) -> Any:
        return _truncate_str_400(value)

    # 2. Strategic action
    action: Literal[
        "OPEN_LONG",
        "OPEN_SHORT",
        "CLOSE_LONG",
        "CLOSE_SHORT",
        "REDUCE",
        "HOLD",
        "SET_LOCK_POLICY",
    ]
    symbol: str = Field(..., min_length=4, max_length=20)
    hold_blocker_code: HoldBlockerCode = HoldBlockerCode.NONE
    thesis_status: Literal["NEW", "CONFIRMED", "WEAKENED", "INVALIDATED"] = "NEW"
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(default_factory=list, max_length=8)
    lock_policy: LockPolicyIntentV1 | None = None

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        return _normalize_trading_symbol(value)

    # 3. Order parameters
    order_type: Literal["MARKET", "LIMIT"] = "MARKET"
    entry_price: float | None = Field(default=None, gt=0)
    sl_price: float | None = Field(default=None, gt=0)
    tp_price: float | None = Field(default=None, gt=0)
    margin_vst: float | None = Field(default=None, gt=0)
    leverage: int | None = Field(default=None, ge=1, le=50)
    qty: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_causality_and_geometry(self) -> TradeDecisionV2:
        if self.action == "HOLD" and self.hold_blocker_code == HoldBlockerCode.NONE:
            raise ValueError(
                "Trade-or-Justify: HOLD requires a non-NONE hold_blocker_code."
            )
        if self.action == "SET_LOCK_POLICY" and self.lock_policy is None:
            raise ValueError("SET_LOCK_POLICY requires a valid lock_policy payload.")
        if self.action in ("OPEN_LONG", "OPEN_SHORT"):
            if self.sl_price is None or self.tp_price is None:
                raise ValueError(
                    "OPEN_LONG/OPEN_SHORT requires explicit sl_price and tp_price."
                )
            if self.order_type == "LIMIT" and self.entry_price is None:
                raise ValueError("LIMIT order requires explicit entry_price.")
            if self.entry_price is not None:
                if self.action == "OPEN_LONG" and not (
                    self.sl_price < self.entry_price < self.tp_price
                ):
                    raise ValueError(
                        "OPEN_LONG requires sl_price < entry_price < tp_price."
                    )
                if self.action == "OPEN_SHORT" and not (
                    self.tp_price < self.entry_price < self.sl_price
                ):
                    raise ValueError(
                        "OPEN_SHORT requires tp_price < entry_price < sl_price."
                    )
        return self

    def to_lean_decision_dict(
        self,
        decision_id: str,
        *,
        active_position_side: Literal["LONG", "SHORT"] | None = None,
    ) -> dict[str, Any]:
        """Convert to a dict compatible with contracts/lean.py::TradeDecision (extra='ignore')."""
        mapped_action: str = self.action
        if self.action == "REDUCE":
            if active_position_side == "SHORT":
                mapped_action = "CLOSE_SHORT"
            elif active_position_side == "LONG":
                mapped_action = "CLOSE_LONG"
            else:
                raise ValueError(
                    "REDUCE requires a known active_position_side ('LONG' or 'SHORT')."
                )
        return {
            "decision_id": decision_id,
            "symbol": self.symbol,
            "action": mapped_action,
            "order_type": self.order_type,
            "entry_price": self.entry_price,
            "stop_loss": self.sl_price,
            "take_profit": self.tp_price,
            "sl_price": self.sl_price,
            "tp_price": self.tp_price,
            "margin_vst": float(self.margin_vst) if self.margin_vst is not None else 0.0,
            "leverage": int(self.leverage) if self.leverage is not None else 1,
            "qty": self.qty,
            "confidence": self.confidence,
            "reason": f"[{self.thesis_status}] {self.primary_edge} | CT: {self.counter_thesis}",
        }


class DecisionEventV1(BaseModel):
    """Coalesced wakeup event emitted by EventDrivenWakeupGate."""

    model_config = ConfigDict(extra="ignore")

    event_id: str = Field(default_factory=lambda: f"ev-{uuid.uuid4().hex[:12]}")
    ts_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    symbols: list[str]
    reasons: list[str]
    priority: Literal["NORMAL", "CRITICAL"] = "NORMAL"
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)


class ForecastBundleV1(BaseModel):
    """Compact calibrated forecast packet (~250 tokens/pair) for LLM synthesis."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    horizon: Literal["5m", "15m", "1h"] = "15m"
    regime_probs: dict[str, float]  # {"UP": ..., "RANGE": ..., "DOWN": ...}
    regime_maturity: Literal["EARLY", "ESTABLISHED", "MATURE", "EXHAUSTION"]
    regime_entropy: float = Field(..., ge=0.0, le=1.0)
    cond_vol_bps: float = Field(..., ge=0.0)
    vol_zscore: float
    return_quantiles_bps: dict[str, float]  # q05..q95 (ACI-adjusted)
    barrier_probs: dict[str, float]  # up_first, down_first, neither
    expected_mfe_bps: dict[str, float]  # q50, q90
    expected_mae_bps: dict[str, float]  # q50, q90
    tsfm_disagreement: float | None = Field(None, ge=0.0, le=1.0)
    disagreement_level: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    aci_alpha_t: float = 0.20

    def to_compact_prompt_str(self) -> str:
        """Render a dense ~140-token FORECAST_V1 line avoiding JSON punctuation/digit bloat."""
        rp = self.regime_probs
        q = self.return_quantiles_bps
        bp = self.barrier_probs
        q_csv = ",".join(
            f"{q.get(k, 0.0):g}" for k in ("q05", "q10", "q25", "q50", "q75", "q90", "q95")
        )
        return (
            f"FORECAST_V1|{self.symbol}|{self.horizon}"
            f"|U/R/D={rp.get('UP', 0.0):.2f}/{rp.get('RANGE', 0.0):.2f}/{rp.get('DOWN', 0.0):.2f},{self.regime_maturity},ent={self.regime_entropy:.2f}"
            f"|vol={self.cond_vol_bps:.1f}bps,z={self.vol_zscore:+.2f}"
            f"|q_bps={q_csv}"
            f"|tb_u/n/d={bp.get('up_first', 0.0):.2f}/{bp.get('neither', 0.0):.2f}/{bp.get('down_first', 0.0):.2f}"
            f"|mfe={self.expected_mfe_bps.get('q50', 0.0):.1f}/{self.expected_mfe_bps.get('q90', 0.0):.1f}"
            f"|mae={self.expected_mae_bps.get('q50', 0.0):.1f}/{self.expected_mae_bps.get('q90', 0.0):.1f}"
            f"|aci={self.aci_alpha_t:.2f}"
        )


class ExternalAdvisoryV1(BaseModel):
    """Read-only global market intelligence packet (CoinGecko advisory, never execution price)."""

    model_config = ConfigDict(extra="ignore")

    source: Literal["coingecko"] = "coingecko"
    status: Literal["OK", "STALE", "UNAVAILABLE"] = "OK"
    fetched_ts_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    age_sec: float = Field(0.0, ge=0.0)
    total_market_cap_usd_b: float | None = None
    market_cap_change_24h_pct: float | None = None
    btc_dominance_pct: float | None = None
    eth_dominance_pct: float | None = None
    global_volume_24h_usd_b: float | None = None
    macro_regime_tag: Literal[
        "RISK_ON", "NEUTRAL", "RISK_OFF", "ALT_ROTATION", "BTC_DRAIN"
    ] = "NEUTRAL"
    asset_snapshots: dict[str, dict[str, float]] = Field(default_factory=dict)
    trending_symbols: list[str] = Field(default_factory=list, max_length=5)

    def to_compact_prompt_line(self) -> str:
        """Render ~40-65 token EXT_MACRO_V1 advisory line for P2."""
        if self.status == "UNAVAILABLE":
            return f"EXT_MACRO_V1|src={self.source}|st=UNAVAILABLE|age_m={int(self.age_sec / 60)}"
        mcap_s = (
            f"{round(self.total_market_cap_usd_b)}B"
            if self.total_market_cap_usd_b is not None
            else "N/A"
        )
        chg_s = (
            f"({self.market_cap_change_24h_pct:+.1f}%)"
            if self.market_cap_change_24h_pct is not None
            else ""
        )
        btcd_s = (
            f"{self.btc_dominance_pct:.1f}%"
            if self.btc_dominance_pct is not None
            else "N/A"
        )
        vol_s = (
            f"{round(self.global_volume_24h_usd_b)}B"
            if self.global_volume_24h_usd_b is not None
            else "N/A"
        )
        return (
            f"EXT_MACRO_V1|src={self.source}|st={self.status}|age_m={int(self.age_sec / 60)}"
            f"|mcap={mcap_s}{chg_s}|btcd={btcd_s}|ethd={self.eth_dominance_pct}%|vol24h={vol_s}|reg={self.macro_regime_tag}"
        )


class MarketFeatureSetV1(BaseModel):
    """Causal per-pair derivatives & BTC-beta cross-sectional feature packet (QE-06B)."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    oi_current: float | None = None
    oi_delta_1h_pct: float | None = None
    oi_delta_4h_pct: float | None = None
    oi_series_points: int = 0
    liqmap_used_real_oi: bool = False
    beta_to_btc: float = 1.0
    corr_to_btc: float = 0.0
    resid_alpha_last_bps: float = 0.0
    resid_alpha_4h_bps: float = 0.0
    btc_4h_regime: Literal["UP", "RANGE", "DOWN"] = "RANGE"
    btc_4h_p_down: float = 0.0
    btc_4h_p_up: float = 0.0

    def to_compact_prompt_line(self) -> str:
        """Render compact FEAT_V1 line for Stage-1/Stage-2 P2."""
        if self.oi_current is None:
            oi_s = "NA"
        elif abs(self.oi_current) >= 1e9:
            oi_s = f"{self.oi_current / 1e9:.2f}B"
        elif abs(self.oi_current) >= 1e6:
            oi_s = f"{self.oi_current / 1e6:.1f}M"
        elif abs(self.oi_current) >= 1e3:
            oi_s = f"{self.oi_current / 1e3:.1f}K"
        else:
            oi_s = f"{self.oi_current:.1f}"
        d1h_s = f"{self.oi_delta_1h_pct:+.1f}%" if self.oi_delta_1h_pct is not None else "NA"
        d4h_s = f"{self.oi_delta_4h_pct:+.1f}%" if self.oi_delta_4h_pct is not None else "NA"
        roi_s = "Y" if self.liqmap_used_real_oi else "N"
        return (
            f"FEAT_V1|{self.symbol.upper()}"
            f"|oi={oi_s}|d1h={d1h_s}|d4h={d4h_s}|real_oi={roi_s}"
            f"|beta={self.beta_to_btc:.2f}|corr={self.corr_to_btc:.2f}"
            f"|ra4h={self.resid_alpha_4h_bps:+.0f}bps"
            f"|btc4h={self.btc_4h_regime}"
        )


class ScenarioEvalV1(BaseModel):
    """Deterministic expected-value evaluation net of spread, maker/taker fees, slippage, and funding (QE-07)."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    direction: Literal["LONG", "SHORT"]
    recommended_order_type: Literal["MARKET", "LIMIT"]
    ev_net_market_bps: float
    ev_net_limit_filled_bps: float
    ev_uncond_limit_bps: float
    best_ev_bps: float
    payoff_ratio: float
    risk_asymmetry: float
    rt_cost_market_bps: float
    rt_cost_limit_bps: float
    passes_ev_floor: bool
    range_reversion_drift_bps: float = 0.0
    limit_fill_prob: float | None = None

    @property
    def is_range_edge_limit(self) -> bool:
        return (
            self.range_reversion_drift_bps > 0
            and self.ev_net_limit_filled_bps > 0
            and self.payoff_ratio >= 1.3
            and bool(self.limit_fill_prob)
        )

    def range_prompt_hint(self) -> str:
        if not self.is_range_edge_limit:
            return ""
        return (
            f"|REGIME_HINT=RANGE_EDGE_LIMIT:{self.direction}"
            f"/drift={self.range_reversion_drift_bps:.1f}bps"
            f"/fill_p={self.limit_fill_prob:.2f}/rt_cost={self.rt_cost_limit_bps:.1f}bps"
        )

    def to_compact_prompt_line(self) -> str:
        """Render ~28-35 token SCEN_DIR line."""
        return (
            f"SCEN_{self.direction}|{self.symbol.upper()}"
            f"|rec={self.recommended_order_type}"
            f"|ev={self.best_ev_bps:+.1f}bps"
            f"|mkt={self.ev_net_market_bps:+.1f}"
            f"|lmt={self.ev_net_limit_filled_bps:+.1f}"
            f"|pr={self.payoff_ratio:.2f}"
            f"|pass={'Y' if self.passes_ev_floor else 'N'}"
            f"{self.range_prompt_hint()}"
        )



class BarrierScenarioV2(BaseModel):
    """Dimensionally coherent Crank-Nicolson PDE barrier evaluation replacing 45m override."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    symbol: str
    direction: Literal["LONG", "SHORT"]
    drift_model: Literal["DECAYING_DRIFT", "ORNSTEIN_UHLENBECK"]
    recommended_order_type: Literal["LIMIT", "MARKET"]
    p_hit_tp: float = Field(..., ge=0.0, le=1.0)
    p_hit_sl: float = Field(..., ge=0.0, le=1.0)
    p_timeout: float = Field(..., ge=0.0, le=1.0)
    expected_hold_hours: float = Field(..., ge=0.0)
    ev_gross_bps: float
    win_cost_bps: float = Field(..., ge=0.0)
    lose_cost_bps: float = Field(..., ge=0.0)
    limit_fill_prob: float = Field(..., ge=0.0, le=1.0)
    ev_net_market_bps: float
    ev_net_limit_filled_bps: float
    ev_uncond_limit_bps: float
    best_ev_bps: float
    passes_ev_floor: bool

class MicrostructureFlowV1(BaseModel):
    """Causal real-time orderflow & liquidity packet sourced strictly from Mainnet Signal Feed."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    symbol: str
    signal_feed_source: Literal["BINGX_MAINNET_WS", "BYBIT_PUBLIC_WS", "HISTORICAL_PROXY"] = (
        "BINGX_MAINNET_WS"
    )
    ofi5_z: float = 0.0
    imbalance_weighted: float = Field(0.0, ge=-1.0, le=1.0)
    cvd_usd_5m: float = 0.0
    cvd_ratio_60s: float = Field(0.0, ge=-1.0, le=1.0)
    cvd_z_5m: float = 0.0
    vpin_pct: float = Field(50.0, ge=0.0, le=100.0)
    vpin_tier: Literal["L", "M", "H"] = "M"
    hawkes_ratio: float = Field(1.0, ge=0.0)
    absorption_score: float = Field(0.0, ge=0.0, le=1.0)
    absorption_side: Literal["NONE", "BID", "ASK"] = "NONE"
    nearest_bid_wall_px: float | None = None
    nearest_bid_wall_age_sec: float | None = None
    nearest_ask_wall_px: float | None = None
    nearest_ask_wall_age_sec: float | None = None

    def to_compact_prompt_line(self) -> str:
        """Render canonical FLOW_V1 wire line for Stage-1/Stage-2 prompts."""

        def _fmt_wall(px: float | None, age: float | None) -> str:
            if px is None or px <= 0:
                return "NA"
            age_s = 0 if age is None else max(0, int(round(age)))
            return f"{px:g}({age_s}s)"

        cvd_k = self.cvd_usd_5m / 1000.0
        abs_val = self.absorption_side if self.absorption_side in ("BID", "ASK") else "NONE"
        return (
            f"FLOW_V1|{self.symbol.upper()}"
            f"|ofi5={self.ofi5_z:+.1f}z"
            f"|imbW={self.imbalance_weighted:+.2f}"
            f"|cvd5m={self.cvd_z_5m:+.1f}z({cvd_k:+.0f}k)"
            f"|vpin={self.vpin_pct:.0f}%({self.vpin_tier})"
            f"|hawk={self.hawkes_ratio:.1f}x"
            f"|wallB={_fmt_wall(self.nearest_bid_wall_px, self.nearest_bid_wall_age_sec)}"
            f"|wallA={_fmt_wall(self.nearest_ask_wall_px, self.nearest_ask_wall_age_sec)}"
            f"|abs={abs_val}"
        )


class SymbolScenariosV1(BaseModel):
    """Paired LONG and SHORT ScenarioEvalV1 evaluations for one symbol."""

    model_config = ConfigDict(extra="ignore")

    symbol: str
    long_eval: ScenarioEvalV1
    short_eval: ScenarioEvalV1

    def best_direction(self) -> ScenarioEvalV1:
        return (
            self.long_eval
            if self.long_eval.best_ev_bps >= self.short_eval.best_ev_bps
            else self.short_eval
        )

    def to_compact_prompt_line(self) -> str:
        """Render compact ~35-40 SP-token SCEN_V1 line for Stage-1/Stage-2 P2."""
        le = self.long_eval
        se = self.short_eval
        return (
            f"SCEN_V1|{self.symbol.upper()}"
            f"|L:ev={le.best_ev_bps:+.1f}/rec={le.recommended_order_type}/pass={'Y' if le.passes_ev_floor else 'N'}"
            f"|S:ev={se.best_ev_bps:+.1f}/rec={se.recommended_order_type}/pass={'Y' if se.passes_ev_floor else 'N'}"
            f"{le.range_prompt_hint()}{se.range_prompt_hint()}"
        )


class CritiqueVerdictV1(BaseModel):
    """Post-Stage-2 local Adversarial Critic structured verdict (QE-09)."""

    model_config = ConfigDict(extra="ignore")

    approved: bool
    severity: Literal["PASS", "WARN", "VETO_DATA_CONFLICT"]
    counter_thesis_risk: str = Field(default="", max_length=400)
    suggested_size_mult: float = Field(default=1.0, ge=0.25, le=1.0)

    @field_validator("counter_thesis_risk", mode="before")
    @classmethod
    def _truncate_counter_thesis_risk(cls, value: Any) -> Any:
        if value is None:
            return ""
        return _truncate_str_400(value)


__all__ = [
    "BarrierScenarioV2",
    "CritiqueVerdictV1",
    "DecisionAuditV1",
    "DecisionEventV1",
    "ExternalAdvisoryV1",
    "ForecastBundleV1",
    "HoldBlockerCode",
    "MicrostructureFlowV1",
    "MarketFeatureSetV1",
    "RequestStatus",
    "ScenarioEvalV1",
    "ScreeningDecisionV1",
    "SymbolScenariosV1",
    "ThinkingLevel",
    "TradeDecisionV2",
    "TransportChannel",
    "UsageRecordV1",
]
