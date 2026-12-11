"""3-tier Role-based LLM Router (GPU Gemma-4-PTQ + CPU Qwen3.5-4B + Cloud Hydrogen-Medium).

Routes multimodal / screening tasks to the GPU endpoint (``127.0.0.1:8081``),
text-only risk-critic / tactical-operator tasks to the CPU endpoint
(``127.0.0.1:8082``), and selective Stage-2 arbitration / verification to the
cloud ``hydrogen-medium`` tier with deterministic local VETO guards,
``asyncio.gather()`` parallel fan-out, and fail-closed degradation semantics.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence
import uuid

import httpx
from pydantic import BaseModel

from quantum_edge_core.contracts.optimization import (
    RequestStatus,
    ThinkingLevel,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
from quantum_edge_ml.model_router.backends.transport import (
    AgyProxyTransport,
    LLMRequest,
    LLMResponse,
    LLMTransport,
)
from quantum_edge_ml.model_router.deterministic_risk_context import (
    build_deterministic_risk_brief,
    format_deterministic_risk_brief,
    inject_deterministic_risk_brief,
)
from quantum_edge_ml.model_router.router.budgets import BudgetConfig, TeacherBudgets
from quantum_edge_ml.model_router.usage_ledger import UsageLedger, estimate_direct_api_usd

if TYPE_CHECKING:
    from quantum_edge_core.contracts.optimization import LocalArenaRole

LocalEndpointId = Literal["gpu", "cpu"]
EndpointId = Literal["gpu", "cpu", "cloud"]

DEFAULT_GPU_URL = "http://127.0.0.1:8081"
DEFAULT_CPU_URL = "http://127.0.0.1:8082"
DEFAULT_CLOUD_URL = "http://127.0.0.1:8045/v1"
DEFAULT_GPU_MODEL = "gemma-4-e4b-it-q4_k_m"
DEFAULT_CPU_MODEL = "qwen3.5-4b"
DEFAULT_CLOUD_MODEL = "gemini-4-hydrogen-medium"


class VisionNotSupportedOnEndpointError(ValueError):
    """Raised when an image-bearing request is routed to a text-only endpoint."""


@dataclass(frozen=True, slots=True)
class RoleEndpointBinding:
    """Static or configured mapping from an agent role to a local inference endpoint."""

    role: str
    endpoint: LocalEndpointId
    base_url: str
    model_name: str
    supports_vision: bool
    fallback_endpoint: LocalEndpointId | None = None


DEFAULT_ROLE_ENDPOINT_MAP: dict[str, RoleEndpointBinding] = {
    "stage1_screener": RoleEndpointBinding(
        role="stage1_screener",
        endpoint="gpu",
        base_url=DEFAULT_GPU_URL,
        model_name=DEFAULT_GPU_MODEL,
        supports_vision=True,
        fallback_endpoint="cpu",
    ),
    "vision_analyst": RoleEndpointBinding(
        role="vision_analyst",
        endpoint="gpu",
        base_url=DEFAULT_GPU_URL,
        model_name=DEFAULT_GPU_MODEL,
        supports_vision=True,
        fallback_endpoint=None,
    ),
    "adversarial_critic": RoleEndpointBinding(
        role="adversarial_critic",
        endpoint="cpu",
        base_url=DEFAULT_CPU_URL,
        model_name=DEFAULT_CPU_MODEL,
        supports_vision=False,
        fallback_endpoint="gpu",
    ),
    "tactical_operator": RoleEndpointBinding(
        role="tactical_operator",
        endpoint="cpu",
        base_url=DEFAULT_CPU_URL,
        model_name=DEFAULT_CPU_MODEL,
        supports_vision=False,
        fallback_endpoint="gpu",
    ),
}


def _parse_bool_env(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True, slots=True)
class DualLocalRouterConfig:
    """Configuration for the 3-tier GPU + CPU + Cloud local/arbitration topology."""

    gpu_url: str = DEFAULT_GPU_URL
    cpu_url: str = DEFAULT_CPU_URL
    dual_enabled: bool = True
    gpu_model: str = DEFAULT_GPU_MODEL
    cpu_model: str = DEFAULT_CPU_MODEL
    gpu_max_vram_mib: int = 7372
    gpu_timeout_sec: float = 12.0
    cpu_timeout_sec: float = 20.0
    enable_thinking: bool = False
    allow_strip_images_on_cpu_fallback: bool = False
    seed: int | None = None
    temperature: float = 0.1
    cloud_model: str = DEFAULT_CLOUD_MODEL
    cloud_escalation_enabled: bool = True
    cloud_url: str = DEFAULT_CLOUD_URL
    cloud_timeout_sec: float = 30.0
    cloud_min_confidence: float = 0.65
    cloud_high_risk_leverage_threshold: float = 25.0
    cloud_max_requests_per_day: int = 200
    cloud_max_tokens_per_day: int = 200_000

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DualLocalRouterConfig:
        src = os.environ if env is None else env
        return cls(
            gpu_url=str(src.get("QE_LLM_GPU_URL") or DEFAULT_GPU_URL).strip().rstrip("/"),
            cpu_url=str(src.get("QE_LLM_CPU_URL") or DEFAULT_CPU_URL).strip().rstrip("/"),
            dual_enabled=_parse_bool_env(src.get("QE_LLM_DUAL_ENABLED"), True),
            gpu_model=str(src.get("QE_LLM_GPU_MODEL") or DEFAULT_GPU_MODEL).strip(),
            cpu_model=str(src.get("QE_LLM_CPU_MODEL") or DEFAULT_CPU_MODEL).strip(),
            gpu_max_vram_mib=int(src.get("QE_LLM_GPU_MAX_VRAM_MIB") or 7372),
            gpu_timeout_sec=float(src.get("QE_LLM_GPU_TIMEOUT_SEC") or 12.0),
            cpu_timeout_sec=float(src.get("QE_LLM_CPU_TIMEOUT_SEC") or 20.0),
            enable_thinking=_parse_bool_env(src.get("QE_LLM_ENABLE_THINKING"), False),
            allow_strip_images_on_cpu_fallback=_parse_bool_env(
                src.get("QE_LLM_ALLOW_STRIP_IMAGES_ON_CPU_FALLBACK"), False
            ),
            cloud_model=str(src.get("QE_LLM_CLOUD_MODEL") or DEFAULT_CLOUD_MODEL).strip(),
            cloud_escalation_enabled=_parse_bool_env(
                src.get("QE_LLM_CLOUD_ESCALATION_ENABLED"), True
            ),
            cloud_url=str(
                src.get("QE_LLM_CLOUD_URL") or src.get("AGY_PROXY_URL") or DEFAULT_CLOUD_URL
            )
            .strip()
            .rstrip("/"),
            cloud_timeout_sec=float(src.get("QE_LLM_CLOUD_TIMEOUT_SEC") or 30.0),
            cloud_min_confidence=float(src.get("QE_LLM_CLOUD_MIN_CONFIDENCE") or 0.65),
            cloud_high_risk_leverage_threshold=float(
                src.get("QE_LLM_CLOUD_HIGH_RISK_LEV") or 25.0
            ),
            cloud_max_requests_per_day=int(src.get("QE_LLM_CLOUD_MAX_REQ_PER_DAY") or 200),
            cloud_max_tokens_per_day=int(
                src.get("QE_LLM_CLOUD_MAX_TOKENS_PER_DAY") or 200_000
            ),
        )


@dataclass(slots=True)
class DualRouterResult:
    """Structured outcome returned by ``DualLocalModelRouter`` calls."""

    role: str
    endpoint: Literal["gpu", "cpu", "cloud", "none"]
    model_name: str
    ok: bool
    response: LLMResponse | None = None
    text: str = ""
    fallback_used: bool = False
    degraded_mode: bool = False
    fail_closed: bool = False
    error_code: str | None = None
    error_detail: str | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParallelVisionCriticResult:
    """Combined response & per-backend latency breakdown for parallel GPU+CPU execution."""

    vision_result: DualRouterResult
    critic_result: DualRouterResult
    gpu_ms: float
    cpu_ms: float
    wall_ms: float
    risk_brief: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CloudEscalationDecision:
    """Deterministic cloud escalation verdict produced before any cloud network call."""

    escalate: bool
    reason_code: str
    vetoed_locally: bool = False
    cloud_model: str = DEFAULT_CLOUD_MODEL
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ThreeTierArbitrationResult:
    """End-to-end GPU + CPU + optional Cloud Stage-2 arbitration result."""

    parallel_result: ParallelVisionCriticResult
    escalation_decision: CloudEscalationDecision
    cloud_result: DualRouterResult | None
    cloud_called: bool
    vetoed_locally: bool
    final_approved: bool
    fail_closed: bool
    wall_ms: float


def _message_has_image_url(msg: Any) -> bool:
    if not isinstance(msg, Mapping):
        return False
    content = msg.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        for block in content:
            if isinstance(block, Mapping):
                if block.get("type") == "image_url" or "image_url" in block:
                    return True
    return False


def _request_contains_images(req: LLMRequest) -> bool:
    if req.images:
        return True
    if req.extra_messages:
        return any(_message_has_image_url(msg) for msg in req.extra_messages)
    return False


def _strip_images_from_request(req: LLMRequest) -> LLMRequest:
    cleaned_extra: list[dict[str, Any]] | None = None
    if req.extra_messages is not None:
        cleaned_extra = []
        for msg in req.extra_messages:
            msg_copy = dict(msg)
            content = msg_copy.get("content")
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                msg_copy["content"] = [
                    block
                    for block in content
                    if not (
                        isinstance(block, Mapping)
                        and (block.get("type") == "image_url" or "image_url" in block)
                    )
                ]
            cleaned_extra.append(msg_copy)
    return replace(req, images=[], extra_messages=cleaned_extra)


def _safe_parse_json_dict(raw_text: str) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    try:
        obj = json.loads(txt)
        return dict(obj) if isinstance(obj, Mapping) else None
    except Exception:
        return None


def evaluate_deterministic_pre_veto(
    risk_brief: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Hard deterministic Python Pre-Veto BEFORE invoking local critic (:8082) or cloud.

    Triggers when:
      - `liq_before_sl` is True -> `DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL`
      - `positive_ev_after_costs` is False, `passes_ev_floor` is False,
        or `net_r_multiple < 1.0` -> `DETERMINISTIC_PRE_VETO_NEG_EV`
    """
    if risk_brief is None:
        return False, None
    if bool(risk_brief.get("liq_before_sl")):
        return True, "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL"
    if risk_brief.get("positive_ev_after_costs") is False:
        return True, "DETERMINISTIC_PRE_VETO_NEG_EV"
    if risk_brief.get("passes_ev_floor") is False:
        return True, "DETERMINISTIC_PRE_VETO_NEG_EV"
    net_r = risk_brief.get("net_r_multiple")
    if net_r is not None:
        try:
            if float(net_r) < 1.0:
                return True, "DETERMINISTIC_PRE_VETO_NEG_EV"
        except (TypeError, ValueError):
            pass
    return False, None


def evaluate_cloud_escalation_policy(
    *,
    risk_brief: Mapping[str, Any] | None = None,
    gpu_recommends_entry: bool = False,
    gpu_confidence: float = 0.0,
    cpu_approved: bool = True,
    cpu_size_mult: float = 1.0,
    leverage: float | int = 50,
    cloud_escalation_enabled: bool = True,
    cloud_model: str = DEFAULT_CLOUD_MODEL,
    confidence_threshold: float = 0.65,
    high_risk_leverage_threshold: float = 25.0,
) -> CloudEscalationDecision:
    """Deterministic Stage-2 cloud escalation policy with zero-token local VETO."""
    eff_leverage = float(leverage)
    if risk_brief is not None:
        pre_veto, pre_code = evaluate_deterministic_pre_veto(risk_brief)
        if pre_veto:
            is_liq = pre_code == "DETERMINISTIC_PRE_VETO_LIQ_BEFORE_SL"
            return CloudEscalationDecision(
                escalate=False,
                reason_code="LOCAL_VETO_LIQ_BEFORE_SL" if is_liq else "LOCAL_VETO_NON_POSITIVE_EV",
                vetoed_locally=True,
                cloud_model=cloud_model,
                details={
                    "pre_veto_code": pre_code,
                    "liq_before_sl": is_liq,
                    "positive_ev_after_costs": not is_liq,
                },
            )
        if risk_brief.get("leverage") is not None:
            eff_leverage = float(risk_brief["leverage"])

    if not cloud_escalation_enabled:
        return CloudEscalationDecision(
            escalate=False,
            reason_code="CLOUD_ESCALATION_DISABLED",
            vetoed_locally=False,
            cloud_model=cloud_model,
        )

    conf = float(gpu_confidence)
    if not gpu_recommends_entry:
        return CloudEscalationDecision(
            escalate=False,
            reason_code="NO_GPU_ENTRY_RECOMMENDATION",
            vetoed_locally=False,
            cloud_model=cloud_model,
        )
    if conf < float(confidence_threshold):
        return CloudEscalationDecision(
            escalate=False,
            reason_code="GPU_CONFIDENCE_BELOW_THRESHOLD",
            vetoed_locally=False,
            cloud_model=cloud_model,
            details={"gpu_confidence": conf, "threshold": float(confidence_threshold)},
        )

    size_mult = float(cpu_size_mult)
    if (not bool(cpu_approved)) or size_mult < 1.0:
        return CloudEscalationDecision(
            escalate=True,
            reason_code="GPU_CPU_DISAGREEMENT_OR_SIZE_DOWN",
            vetoed_locally=False,
            cloud_model=cloud_model,
            details={
                "gpu_confidence": conf,
                "cpu_approved": bool(cpu_approved),
                "cpu_size_mult": size_mult,
                "leverage": eff_leverage,
            },
        )

    if eff_leverage >= float(high_risk_leverage_threshold):
        return CloudEscalationDecision(
            escalate=True,
            reason_code="HIGH_RISK_50X_STAGE2_VERIFICATION",
            vetoed_locally=False,
            cloud_model=cloud_model,
            details={
                "gpu_confidence": conf,
                "cpu_approved": True,
                "cpu_size_mult": size_mult,
                "leverage": eff_leverage,
            },
        )

    return CloudEscalationDecision(
        escalate=False,
        reason_code="LOCAL_CONSENSUS_LOW_RISK_NO_ESCALATION",
        vetoed_locally=False,
        cloud_model=cloud_model,
        details={"leverage": eff_leverage, "gpu_confidence": conf},
    )


class DualLocalModelRouter:
    """3-tier router coordinating GPU multimodal, CPU critic/operator, and Cloud arbiter."""

    def __init__(
        self,
        config: DualLocalRouterConfig | None = None,
        *,
        ledger: UsageLedger | None = None,
        gpu_transport: LocalLlamaCppTransport | None = None,
        cpu_transport: LocalLlamaCppTransport | None = None,
        cloud_transport: LLMTransport | None = None,
        gpu_http_transport: httpx.AsyncBaseTransport | None = None,
        cpu_http_transport: httpx.AsyncBaseTransport | None = None,
        cloud_http_transport: httpx.AsyncBaseTransport | None = None,
        gpu_vram_reader: Callable[[], int] | None = None,
        cpu_vram_reader: Callable[[], int] | None = None,
        cloud_budget: TeacherBudgets | None = None,
        role_map: Mapping[str, RoleEndpointBinding] | None = None,
    ) -> None:
        self.config = config or DualLocalRouterConfig.from_env()
        self._owns_ledger = ledger is None
        self.ledger = ledger or UsageLedger(
            get_ram_tmp_dir("model_router") / "dual_local_usage.sqlite3"
        )

        self.gpu_transport = gpu_transport or LocalLlamaCppTransport(
            base_url=self.config.gpu_url,
            model_name=self.config.gpu_model,
            usage_ledger=self.ledger,
            timeout_sec=self.config.gpu_timeout_sec,
            max_vram_mib=self.config.gpu_max_vram_mib,
            enable_thinking=self.config.enable_thinking,
            http_transport=gpu_http_transport,
            vram_reader=gpu_vram_reader,
            seed=self.config.seed,
            temperature=self.config.temperature,
        )
        # CPU inference (--n-gpu-layers 0) uses 0 MiB VRAM; default vram_reader avoids nvidia-smi block.
        self.cpu_transport = cpu_transport or LocalLlamaCppTransport(
            base_url=self.config.cpu_url,
            model_name=self.config.cpu_model,
            usage_ledger=self.ledger,
            timeout_sec=self.config.cpu_timeout_sec,
            max_vram_mib=0,
            enable_thinking=self.config.enable_thinking,
            http_transport=cpu_http_transport,
            vram_reader=cpu_vram_reader or (lambda: 0),
            seed=self.config.seed,
            temperature=self.config.temperature,
        )

        self._owns_cloud_http_client = False
        self._cloud_http_client: httpx.AsyncClient | None = None
        if cloud_transport is not None:
            self.cloud_transport: LLMTransport = cloud_transport
        else:
            if cloud_http_transport is not None:
                self._cloud_http_client = httpx.AsyncClient(
                    transport=cloud_http_transport,
                    timeout=httpx.Timeout(self.config.cloud_timeout_sec, connect=2.0),
                )
                self._owns_cloud_http_client = True
            self.cloud_transport = AgyProxyTransport(
                ledger=self.ledger,
                base_url=self.config.cloud_url,
                http_client=self._cloud_http_client,
                record_to_ledger=True,
            )

        if cloud_budget is not None:
            self.cloud_budget = cloud_budget
        else:
            budget_dir = (
                Path(self.ledger.db_path).parent
                if getattr(self.ledger, "db_path", None) is not None
                else get_ram_tmp_dir("model_router")
            )
            self.cloud_budget = TeacherBudgets(
                path=budget_dir / "cloud_teacher_budgets.json",
                config=BudgetConfig(
                    max_requests_per_day=self.config.cloud_max_requests_per_day,
                    max_tokens_per_day=self.config.cloud_max_tokens_per_day,
                ),
                ledger=None,
            )

        self.role_map: dict[str, RoleEndpointBinding] = self._build_role_map(role_map)
        self._tier_calls: dict[str, int] = {"gpu": 0, "cpu": 0, "cloud": 0}
        self._tier_latencies_ms: dict[str, list[float]] = {"gpu": [], "cpu": [], "cloud": []}
        self._deterministic_local_vetos: int = 0
        self._fail_closed_events: int = 0
        self._peak_vram_mib: float = 0.0

    def record_tier_call(self, tier: Literal["gpu", "cpu", "cloud"], latency_ms: float) -> None:
        if tier in self._tier_calls:
            self._tier_calls[tier] += 1
            self._tier_latencies_ms[tier].append(round(float(latency_ms), 3))
        if tier == "gpu":
            used_vram, _ = self.gpu_transport.check_vram_headroom_mib()
            if used_vram > 0:
                self._peak_vram_mib = max(self._peak_vram_mib, float(used_vram))

    def record_deterministic_veto(self) -> None:
        self._deterministic_local_vetos += 1

    def record_fail_closed(self) -> None:
        self._fail_closed_events += 1

    @staticmethod
    def _percentiles(values: Sequence[float]) -> tuple[float | None, float | None]:
        if not values:
            return None, None
        s = sorted(float(v) for v in values)
        n = len(s)
        p50 = s[min(n - 1, int(round(0.50 * (n - 1))))]
        p95 = s[min(n - 1, int(round(0.95 * (n - 1))))]
        return round(p50, 2), round(p95, 2)

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return RAM-only 3-tier router call counts, p50/p95 latencies, vetos, and VRAM peak."""
        gpu_p50, gpu_p95 = self._percentiles(self._tier_latencies_ms["gpu"])
        cpu_p50, cpu_p95 = self._percentiles(self._tier_latencies_ms["cpu"])
        cloud_p50, cloud_p95 = self._percentiles(self._tier_latencies_ms["cloud"])
        used_vram, _ = self.gpu_transport.check_vram_headroom_mib()
        if used_vram > 0:
            self._peak_vram_mib = max(self._peak_vram_mib, float(used_vram))
        return {
            "dual_enabled": bool(self.config.dual_enabled),
            "gpu_url": self.config.gpu_url,
            "gpu_model": self.config.gpu_model,
            "gpu_calls": self._tier_calls["gpu"],
            "gpu_p50_ms": gpu_p50,
            "gpu_p95_ms": gpu_p95,
            "cpu_url": self.config.cpu_url,
            "cpu_model": self.config.cpu_model,
            "cpu_calls": self._tier_calls["cpu"],
            "cpu_p50_ms": cpu_p50,
            "cpu_p95_ms": cpu_p95,
            "cloud_url": self.config.cloud_url,
            "cloud_model": self.config.cloud_model,
            "cloud_calls": self._tier_calls["cloud"],
            "cloud_p50_ms": cloud_p50,
            "cloud_p95_ms": cloud_p95,
            "deterministic_local_vetos": self._deterministic_local_vetos,
            "fail_closed_events": self._fail_closed_events,
            "peak_vram_mib": round(float(self._peak_vram_mib), 1),
        }

    def _build_role_map(
        self,
        override: Mapping[str, RoleEndpointBinding] | None,
    ) -> dict[str, RoleEndpointBinding]:
        source = DEFAULT_ROLE_ENDPOINT_MAP if override is None else override
        resolved: dict[str, RoleEndpointBinding] = {}
        for role_name, b in source.items():
            eff_endpoint: LocalEndpointId = b.endpoint
            eff_fallback = b.fallback_endpoint
            if not self.config.dual_enabled and eff_endpoint == "cpu":
                eff_endpoint = "gpu"
                eff_fallback = None
            if eff_endpoint == "gpu":
                resolved[role_name] = RoleEndpointBinding(
                    role=role_name,
                    endpoint="gpu",
                    base_url=self.config.gpu_url,
                    model_name=self.config.gpu_model,
                    supports_vision=True,
                    fallback_endpoint=eff_fallback if self.config.dual_enabled else None,
                )
            else:
                resolved[role_name] = RoleEndpointBinding(
                    role=role_name,
                    endpoint="cpu",
                    base_url=self.config.cpu_url,
                    model_name=self.config.cpu_model,
                    supports_vision=False,
                    fallback_endpoint=eff_fallback,
                )
        return resolved

    def resolve_binding(self, role: LocalArenaRole | str) -> RoleEndpointBinding:
        key = str(role or "").strip()
        if key not in self.role_map:
            raise ValueError(
                f"Unknown local LLM role {role!r}; expected one of {sorted(self.role_map)}"
            )
        return self.role_map[key]

    def _transport_for(self, endpoint: LocalEndpointId) -> LocalLlamaCppTransport:
        return self.gpu_transport if endpoint == "gpu" else self.cpu_transport

    def _supports_vision(self, endpoint: LocalEndpointId) -> bool:
        return endpoint == "gpu"

    async def _dispatch_to_endpoint(
        self,
        endpoint: LocalEndpointId,
        req: LLMRequest,
    ) -> LLMResponse:
        if not self._supports_vision(endpoint) and _request_contains_images(req):
            raise VisionNotSupportedOnEndpointError(
                f"Blocked attempt to dispatch image_url/images to text-only endpoint '{endpoint}' "
                f"({self._transport_for(endpoint).base_url})."
            )
        transport = self._transport_for(endpoint)
        target_req = replace(req, model=transport.model_name)
        return await transport.generate(target_req)

    def should_escalate_to_cloud(
        self,
        *,
        risk_brief: Mapping[str, Any] | None = None,
        gpu_recommends_entry: bool = False,
        gpu_confidence: float = 0.0,
        cpu_approved: bool = True,
        cpu_size_mult: float = 1.0,
        leverage: float | int = 50,
        confidence_threshold: float | None = None,
        high_risk_leverage_threshold: float | None = None,
    ) -> CloudEscalationDecision:
        """Evaluate deterministic Stage-2 cloud escalation policy for ``hydrogen-medium``."""
        return evaluate_cloud_escalation_policy(
            risk_brief=risk_brief,
            gpu_recommends_entry=gpu_recommends_entry,
            gpu_confidence=gpu_confidence,
            cpu_approved=cpu_approved,
            cpu_size_mult=cpu_size_mult,
            leverage=leverage,
            cloud_escalation_enabled=self.config.cloud_escalation_enabled,
            cloud_model=self.config.cloud_model,
            confidence_threshold=(
                self.config.cloud_min_confidence
                if confidence_threshold is None
                else float(confidence_threshold)
            ),
            high_risk_leverage_threshold=(
                self.config.cloud_high_risk_leverage_threshold
                if high_risk_leverage_threshold is None
                else float(high_risk_leverage_threshold)
            ),
        )

    async def escalate_to_cloud(
        self,
        req: LLMRequest,
        *,
        risk_brief: Mapping[str, Any] | None = None,
        escalation_reason: str = "STAGE2_CLOUD_VERIFICATION",
    ) -> DualRouterResult:
        """Invoke cloud arbiter (``hydrogen-medium``) with budget guard, RAM ledger & fail-closed."""
        t0 = time.perf_counter()
        eff_req = replace(
            req,
            model=self.config.cloud_model,
            thinking_level=ThinkingLevel.MEDIUM,
            timeout_sec=(
                float(req.timeout_sec)
                if req.timeout_sec and float(req.timeout_sec) > 0.0
                else self.config.cloud_timeout_sec
            ),
        )
        if risk_brief is not None:
            eff_req = inject_deterministic_risk_brief(eff_req, risk_brief)

        meta: dict[str, Any] = {
            "provider_tag": TransportChannel.AGY_CLI_PROXY.value,
            "cloud_model": self.config.cloud_model,
            "escalation_reason": escalation_reason,
        }
        if not self.config.cloud_escalation_enabled:
            return DualRouterResult(
                role="cloud_arbiter",
                endpoint="none",
                model_name=self.config.cloud_model,
                ok=False,
                fail_closed=True,
                degraded_mode=True,
                error_code="CLOUD_ESCALATION_DISABLED",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metadata=meta,
            )

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tokens_est = max(1, (len(eff_req.system_instruction) + len(eff_req.combined_user_text)) // 4)
        if not self.cloud_budget.can_use(now_utc, tokens_est):
            rec = UsageRecordV1(
                record_id=f"cloud-bgt-{uuid.uuid4().hex[:14]}",
                decision_id=eff_req.decision_id,
                stage=eff_req.stage,
                transport=TransportChannel.AGY_CLI_PROXY,
                model_provider_id=self.config.cloud_model,
                agy_alias=self.config.cloud_model,
                thinking_level=ThinkingLevel.MEDIUM,
                request_status=RequestStatus.QUOTA_REACHED,
                error_code="CLOUD_BUDGET_EXHAUSTED",
                input_chars=len(eff_req.system_instruction) + len(eff_req.combined_user_text),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                timeout_ms=eff_req.timeout_sec * 1000.0,
                snapshot_id=eff_req.snapshot_id,
            )
            self.ledger.record_usage(rec)
            return DualRouterResult(
                role="cloud_arbiter",
                endpoint="none",
                model_name=self.config.cloud_model,
                ok=False,
                fail_closed=True,
                degraded_mode=True,
                error_code="CLOUD_BUDGET_EXHAUSTED",
                error_detail="Daily cloud teacher request/token budget exhausted.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metadata={**meta, "usage_record_id": rec.record_id},
            )

        try:
            resp = await self.cloud_transport.generate(eff_req)
            tokens_used = (
                int(resp.usage.total_tokens)
                if resp.usage.total_tokens is not None
                else tokens_est + max(1, len(resp.text) // 4)
            )
            self.cloud_budget.record(now_utc, tokens_used)
            est_usd = estimate_direct_api_usd(resp.usage.model_provider_id, resp.usage.iecu)
            if est_usd is None:
                est_usd = estimate_direct_api_usd(self.config.cloud_model, resp.usage.iecu)
            meta.update(
                {
                    "provider_tag": resp.usage.transport.value,
                    "model_provider_id": resp.usage.model_provider_id,
                    "agy_alias": resp.usage.agy_alias,
                    "iecu": resp.usage.iecu,
                    "estimated_cost_usd": est_usd,
                    "usage_record_id": resp.usage.record_id,
                }
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.record_tier_call("cloud", lat_ms)
            return DualRouterResult(
                role="cloud_arbiter",
                endpoint="cloud",
                model_name=resp.usage.model_provider_id,
                ok=True,
                response=resp,
                text=resp.text,
                fallback_used=False,
                degraded_mode=False,
                fail_closed=False,
                latency_ms=lat_ms,
                metadata=meta,
            )
        except Exception as exc:
            self.record_fail_closed()
            err_code = (
                "CLOUD_TIMEOUT_FAIL_CLOSED"
                if isinstance(exc, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError))
                else "CLOUD_UNAVAILABLE_FAIL_CLOSED"
            )
            return DualRouterResult(
                role="cloud_arbiter",
                endpoint="none",
                model_name=self.config.cloud_model,
                ok=False,
                response=None,
                text="",
                fallback_used=False,
                degraded_mode=True,
                fail_closed=True,
                error_code=err_code,
                error_detail=f"{type(exc).__name__}: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                metadata=meta,
            )

    async def generate_for_role(
        self,
        role: LocalArenaRole | str,
        req: LLMRequest,
        *,
        allow_strip_images: bool | None = None,
        reroute_vision_to_gpu: bool = False,
        risk_brief: Mapping[str, Any] | None = None,
        risk_brief_params: Mapping[str, Any] | None = None,
    ) -> DualRouterResult:
        """Route ``req`` according to ``role`` with vision guards and fail-closed fallback."""
        binding = self.resolve_binding(role)
        eff_strip = (
            self.config.allow_strip_images_on_cpu_fallback
            if allow_strip_images is None
            else bool(allow_strip_images)
        )

        effective_req = req
        computed_brief: dict[str, Any] | None = None
        if risk_brief is not None:
            computed_brief = dict(risk_brief)
        elif risk_brief_params is not None:
            computed_brief = build_deterministic_risk_brief(**dict(risk_brief_params))
        if computed_brief is not None and role in ("adversarial_critic", "tactical_operator"):
            effective_req = inject_deterministic_risk_brief(effective_req, computed_brief)

        target_endpoint: LocalEndpointId = binding.endpoint
        meta: dict[str, Any] = {
            "primary_endpoint": binding.endpoint,
            "role": binding.role,
        }
        if computed_brief is not None:
            meta["deterministic_risk_brief"] = computed_brief

        if _request_contains_images(effective_req) and not self._supports_vision(target_endpoint):
            if reroute_vision_to_gpu:
                target_endpoint = "gpu"
                meta["rerouted_vision_to_gpu"] = True
            elif eff_strip:
                effective_req = _strip_images_from_request(effective_req)
                meta["images_stripped"] = True
            else:
                raise VisionNotSupportedOnEndpointError(
                    f"Role '{binding.role}' maps to text-only endpoint '{target_endpoint}' "
                    f"({binding.base_url}) with supports_vision=False; images/image_url are forbidden."
                )

        t0 = time.perf_counter()
        primary_transport = self._transport_for(target_endpoint)
        try:
            resp = await self._dispatch_to_endpoint(target_endpoint, effective_req)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.record_tier_call(target_endpoint, lat_ms)
            return DualRouterResult(
                role=binding.role,
                endpoint=target_endpoint,
                model_name=primary_transport.model_name,
                ok=True,
                response=resp,
                text=resp.text,
                fallback_used=False,
                degraded_mode=bool(meta.get("rerouted_vision_to_gpu") or meta.get("images_stripped")),
                fail_closed=False,
                latency_ms=lat_ms,
                metadata=meta,
            )
        except VisionNotSupportedOnEndpointError:
            raise
        except Exception as primary_exc:
            meta["primary_error"] = f"{type(primary_exc).__name__}: {primary_exc}"
            fallback_ep = binding.fallback_endpoint
            if binding.role == "vision_analyst" or fallback_ep is None or fallback_ep == target_endpoint:
                return DualRouterResult(
                    role=binding.role,
                    endpoint="none",
                    model_name=primary_transport.model_name,
                    ok=False,
                    response=None,
                    text="",
                    fallback_used=False,
                    degraded_mode=True,
                    fail_closed=True,
                    error_code=(
                        "GPU_VISION_UNAVAILABLE_FAIL_CLOSED"
                        if binding.role == "vision_analyst"
                        else "LOCAL_ENDPOINT_UNAVAILABLE_FAIL_CLOSED"
                    ),
                    error_detail=meta["primary_error"],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metadata={**meta, "blocked_cpu_fallback": binding.role == "vision_analyst"},
                )

            fb_req = effective_req
            if not self._supports_vision(fallback_ep) and _request_contains_images(fb_req):
                if not eff_strip:
                    return DualRouterResult(
                        role=binding.role,
                        endpoint="none",
                        model_name=primary_transport.model_name,
                        ok=False,
                        response=None,
                        text="",
                        fallback_used=False,
                        degraded_mode=True,
                        fail_closed=True,
                        error_code="GPU_VISION_UNAVAILABLE_FAIL_CLOSED",
                        error_detail=meta["primary_error"],
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        metadata={**meta, "blocked_cpu_fallback": True, "reason": "images_present"},
                    )
                fb_req = _strip_images_from_request(fb_req)
                meta["images_stripped"] = True

            fb_transport = self._transport_for(fallback_ep)
            try:
                fb_resp = await self._dispatch_to_endpoint(fallback_ep, fb_req)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self.record_tier_call(fallback_ep, lat_ms)
                meta["fallback_endpoint"] = fallback_ep
                return DualRouterResult(
                    role=binding.role,
                    endpoint=fallback_ep,
                    model_name=fb_transport.model_name,
                    ok=True,
                    response=fb_resp,
                    text=fb_resp.text,
                    fallback_used=True,
                    degraded_mode=True,
                    fail_closed=False,
                    latency_ms=lat_ms,
                    metadata=meta,
                )
            except Exception as fb_exc:
                fb_err = f"{type(fb_exc).__name__}: {fb_exc}"
                meta["fallback_error"] = fb_err
                return DualRouterResult(
                    role=binding.role,
                    endpoint="none",
                    model_name=fb_transport.model_name,
                    ok=False,
                    response=None,
                    text="",
                    fallback_used=True,
                    degraded_mode=True,
                    fail_closed=True,
                    error_code="ALL_LOCAL_ENDPOINTS_UNAVAILABLE",
                    error_detail=f"{meta['primary_error']} | fallback({fallback_ep}): {fb_err}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    metadata=meta,
                )

    async def infer_structured_for_role(
        self,
        role: LocalArenaRole | str,
        req: LLMRequest,
        response_model: type[BaseModel],
        **kwargs: Any,
    ) -> tuple[BaseModel | None, DualRouterResult]:
        """Run ``generate_for_role`` with JSON schema enforcement and parse ``response_model``."""
        schema_req = replace(
            req,
            response_schema=req.response_schema or response_model.model_json_schema(),
        )
        res = await self.generate_for_role(role, schema_req, **kwargs)
        if not res.ok:
            return None, res
        parsed = response_model.model_validate_json(res.text)
        return parsed, res

    async def run_parallel_vision_and_critic(
        self,
        vision_req: LLMRequest,
        critic_req: LLMRequest,
        *,
        risk_brief: Mapping[str, Any] | None = None,
        risk_brief_params: Mapping[str, Any] | None = None,
    ) -> ParallelVisionCriticResult:
        """Execute multimodal ``vision_analyst`` (GPU) and ``adversarial_critic`` (CPU) concurrently."""
        computed_brief: dict[str, Any] | None = None
        if risk_brief is not None:
            computed_brief = dict(risk_brief)
        elif risk_brief_params is not None:
            computed_brief = build_deterministic_risk_brief(**dict(risk_brief_params))

        async def _run_vision() -> tuple[DualRouterResult, float]:
            t0 = time.perf_counter()
            res = await self.generate_for_role("vision_analyst", vision_req)
            return res, round((time.perf_counter() - t0) * 1000.0, 3)

        async def _run_critic() -> tuple[DualRouterResult, float]:
            t0 = time.perf_counter()
            res = await self.generate_for_role(
                "adversarial_critic",
                critic_req,
                risk_brief=computed_brief,
            )
            return res, round((time.perf_counter() - t0) * 1000.0, 3)

        t_wall = time.perf_counter()
        (vision_res, gpu_ms), (critic_res, cpu_ms) = await asyncio.gather(
            _run_vision(),
            _run_critic(),
        )
        wall_ms = round((time.perf_counter() - t_wall) * 1000.0, 3)
        return ParallelVisionCriticResult(
            vision_result=vision_res,
            critic_result=critic_res,
            gpu_ms=gpu_ms,
            cpu_ms=cpu_ms,
            wall_ms=wall_ms,
            risk_brief=computed_brief,
        )

    async def run_three_tier_arbitration(
        self,
        vision_req: LLMRequest,
        critic_req: LLMRequest,
        *,
        cloud_req: LLMRequest | None = None,
        risk_brief: Mapping[str, Any] | None = None,
        risk_brief_params: Mapping[str, Any] | None = None,
        gpu_recommends_entry: bool | None = None,
        gpu_confidence: float | None = None,
        cpu_approved: bool | None = None,
        cpu_size_mult: float | None = None,
        leverage: float | int = 50,
    ) -> ThreeTierArbitrationResult:
        """Run GPU + CPU in parallel, enforce deterministic local VETO, and escalate to Cloud if needed."""
        t_wall = time.perf_counter()
        computed_brief: dict[str, Any] | None = None
        if risk_brief is not None:
            computed_brief = dict(risk_brief)
        elif risk_brief_params is not None:
            computed_brief = build_deterministic_risk_brief(**dict(risk_brief_params))

        eff_lev = (
            float(computed_brief["leverage"])
            if computed_brief is not None and computed_brief.get("leverage") is not None
            else float(leverage)
        )

        # Deterministic Python Pre-Veto BEFORE invoking local critic (:8082) or cloud (0 critic + 0 cloud calls).
        pre_veto, pre_code = evaluate_deterministic_pre_veto(computed_brief)
        if pre_veto:
            self.record_deterministic_veto()
            veto_res = DualRouterResult(
                role="adversarial_critic",
                endpoint="none",
                model_name="deterministic_pre_veto",
                ok=False,
                fail_closed=True,
                error_code=pre_code,
                error_detail=f"Blocked by deterministic pre-veto ({pre_code}) with 0 critic and 0 cloud calls",
                latency_ms=0.0,
            )
            par = ParallelVisionCriticResult(
                vision_result=DualRouterResult(
                    role="vision_analyst",
                    endpoint="none",
                    model_name="deterministic_pre_veto",
                    ok=False,
                    fail_closed=True,
                    error_code=pre_code,
                    latency_ms=0.0,
                ),
                critic_result=veto_res,
                gpu_ms=0.0,
                cpu_ms=0.0,
                wall_ms=0.0,
                risk_brief=computed_brief,
            )
            esc = self.should_escalate_to_cloud(
                risk_brief=computed_brief,
                gpu_recommends_entry=bool(gpu_recommends_entry),
                gpu_confidence=float(gpu_confidence or 0.0),
                cpu_approved=False,
                cpu_size_mult=0.0,
                leverage=eff_lev,
            )
            return ThreeTierArbitrationResult(
                parallel_result=par,
                escalation_decision=esc,
                cloud_result=None,
                cloud_called=False,
                vetoed_locally=True,
                final_approved=False,
                fail_closed=True,
                wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            )

        par = await self.run_parallel_vision_and_critic(
            vision_req,
            critic_req,
            risk_brief=computed_brief,
        )

        # Fail-closed if local vision_analyst failed closed
        if not par.vision_result.ok or not par.critic_result.ok:
            esc = CloudEscalationDecision(
                escalate=False,
                reason_code="LOCAL_ENDPOINT_FAIL_CLOSED",
                vetoed_locally=False,
                cloud_model=self.config.cloud_model,
            )
            return ThreeTierArbitrationResult(
                parallel_result=par,
                escalation_decision=esc,
                cloud_result=None,
                cloud_called=False,
                vetoed_locally=False,
                final_approved=False,
                fail_closed=True,
                wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            )

        v_json = _safe_parse_json_dict(par.vision_result.text) or {}
        c_json = _safe_parse_json_dict(par.critic_result.text) or {}

        if gpu_recommends_entry is None:
            raw_act = str(
                v_json.get("action")
                or v_json.get("stage1_action")
                or ("ENTRY" if v_json.get("recommends_entry") else "HOLD")
            ).upper()
            eff_gpu_entry = raw_act in ("DRILL_DOWN", "OPEN_LONG", "OPEN_SHORT", "BUY", "SELL", "ENTRY")
        else:
            eff_gpu_entry = bool(gpu_recommends_entry)

        eff_gpu_conf = (
            float(v_json.get("confidence", 0.0))
            if gpu_confidence is None
            else float(gpu_confidence)
        )
        eff_cpu_approved = (
            bool(c_json.get("approved", False))
            if cpu_approved is None
            else bool(cpu_approved)
        )
        eff_cpu_size = (
            float(c_json.get("suggested_size_mult", 1.0 if eff_cpu_approved else 0.0))
            if cpu_size_mult is None
            else float(cpu_size_mult)
        )

        esc = self.should_escalate_to_cloud(
            risk_brief=computed_brief,
            gpu_recommends_entry=eff_gpu_entry,
            gpu_confidence=eff_gpu_conf,
            cpu_approved=eff_cpu_approved,
            cpu_size_mult=eff_cpu_size,
            leverage=eff_lev,
        )

        if not esc.escalate:
            final_ok = bool(eff_gpu_entry and eff_cpu_approved and not esc.vetoed_locally)
            return ThreeTierArbitrationResult(
                parallel_result=par,
                escalation_decision=esc,
                cloud_result=None,
                cloud_called=False,
                vetoed_locally=esc.vetoed_locally,
                final_approved=final_ok,
                fail_closed=False,
                wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            )

        if cloud_req is None:
            brief_line = (
                format_deterministic_risk_brief(computed_brief)
                if computed_brief is not None
                else "NO_RISK_BRIEF"
            )
            eff_cloud_req = LLMRequest(
                decision_id=critic_req.decision_id,
                stage="stage2_drill",
                model=self.config.cloud_model,
                system_instruction=(
                    "You are the Stage-2 Cloud Arbiter (hydrogen-medium). "
                    "Return JSON with {'approved': bool, 'action': str, 'rationale': str}."
                ),
                p2_dynamic_tail=(
                    f"ESCALATION_REASON={esc.reason_code}\n"
                    f"GPU_VERDICT={par.vision_result.text}\n"
                    f"CPU_CRITIC={par.critic_result.text}\n"
                    f"{brief_line}"
                ),
                thinking_level=ThinkingLevel.MEDIUM,
                timeout_sec=self.config.cloud_timeout_sec,
                snapshot_id=critic_req.snapshot_id,
            )
            cloud_res = await self.escalate_to_cloud(
                eff_cloud_req,
                risk_brief=None,  # Already embedded in eff_cloud_req
                escalation_reason=esc.reason_code,
            )
        else:
            cloud_res = await self.escalate_to_cloud(
                cloud_req,
                risk_brief=computed_brief,
                escalation_reason=esc.reason_code,
            )

        if not cloud_res.ok:
            return ThreeTierArbitrationResult(
                parallel_result=par,
                escalation_decision=esc,
                cloud_result=cloud_res,
                cloud_called=True,
                vetoed_locally=False,
                final_approved=False,
                fail_closed=True,
                wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            )

        cloud_json = _safe_parse_json_dict(cloud_res.text) or {}
        if "approved" in cloud_json:
            cloud_approved = bool(cloud_json["approved"])
        else:
            c_act = str(cloud_json.get("action") or "HOLD").upper()
            cloud_approved = c_act in ("OPEN_LONG", "OPEN_SHORT", "BUY", "SELL", "APPROVE")

        return ThreeTierArbitrationResult(
            parallel_result=par,
            escalation_decision=esc,
            cloud_result=cloud_res,
            cloud_called=True,
            vetoed_locally=False,
            final_approved=cloud_approved,
            fail_closed=False,
            wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
        )

    async def health_check(self, timeout_sec: float = 1.5) -> dict[LocalEndpointId, bool]:
        gpu_ok, cpu_ok = await asyncio.gather(
            self.gpu_transport.health_check(timeout_sec=timeout_sec),
            self.cpu_transport.health_check(timeout_sec=timeout_sec),
        )
        return {"gpu": bool(gpu_ok), "cpu": bool(cpu_ok)}

    async def close(self) -> None:
        await self.gpu_transport.close()
        await self.cpu_transport.close()
        await self.cloud_transport.close()
        if self._owns_cloud_http_client and self._cloud_http_client is not None:
            await self._cloud_http_client.aclose()
        if self._owns_ledger:
            self.ledger.close()


__all__ = [
    "CloudEscalationDecision",
    "DEFAULT_CLOUD_MODEL",
    "DEFAULT_CLOUD_URL",
    "DEFAULT_CPU_MODEL",
    "DEFAULT_CPU_URL",
    "DEFAULT_GPU_MODEL",
    "DEFAULT_GPU_URL",
    "DEFAULT_ROLE_ENDPOINT_MAP",
    "DualLocalModelRouter",
    "DualLocalRouterConfig",
    "DualRouterResult",
    "EndpointId",
    "LocalEndpointId",
    "ParallelVisionCriticResult",
    "RoleEndpointBinding",
    "ThreeTierArbitrationResult",
    "VisionNotSupportedOnEndpointError",
    "evaluate_cloud_escalation_policy",
]
