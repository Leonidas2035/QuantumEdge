"""Local llama-server OpenAI-compatible GBNF transport for RTX 4060 8 GB (QE-09 / Wave 2).

Provides zero-cloud-quota (``iecu = 0.0``) local inference for Stage-1 cross-asset
screening and post-Stage-2 Adversarial Critic validation with:
  - Strict GBNF ``response_format={"type": "json_schema", ...}`` enforcement
  - ``chat_template_kwargs={"enable_thinking": False}`` to prevent Qwen3.5 ``<think>`` leaks
  - ``cache_prompt=True`` + ``timings.cache_n`` KV-cache telemetry into ``UsageLedger``
  - Non-blocking ``asyncio.to_thread`` RTX 4060 8 GB VRAM headroom guard with 30s TTL cache
  - 3-strike / 30s cooldown Circuit Breaker (``LOCAL_LLM_CIRCUIT_OPEN``) preventing connection-storm loops
  - First-class ``httpx.AsyncBaseTransport`` and ``clock_fn`` injection for 100% offline testing
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
import subprocess
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, TypeVar

import httpx
from pydantic import BaseModel

import quantum_edge_core.execution.storage_policy as _storage_policy  # noqa: F401
from quantum_edge_core.contracts.optimization import (
    RequestStatus,
    ScreeningDecisionV1,
    ThinkingLevel,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_ml.model_router.backends.transport import (
    ImageAttachment,
    LLMRequest,
    LLMResponse,
    LLMTransport,
)

if TYPE_CHECKING:
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger

logger = logging.getLogger("quantum_edge_ml.model_router.backends.local_llamacpp")

LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT = """Screen every pair, both LONG and SHORT. Output one JSON object.
DRILL_DOWN if any side qualifies: net EV >= 8 bps or favorable triple-barrier probability >= 0.58;
HTF and BTC_LEADER 4h agree with that side, ADX >= 22 and di_diff positive for LONG or negative for SHORT.
Reject REJECT_HTF_BETA_CONFLICT. Require a passive LIMIT entry or spread <= 6 bps.
Select the strongest qualifying side's exact input symbol, even when other pairs fail.
MANAGE_OPEN_POSITION for an open leg approaching or breaching invalidation_price or changing regime.
HOLD if nothing qualifies, the market is flat without edge, or all slots are occupied with healthy theses.
Use null symbol and a specific non-NONE blocker for HOLD. Use <=12 words and <=90 characters per text field.
Examples (symbols illustrative):
{"stage1_action":"DRILL_DOWN","candidate_symbol":"ETHUSDT","hold_blocker_code":"NONE","market_regime_summary":"Uptrend","candidate_rationale":"Aligned positive EV","thesis_status":"NEW","confidence":0.9}
{"stage1_action":"HOLD","candidate_symbol":null,"hold_blocker_code":"NEGATIVE_EV_NET","market_regime_summary":"Range","candidate_rationale":"No positive edge","thesis_status":"CONFIRMED","confidence":0.9}"""


TModel = TypeVar("TModel", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MULTI_THINK_BLOCK_RE = re.compile(
    r"(?:<think>(?P<qwen>.*?)</think>"
    r"|\[THINK\](?P<ministral>.*?)\[/THINK\]"
    r"|<\|channel>thought(?P<gemma_ch>.*?)<channel\|>"
    r"|<\|thought\|>(?P<gemma_th>.*?)<\|/thought\|>)",
    re.DOTALL | re.IGNORECASE,
)
_MULTI_THINK_OPEN_RE = re.compile(
    r"(?:<think>|\[THINK\]|<\|channel>thought|<\|thought\|>)",
    re.IGNORECASE,
)
_MULTI_THINK_ANY_RE = re.compile(
    r"(?:</?think>|\[/?THINK\]|<\|channel>thought|<channel\|>|<\|/?thought\|>)",
    re.IGNORECASE,
)


class LocalLlamaCppTransport(LLMTransport):
    """Canonical ``LLMTransport`` adapter over local ``llama-server`` (``127.0.0.1:8081``)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        model_name: str = "qwen3.5-4b-q4_k_m",
        usage_ledger: UsageLedger | None = None,
        timeout_sec: float = 12.0,
        max_vram_mib: int = 7372,
        enable_thinking: bool = False,
        http_transport: httpx.AsyncBaseTransport | None = None,
        *,
        ledger: UsageLedger | None = None,
        vram_reader: Callable[[], int] | None = None,
        seed: int | None = None,
        temperature: float = 0.1,
        cb_failure_threshold: int = 3,
        cb_cooldown_sec: float = 30.0,
        vram_cache_ttl_sec: float = 30.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if hasattr(base_url, "record_usage") and usage_ledger is None and ledger is None:
            eff_ledger: Any = base_url
            eff_base_url = "http://127.0.0.1:8081/v1"
        else:
            eff_ledger = usage_ledger if usage_ledger is not None else ledger
            eff_base_url = str(base_url)

        super().__init__(eff_ledger)  # type: ignore[arg-type]
        self.base_url = eff_base_url.rstrip("/")
        self.model_name = str(model_name)
        self.timeout_sec = float(timeout_sec)
        self.max_vram_mib = int(max_vram_mib)
        self.enable_thinking = bool(enable_thinking)
        self._vram_reader = vram_reader
        self.seed = seed
        self.temperature = float(temperature)
        self.cb_failure_threshold = max(1, int(cb_failure_threshold))
        self.cb_cooldown_sec = max(0.0, float(cb_cooldown_sec))
        self.vram_cache_ttl_sec = max(0.0, float(vram_cache_ttl_sec))
        self._clock_fn = clock_fn

        self._consecutive_failures: int = 0
        self._cb_open_until: float = 0.0
        self._cb_half_open: bool = False

        self._vram_cached_value: tuple[int, bool] | None = None
        self._vram_cached_at: float = -1e12
        self.vram_probe_calls: int = 0

        self._http = httpx.AsyncClient(
            transport=http_transport,
            timeout=httpx.Timeout(self.timeout_sec, connect=min(2.0, self.timeout_sec)),
        )
        self.last_had_think_tags: bool = False
        self.think_tag_leaks_count: int = 0
        self.last_timings: dict[str, Any] = {}
        self.last_reasoning_content: str | None = None

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def is_circuit_open(self) -> bool:
        return bool(self._cb_open_until > 0.0 and float(self._clock_fn()) < self._cb_open_until)

    @property
    def circuit_state(self) -> Literal["CLOSED", "OPEN", "HALF_OPEN"]:
        if self._cb_open_until > 0.0:
            if float(self._clock_fn()) < self._cb_open_until:
                return "OPEN"
            return "HALF_OPEN"
        return "HALF_OPEN" if self._cb_half_open else "CLOSED"

    def reset_circuit_breaker(self) -> None:
        self._consecutive_failures = 0
        self._cb_open_until = 0.0
        self._cb_half_open = False

    def bind_arena_session(self, expected_dir: Path | str, session_salt: str) -> None:
        self.workdir = Path(expected_dir).resolve()
        self.session_salt = session_salt

    def assert_isolated_cwd(self, expected_dir: Path | str) -> None:
        if getattr(self, "workdir", None) != Path(expected_dir).resolve():
            raise RuntimeError("ARENA_ISOLATION_FAILED: local transport directory")

    @property
    def _root_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    @property
    def _chat_completions_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    async def erase_kv_slots(self, timeout_sec: float = 3.0) -> tuple[int, Literal["ERASED", "FAILED"]]:
        erased = 0
        try:
            response = await self._http.get(f"{self._root_url}/slots", timeout=timeout_sec)
            slots = response.json() if response.status_code == 200 else [{"id": 0}]
            if not isinstance(slots, list) or not slots:
                return 0, "FAILED"
            for slot in slots:
                sid = slot.get("id") if isinstance(slot, dict) else slot
                if not isinstance(sid, int) or sid < 0:
                    return erased, "FAILED"
                result = await self._http.post(
                    f"{self._root_url}/slots/{sid}",
                    params={"action": "erase"},
                    timeout=timeout_sec,
                )
                if result.status_code != 200:
                    return erased, "FAILED"
                erased += 1
            return erased, "ERASED"
        except Exception:
            return erased, "FAILED"

    def _probe_vram_sync(self) -> tuple[int, bool]:
        self.vram_probe_calls += 1
        if self._vram_reader is not None:
            try:
                used = int(self._vram_reader())
                return used, (used <= self.max_vram_mib if used >= 0 else True)
            except Exception:
                return -1, True
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return -1, True
            first_line = proc.stdout.strip().splitlines()[0].strip()
            used_mib = int(float(first_line))
            return used_mib, (used_mib <= self.max_vram_mib)
        except Exception:
            return -1, True

    def check_vram_headroom_mib(self) -> tuple[int, bool]:
        """Query GPU memory used in MiB (cached for ``vram_cache_ttl_sec``); fail-soft ``(-1, True)``."""
        now = float(self._clock_fn())
        if (
            self._vram_cached_value is not None
            and self.vram_cache_ttl_sec > 0.0
            and (now - self._vram_cached_at) < self.vram_cache_ttl_sec
        ):
            return self._vram_cached_value
        res = self._probe_vram_sync()
        self._vram_cached_value = res
        self._vram_cached_at = now
        return res

    async def check_vram_headroom_mib_async(self) -> tuple[int, bool]:
        """Non-blocking async VRAM probe backed by ``asyncio.to_thread`` and 30s TTL cache."""
        now = float(self._clock_fn())
        if (
            self._vram_cached_value is not None
            and self.vram_cache_ttl_sec > 0.0
            and (now - self._vram_cached_at) < self.vram_cache_ttl_sec
        ):
            return self._vram_cached_value
        if self._vram_reader is not None:
            res = self._probe_vram_sync()
        else:
            res = await asyncio.to_thread(self._probe_vram_sync)
        self._vram_cached_value = res
        self._vram_cached_at = float(self._clock_fn())
        return res

    def check_vram_guard(self, *, force_refresh: bool = False) -> int:
        """Enforce hard VRAM ceiling (<= max_vram_mib); raise RuntimeError('VRAM_GUARD_EXCEEDED:...') on breach."""
        if force_refresh:
            self._vram_cached_value = None
        used_vram, vram_ok = self.check_vram_headroom_mib()
        if not vram_ok:
            raise RuntimeError(f"VRAM_GUARD_EXCEEDED:{used_vram}>{self.max_vram_mib}")
        return used_vram

    async def health_check(self, timeout_sec: float = 1.5) -> bool:
        """Probe ``llama-server`` ``/health`` endpoint without raising exceptions."""
        for url in (f"{self._root_url}/health", f"{self.base_url}/health"):
            try:
                resp = await self._http.get(url, timeout=timeout_sec)
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        st = str(body.get("status", "ok")).lower()
                        return st in ("ok", "healthy")
                    except Exception:
                        return True
                if resp.status_code != 404:
                    return False
            except Exception:
                return False
        return False

    def _record_usage_safe(self, rec: UsageRecordV1) -> None:
        if self.ledger is not None:
            self.ledger.record_usage(rec)

    @staticmethod
    def _is_circuit_trip_error(exc: Exception) -> bool:
        if isinstance(
            exc,
            (
                httpx.ConnectError,
                httpx.TimeoutException,
                httpx.TransportError,
                ConnectionError,
                TimeoutError,
                asyncio.TimeoutError,
                OSError,
            ),
        ):
            return True
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500:
            return True
        return False

    def _record_circuit_failure(self, exc: Exception, *, was_half_open: bool) -> None:
        self._consecutive_failures += 1
        if was_half_open or self._consecutive_failures >= self.cb_failure_threshold:
            self._cb_open_until = float(self._clock_fn()) + self.cb_cooldown_sec
            self._cb_half_open = False
            logger.warning(
                "LocalLlamaCppTransport circuit breaker OPEN for %.1fs after %d consecutive failures (%s)",
                self.cb_cooldown_sec,
                self._consecutive_failures,
                exc,
            )

    @staticmethod
    def _extract_reasoning_blocks(raw_text: str) -> str | None:
        parts: list[str] = []
        for match in _MULTI_THINK_BLOCK_RE.finditer(raw_text):
            for grp in ("qwen", "ministral", "gemma_ch", "gemma_th"):
                val = match.group(grp)
                if val is not None and val.strip():
                    parts.append(val.strip())
        remainder = _MULTI_THINK_BLOCK_RE.sub("", raw_text)
        open_match = _MULTI_THINK_OPEN_RE.search(remainder)
        if open_match is not None:
            tail = remainder[open_match.end():].strip()
            if tail:
                parts.append(tail)
        return "\n".join(parts) if parts else None

    @staticmethod
    def _strip_and_inspect_think_tags(raw_text: str) -> tuple[str, bool]:
        had_think = bool(_MULTI_THINK_ANY_RE.search(raw_text))
        if not had_think:
            return raw_text, False
        cleaned = _MULTI_THINK_BLOCK_RE.sub("", raw_text)
        open_match = _MULTI_THINK_OPEN_RE.search(cleaned)
        if open_match is not None:
            cleaned = cleaned[: open_match.start()]
        cleaned = _MULTI_THINK_ANY_RE.sub("", cleaned)
        return cleaned.strip(), True

    async def generate(self, req: LLMRequest) -> LLMResponse:
        now_mono = float(self._clock_fn())
        half_open_probe = False
        if self._cb_open_until > 0.0:
            if now_mono < self._cb_open_until:
                raise RuntimeError("LOCAL_LLM_CIRCUIT_OPEN")
            self._cb_half_open = True
            half_open_probe = True

        rec_id = f"lcpp-{uuid.uuid4().hex[:16]}"
        effective_model = self.model_name or req.model
        effective_timeout = (
            float(req.timeout_sec)
            if (req.timeout_sec is not None and float(req.timeout_sec) > 0.0)
            else self.timeout_sec
        )
        t0 = time.perf_counter()
        user_text = req.combined_user_text
        input_chars = len(req.system_instruction) + len(user_text)

        used_vram, vram_ok = await self.check_vram_headroom_mib_async()
        if not vram_ok:
            err_code = f"VRAM_GUARD_EXCEEDED:{used_vram}>{self.max_vram_mib}"
            self._record_usage_safe(
                UsageRecordV1(
                    record_id=rec_id,
                    decision_id=req.decision_id,
                    stage=req.stage,
                    transport=TransportChannel.LOCAL_LLAMACPP,
                    model_provider_id=effective_model,
                    thinking_level=ThinkingLevel.LOW,
                    request_status=RequestStatus.ERROR,
                    error_code=err_code,
                    retry_of=req.retry_of,
                    input_chars=input_chars,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    timeout_ms=effective_timeout * 1000.0,
                    is_censored=False,
                    prefix_hash=req.prefix_hash,
                    context_hash=req.context_hash,
                    snapshot_id=req.snapshot_id,
                )
            )
            raise RuntimeError(err_code)

        max_tok = min(
            max(512 if req.stage == "stage2_drill" else 64, int(req.max_output_tokens or 512)),
            2048,
        )
        system_instruction = req.system_instruction
        if req.stage == "stage2_drill":
            system_instruction += (
                "\nCheck order geometry before emitting JSON. OPEN_LONG requires "
                "sl_price < entry_price < tp_price. OPEN_SHORT requires "
                "tp_price < entry_price < sl_price. For HOLD provide a non-NONE "
                "hold_blocker_code. Use the input prices and explicit numeric levels."
            )
        if req.images:
            user_content: Any = [{"type": "text", "text": user_text}]
            for img in req.images:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{img.mime_type};base64,{img.to_b64()}"
                        },
                    }
                )
        else:
            user_content = user_text

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ]
        if req.extra_messages:
            messages.extend(dict(m) for m in req.extra_messages)

        DETERMINISTIC_STAGES = ("stage1_screen", "adversarial_critic")
        if req.stage in DETERMINISTIC_STAGES:
            eff_temperature = 0.0 if req.temperature is None else float(req.temperature)
            eff_seed = (42 if self.seed is None else int(self.seed)) if req.seed is None else int(req.seed)
        else:
            eff_temperature = self.temperature if req.temperature is None else float(req.temperature)
            eff_seed = self.seed if req.seed is None else int(req.seed)

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "temperature": eff_temperature,
            "top_p": 0.9,
            "max_tokens": max_tok,
            "stream": False,
            "cache_prompt": bool(req.cache_prompt),
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if eff_seed is not None:
            payload["seed"] = int(eff_seed)
        if req.tools:
            payload["tools"] = list(req.tools)
            payload["tool_choice"] = (
                req.tool_choice if req.tool_choice is not None else "auto"
            )
            payload["parallel_tool_calls"] = False
        if req.response_schema is not None:
            raw_title = str(req.response_schema.get("title") or f"{req.stage}_schema")
            safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", raw_title)[:64] or "structured_output"
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": safe_name,
                    "strict": True,
                    "schema": req.response_schema,
                },
            }

        try:
            resp = await self._http.post(
                self._chat_completions_url,
                json=payload,
                timeout=effective_timeout,
            )
            if resp.status_code >= 400:
                body_excerpt = (resp.text or "").strip()[:500]
                err_msg = (
                    f"HTTP {resp.status_code} from {self._chat_completions_url}: "
                    f"{body_excerpt or resp.reason_phrase}"
                )
                raise httpx.HTTPStatusError(err_msg, request=resp.request, response=resp)
            data = resp.json()
            msg = data["choices"][0]["message"]
            raw_text = str(msg.get("content") or "")
            raw_reasoning = msg.get("reasoning_content")
            reasoning_text: str | None = (
                str(raw_reasoning) if raw_reasoning is not None else None
            )
            raw_tool_calls = msg.get("tool_calls")
            parsed_tool_calls: list[dict[str, Any]] = (
                [dict(tc) for tc in raw_tool_calls if isinstance(tc, dict)]
                if isinstance(raw_tool_calls, list)
                else []
            )

            stripped_text, had_think = self._strip_and_inspect_think_tags(raw_text)
            if not self.enable_thinking:
                cleaned_text = stripped_text
                self.last_had_think_tags = had_think
                if had_think:
                    self.think_tag_leaks_count += 1
            else:
                self.last_had_think_tags = had_think
                if had_think:
                    self.think_tag_leaks_count += 1
                    if reasoning_text is None:
                        reasoning_text = self._extract_reasoning_blocks(raw_text)
                    cleaned_text = stripped_text if req.response_schema is not None else raw_text
                else:
                    cleaned_text = raw_text
            self.last_reasoning_content = reasoning_text

            if req.response_schema is not None and not parsed_tool_calls:
                try:
                    json.loads(cleaned_text)
                except Exception as json_exc:
                    raise ValueError(
                        f"INVALID_LOCAL_JSON_OUTPUT(had_think={self.last_had_think_tags}): {json_exc}"
                    ) from json_exc

            u = data.get("usage") or {}
            timings = data.get("timings") or {}
            p_det = u.get("prompt_tokens_details") or {}
            c_det = u.get("completion_tokens_details") or {}

            cache_raw = (
                timings.get("cache_n")
                if timings.get("cache_n") is not None
                else p_det.get("cached_tokens")
            )
            cache_tok = int(cache_raw) if cache_raw is not None else None

            prompt_raw = u.get("prompt_tokens")
            if prompt_raw is None and timings.get("prompt_n") is not None:
                prompt_raw = int(timings["prompt_n"]) + int(cache_tok or 0)
            prompt_tok = int(prompt_raw) if prompt_raw is not None else None
            if prompt_tok is not None and cache_tok is not None and prompt_tok < cache_tok:
                prompt_tok = prompt_tok + cache_tok

            comp_raw = (
                u.get("completion_tokens")
                if u.get("completion_tokens") is not None
                else timings.get("predicted_n")
            )
            comp_tok = int(comp_raw) if comp_raw is not None else None
            think_raw = c_det.get("reasoning_tokens")
            think_tok = (
                int(think_raw)
                if think_raw is not None
                else (0 if comp_tok is not None else None)
            )
            tot_raw = u.get("total_tokens")
            if tot_raw is None and prompt_tok is not None and comp_tok is not None:
                tot_tok: int | None = prompt_tok + comp_tok
            elif tot_raw is not None:
                tot_tok = int(tot_raw)
            else:
                tot_tok = None

            self.reset_circuit_breaker()

            usage = UsageRecordV1(
                record_id=rec_id,
                decision_id=req.decision_id,
                stage=req.stage,
                transport=TransportChannel.LOCAL_LLAMACPP,
                model_provider_id=effective_model,
                thinking_level=ThinkingLevel.LOW,
                request_status=RequestStatus.OK,
                retry_of=req.retry_of,
                provider_input_tokens=prompt_tok,
                cache_read_tokens=cache_tok if prompt_tok is not None else None,
                output_tokens=comp_tok,
                thinking_tokens=think_tok,
                total_tokens=tot_tok,
                input_chars=input_chars,
                output_chars=len(cleaned_text),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                timeout_ms=effective_timeout * 1000.0,
                is_censored=False,
                prefix_hash=req.prefix_hash,
                context_hash=req.context_hash,
                snapshot_id=req.snapshot_id,
            )
            timings_summary: dict[str, Any] = {}
            for _tk in (
                "prompt_n",
                "prompt_ms",
                "prompt_per_second",
                "predicted_n",
                "predicted_ms",
                "predicted_per_second",
                "cache_n",
            ):
                if _tk in timings and timings[_tk] is not None:
                    timings_summary[_tk] = timings[_tk]
            self.last_timings = timings_summary

            self._record_usage_safe(usage)
            return LLMResponse(
                text=cleaned_text,
                usage=usage,
                reasoning_content=reasoning_text,
                tool_calls=parsed_tool_calls,
                timings=timings_summary,
                had_think_tags=self.last_had_think_tags,
            )
        except httpx.TimeoutException as exc:
            self._record_usage_safe(
                UsageRecordV1(
                    record_id=rec_id,
                    decision_id=req.decision_id,
                    stage=req.stage,
                    transport=TransportChannel.LOCAL_LLAMACPP,
                    model_provider_id=effective_model,
                    thinking_level=ThinkingLevel.LOW,
                    request_status=RequestStatus.TIMEOUT,
                    error_code=type(exc).__name__,
                    retry_of=req.retry_of,
                    input_chars=input_chars,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    timeout_ms=effective_timeout * 1000.0,
                    is_censored=True,
                    prefix_hash=req.prefix_hash,
                    context_hash=req.context_hash,
                    snapshot_id=req.snapshot_id,
                )
            )
            self._record_circuit_failure(exc, was_half_open=half_open_probe)
            raise
        except Exception as exc:
            self._record_usage_safe(
                UsageRecordV1(
                    record_id=rec_id,
                    decision_id=req.decision_id,
                    stage=req.stage,
                    transport=TransportChannel.LOCAL_LLAMACPP,
                    model_provider_id=effective_model,
                    thinking_level=ThinkingLevel.LOW,
                    request_status=RequestStatus.ERROR,
                    error_code=str(exc)[:500],
                    retry_of=req.retry_of,
                    input_chars=input_chars,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    timeout_ms=effective_timeout * 1000.0,
                    is_censored=False,
                    prefix_hash=req.prefix_hash,
                    context_hash=req.context_hash,
                    snapshot_id=req.snapshot_id,
                )
            )
            if self._is_circuit_trip_error(exc):
                self._record_circuit_failure(exc, was_half_open=half_open_probe)
            raise

    async def infer_structured(
        self,
        *,
        decision_id: str,
        snapshot_id: str | None,
        stage: Literal[
            "stage1_screen",
            "stage2_drill",
            "adversarial_critic",
            "single_shot",
            "shadow_ab",
            "proxy_legacy",
            "local_arena_eval",
        ],
        system_prompt: str,
        user_payload: str | Mapping[str, Any] | BaseModel,
        response_model: type[TModel],
        max_tokens: int = 512,
        allowed_symbols: Sequence[str] | None = None,
        open_position_symbols: Sequence[str] | None = None,
        images: list[ImageAttachment] | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Typed structured inference helper using GBNF ``json_schema`` decoding."""
        if isinstance(user_payload, BaseModel):
            user_str = user_payload.model_dump_json()
        elif isinstance(user_payload, Mapping):
            user_str = json.dumps(
                dict(user_payload), ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )
        else:
            user_str = str(user_payload)

        local_screen = stage == "stage1_screen" and response_model is ScreeningDecisionV1
        req = LLMRequest(
            decision_id=decision_id,
            stage=stage,
            model=self.model_name,
            system_instruction=system_prompt,
            p2_dynamic_tail=user_str,
            thinking_level=ThinkingLevel.LOW,
            max_output_tokens=min(192, max_tokens) if local_screen else max_tokens,
            response_schema=(
                ScreeningDecisionV1.gbnf_json_schema(
                    allowed_symbols, open_position_symbols=open_position_symbols
                )
                if local_screen
                else response_model.model_json_schema()
            ),
            images=list(images) if images else [],
            temperature=temperature,
            seed=seed,
            timeout_sec=self.timeout_sec,
            snapshot_id=snapshot_id,
        )
        resp = await self.generate(req)
        parsed = response_model.model_validate_json(resp.text)
        return parsed, resp

    async def count_tokens(
        self,
        model: str,
        text_parts: list[str],
        images: list[ImageAttachment] | None = None,
    ) -> dict[str, int]:
        _ = (model, images)
        total_chars = sum(len(p) for p in text_parts)
        est_text = max(1, total_chars // 4) if total_chars > 0 else 0
        return {
            "text_tokens": est_text,
            "image_tokens_media_res": 0,
            "total_tokens": est_text,
        }

    async def close(self) -> None:
        await self._http.aclose()


__all__ = ["LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT", "LocalLlamaCppTransport"]
