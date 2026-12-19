"""Unified LLM transport abstraction and AgyProxyTransport adapter."""

from __future__ import annotations

import abc
import asyncio
import base64
import inspect
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

import httpx

from quantum_edge_core.contracts.optimization import (
    RequestStatus,
    ThinkingLevel,
    TransportChannel,
    UsageRecordV1,
)

if TYPE_CHECKING:
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger

# Official Gemini 4 media_resolution token budget table
GEMINI4_IMAGE_TOKENS: dict[str, int] = {
    "low": 280,
    "medium": 560,
    "high": 1_120,
    "ultra_high": 2_240,
}


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """In-memory image attachment with explicit Gemini 4 media resolution."""

    data: bytes
    mime_type: Literal["image/webp", "image/png", "image/jpeg"] = "image/webp"
    resolution: Literal["low", "medium", "high", "ultra_high"] = "medium"

    def to_b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def token_budget(self) -> int:
        return GEMINI4_IMAGE_TOKENS[self.resolution]


@dataclass(slots=True)
class LLMRequest:
    """Cache-aware LLM request with separate P1 slow prefix, P2 tail, and trailing images."""

    decision_id: str
    stage: Literal["stage1_screen", "stage2_drill", "single_shot", "shadow_ab", "proxy_legacy"]
    model: str  # Canonical ID: e.g. "gemini-4-carbon" or "gemini-4-neon"
    system_instruction: str  # P0 byte-stable prefix
    p1_slow_prefix: str = ""  # P1 stable hourly layer + append-only ThesisMemory
    p2_dynamic_tail: str = ""  # P2 dynamic market tail
    images: list[ImageAttachment] = field(default_factory=list)  # ALWAYS after P1+P2!
    thinking_level: ThinkingLevel = ThinkingLevel.MEDIUM
    max_output_tokens: int = 16_384  # >= 8192 (covers thinking + output)
    response_schema: dict[str, Any] | None = None
    store: bool = False
    previous_interaction_id: str | None = None
    timeout_sec: float = 90.0
    prefix_hash: str | None = None
    context_hash: str | None = None
    snapshot_id: str | None = None
    retry_of: str | None = None

    @property
    def combined_user_text(self) -> str:
        if self.p1_slow_prefix and self.p2_dynamic_tail:
            return self.p1_slow_prefix + "\n\n" + self.p2_dynamic_tail
        return self.p1_slow_prefix or self.p2_dynamic_tail


@dataclass(slots=True)
class LLMResponse:
    """Normalized LLM response paired with its recorded UsageRecordV1."""

    text: str
    usage: UsageRecordV1
    interaction_id: str | None = None
    raw_status: str = "completed"


class LLMTransport(abc.ABC):
    """Single transport contract for direct Gemini 4 SDK and A/B proxy adapters."""

    def __init__(self, ledger: UsageLedger) -> None:
        self.ledger = ledger

    @abc.abstractmethod
    async def generate(self, req: LLMRequest) -> LLMResponse:
        ...

    @abc.abstractmethod
    async def count_tokens(
        self,
        model: str,
        text_parts: list[str],
        images: list[ImageAttachment] | None = None,
    ) -> dict[str, int]:
        ...

    @abc.abstractmethod
    async def close(self) -> None:
        ...


def normalize_agy_model_alias(model: str, level: ThinkingLevel) -> str:
    """Strip any existing thinking-level suffix, clamp per model, and return canonical alias."""
    from quantum_edge_ml.model_router.backends.google_gemini import clamp_thinking_level

    base = model.strip()
    for suffix in ("-xhigh", "-high", "-medium", "-low"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
            break
    clamped = clamp_thinking_level(base, level)
    return f"{base}-{clamped.value}"


class AgyProxyTransport(LLMTransport):
    """Adapter over local tools/agy_openai_proxy.py for paired A/B benchmarking.

    Note on UsageLedger isolation: ``AgyProxyTransport`` records full
    ``UsageRecordV1`` telemetry (including ``decision_id``, ``stage``,
    ``prefix_hash``, ``context_hash``, and ``snapshot_id``) when
    ``record_to_ledger=True``. Do not pass the same ``--ledger-db`` to
    ``tools/agy_openai_proxy.py`` concurrently unless ``record_to_ledger=False``.
    """

    def __init__(
        self,
        ledger: UsageLedger,
        base_url: str = "http://127.0.0.1:8045/v1",
        http_client: httpx.AsyncClient | None = None,
        *,
        record_to_ledger: bool = True,
    ) -> None:
        super().__init__(ledger)
        self.base_url = base_url.rstrip("/")
        self.record_to_ledger = bool(record_to_ledger)
        self._owns_http = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=httpx.Timeout(200.0, connect=5.0))

    async def generate(self, req: LLMRequest) -> LLMResponse:
        rec_id = f"agy-{uuid.uuid4().hex[:16]}"
        agy_alias = normalize_agy_model_alias(req.model, req.thinking_level)
        effective_level = ThinkingLevel(agy_alias.rsplit("-", 1)[-1])
        t0 = time.perf_counter()
        user_text = req.combined_user_text
        input_chars = len(req.system_instruction) + len(user_text)
        payload = {
            "model": agy_alias,
            "messages": [
                {"role": "system", "content": req.system_instruction},
                {"role": "user", "content": user_text},
            ],
            "stream": False,
        }
        try:
            resp = await self._http.post(
                f"{self.base_url}/chat/completions",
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
                json=payload,
                timeout=req.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"].get("content") or "")
            u = data.get("usage") or {}
            p_det = u.get("prompt_tokens_details") or {}
            c_det = u.get("completion_tokens_details") or {}
            raw_think = c_det.get("reasoning_tokens")
            if raw_think is None:
                raw_think = u.get("thinking_tokens")
            raw_comp = u.get("completion_tokens")
            if raw_comp is not None:
                think_clamped = max(0, min(int(raw_comp), int(raw_think or 0)))
                out_tok: int | None = max(0, int(raw_comp) - think_clamped)
                think_tok: int | None = think_clamped if raw_think is not None else 0
            else:
                out_tok = None
                think_tok = int(raw_think) if raw_think is not None else None
            usage = UsageRecordV1(
                record_id=rec_id,
                decision_id=req.decision_id,
                stage=req.stage,
                transport=TransportChannel.AGY_CLI_PROXY,
                model_provider_id=req.model,
                agy_alias=agy_alias,
                thinking_level=effective_level,
                request_status=RequestStatus.OK,
                retry_of=req.retry_of,
                provider_input_tokens=u.get("prompt_tokens"),
                cache_read_tokens=p_det.get("cached_tokens"),
                output_tokens=out_tok,
                thinking_tokens=think_tok,
                total_tokens=u.get("total_tokens"),
                input_chars=input_chars,
                output_chars=len(text),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                timeout_ms=req.timeout_sec * 1000.0,
                is_censored=False,
                prefix_hash=req.prefix_hash,
                context_hash=req.context_hash,
                snapshot_id=req.snapshot_id,
            )
            if self.record_to_ledger:
                self.ledger.record_usage(usage)
            return LLMResponse(text=text, usage=usage)
        except httpx.TimeoutException as exc:
            if self.record_to_ledger:
                self.ledger.record_usage(
                    UsageRecordV1(
                        record_id=rec_id,
                        decision_id=req.decision_id,
                        stage=req.stage,
                        transport=TransportChannel.AGY_CLI_PROXY,
                        model_provider_id=req.model,
                        agy_alias=agy_alias,
                        thinking_level=effective_level,
                        request_status=RequestStatus.TIMEOUT,
                        error_code=type(exc).__name__,
                        retry_of=req.retry_of,
                        input_chars=input_chars,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        timeout_ms=req.timeout_sec * 1000.0,
                        is_censored=True,
                        prefix_hash=req.prefix_hash,
                        context_hash=req.context_hash,
                        snapshot_id=req.snapshot_id,
                    )
                )
            raise
        except Exception as exc:
            if self.record_to_ledger:
                self.ledger.record_usage(
                    UsageRecordV1(
                        record_id=rec_id,
                        decision_id=req.decision_id,
                        stage=req.stage,
                        transport=TransportChannel.AGY_CLI_PROXY,
                        model_provider_id=req.model,
                        agy_alias=agy_alias,
                        thinking_level=effective_level,
                        request_status=RequestStatus.ERROR,
                        error_code=str(exc)[:180],
                        retry_of=req.retry_of,
                        input_chars=input_chars,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        timeout_ms=req.timeout_sec * 1000.0,
                        is_censored=False,
                        prefix_hash=req.prefix_hash,
                        context_hash=req.context_hash,
                        snapshot_id=req.snapshot_id,
                    )
                )
            raise

    async def count_tokens(
        self,
        model: str,
        text_parts: list[str],
        images: list[ImageAttachment] | None = None,
    ) -> dict[str, int]:
        raise NotImplementedError("Use GeminiDirectClient.count_tokens() for exact token counting.")

    async def close(self) -> None:
        if self._owns_http:
            await self._http.aclose()


DEFAULT_AGY_BIN = os.environ.get("AGY_BIN", "/home/layman/.local/bin/agy")
AGY_SESSION_RESUME_FLAG = "--resume"


def _codex_strict_schema(value: Any) -> Any:
    """Make object schemas strict without mutating the caller's schema."""
    if isinstance(value, list):
        return [_codex_strict_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _codex_strict_schema(item) for key, item in value.items() if key != "default"}
    if result.get("type") == "object" or "properties" in result:
        result["additionalProperties"] = False
        result["required"] = list(result.get("properties", {}))
    return result


@dataclass(slots=True)
class _CodexThreadTotals:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


def _read_codex_rollout_last_turn_usage(thread_id: str, sessions_root: Path | None = None) -> dict[str, int] | None:
    """Read token telemetry from the local CLI rollout for a validated thread UUID."""
    try:
        thread_id = str(uuid.UUID(thread_id))
        root = sessions_root or Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "sessions"
        files = sorted(root.glob(f"*/*/*/rollout-*-{thread_id}.jsonl"), key=lambda p: p.stat().st_mtime_ns)
        if not files:
            return None
        last = None
        with files[-1].open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                payload = row.get("payload") or {}
                if payload.get("type") == "token_count":
                    usage = (payload.get("info") or {}).get("last_token_usage")
                    if isinstance(usage, dict):
                        last = usage
        return last
    except (ValueError, OSError, TypeError):
        return None


def _compute_codex_turn_delta(*, stream_usage: dict, rollout_last_usage: dict | None,
                              prev_totals: _CodexThreadTotals, is_resumed_turn: bool) -> tuple[dict, _CodexThreadTotals]:
    fields = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
    stream = {key: stream_usage.get(key) for key in fields}
    if stream["reasoning_tokens"] is None:
        stream["reasoning_tokens"] = stream_usage.get("reasoning_output_tokens")
    previous = [getattr(prev_totals, key) for key in fields]
    if rollout_last_usage is not None:
        values = [rollout_last_usage.get("input_tokens"), rollout_last_usage.get("cached_input_tokens"),
                  rollout_last_usage.get("output_tokens"), rollout_last_usage.get("reasoning_output_tokens")]
    elif is_resumed_turn and stream_usage.get("usage_scope") != "turn" and stream["input_tokens"] is not None and stream["input_tokens"] > previous[0]:
        values = [max(0, stream[key] - previous[i]) if stream[key] is not None else None for i, key in enumerate(fields)]
    else:
        values = [stream[key] for key in fields]
    inp, cached, raw, thinking = values
    if inp is not None and cached is not None:
        cached = max(0, min(inp, cached))
    if raw is not None:
        thinking = max(0, min(raw, thinking or 0))
    result = dict(input_tokens=inp, cached_input_tokens=cached,
                  output_tokens=max(0, raw - thinking) if raw is not None else None,
                  reasoning_tokens=thinking, raw_output_tokens=raw)
    next_values = []
    for i, key in enumerate(fields):
        current = stream[key]
        delta = (inp, cached, raw, thinking)[i]
        if stream_usage.get("usage_scope") == "turn" or current is None or (is_resumed_turn and stream["input_tokens"] is not None and stream["input_tokens"] <= previous[0]):
            next_values.append(previous[i] + (delta or 0) if is_resumed_turn else (delta or 0))
        else:
            next_values.append(current)
    return result, _CodexThreadTotals(*next_values)


class CodexDirectCliTransport(LLMTransport):
    """Codex CLI transport with native JSONL usage and opt-in thread reuse."""

    _OUTPUT_INSTRUCTION = "RETURN ONLY VALID JSON MATCHING SCHEMA. DO NOT RUN SHELL COMMANDS OR INSPECT FILES."
    _MISSING_SESSION = re.compile(
        r"no (?:saved )?(?:session|thread) (?:found|with)|"
        r"(?:session|thread) (?:not found|(?:is )?invalid|(?:does not|doesn't) exist)|"
        r"invalid (?:session|thread)(?: id)?|no rollout found|"
        r"(?:session|thread)\b[^\n]{0,100}\bnot found",
        re.IGNORECASE,
    )

    def __init__(self, ledger: UsageLedger, *, codex_bin: str | None = None,
                 sandbox_cwd: Path | None = None, reasoning_effort_override: str | None = None,
                 extra_args: Sequence[str] = (), reuse_session: bool = False,
                 max_session_turns: int = 30, session_salt: str | None = None,
                 stage1_reasoning_effort: str | None = None, stage2_reasoning_effort: str | None = None,
                 compact_output: bool = False) -> None:
        super().__init__(ledger)
        self.session_salt = session_salt
        self.codex_bin = codex_bin or shutil.which("codex") or "codex"
        self.sandbox_cwd = Path(sandbox_cwd or "/dev/shm/quantumedge/codex_exec_cwd")
        self.compact_output = compact_output
        self.stage_efforts = {"stage1_screen": stage1_reasoning_effort, "stage2_drill": stage2_reasoning_effort}
        if any(level not in (None, "low", "medium", "high") for level in (reasoning_effort_override, *self.stage_efforts.values())):
            raise ValueError("Invalid Codex reasoning effort")
        self.reasoning_effort_override = reasoning_effort_override
        self.extra_args = tuple(extra_args)
        if max_session_turns < 1:
            raise ValueError("max_session_turns must be positive")
        self.reuse_session = reuse_session
        self.max_session_turns = max_session_turns
        self._session_lock = asyncio.Lock()
        self.reset_session()

    def assert_isolated_cwd(self, expected_dir: Path | str) -> None:
        if self.sandbox_cwd.resolve() != Path(expected_dir).resolve():
            raise ValueError('Codex sandbox cwd does not match arena arm')

    def bind_arena_session(self, expected_dir: Path | str, session_salt: str) -> None:
        self.assert_isolated_cwd(expected_dir)
        self.reset_session()
        self.session_salt = session_salt
        self._arena_binding = (str(Path(expected_dir).resolve()), session_salt)

    def _assert_arena_binding(self) -> None:
        binding = getattr(self, '_arena_binding', None)
        if binding and (str(self.sandbox_cwd.resolve()), self.session_salt) != binding:
            self.reset_session()
            raise RuntimeError('cross-arm transport binding changed')

    def reset_session(self) -> None:
        self._active_thread_id: str | None = None
        self._session_turns = 0
        self._system_instruction = ""
        self._p1_slow_prefix = ""
        self._prev_thread_totals = _CodexThreadTotals()

    def _format_prompt(self, req: LLMRequest, thread_id: str | None) -> str:
        if thread_id is None:
            return f"[SYSTEM]\n{req.system_instruction}\n\n[USER]\n{req.combined_user_text}\n\n{self._OUTPUT_INSTRUCTION}"

        parts = ["Use the latest cycle data below. Earlier cycle data and decisions are historical."]
        if req.system_instruction != self._system_instruction:
            parts.append(f"[SYSTEM REPLACEMENT]\n{req.system_instruction}")
        if req.p1_slow_prefix != self._p1_slow_prefix:
            parts.append(f"[P1 REPLACEMENT]\n{req.p1_slow_prefix}")
        parts.extend((f"[CURRENT CYCLE]\n{req.p2_dynamic_tail}", self._OUTPUT_INSTRUCTION))
        return "\n\n".join(parts)

    async def _invoke_subprocess(self, cmd: list[str], prompt_text: str, timeout_sec: float) -> str:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=str(self.sandbox_cwd),
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(prompt_text.encode()), timeout_sec)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            raise
        out = stdout.decode("utf-8", errors="replace")
        if proc.returncode:
            raise RuntimeError(f"codex exited {proc.returncode}: {stderr.decode('utf-8', errors='replace')} {out}")
        return out

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self._assert_arena_binding()
        deadline = time.perf_counter() + req.timeout_sec
        if not self.reuse_session:
            return await self._generate_attempt(req, None, f"codex-{uuid.uuid4().hex}", req.retry_of, deadline)
        async with self._session_lock:
            if self._session_turns >= self.max_session_turns:
                self.reset_session()
            thread_id = self._active_thread_id
            record_id = f"codex-{uuid.uuid4().hex}"
            try:
                return await self._generate_attempt(req, thread_id, record_id, req.retry_of, deadline)
            except (Exception, asyncio.CancelledError) as exc:
                self.reset_session()
                if (
                    thread_id is None
                    or not isinstance(exc, RuntimeError)
                    or self._is_quota_error(exc)
                    or not self._MISSING_SESSION.search(str(exc))
                ):
                    raise
                return await self._generate_attempt(
                    req, None, f"codex-{uuid.uuid4().hex}", record_id, deadline,
                )

    @staticmethod
    def _is_quota_error(exc: Exception) -> bool:
        return any(word in str(exc).lower() for word in ("rate limit", "usage limit", "quota"))

    async def _generate_attempt(
        self, req: LLMRequest, thread_id: str | None, record_id: str,
        retry_of: str | None, deadline: float,
    ) -> LLMResponse:
        start = time.perf_counter()
        prompt = self._format_prompt(req, thread_id)
        if self.compact_output and req.stage in self.stage_efforts:
            prompt += f"\nKeep the final JSON within {req.max_output_tokens} output tokens."
        level = self.stage_efforts.get(req.stage) or self.reasoning_effort_override or ("high" if req.thinking_level == ThinkingLevel.XHIGH else req.thinking_level.value)
        common = dict(record_id=record_id, decision_id=req.decision_id,
                      stage=req.stage, transport=TransportChannel.CODEX_DIRECT, model_provider_id=req.model,
                      thinking_level=ThinkingLevel(level), retry_of=retry_of, input_chars=len(prompt),
                      timeout_ms=req.timeout_sec * 1000, prefix_hash=req.prefix_hash,
                      context_hash=req.context_hash, snapshot_id=req.snapshot_id)
        schema_path = self.sandbox_cwd / f".schema_{uuid.uuid4().hex}.json"
        output_path = self.sandbox_cwd / f".last_{uuid.uuid4().hex}.json"
        try:
            if req.images:
                raise ValueError("Codex direct transport does not support image attachments")
            self.sandbox_cwd.mkdir(parents=True, exist_ok=True, mode=0o700)
            if any((parent / name).exists() for parent in (self.sandbox_cwd, *self.sandbox_cwd.parents) for name in (".git", "AGENTS.md")):
                raise ValueError("Codex workspace has a Git repository or AGENTS.md in its ancestry")
            if any(not (p.name.startswith(".schema_") or p.name.startswith(".last_")) for p in self.sandbox_cwd.iterdir()):
                raise ValueError("Codex workspace must be empty")
            cmd = [self.codex_bin, "exec"]
            if thread_id:
                # Resume takes its cwd from the subprocess and has no -s or -C option.
                cmd += ["resume", "-c", 'sandbox_mode="read-only"']
            else:
                cmd += ["-C", str(self.sandbox_cwd), "-s", "read-only"]
            cmd += ["--skip-git-repo-check", "--json", "-o", str(output_path)]
            if not self.reuse_session:
                cmd.append("--ephemeral")
            if req.response_schema is not None:
                schema_path.write_text(json.dumps(_codex_strict_schema(req.response_schema)), encoding="utf-8")
                cmd += ["--output-schema", str(schema_path)]
            if req.model and req.model != "default":
                cmd += ["-m", req.model]
            cmd += ["-c", f"model_reasoning_effort={level}", *self.extra_args]
            if thread_id:
                cmd.append(thread_id)
            cmd.append("-")
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("Codex request deadline expired")
            stdout = await self._invoke_subprocess(cmd, prompt, remaining if self.reuse_session else req.timeout_sec)
            usage_data: dict[str, Any] = {}
            fallback = ""
            reported_id: str | None = None
            for line in stdout.splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
                    usage_data = event["usage"]
                if self.reuse_session and event.get("type") in ("thread.started", "session.started"):
                    value = event.get("thread_id") or event.get("session_id")
                    if isinstance(value, str):
                        try:
                            reported_id = str(uuid.UUID(value))
                        except ValueError:
                            pass
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "agent_message":
                    fallback = str(item.get("text") or "")
                if event.get("type") in ("turn.failed", "error"):
                    raise RuntimeError(str(event.get("error") or event.get("message") or event))
            if thread_id and reported_id and thread_id != reported_id:
                raise RuntimeError("Codex resumed a different thread than requested")
            result = output_path.read_text(encoding="utf-8") if output_path.exists() else fallback
            if not result.strip():
                raise RuntimeError("Codex returned no final message")
            interaction_id = reported_id or thread_id
            # Only accept rollout telemetry written during this invocation.
            rollout = None
            if self.reuse_session and interaction_id:
                root = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "sessions"
                paths = list(root.glob(f"*/*/*/rollout-*-{interaction_id}.jsonl"))
                if paths and max(p.stat().st_mtime for p in paths) >= time.time() - (time.perf_counter() - start) - 1:
                    rollout = _read_codex_rollout_last_turn_usage(interaction_id, root)
            delta, next_totals = _compute_codex_turn_delta(
                stream_usage=usage_data, rollout_last_usage=rollout,
                prev_totals=self._prev_thread_totals if self.reuse_session else _CodexThreadTotals(),
                is_resumed_turn=bool(thread_id),
            )
            in_tok = delta["input_tokens"]
            raw_out = delta["raw_output_tokens"]
            record = UsageRecordV1(**common, request_status=RequestStatus.OK,
                provider_input_tokens=in_tok, cache_read_tokens=delta["cached_input_tokens"],
                output_tokens=delta["output_tokens"], thinking_tokens=delta["reasoning_tokens"],
                total_tokens=in_tok + raw_out if in_tok is not None and raw_out is not None else None,
                output_chars=len(result), latency_ms=round((time.perf_counter() - start) * 1000, 2),
                interaction_id=interaction_id)
            self.ledger.record_usage(record)
            if self.reuse_session:
                self._prev_thread_totals = next_totals
            if self.reuse_session and interaction_id:
                self._active_thread_id = interaction_id
                self._session_turns += 1
                self._system_instruction = req.system_instruction
                self._p1_slow_prefix = req.p1_slow_prefix
            return LLMResponse(text=result, usage=record, interaction_id=interaction_id)
        except Exception as exc:
            timeout = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
            quota = self._is_quota_error(exc)
            status = RequestStatus.TIMEOUT if timeout else RequestStatus.QUOTA_REACHED if quota else RequestStatus.ERROR
            self.ledger.record_usage(UsageRecordV1(**common, request_status=status, error_code=str(exc)[:180],
                latency_ms=round((time.perf_counter() - start) * 1000, 2), is_censored=timeout,
                interaction_id=thread_id))
            if quota:
                raise RuntimeError(f"codex quota exceeded: {exc}") from exc
            raise
        finally:
            schema_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)

    async def count_tokens(self, model: str, text_parts: list[str], images: list[ImageAttachment] | None = None) -> dict[str, int]:
        raise NotImplementedError("Codex CLI does not expose token counting")

    async def close(self) -> None:
        async with self._session_lock:
            self.reset_session()


class AgyDirectCliTransport(LLMTransport):
    """Direct subprocess adapter invoking `/home/layman/.local/bin/agy` without HTTP proxy.

    Runs `agy` headlessly inside a RAM-backed temporary workspace with
    `--sandbox --disable-slash-commands --input-format text --output-format json`,
    parses native 5-field usage counters directly into UsageLedger, and reaps
    subprocesses cleanly on timeout (with NULL native token fields + is_censored=True).
    """

    def __init__(
        self,
        ledger: UsageLedger,
        *,
        agy_bin: str = DEFAULT_AGY_BIN,
        workdir: Path | str | None = None,
        runner_override: Callable[..., Any] | None = None,
        reuse_session: bool = False,
        record_to_ledger: bool = True,
        pass_json_schema: bool = False,
        preserve_explicit_model_alias: bool = False,
        max_transient_retries: int = 2,
        retry_backoff_sec: tuple[float, ...] = (2.0, 5.0),
        empty_conv_id_backoff_sec: tuple[float, ...] = (1.5, 3.0),
        sleep_fn: Callable[[float], Any] | None = None,
        max_resume_turns: int = 4,
        session_salt: str | None = None,
    ) -> None:
        super().__init__(ledger)
        from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

        self.session_salt = session_salt
        self.agy_bin = agy_bin
        self.workdir = Path(workdir) if workdir is not None else get_ram_tmp_dir("agy_stateless_ws")
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.runner_override = runner_override
        self.reuse_session = bool(reuse_session)
        self.record_to_ledger = bool(record_to_ledger)
        self.pass_json_schema = bool(pass_json_schema)
        self.preserve_explicit_model_alias = bool(preserve_explicit_model_alias)
        self.max_transient_retries = max(0, int(max_transient_retries))
        self.retry_backoff_sec = (
            tuple(float(x) for x in retry_backoff_sec)
            if retry_backoff_sec
            else (2.0, 5.0)
        )
        self.empty_conv_id_backoff_sec = (
            tuple(float(x) for x in empty_conv_id_backoff_sec)
            if empty_conv_id_backoff_sec
            else (1.5, 3.0)
        )
        self._sleep_fn = sleep_fn or asyncio.sleep
        self.max_resume_turns = max(1, int(max_resume_turns))
        self._last_session_by_model: dict[str, str] = {}
        self._session_turns_by_model: dict[str, int] = {}
        self._session_ids_by_decision: dict[str, str] = {}
        self._session_model_by_decision: dict[str, str] = {}

    def bind_arena_session(self, expected_dir: Path | str, session_salt: str) -> None:
        self.assert_isolated_cwd(expected_dir)
        self.reset_session()
        self.session_salt = session_salt
        self._arena_binding = (str(Path(expected_dir).resolve()), session_salt)

    def _assert_arena_binding(self) -> None:
        binding = getattr(self, '_arena_binding', None)
        if binding and (str(self.workdir.resolve()), self.session_salt) != binding:
            self.reset_session()
            raise RuntimeError('cross-arm transport binding changed')

    def reset_session(self, *, model: str | None = None) -> None:
        """Reset chained --resume session state cleanly (after crash or turn cap)."""
        if model is None:
            self._last_session_by_model.clear()
            self._session_turns_by_model.clear()
            self._session_ids_by_decision.clear()
            self._session_model_by_decision.clear()
            return
        self._last_session_by_model.pop(model, None)
        self._session_turns_by_model.pop(model, None)
        for decision_id, owner in tuple(self._session_model_by_decision.items()):
            if owner == model:
                del self._session_model_by_decision[decision_id]
                self._session_ids_by_decision.pop(decision_id, None)

    def assert_isolated_cwd(self, expected_dir: Path | str) -> None:
        if self.workdir.resolve() != Path(expected_dir).resolve():
            raise ValueError('AGY workdir does not match arena arm')

    @staticmethod
    def _is_quota_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return bool(re.search(
            r"quota[_ ](?:reached|exhausted|exceeded)|"
            r"(?:quota|usage limit|daily limit|weekly limit).{0,40}(?:exhausted|reached|exceeded)|"
            r"limit exhausted", msg,
        ))

    @staticmethod
    def _is_burst_error(exc: Exception) -> bool:
        if AgyDirectCliTransport._is_quota_error(exc):
            return False
        return bool(re.search(r"429|rate[ _-]?limit|resource_exhausted|burst|too many requests", str(exc).lower()))

    @staticmethod
    def _is_empty_conversation_id_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "empty conversation id" in msg or "failed to start conversation" in msg

    async def _sleep(self, seconds: float) -> None:
        if seconds <= 0.0:
            return
        res = self._sleep_fn(seconds)
        if inspect.isawaitable(res):
            await res

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        if isinstance(
            exc,
            (TimeoutError, asyncio.TimeoutError, subprocess.TimeoutExpired, httpx.TimeoutException),
        ):
            return True
        if AgyDirectCliTransport._is_quota_error(exc):
            return False
        return isinstance(exc, (RuntimeError, ConnectionError, OSError, json.JSONDecodeError))

    @staticmethod
    def _normalize_output_and_thinking_tokens(
        *,
        in_tok: int | None,
        raw_out_tok: int | None,
        think_tok: int | None,
        tot_tok: int | None,
        text_len: int,
    ) -> tuple[int | None, int | None]:
        """Deduplicate thinking_tokens when agy CLI folds them into usage.output_tokens."""
        if raw_out_tok is None or think_tok is None or think_tok <= 0:
            return raw_out_tok, think_tok
        if raw_out_tok < think_tok:
            return raw_out_tok, think_tok
        total_matches_combined = (
            in_tok is not None
            and tot_tok is not None
            and abs((in_tok + raw_out_tok) - tot_tok) <= 2
        )
        exceeds_visible_floor = raw_out_tok >= think_tok + max(1, text_len // 6)
        if total_matches_combined or exceeds_visible_floor:
            return max(0, raw_out_tok - think_tok), think_tok
        return raw_out_tok, think_tok

    @staticmethod
    def _format_print_prompt(req: LLMRequest) -> str:
        user_text = req.combined_user_text
        if req.response_schema is not None:
            user_text += "\n\nReturn exactly one JSON object matching the requested schema. Use only the supplied context and do not call tools."
        if req.system_instruction.strip():
            return f"[SYSTEM]\n{req.system_instruction}\n\n[USER]\n{user_text}"
        return user_text

    def build_command(
        self,
        *,
        agy_alias: str,
        timeout_sec: float,
        prompt_text: str,
        resume_session_id: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> list[str]:
        timeout_arg = f"{max(int(timeout_sec), 10)}s"
        cmd: list[str] = [
            self.agy_bin,
            "--model",
            agy_alias,
            "--sandbox",
            "--disable-slash-commands",
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--print-timeout",
            timeout_arg,
        ]
        if resume_session_id:
            cmd.extend([AGY_SESSION_RESUME_FLAG, resume_session_id])
        if self.pass_json_schema and response_schema is not None:
            cmd.append(f"--json-schema={json.dumps(response_schema, separators=(',', ':'))}")
        # Bind the required print value inline so no other flag can be consumed as the prompt.
        cmd.append(f"--print={prompt_text}")
        return cmd

    async def _invoke_subprocess(self, cmd: list[str], timeout_sec: float) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.workdir),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=float(timeout_sec) + 10.0,
            )
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise TimeoutError(f"agy CLI timed out after {timeout_sec}s") from exc

        stdout_str = stdout_b.decode("utf-8", errors="replace")
        stderr_str = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0 and not stdout_str.strip():
            raise RuntimeError(
                f"agy exited with code {proc.returncode}: {stderr_str.strip()[:400]}"
            )
        try:
            payload = json.loads(stdout_str)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Failed to decode agy JSON output: {exc}; stdout={stdout_str[:300]!r}"
            ) from exc
        if proc.returncode != 0 or not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
            err_detail = payload.get("error") if isinstance(payload, dict) else payload
            raise RuntimeError(f"agy returned non-SUCCESS status: {err_detail}; {stderr_str.strip()[:400]}")
        return payload

    async def generate(self, req: LLMRequest) -> LLMResponse:
        self._assert_arena_binding()
        model_key = req.model.strip().lower()
        explicit_level = model_key.rsplit("-", 1)[-1]
        agy_alias = (
            req.model.strip()
            if self.preserve_explicit_model_alias and explicit_level in ("low", "medium", "high")
            else normalize_agy_model_alias(req.model, req.thinking_level)
        )
        if not self.preserve_explicit_model_alias:
            model_key = agy_alias.rsplit("-", 1)[0].lower()
        effective_level = ThinkingLevel(agy_alias.rsplit("-", 1)[-1])
        prompt_text = self._format_print_prompt(req)
        input_chars = len(prompt_text)

        async def _call_once(target_cmd: list[str]) -> dict[str, Any]:
            if self.runner_override is not None:
                res = self.runner_override(
                    prompt=prompt_text,
                    agy_model=agy_alias,
                    cmd=target_cmd,
                    timeout_sec=req.timeout_sec,
                    workdir=self.workdir,
                )
                out = await res if inspect.isawaitable(res) else res
                if not isinstance(out, dict) or out.get("status") != "SUCCESS":
                    err_detail = out.get("error") if isinstance(out, dict) else out
                    raise RuntimeError(f"agy returned non-SUCCESS status: {err_detail}")
                return out
            return await self._invoke_subprocess(target_cmd, req.timeout_sec)

        first_record_id: str | None = None
        parent_retry_of = req.retry_of
        max_attempts = 1 + self.max_transient_retries
        attempt = 1

        while attempt <= max_attempts:
            rec_id = f"agydir-{uuid.uuid4().hex[:14]}"
            if first_record_id is None:
                first_record_id = rec_id
            effective_retry_of = parent_retry_of if attempt == 1 else first_record_id

            if not self.reuse_session or attempt > 1:
                resume_id = None
            else:
                if self._session_turns_by_model.get(model_key, 0) >= self.max_resume_turns:
                    self.reset_session(model=model_key)
                resume_id = self._last_session_by_model.get(model_key)
                if self._session_model_by_decision.get(req.decision_id) == model_key:
                    resume_id = self._session_ids_by_decision.get(req.decision_id) or resume_id

            was_fresh_call = resume_id is None
            cmd = self.build_command(
                agy_alias=agy_alias,
                timeout_sec=req.timeout_sec,
                prompt_text=prompt_text,
                resume_session_id=resume_id,
                response_schema=req.response_schema,
            )
            t0 = time.perf_counter()

            try:
                payload = await _call_once(cmd)
                answer = payload.get("structured_output") if self.pass_json_schema else None
                if answer is None:
                    answer = payload.get("response")
                text = json.dumps(answer) if isinstance(answer, dict) else str(answer or "")
                if self.pass_json_schema and req.response_schema is not None and not isinstance(json.loads(text), dict):
                    raise ValueError("agy schema response must be a JSON object")
                u = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                in_tok = int(u["input_tokens"]) if u.get("input_tokens") is not None else None
                raw_out_tok = int(u["output_tokens"]) if u.get("output_tokens") is not None else None
                raw_think_tok = int(u["thinking_tokens"]) if u.get("thinking_tokens") is not None else None
                cache_tok = int(u["cache_read_tokens"]) if u.get("cache_read_tokens") is not None else None
                tot_tok = int(u["total_tokens"]) if u.get("total_tokens") is not None else None
                out_tok, think_tok = self._normalize_output_and_thinking_tokens(
                    in_tok=in_tok,
                    raw_out_tok=raw_out_tok,
                    think_tok=raw_think_tok,
                    tot_tok=tot_tok,
                    text_len=len(text),
                )
                num_turns = int(payload.get("num_turns") or 1)
                conv_id = payload.get("conversation_id") or payload.get("session_id")
                if self.reuse_session and isinstance(conv_id, str) and conv_id.strip():
                    cid = conv_id.strip()
                    self._last_session_by_model[model_key] = cid
                    self._session_ids_by_decision[req.decision_id] = cid
                    self._session_model_by_decision[req.decision_id] = model_key
                    self._session_turns_by_model[model_key] = self._session_turns_by_model.get(model_key, 0) + 1

                usage = UsageRecordV1(
                    record_id=rec_id,
                    decision_id=req.decision_id,
                    stage=req.stage,
                    transport=TransportChannel.AGY_CLI_PROXY,
                    model_provider_id=req.model,
                    agy_alias=agy_alias,
                    thinking_level=effective_level,
                    request_status=RequestStatus.OK,
                    retry_of=effective_retry_of,
                    provider_input_tokens=in_tok,
                    cache_read_tokens=cache_tok,
                    output_tokens=out_tok,
                    thinking_tokens=think_tok,
                    total_tokens=tot_tok,
                    input_chars=input_chars,
                    output_chars=len(text),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    timeout_ms=req.timeout_sec * 1000.0,
                    is_censored=False,
                    num_turns=num_turns,
                    prefix_hash=req.prefix_hash,
                    context_hash=req.context_hash,
                    snapshot_id=req.snapshot_id,
                    interaction_id=str(conv_id) if conv_id else None,
                )
                if self.record_to_ledger:
                    self.ledger.record_usage(usage)
                return LLMResponse(
                    text=text,
                    usage=usage,
                    interaction_id=str(conv_id) if conv_id else None,
                )
            except (TimeoutError, asyncio.TimeoutError, subprocess.TimeoutExpired, httpx.TimeoutException) as exc:
                if self.record_to_ledger:
                    self.ledger.record_usage(
                        UsageRecordV1(
                            record_id=rec_id,
                            decision_id=req.decision_id,
                            stage=req.stage,
                            transport=TransportChannel.AGY_CLI_PROXY,
                            model_provider_id=req.model,
                            agy_alias=agy_alias,
                            thinking_level=effective_level,
                            request_status=RequestStatus.TIMEOUT,
                            error_code=type(exc).__name__,
                            retry_of=effective_retry_of,
                            input_chars=input_chars,
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            timeout_ms=req.timeout_sec * 1000.0,
                            is_censored=True,
                            prefix_hash=req.prefix_hash,
                            context_hash=req.context_hash,
                            snapshot_id=req.snapshot_id,
                        )
                    )
                self.reset_session(model=model_key)
                if attempt < max_attempts:
                    backoff = (
                        (15.0, 30.0)[min(attempt - 1, 1)]
                        if self._is_burst_error(exc)
                        else self.retry_backoff_sec[min(attempt - 1, len(self.retry_backoff_sec) - 1)]
                    )
                    await self._sleep(backoff)
                    attempt += 1
                    continue
                raise
            except Exception as exc:
                is_quota = self._is_quota_error(exc)
                status = RequestStatus.QUOTA_REACHED if is_quota else RequestStatus.ERROR
                if self.record_to_ledger:
                    self.ledger.record_usage(
                        UsageRecordV1(
                            record_id=rec_id,
                            decision_id=req.decision_id,
                            stage=req.stage,
                            transport=TransportChannel.AGY_CLI_PROXY,
                            model_provider_id=req.model,
                            agy_alias=agy_alias,
                            thinking_level=effective_level,
                            request_status=status,
                            error_code=str(exc)[:180],
                            retry_of=effective_retry_of,
                            input_chars=input_chars,
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            timeout_ms=req.timeout_sec * 1000.0,
                            is_censored=False,
                            prefix_hash=req.prefix_hash,
                            context_hash=req.context_hash,
                            snapshot_id=req.snapshot_id,
                        )
                    )
                self.reset_session(model=model_key)
                is_fresh_empty_conv = was_fresh_call and self._is_empty_conversation_id_error(exc)
                if is_fresh_empty_conv:
                    max_attempts = max(max_attempts, 1 + len(self.empty_conv_id_backoff_sec))
                if not is_quota and (is_fresh_empty_conv or self._is_transient_error(exc)) and attempt < max_attempts:
                    if is_fresh_empty_conv:
                        backoff = self.empty_conv_id_backoff_sec[
                            min(attempt - 1, len(self.empty_conv_id_backoff_sec) - 1)
                        ]
                    elif self._is_burst_error(exc):
                        backoff = (15.0, 30.0)[min(attempt - 1, 1)]
                    else:
                        backoff = self.retry_backoff_sec[
                            min(attempt - 1, len(self.retry_backoff_sec) - 1)
                        ]
                    await self._sleep(backoff)
                    attempt += 1
                    continue
                raise

        raise RuntimeError("AgyDirectCliTransport retry loop exhausted unexpectedly")

    async def count_tokens(
        self,
        model: str,
        text_parts: list[str],
        images: list[ImageAttachment] | None = None,
    ) -> dict[str, int]:
        raise NotImplementedError("Use GeminiDirectClient.count_tokens() for exact token counting.")

    async def close(self) -> None:
        self.reset_session()


__all__ = [
    "AGY_SESSION_RESUME_FLAG",
    "AgyDirectCliTransport",
    "AgyProxyTransport",
    "DEFAULT_AGY_BIN",
    "GEMINI4_IMAGE_TOKENS",
    "ImageAttachment",
    "LLMRequest",
    "LLMResponse",
    "LLMTransport",
    "normalize_agy_model_alias",
]


class ClaudeDirectCliTransport(LLMTransport):
    """Stateless Claude CLI adapter; CLI usage remains unknown if not reported."""
    def __init__(self, ledger, *, workdir, session_salt=None, claude_bin=None):
        super().__init__(ledger)
        self.workdir = Path(workdir)
        self.session_salt = session_salt
        self.claude_bin = claude_bin or shutil.which('claude')
        if not self.claude_bin or not Path(self.claude_bin).is_file():
            raise FileNotFoundError('Claude CLI binary unavailable')

    def reset_session(self):
        pass

    def assert_isolated_cwd(self, expected_dir):
        if self.workdir.resolve() != Path(expected_dir).resolve():
            raise ValueError('Claude workdir mismatch')

    def bind_arena_session(self, expected_dir, session_salt):
        self.assert_isolated_cwd(expected_dir)
        self.session_salt = session_salt
        self._arena_binding = (str(self.workdir.resolve()),session_salt)

    async def count_tokens(self, model, text_parts, images=None):
        raise NotImplementedError('Claude CLI does not expose token counting')

    async def close(self):
        pass

    async def generate(self, req):
        if getattr(self,'_arena_binding',None) != (str(self.workdir.resolve()),self.session_salt):
            raise RuntimeError('Claude arena binding missing or changed')
        started = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(self.claude_bin,'--print','--output-format','json','--model',req.model,
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,cwd=str(self.workdir))
        try:
            prompt=req.system_instruction+'\n'+req.combined_user_text+'\nReturn only JSON; do not run commands or inspect files.'
            if req.response_schema: prompt+='\nJSON_SCHEMA='+json.dumps(req.response_schema)
            out,err = await asyncio.wait_for(proc.communicate(prompt.encode()),req.timeout_sec)
        except BaseException:
            proc.kill(); await proc.wait(); raise
        if proc.returncode:
            raise RuntimeError('Claude CLI failure: '+err.decode(errors='replace')[:200])
        data=json.loads(out)
        usage=data.get('usage') or {}
        record=UsageRecordV1(record_id='claude-'+uuid.uuid4().hex,decision_id=req.decision_id,stage=req.stage,
            transport=TransportChannel.CLAUDE_DIRECT,model_provider_id=req.model,request_status=RequestStatus.OK,
            provider_input_tokens=(usage['input_tokens']+int(usage.get('cache_read_input_tokens') or 0)+int(usage.get('cache_creation_input_tokens') or 0)) if usage.get('input_tokens') is not None else None,cache_read_tokens=usage.get('cache_read_input_tokens'),
            output_tokens=usage.get('output_tokens'),thinking_tokens=0 if usage.get('output_tokens') is not None else None,
            latency_ms=(time.perf_counter()-started)*1000,timeout_ms=req.timeout_sec*1000,interaction_id=self.session_salt)
        self.ledger.record_usage(record)
        return LLMResponse(text=str(data.get('result') or ''),usage=record)
