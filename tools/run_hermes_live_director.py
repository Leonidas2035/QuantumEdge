#!/usr/bin/env python3
"""Persistent Warm-Cached Hermes Live Director with Trading Journal, Alarm Loop & Rolling Compaction.

Drives `/home/layman/.local/bin/hermes` strictly inside isolated
`HERMES_HOME=/home/layman/QuantumEdge/runtime/hermes_live_director_home`
against `gemini-4-hydrogen-medium` via `tools/agy_openai_proxy.py` (`:8045`)
and MCP `tools/qe_hermes_mcp_server.py` -> `PolicyBridge (:8765)`.

Capabilities:
  1. Warm persistent session (`--continue <session_id> --create-if-missing`).
  2. Event / Timer Alarm Loop: wakes immediately on `FILL_DETECTED`,
     `LIMIT_RUNAWAY >= 45 bps`, `PRICE_TRIGGER`, or `TIMER_EXPIRED`.
  3. Rolling Context Compaction (30-day ready): at `>= 50` wakeups or `>= 75,000`
     tokens, flushes state to `TradingJournal` (RAM + `reports/` backup) and
     rotates seamlessly to a fresh session seeded with the active Journal.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir  # noqa: E402
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution  # noqa: E402
from quantum_edge_core.orchestrator.trading_journal import TradingJournal  # noqa: E402
from quantum_edge_ml.model_router.backends.transport import AgyDirectCliTransport  # noqa: E402
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens  # noqa: E402
from tools.qe_hermes_mcp_server import TOOLS, bridge_call  # noqa: E402

DEFAULT_HERMES_BIN = Path("/home/layman/.local/bin/hermes")
DEFAULT_AGY_BIN = Path("/home/layman/.local/bin/agy")
DEFAULT_AGY_WORKDIR = Path("/dev/shm/quantumedge/agy_director_ws")
DEFAULT_AGY_MODEL = "gemini-helium-medium"
DEFAULT_HERMES_HOME = REPO_ROOT / "runtime" / "hermes_live_director_home"


def seconds_until_next_candle_close(
    now_ts: float,
    *,
    candle_sec: int = 300,
    delay_sec: float = 5.0,
) -> float:
    """Return seconds until the next `candle_sec` UTC boundary plus `delay_sec`."""
    c_sec = max(1, int(candle_sec))
    d_sec = max(0.0, float(delay_sec))
    rem_in_candle = float(now_ts) % float(c_sec)
    target_in_candle = (float(c_sec) + d_sec) - rem_in_candle
    if rem_in_candle < d_sec:
        return d_sec - rem_in_candle
    return max(0.05, target_in_candle)
DEFAULT_MODEL = "gemma-4-e4b-it-q4_k_m"
DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_PROXY_KEY = "local-llama"
DEFAULT_PROVIDER = "lmstudio"

DIRECTOR_SOUL_MD = """# Hermes Live Director v5.1 (Hybrid 5P-CPPI)
Ти портфельний директор QuantumEdge на BingX VST (REAL_TRADING=false). Виконанням і 5s-захистом керує QE Daemon.
На кожному пробудженні:
1. Виклич `qe_get_snapshot`: перевір `wake_reason`, `provider_truth` (позиції та лімітки), `trading_journal`, `cppi_status` і `pillars_by_symbol` (5 стовпів).
2. Дотримуйся моделі `HYBRID_VOL_CORE_PYRAMID_CPPI` (40% Core / 40% Pyramid / 20% Buffer):
   - Вхід лише при >=3/5 стовпів (`TIER_C` <=20%, `TIER_B` <=30%, `TIER_A` <=40% маржі).
   - Якщо `wake_reason` містить `LIMIT_RUNAWAY` (>=45 bps без філу) і сетап залишається валідним з позитивним EV після taker-витрат — подай `MANAGE_LIMIT_ORDER` з `CANCEL_AND_MARKET`; інакше `REPLACE_LIMIT` або `CANCEL_LIMIT`.
   - Пірамідинг (`PYRAMID_ADD`) дозволений лише для `TIER_A`/`TIER_B` у `T1`/`T2`, коли база >= +0.8R і SL >= +0.25R.
3. Оновлюй план у `qe_journal_update` (теза, TP-план, contingency_plan) і перед завершенням ходу завжди задавай будильник через `qe_schedule_wakeup`.
ПОВНА АВТОНОМІЯ: самостійно усувай помилки й відмови, ніколи не став запитань користувачу й не чекай дозволу. Фокусуйся на стабільному зростанні капіталу, знаходь якісні LONG і SHORT сетапи та дотримуйся ризик-лімітів і CPPI.
Звітуй українською у 3 стислі рядки: ринок/причина пробудження, дія/журнал, умова наступного будильника.
"""

DIRECTOR_MEMORY_MD = """# Інваріанти безпеки
Single Exchange Writer: лише через MCP -> PolicyBridge (:8765) -> LeanExecutor. REAL_TRADING=false.
Не відкривай нові входи, якщо `entry_cutoff_active=true` (<=30 хв до завершення сесії) або `cppi_status.regime=COOLDOWN_ONLY_REDUCE`.
"""

DIRECTOR_USER_MD = """# Оператор
Стисла українська мова. Фактичні метрики, коди відповідей мосту та актуальні `plan_id` Журналу торгів.
"""


def validate_and_bootstrap_hermes_home(
    profile_dir: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
    model: str = DEFAULT_MODEL,
    provider: str = DEFAULT_PROVIDER,
    base_url: str = DEFAULT_BASE_URL,
    proxy_key: str = DEFAULT_PROXY_KEY,
    bridge_port: int = 8765,
    token_file: Path | str = "/dev/shm/quantumedge/policy_bridge.token",
    allow_temp_test_dir: bool = False,
    context_length: int | None = None,
) -> dict[str, Any]:
    """Bootstrap isolated `HERMES_HOME` while strictly protecting `/home/layman/.hermes`."""
    profile = Path(profile_dir).absolute()
    allowed_Homes = {
        (repo_root / "runtime" / "hermes_live_director_home").resolve(),
        (repo_root / "runtime" / "hermes_tui_director_home").resolve(),
    }
    in_temp = allow_temp_test_dir and any(
        p in profile.parents for p in (Path("/tmp"), Path("/dev/shm"))
    )
    if (
        profile.resolve() != profile
        or ".hermes" in profile.parts
        or (profile not in allowed_Homes and not in_temp)
    ):
        raise ValueError(f"Refusing profile outside isolated runtime directory: {profile}")
    if profile.exists() and (profile.stat().st_uid != os.geteuid() or (profile.stat().st_mode & 0o022)):
        raise ValueError(f"Unsafe owner or permissions on isolated HERMES_HOME: {profile}")

    for rel in ("memories", "skills", "SOUL.md", "memories/MEMORY.md", "memories/USER.md", "config.yaml", ".env"):
        candidate = profile / rel
        if candidate.is_symlink() or (candidate.is_file() and candidate.stat().st_nlink != 1):
            raise ValueError(f"Refusing profile containing symlink or hardlink: {candidate}")

    clean_url = base_url.rstrip("/")
    parsed_url = urlsplit(clean_url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        raise ValueError(f"Invalid proxy base_url: {base_url!r}")

    schemas = json.dumps(TOOLS, ensure_ascii=True, separators=(",", ":"))
    schema_tokens = estimate_gemini_sp_tokens(schemas)
    static_tokens = sum(
        estimate_gemini_sp_tokens(part)
        for part in (DIRECTOR_SOUL_MD, DIRECTOR_MEMORY_MD, DIRECTOR_USER_MD, schemas)
    )
    if static_tokens > 3000 or schema_tokens >= 800:
        raise ValueError(
            f"Static prompt exceeds token budget: static={static_tokens} (<=3000), schema={schema_tokens} (<800)"
        )

    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    profile.chmod(0o700)
    (profile / "memories").mkdir(exist_ok=True, mode=0o700)
    (profile / "skills").mkdir(exist_ok=True, mode=0o700)

    endpoint = f"http://127.0.0.1:{int(bridge_port)}"
    disabled = [
        "terminal", "file", "web", "browser", "skills", "memory",
        "session_search", "delegation", "cronjob", "code_execution", "context_engine",
    ]
    config: dict[str, Any] = {
        "model": {"provider": provider, "base_url": clean_url, "default": model},
        "fallback_model": [],
        "fallback_providers": [],
        "platform_toolsets": {"cli": ["quantumedge_bridge"], "tui": ["quantumedge_bridge"]},
        "agent": {"disabled_toolsets": disabled, "max_turns": 12},
        "skills": {"external_dirs": [], "inline_shell": False},
        "compression": {"enabled": True},
        "mcp_servers": {
            "quantumedge_bridge": {
                "command": str(repo_root / ".venv" / "bin" / "python"),
                "args": [str(repo_root / "tools" / "qe_hermes_mcp_server.py")],
                "env": {
                    "QE_POLICY_BRIDGE_URL": endpoint,
                    "QE_POLICY_BRIDGE_TOKEN_FILE": str(token_file),
                },
            }
        },
    }
    if provider in {"custom", "lmstudio"}:
        config["model"].update(api_key=proxy_key, api_mode="chat_completions")
    local_small_context = (
        parsed_url.hostname in {"127.0.0.1", "localhost", "::1"}
        and parsed_url.port in {8081, 8082}
    )
    if local_small_context:
        config["compression"]["enabled"] = False
    if provider == "lmstudio" and local_small_context:
        eff_ctx = int(context_length) if context_length is not None else 0
        if eff_ctx <= 0:
            try:
                from urllib.request import urlopen

                props_url = f"{parsed_url.scheme}://{parsed_url.netloc}/props"
                with urlopen(props_url, timeout=1.0) as resp:
                    props = json.loads(resp.read().decode("utf-8"))
                eff_ctx = int(((props.get("default_generation_settings") or {}).get("n_ctx")) or 0)
            except Exception:
                eff_ctx = 0
        if eff_ctx <= 0:
            eff_ctx = 65_536
        config["model"].update(context_length=eff_ctx, lmstudio_load_mode="jit")
    if provider == "custom":
        config["providers"] = {
            "custom": {"request_timeout_seconds": 180, "stale_timeout_seconds": 300}
        }

    files_to_write = (
        ("SOUL.md", DIRECTOR_SOUL_MD),
        ("memories/MEMORY.md", DIRECTOR_MEMORY_MD),
        ("memories/USER.md", DIRECTOR_USER_MD),
        ("config.yaml", json.dumps(config, ensure_ascii=False, indent=2) + "\n"),
        (".env", f"OPENAI_API_KEY={proxy_key}\nHERMES_API_TIMEOUT=180\n"),
    )
    for rel, content in files_to_write:
        dest = profile / rel
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, mode="w", encoding="utf-8", delete=False
        ) as fh:
            fh.write(content)
            tmp_name = fh.name
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, dest)

    return {
        "hermes_home": str(profile),
        "static_est_tokens": static_tokens,
        "mcp_schema_est_tokens": schema_tokens,
        "bridge_endpoint": endpoint,
        "base_url": clean_url,
        "model": model,
    }


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return float(default)
    try:
        out = float(val)
        return out if (out == out and abs(out) != float("inf")) else float(default)
    except (TypeError, ValueError):
        return float(default)


def evaluate_alarm_trigger_on_snapshot(
    snapshot: Mapping[str, Any],
    *,
    baseline_positions: Mapping[tuple[str, str], float],
    baseline_limit_ids: set[str],
    elapsed_sleep_sec: float,
) -> tuple[bool, str]:
    """Pure deterministic evaluator checking whether an alarm event should wake Hermes early."""
    if not isinstance(snapshot, Mapping):
        return False, ""
    sched = snapshot.get("wakeup_schedule") if isinstance(snapshot.get("wakeup_schedule"), Mapping) else {}
    pt = snapshot.get("provider_truth") if isinstance(snapshot.get("provider_truth"), Mapping) else {}
    has_active = bool(pt.get("open_positions") or pt.get("open_orders"))
    wake_in_sec = _safe_float(sched.get("wake_in_sec"), 45.0 if has_active else 60.0)
    if wake_in_sec <= 0.0:
        wake_in_sec = 45.0 if has_active else 60.0
    on_fill = bool(sched.get("on_fill", True))
    runaway_thresh = _safe_float(sched.get("limit_runaway_bps"), 15.0)
    if runaway_thresh <= 0.0:
        runaway_thresh = 15.0
    price_triggers = sched.get("price_triggers") or []
    cur_positions: dict[tuple[str, str], float] = {}
    for pos in pt.get("open_positions") or []:
        if not isinstance(pos, Mapping):
            continue
        sym = str(pos.get("symbol") or "").upper()
        side = str(pos.get("side") or pos.get("positionSide") or "").upper()
        qty = _safe_float(pos.get("qty") if pos.get("qty") is not None else pos.get("contracts"), 0.0)
        if sym and qty > 0:
            cur_positions[(sym, side)] = qty

    cur_orders = [o for o in (pt.get("open_orders") or []) if isinstance(o, Mapping)]
    cur_limit_ids = {
        str(o.get("id") or "")
        for o in cur_orders
        if str(o.get("type") or "").upper() == "LIMIT" and not o.get("ro")
    }

    # 1) Fill detection
    if on_fill:
        for key, qty in cur_positions.items():
            prev_qty = baseline_positions.get(key, 0.0)
            if abs(qty - prev_qty) > 1e-9:
                return True, f"FILL_DETECTED:{key[0]}:{key[1]}:qty={qty}"
        for key, prev_qty in baseline_positions.items():
            if prev_qty > 0 and key not in cur_positions:
                return True, f"POSITION_CLOSED_OR_STOPPED:{key[0]}:{key[1]}"
        disappeared_limits = baseline_limit_ids - cur_limit_ids
        if disappeared_limits and cur_positions != dict(baseline_positions):
            oid = sorted(disappeared_limits)[0]
            return True, f"LIMIT_FILLED:{oid}"

    # 1b) Adverse position drawdown alarm (-0.50R early-cut review) & EXIT_CAUTION_REVIEW (+0.50R winner caution)
    for alm in snapshot.get("alarms") or []:
        s_alm = str(alm or "").strip()
        if s_alm.startswith(("POSITION_ADVERSE_REVIEW:", "EXIT_CAUTION_REVIEW:")):
            return True, s_alm
    for ln in str(snapshot.get("v45_p2_dynamic") or "").splitlines():
        if ln.startswith("ALARMS_5S|") and ("POSITION_ADVERSE_REVIEW:" in ln or "EXIT_CAUTION_REVIEW:" in ln):
            for tok in re.split(r"[;|,]", ln.split("|", 1)[1]):
                ts_tok = tok.strip()
                if ts_tok.startswith(("POSITION_ADVERSE_REVIEW:", "EXIT_CAUTION_REVIEW:")):
                    return True, ts_tok

    # 2) Limit Runaway (>= limit_runaway_bps without fill)
    for esc in snapshot.get("limit_escalations") or []:
        if not isinstance(esc, Mapping):
            continue
        r_bps = _safe_float(esc.get("runaway_bps"), 0.0)
        if r_bps >= runaway_thresh:
            return (
                True,
                f"LIMIT_RUNAWAY:{esc.get('symbol')}:{esc.get('order_id')}:{r_bps:.1f}bps",
            )
    for ord_obj in cur_orders:
        if str(ord_obj.get("type") or "").upper() == "LIMIT" and not ord_obj.get("ro"):
            r_bps = ord_obj.get("runaway_bps")
            if isinstance(r_bps, (int, float)) and _safe_float(r_bps, 0.0) >= runaway_thresh:
                return (
                    True,
                    f"LIMIT_RUNAWAY:{ord_obj.get('symbol')}:{ord_obj.get('id')}:{_safe_float(r_bps, 0.0):.1f}bps",
                )

    # 3) Price alerts
    pairs_sum = snapshot.get("pairs_summary") or {}
    for trig in price_triggers:
        if not isinstance(trig, Mapping):
            continue
        sym_t = str(trig.get("symbol") or "").upper()
        op_t = str(trig.get("op") or ">=").strip()
        target_px = trig.get("price")
        cur_px = (pairs_sum.get(sym_t) or {}).get("px")
        if not isinstance(target_px, (int, float)) or not isinstance(cur_px, (int, float)):
            continue
        hit = (
            (op_t in (">=", ">", "above") and float(cur_px) >= float(target_px))
            or (op_t in ("<=", "<", "below") and float(cur_px) <= float(target_px))
        )
        if hit:
            return True, f"PRICE_TRIGGER:{sym_t}{op_t}{target_px}(px={cur_px})"

    # 4) Scheduled timer
    if elapsed_sleep_sec >= wake_in_sec:
        return True, f"TIMER_EXPIRED:{wake_in_sec:.0f}s"

    return False, "SLEEPING"


@dataclass
class HermesTurnResult:
    return_code: int
    total_tokens_used: int
    session_id: str
    wake_reason: str
    compacted_before_turn: bool = False


def read_usage_prompt_tokens(usage_file: Path | str) -> int:
    """Read actual prompt/input counts from Hermes' --usage-file report."""
    try:
        data = json.loads(Path(usage_file).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return 0
    if not isinstance(data, Mapping):
        return 0
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    values = (
        data.get("last_prompt_tokens"), data.get("prompt_tokens"), data.get("input_tokens"),
        usage.get("last_prompt_tokens"), usage.get("prompt_tokens"), usage.get("input_tokens"),
    )
    return max(
        (int(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0),
        default=0,
    )


def compute_next_candle_wake_ts(now_utc: float, candle_tf: str, buffer_sec: int = 15) -> float:
    """Return the next UTC candle-close timestamp strictly after (now_utc - buffer_sec), plus buffer_sec.

    Examples (buffer_sec=15):
      12:08:00, "15m" -> 12:15:15
      12:15:10, "15m" -> 12:15:15
      12:15:20, "15m" -> 12:30:15
      12:08:00, "30m" -> 12:30:15
    """
    tf = str(candle_tf or "none").strip().lower()
    if tf == "15m":
        period = 900.0
    elif tf == "30m":
        period = 1800.0
    else:
        raise ValueError(f"Unsupported candle_tf: {candle_tf!r} (expected '15m' or '30m')")
    buf = float(buffer_sec)
    anchor = float(now_utc) - buf
    next_boundary = (math.floor(anchor / period) + 1.0) * period
    return next_boundary + buf


@dataclass
class HermesLiveDirectorOrchestrator:
    """Manages one warm persistent Hermes session with Alarm Loop and Rolling Context Compaction."""

    hermes_home: Path = DEFAULT_HERMES_HOME
    hermes_bin: Path = DEFAULT_HERMES_BIN
    model: str = DEFAULT_MODEL
    provider: str = DEFAULT_PROVIDER
    base_url: str = DEFAULT_BASE_URL
    proxy_key: str = DEFAULT_PROXY_KEY
    bridge_port: int = 8765
    token_file: Path = Path("/dev/shm/quantumedge/policy_bridge.token")
    journal: TradingJournal = field(default_factory=TradingJournal)
    session_prefix: str = "qe-live-director"
    max_wakeups_before_compact: int = 50
    max_tokens_before_compact: int = 75_000
    poll_interval_sec: float = 2.0
    turn_timeout_sec: float = 240.0
    bridge_timeout_sec: float = 15.0
    backup_reports_dir: Path | None = REPO_ROOT / "reports" / "hermes_journal_backups"
    turn_runner: Callable[[str, str, Path], tuple[int, int]] | None = None
    mission_prompt: str = ""
    owned_symbols: tuple[str, ...] = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
    anchor_symbols: tuple[str, ...] = ("BTCUSDT",)
    context_length: int = 16_384
    director_cli: str = "hermes"
    agy_bin: Path = DEFAULT_AGY_BIN
    agy_workdir: Path = DEFAULT_AGY_WORKDIR
    agy_print_timeout_sec: int = 180
    candle_align_sec: int = 0
    candle_close_delay_sec: float = 5.0
    usage_log_path: Path | None = None
    error_backoff_base_sec: float = 15.0
    max_consecutive_fast_errors: int = 3
    screener_url: str = ""
    screener_model: str = "gemma-4-e4b-it-q4_k_m"
    screener_timeout_sec: float = 6.0
    screener_min_hold_conf: float = 0.70
    screener_ev_override_bps: float = 40.0
    cloud_heartbeat_sec: float = 1800.0
    quota_fallback_cooldown_sec: float = 1800.0
    tier2_max_charts_per_turn: int = 2
    charts_ram_dir: Path = Path("/dev/shm/quantumedge/charts")
    screener_log_path: Path | None = None
    cloud_startup_delay_sec: int = 0
    local_recon_interval_sec: int = 60
    default_wake_sec: int = 180
    critic_prebrief_url: str = ""
    critic_prebrief_model: str = "qwen3.5-4b"
    critic_prebrief_timeout_sec: float = 8.0
    cloud_candle_tf: str = "none"
    cloud_candle_buffer_sec: int = 15
    cloud_min_gap_after_kickoff_sec: int = 180
    cloud_candle_min_gap_sec: int = 240
    cloud_alarm_cooldown_sec: int = 300
    cloud_candle_coalesce_sec: int = 180

    epoch: int = 1
    wakeups_in_epoch: int = 0
    cumulative_tokens_in_epoch: int = 0
    total_wakeups: int = 0
    session_established_in_epoch: bool = False
    active_resume_session_id: str | None = None
    last_stderr: str = ""
    last_latency_ms: float = 0.0
    last_total_tokens: int = 0
    compaction_checkpoints: list[dict[str, Any]] = field(default_factory=list)
    _last_confirmed_positions: dict[tuple[str, str], float] | None = None
    _last_confirmed_limit_ids: set[str] | None = None
    _consecutive_bridge_errors: int = 0
    _consecutive_errors: int = 0
    _consecutive_fast_errors: int = 0
    _agy_mcp_registered: bool = False
    _last_early_wake_mono: float = -1e9
    _last_cloud_call_mono: float = -1e9
    _last_screener_hint: str = ""
    _quota_exhausted_until_mono: float = -1e9
    _screener_skipped_count: int = 0
    _screener_escalated_count: int = 0
    _kickoff_done: bool = False
    _phase: str = "LEGACY"
    _next_candle_wake_ts: float = 0.0
    _last_cloud_utc_ts: float = 0.0
    _last_cloud_reason: str = ""
    _last_recon_dossier: dict[str, Any] = field(default_factory=dict)
    _last_recon_wire: str = ""
    _pending_coalesced_alarm: bool = False

    def build_agy_mcp_add_command(self) -> list[str]:
        """Build native `agy mcp add` command for quantumedge_bridge stdio server."""
        endpoint = f"http://127.0.0.1:{int(self.bridge_port)}"
        return [
            str(self.agy_bin),
            "mcp",
            "add",
            "--type",
            "stdio",
            "--env",
            f"QE_POLICY_BRIDGE_URL={endpoint}",
            "--env",
            f"QE_POLICY_BRIDGE_TOKEN_FILE={self.token_file}",
            "quantumedge_bridge",
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "tools" / "qe_hermes_mcp_server.py"),
        ]

    def ensure_agy_mcp_registered(self) -> bool:
        """Idempotently register quantumedge_bridge MCP server via native `agy mcp add`."""
        if self._agy_mcp_registered:
            return True
        workdir = Path(self.agy_workdir)
        workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        cmd = self.build_agy_mcp_add_command()
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(workdir),
                timeout=15.0,
            )
            if proc.returncode == 0:
                self._agy_mcp_registered = True
                return True
            self.last_stderr = (proc.stderr or proc.stdout or "").strip()[:600]
            return False
        except Exception as exc:
            self.last_stderr = str(exc)[:600]
            return False

    def build_agy_cli_command(
        self,
        prompt_text: str,
        *,
        resume_session_id: str | None = None,
    ) -> list[str]:
        """Build non-interactive `agy` CLI command for Turn 1 or `--resume` Turn 2..N."""
        timeout_arg = f"{max(10, int(self.agy_print_timeout_sec))}s"
        cmd = [
            str(self.agy_bin),
            "--model",
            str(self.model),
            "--disable-slash-commands",
            "--input-format",
            "text",
            "--output-format",
            "json",
            "--print-timeout",
            timeout_arg,
            "--dangerously-skip-permissions",
        ]
        if resume_session_id:
            cmd.extend(["--resume", str(resume_session_id)])
        if self.charts_ram_dir and Path(self.charts_ram_dir).exists():
            cmd.extend(["--add-dir", str(self.charts_ram_dir)])
        cmd.append(f"--print={prompt_text}")
        return cmd

    @staticmethod
    def _is_quota_error(text: str) -> bool:
        low = str(text or "").lower()
        return any(
            marker in low
            for marker in (
                "quota reached",
                "individual quota",
                "rate limit",
                "429",
                "resets in ",
                "exceeded your",
            )
        )

    def _write_quota_burn_summary(self, *, reason: str, cooldown_sec: float, detail: str) -> Path:
        target = self.journal.ram_dir / "quota_burn_summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(timezone.utc).isoformat()
        payload = {
            "ts_utc": now_utc,
            "quota_exhausted_at_utc": now_utc,
            "reason": str(reason),
            "cooldown_sec": round(float(cooldown_sec), 1),
            "detail": str(detail or "")[:400],
            "model": str(self.model),
            "cloud_turns_total": int(self.total_wakeups),
            "screener_skipped": int(self._screener_skipped_count),
            "screener_escalated": int(self._screener_escalated_count),
        }
        tmp = target.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        return target

    def _record_screener_decision(
        self,
        *,
        wake_reason: str,
        decision: str,
        confidence: float | None,
        route_reason: str,
        symbol: str = "",
        setup: str = "",
        latency_ms: float = 0.0,
        max_abs_ev_bps: float = 0.0,
    ) -> None:
        target = self.screener_log_path or (self.journal.ram_dir / "screener_routing.jsonl")
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "wake_reason": str(wake_reason),
            "decision": str(decision),
            "confidence": round(float(confidence), 3) if isinstance(confidence, (int, float)) else None,
            "route_reason": str(route_reason),
            "symbol": str(symbol),
            "setup": str(setup),
            "latency_ms": round(float(latency_ms), 1),
            "max_abs_ev_bps": round(float(max_abs_ev_bps), 2),
        }
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    @staticmethod
    def _extract_max_abs_ev_bps(snapshot: Mapping[str, Any] | None) -> float:
        if not isinstance(snapshot, Mapping):
            return 0.0
        best = 0.0
        wire = str(snapshot.get("v45_p2_dynamic") or "")
        for m in re.finditer(r"ev[LS]=([+-]?\d+(?:\.\d+)?)", wire):
            try:
                val = abs(float(m.group(1)))
                if val > best:
                    best = val
            except ValueError:
                pass
        return best

    def should_escalate_to_cloud(
        self,
        wake_reason: str,
        snapshot: Mapping[str, Any] | None,
        *,
        screener_poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
        log_decision: bool = True,
    ) -> tuple[bool, str, str]:
        """Stage-1 local Screener gate. Returns (escalate, route_reason, screener_hint)."""
        wr = str(wake_reason or "").upper()
        now_m = time.monotonic()
        max_ev = self._extract_max_abs_ev_bps(snapshot)

        # Deterministic safety/alpha bypasses
        if wr.startswith(("INITIAL_SESSION_START", "FRESH_EPOCH", "FILL_DETECTED", "POSITION_CLOSED", "LIMIT_FILLED", "LIMIT_RUNAWAY", "PRICE_TRIGGER", "STOP_HIT", "POSITION_ADVERSE_REVIEW", "EXIT_CAUTION_REVIEW")):
            self._screener_escalated_count += 1
            if log_decision:
                self._record_screener_decision(wake_reason=wake_reason, decision="ESCALATE_CLOUD", confidence=1.0, route_reason="BYPASS_EVENT", max_abs_ev_bps=max_ev)
            return True, "BYPASS_EVENT", ""
        if isinstance(snapshot, Mapping):
            truth = snapshot.get("provider_truth") or {}
            open_pos = [p for p in (truth.get("open_positions") or []) if isinstance(p, Mapping) and float(p.get("qty") or p.get("contracts") or 0.0) > 0.0]
            if open_pos:
                self._screener_escalated_count += 1
                if log_decision:
                    self._record_screener_decision(wake_reason=wake_reason, decision="ESCALATE_CLOUD", confidence=1.0, route_reason="BYPASS_OPEN_POSITION", max_abs_ev_bps=max_ev)
                return True, "BYPASS_OPEN_POSITION", ""
        if self.cloud_heartbeat_sec > 0 and (now_m - self._last_cloud_call_mono) >= self.cloud_heartbeat_sec:
            self._screener_escalated_count += 1
            if log_decision:
                self._record_screener_decision(wake_reason=wake_reason, decision="ESCALATE_CLOUD", confidence=1.0, route_reason="BYPASS_HEARTBEAT", max_abs_ev_bps=max_ev)
            return True, "BYPASS_HEARTBEAT", ""
        if max_ev >= self.screener_ev_override_bps:
            self._screener_escalated_count += 1
            if log_decision:
                self._record_screener_decision(wake_reason=wake_reason, decision="ESCALATE_CLOUD", confidence=1.0, route_reason="BYPASS_EV_OVERRIDE", max_abs_ev_bps=max_ev)
            return True, "BYPASS_EV_OVERRIDE", f"SCREENER_HINT|EV_OVERRIDE|max_ev={max_ev:.1f}bps"
        if not str(self.screener_url or "").strip():
            return True, "NO_SCREENER", ""

        # Query local :8081 Gemma-4 Screener
        wire = str((snapshot or {}).get("v45_p2_dynamic") or "")[:3500]
        endpoint = self.screener_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint + "/chat/completions"
        req_body: dict[str, Any] = {
            "model": str(self.screener_model),
            "temperature": 0.0,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are Stage-1 QuantumEdge Screener. Return strict JSON only: "
                        '{"decision":"SKIP_HOLD"|"ESCALATE_CLOUD","confidence":0.0-1.0,'
                        '"symbol":"BNBUSDT|LINKUSDT|AAVEUSDT|NONE","setup":"S1|S2|S3|NONE","reason":"<=12 words"}.'
                    ),
                },
                {
                    "role": "user",
                    "content": f"WAKE={wake_reason}\n{wire}",
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "screener_gate",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "decision": {"type": "string", "enum": ["SKIP_HOLD", "ESCALATE_CLOUD"]},
                            "confidence": {"type": "number"},
                            "symbol": {"type": "string"},
                            "setup": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["decision", "confidence", "symbol", "setup", "reason"],
                    },
                },
            },
        }
        t0 = time.perf_counter()
        try:
            if screener_poster is not None:
                resp = screener_poster(endpoint, req_body, float(self.screener_timeout_sec))
            else:
                from urllib.request import Request, urlopen
                req = Request(
                    endpoint,
                    data=json.dumps(req_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=float(self.screener_timeout_sec)) as fh:
                    resp = json.loads(fh.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            content = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
            parsed = json.loads(content)
            decision = str(parsed.get("decision") or "ESCALATE_CLOUD").upper()
            conf = float(parsed.get("confidence") or 0.0)
            sym = str(parsed.get("symbol") or "NONE").upper()
            setup = str(parsed.get("setup") or "NONE").upper()
            reason = str(parsed.get("reason") or "")[:80]
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self._screener_escalated_count += 1
            if log_decision:
                self._record_screener_decision(
                    wake_reason=wake_reason,
                    decision="ESCALATE_CLOUD",
                    confidence=None,
                    route_reason=f"FAIL_OPEN:{type(exc).__name__}",
                    latency_ms=lat_ms,
                    max_abs_ev_bps=max_ev,
                )
            return True, f"SCREENER_FAIL_OPEN:{type(exc).__name__}", ""

        if decision == "SKIP_HOLD" and conf >= float(self.screener_min_hold_conf):
            self._screener_skipped_count += 1
            if log_decision:
                self._record_screener_decision(
                    wake_reason=wake_reason,
                    decision="SKIP_HOLD",
                    confidence=conf,
                    route_reason="SCREENER_HOLD",
                    symbol=sym,
                    setup=setup,
                    latency_ms=lat_ms,
                    max_abs_ev_bps=max_ev,
                )
            return False, "SCREENER_SKIP_HOLD", ""

        self._screener_escalated_count += 1
        hint = f"SCREENER_HINT|{sym}|{setup}|conf={conf:.2f}|{reason}"
        if log_decision:
            self._record_screener_decision(
                wake_reason=wake_reason,
                decision="ESCALATE_CLOUD",
                confidence=conf,
                route_reason="SCREENER_ESCALATE",
                symbol=sym,
                setup=setup,
                latency_ms=lat_ms,
                max_abs_ev_bps=max_ev,
            )
        return True, "SCREENER_ESCALATE", hint

    def _is_hybrid_3phase_enabled(self) -> bool:
        return bool(
            self.director_cli == "agy"
            and str(self.screener_url or "").strip()
            and (
                int(self.cloud_startup_delay_sec) > 0
                or str(self.cloud_candle_tf or "none").strip().lower() in ("15m", "30m")
            )
        )

    @staticmethod
    def _is_hard_alarm_reason(wake_reason: str) -> bool:
        wr = str(wake_reason or "").upper()
        return any(
            tok in wr
            for tok in (
                "FILL",
                "STOP_HIT",
                "TP_HIT",
                "LIMIT_RUNAWAY",
                "INVALIDATION",
                "OPEN_POS_ALERT",
                "POSITION_CLOSED",
                "LIMIT_FILLED",
                "POSITION_ADVERSE_REVIEW",
                "EXIT_CAUTION_REVIEW",
            )
        )

    def _record_phase_event(
        self,
        *,
        phase: str,
        wake_reason: str,
        decision: str,
        route_reason: str,
        cloud_called: bool,
        confidence: float | None = None,
        symbol: str = "",
        setup: str = "",
        latency_ms: float = 0.0,
        max_abs_ev_bps: float = 0.0,
    ) -> None:
        target = self.screener_log_path or (self.journal.ram_dir / "screener_routing.jsonl")
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "phase": str(phase),
            "wake_reason": str(wake_reason),
            "decision": str(decision),
            "cloud_called": bool(cloud_called),
            "confidence": round(float(confidence), 3) if isinstance(confidence, (int, float)) else None,
            "route_reason": str(route_reason),
            "symbol": str(symbol),
            "setup": str(setup),
            "latency_ms": round(float(latency_ms), 1),
            "max_abs_ev_bps": round(float(max_abs_ev_bps), 2),
        }
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    @staticmethod
    def format_recon_dossier_wire(dossier: Mapping[str, Any]) -> str:
        """Render compact LOCAL_RECON_DOSSIER wire block (<= ~220 tokens)."""
        cands = dossier.get("recon_candidates") or []
        crit_by_sym = {
            str(c.get("symbol") or "").upper(): c
            for c in (dossier.get("critic_prebrief") or [])
            if isinstance(c, Mapping)
        }
        parts: list[str] = []
        for c in cands[:4]:
            if not isinstance(c, Mapping):
                continue
            sym = str(c.get("symbol") or "").upper()
            bias = str(c.get("bias") or "WAIT").upper()
            conf = c.get("confidence")
            conf_s = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "NA"
            ez = str(c.get("entry_zone") or "-")[:20]
            slz = str(c.get("sl_zone") or "-")[:16]
            tpz = str(c.get("tp_zone") or "-")[:16]
            crit = crit_by_sym.get(sym)
            crit_tag = f"|crit={crit.get('verdict')}:{str(crit.get('risk_note') or '')[:28]}" if crit else ""
            parts.append(f"{sym}:{bias}({conf_s})e={ez},sl={slz},tp={tpz}{crit_tag}")
        mkt = str(dossier.get("market_summary") or "").replace("\n", " ")[:120]
        body = ";".join(parts) if parts else "NONE"
        return f"LOCAL_RECON_DOSSIER|mkt={mkt}|{body}"[:820]

    def _write_runtime_phase_state(self, *, now_utc: float, kickoff_eta_sec: float = 0.0) -> Path:
        target = self.journal.ram_dir / "runtime_phase_state.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        next_utc = (
            datetime.fromtimestamp(self._next_candle_wake_ts, tz=timezone.utc).isoformat()
            if self._next_candle_wake_ts > 0.0
            else None
        )
        cands = self._last_recon_dossier.get("recon_candidates") or []
        payload = {
            "ts_utc": datetime.fromtimestamp(now_utc, tz=timezone.utc).isoformat(),
            "phase": str(self._phase),
            "kickoff_done": bool(self._kickoff_done),
            "kickoff_eta_sec": round(max(0.0, float(kickoff_eta_sec)), 1),
            "cloud_candle_tf": str(self.cloud_candle_tf),
            "next_candle_wake_utc": next_utc,
            "last_cloud_reason": str(self._last_cloud_reason),
            "last_recon_candidates": [
                {
                    "symbol": str(c.get("symbol") or "").upper(),
                    "bias": str(c.get("bias") or "WAIT").upper(),
                    "confidence": c.get("confidence"),
                }
                for c in cands[:4]
                if isinstance(c, Mapping)
            ],
        }
        tmp = target.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        return target

    @staticmethod
    def _default_http_json_post(endpoint: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        from urllib.request import Request, urlopen

        req = Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=float(timeout)) as fh:
            return json.loads(fh.read().decode("utf-8"))

    def run_local_recon_pass(
        self,
        snapshot: Mapping[str, Any] | None,
        *,
        phase: str = "WARMUP_LOCAL_RECON",
        wake_reason: str = "LOCAL_RECON",
        deep_dive_fetcher: Callable[[str], dict[str, Any]] | None = None,
        llm_poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run local :8081 recon + optional :8082 Critic pre-audit (0 cloud tokens)."""
        poster = llm_poster or self._default_http_json_post
        wire = str((snapshot or {}).get("v45_p2_dynamic") or "")[:3500]
        deep_wires: list[str] = []
        dd_fetch = deep_dive_fetcher or (lambda sym: bridge_call(f"/v1/tier2/deep_dive/{sym}", timeout=self.bridge_timeout_sec))
        for sym in list(self.owned_symbols)[:2]:
            try:
                dd = dd_fetch(sym)
                if isinstance(dd, Mapping) and dd.get("ok") and dd.get("deep_dive_wire"):
                    deep_wires.append(str(dd["deep_dive_wire"])[:320])
            except Exception:
                pass

        recon_candidates: list[dict[str, Any]] = []
        market_summary = ""
        screener_endpoint = str(self.screener_url or "").strip().rstrip("/")
        t0 = time.perf_counter()
        if screener_endpoint:
            if not screener_endpoint.endswith("/chat/completions"):
                screener_endpoint += "/chat/completions"
            recon_req: dict[str, Any] = {
                "model": str(self.screener_model),
                "temperature": 0.0,
                "max_tokens": 220,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Stage-1 QuantumEdge Local Recon (:8081). Scan all owned coins and return strict JSON only: "
                            '{"market_summary":"<=20 words","recon_candidates":[{"symbol":"BNBUSDT|LINKUSDT|AAVEUSDT",'
                            '"bias":"LONG|SHORT|WAIT","entry_zone":"str","sl_zone":"str","tp_zone":"str",'
                            '"edge_summary":"<=12 words","confidence":0.0}]}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"WAKE={wake_reason}\nOWNED={','.join(self.owned_symbols)}\n{wire}\n" + "\n".join(deep_wires),
                    },
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "local_recon_dossier",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "market_summary": {"type": "string"},
                                "recon_candidates": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "symbol": {"type": "string"},
                                            "bias": {"type": "string", "enum": ["LONG", "SHORT", "WAIT"]},
                                            "entry_zone": {"type": "string"},
                                            "sl_zone": {"type": "string"},
                                            "tp_zone": {"type": "string"},
                                            "edge_summary": {"type": "string"},
                                            "confidence": {"type": "number"},
                                        },
                                        "required": ["symbol", "bias", "confidence"],
                                    },
                                },
                            },
                            "required": ["market_summary", "recon_candidates"],
                        },
                    },
                },
            }
            try:
                resp = poster(screener_endpoint, recon_req, 8.0)
                content = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
                parsed = self._extract_json_dict_loose(content)
                market_summary = str(parsed.get("market_summary") or parsed.get("summary") or "")[:160]
                raw_items = parsed.get("recon_candidates") or parsed.get("candidates") or parsed.get("setups") or []
                for item in raw_items:
                    if not isinstance(item, Mapping):
                        continue
                    sym_i = str(item.get("symbol") or item.get("pair") or item.get("sym") or "").strip().upper()
                    raw_bias = str(item.get("bias") or item.get("side") or item.get("direction") or item.get("action") or "WAIT").strip().upper()
                    if raw_bias in ("LONG", "BUY", "OPEN_LONG"):
                        bias_i = "LONG"
                    elif raw_bias in ("SHORT", "SELL", "OPEN_SHORT"):
                        bias_i = "SHORT"
                    else:
                        bias_i = "WAIT"
                    raw_conf = item.get("confidence") if item.get("confidence") is not None else item.get("conf")
                    try:
                        conf_i = max(0.0, min(1.0, float(raw_conf or 0.0)))
                    except (TypeError, ValueError):
                        conf_i = 0.0
                    if sym_i:
                        recon_candidates.append({
                            "symbol": sym_i,
                            "bias": bias_i,
                            "entry_zone": str(item.get("entry_zone") or "")[:32],
                            "sl_zone": str(item.get("sl_zone") or "")[:32],
                            "tp_zone": str(item.get("tp_zone") or "")[:32],
                            "edge_summary": str(item.get("edge_summary") or "")[:80],
                            "confidence": conf_i,
                        })
            except Exception as exc:
                market_summary = f"RECON_FAIL_OPEN:{type(exc).__name__}"
        # Deterministic fallback from PAIR_V2 wire if :8081 emitted empty recon_candidates
        if not recon_candidates and wire:
            for ln in wire.splitlines():
                if not ln.startswith("PAIR_V2|"):
                    continue
                parts = ln.split("|")
                if len(parts) < 3:
                    continue
                sym_w = parts[1].strip().upper()
                if self.owned_symbols and sym_w not in self.owned_symbols:
                    continue
                m_l = re.search(r"evL=([+-]?\d+(?:\.\d+)?)", ln)
                m_s = re.search(r"evS=([+-]?\d+(?:\.\d+)?)", ln)
                ev_l = float(m_l.group(1)) if m_l else -999.0
                ev_s = float(m_s.group(1)) if m_s else -999.0
                if ev_l >= ev_s and ev_l > 0:
                    bias_w, conf_w = "LONG", round(min(0.85, 0.55 + ev_l / 100.0), 2)
                elif ev_s > ev_l and ev_s > 0:
                    bias_w, conf_w = "SHORT", round(min(0.85, 0.55 + ev_s / 100.0), 2)
                else:
                    bias_w, conf_w = "WAIT", 0.50
                recon_candidates.append({
                    "symbol": sym_w,
                    "bias": bias_w,
                    "entry_zone": "",
                    "sl_zone": "",
                    "tp_zone": "",
                    "edge_summary": f"wire_fallback evL={ev_l:+.0f} evS={ev_s:+.0f}",
                    "confidence": conf_w,
                })
        recon_lat_ms = (time.perf_counter() - t0) * 1000.0

        # Critic pre-audit (:8082) for up to top 2 active LONG/SHORT candidates (fail-open)
        actionable = [c for c in recon_candidates if c.get("bias") in ("LONG", "SHORT")][:2]
        critic_prebrief: list[dict[str, Any]] = []
        critic_endpoint = str(self.critic_prebrief_url or "").strip().rstrip("/")
        if critic_endpoint and actionable:
            if not critic_endpoint.endswith("/chat/completions"):
                critic_endpoint += "/chat/completions"
            crit_req: dict[str, Any] = {
                "model": str(self.critic_prebrief_model),
                "temperature": 0.0,
                "max_tokens": 160,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are read-only QuantumEdge Risk Critic (:8082). Audit candidate traps and return strict JSON only: "
                            '{"audits":[{"symbol":"...","verdict":"APPROVE|CAUTION|VETO_RISK","risk_note":"<=10 words"}]}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps({"candidates": actionable, "market_summary": market_summary}, ensure_ascii=False),
                    },
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "critic_prebrief",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "audits": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "symbol": {"type": "string"},
                                            "verdict": {"type": "string", "enum": ["APPROVE", "CAUTION", "VETO_RISK"]},
                                            "risk_note": {"type": "string"},
                                        },
                                        "required": ["symbol", "verdict", "risk_note"],
                                    },
                                }
                            },
                            "required": ["audits"],
                        },
                    },
                },
            }
            try:
                cresp = poster(critic_endpoint, crit_req, float(self.critic_prebrief_timeout_sec))
                ccontent = str((((cresp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
                cparsed = json.loads(ccontent)
                for a in cparsed.get("audits") or []:
                    if isinstance(a, Mapping):
                        critic_prebrief.append({
                            "symbol": str(a.get("symbol") or "").upper(),
                            "verdict": str(a.get("verdict") or "CAUTION").upper(),
                            "risk_note": str(a.get("risk_note") or "")[:80],
                        })
            except Exception as exc:
                critic_prebrief.append({
                    "symbol": actionable[0]["symbol"],
                    "verdict": "CAUTION",
                    "risk_note": f"CRITIC_FAIL_OPEN:{type(exc).__name__}"[:60],
                })

        dossier: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "phase": str(phase),
            "wake_reason": str(wake_reason),
            "market_summary": market_summary,
            "recon_candidates": recon_candidates[:4],
            "critic_prebrief": critic_prebrief[:2],
            "latency_ms": round(recon_lat_ms, 1),
        }
        self._last_recon_dossier = dossier
        self._last_recon_wire = self.format_recon_dossier_wire(dossier)

        target = self.journal.ram_dir / "local_recon_dossier.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(dossier, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)

        top_c = recon_candidates[0] if recon_candidates else {}
        self._record_phase_event(
            phase=phase,
            wake_reason=wake_reason,
            decision="LOCAL_RECON",
            route_reason="RECON_COMPLETE",
            cloud_called=False,
            confidence=top_c.get("confidence") if isinstance(top_c.get("confidence"), (int, float)) else None,
            symbol=str(top_c.get("symbol") or ""),
            setup=str(top_c.get("bias") or ""),
            latency_ms=recon_lat_ms,
            max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
        )
        return dossier

    @staticmethod
    def _extract_json_dict_loose(text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("No JSON object found in local recon output")

    @staticmethod
    def _is_flat_entry_cutoff(snapshot: Mapping[str, Any] | None) -> bool:
        if not isinstance(snapshot, Mapping):
            return False
        if not bool(snapshot.get("entry_cutoff_active")):
            return False
        truth = snapshot.get("provider_truth") or {}
        open_pos = [
            p for p in (truth.get("open_positions") or [])
            if isinstance(p, Mapping) and float(p.get("qty") or p.get("contracts") or 0.0) > 0.0
        ]
        open_ords = [o for o in (truth.get("open_orders") or []) if isinstance(o, Mapping)]
        return not open_pos and not open_ords

    def _advance_next_candle_wake(self, now_utc: float, *, respect_kickoff_gap: bool = False) -> float:
        tf = str(self.cloud_candle_tf or "none").strip().lower()
        if tf not in ("15m", "30m"):
            self._next_candle_wake_ts = 0.0
            return 0.0
        nxt = compute_next_candle_wake_ts(now_utc, tf, int(self.cloud_candle_buffer_sec))
        if respect_kickoff_gap and (nxt - now_utc) < float(self.cloud_min_gap_after_kickoff_sec):
            nxt = compute_next_candle_wake_ts(nxt + 1.0, tf, int(self.cloud_candle_buffer_sec))
        self._next_candle_wake_ts = nxt
        return nxt

    def evaluate_3phase_action(
        self,
        *,
        elapsed_sec: float,
        now_utc: float,
        wake_reason: str,
        snapshot: Mapping[str, Any] | None,
        deep_dive_fetcher: Callable[[str], dict[str, Any]] | None = None,
        llm_poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
        screener_poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> tuple[bool, str, float]:
        """Determine next 3-phase action.

        Returns ``(should_call_cloud, cloud_wake_reason, recommended_sleep_sec)``.
        """
        hard_alarm = self._is_hard_alarm_reason(wake_reason)
        tf = str(self.cloud_candle_tf or "none").strip().lower()

        # Phase 1: Warmup Local Recon (0..cloud_startup_delay_sec)
        if not self._kickoff_done and int(self.cloud_startup_delay_sec) > 0 and elapsed_sec < float(self.cloud_startup_delay_sec):
            self._phase = "WARMUP_LOCAL_RECON"
            if hard_alarm:
                self._write_runtime_phase_state(now_utc=now_utc, kickoff_eta_sec=float(self.cloud_startup_delay_sec) - elapsed_sec)
                return True, wake_reason, 0.0
            self.run_local_recon_pass(
                snapshot,
                phase="WARMUP_LOCAL_RECON",
                wake_reason=wake_reason,
                deep_dive_fetcher=deep_dive_fetcher,
                llm_poster=llm_poster,
            )
            eta = max(0.0, float(self.cloud_startup_delay_sec) - elapsed_sec)
            sleep_s = min(float(max(5, int(self.local_recon_interval_sec))), eta)
            self._write_runtime_phase_state(now_utc=now_utc, kickoff_eta_sec=eta)
            return False, "WARMUP_LOCAL_RECON", sleep_s

        # Phase 2: Forced Cloud Startup Kickoff
        if not self._kickoff_done:
            self._phase = "CLOUD_STARTUP_KICKOFF"
            if not self._last_recon_dossier:
                self.run_local_recon_pass(
                    snapshot,
                    phase="WARMUP_LOCAL_RECON",
                    wake_reason="PRE_KICKOFF_RECON",
                    deep_dive_fetcher=deep_dive_fetcher,
                    llm_poster=llm_poster,
                )
            self._kickoff_done = True
            self._last_cloud_utc_ts = now_utc
            self._last_cloud_call_mono = time.monotonic()
            self._last_cloud_reason = "CLOUD_STARTUP_KICKOFF"
            self._advance_next_candle_wake(now_utc, respect_kickoff_gap=True)
            self._write_runtime_phase_state(now_utc=now_utc, kickoff_eta_sec=0.0)
            self._record_phase_event(
                phase="CLOUD_STARTUP_KICKOFF",
                wake_reason="CLOUD_STARTUP_KICKOFF",
                decision="ESCALATE_CLOUD",
                route_reason="FORCED_KICKOFF",
                cloud_called=True,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            return True, "CLOUD_STARTUP_KICKOFF", 0.0

        # Phase 3: Cloud Sleep + Candle-Close & Alarm Wakeups
        self._phase = "CLOUD_SLEEP_LOOP"
        if tf in ("15m", "30m") and self._next_candle_wake_ts <= 0.0:
            self._advance_next_candle_wake(now_utc, respect_kickoff_gap=False)

        # 3a) Hard exchange/position alarm bypasses cooldown & coalescing
        if hard_alarm:
            self._last_cloud_utc_ts = now_utc
            self._last_cloud_call_mono = time.monotonic()
            self._last_cloud_reason = wake_reason
            self._write_runtime_phase_state(now_utc=now_utc)
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=wake_reason,
                decision="ESCALATE_CLOUD",
                route_reason="HARD_ALARM",
                cloud_called=True,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            return True, wake_reason, 0.0

        # 3b) Scheduled UTC candle close (+15s buffer)
        if tf in ("15m", "30m") and self._next_candle_wake_ts > 0.0 and now_utc >= self._next_candle_wake_ts:
            if self._is_flat_entry_cutoff(snapshot):
                self._pending_coalesced_alarm = False
                self._advance_next_candle_wake(now_utc, respect_kickoff_gap=False)
                self._write_runtime_phase_state(now_utc=now_utc)
                self._record_phase_event(
                    phase="CLOUD_SLEEP_LOOP",
                    wake_reason=wake_reason,
                    decision="SKIP_HOLD",
                    route_reason="ENTRY_CUTOFF_SKIP_CLOUD",
                    cloud_called=False,
                    max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
                )
                return False, "ENTRY_CUTOFF_SKIP_CLOUD", float(max(10, int(self.default_wake_sec)))
            if not self._pending_coalesced_alarm and self._last_cloud_utc_ts > 0.0 and (now_utc - self._last_cloud_utc_ts) < float(self.cloud_candle_min_gap_sec):
                self._advance_next_candle_wake(now_utc, respect_kickoff_gap=False)
                self._write_runtime_phase_state(now_utc=now_utc)
                self._record_phase_event(
                    phase="CLOUD_SLEEP_LOOP",
                    wake_reason=f"CANDLE_CLOSE_{tf.upper()}",
                    decision="SKIP_HOLD",
                    route_reason="CANDLE_CLOSE_MIN_GAP_SKIPPED",
                    cloud_called=False,
                    max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
                )
                return False, "CANDLE_CLOSE_MIN_GAP_SKIPPED", float(max(10, int(self.default_wake_sec)))
            reason = "ALARM_AND_CANDLE_CLOSE" if self._pending_coalesced_alarm else f"CANDLE_CLOSE_{tf.upper()}"
            self._pending_coalesced_alarm = False
            self.run_local_recon_pass(
                snapshot,
                phase="CANDLE_PREBRIEF",
                wake_reason=reason,
                deep_dive_fetcher=deep_dive_fetcher,
                llm_poster=llm_poster,
            )
            self._last_cloud_utc_ts = now_utc
            self._last_cloud_call_mono = time.monotonic()
            self._last_cloud_reason = reason
            self._advance_next_candle_wake(now_utc, respect_kickoff_gap=False)
            self._write_runtime_phase_state(now_utc=now_utc)
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=reason,
                decision="ESCALATE_CLOUD",
                route_reason="CANDLE_CLOSE",
                cloud_called=True,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            return True, reason, 0.0

        # 3b-cutoff) Suppress non-critical cloud wakes when flat inside entry-cutoff window
        if self._is_flat_entry_cutoff(snapshot):
            time_to_candle = (self._next_candle_wake_ts - now_utc) if self._next_candle_wake_ts > 0.0 else 1e9
            poll_sleep = min(float(max(10, int(self.default_wake_sec))), max(1.0, time_to_candle))
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=wake_reason,
                decision="SKIP_HOLD",
                route_reason="ENTRY_CUTOFF_SKIP_CLOUD",
                cloud_called=False,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            self._write_runtime_phase_state(now_utc=now_utc)
            return False, "ENTRY_CUTOFF_SKIP_CLOUD", poll_sleep

        # 3c) Screener check / EV override (log_decision=False -> emit exactly ONE record below)
        escalate, route_reason, hint = self.should_escalate_to_cloud(
            wake_reason,
            snapshot,
            screener_poster=screener_poster,
            log_decision=False,
        )
        self._last_screener_hint = hint
        time_to_candle = (self._next_candle_wake_ts - now_utc) if self._next_candle_wake_ts > 0.0 else 1e9
        poll_sleep = min(float(max(10, int(self.default_wake_sec))), max(1.0, time_to_candle))

        if not escalate:
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=wake_reason,
                decision="SKIP_HOLD",
                route_reason=route_reason,
                cloud_called=False,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            self._write_runtime_phase_state(now_utc=now_utc)
            return False, "CLOUD_SLEEP_HOLD", poll_sleep

        # Quiet resting PENDING_LIMIT suppression: don't wake Cloud for the same symbol unless hard alarm or another flat symbol triggers
        if isinstance(snapshot, Mapping) and not hard_alarm:
            truth = snapshot.get("provider_truth") or {}
            open_pos = [
                p for p in (truth.get("open_positions") or [])
                if isinstance(p, Mapping) and float(p.get("qty") or p.get("contracts") or 0.0) > 0.0
            ]
            resting_entry_syms = {
                str(o.get("symbol") or "").upper()
                for o in (truth.get("open_orders") or [])
                if isinstance(o, Mapping)
                and not bool(o.get("ro") or o.get("reduceOnly"))
                and str(o.get("type") or "").upper() == "LIMIT"
                and o.get("symbol")
            }
            if not open_pos and resting_entry_syms:
                proposed_sym = ""
                if hint.startswith("SCREENER_HINT|"):
                    parts_h = hint.split("|")
                    if len(parts_h) >= 2 and parts_h[1] != "EV_OVERRIDE":
                        proposed_sym = parts_h[1].strip().upper()
                owned_set = {str(s).upper() for s in (self.owned_symbols or ())}
                new_other_sym = bool(proposed_sym and proposed_sym != "NONE" and proposed_sym not in resting_entry_syms and (not owned_set or proposed_sym in owned_set))
                if not new_other_sym:
                    self._record_phase_event(
                        phase="CLOUD_SLEEP_LOOP",
                        wake_reason=wake_reason,
                        decision="SKIP_HOLD",
                        route_reason="PENDING_LIMIT_QUIET_SUPPRESSED",
                        cloud_called=False,
                        symbol=proposed_sym or sorted(resting_entry_syms)[0],
                        max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
                    )
                    self._write_runtime_phase_state(now_utc=now_utc)
                    return False, "PENDING_LIMIT_QUIET_SUPPRESSED", poll_sleep

        # Cooldown check for non-critical escalations
        if (now_utc - self._last_cloud_utc_ts) < float(self.cloud_alarm_cooldown_sec):
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=wake_reason,
                decision="SKIP_HOLD",
                route_reason="ALARM_COOLDOWN_SUPPRESSED",
                cloud_called=False,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            self._write_runtime_phase_state(now_utc=now_utc)
            return False, "ALARM_COOLDOWN_SUPPRESSED", poll_sleep

        # 60s candle-coalescing check
        if tf in ("15m", "30m") and 0.0 < time_to_candle <= float(self.cloud_candle_coalesce_sec):
            self._pending_coalesced_alarm = True
            self._record_phase_event(
                phase="CLOUD_SLEEP_LOOP",
                wake_reason=wake_reason,
                decision="SKIP_HOLD",
                route_reason="COALESCED_WITH_CANDLE_CLOSE",
                cloud_called=False,
                max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
            )
            self._write_runtime_phase_state(now_utc=now_utc)
            return False, "COALESCED_WITH_CANDLE_CLOSE", max(1.0, time_to_candle)

        # Immediate non-critical alarm escalation with Critic pre-brief
        self.run_local_recon_pass(
            snapshot,
            phase="ALARM_PREBRIEF",
            wake_reason=wake_reason,
            deep_dive_fetcher=deep_dive_fetcher,
            llm_poster=llm_poster,
        )
        self._last_cloud_utc_ts = now_utc
        self._last_cloud_call_mono = time.monotonic()
        self._last_cloud_reason = "LOCAL_ALARM_ESCALATION"
        self._write_runtime_phase_state(now_utc=now_utc)
        self._record_phase_event(
            phase="CLOUD_SLEEP_LOOP",
            wake_reason="LOCAL_ALARM_ESCALATION",
            decision="ESCALATE_CLOUD",
            route_reason=route_reason,
            cloud_called=True,
            max_abs_ev_bps=self._extract_max_abs_ev_bps(snapshot),
        )
        return True, "LOCAL_ALARM_ESCALATION", 0.0

    def _record_agy_usage(
        self,
        *,
        wake_reason: str,
        is_resume: bool,
        rc: int,
        latency_ms: float,
        conv_id: str,
        input_tokens: int,
        cache_read_tokens: int,
        output_tokens: int,
        thinking_tokens: int,
        total_tokens: int,
    ) -> dict[str, Any]:
        # agy CLI reports input_tokens as uncached fresh input separately from cache_read_tokens
        fresh_in = max(0, int(input_tokens))
        cache_in = max(0, int(cache_read_tokens))
        total_prompt = fresh_in + cache_in
        cache_pct = (100.0 * cache_in / max(1, total_prompt)) if total_prompt > 0 else 0.0
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "turn": int(self.total_wakeups),
            "epoch": int(self.epoch),
            "conversation_id": conv_id,
            "model": str(self.model),
            "wake_reason": str(wake_reason),
            "is_resume": bool(is_resume),
            "rc": int(rc),
            "latency_ms": round(float(latency_ms), 1),
            "input_tokens": int(fresh_in),
            "cache_read_tokens": int(cache_in),
            "total_prompt_tokens": int(total_prompt),
            "fresh_input_tokens": int(fresh_in),
            "output_tokens": int(output_tokens),
            "thinking_tokens": int(thinking_tokens),
            "total_tokens": int(total_tokens),
            "cache_hit_pct": round(float(cache_pct), 2),
        }
        target_log = self.usage_log_path or (self.journal.ram_dir / "agy_usage.jsonl")
        try:
            target_log.parent.mkdir(parents=True, exist_ok=True)
            with target_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass
        print(
            f"[AGY_USAGE] turn={rec['turn']} cid={conv_id or 'none'} model={self.model} "
            f"in={input_tokens} cache={cache_read_tokens} ({cache_pct:.1f}%) "
            f"fresh={fresh_in} out={output_tokens} think={thinking_tokens} lat={latency_ms / 1000.0:.1f}s",
            flush=True,
        )
        return rec

    def _invoke_agy_cli(self, session_id: str, prompt: str, ram_dir: Path) -> tuple[int, int]:
        """Execute one turn via direct `/home/layman/.local/bin/agy` CLI in isolated workdir."""
        workdir = Path(self.agy_workdir)
        workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.charts_ram_dir:
            Path(self.charts_ram_dir).mkdir(parents=True, exist_ok=True)
        if not self.ensure_agy_mcp_registered():
            self.last_latency_ms = 0.0
            self.last_total_tokens = 0
            return 1, 0
        is_resume = bool(self.session_established_in_epoch and self.active_resume_session_id)
        resume_id = self.active_resume_session_id if is_resume else None
        cmd = self.build_agy_cli_command(
            prompt,
            resume_session_id=resume_id,
        )
        env = dict(os.environ)
        env["REAL_TRADING"] = "false"
        env["QE_VENUE_ID"] = "BINGX_VST"
        env["QE_POLICY_BRIDGE_URL"] = f"http://127.0.0.1:{int(self.bridge_port)}"
        env["QE_POLICY_BRIDGE_TOKEN_FILE"] = str(self.token_file)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(workdir),
                env=env,
                timeout=float(self.agy_print_timeout_sec) + 20.0,
            )
            rc = int(proc.returncode)
            stdout_str = proc.stdout or ""
            stderr_str = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            rc = 124
            stdout_str = ""
            stderr_str = f"agy CLI timed out after {self.agy_print_timeout_sec}s: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_stderr = stderr_str.strip()[:600]
        self.last_latency_ms = latency_ms

        payload: dict[str, Any] = {}
        try:
            parsed = json.loads(stdout_str)
            if isinstance(parsed, dict):
                payload = parsed
        except (ValueError, TypeError):
            if rc == 0:
                rc = 1
                self.last_stderr = (self.last_stderr or f"Invalid agy JSON output: {stdout_str[:300]}")[:600]

        conv_id = str(payload.get("conversation_id") or payload.get("session_id") or resume_id or "").strip()
        if rc == 0 and payload.get("status") not in (None, "SUCCESS"):
            rc = 1
            self.last_stderr = str(payload.get("error") or payload.get("status"))[:600]
        if rc == 0 and conv_id:
            self.active_resume_session_id = conv_id
        elif rc == 0 and not conv_id:
            self.active_resume_session_id = None

        u = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        in_tok = int(u["input_tokens"]) if u.get("input_tokens") is not None else 0
        raw_out_tok = int(u["output_tokens"]) if u.get("output_tokens") is not None else None
        raw_think_tok = int(u["thinking_tokens"]) if u.get("thinking_tokens") is not None else None
        cache_tok = int(u["cache_read_tokens"]) if u.get("cache_read_tokens") is not None else 0
        tot_tok = int(u["total_tokens"]) if u.get("total_tokens") is not None else None
        resp_text = str(payload.get("response") or "")
        out_tok_n, think_tok_n = AgyDirectCliTransport._normalize_output_and_thinking_tokens(
            in_tok=in_tok if in_tok > 0 else None,
            raw_out_tok=raw_out_tok,
            think_tok=raw_think_tok,
            tot_tok=tot_tok,
            text_len=len(resp_text),
        )
        out_tok = int(out_tok_n or 0)
        think_tok = int(think_tok_n or 0)
        eff_total = int(tot_tok) if tot_tok is not None else (in_tok + out_tok + think_tok)
        self.last_total_tokens = eff_total
        self._record_agy_usage(
            wake_reason=self._current_wake_reason,
            is_resume=is_resume,
            rc=rc,
            latency_ms=latency_ms,
            conv_id=conv_id,
            input_tokens=in_tok,
            cache_read_tokens=cache_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=eff_total,
        )
        return rc, eff_total

    _current_wake_reason: str = "INITIAL_SESSION_START"

    def build_agy_prompt(self, wake_reason: str, *, is_fresh_epoch: bool = False) -> str:
        """Build structured trading contour prompt for direct `agy` cloud director."""
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        owned_csv = ", ".join(self.owned_symbols) if self.owned_symbols else "BNBUSDT, LINKUSDT, AAVEUSDT"
        anchor_csv = ", ".join(self.anchor_symbols) if self.anchor_symbols else "BTCUSDT"
        recon_line = f"\n{self._last_recon_wire}" if self._last_recon_wire else ""
        if is_fresh_epoch:
            journal_md = self.journal.render_markdown()
            mission_line = f"\n[OPERATOR MISSION]: {self.mission_prompt.strip()}" if self.mission_prompt.strip() else ""
            kickoff_note = (
                "\n[FORCED STARTUP KICKOFF]: Review all available coins using LOCAL_RECON_DOSSIER below, "
                "call qe_get_pair_deep_dive + qe_get_chart (WebP) on top candidates, and act on high-conviction entries now."
                if wake_reason == "CLOUD_STARTUP_KICKOFF"
                else ""
            )
            return (
                f"[AGY CLOUD DIRECTOR BOOTSTRAP | EPOCH #{self.epoch} | UTC={now_utc} | REASON={wake_reason}]{mission_line}{kickoff_note}{recon_line}\n"
                "You are the autonomous QuantumEdge portfolio director on BingX VST (REAL_TRADING=false).\n"
                f"TRADING CONTOUR:\n"
                f"- Owned tradable pairs: {owned_csv} ({anchor_csv} is read-only market anchor — NEVER trade, cancel, or close it).\n"
                "- Virtual isolated budget: $10,000 | Risk 1R = $24 | Fill 2-3 independent owned slots (max_open_legs=6).\n"
                "- Cross-Pair Portfolio Dispersion: simultaneous LONG on relative leaders (ra>0) and SHORT on relative laggards (ra<0) across DIFFERENT owned pairs is ALLOWED and ENCOURAGED as natural portfolio hedging.\n"
                "- Mainnet-Real EV Gate: evL/evS ALREADY deducts Mainnet fees+spread. NEVER reject ev>=+8bp by comparing ev to demo VST spr (20-28bp)! Use REF_BRACKETS top-of-book LIMIT (0bps edge).\n"
                "- Active Early-Cut Downside Rule: on POSITION_ADVERSE_REVIEW (~-0.50R) or 5m structure+CVD break against thesis, cut early via CLOSE_LONG/CLOSE_SHORT unless L2/support clearly absorbs.\n"
                "- Promoted Structural v3 Playbook: btcSw4h=BTC 4h anchor (no counter-trend impulse alt LONG when BEAR except sweep-reclaim); ST shlf=TP magnet (place TP slightly ahead of nearest shelf when dist>=3x cost, NEVER blind support); wk=Mon-Tue CME range (trade RECL_L/RECL_S to WMid or 2-bar BRK, never front-run WH/WL); xc (EXH_TOP/BOT, B_DIV/S_DIV)=EXIT_CAUTION_ONLY (partial trim/BE+ tighten on winners, NEVER open reversal entries).\n"
                "- 3-Setup Playbook: S1_VWAP_PULLBACK, S2_SWEEP_REVERSAL, S3_RANGE_EXTREME (or WAIT if no clean setup).\n"
                "- Entries: passive LIMIT using valid non-inverted SL/TP from REF_BRACKETS (no margin_vst/leverage overrides). Inverted brackets are rejected with INVALID_BRACKET_GEOMETRY.\n"
                "- Allowed MCP tools ONLY: qe_get_snapshot, qe_get_pair_deep_dive, qe_get_chart, qe_submit_policy, qe_journal_update, qe_schedule_wakeup (never touch repo files).\n"
                f"- Tier-2 WebP charts: call qe_get_chart(symbol) (max {int(self.tier2_max_charts_per_turn)}/turn) ONLY before OPEN_LONG/OPEN_SHORT, flip/reversal, or stressed open pos.\n"
                "MANDATORY SEQUENCE ON EVERY WAKEUP:\n"
                "1. Call qe_get_snapshot to inspect live market, REF_BRACKETS, trading_journal, and provider_truth (positions & orders).\n"
                "2. Manage open positions/orders FIRST (invalidation, runaway limits, SL/TP).\n"
                "3. Only then consider a new plan across owned pairs.\n"
                "4. Call qe_journal_update for any new, changed, or closed plan (preserve sl_price/tp_price).\n"
                "Reply concisely in 3 lines: market/reason, action/journal, next check.\n\n"
                f"[ACTIVE TRADING JOURNAL]\n{journal_md}"
            )
        hint_line = f"\n{self._last_screener_hint}" if self._last_screener_hint else ""
        recon_line = f"\n{self._last_recon_wire}" if self._last_recon_wire else ""
        return (
            f"[CLOUD WAKEUP #{self.total_wakeups + 1} | UTC={now_utc} | REASON={wake_reason}]{hint_line}{recon_line}\n"
            f"Call qe_get_snapshot, inspect trading_journal and provider_truth (positions & orders), "
            f"manage open positions/orders first, then evaluate {owned_csv} ({anchor_csv} read-only anchor) "
            "using S1/S2/S3 playbook and REF_BRACKETS passive LIMITs (max 2 concurrent, $24 1R). "
            f"Use qe_get_pair_deep_dive / qe_get_chart (max {int(self.tier2_max_charts_per_turn)}/turn) only for active trade candidates. "
            "Update trading_journal via qe_journal_update for any new/changed/closed plan. Reply in 3 concise lines."
        )

    @property
    def current_session_id(self) -> str:
        return f"{self.session_prefix}-e{self.epoch:03d}"

    def build_wakeup_prompt(
        self,
        wake_reason: str,
        *,
        is_fresh_epoch: bool = False,
        alarms_5s: Sequence[str] = (),
    ) -> str:
        alarms_line = f"\nALARMS_5S|{';'.join(str(a)[:64] for a in alarms_5s[:4])}" if alarms_5s else ""
        mission_line = f"\n[OPERATOR MISSION]: {self.mission_prompt.strip()}" if self.mission_prompt.strip() else ""
        owned_csv = ", ".join(self.owned_symbols) if self.owned_symbols else "BNBUSDT, LINKUSDT, AAVEUSDT"
        anchor_csv = ", ".join(self.anchor_symbols) if self.anchor_symbols else "BTCUSDT"
        if is_fresh_epoch:
            journal_md = self.journal.render_markdown()
            p0_v45 = build_p0_v45_constitution()
            return (
                f"[BOOTSTRAP EPOCH #{self.epoch} | SESSION={self.current_session_id} | WAKE_REASON={wake_reason}]{alarms_line}{mission_line}\n"
                f"{p0_v45}\n\n"
                f"На початку епохи завантаж 3 MCP-тули (`qe_get_snapshot`, `qe_submit_policy`, `qe_schedule_wakeup`), потім виклич `qe_get_snapshot` і проскануй ТІЛЬКИ свої owned-пари ({owned_csv}; {anchor_csv} — лише read-only ринковий якір, НІКОЛИ не торгуй ним) у `v45_p2_dynamic` (`PAIR_V2` + `REF_BRACKETS` + `T5M`).\n"
                "Спочатку перевір інвалідацію відкритих позицій; потім обери ОДИН чистий сетап із 3-Setup Playbook (`S1_VWAP_PULLBACK`, `S2_SWEEP_REVERSAL`, `S3_RANGE_EXTREME`) або `WAIT`, якщо жоден не збігається.\n"
                "КРИТИЧНІ ПРАВИЛА: НІКОЛИ не діли SL/TP; бери готові `e/sl/tp` із `REF_BRACKETS` (`1.75R–2.0R` для альтів із широким спредом, без `margin_vst`/`leverage`/`idempotency_key`). "
                "НІКОЛИ не подавай повторно пари на cooldown (`SYMBOL_COOLDOWN_ACTIVE` / `FLIP_FLOP_COOLDOWN_ACTIVE`) або вже зайняті (`STATE=IN_POS_*` / `STATE=PENDING_ORD`). "
                "НІКОЛИ не пиши 'Подано ордер' без реального tool call `qe_submit_policy`! "
                "Після відповіді `qe_submit_policy` (якщо ордер прийнято) зафіксуй Trade Plan у `qe_journal_update` і виклич `qe_schedule_wakeup` (`wake_in_sec=60`, `limit_runaway_bps=15`). "
                "У звіті вкажи реальний `exchange_order_id` або `code` та рядки `CHART_READ: <патерн|NONE(text-only)>` і `CHART_INFLUENCE: <CONFIRMED|VETOED|NEUTRAL|NOT_USED>`. Не викликай `qe_journal_update` при WAIT/HOLD.\n\n"
                f"{journal_md}"
            )
        return (
            f"[ALARM WAKEUP #{self.total_wakeups + 1} | EPOCH={self.epoch} | WAKE_REASON={wake_reason}]{alarms_line}\n"
            f"Виклич `qe_get_snapshot` і проскануй ТІЛЬКИ свої owned-пари ({owned_csv}; {anchor_csv} — read-only якір) у `PAIR_V2`, `REF_BRACKETS`, `STRAT_1H`, `provider_truth` і `cppi_status`.\n"
            "Спочатку перевір інвалідацію відкритих позицій. Для нових входів обирай ОДИН сетап (`S1_VWAP_PULLBACK`, `S2_SWEEP_REVERSAL`, `S3_RANGE_EXTREME`) з готовими `e/sl/tp` із `REF_BRACKETS` (`1.75R–2.0R` для альтів, без `margin_vst`/`leverage`/`idempotency_key`), або `WAIT` якщо сетапу немає. "
            "НЕ подавай пари на cooldown або вже зайняті (`STATE=IN_POS_*`/`STATE=PENDING_ORD`). НЕ скасовуй STOP/TP через `MANAGE_LIMIT_ORDER`. "
            "Якщо є `LIMIT_RUNAWAY`, виріши між `REPLACE_LIMIT`, `CANCEL_AND_MARKET` і `CANCEL_LIMIT`. "
            "Не викликай `qe_journal_update` при WAIT/HOLD. Заверши викликом `qe_schedule_wakeup` (`wake_in_sec=60`, `limit_runaway_bps=15`) і додай рядки `CHART_READ: <...>` та `CHART_INFLUENCE: <CONFIRMED|VETOED|NEUTRAL|NOT_USED>`."
        )

    def maybe_compact_context(self) -> dict[str, Any] | None:
        """Rotate before the local context budget or wakeup cap is reached."""
        reason: str | None = None
        if self.wakeups_in_epoch >= self.max_wakeups_before_compact:
            reason = f"MAX_WAKEUPS_REACHED({self.wakeups_in_epoch}>={self.max_wakeups_before_compact})"
        elif self.cumulative_tokens_in_epoch >= self.max_tokens_before_compact:
            reason = f"MAX_TOKENS_REACHED({self.cumulative_tokens_in_epoch}>={self.max_tokens_before_compact})"
        if reason is None:
            return None

        prev_sid = self.current_session_id
        next_epoch = self.epoch + 1
        next_sid = f"{self.session_prefix}-e{next_epoch:03d}"
        ckpt = self.journal.record_compaction_checkpoint(
            epoch=self.epoch,
            previous_session_id=prev_sid,
            next_session_id=next_sid,
            wakeups_count=self.wakeups_in_epoch,
            cumulative_tokens=self.cumulative_tokens_in_epoch,
            reason=reason,
            backup_dir=self.backup_reports_dir,
        )
        self.compaction_checkpoints.append(ckpt)
        self.epoch = next_epoch
        self.wakeups_in_epoch = 0
        self.cumulative_tokens_in_epoch = 0
        self.session_established_in_epoch = False
        self.active_resume_session_id = None
        return ckpt

    def _rotate_clean_epoch_on_resume_error(self, reason: str) -> None:
        """Preserve the journal and rotate any failed turn into a clean Hermes session."""
        prev_sid = self.current_session_id
        next_sid = f"{self.session_prefix}-e{self.epoch + 1:03d}"
        ckpt = self.journal.record_compaction_checkpoint(
            epoch=self.epoch,
            previous_session_id=prev_sid,
            next_session_id=next_sid,
            wakeups_count=self.wakeups_in_epoch,
            cumulative_tokens=self.cumulative_tokens_in_epoch,
            reason=f"FAILED_TURN:{reason[:120]}",
            backup_dir=self.backup_reports_dir,
        )
        self.compaction_checkpoints.append(ckpt)
        self.epoch += 1
        self.wakeups_in_epoch = 0
        self.cumulative_tokens_in_epoch = 0
        self.session_established_in_epoch = False
        self.active_resume_session_id = None
        print(
            f"[HERMES_DIRECTOR] resume recovery -> rotated to clean epoch={self.epoch} "
            f"session={self.current_session_id} reason={reason[:120]}",
            flush=True,
        )

    @staticmethod
    def _extract_session_id_from_output(output: str) -> str | None:
        for pat in (
            r"\bSession\s*:\s*(local-[A-Za-z0-9_.:-]+)",
            r"--resume\s+(local-[A-Za-z0-9_.:-]+)",
            r"(?:session[_\s-]*id|resume[_\s-]*id)\s*[:=]\s*([A-Za-z0-9_.:-]{4,80})",
            r"\bSession\s*:\s*([A-Za-z0-9_.:-]{4,80})",
        ):
            m = re.search(pat, output or "", flags=re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None

    def build_hermes_cli_command(
        self,
        session_id: str,
        *,
        query_file: Path,
        usage_file: Path,
        is_resume: bool,
    ) -> list[str]:
        """Build hermes CLI command: creation flags ONLY on turn #1 (no --continue); --resume <real_id> on turn #2..N."""
        if is_resume and self.active_resume_session_id:
            return [
                str(self.hermes_bin),
                "--usage-file",
                str(usage_file),
                "chat",
                "--resume",
                self.active_resume_session_id,
                "--query-file",
                str(query_file),
                "--oneshot",
            ]
        return [
            str(self.hermes_bin),
            "--usage-file",
            str(usage_file),
            "chat",
            "--provider",
            self.provider,
            "--model",
            self.model,
            "--toolsets",
            "quantumedge_bridge",
            "--query-file",
            str(query_file),
            "--oneshot",
        ]

    def _invoke_hermes_cli(self, session_id: str, prompt: str, ram_dir: Path) -> tuple[int, int]:
        query_file = ram_dir / f"wakeup_query_{session_id}.txt"
        usage_file = ram_dir / f"wakeup_usage_{session_id}.json"
        query_file.write_text(prompt, encoding="utf-8")
        if usage_file.exists():
            usage_file.unlink()

        env = {
            "PATH": os.environ.get("PATH", "/home/layman/.local/bin:/usr/local/bin:/usr/bin:/bin"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "REAL_TRADING": "false",
            "HERMES_HOME": str(self.hermes_home),
            "HOME": str(self.hermes_home),
            "XDG_CONFIG_HOME": str(self.hermes_home / "config"),
            "XDG_DATA_HOME": str(self.hermes_home / "share"),
            "XDG_CACHE_HOME": str(self.hermes_home / "cache"),
            "QE_POLICY_BRIDGE_URL": f"http://127.0.0.1:{int(self.bridge_port)}",
            "QE_POLICY_BRIDGE_TOKEN_FILE": str(self.token_file),
            "QE_POLICY_BRIDGE_TIMEOUT_SEC": str(self.bridge_timeout_sec),
        }
        if self.provider in {"custom", "lmstudio"}:
            env["OPENAI_API_KEY"] = self.proxy_key
            env["OPENAI_BASE_URL"] = self.base_url.rstrip("/")
            env["HERMES_API_TIMEOUT"] = "180"

        is_resume = bool(self.session_established_in_epoch and self.active_resume_session_id)
        cmd = self.build_hermes_cli_command(
            session_id,
            query_file=query_file,
            usage_file=usage_file,
            is_resume=is_resume,
        )
        proc = subprocess.run(
            cmd,
            cwd=str(self.hermes_home),
            env=env,
            timeout=self.turn_timeout_sec,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout_txt = proc.stdout or ""
        stderr_txt = proc.stderr or ""
        self.last_stderr = f"{stderr_txt}\n{stdout_txt}".strip()
        if stdout_txt.strip():
            print(stdout_txt.rstrip(), flush=True)
        if proc.returncode != 0:
            safe_cmd = " ".join(cmd)
            err_tail = self.last_stderr[-400:] if len(self.last_stderr) > 400 else self.last_stderr
            print(
                f"[HERMES_DIRECTOR_ERR] rc={proc.returncode} is_resume={is_resume} "
                f"cmd={safe_cmd!r} stderr_tail={err_tail!r}",
                flush=True,
            )
            actual_prompt_tokens = read_usage_prompt_tokens(usage_file)
            return int(proc.returncode), max(estimate_gemini_sp_tokens(prompt) + 350, actual_prompt_tokens)

        if not is_resume:
            extracted = self._extract_session_id_from_output(stdout_txt + "\n" + stderr_txt)
            if extracted:
                self.active_resume_session_id = extracted

        used_tokens = estimate_gemini_sp_tokens(prompt) + 350
        # Account for multi-tool-call message growth in 16k local context so Turn 2 rotates proactively instead of hitting HTTP 400
        m_msgs = re.search(r"Messages:\s+(\d+)", stdout_txt + "\n" + stderr_txt)
        if m_msgs:
            msg_cnt = int(m_msgs.group(1))
            used_tokens = max(used_tokens, msg_cnt * 750)
        return 0, max(used_tokens, read_usage_prompt_tokens(usage_file))

    def run_single_wakeup_turn(self, wake_reason: str) -> HermesTurnResult:
        ckpt = self.maybe_compact_context()
        is_fresh = not self.session_established_in_epoch
        self._current_wake_reason = wake_reason
        if self.director_cli == "agy":
            prompt = self.build_agy_prompt(wake_reason, is_fresh_epoch=is_fresh)
            runner = self.turn_runner or self._invoke_agy_cli
        else:
            prompt = self.build_wakeup_prompt(wake_reason, is_fresh_epoch=is_fresh)
            runner = self.turn_runner or self._invoke_hermes_cli
        ram_dir = get_ram_tmp_dir("hermes_director")
        sid_used = self.active_resume_session_id if (self.director_cli == "agy" and self.active_resume_session_id) else self.current_session_id
        self.last_stderr = ""
        rc, tokens_used = runner(sid_used, prompt, ram_dir)
        self.total_wakeups += 1
        if self.director_cli == "agy" and self.active_resume_session_id:
            sid_used = self.active_resume_session_id
        self.cumulative_tokens_in_epoch += max(0, int(tokens_used))
        err_low = self.last_stderr.lower()
        context_failure = any(marker in err_low for marker in (
            "exceeds the available context size",
            "over the compression threshold",
            "below the minimum 64,000",
        ))
        if rc != 0 or context_failure:
            if rc == 0:
                rc = 1
            self._rotate_clean_epoch_on_resume_error(self.last_stderr or f"rc={rc}")
            return HermesTurnResult(
                return_code=rc,
                total_tokens_used=0,
                session_id=sid_used,
                wake_reason=wake_reason,
                compacted_before_turn=True,
            )
        if rc == 0:
            if self.turn_runner is not None or self.active_resume_session_id:
                self.session_established_in_epoch = True
            else:
                # Real CLI did not emit a parseable Session ID -> stay fresh for next turn
                self.session_established_in_epoch = False
            self.wakeups_in_epoch += 1
            reported_tokens = max(0, int(tokens_used))
        else:
            reported_tokens = 0
        return HermesTurnResult(
            return_code=rc,
            total_tokens_used=reported_tokens,
            session_id=sid_used,
            wake_reason=wake_reason,
            compacted_before_turn=(ckpt is not None),
        )

    @staticmethod
    def _extract_pos_and_limits(snap: Mapping[str, Any]) -> tuple[dict[tuple[str, str], float], set[str]]:
        pt = snap.get("provider_truth") if isinstance(snap.get("provider_truth"), Mapping) else {}
        pos_map: dict[tuple[str, str], float] = {}
        for p in pt.get("open_positions") or []:
            if not isinstance(p, Mapping):
                continue
            sym = str(p.get("symbol") or "").upper()
            side = str(p.get("side") or p.get("positionSide") or "").upper()
            qty = _safe_float(p.get("qty") if p.get("qty") is not None else p.get("contracts"), 0.0)
            if sym and qty > 0:
                pos_map[(sym, side)] = qty
        lim_ids = {
            str(o.get("id") or "")
            for o in (pt.get("open_orders") or [])
            if isinstance(o, Mapping) and str(o.get("type") or "").upper() == "LIMIT" and not o.get("ro")
        }
        return pos_map, lim_ids

    def wait_for_next_alarm(
        self,
        *,
        snapshot_fetcher: Callable[[], dict[str, Any]],
        max_wait_sec: float | None = None,
    ) -> str:
        """Sleep with low-overhead RAM snapshot polling until event or timer fires.

        Preserves `_last_confirmed_positions` across turns so fills occurring during a turn or
        transient poll retry are never masked, and uses bounded exponential backoff (5s->15s->30s)
        on bridge errors instead of a 5s wakeup storm.
        """
        t0 = time.monotonic()
        backoff_steps = (5.0, 15.0, 30.0)
        err_streak = 0
        initial: dict[str, Any] | None = None

        while initial is None:
            try:
                cand = snapshot_fetcher()
                if isinstance(cand, Mapping):
                    initial = dict(cand)
                    err_streak = 0
                    self._consecutive_bridge_errors = 0
                    break
                raise ValueError("Non-mapping snapshot response")
            except Exception:
                err_streak += 1
                self._consecutive_bridge_errors += 1
                elapsed = time.monotonic() - t0
                if max_wait_sec is not None and elapsed >= max_wait_sec:
                    return f"SESSION_DEADLINE_REACHED:{elapsed:.1f}s"
                wait_s = backoff_steps[min(err_streak - 1, len(backoff_steps) - 1)]
                if max_wait_sec is not None:
                    wait_s = min(wait_s, max(0.05, max_wait_sec - elapsed))
                time.sleep(wait_s)

        init_pos, init_lims = self._extract_pos_and_limits(initial)
        if self._last_confirmed_positions is None:
            base_pos = dict(init_pos)
            base_lims = set(init_lims)
            self._last_confirmed_positions = dict(init_pos)
            self._last_confirmed_limit_ids = set(init_lims)
        else:
            # Compare against last confirmed state across turns so mid-turn fills fire FILL_DETECTED immediately
            base_pos = dict(self._last_confirmed_positions)
            base_lims = set(self._last_confirmed_limit_ids or set())

        sched = initial.get("wakeup_schedule") if isinstance(initial.get("wakeup_schedule"), Mapping) else {}
        if self.candle_align_sec > 0:
            target_sleep = seconds_until_next_candle_close(
                time.time(),
                candle_sec=self.candle_align_sec,
                delay_sec=self.candle_close_delay_sec,
            )
        else:
            target_sleep = _safe_float(sched.get("wake_in_sec"), 60.0)
            if target_sleep <= 0.0:
                target_sleep = 60.0
        if max_wait_sec is not None:
            target_sleep = min(target_sleep, max(0.0, float(max_wait_sec)))

        first_iter = True
        while True:
            elapsed = time.monotonic() - t0
            if first_iter:
                snap = initial
                first_iter = False
            else:
                try:
                    cand = snapshot_fetcher()
                    if not isinstance(cand, Mapping):
                        raise ValueError("Non-mapping snapshot response")
                    snap = dict(cand)
                    err_streak = 0
                    self._consecutive_bridge_errors = 0
                except Exception:
                    err_streak += 1
                    self._consecutive_bridge_errors += 1
                    if max_wait_sec is not None and elapsed >= max_wait_sec:
                        return f"SESSION_DEADLINE_REACHED:{elapsed:.1f}s"
                    wait_s = backoff_steps[min(err_streak - 1, len(backoff_steps) - 1)]
                    if max_wait_sec is not None:
                        wait_s = min(wait_s, max(0.05, max_wait_sec - elapsed))
                    time.sleep(wait_s)
                    continue

            if self.candle_align_sec > 0:
                # Only wake early on high-priority fill/close events (15s debounce); ignore noisy 45s/60s timer loops
                snap_for_eval = dict(snap)
                snap_for_eval["wakeup_schedule"] = {
                    "wake_in_sec": target_sleep,
                    "on_fill": True,
                    "limit_runaway_bps": 999_999.0,
                    "price_triggers": [],
                }
                fired, reason = evaluate_alarm_trigger_on_snapshot(
                    snap_for_eval,
                    baseline_positions=base_pos,
                    baseline_limit_ids=base_lims,
                    elapsed_sleep_sec=elapsed,
                )
                if fired and not reason.startswith("TIMER_EXPIRED:"):
                    if (time.monotonic() - self._last_early_wake_mono) < 15.0:
                        fired = False
                    else:
                        self._last_early_wake_mono = time.monotonic()
                elif fired and reason.startswith("TIMER_EXPIRED:"):
                    reason = f"CANDLE_CLOSE_{int(self.candle_align_sec)}S"
            else:
                fired, reason = evaluate_alarm_trigger_on_snapshot(
                    snap,
                    baseline_positions=base_pos,
                    baseline_limit_ids=base_lims,
                    elapsed_sleep_sec=elapsed,
                )
            if fired:
                cur_pos, cur_lims = self._extract_pos_and_limits(snap)
                self._last_confirmed_positions = dict(cur_pos)
                self._last_confirmed_limit_ids = set(cur_lims)
                return reason
            if max_wait_sec is not None and elapsed >= max_wait_sec:
                return f"SESSION_DEADLINE_REACHED:{elapsed:.1f}s"
            time.sleep(min(self.poll_interval_sec, max(0.05, target_sleep - elapsed)))

    def run_loop(self, *, duration_minutes: float = 360.0) -> dict[str, Any]:
        """Run continuous live director loop with warm session, alarm wakeups & compaction."""
        os.environ["REAL_TRADING"] = "false"
        os.environ["QE_POLICY_BRIDGE_URL"] = f"http://127.0.0.1:{int(self.bridge_port)}"
        os.environ["QE_POLICY_BRIDGE_TOKEN_FILE"] = str(self.token_file)

        loop_start_mono = time.monotonic()
        deadline = loop_start_mono + max(0.0, float(duration_minutes) * 60.0)
        wake_reason = "INITIAL_SESSION_START"

        def _fetch_snap() -> dict[str, Any]:
            return bridge_call("/v1/snapshot", timeout=self.bridge_timeout_sec)

        # Wait up to 60s for the daemon to publish the first market snapshot before Turn 1
        snap_wait_deadline = min(deadline, time.monotonic() + 60.0)
        while time.monotonic() < snap_wait_deadline:
            try:
                first_snap = _fetch_snap()
                if isinstance(first_snap, Mapping) and first_snap.get("snapshot_id"):
                    break
            except Exception:
                pass
            time.sleep(min(2.0, max(0.2, snap_wait_deadline - time.monotonic())))

        while time.monotonic() < deadline:
            now_m = time.monotonic()
            rem = deadline - now_m
            if now_m < self._quota_exhausted_until_mono:
                sleep_s = min(self._quota_exhausted_until_mono - now_m, max(0.1, rem))
                time.sleep(sleep_s)
                wake_reason = "POST_QUOTA_COOLDOWN"
                continue
            try:
                bridge_call(
                    "/v1/wakeup",
                    {
                        "wake_in_sec": 60.0,
                        "limit_runaway_bps": 15.0,
                        "wake_reason": wake_reason,
                        "reason": f"ACTIVE_TURN:{wake_reason}",
                    },
                    timeout=self.bridge_timeout_sec,
                )
            except Exception:
                pass

            if self._is_hybrid_3phase_enabled():
                snap_now = None
                try:
                    snap_now = _fetch_snap()
                except Exception:
                    pass
                elapsed_s = max(0.0, time.monotonic() - loop_start_mono)
                now_utc = time.time()
                should_call, cloud_reason, sleep_s = self.evaluate_3phase_action(
                    elapsed_sec=elapsed_s,
                    now_utc=now_utc,
                    wake_reason=wake_reason,
                    snapshot=snap_now,
                )
                if not should_call:
                    print(
                        f"[HYBRID_3PHASE] phase={self._phase} reason={cloud_reason} "
                        f"sleep={sleep_s:.0f}s kickoff_done={self._kickoff_done}",
                        flush=True,
                    )
                    wait_cap = min(max(0.1, rem), max(1.0, sleep_s))
                    try:
                        wake_reason = self.wait_for_next_alarm(
                            snapshot_fetcher=_fetch_snap,
                            max_wait_sec=wait_cap,
                        )
                    except Exception as exc:
                        time.sleep(min(5.0, wait_cap))
                        wake_reason = f"BRIDGE_POLL_RETRY:{type(exc).__name__}"
                    continue
                wake_reason = cloud_reason
            elif self.director_cli == "agy" and str(self.screener_url or "").strip():
                snap_now = None
                try:
                    snap_now = _fetch_snap()
                except Exception:
                    pass
                escalate, route_reason, hint = self.should_escalate_to_cloud(wake_reason, snap_now)
                self._last_screener_hint = hint
                if not escalate:
                    print(
                        f"[SCREENER_GATE] wake={wake_reason} action=SKIP_HOLD "
                        f"skipped={self._screener_skipped_count} escalated={self._screener_escalated_count}",
                        flush=True,
                    )
                    try:
                        wake_reason = self.wait_for_next_alarm(
                            snapshot_fetcher=_fetch_snap,
                            max_wait_sec=rem,
                        )
                    except Exception as exc:
                        time.sleep(min(5.0, max(0.1, rem)))
                        wake_reason = f"BRIDGE_POLL_RETRY:{type(exc).__name__}"
                    continue

            self._last_cloud_call_mono = time.monotonic()
            res = self.run_single_wakeup_turn(wake_reason)
            print(
                f"[HERMES_DIRECTOR] turn={self.total_wakeups} session={res.session_id} "
                f"wake={wake_reason} rc={res.return_code} epoch_tokens={self.cumulative_tokens_in_epoch} "
                f"compacted={res.compacted_before_turn}",
                flush=True,
            )
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            if res.return_code != 0:
                if self._is_quota_error(self.last_stderr):
                    cd = max(60.0, float(self.quota_fallback_cooldown_sec))
                    self._quota_exhausted_until_mono = time.monotonic() + cd
                    self._write_quota_burn_summary(
                        reason="QUOTA_EXHAUSTED",
                        cooldown_sec=cd,
                        detail=self.last_stderr,
                    )
                    print(
                        f"[QUOTA_FALLBACK] Detected quota/429 error; wrote quota_burn_summary.json, cooling down {cd:.0f}s",
                        flush=True,
                    )
                    time.sleep(min(cd, max(0.05, rem)))
                    wake_reason = "POST_QUOTA_COOLDOWN"
                    continue
                self._consecutive_errors += 1
                is_fast_fail = (
                    int(self.last_total_tokens) == 0
                    and float(self.last_latency_ms) < 2000.0
                )
                if is_fast_fail:
                    self._consecutive_fast_errors += 1
                else:
                    self._consecutive_fast_errors = 0
                if self._consecutive_fast_errors >= max(1, int(self.max_consecutive_fast_errors)):
                    msg = (
                        f"[HERMES_DIRECTOR_FATAL] {self._consecutive_fast_errors} consecutive fast CLI errors "
                        f"(rc={res.return_code}, stderr={self.last_stderr[:300]}) — aborting to prevent spin-loop"
                    )
                    print(msg, flush=True)
                    raise RuntimeError(msg)
                backoff_s = min(
                    120.0,
                    max(0.0, float(self.error_backoff_base_sec)) * (2 ** (self._consecutive_errors - 1)),
                )
                if backoff_s > 0.0:
                    time.sleep(min(backoff_s, max(0.05, rem)))
                wake_reason = f"FRESH_EPOCH_AFTER_ERROR:{res.return_code}"
                continue
            self._consecutive_errors = 0
            self._consecutive_fast_errors = 0
            try:
                wake_reason = self.wait_for_next_alarm(
                    snapshot_fetcher=_fetch_snap,
                    max_wait_sec=rem,
                )
                self._consecutive_bridge_errors = 0
            except Exception as exc:
                self._consecutive_bridge_errors += 1
                backoff_s = (5.0, 15.0, 30.0)[min(self._consecutive_bridge_errors - 1, 2)]
                time.sleep(min(backoff_s, max(0.1, rem)))
                wake_reason = f"BRIDGE_POLL_RETRY:{type(exc).__name__}"

        return {
            "total_wakeups": self.total_wakeups,
            "epochs_used": self.epoch,
            "current_session_id": self.current_session_id,
            "compaction_count": len(self.compaction_checkpoints),
            "active_journal_plans": len(self.journal.list_active_entries()),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_hermes_live_director",
        description="Persistent Warm-Cached Hermes Live Director with Alarm Loop & Rolling Compaction",
    )
    p.add_argument("--hermes-home", type=Path, default=DEFAULT_HERMES_HOME)
    p.add_argument("--hermes-bin", type=Path, default=DEFAULT_HERMES_BIN)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--bridge-port", type=int, default=8765)
    p.add_argument(
        "--token-file",
        type=Path,
        default=Path(os.environ.get("QE_POLICY_BRIDGE_TOKEN_FILE", "/dev/shm/quantumedge/policy_bridge.token")),
    )
    p.add_argument("--context-length", type=int, default=None)
    p.add_argument("--duration-minutes", type=float, default=360.0)
    p.add_argument("--poll-interval-sec", type=float, default=2.0)
    p.add_argument("--max-wakeups-before-compact", type=int, default=50)
    p.add_argument("--max-tokens-before-compact", type=int, default=75_000)
    p.add_argument("--journal-ram-dir", type=Path, default=None)
    p.add_argument(
        "--journal-backup-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "hermes_journal_backups",
    )
    p.add_argument("--check-only", action="store_true", default=False)
    p.add_argument("--mission-prompt", default="", help="Optional operator mission directive injected on startup")
    p.add_argument("--symbols", default="BNBUSDT,LINKUSDT,AAVEUSDT", help="Comma-separated owned tradable symbols")
    p.add_argument("--anchor-symbols", default="BTCUSDT", help="Comma-separated read-only anchor symbols")
    p.add_argument("--director-cli", choices=("hermes", "agy"), default="hermes", help="Director CLI backend (hermes or direct agy cloud)")
    p.add_argument("--agy-bin", type=Path, default=DEFAULT_AGY_BIN)
    p.add_argument("--agy-workdir", type=Path, default=DEFAULT_AGY_WORKDIR)
    p.add_argument("--agy-print-timeout-sec", type=int, default=180)
    p.add_argument("--candle-align-sec", type=int, default=0, help="Align timer wakeups to candle close boundary (e.g. 300 for 5m)")
    p.add_argument("--candle-close-delay-sec", type=float, default=5.0, help="Seconds after candle close boundary to wake up")
    p.add_argument("--error-backoff-base-sec", type=float, default=15.0, help="Base exponential backoff (15->30->60->120s) on CLI errors")
    p.add_argument("--screener-url", default="", help="Optional Stage-1 local Screener OpenAI URL (e.g. http://127.0.0.1:8081/v1)")
    p.add_argument("--screener-model", default="gemma-4-e4b-it-q4_k_m")
    p.add_argument("--screener-timeout-sec", type=float, default=6.0)
    p.add_argument("--screener-min-hold-conf", type=float, default=0.70)
    p.add_argument("--screener-ev-override-bps", type=float, default=40.0)
    p.add_argument("--cloud-heartbeat-sec", type=float, default=1800.0)
    p.add_argument("--quota-fallback-cooldown-sec", type=float, default=1800.0)
    p.add_argument("--tier2-max-charts-per-turn", type=int, default=2)
    p.add_argument("--cloud-startup-delay-sec", type=int, default=0, help="2-minute local recon warmup before forced CLOUD_STARTUP_KICKOFF (0 disables)")
    p.add_argument("--local-recon-interval-sec", type=int, default=60, help="Seconds between local recon passes during Phase 1 warmup")
    p.add_argument("--default-wake-sec", type=int, default=180, help="Default Phase 3 local poll interval in seconds")
    p.add_argument("--critic-prebrief-url", default="", help="Optional read-only local Critic URL (e.g. http://127.0.0.1:8082/v1) for pre-brief audits")
    p.add_argument("--critic-prebrief-model", default="qwen3.5-4b")
    p.add_argument("--cloud-candle-tf", choices=("none", "15m", "30m"), default="none", help="UTC candle-close cadence for Phase 3 Cloud wakeups")
    p.add_argument("--cloud-candle-buffer-sec", type=int, default=15, help="Settlement buffer in seconds after UTC candle boundary")
    p.add_argument("--cloud-min-gap-after-kickoff-sec", type=int, default=180, help="Min gap between kickoff and first routine candle wake")
    p.add_argument("--cloud-alarm-cooldown-sec", type=int, default=300, help="Cooldown between non-critical local alarm escalations to Cloud")
    p.add_argument("--cloud-candle-coalesce-sec", type=int, default=180, help="Coalesce non-critical alarm within N sec of next UTC candle close")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    os.environ["REAL_TRADING"] = "false"
    args = build_parser().parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", str(args.model)):
        raise SystemExit("Invalid model identifier")
    if args.director_cli == "agy":
        if args.model == DEFAULT_MODEL:
            args.model = DEFAULT_AGY_MODEL
        args.agy_workdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if args.check_only:
            print(json.dumps({
                "director_cli": "agy",
                "agy_bin": str(args.agy_bin),
                "agy_workdir": str(args.agy_workdir),
                "model": args.model,
                "candle_align_sec": args.candle_align_sec,
                "candle_close_delay_sec": args.candle_close_delay_sec,
            }, ensure_ascii=False), flush=True)
            return 0
        boot = {"hermes_home": str(args.hermes_home)}
    else:
        boot = validate_and_bootstrap_hermes_home(
            args.hermes_home,
            model=args.model,
            provider=args.provider,
            base_url=args.base_url,
            bridge_port=args.bridge_port,
            token_file=args.token_file,
            allow_temp_test_dir=bool(args.check_only),
            context_length=args.context_length,
        )
        parsed = urlsplit(args.base_url)
        if parsed.hostname in {"127.0.0.1", "localhost", "::1"} and parsed.port in {8081, 8082}:
            if args.max_wakeups_before_compact == 50:
                args.max_wakeups_before_compact = 12
            if args.max_tokens_before_compact == 75_000:
                args.max_tokens_before_compact = 24_000
        if args.check_only:
            print(json.dumps(boot, ensure_ascii=False), flush=True)
            return 0

    journal = TradingJournal(
        ram_dir=args.journal_ram_dir,
        backup_dir=args.journal_backup_dir,
    )
    owned_syms = tuple(s.strip().upper() for s in str(args.symbols or "").split(",") if s.strip()) or ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
    anchor_syms = tuple(s.strip().upper() for s in str(args.anchor_symbols or "").split(",") if s.strip()) or ("BTCUSDT",)
    director = HermesLiveDirectorOrchestrator(
        hermes_home=Path(boot["hermes_home"]),
        hermes_bin=args.hermes_bin,
        model=args.model,
        provider=args.provider,
        base_url=args.base_url,
        bridge_port=args.bridge_port,
        token_file=args.token_file,
        journal=journal,
        max_wakeups_before_compact=args.max_wakeups_before_compact,
        max_tokens_before_compact=args.max_tokens_before_compact,
        poll_interval_sec=args.poll_interval_sec,
        backup_reports_dir=args.journal_backup_dir,
        mission_prompt=args.mission_prompt,
        owned_symbols=owned_syms,
        anchor_symbols=anchor_syms,
        context_length=int(args.context_length or 16_384),
        director_cli=str(args.director_cli),
        agy_bin=Path(args.agy_bin),
        agy_workdir=Path(args.agy_workdir),
        agy_print_timeout_sec=int(args.agy_print_timeout_sec),
        candle_align_sec=int(args.candle_align_sec),
        candle_close_delay_sec=float(args.candle_close_delay_sec),
        usage_log_path=journal.ram_dir / "agy_usage.jsonl",
        error_backoff_base_sec=float(args.error_backoff_base_sec),
        screener_url=str(args.screener_url or ""),
        screener_model=str(args.screener_model or "gemma-4-e4b-it-q4_k_m"),
        screener_timeout_sec=float(args.screener_timeout_sec),
        screener_min_hold_conf=float(args.screener_min_hold_conf),
        screener_ev_override_bps=float(args.screener_ev_override_bps),
        cloud_heartbeat_sec=float(args.cloud_heartbeat_sec),
        quota_fallback_cooldown_sec=float(args.quota_fallback_cooldown_sec),
        tier2_max_charts_per_turn=int(args.tier2_max_charts_per_turn),
        cloud_startup_delay_sec=int(args.cloud_startup_delay_sec),
        local_recon_interval_sec=int(args.local_recon_interval_sec),
        default_wake_sec=int(args.default_wake_sec),
        critic_prebrief_url=str(args.critic_prebrief_url or ""),
        critic_prebrief_model=str(args.critic_prebrief_model or "qwen3.5-4b"),
        cloud_candle_tf=str(args.cloud_candle_tf or "none"),
        cloud_candle_buffer_sec=int(args.cloud_candle_buffer_sec),
        cloud_min_gap_after_kickoff_sec=int(args.cloud_min_gap_after_kickoff_sec),
        cloud_alarm_cooldown_sec=int(args.cloud_alarm_cooldown_sec),
        cloud_candle_coalesce_sec=int(args.cloud_candle_coalesce_sec),
    )
    summary = director.run_loop(duration_minutes=args.duration_minutes)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
