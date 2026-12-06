#!/usr/bin/env bash
set -euo pipefail
umask 077
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
python_bin="$repo/.venv/bin/python"
hermes="/home/layman/.local/bin/hermes"
profile="$repo/runtime/hermes_tui_director_home"
model="gemini-4-hydrogen-medium"
provider="custom"
base_url="http://127.0.0.1:8045/v1"
local_proxy_key="sk-antigravity-local"
skip_proxy_check=0
port=8765
check=0
show_prompt=0
autonomous=0
duration=60
cycle=180
while (($#)); do
    case "$1" in
        --autonomous) autonomous=1; shift ;;
        --duration-minutes) duration="${2:?missing duration}"; shift 2 ;;
        --cycle-sec) cycle="${2:?missing cycle}"; shift 2 ;;
        --check-only) check=1; shift ;;
        --print-director-prompt) show_prompt=1; shift ;;
        --model) model="${2:?missing model}"; shift 2 ;;
        --provider) provider="${2:?missing provider}"; shift 2 ;;
        --base-url) base_url="${2:?missing base URL}"; shift 2 ;;
        --skip-proxy-check) skip_proxy_check=1; shift ;;
        --bridge-port) port="${2:?missing port}"; shift 2 ;;
        *) printf 'Unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
done
if ((check)); then
    # A check may use a disposable profile supplied by the offline test.
    profile="${QE_HERMES_CHECK_HOME:-${HERMES_HOME:-$profile}}"
fi
token_file="${QE_POLICY_BRIDGE_TOKEN_FILE:-/dev/shm/quantumedge/policy_bridge.token}"
cd "$repo"
PYTHONPATH="$repo/src:$repo" "$python_bin" - "$repo" "$profile" "$model" "$port" "$token_file" "$check" "$show_prompt" \
    "$provider" "$base_url" "$local_proxy_key" "$skip_proxy_check" <<'PY'
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from urllib.parse import urlsplit

from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.qe_hermes_mcp_server import TOOLS, bridge_call

repo, profile, model, port, token_file, check, show, provider, base_url, proxy_key, skip_proxy_check = sys.argv[1:]
repo, profile = Path(repo), Path(profile).absolute()
default = repo / "runtime" / "hermes_tui_director_home"
if not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", model) or not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
    raise SystemExit("Invalid model or bridge port")
base_url = base_url.rstrip("/")
url = urlsplit(base_url)
if (not re.fullmatch(r"[A-Za-z0-9_.:-]{1,60}", provider)
        or url.scheme not in ("http", "https") or not url.hostname
        or url.username is not None or url.password is not None
        or url.query or url.fragment or any(c.isspace() or ord(c) < 32 for c in base_url)):
    raise SystemExit("Invalid provider or base URL")
proxy_port = url.port
if (profile.resolve() != profile or ".hermes" in profile.parts or
        (profile != default and not (check == "1" and any(p in profile.parents for p in (Path("/tmp"), Path("/dev/shm")))))):
    raise SystemExit("Refusing profile outside the isolated runtime directory")
if profile.exists() and (profile.stat().st_uid != os.geteuid() or profile.stat().st_mode & 0o022):
    raise SystemExit("Unsafe owner or permissions on profile")
for path in [profile / rel for rel in ("memories", "skills", "SOUL.md", "memories/MEMORY.md", "memories/USER.md", "config.yaml", ".env")]:
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
        raise SystemExit("Refusing a profile containing links")
profile.mkdir(parents=True, exist_ok=True, mode=0o700)
profile.chmod(0o700)
(profile / "memories").mkdir(exist_ok=True)
(profile / "skills").mkdir(exist_ok=True)

soul = """# Hermes Director v5.0
Ти директор, QuantumEdge керує виконанням і захистом. На кожному ході спершу виклич qe_get_snapshot. Оціни його вік, стан watcher-а, BTC_live проти закритого BTC 4h, спред і наявні ноги. Реагуй на матеріальну зміну, а не на кожен тик. Для дії подай один qe_submit_policy з поточним snapshot_id та унікальним idempotency_key. Після неоднозначної відповіді повтори той самий запит із тим самим ключем. Після STALE_SNAPSHOT_ID онови зріз.

P_liq = P_mark мінус резерв закриття, LockDebt = max(0, -P_liq). delta_0 вимірює чистий номінал відносно початкового. Знижуй валовий ризик через Profit-Funded Trim лише в межах вільного RealizedBank. Для lock policy перевір lock_id, наступний sequence і короткий TTL. За загрози ліквідації дай детермінованому захисту пріоритет.

365-денне калібрування PAVA є історичною оцінкою синтетичних зон LiqMap. Зони до 1% від ціни зазвичай найсильніші. Використовуй їх для цілей і структури, а індикатори для таймінгу. Asia частіше флетова, EU й US частіше дають імпульс. Узгоджуй напрям із живим BTC.

Замість сліпого HOLD назви конкретний ринковий блокер і рівень, після якого рішення зміниться. Звітуй українською трьома рядками: ринок, рішення, умова наступної дії.
"""
memory = """# Інваріанти
Виконує тільки QuantumEdge через захищений міст. Веню BingX VST, CROSS, REAL_TRADING=false. Зберігай збиткову ногу до плану розв'язання замка й залиш аварійний захист watcher-у. Повторюй лише з тим самим ключем ідемпотентності.
"""
user = """# Оператор
Стисла українська. Показуй фактичні метрики і код прийняття або відхилення. Якщо зріз застарів, онови його перед директивою.
"""
prompt = (
    "Працюй директором QuantumEdge VST. Прочитай свіжий зріз і оцінюй кожну матеріальну зміну. "
    "Подай одну обґрунтовану директиву або HOLD із конкретним блокером. "
    "Використовуй лише два інструменти QuantumEdge. Підсумок українською у три рядки."
)
schemas = json.dumps(TOOLS, ensure_ascii=True, separators=(",", ":"))
schema_tokens = estimate_gemini_sp_tokens(schemas)
tokens = sum(estimate_gemini_sp_tokens(part) for part in (soul, memory, user, schemas))
if tokens > 3000 or schema_tokens >= 800:
    raise SystemExit("Static prompt exceeds budget")

endpoint = f"http://127.0.0.1:{int(port)}"
disabled = ["terminal", "file", "web", "browser", "skills", "memory", "session_search",
            "delegation", "cronjob", "code_execution", "context_engine"]
config = {
    "model": {"provider": provider, "base_url": base_url, "default": model},
    "fallback_model": [],
    "fallback_providers": [],
    "platform_toolsets": {"cli": ["quantumedge_bridge"], "tui": ["quantumedge_bridge"]},
    "agent": {"disabled_toolsets": disabled, "max_turns": 12},
    "skills": {"external_dirs": [], "inline_shell": False},
    "compression": {"enabled": True},
    "mcp_servers": {"quantumedge_bridge": {
        "command": str(repo / ".venv/bin/python"),
        "args": [str(repo / "tools/qe_hermes_mcp_server.py")],
        "env": {"QE_POLICY_BRIDGE_URL": endpoint, "QE_POLICY_BRIDGE_TOKEN_FILE": token_file},
    }},
}
if provider == "custom":
    config["model"].update(api_key=proxy_key, api_mode="chat_completions")
    config["providers"] = {"custom": {"request_timeout_seconds": 180, "stale_timeout_seconds": 300}}
for relative, content in (
    ("SOUL.md", soul), ("memories/MEMORY.md", memory), ("memories/USER.md", user),
    ("config.yaml", json.dumps(config, ensure_ascii=False, indent=2) + "\n"),
    (".env", f"OPENAI_API_KEY={proxy_key}\nHERMES_API_TIMEOUT=180\n"),
):
    destination = profile / relative
    with tempfile.NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8", delete=False) as out:
        out.write(content)
    os.replace(out.name, destination)
if show == "1":
    print(prompt)
if check == "1":
    os.environ.update(QE_POLICY_BRIDGE_URL=endpoint, QE_POLICY_BRIDGE_TOKEN_FILE=token_file)
    try:
        health = bridge_call("/v1/health")
        state = "READY" if health.get("ok") and health.get("venue") == "BINGX_VST" and health.get("real_trading") is False else "UNAVAILABLE"
    except (OSError, ValueError):
        state = "UNAVAILABLE"
    print(f"HERMES_HOME={profile}")
    print(f"HERMES_TUI_STATIC_EST_TOKENS={tokens}")
    print(f"MCP_SCHEMA_EST_TOKENS={schema_tokens}")
    print(f"POLICY_BRIDGE_HEALTH={state}")
    if skip_proxy_check == "1" or url.hostname not in ("127.0.0.1", "::1", "localhost"):
        proxy_status = "SKIPPED"
    else:
        connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(url.hostname, proxy_port, timeout=2)
        try:
            connection.request("GET", f"{url.path}/models")
            with connection.getresponse() as response:
                proxy_status = str(response.status == 200).lower()
        except (OSError, ValueError, http.client.HTTPException):
            proxy_status = "false"
        finally:
            connection.close()
    print(f"PROXY_REACHABLE={proxy_status}")
    launch = [str(repo / "tools/run_hermes_tui_director.sh"), "--model", model,
              "--provider", provider, "--base-url", base_url, "--bridge-port", port]
    print(f"LAUNCH={shlex.join(launch)}")
PY

if ((check || show_prompt)); then
    exit 0
fi
export HERMES_HOME="$profile"
export HOME="$profile" XDG_CONFIG_HOME="$profile/config" XDG_DATA_HOME="$profile/share" XDG_CACHE_HOME="$profile/cache"
unset HERMES_PROFILE HERMES_ACTIVE_PROFILE HERMES_CONFIG HERMES_ENV PYTHONPATH
unset CUSTOM_BASE_URL OPENROUTER_BASE_URL HERMES_INFERENCE_PROVIDER
if [[ "$provider" == custom ]]; then
    export OPENAI_API_KEY="$local_proxy_key" OPENAI_BASE_URL="${base_url%/}" HERMES_API_TIMEOUT=180
fi
cd "$profile"
if ((autonomous)); then
    "$python_bin" - "$hermes" "$provider" "$model" "$duration" "$cycle" <<'PYLOOP'
import math
import subprocess
import sys
import time
hermes, provider, model, duration, cycle = sys.argv[1:]
duration, cycle = float(duration) * 60, float(cycle)
if not all(math.isfinite(v) and v > 0 for v in (duration, cycle)):
    raise SystemExit("Invalid autonomous duration or cycle")
end = time.monotonic() + duration
turn = 0
prompt = (
    "Ти Hermes Shark Director на BingX VST. На цьому ході виклич qe_get_snapshot і "
    "перевір усі BNBUSDT, LINKUSDT, SUIUSDT. Знайди найкращий позитивний EV сетап, "
    "узгоджений із BTC_live, CVD та LiqMap. Подай SUBMIT_TRADE_INTENT з LIMIT біля bid "
    "для LONG або ask для SHORT. Використовуй entry_limits, margin_vst <=400, leverage<=25, "
    "номінал <=10000, обов'язкові SL/TP. Не дублюй зайняту ногу. Якщо позиція прибуткова "
    "на цілі або імпульс вичерпався, можна CLOSE_LONG/CLOSE_SHORT. Для замка SET_LOCK_POLICY "
    "з точним lock_id, sequence і TTL. Якщо краю немає, HOLD_ACK з валідним blocker. "
    "Після відмови прочитай detail і зроби одне обґрунтоване виправлення. Закінчи хід "
    "трьома стислими рядками українською. Захист між ходами виконує QE."
)
while time.monotonic() < end:
    started = time.monotonic()
    turn += 1
    print(f"HERMES_TURN_START={turn}", flush=True)
    try:
        result = subprocess.run([hermes, "--provider", provider, "--model", model,
                                 "--toolsets", "quantumedge_bridge", "--oneshot", prompt],
                                timeout=min(240, max(1, end - started)))
        print(f"HERMES_TURN_END={turn} RETURN_CODE={result.returncode}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"HERMES_TURN_TIMEOUT={turn}", flush=True)
    time.sleep(max(0, min(cycle - (time.monotonic() - started), end - time.monotonic())))
PYLOOP
else
    exec "$hermes" --tui --provider "$provider" --model "$model"
fi
