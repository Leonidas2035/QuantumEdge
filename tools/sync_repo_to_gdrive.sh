#!/usr/bin/env bash
# Reusable, idempotent clean-code mirror + AI-readable Markdown bundle sync:
#   Local repo -> (optional) GitHub push -> Google Drive (via rclone sync)
#
# Strict RAM-first staging in /dev/shm (cleaned on exit via trap).
# ZERO secrets, credentials, caches, datasets, models, or runtime artifacts synced.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
REMOTE="${QE_GDRIVE_CODE_REMOTE:-gdrive:QuantumEdge-Code-Sync}"
STAGE_DIR="${QE_GDRIVE_STAGE_DIR:-/dev/shm/quantumedge/gdrive_sync_stage}"
REPORT_PREVIEW_MD="${REPORT_PREVIEW_MD:-/dev/shm/quantumedge/arena_v3/preview_180d_v35/Indicator_Arena_v35_Report.md}"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PUSH_GITHUB=0
DRY_RUN=0
NO_BUNDLES=0
BUNDLES_ONLY=0

usage() {
    cat <<'EOF'
Usage: sync_repo_to_gdrive.sh [options]

Options:
  --remote <remote:path>   rclone destination (default: gdrive:QuantumEdge-Code-Sync)
  --stage-dir <tmpfs_dir>  RAM-first staging dir (default: /dev/shm/quantumedge/gdrive_sync_stage)
  --push-github            Push current committed branch to origin after secret verification
  --dry-run                Pass --dry-run to rclone sync and skip git push
  --no-bundles             Mirror only (skip generating AI Markdown bundles)
  --bundles-only           Sync AI Markdown bundles only (fast ~5s refresh)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --remote)
            REMOTE="$2"
            shift 2
            ;;
        --stage-dir)
            STAGE_DIR="$2"
            shift 2
            ;;
        --push-github)
            PUSH_GITHUB=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --no-bundles)
            NO_BUNDLES=1
            shift
            ;;
        --bundles-only)
            BUNDLES_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# 1. Preflight: verify rclone & target remote (names only; NEVER read rclone.conf)
if ! command -v "${RCLONE_BIN}" >/dev/null 2>&1 && [[ ! -x "${RCLONE_BIN}" ]]; then
    echo "ERROR: rclone is not installed or not executable (${RCLONE_BIN})." >&2
    echo "Install & configure as operator:" >&2
    echo "  sudo apt-get update && sudo apt-get install -y rclone" >&2
    echo "  rclone config   # create remote 'gdrive' (type: drive)" >&2
    exit 1
fi

REMOTE_NAME="${REMOTE%%:*}:"
if ! "${RCLONE_BIN}" listremotes 2>/dev/null | grep -Fxq "${REMOTE_NAME}"; then
    echo "ERROR: rclone remote '${REMOTE_NAME}' is not configured." >&2
    echo "Run as operator:" >&2
    echo "  rclone config   # create remote '${REMOTE_NAME%:}' (type: drive, scope: drive)" >&2
    echo "  rclone listremotes" >&2
    exit 1
fi

# 2. Cleanup trap so /dev/shm stays spotless on exit or error
cleanup() {
    if [[ -n "${STAGE_DIR}" ]] && [[ "${STAGE_DIR}" != "/" ]] && [[ -d "${STAGE_DIR}" ]]; then
        rm -rf "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/repo_mirror" "${STAGE_DIR}/bundles"

# 3. Optional GitHub push (never auto-commits; checks staged files for secrets first)
if [[ "${PUSH_GITHUB}" -eq 1 ]]; then
    if [[ -d "${REPO_ROOT}/.git" ]]; then
        CUR_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD)"
        UNSTAGED="$(git -C "${REPO_ROOT}" status --short || true)"
        if [[ -n "${UNSTAGED}" ]]; then
            echo "INFO: Unstaged/untracked files present (NOT auto-committed):"
            echo "${UNSTAGED}"
        fi
        STAGED_SECRETS="$(git -C "${REPO_ROOT}" diff --cached --name-only | grep -iE '(^\.env($|\.)|\.key$|\.pem$|\.p12$|\.crt$|\.enc$|secret|credential|token|rclone\.conf$)' || true)"
        if [[ -n "${STAGED_SECRETS}" ]]; then
            echo "BLOCKED_SECRET_STAGED: Refusing git push; sensitive files staged:" >&2
            echo "${STAGED_SECRETS}" >&2
            exit 1
        fi
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "[DRY-RUN] git -C ${REPO_ROOT} push origin ${CUR_BRANCH}"
        else
            git -C "${REPO_ROOT}" push origin "${CUR_BRANCH}"
            echo "GITHUB_PUSHED: origin/${CUR_BRANCH}"
        fi
    else
        echo "WARN: --push-github requested but ${REPO_ROOT}/.git not found; skipping." >&2
    fi
fi

# 4. RAM-First Staging + Strict Deny List + Hard Post-Filter Secret Scanner
"${PYTHON_BIN}" - "${REPO_ROOT}" "${STAGE_DIR}" "${NO_BUNDLES}" "${REPORT_PREVIEW_MD}" <<'PYEOF'
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
stage_dir = Path(sys.argv[2]).resolve()
no_bundles = sys.argv[3] == "1"
preview_md = Path(sys.argv[4])

mirror_dir = stage_dir / "repo_mirror"
bundles_dir = stage_dir / "bundles"

SOURCE_DIRS = ("src", "tools", "scripts", "config", "tests")
ROOT_FILES = ("pyproject.toml", "README.md")

DENY_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "node_modules", "data",
    "runtime", "reports", "models", "logs", "tmp", "hermes_agent",
}

DENY_FILE_PATTERNS = (
    "*.pyc", "*.pyo", "*.parquet", "*.csv", "*.jsonl", "*.sqlite",
    "*.sqlite3", "*.sqlite-*", "*.db", "*.log", "*.gguf", "*.bin",
    "*.pt", "*.onnx", "*.zip", "*.tar", "*.tar.gz", "*.tgz", "*.tar.bz2",
    "*.tar.xz", ".env", ".env.*", "*.env", "*.enc", "*.key", "*.pem", "*.crt",
    "*.p12", "*secret*", "*credential*", "*token*", "rclone.conf",
)

DENY_REL_PATHS = {
    "config/firecrawl.key",
    "tools/verify_antigravity_bridge.py",
}

CONFIG_ALLOWED_EXTS = {".yaml", ".yml", ".json"}

# Secret content patterns (self-referential scanner files excluded from literal regex check)
SELF_SCANNER_EXEMPT = {
    "tools/sync_repo_to_gdrive.sh",
    "tests/test_sync_repo_to_gdrive.py",
}
PRIVATE_KEY_RE = re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY")
ASSIGNED_SECRET_RE = re.compile(
    r"(?:API_KEY|SECRET_KEY)\s*=\s*['\"]?([A-Za-z0-9_/+=-]{16,})['\"]?"
)
DUMMY_VALUE_RE = re.compile(
    r"(your_|placeholder|example|dummy|fake|test_|changeme|sample|mock|xxxx)",
    re.IGNORECASE,
)


def is_denied_rel(rel_posix: str) -> bool:
    low = rel_posix.lower()
    if low in DENY_REL_PATHS:
        return True
    parts = rel_posix.split("/")
    for part in parts[:-1]:
        if part.lower() in DENY_DIRS:
            return True
    name = parts[-1].lower()
    if name in DENY_DIRS:
        return True
    for pat in DENY_FILE_PATTERNS:
        if fnmatch.fnmatch(name, pat):
            return True
    # config/: YAML/JSON configs ONLY
    if parts[0].lower() == "config":
        ext = Path(name).suffix.lower()
        if ext not in CONFIG_ALLOWED_EXTS:
            return True
    return False


def stage_mirror() -> list[Path]:
    staged_files: list[Path] = []
    for root_file in ROOT_FILES:
        src = repo_root / root_file
        if src.is_file() and not is_denied_rel(root_file):
            dst = mirror_dir / root_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            staged_files.append(dst)

    for top in SOURCE_DIRS:
        top_dir = repo_root / top
        if not top_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top_dir):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in DENY_DIRS)
            for fname in sorted(filenames):
                src = Path(dirpath) / fname
                if src.is_symlink() or not src.is_file():
                    continue
                rel_posix = src.relative_to(repo_root).as_posix()
                if is_denied_rel(rel_posix):
                    continue
                dst = mirror_dir / rel_posix
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                staged_files.append(dst)
    return sorted(staged_files)


def scan_staged_for_secrets(base_dir: Path) -> None:
    """Hard fail-closed verification across ALL staged files (mirror + bundles)."""
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base_dir).as_posix()
        rel_inner = rel.split("/", 1)[1] if "/" in rel else rel
        name_low = path.name.lower()
        for pat in (".env", ".env.*", "*.enc", "*.key", "*.pem", "*.crt", "*.p12", "*secret*", "*credential*", "*token*", "rclone.conf"):
            if fnmatch.fnmatch(name_low, pat):
                print(f"SECRET_SCAN_FAILED: forbidden filename staged: {rel}", file=sys.stderr)
                sys.exit(1)
        if rel_inner in SELF_SCANNER_EXEMPT:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if PRIVATE_KEY_RE.search(text):
            print(f"SECRET_SCAN_FAILED: private key marker found in staged file: {rel}", file=sys.stderr)
            sys.exit(1)
        # Skip test fixture dummy strings for ASSIGNED_SECRET_RE
        if rel_inner.startswith("tests/"):
            continue
        for m in ASSIGNED_SECRET_RE.finditer(text):
            val = m.group(1)
            if not DUMMY_VALUE_RE.search(val):
                print(f"SECRET_SCAN_FAILED: potential hardcoded API/SECRET_KEY value in staged file: {rel}", file=sys.stderr)
                sys.exit(1)


def _git_out(*args: str) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def write_bundle(bundle_name: str, rel_files: list[str], title: str) -> None:
    out_path = bundles_dir / bundle_name
    parts: list[str] = [f"# {title}\n"]
    for rel in rel_files:
        if is_denied_rel(rel):
            continue
        staged = mirror_dir / rel
        if not staged.is_file():
            continue
        content = staged.read_text(encoding="utf-8", errors="replace")
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        ext = staged.suffix.lstrip(".") or "text"
        fence = "python" if ext == "py" else ("bash" if ext == "sh" else ext)
        parts.append(f"\n---\n# FILE: {rel} ({n_lines} lines)\n\n```{fence}\n{content}\n```\n")
    out_path.write_text("".join(parts), encoding="utf-8")


def build_manifest(staged_files: list[Path]) -> None:
    branch = _git_out("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    head = _git_out("rev-parse", "HEAD") or "unknown"
    log15 = _git_out("log", "-n", "15", "--oneline") or "(no git log)"
    status_short = _git_out("status", "--short") or "(clean)"
    rel_list = sorted(p.relative_to(mirror_dir).as_posix() for p in staged_files)

    lines = [
        "# QE_REPO_MANIFEST",
        "",
        f"- **Branch:** `{branch}`",
        f"- **HEAD:** `{head}`",
        f"- **Mirrored Files:** `{len(rel_list)}`",
        "",
        "## Recent Commits (`git log -n 15 --oneline`)",
        "```text",
        log15,
        "```",
        "",
        "## Working Tree (`git status --short`)",
        "```text",
        status_short,
        "```",
        "",
        "## Sorted `repo_mirror/` File List",
        "```text",
        *rel_list,
        "```",
    ]
    if preview_md.is_file():
        lines.extend([
            "",
            "---",
            "## Latest Arena v3.5 Preview Report (Read-Only)",
            "",
            preview_md.read_text(encoding="utf-8", errors="replace"),
        ])
    (bundles_dir / "QE_REPO_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


staged = stage_mirror()
if not no_bundles:
    build_manifest(staged)
    write_bundle(
        "QE_ARENA_V35_BUNDLE.md",
        [
            "tools/run_indicator_arena.py",
            "src/quantum_edge_core/evaluation/model_arena.py",
            "src/quantum_edge_core/evaluation/indicator_arena.py",
            "src/quantum_edge_core/market_data/institutional_features.py",
            "src/quantum_edge_core/market_data/replay_store.py",
            "tools/download_arena_dataset.py",
        ],
        "QE_ARENA_V35_BUNDLE",
    )
    write_bundle(
        "QE_LIVE_EXEC_BUNDLE.md",
        [
            "src/quantum_edge_core/orchestrator/policy_bridge.py",
            "src/quantum_edge_core/execution/position_protection.py",
            "src/quantum_edge_core/execution/bingx_vst_adapter.py",
            "tools/run_vst_session.py",
            "scripts/qe_start.sh",
            "src/quantum_edge_core/strategies/xrp_dca_hedge_engine.py",
            "src/quantum_edge_core/dyn_dca_bot/main.py",
        ],
        "QE_LIVE_EXEC_BUNDLE",
    )

# Hard fail-closed post-filter secret scan across mirror + bundles
scan_staged_for_secrets(stage_dir)

mirror_bytes = sum(p.stat().st_size for p in mirror_dir.rglob("*") if p.is_file())
bundle_files = sorted(p for p in bundles_dir.rglob("*") if p.is_file())
bundle_bytes = sum(p.stat().st_size for p in bundle_files)
print(
    f"STAGE_OK: mirror_files={len(staged)} mirror_mb={mirror_bytes / (1024*1024):.2f} "
    f"bundle_files={len(bundle_files)} bundle_mb={bundle_bytes / (1024*1024):.2f}"
)
for bf in bundle_files:
    print(f"BUNDLE_SIZE: {bf.name}={bf.stat().st_size / 1024:.1f}KB")
PYEOF

# 5. Sync clean mirror + AI bundles to Google Drive via rclone sync
DRY_FLAG=()
if [[ "${DRY_RUN}" -eq 1 ]]; then
    DRY_FLAG=("--dry-run")
fi

if [[ "${NO_BUNDLES}" -eq 0 ]]; then
    echo "SYNC_START: ${STAGE_DIR}/bundles -> ${REMOTE}/bundles"
    "${RCLONE_BIN}" sync "${STAGE_DIR}/bundles" "${REMOTE}/bundles" \
        --transfers 4 --fast-list "${DRY_FLAG[@]}"
fi

if [[ "${BUNDLES_ONLY}" -eq 0 ]]; then
    echo "SYNC_START: ${STAGE_DIR}/repo_mirror -> ${REMOTE}/repo_mirror"
    "${RCLONE_BIN}" sync "${STAGE_DIR}/repo_mirror" "${REMOTE}/repo_mirror" \
        --transfers 8 --checkers 16 --fast-list "${DRY_FLAG[@]}"
fi

TOTAL_FILES="$(find "${STAGE_DIR}" -type f | wc -l)"
TOTAL_BYTES="$(du -sb "${STAGE_DIR}" | awk '{print $1}')"
TOTAL_MB="$("${PYTHON_BIN}" -c "print(f'{${TOTAL_BYTES} / (1024 * 1024):.2f}')")"
echo "SYNC_COMPLETE: dry_run=${DRY_RUN} total_files=${TOTAL_FILES} total_mb=${TOTAL_MB} remote=${REMOTE}"
