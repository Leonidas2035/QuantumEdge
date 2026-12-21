"""Offline unit tests for tools/sync_repo_to_gdrive.sh (zero real network)."""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "tools" / "sync_repo_to_gdrive.sh"


def _make_mock_rclone(tmp_path: Path, capture_file: Path) -> Path:
    bin_path = tmp_path / "mock_rclone.sh"
    bin_path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "listremotes" ]]; then
    echo "gdrive:"
    exit 0
fi
echo "$*" >> "{capture_file}"
# Snapshot staged filenames before cleanup trap runs
for arg in "$@"; do
    if [[ -d "$arg" ]]; then
        find "$arg" -type f | sort >> "{capture_file}.files"
    fi
done
exit 0
""",
        encoding="utf-8",
    )
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IEXEC)
    return bin_path


def _seed_fake_repo(repo_dir: Path) -> None:
    (repo_dir / "src" / "pkg").mkdir(parents=True)
    (repo_dir / "tools").mkdir(parents=True)
    (repo_dir / "scripts").mkdir(parents=True)
    (repo_dir / "config").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "data").mkdir(parents=True)
    (repo_dir / "runtime").mkdir(parents=True)
    (repo_dir / ".venv" / "lib").mkdir(parents=True)
    (repo_dir / "src" / "pkg" / "__pycache__").mkdir(parents=True)

    # Clean allowed files
    (repo_dir / "pyproject.toml").write_text("[project]\nname = 'qe'\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# QuantumEdge\n", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "ok.py").write_text("VALUE = 42\n", encoding="utf-8")
    (repo_dir / "tools" / "run_indicator_arena.py").write_text("print('arena')\n", encoding="utf-8")
    (repo_dir / "scripts" / "qe_start.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    (repo_dir / "config" / "dca.yaml").write_text("enabled: false\n", encoding="utf-8")
    (repo_dir / "tests" / "test_ok.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    # Forbidden / secret / cache / data files that MUST NEVER be staged
    (repo_dir / ".env").write_text("TOP_SECRET=1\n", encoding="utf-8")
    (repo_dir / "config" / "firecrawl.key").write_text("fc-secret\n", encoding="utf-8")
    (repo_dir / "config" / "cert.pem").write_text("CERT\n", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "dump.parquet").write_bytes(b"PAR1")
    (repo_dir / "src" / "pkg" / "leak.pem").write_text("PEM\n", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "__pycache__" / "ok.cpython-312.pyc").write_bytes(b"PYC")
    (repo_dir / ".venv" / "lib" / "site.py").write_text("x=1\n", encoding="utf-8")
    (repo_dir / "data" / "secret.parquet").write_bytes(b"PAR1")
    (repo_dir / "runtime" / "state.sqlite3").write_bytes(b"SQL")


def test_sync_excludes_secrets_caches_and_datasets_dry_run_and_cleans_stage(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    stage = tmp_path / "stage"
    capture = tmp_path / "rclone_calls.log"
    _seed_fake_repo(repo)
    mock_rclone = _make_mock_rclone(tmp_path, capture)

    env = os.environ.copy()
    env.update(
        {
            "REPO_ROOT": str(repo),
            "RCLONE_BIN": str(mock_rclone),
            "REPORT_PREVIEW_MD": str(tmp_path / "nonexistent_preview.md"),
        }
    )
    proc = subprocess.run(
        [
            "bash",
            str(SCRIPT_PATH),
            "--remote",
            "gdrive:QuantumEdge-Code-Sync",
            "--stage-dir",
            str(stage),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout
    assert "SYNC_COMPLETE: dry_run=1" in proc.stdout

    # Stage dir MUST be cleaned up by trap
    assert not stage.exists()

    # Verify rclone sync invocations include --dry-run and exact targets (bundles first, then repo_mirror)
    calls = capture.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert "sync " in calls[0] and "gdrive:QuantumEdge-Code-Sync/bundles" in calls[0] and "--dry-run" in calls[0]
    assert "sync " in calls[1] and "gdrive:QuantumEdge-Code-Sync/repo_mirror" in calls[1] and "--dry-run" in calls[1]

    # Verify forbidden files were strictly excluded
    staged_list = (tmp_path / "rclone_calls.log.files").read_text(encoding="utf-8")
    for forbidden in (".env", "firecrawl.key", ".pem", ".parquet", "__pycache__", ".pyc", ".venv", "/data/", "/runtime/", "sqlite3"):
        assert forbidden not in staged_list, f"Forbidden pattern {forbidden!r} leaked into stage:\n{staged_list}"

    # Verify clean mirror & AI bundle files were staged
    assert "src/pkg/ok.py" in staged_list
    assert "config/dca.yaml" in staged_list
    assert "bundles/QE_REPO_MANIFEST.md" in staged_list
    assert "bundles/QE_ARENA_V35_BUNDLE.md" in staged_list
    assert "bundles/QE_LIVE_EXEC_BUNDLE.md" in staged_list


def test_sync_secret_scanner_fails_closed_on_private_key_in_src(tmp_path: Path) -> None:
    repo = tmp_path / "repo_leak"
    stage = tmp_path / "stage_leak"
    capture = tmp_path / "rclone_leak.log"
    _seed_fake_repo(repo)
    (repo / "src" / "pkg" / "bad_module.py").write_text(
        'KEY = "-----BEGIN PRIVATE KEY-----\\nabc\\n"\n',
        encoding="utf-8",
    )
    mock_rclone = _make_mock_rclone(tmp_path, capture)

    env = os.environ.copy()
    env.update(
        {
            "REPO_ROOT": str(repo),
            "RCLONE_BIN": str(mock_rclone),
            "REPORT_PREVIEW_MD": str(tmp_path / "nonexistent_preview.md"),
        }
    )
    proc = subprocess.run(
        ["bash", str(SCRIPT_PATH), "--stage-dir", str(stage), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "SECRET_SCAN_FAILED" in proc.stderr
    assert not capture.exists()
    assert not stage.exists()
