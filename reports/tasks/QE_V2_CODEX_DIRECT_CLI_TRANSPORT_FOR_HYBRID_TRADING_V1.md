# Codex direct CLI transport

- Base: `origin/feat/qe-v2-11-12-attribution-arena-systemd` at `a1c1b63eb96eba461c1f56067c2a574f5e1507c4`; that commit was not an ancestor of `origin/main` at fetch.
- CLI: `/home/layman/.local/bin/codex`, `codex-cli 0.172.0`. `codex exec --help` confirms `--json`, `-o`/`--output-last-message`, `--output-schema`, `-m`/`--model`, `-c`/`--config`, `-s`/`--sandbox read-only`, `-C`/`--cd`, `--skip-git-repo-check`, `--ephemeral`, and `-` to read prompt from stdin.
- Added stateless `CodexDirectCliTransport`, schema normalization and temporary-file cleanup, JSONL usage, quota/timeout records, CLI options, and default model selection. Codex usage without a reasoning token counter leaves thinking and IECU unknown. The existing quota status is `QUOTA_REACHED`.
- The default workspace is `/dev/shm/quantumedge/codex_exec_cwd`; its ancestry is checked for `.git` and `AGENTS.md`. Read-only sandbox and prompt instructions are not a filesystem read-isolation boundary.
- Offline validation: compileall passed; targeted pytest: 35 passed, 1 Hypothesis configuration warning. No exchange or provider calls, no agy calls. Real headless ping and live schema compatibility were not tested because provider access is not authorized.
- Next gate: operator-authorized 15-minute hybrid VST test with local 4B and Codex direct after separately authorizing provider/exchange access.
