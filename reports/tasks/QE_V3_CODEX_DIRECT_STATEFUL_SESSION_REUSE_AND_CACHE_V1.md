# Codex direct session reuse and cache telemetry

`run_vst_session.py --transport codex-direct --reuse-session` now starts a persisted Codex thread. Follow-up turns resume by UUID and send the current cycle plus any changed P0 or P1 sections. The transport rotates after 30 successful turns by default. A missing or invalid resume target triggers one fresh start with the full prompt. The retry links to the failed attempt in the ledger. Stateless calls continue to use `--ephemeral`.

Local Codex CLI 0.172.0 accepted the resume argument layout in a help-only check. The supported options include `--json`, `--output-schema`, `-o` / `--output-last-message`, `-m` / `--model`, `-c` / `--config`, `--skip-git-repo-check` and stdin via `-`. Resume uses the subprocess working directory and the `sandbox_mode="read-only"` config override. Opt-in history uses Codex's local session storage.

Compileall passed. The requested offline suite passed 10 tests with one Hypothesis configuration warning. The tests verify resume arguments, prefix updates, rotation, fallback, quota handling and ledger accounting for `cached_input_tokens`. Actual provider cache hits and live session resume were outside offline verification. Exchange, model provider and agy call counts were zero.
