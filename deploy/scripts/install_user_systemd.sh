#!/usr/bin/env bash
# Install/verify only. Never enable or start trading implicitly.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
unit_dir="${HOME}/.config/systemd/user"
mkdir -p "$unit_dir"
for unit in qe-local-llm qe-market-hub qe-vst-soak; do
    install -m 0644 "$repo_root/deploy/systemd/user/${unit}.service" "$unit_dir/${unit}.service"
done
systemctl --user daemon-reload
systemd-analyze --user verify "$unit_dir/qe-local-llm.service" "$unit_dir/qe-market-hub.service" "$unit_dir/qe-vst-soak.service"
loginctl show-user "$(id -un)" -p Linger
printf '%s\n' 'Verified user units; no services enabled or started.'
