"""XRP DCA runner: fail closed until same-leg DCA execution is supported."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='XRP DCA hedge runner (execution integration pending)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live-vst', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--symbol', default='XRPUSDT', choices=['XRPUSDT'])
    parser.add_argument('--capital-budget-vst', type=float, default=1000.0)
    parser.add_argument('--leverage', type=int, default=20)
    parser.add_argument('--base-margin-vst', type=float, default=120.0)
    parser.add_argument('--target-net-tp-vst', type=float, default=12.0)
    parser.add_argument('--director-interval-sec', type=float, default=900.0)
    parser.add_argument('--transport', choices=['codex-direct'], default='codex-direct')
    parser.add_argument('--codex-reasoning-effort', choices=['low', 'medium', 'high'], default='high')
    parser.add_argument('--local-reporter-url', default=None)
    parser.add_argument('--duration-minutes', type=float, default=15.0)
    parser.add_argument('--tick-interval-sec', type=float, default=2.0)
    parser.add_argument('--report-out')
    parser.add_argument('--sync-gdrive', action='store_true')
    return parser


def main() -> int:
    build_parser().parse_args()
    print('BLOCKED: Canonical LeanExecutor rejects same-side DCA additions; no market data or orders requested.')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
