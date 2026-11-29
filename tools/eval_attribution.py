#!/usr/bin/env python3
"""Report realized attribution from offline fixtures or read-only runtime ledgers."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

# Support direct execution from a source checkout without installing the package.
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantum_edge_core.evaluation.alpha_attribution import AlphaAttributionEngine, HoldDecisionInput, TradeRecordInput


def synthetic_inputs():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    trades = []
    for i, bps in enumerate((50, -20, 35, -12, 60, 14)):
        side = "SHORT" if i % 2 else "LONG"
        trades.append(TradeRecordInput(
            trade_id=f"synthetic-{i}", ts_utc=start + timedelta(minutes=i),
            symbol=("BNBUSDT", "LINKUSDT", "SUIUSDT")[i % 3], side=side,
            entry_price=100, exit_price=100 * (1 + (1 if side == "LONG" else -1) * bps / 10000),
            notional_vst=1000, gross_pnl_vst=bps/10, fees_vst=.25, funding_vst=.05,
            slippage_bps=1, mfe_bps=max(bps, 0), mae_bps=min(bps, 0), htf_status="ALIGNED",
            trigger_source="CUSUM", indicator_tags=["momentum"]))
    return trades, [HoldDecisionInput(decision_id="synthetic-hold", symbol="BNBUSDT", ts_utc=start,
                                      best_future_move_bps=12, roundtrip_cost_bps=5)]


def markdown(summary, source):
    data = summary.model_dump(mode="json")
    lines = ["# Alpha attribution", "", f"Source: {source}", "", "| Metric | Value |", "|---|---:|"]
    for key, value in data.items():
        if not isinstance(value, dict):
            lines.append(f"| {key} | {value if value is not None else 'n/a'} |")
    for title, groups in (("Symbol", summary.by_symbol), ("HTF status", summary.by_htf_status),
                          ("Trigger", summary.by_trigger), ("Indicator", summary.by_indicator)):
        lines.extend(["", f"## {title}", "", "| Group | Trades | Net VST | Net bps/trade |",
                      "|---|---:|---:|---:|"])
        for key, metrics in sorted(groups.items()):
            label = str(key).replace("|", r"\|").replace("\n", " ")
            lines.append(f"| {label} | {metrics['total_trades']} | {metrics['net_pnl_vst']:.4f} | {metrics['net_expectancy_bps']:.4f} |")
    lines.extend(["", "## Drift", "", f"Recommended action: {summary.drift_signal.recommended_action}",
                  f"Page-Hinkley statistic: {summary.drift_signal.ph_stat:.4f}", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--ledger-db", type=Path, default=Path("runtime/usage_ledger.sqlite3"))
    parser.add_argument("--orders-db", type=Path, default=Path("runtime/lean_orders.sqlite3"))
    parser.add_argument("--journal", type=Path, default=Path("runtime/lean_trade_journal.jsonl"))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--lambda-z", type=float, default=5.0, help="PH threshold (default 5; calibrated 40-trade profile: 7)")
    args = parser.parse_args(argv)
    engine = AlphaAttributionEngine(lambda_z=args.lambda_z)
    trades, holds = synthetic_inputs() if args.synthetic else engine.load_from_runtime(
        args.ledger_db, args.orders_db, args.journal)
    summary = engine.evaluate(trades, holds)
    report = markdown(summary, "synthetic" if args.synthetic else "runtime")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report, encoding="utf-8")
    print(json.dumps(summary.model_dump(mode="json"), allow_nan=False) if args.json else report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
