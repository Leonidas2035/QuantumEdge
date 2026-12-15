#!/usr/bin/env python3
"""Zero-Cloud-Cost Dry-Run Preview Generator for Hourly Cloud Strategist.

Fetches 1 read-only live BingX VST market snapshot (7 pairs, REAL_TRADING=false),
runs optional local CPU Risk Critic (:8082) precheck, renders real 4h/1h/15m/5m PNG charts,
and writes the complete preview package into `--out-dir` (default:
`/dev/shm/quantumedge/strategist_preview/`) with ZERO cloud LLM calls and ZERO exchange orders.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Any

# Hard safety enforcement: never allow real trading from preview CLI
os.environ["REAL_TRADING"] = "false"
os.environ.setdefault("QE_VENUE_ID", "BINGX_VST")

from quantum_edge_core.execution.bingx_vst_adapter import create_bingx_vst_client
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.chart_renderer import render_hourly_chart_pack
from quantum_edge_core.orchestrator.deterministic_orchestrator import PreFetchCoordinator
from quantum_edge_core.orchestrator.hourly_strategist import HourlyStrategist
from quantum_edge_core.orchestrator.policy_bridge import LocalCpuRiskCritic
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler
from quantum_edge_core.orchestrator.trading_journal import TradingJournal
from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import LocalForecastProvider, _build_offline_mock_bundle, _enrich_bundle_v45_signals

DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT")


async def generate_preview(
    *,
    out_dir: Path,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    local_critic_url: str = "http://127.0.0.1:8082/v1",
    local_critic_model: str = "qwen3.5-4b",
    offline_mock: bool = False,
    img_format: str = "webp",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    venue = build_venue_profile("BINGX_VST")
    assembler = PrefixContextAssembler(snapshot_format="v45")
    forecast_provider = LocalForecastProvider(refit_interval_sec=900.0)
    scenario_engine = ScenarioEngine(venue=venue)

    source_mode = "OFFLINE_MOCK"
    bundle: Any = None
    if not offline_mock:
        try:
            client = create_bingx_vst_client()
            prefetch = PreFetchCoordinator(
                client,
                symbols=list(symbols),
                include_btc_leader=True,
            )
            bundle = await prefetch.fetch_all(include_analytics=True)
            source_mode = "LIVE_BINGX_VST_READONLY"
        except Exception as exc:
            print(f"[WARN] Live BingX VST read-only fetch failed ({type(exc).__name__}: {exc}); falling back to offline mock bundle", file=sys.stderr)
            bundle = None

    if bundle is None:
        bundle = _build_offline_mock_bundle(list(symbols))
        source_mode = "OFFLINE_MOCK"

    forecasts = await asyncio.to_thread(forecast_provider.build_forecasts, bundle)
    await asyncio.to_thread(_enrich_bundle_v45_signals, bundle)
    for sym, fc in forecasts.items():
        ctx = bundle.contexts_by_symbol[sym]
        snap_m = ctx.get("market_snapshot") or {}
        micro_m = ctx.get("microstructure_and_liquidity") or {}
        inst_m = micro_m.get("institutional_features") or {}
        spr = float(snap_m.get("spread_bps") or venue.get_spec(sym).typical_spread_bps)
        fund_bps = float((ctx.get("derivatives") or {}).get("funding_rate", 0.0001) or 0.0) * 10_000.0
        atr_bps = float(inst_m.get("atr_15m_bps") or 40.0)
        bundle.scenarios_by_symbol[sym] = scenario_engine.evaluate_from_bundle(
            symbol=sym,
            forecast=fc,
            live_spread_bps=spr,
            funding_8h_bps=fund_bps,
            atr_15m_bps=max(10.0, atr_bps),
            features={k: inst_m[k] for k in ("regime", "ker20", "vwap_z", "resid_alpha_4h_bps") if inst_m.get(k) is not None},
        )

    v45_prompt = assembler.assemble_v45_snapshot(
        bundle=bundle,
        trigger_summary="PREVIEW_STRAT_INIT",
        forecasts_by_symbol=forecasts,
        institutional_by_symbol=getattr(bundle, "institutional_by_symbol", None),
        deribit_vol=getattr(bundle, "deribit_vol", None),
        alarms_5s=[],
        journal_cards=[],
        account_risk_ctx={
            "equity_vst": ((bundle.vst_status or {}).get("balance_vst") or {}).get("equity", 261500.0),
            "pair_cap_vst": 1000.0,
            "cppi_cushion_pct": 20.0,
            "drawdown_pct": 0.0,
        },
    )

    snapshot = {
        "snapshot_id": bundle.snapshot_id,
        "snapshot_format": "v45",
        "v45_p1_slow": v45_prompt.p1_slow,
        "v45_p2_dynamic": v45_prompt.p2_dynamic,
        "provider_truth": {
            "open_positions": (bundle.vst_status or {}).get("open_positions") or [],
            "open_orders": (bundle.vst_status or {}).get("open_orders") or [],
        },
        "cppi_status": {"regime": "NORMAL", "allow_new_entries": True, "drawdown_pct": 0.0, "buffer_pct": 20.0, "multiplier": 1.0},
    }

    # Optional local CPU Risk Critic (:8082) precheck (0 cloud calls!)
    critic_precheck: list[dict[str, Any]] = []
    critic_latency_ms: float | None = None
    if local_critic_url:
        critic = LocalCpuRiskCritic(base_url=local_critic_url, model=local_critic_model, timeout_sec=12.0)
        top_cands = []
        p2_wire = str(v45_prompt.p2_dynamic or "")
        for sym, sc in sorted((bundle.scenarios_by_symbol or {}).items()):
            l_ev = getattr(getattr(sc, "long_eval", None), "best_ev_bps", None)
            s_ev = getattr(getattr(sc, "short_eval", None), "best_ev_bps", None)
            intended_dir = "LONG" if float(l_ev if l_ev is not None else -999) >= float(s_ev if s_ev is not None else -999) else "SHORT"
            ev_chosen = l_ev if intended_dir == "LONG" else s_ev
            sym_wire = next((ln for ln in p2_wire.splitlines() if ln.startswith(f"PAIR_V2|{sym}|")), "")
            top_cands.append({
                "symbol": sym,
                "direction": intended_dir,
                "ev_chosen": ev_chosen,
                "evL": l_ev,
                "evS": s_ev,
                "htf": next((p for p in sym_wire.split("|") if p.startswith("HTF:")), ""),
                "p4": next((p for p in sym_wire.split("|") if p.startswith("P4:")), ""),
                "t5m": next((p for p in sym_wire.split("|") if p.startswith("T5M:")), ""),
            })
        top_cands.sort(key=lambda x: float(x.get("ev_chosen") if x.get("ev_chosen") is not None else -999), reverse=True)
        btc_leader = getattr(bundle, "market_leader", None) or {}
        t0 = time.monotonic()
        critic_precheck = await critic.precheck_candidates_async(
            active_positions=list(snapshot["provider_truth"]["open_positions"])[:3],
            top_setups=top_cands[:3],
            btc_context=f"px={btc_leader.get('px')} 4h={btc_leader.get('btc_4h_regime')}",
        )
        critic_latency_ms = round((time.monotonic() - t0) * 1000.0, 1)

    # Render real 4h/1h/15m/5m WebP charts (max 2-3: BTCUSDT + active positions / top candidate)
    chart_paths = render_hourly_chart_pack(
        bundle,
        charts_dir,
        run_id="preview",
        open_positions=snapshot["provider_truth"]["open_positions"],
        max_charts=2,
        image_format=img_format,
    )

    journal = TradingJournal(ram_dir=out_dir / "_tmp_journal")
    strategist = HourlyStrategist(workspace_dir=out_dir / "_tmp_ws", charts_root=charts_dir)

    init_prompt = strategist.build_init_prompt(
        bundle=bundle,
        snapshot=snapshot,
        journal=journal,
        chart_paths=chart_paths,
        critic_precheck=critic_precheck,
    )
    strategist.turn_count = 1
    delta_prompt = strategist.build_delta_prompt(
        bundle=bundle,
        snapshot=snapshot,
        journal=journal,
        chart_paths=chart_paths,
        critic_precheck=critic_precheck,
        director_notes="Preview Turn-2 delta after 1h candle close.",
    )

    schema_text = strategist.schema_path.read_text(encoding="utf-8")
    cmd_turn1 = strategist.build_cli_command(charts_dir=charts_dir, resume_conversation_id=None)
    cmd_turn2 = strategist.build_cli_command(charts_dir=charts_dir, resume_conversation_id="<CONVERSATION_ID_FROM_TURN_1>")

    (out_dir / "init_prompt.txt").write_text(init_prompt, encoding="utf-8")
    (out_dir / "delta_prompt.txt").write_text(delta_prompt, encoding="utf-8")
    (out_dir / "schema.json").write_text(schema_text, encoding="utf-8")
    (out_dir / "command_preview.txt").write_text(
        "# Turn 1 (Session Init — stdin < init_prompt.txt):\n"
        + " ".join(shlex.quote(a) for a in cmd_turn1)
        + "\n\n# Turn 2..12 (Hourly Delta — stdin < delta_prompt.txt):\n"
        + " ".join(shlex.quote(a) for a in cmd_turn2)
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": source_mode,
        "real_trading": False,
        "cloud_calls": 0,
        "exchange_orders": 0,
        "out_dir": str(out_dir),
        "v45_p2_dynamic_sp_tokens": estimate_gemini_sp_tokens(v45_prompt.p2_dynamic),
        "init_prompt_chars": len(init_prompt),
        "init_prompt_sp_tokens": estimate_gemini_sp_tokens(init_prompt),
        "delta_prompt_chars": len(delta_prompt),
        "delta_prompt_sp_tokens": estimate_gemini_sp_tokens(delta_prompt),
        "critic_precheck_count": len(critic_precheck),
        "critic_precheck_latency_ms": critic_latency_ms,
        "critic_precheck": critic_precheck,
        "charts": [{"path": str(p), "bytes": p.stat().st_size} for p in chart_paths],
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-cloud-cost preview generator for Hourly Cloud Strategist.")
    parser.add_argument("--out-dir", type=Path, default=Path("/dev/shm/quantumedge/strategist_preview"))
    parser.add_argument("--local-critic-url", default="http://127.0.0.1:8082/v1")
    parser.add_argument("--local-critic-model", default="qwen3.5-4b")
    parser.add_argument("--offline-mock", action="store_true", default=False)
    parser.add_argument("--img-format", choices=("webp", "png", "jpeg"), default="webp")
    args = parser.parse_args()

    summary = asyncio.run(
        generate_preview(
            out_dir=args.out_dir,
            local_critic_url=args.local_critic_url,
            local_critic_model=args.local_critic_model,
            offline_mock=args.offline_mock,
            img_format=args.img_format,
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
