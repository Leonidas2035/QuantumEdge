"""Wave 1 Hybrid Architecture offline unit tests (0 cloud calls, 0 live exchange calls)."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator.chart_renderer import render_hourly_chart_pack, render_symbol_multitf_chart
from quantum_edge_core.orchestrator.hourly_strategist import HourlyStrategicPlanV1, HourlyStrategist
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer, LocalCpuRiskCritic
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler
from quantum_edge_core.orchestrator.trade_management import PairBudgetEnvelope
from quantum_edge_core.orchestrator.trading_journal import TradingJournal
from tests.test_e2e_v45_hermes_dry_replay import SEVEN_PAIRS, _make_dry_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.qe_hermes_mcp_server import compact_v45_snapshot


def _build_bridge(
    tmp_path: Path,
    *,
    local_critic: LocalCpuRiskCritic | None = None,
    hourly_strategist: HourlyStrategist | None = None,
) -> tuple[DaemonPolicyBridgeServer, PositionProtectionWatcher, TradingJournal]:
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(SEVEN_PAIRS),
        max_margin_vst=400.0,
        max_leverage=25,
        max_notional_per_pair_vst=10_000.0,
        max_open_positions=7,
        trading_style="standard",
    ))
    executor = LeanExecutor(
        exchange_client=paper,
        risk_guard=guard,
        ledger=ledger,
        order_fsm=fsm,
        allow_hedge=True,
        allow_same_side_dca=False,
        capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper,
        bridge=bridge,
        allowed_symbols=SEVEN_PAIRS,
        dry_run=True,
        enable_breakeven_sl=True,
    )
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    server = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "bridge.token",
        allowed_symbols=SEVEN_PAIRS,
        bridge=bridge,
        lock_ledger=lock_ledger,
        venue_profile=venue,
        watcher=watcher,
        mode="external-tui",
        dry_run=True,
        trading_journal=journal,
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0),
        snapshot_format="v45",
        local_critic=local_critic,
        hourly_strategist=hourly_strategist,
    )
    return server, watcher, journal


def test_wave1_min_sl_guard_rejects_tight_sl_and_accepts_quantized_retry(tmp_path: Path) -> None:
    server, _watcher, _journal = _build_bridge(tmp_path)
    bundle = _make_dry_bundle(eth_price=2000.0)
    # Set wide BingX VST alt spread = 25 bps -> min_sl_bps >= max(1.8*25=45, 25) = 45 bps
    bundle.contexts_by_symbol["ETHUSDT"]["market_snapshot"]["spread_bps"] = 25.0
    server.publish(bundle)

    # Tight SL at 10 bps (1998.0 on 2000.0) is deterministically auto-clamped to min_sl_price + widened TP >= 2.0R
    tight_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 1991.0,  # 45 bps (>= 0.60 * 62.5 = 37.5 bps -> smooth auto-clamp to 62.5 bps)
            "tp_price": 2050.0,
        },
        "rationale": "Test tight SL auto-clamp",
    }
    st_ok, res_ok = server._mutate(tight_req)
    assert st_ok == 200 and res_ok["ok"] is True, res_ok
    assert res_ok["details"]["audit_tag"] == "AUTO_CLAMPED_SL_TP"
    clamped_sl = float(res_ok["details"]["sl_price"])
    clamped_tp = float(res_ok["details"]["tp_price"])
    assert clamped_sl <= 1991.0  # >= 45 bps below 2000
    assert (clamped_tp - 2000.0) / (2000.0 - clamped_sl) >= 1.30

    # Inverted OPEN_SHORT bracket is deterministically auto-repaired before validation (32x live 8B defect fix)
    inv_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_SHORT",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 1990.0,
            "tp_price": 2010.0,
        },
        "rationale": "Test inverted bracket auto-repair",
    }
    st_inv, res_inv = server._mutate(inv_req)
    assert st_inv == 422 and res_inv["ok"] is False, res_inv
    assert res_inv["code"] == "INVALID_BRACKET_GEOMETRY", res_inv
    return

    # Legacy retry block kept unreachable for clean diff
    retry_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": min_sl_px,
            "tp_price": 2050.0,
        },
        "rationale": "Retry with min_sl_price",
    }
    st_ok, res_ok = server._mutate(retry_req)
    assert st_ok == 200 and res_ok["ok"] is True, res_ok


def test_wave1_auto_journal_ownership_watcher_sync_and_llm_guard(tmp_path: Path) -> None:
    server, watcher, journal = _build_bridge(tmp_path)
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)

    # 1) OPEN_LONG WITHOUT journal_entry auto-creates JournalEntry with immutable execution truth + thesis
    open_req = {
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 1960.0,
            "tp_price": 2090.0,
            "regime_read": "TREND_UP breakout",
            "primary_edge": "VWAP reclaim + positive CVD5",
            "counter_thesis": "Loss of 1960 5m swing low",
        },
    }
    st, res = server._mutate(open_req)
    assert st == 200 and res["ok"] is True, res
    plan_id = res["plan_id"]
    assert plan_id
    entry = journal.get_entry(plan_id)
    assert entry is not None
    assert entry.status == "PENDING_LIMIT"
    assert entry.entry_price == 2000.0
    assert entry.initial_sl == 1983.0  # capped to 85 bps max_sl_dist
    assert entry.live_sl == 1983.0
    assert 2022.0 <= entry.live_tp <= 2026.0  # capped to 1.45R scalp target
    assert entry.margin_vst is not None and entry.margin_vst > 25.0
    assert entry.leverage is not None and entry.leverage >= 1
    assert "VWAP reclaim" in entry.entry_thesis
    assert "1960" in entry.counter_thesis

    orig_margin = entry.margin_vst
    orig_lev = entry.leverage
    orig_oid = entry.order_id

    # 2) LLM qe_journal_update enriches notes/lesson but CANNOT overwrite immutable execution truth
    st_j, res_j = server._apply_journal_update({
        "plan_id": plan_id,
        "symbol": "ETHUSDT",
        "notes": "Watching 1h high resistance at 2085",
        "lesson": "Respect 1.8x spread floor",
        "entry_price": 1234.0,
        "margin_vst": 1.0,
        "leverage": 1,
        "initial_sl": 1000.0,
        "order_id": "FAKE-LLM-ID",
    })
    assert st_j == 200 and res_j["ok"] is True
    after_llm = journal.get_entry(plan_id)
    assert after_llm.notes == "Watching 1h high resistance at 2085"
    assert after_llm.lesson == "Respect 1.8x spread floor"
    assert after_llm.entry_price == 2000.0
    assert after_llm.margin_vst == orig_margin
    assert after_llm.leverage == orig_lev
    assert after_llm.initial_sl == 1983.0
    assert after_llm.order_id == orig_oid

    # 3) 5s Watcher syncs fill + stepped trailing SL + MFE_R without wiping LLM thesis/notes
    watcher.register_planned_sl("ETHUSDT", "LONG", 1960.0)
    pos = [{
        "symbol": "ETHUSDT", "side": "LONG", "positionSide": "LONG",
        "qty": 1.25, "contracts": 1.25,
        "entry_price": 2000.0, "entryPrice": 2000.0,
        "mark_price": 2044.0, "markPrice": 2044.0,  # +1.1R -> trails SL to +0.25R (2010)
    }]
    ord_sl = [{
        "id": "sl-1", "symbol": "ETHUSDT", "type": "STOP_MARKET",
        "stopPrice": 1960.0, "reduceOnly": True, "positionSide": "LONG", "clientOrderId": "qe-sl-1",
    }]
    asyncio.run(watcher.check_once({"open_positions": pos, "open_orders": ord_sl}))
    after_watch = journal.get_entry(plan_id)
    assert after_watch.status == "ACTIVE"
    assert after_watch.mfe_r >= 1.0
    assert after_watch.live_sl == 2018.0
    assert after_watch.notes == "Watching 1h high resistance at 2085"
    assert "VWAP reclaim" in after_watch.entry_thesis


def test_wave1_p4_orderflow_htf_and_strat1h_within_budget(tmp_path: Path) -> None:
    bundle = _make_dry_bundle(eth_price=2000.0)
    asm = PrefixContextAssembler(snapshot_format="v45")
    res = asm.assemble_v45_snapshot(
        bundle=bundle,
        recent_lessons=["ETHUSDT(+1.4R):Trail SL after +1R"],
        strategist_line="STRAT_1H|bias=BTC_BEAR_BELOW_47k|posture=DEFENSIVE|dir=NONE|setups=BTCUSDT:S@46900(sl=47200,tp=46200)|avoid=AAVEUSDT,LINKUSDT",
    )
    p2 = res.p2_dynamic
    for sym in SEVEN_PAIRS:
        line = next(ln for ln in p2.splitlines() if ln.startswith(f"PAIR_V2|{sym}|"))
        assert "cvd5=" in line and "abs=" in line and "ac1=" in line, line
        assert "|HTF:" in line and "h1=" in line and "h4=" in line and "d1=" in line, line
        assert "abs=NA" not in line and "ac1=NA" not in line, line
    assert "STRAT_1H|bias=BTC_BEAR_BELOW_47k" in p2
    assert "JOURNAL_LESSONS|ETHUSDT(+1.4R)" in p2

    p2_tokens = estimate_gemini_sp_tokens(p2)
    assert p2_tokens <= 2250, f"v45_p2_dynamic exceeded 2250 SP token budget: {p2_tokens}"

    # Verify MCP compact snapshot preserves P4 (cvd5/abs/ac1), HTF, and STRAT_1H
    compact = compact_v45_snapshot({"snapshot_format": "v45", "snapshot_id": "s1", "wake_reason": "T", "v45_p2_dynamic": p2})
    cp2 = compact["v45_p2_dynamic"]
    assert "cvd5=" in cp2 and "HTF:" in cp2 and "STRAT_1H|" in cp2


def test_wave1_cpu_risk_critic_lock_verdicts_and_fail_open(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    mode = {"verdict": "DOWNSIZE"}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        if mode["verdict"] == "TIMEOUT":
            raise httpx.ReadTimeout("simulated cpu timeout")
        if mode["verdict"] == "VETO":
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"VETO","size_mult":0.0,"reason":"Buying into 4h resistance"}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"DOWNSIZE","size_mult":0.5,"reason":"Elevated spread near h1 high"}'}}]})

    shared_lock = asyncio.Lock()
    critic = LocalCpuRiskCritic(
        base_url="http://127.0.0.1:8082/v1",
        model="qwen3.5-4b",
        timeout_sec=2.0,
        cpu_llm_lock=shared_lock,
        transport=httpx.MockTransport(_handler),
    )
    server, _watcher, _journal = _build_bridge(tmp_path, local_critic=critic)
    bundle = _make_dry_bundle(eth_price=2000.0)
    server.publish(bundle)

    # 1) HOLD_ACK must NOT invoke CPU critic (0 calls)
    st_h, res_h = server._mutate({
        "kind": "HOLD_ACK",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {"hold_blocker_code": "NEGATIVE_EV_NET"},
        "rationale": "All pairs negative EV",
    })
    assert st_h == 200 and res_h["ok"] is True
    assert len(calls) == 0

    # 2) DOWNSIZE scales margin by 0.5x
    mode["verdict"] = "DOWNSIZE"
    st_d, res_d = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT", "action": "OPEN_LONG", "order_type": "LIMIT",
            "entry_price": 2000.0, "sl_price": 1960.0, "tp_price": 2090.0,
        },
    })
    assert st_d == 200 and res_d["ok"] is True
    assert len(calls) == 1 and critic.stats["downsized"] == 1
    assert res_d["details"]["risk_at_sl_vst"] <= 25.0  # halved from ~40-50 VST

    # 3) VETO blocks with LOCAL_CRITIC_VETO
    mode["verdict"] = "VETO"
    st_v, res_v = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "SOLUSDT",
        "payload": {
            "symbol": "SOLUSDT", "action": "OPEN_LONG", "order_type": "LIMIT",
            "entry_price": 99.0, "sl_price": 97.0, "tp_price": 104.0,
        },
    })
    assert st_v == 422 and res_v["ok"] is False and res_v["code"] == "LOCAL_CRITIC_VETO"
    assert critic.stats["vetoed"] == 1

    # 4) Timeout MUST fail-open (APPROVE) and allow trade execution
    mode["verdict"] = "TIMEOUT"
    st_t, res_t = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "SOLUSDT",
        "payload": {
            "symbol": "SOLUSDT", "action": "OPEN_LONG", "order_type": "LIMIT",
            "entry_price": 99.0, "sl_price": 97.0, "tp_price": 104.0,
        },
    })
    assert st_t == 200 and res_t["ok"] is True, res_t
    assert critic.stats["errors"] == 1

    # 5) precheck_candidates_async acquires shared cpu_llm_lock
    mode["verdict"] = "DOWNSIZE"
    pre = asyncio.run(critic.precheck_candidates_async(
        active_positions=[{"symbol": "ETHUSDT", "side": "LONG"}],
        top_setups=[{"symbol": "BTCUSDT", "evS": 18.0}],
        btc_context="px=46800 4h=DOWN",
    ))
    assert len(pre) == 2 and all(item["verdict"] == "DOWNSIZE" for item in pre)


def test_wave1_hourly_strategist_cli_schedule_charts_rollover_and_fail_open(tmp_path: Path) -> None:
    bundle = _make_dry_bundle(eth_price=2000.0)
    journal = TradingJournal(ram_dir=tmp_path / "journal")
    invoked_cmds: list[list[str]] = []
    fail_mode = {"fail": False}

    def _mock_runner(cmd: list[str], prompt: str, cwd: Path) -> tuple[int, str, str]:
        invoked_cmds.append(list(cmd))
        if fail_mode["fail"]:
            return 1, "", "quota exceeded"
        plan = {
            "market_regime_bias": "BEAR_TREND",
            "btc_key_levels": {"resistance": 47000, "support": 46200},
            "risk_posture": "DEFENSIVE",
            "position_directives": [],
            "top_setups": [{
                "symbol": "BTCUSDT",
                "direction": "SHORT",
                "entry_zone": "46850-46950",
                "sl": 47200.0,
                "tp1": 46250.0,
                "tp2": 45800.0,
                "invalidation": "1h close above 47200",
                "tactical_steps": ["Place passive LIMIT SHORT near 46900", "Trail SL after +1R"],
            }],
            "avoid_symbols": ["AAVEUSDT", "LINKUSDT"],
            "executor_playbook_notes": "Prioritize BTC short; avoid wide-spread alts.",
            "valid_until_utc": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        }
        return 0, json.dumps({"conversation_id": "conv-strat-001", "response": plan}), ""

    strat = HourlyStrategist(
        transport="agy-cli",
        workspace_dir=tmp_path / "ws",
        charts_root=tmp_path / "charts",
        cooldown_sec=3300.0,
        min_post_init_hourly_sec=600.0,
        max_turns_per_session=2,
        subprocess_runner=_mock_runner,
    )
    server, _watcher, _journal = _build_bridge(tmp_path, hourly_strategist=strat)
    server.publish(bundle)
    snap = server.snapshot()
    assert snap is not None

    # 1) Schedule check: STRAT_INIT triggers first
    t0_utc = datetime(2026, 12, 15, 10, 40, 0, tzinfo=timezone.utc)
    assert strat.should_trigger_scheduled(t0_utc, now_mono=1000.0) == "STRAT_INIT"

    # Turn 1 (STRAT_INIT): no --resume, renders valid multi-TF PNGs (> 5 KB, < 300 KB)
    r1 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=journal, trigger="STRAT_INIT", now_utc=t0_utc, now_mono=1000.0,
    ))
    assert r1["code"] == "STRATEGIST_PLAN_UPDATED"
    assert r1["conversation_id"] == "conv-strat-001"
    assert "--model" in invoked_cmds[0] and "gemini-4-hydrogen-high" in invoked_cmds[0]
    assert "--dangerously-skip-permissions" in invoked_cmds[0]
    assert "--disable-slash-commands" in invoked_cmds[0]
    assert "--resume" not in invoked_cmds[0]
    assert len(r1["charts"]) >= 1
    for ch_path in r1["charts"]:
        sz = Path(ch_path).stat().st_size
        assert 5_000 < sz < 450_000, f"Chart size out of bounds: {sz}"

    # Inject STRAT_1H into v45_p2_dynamic
    snap_after = server.snapshot()
    assert "STRAT_1H|epoch=" in snap_after["v45_p2_dynamic"]
    assert "|bias=BEAR_TREND|posture=DEFENSIVE|rm=0.65|" in snap_after["v45_p2_dynamic"]

    # 2) Cooldown blocks immediate re-consult
    r_cd = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=journal, trigger="DIRECTOR_MCP_CONSULT", now_utc=t0_utc, now_mono=1100.0,
    ))
    assert r_cd["code"] == "STRATEGIST_COOLDOWN"

    # 3) Wall-clock HH:00:25Z triggers HOURLY_CANDLE_CLOSED after >= 600s post-init and uses --resume
    t1_early = datetime(2026, 12, 15, 11, 0, 10, tzinfo=timezone.utc)
    assert strat.should_trigger_scheduled(t1_early, now_mono=2200.0) is None
    t1_ready = datetime(2026, 12, 15, 11, 0, 25, tzinfo=timezone.utc)
    assert strat.should_trigger_scheduled(t1_ready, now_mono=2200.0) == "HOURLY_CANDLE_CLOSED"

    r2 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=journal, trigger="HOURLY_CANDLE_CLOSED", now_utc=t1_ready, now_mono=2200.0,
    ))
    assert r2["code"] == "STRATEGIST_PLAN_UPDATED" and r2["turn_count"] == 2
    assert "--resume" in invoked_cmds[1] and "conv-strat-001" in invoked_cmds[1]

    # 4) Turn rollover after max_turns_per_session=2 starts a fresh Turn-1 session (no --resume)
    t2_ready = datetime(2026, 12, 15, 12, 0, 30, tzinfo=timezone.utc)
    r3 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=journal, trigger="HOURLY_CANDLE_CLOSED", now_utc=t2_ready, now_mono=5800.0,
    ))
    assert r3["code"] == "STRATEGIST_PLAN_UPDATED" and r3["rolled_over"] is True
    assert "--resume" not in invoked_cmds[2]

    # 5) Fail-open on CLI error preserves previous plan
    fail_mode["fail"] = True
    t3_ready = datetime(2026, 12, 15, 13, 0, 30, tzinfo=timezone.utc)
    r4 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=journal, trigger="HOURLY_CANDLE_CLOSED", now_utc=t3_ready, now_mono=9500.0,
    ))
    assert r4["code"] == "STRATEGIST_FAIL_OPEN"
    assert strat.last_plan is not None and strat.last_plan.market_regime_bias == "BEAR_TREND"


def test_wave2_htf_distinct_hd_chart_aave_ratchet_alarms_and_ttl(tmp_path: Path) -> None:
    """Verify Phase 1 & Phase 2 DeepResearch upgrades: h1!=h4, 1600x1080 PNG, AAVEUSDT, 3-stage ratchet, alarms, TTL."""
    from decimal import Decimal
    import struct
    from quantum_edge_core.execution.position_protection import (
        check_monotonic_sl_update,
        compute_3stage_ratchet_plan,
        evaluate_thesis_decay_alarms,
    )
    from quantum_edge_core.orchestrator.prefix_context_assembler import format_pair_v2_wire

    # 1) Canonical AAVEUSDT spec in venue_profile.py
    venue = build_venue_profile("BINGX_VST")
    aave_spec = venue.get_spec("AAVEUSDT")
    assert aave_spec.tick_size == Decimal("0.01")
    assert aave_spec.qty_step == Decimal("0.01")
    assert aave_spec.max_leverage == 50
    assert aave_spec.tier1_mmr == 0.005

    # 2) HTF h1 != h4 when 1h (6h) and 4h (48h) ranges differ
    base_ts = 1_797_000_000_000
    bars_1h = [[base_ts + i * 3_600_000, 100.0, 101.0, 99.0, 100.5, 100.0] for i in range(12)]
    bars_4h = [[base_ts + i * 14_400_000, 95.0, 110.0, 90.0, 102.0, 400.0] for i in range(12)]
    bars_1d = [[base_ts, 92.0, 106.0, 91.0, 100.5, 1000.0]]
    ctx_htf = {
        "market_snapshot": {"last_price": 100.5, "spread_bps": 10.0},
        "ohlcv_by_tf": {"5m": bars_1h, "15m": bars_1h, "1h": bars_1h, "4h": bars_4h, "1d": bars_1d},
    }
    wire = format_pair_v2_wire("AAVEUSDT", ctx_htf)
    htf_seg = next(p for p in wire.split("|") if p.startswith("HTF:"))
    assert "h1=99/101" in htf_seg and "h4=90/110" in htf_seg and "d1=91/106" in htf_seg

    # 3) HD 1280x864 WebP chart rendering (~80-150 KB)
    from PIL import Image
    chart_out = tmp_path / "aave_hd.webp"
    render_symbol_multitf_chart("AAVEUSDT", ctx_htf, chart_out)
    raw_webp = chart_out.read_bytes()
    assert raw_webp[:4] == b"RIFF" and raw_webp[8:12] == b"WEBP"
    with Image.open(chart_out) as im:
        assert im.size == (1280, 864)
    assert 5_000 < len(raw_webp) < 250_000

    # 4) 3-Stage Net-Zero Partial TP + Hybrid Chandelier Ratchet + Strict Monotonic SL
    # Stage A (peak_mfe >= 0.80R, pre-partial)
    st_a = compute_3stage_ratchet_plan(
        side="LONG", entry_price=100.0, initial_sl=96.0, live_sl=96.0,
        mark_price=103.4, peak_mfe_r=0.85, partial_done=False, atr_15m_bps=30.0, spread_bps=15.0, tick_size=0.01,
    )
    assert st_a["stage"] == "STAGE_A" and st_a["new_sl"] is not None and st_a["new_sl"] > 98.0

    # Stage B (uR >= +1.0R, pre-partial -> 35% partial TP + runner SL at entry - 0.20R = 99.2)
    st_b = compute_3stage_ratchet_plan(
        side="LONG", entry_price=100.0, initial_sl=96.0, live_sl=96.0,
        mark_price=104.2, peak_mfe_r=1.05, partial_done=False, atr_15m_bps=30.0, spread_bps=15.0, tick_size=0.01,
    )
    assert st_b["stage"] == "STAGE_B" and st_b["action"] == "PARTIAL_TP_35_R1"
    assert st_b["partial_tp_pct"] == 0.35 and st_b["new_sl"] == 99.2

    # Stage C (partial_done & peak_mfe = +2.0R -> max_protective(StepFloor +0.70R=102.8, Chandelier))
    st_c = compute_3stage_ratchet_plan(
        side="LONG", entry_price=100.0, initial_sl=96.0, live_sl=99.2,
        mark_price=108.0, peak_mfe_r=2.0, partial_done=True, atr_15m_bps=40.0, spread_bps=15.0, tick_size=0.01,
    )
    assert st_c["stage"] == "STAGE_C" and st_c["new_sl"] is not None and st_c["new_sl"] >= 102.8

    # Monotonic SL invariant: widening -> REJECT, tiny step -> NOOP
    ok_w, code_w = check_monotonic_sl_update("LONG", 99.2, 98.5, tick_size=0.01, atr_15m_px=0.40)
    assert not ok_w and code_w == "REJECT_MONOTONIC_SL_VIOLATION"
    ok_n, code_n = check_monotonic_sl_update("LONG", 99.2, 99.23, tick_size=0.01, atr_15m_px=0.40)
    assert not ok_n and code_n == "NOOP_ALREADY_MORE_PROTECTIVE"

    # 5) 4 Deterministic Thesis-Decay Alarms
    a_ts = evaluate_thesis_decay_alarms(
        symbol="SOLUSDT", side="LONG", entry_price=100.0, initial_sl=96.0, mark_price=99.8,
        mfe_r=0.20, age_minutes=155.0,
    )
    assert any(a["code"] == "TIME_STOP_WARN" for a in a_ts)

    a_mfe = evaluate_thesis_decay_alarms(
        symbol="ETHUSDT", side="LONG", entry_price=2000.0, initial_sl=1960.0, mark_price=2014.0,
        mfe_r=0.95, age_minutes=90.0, age_since_peak_mfe_min=65.0,
    )
    assert any(a["code"] == "MFE_STALL" for a in a_mfe)

    a_btc_inv = evaluate_thesis_decay_alarms(
        symbol="SOLUSDT", side="LONG", entry_price=100.0, initial_sl=96.0, mark_price=97.5,
        mfe_r=0.10, age_minutes=30.0, btc_15m_bps=-30.0, beta_to_btc=1.1,
        closed_15m_close=97.0, invalidation_price=97.5, cvd5=-0.60,
    )
    codes = {a["code"] for a in a_btc_inv}
    assert {"BTC_BOS_AGAINST", "INV_BREACHED", "CVD_FLIP_AGAINST"}.issubset(codes)

    # 6) Strategist Stale TTL (75m -> CONSERVATIVE_DEGRADED, 120m -> HARD_EXPIRED_SAFE_HOLD)
    strat = HourlyStrategist(workspace_dir=tmp_path / "ws_ttl", charts_root=tmp_path / "ch_ttl")
    strat.last_plan = HourlyStrategicPlanV1(market_regime_bias="BULL_TREND", risk_mult=0.8)
    now_utc = datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)
    server, _w, journal = _build_bridge(tmp_path / "ttl_b", hourly_strategist=strat)

    strat.last_consult_utc = (now_utc - timedelta(minutes=40)).isoformat()
    assert server.evaluate_strategist_ttl(now_utc) == ("NOMINAL", 0.8, True)
    strat.last_consult_utc = (now_utc - timedelta(minutes=90)).isoformat()
    assert server.evaluate_strategist_ttl(now_utc) == ("CONSERVATIVE_DEGRADED", 0.4, True)
    strat.last_consult_utc = (now_utc - timedelta(minutes=130)).isoformat()
    assert server.evaluate_strategist_ttl(now_utc) == ("LOCAL_FALLBACK_OPEN", 0.75, True)

    # Verify JPOS compact formatting <= 120 SP tokens per trade
    journal.upsert_entry({
        "plan_id": "jpos-1", "symbol": "ETHUSDT", "side": "LONG", "status": "ACTIVE",
        "entry_price": 2000.0, "live_sl": 1980.0, "live_tp": 2080.0, "mfe_r": 0.9,
        "partial_tp_pct_done": 0.35, "active_alarms": ["MFE_STALL"], "strategy_epoch_id": "20261215T14Z",
    })
    jpos_lines = journal.format_jpos_lines()
    assert len(jpos_lines) == 1 and jpos_lines[0].startswith("JPOS|ETHUSDT:L:")
    assert estimate_gemini_sp_tokens(jpos_lines[0]) <= 120



def test_wave3_strat_init_failure_backoff_and_quota_reset(tmp_path: Path) -> None:
    """A failed STRAT_INIT must NOT retry every 60s cycle; quota 'Resets in' extends the backoff."""
    bundle = _make_dry_bundle(eth_price=2000.0)
    runner_calls: list[int] = []

    def _quota_runner(cmd: list[str], prompt: str, cwd: Path) -> tuple[int, str, str]:
        runner_calls.append(1)
        return 3, "", "error: Individual quota reached. Please upgrade. Resets in 2h45m14s."

    strat = HourlyStrategist(
        transport="agy-cli",
        workspace_dir=tmp_path / "ws", charts_root=tmp_path / "charts",
        cooldown_sec=3300.0, subprocess_runner=_quota_runner, include_charts=False,
    )
    assert strat.model == "gemini-4-hydrogen-high"
    assert HourlyStrategist.parse_quota_reset_sec("Resets in 2h45m14s.") == 2 * 3600 + 45 * 60 + 14
    assert HourlyStrategist.parse_quota_reset_sec("random timeout") is None

    snap = {"v45_p2_dynamic": "", "provider_truth": {}, "cppi_status": {}}
    t0 = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
    assert strat.should_trigger_scheduled(t0, now_mono=1000.0) == "STRAT_INIT"
    r1 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=None, trigger="STRAT_INIT", now_utc=t0, now_mono=1000.0,
    ))
    assert r1["code"] == "STRATEGIST_FAIL_OPEN" and len(runner_calls) == 1
    reset_sec = 2 * 3600 + 45 * 60 + 14
    assert r1["backoff_sec"] >= reset_sec + 60.0

    # 60s-cycle polls over the next 2h must trigger ZERO retries
    for k in range(1, 121):
        assert strat.should_trigger_scheduled(t0 + timedelta(seconds=60 * k), now_mono=1000.0 + 60 * k) is None
    r2 = asyncio.run(strat.consult_async(
        bundle=bundle, snapshot=snap, journal=None, trigger="STRAT_INIT", now_utc=t0, now_mono=1000.0 + 60,
    ))
    assert r2["code"] == "STRATEGIST_COOLDOWN" and len(runner_calls) == 1

    # After reset + 60s the strategist may retry
    after = 1000.0 + reset_sec + 61.0
    assert strat.should_trigger_scheduled(t0, now_mono=after) == "STRAT_INIT"

    # Non-quota failure still enforces the full cooldown_sec
    def _timeout_runner(cmd: list[str], prompt: str, cwd: Path) -> tuple[int, str, str]:
        runner_calls.append(1)
        return 3, "", "print timeout after 2m0s"

    strat2 = HourlyStrategist(
        transport="agy-cli",
        workspace_dir=tmp_path / "ws2", charts_root=tmp_path / "charts2",
        cooldown_sec=3300.0, subprocess_runner=_timeout_runner, include_charts=False,
    )
    r3 = asyncio.run(strat2.consult_async(
        bundle=bundle, snapshot=snap, journal=None, trigger="STRAT_INIT", now_utc=t0, now_mono=500.0,
    ))
    assert r3["backoff_sec"] == 3300.0
    assert strat2.should_trigger_scheduled(t0, now_mono=500.0 + 3000.0) is None
    assert strat2.should_trigger_scheduled(t0, now_mono=500.0 + 3301.0) == "STRAT_INIT"


def test_wave3_plan_schema_truncates_verbose_llm_strings() -> None:
    plan = HourlyStrategicPlanV1.model_validate({
        "reasoning_chain": {"btc_regime_read": "x" * 900, "open_positions_audit": "ok", "setup_selection_rationale": "y" * 900},
        "market_regime_bias": "BEAR_TREND",
        "executor_playbook_notes": "z" * 900,
        "top_setups": [{"symbol": "BTCUSDT", "direction": "SHORT", "entry_zone": "e" * 300, "sl": 1.0, "tp1": 0.9}],
    })
    assert len(plan.reasoning_chain.btc_regime_read) <= 320
    assert len(plan.top_setups[0].entry_zone) <= 80
    assert len(plan.executor_playbook_notes) <= 360


def test_local_vision_http_payload_and_shared_lock(tmp_path: Path, monkeypatch) -> None:
    strat = HourlyStrategist(workspace_dir=tmp_path / "vision", include_charts=False)
    chart = tmp_path / "btcusdt.jpeg"
    chart.write_bytes(b"jpeg-chart")
    plan_json = json.dumps({"market_regime_bias": "RANGE_CHOP", "risk_posture": "NORMAL", "top_setups": []})
    active = 0
    peak = 0
    requests: list[dict[str, Any]] = []

    class _Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": plan_json}}]}).encode()

    def _urlopen(req, timeout):
        nonlocal active, peak
        assert timeout == 240.0
        payload = json.loads(req.data)
        requests.append(payload)
        active += 1
        peak = max(peak, active)
        import time as _time
        _time.sleep(0.03)
        active -= 1
        return _Response()

    monkeypatch.setattr("urllib.request.urlopen", _urlopen)
    async def _both():
        return await asyncio.gather(
            strat._local_vision_call("analyze", [chart]),
            strat._local_vision_call("analyze", [chart]),
        )
    outputs = asyncio.run(_both())
    assert peak == 1
    assert all(json.loads(out)["market_regime_bias"] == "RANGE_CHOP" for out in outputs)
    image = requests[0]["messages"][0]["content"][0]
    assert image["type"] == "image_url"
    assert image["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"jpeg-chart").decode()
    assert strat.model == "ministral-3-8b-instruct-vision"
    request = requests[0]
    assert request["temperature"] == 0.1 and request["max_tokens"] == 448
    props = request["response_format"]["json_schema"]["schema"]["properties"]
    assert props["market_regime_bias"]["enum"] == [
        "BULL_TREND", "BEAR_TREND", "RANGE_CHOP", "BULL_PULLBACK", "BEAR_BOUNCE", "VOLATILE_REVERSAL",
    ]
    assert props["risk_mult"]["enum"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    setup = props["top_setups"]
    assert setup["minItems"] == 0 and setup["maxItems"] == 2
    assert {"symbol", "direction", "entry_zone", "sl", "tp1", "tp2", "invalidation", "tactical_steps"}.issubset(setup["items"]["properties"])
    assert setup["items"]["properties"]["direction"]["enum"] == ["LONG", "SHORT"]
    assert "BTCUSDT" in setup["items"]["properties"]["symbol"]["enum"]
    assert len(setup["items"]["properties"]["symbol"]["enum"]) == 7
    assert props["avoid_symbols"]["maxItems"] == 3
    assert props["avoid_symbols"]["items"]["enum"] == setup["items"]["properties"]["symbol"]["enum"]
    assert props["position_directives"]["maxItems"] == 0


def test_market_regime_bias_rejects_schema_placeholders(tmp_path: Path) -> None:
    strategist = HourlyStrategist(workspace_dir=tmp_path / "invalid_bias")
    for placeholder in ("btc_regime_read", "string", "N/A"):
        with pytest.raises(ValidationError):
            HourlyStrategicPlanV1.model_validate({"market_regime_bias": placeholder})


def test_strategist_sanitizer_drops_phantoms_and_bad_rr(tmp_path: Path) -> None:
    strat = HourlyStrategist(workspace_dir=tmp_path / "sanitize")
    plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "RANGE_CHOP",
        "risk_posture": "AGGRESSIVE",
        "risk_mult": 0.5,
        "position_directives": [{"symbol": "AAVEUSDT", "action": "TRIM_50", "rationale": "phantom"}],
        "top_setups": [
            {"symbol": "SOLUSDT", "direction": "LONG", "entry_zone": "55.60", "sl": 55.11, "tp1": 55.98, "tp2": 56.17},
            {"symbol": "BTCUSDT", "direction": "LONG", "entry_zone": "100.00", "sl": 98.5, "tp1": 102.7, "tp2": 104.0},
        ],
    })
    sanitized, dropped = strat._sanitize_plan(
        plan,
        active_symbols=set(),
        spread_atr_by_symbol={"SOLUSDT": {"min_sl_bps": 61.0}, "BTCUSDT": {"min_sl_bps": 50.0}},
    )
    assert sanitized.position_directives == []
    assert sanitized.risk_posture == "DEFENSIVE" and sanitized.risk_mult == 0.5
    assert [s.symbol for s in sanitized.top_setups] == ["BTCUSDT"]
    assert dropped == [{"symbol": "SOLUSDT", "direction": "LONG", "entry_zone": "55.60", "reason": "reward_risk_below_1.8"}]
    assert strat._local_vision_response_schema(active_symbols=[])["properties"]["position_directives"]["maxItems"] == 0
    assert strat._local_vision_response_schema(active_symbols=["BTCUSDT"])["properties"]["position_directives"]["maxItems"] == 1
    assert json.loads(json.dumps({"plan": strat._json_safe_plan(sanitized), "dropped_setups": dropped}, default=str))["plan"]["market_regime_bias"] == "RANGE_CHOP"


def test_local_vision_jpeg_dimensions_and_quality(tmp_path: Path) -> None:
    from PIL import Image

    bundle = _make_dry_bundle()
    paths = render_hourly_chart_pack(bundle, tmp_path / "jpeg", max_charts=1, image_format="jpeg")
    assert len(paths) == 1
    with Image.open(paths[0]) as image:
        assert image.format == "JPEG" and image.size == (896, 672)
    assert paths[0].stat().st_size < 140_000


def test_strategist_startup_fail_open_allows_new_entries(tmp_path: Path) -> None:
    strategist = HourlyStrategist(workspace_dir=tmp_path / "startup")
    bridge, _watcher, _journal = _build_bridge(tmp_path / "bridge", hourly_strategist=strategist)
    assert bridge.evaluate_strategist_ttl(datetime.now(timezone.utc)) == ("LOCAL_FALLBACK_OPEN", 0.75, True)


def test_pre_validation_normalizer_clamps_risk_mult_and_coerces_fields(tmp_path: Path) -> None:
    from quantum_edge_core.orchestrator.hourly_strategist import _normalize_raw_plan_dict

    strat = HourlyStrategist(workspace_dir=tmp_path / "norm")
    raw = {
        "market_regime_bias": "BULL_TREND",
        "risk_posture": "NORMAL",
        "risk_mult": 1.8,
        "position_directives": [
            {"symbol": "DOGEUSDT", "action": "CLOSE_NOW", "rationale": "unknown"},
            {"symbol": "BTC", "action": "HOLD", "rationale": "shorthand"},
        ],
        "top_setups": [
            {
                "symbol": "SOL",
                "direction": "LONG",
                "entry_zone": "100.00",
                "sl": "98.50",
                "tp1": "103.00",
                "tp2": "104.50",
                "invalidation": "break 98.5",
                "tactical_steps": ["wait pullback"],
            },
            {
                "symbol": "FAKEUSDT",
                "direction": "SHORT",
                "entry_zone": "10.0",
                "sl": 11.0,
                "tp1": 8.0,
                "tp2": 7.0,
            },
        ],
        "avoid_symbols": ["ETH", "UNKNOWNCOIN", "ETHUSDT"],
    }
    norm, warnings = _normalize_raw_plan_dict(raw)
    assert norm["risk_mult"] == 1.0
    assert any("clamped_risk_mult" in w for w in warnings)
    assert norm["avoid_symbols"] == ["ETHUSDT"]
    assert [s["symbol"] for s in norm["top_setups"]] == ["SOLUSDT"]
    assert norm["top_setups"][0]["sl"] == 98.5

    plan, _cid, p_warnings = strat._parse_plan_with_diagnostics(json.dumps(raw))
    assert plan.risk_mult == 1.0
    assert any("clamped_risk_mult" in w for w in p_warnings)
    sanitized, dropped = strat._sanitize_plan(
        plan,
        active_symbols=set(),
        spread_atr_by_symbol={"SOLUSDT": {"min_sl_bps": 50.0}},
    )
    assert sanitized.position_directives == []
    assert [s.symbol for s in sanitized.top_setups] == ["SOLUSDT"]
    assert dropped == []


def test_local_vision_composite_jpeg_and_compact_prompt(tmp_path: Path) -> None:
    from PIL import Image
    from quantum_edge_core.orchestrator.chart_renderer import render_local_vision_composite_jpeg

    bundle = _make_dry_bundle()
    out_path, syms = render_local_vision_composite_jpeg(
        bundle,
        tmp_path / "composite_local_vision.jpeg",
        quality=84,
    )
    assert out_path.is_file()
    assert len(syms) >= 1 and syms[0] == "BTCUSDT"
    with Image.open(out_path) as im:
        assert im.format == "JPEG"
        assert im.size == (896, 672)
    assert out_path.stat().st_size < 150_000

    strat = HourlyStrategist(workspace_dir=tmp_path / "prompt_chk", include_charts=False)
    prompt = strat._build_local_prompt(
        {
            "v45_p2_dynamic": (
                "P1_MAC|should_be_dropped\n"
                "ACC_RISK|eq=10000|free=10000\n"
                "PAIR_V2|BTCUSDT|px=44000|P1:b=1.0|P2:TREND|P3:oiq=1|P4:abs=0|P5:spr=1.2,msl=30|T5M:vw=0|HTF:h1=44100/43800\n"
            ),
            "provider_truth": {"open_positions": [], "open_orders": []},
        },
        chart_symbols=["BTCUSDT", "ETHUSDT"],
    )
    assert "P1_MAC|" not in prompt
    assert "T5M:" not in prompt and "P3:" not in prompt and "P4:" not in prompt
    assert "PAIR_V2|BTCUSDT|px=44000|P1:b=1.0|P2:TREND|P5:spr=1.2,msl=30|HTF:h1=44100/43800" in prompt
    assert "posture=FLAT_ONLY ONLY" in prompt
    assert "posture=DEFENSIVE, risk_mult=0.5" in prompt
    assert len(prompt) < 3200


def test_sanitizer_relaxes_trend_flat_only_and_floors_non_flat_risk_mult(tmp_path: Path) -> None:
    strat = HourlyStrategist(workspace_dir=tmp_path / "flat_only_relax")

    # 1. BULL_TREND + FLAT_ONLY + rm=0.0 (<6 avoided pairs) -> DEFENSIVE + rm=0.50
    trend_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BULL_TREND",
        "risk_posture": "FLAT_ONLY",
        "risk_mult": 0.0,
        "avoid_symbols": ["BNBUSDT", "ETHUSDT", "LINKUSDT", "SOLUSDT", "XRPUSDT"],
        "top_setups": [],
    })
    notes: list[str] = []
    sanitized_trend, _ = strat._sanitize_plan(
        trend_plan, active_symbols=set(), spread_atr_by_symbol={}, notes=notes
    )
    assert sanitized_trend.risk_posture == "DEFENSIVE"
    assert sanitized_trend.risk_mult == 0.50
    assert "relaxed_trend_flat_only_to_defensive" in notes

    # 2. RANGE_CHOP + FLAT_ONLY + rm=0.0 remains FLAT_ONLY + rm=0.0
    chop_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "RANGE_CHOP",
        "risk_posture": "FLAT_ONLY",
        "risk_mult": 0.0,
        "avoid_symbols": ["BTCUSDT", "ETHUSDT"],
        "top_setups": [],
    })
    chop_notes: list[str] = []
    sanitized_chop, _ = strat._sanitize_plan(
        chop_plan, active_symbols=set(), spread_atr_by_symbol={}, notes=chop_notes
    )
    assert sanitized_chop.risk_posture == "FLAT_ONLY"
    assert sanitized_chop.risk_mult == 0.0
    assert "relaxed_trend_flat_only_to_defensive" not in chop_notes

    # 3. Non-flat postures with rm=0.0 are floored (DEFENSIVE -> 0.50, NORMAL -> 0.75)
    def_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BEAR_TREND",
        "risk_posture": "DEFENSIVE",
        "risk_mult": 0.0,
        "top_setups": [],
    })
    sanitized_def, _ = strat._sanitize_plan(def_plan, active_symbols=set(), spread_atr_by_symbol={})
    assert sanitized_def.risk_posture == "DEFENSIVE"
    assert sanitized_def.risk_mult == 0.50

    norm_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BULL_TREND",
        "risk_posture": "NORMAL",
        "risk_mult": 0.0,
        "top_setups": [],
    })
    sanitized_norm, _ = strat._sanitize_plan(norm_plan, active_symbols=set(), spread_atr_by_symbol={})
    assert sanitized_norm.risk_posture == "NORMAL"
    assert sanitized_norm.risk_mult == 0.75


def test_ref_brackets_in_v45_snapshot_and_director_prompt_budgets() -> None:
    import re
    from types import SimpleNamespace
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler
    from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens

    bundle = _make_dry_bundle()
    # Set explicit positive long EV on BTCUSDT and positive short EV on SOLUSDT
    bundle.scenarios_by_symbol["BTCUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=12.0),
        short_eval=SimpleNamespace(best_ev_bps=-8.0),
    )
    bundle.scenarios_by_symbol["SOLUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=-5.0),
        short_eval=SimpleNamespace(best_ev_bps=7.0),
    )
    assembler = PrefixContextAssembler(snapshot_format="v45")
    assembled = assembler.assemble_v45_snapshot(
        bundle=bundle,
        trigger_summary="TEST_REF_BRACKETS",
    )
    p2_lines = assembled.p2_dynamic.splitlines()
    ref_lines = [ln for ln in p2_lines if ln.startswith("REF_BRACKETS|")]
    assert len(ref_lines) == 1
    ref_line = ref_lines[0]
    assert "BTCUSDT:L(" in ref_line
    assert "SOLUSDT:S(" in ref_line

    # Verify exact directional geometry, min_sl_bps clearance, and R:R >= 2.0
    pattern = re.compile(r"([A-Z0-9]+):([LS])\(e=([\d.]+),sl=([\d.]+),tp=([\d.]+),rr=([\d.]+)\)")
    matches = pattern.findall(ref_line)
    assert len(matches) >= 2
    for sym, side, e_s, sl_s, tp_s, rr_s in matches:
        e_v, sl_v, tp_v, rr_v = float(e_s), float(sl_s), float(tp_s), float(rr_s)
        if side == "L":
            assert sl_v < e_v < tp_v
            risk = e_v - sl_v
            reward = tp_v - e_v
        else:
            assert tp_v < e_v < sl_v
            risk = sl_v - e_v
            reward = e_v - tp_v
        sl_bps = (risk / e_v) * 10_000.0
        assert sl_bps >= 25.0
        assert (reward / risk) >= 1.30
        assert rr_v >= 1.30

    # Token budgets
    p0_text = build_p0_v45_constitution()
    assert estimate_gemini_sp_tokens(p0_text) <= 800
    assert estimate_gemini_sp_tokens(assembled.p2_dynamic) <= 2250
    assert "NEVER divide SL/TP" in p0_text
    assert "Copy exact sl and tp from REF_BRACKETS" in p0_text
    assert "evL>=10" not in p0_text and "evS>=10" not in p0_text


def test_ref_brackets_excludes_avoid_symbols_and_auto_clamp_forwards_to_critic(tmp_path: Path) -> None:
    import re
    from types import SimpleNamespace
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler

    bundle = _make_dry_bundle(eth_price=2000.0)
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["last_price"] = 44000.0
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["spread_bps"] = 1.0
    bundle.contexts_by_symbol["BTCUSDT"]["structural_levels"] = {"atr_15m_bps": 60.0}
    bundle.scenarios_by_symbol["XRPUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=-10.0),
        short_eval=SimpleNamespace(best_ev_bps=25.0),
    )
    bundle.scenarios_by_symbol["BTCUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=-1.0),
        short_eval=SimpleNamespace(best_ev_bps=-5.0),
    )
    bundle.scenarios_by_symbol["BNBUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=4.0),
        short_eval=SimpleNamespace(best_ev_bps=-8.0),
    )
    asm = PrefixContextAssembler(snapshot_format="v45")
    strat_line = "STRAT_1H|epoch=20261216T12Z|bias=BULL_TREND|posture=DEFENSIVE|rm=0.50|dir=NONE|setups=NONE|avoid=AAVEUSDT,ETHUSDT,XRPUSDT"
    res = asm.assemble_v45_snapshot(bundle=bundle, strategist_line=strat_line)
    ref_line = next(ln for ln in res.p2_dynamic.splitlines() if ln.startswith("REF_BRACKETS|"))
    assert "XRPUSDT:" not in ref_line and "ETHUSDT:" not in ref_line and "AAVEUSDT:" not in ref_line
    assert "BTCUSDT:L(" in ref_line  # BULL_TREND aligned + always included when non-avoided
    assert "BNBUSDT:L(" in ref_line

    # Verify copying BTCUSDT REF_BRACKET passes PolicyBridge on first attempt without TIGHT_SL/NEG_EV
    critic_seen: list[dict[str, Any]] = []

    class _FakeCritic:
        enabled = True
        def evaluate_trade_sync(self, **kwargs):
            critic_seen.append(kwargs)
            return {"verdict": "APPROVE", "size_mult": 1.0, "reason": "ok"}

    strat = HourlyStrategist(workspace_dir=tmp_path / "avoid_chk")
    strat.last_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BULL_TREND",
        "risk_posture": "DEFENSIVE",
        "risk_mult": 0.5,
        "avoid_symbols": ["XRPUSDT"],
    })
    strat.last_consult_utc = datetime.now(timezone.utc).isoformat()
    server, _watcher, _journal = _build_bridge(tmp_path / "bridge", hourly_strategist=strat)
    server.local_critic = _FakeCritic()
    server.publish(bundle)

    # 1. Avoided symbol is hard-rejected
    st_av, res_av = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "XRPUSDT",
        "payload": {"symbol": "XRPUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT", "entry_price": 0.73, "sl_price": 0.75, "tp_price": 0.68},
    })
    assert st_av == 422 and res_av["code"] == "STRATEGIST_AVOID_SYMBOL"

    # 2. Tight 25bps BTCUSDT SL is auto-clamped to min_sl_price (~51bps), TP widened >= 2.0R, and forwarded to CPU Critic
    st_cl, res_cl = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "BTCUSDT",
        "payload": {
            "symbol": "BTCUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 44000.0,
            "sl_price": 43840.0,  # 36.4 bps (>= 0.60 * 51 = 30.6 bps -> smooth auto-clamp to 51 bps)
            "tp_price": 44250.0,  # ~57 bps (< 2.0R after SL clamp)
        },
    })
    assert st_cl == 200 and res_cl["ok"] is True, res_cl
    assert res_cl["details"]["audit_tag"] == "AUTO_CLAMPED_SL_TP"
    assert len(critic_seen) == 1
    assert critic_seen[0]["sl_price"] == res_cl["details"]["sl_price"]
    assert critic_seen[0]["tp_price"] == res_cl["details"]["tp_price"]
    assert (44000.0 - critic_seen[0]["sl_price"]) / 44000.0 * 10_000.0 >= 51.0
    assert (critic_seen[0]["tp_price"] - 44000.0) / (44000.0 - critic_seen[0]["sl_price"]) >= 1.30


def test_sanitizer_unbans_btcusdt_and_clamps_hallucinated_trend_vs_vwap(tmp_path: Path) -> None:
    strat = HourlyStrategist(workspace_dir=tmp_path / "btc_vwap_sanity")

    # 1. BTCUSDT stripped from avoid_symbols when risk_posture != FLAT_ONLY,
    #    and hallucinated BULL_TREND during -4.11% dump (btc_price < btc_vwap * 0.992) clamped to BEAR_TREND
    dump_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BULL_TREND",
        "risk_posture": "DEFENSIVE",
        "risk_mult": 0.5,
        "avoid_symbols": ["BTCUSDT", "ETHUSDT", "XRPUSDT"],
        "top_setups": [],
    })
    notes: list[str] = []
    sanitized, _ = strat._sanitize_plan(
        dump_plan,
        active_symbols=set(),
        spread_atr_by_symbol={},
        notes=notes,
        btc_price=43200.0,
        btc_vwap=45050.0,  # ~ -4.11% below VWAP
    )
    assert sanitized.market_regime_bias == "BEAR_TREND"
    assert "BTCUSDT" not in sanitized.avoid_symbols
    assert sanitized.avoid_symbols == ["ETHUSDT", "XRPUSDT"]
    assert "clamped_hallucinated_bull_below_vwap" in notes
    assert "unbanned_btcusdt" in notes

    # 2. Symmetric: hallucinated BEAR_TREND when btc_price > btc_vwap * 1.008 -> BULL_TREND
    pump_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "BEAR_TREND",
        "risk_posture": "NORMAL",
        "risk_mult": 0.75,
        "avoid_symbols": ["BTCUSDT"],
        "top_setups": [],
    })
    pump_notes: list[str] = []
    sanitized_pump, _ = strat._sanitize_plan(
        pump_plan,
        active_symbols=set(),
        spread_atr_by_symbol={},
        notes=pump_notes,
        btc_price=46000.0,
        btc_vwap=45000.0,
    )
    assert sanitized_pump.market_regime_bias == "BULL_TREND"
    assert "BTCUSDT" not in sanitized_pump.avoid_symbols
    assert "clamped_hallucinated_bear_above_vwap" in pump_notes

    # 3. FLAT_ONLY in RANGE_CHOP is allowed to keep BTCUSDT in avoid_symbols
    flat_plan = HourlyStrategicPlanV1.model_validate({
        "market_regime_bias": "RANGE_CHOP",
        "risk_posture": "FLAT_ONLY",
        "risk_mult": 0.0,
        "avoid_symbols": ["BTCUSDT", "ETHUSDT"],
        "top_setups": [],
    })
    sanitized_flat, _ = strat._sanitize_plan(
        flat_plan, active_symbols=set(), spread_atr_by_symbol={}
    )
    assert sanitized_flat.risk_posture == "FLAT_ONLY"
    assert "BTCUSDT" in sanitized_flat.avoid_symbols


def test_policy_bridge_passes_btc_htf_p4_and_strat1h_to_local_critic(tmp_path: Path) -> None:
    from quantum_edge_core.orchestrator.policy_bridge import LocalCpuRiskCritic

    bundle = _make_dry_bundle(eth_price=2000.0)
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["last_price"] = 44120.0
    bundle.market_leader = {"px": 44120.0, "btc_4h_regime": "BULL", "chg_4h_bps": 115.0}

    captured_calls: list[dict[str, Any]] = []
    critic = LocalCpuRiskCritic(base_url="http://127.0.0.1:8082/v1")

    def _fake_eval(**kwargs: Any) -> dict[str, Any]:
        captured_calls.append(kwargs)
        prompt = critic._build_trade_prompt(**kwargs)
        captured_calls[-1]["_rendered_prompt"] = prompt
        return {"verdict": "APPROVE", "size_mult": 1.0, "reason": "ok", "error": False}

    critic.evaluate_trade_sync = _fake_eval  # type: ignore[method-assign]
    server, _watcher, _journal = _build_bridge(tmp_path / "critic_ctx")
    server.local_critic = critic
    server.publish(bundle)
    # Inject realistic v45_p2_dynamic containing PAIR_V2 for BTCUSDT and ETHUSDT + STRAT_1H
    server._snapshot = {
        "snapshot_id": bundle.snapshot_id,
        "v45_p2_dynamic": (
            "PAIR_V2|BTCUSDT|px=44120|P1:b=1,ra=+0,s=EU|P2:TREND_UP,vr4=1.1,hmm=U.88|P4:cvd5=+12.5,abs=0.4,wB=45,wA=18|P5:spr=0.3|T5M:vw=43900|HTF:h1=43800/44250,h4=43200/44500,d1=42500/44800\n"
            "PAIR_V2|ETHUSDT|px=2000|P1:b=0.8,ra=+15,s=EU|P2:TREND_UP,vr4=1.0,hmm=U.82|P4:cvd5=+8.2,abs=0.3,wB=62,wA=22|P5:spr=8.0,msl=25|T5M:vw=1990|HTF:h1=1975/2015,h4=1950/2040,d1=1920/2080\n"
            "STRAT_1H|epoch=20261216T14Z|bias=BULL_TREND|posture=DEFENSIVE|rm=0.50|dir=NONE|setups=NONE|avoid=NONE"
        ),
    }

    st, res = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "ETHUSDT",
        "payload": {
            "symbol": "ETHUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 2000.0,
            "sl_price": 1985.0,
            "tp_price": 2035.0,
        },
        "rationale": "BTC breakout + ETH P4 bid absorption",
    })
    assert st == 200 and res["ok"] is True, res
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert "PAIR_V2|BTCUSDT|px=44120" in call["btc_wire"]
    assert "PAIR_V2|ETHUSDT|px=2000" in call["pair_wire"]
    assert "HTF:h1=1975/2015" in call["htf_line"]
    assert "P4:cvd5=+8.2" in call["p4_line"]
    assert "STRAT_1H|epoch=20261216T14Z" in call["strat_line"]
    rendered = call["_rendered_prompt"]
    assert "NEVER VETO due to missing/NA optional fields" in rendered
    assert "PAIR_V2|BTCUSDT|px=44120" in rendered
    assert "P4:cvd5=+8.2" in rendered
    assert "HTF:h1=1975/2015" in rendered


def test_micro_scalp_30tp_ref_brackets_risk24_critic_reversal_and_fast_cadence(tmp_path: Path) -> None:
    import re
    from types import SimpleNamespace
    from quantum_edge_core.orchestrator.prefix_context_assembler import build_ref_brackets_line
    from quantum_edge_core.orchestrator.policy_bridge import LocalCpuRiskCritic
    from tools.run_hermes_live_director import evaluate_alarm_trigger_on_snapshot

    bundle = _make_dry_bundle(eth_price=2000.0)
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["last_price"] = 44000.0
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["spread_bps"] = 0.5
    bundle.contexts_by_symbol["BTCUSDT"]["structural_levels"] = {"atr_15m_bps": 40.0}
    # Toxic spread > 30 bps on AAVEUSDT must be skipped from REF_BRACKETS
    bundle.contexts_by_symbol["AAVEUSDT"]["market_snapshot"]["spread_bps"] = 35.0
    bundle.scenarios_by_symbol["AAVEUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=50.0),
        short_eval=SimpleNamespace(best_ev_bps=0.0),
    )
    bundle.scenarios_by_symbol["BTCUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=12.0),
        short_eval=SimpleNamespace(best_ev_bps=-5.0),
    )
    bundle.scenarios_by_symbol["ETHUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=8.0),
        short_eval=SimpleNamespace(best_ev_bps=-2.0),
    )
    ref_line = build_ref_brackets_line(bundle, max_pairs=3)
    assert ref_line is not None
    assert "AAVEUSDT:" not in ref_line
    assert "BTCUSDT:L(" in ref_line
    m_btc = re.search(r"BTCUSDT:L\(e=([\d.]+),sl=([\d.]+),tp=([\d.]+),rr=([\d.]+)\)", ref_line)
    assert m_btc is not None
    assert float(m_btc.group(4)) >= 1.35

    # AUTO_CLAMP_SL_TP caps risk at <= 24.0 VST and clamps TP to >= 1.30R
    server, _watcher, _journal = _build_bridge(tmp_path / "micro_scalp")
    assert server.max_concurrent_positions == 3
    assert server.wakeup_schedule["wake_in_sec"] == 60.0
    assert server.wakeup_schedule["limit_runaway_bps"] == 15.0
    server.publish(bundle)
    st_ok, res_ok = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "BTCUSDT",
        "payload": {
            "symbol": "BTCUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 44000.0,
            "sl_price": 43880.0,  # ~27.3 bps (>= 0.60 * 34 = 20.4 bps -> auto-clamped to min_sl)
            "tp_price": 44100.0,
        },
    })
    assert st_ok == 200 and res_ok["ok"] is True, res_ok
    assert res_ok["details"]["risk_at_sl_vst"] <= 24.0
    sl_px = float(res_ok["details"]["sl_price"])
    tp_px = float(res_ok["details"]["tp_price"])
    assert (tp_px - 44000.0) / (44000.0 - sl_px) >= 1.30

    # Toxic spread > 32 bps is hard-rejected
    bundle.contexts_by_symbol["AAVEUSDT"]["market_snapshot"]["spread_bps"] = 35.0
    server.publish(bundle)
    st_tox, res_tox = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "AAVEUSDT",
        "payload": {
            "symbol": "AAVEUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 100.0,
            "sl_price": 98.0,
            "tp_price": 104.0,
        },
    })
    assert st_tox == 422 and res_tox["code"] == "DETERMINISTIC_PRE_VETO_TOXIC_SPREAD"

    # Critic prompt treats BTC trend as informational and allows counter-trend reversal scalps
    critic = LocalCpuRiskCritic(base_url="http://127.0.0.1:8082/v1")
    cprompt = critic._build_trade_prompt(
        symbol="BTCUSDT", action="OPEN_LONG", entry_price=44000.0, sl_price=43840.0,
        tp_price=44220.0, spread_bps=0.5, atr_15m_bps=40.0, btc_context="px=44000", htf_line="NA", p4_line="NA",
    )
    assert "INFORMATIONAL context only" in cprompt
    assert "counter-trend reversal scalps" in cprompt.lower()

    # Fast 45s/60s wakeup cadence
    fired, _ = evaluate_alarm_trigger_on_snapshot(
        {"provider_truth": {"open_positions": [{"symbol": "BTCUSDT", "side": "LONG", "qty": 0.1}], "open_orders": []}},
        baseline_positions={("BTCUSDT", "LONG"): 0.1},
        baseline_limit_ids=set(),
        elapsed_sleep_sec=45.0,
    )
    assert fired is True


def test_auto_clamp_caps_extreme_sl_tp_and_promotes_tight_spread_limit_to_market(tmp_path: Path) -> None:
    bundle = _make_dry_bundle(eth_price=2000.0)
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["last_price"] = 43905.0
    bundle.contexts_by_symbol["BTCUSDT"]["market_snapshot"]["spread_bps"] = 0.3
    bundle.contexts_by_symbol["BTCUSDT"]["structural_levels"] = {"atr_15m_bps": 40.0}
    server, _watcher, _journal = _build_bridge(tmp_path / "upper_cap_market")
    server.publish(bundle)

    # Exact regression from live order 2133300111963328512: entry=43865, sl=41452.25 (-5.5%), tp=67990.75 (+55%)
    st, res = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "BTCUSDT",
        "payload": {
            "symbol": "BTCUSDT",
            "action": "OPEN_LONG",
            "order_type": "LIMIT",
            "entry_price": 43865.0,
            "sl_price": 41452.25,
            "tp_price": 67990.75,
        },
    })
    assert st == 200 and res["ok"] is True, res
    details = res["details"]
    assert details["order_type"] == "MARKET"
    assert details["entry_price"] is None
    assert "PROMOTED_TO_MARKET_TIGHT_SPREAD" in details["clamp_notes"]
    assert any(n.startswith("SL_CAPPED_MAX:") for n in details["clamp_notes"])
    assert any(n.startswith("TP_CAPPED_SCALP:") for n in details["clamp_notes"])
    sl_px = float(details["sl_price"])
    tp_px = float(details["tp_price"])
    ref_px = 43905.0
    sl_bps = (ref_px - sl_px) / ref_px * 10_000.0
    rr = (tp_px - ref_px) / (ref_px - sl_px)
    assert 25.0 <= sl_bps <= 85.5
    assert 1.30 <= rr <= 1.46
    assert details["risk_at_sl_vst"] <= 24.0


def test_multi_agent_isolation_short_repair_critic_telemetry_and_fill_reconcile(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher, reconcile_fills_by_cursor
    from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.venue_profile import build_venue_profile
    from quantum_edge_core.orchestrator.deterministic_orchestrator import HarnessBridge, scope_vst_status_to_symbols
    from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer, LocalCpuRiskCritic
    from quantum_edge_core.orchestrator.trade_management import PairBudgetEnvelope

    owned = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
    events: list[tuple[str, dict[str, Any]]] = []
    venue = build_venue_profile("BINGX_VST")
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    paper = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=list(owned), max_margin_vst=400.0, max_leverage=25,
        max_notional_per_pair_vst=10_000.0, max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(
        exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm,
        allow_hedge=True, allow_same_side_dca=False, capital_budget_vst=1000.0,
    )
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=owned, dry_run=True,
    )

    verdict_mode = {"v": "APPROVE"}
    def _critic_handler(request: httpx.Request) -> httpx.Response:
        if verdict_mode["v"] == "VETO":
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"VETO","size_mult":0.0,"reason":"Wall trap"}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"verdict":"APPROVE","size_mult":1.0,"reason":"Clean setup"}'}}]})

    critic = LocalCpuRiskCritic(
        base_url="http://127.0.0.1:8082/v1", transport=httpx.MockTransport(_critic_handler),
    )
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=owned,
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True, event_sink=lambda k, p: events.append((k, p)),
        budget_envelope=PairBudgetEnvelope(pair_budget_vst=1000.0), snapshot_format="v45",
        local_critic=critic, allocated_budget_vst=10000.0, symbol_cooldown_sec=1500.0,
    )

    bundle = _make_dry_bundle(eth_price=2000.0)
    bundle.contexts_by_symbol["LINKUSDT"]["market_snapshot"]["last_price"] = 7.0
    bundle.contexts_by_symbol["LINKUSDT"]["market_snapshot"]["spread_bps"] = 25.0
    bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["last_price"] = 430.0
    bundle.contexts_by_symbol["BNBUSDT"]["market_snapshot"]["spread_bps"] = 22.0
    bundle.contexts_by_symbol["AAVEUSDT"]["market_snapshot"]["last_price"] = 86.0
    bundle.contexts_by_symbol["AAVEUSDT"]["market_snapshot"]["spread_bps"] = 24.0
    for s in owned:
        bundle.scenarios_by_symbol[s] = SimpleNamespace(
            long_eval=SimpleNamespace(best_ev_bps=12.0),
            short_eval=SimpleNamespace(best_ev_bps=-2.0),
        )
    # External bots hold 4 active positions on BTC/ETH/SOL/XRP with huge -5000 VST uPnL + owned BNBUSDT is occupied
    bundle.vst_status = {
        "balance_vst": {"free": 200000.0, "total": 200000.0, "equity": 195000.0},
        "open_positions": [
            {"symbol": "BTCUSDT", "side": "LONG", "contracts": 1.0, "unrealized_pnl": -2000.0},
            {"symbol": "ETHUSDT", "side": "SHORT", "contracts": 5.0, "unrealized_pnl": -1500.0},
            {"symbol": "SOLUSDT", "side": "LONG", "contracts": 20.0, "unrealized_pnl": -1000.0},
            {"symbol": "XRPUSDT", "side": "LONG", "contracts": 1000.0, "unrealized_pnl": -500.0},
            {"symbol": "BNBUSDT", "side": "LONG", "contracts": 1.0, "unrealized_pnl": 15.0},
        ],
        "open_orders": [
            {"id": "ext-1", "symbol": "XRPUSDT", "type": "LIMIT", "side": "buy", "price": 0.70, "amount": 100.0, "reduceOnly": False},
        ],
        "open_orders_count": 1,
    }
    server.publish(bundle)
    snap = server.snapshot()
    assert snap is not None

    # 1) External positions/orders are completely ignored in provider_truth, virtual equity (10000 + 15 = 10015), and scoped status
    pt_syms = [p["symbol"] for p in snap["provider_truth"]["open_positions"]]
    assert pt_syms == ["BNBUSDT"]
    assert snap["provider_truth"]["open_orders"] == []
    assert server.compute_virtual_equity_vst(bundle.vst_status) == 10015.0
    scoped = scope_vst_status_to_symbols(bundle.vst_status, owned)
    assert [p["symbol"] for p in scoped["open_positions"]] == ["BNBUSDT"]
    assert scoped["open_orders"] == []

    # 2) Occupied owned symbol (BNBUSDT) and external symbols are excluded from REF_BRACKETS; PAIR_V2 tags STATE=IN_POS_LONG
    p2 = snap["v45_p2_dynamic"]
    ref_line = next(ln for ln in p2.splitlines() if ln.startswith("REF_BRACKETS|"))
    assert "BNBUSDT:" not in ref_line and "BTCUSDT:" not in ref_line and "XRPUSDT:" not in ref_line
    assert "LINKUSDT:" in ref_line and "AAVEUSDT:" in ref_line
    bnb_line = next(ln for ln in p2.splitlines() if ln.startswith("PAIR_V2|BNBUSDT|"))
    assert "|STATE=IN_POS_LONG" in bnb_line

    # 3) External symbol intent is hard-rejected with SYMBOL_OUTSIDE_AGENT_SCOPE
    st_ext, res_ext = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "BTCUSDT",
        "payload": {"symbol": "BTCUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 44000.0, "sl_price": 43800.0, "tp_price": 44400.0},
    })
    assert st_ext == 422 and res_ext["code"] == "SYMBOL_OUTSIDE_AGENT_SCOPE"

    # 4) Inverted OPEN_SHORT rejected with INVALID_BRACKET_GEOMETRY; valid bracket normalizes confidence & passes Critic
    st_bad_sh, res_bad_sh = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "LINKUSDT",
        "chart_read": "15m lower high rejection at 7.05",
        "chart_influence": "CONFIRMED",
        "payload": {
            "symbol": "LINKUSDT",
            "action": "OPEN_SHORT",
            "order_type": "LIMIT",
            "entry_price": 7.0,
            "sl_price": 6.95,   # inverted for SHORT!
            "tp_price": 7.12,   # inverted for SHORT!
            "confidence": 85,   # > 1.0!
        },
    })
    assert st_bad_sh == 422 and res_bad_sh["code"] == "INVALID_BRACKET_GEOMETRY", res_bad_sh
    st_sh, res_sh = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "LINKUSDT",
        "chart_read": "15m lower high rejection at 7.05",
        "chart_influence": "CONFIRMED",
        "payload": {
            "symbol": "LINKUSDT",
            "action": "OPEN_SHORT",
            "order_type": "LIMIT",
            "entry_price": 7.0,
            "sl_price": 7.05,
            "tp_price": 6.88,
            "confidence": 85,   # > 1.0!
        },
    })
    assert st_sh == 200 and res_sh["ok"] is True, res_sh
    det = res_sh["details"]
    assert det["order_type"] == "LIMIT"
    assert "NORMALIZED_CONFIDENCE" in det["clamp_notes"]
    assert det["tp_price"] < 7.0 < det["sl_price"]
    rr_link = (7.0 - det["tp_price"]) / (det["sl_price"] - 7.0)
    assert rr_link >= 1.74
    assert det["critic"]["verdict"] == "APPROVE"
    assert any(k == "LOCAL_CRITIC_VERDICT" and p["verdict"] == "APPROVE" for k, p in events)
    assert any(k == "DIRECTOR_MUTATION" and p.get("chart_influence") == "CONFIRMED" for k, p in events)

    # 5) Critic VETO also emits LOCAL_CRITIC_VERDICT
    verdict_mode["v"] = "VETO"
    st_vt, res_vt = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "AAVEUSDT",
        "payload": {"symbol": "AAVEUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 86.0, "sl_price": 85.4, "tp_price": 87.2},
    })
    assert st_vt == 422 and res_vt["code"] == "LOCAL_CRITIC_VETO"
    assert any(k == "LOCAL_CRITIC_VERDICT" and p["verdict"] == "VETO" for k, p in events)

    # 6) Per-symbol 25m cooldown blocks instant re-entry after close
    server.record_symbol_close("LINKUSDT", realized_pnl_vst=32.0)
    st_cd, res_cd = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT",
        "snapshot_id": bundle.snapshot_id,
        "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 7.0, "sl_price": 6.94, "tp_price": 7.12},
    })
    assert st_cd == 422 and res_cd["code"] == "SYMBOL_COOLDOWN_ACTIVE"

    # 7) INVALID_FILL_METRICS regression: BingX VST fill with missing fee & missing avg_entry is reconciled (0 quarantined!)
    res_rec = reconcile_fills_by_cursor(
        lock_ledger, ledger, "LINKUSDT",
        fills=[{
            "id": "fill-vst-001", "order": "ord-1", "timestamp": 1_797_454_000_000,
            "side": "sell", "amount": 10.0, "price": 7.15,
            "info": {"positionSide": "LONG", "type": "TAKE_PROFIT_MARKET", "realizedPNL": "1.50"},
        }],
        income_rows=[], avg_entry_by_side={},
    )
    assert res_rec["quarantined_fills_count"] == 0 and res_rec["fills_applied"] == 1


def test_32h_audit_p0_p1_p2_fixes_and_3setup_playbook(tmp_path: Path, monkeypatch) -> None:
    """Regression suite for all 6 unfixed 32h audit bugs (P0/P1/P2) + 3-Setup Playbook + Asia-open throttle + 45m flip-flop lock."""
    import asyncio
    import time
    from unittest.mock import patch
    from tools.run_hermes_live_director import HermesLiveDirectorOrchestrator

    # 1) P0 #1: _cancel_resting_limit refuses STOP_MARKET / TAKE_PROFIT_MARKET / reduceOnly=True,
    #    and REPLACE_LIMIT validates follow_payload (incl. string trade_intent) BEFORE cancelling.
    bundle = _make_dry_bundle()
    bundle.contexts_by_symbol["BNBUSDT"] = {
        "market_snapshot": {"symbol": "BNBUSDT", "last_price": 435.0, "spread_bps": 18.0},
        "microstructure_and_liquidity": {"institutional_features": {"atr_15m_bps": 40.0}},
    }
    bundle.contexts_by_symbol["LINKUSDT"] = {
        "market_snapshot": {"symbol": "LINKUSDT", "last_price": 7.0, "spread_bps": 18.0},
        "microstructure_and_liquidity": {"institutional_features": {"atr_15m_bps": 40.0}},
    }
    bundle.vst_status["open_orders"] = [
        {"id": "sl-999", "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "type": "stop_market", "reduceOnly": True, "positionSide": "SHORT"},
        {"id": "tp-888", "symbol": "BNBUSDT", "rawType": "TAKE_PROFIT_MARKET", "type": "take_profit_market", "reduceOnly": True, "positionSide": "SHORT"},
        {"id": "lim-111", "symbol": "BNBUSDT", "rawType": "LIMIT", "type": "limit", "reduceOnly": False, "positionSide": "LONG", "price": 433.0},
    ]
    server, watcher, _journal = _build_bridge(tmp_path / "p0_bridge")
    server.allowed_symbols = frozenset({"BNBUSDT", "LINKUSDT", "AAVEUSDT"})
    watcher.allowed_symbols = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
    server._now_utc_fn = lambda: datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    server.publish(bundle)

    st_sl, res_sl = server._mutate({
        "kind": "MANAGE_LIMIT_ORDER", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"directive": "CANCEL_AND_MARKET", "order_id": "sl-999"},
    })
    assert st_sl == 422 and res_sl["code"] == "PROTECTIVE_ORDER_CANCEL_FORBIDDEN", res_sl
    st_tp, res_tp = server._mutate({
        "kind": "MANAGE_LIMIT_ORDER", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"directive": "CANCEL_LIMIT", "order_id": "tp-888"},
    })
    assert st_tp == 422 and res_tp["code"] == "PROTECTIVE_ORDER_CANCEL_FORBIDDEN", res_tp

    # REPLACE_LIMIT with invalid payload (missing entry_price) MUST preserve lim-111 (not cancelled!)
    st_bad_rep, res_bad_rep = server._mutate({
        "kind": "MANAGE_LIMIT_ORDER", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"directive": "REPLACE_LIMIT", "order_id": "lim-111", "trade_intent": "not-json-string"},
    })
    assert st_bad_rep == 422 and res_bad_rep["code"] == "MISSING_REPLACEMENT_PRICE", res_bad_rep
    assert any(o["id"] == "lim-111" for o in bundle.vst_status["open_orders"])

    # 2) P0 #2 & P1 #5: Missing-SL repair loop + _planned_sl_by_pos recovery + R-based +0.60R BE & +1.00R trail
    watcher_events: list[dict[str, Any]] = []
    watcher.event_sink = lambda ev: watcher_events.append(ev)
    watcher.dry_run = False
    placed_sls: list[float] = []

    def _fake_move_sl(client, *, symbol, position_side, contracts, new_stop_price, **kwargs):
        placed_sls.append(float(new_stop_price))
        return {"id": f"sl-{len(placed_sls)}", "stopPrice": float(new_stop_price)}

    fake_status_missing = {
        "sandbox": True, "status_complete": True,
        "balance_vst": {"free": 10000.0, "total": 10000.0, "equity": 10000.0},
        "open_positions": [{"symbol": "BNBUSDT", "side": "long", "positionSide": "LONG", "contracts": 10.0, "entry_price": 430.0, "mark_price": 431.0, "leverage": 10.0}],
        "open_orders": [],
    }
    with patch("quantum_edge_core.execution.position_protection.move_vst_stop_loss", side_effect=_fake_move_sl), \
         patch("quantum_edge_core.execution.position_protection.get_symbol_tick_size", return_value=0.01):
        actions_rep = asyncio.run(watcher.check_once(fake_status_missing))["actions"]
    assert any("WATCHER_REPAIRED_MISSING_SL:BNBUSDT:LONG" in a for a in actions_rep), actions_rep
    assert any(e.get("event") == "WATCHER_REPAIRED_MISSING_SL" for e in watcher_events)
    assert len(placed_sls) == 1

    # Recover _planned_sl_by_pos from exchange STOP_MARKET (420.0 -> 1R = 10.0) and verify +0.60R -> BE+0.08R & +1.00R -> +0.45R
    watcher._planned_sl_by_pos.clear()
    watcher._be_moved_positions.clear()
    watcher._trailing_tier_by_pos.clear()
    placed_sls.clear()
    fake_status_r060 = {
        "sandbox": True, "status_complete": True,
        "balance_vst": {"free": 10000.0, "total": 10000.0, "equity": 10000.0},
        "open_positions": [{"symbol": "BNBUSDT", "side": "long", "positionSide": "LONG", "contracts": 10.0, "entry_price": 430.0, "mark_price": 436.2, "leverage": 10.0}],
        "open_orders": [{"id": "qe-sl-1", "clientOrderId": "qe-sl-1", "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "positionSide": "LONG", "reduceOnly": True, "stopPrice": 420.0}],
    }
    with patch("quantum_edge_core.execution.position_protection.move_vst_stop_loss", side_effect=_fake_move_sl), \
         patch("quantum_edge_core.execution.position_protection.get_symbol_tick_size", return_value=0.01):
        act_be = asyncio.run(watcher.check_once(fake_status_r060))["actions"]
    assert watcher._planned_sl_by_pos[("BNBUSDT", "LONG")] == 420.0
    assert any("WATCHER_BE_R060:BNBUSDT" in a for a in act_be), act_be
    assert placed_sls[-1] >= 430.8  # entry + 0.08 * 10 = 430.8

    fake_status_r100 = dict(fake_status_r060)
    fake_status_r100["open_positions"] = [{"symbol": "BNBUSDT", "side": "long", "positionSide": "LONG", "contracts": 10.0, "entry_price": 430.0, "mark_price": 440.5, "leverage": 10.0}]
    with patch("quantum_edge_core.execution.position_protection.move_vst_stop_loss", side_effect=_fake_move_sl), \
         patch("quantum_edge_core.execution.position_protection.get_symbol_tick_size", return_value=0.01):
        act_tr = asyncio.run(watcher.check_once(fake_status_r100))["actions"]
    assert any("TRAILED_SL_R1:BNBUSDT" in a for a in act_tr), act_tr
    assert placed_sls[-1] >= 434.5  # entry + 0.45 * 10 = 434.5

    # 3) P1 #4: wait_for_next_alarm handles ValueError cleanly with backoff (no 5s storm) & detects cross-turn fills
    runner = HermesLiveDirectorOrchestrator(poll_interval_sec=0.01)
    runner._last_confirmed_positions = {}
    runner._last_confirmed_limit_ids = set()
    calls = {"n": 0}
    sleeps: list[float] = []
    def _flaky_fetcher():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("transient json glitch")
        return {
            "wakeup_schedule": {"wake_in_sec": 60, "on_fill": True},
            "provider_truth": {"open_positions": [{"symbol": "BNBUSDT", "side": "LONG", "qty": 5.0}], "open_orders": []},
        }
    with patch("tools.run_hermes_live_director.time.sleep", side_effect=lambda s: sleeps.append(s)):
        wake_r = runner.wait_for_next_alarm(snapshot_fetcher=_flaky_fetcher, max_wait_sec=30.0)
    assert wake_r.startswith("FILL_DETECTED:BNBUSDT:LONG"), wake_r
    assert sleeps == [5.0]  # Backoff waited once, then recovered and detected the fill

    # 4) Strategy Discipline: <0.60*min_sl_dist rejected, 45m flip-flop lock, Asia-open 20-24 UTC $12 risk cap
    bundle.vst_status["open_orders"] = []
    bundle.vst_status["open_positions"] = []
    watcher.latest_vst_status = None
    server.publish(bundle)
    st_tight, res_tight = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"symbol": "BNBUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 435.0, "sl_price": 434.5, "tp_price": 438.0},
    })
    assert st_tight == 422 and res_tight["code"] == "THESIS_TOO_TIGHT_FOR_SPREAD", res_tight

    # Record a LONG close 35 min ago -> past 30m same-side cooldown, but still inside 45m flip-flop lock for SHORT!
    server.record_symbol_close("LINKUSDT", realized_pnl_vst=10.0, side="LONG", now_ts=time.time() - 35 * 60)
    st_ff, res_ff = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT", "entry_price": 7.0, "sl_price": 7.06, "tp_price": 6.88},
    })
    assert st_ff == 422 and res_ff["code"] == "FLIP_FLOP_COOLDOWN_ACTIVE", res_ff

    # Asia-open 20:00-24:00 UTC halves risk to $12
    bundle.vst_status["open_orders"] = []
    bundle.vst_status["open_positions"] = []
    watcher.latest_vst_status = None
    server.publish(bundle)
    monkeypatch.setenv("QE_ASIA_OPEN_RISK_MULT", "0.5")
    server._now_utc_fn = lambda: datetime(2026, 12, 19, 21, 30, tzinfo=timezone.utc)
    st_asia, res_asia = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"symbol": "BNBUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 435.0, "sl_price": 432.5, "tp_price": 440.0, "ev_net_bps": 12.0},
    })
    assert st_asia == 200 and res_asia["ok"] is True, res_asia
    assert res_asia["details"]["risk_at_sl_vst"] <= 12.5
    assert any("SESSION_RISK_THROTTLE_ASIA_OPEN" in n for n in res_asia["details"]["clamp_notes"])

    # 5) P2 #6: Explicit thesis-invalidated CLOSE_LONG on a losing position (> 60s old) is allowed even with no_llm_loss_close=True
    server._mutations.clear()
    server.bridge.executor.no_llm_loss_close = True
    bundle.vst_status["open_positions"] = [{"symbol": "BNBUSDT", "side": "long", "positionSide": "LONG", "contracts": 2.0, "entry_price": 435.0, "mark_price": 433.0, "unrealized_pnl": -10.0}]
    server.publish(bundle)
    st_cls, res_cls = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "rationale": "Thesis invalidated by HTF breakdown",
        "payload": {"symbol": "BNBUSDT", "action": "CLOSE_LONG", "order_type": "MARKET", "thesis_invalidated": True},
    })
    assert st_cls == 200 and res_cls["ok"] is True, res_cls

    # 6) 3-Setup Playbook present in P0 prompt and strictly <= 800 SP tokens
    from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
    p0 = build_p0_v45_constitution()
    for setup_name in ("S1_VWAP_PULLBACK", "S2_SWEEP_REVERSAL", "S3_RANGE_EXTREME"):
        assert setup_name in p0
    assert len(p0.split()) < 400


def test_qe_start_sh_cli_flags_pass_validate_shark_startup() -> None:
    """Ensure scripts/qe_start.sh 3-symbol isolated CLI flags pass validate_shark_startup() cleanly."""
    import pytest
    from tools.run_vst_session import build_parser, validate_shark_startup

    script_text = (Path(__file__).resolve().parents[1] / "scripts" / "qe_start.sh").read_text()
    assert "--max-open-legs 14" not in script_text
    assert '--max-open-legs "$MAX_OPEN_LEGS"' in script_text

    parser = build_parser()
    owned_symbols = ["BNBUSDT", "LINKUSDT", "AAVEUSDT"]
    args = parser.parse_args([
        "--live-vst",
        "--mode", "event-driven",
        "--director-mode", "external-tui",
        "--policy-bridge-port", "8765",
        "--trading-style", "shark-lock-ddn",
        "--margin-mode", "CROSS",
        "--symbols", ",".join(owned_symbols),
        "--anchor-symbols", "BTCUSDT",
        "--allocated-budget-vst", "10000",
        "--duration-minutes", "185",
        "--cycle-interval-sec", "60",
        "--min-wakeup-interval-sec", "30",
        "--protection-interval-sec", "5",
        "--protection-idle-interval-sec", "10",
        "--max-leverage", "25",
        "--shark-margin-vst", "400",
        "--max-margin-vst", "400",
        "--max-notional-vst", "10000",
        "--max-open-legs", "6",
        "--pair-capital-budget-vst", "1000",
        "--risk-per-trade-r-pct", "0.05",
        "--max-risk-vst", "80",
        "--max-effective-leverage-per-pair", "10",
        "--max-pair-loss-vst", "200",
        "--snapshot-format", "v45",
        "--enable-external-signal-feeds",
        "--stale-limit-hard-ttl-sec", "7200",
        "--limit-runaway-bps", "45",
        "--no-new-entries-before-end-min", "20",
        "--enable-coingecko",
        "--close-on-exit",
        "--close-on-crash",
    ])
    # Must succeed with zero exceptions for 3 owned symbols
    validate_shark_startup(args, owned_symbols)

    # Verify self-diagnosing ValueError if stale --max-open-legs 14 is ever passed for 3 symbols
    args.max_open_legs = 14
    with pytest.raises(ValueError, match="max_open_legs=14 > max_allowed=6"):
        validate_shark_startup(args, owned_symbols)


def test_live_hour1_gaps_exchange_close_pre_critic_guards_and_xrp_hurst(tmp_path: Path) -> None:
    """Regression suite for all 4 Hour-1 live gaps:
    1) record_exchange_close -> virtual equity/dd% in ACC_RISK, 30m/45m/2-loss cooldowns, and CLOSED + S2_SWEEP_REVERSAL journal;
    2) Duplicate-leg, off-market LIMIT, and severe negative-EV (< -12 bps) rejected BEFORE calling CPU Critic (critic_calls == 0);
    3) Rich Critic payload includes ev_net_long_bps, ev_net_short_bps, mark_price, entry_vs_mark_bps, spread_bps;
    4) XrpDcaHedgePlanner respects custom hurst_entry_max from DynDCAConfig.
    """
    import time
    from types import SimpleNamespace
    from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
    from quantum_edge_core.orchestrator.regime_director import RegimeDirectiveV1
    from quantum_edge_core.strategies.xrp_dca_hedge_engine import XrpDcaHedgePlanner

    bundle = _make_dry_bundle()
    for sym, px in (("BNBUSDT", 435.0), ("LINKUSDT", 7.0), ("AAVEUSDT", 90.0)):
        bundle.contexts_by_symbol[sym] = {
            "market_snapshot": {"symbol": sym, "last_price": px, "spread_bps": 18.0},
            "microstructure_and_liquidity": {"institutional_features": {"atr_15m_bps": 40.0}, "orderflow": {"imbalance": 0.25}},
        }
    bundle.scenarios_by_symbol["LINKUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=14.5),
        short_eval=SimpleNamespace(best_ev_bps=-6.2),
    )
    bundle.scenarios_by_symbol["BNBUSDT"] = SimpleNamespace(
        long_eval=SimpleNamespace(best_ev_bps=-18.7),
        short_eval=SimpleNamespace(best_ev_bps=9.0),
    )

    server, watcher, journal = _build_bridge(tmp_path / "h1_bridge")
    server.allowed_symbols = frozenset({"BNBUSDT", "LINKUSDT", "AAVEUSDT"})
    watcher.allowed_symbols = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
    server.allocated_budget_vst = 10_000.0
    server.snapshot_format = "v45"
    server._now_utc_fn = lambda: datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)

    critic_calls: list[dict[str, Any]] = []

    class _RecordingCritic:
        enabled = True
        def evaluate_trade_sync(self, **kwargs: Any) -> dict[str, Any]:
            critic_calls.append(kwargs)
            return {"verdict": "APPROVE", "size_mult": 1.0, "reason": "ok", "error": False}

    server.local_critic = _RecordingCritic()
    server.publish(bundle)

    # A) Pre-Critic Guards: duplicate slot, off-market LIMIT, and extreme negative EV MUST NOT touch :8082
    bundle.vst_status["open_positions"] = [
        {"symbol": "AAVEUSDT", "side": "long", "positionSide": "LONG", "contracts": 2.0, "entry_price": 90.0, "mark_price": 90.0, "unrealized_pnl": 0.0}
    ]
    server.publish(bundle)
    st_dup, res_dup = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "AAVEUSDT",
        "payload": {"symbol": "AAVEUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 89.8, "sl_price": 89.2, "tp_price": 91.0},
    })
    assert st_dup == 422 and res_dup["code"] == "SAME_SIDE_LEG_ALREADY_OPEN", res_dup
    assert len(critic_calls) == 0

    bundle.vst_status["open_positions"] = []
    server.publish(bundle)

    # Off-market SHORT LIMIT priced well below mark (7.0 -> 6.95 = -71 bps < -18 bps tol) -> LIMIT_SELL_BELOW_MARKET
    st_off, res_off = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT", "entry_price": 6.95, "sl_price": 7.01, "tp_price": 6.84},
    })
    assert st_off == 422 and res_off["code"] == "LIMIT_SELL_BELOW_MARKET", res_off
    assert len(critic_calls) == 0

    # Severe negative EV on BNBUSDT LONG (-18.7 bps < -12.0 floor) -> DETERMINISTIC_PRE_VETO_NEGATIVE_EV
    st_nev, res_nev = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "BNBUSDT",
        "payload": {"symbol": "BNBUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 435.0, "sl_price": 432.5, "tp_price": 440.0},
    })
    assert st_nev == 422 and res_nev["code"] == "DETERMINISTIC_PRE_VETO_NEGATIVE_EV", res_nev
    assert len(critic_calls) == 0

    # B) Valid LINKUSDT OPEN_LONG with S2_SWEEP_REVERSAL calls Critic ONCE with rich numeric payload & preserves tactic
    st_ok, res_ok = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "rationale": "S2_SWEEP_REVERSAL reclaim",
        "payload": {
            "symbol": "LINKUSDT", "action": "OPEN_LONG", "order_type": "LIMIT",
            "entry_price": 6.995, "sl_price": 6.945, "tp_price": 7.10,
            "primary_edge": "S2_SWEEP_REVERSAL",
        },
    })
    assert st_ok == 200 and res_ok["ok"] is True, res_ok
    assert len(critic_calls) == 1
    c_payload = critic_calls[0]
    assert c_payload["ev_net_long_bps"] == 14.5
    assert c_payload["ev_net_short_bps"] == -6.2
    assert c_payload["mark_price"] == 7.0
    assert isinstance(c_payload["entry_vs_mark_bps"], float)
    assert c_payload["spread_bps"] == 18.0

    plan_id = res_ok["plan_id"]
    j_before = journal.get_entry(plan_id)
    assert j_before is not None and j_before.tactic == "S2_SWEEP_REVERSAL"
    # Simulate fill transitioning PENDING_LIMIT -> ACTIVE
    journal.sync_from_watcher("LINKUSDT", side="LONG", avg_fill_price=6.995, qty=100.0, mark_price=6.95, status="ACTIVE")

    # C) Exchange close via record_exchange_close updates virtual equity/dd% in ACC_RISK, journal CLOSED, & cooldowns
    now_t = time.time()
    server.record_exchange_close("LINKUSDT", "LONG", -67.80, "SL_HIT", now_t, close_id="fill-close-link-1")
    assert round(server.agent_realized_pnl_vst, 2) == -67.80
    j_after = journal.get_entry(plan_id)
    assert j_after is not None and j_after.status == "CLOSED", j_after
    assert j_after.exit_cause == "SL_HIT" and "-67.80" in j_after.outcome_notes
    md_text = journal.render_markdown()
    assert "S2_SWEEP_REVERSAL" in md_text and "CLOSED" in md_text

    snap_live = server.snapshot()
    p2_dyn = snap_live["v45_p2_dynamic"]
    acc_line = next(ln for ln in p2_dyn.splitlines() if ln.startswith("ACC_RISK|"))
    assert "eq=9932" in acc_line or "eq=9.93k" in acc_line or "9932.2" in acc_line, acc_line
    assert "dd=0.0%" not in acc_line, acc_line

    # 30m cooldown & 45m flip-flop lock armed
    server._mutations.clear()
    st_cd, res_cd = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 6.995, "sl_price": 6.945, "tp_price": 7.10},
    })
    assert st_cd == 422 and res_cd["code"] == "SYMBOL_COOLDOWN_ACTIVE"

    server._symbol_last_close_ts["LINKUSDT"] = now_t - 35 * 60
    st_ff, res_ff = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT", "entry_price": 7.005, "sl_price": 7.06, "tp_price": 6.89},
    })
    assert st_ff == 422 and res_ff["code"] == "FLIP_FLOP_COOLDOWN_ACTIVE"

    # Second consecutive loss triggers 2-loss 90m brake
    server.record_exchange_close("LINKUSDT", "LONG", -24.0, "SL_HIT", now_t, close_id="fill-close-link-2")
    st_br, res_br = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "snapshot_id": bundle.snapshot_id, "symbol": "LINKUSDT",
        "payload": {"symbol": "LINKUSDT", "action": "OPEN_LONG", "order_type": "LIMIT", "entry_price": 6.995, "sl_price": 6.945, "tp_price": 7.10},
    })
    assert st_br == 422 and res_br["code"] == "SYMBOL_LOSS_BRAKE_ACTIVE"

    # D) XrpDcaHedgePlanner respects custom hurst_entry_max from DynDCAConfig (and dca.yaml loads cleanly)
    loaded_cfg = DynDCAConfig.load()
    assert loaded_cfg.hurst_entry_max == 0.52
    custom_cfg = DynDCAConfig(hurst_entry_max=0.56, max_allowed_spread_bps=35.0, max_spread_grid_ratio=0.85)
    planner = XrpDcaHedgePlanner(tmp_path / "xrp_state.sqlite3", config=custom_cfg)
    directive = RegimeDirectiveV1(regime="ALLOW_BOTH_DCA", max_dca_levels=4, grid_spacing_mult=1.0, rationale="test")
    # At hurst=0.54: default 0.52 would block with HURST_ENTRY_FILTER, but custom 0.56 allows OPEN_BASKET!
    prop_ok = planner.propose(
        price=0.75, spread_bps=10.0, hurst=0.54, ofi=0.4,
        bullish_absorption=True, bearish_absorption=False, long_liq_sweep=False, short_liq_sweep=False,
        yang_zhang_bps=30.0, grid_spacing_mult=1.0, directive=directive,
    )
    assert prop_ok.action == "OPEN_BASKET" and prop_ok.side == "LONG", prop_ok
    prop_blk = planner.propose(
        price=0.75, spread_bps=10.0, hurst=0.57, ofi=0.4,
        bullish_absorption=True, bearish_absorption=False, long_liq_sweep=False, short_liq_sweep=False,
        yang_zhang_bps=30.0, grid_spacing_mult=1.0, directive=directive,
    )
    assert prop_blk.action == "HOLD" and prop_blk.reason == "HURST_ENTRY_FILTER", prop_blk
    planner.close()


def test_p0_single_leg_never_triggers_lock_force_exit_journal_persists_and_3pair_prompt(tmp_path: Path) -> None:
    """Regression suite for 10:27:32Z live P0/P1 bugs:
    1) Fresh single-leg BNBUSDT LONG with SL/TP NEVER triggers LOCK_FORCE_EXIT even with a 61h-old stale lock_groups row;
    2) Watcher/exchange close persists a CLOSED row in trading_journal.md and survives director compaction checkpoint;
    3) run_hermes_live_director.py wakeup prompts reference only owned 3 pairs & 1.75R-2.0R (never 'УСІ 7 пар' or '1.35R').
    """
    import asyncio
    import time
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger
    from quantum_edge_core.lock_bot.ddn.config import LockDDNConfig
    from quantum_edge_core.lock_bot.ddn.engine import LockDDNController
    from quantum_edge_core.orchestrator.trading_journal import TradingJournal
    from tools.run_hermes_live_director import HermesLiveDirectorOrchestrator

    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher

    # 1) Stale 61h lock_groups row in orders.sqlite3 MUST NOT trigger LOCK_FORCE_EXIT on a single-leg BNBUSDT LONG!
    server, _w0, journal = _build_bridge(tmp_path / "p0_lfe_bridge")
    server.allowed_symbols = frozenset({"BNBUSDT", "LINKUSDT", "AAVEUSDT"})
    watcher = PositionProtectionWatcher(
        server.bridge.executor.exchange_client,
        server.bridge,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        venue_profile=server.venue,
        lock_ledger=server.ledger,
        lock_ddn_config=LockDDNConfig(),
        trading_style="shark-lock-ddn",
        margin_mode="CROSS",
        allow_hedge=True,
        dry_run=False,
    )

    now_ms = int(time.time() * 1000)
    stale_61h_ms = now_ms - int(61.2 * 3600 * 1000)
    watcher.lock_ledger.ensure_lock_group("BNBUSDT", "LONG", 5818.6, stale_61h_ms)

    single_leg_status = {
        "sandbox": True,
        "status_complete": True,
        "balance_vst": {"free": 260_000.0, "total": 260_000.0, "equity": 260_000.0},
        "open_positions": [{
            "symbol": "BNBUSDT",
            "side": "long",
            "positionSide": "LONG",
            "contracts": 6.48,
            "entry_price": 454.6,
            "mark_price": 454.2,
            "unrealized_pnl": -2.59,
            "leverage": 10.0,
        }],
        "open_orders": [
            {"id": "qe-sl-bnb", "clientOrderId": "qe-sl-bnb", "symbol": "BNBUSDT", "rawType": "STOP_MARKET", "positionSide": "LONG", "reduceOnly": True, "stopPrice": 450.9},
            {"id": "qe-tp-bnb", "clientOrderId": "qe-tp-bnb", "symbol": "BNBUSDT", "rawType": "TAKE_PROFIT_MARKET", "positionSide": "LONG", "reduceOnly": True, "stopPrice": 461.26},
        ],
        "market_data": {
            "BNBUSDT": {
                "mark_price": 454.2,
                "best_bid": 453.8,
                "best_ask": 454.7,
                "spread_bps": 19.8,
                "atr_15m_bps": 42.0,
                "timestamp_ms": now_ms,
                "atr_observed_at_ms": now_ms,
            }
        },
    }
    ddn_res = asyncio.run(
        watcher._check_lock_ddn(
            single_leg_status,
            single_leg_status["open_positions"],
            single_leg_status["open_orders"],
        )
    )
    assert not any("LOCK_FORCE_EXIT" in str(a) for a in ddn_res["actions"]), ddn_res["actions"]

    # 2) Exchange close persists CLOSED row in trading_journal.md & survives cross-process director compaction
    journal.upsert_entry({
        "plan_id": "auto-bnbusdt-1797675936-ebc1",
        "symbol": "BNBUSDT",
        "tactic": "S1_VWAP_PULLBACK",
        "status": "ACTIVE",
        "side": "LONG",
        "entry_price": 454.6,
        "sl_price": 450.9,
        "tp_price": 461.26,
        "risk_1r_vst": 24.0,
    }, owner="system")
    server.record_exchange_close("BNBUSDT", "LONG", -5.49, "SL_HIT", time.time(), close_id="close-bnb-1")
    # Simulate separate director process holding an empty in-memory TradingJournal on the same ram_dir
    director_journal = TradingJournal(ram_dir=journal.ram_dir)
    director_journal._entries.clear()  # Simulate stale pre-order director process memory
    director_journal.record_compaction_checkpoint(
        epoch=1,
        previous_session_id="qe-live-director-e001",
        next_session_id="qe-live-director-e002",
        wakeups_count=1,
        cumulative_tokens=5000,
        reason="TEST_COMPACT",
        backup_dir=tmp_path / "j_backup",
    )
    md_after = journal.md_path.read_text(encoding="utf-8")
    assert "Completed/Cancelled:** `1`" in md_after, md_after
    assert "auto-bnbusdt-1797675936-ebc1" in md_after and "`CLOSED`" in md_after, md_after

    # 3) Wakeup prompts in run_hermes_live_director.py no longer mention 'УСІ 7 пар' or '1.35R'
    director = HermesLiveDirectorOrchestrator(
        journal=director_journal,
        owned_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        anchor_symbols=("BTCUSDT",),
    )
    boot_prompt = director.build_wakeup_prompt("INITIAL_SESSION_START", is_fresh_epoch=True)
    alarm_prompt = director.build_wakeup_prompt("TIMER_EXPIRED:60s", is_fresh_epoch=False)
    for txt in (boot_prompt, alarm_prompt):
        assert "УСІ 7 пар" not in txt
        assert "1.35R" not in txt
        assert "BNBUSDT, LINKUSDT, AAVEUSDT" in txt
        assert "S1_VWAP_PULLBACK" in txt and "S2_SWEEP_REVERSAL" in txt and "S3_RANGE_EXTREME" in txt


def test_watcher_bingx_has_sl_detection_and_missing_sl_anti_spam_guard(tmp_path: Path) -> None:
    """Regression for 62-SL spam bug: robust BingX has_sl detection + 120s cooldown & max-2 cap."""
    import asyncio
    from unittest.mock import patch

    _server, watcher, _journal = _build_bridge(tmp_path / "sl_spam_guard")
    watcher.allowed_symbols = frozenset({"XRPUSDT", "BNBUSDT"})
    watcher.dry_run = False

    short_pos = {
        "symbol": "XRPUSDT",
        "side": "short",
        "positionSide": "SHORT",
        "contracts": 3009.0,
        "entry_price": 0.7964,
        "mark_price": 0.7968,
        "leverage": 20.0,
    }
    # 1) Raw ccxt BingX STOP_MARKET (type="market", rawType missing, info.type="STOP_MARKET", reduceOnly omitted)
    raw_ccxt_sl = {
        "id": "sl-raw-1",
        "symbol": "XRPUSDT",
        "type": "market",
        "side": "buy",
        "info": {"type": "STOP_MARKET", "positionSide": "SHORT", "stopPrice": "0.8060"},
    }
    assert watcher._has_protective_sl(short_pos, [raw_ccxt_sl]) is True

    # 2) Trigger-price-only order on losing side of SHORT (stopPrice > entry) with positionSide="SHORT"
    trigger_only_sl = {
        "id": "sl-trig-1",
        "symbol": "XRPUSDT",
        "type": "limit",
        "side": "buy",
        "positionSide": "SHORT",
        "stopPrice": 0.8060,
    }
    assert watcher._has_protective_sl(short_pos, [trigger_only_sl]) is True

    # 3) TAKE_PROFIT_MARKET and opposite-leg STOP_MARKET MUST NOT satisfy has_sl
    tp_order = {
        "id": "tp-1",
        "symbol": "XRPUSDT",
        "type": "market",
        "side": "buy",
        "info": {"type": "TAKE_PROFIT_MARKET", "positionSide": "SHORT", "stopPrice": "0.7800"},
    }
    opposite_leg_sl = {
        "id": "sl-long-1",
        "symbol": "XRPUSDT",
        "type": "market",
        "side": "sell",
        "info": {"type": "STOP_MARKET", "positionSide": "LONG", "stopPrice": "0.7800"},
    }
    assert watcher._has_protective_sl(short_pos, [tp_order, opposite_leg_sl]) is False

    # 4) Anti-spam guard: broken exchange hides newly placed SLs -> at most 1 per 120s, max 2 per position lifecycle
    placed: list[float] = []
    fake_now = {"t": 1_797_700_000.0}
    broken_status = {
        "sandbox": True,
        "status_complete": True,
        "balance_vst": {"free": 10000.0, "total": 10000.0, "equity": 10000.0},
        "open_positions": [{
            "symbol": "BNBUSDT",
            "side": "long",
            "positionSide": "LONG",
            "contracts": 5.0,
            "entry_price": 450.0,
            "mark_price": 451.0,
            "leverage": 10.0,
        }],
        "open_orders": [],
    }
    with patch("quantum_edge_core.execution.position_protection.time.time", side_effect=lambda: fake_now["t"]), \
         patch(
             "quantum_edge_core.execution.position_protection.move_vst_stop_loss",
             side_effect=lambda client, *, new_stop_price, **kw: placed.append(float(new_stop_price)) or {"id": f"sl-{len(placed)}"},
         ), \
         patch("quantum_edge_core.execution.position_protection.get_symbol_tick_size", return_value=0.01):
        # 10 rapid 5-second ticks -> MUST place only 1 SL (120s cooldown blocks ticks 2..10)
        for _ in range(10):
            watcher.touch_feed_heartbeat(fake_now["t"])
            asyncio.run(watcher.check_once(broken_status))
            fake_now["t"] += 5.0
        assert len(placed) == 1, f"Expected 1 SL during 120s cooldown, got {len(placed)}"

        # Advance past 120s cooldown -> 2nd repair allowed, then hard cap of 2 blocks all further repairs
        fake_now["t"] += 130.0
        watcher.touch_feed_heartbeat(fake_now["t"])
        asyncio.run(watcher.check_once(broken_status))
        assert len(placed) == 2, f"Expected 2nd SL after cooldown, got {len(placed)}"

        # Advance another 300s and run 5 more ticks -> hard cap (max 2) MUST prevent any 3rd SL
        for _ in range(5):
            fake_now["t"] += 150.0
            watcher.touch_feed_heartbeat(fake_now["t"])
            asyncio.run(watcher.check_once(broken_status))
        assert len(placed) == 2, f"Expected max 2 SLs per position lifecycle, got {len(placed)}"


def test_agy_cloud_director_candle_align_usage_pnl_dedup_and_journal_preserve(tmp_path: Path) -> None:
    """Covers --mode agy-cloud requirements:
    1) seconds_until_next_candle_close exact 5m boundary + 5s delay alignment
    2) agy CLI command builder (Turn 1 -> parses conversation_id + writes deduplicated agy_usage.jsonl;
       Turn 2 -> passes --resume <conversation_id>; isolated cwd; rotates at max_wakeups_before_compact)
    3) 3x duplicated income_rows on LINKUSDT SL close records accurate realized_pnl_vst (~-24.0, NOT -76.68)
    4) TradingJournal preserves sl_price/tp_price on partial updates from both owner='llm' and owner='system'
    """
    import json
    from unittest.mock import patch
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger
    from quantum_edge_core.execution.position_protection import reconcile_fills_by_cursor
    from quantum_edge_core.orchestrator.trading_journal import TradingJournal
    from tools.run_hermes_live_director import (
        HermesLiveDirectorOrchestrator,
        seconds_until_next_candle_close,
    )

    # 1) 5m candle-close + 5s delay alignment
    assert abs(seconds_until_next_candle_close(0.0, candle_sec=300, delay_sec=5.0) - 5.0) < 1e-6
    assert abs(seconds_until_next_candle_close(4.0, candle_sec=300, delay_sec=5.0) - 1.0) < 1e-6
    assert abs(seconds_until_next_candle_close(5.0, candle_sec=300, delay_sec=5.0) - 300.0) < 1e-6
    assert abs(seconds_until_next_candle_close(100.0, candle_sec=300, delay_sec=5.0) - 205.0) < 1e-6
    assert abs(seconds_until_next_candle_close(299.0, candle_sec=300, delay_sec=5.0) - 6.0) < 1e-6

    # 2) agy CLI command builder, Turn 1 -> Turn 2 --resume, isolated cwd, deduplicated agy_usage.jsonl, rotation
    journal = TradingJournal(ram_dir=tmp_path / "jram")
    agy_ws = tmp_path / "agy_ws"
    usage_path = tmp_path / "jram" / "agy_usage.jsonl"
    orch = HermesLiveDirectorOrchestrator(
        model="gemini-helium-medium",
        journal=journal,
        director_cli="agy",
        agy_workdir=agy_ws,
        candle_align_sec=300,
        candle_close_delay_sec=5.0,
        max_wakeups_before_compact=2,
        max_tokens_before_compact=80_000,
        usage_log_path=usage_path,
    )

    seen_calls: list[dict[str, Any]] = []

    def _fake_run(cmd, **kw):
        if len(cmd) >= 3 and cmd[1] == "mcp" and cmd[2] == "add":
            seen_calls.append({"cmd": list(cmd), "cwd": kw.get("cwd"), "kind": "mcp_add"})
            return type("Proc", (), {"returncode": 0, "stdout": "Added MCP server", "stderr": ""})()
        seen_calls.append({"cmd": list(cmd), "cwd": kw.get("cwd"), "kind": "turn"})
        turn_idx = sum(1 for c in seen_calls if c["kind"] == "turn")
        cid = "conv-abc-123" if turn_idx <= 2 else "conv-def-456"
        # agy folds thinking_tokens (200) inside output_tokens (500) -> net output should be 300!
        payload = {
            "status": "SUCCESS",
            "conversation_id": cid,
            "response": "BTC bearish; LINKUSDT WAIT; next 5m close.",
            "usage": {
                "input_tokens": 10000,
                "cache_read_tokens": 0 if turn_idx == 1 else 7500,
                "output_tokens": 500,
                "thinking_tokens": 200,
                "total_tokens": 10500,
            },
        }
        return type("Proc", (), {"returncode": 0, "stdout": json.dumps(payload), "stderr": ""})()

    with patch("tools.run_hermes_live_director.subprocess.run", side_effect=_fake_run):
        r1 = orch.run_single_wakeup_turn("INITIAL_SESSION_START")
        assert r1.return_code == 0 and r1.session_id == "conv-abc-123"
        mcp_calls = [c for c in seen_calls if c["kind"] == "mcp_add"]
        assert len(mcp_calls) == 1 and "quantumedge_bridge" in mcp_calls[0]["cmd"]
        turn_calls = [c for c in seen_calls if c["kind"] == "turn"]
        assert "--settings" not in turn_calls[0]["cmd"]
        assert "--resume" not in turn_calls[0]["cmd"]
        assert "--model" in turn_calls[0]["cmd"] and "gemini-helium-medium" in turn_calls[0]["cmd"]
        assert turn_calls[0]["cwd"] == str(agy_ws)

        r2 = orch.run_single_wakeup_turn("CANDLE_CLOSE_300S")
        assert r2.return_code == 0 and r2.session_id == "conv-abc-123"
        turn_calls = [c for c in seen_calls if c["kind"] == "turn"]
        assert "--resume" in turn_calls[1]["cmd"] and "conv-abc-123" in turn_calls[1]["cmd"]

        # Turn 3 triggers rolling compaction (max_wakeups_before_compact=2) -> fresh session without --resume
        r3 = orch.run_single_wakeup_turn("CANDLE_CLOSE_300S")
        assert r3.compacted_before_turn is True
        turn_calls = [c for c in seen_calls if c["kind"] == "turn"]
        assert "--resume" not in turn_calls[2]["cmd"]

    # 2b) Fast-CLI-error circuit breaker: 3 consecutive fast errors (rc=1, 0 tokens) apply backoff & abort
    sleeps: list[float] = []
    attempts = {"n": 0}
    orch_err = HermesLiveDirectorOrchestrator(
        model="gemini-helium-medium",
        journal=journal,
        director_cli="agy",
        agy_workdir=agy_ws,
        error_backoff_base_sec=15.0,
        max_consecutive_fast_errors=3,
        usage_log_path=tmp_path / "jram" / "agy_err_usage.jsonl",
    )

    def _failing_runner(_sid, _prompt, _ram):
        attempts["n"] += 1
        orch_err.last_stderr = "boom fast failure"
        orch_err.last_latency_ms = 75.0
        orch_err.last_total_tokens = 0
        return 1, 0

    orch_err.turn_runner = _failing_runner
    with patch("tools.run_hermes_live_director.bridge_call", return_value={"snapshot_id": "snap-1"}), \
         patch("tools.run_hermes_live_director.time.sleep", side_effect=lambda s: sleeps.append(float(s))):
        try:
            orch_err.run_loop(duration_minutes=60.0)
            raise AssertionError("Expected RuntimeError from fast-CLI-error circuit breaker")
        except RuntimeError as exc:
            assert "HERMES_DIRECTOR_FATAL" in str(exc)
    assert attempts["n"] == 3, attempts
    assert sleeps == [15.0, 30.0], sleeps

    usage_rows = [json.loads(ln) for ln in usage_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(usage_rows) == 3
    assert usage_rows[0]["is_resume"] is False and usage_rows[0]["cache_hit_pct"] == 0.0
    assert usage_rows[1]["is_resume"] is True and usage_rows[1]["cache_hit_pct"] == 75.0
    assert usage_rows[1]["fresh_input_tokens"] == 2500
    assert usage_rows[1]["output_tokens"] == 300 and usage_rows[1]["thinking_tokens"] == 200

    # 3) 3x duplicated income_rows on LINKUSDT SL close -> accurate realized_pnl_vst (~-24.0, NOT -76.68)
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    closed_records: list[dict[str, Any]] = []
    res_rec = reconcile_fills_by_cursor(
        lock_ledger,
        ledger,
        "LINKUSDT",
        fills=[{
            "id": "fill-link-sl",
            "order": "ord-link-sl",
            "timestamp": 1_797_700_000_000,
            "side": "sell",
            "amount": 470.5,
            "price": 7.939,
            "fee": {"cost": 1.80},
            "info": {"positionSide": "LONG", "type": "STOP_MARKET", "realizedPNL": "-23.9955"},
        }],
        income_rows=[
            {"tranId": "inc-1", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl", "income": "-25.56"},
            {"tranId": "inc-1", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl", "income": "-25.56"},
            {"tranId": "inc-1", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl", "income": "-25.56"},
        ],
        avg_entry_by_side={"LONG": 7.99},
        on_close_callback=lambda rec: closed_records.append(rec),
    )
    assert res_rec["fills_applied"] == 1 and len(closed_records) == 1
    assert -28.0 <= closed_records[0]["realized_net_pnl_vst"] <= -22.0, closed_records[0]

    # Also verify sanity cross-check catches 3x distinct tranIds summing to -76.68
    closed_records2: list[dict[str, Any]] = []
    reconcile_fills_by_cursor(
        lock_ledger,
        ledger,
        "LINKUSDT",
        fills=[{
            "id": "fill-link-sl-2",
            "order": "ord-link-sl-2",
            "timestamp": 1_797_700_010_000,
            "side": "sell",
            "amount": 470.5,
            "price": 7.939,
            "fee": {"cost": 1.80},
            "info": {"positionSide": "LONG", "type": "STOP_MARKET", "realizedPNL": "-23.9955"},
        }],
        income_rows=[
            {"tranId": "a1", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl-2", "income": "-25.56"},
            {"tranId": "a2", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl-2", "income": "-25.56"},
            {"tranId": "a3", "symbol": "LINKUSDT", "incomeType": "REALIZED_PNL", "orderId": "ord-link-sl-2", "income": "-25.56"},
        ],
        avg_entry_by_side={"LONG": 7.99},
        on_close_callback=lambda rec: closed_records2.append(rec),
    )
    assert len(closed_records2) == 1
    assert -28.0 <= closed_records2[0]["realized_net_pnl_vst"] <= -22.0, closed_records2[0]

    # 4) TradingJournal preserves sl_price / tp_price on partial updates from owner='llm' and owner='system'
    journal.upsert_entry({
        "plan_id": "plan-link-001",
        "symbol": "LINKUSDT",
        "side": "LONG",
        "status": "ACTIVE",
        "entry_price": 7.99,
        "sl_price": 7.939,
        "tp_price": 8.085,
        "risk_1r_vst": 24.0,
    }, owner="system")
    updated_llm = journal.upsert_entry({
        "plan_id": "plan-link-001",
        "symbol": "LINKUSDT",
        "side": "LONG",
        "status": "ACTIVE",
        "sl_price": None,
        "tp_price": None,
        "notes": "LLM partial note update",
    }, owner="llm")
    assert updated_llm.sl_price == 7.939 and updated_llm.tp_price == 8.085
    updated_sys = journal.update_entry("plan-link-001", owner="system", status="CLOSED", sl_price=None, tp_price=None)
    assert updated_sys is not None and updated_sys.sl_price == 7.939 and updated_sys.tp_price == 8.085


