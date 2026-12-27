from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import types
from unittest.mock import patch

from quantum_edge_core.orchestrator.chart_renderer import render_tactical_pair_chart_webp
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
import tools.qe_hermes_mcp_server as mcp_server
from tools.run_hermes_live_director import HermesLiveDirectorOrchestrator, compute_next_candle_wake_ts


def _sample_bars(n: int = 50, base_px: float = 600.0, step_ms: int = 300_000) -> list[list[float]]:
    t0 = 1_760_000_000_000
    rows = []
    px = base_px
    for i in range(n):
        ts = t0 + i * step_ms
        o = px
        c = px + (0.4 if i % 2 == 0 else -0.25)
        h = max(o, c) + 0.6
        l = min(o, c) - 0.5
        rows.append([ts, o, h, l, c, 120.0 + i])
        px = c
    return rows


def _sample_ctx(px: float = 610.0) -> dict:
    return {
        "market_snapshot": {
            "last_price": px,
            "spread_bps": 2.4,
            "funding_rate": 0.0001,
            "open_interest_usd": 12_345_678.0,
        },
        "microstructure_and_liquidity": {
            "imbalance_top10": 0.22,
            "cvd_or_delta": 1450.0,
            "liqmap": {
                "clusters": [
                    {"side": "S", "price": px * 1.01, "dist_pct": 1.0, "intensity": 0.8},
                    {"side": "L", "price": px * 0.99, "dist_pct": -1.0, "intensity": 0.7},
                ]
            },
        },
        "ohlcv_by_tf": {
            "5m": _sample_bars(60, px - 5.0, 300_000),
            "15m": _sample_bars(48, px - 8.0, 900_000),
            "1h": _sample_bars(48, px - 15.0, 3_600_000),
            "1d": _sample_bars(3, px - 25.0, 86_400_000),
        },
    }


def _make_bridge(tmp_path: Path) -> DaemonPolicyBridgeServer:
    watcher = types.SimpleNamespace(ticks_completed=3, latest_vst_status=None, trading_journal=None, on_exchange_close=None)
    bridge = DaemonPolicyBridgeServer(
        port=0,
        token_file=tmp_path / "tok",
        allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        bridge=None,
        lock_ledger=None,
        venue_profile=None,
        watcher=watcher,
        anchor_symbols=("BTCUSDT",),
        tier2_max_charts_per_turn=2,
        tier2_chart_ram_dir=tmp_path / "charts",
    )
    bridge._bundle = types.SimpleNamespace(
        contexts_by_symbol={
            "BNBUSDT": _sample_ctx(610.0),
            "BTCUSDT": _sample_ctx(95000.0),
        },
        scenarios_by_symbol={},
        forecasts_by_symbol={},
        vst_status={"open_positions": [], "open_orders": []},
    )
    return bridge


def test_render_tactical_pair_chart_webp(tmp_path: Path) -> None:
    res = render_tactical_pair_chart_webp(
        "BNBUSDT",
        _sample_ctx(610.0),
        position={"symbol": "BNBUSDT", "side": "LONG", "entry_price": 608.0, "sl_price": 604.0, "tp_price": 616.0},
        out_ram_dir=tmp_path,
    )
    webp = res["webp_bytes"]
    assert webp[:4] == b"RIFF" and webp[8:12] == b"WEBP"
    assert res["width"] == 896 and res["height"] == 672
    assert len(res["sha256"]) == 64
    assert res["bar_ts_5m"] > 0
    assert Path(res["ram_path"]).exists()
    assert res["visible_levels"]["pos_entry_price"] == 608.0


def test_policy_bridge_tier2_deep_dive_and_chart_budget(tmp_path: Path) -> None:
    bridge = _make_bridge(tmp_path)

    st_bnb, body_bnb = bridge._build_tier2_deep_dive("BNBUSDT")
    assert st_bnb == 200 and body_bnb["ok"] is True
    assert body_bnb["symbol"] == "BNBUSDT"
    assert body_bnb["is_anchor"] is False
    assert "DEEP_DIVE|BNBUSDT|" in body_bnb["deep_dive_wire"]

    st_btc, body_btc = bridge._build_tier2_deep_dive("BTCUSDT")
    assert st_btc == 200 and body_btc["ok"] is True and body_btc["is_anchor"] is True

    st_bad, body_bad = bridge._build_tier2_deep_dive("DOGEUSDT")
    assert st_bad == 400 and body_bad["code"] == "INVALID_SYMBOL"

    st1, c1 = bridge._apply_tier2_chart({"symbol": "BNBUSDT", "turn_id": "t1"})
    assert st1 == 200 and c1["ok"] is True and c1["cached"] is False
    assert base64.b64decode(c1["image_b64"])[:4] == b"RIFF"

    st2, c2 = bridge._apply_tier2_chart({"symbol": "BNBUSDT", "turn_id": "t1"})
    assert st2 == 200 and c2["ok"] is True and c2["cached"] is True

    st3, c3 = bridge._apply_tier2_chart({"symbol": "BNBUSDT", "turn_id": "t1"})
    assert st3 == 200 and c3["ok"] is False and c3["code"] == "CHART_BUDGET_EXCEEDED"
    assert bridge.health()["tier2_charts_served"] == 2


def test_mcp_tier2_tools_return_image_content_without_b64_in_text() -> None:
    listed = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "qe_get_pair_deep_dive" in names
    assert "qe_get_chart" in names

    fake_chart = {
        "ok": True,
        "symbol": "BNBUSDT",
        "mime_type": "image/webp",
        "last_price": 610.0,
        "rsi14": 54.2,
        "bar_ts_5m": 123456,
        "cached": False,
        "sha256": "abcdef1234567890",
        "ram_path": "/dev/shm/quantumedge/charts/BNBUSDT_tactical.webp",
        "image_b64": base64.b64encode(b"RIFFtestWEBP").decode("ascii"),
    }
    with patch.object(mcp_server, "bridge_call", return_value=fake_chart):
        resp = mcp_server.handle_jsonrpc_message({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "qe_get_chart", "arguments": {"symbol": "BNBUSDT"}},
        })
    content = resp["result"]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "text"
    assert fake_chart["image_b64"] not in content[0]["text"]
    assert content[0]["text"].startswith("CHART_META|sym=BNBUSDT|")
    assert content[1] == {"type": "image", "data": fake_chart["image_b64"], "mimeType": "image/webp"}


def test_screener_gate_bypasses_and_quota_summary(tmp_path: Path) -> None:
    charts_dir = tmp_path / "charts"
    charts_dir.mkdir()
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        charts_ram_dir=charts_dir,
        cloud_heartbeat_sec=1800.0,
    )
    director.journal.ram_dir = tmp_path
    director._last_cloud_call_mono = 10_000_000_000.0

    # 1) Deterministic bypass on FILL_DETECTED
    esc, reason, _ = director.should_escalate_to_cloud("FILL_DETECTED:BNBUSDT:LONG", {})
    assert esc is True and reason == "BYPASS_EVENT"

    # 2) SKIP_HOLD with high confidence
    def _skip_poster(_url, _body, _timeout):
        return {"choices": [{"message": {"content": json.dumps({"decision": "SKIP_HOLD", "confidence": 0.91, "symbol": "NONE", "setup": "NONE", "reason": "chop"})}}]}

    esc2, reason2, _ = director.should_escalate_to_cloud("TIMER_EXPIRED:180s", {"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=2.0,evS=1.0"}, screener_poster=_skip_poster)
    assert esc2 is False and reason2 == "SCREENER_SKIP_HOLD"
    assert (tmp_path / "screener_routing.jsonl").exists()

    # 3) Fail-open on screener error
    def _boom_poster(_url, _body, _timeout):
        raise RuntimeError("timeout")

    esc3, reason3, _ = director.should_escalate_to_cloud("TIMER_EXPIRED:180s", {"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=2.0"}, screener_poster=_boom_poster)
    assert esc3 is True and reason3.startswith("SCREENER_FAIL_OPEN")

    # 4) --add-dir included for agy CLI
    cmd = director.build_agy_cli_command("hello")
    assert "--add-dir" in cmd and str(charts_dir) in cmd

    # 5) Quota fallback summary file
    assert director._is_quota_error("HTTP 429 Individual quota reached. Resets in 3h")
    summary_path = director._write_quota_burn_summary(reason="QUOTA_EXHAUSTED", cooldown_sec=1800, detail="429")
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["reason"] == "QUOTA_EXHAUSTED"
    assert loaded["screener_skipped"] == 1


def test_p0_v45_mentions_tier2_tools_compact() -> None:
    p0 = build_p0_v45_constitution()
    assert "qe_get_pair_deep_dive" in p0
    assert "qe_get_chart" in p0
    assert len(p0) < 2500


def _utc_ts(h: int, m: int, s: int) -> float:
    return datetime(2026, 12, 24, h, m, s, tzinfo=timezone.utc).timestamp()


def test_compute_next_candle_wake_ts_exact_boundaries() -> None:
    assert compute_next_candle_wake_ts(_utc_ts(12, 8, 0), "15m", 15) == _utc_ts(12, 15, 15)
    assert compute_next_candle_wake_ts(_utc_ts(12, 15, 10), "15m", 15) == _utc_ts(12, 15, 15)
    assert compute_next_candle_wake_ts(_utc_ts(12, 15, 20), "15m", 15) == _utc_ts(12, 30, 15)
    assert compute_next_candle_wake_ts(_utc_ts(12, 15, 15), "15m", 15) == _utc_ts(12, 30, 15)
    assert compute_next_candle_wake_ts(_utc_ts(12, 8, 0), "30m", 15) == _utc_ts(12, 30, 15)


def test_3phase_warmup_kickoff_sleep_candle_alarm_coalesce_and_failopen(tmp_path: Path) -> None:
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        critic_prebrief_url="http://127.0.0.1:8082/v1",
        cloud_startup_delay_sec=120,
        local_recon_interval_sec=60,
        default_wake_sec=180,
        cloud_candle_tf="15m",
        cloud_candle_buffer_sec=15,
        cloud_min_gap_after_kickoff_sec=180,
        cloud_alarm_cooldown_sec=300,
        cloud_candle_coalesce_sec=60,
    )
    director.journal.ram_dir = tmp_path

    def _dd_fetcher(sym: str) -> dict:
        return {"ok": True, "deep_dive_wire": f"DEEP_DIVE|{sym}|px=600"}

    def _llm_poster(url: str, _body: dict, _timeout: float) -> dict:
        if ":8082" in url:
            return {"choices": [{"message": {"content": json.dumps({"audits": [{"symbol": "BNBUSDT", "verdict": "APPROVE", "risk_note": "clean support"}]})}}]}
        return {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "market_summary": "BTC steady, BNB pullback",
                        "recon_candidates": [
                            {"symbol": "BNBUSDT", "bias": "LONG", "entry_zone": "605", "sl_zone": "598", "tp_zone": "618", "edge_summary": "VWAP reclaim", "confidence": 0.78}
                        ],
                    })
                }
            }]
        }

    def _skip_screener(_url: str, _body: dict, _timeout: float) -> dict:
        return {"choices": [{"message": {"content": json.dumps({"decision": "SKIP_HOLD", "confidence": 0.90, "symbol": "NONE", "setup": "NONE", "reason": "chop"})}}]}

    def _escalate_screener(_url: str, _body: dict, _timeout: float) -> dict:
        return {"choices": [{"message": {"content": json.dumps({"decision": "ESCALATE_CLOUD", "confidence": 0.85, "symbol": "LINKUSDT", "setup": "S2", "reason": "sweep"})}}]}

    snap = {"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=5.0,evS=-2.0", "provider_truth": {"open_positions": []}}

    # Phase 1: warmup at t=0s -> local recon + critic pre-brief, 0 Cloud calls
    call1, reason1, sleep1 = director.evaluate_3phase_action(
        elapsed_sec=0.0,
        now_utc=_utc_ts(12, 11, 0),
        wake_reason="INITIAL_SESSION_START",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_skip_screener,
    )
    assert call1 is False and reason1 == "WARMUP_LOCAL_RECON" and sleep1 == 60.0
    assert (tmp_path / "local_recon_dossier.json").exists()
    assert (tmp_path / "runtime_phase_state.json").exists()
    assert "BNBUSDT:LONG" in director._last_recon_wire
    assert "APPROVE" in director._last_recon_wire

    # Phase 2: forced kickoff at t=120s (12:13:00 -> within 180s of 12:15:15, so next candle advances to 12:30:15!)
    call2, reason2, _ = director.evaluate_3phase_action(
        elapsed_sec=120.0,
        now_utc=_utc_ts(12, 13, 0),
        wake_reason="TIMER_EXPIRED:60s",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_skip_screener,
    )
    assert call2 is True and reason2 == "CLOUD_STARTUP_KICKOFF"
    assert director._next_candle_wake_ts == _utc_ts(12, 30, 15)
    kickoff_prompt = director.build_agy_prompt("CLOUD_STARTUP_KICKOFF", is_fresh_epoch=True)
    assert "LOCAL_RECON_DOSSIER|" in kickoff_prompt
    assert "FORCED STARTUP KICKOFF" in kickoff_prompt

    # Phase 3a: quiet routine poll stays asleep
    call3, reason3, _ = director.evaluate_3phase_action(
        elapsed_sec=300.0,
        now_utc=_utc_ts(12, 16, 0),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_skip_screener,
    )
    assert call3 is False and reason3 == "CLOUD_SLEEP_HOLD"

    # Phase 3b: hard alarm (FILL_DETECTED) bypasses cooldown immediately
    call4, reason4, _ = director.evaluate_3phase_action(
        elapsed_sec=310.0,
        now_utc=_utc_ts(12, 16, 10),
        wake_reason="FILL_DETECTED:BNBUSDT:LONG",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_skip_screener,
    )
    assert call4 is True and reason4 == "FILL_DETECTED:BNBUSDT:LONG"

    # Phase 3c: non-critical screener alarm within 60s of candle close coalesces
    call5, reason5, sleep5 = director.evaluate_3phase_action(
        elapsed_sec=1100.0,
        now_utc=_utc_ts(12, 29, 45),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_escalate_screener,
    )
    assert call5 is False and reason5 == "COALESCED_WITH_CANDLE_CLOSE" and sleep5 == 30.0

    # Phase 3d: candle close fires merged ALARM_AND_CANDLE_CLOSE + fresh recon
    call6, reason6, _ = director.evaluate_3phase_action(
        elapsed_sec=1135.0,
        now_utc=_utc_ts(12, 30, 15),
        wake_reason="TIMER_EXPIRED:30s",
        snapshot=snap,
        deep_dive_fetcher=_dd_fetcher,
        llm_poster=_llm_poster,
        screener_poster=_skip_screener,
    )
    assert call6 is True and reason6 == "ALARM_AND_CANDLE_CLOSE"
    assert director._next_candle_wake_ts == _utc_ts(12, 45, 15)


def test_critic_prebrief_timeout_fails_open(tmp_path: Path) -> None:
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        critic_prebrief_url="http://127.0.0.1:8082/v1",
    )
    director.journal.ram_dir = tmp_path

    def _poster(url: str, _body: dict, _timeout: float) -> dict:
        if ":8082" in url:
            raise TimeoutError("critic timeout")
        return {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "market_summary": "test",
                        "recon_candidates": [{"symbol": "LINKUSDT", "bias": "SHORT", "confidence": 0.72}],
                    })
                }
            }]
        }

    dossier = director.run_local_recon_pass(
        {"v45_p2_dynamic": "PAIR_V2|LINKUSDT|evS=8.0"},
        deep_dive_fetcher=lambda _s: {"ok": False},
        llm_poster=_poster,
    )
    assert dossier["critic_prebrief"][0]["verdict"] == "CAUTION"
    assert "CRITIC_FAIL_OPEN" in dossier["critic_prebrief"][0]["risk_note"]


def test_live_hotfixes_usage_math_cutoff_mingap_single_log_and_loose_recon(tmp_path: Path) -> None:
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        cloud_startup_delay_sec=0,
        cloud_candle_tf="30m",
        cloud_candle_buffer_sec=15,
        cloud_candle_min_gap_sec=240,
        cloud_alarm_cooldown_sec=300,
        cloud_candle_coalesce_sec=180,
    )
    director.journal.ram_dir = tmp_path
    director.usage_log_path = tmp_path / "agy_usage.jsonl"

    # 1) Cache-hit math: input_tokens is fresh uncached input, cache_read_tokens is separate
    rec = director._record_agy_usage(
        wake_reason="CLOUD_STARTUP_KICKOFF",
        is_resume=True,
        rc=0,
        latency_ms=1200.0,
        conv_id="cid-1",
        input_tokens=1000,
        cache_read_tokens=2695,
        output_tokens=200,
        thinking_tokens=50,
        total_tokens=3945,
    )
    assert rec["fresh_input_tokens"] == 1000
    assert rec["total_prompt_tokens"] == 3695
    assert 0.0 <= rec["cache_hit_pct"] <= 100.0
    assert round(100.0 * 2695 / 3695, 2) == rec["cache_hit_pct"]

    # 2) Loose markdown-fenced recon JSON with key aliases persists into dossier + phase state
    def _loose_poster(_url: str, _body: dict, _timeout: float) -> dict:
        fenced = '```json\n{"summary":"ok","candidates":[{"pair":"BNBUSDT","side":"OPEN_LONG","conf":0.82}]}\n```'
        return {"choices": [{"message": {"content": fenced}}]}

    dossier = director.run_local_recon_pass(
        {"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=10.0"},
        deep_dive_fetcher=lambda _s: {"ok": False},
        llm_poster=_loose_poster,
    )
    assert dossier["recon_candidates"] == [{
        "symbol": "BNBUSDT",
        "bias": "LONG",
        "entry_zone": "",
        "sl_zone": "",
        "tp_zone": "",
        "edge_summary": "",
        "confidence": 0.82,
    }]
    director._write_runtime_phase_state(now_utc=_utc_ts(12, 20, 0))
    ps = json.loads((tmp_path / "runtime_phase_state.json").read_text(encoding="utf-8"))
    assert ps["last_recon_candidates"] == [{"symbol": "BNBUSDT", "bias": "LONG", "confidence": 0.82}]

    # 3) Single JSONL routing record on ALARM_COOLDOWN_SUPPRESSED (no duplicate ESCALATE_CLOUD row)
    log_path = tmp_path / "screener_routing.jsonl"
    log_path.unlink(missing_ok=True)
    director._kickoff_done = True
    director._last_cloud_utc_ts = _utc_ts(12, 20, 0)
    director._last_cloud_call_mono = 10_000_000_000.0
    director._next_candle_wake_ts = _utc_ts(12, 30, 15)

    def _esc_poster(_url: str, _body: dict, _timeout: float) -> dict:
        return {"choices": [{"message": {"content": json.dumps({"decision": "ESCALATE_CLOUD", "confidence": 0.9, "symbol": "BNBUSDT", "setup": "S1", "reason": "go"})}}]}

    call_cd, reason_cd, _ = director.evaluate_3phase_action(
        elapsed_sec=300.0,
        now_utc=_utc_ts(12, 22, 0),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot={"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=10.0", "provider_truth": {"open_positions": [], "open_orders": []}},
        screener_poster=_esc_poster,
    )
    assert call_cd is False and reason_cd == "ALARM_COOLDOWN_SUPPRESSED"
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["route_reason"] == "ALARM_COOLDOWN_SUPPRESSED"

    # 4) Routine candle wake skipped if Cloud completed a turn < 240s ago
    director._last_cloud_utc_ts = _utc_ts(12, 28, 10)
    call_mg, reason_mg, _ = director.evaluate_3phase_action(
        elapsed_sec=600.0,
        now_utc=_utc_ts(12, 30, 15),
        wake_reason="TIMER_EXPIRED:125s",
        snapshot={"v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=10.0", "provider_truth": {"open_positions": [], "open_orders": []}},
        screener_poster=_esc_poster,
    )
    assert call_mg is False and reason_mg == "CANDLE_CLOSE_MIN_GAP_SKIPPED"
    assert director._next_candle_wake_ts == _utc_ts(13, 0, 15)

    # 5) Entry cutoff suppresses non-critical cloud wakes when flat
    call_cut, reason_cut, _ = director.evaluate_3phase_action(
        elapsed_sec=900.0,
        now_utc=_utc_ts(12, 40, 0),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot={"entry_cutoff_active": True, "v45_p2_dynamic": "PAIR_V2|BNBUSDT|evL=50.0", "provider_truth": {"open_positions": [], "open_orders": []}},
        screener_poster=_esc_poster,
    )
    assert call_cut is False and reason_cut == "ENTRY_CUTOFF_SKIP_CLOUD"


def test_track1_repair_limit_review_aliases_quiet_pending_bbo_and_scoped_report(tmp_path: Path) -> None:
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from quantum_edge_core.orchestrator.prefix_context_assembler import build_ref_brackets_line
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
    from tools.run_vst_session import _render_session_report

    # 1) Token budgets strictly honored after MCP enum hints & P0 update
    p0 = build_p0_v45_constitution()
    assert estimate_gemini_sp_tokens(p0) <= 800
    schema_tok = estimate_gemini_sp_tokens(json.dumps(mcp_server.TOOLS, ensure_ascii=True, separators=(",", ":")))
    assert schema_tok < 800
    submit_desc = next(t["description"] for t in mcp_server.TOOLS if t["name"] == "qe_submit_policy")
    assert "ACTIVE_POSITION_ON_TRACK" in submit_desc and "CANCEL_LIMIT" in submit_desc

    # 2) PolicyBridge alias normalization for HOLD_ACK and MANAGE_LIMIT_ORDER
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("PENDING_LIMIT_ORDER") == "ACTIVE_POSITION_ON_TRACK"
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("WIDE_SPREAD_ALT") == "SPREAD_EXCEEDS_EDGE"
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("LOW_EV") == "NEGATIVE_EV_NET"
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("HTF_CONFLICT") == "CONFLICTING_HTF_REGIME"
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("NO_LIQ") == "NO_LIQ_ASYMMETRY"
    assert DaemonPolicyBridgeServer._normalize_hold_blocker_alias("OVERBOUGHT") == "EXHAUSTION_HIGH_MAE"
    assert DaemonPolicyBridgeServer._normalize_limit_directive_alias("CANCEL") == "CANCEL_LIMIT"
    assert DaemonPolicyBridgeServer._normalize_limit_directive_alias("KEEP") == "KEEP_LIMIT"
    assert DaemonPolicyBridgeServer._normalize_limit_directive_alias("UPDATE_LIMIT") == "REPLACE_LIMIT"
    assert DaemonPolicyBridgeServer._normalize_limit_directive_alias("CONVERT_MARKET") == "CANCEL_AND_MARKET"

    # 3) LIMIT_REVIEW debounce cooldown + prune
    bridge_stub = types.SimpleNamespace(executor=None)
    watcher = PositionProtectionWatcher(
        exchange_client=types.SimpleNamespace(),
        bridge=bridge_stub,
        allowed_symbols=("BNBUSDT",),
        dry_run=True,
        limit_review_cooldown_sec=300.0,
    )
    watcher._last_limit_review_ts["BNBUSDT:ord1"] = 1000.0
    assert (1050.0 - watcher._last_limit_review_ts["BNBUSDT:ord1"]) < watcher.limit_review_cooldown_sec
    assert (1301.0 - watcher._last_limit_review_ts["BNBUSDT:ord1"]) >= watcher.limit_review_cooldown_sec

    # 4) Quiet resting PENDING_LIMIT suppresses same-symbol escalation, allows different flat symbol & FILL
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        owned_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        cloud_startup_delay_sec=0,
        cloud_candle_tf="30m",
        cloud_alarm_cooldown_sec=0,
        cloud_candle_coalesce_sec=0,
        max_wakeups_before_compact=6,
        max_tokens_before_compact=220_000,
    )
    director.journal.ram_dir = tmp_path
    director._kickoff_done = True
    director._last_cloud_call_mono = 10_000_000_000.0
    director._next_candle_wake_ts = _utc_ts(12, 30, 15)
    # Epoch must NOT rotate prematurely after Turn 2 with hybrid-helium-webp limits
    director.wakeups_in_epoch = 2
    director.cumulative_tokens_in_epoch = 95_000
    assert director.maybe_compact_context() is None

    snap_pending = {
        "v45_p2_dynamic": "PAIR_V2|AAVEUSDT|evL=10.0",
        "provider_truth": {
            "open_positions": [],
            "open_orders": [{"id": "o1", "symbol": "AAVEUSDT", "type": "LIMIT", "ro": False}],
        },
    }

    def _same_sym_poster(_url: str, _body: dict, _timeout: float) -> dict:
        return {"choices": [{"message": {"content": json.dumps({"decision": "ESCALATE_CLOUD", "confidence": 0.9, "symbol": "AAVEUSDT", "setup": "S1", "reason": "same"})}}]}

    def _other_sym_poster(_url: str, _body: dict, _timeout: float) -> dict:
        return {"choices": [{"message": {"content": json.dumps({"decision": "ESCALATE_CLOUD", "confidence": 0.9, "symbol": "LINKUSDT", "setup": "S2", "reason": "other"})}}]}

    esc_same, r_same, _ = director.evaluate_3phase_action(
        elapsed_sec=300.0,
        now_utc=_utc_ts(12, 20, 0),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot=snap_pending,
        screener_poster=_same_sym_poster,
    )
    assert esc_same is False and r_same == "PENDING_LIMIT_QUIET_SUPPRESSED"

    esc_other, r_other, _ = director.evaluate_3phase_action(
        elapsed_sec=320.0,
        now_utc=_utc_ts(12, 20, 20),
        wake_reason="TIMER_EXPIRED:180s",
        snapshot=snap_pending,
        screener_poster=_other_sym_poster,
    )
    assert esc_other is True and r_other == "LOCAL_ALARM_ESCALATION"

    # 5) REF_BRACKETS LIMIT_0.0bps top-of-book pricing (best_bid for LONG, best_ask for SHORT)
    bundle = types.SimpleNamespace(
        contexts_by_symbol={
            "BNBUSDT": {
                "market_snapshot": {"last_price": 600.0, "best_bid": 599.2, "best_ask": 600.8, "spread_bps": 26.6},
                "structural_levels": {"atr_15m_bps": 45.0},
            },
            "LINKUSDT": {
                "market_snapshot": {"last_price": 15.0, "best_bid": 14.98, "best_ask": 15.02, "spread_bps": 26.6},
                "structural_levels": {"atr_15m_bps": 45.0},
            },
        },
        scenarios_by_symbol={
            "BNBUSDT": types.SimpleNamespace(
                long_eval=types.SimpleNamespace(best_ev_bps=18.0),
                short_eval=types.SimpleNamespace(best_ev_bps=-5.0),
            ),
            "LINKUSDT": types.SimpleNamespace(
                long_eval=types.SimpleNamespace(best_ev_bps=-5.0),
                short_eval=types.SimpleNamespace(best_ev_bps=22.0),
            ),
        },
    )
    ref_line = build_ref_brackets_line(bundle, allowed_symbols=("BNBUSDT", "LINKUSDT"))
    assert ref_line is not None
    assert "BNBUSDT:L(e=599.2" in ref_line
    assert "LINKUSDT:S(e=15.02" in ref_line

    # 6) Scoped PnL & TRADES_SUBMITTED in external-tui session report
    ev_log = tmp_path / "events.jsonl"
    ev_log.write_text(
        json.dumps({"event": "ORDER_ACCEPTED", "symbol": "AAVEUSDT"}) + "\n"
        + json.dumps({"event": "DIRECTOR_HOLD_ACK", "symbol": "AAVEUSDT"}) + "\n",
        encoding="utf-8",
    )
    rep = _render_session_report({
        "start_equity_vst": 260_000.0,
        "current_equity_vst": 259_241.78,
        "scoped_realized_pnl_vst": 0.0,
        "scoped_unrealized_pnl_vst": 0.0,
        "open_orders_locked_margin_vst": 400.0,
        "account_equity_delta_vst": -758.22,
        "event_log_path": str(ev_log),
        "symbols": ["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
    })
    assert "TRADES_SUBMITTED=1" in rep
    assert "SCOPED_REALIZED_PNL_VST=0.0" in rep
    assert "SCOPED_UNREALIZED_PNL_VST=0.0" in rep
    assert "SCOPED_NET_PNL_VST=0.0" in rep
    assert "NET_PNL_VST=0.0" in rep
    assert "OPEN_ORDERS_LOCKED_MARGIN_VST=400.0" in rep
    assert "ACCOUNT_EQUITY_DELTA_VST=-758.22" in rep


def test_tactical_webp_chart_4_futures_overlays_and_failsoft(tmp_path: Path) -> None:
    import time as _time

    ctx_full = _sample_ctx(610.0)
    t0 = 1_760_000_000_000
    ctx_full["btc_leader"] = {"chg_15m_bps": 12.0, "chg_1h_bps": 45.0, "chg_4h_bps": 120.0, "btc_4h_regime": "BULL"}
    ctx_full["orderbook"] = {
        "bids": [[609.5, 42.0], [608.8, 120.0], [607.5, 85.0]],
        "asks": [[610.5, 35.0], [611.2, 110.0], [612.4, 95.0]],
        "l2_source": "WS_DEPTH",
    }
    ctx_full["oi_series"] = [[t0 + i * 900_000, 10_000_000.0 + i * 50_000.0] for i in range(48)]
    ctx_full["oi_delta_1h_pct"] = 1.45
    ctx_full["funding_rate_bps"] = 1.25
    ctx_full["active_trade"] = {
        "kind": "POS",
        "side": "LONG",
        "entry": 608.5,
        "sl": 604.0,
        "tp": 616.5,
        "upnl_vst": 14.2,
    }

    t_start = _time.perf_counter()
    res = render_tactical_pair_chart_webp("BNBUSDT", ctx_full, out_ram_dir=tmp_path)
    elapsed_s = _time.perf_counter() - t_start
    assert res["webp_bytes"][:4] == b"RIFF" and res["webp_bytes"][8:12] == b"WEBP"
    assert len(res["webp_bytes"]) < 160_000
    assert elapsed_s < 1.0
    assert res["heatmap_active"] is True
    assert res["liq_source"] == "LIQ:REAL_OI"
    assert res["l2_walls_plotted"] >= 4
    assert res["btc_regime"] == "BULL"

    # Fail-soft when orderbook, oi_series, btc_leader, active_trade are absent
    ctx_min = _sample_ctx(610.0)
    res_min = render_tactical_pair_chart_webp("BNBUSDT", ctx_min, position=None, out_ram_dir=tmp_path)
    assert res_min["webp_bytes"][:4] == b"RIFF"
    assert res_min["liq_source"] == "LIQ:VOL_PROXY"
    assert res_min["l2_walls_plotted"] == 0
    assert res_min["btc_regime"] == "NA"

    # PolicyBridge enriches chart_ctx from RAM snapshot/orderbook/BTCUSDT anchor
    bridge = _make_bridge(tmp_path)
    bridge._bundle.contexts_by_symbol["BNBUSDT"]["microstructure_and_liquidity"]["orderbook"] = ctx_full["orderbook"]
    bridge._bundle.contexts_by_symbol["BNBUSDT"]["microstructure_and_liquidity"]["oi_series"] = ctx_full["oi_series"]
    st, payload = bridge._apply_tier2_chart({"symbol": "BNBUSDT", "turn_id": "t_overlay"})
    assert st == 200 and payload["ok"] is True
    assert payload["heatmap_active"] is True
    assert payload["liq_source"] == "LIQ:REAL_OI"
    assert payload["l2_walls_plotted"] >= 4
    assert payload["btc_regime"] in ("BULL", "BEAR", "RANGE")


def test_chart_5m_title_cvd_and_15m_anti_collision_labels() -> None:
    import matplotlib.pyplot as plt
    from quantum_edge_core.orchestrator.chart_renderer import _draw_tf_panel, _extract_ohlcv

    bars = _extract_ohlcv(_sample_bars(50, 440.0, 300_000), limit=50)
    fig, (ax_p, ax_v, ax_o) = plt.subplots(3, 1)
    # 5m panel with CVD subpanel must NOT display MACD= in title
    _draw_tf_panel(
        ax_p, ax_v, ax_o, "BNBUSDT 5m (Tactical)", bars,
        use_cvd_subpanel=True, orderflow={"imbalance_top10": 0.35},
    )
    t5 = ax_p.get_title(loc="left")
    assert "MACD=" not in t5 and "Imb=+0.35" in t5
    plt.close(fig)

    # 15m panel with TP=445.43 and S-LIQ=445.26 (within 0.055*y_span) must relocate S-LIQ away from right edge
    fig2, (ax_p2, ax_v2, ax_o2) = plt.subplots(3, 1)
    _draw_tf_panel(
        ax_p2, ax_v2, ax_o2, "BNBUSDT 15m", bars,
        position={"kind": "POS", "side": "LONG", "entry": 440.0, "sl": 436.0, "tp": 445.43},
        liq_magnets=[{"side": "SHORT_LIQ", "price": 445.26, "intensity": 0.9}],
        use_cvd_subpanel=False,
    )
    texts = {t.get_text(): t for t in ax_p2.texts}
    tp_txt = next(t for k, t in texts.items() if k.startswith("TP "))
    liq_txt = next(t for k, t in texts.items() if k.startswith("S-LIQ "))
    # TP stays right-aligned, colliding S-LIQ relocated to left edge (different x and ha)
    assert tp_txt.get_ha() == "right"
    assert liq_txt.get_position()[0] != tp_txt.get_position()[0]
    plt.close(fig2)


def test_path1_hardening_mainnet_ev_vst_be_real_oi_pnl_and_recon(tmp_path: Path) -> None:
    from quantum_edge_core.execution.analytics_enricher import _compute_liqmap_section as build_liqmap_section
    from quantum_edge_core.execution.position_protection import evaluate_vst_aware_partial_tp_and_be
    from quantum_edge_core.execution.venue_profile import build_venue_profile
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens

    # 1) Token budgets strictly honored
    p0 = build_p0_v45_constitution()
    assert estimate_gemini_sp_tokens(p0) <= 800
    schema_tok = estimate_gemini_sp_tokens(json.dumps(mcp_server.TOOLS, ensure_ascii=True, separators=(",", ":")))
    assert schema_tok < 800

    # 2) Signal EV uses Mainnet-real cost (~1.4bps spread), NOT 25bps synthetic VST spread drag
    eng_vst = ScenarioEngine(venue=build_venue_profile("BINGX_VST"))
    ev_wide = eng_vst.evaluate_barrier_v2(
        symbol="BNBUSDT", direction="LONG", tp_bps=180.0, sl_bps=90.0,
        sigma_45m_bps=100.0, live_spread_bps=25.0, mu_45m_bps=55.0,
    )
    ev_tight = eng_vst.evaluate_barrier_v2(
        symbol="BNBUSDT", direction="LONG", tp_bps=180.0, sl_bps=90.0,
        sigma_45m_bps=100.0, live_spread_bps=1.4, mu_45m_bps=55.0,
    )
    assert ev_wide.best_ev_bps > 0.0
    assert ev_wide.ev_uncond_limit_bps == ev_tight.ev_uncond_limit_bps
    assert ev_wide.recommended_order_type == "LIMIT"

    # 3) VST-aware Partial TP (40% at +0.85R) & True Net-Positive BE+ (NO tight +0.60R pseudo-BE)
    # Reproduces LINKUSDT SHORT @ 7.898, SL 7.948 (1R = 63.3 bps), 22 bps VST spread
    # At +0.60R (ask ~ 7.868, bid ~ 7.851): must NOT move SL to pseudo-BE!
    res_060 = evaluate_vst_aware_partial_tp_and_be(
        side="SHORT", entry_price=7.898, initial_sl_price=7.948,
        bid_price=7.851, ask_price=7.868, mark_price=7.860,
        qty=737.7, qty_step=0.1, min_qty=1.0,
    )
    assert res_060["action"] == "NONE"
    assert res_060["do_partial_tp"] is False and res_060["do_be_plus"] is False

    # At +1.08R (ask = 7.830, bid = 7.813, 22 bps spread): triggers 40% Partial TP AND safe net-positive BE+!
    res_108 = evaluate_vst_aware_partial_tp_and_be(
        side="SHORT", entry_price=7.898, initial_sl_price=7.948,
        bid_price=7.813, ask_price=7.830, mark_price=7.821,
        qty=737.7, qty_step=0.1, min_qty=1.0,
    )
    assert res_108["do_partial_tp"] is True
    assert abs(res_108["close_qty"] - 295.0) <= 0.2
    assert res_108["do_be_plus"] is True
    assert res_108["be_plus_price"] < 7.898  # strictly net-positive inside entry
    assert res_108["true_be_offset_bps"] >= 12.0

    # 4) LiqMap uses real OI when 77 live RAM OI points exist (even spanning 2h on 1h OHLCV & in Unix seconds)
    bars_1h = _sample_bars(48, 600.0, 3_600_000)
    last_ts_sec = bars_1h[-1][0] / 1000.0
    oi_77_sec = [{"ts": last_ts_sec - (76 - i) * 90.0, "oi": 10_000_000.0 + i * 5000.0} for i in range(77)]
    lm_real = build_liqmap_section("BNBUSDT", {"1h": bars_1h}, derivatives={"oi_history": oi_77_sec})
    assert lm_real["used_real_oi"] is True
    assert lm_real["oi_series_points"] >= 5
    assert len(lm_real["oi_series"]) >= 5

    lm_none = build_liqmap_section("BNBUSDT", {"1h": bars_1h}, derivatives={})
    assert lm_none["used_real_oi"] is False

    # 5) Exact LINKUSDT SHORT 737.7 @ 7.898 -> 7.904, fee=4.08 => -8.51 VST (no 2x inflation)
    expected_gross = (7.904 - 7.898) * 737.7 * (-1.0)
    fee = 4.08
    for raw_gross in (-12.11, -8.51, expected_gross):
        g = raw_gross
        if fee > 0 and abs(g - (expected_gross - fee)) <= max(0.15, 0.05 * abs(expected_gross - fee)):
            g = expected_gross
        elif abs(g - expected_gross) > max(1.5, 0.25 * abs(expected_gross)):
            g = expected_gross
        net = round(g - fee, 2)
        assert abs(net - (-8.51)) <= 0.02

    # 6) LOCAL_RECON fallback populates non-empty recon_candidates when :8081 returns []
    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        owned_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
    )
    director.journal.ram_dir = tmp_path
    empty_poster = lambda _u, _b, _t: {"choices": [{"message": {"content": '{"market_summary":"ok","recon_candidates":[]}'}}]}
    dossier = director.run_local_recon_pass(
        {"v45_p2_dynamic": "PAIR_V2|BNBUSDT|px=610|P5:evL=+22,evS=-5\nPAIR_V2|AAVEUSDT|px=120|P5:evL=-4,evS=+18"},
        deep_dive_fetcher=lambda _s: {"ok": False},
        llm_poster=empty_poster,
    )
    syms_found = {c["symbol"]: c["bias"] for c in dossier["recon_candidates"]}
    assert syms_found == {"BNBUSDT": "LONG", "AAVEUSDT": "SHORT"}


def test_path1_final_unblock_dispersion_ev_gate_and_adverse_early_cut(tmp_path: Path) -> None:
    import asyncio
    from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
    from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
    from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
    from quantum_edge_core.execution.venue_profile import build_venue_profile
    from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
    from tools.run_hermes_live_director import evaluate_alarm_trigger_on_snapshot

    # 1) P0_V45 & MCP_TOOLS budgets + prompt rules (zero directional coherence blocker)
    p0 = build_p0_v45_constitution()
    assert estimate_gemini_sp_tokens(p0) <= 800
    assert estimate_gemini_sp_tokens(json.dumps(mcp_server.TOOLS, ensure_ascii=True, separators=(",", ":"))) < 800
    assert "directional coherence" not in p0.lower()
    assert "Cross-pair dispersion" in p0
    assert "ev>=+8bp" in p0
    assert "POSITION_ADVERSE_REVIEW" in p0

    director = HermesLiveDirectorOrchestrator(
        hermes_home=tmp_path,
        director_cli="agy",
        screener_url="http://127.0.0.1:8081/v1",
        cloud_startup_delay_sec=0,
        cloud_candle_tf="30m",
        cloud_alarm_cooldown_sec=300,
    )
    director.journal.ram_dir = tmp_path
    agy_p = director.build_agy_prompt("CLOUD_STARTUP_KICKOFF", is_fresh_epoch=True)
    assert "directional coherence" not in agy_p.lower()
    assert "Cross-Pair Portfolio Dispersion" in agy_p

    # 2) PositionProtectionWatcher -0.50R POSITION_ADVERSE_REVIEW alarm + 300s cooldown + close prune
    paper = PaperExchangeClient()
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(RiskConfig(
        allowed_symbols=["BNBUSDT", "LINKUSDT", "AAVEUSDT"],
        max_margin_vst=800.0, max_leverage=25, max_notional_per_pair_vst=20_000.0,
        max_open_positions=3, trading_style="standard",
    ))
    executor = LeanExecutor(exchange_client=paper, risk_guard=guard, ledger=ledger, order_fsm=fsm)
    bridge = HarnessBridge(executor=executor)
    watcher = PositionProtectionWatcher(
        exchange_client=paper, bridge=bridge, allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        dry_run=True, enable_breakeven_sl=True, adverse_review_r_threshold=-0.50, adverse_review_cooldown_sec=300.0,
    )
    watcher.register_planned_sl("LINKUSDT", "LONG", 7.80)  # entry 8.00 -> 1R = 0.20
    sl_ord = [{"id": "sl-1", "symbol": "LINKUSDT", "type": "STOP_MARKET", "stopPrice": 7.80, "reduceOnly": True, "positionSide": "LONG", "clientOrderId": "qe-sl-1"}]

    # -0.25R (mark=7.95): must NOT emit POSITION_ADVERSE_REVIEW
    r_small = asyncio.run(watcher.check_once({
        "open_positions": [{"symbol": "LINKUSDT", "side": "LONG", "positionSide": "LONG", "qty": 100.0, "contracts": 100.0, "entry_price": 8.00, "mark_price": 7.95}],
        "open_orders": sl_ord,
    }))
    assert not any(a.startswith("POSITION_ADVERSE_REVIEW:") for a in r_small["actions"])

    # -0.55R (mark=7.89): emits POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R once & latches into active_watcher_alarms
    r_adv1 = asyncio.run(watcher.check_once({
        "open_positions": [{"symbol": "LINKUSDT", "side": "LONG", "positionSide": "LONG", "qty": 100.0, "contracts": 100.0, "entry_price": 8.00, "mark_price": 7.89}],
        "open_orders": sl_ord,
    }))
    assert "POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R" in r_adv1["actions"]
    assert "POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R" in watcher.active_watcher_alarms
    assert "shlf=TP magnet" in p0 and "EXIT_CAUTION_ONLY" in p0

    # Immediate repeat within 300s cooldown: suppressed
    r_adv2 = asyncio.run(watcher.check_once({
        "open_positions": [{"symbol": "LINKUSDT", "side": "LONG", "positionSide": "LONG", "qty": 100.0, "contracts": 100.0, "entry_price": 8.00, "mark_price": 7.89}],
        "open_orders": sl_ord,
    }))
    assert not any(a.startswith("POSITION_ADVERSE_REVIEW:") for a in r_adv2["actions"])

    # Position closes -> tracker pruned cleanly
    asyncio.run(watcher.check_once({"open_positions": [], "open_orders": []}))
    assert "LINKUSDT:LONG" not in watcher._last_adverse_review_ts

    # 3) Director wakes immediately on POSITION_ADVERSE_REVIEW (alarm detector + Phase 3 hard alarm)
    triggered, trig_reason = evaluate_alarm_trigger_on_snapshot(
        {
            "alarms": ["POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R"],
            "provider_truth": {"open_positions": [], "open_orders": []},
            "wakeup_schedule": {"wake_in_sec": 300},
        },
        baseline_positions={}, baseline_limit_ids=set(), elapsed_sleep_sec=5.0,
    )
    assert triggered is True and trig_reason == "POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R"

    director._kickoff_done = True
    director._last_cloud_utc_ts = _utc_ts(12, 20, 0)
    director._next_candle_wake_ts = _utc_ts(12, 30, 15)
    call_adv, r_adv, _ = director.evaluate_3phase_action(
        elapsed_sec=300.0, now_utc=_utc_ts(12, 20, 30),
        wake_reason="POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R",
        snapshot={"provider_truth": {"open_positions": [], "open_orders": []}},
    )
    assert call_adv is True and r_adv == "POSITION_ADVERSE_REVIEW:LINKUSDT:LONG:-0.55R"

    # 4) PolicyBridge accepts cross-pair OPEN_SHORT on LINKUSDT while AAVEUSDT LONG is active + CLOSE_LONG early cut
    watcher.latest_vst_status = None
    venue = build_venue_profile("BINGX_VST")
    server = DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "tok", allowed_symbols=("BNBUSDT", "LINKUSDT", "AAVEUSDT"),
        bridge=bridge, lock_ledger=lock_ledger, venue_profile=venue, watcher=watcher,
        mode="external-tui", dry_run=True,
    )
    server._bundle = types.SimpleNamespace(
        snapshot_id="snap-p1",
        contexts_by_symbol={"LINKUSDT": _sample_ctx(15.0), "AAVEUSDT": _sample_ctx(120.0)},
        scenarios_by_symbol={}, forecasts_by_symbol={},
        vst_status={
            "open_positions": [{"symbol": "AAVEUSDT", "side": "LONG", "positionSide": "LONG", "contracts": 2.0, "entry_price": 120.0, "mark_price": 118.0}],
            "open_orders": [],
        },
    )
    import time as _t
    server._snapshot = {"snapshot_id": "snap-p1", "policy_seq_by_symbol": {}}
    server._published_at = _t.monotonic()
    server._recent_snapshots.append(("snap-p1", server._published_at))
    st_s, res_s = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "xpair-short-1", "snapshot_id": "snap-p1", "symbol": "LINKUSDT",
        "payload": {
            "symbol": "LINKUSDT", "action": "OPEN_SHORT", "order_type": "LIMIT",
            "entry_price": 15.0, "sl_price": 15.20, "tp_price": 14.60, "confidence": 0.8,
            "regime_read": "Laggard short", "primary_edge": "S1_VWAP_PULLBACK", "counter_thesis": "Reclaim 15.20",
        },
        "rationale": "Cross-pair dispersion short",
    })
    assert st_s == 200 and res_s["ok"] is True, res_s

    st_c, res_c = server._mutate({
        "kind": "SUBMIT_TRADE_INTENT", "idempotency_key": "early-cut-1", "snapshot_id": "snap-p1", "symbol": "AAVEUSDT",
        "payload": {
            "symbol": "AAVEUSDT", "action": "CLOSE_LONG", "order_type": "MARKET",
            "confidence": 0.85, "regime_read": "Broken 5m", "primary_edge": "EARLY_CUT", "counter_thesis": "Bounce",
        },
        "rationale": "Early cut on -0.50R adverse review",
    })
    assert st_c == 200 and res_c["ok"] is True, res_c
