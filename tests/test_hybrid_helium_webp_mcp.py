from __future__ import annotations

import base64
import json
from pathlib import Path
import types
from unittest.mock import patch

from quantum_edge_core.orchestrator.chart_renderer import render_tactical_pair_chart_webp
from quantum_edge_core.orchestrator.policy_bridge import DaemonPolicyBridgeServer
from quantum_edge_core.orchestrator.prompts import build_p0_v45_constitution
import tools.qe_hermes_mcp_server as mcp_server
from tools.run_hermes_live_director import HermesLiveDirectorOrchestrator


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
