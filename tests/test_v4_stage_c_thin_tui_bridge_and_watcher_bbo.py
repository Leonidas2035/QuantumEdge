"""Paper-only regressions for Stage C watcher, daemon, MCP and isolated launcher."""

import asyncio
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import time

import pytest

from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.orchestrator import DaemonPolicyBridgeServer
from test_v4_stage_a_watcher_reconcile_sl_and_quota import execution, _market_and_status, _watcher  # noqa: F401
from test_v4_stage4_hermes_dna_and_lock_routing import _make_3pair_bundle
from tools import qe_hermes_mcp_server as mcp
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import build_parser, run_persistent_session


@pytest.mark.parametrize("wrapped_income", (False, True))
def test_watcher_reconcile_quarantines_missing_fee_and_skips_pre_session_fills_zero_errors(
    execution, monkeypatch, wrapped_income,
):
    now = 1_780_000_000_000
    watcher = _watcher(execution, now)
    client, _, locks, _ = execution

    def row(trade_id, timestamp, **extra):
        return dict(id=trade_id, timestamp=timestamp, side="buy", amount=1, price=.62,
                    info={"positionSide": "SHORT", **extra})

    fills = [
        row("historical", now - 1, realizedPnl=1, commission=0),
        row("bad-fee", now),
        row("missing-entry", now + 1, commission=0),
        row("good", now + 2, commission=0, realizedPnl=2),
    ]
    module = "quantum_edge_core.execution.position_protection"
    monkeypatch.setattr(f"{module}.fetch_vst_trade_fills", lambda *a, **kw: fills)
    income = [
        {"incomeType": "FUNDING_FEE", "tranId": None, "time": now, "income": "invalid"},
        {"incomeType": "FUNDING_FEE", "tranId": "valid", "time": now, "income": ".25"},
    ]
    monkeypatch.setattr(client, "swapV2PrivateGetUserIncome", lambda params: {
        "data": {"income": income} if wrapped_income else income,
    }, raising=False)
    async def check():
        status = {"open_positions": [], "open_orders": [], "balance_vst": {"equity": 1000}}
        for _ in range(2):
            await watcher.check_once(status)
    asyncio.run(check())
    with locks.transaction() as conn:
        bad = {r["reason"] for r in conn.execute("SELECT reason FROM lock_fill_quarantine")}
        ids = [r["event_uid"] for r in conn.execute("SELECT event_uid FROM lock_cashflow_events")]
    assert bad == {"MISSING_FILL_FEE", "MISSING_FILL_ENTRY_PRICE", "INVALID_FUNDING"}
    assert sorted(ids) == ["fill:SUIUSDT:good", "fund:SUIUSDT:valid"]
    assert watcher.reconcile_errors == 0
    assert watcher.quarantined_fills_total == 3
    assert watcher.ticks_completed == 2


def test_watcher_refreshes_live_bbo_on_5s_tick_eliminating_stale_bbo(execution, monkeypatch):
    now = 2_000_000
    monkeypatch.setattr("quantum_edge_core.execution.position_protection.time.time", lambda: now / 1000)
    market, status = _market_and_status(now)
    atr_at = now - 180_000
    snapshot = {}
    watcher = _watcher(execution, now, lambda: snapshot)
    watcher.update_market_data("SUIUSDT", dict(market, timestamp_ms=atr_at))
    assert "STALE_OR_MISSING_BBO:SUIUSDT" in asyncio.run(watcher.check_once(status))["actions"]
    snapshot["SUIUSDT"] = dict(market, timestamp_ms=now - 7_000, atr_observed_at_ms=atr_at, source="vst_rest")
    result = asyncio.run(watcher.check_once(status))
    assert any(tag.startswith("ADAPTIVE_HEDGE_STEP1") for tag in result["actions"])
    assert execution[0].submitted_orders[0]["params"]["postOnly"] is True
    now += 16_000
    assert "STALE_OR_MISSING_BBO:SUIUSDT" in asyncio.run(watcher.check_once(status))["actions"]


async def _request(server, path, *, token=None, payload=None):
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    content = json.dumps(payload).encode() if payload is not None else b""
    method = "POST" if payload is not None else "GET"
    auth = f"Authorization: Bearer {token}\r\n" if token else ""
    writer.write(f"{method} {path} HTTP/1.1\r\n{auth}Content-Length: {len(content)}\r\n\r\n".encode() + content)
    await writer.drain()
    header, body = (await reader.read()).split(b"\r\n\r\n", 1)
    writer.close()
    await writer.wait_closed()
    return int(header.split()[1]), json.loads(body)


def _server(execution, tmp_path):
    _, _, locks, bridge = execution
    watcher = _watcher(execution, 0)
    return DaemonPolicyBridgeServer(
        port=0, token_file=tmp_path / "bridge.token", allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        bridge=bridge, lock_ledger=locks, venue_profile=build_venue_profile("BINGX_VST"), watcher=watcher,
    )


def test_policy_bridge_auth_snapshot_lock_policy_trade_intent_and_idempotency(execution, tmp_path):
    client, _, locks, _ = execution
    now = int(time.time() * 1000)
    group = locks.ensure_lock_group("SUIUSDT", "LONG", 600, now, initial_state="LOCK_RANGE_SCALP")
    bundle = _make_3pair_bundle(all_6_legs_occupied=True)
    bundle.vst_status["open_positions"] = [p for p in bundle.vst_status["open_positions"] if p["symbol"] == "SUIUSDT"]
    bundle.vst_status["open_orders"] = []
    server = _server(execution, tmp_path)
    server.publish(bundle)

    async def verify():
        await server.start()
        try:
            assert stat.S_IMODE(server.token_file.stat().st_mode) == 0o600
            token = server.token_file.read_text().strip()
            assert (await _request(server, "/v1/snapshot"))[0] == 401
            status, snap = await _request(server, "/v1/snapshot", token=token)
            assert status == 200 and len(json.dumps(snap, ensure_ascii=True)) <= 12_000
            assert snap["lock_states_wire"][0].startswith("LOCK_STATE|SUIUSDT")
            assert snap["acc_risk_wire"].startswith("ACC_RISK|")
            assert len(snap["struct_lines"]) == 3
            assert all(line.startswith("STRUCT_V1|") for line in snap["struct_lines"])
            assert snap["lock_id_by_symbol"]["SUIUSDT"] == group["lock_id"]

            async def post(kind, key, symbol="", data=None, snapshot_id=bundle.snapshot_id):
                return await _request(server, "/v1/policy", token=token, payload={
                    "kind": kind, "idempotency_key": key, "snapshot_id": snapshot_id,
                    "symbol": symbol, "payload": data or {}, "rationale": "Test director rationale",
                })

            policy = dict(symbol="SUIUSDT", lock_id=group["lock_id"], sequence=1,
                          snapshot_id=bundle.snapshot_id, expires_at_ms=now + 120_000,
                          mode="LOCK_RANGE_SCALP", rationale="Keep lock balanced")
            assert (await post("SET_LOCK_POLICY", "wrong-lock", "SUIUSDT", dict(policy, lock_id="other")))[1]["code"] == "POLICY_LOCK_MISMATCH"
            assert (await post("SET_LOCK_POLICY", "lock", "SUIUSDT", policy))[1]["code"] == "LOCK_POLICY_APPLIED"
            assert locks.get_lock_group("SUIUSDT")["policy_seq"] == 1
            assert server.watcher.lock_ddn_controller.active_policies["SUIUSDT"]["sequence"] == 1

            intent = dict(regime_read="Structured uptrend", primary_edge="Continuation at support",
                          counter_thesis="Price can fall", action="OPEN_LONG", symbol="BNBUSDT",
                          order_type="LIMIT", entry_price=619, sl_price=618, tp_price=627,
                          leverage=10, margin_vst=100, confidence=.8)
            first = await post("SUBMIT_TRADE_INTENT", "trade", "BNBUSDT", intent)
            assert first[0] == 200, first
            assert await post("SUBMIT_TRADE_INTENT", "trade", "BNBUSDT", intent) == first
            assert len(client.submitted_orders) == 1
            assert server._apply(__import__("quantum_edge_core.orchestrator.policy_bridge",
                fromlist=["PolicyBridgeRequestV1"]).PolicyBridgeRequestV1(
                    kind="HOLD_ACK", idempotency_key="diagnostic", snapshot_id=bundle.snapshot_id,
                    payload={"hold_blocker_code": "MADE_UP"}, rationale="Explain why",
                ))["detail"].startswith("hold_blocker_code must be one of")
            assert client.submitted_orders[0]["params"]["stopLoss"]["triggerPrice"] < 618
            assert (await post("SUBMIT_TRADE_INTENT", "trade", "BNBUSDT", dict(intent, tp_price=630)))[1]["code"] == "IDEMPOTENCY_KEY_CONFLICT"
            assert (await post("HOLD_ACK", "old", snapshot_id="older"))[1]["code"] == "STALE_SNAPSHOT_ID"
            assert (await post("SET_ENTRIES_PAUSED", "pause", data={"paused": True}))[1]["code"] == "ENTRIES_PAUSED"
            assert (await post("SUBMIT_TRADE_INTENT", "paused-trade", "BNBUSDT", intent))[1]["code"] == "ENTRIES_PAUSED"
            assert (await post("SET_ENTRIES_PAUSED", "over-limit", data={"paused": False}))[0] == 429
        finally:
            await server.close()
    asyncio.run(verify())


def test_mcp_stdio_server_exposes_only_two_tools_and_proxies_to_bridge(execution, tmp_path, monkeypatch):
    server = _server(execution, tmp_path)
    server.publish(_make_3pair_bundle())

    async def verify():
        await server.start()
        try:
            monkeypatch.setenv("QE_POLICY_BRIDGE_URL", f"http://127.0.0.1:{server.port}")
            monkeypatch.setenv("QE_POLICY_BRIDGE_TOKEN_FILE", str(server.token_file))
            child = await asyncio.create_subprocess_exec(
                sys.executable, str(Path("tools/qe_hermes_mcp_server.py").resolve()),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
            messages = [
                dict(id=1, method="initialize", params={"protocolVersion": "2025-06-18"}),
                dict(method="notifications/initialized"),
                dict(id=2, method="tools/list"),
                dict(id=3, method="tools/call", params={"name": "qe_get_snapshot"}),
                dict(id=4, method="tools/call", params={"name": "qe_submit_policy", "arguments": {
                    "kind": "HOLD_ACK", "snapshot_id": server.snapshot()["snapshot_id"], "idempotency_key": "hold-1",
                    "payload": {"hold_blocker_code": "NEGATIVE_EV_NET"}, "rationale": "No net edge",
                }}),
            ]
            out, _ = await asyncio.wait_for(child.communicate(b"".join(
                json.dumps(dict(jsonrpc="2.0", **msg)).encode() + b"\n" for msg in messages
            )), timeout=10)
            replies = [json.loads(line) for line in out.splitlines()]
            assert [r["id"] for r in replies] == [1, 2, 3, 4]
            assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
            tools = replies[1]["result"]["tools"]
            assert [t["name"] for t in tools] == [
                "qe_get_snapshot",
                "qe_submit_policy",
                "qe_journal_update",
                "qe_schedule_wakeup",
            ]
            assert estimate_gemini_sp_tokens(json.dumps(tools, separators=(",", ":"))) < 800
            assert not replies[2]["result"]["isError"]
            assert json.loads(replies[3]["result"]["content"][0]["text"])["code"] == "HOLD_ACK"
        finally:
            await server.close()
    asyncio.run(verify())


def test_isolated_hermes_tui_launcher_check_only_budget_and_dot_hermes_untouched(tmp_path):
    home = tmp_path / "home"
    global_profile = home / ".hermes"
    global_profile.mkdir(parents=True)
    sentinel = global_profile / "marker"
    sentinel.write_text("leave this profile alone")
    original = global_profile.stat()
    profile = tmp_path / "director"
    env = dict(os.environ, HOME=str(home), HERMES_HOME=str(profile),
               QE_HERMES_CHECK_HOME=str(profile), QE_POLICY_BRIDGE_TOKEN_FILE=str(tmp_path / "absent"))
    result = subprocess.run(["bash", "tools/run_hermes_tui_director.sh", "--check-only", "--skip-proxy-check"],
                            env=env, check=True, text=True, capture_output=True)
    config = profile / "config.yaml"
    assert stat.S_IMODE(config.stat().st_mode) == 0o600
    loaded = json.loads(config.read_text())
    assert loaded["model"]["provider"] == "custom"
    assert loaded["model"]["base_url"] == "http://127.0.0.1:8045/v1"
    assert loaded["model"]["default"] == "gemini-4-hydrogen-medium"
    assert loaded["model"]["api_mode"] == "chat_completions"
    assert not loaded["fallback_model"] and not loaded["fallback_providers"]
    assert "openrouter" not in config.read_text().lower() and "vertex" not in config.read_text().lower()
    dotenv = profile / ".env"
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o600
    assert "OPENAI_API_KEY=sk-antigravity-local" in dotenv.read_text().splitlines()
    assert "PROXY_REACHABLE=SKIPPED" in result.stdout
    assert loaded["platform_toolsets"] == {"cli": ["quantumedge_bridge"], "tui": ["quantumedge_bridge"]}
    assert {"terminal", "file", "web", "browser", "skills"} <= set(loaded["agent"]["disabled_toolsets"])
    parts = [profile / rel for rel in ("SOUL.md", "memories/MEMORY.md", "memories/USER.md")]
    total = sum(estimate_gemini_sp_tokens(part.read_text()) for part in parts) + estimate_gemini_sp_tokens(
        json.dumps(mcp.TOOLS, separators=(",", ":")),
    )
    assert total <= 3_000
    assert f"HERMES_TUI_STATIC_EST_TOKENS={total}" in result.stdout
    assert not list((profile / "skills").iterdir())
    alias = tmp_path / "aliased-profile"
    alias.symlink_to(global_profile, target_is_directory=True)
    for forbidden in (global_profile, alias):
        denied = subprocess.run(["bash", "tools/run_hermes_tui_director.sh", "--check-only"],
                                env=dict(env, QE_HERMES_CHECK_HOME=str(forbidden)),
                                text=True, capture_output=True)
        assert denied.returncode != 0
    assert list(global_profile.iterdir()) == [sentinel]
    assert sentinel.read_text() == "leave this profile alone"
    assert global_profile.stat().st_mtime_ns == original.st_mtime_ns


def test_director_probe_checks_only_models_on_the_selected_loopback_proxy(tmp_path):
    async def verify():
        requests = []

        async def handle(reader, writer):
            requests.append((await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[0])
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()

        async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/v1"
            profile = tmp_path / "director"
            child = await asyncio.create_subprocess_exec(
                "bash", "tools/run_hermes_tui_director.sh", "--check-only", "--base-url", url + "/",
                "--provider", "custom", "--model", "gemini-4-hydrogen-low",
                stdout=asyncio.subprocess.PIPE,
                env=dict(os.environ, QE_HERMES_CHECK_HOME=str(profile),
                         QE_POLICY_BRIDGE_TOKEN_FILE=str(tmp_path / "absent")),
            )
            out, _ = await asyncio.wait_for(child.communicate(), timeout=10)
        assert child.returncode == 0
        assert requests == [b"GET /v1/models HTTP/1.1"]
        assert b"PROXY_REACHABLE=true" in out
        config = json.loads((profile / "config.yaml").read_text())
        assert config["model"]["base_url"] == url
        assert config["model"]["default"] == "gemini-4-hydrogen-low"
        assert config["fallback_providers"] == config["fallback_model"] == []

    asyncio.run(verify())


def test_run_vst_session_cli_parses_external_tui_and_policy_bridge_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("REAL_TRADING", "false")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = build_parser().parse_args([
        "--director-mode", "external-tui", "--policy-bridge-port", str(port), "--dry-run",
        "--duration-minutes", "0.01", "--cycle-interval-sec", "0.25",
        "--policy-bridge-token-file", str(tmp_path / "bridge.token"),
        "--ledger-db", str(tmp_path / "usage.sqlite3"), "--order-ledger-db", str(tmp_path / "orders.sqlite3"),
        "--thesis-db", str(tmp_path / "thesis.sqlite3"), "--journal-path", str(tmp_path / "journal.jsonl"),
        "--session-summary-ram", str(tmp_path / "summary.json"), "--latest-session-ram", str(tmp_path / "latest.json"),
        "--shm-dir", str(tmp_path / "shm"),
    ])
    async def no_model(*args, **kwargs):
        pytest.fail("External director must not call the internal orchestrator")
    monkeypatch.setattr("tools.run_vst_session.DeterministicTradingOrchestrator.run_decision_cycle", no_model)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as shared:
        args.shm_dir = Path(shared)
        result = asyncio.run(run_persistent_session(args))
        assert (args.shm_dir / "director_snapshot.json").is_file()
    assert result["director_mode"] == "external-tui"
    assert result["cycles_count"] >= 1 and result["cycle_errors_count"] == 0
    assert result["usage_summary"]["total_requests"] == 0
    assert os.environ["REAL_TRADING"] == "false"


@pytest.fixture(autouse=True)
def portable_director_launcher(tmp_path, monkeypatch):
    # Execute the identical launcher with this test interpreter in isolated worktrees.
    import subprocess, asyncio, sys, shlex
    source = Path("tools/run_hermes_tui_director.sh").read_text().splitlines()
    source[3] = "repo=" + shlex.quote(str(Path.cwd()))
    source[4] = "python_bin=" + shlex.quote(sys.executable)
    launcher = tmp_path / "director.sh"
    launcher.write_text("\n".join(source)+"\n")
    original_run = subprocess.run
    original_exec = asyncio.create_subprocess_exec
    def rewrite(args):
        return [str(launcher) if str(a)=="tools/run_hermes_tui_director.sh" else a for a in args]
    def run(args, *a, **kw): return original_run(rewrite(args), *a, **kw)
    async def execute(*args, **kw): return await original_exec(*rewrite(args), **kw)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", execute)
