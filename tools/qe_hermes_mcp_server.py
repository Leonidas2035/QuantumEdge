#!/usr/bin/env python3
"""Two-tool stdio MCP adapter for the authenticated local QuantumEdge daemon."""

import json
import os
from pathlib import Path
import re
import stat
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

TOOLS = [
    {
        "name": "qe_get_snapshot",
        "description": "Read the latest compact QuantumEdge VST market and lock snapshot.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "qe_submit_policy",
        "description": "Send one snapshot-bound VST policy, trade intent, HOLD reason or entry pause.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"enum": ["SET_LOCK_POLICY", "SUBMIT_TRADE_INTENT", "HOLD_ACK", "SET_ENTRIES_PAUSED"]},
                "idempotency_key": {"type": "string", "maxLength": 96},
                "snapshot_id": {"type": "string", "maxLength": 64},
                "symbol": {"type": "string", "description": "Pair, required for a trade or lock policy."},
                "payload": {"type": "object", "description": (
                    "SET_LOCK_POLICY: symbol, lock_id, sequence, snapshot_id, expires_at_ms, mode, rationale. "
                    "Modes: LOCK_RANGE_SCALP, LOCK_TREND_UNLOCK (trail_winning_leg_bps), CLOSE_LOCK_PROFIT, HOLD_LOCK_WAIT. "
                    "TRADE: symbol, action (OPEN_LONG/OPEN_SHORT/CLOSE_LONG/CLOSE_SHORT), order_type, "
                    "entry_price (LIMIT), sl_price, tp_price, margin_vst, leverage, confidence, "
                    "regime_read, primary_edge, counter_thesis. HOLD_ACK: hold_blocker_code must be NEGATIVE_EV_NET, SPREAD_EXCEEDS_EDGE, CONFLICTING_HTF_REGIME, "
                    "NO_LIQ_ASYMMETRY or ACTIVE_POSITION_ON_TRACK. PAUSE: paused boolean. "
                    "Respect snapshot entry_limits for margin_vst and leverage. Texts regime_read and primary_edge need 8+ chars. "
                    "On rejection read detail and missing_fields before correcting the payload."
                )},
                "rationale": {"type": "string", "maxLength": 220},
            },
            "required": ["kind", "idempotency_key", "snapshot_id", "payload"],
            "additionalProperties": False,
        },
    },
]
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 24_576


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def bridge_call(route, payload=None):
    """Send bounded, nonredirecting requests to the configured loopback endpoint."""
    if route not in ("/v1/health", "/v1/snapshot", "/v1/policy"):
        raise ValueError("Invalid bridge route")
    endpoint = urlsplit(os.environ.get("QE_POLICY_BRIDGE_URL", "http://127.0.0.1:8765"))
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.username is not None or endpoint.password is not None
            or endpoint.path not in ("", "/") or endpoint.query or endpoint.fragment):
        raise ValueError("Bridge endpoint must be IPv4 loopback")
    token_path = Path(os.environ.get("QE_POLICY_BRIDGE_TOKEN_FILE", "/dev/shm/quantumedge/policy_bridge.token"))
    with os.fdopen(os.open(token_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "r", encoding="ascii") as token_file:
        meta = os.fstat(token_file.fileno())
        if (not stat.S_ISREG(meta.st_mode) or stat.S_IMODE(meta.st_mode) != 0o600
                or meta.st_uid != os.geteuid() or meta.st_nlink != 1):
            raise ValueError("Unsafe bridge token file")
        token = token_file.read(66).strip()
    if not re.fullmatch("[0-9a-f]{64}", token):
        raise ValueError("Bridge token unavailable")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode() if payload is not None else None
    request = Request(
        f"http://127.0.0.1:{endpoint.port}{route}", data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        response = opener.open(request, timeout=3)
    except HTTPError as exc:
        response = exc
    with response:
        raw = response.read(12_001)
        if len(raw) > 12_000:
            raise ValueError("Bridge response budget exceeded")
        return json.loads(raw)


def handle_jsonrpc_message(message):
    """Process one JSON-RPC message; notifications have no response."""
    msg_id = message.get("id") if isinstance(message, dict) else None

    def reply(result=None, error=None):
        key, value = ("error", {"code": error[0], "message": error[1]}) if error else ("result", result)
        return {"jsonrpc": "2.0", "id": msg_id, key: value}

    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return reply(error=(-32600, "Invalid request"))
    if "id" not in message:
        return None
    method = message["method"]
    params = message.get("params", {})
    if not isinstance(params, dict):
        return reply(error=(-32602, "Invalid params"))
    if method == "initialize":
        version = params.get("protocolVersion")
        return reply(result={
            "protocolVersion": version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "serverInfo": {"name": "quantumedge-bridge", "version": "1.0.0"},
            "capabilities": {"tools": {}},
        })
    if method == "ping":
        return reply(result={})
    if method == "tools/list":
        return reply(result={"tools": TOOLS})
    if method != "tools/call":
        return reply(error=(-32601, "Method not found"))
    name = params.get("name")
    arguments = params.get("arguments", {})
    if not isinstance(arguments, dict) or name not in ("qe_get_snapshot", "qe_submit_policy"):
        return reply(error=(-32602, "Invalid tool call"))
    if name == "qe_get_snapshot" and arguments:
        return reply(error=(-32602, "Invalid snapshot arguments"))
    try:
        result = (bridge_call("/v1/snapshot") if name == "qe_get_snapshot"
                  else bridge_call("/v1/policy", arguments))
    except (ValueError, TypeError, OSError, URLError):
        result = {"ok": False, "code": "BRIDGE_UNAVAILABLE"}
    return reply(result={
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=True, separators=(",", ":"))}],
        "isError": result.get("ok") is False,
    })


def main():
    while line := sys.stdin.buffer.readline(MAX_LINE_BYTES + 1):
        if len(line) > MAX_LINE_BYTES:
            while line and not line.endswith(b"\n"):
                line = sys.stdin.buffer.readline(MAX_LINE_BYTES + 1)
            result = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Request too large"}}
        else:
            try:
                result = handle_jsonrpc_message(json.loads(line))
            except (ValueError, RecursionError):
                result = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if result is not None:
            print(json.dumps(result, ensure_ascii=True, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
