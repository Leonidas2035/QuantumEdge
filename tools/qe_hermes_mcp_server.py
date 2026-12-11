#!/usr/bin/env python3
"""Four-tool stdio MCP adapter for the authenticated local QuantumEdge daemon."""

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
        "description": "Read market, Provider Truth positions/orders, Journal, wake_reason, CPPI & 5 pillars.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "qe_submit_policy",
        "description": "Submit trade intent, limit directive, pyramid add, lock policy, HOLD_ACK or pause.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "enum": [
                        "SUBMIT_TRADE_INTENT",
                        "MANAGE_LIMIT_ORDER",
                        "PYRAMID_ADD",
                        "SET_LOCK_POLICY",
                        "HOLD_ACK",
                        "SET_ENTRIES_PAUSED",
                    ]
                },
                "idempotency_key": {"type": "string", "maxLength": 96},
                "snapshot_id": {"type": "string", "maxLength": 64},
                "symbol": {"type": "string"},
                "payload": {
                    "type": "object",
                    "description": (
                        "TRADE: symbol,action,order_type,entry_price,sl_price,tp_price,margin_vst,leverage,confidence,regime_read,primary_edge,counter_thesis,journal_entry. "
                        "MANAGE_LIMIT_ORDER: directive(KEEP_LIMIT|REPLACE_LIMIT|CANCEL_AND_MARKET|CANCEL_LIMIT),order_id,trade_intent. "
                        "PYRAMID_ADD: action,sl_price,tp_price,base_current_sl_price,tactic,conviction_tier. "
                        "LOCK: lock_id,sequence,expires_at_ms,mode. HOLD_ACK: hold_blocker_code. PAUSE: paused."
                    ),
                },
                "rationale": {"type": "string", "maxLength": 220},
            },
            "required": ["kind", "idempotency_key", "snapshot_id", "payload"],
            "additionalProperties": False,
        },
    },
    {
        "name": "qe_journal_update",
        "description": "Upsert Trading Journal card (plan_id,symbol,tactic,conviction_tier,pillars_passed,status,tp_plan,contingency_plan) in RAM.",
        "inputSchema": {
            "type": "object",
            "properties": {"plan_id": {"type": "string"}},
            "required": ["plan_id"],
            "additionalProperties": True,
        },
    },
    {
        "name": "qe_schedule_wakeup",
        "description": "Schedule alarm: wake_in_sec, on_fill, limit_runaway_bps, price_triggers, reason.",
        "inputSchema": {
            "type": "object",
            "properties": {"wake_in_sec": {"type": "number"}},
            "required": ["wake_in_sec"],
            "additionalProperties": True,
        },
    },
]
TOOL_ROUTES = {
    "qe_get_snapshot": ("/v1/snapshot", False),
    "qe_submit_policy": ("/v1/policy", True),
    "qe_journal_update": ("/v1/journal", True),
    "qe_schedule_wakeup": ("/v1/wakeup", True),
}
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 24_576


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def bridge_call(route, payload=None, *, timeout=None):
    """Send bounded, nonredirecting requests to the configured loopback endpoint."""
    if route not in ("/v1/health", "/v1/snapshot", "/v1/policy", "/v1/journal", "/v1/wakeup"):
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
    eff_timeout = float(timeout) if timeout is not None else float(os.environ.get("QE_POLICY_BRIDGE_TIMEOUT_SEC", "15.0"))
    try:
        response = opener.open(request, timeout=eff_timeout)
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
            "serverInfo": {"name": "quantumedge-bridge", "version": "1.1.0"},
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
    if not isinstance(arguments, dict) or name not in TOOL_ROUTES:
        return reply(error=(-32602, "Invalid tool call"))
    if name == "qe_get_snapshot" and arguments:
        return reply(error=(-32602, "Invalid snapshot arguments"))
    route, takes_body = TOOL_ROUTES[name]
    try:
        result = bridge_call(route, arguments if takes_body else None)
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
