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
        "description": "Snapshot.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "qe_submit_policy",
        "description": (
            "Trade/limit/hold. "
            "hold_blocker_code:SPREAD_EXCEEDS_EDGE|CONFLICTING_HTF_REGIME|NO_LIQ_ASYMMETRY|"
            "ACTIVE_POSITION_ON_TRACK|EXHAUSTION_HIGH_MAE|NEGATIVE_EV_NET. "
            "directive:KEEP_LIMIT|REPLACE_LIMIT|CANCEL_AND_MARKET|CANCEL_LIMIT."
        ),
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
                "idempotency_key": {"type": "string"},
                "snapshot_id": {"type": "string"},
                "symbol": {"type": "string"},
                "payload": {"type": "object"},
                "rationale": {"type": "string"},
            },
            "required": ["kind"],
        },
    },
    {
        "name": "qe_journal_update",
        "description": "Journal plan.",
        "inputSchema": {"type": "object", "properties": {"plan_id": {"type": "string"}}},
    },
    {
        "name": "qe_schedule_wakeup",
        "description": "Alarm.",
        "inputSchema": {"type": "object", "properties": {"wake_in_sec": {"type": "number"}}, "required": ["wake_in_sec"]},
    },
    {
        "name": "qe_consult_hourly_strategist",
        "description": "1h strat.",
        "inputSchema": {"type": "object", "properties": {"director_notes": {"type": "string"}}},
    },
    {
        "name": "qe_get_pair_deep_dive",
        "description": "Deep dive.",
        "inputSchema": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]},
    },
    {
        "name": "qe_get_chart",
        "description": "WebP chart.",
        "inputSchema": {"type": "object", "properties": {"symbol": {"type": "string"}, "turn_id": {"type": "string"}}, "required": ["symbol"]},
    },
]
TOOL_ROUTES = {
    "qe_get_snapshot": ("/v1/snapshot", False),
    "qe_submit_policy": ("/v1/policy", True),
    "qe_journal_update": ("/v1/journal", True),
    "qe_schedule_wakeup": ("/v1/wakeup", True),
    "qe_consult_hourly_strategist": ("/v1/consult_strategist", True),
    "qe_get_pair_deep_dive": ("/v1/tier2/deep_dive/", False),
    "qe_get_chart": ("/v1/tier2/chart", True),
}
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 24_576


def _compact_pair_wire(wire: str) -> tuple[str, list[str]]:
    """Keep actionable 5-pillar fields while dropping repeated verbose P2 details."""
    rows: list[str] = []
    alarms: list[str] = []
    for line in str(wire or "").splitlines():
        if line.startswith("ALARMS_5S|"):
            raw = line.split("|", 1)[1]
            alarms.extend([] if raw == "NONE" else [x for x in re.split(r"[;,]", raw) if x])
            continue
        if line.startswith("STRAT_1H|") or line.startswith("JOURNAL_LESSONS|"):
            rows.append(line)
            continue
        if not line.startswith("PAIR_V2|"):
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        row = parts[1:3]
        for prefix, keys, keep_first in (
            ("P1:", ("b", "ra"), False),
            ("P2:", ("vr4", "hmm"), True),
            ("P3:", ("oiq", "fz"), False),
            ("P4:", ("cvd5", "abs", "ac1", "oid", "wB", "wA"), False),
            ("P5:", ("spr", "msl", "evL", "evS", "tb"), False),
            ("T5M:", ("vw", "e9", "bb", "sw", "m5", "ob"), False),
            ("HTF:", ("h1", "h4", "d1"), False),
        ):
            segment = next((p for p in parts if p.startswith(prefix)), None)
            if segment is None:
                continue
            label, _, body = segment.partition(":")
            fields = body.split(",")
            selected = ([fields[0]] if keep_first and fields else [])
            selected.extend(
                field for field in fields
                if "=" in field and field.split("=", 1)[0] in keys
                and field.split("=", 1)[1] not in ("NA", "NONE")
            )
            row.append(label + ":" + ",".join(selected))
        rows.append("|".join(row))
    return "\n".join(rows), alarms


def compact_v45_snapshot(snapshot: dict) -> dict:
    """Remove duplicate v45 renderings before passing a snapshot to the small local model."""
    if not isinstance(snapshot, dict) or snapshot.get("snapshot_format") != "v45":
        return snapshot
    p2, alarms = _compact_pair_wire(snapshot.get("v45_p2_dynamic", ""))

    def compact_rows(rows, allowed):
        return [
            {k: row[k] for k in allowed if k in row}
            for row in (rows or []) if isinstance(row, dict)
        ]

    truth = snapshot.get("provider_truth") or {}
    journal = snapshot.get("trading_journal") or {}
    cppi = snapshot.get("cppi_status") or {}
    limits = snapshot.get("policy_limits") or snapshot.get("entry_limits") or {}
    return {
        "snapshot_id": snapshot.get("snapshot_id"),
        "wake_reason": snapshot.get("wake_reason"),
        "v45_p2_dynamic": p2,
        "provider_truth": {
            "open_positions": compact_rows(truth.get("open_positions"), (
                "symbol", "side", "qty", "entry_price", "mark_price", "unrealized_pnl", "leverage", "margin_vst", "liq_price",
            )),
            "open_orders": compact_rows(truth.get("open_orders"), (
                "id", "symbol", "side", "type", "price", "remaining", "ro",
            )),
        },
        "trading_journal": {
            "active_count": journal.get("active_count", 0),
            "active_plans": compact_rows(journal.get("active_plans"), (
                "plan_id", "symbol", "side", "status", "tactic", "conviction_tier", "entry_thesis",
                "tp_plan", "contingency_plan", "sl_price", "tp_price", "order_id", "unrealized_r",
            ))[:4],
        },
        "cppi_status": {k: cppi[k] for k in (
            "regime", "allow_new_entries", "drawdown_pct", "buffer_pct", "remaining_cushion_vst", "multiplier",
        ) if k in cppi},
        "alarms": alarms,
        "policy_limits": {k: limits[k] for k in (
            "max_margin_vst", "max_leverage", "max_notional_vst", "max_open_legs", "risk_per_trade_r_pct",
        ) if k in limits},
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def bridge_call(route, payload=None, *, timeout=None):
    """Send bounded, nonredirecting requests to the configured loopback endpoint."""
    is_deep_dive = bool(re.fullmatch(r"/v1/tier2/deep_dive/[A-Z0-9]{4,16}", str(route or "")))
    is_chart = route == "/v1/tier2/chart"
    if route not in ("/v1/health", "/v1/snapshot", "/v1/policy", "/v1/journal", "/v1/wakeup", "/v1/consult_strategist") and not is_deep_dive and not is_chart:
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
    max_resp = 512_000 if is_chart else (32_000 if is_deep_dive else 12_000)
    with response:
        raw = response.read(max_resp + 1)
        if len(raw) > max_resp:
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
    if name == "qe_get_pair_deep_dive":
        sym = str(arguments.get("symbol") or "").strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{4,16}", sym):
            return reply(error=(-32602, "Invalid symbol"))
        route = f"/v1/tier2/deep_dive/{sym}"
        takes_body = False
    try:
        result = bridge_call(route, arguments if takes_body else None)
        if name == "qe_get_snapshot" and isinstance(result, dict):
            result = compact_v45_snapshot(result)
    except (ValueError, TypeError, OSError, URLError):
        result = {"ok": False, "code": "BRIDGE_UNAVAILABLE"}
    if name == "qe_get_chart" and isinstance(result, dict) and result.get("ok") is True and result.get("image_b64"):
        img_b64 = str(result["image_b64"])
        meta_line = (
            f"CHART_META|sym={result.get('symbol')}|px={result.get('last_price')}"
            f"|rsi14={result.get('rsi14')}|bar_ts={result.get('bar_ts_5m')}"
            f"|cached={result.get('cached')}|sha={str(result.get('sha256') or '')[:12]}"
            f"|ram_path={result.get('ram_path')}"
        )
        return reply(result={
            "content": [
                {"type": "text", "text": meta_line},
                {"type": "image", "data": img_b64, "mimeType": str(result.get("mime_type") or "image/webp")},
            ],
            "isError": False,
        })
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
