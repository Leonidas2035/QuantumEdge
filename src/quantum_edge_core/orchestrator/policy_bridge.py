"""Authenticated loopback interface to the running QuantumEdge VST daemon."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import stat
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.contracts.optimization import HoldBlockerCode, LockPolicyIntentV1, TradeDecisionV2
from quantum_edge_core.execution.analytics_enricher import closed_analytics_bars, format_struct_v1_line
from quantum_edge_core.execution.bingx_vst_adapter import is_vst_sandbox_client
from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
from quantum_edge_core.execution.risk_guard import (
    align_emergency_sl_beyond_hedge_trigger,
    compute_adaptive_hedge_trigger_bps,
)
from quantum_edge_core.lock_bot.ddn import LockPolicyValidator
from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
from quantum_edge_core.orchestrator.prefix_context_assembler import format_acc_risk_wire, format_lock_state_wire

SNAPSHOT_MAX_BYTES = 12_000
MAX_BODY = 16_384


class PolicyBridgeRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["SET_LOCK_POLICY", "SUBMIT_TRADE_INTENT", "HOLD_ACK", "SET_ENTRIES_PAUSED"]
    idempotency_key: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.:-]+$")
    snapshot_id: str = Field(min_length=1, max_length=64)
    symbol: str = Field(default="", max_length=20)
    payload: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=220)


class PolicyBridgeResponseV1(BaseModel):
    ok: bool
    code: str
    order_status: str | None = None
    detail: str | None = None
    guard_reason: str | None = None
    missing_fields: list[str] = Field(default_factory=list)


def _encode(obj: dict) -> bytes:
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _number(value):
    return round(value, 8) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


class DaemonPolicyBridgeServer:
    """Serialize director mutations in the same event loop as the watcher."""

    def __init__(self, *, port, token_file, allowed_symbols, bridge, lock_ledger, venue_profile,
                 watcher, mode="external-tui", dry_run=True, snapshot_max_age_sec=90,
                 event_sink=None):
        self.port = port
        self.token_file = Path(token_file)
        self.allowed_symbols = frozenset(allowed_symbols)
        self.bridge = bridge
        self.ledger = lock_ledger
        self.venue = venue_profile
        self.watcher = watcher
        self.mode = mode
        self.dry_run = dry_run
        self.snapshot_max_age_sec = snapshot_max_age_sec
        self.event_sink = event_sink
        self.entries_paused = False
        self._server = None
        self._token_fd = None
        self._token = ""
        self._connections: set[asyncio.StreamWriter] = set()
        self._bundle = None
        self._snapshot: dict | None = None
        self._published_at = 0.0
        self._started_at = time.monotonic()
        self._mutations: deque[float] = deque()
        self._last_order_status_timestamp = 0
        self._results: OrderedDict[str, tuple[float, bytes, int, dict]] = OrderedDict()

    async def start(self):
        if (os.environ.get("REAL_TRADING", "false").lower() != "false"
                or not self.venue.is_sandbox
                or not is_vst_sandbox_client(self.bridge.executor.exchange_client)
                or (self.dry_run and not isinstance(self.bridge.executor.exchange_client, PaperExchangeClient))):
            raise ValueError("POLICY_BRIDGE_REQUIRES_VST")
        self.token_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.token_file, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
                raise ValueError("UNSAFE_POLICY_TOKEN_FILE")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.fchmod(fd, 0o600)
            self._server = await asyncio.start_server(
                self._handle_connection, "127.0.0.1", self.port, limit=MAX_BODY, start_serving=False,
            )
            self._token = secrets.token_hex(32)
            os.ftruncate(fd, 0)
            os.write(fd, (self._token + "\n").encode("ascii"))
            await self._server.start_serving()
        except BaseException:
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()
            os.close(fd)
            raise
        self._token_fd = fd
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop_accepting(self):
        if self._server is not None:
            self._server.close()
            for writer in tuple(self._connections):
                writer.close()
            await self._server.wait_closed()

    async def close(self):
        await self.stop_accepting()
        if self._token_fd is not None:
            # Keep the lock inode stable across restarts and invalidate the old token.
            os.ftruncate(self._token_fd, 0)
            os.close(self._token_fd)
            self._token_fd = None
        self._token = ""

    def health(self):
        return {
            "ok": True, "mode": self.mode, "venue": "BINGX_VST", "real_trading": False,
            "watcher_runs": self.watcher.ticks_completed,
            "uptime_sec": round(time.monotonic() - self._started_at, 1),
            "entries_paused": self.entries_paused, "dry_run": self.dry_run,
        }

    def _position_status(self):
        latest = self.watcher.latest_vst_status
        if latest and 0 <= int(time.time() * 1000) - latest[0] <= 15_000:
            return latest[1]
        return self._bundle.vst_status if self.dry_run else None

    def _lock(self, symbol, status, mark, spread):
        group = self.ledger.get_lock_group(symbol)
        if not group or group["state"] == "FLAT" or not mark or mark <= 0:
            return None
        positions = status.get("open_positions") or []
        legs = {}
        for side in ("LONG", "SHORT"):
            qty = notional = 0.0
            for pos in positions:
                if pos.get("symbol") != symbol or str(pos.get("positionSide") or pos.get("side")).upper() != side:
                    continue
                leg_qty = float(pos.get("contracts") or 0)
                qty += leg_qty
                notional += leg_qty * float(pos.get("entry_price") or pos.get("entryPrice") or 0)
            legs[side] = (qty, notional / qty if qty else 0.0)
        return self.ledger.compute_snapshot(symbol, mark, *legs["LONG"], *legs["SHORT"], spread or 0)

    def publish(self, bundle):
        """Publish one coherent market cycle. All subsequent GET requests are RAM-only."""
        now = datetime.now(timezone.utc)
        status = bundle.vst_status
        positions = status.get("open_positions") or []
        orders = status.get("open_orders") or []
        btc = bundle.market_leader or {}
        pairs, lock_lines, struct_lines, sequences, lock_ids = {}, [], [], {}, {}
        exposure, liq_distances = {}, []
        for symbol in sorted(self.allowed_symbols & bundle.contexts_by_symbol.keys()):
            ctx = bundle.contexts_by_symbol[symbol]
            snap = ctx.get("market_snapshot") or {}
            px, spread = _number(snap.get("last_price")), _number(snap.get("spread_bps"))
            micro = ctx.get("microstructure_and_liquidity") or {}
            profile = MarketContextSerializer.build_structural_profile("15m", (ctx.get("ohlcv_by_tf") or {}).get("15m") or [])
            zones = (micro.get("liqmap") or {}).get("zones") or []
            nearest = {}
            for zone in zones:
                side, distance = zone.get("side") or zone.get("type"), _number(zone.get("dist_pct"))
                if distance is not None and side in ("LONG_LIQ", "SHORT_LIQ"):
                    nearest[side] = min(abs(distance), nearest.get(side, math.inf))
            scenario = bundle.scenarios_by_symbol.get(symbol)
            legs = [p for p in positions if p.get("symbol") == symbol and float(p.get("contracts") or 0) > 0]
            notionals = {"LONG": 0.0, "SHORT": 0.0}
            for pos in legs:
                side = str(pos.get("positionSide") or pos.get("side")).upper()
                mark = float(pos.get("mark_price") or pos.get("markPrice") or px or 0)
                if side in notionals and mark > 0:
                    notionals[side] += float(pos["contracts"]) * mark
                    liq = float(pos.get("liquidation_price") or pos.get("liquidationPrice") or 0)
                    if liq > 0:
                        liq_distances.append(abs(mark - liq) / mark * 100)
            exposure[symbol] = dict(mark_price=1, long_qty=notionals["LONG"], short_qty=notionals["SHORT"])
            pairs[symbol] = dict(
                px=px, spr_bps=spread, rsi15=_number(profile.get("rsi14")), adx15=_number(profile.get("adx14")),
                di15=_number(profile.get("di_diff")), imb10=_number((ctx.get("microstructure") or {}).get("imbalance_top10")),
                cvd=_number((micro.get("orderflow") or {}).get("cvd_or_delta")),
                ev_l_bps=_number(scenario.long_eval.best_ev_bps) if scenario else None,
                ev_s_bps=_number(scenario.short_eval.best_ev_bps) if scenario else None,
                liq_dn_pct=nearest.get("LONG_LIQ"), liq_up_pct=nearest.get("SHORT_LIQ"),
                open_legs=[str(p.get("positionSide") or p.get("side")).upper() for p in legs
                           if str(p.get("positionSide") or p.get("side")).upper() in notionals],
                pending_orders=sum(o.get("symbol") == symbol for o in orders),
            )
            levels = ctx.get("structural_levels") or {}
            lock = self._lock(symbol, status, px, spread)
            vwap = levels.get("vwap_metrics") or {}
            struct_lines.append(format_struct_v1_line(
                symbol, vwap, lock.avwap_lock if lock else levels.get("avwap_lock"),
                levels.get("vbp_swings") or {}, levels.get("hedge_trigger_bps"),
            ))
            if lock is not None:
                lock_lines.append(format_lock_state_wire(lock, vwap_d=vwap.get("vwap_d"), vwap_z=vwap.get("vwap_z")))
                sequences[symbol], lock_ids[symbol] = lock.policy_seq, lock.lock_id
        balance = status.get("balance_vst") or {}
        equity = _number(balance.get("equity", balance.get("total")))
        cross_risk = self.ledger.compute_cross_risk_pct(
            exposure, equity, {symbol: self.venue.get_spec(symbol).tier1_mmr for symbol in exposure},
        ) if equity and equity > 0 else None
        risk = dict(bundle.account_risk_ctx or {})
        risk.update(equity_vst=equity, avail_vst=balance.get("free"), cross_risk_pct=cross_risk,
                    min_liq_distance_pct=min(liq_distances, default=None), active_locks=len(lock_lines))
        snapshot = dict(
            snapshot_id=bundle.snapshot_id, ts_utc=now.isoformat(), age_sec=0,
            session_utc="ASIA" if now.hour < 7 else "EU" if now.hour < 13 else "US" if now.hour < 21 else "OFF",
            btc_leader={
                "last_price": _number(btc.get("last_price", btc.get("px"))),
                **{key: _number(btc.get(key)) for key in ("chg_15m_bps", "btc_4h_closed_ret_bps", "btc_4h_live_ret_bps")},
                "btc_impulse_conflict": bool(btc.get("btc_impulse_conflict")),
            },
            entry_limits=dict(max_margin_vst=self.bridge.executor.risk_guard.config.max_margin_vst,
                              max_leverage=self.bridge.executor.risk_guard.config.max_leverage,
                              max_notional_vst=self.bridge.executor.risk_guard.config.max_notional_per_pair_vst),
            acc_risk_wire=format_acc_risk_wire(risk), lock_states_wire=lock_lines, struct_lines=struct_lines,
            pairs_summary=pairs, policy_seq_by_symbol=sequences, lock_id_by_symbol=lock_ids,
        )
        if len(_encode(snapshot)) > SNAPSHOT_MAX_BYTES - 512:
            raise ValueError("SNAPSHOT_BUDGET_EXCEEDED")
        self._bundle, self._snapshot, self._published_at = bundle, snapshot, time.monotonic()

    def snapshot(self):
        if self._snapshot is None:
            return None
        return dict(
            self._snapshot, age_sec=round(time.monotonic() - self._published_at, 2),
            entries_paused=self.entries_paused,
            watcher_health=dict(attempts=self.watcher.ticks_attempted, completed=self.watcher.ticks_completed,
                                errors=self.watcher.ticks_failed, reconcile_errors=self.watcher.reconcile_errors,
                                quarantined_fills=self.watcher.quarantined_fills_total),
        )

    def _apply(self, req):
        def result(ok, code, order_status=None, detail=None):
            return PolicyBridgeResponseV1(ok=ok, code=code, order_status=order_status,
                                          detail=detail, guard_reason=detail).model_dump(exclude_none=True)

        if req.symbol and req.symbol not in self.allowed_symbols:
            return result(False, "SYMBOL_NOT_ALLOWED")
        if req.kind == "HOLD_ACK":
            value = req.payload.get("hold_blocker_code")
            try:
                blocker = HoldBlockerCode(value)
            except ValueError:
                return result(False, "INVALID_HOLD_ACK", detail="hold_blocker_code must be one of " +
                              ",".join(v.value for v in HoldBlockerCode if v != HoldBlockerCode.NONE))
            if blocker == HoldBlockerCode.NONE or not req.rationale.strip():
                return result(False, "INVALID_HOLD_ACK")
            if self.event_sink is not None:
                self.event_sink("DIRECTOR_HOLD_ACK", {"symbol": req.symbol, "snapshot_id": req.snapshot_id,
                                                     "hold_blocker_code": blocker.value, "rationale": req.rationale})
            return result(True, "HOLD_ACK")
        if req.kind == "SET_ENTRIES_PAUSED":
            paused = req.payload.get("paused")
            if type(paused) is not bool:
                return result(False, "INVALID_PAUSE")
            self.entries_paused = paused
            return result(True, "ENTRIES_PAUSED" if paused else "ENTRIES_RESUMED")

        ctx = self._bundle.contexts_by_symbol.get(req.symbol)
        if ctx is None:
            return result(False, "SYMBOL_NOT_IN_SNAPSHOT")
        status = self._position_status()
        if status is None:
            return result(False, "STALE_ACCOUNT_STATUS")
        snap = ctx.get("market_snapshot") or {}
        legs = [p for p in status.get("open_positions") or [] if p.get("symbol") == req.symbol]
        mark = next((p.get("mark_price") or p.get("markPrice") for p in legs
                     if p.get("mark_price") or p.get("markPrice")), snap.get("last_price"))
        ref = _number(mark)
        spread = _number(snap.get("spread_bps"))
        if ref is None or ref <= 0:
            return result(False, "MARK_PRICE_UNAVAILABLE")

        if req.kind == "SET_LOCK_POLICY":
            policy = LockPolicyIntentV1.model_validate(req.payload)
            lock = self._lock(req.symbol, status, ref, spread)
            controller = self.watcher.lock_ddn_controller
            if controller is None or lock is None or not (lock.long_qty > 0 and lock.short_qty > 0):
                return result(False, "ACTIVE_LOCK_REQUIRED")
            now_ms = int(time.time() * 1000)
            if policy.expires_at_ms > now_ms + 3_600_000:
                return result(False, "POLICY_TTL_TOO_LONG")
            data = policy.model_dump(mode="json")
            if data["mode"] == "HOLD_LOCK_WAIT":
                data["mode"] = "PAUSE"
            ok, reason = LockPolicyValidator.validate_policy(data, lock, now_ms=now_ms, snapshot_id=req.snapshot_id)
            if not ok:
                return result(False, reason)
            self.ledger.set_lock_state(req.symbol, lock.state, policy_seq=policy.sequence,
                                       policy_json=_encode(data).decode(), policy_expires_at_ms=policy.expires_at_ms)
            if not hasattr(controller, "active_policies"):
                controller.active_policies = {}
            controller.active_policies[req.symbol] = data
            self._snapshot["policy_seq_by_symbol"][req.symbol] = policy.sequence
            return result(True, "LOCK_POLICY_APPLIED")

        intent = TradeDecisionV2.model_validate(req.payload)
        if intent.symbol != req.symbol or intent.action not in ("OPEN_LONG", "OPEN_SHORT", "CLOSE_LONG", "CLOSE_SHORT"):
            return result(False, "TRADE_INTENT_NOT_ALLOWED")
        opening = intent.action.startswith("OPEN_")
        if opening and self.entries_paused:
            return result(False, "ENTRIES_PAUSED")
        if not self.dry_run and self.watcher.latest_vst_status[0] <= self._last_order_status_timestamp:
            return result(False, "WAIT_FOR_ACCOUNT_REFRESH")
        side = intent.action.split("_", 1)[1]
        _, qty = DeterministicTradingOrchestrator._find_open_position(status, req.symbol, side)
        if not opening and not qty:
            return result(False, "POSITION_NOT_FOUND")
        executor = self.bridge.executor
        guard = executor.risk_guard
        decision_id = "director-" + hashlib.sha256(req.idempotency_key.encode()).hexdigest()[:24]
        ok, reason = DeterministicTradingOrchestrator._post_validate_trade(intent, ctx, shark=guard.config.shark_demo)
        if not ok:
            return result(False, reason.split("(", 1)[0])
        decision = intent.to_lean_decision_dict(decision_id, active_position_side=side)
        if opening:
            entry = decision.get("entry_price") if intent.order_type == "LIMIT" else ref
            entry = entry or ref
            if not (intent.sl_price < entry < intent.tp_price if side == "LONG"
                    else intent.tp_price < entry < intent.sl_price):
                return result(False, "INVALID_ENTRY_BRACKET")
            if guard.config.trading_style == "shark-lock-ddn" and not legs:
                levels = ctx.get("structural_levels") or {}
                atr = _number(levels.get("atr_15m_bps"))
                if atr is None and not self.dry_run:
                    return result(False, "ATR_UNAVAILABLE")
                trigger = compute_adaptive_hedge_trigger_bps(
                    atr or 0, spread or self.venue.get_spec(req.symbol).typical_spread_bps, is_sandbox=True,
                )
                sl, changed = align_emergency_sl_beyond_hedge_trigger(
                    entry_price=entry, sl_price=intent.sl_price, side=side, hedge_trigger_bps=trigger,
                )
                if changed:
                    decision["sl_price"] = self.venue.quantize_price(req.symbol, sl, "FLOOR" if side == "LONG" else "CEIL")
            decision["qty"] = None  # Size through the locked margin/leverage envelope.
            if guard.config.enable_anti_knife_gate or guard.config.trading_style == "shark-lock-ddn":
                leader = self._bundle.market_leader or {}
                bars = ctx.get("ohlcv_by_tf") or {}
                now_ms = int(time.time() * 1000)
                profiles = {tf: MarketContextSerializer.build_structural_profile(
                    tf, closed_analytics_bars(bars.get(tf) or [], step, now_ms=now_ms),
                ) for tf, step in (("1d", 86_400_000), ("4h", 14_400_000), ("1h", 3_600_000), ("15m", 900_000))}
                micro = ctx.get("microstructure_and_liquidity") or {}
                guard.bind_next_anti_knife_metadata(decision_id, dict(
                    **{f"di_diff_{tf}": profiles[tf].get("di_diff") or 0 for tf in ("1d", "4h", "1h")},
                    btc_15m_bps=leader.get("chg_15m_bps") or 0,
                    btc_4h_live_bps=leader.get("btc_4h_live_ret_bps") or 0,
                    btc_impulse_conflict=bool(leader.get("btc_impulse_conflict")),
                    liq_sweep_reclaim_confirmed=micro.get("liq_sweep_reclaim_confirmed") is True,
                    cvd_value=(micro.get("orderflow") or {}).get("cvd_or_delta") or 0,
                    adx_15m=profiles["15m"].get("adx14") or math.inf,
                    is_hedge_or_lock_step=False,
                ))
        lean = TradeDecision.model_validate(decision)
        if not self.dry_run:
            self._last_order_status_timestamp = self.watcher.latest_vst_status[0]
        executor.bind_next_execution_context(decision_id, venue_profile=self.venue, live_spread_bps=spread)
        order = self.bridge.submit_decision(
            lean, current_price=ref, position_qty=qty, open_positions_count=len(status.get("open_positions") or []),
            open_positions=status.get("open_positions") or [], open_orders=status.get("open_orders") or [],
        )
        accepted = order.status not in ("REJECTED", "UNKNOWN", "FAILED")
        return result(accepted, "ORDER_ACCEPTED" if accepted else "ORDER_NOT_ACCEPTED", order.status, order.error)

    def _mutate(self, data):
        req = PolicyBridgeRequestV1.model_validate(data)
        now = time.monotonic()
        signature = hashlib.sha256(_encode(req.model_dump(mode="json"))).digest()
        while self._results and now - next(iter(self._results.values()))[0] >= 3600:
            self._results.popitem(last=False)
        previous = self._results.get(req.idempotency_key)
        if previous:
            return previous[2:] if previous[1] == signature else (409, {"ok": False, "code": "IDEMPOTENCY_KEY_CONFLICT"})
        while self._mutations and now - self._mutations[0] >= 60:
            self._mutations.popleft()
        if len(self._mutations) >= 6:
            return 429, {"ok": False, "code": "RATE_LIMIT_EXCEEDED"}
        self._mutations.append(now)
        if self.mode != "external-tui":
            return 403, {"ok": False, "code": "DIRECTOR_MODE_REQUIRED"}
        if self._bundle is None or req.snapshot_id != self._bundle.snapshot_id or now - self._published_at > self.snapshot_max_age_sec:
            return 409, {"ok": False, "code": "STALE_SNAPSHOT_ID"}
        try:
            response = self._apply(req)
        except ValidationError as exc:
            fields = [".".join(map(str, error["loc"])) for error in exc.errors(include_input=False)]
            response = {"ok": False, "code": "INVALID_POLICY_OR_INTENT",
                        "missing_fields": fields, "detail": "Correct payload fields: " + ", ".join(fields)}
        except (ValueError, TypeError) as exc:
            response = {"ok": False, "code": "INVALID_POLICY_OR_INTENT", "detail": type(exc).__name__}
        except Exception:
            response = {"ok": False, "code": "DIRECTOR_MUTATION_FAILED"}
        status = 200 if response["ok"] else 422
        self._results[req.idempotency_key] = (now, signature, status, response)
        if len(self._results) > 1000:
            self._results.popitem(last=False)
        if self.event_sink is not None:
            try:
                self.event_sink("DIRECTOR_MUTATION", {"kind": req.kind, "symbol": req.symbol,
                                                     "snapshot_id": req.snapshot_id, **response})
            except OSError:
                # The response cache and order ledger already reflect the mutation.
                pass
        return status, response

    async def _route(self, reader):
        request = (await reader.readline()).decode("ascii").split()
        if len(request) != 3 or request[2] not in ("HTTP/1.0", "HTTP/1.1"):
            raise ValueError("Malformed HTTP request")
        headers = {}
        header_bytes = 0
        while (line := await reader.readline()) != b"\r\n":
            header_bytes += len(line)
            if not line or header_bytes > 8192 or b":" not in line:
                raise ValueError("Malformed HTTP headers")
            key, value = line.decode("ascii").split(":", 1)
            key = key.lower()
            if key in headers:
                raise ValueError("Duplicate HTTP header")
            headers[key] = value.strip()
        if not self._token or not hmac.compare_digest(headers.get("authorization", ""), f"Bearer {self._token}"):
            return 401, {"ok": False, "code": "UNAUTHORIZED"}
        method, path, _ = request
        if (method, path) == ("GET", "/v1/health"):
            return 200, self.health()
        if (method, path) == ("GET", "/v1/snapshot"):
            snapshot = self.snapshot()
            return (200, snapshot) if snapshot is not None else (503, {"ok": False, "code": "SNAPSHOT_NOT_READY"})
        if (method, path) == ("POST", "/v1/policy"):
            size = int(headers.get("content-length", 0))
            if not 0 < size <= MAX_BODY or "transfer-encoding" in headers:
                raise ValueError("Invalid request size")
            raw = await reader.readexactly(size)
            return self._mutate(json.loads(raw))
        return 404, {"ok": False, "code": "NOT_FOUND"}

    async def _handle_connection(self, reader, writer):
        self._connections.add(writer)
        try:
            try:
                status, output = await asyncio.wait_for(self._route(reader), timeout=5)
                body = _encode(output)
            except (ValueError, TypeError, asyncio.IncompleteReadError, asyncio.TimeoutError, OverflowError, RecursionError):
                status, body = 400, b'{"ok":false,"code":"BAD_REQUEST"}'
            writer.write(
                f"HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
                f"Connection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii") + body
            )
            await asyncio.wait_for(writer.drain(), timeout=5)
        except (ConnectionError, OSError, asyncio.TimeoutError):
            pass
        finally:
            self._connections.discard(writer)
            writer.close()
