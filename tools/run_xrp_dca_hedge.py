"""Standalone XRP DynDCA session with VST and network-free simulation modes."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import logging
import math
import re
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quantum_edge_core.dyn_dca_bot.core.config import DynDCAConfig
from quantum_edge_core.dyn_dca_bot.execution.order_router import OrderRouter
from quantum_edge_core.dyn_dca_bot.main import (
    FLATTEN_RETRY_BACKOFF_SEC,
    DynDCAService,
    MarketTick,
    compute_transient_backoff_sec,
    is_transient_network_error,
)
from quantum_edge_core.execution.bingx_vst_adapter import (
    BingXRestRateLimiter, OhlcvRamTtlCache, OiRamHistoryBuffer, create_bingx_vst_client,
    extract_instrument_specs, fetch_full_vst_context, fetch_vst_status, is_vst_sandbox_client,
    to_ccxt_swap_symbol,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.ops.local_post_trade_reporter import LocalPostTradeReporter
from quantum_edge_core.orchestrator.regime_director import RegimeDirectiveV1, RegimeDirector
from quantum_edge_core.strategies.xrp_dca_hedge_engine import XrpDcaHedgePlanner
from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport
from quantum_edge_ml.model_router.usage_ledger import UsageLedger


class ReplayVenue:
    """In-memory venue used only by the deterministic dry-run."""

    def __init__(self, leverage: int) -> None:
        self.leverage = leverage
        self.positions = {}
        self.orders = {}
        self.mark = 1.0

    def create_order(self, *, symbol, type, side, amount, price, params):
        direction = params["positionSide"]
        current = self.positions.get(direction)
        fill_price = price if price is not None else self.mark
        is_reduce = params.get(
            "reduceOnly",
            (side == "sell" and direction == "LONG") or (side == "buy" and direction == "SHORT"),
        )
        if is_reduce:
            if current is None or current["contracts"] < amount:
                raise ValueError("Invalid simulated reduce-only quantity")
            current["contracts"] -= amount
            if current["contracts"] <= 0:
                del self.positions[direction]
        else:
            old_qty = current["contracts"] if current else 0
            cost = current["entry_price"] * old_qty if current else 0
            qty = old_qty + amount
            self.positions[direction] = dict(symbol="XRPUSDT", positionSide=direction, contracts=qty,
                leverage=self.leverage, entry_price=(cost + amount * fill_price) / qty)
        order_id = str(len(self.orders) + 1)
        self.orders[order_id] = dict(id=order_id, status="closed", filled=amount, average=fill_price)
        return self.orders[order_id]

    def fetch_order(self, order_id, symbol):
        return self.orders[order_id]

    def tick_at(self, price: float) -> MarketTick:
        self.mark = price
        positions = []
        for side, row in self.positions.items():
            sign = 1 if side == "LONG" else -1
            positions.append(dict(row, mark_price=price,
                                  unrealized_pnl=sign * row["contracts"] * (price - row["entry_price"])))
        bid, ask = round(price - .0001, 4), round(price + .0001, 4)
        bars = [dict(open=price, high=price, low=price, close=price, volume=10) for _ in range(129)]
        return MarketTick(price, bid, ask, positions, book={"bids": [[bid, 30]], "asks": [[ask, 10]]},
                          bars_1m=bars, bars_5m=bars)


def parse_rate_limit_backoff_sec(exc: BaseException, *, now_ts: float | None = None) -> float | None:
    """Detect BingX 100410 / HTTP 429 rate-limit exceptions and return clamped backoff seconds (15..300, default 60)."""
    msg = str(exc or "")
    cls_name = type(exc).__name__.lower()
    low = msg.lower()
    is_rl = (
        "100410" in msg
        or "rate limit" in low
        or "ratelimit" in cls_name
        or "too many requests" in low
        or "429" in msg
    )
    if not is_rl:
        return None
    wait_sec = 60.0
    m_sec = re.search(r"\bin\s+(\d+(?:\.\d+)?)\s*s(?:ec|econds?)?\b", low)
    if m_sec:
        wait_sec = float(m_sec.group(1))
    else:
        m_ms = re.search(r"(\d{13})", msg)
        if m_ms:
            now_s = time.time() if now_ts is None else float(now_ts)
            target_s = float(m_ms.group(1)) / 1000.0
            if target_s > now_s:
                wait_sec = target_s - now_s
        else:
            m_after = re.search(r"retry[^0-9]{0,12}(\d+(?:\.\d+)?)", low)
            if m_after:
                val = float(m_after.group(1))
                if val < 10_000:
                    wait_sec = val
    return min(300.0, max(15.0, float(wait_sec)))


class VstMarketSource:
    def __init__(
        self,
        client,
        config: DynDCAConfig,
        *,
        ohlcv_1m_ttl_sec: float = 20.0,
        ohlcv_5m_ttl_sec: float = 60.0,
        btc_15m_ttl_sec: float = 30.0,
    ):
        self.client, self.config = client, config
        self.symbol = to_ccxt_swap_symbol(config.symbol)
        self.limiter = BingXRestRateLimiter()
        self.ohlcv = OhlcvRamTtlCache(
            ttl_by_tf={"1m": float(ohlcv_1m_ttl_sec), "5m": float(ohlcv_5m_ttl_sec), "15m": 60.0}
        )
        self.oi = OiRamHistoryBuffer()
        self._btc_15m_ttl_sec = float(btc_15m_ttl_sec)
        self._btc_15m_cached_at: float = -math.inf
        self._btc_15m_bps_cached: float = 0.0
        self._btc_4h_cached_at: float = -math.inf
        self._btc_4h_bps_cached: float = 0.0

    def snapshot(self) -> MarketTick:
        status = fetch_vst_status(self.client, fallback_symbols=(self.config.symbol,),
                                  rate_limiter=self.limiter)
        # A strict order read prevents the adapter's degraded fallback from appearing empty.
        orders = [_normalize_vst_order(order) for order in
                  self.limiter.call_with_rate_limit(self.client.fetch_open_orders)]
        status["open_orders"] = orders
        tfs = ("1m", "5m", "15m") if self.config.enable_v3_regime_mirror else ("1m", "5m")
        ctx = fetch_full_vst_context(self.client, self.config.symbol, timeframes=tfs,
            ohlcv_limit=160, include_analytics=False, shared_vst_status=status, rate_limiter=self.limiter,
            ohlcv_cache=self.ohlcv, oi_buffer=self.oi)
        trades = self.limiter.call_with_rate_limit(self.client.fetch_trades, self.symbol, limit=100)
        now_mono = time.monotonic()
        if (now_mono - self._btc_15m_cached_at) >= self._btc_15m_ttl_sec:
            btc = self.limiter.call_with_rate_limit(
                self.client.fetch_ohlcv, to_ccxt_swap_symbol("BTCUSDT"), timeframe="15m", limit=2)
            self._btc_15m_bps_cached = (btc[-1][4] / btc[-2][4] - 1) * 10000 if len(btc) >= 2 else 0.0
            self._btc_15m_cached_at = now_mono
        if self.config.enable_v3_regime_mirror and (now_mono - self._btc_4h_cached_at) >= 60.0:
            btc1h = self.limiter.call_with_rate_limit(
                self.client.fetch_ohlcv, to_ccxt_swap_symbol("BTCUSDT"), timeframe="1h", limit=5)
            self._btc_4h_bps_cached = (btc1h[-1][4] / btc1h[0][4] - 1) * 10000 if len(btc1h) >= 5 else 0.0
            self._btc_4h_cached_at = now_mono
        btc_bps = self._btc_15m_bps_cached
        now_ms = time.time() * 1000
        bars = {tf: [bar for bar in ctx.ohlcv_by_tf.get(tf, []) if bar["ts"] + interval <= now_ms]
                for tf, interval in (("1m", 60000), ("5m", 300000), ("15m", 900000))}
        snap = ctx.market_snapshot
        book = ctx.orderbook
        if not book.get("bids") or not book.get("asks"):
            raise ValueError("XRP order book is empty")
        oi = [value for ts, value in ctx.derivatives.get("oi_history", []) if now_ms - 180000 <= ts <= now_ms]
        return MarketTick(snap.last_price, book["bids"][0][0], book["asks"][0][0],
            status["open_positions"], orders, book, bars["1m"], bars["5m"], trades, oi,
            float(ctx.derivatives.get("funding_rate") or 0), btc_bps,
            ctx.account_state.get("free_margin_vst"),
            bars_15m=bars["15m"], btc_4h_bps=self._btc_4h_bps_cached)


def _normalize_vst_order(raw: dict) -> dict:
    order = dict(raw)
    info = order.get("info") if isinstance(order.get("info"), dict) else {}
    order["symbol"] = str(order["symbol"]).split(":")[0].replace("/", "")
    order["positionSide"] = order.get("positionSide") or info.get("positionSide")
    order["rawType"] = (
        order.get("rawType")
        or info.get("type")
        or info.get("rawType")
        or order.get("type")
    )
    if order.get("stopPrice") is None and info.get("stopPrice") is not None:
        try:
            order["stopPrice"] = float(info["stopPrice"])
        except (TypeError, ValueError):
            pass
    if order.get("triggerPrice") is None and info.get("triggerPrice") is not None:
        try:
            order["triggerPrice"] = float(info["triggerPrice"])
        except (TypeError, ValueError):
            pass
    if order.get("reduceOnly") is None:
        order["reduceOnly"] = info.get("reduceOnly")
    if isinstance(order.get("reduceOnly"), str):
        order["reduceOnly"] = order["reduceOnly"].lower() == "true"
    # VST reports working order leverage as strings such as "50X".
    leverage = order.get("leverage") or info.get("leverage")
    try:
        value = float(str(leverage).strip().lower().removesuffix("x"))
    except (TypeError, ValueError):
        value = 0.0
    order["leverage"] = value if math.isfinite(value) and value >= 1 else None
    return order


class MockDirectorTransport:
    async def generate(self, request):
        return SimpleNamespace(text=RegimeDirectiveV1(regime="ALLOW_BOTH_DCA", max_dca_levels=4,
            grid_spacing_mult=1.0, rationale="Deterministic offline directive").model_dump_json())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone XRP DCA and opposing hedge session")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live-vst", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("config/dca.yaml"))
    parser.add_argument("--state-dir", type=Path, default=Path("runtime"))
    parser.add_argument("--symbol", choices=["XRPUSDT"])
    parser.add_argument("--capital-budget-vst", type=float)
    parser.add_argument("--leverage", type=int)
    parser.add_argument("--base-margin-vst", type=float)
    parser.add_argument("--target-net-tp-vst", type=float)
    parser.add_argument("--director-interval-sec", type=float, default=900)
    parser.add_argument("--transport", choices=["codex-direct", "mock"])
    parser.add_argument("--codex-reasoning-effort", choices=["low", "medium", "high"], default="high")
    parser.add_argument("--local-reporter-url")
    parser.add_argument("--duration-minutes", type=float, default=15)
    parser.add_argument("--tick-interval-sec", type=float, default=2)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--sync-gdrive", action="store_true")
    parser.add_argument("--v3-mirror", action="store_true", help="Enable XRPUSDT DynDCA v3 Regime-Mirrored Grid")
    parser.add_argument("--v3-preset", default="P4_baseline",
                        choices=["P4_baseline", "V31_SoftStop_SL320", "V31_WideTP_TP160_SL360", "V31_SoftDerisk_50pct", "V31_CompactCap_2Lvl"])
    parser.add_argument("--pair-budget-vst", type=float, default=1000.0)
    parser.add_argument("--max-pair-drawdown-vst", type=float, default=300.0)
    parser.add_argument("--reserve-ledger-path", type=Path)
    parser.add_argument("--weekend-only", action="store_true", help="Opt-in CME weekend-only trading (Fri 21:00 -> Sun 21:00 UTC)")
    parser.add_argument("--weekend-flatten-lead-min", type=int, default=15, help="Pre-Monday flatten lead time in minutes before Sun 21:00 UTC")
    parser.add_argument("--flatten-limit-sec", type=float, default=20.0, help="Seconds to work passive top-of-book reduceOnly LIMIT close before MARKET fallback (0 = immediate MARKET)")
    parser.add_argument("--keep-positions-on-exit", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _rle_actions(actions) -> list[str]:
    """Run-length encode consecutive identical actions (e.g. V3_ACTIVE_CYCLE_RESTING (x32))."""
    items = list(actions)
    if not items:
        return []
    out: list[str] = []
    cur = str(items[0])
    count = 1
    for a in items[1:]:
        s = str(a)
        if s == cur:
            count += 1
        else:
            out.append(f"- {cur} (x{count})" if count > 1 else f"- {cur}")
            cur = s
            count = 1
    out.append(f"- {cur} (x{count})" if count > 1 else f"- {cur}")
    return out


def render_session_report(service: DynDCAService, config: DynDCAConfig, *, network: bool) -> str:
    """Render clean institutional markdown session report with exact flatten PnL & RLE actions."""
    state = service.planner.state
    closed_net = float(service.closed_cycle_pnl)
    flatten_net = float(getattr(service, "exit_flatten_pnl_vst", 0.0))
    total_session_net = closed_net + flatten_net
    fees_vst = float(getattr(service, "total_fees_vst", 0.0))
    reserve_bal = float(service.reserve_ledger.reserve_balance_vst) if getattr(service, "reserve_ledger", None) else 0.0
    orphans = int(getattr(service, "orphan_orders_swept", 0))
    recons = int(getattr(service, "reconciliations_count", 0))
    net_recov = int(getattr(service, "network_error_recoveries", 0))
    lines = [
        "# XRP DynDCA session",
        "",
        f"- **Preset:** `{config.v3_preset_name}`",
        f"- **Mode:** `{'VST' if network else 'dry-run'}`",
        f"- **Pair Budget Cap:** `{config.pair_margin_cap_vst:.2f} VST`",
        f"- **Closed-Cycle Net VST:** `{closed_net:+.4f}`",
        f"- **Exit-Flatten Net VST:** `{flatten_net:+.4f}`",
        f"- **Total Session Net VST:** `{total_session_net:+.4f}`",
        f"- **Total Fees VST:** `{fees_vst:.4f}`",
        f"- **Reserve Ledger Balance VST:** `{reserve_bal:.4f}`",
        f"- **Orphan Orders Swept:** `{orphans}`",
        f"- **Reconciliations:** `{recons}`",
        f"- **Network Error Recoveries:** `{net_recov}`",
        f"- **Crisis Handover Active:** `{bool(state.crisis_frozen)}`",
        f"- **Weekend-Only Mode:** `{bool(getattr(config, 'weekend_only', False))}` (lead `{int(getattr(config, 'weekend_flatten_lead_min', 15))}m`)",
        f"- **Live Emergency Hedge Enabled:** `{bool(config.live_emergency_hedge_enabled)}`",
        f"- **Open Basket Levels:** `{state.dca_levels_filled}` | **Hedge Active:** `{state.hedge_active}` | **Pending Order:** `{bool(state.pending)}`",
        "",
        "## Actions (Run-Length Encoded)",
        "",
        *_rle_actions(service.actions),
        "",
    ]
    return "\n".join(lines)


def build_service(config, path, venue, director, *, reporter=None, tick_size=.0001, amount_step=1.0, reserve_ledger_path=None, flatten_limit_sec: float = 0.0):
    planner = XrpDcaHedgePlanner(path / "xrp_dca_hedge_state.sqlite3", config=config)
    fsm = OrderThesisFSMStore(path / "orders.sqlite3")
    guard = LeanRiskGuard(RiskConfig.for_qe_isolated_50x(symbols=(config.symbol,),
        max_margin_vst=config.pair_margin_cap_vst, max_leverage=config.leverage,
        max_open_positions=5 if config.capital_budget_vst > config.pair_margin_cap_vst else 2,
        max_notional_per_pair_vst=50_000.0))
    executor = LeanExecutor(venue, OrderLedger(path / "orders.sqlite3"), guard, order_fsm=fsm,
        allow_hedge=True, no_llm_loss_close=True, allow_same_side_dca=True, max_dca_levels=4,
        capital_budget_vst=config.capital_budget_vst)
    bridge = HarnessBridge(executor, path / "trades.jsonl")
    watcher = PositionProtectionWatcher(venue, bridge, allowed_symbols=(config.symbol,),
        strict_prefix=True, order_fsm=fsm, allow_hedge=True, enable_breakeven_sl=False,
        enable_missing_sl_repair=False)
    return DynDCAService(planner, OrderRouter(bridge), director, watcher,
                         reporter=reporter, tick_size=tick_size, amount_step=amount_step,
                         reserve_ledger_path=reserve_ledger_path, run_dir=path,
                         flatten_limit_sec=flatten_limit_sec)


async def run_resilient_tick_loop(
    service: DynDCAService,
    config: DynDCAConfig,
    snapshot,
    *,
    stop: asyncio.Event,
    deadline: float,
    tick_interval_sec: float,
    network: bool,
    max_ticks: int | None = None,
    backoff_sleep_fn=None,
) -> None:
    """Resilient XRP DynDCA live polling loop surviving ccxt.NetworkError / timeouts with bounded backoff & reconciliation."""
    log = logging.getLogger(__name__)
    loop = asyncio.get_running_loop()
    first = True
    last_action = None
    last_heartbeat_ts = -math.inf
    transient_streak = 0
    ticks_done = 0

    async def _sleep_cancellable(delay_s: float) -> None:
        rem = max(0.0, deadline - loop.time())
        eff = min(float(delay_s), rem)
        if eff <= 0.0:
            return
        if backoff_sleep_fn is not None:
            await backoff_sleep_fn(eff)
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=eff)
        except TimeoutError:
            pass

    while not stop.is_set() and loop.time() < deadline:
        if max_ticks is not None and ticks_done >= max_ticks:
            break
        try:
            tick = await asyncio.to_thread(snapshot)
            if stop.is_set():
                break
            recovered_from_error = transient_streak > 0
            if first:
                print(
                    f"[START] XRPUSDT mode={'VST' if network else 'DRY_RUN'} preset={config.v3_preset_name} "
                    f"spread_bps={tick.spread_bps:.2f} budget_vst={config.capital_budget_vst}",
                    flush=True,
                )
                if config.enable_v3_regime_mirror or recovered_from_error:
                    await service.reconcile_on_startup_and_tick(tick, startup=True)
                first = False
                transient_streak = 0
            elif recovered_from_error:
                log.warning(
                    "XRP DynDCA recovered after %d transient network error(s); reconciling exchange state.",
                    transient_streak,
                )
                await service.reconcile_on_startup_and_tick(tick, startup=False)
                transient_streak = 0
            action = await service.step(tick)
            ticks_done += 1
        except Exception as exc:
            backoff_s = parse_rate_limit_backoff_sec(exc)
            if backoff_s is not None:
                print(f"[XRP] RATE_LIMIT_BACKOFF code=100410 sleep={int(round(backoff_s))}s", flush=True)
                await _sleep_cancellable(backoff_s)
                continue
            if is_transient_network_error(exc):
                transient_streak += 1
                service.network_error_recoveries += 1
                delay_s = compute_transient_backoff_sec(transient_streak)
                log.warning(
                    "[XRP] TRANSIENT_NETWORK_ERROR attempt=%d backoff=%.1fs recoveries=%d err=%s: %s",
                    transient_streak,
                    delay_s,
                    service.network_error_recoveries,
                    type(exc).__name__,
                    exc,
                )
                await _sleep_cancellable(delay_s)
                continue
            raise

        now_mono = loop.time()
        if action != last_action or (now_mono - last_heartbeat_ts) >= 60.0:
            feats = getattr(service, "last_features", None) or {}
            hurst_val = float(feats.get("hurst", 0.5))
            ofi_val = float(feats.get("ofi", 0.0))
            st = service.planner.state
            if st.basket_side and st.basket_qty > 0:
                pos_tag = f"{st.basket_side}:L{st.dca_levels_filled}:q={st.basket_qty:.1f}"
                if st.hedge_active:
                    pos_tag += f"+HEDGE({st.hedge_side})"
            else:
                pos_tag = "FLAT"
            tp_tag = f"{st.resting_tp_order['price']:.4f}" if st.resting_tp_order and st.resting_tp_order.get("price") else "NONE"
            upnl_val = sum(
                float(p.get("unrealized_pnl") or 0.0)
                for p in tick.positions
                if p.get("symbol") == config.symbol and float(p.get("contracts") or 0.0) > 0
            )
            if config.enable_v3_regime_mirror:
                sl_tag = f"{st.v3_sl_price:.4f}" if st.v3_sl_price and st.v3_sl_price > 0 else "NONE"
                cd_rem = max(0, int(st.sl_cooldown_until_ts - time.time()))
                print(
                    f"[XRP] mode=V3_MIRROR action={action} px={tick.price:.4f} spread_bps={tick.spread_bps:.2f} "
                    f"regime={service.last_v3_regime} btc_4h={tick.btc_4h_bps:+.1f}bps "
                    f"step_bps={service.last_v3_step_bps:.1f} pos={pos_tag} "
                    f"grid_ords={len(st.resting_grid_orders)} tp={tp_tag} sl={sl_tag} "
                    f"cooldown_rem={cd_rem}s uPnL={upnl_val:+.2f}",
                    flush=True,
                )
            else:
                print(
                    f"[XRP] action={action} px={tick.price:.4f} spread_bps={tick.spread_bps:.2f} "
                    f"hurst={hurst_val:.3f} (max={config.hurst_entry_max:.2f}) ofi={ofi_val:+.2f} "
                    f"pos={pos_tag} grid_ords={len(st.resting_grid_orders)} tp={tp_tag} uPnL={upnl_val:+.2f}",
                    flush=True,
                )
            last_action = action
            last_heartbeat_ts = now_mono
        if max_ticks is not None and ticks_done >= max_ticks:
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=min(tick_interval_sec, max(0.0, deadline - loop.time())))
        except TimeoutError:
            pass


async def run(args, path: Path) -> None:
    config = DynDCAConfig.load(args.config)
    overrides = {key: getattr(args, key) for key in
        ("symbol", "capital_budget_vst", "leverage", "base_margin_vst", "target_net_tp_vst")
        if getattr(args, key) is not None}
    if getattr(args, "v3_mirror", False):
        overrides["enable_v3_regime_mirror"] = True
    if getattr(args, "pair_budget_vst", None) is not None and getattr(args, "capital_budget_vst", None) is None:
        overrides["capital_budget_vst"] = float(args.pair_budget_vst)
    if getattr(args, "max_pair_drawdown_vst", None) is not None:
        overrides["max_pair_drawdown_vst"] = float(args.max_pair_drawdown_vst)
    if getattr(args, "weekend_only", False):
        overrides["weekend_only"] = True
    if getattr(args, "weekend_flatten_lead_min", None) is not None:
        overrides["weekend_flatten_lead_min"] = int(args.weekend_flatten_lead_min)
    config = replace(config, **overrides)
    if getattr(args, "v3_preset", None):
        config = config.with_v3_preset(args.v3_preset)
    network = args.live_vst
    transport_name = args.transport or ("codex-direct" if network else "mock")
    if not network and (transport_name != "mock" or args.local_reporter_url):
        raise ValueError("Dry run uses the offline mock transport and skips HTTP reporting")
    if any(not math.isfinite(value) or value <= 0 for value in
           (args.duration_minutes, args.tick_interval_sec, args.director_interval_sec)):
        raise ValueError("Session duration and intervals must be positive and finite")
    tick_size, amount_step = .0001, 1.0
    if network:
        venue = create_bingx_vst_client()
        if not is_vst_sandbox_client(venue):
            raise RuntimeError("BingX client is not a verified VST sandbox")
        markets = await asyncio.to_thread(venue.load_markets)
        if float(markets[to_ccxt_swap_symbol(config.symbol)]["contractSize"]) != 1:
            raise ValueError("Unsupported XRP contract size")
        tick, step = extract_instrument_specs(venue)[config.symbol]
        tick_size, amount_step = float(tick), float(step)
        snapshot = VstMarketSource(venue, config).snapshot
    else:
        venue = ReplayVenue(config.leverage)
        snapshot = lambda: venue.tick_at(1.0)
    ledger = UsageLedger(path / "usage.sqlite3")
    transport = (CodexDirectCliTransport(ledger, reasoning_effort_override=args.codex_reasoning_effort)
                 if transport_name == "codex-direct" else MockDirectorTransport())
    director = RegimeDirector(transport, interval_sec=args.director_interval_sec)
    reporter = LocalPostTradeReporter(args.local_reporter_url) if args.local_reporter_url else None
    service = build_service(config, path, venue, director, reporter=reporter,
                            tick_size=tick_size, amount_step=amount_step,
                            reserve_ledger_path=getattr(args, "reserve_ledger_path", None),
                            flatten_limit_sec=float(getattr(args, "flatten_limit_sec", 20.0) or 0.0))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    deadline = loop.time() + 60 * args.duration_minutes
    try:
        await run_resilient_tick_loop(
            service,
            config,
            snapshot,
            stop=stop,
            deadline=deadline,
            tick_interval_sec=args.tick_interval_sec,
            network=network,
        )
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
        if not getattr(args, "keep_positions_on_exit", True):
            exit_tick = None
            for att in range(1, 6):
                try:
                    exit_tick = await asyncio.to_thread(snapshot)
                    break
                except Exception as exc:
                    if is_transient_network_error(exc) and att < 5:
                        service.network_error_recoveries += 1
                        delay_s = float(FLATTEN_RETRY_BACKOFF_SEC[min(att - 1, len(FLATTEN_RETRY_BACKOFF_SEC) - 1)])
                        logging.getLogger(__name__).warning(
                            "Exit flatten snapshot transient error (attempt=%d/5, backoff=%.1fs): %s", att, delay_s, exc
                        )
                        await asyncio.sleep(delay_s)
                        continue
                    logging.getLogger(__name__).warning("Clean flatten snapshot failed: %s", exc)
                    break
            if exit_tick is not None:
                try:
                    await service.close_all_and_flatten(exit_tick)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Clean flatten on exit failed: %s", exc)
        await director.close()
        if transport_name == "codex-direct":
            await transport.close()
        if reporter:
            await reporter.close()
        report = args.report_out or (Path("runtime/xrp_dca_session.md") if network or args.sync_gdrive else None)
        if report:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(render_session_report(service, config, network=network), encoding="utf-8")
        service.planner.close()
        service.fsm.close()
        ledger.close()
        if args.sync_gdrive:
            proc = await asyncio.create_subprocess_exec("bash", "tools/sync_report_to_gdrive.sh", str(report))
            if await proc.wait():
                raise RuntimeError("Google Drive report sync failed")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    import structlog
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.INFO))
    try:
        if args.live_vst:
            path = args.state_dir
            path.mkdir(parents=True, exist_ok=True)
            with (path / "xrp_dca.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                asyncio.run(run(args, path))
        else:
            with TemporaryDirectory(prefix="qe-xrp-dry-run-") as temp:
                asyncio.run(run(args, Path(temp)))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"XRP DynDCA: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
