"""Wave 3 (V4.2) Offline Acceptance Tests: Mainnet WS FLOW_V1, Active Detectors, Derivatives FEAT_V1 & LiqMap V2."""

from __future__ import annotations

import ast
import asyncio
import gzip
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from quantum_edge_core.contracts.optimization import MicrostructureFlowV1
from quantum_edge_core.execution.analytics_enricher import (
    compute_liqmap_orderflow_signals,
    compute_market_analytics,
)
from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats,
    apply_ws_signal_preserving_vst_spread,
    fetch_full_vst_context,
)
from quantum_edge_core.execution.position_protection import evaluate_vpin_passive_guard
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.market_data.external_signal_feeds import (
    PublicSignalFeedClient,
    classify_oi_price_quadrant,
    compute_mad_funding_zscores,
)
from quantum_edge_core.market_data.feeds.bingx import (
    MAX_TOPICS_PER_CONNECTION,
    BingXLiveFeed,
    build_subscription_topics,
    depth_stream_for_symbol,
)
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from quantum_edge_core.market_data.microstructure.calculator import MicrostructureCalculator
from quantum_edge_core.orchestrator.deterministic_orchestrator import compute_btc_liqmap
from tools.liqmap.model import (
    build_heatmap,
    directional_long_share,
    distance_decay_scale_pct,
    liq_price,
    time_decay_weight,
)
from tools.orderflow import detectors


class _FakeBus:
    def __init__(self) -> None:
        self.events: list[object] = []
        self._seq = 0

    def assign_sequence(self, symbol: str, kind: str) -> int:
        self._seq += 1
        return self._seq

    async def publish(self, event: object) -> None:
        self.events.append(event)


class _FakeWS:
    def __init__(self) -> None:
        self.sent_str: list[str] = []

    async def send_str(self, msg: str) -> None:
        self.sent_str.append(msg)


def _make_1h_bars(n: int = 120, base: float = 50_000.0, vol: float = 100.0) -> list[list[float]]:
    ts0 = 1_760_000_000_000
    rows: list[list[float]] = []
    px = base
    rng = np.random.default_rng(42)
    for i in range(n):
        ret = float(rng.normal(0.0005, 0.006))
        o = px
        c = px * math.exp(ret)
        h = max(o, c) * 1.005
        l = min(o, c) * 0.995
        rows.append([float(ts0 + i * 3_600_000), o, h, l, c, vol])
        px = c
    return rows


# ---------------------------------------------------------------------------
# 1. BingX Mainnet WS Protocol, Topic Cap, Trade ID Precision & Isolation
# ---------------------------------------------------------------------------


def test_bingx_ws_subscriptions_gzip_ping_pong_and_trade_invariants() -> None:
    symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "SOLUSDT", "XRPUSDT"]
    assert depth_stream_for_symbol("BTCUSDT") == "BTC-USDT@depth20@200ms"
    assert depth_stream_for_symbol("ETHUSDT") == "ETH-USDT@depth20@200ms"
    assert depth_stream_for_symbol("AAVEUSDT") == "AAVE-USDT@depth20@500ms"

    subs = build_subscription_topics(symbols)
    topics = [m["dataType"] for m in subs]
    assert len(topics) == 28
    assert all("@incrDepth" not in t for t in topics)
    assert "BTC-USDT@depth20@200ms" in topics
    assert "AAVE-USDT@depth20@500ms" in topics
    assert "BTC-USDT@markPrice" in topics
    assert "BTC-USDT@trade" in topics
    assert "BTC-USDT@kline_1m" in topics

    # Hard cap at 200 topics/connection
    many = [f"SYM{i}USDT" for i in range(80)]
    capped = build_subscription_topics(many)
    assert len(capped) == MAX_TOPICS_PER_CONNECTION

    bus = _FakeBus()
    feed = BingXLiveFeed(SimpleNamespace(symbols=symbols), bus)  # type: ignore[arg-type]
    ws = _FakeWS()

    # GZIP Ping -> Pong
    ping_gz = gzip.compress(b"Ping")
    asyncio.run(feed._handle_binary_message(ping_gz, ws))
    assert ws.sent_str == ["Pong"]
    assert feed.pongs_sent == 1

    # GZIP Trade with ID > 2^53 and m=True -> sell / m=False -> buy
    big_tid = "9007199254740993123"
    trade_payload = {
        "code": 0,
        "dataType": "BTC-USDT@trade",
        "data": [
            {"p": "50000.0", "q": "0.5", "m": True, "t": big_tid, "T": 1760000000000},
            {"p": "50001.0", "q": "0.2", "m": False, "t": "9007199254740993124", "T": 1760000001000},
        ],
    }
    asyncio.run(feed._handle_binary_message(gzip.compress(json.dumps(trade_payload).encode()), ws))
    assert len(bus.events) == 2
    assert bus.events[0].side == "sell"  # type: ignore[attr-defined]  # m=True -> aggressive SELL
    assert bus.events[1].side == "buy"   # type: ignore[attr-defined]  # m=False -> aggressive BUY
    assert feed._last_trade_ids["BTCUSDT"] == "9007199254740993124"


def test_signal_vs_execution_spread_isolation_and_rest_reduction() -> None:
    vp_vst = build_venue_profile("BINGX_VST", signal_feed_venue="BINGX_MAINNET")
    assert vp_vst.allow_signal_spread_override is False

    bridge_vst = HubSnapshotBridge(venue_profile=vp_vst, feed_venue_id="BINGX_MAINNET")
    now = time.time()
    bridge_vst.ingest_message(
        "depth.AAVEUSDT",
        {
            "symbol": "AAVEUSDT",
            "bid": 150.00,
            "ask": 150.00525,  # 0.35 bps Mainnet spread
            "last_price": 150.002,
            "bids": [[150.00, 100.0]],
            "asks": [[150.00525, 100.0]],
            "orderflow": {"ofi5_z": 1.4, "cvd_ratio_60s": 0.3, "vpin_pct": 62.0},
        },
        now_ts=now,
    )
    ws_snap = bridge_vst.get_fresh_snapshot("AAVEUSDT", now_ts=now)
    assert ws_snap is not None
    assert ws_snap["spread_override_allowed"] is False

    stats = ApiBudgetStats()
    merged = apply_ws_signal_preserving_vst_spread(
        market_snapshot={"bid": 149.82, "ask": 150.18, "last_price": 150.0, "spread_bps": 24.0},
        ws_snap=ws_snap,
        target_stats=stats,
    )
    assert merged["spread_bps"] == pytest.approx(24.0)
    assert merged["bid"] == pytest.approx(149.82)
    assert merged["ask"] == pytest.approx(150.18)
    assert merged["signal_ws_price"] == pytest.approx(150.002)
    assert stats.ws_updates_applied == 1

    # Same-venue WS-first mode cuts REST calls by >= 5x
    vp_main = build_venue_profile("BINGX_MAINNET")
    assert vp_main.allow_signal_spread_override is True
    bridge_main = HubSnapshotBridge(venue_profile=vp_main, feed_venue_id="BINGX_MAINNET")
    bridge_main.ingest_message(
        "depth.BTCUSDT",
        {
            "symbol": "BTCUSDT",
            "bid": 50000.0,
            "ask": 50002.0,
            "last_price": 50001.0,
            "bids": [[50000.0, 5.0]],
            "asks": [[50002.0, 5.0]],
        },
        now_ts=now,
    )
    rest_calls = {"ob": 0, "tk": 0}
    fake_client = MagicMock()
    fake_client.fetch_order_book.side_effect = lambda *a, **k: (
        rest_calls.__setitem__("ob", rest_calls["ob"] + 1) or {"bids": [[50000.0, 1.0]], "asks": [[50012.0, 1.0]]}
    )
    fake_client.fetch_ticker.side_effect = lambda *a, **k: (
        rest_calls.__setitem__("tk", rest_calls["tk"] + 1) or {"bid": 50000.0, "ask": 50012.0, "last": 50006.0}
    )
    fake_client.fetch_ohlcv.return_value = _make_1h_bars(10)
    fake_client.fetch_funding_rate.return_value = {"fundingRate": 0.0001}
    fake_client.fetch_open_interest.return_value = {"openInterestAmount": 1000.0}
    fake_client.sandbox = True
    fake_client.urls = {"api": {"swap": "https://open-api-vst.bingx.com"}}
    ws_stats = ApiBudgetStats()
    no_ws_stats = ApiBudgetStats()
    shared_status = {"free_margin": 10000.0, "equity": 10000.0, "open_positions": [], "open_orders": [], "provider_gets": 0}
    from quantum_edge_core.execution.bingx_vst_adapter import OhlcvRamTtlCache
    shared_cache = OhlcvRamTtlCache()
    # Warm cache once so we isolate orderbook/ticker REST savings across 5 polling cycles
    for _ in range(5):
        fetch_full_vst_context(
            fake_client, "BTCUSDT", timeframes=("1h",), include_analytics=False,
            market_bridge=bridge_main, shared_vst_status=shared_status, ohlcv_cache=shared_cache, api_stats=ws_stats,
        )
    ws_rest = rest_calls["ob"] + rest_calls["tk"]
    for _ in range(5):
        fetch_full_vst_context(
            fake_client, "BTCUSDT", timeframes=("1h",), include_analytics=False,
            market_bridge=None, shared_vst_status=shared_status, ohlcv_cache=shared_cache, api_stats=no_ws_stats,
        )
    no_ws_rest = rest_calls["ob"] + rest_calls["tk"]
    assert ws_rest == 0
    assert no_ws_rest >= 10
    assert ws_stats.ws_updates_applied >= 5


# ---------------------------------------------------------------------------
# 2. Five Orthogonal Microstructure Series & MicrostructureFlowV1
# ---------------------------------------------------------------------------


def test_mlofi_spoof_cancel_imbw_cvd_vpin_hawkes_and_flow_v1_wire() -> None:
    calc = MicrostructureCalculator(adv_7d_usd=500_000.0, hawkes_beta=0.20, hawkes_branching=0.65)
    ts0 = 10_000_000_000

    # Baseline book
    base_bids = [[100.0 - i * 0.1, 10.0] for i in range(20)]
    base_asks = [[100.1 + i * 0.1, 10.0] for i in range(20)]
    calc.update_book("BTCUSDT", base_bids, base_asks, ts0)

    # Spoofing: add +50 on bid L1 at +0.5s, then remove -50 on bid L1 at +1.0s -> net MLOFI == 0.0
    spoof_bids = [[100.0, 60.0]] + base_bids[1:]
    m_add = calc.update_book("BTCUSDT", spoof_bids, base_asks, ts0 + 500_000_000)
    assert m_add["ofi5_raw"] == pytest.approx(50.0)
    m_rm = calc.update_book("BTCUSDT", base_bids, base_asks, ts0 + 1_000_000_000)
    assert m_rm["ofi5_raw"] == pytest.approx(0.0, abs=1e-9)

    # Distance-weighted USD imbalance bounded in [-1, 1] and decays with distance
    near_heavy = [[100.0, 100.0]] + [[95.0 - i, 1.0] for i in range(19)]
    far_heavy = [[100.0, 1.0]] + [[95.0 - i, 100.0] for i in range(19)]
    imb_near = calc.compute_weighted_usd_imbalance(near_heavy, base_asks)
    imb_far = calc.compute_weighted_usd_imbalance(far_heavy, base_asks)
    assert -1.0 <= imb_near <= 1.0 and -1.0 <= imb_far <= 1.0
    assert imb_near > imb_far

    # Rolling USD CVD > 100 ticks (no truncation) + VPIN buckets + Hawkes burst spike
    t_ns = ts0 + 2_000_000_000
    for k in range(150):
        calc.update_trade(t_ns + k * 20_000_000, 100.0, 50.0, "buy")  # $5k each = $750k total
    last_ns = t_ns + 149 * 20_000_000
    snap = calc.snapshot_v2("BTCUSDT", base_bids, base_asks, last_ns, 0.1)
    assert snap["cvd_source"] == "mainnet_trade_tape"
    assert snap["cvd_usd_5m"] == pytest.approx(750_000.0)
    assert 0.0 <= snap["vpin"] <= 1.0
    assert 0.0 <= snap["vpin_pct"] <= 100.0
    assert snap["hawkes_ratio"] > 1.5
    # Smooth Hawkes decay after 15s silence
    assert calc.current_hawkes_ratio(last_ns / 1e9 + 15.0) < snap["hawkes_ratio"]

    # VPIN >= 85% passive guard hook
    g_lo = evaluate_vpin_passive_guard(45.0, base_post_only_offset_bps=2.0)
    g_hi = evaluate_vpin_passive_guard(90.0, base_post_only_offset_bps=2.0)
    assert g_lo["high_toxicity"] is False and g_lo["block_passive_averaging"] is False
    assert g_hi["high_toxicity"] is True and g_hi["block_passive_averaging"] is True
    assert g_hi["post_only_offset_bps"] > g_lo["post_only_offset_bps"]

    flow = calc.to_flow_v1("BTCUSDT", base_bids, base_asks, last_ns, 0.1)
    assert isinstance(flow, MicrostructureFlowV1)
    line = flow.to_compact_prompt_line()
    assert line.startswith("FLOW_V1|BTCUSDT|ofi5=")
    assert "|imbW=" in line and "|cvd5m=" in line and "|vpin=" in line and "|hawk=" in line and "|abs=" in line


# ---------------------------------------------------------------------------
# 3. Zero Dead Detectors, O(N) Liquidity Grab & BUG-02 Sweep-Reclaim Wiring
# ---------------------------------------------------------------------------


def test_zero_dead_detectors_speed_and_bug02_sweep_reclaim() -> None:
    # Verify every public detector function in tools/orderflow/detectors.py is imported in analytics_enricher.py
    det_tree = ast.parse(Path("tools/orderflow/detectors.py").read_text())
    pub_funcs = {
        n.name for n in det_tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
    }
    enr_src = Path("src/quantum_edge_core/execution/analytics_enricher.py").read_text()
    missing = [fn for fn in sorted(pub_funcs) if fn not in enr_src]
    assert not missing, f"Unused detector functions in detectors.py: {missing}"

    # Multi-snapshot absorption on persistent wall >= 60s
    ev_abs = [
        {"type": "trade", "timestamp": 1000, "price": 100.0, "amount": 250.0, "side": "sell"},
    ]
    assert detectors.detect_absorption(ev_abs, tick_size=0.01, wall_age_sec=30.0) == []
    hits = detectors.detect_absorption(ev_abs, tick_size=0.01, wall_age_sec=75.0, atr_5m_abs=1.0)
    assert hits and hits[0]["absorption_score"] >= 0.5 and hits[0]["absorption_side"] == "BID"

    # detect_liquidity_grab() speed on 2,000 events (< 50 ms)
    rng = np.random.default_rng(7)
    events = [
        {
            "type": "trade",
            "timestamp": i * 250,
            "price": 100.0 + float(np.sin(i * 0.2) * 0.6 + rng.normal(0.0, 0.05)),
            "amount": 1.0,
            "side": "buy" if i % 2 == 0 else "sell",
        }
        for i in range(2000)
    ]
    t0 = time.perf_counter()
    grabs = detectors.detect_liquidity_grab(events, threshold_pct=0.35, window_seconds=5.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"detect_liquidity_grab took {elapsed_ms:.2f} ms (expected < 50 ms)"
    assert isinstance(grabs, list)

    # Multi-snapshot book history triggers detect_icebergs & detect_spoofing
    books = [
        {"type": "book", "timestamp": 0, "bids": [[100.0, 1.0], [99.0, 1.0], [98.0, 1.0]], "asks": [[101.0, 1.0], [102.0, 1.0]]},
        {"type": "book", "timestamp": 500, "bids": [[100.0, 50.0], [99.0, 1.0], [98.0, 1.0]], "asks": [[101.0, 1.0], [102.0, 1.0]]},
        {"type": "book", "timestamp": 1500, "bids": [[100.0, 1.0], [99.0, 1.0], [98.0, 1.0]], "asks": [[101.0, 1.0], [102.0, 1.0]]},
    ]
    spoofs = detectors.detect_spoofing(books, large_mult=4.0, max_seconds=5.0, tick_size=0.01)
    assert len(spoofs) >= 1 and spoofs[0]["side"] == "BUY_SPOOF"

    # BUG-02: sweep_reclaim_signal populates micro["liq_sweep_reclaim_confirmed"] = True
    liq = {
        "last_price": 100.0,
        "zones": [
            {"price": 99.0, "intensity": 0.4, "dist_pct": -1.0, "side": "LONG_LIQ"},
            {"price": 101.0, "intensity": 0.8, "dist_pct": 1.0, "side": "SHORT_LIQ"},
        ],
        "recent_sweeps_3h": {"swept_long_intensity": 0.65, "swept_short_intensity": 0.05},
    }
    sig = compute_liqmap_orderflow_signals(
        liq,
        {"orderflow": {"absorption_score": 0.72, "cvd_ratio_60s": 0.25}},
        {"oi_delta_1h_pct": -1.2},
    )
    assert sig["sweep_reclaim_signal"] == "BULL_SQUEEZE_SETUP"
    assert sig["liq_sweep_reclaim_confirmed"] is True


# ---------------------------------------------------------------------------
# 4. Derivatives Feeds, 4-Quadrant OI-Price & 30d MAD Funding Z-Score
# ---------------------------------------------------------------------------


def test_derivatives_adapters_4quadrant_and_mad_funding_z() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "account-ratio" in str(request.url):
            return httpx.Response(200, json={"result": {"list": [{"buyRatio": "0.62", "sellRatio": "0.38", "timestamp": "1760000000000"}]}})
        if "liquidation-orders" in str(request.url):
            return httpx.Response(200, json={"data": [{"details": [{"side": "sell", "posSide": "long", "bkPx": "49800", "sz": "2", "ts": "1760000000000"}]}]})
        return httpx.Response(404)

    with PublicSignalFeedClient(transport=httpx.MockTransport(_handler)) as cli:
        ar = cli.fetch_account_ratio("BTCUSDT")
        assert ar is not None and ar["buy_ratio"] == pytest.approx(0.62)
        liqs = cli.fetch_public_liquidations("BTC-USDT")
        assert len(liqs) == 1 and liqs[0]["price"] == pytest.approx(49800.0)
        # Opt-in BingX probe disabled by default
        probe = cli.probe_bingx_derivatives("BTCUSDT", enable_bingx_probe=False)
        assert probe["status"] == "DISABLED"

    assert classify_oi_price_quadrant(1.2, 2.5) == "LONG_BUILD"
    assert classify_oi_price_quadrant(1.2, -2.5) == "SHORT_COVER"
    assert classify_oi_price_quadrant(-1.2, 2.5) == "SHORT_BUILD"
    assert classify_oi_price_quadrant(-1.2, -2.5) == "LONG_CAP"

    hist = {
        "BTCUSDT": [0.0001 + 0.00002 * math.sin(i) for i in range(60)],
        "AAVEUSDT": [0.0001 + 0.00002 * math.cos(i) for i in range(60)],
    }
    zf, zrel = compute_mad_funding_zscores(hist, {"BTCUSDT": 0.0005, "AAVEUSDT": 0.0001})
    assert zf["BTCUSDT"] > 5.0
    assert zrel["BTCUSDT"] > zrel["AAVEUSDT"]


# ---------------------------------------------------------------------------
# 5. LiqMap V2 (BUG-06) & BTC PAVA Lookup
# ---------------------------------------------------------------------------


def test_liqmap_v2_time_decay_clv_atr_distance_mmr_and_btc_pava() -> None:
    # 24h exponential time-decay
    assert time_decay_weight(0.0) == pytest.approx(1.0)
    assert time_decay_weight(6.0) == pytest.approx(0.8409, abs=0.001)
    assert time_decay_weight(24.0) == pytest.approx(0.5000, abs=1e-6)
    assert time_decay_weight(48.0) == pytest.approx(0.2500, abs=1e-6)
    assert time_decay_weight(96.0) == pytest.approx(0.0625, abs=1e-6)

    # AAVEUSDT volatility-normalized distance decay at 4.0% with ATR_1d = 6.5% -> ~0.388
    lam_aave = distance_decay_scale_pct(6.5)
    assert lam_aave == pytest.approx(4.225, abs=1e-6)
    w_4pct = math.exp(-4.0 / lam_aave)
    assert w_4pct == pytest.approx(0.388, abs=0.005) and w_4pct > 0.35

    # Directional CLV + funding skew clipped to [0.20, 0.80]
    p_bull = directional_long_share(100.0, 105.0, 99.0, 104.8, funding_z=2.0)
    p_bear = directional_long_share(105.0, 106.0, 99.0, 99.1, funding_z=-2.0)
    assert 0.50 < p_bull <= 0.80
    assert 0.20 <= p_bear < 0.50

    # Per-symbol tier1_mmr produces distinct liquidation prices via VenueProfile
    lp_btc = liq_price(100.0, 50, "long", symbol="BTCUSDT")  # mmr=0.004
    lp_sui = liq_price(100.0, 50, "long", symbol="SUIUSDT")  # mmr=0.010
    assert lp_btc != lp_sui
    assert lp_sui > lp_btc

    # Heatmap metadata carries LiqMap V2 invariants
    bars = _make_1h_bars(100, base=150.0, vol=500.0)
    hm = build_heatmap(bars, symbol="AAVEUSDT", atr_1d_pct=6.5, funding_z=0.5)
    assert hm["meta"]["model_version"] == "LIQMAP_V2"
    assert hm["meta"]["tier1_mmr"] == pytest.approx(0.005)
    assert hm["meta"]["dist_decay_scale_pct"] == pytest.approx(4.225)

    # compute_btc_liqmap passes real calibrated_confidence from _load_liq_confidence()
    btc_bars = _make_1h_bars(120, base=50_000.0, vol=1000.0)
    now_ms = btc_bars[-1][0] + 4_000_000.0
    btc_lm = compute_btc_liqmap(btc_bars, now_ms=now_ms, current_price=btc_bars[-1][4])
    zones = [z for z in (btc_lm.get("up"), btc_lm.get("dn")) if z is not None]
    assert len(zones) >= 1
    assert any(z.get("calibrated_confidence") is not None for z in zones)

    # Full analytics enricher emits 4-quadrant & liq_sweep_reclaim_confirmed
    res = compute_market_analytics(
        "AAVEUSDT",
        {"1h": bars, "15m": bars},
        {"bids": [[149.9, 100.0]], "asks": [[150.1, 100.0]], "timestamp": int(now_ms)},
        {"open_interest": 10000.0, "oi_history": [[bars[-3][0], 9800.0], [bars[-1][0], 10000.0]], "funding_z": 0.4},
    )
    assert res["market_features"]["oi_price_quadrant"] in ("LONG_BUILD", "SHORT_COVER", "SHORT_BUILD", "LONG_CAP", "NEUTRAL")
    assert "liq_sweep_reclaim_confirmed" in res["market_features"]
