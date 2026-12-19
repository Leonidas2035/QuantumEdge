"""Offline Acceptance-Gate Tests for Wave 1: V4.1-A Critical Bug Sweep (DR v2).

Covers BUG-03, BUG-04, BUG-05, BUG-09, BUG-10, BUG-13, BUG-16, and VenueProfile
startup contract reconciliation strictly offline (REAL_TRADING=false, 0 network calls).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from quantum_edge_core.evaluation.alpha_attribution import AlphaAttributionEngine
from quantum_edge_core.execution.analytics_enricher import (
    compute_causal_vbp_poc_swings,
    compute_market_analytics,
    compute_structural_levels,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import (
    build_venue_profile,
    reconcile_specs_with_exchange_contracts,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    LocalForecastProvider,
    PreFetchCoordinator,
    _resolve_atr_15m_bps,
)
from quantum_edge_ml.forecasting.volatility_gjr import StabilizedGJRGARCH
from quantum_edge_ml.model_router.deterministic_risk_context import build_deterministic_risk_brief


def _make_closed_bars(
    n: int,
    *,
    step_ms: int,
    base_price: float = 100.0,
    drift: float = 0.0,
    vol_frac: float = 0.002,
    seed: int = 42,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    now_ms = int(time.time() * 1000)
    # Anchor end strictly in the past so every bar is closed
    end_ms = now_ms - step_ms * 2
    start_ms = end_ms - step_ms * n
    px = float(base_price)
    bars: list[dict[str, float]] = []
    for i in range(n):
        ts = start_ms + i * step_ms
        ret = drift + float(rng.normal(0.0, vol_frac))
        o = px
        c = max(1e-4, o * math.exp(ret))
        h = max(o, c) * (1.0 + abs(vol_frac) * 0.6)
        l = min(o, c) * (1.0 - abs(vol_frac) * 0.6)
        bars.append({"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": 100.0 + i})
        px = c
    return bars


def test_bug05_and_bug03_btc_leader_reuse_1m_vwap_dedup_and_full_range_vbp() -> None:
    """BUG-05: market_leader populated when BTCUSDT is in symbols with 0 extra BTC REST calls.
    BUG-03: 1m bars populate real VWAP, compute_structural_levels called once/symbol,
    is_sandbox respects venue_profile, and VBP distributes volume across [low, high].
    """
    bars_1m = _make_closed_bars(60, step_ms=60_000, base_price=50_000.0, vol_frac=0.0005, seed=1)
    bars_15m = _make_closed_bars(100, step_ms=900_000, base_price=50_000.0, drift=-0.0008, vol_frac=0.0015, seed=2)
    bars_1h = _make_closed_bars(80, step_ms=3_600_000, base_price=50_000.0, drift=-0.001, vol_frac=0.002, seed=3)

    class _FakeClient:
        def __init__(self) -> None:
            self.ohlcv_calls: list[tuple[str, str]] = []

        def fetch_ohlcv(self, sym: str, timeframe: str = "15m", limit: int = 100):
            self.ohlcv_calls.append((sym, timeframe))
            src = bars_1m if timeframe == "1m" else (bars_1h if timeframe == "1h" else bars_15m)
            return [[b["ts"], b["open"], b["high"], b["low"], b["close"], b["volume"]] for b in src[-limit:]]

        def fetch_ticker(self, sym: str):
            return {"last": bars_15m[-1]["close"], "bid": bars_15m[-1]["close"] - 1.0, "ask": bars_15m[-1]["close"] + 1.0, "timestamp": int(time.time() * 1000)}

        def fetch_order_book(self, sym: str, limit: int = 50):
            px = bars_15m[-1]["close"]
            return {"bids": [[px - 1.0, 5.0]], "asks": [[px + 1.0, 5.0]]}

    client = _FakeClient()
    fake_status = {"sandbox": True, "open_positions": [], "open_orders": [], "balance_vst": {"free": 10000.0, "equity": 10000.0}}
    mainnet_profile = build_venue_profile("BINGX_MAINNET")

    class _FakeContextModel:
        def __init__(self, sym: str, ohlcv: dict[str, Any], micro: dict[str, Any]) -> None:
            self._d = {
                "market_snapshot": {"symbol": sym, "last_price": bars_15m[-1]["close"], "spread_bps": 2.0},
                "ohlcv_by_tf": ohlcv,
                "derivatives": {"funding_rate": 0.0001, "open_interest": 1000.0},
                "microstructure_and_liquidity": micro,
            }

        def model_dump(self, mode: str = "json") -> dict[str, Any]:
            return dict(self._d)

    sl_call_count = {"n": 0}
    orig_csl = compute_structural_levels

    def _counting_csl(*args, **kwargs):
        sl_call_count["n"] += 1
        return orig_csl(*args, **kwargs)

    seen_tfs: list[tuple[str, ...]] = []

    def _fake_fetch_ctx(_client, sym, _rc, tfs, *_a, **_kw):
        seen_tfs.append(tuple(tfs))
        ohlcv = {"1m": bars_1m, "15m": bars_15m, "1h": bars_1h, "5m": bars_15m, "4h": bars_1h, "1d": bars_1h}
        micro = compute_market_analytics(
            sym, ohlcv, {"bids": [[49999.0, 5.0]], "asks": [[50001.0, 5.0]]},
            {"funding_rate": 0.0001}, ticker={"spread_bps": 2.0},
            enable_composite_signal=False, is_sandbox=mainnet_profile.is_sandbox,
        )
        return _FakeContextModel(sym, ohlcv, micro)

    coord = PreFetchCoordinator(
        client,
        symbols=("BTCUSDT", "BNBUSDT"),
        include_btc_leader=True,
        venue_profile=mainnet_profile,
    )
    with patch("quantum_edge_core.orchestrator.deterministic_orchestrator.fetch_vst_status", return_value=fake_status), \
         patch("quantum_edge_core.orchestrator.deterministic_orchestrator.fetch_full_vst_context", side_effect=_fake_fetch_ctx), \
         patch("quantum_edge_core.execution.analytics_enricher.compute_structural_levels", side_effect=_counting_csl), \
         patch("quantum_edge_core.orchestrator.deterministic_orchestrator.compute_structural_levels", side_effect=_counting_csl), \
         patch("quantum_edge_core.orchestrator.deterministic_orchestrator._fetch_btc_leader_pulse", side_effect=AssertionError("Must NOT make extra BTC REST call")):
        bundle = asyncio.run(coord.fetch_all(include_analytics=True))

    # BUG-05: market_leader populated from already-fetched BTCUSDT bars (0 extra REST calls)
    assert bundle.market_leader is not None
    assert bundle.market_leader["symbol"] == "BTCUSDT"
    assert bundle.market_leader["btc_4h_regime"] in ("UP", "RANGE", "DOWN")
    assert bundle.market_leader.get("chg_15m_bps") is not None
    assert bundle.market_leader.get("chg_4h_bps") is not None

    # BUG-03: "1m" requested -> real VWAP populated (no NA), compute_structural_levels called ONCE per symbol (2 total, not 4!)
    assert all("1m" in tfs for tfs in seen_tfs)
    assert sl_call_count["n"] == 2, f"Expected 1 compute_structural_levels call per symbol (2), got {sl_call_count['n']}"
    btc_sl = bundle.contexts_by_symbol["BTCUSDT"]["structural_levels"]
    assert btc_sl["vwap_metrics"]["vwap_d"] is not None
    assert btc_sl["atr_15m_bps"] is not None and btc_sl["atr_15m_bps"] > 0

    # BUG-04: composite_signal omitted when enable_composite_signal=False, and _resolve_atr_15m_bps uses real structural ATR (not 40.0)
    btc_micro = bundle.contexts_by_symbol["BTCUSDT"]["microstructure_and_liquidity"]
    assert "composite_signal" not in btc_micro
    resolved_atr = _resolve_atr_15m_bps(bundle.contexts_by_symbol["BTCUSDT"], bars_15m[-1]["close"])
    assert abs(resolved_atr - btc_sl["atr_15m_bps"]) < 1e-6
    assert abs(resolved_atr - 40.0) > 1.0

    # BUG-03 full-range VBP: wide bar spanning [90, 110] spreads volume across multiple bins (val < poc < vah)
    wide_bars = [
        {"ts": int(time.time() * 1000) - (30 - i) * 900_000, "open": 95.0, "high": 110.0, "low": 90.0, "close": 100.0, "volume": 100.0}
        for i in range(25)
    ]
    vbp = compute_causal_vbp_poc_swings(wide_bars, [])
    assert vbp["val"] is not None and vbp["vah"] is not None and vbp["vah"] > vbp["val"] + 10.0


def test_bug10_gjr_garch_quiet_regime_accuracy_and_unified_vol_z() -> None:
    """BUG-10: Quiet 12-25 bps/bar return series yields <15% error and |vol_z| < 1.5."""
    gjr = StabilizedGJRGARCH()
    errs: list[float] = []
    zscores: list[float] = []
    for idx, sigma_bar in enumerate((0.0012, 0.0018, 0.0025)):
        rng = np.random.default_rng(42 + idx)
        log_rets = rng.normal(0.0, sigma_bar, size=240)
        fc = gjr.forecast(log_rets, horizon_bars=3)
        true_3bar_bps = float(np.std(log_rets[-96:], ddof=0)) * math.sqrt(3) * 10_000.0
        rel_err = abs(fc.sigma_h_bps - true_3bar_bps) / true_3bar_bps
        errs.append(rel_err)
        zscores.append(abs(fc.vol_zscore))
        assert rel_err < 0.15, f"GJR quiet error {rel_err:.3f} >= 15% at {sigma_bar*10000:.0f}bps (pred={fc.sigma_h_bps}, true={true_3bar_bps:.2f})"
        assert abs(fc.vol_zscore) < 1.5, f"GJR quiet |vol_z|={fc.vol_zscore} >= 1.5 at {sigma_bar*10000:.0f}bps"
    assert max(errs) < 0.15 and max(zscores) < 1.5


def test_bug09_hmm_15m_and_1h_strictly_isolated() -> None:
    """BUG-09: LocalForecastProvider NEVER overwrites pipe.hmm_15m with hmm_1h (0.0 L1-shift on 15m posteriors)."""
    from types import SimpleNamespace

    bars_15m = _make_closed_bars(160, step_ms=900_000, base_price=500.0, drift=-0.0025, vol_frac=0.0015, seed=7)
    bars_1h = _make_closed_bars(120, step_ms=3_600_000, base_price=500.0, drift=-0.005, vol_frac=0.003, seed=8)
    provider = LocalForecastProvider(refit_interval_sec=3600.0)
    bundle_stub = SimpleNamespace(
        contexts_by_symbol={
            "BNBUSDT": {
                "ohlcv_by_tf": {"15m": bars_15m, "1h": bars_1h},
                "market_snapshot": {"last_price": bars_15m[-1]["close"]},
            }
        }
    )
    res1 = provider.build_forecasts(bundle_stub)  # type: ignore[arg-type]
    assert "BNBUSDT" in res1
    _, pipe = provider._pipelines["BNBUSDT"]
    assert pipe.hmm_15m is not None
    assert pipe.hmm_1h is not None
    assert pipe.hmm_15m is not pipe.hmm_1h
    assert pipe.hmm is pipe.hmm_15m

    df_15m = provider._bars_to_ohlcv_df(bars_15m)
    hmm_x_15m, _ = pipe.build_causal_features(df_15m)
    post_before = pipe.hmm_15m.filter_causal(hmm_x_15m)
    # Run a second forecast cycle (cache hit) -> hmm_15m posteriors must have 0.0 L1-shift
    provider.build_forecasts(bundle_stub)  # type: ignore[arg-type]
    post_after = pipe.hmm_15m.filter_causal(hmm_x_15m)
    l1_shift = float(np.max(np.abs(post_after - post_before)))
    assert l1_shift == 0.0, f"Expected 0.0 L1-shift on hmm_15m, got {l1_shift}"


def test_bug13_asymmetric_maker_taker_costs_and_cycle1_bnb_benchmark() -> None:
    """BUG-13: Cycle #1 BNBUSDT SHORT LIMIT (442.6/444.8/439.2, 22 bps spread) -> net_r_multiple ~1.045, PASS."""
    brief = build_deterministic_risk_brief(
        symbol="BNBUSDT",
        side="SHORT",
        entry_price=442.6,
        sl_price=444.8,
        tp_price=439.2,
        leverage=10,
        venue_id="BINGX_VST",
        equity_usdt=10_000.0,
        order_type="LIMIT",
        maker_tp_exit=True,
        slippage_bps=2.0,
        funding_cost_bps=0.0,
        observed_spread_bps=22.0,
        sized_margin_vst=134.5,
        sized_qty=3.03886,
    )
    assert brief["win_cost_bps"] == pytest.approx(4.0, abs=1e-4)
    assert brief["lose_cost_bps"] == pytest.approx(20.0, abs=1e-4)
    assert 1.04 <= brief["net_r_multiple"] <= 1.05, brief
    assert brief["positive_ev_after_costs"] is True
    assert brief["equity_usdt"] == 10_000.0
    assert brief["isolated_margin_usdt"] == pytest.approx(134.5, abs=1e-4)
    assert brief["recommended_qty"] == pytest.approx(3.03886, abs=1e-5)

    # MARKET entry incurs taker + half-spread + slippage on entry as well
    brief_mkt = build_deterministic_risk_brief(
        symbol="BNBUSDT",
        side="SHORT",
        entry_price=442.6,
        sl_price=444.8,
        tp_price=439.2,
        leverage=10,
        venue_id="BINGX_VST",
        order_type="MARKET",
        maker_tp_exit=False,
        slippage_bps=2.0,
        observed_spread_bps=22.0,
    )
    assert brief_mkt["lose_cost_bps"] == pytest.approx(36.0, abs=1e-4)
    assert brief_mkt["net_r_multiple"] < brief["net_r_multiple"]


def test_bug16_watcher_zero_reconcile_errors_alpha_attribution_and_venue_reconcile(tmp_path: Path) -> None:
    """BUG-16: 0 watcher reconcile_errors/AttributeError on sparse fills & missing order_ledger;
    AlphaAttributionEngine preserves net_pnl_vst == outcome_pnl_vst (no double cost deduction);
    reconcile_specs_with_exchange_contracts updates AAVEUSDT tick/MMR while keeping allow_signal_spread_override=False.
    """
    # 1) Watcher reconcile_all_pending_fills with sparse fills + stalled income + order_ledger=None -> 0 errors
    ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(ledger)
    client = PaperExchangeClient()
    guard = LeanRiskGuard(RiskConfig())
    executor = LeanExecutor(client, ledger, guard)
    bridge = HarnessBridge(executor, tmp_path / "trades.jsonl")

    class _DummyUsageLedger:
        def update_decision_outcome(self, *a, **kw):
            pass

    watcher = PositionProtectionWatcher(
        client,
        bridge,
        allowed_symbols=("BNBUSDT",),
        dry_run=False,
        lock_ledger=lock_ledger,
        order_ledger=None,  # Deliberately None to verify no AttributeError!
        usage_ledger=_DummyUsageLedger(),
    )
    # Simulate stalled income pagination + sparse/None fills
    with patch("quantum_edge_core.execution.position_protection.fetch_vst_trade_fills", return_value=[None, {"bad": "row"}]), \
         patch("quantum_edge_core.execution.position_protection.fetch_vst_income_history", return_value=[{"time": 1000, "incomeType": "FUNDING_FEE"}] * 200):
        res = asyncio.run(watcher.reconcile_all_pending_fills(symbols=["BNBUSDT"], since_ms=1000))
    assert "BNBUSDT" in res
    assert watcher.reconcile_errors == 0

    # 2) AlphaAttributionEngine.load_from_runtime(): outcome_pnl_vst is already net -> NO double fee/funding/slippage deduction
    db_path = tmp_path / "usage.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE decision_audits (decision_id TEXT, decision_json TEXT, execution_json TEXT, "
            "outcome_pnl_vst REAL, outcome_mfe_bps REAL, outcome_mae_bps REAL)"
        )
        dec_json = json.dumps({
            "symbol": "BNBUSDT",
            "action": "LONG",
            "entry_price": 440.0,
            "exit_price": 444.0,
            "notional_vst": 2000.0,
            "fees_vst": 1.60,
            "funding_vst": 0.40,
            "slippage_bps": 2.0,
            "ts_utc": datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc).isoformat(),
        })
        conn.execute(
            "INSERT INTO decision_audits VALUES (?, ?, ?, ?, ?, ?)",
            ("dec-001", dec_json, "{}", 15.25, 45.0, -8.0),
        )
        conn.commit()

    trades, _holds = AlphaAttributionEngine.load_from_runtime(db_path, None, None)
    assert len(trades) == 1
    assert trades[0].net_pnl_vst == pytest.approx(15.25, abs=1e-6)
    summary = AlphaAttributionEngine().evaluate(trades)
    assert summary.net_pnl_vst == pytest.approx(15.25, abs=1e-6)

    # 3) VenueProfile startup contract precision & MMR reconciliation
    vp = build_venue_profile("BINGX_VST", signal_feed_venue="BINGX_MAINNET")
    assert vp.allow_signal_spread_override is False
    aave_before = vp.get_spec("AAVEUSDT")
    assert aave_before.tick_size == Decimal("0.01") and aave_before.typical_spread_bps == 26.0
    vp2, diffs = reconcile_specs_with_exchange_contracts(
        vp,
        [{"symbol": "AAVE-USDT", "pricePrecision": 3, "quantityPrecision": 2, "maxLeverage": 50, "maintMarginRate": 0.006}],
    )
    assert len(diffs) == 1 and diffs[0]["symbol"] == "AAVEUSDT"
    aave_after = vp2.get_spec("AAVEUSDT")
    assert aave_after.tick_size == Decimal("0.001")
    assert aave_after.tier1_mmr == pytest.approx(0.006)
    assert aave_after.typical_spread_bps == 26.0  # Spread NEVER overridden
    assert vp2.allow_signal_spread_override is False
