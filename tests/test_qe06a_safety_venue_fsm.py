"""Offline unit & property-based tests for Roadmap v2.0 Phase 1 (QE-06A):
VenueProfile 50x isolated liquidation math, PositionProtectionWatcher synthetic liq,
protective-order immutability (entry_only=True), OrderThesisFSMStore + ThesisMemoryStore sync,
MarketHub symbol sync & cross-venue barrier, and P0/P1 token cleanup.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from hypothesis import given, settings, strategies as st
import pytest

from quantum_edge_core.contracts.optimization import TradeDecisionV2
from quantum_edge_core.execution import (
    ALLOWED_FSM_TRANSITIONS,
    HarnessBridge,
    LeanExecutor,
    LeanRiskGuard,
    OrderLedger,
    OrderThesisFSMStore,
    OrderThesisState,
    PaperExchangeClient,
    PositionProtectionWatcher,
    RiskConfig,
    build_venue_profile,
    cancel_vst_open_orders,
    fetch_full_vst_context,
)
from quantum_edge_core.market_data.config import DEFAULT_QE_HUB_SYMBOLS, HubConfig
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ThesisMemoryStore,
)
from quantum_edge_core.orchestrator.prompts import build_p0_static_prefix
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
import tools.qe_harness_cli as qe_harness_cli
import tools.run_vst_session as run_vst_session


def test_venue_profile_isolated_liquidation_all_leverages_5x_to_50x() -> None:
    vst = build_venue_profile("BINGX_VST")
    mainnet = build_venue_profile("BINGX_MAINNET")

    assert vst.is_sandbox is True
    assert mainnet.is_sandbox is False
    assert vst.limit_order_ttl_sec == 1200.0
    assert vst.maker_fee_bps == 2.0
    assert vst.taker_fee_bps == 5.0
    assert vst.closing_fee_rate == pytest.approx(0.0005)

    expected_mmr = {
        "BTCUSDT": 0.004,
        "BNBUSDT": 0.005,
        "LINKUSDT": 0.005,
        "SUIUSDT": 0.010,
    }
    sample_entries = {
        "BTCUSDT": 95000.0,
        "BNBUSDT": 620.0,
        "LINKUSDT": 15.2,
        "SUIUSDT": 3.15,
    }
    for sym, mmr in expected_mmr.items():
        spec = vst.get_spec(sym)
        assert spec.max_leverage == 50
        assert spec.tier1_mmr == pytest.approx(mmr)
        assert vst.get_spec(sym).typical_spread_bps > mainnet.get_spec(sym).typical_spread_bps

        entry = sample_entries[sym]
        for lev in range(1, 51):
            for side in ("LONG", "SHORT"):
                liq_px, init_dist_pct, guard_pct = vst.calc_isolated_liquidation(
                    sym, side, entry, lev
                )
                assert liq_px >= 0.0
                if lev >= 2 or side == "SHORT":
                    assert liq_px > 0.0
                if side == "LONG":
                    assert liq_px < entry
                else:
                    assert liq_px > entry
                assert 0.25 <= guard_pct < init_dist_pct, (
                    f"{sym} {side} {lev}x violated 0.25 <= {guard_pct} < {init_dist_pct}"
                )

    assert vst.quantize_price("BNBUSDT", 620.1234, "LONG_SL") == pytest.approx(620.13)
    assert vst.quantize_price("BNBUSDT", 620.1299, "SHORT_SL") == pytest.approx(620.12)
    assert vst.quantize_qty("LINKUSDT", 12.89) == pytest.approx(12.8)
    assert vst.should_prefer_limit("LINKUSDT") is True
    assert mainnet.should_prefer_limit("LINKUSDT") is False


def test_position_protection_computes_synthetic_liq_when_exchange_returns_null_at_50x(
    tmp_path: Path,
) -> None:
    class _NullLiqVstClient(PaperExchangeClient):
        _qe_sandbox_verified = True

        def __init__(self, mark_price: float) -> None:
            super().__init__()
            self.mark_price = mark_price

        def fetch_positions(self) -> list[dict[str, Any]]:
            return [
                {
                    "symbol": "BNB/USDT:USDT",
                    "side": "short",
                    "contracts": 10.0,
                    "entryPrice": 600.0,
                    "markPrice": self.mark_price,
                    "leverage": 50,
                    "liquidationPrice": None,  # BingX VST null liquidationPrice
                    "info": {"positionSide": "SHORT"},
                }
            ]

        def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
            _ = symbol
            return [
                {
                    "id": "sl-bnb-1",
                    "clientOrderId": "qe-sl-bnb-1",
                    "symbol": "BNB/USDT:USDT",
                    "type": "stop_market",
                    "reduceOnly": True,
                    "stopPrice": 607.50,
                    "info": {"type": "STOP_MARKET", "positionSide": "SHORT", "reduceOnly": True},
                }
            ]

    vst = build_venue_profile("BINGX_VST")
    est_liq, init_dist, guard_pct = vst.calc_isolated_liquidation("BNBUSDT", "SHORT", 600.0, 50)
    assert init_dist == pytest.approx(1.442068, abs=0.05)
    assert guard_pct == pytest.approx(0.5047, abs=0.03)

    # 1. Fresh 50x SHORT position at entry (mark=600.0, dist ~ 1.44% > adaptive_guard ~ 0.51%) -> NO false close!
    fresh_client = _NullLiqVstClient(mark_price=600.0)
    ledger = OrderLedger(tmp_path / "null_liq.sqlite3")
    bridge1 = HarnessBridge(
        LeanExecutor(fresh_client, ledger, LeanRiskGuard(RiskConfig.for_qe_isolated_50x())),
        tmp_path / "j1.jsonl",
    )
    watcher_fresh = PositionProtectionWatcher(
        fresh_client,
        bridge1,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        venue_profile=vst,
        dry_run=False,
    )
    assert watcher_fresh.limit_order_ttl_sec == 1200.0
    assert run_vst_session.build_parser().parse_args([]).limit_order_ttl_min == 20.0

    res_fresh = asyncio.run(watcher_fresh.check_once())
    assert not any("EMERGENCY_CLOSE" in a for a in res_fresh["actions"])
    assert fresh_client.submitted_orders == []

    # 2. Mark moves within 0.40% of synthetic est_liq (< adaptive_guard ~ 0.51%) -> EMERGENCY_CLOSE_SHORT!
    near_liq_mark = round(est_liq / (1.0 + 0.0040), 2)
    danger_client = _NullLiqVstClient(mark_price=near_liq_mark)
    bridge2 = HarnessBridge(
        LeanExecutor(danger_client, ledger, LeanRiskGuard(RiskConfig.for_qe_isolated_50x())),
        tmp_path / "j2.jsonl",
    )
    watcher_danger = PositionProtectionWatcher(
        danger_client,
        bridge2,
        allowed_symbols=("BNBUSDT", "LINKUSDT", "SUIUSDT"),
        venue_profile=vst,
        dry_run=False,
    )
    res_danger = asyncio.run(watcher_danger.check_once())
    assert "EMERGENCY_CLOSE_SHORT:BNBUSDT" in res_danger["actions"]
    assert len(danger_client.submitted_orders) == 1
    submitted = danger_client.submitted_orders[0]
    assert "reduceOnly" not in submitted["params"]
    assert submitted["params"]["positionSide"] == "SHORT"
    assert submitted["params"]["hedged"] is True
    assert submitted["side"] == "buy"
    assert bridge2.executor.last_is_reduce_only is True


def test_cancel_vst_open_orders_entry_only_preserves_protective_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("REAL_TRADING", "false")

    def _make_orders() -> list[dict[str, Any]]:
        return [
            {
                "id": "entry-lim-1",
                "symbol": "BNB/USDT:USDT",
                "type": "limit",
                "side": "buy",
                "price": 615.0,
                "amount": 1.0,
                "reduceOnly": False,
                "info": {"type": "LIMIT", "positionSide": "LONG", "reduceOnly": False},
            },
            {
                "id": "prot-sl-1",
                "symbol": "BNB/USDT:USDT",
                "type": "market",
                "side": "sell",
                "reduceOnly": True,
                "info": {"type": "STOP_MARKET", "positionSide": "LONG", "reduceOnly": True},
            },
            {
                "id": "prot-tp-1",
                "symbol": "BNB/USDT:USDT",
                "type": "market",
                "side": "sell",
                "reduceOnly": True,
                "info": {"type": "TAKE_PROFIT_MARKET", "positionSide": "LONG", "reduceOnly": True},
            },
        ]

    mock_client = MagicMock()
    mock_client._qe_sandbox_verified = True
    mock_client.fetch_open_orders.return_value = _make_orders()
    cancelled_log: list[str] = []
    mock_client.cancel_order.side_effect = lambda oid, sym: (
        cancelled_log.append(oid) or {"id": oid, "status": "canceled"}
    )

    # Default entry_only=True cancels ONLY entry-lim-1 and preserves SL + TP
    res_entry = cancel_vst_open_orders(mock_client, "BNBUSDT")
    assert res_entry["entry_only"] is True
    assert res_entry["cancelled_order_ids"] == ["entry-lim-1"]
    assert sorted(res_entry["skipped_protective_order_ids"]) == ["prot-sl-1", "prot-tp-1"]
    assert cancelled_log == ["entry-lim-1"]

    # Explicit entry_only=False cancels all 3
    cancelled_log.clear()
    mock_client.fetch_open_orders.return_value = _make_orders()
    res_all = cancel_vst_open_orders(mock_client, "BNBUSDT", entry_only=False)
    assert res_all["entry_only"] is False
    assert sorted(res_all["cancelled_order_ids"]) == ["entry-lim-1", "prot-sl-1", "prot-tp-1"]
    assert len(cancelled_log) == 3

    # CLI flag verification (--include-protective toggles entry_only)
    j_path = tmp_path / "cli_cancel.jsonl"
    rc1 = qe_harness_cli.main(
        ["cancel-open-orders", "--symbol", "BNBUSDT", "--dry-run", "--journal-path", str(j_path)]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out.strip())
    assert out1["entry_only"] is True

    rc2 = qe_harness_cli.main(
        [
            "cancel-open-orders",
            "--symbol",
            "BNBUSDT",
            "--dry-run",
            "--include-protective",
            "--journal-path",
            str(j_path),
        ]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out.strip())
    assert out2["entry_only"] is False


@settings(max_examples=80, deadline=None)
@given(
    src_state=st.sampled_from(list(OrderThesisState)),
    dst_state=st.sampled_from(list(OrderThesisState)),
)
def _check_fsm_pair(src_state: OrderThesisState, dst_state: OrderThesisState) -> None:
    fsm = OrderThesisFSMStore(":memory:")
    try:
        sym = "LINKUSDT"
        if src_state != OrderThesisState.FLAT:
            if src_state in ALLOWED_FSM_TRANSITIONS[OrderThesisState.FLAT]:
                fsm.transition(sym, src_state, reason="seed")
            else:
                fsm.transition(sym, OrderThesisState.RECONCILING, reason="seed_rec")
                fsm.transition(sym, src_state, reason="seed_target")
        assert fsm.get_state(sym) == src_state

        if dst_state in ALLOWED_FSM_TRANSITIONS[src_state]:
            rec = fsm.transition(sym, dst_state, reason="prop_legal")
            assert rec["state"] == dst_state.value
        else:
            with pytest.raises(ValueError, match="Illegal FSM transition"):
                fsm.transition(sym, dst_state, reason="prop_illegal")
    finally:
        fsm.close()


def test_order_thesis_fsm_hypothesis_legal_and_illegal_transitions_and_reconciliation(
    tmp_path: Path,
) -> None:
    # 1. Run Hypothesis property check across all state pairs
    _check_fsm_pair()

    # 2. Verify SQLite WAL pragmas, explicit FLAT -> CLOSING rejection, single-active-thesis, TTL, and ThesisMemory sync
    db_file = tmp_path / "lean_orders_fsm.sqlite3"
    thesis_db = tmp_path / "thesis_fsm.sqlite3"
    fsm = OrderThesisFSMStore(db_file)
    t_store = ThesisMemoryStore(thesis_db)
    try:
        jm = fsm._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        sync = fsm._conn.execute("PRAGMA synchronous;").fetchone()[0]
        ts = fsm._conn.execute("PRAGMA temp_store;").fetchone()[0]
        assert str(jm).lower() == "wal"
        assert int(sync) == 1
        assert int(ts) == 2

        with pytest.raises(ValueError, match="Illegal FSM transition"):
            fsm.transition("BNBUSDT", OrderThesisState.CLOSING)

        t0 = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
        fsm.open_thesis(
            symbol="SUIUSDT",
            thesis_id="th-sui-1",
            direction="LONG",
            initial_state=OrderThesisState.PENDING_LIMIT,
            entry_order_id="lim-sui-1",
            ttl_sec=1200.0,
            now_utc=t0,
        )
        # Single-active-thesis per symbol guard
        with pytest.raises(ValueError, match="SINGLE_ACTIVE_THESIS_VIOLATION"):
            fsm.open_thesis(
                symbol="SUIUSDT",
                thesis_id="th-sui-2",
                direction="SHORT",
                initial_state=OrderThesisState.PENDING_LIMIT,
                now_utc=t0 + timedelta(minutes=2),
            )

        # Seed corresponding ACTIVE thesis in ThesisMemoryStore
        dec = TradeDecisionV2(
            regime_read="SUI 15m pullback into demand",
            primary_edge="Passive LIMIT before SHORT_LIQ magnet",
            counter_thesis="BTC dump invalidates bounce",
            invalidation_price=3.05,
            action="OPEN_LONG",
            symbol="SUIUSDT",
            confidence=0.72,
            order_type="LIMIT",
            entry_price=3.10,
            sl_price=3.04,
            tp_price=3.22,
            margin_vst=500.0,
            leverage=20,
        )
        t_store.upsert_from_decision(decision_id="th-sui-1", decision=dec, snapshot_id="s-1")
        assert "th-sui-1|SUIUSDT|LONG|ACTIVE" in t_store.render_append_only_block()

        # Not expired at +10 min; expired at +21 min
        assert fsm.list_expired_pending_limits(t0 + timedelta(minutes=10)) == []
        expired = fsm.list_expired_pending_limits(t0 + timedelta(minutes=21))
        assert len(expired) == 1 and expired[0]["symbol"] == "SUIUSDT"

        # Exchange reconciliation: SUI pending limit vanished & no position -> FLAT + expire ThesisMemoryStore!
        events = fsm.reconcile_with_exchange(
            open_positions=[
                {"symbol": "BNBUSDT", "contracts": 2.0, "positionSide": "LONG"}
            ],
            open_orders=[
                {"symbol": "BNBUSDT", "type": "stop_market", "rawType": "STOP_MARKET", "reduceOnly": True}
            ],
            allowed_symbols=["BNBUSDT", "LINKUSDT", "SUIUSDT"],
            now_utc=t0 + timedelta(minutes=21),
        )
        sui_ev = next(e for e in events if e["symbol"] == "SUIUSDT")
        bnb_ev = next(e for e in events if e["symbol"] == "BNBUSDT")
        assert sui_ev["from_state"] == "PENDING_LIMIT"
        assert sui_ev["to_state"] == "FLAT"
        assert sui_ev["expired_thesis"] is True
        assert bnb_ev["to_state"] == "OPEN_PROTECTED"

        t_store.mark_expired_by_symbol("SUIUSDT", thesis_id=sui_ev["thesis_id"], new_state="EXPIRED")
        rendered = t_store.render_append_only_block()
        assert "th-sui-1|SUIUSDT|LONG|EXPIRED" in rendered
        assert "th-sui-1|SUIUSDT|LONG|ACTIVE" not in rendered
    finally:
        fsm.close()
        t_store.close()


def test_hub_bridge_cross_venue_blocks_mainnet_spread_override_on_vst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QE_HUB_SYMBOLS", raising=False)
    monkeypatch.delenv("MARKET_DATA_SYMBOLS", raising=False)
    cfg = HubConfig()
    assert cfg.symbols == list(DEFAULT_QE_HUB_SYMBOLS)
    assert cfg.symbols == ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT"]

    vst_cross = build_venue_profile("BINGX_VST", signal_feed_venue="BINGX_MAINNET")
    assert vst_cross.allow_signal_spread_override is False

    bridge = HubSnapshotBridge(
        venue_profile=vst_cross,
        feed_venue_id="BINGX_MAINNET",
    )
    bridge.ingest_message(
        "orderbook.linkusdt",
        {
            "symbol": "LINKUSDT",
            "bid": 14.9995,
            "ask": 15.0000,
            "last_price": 14.9998,
            "bids": [[14.9995, 200.0]],
            "asks": [[15.0000, 200.0]],
        },
        now_ts=1000.0,
    )
    snap = bridge.get_fresh_snapshot("LINKUSDT", now_ts=1001.0)
    assert snap is not None
    assert snap["spread_override_allowed"] is False
    assert snap["spread_bps"] < 1.0  # Mainnet tight 0.33 bps spread

    # Verify fetch_full_vst_context uses actual VST execution spread (~26.6 bps), NOT 0.33 bps mainnet WS!
    vst_client = MagicMock()
    vst_client.fetch_order_book.return_value = {
        "bids": [[14.980, 100.0]],
        "asks": [[15.020, 100.0]],
        "timestamp": 1_760_000_000_000,
    }
    vst_client.fetch_ticker.return_value = {"bid": 14.980, "ask": 15.020, "last": 15.000}
    vst_client.fetch_ohlcv.return_value = [
        [1_760_000_000_000 + i * 300_000, 15.0, 15.1, 14.9, 15.0, 500.0] for i in range(30)
    ]
    vst_client.fetch_balance.return_value = {"VST": {"free": 1000.0, "total": 1000.0, "used": 0.0}}
    vst_client.fetch_positions.return_value = []
    vst_client.fetch_open_orders.return_value = []
    vst_client.fetch_my_trades.return_value = []

    ctx = fetch_full_vst_context(
        vst_client,
        "LINKUSDT",
        RiskConfig.for_qe_isolated_50x(),
        timeframes=("5m", "15m"),
        ohlcv_limit=30,
        include_analytics=False,
        market_bridge=bridge,
    )
    assert ctx.market_snapshot.spread_bps > 20.0


def test_p1_cleanup_removes_raw_1d_4h_delta_bps_and_preserves_gemini4_cache_thresholds(
    tmp_path: Path,
) -> None:
    p0_text = build_p0_static_prefix()
    assert "LIQMAP ONTOLOGY" in p0_text
    for sym in ("BNBUSDT", "LINKUSDT", "SUIUSDT"):
        assert sym in p0_text

    store = ThesisMemoryStore(tmp_path / "qe06a_tok.sqlite3")
    try:
        asm = PrefixContextAssembler(thesis_store=store, include_images=False)
        bundle = _make_4pair_bundle()
        s1 = asm.assemble_stage1(bundle=bundle, trigger_summary="QE06A_TOK")
        s2 = asm.assemble_stage2(
            bundle=bundle,
            candidate_symbol="BTCUSDT",
            stage1_summary={"action": "DRILL_DOWN", "candidate_symbol": "BTCUSDT"},
        )

        assert "DELTA_BPS_V1|" not in s1.p1_slow
        assert "MACRO|" in s1.p1_slow
        assert "MACRO_LIQ|" in s1.p1_slow

        p0_tok = estimate_gemini_sp_tokens(s1.p0_static)
        p1_tok = estimate_gemini_sp_tokens(s1.p1_slow)
        p0_p1_tok = p0_tok + p1_tok
        p2_s2_tok = estimate_gemini_sp_tokens(s2.p2_dynamic)
        saved_vs_9108 = 9_108 - p0_p1_tok

        assert p0_tok >= 4_096
        assert 4_096 <= p0_p1_tok <= 7_500
        assert saved_vs_9108 >= 2_000
        assert p2_s2_tok >= 2_050
    finally:
        store.close()
