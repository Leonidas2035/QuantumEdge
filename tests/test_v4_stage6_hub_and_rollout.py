"""Offline Stage 6 verification: MarketDataHub logging, HubBridge RAM isolation, WS-vs-VST spread & CLI rollout."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats,
    apply_ws_signal_preserving_vst_spread,
)
from quantum_edge_core.execution.harness_bridge import PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.market_data.hub import (
    DEFAULT_HUB_SYMBOLS,
    configure_hub_logging,
    resolve_hub_symbols,
)
from quantum_edge_core.market_data.hub_bridge import HubSnapshotBridge
from tools.run_vst_session import build_parser


def test_hub_configure_logging_warning_and_rotation(tmp_path: Path) -> None:
    log_file = tmp_path / "shm" / "market_hub.log"
    logger = configure_hub_logging(
        log_level="WARNING",
        log_path=log_file,
        max_bytes=2 * 1024 * 1024,
        backup_count=3,
    )
    try:
        assert logger.level == logging.WARNING
        matching = [
            h
            for h in logger.handlers
            if isinstance(h, RotatingFileHandler)
            and Path(h.baseFilename).resolve() == log_file.resolve()
        ]
        assert len(matching) == 1
        assert matching[0].maxBytes == 2 * 1024 * 1024
        assert matching[0].backupCount == 3
        assert log_file.parent.exists()

        # Idempotent re-call does not attach duplicate handler
        configure_hub_logging(log_level="WARNING", log_path=log_file)
        matching_after = [
            h
            for h in logger.handlers
            if isinstance(h, RotatingFileHandler)
            and Path(h.baseFilename).resolve() == log_file.resolve()
        ]
        assert len(matching_after) == 1
    finally:
        for h in list(logger.handlers):
            if isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_file.resolve():
                logger.removeHandler(h)
                h.close()

    assert resolve_hub_symbols("") == list(DEFAULT_HUB_SYMBOLS)
    assert resolve_hub_symbols("BNBUSDT,LINKUSDT,SUIUSDT,BTCUSDT") == [
        "BNBUSDT",
        "LINKUSDT",
        "SUIUSDT",
        "BTCUSDT",
    ]


def test_hub_bridge_fresh_ram_and_cross_venue_spread_preserved() -> None:
    vst_profile = build_venue_profile("BINGX_VST")
    bridge = HubSnapshotBridge(venue_profile=vst_profile, feed_venue_id="BINGX_MAINNET")
    t0 = 1_770_000_000.0
    bridge.ingest_message(
        "orderbook.SUIUSDT",
        {
            "symbol": "SUI-USDT",
            "last_price": 0.6200,
            "bids": [[0.61999, 5000.0]],
            "asks": [[0.62001, 5000.0]],
        },
        now_ts=t0,
    )
    snap = bridge.get_fresh_snapshot("SUIUSDT", max_age_sec=15.0, now_ts=t0 + 2.5)
    assert snap is not None
    assert snap["source"] == "hub_zmq_ram"
    assert snap["age_sec"] == 2.5
    assert snap["feed_venue_id"] == "BINGX_MAINNET"
    assert snap["spread_override_allowed"] is False

    # Stale snapshot returns None
    assert bridge.get_fresh_snapshot("SUIUSDT", max_age_sec=15.0, now_ts=t0 + 20.0) is None

    # Same-venue Mainnet bridge allows spread override
    mainnet_bridge = HubSnapshotBridge(
        venue_profile=build_venue_profile("BINGX_MAINNET"),
        feed_venue_id="BINGX_MAINNET",
    )
    mainnet_bridge.ingest_message(
        "orderbook.SUIUSDT",
        {"symbol": "SUIUSDT", "last_price": 0.6200, "bids": [[0.61999, 5000.0]], "asks": [[0.62001, 5000.0]]},
        now_ts=t0,
    )
    msnap = mainnet_bridge.get_fresh_snapshot("SUIUSDT", max_age_sec=15.0, now_ts=t0 + 1.0)
    assert msnap is not None
    assert msnap["source"] == "hub_zmq_ram"
    assert msnap["spread_override_allowed"] is True


def test_ws_signal_preserves_vst_spread_and_increments_ws_counter() -> None:
    stats = ApiBudgetStats()
    vst_market = {
        "bid": 0.6186,
        "ask": 0.62024,
        "last_price": 0.6194,
        "spread_bps": 26.5,
        "source": "bingx_vst_sandbox",
    }

    # Cross-venue BINGX_MAINNET -> BINGX_VST: spread_override_allowed=False
    ws_cross = {
        "last_price": 0.6210,
        "bid": 0.62099,
        "ask": 0.62101,
        "spread_bps": 0.32,
        "age_sec": 0.8,
        "spread_override_allowed": False,
    }
    merged_vst = apply_ws_signal_preserving_vst_spread(
        market_snapshot=vst_market,
        ws_snap=ws_cross,
        target_stats=stats,
    )
    assert stats.snapshot()["ws_updates_applied"] == 1
    assert merged_vst["signal_ws_price"] == 0.6210
    assert merged_vst["signal_ws_age_sec"] == 0.8
    assert merged_vst["spread_bps"] == 26.5
    assert merged_vst["bid"] == 0.6186
    assert merged_vst["ask"] == 0.62024
    assert merged_vst["source"] == "bingx_vst_sandbox"

    # Same-venue override allowed: updates bid/ask/spread_bps and increments counter
    ws_same = {
        "last_price": 0.6210,
        "bid": 0.6209,
        "ask": 0.6211,
        "spread_bps": 3.22,
        "age_sec": 0.4,
        "spread_override_allowed": True,
    }
    merged_same = apply_ws_signal_preserving_vst_spread(
        market_snapshot=vst_market,
        ws_snap=ws_same,
        target_stats=stats,
    )
    assert stats.snapshot()["ws_updates_applied"] == 2
    assert merged_same["bid"] == 0.6209
    assert merged_same["ask"] == 0.6211
    assert merged_same["spread_bps"] == 3.22
    assert merged_same["source"] == "hub_ws_ram"


def test_run_vst_session_cli_parses_stage6_shark_lock_ddn_flags_and_keeps_real_trading_false() -> None:
    parsed = build_parser().parse_args(
        [
            "--trading-style",
            "shark-lock-ddn",
            "--duration-minutes",
            "240",
            "--max-leverage",
            "25",
            "--shark-margin-vst",
            "400",
            "--max-margin-vst",
            "400",
            "--max-notional-vst",
            "10000",
            "--persona",
            "hermes",
            "--hermes-token-diet",
            "--tier2-model",
            "gemini-4-carbon",
            "--tier2-escalation-model",
            "gemini-4-neon",
            "--deep-lock-escalation-vst",
            "150",
            "--hedge-trigger-atr-mult",
            "1.25",
            "--hedge-trigger-spread-mult",
            "3.0",
            "--lock-scalp-chunk-pct",
            "0.25",
            "--lock-trim-alloc",
            "0.70",
            "--lock-exit-target-vst",
            "25.0",
            "--lock-order-tif",
            "PostOnly",
            "--close-on-exit",
        ]
    )
    assert parsed.trading_style == "shark-lock-ddn"
    assert parsed.margin_mode == "CROSS"
    assert parsed.max_leverage == 25
    assert parsed.max_notional_vst == 10000.0
    assert parsed.tier2_model == "gemini-4-carbon"
    assert parsed.tier2_escalation_model == "gemini-4-neon"
    assert parsed.deep_lock_escalation_vst == 150.0
    assert parsed.hedge_trigger_atr_mult == 1.25
    assert parsed.hedge_trigger_spread_mult == 3.0
    assert parsed.lock_scalp_chunk_pct == 0.25
    assert parsed.lock_trim_alloc == 0.70
    assert parsed.lock_exit_target_vst == 25.0
    assert parsed.lock_order_tif == "PostOnly"
    assert parsed.close_on_exit is True
    assert os.environ.get("REAL_TRADING", "false").lower() == "false"


def test_shark_lock_ddn_enabled_in_risk_guard_and_lean_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REAL_TRADING", "false")
    cfg = RiskConfig(trading_style="shark-lock-ddn", max_open_positions=6)
    assert cfg.shark_demo is True

    client = PaperExchangeClient()
    orders = OrderLedger(tmp_path / "orders.sqlite3")
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    guard = LeanRiskGuard(cfg)

    executor = LeanExecutor(
        client,
        orders,
        guard,
        order_fsm=fsm,
        allow_hedge=True,
        margin_mode="CROSS",
        no_llm_loss_close=True,
    )
    assert executor.margin_mode == "CROSS"

    with pytest.raises(ValueError, match="Shark requires demo CROSS execution"):
        LeanExecutor(client, orders, guard, order_fsm=None, allow_hedge=True, margin_mode="CROSS")
    with pytest.raises(ValueError, match="Shark requires demo CROSS execution"):
        LeanExecutor(client, orders, guard, order_fsm=fsm, allow_hedge=True, margin_mode="ISOLATED")

    monkeypatch.setenv("REAL_TRADING", "true")
    assert cfg.shark_demo is False
    fsm.close()

