"""Offline Stage 4 verification: HERMES_CORE_DNA_V5, LockPolicyIntentV1, LOCK_STATE wire & Tier-2 routing."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from quantum_edge_core.contracts.optimization import (
    LockPolicyIntentV1,
    RequestStatus,
    ScreeningDecisionV1,
    ThinkingLevel,
    TradeDecisionV2,
    TransportChannel,
    UsageRecordV1,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
from quantum_edge_core.execution.lean_executor import LeanExecutor
from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger, OrderThesisFSMStore
from quantum_edge_core.execution.risk_guard import LeanRiskGuard, RiskConfig
from quantum_edge_core.execution.venue_profile import build_venue_profile
from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController
from quantum_edge_core.orchestrator.deterministic_orchestrator import (
    DeterministicTradingOrchestrator,
    PreFetchedBundle,
    select_stage2_lock_escalation,
)
from quantum_edge_core.orchestrator.prefix_context_assembler import (
    PrefixContextAssembler,
    ThesisMemoryStore,
    format_acc_risk_wire,
    format_lock_state_wire,
)
from quantum_edge_core.orchestrator.prompts import (
    HERMES_CORE_DNA_V5,
    HERMES_CORE_DNA_V5_ADDENDUM,
    build_p0_static_prefix,
)
from quantum_edge_ml.model_router.backends.transport import LLMRequest, LLMResponse
from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tools.run_vst_session import build_parser


def _make_bars(base_price: float, count: int = 30, step_ms: int = 300_000) -> list[dict[str, Any]]:
    t0 = 1_770_000_000_000
    bars = []
    px = base_price
    for i in range(count):
        px = round(px * (1.0 + (0.0005 if i % 2 == 0 else -0.0003)), 4)
        bars.append(
            {
                "ts": t0 + i * step_ms,
                "open": px,
                "high": round(px * 1.002, 4),
                "low": round(px * 0.998, 4),
                "close": px,
                "volume": 1000.0 + i * 10.0,
            }
        )
    return bars


def _make_3pair_bundle(
    *,
    all_6_legs_occupied: bool = False,
    lock_snapshots: dict[str, Any] | None = None,
    account_risk_ctx: dict[str, Any] | None = None,
    btc_impulse_conflict: bool = False,
) -> PreFetchedBundle:
    prices = {"BNBUSDT": 620.0, "LINKUSDT": 14.5, "SUIUSDT": 0.6194}
    contexts: dict[str, dict[str, Any]] = {}
    for sym, px in prices.items():
        contexts[sym] = {
            "market_snapshot": {
                "symbol": sym,
                "last_price": px,
                "bid": round(px * 0.9995, 4),
                "ask": round(px * 1.0005, 4),
                "spread_bps": 24.0,
            },
            "ohlcv_by_tf": {
                "1d": _make_bars(px, 20, 86_400_000),
                "4h": _make_bars(px, 24, 14_400_000),
                "1h": _make_bars(px, 24, 3_600_000),
                "15m": _make_bars(px, 24, 900_000),
                "5m": _make_bars(px, 20, 300_000),
            },
            "microstructure_and_liquidity": {
                "orderflow": {"imbalance": 0.12, "cvd_or_delta": 150.0},
                "composite_signal": {"signal": "NEUTRAL", "score": 5.0, "components": {"atr": px * 0.004}},
                "liqmap": {"status": "OK", "nearest_long_liq": {"price": round(px * 0.985, 4), "dist_pct": 1.5}},
            },
            "derivatives": {"funding_rate": 0.0001},
            "orderbook": {"bids": [[round(px * 0.9995, 4), 100.0]], "asks": [[round(px * 1.0005, 4), 100.0]]},
        }
    positions = []
    if all_6_legs_occupied:
        for sym, px in prices.items():
            for side in ("LONG", "SHORT"):
                positions.append(
                    {
                        "symbol": sym,
                        "positionSide": side,
                        "contracts": 39032.0 if sym == "SUIUSDT" else 50.0,
                        "entry_price": px * 1.01,
                        "mark_price": px,
                        "leverage": 50,
                        "unrealized_pnl": -80.0 if side == "LONG" else 40.0,
                    }
                )
    vst_status = {
        "balance_vst": {"free": 5000.0, "equity": 10000.0, "total": 10000.0},
        "open_positions": positions,
        "open_positions_count": len(positions),
        "open_orders": [],
        "open_orders_count": 0,
    }
    bundle = PreFetchedBundle(
        snapshot_id="snap-v4-s4-001",
        contexts_by_symbol=contexts,
        vst_status=vst_status,
        fetch_ms=10.0,
        market_leader={
            "symbol": "BTCUSDT",
            "last_price": 90000.0,
            "btc_4h_regime": "RANGE",
            "btc_4h_p_up": 0.35,
            "btc_4h_p_down": 0.35,
            "btc_impulse_conflict": btc_impulse_conflict,
        },
        lock_snapshots=lock_snapshots or {},
        account_risk_ctx=account_risk_ctx,
    )
    return bundle


def test_hermes_dna_v5_p0_p1_budget_and_byte_identical_prefix(tmp_path: Path) -> None:
    assert HERMES_CORE_DNA_V5 == HERMES_CORE_DNA_V5_ADDENDUM
    p0_hermes = build_p0_static_prefix(persona="hermes")
    p0_tok = estimate_gemini_sp_tokens(p0_hermes)
    assert 4_096 <= p0_tok <= 5_900

    store = ThesisMemoryStore(tmp_path / "thesis.sqlite3")
    try:
        asm = PrefixContextAssembler(
            thesis_store=store,
            include_images=False,
            persona="hermes",
            trading_style="shark-lock-ddn",
        )
        bundle = _make_3pair_bundle()
        s1 = asm.assemble_stage1(bundle=bundle, trigger_summary="LOCK_CHECK", now_ts=1_770_000_000.0)
        s2 = asm.assemble_stage2(
            bundle=bundle,
            candidate_symbol="SUIUSDT",
            stage1_summary={"action": "MANAGE_LOCK", "candidate_symbol": "SUIUSDT"},
        )
        p0_p1_tok = estimate_gemini_sp_tokens(s1.p0_static + "\n" + s1.p1_slow)
        assert 4_096 <= p0_p1_tok <= 7_500
        assert s1.prefix_hash == s2.prefix_hash
        assert s1.p0_static == s2.p0_static
        assert s1.p1_slow == s2.p1_slow
    finally:
        store.close()


def test_lock_state_and_acc_risk_wire_compactness() -> None:
    ledger = LockLedgerV1(OrderLedger(":memory:"))
    ledger.ensure_lock_group("SUIUSDT", "LONG", 25000.0, 0, initial_state="LOCK_RANGE_SCALP")
    ledger.record_cashflow_idempotent("profit-1", "SUIUSDT", "FILL_CLOSE", 1, gross_pnl_vst=193.92, fee_vst=12.64)
    snap = ledger.compute_snapshot("SUIUSDT", 0.6194, 39032.0, 0.6405, 32786.0, 0.6311, 28.0)

    lock_line = format_lock_state_wire(snap, vwap_d=0.625, vwap_z=-0.85, avwap_lock=0.635, funding_8h_bps=1.0)
    assert lock_line.startswith("LOCK_STATE|SUIUSDT|RS|")
    assert lock_line.isascii()
    assert len(lock_line) <= 300
    assert estimate_gemini_sp_tokens(lock_line) <= 80

    acc_line = format_acc_risk_wire(
        {
            "equity_vst": 10000.0,
            "avail_vst": 6420.5,
            "cross_risk_pct": 12.4,
            "min_liq_distance_pct": 8.7,
            "drawdown_pct": 1.8,
            "funding_24h_vst": -4.2,
            "active_locks": 3,
        }
    )
    assert acc_line.startswith("ACC_RISK|eq=")
    assert acc_line.isascii()
    assert estimate_gemini_sp_tokens(acc_line) <= 65


def test_lock_policy_intent_v1_validation_and_rejections() -> None:
    base = dict(
        symbol="SUIUSDT",
        lock_id="lock-sui-001",
        sequence=1,
        snapshot_id="snap-001",
        expires_at_ms=2_000_000_000_000,
        rationale="Режим: флет. Рішення: скальп замка. План: частковий трим.",
    )
    # Valid LOCK_TREND_UNLOCK & LOCK_RANGE_SCALP
    tu = LockPolicyIntentV1(**base, mode="LOCK_TREND_UNLOCK", target_net_delta=0.45, trail_winning_leg_bps=65.0)
    assert tu.mode == "LOCK_TREND_UNLOCK"
    rs = LockPolicyIntentV1(
        **base,
        mode="LOCK_RANGE_SCALP",
        target_net_delta=-0.15,
        scalp_lower_limit=0.60,
        scalp_upper_limit=0.65,
        trim_losing_leg_pct=0.20,
        budget_from_realized_bank_vst=80.0,
    )
    assert rs.mode == "LOCK_RANGE_SCALP"

    # PANIC_LOCK coerces target_net_delta=0.0 and max_hedge_ratio=1.0
    panic = LockPolicyIntentV1(**base, mode="PANIC_LOCK", target_net_delta=0.5, max_hedge_ratio=1.2)
    assert panic.target_net_delta == 0.0 and panic.max_hedge_ratio == 1.0

    # Rejections
    with pytest.raises(ValidationError):
        LockPolicyIntentV1(**base, mode="LOCK_RANGE_SCALP", target_net_delta=0.35)
    with pytest.raises(ValidationError):
        LockPolicyIntentV1(**base, mode="LOCK_RANGE_SCALP", scalp_lower_limit=0.65, scalp_upper_limit=0.60)
    with pytest.raises(ValidationError):
        LockPolicyIntentV1(**base, mode="LOCK_TREND_UNLOCK", target_net_delta=0.30, trail_winning_leg_bps=None)
    with pytest.raises(ValidationError):
        LockPolicyIntentV1(**base, mode="LOCK_RANGE_SCALP", trim_losing_leg_pct=0.15, budget_from_realized_bank_vst=0.0)


def test_stage2_lock_breaks_6_of_6_paralysis_and_persists_policy(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)
    order_ledger = OrderLedger(tmp_path / "orders.sqlite3")
    lock_ledger = LockLedgerV1(order_ledger)
    grp = lock_ledger.ensure_lock_group("SUIUSDT", "LONG", 25000.0, now_ms - 3_600_000, initial_state="LOCK_RANGE_SCALP")
    lock_ledger.record_cashflow_idempotent("p1", "SUIUSDT", "FILL_CLOSE", now_ms - 60_000, gross_pnl_vst=120.0, fee_vst=5.0)
    snap = lock_ledger.compute_snapshot("SUIUSDT", 0.6194, 39032.0, 0.6405, 32786.0, 0.6311, 28.0)

    sym_esc, reason_esc = select_stage2_lock_escalation({"SUIUSDT": snap}, now_ms=now_ms)
    assert sym_esc == "SUIUSDT" and reason_esc is not None

    bundle = _make_3pair_bundle(
        all_6_legs_occupied=True,
        lock_snapshots={"SUIUSDT": snap},
        account_risk_ctx={"equity_vst": 10000.0, "avail_vst": 4000.0, "cross_risk_pct": 12.0, "active_locks": 1},
    )

    recorded_requests: list[LLMRequest] = []

    class _FakeTransport:
        async def generate(self, req: LLMRequest) -> LLMResponse:
            recorded_requests.append(req)
            if req.stage == "stage1_screen":
                # Even if Stage-1 returns HOLD (all 6/6 legs occupied), Stage2_lock must break paralysis!
                txt = json.dumps(
                    {
                        "market_regime_summary": "All 6/6 legs occupied on BNB/LINK/SUI.",
                        "action": "HOLD",
                        "candidate_symbol": None,
                        "hold_blocker_code": "ACTIVE_POSITION_ON_TRACK",
                        "candidate_rationale": "6/6 legs full.",
                        "thesis_status": "CONFIRMED",
                        "confidence": 0.85,
                    }
                )
            else:
                txt = json.dumps(
                    {
                        "regime_read": "Режим: флет у замку SUI. Банк 115 VST готовий.",
                        "primary_edge": "Рішення: оновити політику LOCK_RANGE_SCALP з тримом.",
                        "counter_thesis": "План: пробій діапазону переведе в тренд.",
                        "action": "SET_LOCK_POLICY",
                        "symbol": "SUIUSDT",
                        "hold_blocker_code": "NONE",
                        "thesis_status": "CONFIRMED",
                        "confidence": 0.82,
                        "lock_policy": {
                            "symbol": "SUIUSDT",
                            "lock_id": grp["lock_id"],
                            "sequence": 1,
                            "snapshot_id": bundle.snapshot_id,
                            "expires_at_ms": now_ms + 3_600_000,
                            "mode": "LOCK_RANGE_SCALP",
                            "target_net_delta": -0.10,
                            "trim_losing_leg_pct": 0.15,
                            "budget_from_realized_bank_vst": 80.0,
                            "rationale": "Режим: флет. Рішення: трим з банку. План: PostOnly.",
                        },
                    }
                )
            usage = UsageRecordV1(
                record_id=f"u-{len(recorded_requests)}",
                decision_id=req.decision_id,
                stage=req.stage,
                transport=TransportChannel.GEMINI_INTERACTIONS,
                model_provider_id=req.model,
                thinking_level=req.thinking_level,
                request_status=RequestStatus.OK,
                latency_ms=10.0,
                timeout_ms=1000.0,
            )
            return LLMResponse(text=txt, usage=usage)

    usage_ledger = UsageLedger(tmp_path / "usage.sqlite3")
    thesis_store = ThesisMemoryStore(tmp_path / "thesis.sqlite3")
    paper = PaperExchangeClient()
    paper._qe_sandbox_verified = True
    guard = LeanRiskGuard(RiskConfig(trading_style="shark-cross-hedge", max_open_positions=6))
    fsm = OrderThesisFSMStore(tmp_path / "fsm.sqlite3")
    executor = LeanExecutor(paper, order_ledger, guard, order_fsm=fsm, allow_hedge=True, margin_mode="CROSS", no_llm_loss_close=True)
    bridge = HarnessBridge(executor, tmp_path / "journal.jsonl")
    asm = PrefixContextAssembler(thesis_store=thesis_store, include_images=False, persona="hermes", trading_style="shark-lock-ddn")
    ctrl = LockDDNController(LockDDNConfig(), build_venue_profile("BINGX_VST"))

    orch = DeterministicTradingOrchestrator(
        transport=_FakeTransport(),  # type: ignore[arg-type]
        ledger=usage_ledger,
        bridge=bridge,
        assembler=asm,
        effort_router=ReasoningEffortRouter(model_id="gemini-4-carbon"),
        model_id="gemini-4-carbon",
        trading_style="shark-lock-ddn",
        allow_hedge=True,
        no_llm_loss_close=True,
        lock_ledger=lock_ledger,
        lock_ddn_controller=ctrl,
    )
    try:
        audit = asyncio.run(orch.run_decision_cycle(bundle, trigger_summary="LOCK_CYCLE", dry_run=True))
        assert audit.validator_passed is True
        assert any(r.stage == "stage2_drill" for r in recorded_requests)
        assert audit.execution_result is not None
        assert audit.execution_result["status"] == "LOCK_POLICY_APPLIED"
        stored = lock_ledger.get_lock_group("SUIUSDT")
        assert stored is not None and stored["policy_seq"] == 1
        assert json.loads(stored["policy_json"])["mode"] == "LOCK_RANGE_SCALP"
        assert ctrl.active_policies["SUIUSDT"]["sequence"] == 1
    finally:
        thesis_store.close()


def test_tier2_router_carbon_medium_default_and_neon_high_escalation() -> None:
    router = ReasoningEffortRouter(model_id="gemini-4-carbon")

    # Normal cycle -> Carbon Medium
    m0, l0, r0 = router.select_tier2_model_and_effort(lock_debt_vst=40.0, cross_risk_pct=8.0, complexity_score=0.35)
    assert (m0, l0, r0) == ("gemini-4-carbon", ThinkingLevel.MEDIUM, "DEFAULT_CARBON_MEDIUM")

    # Deep lock (>= 150 VST) -> Neon High
    m1, l1, r1 = router.select_tier2_model_and_effort(lock_debt_vst=155.0, cross_risk_pct=8.0)
    assert (m1, l1, r1) == ("gemini-4-neon", ThinkingLevel.HIGH, "ESCALATE_NEON_HIGH_DEEP_LOCK_OR_CONFLICT")

    # High CrossRisk (>= 15%) -> Neon High
    m2, l2, r2 = router.select_tier2_model_and_effort(lock_debt_vst=20.0, cross_risk_pct=15.5)
    assert (m2, l2, r2) == ("gemini-4-neon", ThinkingLevel.HIGH, "ESCALATE_NEON_HIGH_DEEP_LOCK_OR_CONFLICT")

    # Lock management + btc_impulse_conflict -> Neon High
    m3, l3, r3 = router.select_tier2_model_and_effort(
        lock_debt_vst=20.0, cross_risk_pct=5.0, is_lock_management=True, btc_impulse_conflict=True
    )
    assert (m3, l3, r3) == ("gemini-4-neon", ThinkingLevel.HIGH, "ESCALATE_NEON_HIGH_DEEP_LOCK_OR_CONFLICT")

    # CLI parser accepts shark-lock-ddn and Tier-2 flags
    parsed = build_parser().parse_args(
        [
            "--trading-style",
            "shark-lock-ddn",
            "--tier2-model",
            "gemini-4-carbon",
            "--tier2-escalation-model",
            "gemini-4-neon",
            "--deep-lock-escalation-vst",
            "150",
        ]
    )
    assert parsed.trading_style == "shark-lock-ddn"
    assert parsed.margin_mode == "CROSS"
    assert parsed.tier2_model == "gemini-4-carbon"
    assert parsed.tier2_escalation_model == "gemini-4-neon"
    assert parsed.deep_lock_escalation_vst == 150.0
