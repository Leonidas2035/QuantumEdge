"""Configuration and parameter provenance registry for XRPUSDT Adaptive Ping-Pong v4."""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Literal

from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile


ParameterCategory = Literal["HISTORICAL_BASELINE", "APPROVED_OPTION_A", "PROPOSED_OPTION_A"]

PARAMETER_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "name": "long_slot_count / short_slot_count",
        "value": "15 / 15 (30 total)",
        "category": "HISTORICAL_BASELINE",
        "notes": "Bilateral 30-slot Ping-Pong topology (XRP-LONG-01..15, XRP-SHORT-01..15).",
    },
    {
        "name": "pair_budget_vst",
        "value": "1000.0 VST",
        "category": "HISTORICAL_BASELINE",
        "notes": "Allocated strategy risk/margin budget on BingX VST.",
    },
    {
        "name": "target_net_profit_usd",
        "value": "$1.00 net + fees + funding",
        "category": "HISTORICAL_BASELINE",
        "notes": "Minimum algebraic net profit per completed Maker-Maker slot cycle.",
    },
    {
        "name": "reserve_credit_pct",
        "value": "100% of positive realized net PnL",
        "category": "HISTORICAL_BASELINE",
        "notes": "Append-only ReserveLedger; never absorbs trading losses; withdrawal requires HermesAuthorization.",
    },
    {
        "name": "slot_notional_usd",
        "value": "300.0 USD (dynamic qty = floor(300 / P))",
        "category": "APPROVED_OPTION_A",
        "notes": "Replaces historical fixed 1,500 XRP slot so exposure stays constant across $0.50-$3.00.",
    },
    {
        "name": "max_effective_leverage_side",
        "value": "5.0x vs $1,000 budget",
        "category": "APPROVED_OPTION_A",
        "notes": "15 x $300 = $4,500 = 4.5x side notional; blocks expansion above 5.0x.",
    },
    {
        "name": "hedge_basis",
        "value": "SYMMETRIC_NET_50PCT",
        "category": "APPROVED_OPTION_A",
        "notes": "Replaces one-sided short-only hedge: hedges 50% of abs(long_open_qty - short_open_qty).",
    },
    {
        "name": "crisis_trigger_boundary",
        "value": "grid_level_15_breached AND atr_breakout > 1.25 * ATR_1D",
        "category": "APPROVED_OPTION_A",
        "notes": "Replaces orderbook tick-15 trigger with outer grid boundary + Daily ATR breakout.",
    },
    {
        "name": "max_pair_drawdown_vst",
        "value": "300.0 VST (-30% of $1,000 budget)",
        "category": "APPROVED_OPTION_A",
        "notes": "Hard CROSS-margin drawdown circuit breaker excluding protected ReserveLedger.",
    },
    {
        "name": "atr_period",
        "value": "14 (closed Daily candles only)",
        "category": "PROPOSED_OPTION_A",
        "notes": "Calibratable Wilder Daily ATR lookback period (strictly ts_close <= t0).",
    },
    {
        "name": "k_step",
        "value": "0.08",
        "category": "PROPOSED_OPTION_A",
        "notes": "Calibratable grid spacing factor; 15 levels cover 1.20 * ATR_1D per side.",
    },
    {
        "name": "min_step_bps / max_step_bps",
        "value": "38.0 / 120.0 bps",
        "category": "PROPOSED_OPTION_A",
        "notes": "Min 38 bps guarantees Maker-Maker TP >= $1.00 net on $300 slot.",
    },
    {
        "name": "spread_step_mult",
        "value": "1.5",
        "category": "PROPOSED_OPTION_A",
        "notes": "Ensures step >= 1.5 * live_spread_bps (e.g. >= 42 bps on 28 bps VST spread).",
    },
    {
        "name": "k_recenter",
        "value": "0.65",
        "category": "PROPOSED_OPTION_A",
        "notes": "Safe auto-recenter trigger distance as fraction of Daily ATR.",
    },
    {
        "name": "rearm_cooldown_sec",
        "value": "60.0 s",
        "category": "PROPOSED_OPTION_A",
        "notes": "Minimum cooldown after CLOSED reconciliation before a slot may re-arm.",
    },
    {
        "name": "wall_multiplier",
        "value": "3.0x median top-15 depth",
        "category": "PROPOSED_OPTION_A",
        "notes": "Orderbook L15 wall detection threshold relative to median level size.",
    },
)


@dataclass(frozen=True)
class XrpPingPongConfig:
    """Configuration for the Phase 1 XRPUSDT Adaptive Daily-ATR 30-Slot Ping-Pong engine."""

    # Strict Phase 1 safety gates (MUST remain False in live/default runtime)
    real_trading: bool = False
    live_execution_enabled: bool = False
    live_emergency_hedge_enabled: bool = False

    # Venue & instrument
    symbol: str = "XRPUSDT"
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_VST"
    tick_size: Decimal = Decimal("0.0001")
    qty_step: Decimal = Decimal("1")
    maker_fee_rate: Decimal = Decimal("0.0002")
    taker_fee_rate: Decimal = Decimal("0.0005")
    typical_spread_bps: float = 28.0
    leverage: float = 50.0

    # Topology & Option A dynamic slot sizing
    long_slot_count: int = 15
    short_slot_count: int = 15
    pair_budget_vst: float = 1000.0
    slot_notional_usd: float = 300.0
    fixed_slot_qty_xrp: float | None = None
    max_effective_leverage_side: float = 5.0
    max_margin_budget_frac: float = 0.35
    max_concurrent_open_per_side: int = 15
    max_open_slots_per_side: int = 15

    # Exact profit target
    target_net_profit_usd: float = 1.00
    couple_tp_to_grid_step: bool = True

    # Adaptive Daily ATR grid (PROPOSED_OPTION_A — calibratable)
    atr_period: int = 14
    k_step: float = 0.08
    min_step_bps: float = 38.0
    spread_step_mult: float = 1.5
    max_step_bps: float = 120.0
    grid_geo_growth: float = 1.0
    k_recenter: float = 0.65
    recenter_cooldown_sec: float = 300.0

    # Causal HTF regime-asymmetric counter-trend freeze
    htf_ema_fast: int = 8
    htf_ema_slow: int = 21
    htf_atr_period: int = 14
    htf_k_trend: float = 1.0
    htf_btc_breakout_k: float = 1.5
    counter_trend_max_open_slots: int = 15
    freeze_counter_trend_on_net_imbalance: int = 0

    # Profit-funded incremental trim bank (strictly separate from immutable reserve)
    trim_allocation_frac: float = 0.0
    trim_trigger_slots: int = 4

    # Wall-Aware L15 orderbook filter
    max_book_age_ms: int = 3000
    max_entry_spread_bps: float = 40.0
    wall_multiplier: float = 3.0
    wall_snap_max_step_frac: float = 0.35
    max_adverse_imbalance: float = 0.80
    min_wall_persistence_updates: int = 2
    enable_wall_front_run: bool = True

    # Slot FSM & re-arm
    rearm_cooldown_sec: float = 60.0

    # Deterministic risk watcher & crisis handover
    k_atr_crisis: float = 1.25
    soft_derisk_drawdown_vst: float | None = None
    max_pair_drawdown_vst: float = 300.0
    warning_dd_frac: float = 0.50
    entry_freeze_dd_frac: float = 0.70
    grid_freeze_dd_frac: float = 0.85
    hedge_ratio: float = 0.50
    hedge_basis: str = "SYMMETRIC_NET_50PCT"

    # Offline simulation controls
    simulate_crisis_hedge: bool = False
    crisis_cooldown_bars: int = 720
    crisis_atr_recover_mult: float = 0.85
    trend_gate_enabled: bool = False
    trend_shock_ret_4h_bps: float = 250.0
    max_counter_trend_open_slots: int = 4

    def __post_init__(self) -> None:
        if self.real_trading:
            raise ValueError("Phase 1 XRP Ping-Pong strictly forbids real_trading=True")
        if self.long_slot_count <= 0 or self.short_slot_count <= 0:
            raise ValueError("Slot counts must be positive")
        if self.pair_budget_vst <= 0 or self.slot_notional_usd <= 0:
            raise ValueError("Budget and slot notional must be positive")
        if self.tick_size <= 0 or self.qty_step <= 0:
            raise ValueError("tick_size and qty_step must be positive")
        if not (0.0 < self.hedge_ratio <= 1.0):
            raise ValueError("hedge_ratio must be in (0, 1]")
        if self.grid_geo_growth < 1.0:
            raise ValueError("grid_geo_growth must be >= 1.0")
        if not (0.0 <= self.trim_allocation_frac < 1.0):
            raise ValueError("trim_allocation_frac must be in [0, 1)")
        if self.max_open_slots_per_side <= 0:
            raise ValueError("max_open_slots_per_side must be positive")
        if self.counter_trend_max_open_slots < 0:
            raise ValueError("counter_trend_max_open_slots must be >= 0")

    @property
    def effective_max_open_per_side(self) -> int:
        return min(int(self.max_concurrent_open_per_side), int(self.max_open_slots_per_side))

    @property
    def total_slot_count(self) -> int:
        return self.long_slot_count + self.short_slot_count

    @classmethod
    def from_venue_profile(
        cls,
        venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_VST",
        **overrides: Any,
    ) -> XrpPingPongConfig:
        """Build config populated from canonical VenueProfile XRPUSDT contract specs."""
        profile: VenueProfile = build_venue_profile(venue_id)
        spec = profile.get_spec("XRPUSDT")
        kwargs: dict[str, Any] = {
            "venue_id": profile.venue_id,
            "tick_size": spec.tick_size,
            "qty_step": spec.qty_step,
            "maker_fee_rate": Decimal(str(profile.maker_fee_bps)) / Decimal("10000"),
            "taker_fee_rate": Decimal(str(profile.taker_fee_bps)) / Decimal("10000"),
            "typical_spread_bps": float(spec.typical_spread_bps),
            "leverage": float(spec.max_leverage),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def with_overrides(self, **overrides: Any) -> XrpPingPongConfig:
        return replace(self, **overrides)


def build_option_a_baseline_config(
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_MAINNET",
    *,
    simulate_crisis_hedge: bool = True,
) -> XrpPingPongConfig:
    """Approved Option A baseline: $300 dynamic slot, 15L+15S, k_step=0.08, DD=-300 VST."""
    return XrpPingPongConfig.from_venue_profile(
        venue_id,
        slot_notional_usd=300.0,
        fixed_slot_qty_xrp=None,
        k_step=0.08,
        min_step_bps=38.0,
        couple_tp_to_grid_step=True,
        max_pair_drawdown_vst=300.0,
        simulate_crisis_hedge=simulate_crisis_hedge,
        trend_gate_enabled=False,
    )


def build_option_a_conservative_config(
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_MAINNET",
    *,
    simulate_crisis_hedge: bool = True,
) -> XrpPingPongConfig:
    """Option A Conservative (Trend-Gated): pauses counter-trend re-arming during 4h shocks."""
    return XrpPingPongConfig.from_venue_profile(
        venue_id,
        slot_notional_usd=300.0,
        fixed_slot_qty_xrp=None,
        k_step=0.08,
        min_step_bps=38.0,
        couple_tp_to_grid_step=True,
        max_pair_drawdown_vst=300.0,
        simulate_crisis_hedge=simulate_crisis_hedge,
        trend_gate_enabled=True,
        trend_shock_ret_4h_bps=250.0,
        max_counter_trend_open_slots=4,
    )


def build_historical_fixed_config(
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_MAINNET",
    *,
    simulate_crisis_hedge: bool = True,
) -> XrpPingPongConfig:
    """Historical Fixed 1,500 XRP ablation config (shows budget breach vs Option A)."""
    return XrpPingPongConfig.from_venue_profile(
        venue_id,
        slot_notional_usd=300.0,
        fixed_slot_qty_xrp=1500.0,
        max_effective_leverage_side=100.0,  # unblocked for historical ablation replay
        max_margin_budget_frac=10.0,
        k_step=0.08,
        min_step_bps=38.0,
        couple_tp_to_grid_step=False,  # pure $1 net historical comparison
        max_pair_drawdown_vst=300.0,
        simulate_crisis_hedge=simulate_crisis_hedge,
        trend_gate_enabled=False,
    )


def build_phase1b_candidate_configs(
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_MAINNET",
    *,
    simulate_crisis_hedge: bool = True,
) -> dict[str, XrpPingPongConfig]:
    """Pre-registered Phase 1.5 structural tail-risk calibration matrix (C0 + C1..C6)."""
    base = lambda **kw: XrpPingPongConfig.from_venue_profile(
        venue_id, simulate_crisis_hedge=simulate_crisis_hedge, **kw
    )
    return {
        "C0_OptionA_Baseline": build_option_a_baseline_config(
            venue_id, simulate_crisis_hedge=simulate_crisis_hedge
        ),
        "C1_AsymRegime_Cap2": base(
            slot_notional_usd=300.0,
            target_net_profit_usd=1.00,
            min_step_bps=45.0,
            max_step_bps=180.0,
            grid_geo_growth=1.15,
            counter_trend_max_open_slots=2,
            max_open_slots_per_side=8,
            max_pair_drawdown_vst=300.0,
        ),
        "C2_WideGeo_SmallSlot": base(
            slot_notional_usd=150.0,
            target_net_profit_usd=0.60,
            min_step_bps=65.0,
            max_step_bps=220.0,
            k_step=0.12,
            grid_geo_growth=1.15,
            counter_trend_max_open_slots=3,
            max_open_slots_per_side=10,
            max_pair_drawdown_vst=300.0,
        ),
        "C3_WideGeo_ProfitTrim": base(
            slot_notional_usd=150.0,
            target_net_profit_usd=0.60,
            min_step_bps=65.0,
            max_step_bps=220.0,
            k_step=0.12,
            grid_geo_growth=1.15,
            counter_trend_max_open_slots=3,
            max_open_slots_per_side=10,
            trim_allocation_frac=0.40,
            trim_trigger_slots=4,
            max_pair_drawdown_vst=300.0,
        ),
        "C4_TrendOnly_BilateralRange": base(
            slot_notional_usd=200.0,
            target_net_profit_usd=0.80,
            min_step_bps=60.0,
            max_step_bps=200.0,
            k_step=0.10,
            grid_geo_growth=1.10,
            counter_trend_max_open_slots=0,
            max_open_slots_per_side=8,
            trim_allocation_frac=0.30,
            trim_trigger_slots=4,
            max_pair_drawdown_vst=300.0,
        ),
        "C5_VST_WideSwing": base(
            slot_notional_usd=200.0,
            target_net_profit_usd=1.00,
            min_step_bps=90.0,
            max_step_bps=260.0,
            k_step=0.18,
            grid_geo_growth=1.15,
            counter_trend_max_open_slots=1,
            max_open_slots_per_side=6,
            trim_allocation_frac=0.35,
            trim_trigger_slots=3,
            max_pair_drawdown_vst=300.0,
        ),
        "C6_SoftDerisk_SymHedge": base(
            slot_notional_usd=200.0,
            target_net_profit_usd=0.80,
            min_step_bps=60.0,
            max_step_bps=200.0,
            k_step=0.10,
            grid_geo_growth=1.12,
            counter_trend_max_open_slots=2,
            max_open_slots_per_side=8,
            soft_derisk_drawdown_vst=140.0,
            max_pair_drawdown_vst=350.0,
        ),
    }
