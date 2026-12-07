"""DDN configuration models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class DDNProfile:
    name: str
    target: float
    band_low: float
    band_high: float
    force_hedge: bool = False


@dataclass
class DDNConfig:
    profiles: Dict[str, DDNProfile] = field(default_factory=dict)
    max_band_abs: float = 0.8
    max_margin_usage: float = 0.5
    min_distance_to_liq_bps: float = 250.0
    max_step_notional_usd: float = 5000.0
    min_step_notional_usd: float = 50.0
    max_steps_per_minute: int = 6
    cooldown_ms_after_reject: int = 1000
    panic_on_lag_ms: int = 5000
    taker_fee_bps: float = 7.5
    maker_fee_bps: float = 2.0
    expected_slippage_bps_market: float = 5.0
    funding_weight: float = 1.0
    min_expected_edge_bps: float = 1.0
    max_cost_bps_per_step: float = 20.0
    volatility_window: int = 30
    step_volatility_scale: float = 1.0
    max_volatility_bps_atr: float = 150.0
    # Price Velocity Guard: flash crash reflex (bps/sec threshold)
    max_velocity_bps_per_sec: float = 50.0

    @staticmethod
    def default() -> "DDNConfig":
        profiles = {
            "neutral": DDNProfile(
                name="neutral", target=0.0, band_low=-0.10, band_high=0.10
            ),
            "trend": DDNProfile(
                name="trend", target=0.0, band_low=-0.60, band_high=0.60
            ),
            "panic": DDNProfile(
                name="panic",
                target=0.0,
                band_low=-0.05,
                band_high=0.05,
                force_hedge=True,
            ),
        }
        return DDNConfig(profiles=profiles)


@dataclass(frozen=True, slots=True)
class LockDDNConfig:
    band_enter: float = .12
    band_exit: float = .06
    kp_delta: float = .65
    min_step_frac: float = .10
    max_step_frac: float = .25
    step_cooldown_ms: int = 60000
    trim_cooldown_ms: int = 180000
    panic_cooldown_ms: int = 300000
    working_limit_ttl_ms: int = 240000
    reprice_min_interval_ms: int = 60000
    reprice_drift_atr_mult: float = .35
    max_reprices_per_order: int = 3
    max_working_orders: int = 2
    max_steps_per_minute: int = 2
    min_reentry_gap_vst_bps: float = 35.
    min_reentry_gap_stress_bps: float = 45.
    min_reentry_gap_mainnet_bps: float = 15.
    min_bank_vst: float = 25.
    min_bank_mainnet: float = 10.
    alloc_alpha: float = .70
    max_trim_frac: float = .25
    exit_profit_target_vst: float = 0.
    allow_blind_single_leg_auto_hedge: bool = False
    enable_autonomous_profit_trim: bool = True
    max_pair_loss_vst: float | None = None

    def __post_init__(self):
        if not (0 <= self.band_exit < self.band_enter and 0 < self.kp_delta <= 1
                and 0 < self.min_step_frac <= self.max_step_frac <= .25):
            raise ValueError("Invalid P-controller bounds")
        if (self.step_cooldown_ms < 60000 or self.trim_cooldown_ms < 180000
                or self.panic_cooldown_ms < 300000 or not 1 <= self.max_working_orders <= 2
                or not 1 <= self.max_steps_per_minute <= 2):
            raise ValueError("Safety cooldowns and rate limits cannot be weakened")
