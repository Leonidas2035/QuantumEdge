"""Configuration for the standalone XRP DynDCA session."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class DynDCAConfig:
    symbol: str = "XRPUSDT"
    capital_budget_vst: float = 1000.0
    leverage: int = 20
    base_margin_vst: float = 120.0
    safety_margins_vst: tuple[float, ...] = (120.0, 160.0, 200.0)
    hedge_ratio: float = 0.60
    grid_spacing_pct: float = 0.45
    gamma: float = 1.25
    base_profit_pct: float = 0.45
    funding_comp_pct: float = 0.20
    target_net_tp_vst: float = 12.0
    trailing_pullback_vst: float = 3.0
    max_allowed_spread_bps: float = 12.0
    max_spread_grid_ratio: float = 0.35
    enable_magnet_effect: bool = True
    hurst_entry_max: float = 0.52
    enable_resting_grid: bool = True
    entry_order_ttl_sec: float = 180.0
    dca_freeze_hurst: float = 0.58
    hedge_trigger_adverse_pct: float = 1.20
    tp_reprice_min_ticks: int = 2
    enable_v3_regime_mirror: bool = False
    v3_max_levels: int = 3
    v3_level_weights: tuple[float, ...] = (1.0, 1.25, 1.50)
    v3_step_atr_mult: float = 1.05
    v3_step_spread_mult: float = 2.2
    v3_tp_min_bps: float = 130.0
    v3_tp_step_mult: float = 1.05
    v3_hard_sl_bps: float = 420.0
    v3_cycle_ttl_minutes: int = 2880
    v3_cooldown_after_sl_minutes: int = 120
    v3_preset_name: str = "P4_baseline"
    v3_soft_derisk_bps: float | None = None
    v3_soft_derisk_frac: float = 0.50
    max_pair_drawdown_vst: float = 300.0
    crisis_consecutive_sl_limit: int = 3
    crisis_atr_shock_bps: float = 350.0
    live_emergency_hedge_enabled: bool = False
    weekend_only: bool = False
    weekend_flatten_lead_min: int = 60

    def with_v3_preset(self, preset_name: str) -> "DynDCAConfig":
        """Return copy configured with one of the pre-registered DynDCA v3/v3.1 presets."""
        from dataclasses import replace

        presets: dict[str, dict] = {
            "P4_baseline": dict(
                v3_preset_name="P4_baseline",
                v3_max_levels=3,
                v3_step_atr_mult=1.05,
                v3_step_spread_mult=2.2,
                v3_tp_min_bps=130.0,
                v3_tp_step_mult=1.05,
                v3_hard_sl_bps=420.0,
                v3_cooldown_after_sl_minutes=120,
                v3_soft_derisk_bps=None,
            ),
            "V31_SoftStop_SL320": dict(
                v3_preset_name="V31_SoftStop_SL320",
                v3_max_levels=3,
                v3_step_atr_mult=1.05,
                v3_step_spread_mult=2.2,
                v3_tp_min_bps=130.0,
                v3_tp_step_mult=1.05,
                v3_hard_sl_bps=320.0,
                v3_cooldown_after_sl_minutes=180,
                v3_soft_derisk_bps=None,
            ),
            "V31_WideTP_TP160_SL360": dict(
                v3_preset_name="V31_WideTP_TP160_SL360",
                v3_max_levels=3,
                v3_step_atr_mult=1.05,
                v3_step_spread_mult=2.2,
                v3_tp_min_bps=160.0,
                v3_tp_step_mult=1.05,
                v3_hard_sl_bps=360.0,
                v3_cooldown_after_sl_minutes=120,
                v3_soft_derisk_bps=None,
            ),
            "V31_SoftDerisk_50pct": dict(
                v3_preset_name="V31_SoftDerisk_50pct",
                v3_max_levels=3,
                v3_step_atr_mult=1.05,
                v3_step_spread_mult=2.2,
                v3_tp_min_bps=130.0,
                v3_tp_step_mult=1.05,
                v3_hard_sl_bps=380.0,
                v3_cooldown_after_sl_minutes=120,
                v3_soft_derisk_bps=220.0,
                v3_soft_derisk_frac=0.50,
            ),
            "V31_CompactCap_2Lvl": dict(
                v3_preset_name="V31_CompactCap_2Lvl",
                v3_max_levels=2,
                v3_step_atr_mult=1.05,
                v3_step_spread_mult=2.2,
                v3_tp_min_bps=145.0,
                v3_tp_step_mult=1.05,
                v3_hard_sl_bps=340.0,
                v3_cooldown_after_sl_minutes=120,
                v3_soft_derisk_bps=None,
            ),
        }
        if preset_name not in presets:
            raise ValueError(f"Unknown v3 preset {preset_name!r}; expected one of {sorted(presets)}")
        return replace(self, **presets[preset_name])

    @property
    def pair_margin_cap_vst(self) -> float:
        return min(self.capital_budget_vst, 1000.0, 50_000.0 / self.leverage)

    @property
    def total_tp_pct(self) -> float:
        return self.base_profit_pct + self.funding_comp_pct

    @classmethod
    def load(cls, path: Path = Path("config/dca.yaml")) -> "DynDCAConfig":
        with path.open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream) or {}
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown DynDCA configuration: {sorted(unknown)}")
        if "safety_margins_vst" in values:
            values["safety_margins_vst"] = tuple(values["safety_margins_vst"])
        if "v3_level_weights" in values:
            values["v3_level_weights"] = tuple(float(w) for w in values["v3_level_weights"])
        return cls(**values)
