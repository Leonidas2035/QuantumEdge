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
        return cls(**values)
