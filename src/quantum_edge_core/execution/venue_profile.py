"""Canonical VenueProfile for BingX VST Sandbox vs Mainnet parity & 50x isolated liquidation math."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import math
from typing import Any, Literal, Mapping


def _normalize_sym(symbol: str) -> str:
    s = str(symbol or "").strip().split(":")[0]
    return s.replace("/", "").replace("-", "").upper()


@dataclass(frozen=True, slots=True)
class SymbolSpec:
    """Per-instrument specification for tick/step quantization, leverage, MMR, and typical spread."""

    symbol: str
    tick_size: Decimal
    qty_step: Decimal
    max_leverage: int = 50
    tier1_mmr: float = 0.005
    typical_spread_bps: float = 24.0


@dataclass(frozen=True, slots=True)
class VenueProfile:
    """Execution vs signal-feed venue profile with exact isolated-margin liquidation math."""

    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"]
    is_sandbox: bool
    signal_feed_venue: str
    execution_venue: str
    symbol_specs: Mapping[str, SymbolSpec]
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    closing_fee_rate: float = 0.0005
    limit_order_ttl_sec: float = 1200.0

    @property
    def allow_signal_spread_override(self) -> bool:
        """Forbid cross-venue spread substitution (e.g. Mainnet 0.35 bps overriding VST 22-28 bps)."""
        return (
            str(self.signal_feed_venue).strip().upper()
            == str(self.execution_venue).strip().upper()
        )

    def get_spec(self, symbol: str) -> SymbolSpec:
        sym = _normalize_sym(symbol)
        spec = self.symbol_specs.get(sym)
        if spec is not None:
            return spec
        return SymbolSpec(
            symbol=sym or "UNKNOWN",
            tick_size=Decimal("0.0001"),
            qty_step=Decimal("0.01"),
            max_leverage=50,
            tier1_mmr=0.010,
            typical_spread_bps=25.0 if self.is_sandbox else 1.0,
        )

    def min_sl_distance_bps(self, symbol: str, observed_spread_bps: float | None = None, *, floor_bps: float = 25.0, spread_mult: float = 1.8) -> float:
        spread = self.get_spec(symbol).typical_spread_bps if observed_spread_bps is None else float(observed_spread_bps)
        if not self.allow_signal_spread_override:
            spread = max(spread, self.get_spec(symbol).typical_spread_bps)
        return max(float(floor_bps), float(spread_mult) * max(0.0, spread))

    def max_safe_leverage_for_sl(self, symbol: str, side: str, sl_dist_rate: float, *, safety_factor: float = 0.75, max_leverage_cap: int = 50) -> int:
        if not 0 < safety_factor <= 1 or not math.isfinite(sl_dist_rate) or sl_dist_rate < 0:
            raise ValueError("invalid stop distance or liquidation safety factor")
        spec = self.get_spec(symbol)
        fee_and_mmr = spec.tier1_mmr + self.closing_fee_rate
        side = side.upper()
        if side not in ("LONG", "SHORT"):
            raise ValueError("side must be LONG or SHORT")
        mult = 1 - fee_and_mmr if side == "LONG" else 1 + fee_and_mmr
        inv_lev_min = fee_and_mmr + sl_dist_rate / safety_factor * mult
        return max(1, min(spec.max_leverage, int(max_leverage_cap), math.floor(1.0 / inv_lev_min)))

    def calc_isolated_liquidation(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        leverage: float | int,
        isolated_margin_vst: float | None = None,
        qty: float | None = None,
        funding_paid_vst: float = 0.0,
    ) -> tuple[float, float, float]:
        """Compute (liq_price, initial_dist_pct, adaptive_guard_pct) for isolated positions.

        Formulas:
          P_liq_LONG  = max(0.0, (E - m_per_unit) / (1 - MMR - t_close))
          P_liq_SHORT = (E + m_per_unit) / (1 + MMR + t_close)
          adaptive_guard_pct = max(0.25, min(2.0, 0.35 * initial_dist_pct))
        """
        e_px = float(entry_price)
        if e_px <= 0:
            raise ValueError(f"entry_price must be positive, got {entry_price}")
        lev = max(1.0, float(leverage))
        spec = self.get_spec(symbol)
        mmr = float(spec.tier1_mmr)
        t_close = float(self.closing_fee_rate)

        if (
            isolated_margin_vst is not None
            and float(isolated_margin_vst) > 0
            and qty is not None
            and float(qty) > 0
        ):
            net_margin = max(0.0, float(isolated_margin_vst) - float(funding_paid_vst))
            m_per_unit = net_margin / float(qty)
        else:
            base_m = e_px / lev
            if funding_paid_vst and qty is not None and float(qty) > 0:
                m_per_unit = max(0.0, base_m - float(funding_paid_vst) / float(qty))
            else:
                m_per_unit = base_m

        side_norm = str(side or "").strip().upper()
        if "LONG" in side_norm:
            denom = 1.0 - mmr - t_close
            if denom <= 0:
                raise ValueError(f"Invalid MMR+closing_fee denominator: {denom}")
            liq_price = max(0.0, (e_px - m_per_unit) / denom)
        elif "SHORT" in side_norm:
            denom = 1.0 + mmr + t_close
            liq_price = (e_px + m_per_unit) / denom
        else:
            raise ValueError(f"Unsupported position side for liquidation calc: {side!r}")

        initial_dist_pct = abs(liq_price - e_px) / e_px * 100.0
        adaptive_guard_pct = max(0.25, min(2.0, 0.35 * initial_dist_pct))
        if initial_dist_pct > 0.25 and adaptive_guard_pct >= initial_dist_pct:
            adaptive_guard_pct = max(0.25, initial_dist_pct * 0.90)

        return (
            round(liq_price, 8),
            round(initial_dist_pct, 6),
            round(adaptive_guard_pct, 6),
        )

    def quantize_price(
        self,
        symbol: str,
        price: float,
        rounding_mode: Literal["NEAREST", "CEIL", "FLOOR", "LONG_SL", "SHORT_SL"] = "NEAREST",
    ) -> float:
        spec = self.get_spec(symbol)
        mode_u = str(rounding_mode or "NEAREST").strip().upper()
        if mode_u in ("CEIL", "LONG_SL"):
            rounding = ROUND_CEILING
        elif mode_u in ("FLOOR", "SHORT_SL"):
            rounding = ROUND_FLOOR
        else:
            rounding = ROUND_HALF_UP
        d_px = Decimal(f"{float(price):.10f}")
        return float(d_px.quantize(spec.tick_size, rounding=rounding))

    def quantize_qty(self, symbol: str, qty: float) -> float:
        spec = self.get_spec(symbol)
        if float(qty) <= 0:
            return 0.0
        d_qty = Decimal(f"{float(qty):.10f}")
        return float(d_qty.quantize(spec.qty_step, rounding=ROUND_FLOOR))

    def should_prefer_limit(
        self,
        symbol: str,
        observed_spread_bps: float | None = None,
        *,
        threshold_bps: float = 15.0,
    ) -> bool:
        spec = self.get_spec(symbol)
        if observed_spread_bps is not None and self.allow_signal_spread_override:
            eff_spread = float(observed_spread_bps)
        elif observed_spread_bps is not None:
            eff_spread = max(float(observed_spread_bps), float(spec.typical_spread_bps))
        else:
            eff_spread = float(spec.typical_spread_bps)
        return eff_spread >= float(threshold_bps)


def _build_canonical_specs(*, is_sandbox: bool) -> dict[str, SymbolSpec]:
    vst_spreads = {
        "BTCUSDT": 1.50,
        "ETHUSDT": 22.0,
        "BNBUSDT": 22.0,
        "LINKUSDT": 25.0,
        "SUIUSDT": 26.0,
        "SOLUSDT": 25.0,
        "XRPUSDT": 28.0,
        "AAVEUSDT": 26.0,
    }
    mainnet_spreads = {
        "BTCUSDT": 0.25,
        "ETHUSDT": 0.40,
        "BNBUSDT": 0.50,
        "LINKUSDT": 0.90,
        "SUIUSDT": 1.20,
        "SOLUSDT": 0.80,
        "XRPUSDT": 1.40,
        "AAVEUSDT": 1.00,
    }
    spread_map = vst_spreads if is_sandbox else mainnet_spreads
    raw_rows: tuple[tuple[str, str, str, float], ...] = (
        ("BTCUSDT", "0.1", "0.001", 0.004),
        ("ETHUSDT", "0.01", "0.01", 0.005),
        ("BNBUSDT", "0.01", "0.01", 0.005),
        ("LINKUSDT", "0.001", "0.1", 0.005),
        ("SUIUSDT", "0.0001", "1", 0.010),
        ("SOLUSDT", "0.001", "0.1", 0.005),
        ("XRPUSDT", "0.0001", "1", 0.005),
        ("AAVEUSDT", "0.01", "0.01", 0.005),
    )
    return {
        sym: SymbolSpec(
            symbol=sym,
            tick_size=Decimal(tick),
            qty_step=Decimal(step),
            max_leverage=50,
            tier1_mmr=mmr,
            typical_spread_bps=spread_map[sym],
        )
        for sym, tick, step, mmr in raw_rows
    }


def build_venue_profile(
    venue_id: str = "BINGX_VST",
    *,
    signal_feed_venue: str | None = None,
) -> VenueProfile:
    """Construct canonical BINGX_VST or BINGX_MAINNET VenueProfile (50x isolated parity)."""
    vid = str(venue_id or "BINGX_VST").strip().upper()
    if vid not in ("BINGX_VST", "BINGX_MAINNET"):
        raise ValueError(f"Unsupported venue_id: {venue_id!r}")
    is_sandbox = vid == "BINGX_VST"
    eff_signal = str(signal_feed_venue or vid).strip().upper()
    lit_vid: Literal["BINGX_VST", "BINGX_MAINNET"] = (
        "BINGX_VST" if is_sandbox else "BINGX_MAINNET"
    )
    return VenueProfile(
        venue_id=lit_vid,
        is_sandbox=is_sandbox,
        signal_feed_venue=eff_signal,
        execution_venue=lit_vid,
        symbol_specs=_build_canonical_specs(is_sandbox=is_sandbox),
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        closing_fee_rate=0.0005,
        limit_order_ttl_sec=1200.0,
    )


def reconcile_specs_with_exchange_contracts(
    profile: VenueProfile,
    contracts_rows: Any,
) -> tuple[VenueProfile, list[dict[str, Any]]]:
    """Fail-soft startup reconciliation of SymbolSpec tick/qty/max_leverage/MMR against BingX contracts.

    Never overrides `typical_spread_bps` or `allow_signal_spread_override`.
    """
    import logging
    from dataclasses import replace

    log = logging.getLogger(__name__)
    if not isinstance(contracts_rows, (list, tuple)):
        return profile, []

    updated_specs = dict(profile.symbol_specs)
    discrepancies: list[dict[str, Any]] = []
    for row in contracts_rows:
        if not isinstance(row, Mapping):
            continue
        raw_sym = str(row.get("symbol") or "").strip().upper().replace("-", "").replace("/", "").split(":")[0]
        if not raw_sym or raw_sym not in updated_specs:
            continue
        spec = updated_specs[raw_sym]
        new_tick = spec.tick_size
        new_qty = spec.qty_step
        new_lev = spec.max_leverage
        new_mmr = spec.tier1_mmr
        try:
            if row.get("pricePrecision") is not None:
                p_prec = int(row["pricePrecision"])
                if 0 <= p_prec <= 10:
                    new_tick = Decimal("1").scaleb(-p_prec)
            elif row.get("tickSize") is not None:
                cand_t = Decimal(str(row["tickSize"]))
                if cand_t > 0:
                    new_tick = cand_t
        except Exception:
            pass
        try:
            if row.get("quantityPrecision") is not None:
                q_prec = int(row["quantityPrecision"])
                if 0 <= q_prec <= 10:
                    new_qty = Decimal("1").scaleb(-q_prec)
            elif row.get("size") is not None or row.get("qtyStep") is not None:
                cand_q = Decimal(str(row.get("qtyStep") or row.get("size")))
                if cand_q > 0:
                    new_qty = cand_q
        except Exception:
            pass
        try:
            raw_lev = row.get("maxLeverage") or row.get("maxLongLeverage")
            if raw_lev is not None and int(float(raw_lev)) >= 1:
                new_lev = int(float(raw_lev))
        except Exception:
            pass
        try:
            raw_mmr = row.get("maintMarginRate") or row.get("tier1_mmr") or row.get("mmr")
            if raw_mmr is not None and 0.0 < float(raw_mmr) < 0.5:
                new_mmr = float(raw_mmr)
        except Exception:
            pass

        if (new_tick, new_qty, new_lev, new_mmr) != (spec.tick_size, spec.qty_step, spec.max_leverage, spec.tier1_mmr):
            diff_rec = {
                "symbol": raw_sym,
                "old": {"tick_size": str(spec.tick_size), "qty_step": str(spec.qty_step), "max_leverage": spec.max_leverage, "tier1_mmr": spec.tier1_mmr},
                "new": {"tick_size": str(new_tick), "qty_step": str(new_qty), "max_leverage": new_lev, "tier1_mmr": new_mmr},
            }
            discrepancies.append(diff_rec)
            log.info("VenueProfile reconciled %s contract spec: %s", raw_sym, diff_rec)
            updated_specs[raw_sym] = SymbolSpec(
                symbol=spec.symbol,
                tick_size=new_tick,
                qty_step=new_qty,
                max_leverage=new_lev,
                tier1_mmr=new_mmr,
                typical_spread_bps=spec.typical_spread_bps,
            )

    if not discrepancies:
        return profile, []
    return replace(profile, symbol_specs=updated_specs), discrepancies


__all__ = [
    "SymbolSpec",
    "VenueProfile",
    "build_venue_profile",
    "reconcile_specs_with_exchange_contracts",
]
