"""Deterministic ScenarioEngine computing net-of-cost EV_net_bps using VenueProfile (QE-07)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from quantum_edge_core.contracts.optimization import (
    ForecastBundleV1,
    ScenarioEvalV1,
    SymbolScenariosV1,
)
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile


class ScenarioEngine:
    """Computes MARKET vs LIMIT EV_net_bps strictly aligned with VenueProfile spread & fees."""

    def __init__(
        self,
        venue: VenueProfile | None = None,
        *,
        min_ev_floor_bps: float = 8.0,
        market_slippage_bps: float = 2.0,
    ) -> None:
        self.venue = venue or build_venue_profile("BINGX_VST")
        self.min_ev_floor_bps = float(min_ev_floor_bps)
        self.market_slippage_bps = max(0.0, float(market_slippage_bps))

    def evaluate(
        self,
        *,
        symbol: str,
        direction: Literal["LONG", "SHORT"],
        p_bull: float,
        p_bear: float,
        p_side: float,
        tp_bps: float,
        sl_bps: float,
        live_spread_bps: float,
        funding_8h_bps: float = 1.0,
        hold_hours: float = 1.0,
        side_drift_bps: float = 0.0,
        limit_fill_prob: float = 0.72,
        range_mode: bool = False,
        range_edge_bps: float = 0.0,
    ) -> ScenarioEvalV1:
        sym = str(symbol or "").strip().upper()
        dir_u: Literal["LONG", "SHORT"] = "LONG" if str(direction).upper() == "LONG" else "SHORT"
        tp = max(1.0, float(tp_bps))
        sl = max(1.0, float(sl_bps))

        p_win = max(0.0, min(1.0, float(p_bull if dir_u == "LONG" else p_bear)))
        p_loss = max(0.0, min(1.0, float(p_bear if dir_u == "LONG" else p_bull)))
        p_sd = max(0.0, min(1.0, float(p_side)))
        ev_gross_bps = p_win * tp - p_loss * sl + p_sd * float(side_drift_bps)

        spr = max(0.0, float(live_spread_bps))
        maker = float(self.venue.maker_fee_bps)
        taker = float(self.venue.taker_fee_bps)
        slip = float(self.market_slippage_bps)

        c_out = 0.5 * spr + taker + slip
        c_in_mkt = c_out
        c_in_lmt = maker

        rt_cost_market = c_in_mkt + c_out
        rt_cost_limit = c_in_lmt + c_out
        funding_cost = max(0.0, float(funding_8h_bps)) * (max(0.0, float(hold_hours)) / 8.0)

        ev_mkt = ev_gross_bps - rt_cost_market - funding_cost
        range_drift = min(range_edge_bps, tp * 0.65) if range_mode and side_drift_bps == 0 and range_edge_bps > 0 else 0.0
        ev_lmt_filled = ev_gross_bps + p_sd * range_drift - rt_cost_limit - funding_cost
        p_fill = max(0.0, min(1.0, float(limit_fill_prob)))
        ev_lmt_uncond = p_fill * ev_lmt_filled

        prefer_limit = bool(self.venue.should_prefer_limit(sym, observed_spread_bps=spr))
        if range_drift > 0 or prefer_limit or (ev_lmt_uncond > ev_mkt + 3.0):
            rec_type: Literal["MARKET", "LIMIT"] = "LIMIT"
            best_ev = ev_lmt_uncond
        else:
            rec_type = "MARKET"
            best_ev = ev_mkt

        payoff_ratio = tp / sl
        risk_asym = (p_win * tp) / max(p_loss * sl, 1e-6)
        return ScenarioEvalV1(
            symbol=sym,
            direction=dir_u,
            recommended_order_type=rec_type,
            ev_net_market_bps=round(ev_mkt, 2),
            ev_net_limit_filled_bps=round(ev_lmt_filled, 2),
            ev_uncond_limit_bps=round(ev_lmt_uncond, 2),
            best_ev_bps=round(best_ev, 2),
            payoff_ratio=round(payoff_ratio, 3),
            risk_asymmetry=round(risk_asym, 3),
            rt_cost_market_bps=round(rt_cost_market, 2),
            rt_cost_limit_bps=round(rt_cost_limit, 2),
            passes_ev_floor=bool(best_ev >= self.min_ev_floor_bps),
            range_reversion_drift_bps=range_drift,
            limit_fill_prob=p_fill if range_drift > 0 else None,
        )

    def evaluate_from_bundle(
        self,
        *,
        symbol: str,
        forecast: ForecastBundleV1 | Mapping[str, Any],
        live_spread_bps: float,
        funding_8h_bps: float = 1.0,
        atr_15m_bps: float = 40.0,
        hold_hours: float = 1.0,
        limit_fill_prob: float = 0.72,
        features: Mapping[str, Any] | None = None,
        range_long_edge_bps: float = 0.0,
        range_short_edge_bps: float = 0.0,
    ) -> SymbolScenariosV1:
        """Deterministically derive LONG and SHORT ScenarioEvalV1 from a ForecastBundleV1."""
        fc = (
            forecast.model_dump()
            if isinstance(forecast, ForecastBundleV1)
            else dict(forecast or {})
        )
        bp = fc.get("barrier_probs") or {}
        rp = fc.get("regime_probs") or {}
        mfe = fc.get("expected_mfe_bps") or {}
        mae = fc.get("expected_mae_bps") or {}

        p_up_tb = float(bp.get("up_first", rp.get("UP", 0.33)))
        p_dn_tb = float(bp.get("down_first", rp.get("DOWN", 0.33)))
        p_ne = float(bp.get("neither", rp.get("RANGE", max(0.0, 1.0 - p_up_tb - p_dn_tb))))

        spr = max(0.0, float(live_spread_bps))
        atr = max(10.0, float(atr_15m_bps))
        mfe_50 = float(mfe.get("q50", atr * 1.4))
        mfe_90 = float(mfe.get("q90", atr * 2.4))
        mfe_75 = 0.5 * (mfe_50 + mfe_90)
        mae_50 = abs(float(mae.get("q50", atr * 0.7)))
        mae_90 = abs(float(mae.get("q90", atr * 1.3)))
        mae_75 = 0.5 * (mae_50 + mae_90)

        min_tp = 70.0 if spr >= 15.0 else 30.0
        tp_bps = max(mfe_75, 1.8 * atr, min_tp)
        sl_bps = max(mae_75, 0.9 * atr, 20.0)

        f = features or {}
        def adjusted(long):
            r15, r5 = float(f.get("rsi_15m", 50)), float(f.get("rsi_5m", 50))
            imb = float(f.get("imbalance_top10") or 0)
            d1, d4 = float(f.get("di_1d") or 0), float(f.get("di_4h") or 0)
            exh = min(.20, (.08 if ((r15 > 70 or r5 > 72) if long else (r15 < 30 or r5 < 28)) else 0)
                + (.06 if (imb < -.10 if long else imb > .10) else 0)
                + (.06 if (d1 < 0 and d4 < 0 if long else d1 > 0 and d4 > 0) else 0))
            if not exh:
                return p_up_tb, p_dn_tb, p_ne
            up = max(.05, p_up_tb - exh) if long else min(.90, p_up_tb + .5 * exh)
            down = min(.90, p_dn_tb + .5 * exh) if long else max(.05, p_dn_tb - exh)
            total = max(1., up + down)
            return up / total, down / total, max(0., 1 - up / total - down / total)
        lu, ld, ls = adjusted(True)
        su, sd, ss = adjusted(False)
        long_eval = self.evaluate(
            symbol=symbol,
            direction="LONG",
            p_bull=lu,
            p_bear=ld,
            p_side=ls,
            tp_bps=tp_bps,
            sl_bps=sl_bps,
            live_spread_bps=spr,
            funding_8h_bps=funding_8h_bps,
            hold_hours=hold_hours,
            limit_fill_prob=limit_fill_prob,
            range_mode=range_long_edge_bps > 0,
            range_edge_bps=range_long_edge_bps,
        )
        short_eval = self.evaluate(
            symbol=symbol,
            direction="SHORT",
            p_bull=su,
            p_bear=sd,
            p_side=ss,
            tp_bps=tp_bps,
            sl_bps=sl_bps,
            live_spread_bps=spr,
            funding_8h_bps=funding_8h_bps,
            hold_hours=hold_hours,
            limit_fill_prob=limit_fill_prob,
            range_mode=range_short_edge_bps > 0,
            range_edge_bps=range_short_edge_bps,
        )
        return SymbolScenariosV1(
            symbol=str(symbol or "").strip().upper(),
            long_eval=long_eval,
            short_eval=short_eval,
        )


__all__ = ["ScenarioEngine"]
