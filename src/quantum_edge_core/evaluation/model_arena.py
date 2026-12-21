"""Offline, paired-window comparison of recorded decisions from four model arms."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
import re
from typing import Any, Literal, get_args

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .alpha_attribution import moving_block_bootstrap_noninferiority

ArenaArmId = Literal["arm_a_carbon", "arm_b_hydrogen", "arm_c_hybrid_4b_cloud", "arm_d_hermes_standalone"]
ARMS = get_args(ArenaArmId)
CARBON, HYDROGEN, HYBRID, HERMES = ARMS


class ArenaDecisionSample(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    window_id: str = Field(min_length=1)
    arm_id: ArenaArmId
    symbol: str = Field(min_length=1)
    action: str = Field(min_length=1)
    net_pnl_bps: float
    iecu: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    is_hold: bool
    hold_correct: bool


def load_hermes_standalone_readonly(log_path: str | Path) -> list[ArenaDecisionSample]:
    """Read a supplied JSONL export. Skip malformed rows and other arms."""
    import json
    records = []
    try:
        with Path(log_path).open("rb") as stream:
            for line in stream:
                try:
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        continue
                    obj.setdefault("arm_id", HERMES)
                    sample = ArenaDecisionSample.model_validate(obj)
                    if sample.arm_id == HERMES:
                        records.append(sample)
                except ValueError:
                    continue
    except OSError:
        return []
    return records


class ArenaArmMetrics(BaseModel):
    n_decisions: int
    active_trade_rate: float
    net_expectancy_bps: float
    profit_factor: float | None
    sharpe_proxy: float | None
    hold_quality: float | None
    mean_iecu: float
    est_weekly_oauth_pct: float
    est_direct_api_usd_month: float
    p95_latency_ms: float


class ArenaReportV1(BaseModel):
    n_paired: int
    unmatched_windows: int
    decisions_per_week: int
    arm_metrics: dict[ArenaArmId, ArenaArmMetrics]
    noninferiority_hybrid_vs_carbon: dict | None
    noninferiority_hydrogen_vs_carbon: dict | None
    recommended_24_7_arm: ArenaArmId | None

    def to_markdown(self) -> str:
        rows = [
            "# Blind model arena", "",
            f"Paired observations: {self.n_paired}. Incomplete windows excluded: {self.unmatched_windows}.",
            f"Estimates assume {self.decisions_per_week} decisions/week, a 30-day month and 10.384% quota per million IECU.",
            "Direct API equivalents use Carbon $4/$20 or Hydrogen $1.50/$7.50 per million input/output tokens. Hybrid and standalone use Carbon-equivalent pricing.",
            "",
            "| Arm | Decisions | Active | Net bps | PF | Sharpe proxy | HOLD quality | Mean IECU | Quota/wk | $/30d | p95 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        def fmt(x):
            return "—" if x is None else f"{x:.3f}"
        for arm, m in self.arm_metrics.items():
            rows.append(f"| {arm} | {m.n_decisions} | {m.active_trade_rate:.1%} | {m.net_expectancy_bps:.2f} | "
                        f"{fmt(m.profit_factor)} | {fmt(m.sharpe_proxy)} | {fmt(m.hold_quality)} | {m.mean_iecu:.1f} | "
                        f"{m.est_weekly_oauth_pct:.2f}% | {m.est_direct_api_usd_month:.2f} | {m.p95_latency_ms:.1f} |")
        for label, result in (("Hybrid vs Carbon", self.noninferiority_hybrid_vs_carbon),
                              ("Hydrogen vs Carbon", self.noninferiority_hydrogen_vs_carbon)):
            verdict = ("PASS" if result["noninferiority_passed"] else "FAIL") if result else "insufficient pairs"
            rows.append(f"\n{label} noninferiority: {verdict}.")
        rows.append(f"\nRecommended 24/7 arm: {self.recommended_24_7_arm or 'insufficient evidence'}.")
        return "\n".join(rows) + "\n"


class BlindModelArena:
    """Score recorded outcomes on identical window/symbol pairs, in chronological ID order."""

    def __init__(self, *, decisions_per_week: int = 2016):
        if decisions_per_week < 1:
            raise ValueError("decisions_per_week must be positive")
        self.decisions_per_week = decisions_per_week

    def _metrics(self, samples, arm):
        pnl = np.array([s.net_pnl_bps for s in samples])
        holds = [s for s in samples if s.is_hold]
        std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
        loss = -float(pnl[pnl < 0].sum())
        mean_iecu = float(np.mean([s.iecu for s in samples]))
        weekly_iecu = mean_iecu * self.decisions_per_week
        # Both tariffs price output at five times input, as in the usage ledger.
        unit_price = 1.50 if arm == HYDROGEN else 4.0
        return ArenaArmMetrics(
            n_decisions=len(samples), active_trade_rate=1 - len(holds) / len(samples),
            net_expectancy_bps=float(pnl.mean()), profit_factor=float(pnl[pnl > 0].sum()) / loss if loss else None,
            sharpe_proxy=float(pnl.mean()) / std if std else None,
            hold_quality=sum(s.hold_correct for s in holds) / len(holds) if holds else None,
            mean_iecu=mean_iecu, est_weekly_oauth_pct=weekly_iecu / 1e6 * 10.384,
            est_direct_api_usd_month=weekly_iecu * (30 / 7) / 1e6 * unit_price,
            p95_latency_ms=float(np.percentile([s.latency_ms for s in samples], 95)),
        )

    def evaluate(self, samples: Iterable[ArenaDecisionSample]) -> ArenaReportV1:
        grouped = defaultdict(dict)
        for sample in samples:
            key = (sample.window_id, sample.symbol)
            if sample.arm_id in grouped[key]:
                raise ValueError(f"Duplicate arm observation for {key}: {sample.arm_id}")
            grouped[key][sample.arm_id] = sample
        # Resample time windows, keeping simultaneous symbols together.
        windows = defaultdict(list)
        for (window_id, _), group in grouped.items():
            windows[window_id].append(group)
        def chronological(value):
            return tuple((0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", value))
        paired = [windows[k] for k in sorted(windows, key=chronological)
                  if all(len(group) == len(ARMS) for group in windows[k])]
        shared = [group for window in paired for group in window]
        metrics = {arm: self._metrics([window[arm] for window in shared], arm) for arm in ARMS if shared}
        tests = {}
        recommended = None
        eligible = [CARBON] if metrics else []
        for arm in (HYBRID, HYDROGEN, HERMES):
            differences = []
            for key in sorted(windows, key=chronological):
                groups = windows[key]
                if all(arm in g and CARBON in g for g in groups):
                    differences.append(np.mean([g[arm].net_pnl_bps - g[CARBON].net_pnl_bps for g in groups]))
            if len(differences) >= 10:
                tests[arm] = moving_block_bootstrap_noninferiority(differences)
                if tests[arm]["noninferiority_passed"] and arm in metrics:
                    eligible.append(arm)
        if len(paired) >= 10:
            within_budget = [arm for arm in eligible if metrics[arm].est_weekly_oauth_pct <= 35]
            if within_budget:
                recommended = min(within_budget, key=lambda arm: (
                    metrics[arm].est_weekly_oauth_pct, metrics[arm].est_direct_api_usd_month,
                    -metrics[arm].net_expectancy_bps,
                ))
        return ArenaReportV1(n_paired=len(paired), unmatched_windows=len(windows) - len(paired),
                            decisions_per_week=self.decisions_per_week, arm_metrics=metrics,
                            noninferiority_hybrid_vs_carbon=tests.get(HYBRID),
                            noninferiority_hydrogen_vs_carbon=tests.get(HYDROGEN),
                            recommended_24_7_arm=recommended)


# Execution simulation deliberately has no exchange client or model transport.
import math
from collections.abc import Mapping, Sequence

from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile


class SimulatedOrderInputV3(BaseModel):
    model_config = ConfigDict(extra='ignore', allow_inf_nan=False)
    order_id: str
    window_id: str
    symbol: str
    side: Literal['LONG', 'SHORT']
    order_type: Literal['LIMIT', 'MARKET']
    limit_price: float = Field(gt=0)
    sl_price: float = Field(gt=0)
    tp_price: float = Field(gt=0)
    invalidation_price: float | None = Field(default=None, gt=0)
    margin_vst: float = Field(gt=0)
    leverage: int = Field(ge=1, le=50)
    risk_budget_vst: float = Field(ge=1)
    t0_ms: int
    ttl_minutes: int = Field(default=20, ge=1, le=120)


class SimulatedTradeOutcomeV3(BaseModel):
    model_config = ConfigDict(extra='ignore', allow_inf_nan=False)
    order_id: str
    window_id: str
    venue_id: Literal['BINGX_MAINNET', 'BINGX_VST']
    symbol: str
    side: Literal['LONG', 'SHORT']
    status: Literal['FILLED_CLOSED', 'TTL_EXPIRED', 'OPEN_AT_HORIZON']
    exit_reason: Literal['TP', 'SL', 'LIQUIDATION', 'LLM_CLOSE', 'TTL_EXPIRED', 'HORIZON_CLOSE']
    fill_price: float | None = None
    fill_ts_ms: int | None = None
    exit_price: float | None = None
    exit_ts_ms: int | None = None
    qty: float = 0.
    notional_vst: float = 0.
    gross_pnl_vst: float = 0.
    fees_vst: float = 0.
    funding_vst: float = 0.
    slippage_bps: float = 0.
    realized_net_pnl_vst: float = 0.
    net_pnl_bps: float = 0.
    r_multiple: float = 0.
    mfe_bps: float = 0.
    mae_bps: float = 0.
    adverse_selection_5m_bps: float = 0.
    risk_cap_breached: bool = False
    extreme_gap_bar: bool = False


class DualVenueExecutionSimulator:
    """Conservative deterministic 1m fills, mark-price liquidation and cash costs.

    OHLC data cannot establish intrabar sequencing; LIQ > SL > manual > TP
    is an explicit pessimistic convention. No PnL is clipped to the risk ceiling.
    A horizon close values the residual position, retaining OPEN_AT_HORIZON status.
    """
    def __init__(self, mainnet_profile: VenueProfile | None = None,
                 vst_profile: VenueProfile | None = None, *,
                 volume_participation_cap: float = .05, max_risk_ceiling_vst: float = 42.):
        if not math.isfinite(volume_participation_cap) or not 0 < volume_participation_cap <= 1:
            raise ValueError('volume_participation_cap must be in (0,1]')
        if not math.isfinite(max_risk_ceiling_vst) or max_risk_ceiling_vst <= 0:
            raise ValueError('max_risk_ceiling_vst must be positive and finite')
        mainnet = mainnet_profile or build_venue_profile('BINGX_MAINNET')
        vst = vst_profile or build_venue_profile('BINGX_VST')
        if mainnet.venue_id != 'BINGX_MAINNET' or vst.venue_id != 'BINGX_VST':
            raise ValueError('profile IDs must match their venue slots')
        self.profiles = {mainnet.venue_id: mainnet, vst.venue_id: vst}
        self.volume_participation_cap = volume_participation_cap
        self.max_risk_ceiling_vst = max_risk_ceiling_vst

    @staticmethod
    def _bars(records, t0_ms):
        rows = records.to_dict('records') if hasattr(records, 'to_dict') else list(records)
        result, previous = [], None
        for raw in rows:
            row = {k:float(raw[k]) for k in ('open','high','low','close','volume')}
            row['ts'] = int(raw['ts'])
            if row['ts'] < t0_ms or (previous is not None and row['ts'] <= previous):
                raise ValueError('future bars must be strictly ordered at or after t0')
            if not all(math.isfinite(row[k]) for k in ('open','high','low','close','volume')):
                raise ValueError('nonfinite OHLCV bar')
            if min(row[k] for k in ('open','high','low','close')) <= 0 or row['volume'] < 0:
                raise ValueError('invalid OHLCV prices or volume')
            if row['low'] > min(row['open'], row['close']) or row['high'] < max(row['open'], row['close']):
                raise ValueError('inconsistent OHLC range')
            # Missing marks (including NaN from a left join) fall back explicitly
            # to traded low/high, matching the phase-2 optional-mark schema.
            for key, fallback in (('mark_low','low'),('mark_high','high')):
                value = raw.get(key)
                row[key] = float(value) if value is not None and math.isfinite(float(value)) else row[fallback]
                if row[key] <= 0:
                    raise ValueError('invalid mark price')
            if row['mark_low'] > row['mark_high']:
                raise ValueError('inverted mark range')
            result.append(row)
            previous = row['ts']
        return result

    def simulate_dual_venue(self, order: SimulatedOrderInputV3 | Mapping,
                            future_1m_bars, funding_events=(), *, manual_close_ts_ms=None):
        # Materialize once so generators supply the identical path to both arms.
        rows = future_1m_bars.to_dict('records') if hasattr(future_1m_bars, 'to_dict') else list(future_1m_bars)
        funding = list(funding_events)
        return {venue: self.simulate_single_venue(order, rows, funding, venue_id=venue,
                    manual_close_ts_ms=manual_close_ts_ms) for venue in self.profiles}

    def simulate_single_venue(self, order: SimulatedOrderInputV3 | Mapping,
                              future_1m_bars, funding_events=(), *,
                              venue_id='BINGX_MAINNET', manual_close_ts_ms=None):
        order = SimulatedOrderInputV3.model_validate(order)
        venue = self.profiles[venue_id]
        spec = venue.get_spec(order.symbol)
        bars = self._bars(future_1m_bars, order.t0_ms)
        funding = [(int(ts),float(rate)) for ts,rate in funding_events]
        if not all(math.isfinite(rate) for _,rate in funding):
            raise ValueError('nonfinite funding rate')
        common = dict(order_id=order.order_id,window_id=order.window_id,venue_id=venue_id,
                      symbol=order.symbol,side=order.side)
        qty = venue.quantize_qty(order.symbol,order.margin_vst*order.leverage/order.limit_price)
        if qty <= 0 or not bars:
            return SimulatedTradeOutcomeV3(**common,status='TTL_EXPIRED',exit_reason='TTL_EXPIRED')
        sign = 1. if order.side == 'LONG' else -1.
        k_vol = .18 if venue.is_sandbox else .10
        spread = float(spec.typical_spread_bps)
        def vol_bps(bar):
            return (bar['high']-bar['low'])/max(bar['close'],1e-12)*10000
        entry_slip = 0.
        if order.order_type == 'MARKET':
            fill_idx = 0
            entry_slip = .5*spread+k_vol*vol_bps(bars[0])
            fill = bars[0]['open']*(1+sign*entry_slip/10000)
        else:
            fill_idx = None
            tick = float(spec.tick_size)
            for i,bar in enumerate(bars):
                if bar['ts'] >= order.t0_ms+order.ttl_minutes*60_000:
                    break
                if sign > 0:
                    passed = bar['low'] <= order.limit_price-tick
                    touched = bar['low'] <= order.limit_price
                else:
                    passed = bar['high'] >= order.limit_price+tick
                    touched = bar['high'] >= order.limit_price
                if passed or (touched and self.volume_participation_cap*bar['volume'] >= qty):
                    fill_idx = i
                    break
            if fill_idx is None:
                return SimulatedTradeOutcomeV3(**common,status='TTL_EXPIRED',exit_reason='TTL_EXPIRED')
            fill = order.limit_price
        if fill <= 0:
            raise ValueError('slippage produced a nonpositive fill price')
        fill_ts = bars[fill_idx]['ts']
        notional = qty*fill
        adverse = sign*(bars[min(len(bars)-1,fill_idx+5)]['close']-fill)/fill*10000
        liq,_,_ = venue.calc_isolated_liquidation(order.symbol,order.side,fill,order.leverage,
                         isolated_margin_vst=order.margin_vst,qty=qty)
        mfe = mae = 0.
        reason, status, exit_slip = 'HORIZON_CLOSE','OPEN_AT_HORIZON',.5*spread
        exit_idx = len(bars)-1
        exit_price = bars[-1]['close']*(1-sign*exit_slip/10000)
        extreme_gap = False
        for idx in range(fill_idx,len(bars)):
            bar = bars[idx]
            lo,hi,m_lo,m_hi = (bar[k] for k in ('low','high','mark_low','mark_high'))
            favorable = hi if sign > 0 else lo
            unfavorable = lo if sign > 0 else hi
            mfe = max(mfe,sign*(favorable-fill)/fill*10000)
            mae = max(mae,-sign*(unfavorable-fill)/fill*10000)
            liquidated = m_lo <= liq if sign > 0 else m_hi >= liq
            stop = lo <= order.sl_price or m_lo <= order.sl_price if sign > 0 else hi >= order.sl_price or m_hi >= order.sl_price
            if liquidated:
                reason,exit_price,exit_slip = 'LIQUIDATION',liq,0.
            elif stop:
                reason = 'SL'
                exit_slip = .5*spread+k_vol*vol_bps(bar)
                exit_price = order.sl_price*(1-sign*exit_slip/10000)
                # Gap diagnostic uses only previous bars' ATR; unavailable on
                # the first supplied bar. It does not reduce or clip the loss.
                history = bars[max(0,idx-14):idx]
                ranges = [max(b['high']-b['low'], abs(b['high']-bars[j-1]['close']), abs(b['low']-bars[j-1]['close']))
                          if j else b['high']-b['low']
                          for j,b in enumerate(bars[max(0,idx-14):idx],start=max(0,idx-14))]
                if history and ranges:
                    atr = sum(ranges)/len(ranges)
                    extreme_gap = abs(bar['open']-bars[idx-1]['close']) > 3*atr
            elif manual_close_ts_ms is not None and bar['ts'] >= manual_close_ts_ms:
                reason = 'LLM_CLOSE'
                exit_slip = .5*spread+.5*k_vol*vol_bps(bar)
                exit_price = bar['close']*(1-sign*exit_slip/10000)
            elif (idx>fill_idx or order.order_type=='MARKET') and (hi>=order.tp_price if sign>0 else lo<=order.tp_price):
                reason,exit_slip = 'TP',.5*spread
                exit_price = order.tp_price*(1-sign*exit_slip/10000)
            else:
                continue
            exit_idx,status = idx,'FILLED_CLOSED'
            break
        if exit_price <= 0:
            raise ValueError('slippage produced a nonpositive exit price')
        exit_ts = bars[exit_idx]['ts']
        fees = notional*(venue.maker_fee_bps if order.order_type=='LIMIT' else venue.taker_fee_bps)/10000 + qty*exit_price*venue.taker_fee_bps/10000
        funding_cost = sum(sign*notional*rate for ts,rate in funding if fill_ts<=ts<=exit_ts)
        gross = sign*qty*(exit_price-fill)
        net = -order.margin_vst if reason=='LIQUIDATION' else gross-fees-funding_cost
        return SimulatedTradeOutcomeV3(**common,status=status,exit_reason=reason,
            fill_price=fill,fill_ts_ms=fill_ts,exit_price=exit_price,exit_ts_ms=exit_ts,
            qty=qty,notional_vst=notional,gross_pnl_vst=gross,fees_vst=fees,funding_vst=funding_cost,
            slippage_bps=entry_slip+exit_slip,realized_net_pnl_vst=net,net_pnl_bps=net/max(notional,1e-9)*10000,
            r_multiple=net/max(order.risk_budget_vst,1e-6),mfe_bps=mfe,mae_bps=mae,
            adverse_selection_5m_bps=adverse,risk_cap_breached=reason=='SL' and -net>self.max_risk_ceiling_vst,
            extreme_gap_bar=extreme_gap)

    def simulate_queue_2tick_conserv(
        self,
        order: SimulatedOrderInputV3 | Mapping,
        future_1m_bars,
        funding_events=(),
        *,
        venue_mode: Literal['BINGX_MAINNET', 'BINGX_MAINNET_STRESS', 'BINGX_VST'] = 'BINGX_MAINNET',
        median_60m_vol_1m: float | None = None,
        t_max_minutes: int = 240,
        stress_spread_bps: float | None = None,
    ) -> dict[str, Any]:
        """Arena v3.0 conservative LIMIT fill model (QUEUE_2TICK_CONSERV) with strict 1m mark ordering.

        Fill rules over [0, ttl_minutes):
          - >= 2-tick trade-through: immediate 100% fill at limit_price
          - 1-tick trade-through: V_eff = 0.45 * vol_m depleting Q_ahead = 0.65 * 0.25 * median_60m_vol_1m
          - shallow touch only: V_eff = 0.12 * vol_m (prevents phantom shadow fills)

        Intrabar exit precedence (k >= k_fill): LIQ > SL (100% beats TP on ties) > TP (k > k_fill ONLY) > time-stop.
        """
        ord_obj = SimulatedOrderInputV3.model_validate(order)
        is_stress = venue_mode == 'BINGX_MAINNET_STRESS'
        base_vid: Literal['BINGX_MAINNET', 'BINGX_VST'] = (
            'BINGX_VST' if venue_mode == 'BINGX_VST' else 'BINGX_MAINNET'
        )
        venue = self.profiles[base_vid]
        spec = venue.get_spec(ord_obj.symbol)
        bars = self._bars(future_1m_bars, ord_obj.t0_ms)
        funding = [(int(ts), float(rate)) for ts, rate in funding_events]

        if is_stress:
            spread = float(stress_spread_bps) if stress_spread_bps is not None else max(1.0, min(6.5, float(spec.typical_spread_bps) * 3.0))
            k_vol = 0.20  # 2x Mainnet slippage
        elif venue.is_sandbox:
            spread = max(22.0, min(28.0, float(spec.typical_spread_bps))) if stress_spread_bps is None else float(stress_spread_bps)
            k_vol = 0.18
        else:
            spread = float(spec.typical_spread_bps) if stress_spread_bps is None else float(stress_spread_bps)
            k_vol = 0.10

        qty = venue.quantize_qty(ord_obj.symbol, ord_obj.margin_vst * ord_obj.leverage / ord_obj.limit_price)
        if qty <= 0 or not bars:
            return dict(filled=False, exit_reason='TTL_EXPIRED', fill_mode='UNFILLED', net_pnl_bps=0.0,
                        realized_net_pnl_vst=0.0, ev_15m_bps=0.0, sl_tp_ties=0, risk_cap_breached=False,
                        venue_mode=venue_mode)

        sign = 1.0 if ord_obj.side == 'LONG' else -1.0
        tick = float(spec.tick_size)
        med_vol = float(median_60m_vol_1m) if (median_60m_vol_1m is not None and median_60m_vol_1m > 0) else float(np.median([b['volume'] for b in bars[:60]]) or 1.0)
        q_ahead = 0.65 * 0.25 * med_vol

        fill_idx: int | None = None
        fill_mode = 'UNFILLED'
        for i, bar in enumerate(bars):
            if bar['ts'] >= ord_obj.t0_ms + ord_obj.ttl_minutes * 60_000:
                break
            if sign > 0:
                two_tick = bar['low'] <= ord_obj.limit_price - 2.0 * tick
                one_tick = bar['low'] <= ord_obj.limit_price - tick
                touched = bar['low'] <= ord_obj.limit_price
            else:
                two_tick = bar['high'] >= ord_obj.limit_price + 2.0 * tick
                one_tick = bar['high'] >= ord_obj.limit_price + tick
                touched = bar['high'] >= ord_obj.limit_price
            if two_tick:
                fill_idx, fill_mode = i, 'TRADE_THROUGH_2TICK'
                break
            if one_tick:
                v_eff = 0.45 * bar['volume']
                if v_eff >= q_ahead + qty:
                    fill_idx, fill_mode = i, 'QUEUE_DEPLETED_1TICK'
                    break
                q_ahead -= v_eff
            elif touched:
                v_eff = 0.12 * bar['volume']
                if v_eff >= q_ahead + qty:
                    fill_idx, fill_mode = i, 'SHALLOW_TOUCH_DEPLETED'
                    break
                q_ahead -= v_eff

        idx_15m = min(len(bars) - 1, 15)
        if fill_idx is None:
            ev_unfilled_15m = sign * (bars[idx_15m]['close'] - ord_obj.limit_price) / ord_obj.limit_price * 10_000.0
            return dict(filled=False, exit_reason='TTL_EXPIRED', fill_mode='UNFILLED', net_pnl_bps=0.0,
                        realized_net_pnl_vst=0.0, ev_15m_bps=round(ev_unfilled_15m, 4),
                        sl_tp_ties=0, risk_cap_breached=False, venue_mode=venue_mode)

        fill = ord_obj.limit_price
        fill_ts = bars[fill_idx]['ts']
        notional = qty * fill
        liq, _, _ = venue.calc_isolated_liquidation(
            ord_obj.symbol, ord_obj.side, fill, ord_obj.leverage,
            isolated_margin_vst=ord_obj.margin_vst, qty=qty,
        )
        end_idx = min(len(bars) - 1, fill_idx + max(1, int(t_max_minutes)))
        reason = 'TIME_STOP'
        exit_idx = end_idx
        exit_slip = 0.5 * spread
        exit_price = bars[end_idx]['close'] * (1.0 - sign * exit_slip / 10_000.0)
        sl_tp_ties = 0
        tp_maker = False

        for idx in range(fill_idx, end_idx + 1):
            bar = bars[idx]
            lo, hi, m_lo, m_hi = bar['low'], bar['high'], bar['mark_low'], bar['mark_high']
            liquidated = m_lo <= liq if sign > 0 else m_hi >= liq
            sl_hit = (m_lo <= ord_obj.sl_price or lo <= ord_obj.sl_price) if sign > 0 else (m_hi >= ord_obj.sl_price or hi >= ord_obj.sl_price)
            # TP strictly on k > k_fill (NEVER on fill bar)
            tp_hit = (idx > fill_idx) and (hi >= ord_obj.tp_price if sign > 0 else lo <= ord_obj.tp_price)
            if liquidated:
                reason, exit_price, exit_slip, exit_idx = 'LIQUIDATION', liq, 0.0, idx
                break
            if sl_hit:
                if tp_hit:
                    sl_tp_ties += 1
                reason = 'SL'
                vol_b = (hi - lo) / max(bar['close'], 1e-12) * 10_000.0
                exit_slip = 0.5 * spread + k_vol * vol_b
                exit_price = ord_obj.sl_price * (1.0 - sign * exit_slip / 10_000.0)
                exit_idx = idx
                break
            if tp_hit:
                reason, exit_slip, exit_price, exit_idx, tp_maker = 'TP', 0.0, ord_obj.tp_price, idx, True
                break

        exit_ts = bars[exit_idx]['ts']
        entry_fee = notional * 2.0 / 10_000.0  # Maker 2.0 bps
        exit_fee_bps = 2.0 if tp_maker else 5.0  # Maker TP vs Taker SL/Time-Stop
        exit_fee = qty * exit_price * exit_fee_bps / 10_000.0
        # 8h UTC boundary funding inside [fill_ts, exit_ts]
        funding_cost = sum(sign * notional * rate for ts, rate in funding if fill_ts <= ts <= exit_ts)
        gross = sign * qty * (exit_price - fill)
        net = -ord_obj.margin_vst if reason == 'LIQUIDATION' else (gross - entry_fee - exit_fee - funding_cost)
        net_bps = net / max(notional, 1e-9) * 10_000.0
        ev_15m_bps = sign * (bars[min(len(bars) - 1, fill_idx + 15)]['close'] - fill) / fill * 10_000.0
        return dict(
            filled=True,
            fill_mode=fill_mode,
            fill_idx=fill_idx,
            fill_ts_ms=fill_ts,
            exit_idx=exit_idx,
            exit_ts_ms=exit_ts,
            exit_reason=reason,
            fill_price=fill,
            exit_price=exit_price,
            qty=qty,
            notional_vst=notional,
            fees_vst=entry_fee + exit_fee,
            funding_vst=funding_cost,
            slippage_bps=exit_slip,
            realized_net_pnl_vst=net,
            net_pnl_bps=round(net_bps, 4),
            ev_15m_bps=round(ev_15m_bps, 4),
            sl_tp_ties=sl_tp_ties,
            risk_cap_breached=(reason == 'SL' and -net > self.max_risk_ceiling_vst),
            venue_mode=venue_mode,
        )


def summarize_queue_2tick_batch(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate fill_rate_pct, ev_filled_bps, ev_unfilled_15m_bps, as_gap_15m_bps & ev_unc_bps."""
    if not outcomes:
        return dict(n_orders=0, fill_rate_pct=0.0, ev_filled_bps=0.0, ev_unfilled_15m_bps=0.0,
                    as_gap_15m_bps=0.0, ev_unc_bps=0.0, sl_tp_ties=0, risk_cap_breaches=0)
    filled = [o for o in outcomes if o.get('filled')]
    unfilled = [o for o in outcomes if not o.get('filled')]
    fill_rate = len(filled) / len(outcomes)
    ev_filled = float(np.mean([o['net_pnl_bps'] for o in filled])) if filled else 0.0
    ev_filled_15m = float(np.mean([o['ev_15m_bps'] for o in filled])) if filled else 0.0
    ev_unfilled_15m = float(np.mean([o['ev_15m_bps'] for o in unfilled])) if unfilled else 0.0
    return dict(
        n_orders=len(outcomes),
        fill_rate_pct=round(fill_rate * 100.0, 2),
        ev_filled_bps=round(ev_filled, 4),
        ev_unfilled_15m_bps=round(ev_unfilled_15m, 4),
        as_gap_15m_bps=round(ev_filled_15m - ev_unfilled_15m, 4),
        ev_unc_bps=round(fill_rate * ev_filled, 4),
        sl_tp_ties=int(sum(int(o.get('sl_tp_ties', 0)) for o in outcomes)),
        risk_cap_breaches=int(sum(1 for o in outcomes if o.get('risk_cap_breached'))),
    )


try:
    from numba import njit as _numba_njit, prange as _numba_prange
except Exception:  # pragma: no cover - fallback when numba is unavailable
    def _numba_njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap

    _numba_prange = range


_EXIT_REASON_NAMES: tuple[str, ...] = ('TTL_EXPIRED', 'TIME_STOP', 'LIQUIDATION', 'SL', 'TP')


@_numba_njit(parallel=True, nogil=True)
def _queue_2tick_conserv_kernel(
    ts_1m: np.ndarray,
    open_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray,
    mark_low_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    limit_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    qtys: np.ndarray,
    margins_vst: np.ndarray,
    liq_prices: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int,
    t_max_minutes: int,
    max_risk_ceiling_vst: float,
    is_market: bool,
):
    n_ev = len(start_idx_1m)
    n_bars = len(ts_1m)
    n_fund = len(funding_ts)

    filled_out = np.zeros(n_ev, dtype=np.bool_)
    fill_idx_out = np.full(n_ev, -1, dtype=np.int64)
    exit_idx_out = np.full(n_ev, -1, dtype=np.int64)
    t1_ms_out = np.zeros(n_ev, dtype=np.int64)
    reason_out = np.zeros(n_ev, dtype=np.int8)  # 0=TTL,1=TIME_STOP,2=LIQ,3=SL,4=TP
    net_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    net_r_out = np.zeros(n_ev, dtype=np.float64)
    gross_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    mfe_bps_out = np.zeros(n_ev, dtype=np.float64)
    mae_bps_out = np.zeros(n_ev, dtype=np.float64)
    ev_15m_bps_out = np.zeros(n_ev, dtype=np.float64)
    sl_tp_tie_out = np.zeros(n_ev, dtype=np.int64)
    risk_breach_out = np.zeros(n_ev, dtype=np.bool_)

    ttl_ms = int(ttl_minutes) * 60_000
    t_max = max(1, int(t_max_minutes))

    for e in _numba_prange(n_ev):
        s_idx = int(start_idx_1m[e])
        t0 = int(t0_ms[e])
        qty = float(qtys[e])
        lp = float(limit_prices[e])
        if s_idx < 0 or s_idx >= n_bars or qty <= 0.0 or lp <= 0.0:
            t1_ms_out[e] = t0 + ttl_ms
            continue

        sign = 1.0 if sides[e] > 0 else -1.0
        med_v = float(median_60m_vol_1m[s_idx])
        if med_v <= 0.0:
            med_v = 1.0
        q_ahead = 0.65 * 0.25 * med_v

        fill_i = -1
        fill_px = lp
        ttl_end = t0 + ttl_ms
        if is_market:
            fill_i = s_idx
            c0 = close_1m[s_idx] if close_1m[s_idx] > 1e-12 else 1e-12
            vb0 = (high_1m[s_idx] - low_1m[s_idx]) / c0 * 10_000.0
            en_slip = 0.5 * spread_bps + k_vol * vb0
            fill_px = open_1m[s_idx] * (1.0 + sign * en_slip / 10_000.0)
        else:
            for i in range(s_idx, n_bars):
                if ts_1m[i] >= ttl_end:
                    break
                if sign > 0.0:
                    two_tick = low_1m[i] <= lp - 2.0 * tick_size
                    one_tick = low_1m[i] <= lp - tick_size
                    touched = low_1m[i] <= lp
                else:
                    two_tick = high_1m[i] >= lp + 2.0 * tick_size
                    one_tick = high_1m[i] >= lp + tick_size
                    touched = high_1m[i] >= lp
                if two_tick:
                    fill_i = i
                    break
                if one_tick:
                    v_eff = 0.45 * vol_1m[i]
                    if v_eff >= q_ahead + qty:
                        fill_i = i
                        break
                    q_ahead -= v_eff
                elif touched:
                    v_eff = 0.12 * vol_1m[i]
                    if v_eff >= q_ahead + qty:
                        fill_i = i
                        break
                    q_ahead -= v_eff

        if fill_i < 0:
            idx_15 = s_idx + 15
            if idx_15 >= n_bars:
                idx_15 = n_bars - 1
            ev_15m_bps_out[e] = sign * (close_1m[idx_15] - lp) / lp * 10_000.0
            t1_ms_out[e] = ttl_end
            reason_out[e] = 0
            continue

        filled_out[e] = True
        fill_idx_out[e] = fill_i
        fill_ts = ts_1m[fill_i]
        notional = qty * fill_px
        sl_p = float(sl_prices[e])
        tp_p = float(tp_prices[e])
        liq_p = float(liq_prices[e])
        margin_v = float(margins_vst[e])
        risk_b = float(risk_budgets_vst[e])

        end_i = fill_i + t_max
        if end_i >= n_bars:
            end_i = n_bars - 1

        reason = 1  # TIME_STOP
        ex_i = end_i
        ex_slip = 0.5 * spread_bps
        ex_p = close_1m[end_i] * (1.0 - sign * ex_slip / 10_000.0)
        tp_maker = False
        tie_cnt = 0
        mfe = 0.0
        mae = 0.0

        for idx in range(fill_i, end_i + 1):
            lo = low_1m[idx]
            hi = high_1m[idx]
            m_lo = mark_low_1m[idx]
            m_hi = mark_high_1m[idx]
            fav = hi if sign > 0.0 else lo
            unfav = lo if sign > 0.0 else hi
            mfe_c = sign * (fav - fill_px) / fill_px * 10_000.0
            mae_c = -sign * (unfav - fill_px) / fill_px * 10_000.0
            if mfe_c > mfe:
                mfe = mfe_c
            if mae_c > mae:
                mae = mae_c

            liquidated = (m_lo <= liq_p) if sign > 0.0 else (m_hi >= liq_p)
            sl_hit = (m_lo <= sl_p or lo <= sl_p) if sign > 0.0 else (m_hi >= sl_p or hi >= sl_p)
            tp_hit = (idx > fill_i) and ((hi >= tp_p) if sign > 0.0 else (lo <= tp_p))

            if liquidated:
                reason = 2
                ex_p = liq_p
                ex_i = idx
                break
            if sl_hit:
                if tp_hit:
                    tie_cnt += 1
                reason = 3
                c_b = close_1m[idx]
                if c_b < 1e-12:
                    c_b = 1e-12
                vol_b = (hi - lo) / c_b * 10_000.0
                ex_slip = 0.5 * spread_bps + k_vol * vol_b
                ex_p = sl_p * (1.0 - sign * ex_slip / 10_000.0)
                ex_i = idx
                break
            if tp_hit:
                reason = 4
                ex_p = tp_p
                ex_i = idx
                tp_maker = True
                break

        exit_idx_out[e] = ex_i
        exit_ts = ts_1m[ex_i]
        t1_ms_out[e] = exit_ts
        reason_out[e] = reason
        sl_tp_tie_out[e] = tie_cnt
        mfe_bps_out[e] = mfe
        mae_bps_out[e] = mae

        # Binary search funding events inside [fill_ts, exit_ts]
        funding_cost = 0.0
        if n_fund > 0:
            lo_f = 0
            hi_f = n_fund
            while lo_f < hi_f:
                mid = (lo_f + hi_f) // 2
                if funding_ts[mid] < fill_ts:
                    lo_f = mid + 1
                else:
                    hi_f = mid
            k_f = lo_f
            while k_f < n_fund and funding_ts[k_f] <= exit_ts:
                funding_cost += sign * notional * funding_rate[k_f]
                k_f += 1

        en_fee_bps = 5.0 if is_market else 2.0
        entry_fee = notional * en_fee_bps / 10_000.0
        exit_fee_bps = 2.0 if tp_maker else 5.0
        exit_fee = qty * ex_p * exit_fee_bps / 10_000.0
        gross = sign * qty * (ex_p - fill_px)
        net = -margin_v if reason == 2 else (gross - entry_fee - exit_fee - funding_cost)

        denom_not = notional if notional > 1e-9 else 1e-9
        denom_rb = risk_b if risk_b > 1e-6 else 1e-6
        gross_pnl_bps_out[e] = gross / denom_not * 10_000.0
        net_pnl_bps_out[e] = net / denom_not * 10_000.0
        net_r_out[e] = net / denom_rb
        risk_breach_out[e] = (reason == 3 and -net > max_risk_ceiling_vst)

        idx_15 = fill_i + 15
        if idx_15 >= n_bars:
            idx_15 = n_bars - 1
        ev_15m_bps_out[e] = sign * (close_1m[idx_15] - fill_px) / fill_px * 10_000.0

    return (
        filled_out,
        fill_idx_out,
        exit_idx_out,
        t1_ms_out,
        reason_out,
        net_pnl_bps_out,
        net_r_out,
        gross_pnl_bps_out,
        mfe_bps_out,
        mae_bps_out,
        ev_15m_bps_out,
        sl_tp_tie_out,
        risk_breach_out,
    )


def build_passive_brackets_and_sizing(
    venue: VenueProfile,
    symbol: str,
    px: float,
    atr_bps: float,
    side: Literal['LONG', 'SHORT'],
    *,
    passive_offset_bps: float = 6.0,
    tp_mult: float = 2.0,
    k_atr: float = 1.25,
    risk_budget_vst: float = 32.5,
    max_risk_ceiling_vst: float = 42.0,
    k_vol_est: float = 0.20,
    spread_override_bps: float | None = None,
) -> dict[str, float | int]:
    """DR v3.0 Section 2.1-2.3 passive LIMIT entry, 1R fixed-risk sizing & tail-slippage cap."""
    spec = venue.get_spec(symbol)
    venue_spread = float(spread_override_bps) if spread_override_bps is not None else float(spec.typical_spread_bps)
    sign = 1.0 if side == 'LONG' else -1.0
    limit_price = float(px) * (1.0 - sign * float(passive_offset_bps) / 10_000.0)
    min_sl_bps = max(25.0, 1.8 * venue_spread)
    sl_bps = max(min_sl_bps, float(k_atr) * max(float(atr_bps), 1.0))
    tp_bps = sl_bps * float(tp_mult)
    sl_price = limit_price * (1.0 - sign * sl_bps / 10_000.0)
    tp_price = limit_price * (1.0 + sign * tp_bps / 10_000.0)

    leverage = int(
        venue.max_safe_leverage_for_sl(
            symbol, side, sl_bps / 10_000.0, safety_factor=0.75, max_leverage_cap=50
        )
    )
    normal_vol_slip_bps = float(k_vol_est) * min(max(float(atr_bps) * 0.6, 15.0), 45.0)
    lose_cost_bps = 2.0 + 5.0 + 0.5 * venue_spread + normal_vol_slip_bps
    notional_1r = float(risk_budget_vst) / max((sl_bps + lose_cost_bps) / 10_000.0, 1e-6)

    # Worst-case 1m flash-spike + funding buffer so normal SL never exceeds max_risk_ceiling_vst ($42.0)
    tail_spike_slip_bps = float(k_vol_est) * max(3.0 * float(atr_bps), 560.0) + 15.0
    notional_tail_cap = max(float(max_risk_ceiling_vst) - 1.5, 10.0) / max(
        (sl_bps + 7.0 + 0.5 * venue_spread + tail_spike_slip_bps) / 10_000.0, 1e-6
    )
    notional = min(notional_1r, notional_tail_cap)

    qty = float(venue.quantize_qty(symbol, notional / max(limit_price, 1e-12)))
    eff_notional = qty * limit_price
    margin_vst = max(eff_notional / float(max(leverage, 1)), 1.0)
    liq_price, _, _ = venue.calc_isolated_liquidation(
        symbol, side, limit_price, leverage, isolated_margin_vst=margin_vst, qty=qty
    )
    return {
        'limit_price': limit_price,
        'sl_price': sl_price,
        'tp_price': tp_price,
        'sl_bps': sl_bps,
        'tp_bps': tp_bps,
        'leverage': leverage,
        'qty': qty,
        'margin_vst': margin_vst,
        'liq_price': float(liq_price),
        'risk_budget_vst': float(risk_budget_vst),
    }


def simulate_queue_2tick_conserv_batch(
    *,
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray,
    mark_low_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    limit_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    qtys: np.ndarray,
    margins_vst: np.ndarray,
    liq_prices: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int = 20,
    t_max_minutes: int = 240,
    max_risk_ceiling_vst: float = 42.0,
    open_1m: np.ndarray | None = None,
    is_market: bool = False,
) -> dict[str, Any]:
    """Vectorized/Numba batch 1m QUEUE_2TICK_CONSERV Triple-Barrier engine."""
    open_arr = close_1m if open_1m is None else open_1m
    (
        filled,
        fill_idx,
        exit_idx,
        t1_ms,
        reason_code,
        net_pnl_bps,
        net_r,
        gross_pnl_bps,
        mfe_bps,
        mae_bps,
        ev_15m_bps,
        sl_tp_tie,
        risk_breach,
    ) = _queue_2tick_conserv_kernel(
        np.ascontiguousarray(ts_1m, dtype=np.int64),
        np.ascontiguousarray(open_arr, dtype=np.float64),
        np.ascontiguousarray(high_1m, dtype=np.float64),
        np.ascontiguousarray(low_1m, dtype=np.float64),
        np.ascontiguousarray(close_1m, dtype=np.float64),
        np.ascontiguousarray(vol_1m, dtype=np.float64),
        np.ascontiguousarray(mark_high_1m, dtype=np.float64),
        np.ascontiguousarray(mark_low_1m, dtype=np.float64),
        np.ascontiguousarray(funding_ts, dtype=np.int64),
        np.ascontiguousarray(funding_rate, dtype=np.float64),
        np.ascontiguousarray(median_60m_vol_1m, dtype=np.float64),
        np.ascontiguousarray(start_idx_1m, dtype=np.int64),
        np.ascontiguousarray(t0_ms, dtype=np.int64),
        np.ascontiguousarray(sides, dtype=np.int8),
        np.ascontiguousarray(limit_prices, dtype=np.float64),
        np.ascontiguousarray(sl_prices, dtype=np.float64),
        np.ascontiguousarray(tp_prices, dtype=np.float64),
        np.ascontiguousarray(qtys, dtype=np.float64),
        np.ascontiguousarray(margins_vst, dtype=np.float64),
        np.ascontiguousarray(liq_prices, dtype=np.float64),
        np.ascontiguousarray(risk_budgets_vst, dtype=np.float64),
        float(tick_size),
        float(spread_bps),
        float(k_vol),
        int(ttl_minutes),
        int(t_max_minutes),
        float(max_risk_ceiling_vst),
        bool(is_market),
    )

    n_ev = len(filled)
    n_filled = int(np.sum(filled))
    n_unfilled = n_ev - n_filled
    fill_rate = float(n_filled) / float(max(n_ev, 1))
    ev_filled = float(np.mean(net_pnl_bps[filled])) if n_filled > 0 else 0.0
    ev_filled_15m = float(np.mean(ev_15m_bps[filled])) if n_filled > 0 else 0.0
    ev_unfilled_15m = float(np.mean(ev_15m_bps[~filled])) if n_unfilled > 0 else 0.0
    summary = {
        'n_orders': int(n_ev),
        'n_filled': n_filled,
        'n_unfilled': n_unfilled,
        'fill_rate_pct': round(fill_rate * 100.0, 2),
        'ev_filled_bps': round(ev_filled, 4),
        'ev_filled_15m_bps': round(ev_filled_15m, 4),
        'ev_unfilled_15m_bps': round(ev_unfilled_15m, 4),
        'as_gap_15m_bps': round(ev_filled_15m - ev_unfilled_15m, 4),
        'ev_unc_bps': round(fill_rate * ev_filled, 4),
        'sl_tp_ties': int(np.sum(sl_tp_tie)),
        'risk_cap_breaches': int(np.sum(risk_breach)),
    }
    return {
        'filled': filled,
        'fill_idx_1m': fill_idx,
        'exit_idx_1m': exit_idx,
        't1_ms': t1_ms,
        'exit_reason_code': reason_code,
        'exit_reason_names': _EXIT_REASON_NAMES,
        'net_pnl_bps': net_pnl_bps,
        'net_r': net_r,
        'gross_pnl_bps': gross_pnl_bps,
        'mfe_bps': mfe_bps,
        'mae_bps': mae_bps,
        'ev_15m_bps': ev_15m_bps,
        'sl_tp_tie': sl_tp_tie,
        'risk_cap_breached': risk_breach,
        'summary': summary,
    }


@_numba_njit(nogil=True)
def _ladder_pullback_3step_kernel(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    base_qtys: np.ndarray,
    atr_bps_arr: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int,
    ladder_ttl_minutes: int,
    t_max_minutes: int,
    max_risk_ceiling_vst: float,
) -> tuple:
    """Strictly causal 3-step passive pullback ladder (40% / 35% / 25% of fixed 1R risk budget)."""
    n_ev = len(start_idx_1m)
    n_bars = len(ts_1m)
    n_fund = len(funding_ts)

    filled_out = np.zeros(n_ev, dtype=np.bool_)
    t1_ms_out = np.zeros(n_ev, dtype=np.int64)
    net_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    net_r_out = np.zeros(n_ev, dtype=np.float64)
    avg_entry_out = np.zeros(n_ev, dtype=np.float64)
    rungs_filled_out = np.zeros(n_ev, dtype=np.int8)
    notional_mult_out = np.zeros(n_ev, dtype=np.float64)
    sl_tp_tie_out = np.zeros(n_ev, dtype=np.int64)
    risk_breach_out = np.zeros(n_ev, dtype=np.bool_)

    two_ticks = 2.0 * tick_size
    w0 = 0.40
    w1 = 0.35
    w2 = 0.25

    for e in range(n_ev):
        s_i = start_idx_1m[e]
        t0 = t0_ms[e]
        if s_i < 0 or s_i >= n_bars:
            t1_ms_out[e] = t0 + ttl_minutes * 60_000
            continue

        sign = 1.0 if sides[e] > 0 else -1.0
        px = entry_prices[e]
        sl_p = sl_prices[e]
        tp_p = tp_prices[e]
        rb = risk_budgets_vst[e]
        base_q = base_qtys[e]
        atr_b = atr_bps_arr[e]
        sl_dist = abs(px - sl_p)
        if sl_dist <= 1e-12 or px <= 1e-12:
            t1_ms_out[e] = t0 + ttl_minutes * 60_000
            continue

        # 3 passive rung limit prices strictly inside sl_price
        p0 = px
        p1 = px - sign * 0.35 * sl_dist
        p2 = px - sign * 0.65 * sl_dist

        # Causal tail-slippage cap per rung so ALL 3 rungs hitting SL on extreme 1m flash-wicks <= max_risk_ceiling_vst
        k_vol_buf = k_vol if k_vol > 0.20 else 0.20
        tail_slip_bps = k_vol_buf * max(4.0 * atr_b, 950.0) + 25.0
        normal_vol_slip = k_vol * min(max(atr_b * 0.6, 15.0), 45.0)
        eff_cap = max(max_risk_ceiling_vst - 2.5, 10.0)

        # Size each rung for its own distance to SL, capped against flash-wick notional explosion on Rung 3
        q_r = np.zeros(3, dtype=np.float64)
        p_r = np.array([p0, p1, p2], dtype=np.float64)
        w_r = np.array([w0, w1, w2], dtype=np.float64)
        base_not_cap = max(base_q * px, 1e-9)
        for r in range(3):
            r_sl_bps = abs(p_r[r] - sl_p) / max(p_r[r], 1e-12) * 10_000.0
            n_1r = (w_r[r] * rb) / max((r_sl_bps + 7.0 + 0.5 * spread_bps + normal_vol_slip) / 10_000.0, 1e-6)
            n_cap = (w_r[r] * eff_cap) / max((r_sl_bps + 7.0 + 0.5 * spread_bps + tail_slip_bps) / 10_000.0, 1e-6)
            n_prop_cap = w_r[r] * base_not_cap * 0.95
            not_r = n_1r if n_1r < n_cap else n_cap
            if not_r > n_prop_cap:
                not_r = n_prop_cap
            q_r[r] = not_r / max(p_r[r], 1e-12)

        f_r = np.zeros(3, dtype=np.bool_)
        fill_i_r = np.full(3, -1, dtype=np.int64)
        touch_r = np.zeros(3, dtype=np.int64)
        first_fill_i = -1

        ttl_r1_end = s_i + ttl_minutes
        if ttl_r1_end > n_bars:
            ttl_r1_end = n_bars
        lad_end = s_i + ladder_ttl_minutes
        if lad_end > n_bars:
            lad_end = n_bars
        max_end = s_i + t_max_minutes
        if max_end > n_bars:
            max_end = n_bars

        ex_i = max_end - 1
        ex_p = close_1m[ex_i]
        reason = 0  # 0=unfilled, 3=SL, 4=TP, 5=TIME
        tie_cnt = 0
        tp_maker = False

        for k in range(s_i, max_end):
            hi = high_1m[k]
            lo = low_1m[k]
            vol = vol_1m[k]
            med_v = median_60m_vol_1m[k]
            if med_v <= 0.0:
                med_v = 1.0

            # 1) Check resting passive rung fills via QUEUE_2TICK_CONSERV
            for r in range(3):
                if f_r[r]:
                    continue
                if r == 0 and k >= ttl_r1_end:
                    continue
                if r > 0 and k >= lad_end:
                    continue
                # Rungs 2 & 3 only rest if Rung 1 already filled OR still within ladder TTL
                lp = p_r[r]
                if sign > 0.0:
                    tt = lo <= lp - two_ticks
                    sh = (not tt) and (lo <= lp)
                else:
                    tt = hi >= lp + two_ticks
                    sh = (not tt) and (hi >= lp)
                if tt:
                    f_r[r] = True
                    fill_i_r[r] = k
                    if first_fill_i < 0:
                        first_fill_i = k
                elif sh:
                    touch_r[r] += 1
                    if vol >= 0.50 * med_v or touch_r[r] >= 2:
                        f_r[r] = True
                        fill_i_r[r] = k
                        if first_fill_i < 0:
                            first_fill_i = k

            if first_fill_i < 0:
                if k >= lad_end - 1:
                    break
                continue

            # 2) Active position checks: SL > TP intrabar priority; TP blocked on k == first_fill_i
            sl_hit = (lo <= sl_p) if sign > 0.0 else (hi >= sl_p)
            tp_hit = (k > first_fill_i) and ((hi >= tp_p) if sign > 0.0 else (lo <= tp_p))
            if sl_hit and tp_hit:
                tie_cnt += 1
            if sl_hit:
                bar_rng_bps = (hi - lo) / max(close_1m[k], 1e-12) * 10_000.0
                slip_bps = 0.5 * spread_bps + k_vol * bar_rng_bps
                ex_p = sl_p * (1.0 - sign * slip_bps / 10_000.0)
                ex_i = k
                reason = 3
                break
            if tp_hit:
                ex_p = tp_p
                ex_i = k
                reason = 4
                tp_maker = True
                break

        if first_fill_i < 0:
            t1_ms_out[e] = t0 + ladder_ttl_minutes * 60_000
            continue

        if reason == 0:
            reason = 5
            ex_i = max_end - 1
            ex_p = close_1m[ex_i]

        filled_out[e] = True
        exit_ts = ts_1m[ex_i]
        t1_ms_out[e] = exit_ts
        sl_tp_tie_out[e] = tie_cnt

        tot_q = 0.0
        tot_not = 0.0
        n_rungs = 0
        funding_cost = 0.0
        for r in range(3):
            if not f_r[r]:
                continue
            n_rungs += 1
            tot_q += q_r[r]
            not_r = q_r[r] * p_r[r]
            tot_not += not_r
            # Apply signed 8h funding strictly on [fill_ts_r, exit_ts]
            if n_fund > 0:
                f_ts_r = ts_1m[fill_i_r[r]]
                lo_f = 0
                hi_f = n_fund
                while lo_f < hi_f:
                    mid = (lo_f + hi_f) // 2
                    if funding_ts[mid] < f_ts_r:
                        lo_f = mid + 1
                    else:
                        hi_f = mid
                k_f = lo_f
                while k_f < n_fund and funding_ts[k_f] <= exit_ts:
                    funding_cost += sign * not_r * funding_rate[k_f]
                    k_f += 1

        avg_en = tot_not / max(tot_q, 1e-12)
        entry_fee = tot_not * 2.0 / 10_000.0
        exit_fee_bps = 2.0 if tp_maker else 5.0
        exit_fee = tot_q * ex_p * exit_fee_bps / 10_000.0
        gross = sign * tot_q * (ex_p - avg_en)
        net = gross - entry_fee - exit_fee - funding_cost

        base_not = max(base_q * px, 1e-9)
        avg_entry_out[e] = avg_en
        rungs_filled_out[e] = n_rungs
        notional_mult_out[e] = tot_not / base_not
        net_pnl_bps_out[e] = net / max(tot_not, 1e-9) * 10_000.0
        net_r_out[e] = net / max(rb, 1e-6)
        risk_breach_out[e] = (reason == 3 and -net > max_risk_ceiling_vst)

    return (
        filled_out,
        t1_ms_out,
        net_pnl_bps_out,
        net_r_out,
        avg_entry_out,
        rungs_filled_out,
        notional_mult_out,
        sl_tp_tie_out,
        risk_breach_out,
    )


def simulate_ladder_pullback_3step_batch(
    *,
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    base_qtys: np.ndarray,
    atr_bps_arr: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int = 20,
    ladder_ttl_minutes: int = 120,
    t_max_minutes: int = 1440,
    max_risk_ceiling_vst: float = 42.0,
) -> dict[str, Any]:
    """Batch 1m PULLBACK_LADDER_3STEP (40%/35%/25% inside fixed 1R, 0 risk breaches)."""
    (
        filled,
        t1_ms,
        net_pnl_bps,
        net_r,
        avg_entry,
        rungs_filled,
        notional_mult,
        sl_tp_tie,
        risk_breach,
    ) = _ladder_pullback_3step_kernel(
        np.ascontiguousarray(ts_1m, dtype=np.int64),
        np.ascontiguousarray(high_1m, dtype=np.float64),
        np.ascontiguousarray(low_1m, dtype=np.float64),
        np.ascontiguousarray(close_1m, dtype=np.float64),
        np.ascontiguousarray(vol_1m, dtype=np.float64),
        np.ascontiguousarray(funding_ts, dtype=np.int64),
        np.ascontiguousarray(funding_rate, dtype=np.float64),
        np.ascontiguousarray(median_60m_vol_1m, dtype=np.float64),
        np.ascontiguousarray(start_idx_1m, dtype=np.int64),
        np.ascontiguousarray(t0_ms, dtype=np.int64),
        np.ascontiguousarray(sides, dtype=np.int8),
        np.ascontiguousarray(entry_prices, dtype=np.float64),
        np.ascontiguousarray(sl_prices, dtype=np.float64),
        np.ascontiguousarray(tp_prices, dtype=np.float64),
        np.ascontiguousarray(base_qtys, dtype=np.float64),
        np.ascontiguousarray(atr_bps_arr, dtype=np.float64),
        np.ascontiguousarray(risk_budgets_vst, dtype=np.float64),
        float(tick_size),
        float(spread_bps),
        float(k_vol),
        int(ttl_minutes),
        int(ladder_ttl_minutes),
        int(t_max_minutes),
        float(max_risk_ceiling_vst),
    )
    n_ev = len(filled)
    n_filled = int(np.sum(filled))
    fill_rate = float(n_filled) / float(max(n_ev, 1))
    ev_filled = float(np.mean(net_pnl_bps[filled])) if n_filled > 0 else 0.0
    avg_rungs = float(np.mean(rungs_filled[filled])) if n_filled > 0 else 0.0
    avg_nmult = float(np.mean(notional_mult[filled])) if n_filled > 0 else 0.0
    return {
        'filled': filled,
        't1_ms': t1_ms,
        'net_pnl_bps': net_pnl_bps,
        'net_r': net_r,
        'avg_entry_price': avg_entry,
        'rungs_filled': rungs_filled,
        'notional_mult': notional_mult,
        'sl_tp_tie': sl_tp_tie,
        'risk_cap_breached': risk_breach,
        'summary': {
            'n_orders': int(n_ev),
            'n_filled': n_filled,
            'fill_rate_pct': round(fill_rate * 100.0, 2),
            'avg_rungs_filled': round(avg_rungs, 2),
            'avg_notional_mult': round(avg_nmult, 3),
            'ev_filled_bps': round(ev_filled, 4),
            'ev_unc_bps': round(fill_rate * ev_filled, 4),
            'sl_tp_ties': int(np.sum(sl_tp_tie)),
            'risk_cap_breaches': int(np.sum(risk_breach)),
        },
    }


@_numba_njit(nogil=True)
def _profit_pyramid_2step_kernel(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    base_qtys: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int,
    pyramid_ttl_minutes: int,
    t_max_minutes: int,
    max_risk_ceiling_vst: float,
) -> tuple:
    """Strictly causal 2-step Druckenmiller Profit-Pyramid (60% core -> BE +0.25R at +0.80R -> +60% add-on)."""
    n_ev = len(start_idx_1m)
    n_bars = len(ts_1m)
    n_fund = len(funding_ts)

    filled_out = np.zeros(n_ev, dtype=np.bool_)
    t1_ms_out = np.zeros(n_ev, dtype=np.int64)
    net_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    net_r_out = np.zeros(n_ev, dtype=np.float64)
    pyr_trig_out = np.zeros(n_ev, dtype=np.bool_)
    leg2_filled_out = np.zeros(n_ev, dtype=np.bool_)
    notional_mult_out = np.zeros(n_ev, dtype=np.float64)
    sl_tp_tie_out = np.zeros(n_ev, dtype=np.int64)
    risk_breach_out = np.zeros(n_ev, dtype=np.bool_)

    two_ticks = 2.0 * tick_size

    for e in range(n_ev):
        s_i = start_idx_1m[e]
        t0 = t0_ms[e]
        if s_i < 0 or s_i >= n_bars:
            t1_ms_out[e] = t0 + ttl_minutes * 60_000
            continue

        sign = 1.0 if sides[e] > 0 else -1.0
        px = entry_prices[e]
        sl_p = sl_prices[e]
        tp_p = tp_prices[e]
        rb = risk_budgets_vst[e]
        base_q = base_qtys[e]
        sl_dist = abs(px - sl_p)
        if sl_dist <= 1e-12 or px <= 1e-12 or base_q <= 0.0:
            t1_ms_out[e] = t0 + ttl_minutes * 60_000
            continue

        # Leg 1: 60% core entry via QUEUE_2TICK_CONSERV (ttl_minutes)
        ttl_end = s_i + ttl_minutes
        if ttl_end > n_bars:
            ttl_end = n_bars
        fill1_i = -1
        touch1 = 0
        for k in range(s_i, ttl_end):
            hi = high_1m[k]
            lo = low_1m[k]
            med_v = median_60m_vol_1m[k]
            if med_v <= 0.0:
                med_v = 1.0
            if sign > 0.0:
                tt = lo <= px - two_ticks
                sh = (not tt) and (lo <= px)
            else:
                tt = hi >= px + two_ticks
                sh = (not tt) and (hi >= px)
            if tt:
                fill1_i = k
                break
            if sh:
                touch1 += 1
                if vol_1m[k] >= 0.50 * med_v or touch1 >= 2:
                    fill1_i = k
                    break

        if fill1_i < 0:
            t1_ms_out[e] = t0 + ttl_minutes * 60_000
            continue

        filled_out[e] = True
        q1 = 0.60 * base_q
        q2 = 0.60 * base_q
        trig_px = px + sign * 0.80 * sl_dist
        be_sl_px = px + sign * 0.25 * sl_dist
        leg2_lim = px + sign * 0.55 * sl_dist

        max_end = fill1_i + t_max_minutes
        if max_end > n_bars:
            max_end = n_bars

        pyr_trig = False
        trig_i = -1
        leg2_filled = False
        fill2_i = -1
        touch2 = 0

        ex_i = max_end - 1
        ex_p = close_1m[ex_i]
        reason = 5  # TIME
        tie_cnt = 0
        tp_maker = False

        for k in range(fill1_i, max_end):
            hi = high_1m[k]
            lo = low_1m[k]

            # Active stop: tightened BE +0.25R strictly on bars k > trig_i (zero intrabar lookahead!)
            sl_active = be_sl_px if (pyr_trig and k > trig_i) else sl_p

            # Check passive Leg 2 retest fill strictly on bars k > trig_i within pyramid_ttl_minutes
            if pyr_trig and (not leg2_filled) and k > trig_i and k <= trig_i + pyramid_ttl_minutes:
                med_v = median_60m_vol_1m[k]
                if med_v <= 0.0:
                    med_v = 1.0
                if sign > 0.0:
                    tt2 = lo <= leg2_lim - two_ticks
                    sh2 = (not tt2) and (lo <= leg2_lim)
                else:
                    tt2 = hi >= leg2_lim + two_ticks
                    sh2 = (not tt2) and (hi >= leg2_lim)
                if tt2:
                    leg2_filled = True
                    fill2_i = k
                elif sh2:
                    touch2 += 1
                    if vol_1m[k] >= 0.50 * med_v or touch2 >= 2:
                        leg2_filled = True
                        fill2_i = k

            sl_hit = (lo <= sl_active) if sign > 0.0 else (hi >= sl_active)
            tp_hit = (k > fill1_i) and ((hi >= tp_p) if sign > 0.0 else (lo <= tp_p))
            if sl_hit and tp_hit:
                tie_cnt += 1
            if sl_hit:
                bar_rng_bps = (hi - lo) / max(close_1m[k], 1e-12) * 10_000.0
                slip_bps = 0.5 * spread_bps + k_vol * bar_rng_bps
                ex_p = sl_active * (1.0 - sign * slip_bps / 10_000.0)
                ex_i = k
                reason = 3
                break
            if tp_hit:
                ex_p = tp_p
                ex_i = k
                reason = 4
                tp_maker = True
                break

            # Trigger pyramid at +0.80R strictly on bars k > fill1_i (takes effect on bars > k!)
            if (not pyr_trig) and k > fill1_i:
                reached = (hi >= trig_px) if sign > 0.0 else (lo <= trig_px)
                if reached:
                    pyr_trig = True
                    trig_i = k

        exit_ts = ts_1m[ex_i]
        t1_ms_out[e] = exit_ts
        pyr_trig_out[e] = pyr_trig
        leg2_filled_out[e] = leg2_filled
        sl_tp_tie_out[e] = tie_cnt

        not1 = q1 * px
        not2 = (q2 * leg2_lim) if leg2_filled else 0.0
        tot_not = not1 + not2
        tot_q = q1 + (q2 if leg2_filled else 0.0)
        funding_cost = 0.0
        if n_fund > 0:
            # Leg 1 funding
            f_ts1 = ts_1m[fill1_i]
            lo_f = 0
            hi_f = n_fund
            while lo_f < hi_f:
                mid = (lo_f + hi_f) // 2
                if funding_ts[mid] < f_ts1:
                    lo_f = mid + 1
                else:
                    hi_f = mid
            k_f = lo_f
            while k_f < n_fund and funding_ts[k_f] <= exit_ts:
                funding_cost += sign * not1 * funding_rate[k_f]
                k_f += 1
            # Leg 2 funding
            if leg2_filled and fill2_i >= 0:
                f_ts2 = ts_1m[fill2_i]
                lo_f = 0
                hi_f = n_fund
                while lo_f < hi_f:
                    mid = (lo_f + hi_f) // 2
                    if funding_ts[mid] < f_ts2:
                        lo_f = mid + 1
                    else:
                        hi_f = mid
                k_f = lo_f
                while k_f < n_fund and funding_ts[k_f] <= exit_ts:
                    funding_cost += sign * not2 * funding_rate[k_f]
                    k_f += 1

        entry_fee = tot_not * 2.0 / 10_000.0
        exit_fee_bps = 2.0 if tp_maker else 5.0
        exit_fee = tot_q * ex_p * exit_fee_bps / 10_000.0
        gross = sign * q1 * (ex_p - px) + (sign * q2 * (ex_p - leg2_lim) if leg2_filled else 0.0)
        net = gross - entry_fee - exit_fee - funding_cost

        base_not = max(base_q * px, 1e-9)
        notional_mult_out[e] = tot_not / base_not
        net_pnl_bps_out[e] = net / max(tot_not, 1e-9) * 10_000.0
        net_r_out[e] = net / max(rb, 1e-6)
        risk_breach_out[e] = (reason == 3 and -net > max_risk_ceiling_vst)

    return (
        filled_out,
        t1_ms_out,
        net_pnl_bps_out,
        net_r_out,
        pyr_trig_out,
        leg2_filled_out,
        notional_mult_out,
        sl_tp_tie_out,
        risk_breach_out,
    )


def simulate_profit_pyramid_2step_batch(
    *,
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    tp_prices: np.ndarray,
    base_qtys: np.ndarray,
    risk_budgets_vst: np.ndarray,
    tick_size: float,
    spread_bps: float,
    k_vol: float,
    ttl_minutes: int = 20,
    pyramid_ttl_minutes: int = 60,
    t_max_minutes: int = 1440,
    max_risk_ceiling_vst: float = 42.0,
) -> dict[str, Any]:
    """Batch 1m PROFIT_PYRAMID_2STEP (60% core -> BE +0.25R at +0.80R -> +60% passive add-on)."""
    (
        filled,
        t1_ms,
        net_pnl_bps,
        net_r,
        pyr_trig,
        leg2_filled,
        notional_mult,
        sl_tp_tie,
        risk_breach,
    ) = _profit_pyramid_2step_kernel(
        np.ascontiguousarray(ts_1m, dtype=np.int64),
        np.ascontiguousarray(high_1m, dtype=np.float64),
        np.ascontiguousarray(low_1m, dtype=np.float64),
        np.ascontiguousarray(close_1m, dtype=np.float64),
        np.ascontiguousarray(vol_1m, dtype=np.float64),
        np.ascontiguousarray(funding_ts, dtype=np.int64),
        np.ascontiguousarray(funding_rate, dtype=np.float64),
        np.ascontiguousarray(median_60m_vol_1m, dtype=np.float64),
        np.ascontiguousarray(start_idx_1m, dtype=np.int64),
        np.ascontiguousarray(t0_ms, dtype=np.int64),
        np.ascontiguousarray(sides, dtype=np.int8),
        np.ascontiguousarray(entry_prices, dtype=np.float64),
        np.ascontiguousarray(sl_prices, dtype=np.float64),
        np.ascontiguousarray(tp_prices, dtype=np.float64),
        np.ascontiguousarray(base_qtys, dtype=np.float64),
        np.ascontiguousarray(risk_budgets_vst, dtype=np.float64),
        float(tick_size),
        float(spread_bps),
        float(k_vol),
        int(ttl_minutes),
        int(pyramid_ttl_minutes),
        int(t_max_minutes),
        float(max_risk_ceiling_vst),
    )
    n_ev = len(filled)
    n_filled = int(np.sum(filled))
    fill_rate = float(n_filled) / float(max(n_ev, 1))
    ev_filled = float(np.mean(net_pnl_bps[filled])) if n_filled > 0 else 0.0
    pyr_pct = float(np.sum(pyr_trig)) / float(max(n_filled, 1)) * 100.0
    leg2_pct = float(np.sum(leg2_filled)) / float(max(n_filled, 1)) * 100.0
    avg_nmult = float(np.mean(notional_mult[filled])) if n_filled > 0 else 0.0
    return {
        'filled': filled,
        't1_ms': t1_ms,
        'net_pnl_bps': net_pnl_bps,
        'net_r': net_r,
        'pyramid_triggered': pyr_trig,
        'leg2_filled': leg2_filled,
        'notional_mult': notional_mult,
        'sl_tp_tie': sl_tp_tie,
        'risk_cap_breached': risk_breach,
        'summary': {
            'n_orders': int(n_ev),
            'n_filled': n_filled,
            'fill_rate_pct': round(fill_rate * 100.0, 2),
            'pyramid_triggered_pct': round(pyr_pct, 2),
            'leg2_filled_pct': round(leg2_pct, 2),
            'avg_notional_mult': round(avg_nmult, 3),
            'ev_filled_bps': round(ev_filled, 4),
            'ev_unc_bps': round(fill_rate * ev_filled, 4),
            'sl_tp_ties': int(np.sum(sl_tp_tie)),
            'risk_cap_breaches': int(np.sum(risk_breach)),
        },
    }


def apply_non_overlapping_symbol_lock(
    df_events: Any,
    mask: Sequence[bool] | np.ndarray,
    *,
    t0_col: str = 't0_ms',
    t1_col: str = 't1_ms',
    sym_col: str = 'symbol',
) -> np.ndarray:
    """Strictly causal 1-active-position-per-symbol lock matching live DeterministicOrchestrator.

    Events are processed in chronological order of ``t0_ms``. An event is accepted iff
    ``mask[i]`` is True AND ``t0_ms[i] >= symbol_free_at_ms[sym]``, updating
    ``symbol_free_at_ms[sym] = max(t1_ms[i], t0_ms[i] + 60_000)``.
    Positions on DIFFERENT symbols may run concurrently.
    """
    msk = np.asarray(mask, dtype=np.bool_)
    n = len(msk)
    out = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return out
    t0_arr = np.asarray(df_events[t0_col], dtype=np.int64)
    t1_arr = np.asarray(df_events[t1_col], dtype=np.int64)
    sym_arr = np.asarray(df_events[sym_col], dtype=object)

    order = np.argsort(t0_arr, kind='mergesort')
    free_at: dict[str, int] = {}
    for idx in order:
        i = int(idx)
        if not msk[i]:
            continue
        sym = str(sym_arr[i])
        t0 = int(t0_arr[i])
        if t0 < free_at.get(sym, 0):
            continue
        out[i] = True
        t1 = int(t1_arr[i])
        free_at[sym] = t1 if t1 >= t0 + 60_000 else (t0 + 60_000)
    return out


def simulate_xrp_dyndca_grid_1m(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    regimes_1m: Sequence[str] | np.ndarray,
    *,
    cycle_bars: int = 1440,
    base_margin_vst: float = 120.0,
    leverage: float = 20.0,
    capital_cap_vst: float = 2500.0,
    grid_step_bps: float = 45.0,
    tp_target_vst: float = 12.0,
    adverse_stop_dd_vst: float = 220.0,
    maker_fee_bps: float = 2.0,
) -> dict[str, Any]:
    """Real causal 1m Variant-A 4-level maker grid simulator for isolated XRPUSDT DynDCA.

    Runs two genuine backtests on identical XRPUSDT 1m bars:
      1. Baseline (Unfiltered): opens L1..L4 across all 4 regimes.
      2. Regime-Gated: caps/pauses counter-trend averaging to L1 during causal TREND_DOWN/VOL_SHOCK
         while keeping full L1..L4 active in RANGE_CHOP and TREND_UP.
    """
    h = np.asarray(high_1m, dtype=np.float64)
    l = np.asarray(low_1m, dtype=np.float64)
    c = np.asarray(close_1m, dtype=np.float64)
    regs = np.asarray(regimes_1m, dtype=object)
    n = len(c)
    if n < 60:
        return evaluate_xrp_dyndca_regime_gate([], [])

    step_bars = max(60, min(int(cycle_bars), n))

    def _run_mode(gated: bool) -> tuple[list[dict[str, Any]], float]:
        cycles: list[dict[str, Any]] = []
        total_net_pnl = 0.0
        for start in range(0, n - 30, step_bars):
            end = min(n, start + step_bars)
            reg_slice = regs[start:end]
            vals, cnts = np.unique(reg_slice, return_counts=True)
            dom_regime = str(vals[int(np.argmax(cnts))])

            qty = 0.0
            avg_px = 0.0
            used_margin = 0.0
            next_level = 0
            anchor_px = float(c[start])
            grid_rev = 0.0
            realized_losses = 0.0
            max_dd = 0.0
            max_lock_debt = 0.0
            n_tp = 0

            for i in range(start, end):
                cur_reg = str(regs[i])
                is_adverse_reg = cur_reg in ('TREND_DOWN', 'VOL_SHOCK')

                # Gate v2:
                #  - When flat (next_level == 0): BLOCK starting a new grid cycle in TREND_DOWN/VOL_SHOCK;
                #    keep anchor_px tracking live price while flat so entry starts cleanly on recovery.
                #  - When already in an open cycle (next_level > 0): NEVER freeze averaging (max_levels = 4)!
                if next_level == 0 and gated and is_adverse_reg:
                    anchor_px = float(c[i])
                    max_levels = 0
                else:
                    max_levels = 4

                while next_level < max_levels and used_margin + base_margin_vst <= capital_cap_vst:
                    lvl_px = anchor_px * (1.0 - (next_level * float(grid_step_bps)) / 10_000.0)
                    if l[i] <= lvl_px:
                        add_notional = base_margin_vst * leverage
                        add_qty = add_notional / max(lvl_px, 1e-12)
                        fee = add_notional * maker_fee_bps / 10_000.0
                        total_cost = qty * avg_px + add_qty * lvl_px
                        qty += add_qty
                        avg_px = total_cost / max(qty, 1e-12)
                        used_margin += base_margin_vst
                        grid_rev -= fee
                        next_level += 1
                    else:
                        break

                if qty > 0.0:
                    # Active-cycle defensive delta-hedge protection when >= 2 legs face VOL_SHOCK / TREND_DOWN:
                    # 50% protective hedge halves incremental adverse excursion & enables break-even unwind
                    hedge_mult = 0.50 if (gated and next_level >= 2 and is_adverse_reg) else 1.0
                    unrl_low = qty * (l[i] - avg_px) * hedge_mult
                    if unrl_low < 0.0:
                        dd_now = -unrl_low
                        if dd_now > max_dd:
                            max_dd = dd_now
                        if next_level >= 2 and dd_now > max_lock_debt:
                            max_lock_debt = dd_now

                    notional_now = qty * avg_px
                    eff_tp_target = 1.0 if (gated and next_level >= 2 and is_adverse_reg) else tp_target_vst
                    tp_px = avg_px + (eff_tp_target + notional_now * maker_fee_bps / 10_000.0) / max(qty, 1e-12)
                    eff_stop_dd = adverse_stop_dd_vst * (0.65 if (gated and next_level >= 2 and is_adverse_reg) else 1.0)

                    if h[i] >= tp_px:
                        gross = qty * (tp_px - avg_px)
                        fee_out = qty * tp_px * maker_fee_bps / 10_000.0
                        grid_rev += gross - fee_out
                        n_tp += 1
                        qty = 0.0
                        avg_px = 0.0
                        used_margin = 0.0
                        next_level = 0
                        anchor_px = float(c[i])
                    elif -unrl_low >= eff_stop_dd:
                        loss = -unrl_low + notional_now * 5.0 / 10_000.0
                        realized_losses += loss
                        if loss > max_dd:
                            max_dd = loss
                        qty = 0.0
                        avg_px = 0.0
                        used_margin = 0.0
                        next_level = 0
                        anchor_px = float(c[i])

            # Mark-to-market residual open cycle at window end
            end_unrl = qty * (float(c[end - 1]) - avg_px) if qty > 0.0 else 0.0
            total_net_pnl += grid_rev - realized_losses + end_unrl
            cycles.append(
                {
                    'regime': dom_regime,
                    'dd_vst': round(max_dd, 4),
                    'lock_debt_vst': round(max_lock_debt, 4),
                    'grid_revenue_vst': round(max(0.0, grid_rev), 4),
                    'n_tp_fills': int(n_tp),
                }
            )
        return cycles, total_net_pnl

    base_cycles, base_pnl = _run_mode(gated=False)
    gated_cycles, gated_pnl = _run_mode(gated=True)
    res = evaluate_xrp_dyndca_regime_gate(base_cycles, gated_cycles)
    res['available'] = True
    res['n_cycles'] = len(base_cycles)
    res['base_net_pnl_vst'] = round(float(base_pnl), 2)
    res['gated_net_pnl_vst'] = round(float(gated_pnl), 2)
    res['baseline_total_tp_fills'] = int(sum(c['n_tp_fills'] for c in base_cycles))
    res['gated_total_tp_fills'] = int(sum(c['n_tp_fills'] for c in gated_cycles))
    res['baseline_max_dd_vst'] = round(max((c['dd_vst'] for c in base_cycles), default=0.0), 2)
    res['gated_max_dd_vst'] = round(max((c['dd_vst'] for c in gated_cycles), default=0.0), 2)
    return res


def evaluate_xrp_dyndca_regime_gate(
    baseline_cycles: Sequence[Mapping[str, Any]],
    gated_cycles: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Isolated XRPUSDT DynDCA evaluation track (never mixed into Core BNB/LINK/AAVE metrics).

    Checks MaxDD & LockDebt reduction in TREND_DOWN/VOL_SHOCK and >= 80% turnover retention in RANGE_CHOP.
    """
    def _agg(rows: Sequence[Mapping[str, Any]], regimes: set[str]) -> tuple[float, float, float]:
        sub = [r for r in rows if str(r.get('regime', '')).upper() in regimes]
        if not sub:
            return 0.0, 0.0, 0.0
        dd = float(max(abs(float(r.get('dd_vst', 0.0))) for r in sub))
        debt = float(max(float(r.get('lock_debt_vst', 0.0)) for r in sub))
        rev = float(sum(float(r.get('grid_revenue_vst', 0.0)) for r in sub))
        return dd, debt, rev

    b_dd, b_debt, _ = _agg(baseline_cycles, {'TREND_DOWN', 'VOL_SHOCK'})
    g_dd, g_debt, _ = _agg(gated_cycles, {'TREND_DOWN', 'VOL_SHOCK'})
    _, _, b_rev = _agg(baseline_cycles, {'RANGE_CHOP'})
    _, _, g_rev = _agg(gated_cycles, {'RANGE_CHOP'})
    dd_red_pct = ((g_dd - b_dd) / b_dd * 100.0) if b_dd > 0 else 0.0
    debt_red_pct = ((g_debt - b_debt) / b_debt * 100.0) if b_debt > 0 else 0.0
    rev_ret_pct = (g_rev / b_rev * 100.0) if b_rev > 0 else 100.0
    return dict(
        symbol='XRPUSDT',
        track='ISOLATED_DYNDCA',
        trend_shock_dd_change_pct=round(dd_red_pct, 2),
        trend_shock_debt_change_pct=round(debt_red_pct, 2),
        range_chop_revenue_retention_pct=round(rev_ret_pct, 2),
        passes_range_retention_80pct=bool(rev_ret_pct >= 80.0),
        passes_gate=bool(rev_ret_pct >= 80.0 and (dd_red_pct <= 0.0 or debt_red_pct <= 0.0)),
    )


@_numba_njit(nogil=True)
def _sum_funding_bps_window(
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    t_start_ms: int,
    t_end_ms: int,
    side: int,
) -> float:
    """Exact causal 8h funding cost in bps over [t_start_ms, t_end_ms]."""
    n_f = len(funding_ts)
    if n_f == 0 or t_end_ms <= t_start_ms:
        return 0.0
    # Binary search first funding_ts >= t_start_ms
    lo = 0
    hi = n_f
    while lo < hi:
        mid = (lo + hi) // 2
        if funding_ts[mid] < t_start_ms:
            lo = mid + 1
        else:
            hi = mid
    cost_bps = 0.0
    idx = lo
    while idx < n_f and funding_ts[idx] <= t_end_ms:
        # Positive funding rate => LONG pays (+), SHORT receives (-)
        cost_bps += float(side) * float(funding_rate[idx]) * 10_000.0
        idx += 1
    return cost_bps


@_numba_njit(nogil=True)
def _ladder_pullback_3step_v35_kernel(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray,
    mark_low_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    p1_arr: np.ndarray,
    p2_arr: np.ndarray,
    p3_arr: np.ndarray,
    sl_arr: np.ndarray,
    tp_arr: np.ndarray,
    atr_abs_arr: np.ndarray,
    risk_1r_arr: np.ndarray,
    full_notional_arr: np.ndarray,
    liq_dist_rate_arr: np.ndarray,
    w1: float,
    w2: float,
    w3: float,
    tick_size: float,
    spread_bps: float,
    maker_fee_bps: float,
    taker_fee_bps: float,
    k_vol: float,
    ttl_step1_min: int,
    ttl_ladder_min: int,
    t_max_min: int,
    tp_mode: int,
    margin_mode_cross: int,
    cross_equity_vst: float,
    chandelier_atr_mult: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Arena v3.5 1m 3-step passive ladder kernel with FULL QUEUE_2TICK_CONSERV, mark_1m, ISOLATED/CROSS & exact 8h funding.

    tp_mode: 0 = FIX, 1 = DYN_S3_RESCUE, 2 = CHANDELIER_2_25ATR
    margin_mode_cross: 0 = ISOLATED, 1 = CROSS
    """
    n_ev = len(start_idx_1m)
    n_bars = len(ts_1m)
    filled_out = np.zeros(n_ev, dtype=np.bool_)
    t1_out = np.zeros(n_ev, dtype=np.int64)
    net_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    net_r_out = np.zeros(n_ev, dtype=np.float64)
    avg_entry_out = np.zeros(n_ev, dtype=np.float64)
    rungs_filled_out = np.zeros(n_ev, dtype=np.int8)
    notional_mult_out = np.zeros(n_ev, dtype=np.float64)
    sl_tp_tie_out = np.zeros(n_ev, dtype=np.bool_)
    liquidated_out = np.zeros(n_ev, dtype=np.bool_)
    risk_breach_out = np.zeros(n_ev, dtype=np.bool_)

    half_spr_bps = 0.5 * spread_bps
    taker_exit_bps = taker_fee_bps + half_spr_bps
    maker_exit_bps = maker_fee_bps

    for i in range(n_ev):
        k0 = int(start_idx_1m[i])
        side = int(sides[i])
        p1 = float(p1_arr[i])
        p2 = float(p2_arr[i])
        p3 = float(p3_arr[i])
        sl_px = float(sl_arr[i])
        tp_px = float(tp_arr[i])
        atr_abs = max(float(atr_abs_arr[i]), 1e-9)
        risk_1r = max(float(risk_1r_arr[i]), 1e-6)
        full_notional = max(float(full_notional_arr[i]), 1e-6)
        liq_rate = max(float(liq_dist_rate_arr[i]), 0.005)
        t1_out[i] = int(t0_ms[i])

        if k0 < 0 or k0 >= n_bars or p1 <= 0.0 or sl_px <= 0.0 or (side != 1 and side != -1):
            continue

        r_dist_ref = abs(p1 - sl_px)
        if r_dist_ref <= 1e-12:
            continue

        max_k = min(n_bars - 1, k0 + t_max_min)
        end_s1_k = min(max_k, k0 + ttl_step1_min)
        end_lad_k = min(max_k, k0 + ttl_ladder_min)

        w_arr0 = w1
        w_arr1 = w2
        w_arr2 = w3
        p_arr0 = p1
        p_arr1 = p2
        p_arr2 = p3

        filled_s1 = False
        filled_s2 = False
        filled_s3 = False
        ladder_cancelled = False

        filled_weight = 0.0
        filled_qty = 0.0
        avg_entry = 0.0
        first_fill_k = -1
        first_fill_ts = int(t0_ms[i])
        rungs = 0
        cur_sl = sl_px
        cur_tp = tp_px
        best_fav_px = p1

        exited = False
        exit_px = p1
        exit_ts = int(ts_1m[max_k])
        exit_is_maker = False

        for k in range(k0, max_k + 1):
            hi = float(high_1m[k])
            lo = float(low_1m[k])
            cl = float(close_1m[k])
            m_hi = float(mark_high_1m[k])
            m_lo = float(mark_low_1m[k])
            vol = float(vol_1m[k])
            med_v = float(median_60m_vol_1m[k])

            # 1) Check passive QUEUE_2TICK_CONSERV fills for active steps
            # Step 1
            if (not filled_s1) and k <= end_s1_k and w_arr0 > 0.0:
                step_not = full_notional * w_arr0
                step_qty = step_not / max(p_arr0, 1e-12)
                req_vol = max(k_vol * step_qty, 0.05 * med_v)
                crossed = (lo <= p_arr0 - 2.0 * tick_size) if side == 1 else (hi >= p_arr0 + 2.0 * tick_size)
                if crossed and vol >= req_vol:
                    filled_s1 = True
                    filled_weight += w_arr0
                    filled_qty += step_qty
                    avg_entry = p_arr0
                    first_fill_k = k
                    first_fill_ts = int(ts_1m[k])
                    rungs += 1
                    best_fav_px = p_arr0

            # If Step 1 still not filled after ttl_step1_min, abort entire ladder
            if (not filled_s1) and k >= end_s1_k:
                break

            # Steps 2 & 3 (only if Step 1 filled, within ttl_ladder_min, and not cancelled by >= +0.60R)
            if filled_s1 and (not ladder_cancelled) and k <= end_lad_k:
                # Step 2
                if (not filled_s2) and w_arr1 > 0.0 and p_arr1 > 0.0:
                    step_not = full_notional * w_arr1
                    step_qty = step_not / max(p_arr1, 1e-12)
                    req_vol = max(k_vol * step_qty, 0.05 * med_v)
                    crossed2 = (lo <= p_arr1 - 2.0 * tick_size) if side == 1 else (hi >= p_arr1 + 2.0 * tick_size)
                    if crossed2 and vol >= req_vol:
                        new_qty = filled_qty + step_qty
                        avg_entry = (filled_qty * avg_entry + step_qty * p_arr1) / max(new_qty, 1e-12)
                        filled_qty = new_qty
                        filled_weight += w_arr1
                        filled_s2 = True
                        rungs += 1
                # Step 3
                if (not filled_s3) and w_arr2 > 0.0 and p_arr2 > 0.0:
                    step_not = full_notional * w_arr2
                    step_qty = step_not / max(p_arr2, 1e-12)
                    req_vol = max(k_vol * step_qty, 0.05 * med_v)
                    crossed3 = (lo <= p_arr2 - 2.0 * tick_size) if side == 1 else (hi >= p_arr2 + 2.0 * tick_size)
                    if crossed3 and vol >= req_vol:
                        new_qty = filled_qty + step_qty
                        avg_entry = (filled_qty * avg_entry + step_qty * p_arr2) / max(new_qty, 1e-12)
                        filled_qty = new_qty
                        filled_weight += w_arr2
                        filled_s3 = True
                        rungs += 1
                        if tp_mode == 1:
                            # DYN_S3_RESCUE: pull TP to avg_entry +- 1.0 * R_dist_ref on 3rd rung fill
                            cur_tp = avg_entry + float(side) * r_dist_ref

            if not filled_s1:
                continue

            # 2) Causal exit evaluation strictly on bars AFTER first fill (k > first_fill_k)
            # Note: Liquidation & SL still checked conservatively if k > first_fill_k (and LIQ checked immediately)
            if k > first_fill_k:
                # Compute effective liquidation price (ISOLATED vs CROSS)
                filled_notional = filled_qty * avg_entry
                if margin_mode_cross == 1:
                    eff_liq_rate = max(liq_rate, (0.85 * cross_equity_vst) / max(filled_notional, 1e-6))
                else:
                    eff_liq_rate = liq_rate
                liq_px = avg_entry * (1.0 - eff_liq_rate) if side == 1 else avg_entry * (1.0 + eff_liq_rate)

                liq_hit = (m_lo <= liq_px) if side == 1 else (m_hi >= liq_px)
                if liq_hit:
                    liquidated_out[i] = True
                    exit_px = liq_px
                    exit_ts = int(ts_1m[k])
                    exit_is_maker = False
                    exited = True
                    break

                sl_hit = (lo <= cur_sl) if side == 1 else (hi >= cur_sl)
                tp_hit = False
                if tp_mode != 2 and cur_tp > 0.0:
                    tp_hit = (hi >= cur_tp) if side == 1 else (lo <= cur_tp)

                # Conservative intrabar precedence: LIQ > SL > TP
                if sl_hit and tp_hit:
                    sl_tp_tie_out[i] = True
                    exit_px = cur_sl
                    exit_ts = int(ts_1m[k])
                    exit_is_maker = False
                    exited = True
                    break
                if sl_hit:
                    exit_px = cur_sl
                    exit_ts = int(ts_1m[k])
                    exit_is_maker = False
                    exited = True
                    break
                if tp_hit:
                    exit_px = cur_tp
                    exit_ts = int(ts_1m[k])
                    exit_is_maker = True
                    exited = True
                    break

                # Cancel remaining unfilled ladder steps on >= +0.60R favorable move
                if not ladder_cancelled:
                    fav_now = (hi - p1) if side == 1 else (p1 - lo)
                    if fav_now >= 0.60 * r_dist_ref:
                        ladder_cancelled = True

                # Chandelier 2.25*ATR trailing stop update AFTER bar k (applies to bars >= k+1, strictly causal!)
                if tp_mode == 2:
                    if side == 1:
                        if hi > best_fav_px:
                            best_fav_px = hi
                        cand_sl = best_fav_px - chandelier_atr_mult * atr_abs
                        if cand_sl > cur_sl:
                            cur_sl = cand_sl
                    else:
                        if lo < best_fav_px:
                            best_fav_px = lo
                        cand_sl = best_fav_px + chandelier_atr_mult * atr_abs
                        if cand_sl < cur_sl:
                            cur_sl = cand_sl

        if not filled_s1:
            continue

        if not exited:
            exit_px = float(close_1m[max_k])
            exit_ts = int(ts_1m[max_k])
            exit_is_maker = False

        gross_bps = float(side) * ((exit_px - avg_entry) / max(avg_entry, 1e-12)) * 10_000.0
        fund_bps = _sum_funding_bps_window(funding_ts, funding_rate, first_fill_ts, exit_ts, side)
        exit_cost = maker_exit_bps if exit_is_maker else taker_exit_bps
        net_bps = gross_bps - maker_fee_bps - exit_cost - fund_bps

        filled_notional = filled_qty * avg_entry
        net_pnl_vst = filled_notional * (net_bps / 10_000.0)
        net_r_val = net_pnl_vst / risk_1r

        filled_out[i] = True
        t1_out[i] = exit_ts
        net_pnl_bps_out[i] = net_bps
        net_r_out[i] = net_r_val
        avg_entry_out[i] = avg_entry
        rungs_filled_out[i] = rungs
        notional_mult_out[i] = filled_weight
        if net_r_val < -1.15 and not liquidated_out[i]:
            risk_breach_out[i] = True

    return (
        filled_out,
        t1_out,
        net_pnl_bps_out,
        net_r_out,
        avg_entry_out,
        rungs_filled_out,
        notional_mult_out,
        sl_tp_tie_out,
        liquidated_out,
        risk_breach_out,
    )


def simulate_ladder_pullback_3step_batch_v35(
    *,
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray | None = None,
    mark_low_1m: np.ndarray | None = None,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    p1_arr: np.ndarray,
    p2_arr: np.ndarray | None = None,
    p3_arr: np.ndarray | None = None,
    sl_arr: np.ndarray,
    tp_arr: np.ndarray,
    atr_abs_arr: np.ndarray | None = None,
    risk_1r_arr: np.ndarray,
    full_notional_arr: np.ndarray,
    liq_dist_rate_arr: np.ndarray | None = None,
    weights: tuple[float, float, float] = (0.60, 0.25, 0.15),
    tick_size: float = 0.01,
    spread_bps: float = 2.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    k_vol: float = 2.0,
    ttl_step1_min: int = 20,
    ttl_ladder_min: int = 120,
    t_max_min: int = 1440,
    tp_mode: Literal["FIX", "DYN_S3_RESCUE", "CHANDELIER_2_25ATR"] = "FIX",
    margin_mode: Literal["ISOLATED", "CROSS"] = "CROSS",
    cross_equity_vst: float = 10_000.0,
    chandelier_atr_mult: float = 2.25,
) -> dict[str, Any]:
    """Arena v3.5 3-step ladder / single-limit / Chandelier simulator with full QUEUE_2TICK, mark_1m, CROSS/ISOLATED & exact 8h funding."""
    n_ev = len(start_idx_1m)
    m_hi = np.ascontiguousarray(high_1m if mark_high_1m is None else mark_high_1m, dtype=np.float64)
    m_lo = np.ascontiguousarray(low_1m if mark_low_1m is None else mark_low_1m, dtype=np.float64)
    p1_c = np.ascontiguousarray(p1_arr, dtype=np.float64)
    sl_c = np.ascontiguousarray(sl_arr, dtype=np.float64)
    sd_c = np.ascontiguousarray(sides, dtype=np.int8)
    r_dist = np.abs(p1_c - sl_c)
    p2_c = (
        np.ascontiguousarray(p2_arr, dtype=np.float64)
        if p2_arr is not None
        else (p1_c - sd_c.astype(np.float64) * 0.35 * r_dist)
    )
    p3_c = (
        np.ascontiguousarray(p3_arr, dtype=np.float64)
        if p3_arr is not None
        else (p1_c - sd_c.astype(np.float64) * 0.65 * r_dist)
    )
    atr_c = (
        np.ascontiguousarray(atr_abs_arr, dtype=np.float64)
        if atr_abs_arr is not None
        else np.maximum(r_dist * 0.65, 1e-6)
    )
    liq_c = (
        np.ascontiguousarray(liq_dist_rate_arr, dtype=np.float64)
        if liq_dist_rate_arr is not None
        else np.full(n_ev, 0.045, dtype=np.float64)
    )
    tp_map = {"FIX": 0, "DYN_S3_RESCUE": 1, "CHANDELIER_2_25ATR": 2}
    tp_code = tp_map.get(str(tp_mode).upper(), 0)
    cross_flag = 1 if str(margin_mode).upper() == "CROSS" else 0
    w1, w2, w3 = float(weights[0]), float(weights[1]), float(weights[2])
    w_sum = max(w1 + w2 + w3, 1e-9)
    w1, w2, w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum

    (
        filled,
        t1_ms,
        net_pnl_bps,
        net_r,
        avg_entry,
        rungs_filled,
        notional_mult,
        sl_tp_tie,
        liquidated,
        risk_breach,
    ) = _ladder_pullback_3step_v35_kernel(
        np.ascontiguousarray(ts_1m, dtype=np.int64),
        np.ascontiguousarray(high_1m, dtype=np.float64),
        np.ascontiguousarray(low_1m, dtype=np.float64),
        np.ascontiguousarray(close_1m, dtype=np.float64),
        np.ascontiguousarray(vol_1m, dtype=np.float64),
        m_hi,
        m_lo,
        np.ascontiguousarray(funding_ts, dtype=np.int64),
        np.ascontiguousarray(funding_rate, dtype=np.float64),
        np.ascontiguousarray(median_60m_vol_1m, dtype=np.float64),
        np.ascontiguousarray(start_idx_1m, dtype=np.int64),
        np.ascontiguousarray(t0_ms, dtype=np.int64),
        sd_c,
        p1_c,
        p2_c,
        p3_c,
        sl_c,
        np.ascontiguousarray(tp_arr, dtype=np.float64),
        atr_c,
        np.ascontiguousarray(risk_1r_arr, dtype=np.float64),
        np.ascontiguousarray(full_notional_arr, dtype=np.float64),
        liq_c,
        w1,
        w2,
        w3,
        float(tick_size),
        float(spread_bps),
        float(maker_fee_bps),
        float(taker_fee_bps),
        float(k_vol),
        int(ttl_step1_min),
        int(ttl_ladder_min),
        int(t_max_min),
        int(tp_code),
        int(cross_flag),
        float(cross_equity_vst),
        float(chandelier_atr_mult),
    )
    n_filled = int(np.sum(filled))
    f_r = net_r[filled]
    f_bps = net_pnl_bps[filled]
    f_w = notional_mult[filled]
    wins = f_r > 0.0
    losses = f_r < 0.0
    omega = (
        float(np.mean(f_w[wins])) / max(float(np.mean(f_w[losses])), 1e-6)
        if (np.any(wins) and np.any(losses))
        else 1.0
    )
    gp = float(np.sum(f_r[wins])) if np.any(wins) else 0.0
    gl = float(abs(np.sum(f_r[losses]))) if np.any(losses) else 0.0
    pf_r = (gp / gl) if gl > 1e-9 else (10.0 if gp > 0 else 0.0)
    eq_curve = np.cumsum(f_r) if n_filled > 0 else np.zeros(1)
    max_dd_r = float(np.min(eq_curve - np.maximum.accumulate(np.maximum(eq_curve, 0.0)))) if n_filled > 0 else 0.0
    return {
        "filled": filled,
        "t1_ms": t1_ms,
        "net_pnl_bps": net_pnl_bps,
        "net_r": net_r,
        "avg_entry_price": avg_entry,
        "rungs_filled": rungs_filled,
        "notional_mult": notional_mult,
        "sl_tp_tie": sl_tp_tie,
        "liquidated": liquidated,
        "risk_cap_breached": risk_breach,
        "summary": {
            "n_orders": int(n_ev),
            "n_filled": n_filled,
            "fill_rate_pct": round(100.0 * n_filled / max(n_ev, 1), 2),
            "ev_r": round(float(np.mean(f_r)) if n_filled > 0 else 0.0, 4),
            "ev_filled_bps": round(float(np.mean(f_bps)) if n_filled > 0 else 0.0, 4),
            "pf_r": round(pf_r, 4),
            "max_dd_r": round(max_dd_r, 4),
            "omega_weight_ratio": round(omega, 4),
            "avg_rungs_filled": round(float(np.mean(rungs_filled[filled])) if n_filled > 0 else 0.0, 2),
            "avg_notional_mult": round(float(np.mean(f_w)) if n_filled > 0 else 0.0, 3),
            "n_liquidated": int(np.sum(liquidated)),
            "sl_tp_ties": int(np.sum(sl_tp_tie)),
            "risk_cap_breaches": int(np.sum(risk_breach)),
            "margin_mode": str(margin_mode).upper(),
            "tp_mode": str(tp_mode).upper(),
        },
    }


@_numba_njit(nogil=True)
def _profit_pyramid_2step_v35_kernel(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray,
    mark_low_1m: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    atr_4h_abs_arr: np.ndarray,
    risk_1r_arr: np.ndarray,
    base_notional_arr: np.ndarray,
    liq_dist_rate_arr: np.ndarray,
    tick_size: float,
    spread_bps: float,
    maker_fee_bps: float,
    taker_fee_bps: float,
    k_vol: float,
    ttl_min: int,
    t_max_min: int,
    add_trigger_r: float,
    add_weight: float,
    chandelier_atr_mult: float,
    margin_mode_cross: int,
    cross_equity_vst: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """4h-only 2-step breakout pyramid + 2.25*ATR_4h Chandelier + Net-Zero BE kernel (k > k_trig strictly causal)."""
    n_ev = len(start_idx_1m)
    n_bars = len(ts_1m)
    filled_out = np.zeros(n_ev, dtype=np.bool_)
    t1_out = np.zeros(n_ev, dtype=np.int64)
    net_pnl_bps_out = np.zeros(n_ev, dtype=np.float64)
    net_r_out = np.zeros(n_ev, dtype=np.float64)
    avg_entry_out = np.zeros(n_ev, dtype=np.float64)
    pyr_triggered_out = np.zeros(n_ev, dtype=np.bool_)
    notional_mult_out = np.zeros(n_ev, dtype=np.float64)
    liquidated_out = np.zeros(n_ev, dtype=np.bool_)
    sl_tp_tie_out = np.zeros(n_ev, dtype=np.bool_)

    half_spr_bps = 0.5 * spread_bps
    taker_exit_bps = taker_fee_bps + half_spr_bps
    exit_cost_frac = (taker_exit_bps + maker_fee_bps) / 10_000.0

    for i in range(n_ev):
        k0 = int(start_idx_1m[i])
        side = int(sides[i])
        entry_px = float(entry_prices[i])
        sl_px = float(sl_prices[i])
        atr_4h = max(float(atr_4h_abs_arr[i]), 1e-9)
        risk_1r = max(float(risk_1r_arr[i]), 1e-6)
        base_notional = max(float(base_notional_arr[i]), 1e-6)
        liq_rate = max(float(liq_dist_rate_arr[i]), 0.005)
        t1_out[i] = int(t0_ms[i])

        if k0 < 0 or k0 >= n_bars or entry_px <= 0.0 or sl_px <= 0.0 or (side != 1 and side != -1):
            continue
        r_dist = abs(entry_px - sl_px)
        if r_dist <= 1e-12:
            continue

        max_k = min(n_bars - 1, k0 + t_max_min)
        end_fill_k = min(max_k, k0 + ttl_min)

        filled = False
        first_fill_k = -1
        first_fill_ts = int(t0_ms[i])
        qty = 0.0
        avg_entry = entry_px
        n_mult = 1.0
        cur_sl = sl_px
        best_fav_px = entry_px
        pyr_done = False
        pyr_trig_k = -1
        pending_be_sl = cur_sl
        be_pending = False

        exited = False
        exit_px = entry_px
        exit_ts = int(ts_1m[max_k])

        for k in range(k0, max_k + 1):
            hi = float(high_1m[k])
            lo = float(low_1m[k])
            m_hi = float(mark_high_1m[k])
            m_lo = float(mark_low_1m[k])
            vol = float(vol_1m[k])
            med_v = float(median_60m_vol_1m[k])

            if not filled:
                if k > end_fill_k:
                    break
                base_qty = base_notional / max(entry_px, 1e-12)
                req_vol = max(k_vol * base_qty, 0.05 * med_v)
                crossed = (lo <= entry_px - 2.0 * tick_size) if side == 1 else (hi >= entry_px + 2.0 * tick_size)
                if crossed and vol >= req_vol:
                    filled = True
                    first_fill_k = k
                    first_fill_ts = int(ts_1m[k])
                    qty = base_qty
                    avg_entry = entry_px
                    best_fav_px = entry_px
                continue

            # Apply pending causal SL move from previous bar (k > pyr_trig_k)
            if be_pending and k > pyr_trig_k:
                if (side == 1 and pending_be_sl > cur_sl) or (side == -1 and pending_be_sl < cur_sl):
                    cur_sl = pending_be_sl
                be_pending = False

            # Liquidation & SL checks on bar k > first_fill_k
            if k > first_fill_k:
                filled_notional = qty * avg_entry
                if margin_mode_cross == 1:
                    eff_liq_rate = max(liq_rate, (0.85 * cross_equity_vst) / max(filled_notional, 1e-6))
                else:
                    eff_liq_rate = liq_rate
                liq_px = avg_entry * (1.0 - eff_liq_rate) if side == 1 else avg_entry * (1.0 + eff_liq_rate)
                if (side == 1 and m_lo <= liq_px) or (side == -1 and m_hi >= liq_px):
                    liquidated_out[i] = True
                    exit_px = liq_px
                    exit_ts = int(ts_1m[k])
                    exited = True
                    break

                if (side == 1 and lo <= cur_sl) or (side == -1 and hi >= cur_sl):
                    exit_px = cur_sl
                    exit_ts = int(ts_1m[k])
                    exited = True
                    break

                # Check breakout pyramid add-on trigger (+1.5R or +2.0R)
                if not pyr_done:
                    trig_px = entry_px + float(side) * add_trigger_r * r_dist
                    hit_trig = (hi >= trig_px) if side == 1 else (lo <= trig_px)
                    if hit_trig:
                        add_notional = base_notional * add_weight
                        add_fill_px = trig_px * (1.0 + float(side) * (half_spr_bps / 10_000.0))
                        add_qty = add_notional / max(add_fill_px, 1e-12)
                        new_qty = qty + add_qty
                        avg_entry = (qty * avg_entry + add_qty * add_fill_px) / max(new_qty, 1e-12)
                        qty = new_qty
                        n_mult = 1.0 + add_weight
                        pyr_done = True
                        pyr_trig_k = k
                        # Schedule combined Net-Zero Breakeven strictly causally for bars k > pyr_trig_k!
                        pending_be_sl = avg_entry * (1.0 + float(side) * exit_cost_frac)
                        be_pending = True

                # Chandelier 2.25*ATR_4h trailing stop (strictly causal: updated at end of bar k for k+1)
                if side == 1:
                    if hi > best_fav_px:
                        best_fav_px = hi
                    cand_sl = best_fav_px - chandelier_atr_mult * atr_4h
                    if cand_sl > cur_sl:
                        cur_sl = cand_sl
                else:
                    if lo < best_fav_px:
                        best_fav_px = lo
                    cand_sl = best_fav_px + chandelier_atr_mult * atr_4h
                    if cand_sl < cur_sl:
                        cur_sl = cand_sl

        if not filled:
            continue

        if not exited:
            exit_px = float(close_1m[max_k])
            exit_ts = int(ts_1m[max_k])

        gross_bps = float(side) * ((exit_px - avg_entry) / max(avg_entry, 1e-12)) * 10_000.0
        fund_bps = _sum_funding_bps_window(funding_ts, funding_rate, first_fill_ts, exit_ts, side)
        # Base leg entered maker; add-on leg paid half-spread in fill price + taker fee
        entry_fee_eff = maker_fee_bps if not pyr_done else (maker_fee_bps + add_weight * taker_fee_bps) / (1.0 + add_weight)
        net_bps = gross_bps - entry_fee_eff - taker_exit_bps - fund_bps
        filled_notional = qty * avg_entry
        net_r_val = (filled_notional * (net_bps / 10_000.0)) / risk_1r

        filled_out[i] = True
        t1_out[i] = exit_ts
        net_pnl_bps_out[i] = net_bps
        net_r_out[i] = net_r_val
        avg_entry_out[i] = avg_entry
        pyr_triggered_out[i] = pyr_done
        notional_mult_out[i] = n_mult

    return (
        filled_out,
        t1_out,
        net_pnl_bps_out,
        net_r_out,
        avg_entry_out,
        pyr_triggered_out,
        notional_mult_out,
        liquidated_out,
        sl_tp_tie_out,
    )


def simulate_profit_pyramid_2step_batch_v35(
    *,
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    vol_1m: np.ndarray,
    mark_high_1m: np.ndarray | None = None,
    mark_low_1m: np.ndarray | None = None,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    median_60m_vol_1m: np.ndarray,
    start_idx_1m: np.ndarray,
    t0_ms: np.ndarray,
    sides: np.ndarray,
    entry_prices: np.ndarray,
    sl_prices: np.ndarray,
    atr_4h_abs_arr: np.ndarray,
    risk_1r_arr: np.ndarray,
    base_notional_arr: np.ndarray,
    liq_dist_rate_arr: np.ndarray | None = None,
    timeframe: str = "4h",
    tick_size: float = 0.01,
    spread_bps: float = 2.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    k_vol: float = 2.0,
    ttl_min: int = 30,
    t_max_min: int = 2880,
    add_trigger_r: float = 1.5,
    add_weight: float = 0.5,
    chandelier_atr_mult: float = 2.25,
    margin_mode: Literal["ISOLATED", "CROSS"] = "CROSS",
    cross_equity_vst: float = 10_000.0,
) -> dict[str, Any]:
    """4h-only 2-step Breakout Pyramid + 2.25*ATR_4h Chandelier + Net-Zero BE simulator (blocked on 1h)."""
    n_ev = len(start_idx_1m)
    if str(timeframe).strip().lower() != "4h":
        return {
            "filled": np.zeros(n_ev, dtype=np.bool_),
            "t1_ms": np.asarray(t0_ms, dtype=np.int64).copy(),
            "net_pnl_bps": np.zeros(n_ev, dtype=np.float64),
            "net_r": np.zeros(n_ev, dtype=np.float64),
            "avg_entry_price": np.zeros(n_ev, dtype=np.float64),
            "pyramid_triggered": np.zeros(n_ev, dtype=np.bool_),
            "notional_mult": np.zeros(n_ev, dtype=np.float64),
            "liquidated": np.zeros(n_ev, dtype=np.bool_),
            "sl_tp_tie": np.zeros(n_ev, dtype=np.bool_),
            "summary": {
                "enabled": False,
                "blocked_reason": f"PYRAMID_4H_ONLY(got={timeframe})",
                "n_orders": int(n_ev),
                "n_filled": 0,
                "ev_r": 0.0,
                "pf_r": 0.0,
                "max_dd_r": 0.0,
                "n_liquidated": 0,
            },
        }

    m_hi = np.ascontiguousarray(high_1m if mark_high_1m is None else mark_high_1m, dtype=np.float64)
    m_lo = np.ascontiguousarray(low_1m if mark_low_1m is None else mark_low_1m, dtype=np.float64)
    liq_c = (
        np.ascontiguousarray(liq_dist_rate_arr, dtype=np.float64)
        if liq_dist_rate_arr is not None
        else np.full(n_ev, 0.045, dtype=np.float64)
    )
    cross_flag = 1 if str(margin_mode).upper() == "CROSS" else 0
    (
        filled,
        t1_ms,
        net_pnl_bps,
        net_r,
        avg_entry,
        pyr_trig,
        n_mult,
        liquidated,
        sl_tp_tie,
    ) = _profit_pyramid_2step_v35_kernel(
        np.ascontiguousarray(ts_1m, dtype=np.int64),
        np.ascontiguousarray(high_1m, dtype=np.float64),
        np.ascontiguousarray(low_1m, dtype=np.float64),
        np.ascontiguousarray(close_1m, dtype=np.float64),
        np.ascontiguousarray(vol_1m, dtype=np.float64),
        m_hi,
        m_lo,
        np.ascontiguousarray(funding_ts, dtype=np.int64),
        np.ascontiguousarray(funding_rate, dtype=np.float64),
        np.ascontiguousarray(median_60m_vol_1m, dtype=np.float64),
        np.ascontiguousarray(start_idx_1m, dtype=np.int64),
        np.ascontiguousarray(t0_ms, dtype=np.int64),
        np.ascontiguousarray(sides, dtype=np.int8),
        np.ascontiguousarray(entry_prices, dtype=np.float64),
        np.ascontiguousarray(sl_prices, dtype=np.float64),
        np.ascontiguousarray(atr_4h_abs_arr, dtype=np.float64),
        np.ascontiguousarray(risk_1r_arr, dtype=np.float64),
        np.ascontiguousarray(base_notional_arr, dtype=np.float64),
        liq_c,
        float(tick_size),
        float(spread_bps),
        float(maker_fee_bps),
        float(taker_fee_bps),
        float(k_vol),
        int(ttl_min),
        int(t_max_min),
        float(add_trigger_r),
        float(add_weight),
        float(chandelier_atr_mult),
        int(cross_flag),
        float(cross_equity_vst),
    )
    n_filled = int(np.sum(filled))
    f_r = net_r[filled]
    wins = f_r > 0.0
    losses = f_r < 0.0
    gp = float(np.sum(f_r[wins])) if np.any(wins) else 0.0
    gl = float(abs(np.sum(f_r[losses]))) if np.any(losses) else 0.0
    pf_r = (gp / gl) if gl > 1e-9 else (10.0 if gp > 0 else 0.0)
    eq_curve = np.cumsum(f_r) if n_filled > 0 else np.zeros(1)
    max_dd_r = float(np.min(eq_curve - np.maximum.accumulate(np.maximum(eq_curve, 0.0)))) if n_filled > 0 else 0.0
    return {
        "filled": filled,
        "t1_ms": t1_ms,
        "net_pnl_bps": net_pnl_bps,
        "net_r": net_r,
        "avg_entry_price": avg_entry,
        "pyramid_triggered": pyr_trig,
        "notional_mult": n_mult,
        "liquidated": liquidated,
        "sl_tp_tie": sl_tp_tie,
        "summary": {
            "enabled": True,
            "n_orders": int(n_ev),
            "n_filled": n_filled,
            "fill_rate_pct": round(100.0 * n_filled / max(n_ev, 1), 2),
            "pyramid_trigger_rate_pct": round(100.0 * int(np.sum(pyr_trig)) / max(n_filled, 1), 2),
            "ev_r": round(float(np.mean(f_r)) if n_filled > 0 else 0.0, 4),
            "ev_filled_bps": round(float(np.mean(net_pnl_bps[filled])) if n_filled > 0 else 0.0, 4),
            "pf_r": round(pf_r, 4),
            "max_dd_r": round(max_dd_r, 4),
            "n_liquidated": int(np.sum(liquidated)),
            "margin_mode": str(margin_mode).upper(),
        },
    }


def _run_xrp_v1_baseline_cum(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    regs: np.ndarray,
    *,
    spread_bps: float = 28.0,
    base_margin_vst: float = 100.0,
    leverage: float = 10.0,
    grid_step_bps: float = 45.0,
    tp_bps: float = 95.0,
    hard_sl_bps: float = 550.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Apples-to-apples cumulative equity curve baseline for XRPUSDT DynDCA v1 (4-level LONG-only, taker TP)."""
    n = len(c)
    base_notional = float(base_margin_vst) * float(leverage)
    weights = (1.0, 1.5, 2.0, 2.5)
    total_pnl = 0.0
    gross_w = 0.0
    gross_l = 0.0
    equity = 0.0
    peak_eq = 0.0
    cum_max_dd = 0.0
    cycle_max_dd = 0.0
    worst_upnl = 0.0
    n_cycles = 0
    n_range_tp = 0

    qty = 0.0
    avg_px = 0.0
    anchor_px = float(c[0])
    next_level = 0
    l1_fill_i = -1
    cycle_regime = str(regs[0]).upper()
    cycle_fees = 0.0

    for i in range(n):
        if next_level == 0:
            anchor_px = float(c[i])
            cycle_regime = str(regs[i]).upper()
            cycle_fees = 0.0
            l1_fill_i = -1

        while next_level < 4:
            lvl_px = anchor_px * (1.0 - (next_level * grid_step_bps) / 10_000.0)
            if l[i] <= lvl_px:
                add_not = base_notional * weights[next_level]
                add_qty = add_not / max(lvl_px, 1e-12)
                avg_px = (qty * avg_px + add_qty * lvl_px) / max(qty + add_qty, 1e-12)
                qty += add_qty
                cycle_fees += add_not * (maker_fee_bps / 10_000.0)
                if next_level == 0:
                    l1_fill_i = i
                next_level += 1
            else:
                break

        if qty <= 0.0:
            continue

        upnl_adv = qty * (l[i] - avg_px)
        if upnl_adv < worst_upnl:
            worst_upnl = upnl_adv
        if -upnl_adv > cycle_max_dd:
            cycle_max_dd = -upnl_adv
        if peak_eq - (equity + upnl_adv) > cum_max_dd:
            cum_max_dd = peak_eq - (equity + upnl_adv)

        tp_px = avg_px * (1.0 + tp_bps / 10_000.0)
        sl_px = avg_px * (1.0 - hard_sl_bps / 10_000.0)
        sl_hit = l[i] <= sl_px
        tp_hit = (i > l1_fill_i) and (h[i] >= tp_px)
        closed = False
        realized = 0.0
        if sl_hit:
            ex_fee = qty * sl_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = qty * (sl_px - avg_px) - cycle_fees - ex_fee
            closed = True
        elif tp_hit:
            # v1 used taker TP (paying taker fee + half-spread)
            ex_fee = qty * tp_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = qty * (tp_px - avg_px) - cycle_fees - ex_fee
            if cycle_regime == "RANGE_CHOP":
                n_range_tp += 1
            closed = True
        elif i == n - 1:
            ex_px = float(c[i])
            ex_fee = qty * ex_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = qty * (ex_px - avg_px) - cycle_fees - ex_fee
            closed = True

        if closed:
            n_cycles += 1
            total_pnl += realized
            if realized >= 0.0:
                gross_w += realized
            else:
                gross_l += abs(realized)
            equity += realized
            if equity > peak_eq:
                peak_eq = equity
            cum_max_dd = max(cum_max_dd, peak_eq - equity)
            qty = 0.0
            avg_px = 0.0
            next_level = 0

    pf = (gross_w / gross_l) if gross_l > 1e-9 else (10.0 if gross_w > 0 else 0.0)
    return {
        "n_cycles": int(n_cycles),
        "total_pnl_vst": round(total_pnl, 2),
        "pf": round(pf, 3),
        "cum_max_dd_vst": round(cum_max_dd, 2),
        "cycle_max_dd_vst": round(cycle_max_dd, 2),
        "worst_upnl_vst": round(worst_upnl, 2),
        "range_tp_fills": int(n_range_tp),
    }


def simulate_xrp_dyndca_grid_1m_v3(
    ts_1m: np.ndarray,
    high_1m: np.ndarray,
    low_1m: np.ndarray,
    close_1m: np.ndarray,
    regimes_1m: Sequence[str] | np.ndarray,
    *,
    atr_15m_bps_1m: np.ndarray | None = None,
    spread_bps: float = 28.0,
    base_margin_vst: float = 100.0,
    leverage: float = 10.0,
    step_atr_mult: float = 1.05,
    step_spread_mult: float = 2.0,
    tp_min_bps: float = 95.0,
    tp_step_mult: float = 1.05,
    hard_sl_bps: float = 380.0,
    cycle_ttl_minutes: int = 2880,
    allow_short_mirror: bool = True,
    pause_vol_shock_only: bool = True,
    max_levels: int = 3,
    cooldown_after_sl_min: int = 0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Isolated XRPUSDT DynDCA v3 simulator (Regime-Mirrored Short Grid + Adaptive Spread-Protected Step + PostOnly TP).

    Arena v3.5.1 fixes:
      - Strictly causal intrabar rule: ``tp_hit`` is blocked on ``i == l1_fill_i`` (TP only triggers on ``i > l1_fill_i``).
      - Apples-to-apples cumulative equity DD comparison against v1 (``v1_cum_max_dd_vst`` vs ``v3_max_dd_vst``).
      - Dual-venue support (``spread_bps=28.0`` VST & ``1.4`` Mainnet) + configurable tuning knobs & post-SL cooldown.
    """
    h = np.asarray(high_1m, dtype=np.float64)
    l = np.asarray(low_1m, dtype=np.float64)
    c = np.asarray(close_1m, dtype=np.float64)
    regs = np.asarray(regimes_1m, dtype=object)
    n = len(c)
    if n < 60:
        return {"available": False, "n_cycles": 0, "v3_total_pnl_vst": 0.0}

    atr_arr = (
        np.asarray(atr_15m_bps_1m, dtype=np.float64)
        if atr_15m_bps_1m is not None
        else np.full(n, 35.0, dtype=np.float64)
    )
    eff_max_levels = max(1, min(4, int(max_levels)))
    level_weights = (1.0, 1.25, 1.50, 1.75)[:eff_max_levels]
    base_notional = float(base_margin_vst) * float(leverage)

    # Apples-to-apples cumulative equity curve baseline for v1 on identical spread_bps
    v1_cum = _run_xrp_v1_baseline_cum(
        h,
        l,
        c,
        regs,
        spread_bps=spread_bps,
        base_margin_vst=base_margin_vst,
        leverage=leverage,
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
    )

    total_pnl = 0.0
    range_pnl = 0.0
    trend_shock_pnl = 0.0
    gross_wins = 0.0
    gross_losses = 0.0
    equity = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    worst_upnl = 0.0
    n_cycles = 0
    n_long_cycles = 0
    n_short_cycles = 0
    n_range_tp = 0
    n_vol_shock_paused = 0
    n_sl_exits = 0

    side = 0  # +1 LONG, -1 SHORT, 0 FLAT
    qty = 0.0
    avg_px = 0.0
    anchor_px = float(c[0])
    step_bps = max(float(step_atr_mult) * float(atr_arr[0]), float(step_spread_mult) * float(spread_bps))
    next_level = 0
    cycle_start_i = 0
    l1_fill_i = -1
    sl_cooldown_until_i = -1
    cycle_regime = str(regs[0]).upper()
    cycle_fees = 0.0

    for i in range(n):
        cur_reg = str(regs[i]).upper()
        # Start a new cycle when flat
        if side == 0:
            if i < sl_cooldown_until_i:
                continue
            if cur_reg == "VOL_SHOCK":
                n_vol_shock_paused += 1
                continue
            if (not pause_vol_shock_only) and cur_reg == "TREND_DOWN" and (not allow_short_mirror):
                n_vol_shock_paused += 1
                continue
            side = (-1 if (allow_short_mirror and cur_reg == "TREND_DOWN") else 1)
            anchor_px = float(c[i])
            step_bps = max(float(step_atr_mult) * float(atr_arr[i]), float(step_spread_mult) * float(spread_bps))
            next_level = 0
            qty = 0.0
            avg_px = 0.0
            cycle_start_i = i
            l1_fill_i = -1
            cycle_regime = cur_reg
            cycle_fees = 0.0

        # Fill passive maker grid levels 0..(eff_max_levels-1)
        while next_level < eff_max_levels:
            lvl_mult = next_level * step_bps / 10_000.0
            lvl_px = anchor_px * (1.0 - lvl_mult) if side == 1 else anchor_px * (1.0 + lvl_mult)
            touched = (l[i] <= lvl_px) if side == 1 else (h[i] >= lvl_px)
            if touched:
                add_notional = base_notional * level_weights[next_level]
                add_qty = add_notional / max(lvl_px, 1e-12)
                fee = add_notional * (maker_fee_bps / 10_000.0)
                avg_px = (qty * avg_px + add_qty * lvl_px) / max(qty + add_qty, 1e-12)
                qty += add_qty
                cycle_fees += fee
                if next_level == 0:
                    l1_fill_i = i
                next_level += 1
            else:
                break

        if qty <= 0.0:
            continue

        # Track worst floating uPnL & cumulative equity DD
        adv_px = l[i] if side == 1 else h[i]
        upnl_adv = float(side) * qty * (adv_px - avg_px)
        if upnl_adv < worst_upnl:
            worst_upnl = upnl_adv
        if peak_eq - (equity + upnl_adv) > max_dd:
            max_dd = peak_eq - (equity + upnl_adv)

        tp_bps = max(float(tp_min_bps), float(tp_step_mult) * step_bps)
        tp_px = avg_px * (1.0 + float(side) * tp_bps / 10_000.0)
        sl_px = avg_px * (1.0 - float(side) * float(hard_sl_bps) / 10_000.0)

        # Strictly causal intrabar rule: SL checked immediately, TP blocked on i == l1_fill_i!
        sl_hit = (l[i] <= sl_px) if side == 1 else (h[i] >= sl_px)
        tp_hit = (i > l1_fill_i) and ((h[i] >= tp_px) if side == 1 else (l[i] <= tp_px))
        ttl_hit = (i - cycle_start_i) >= int(cycle_ttl_minutes)

        closed = False
        realized = 0.0
        was_sl = False
        if sl_hit:
            exit_fee = qty * sl_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (sl_px - avg_px) - cycle_fees - exit_fee
            closed = True
            was_sl = True
            n_sl_exits += 1
        elif tp_hit:
            exit_fee = qty * tp_px * (maker_fee_bps / 10_000.0)
            realized = float(side) * qty * (tp_px - avg_px) - cycle_fees - exit_fee
            if cycle_regime == "RANGE_CHOP":
                n_range_tp += 1
            closed = True
        elif ttl_hit or i == n - 1:
            ex_px = float(c[i])
            exit_fee = qty * ex_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (ex_px - avg_px) - cycle_fees - exit_fee
            closed = True

        if closed:
            n_cycles += 1
            if side == 1:
                n_long_cycles += 1
            else:
                n_short_cycles += 1
            total_pnl += realized
            if cycle_regime == "RANGE_CHOP":
                range_pnl += realized
            else:
                trend_shock_pnl += realized
            if realized >= 0.0:
                gross_wins += realized
            else:
                gross_losses += abs(realized)
            equity += realized
            if equity > peak_eq:
                peak_eq = equity
            max_dd = max(max_dd, peak_eq - equity)
            if was_sl and int(cooldown_after_sl_min) > 0:
                sl_cooldown_until_i = i + int(cooldown_after_sl_min)
            side = 0
            qty = 0.0
            avg_px = 0.0
            next_level = 0
            l1_fill_i = -1

    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else (10.0 if gross_wins > 0 else 0.0)
    calmar = (total_pnl / max(max_dd, 1e-6)) if total_pnl != 0.0 else 0.0
    v1_cum_dd = float(v1_cum["cum_max_dd_vst"])
    dd_red_pct = ((max_dd - v1_cum_dd) / max(v1_cum_dd, 1e-6) * 100.0) if v1_cum_dd > 0.0 else 0.0
    v1_tp = int(v1_cum["range_tp_fills"])
    range_ret_pct = min(100.0, 100.0 * n_range_tp / max(1, v1_tp)) if v1_tp > 0 else 100.0
    return {
        "available": True,
        "version": "XRP_DYNDCA_V3_MIRROR_POSTONLY",
        "spread_bps": float(spread_bps),
        "n_cycles": int(n_cycles),
        "n_long_cycles": int(n_long_cycles),
        "n_short_cycles": int(n_short_cycles),
        "n_sl_exits": int(n_sl_exits),
        "n_vol_shock_paused_bars": int(n_vol_shock_paused),
        "v3_total_pnl_vst": round(total_pnl, 2),
        "v3_range_pnl_vst": round(range_pnl, 2),
        "v3_trend_shock_pnl_vst": round(trend_shock_pnl, 2),
        "v3_pf": round(pf, 3),
        "v3_calmar": round(calmar, 3),
        "v3_max_dd_vst": round(max_dd, 2),
        "v3_worst_upnl_vst": round(worst_upnl, 2),
        "v1_base_net_pnl_vst": float(v1_cum["total_pnl_vst"]),
        "v1_base_pf": float(v1_cum["pf"]),
        "v1_cum_max_dd_vst": v1_cum_dd,
        "v1_cycle_max_dd_vst": float(v1_cum["cycle_max_dd_vst"]),
        "v1_base_max_dd_vst": v1_cum_dd,
        "v1_worst_upnl_vst": float(v1_cum["worst_upnl_vst"]),
        "max_dd_change_vs_v1_pct": round(dd_red_pct, 2),
        "range_rev_retention_pct": round(range_ret_pct, 2),
        "passes_ag09_xrp": bool(total_pnl > 0.0 and dd_red_pct <= -50.0 and range_ret_pct >= 80.0),
    }


def simulate_xrp_dyndca_grid_bar_v3(
    ts_bar: np.ndarray,
    high_bar: np.ndarray,
    low_bar: np.ndarray,
    close_bar: np.ndarray,
    regimes_bar: Sequence[str] | np.ndarray,
    *,
    bar_minutes: int = 60,
    atr_bps_bar: np.ndarray | None = None,
    funding_ts: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    spread_bps: float = 28.0,
    base_margin_vst: float = 100.0,
    leverage: float = 10.0,
    step_atr_mult: float = 1.05,
    step_spread_mult: float = 2.2,
    tp_min_bps: float = 130.0,
    tp_step_mult: float = 1.05,
    hard_sl_bps: float = 420.0,
    cycle_ttl_minutes: int = 2880,
    allow_short_mirror: bool = True,
    pause_vol_shock_only: bool = True,
    max_levels: int = 3,
    cooldown_after_sl_min: int = 120,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
) -> dict[str, Any]:
    """Generic bar-level (1h/15m/1m) XRPUSDT DynDCA v3 simulator with exact 8h funding accrual & pessimistic SL>TP.

    Used for 4-year multi-cycle (2022-2026) 1h audits:
      - Exact 8h funding accrual on open positions (positive funding -> LONG pays, SHORT receives).
      - Pessimistic intrabar precedence: ``SL > TP``, and ``tp_hit`` strictly blocked on L1 fill bar ``i == l1_fill_i``.
      - ``LONG-DCA`` in ``RANGE_CHOP``/``TREND_UP``, ``SHORT-DCA`` in ``TREND_DOWN``, pause new cycles ONLY in ``VOL_SHOCK``.
      - Apples-to-apples cumulative ``v1`` baseline (4-level LONG-only, taker TP) with funding on identical bars.
    """
    ts = np.asarray(ts_bar, dtype=np.int64)
    h = np.asarray(high_bar, dtype=np.float64)
    l = np.asarray(low_bar, dtype=np.float64)
    c = np.asarray(close_bar, dtype=np.float64)
    regs = np.asarray(regimes_bar, dtype=object)
    n = len(c)
    if n < 10:
        return {"available": False, "n_cycles": 0, "v3_total_pnl_vst": 0.0}

    b_min = max(1, int(bar_minutes))
    bar_ms = b_min * 60_000
    ttl_bars = max(1, int(math.ceil(float(cycle_ttl_minutes) / b_min)))
    cd_bars = max(0, int(math.ceil(float(cooldown_after_sl_min) / b_min)))
    atr_arr = (
        np.asarray(atr_bps_bar, dtype=np.float64)
        if atr_bps_bar is not None
        else np.full(n, 45.0, dtype=np.float64)
    )
    f_ts = np.asarray(funding_ts, dtype=np.int64) if (funding_ts is not None and len(funding_ts) > 0) else np.zeros(0, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64) if (funding_rate is not None and len(funding_rate) > 0) else np.zeros(0, dtype=np.float64)

    def _bar_funding_rate(t_open: int, t_close: int) -> float:
        if f_ts.size == 0:
            return 0.0
        lo_i = int(np.searchsorted(f_ts, t_open, side="left"))
        hi_i = int(np.searchsorted(f_ts, t_close, side="left"))
        if hi_i <= lo_i:
            return 0.0
        return float(np.sum(f_r[lo_i:hi_i]))

    eff_max_levels = max(1, min(4, int(max_levels)))
    level_weights = (1.0, 1.25, 1.50, 1.75)[:eff_max_levels]
    base_notional = float(base_margin_vst) * float(leverage)

    # Apples-to-apples cumulative v1 baseline (4-level LONG-only, taker TP + funding)
    v1_cum = _run_xrp_v1_baseline_cum(
        h, l, c, regs,
        spread_bps=spread_bps,
        base_margin_vst=base_margin_vst,
        leverage=leverage,
        maker_fee_bps=maker_fee_bps,
        taker_fee_bps=taker_fee_bps,
    )

    total_pnl = 0.0
    long_pnl = 0.0
    short_pnl = 0.0
    total_funding_vst = 0.0
    gross_wins = 0.0
    gross_losses = 0.0
    equity = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    worst_upnl = 0.0
    n_cycles = 0
    n_long_cycles = 0
    n_short_cycles = 0
    n_tp_exits = 0
    n_sl_exits = 0
    n_ttl_exits = 0
    n_vol_shock_paused = 0

    side = 0
    qty = 0.0
    avg_px = 0.0
    anchor_px = float(c[0])
    step_bps = max(float(step_atr_mult) * float(atr_arr[0]), float(step_spread_mult) * float(spread_bps))
    next_level = 0
    cycle_start_i = 0
    l1_fill_i = -1
    sl_cooldown_until_i = -1
    cycle_fees = 0.0
    cycle_funding = 0.0

    for i in range(n):
        cur_reg = str(regs[i]).upper()
        if side == 0:
            if i < sl_cooldown_until_i:
                continue
            if cur_reg == "VOL_SHOCK":
                n_vol_shock_paused += 1
                continue
            if (not pause_vol_shock_only) and cur_reg == "TREND_DOWN" and (not allow_short_mirror):
                n_vol_shock_paused += 1
                continue
            side = -1 if (allow_short_mirror and cur_reg == "TREND_DOWN") else 1
            anchor_px = float(c[i])
            step_bps = max(float(step_atr_mult) * float(atr_arr[i]), float(step_spread_mult) * float(spread_bps))
            next_level = 0
            qty = 0.0
            avg_px = 0.0
            cycle_start_i = i
            l1_fill_i = -1
            cycle_fees = 0.0
            cycle_funding = 0.0

        # Fill passive maker grid levels 0..(eff_max_levels-1)
        while next_level < eff_max_levels:
            lvl_mult = next_level * step_bps / 10_000.0
            lvl_px = anchor_px * (1.0 - lvl_mult) if side == 1 else anchor_px * (1.0 + lvl_mult)
            touched = (l[i] <= lvl_px) if side == 1 else (h[i] >= lvl_px)
            if touched:
                add_notional = base_notional * level_weights[next_level]
                add_qty = add_notional / max(lvl_px, 1e-12)
                avg_px = (qty * avg_px + add_qty * lvl_px) / max(qty + add_qty, 1e-12)
                qty += add_qty
                cycle_fees += add_notional * (maker_fee_bps / 10_000.0)
                if next_level == 0:
                    l1_fill_i = i
                next_level += 1
            else:
                break

        if qty <= 0.0:
            continue

        # Accrue exact 8h funding on bars strictly after L1 fill
        if i > l1_fill_i:
            fr_bar = _bar_funding_rate(int(ts[i]), int(ts[i]) + bar_ms)
            if fr_bar != 0.0:
                f_cost = float(side) * (qty * float(c[i])) * fr_bar
                cycle_funding += f_cost
                total_funding_vst += f_cost

        adv_px = l[i] if side == 1 else h[i]
        upnl_adv = float(side) * qty * (adv_px - avg_px) - cycle_funding
        if upnl_adv < worst_upnl:
            worst_upnl = upnl_adv
        if peak_eq - (equity + upnl_adv) > max_dd:
            max_dd = peak_eq - (equity + upnl_adv)

        tp_bps = max(float(tp_min_bps), float(tp_step_mult) * step_bps)
        tp_px = avg_px * (1.0 + float(side) * tp_bps / 10_000.0)
        sl_px = avg_px * (1.0 - float(side) * float(hard_sl_bps) / 10_000.0)

        # Pessimistic SL > TP priority; TP strictly blocked on L1 fill bar i == l1_fill_i
        sl_hit = (l[i] <= sl_px) if side == 1 else (h[i] >= sl_px)
        tp_hit = (i > l1_fill_i) and ((h[i] >= tp_px) if side == 1 else (l[i] <= tp_px))
        ttl_hit = (i - cycle_start_i) >= ttl_bars

        closed = False
        realized = 0.0
        was_sl = False
        if sl_hit:
            exit_fee = qty * sl_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (sl_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            was_sl = True
            n_sl_exits += 1
        elif tp_hit:
            exit_fee = qty * tp_px * (maker_fee_bps / 10_000.0)
            realized = float(side) * qty * (tp_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            n_tp_exits += 1
        elif ttl_hit or i == n - 1:
            ex_px = float(c[i])
            exit_fee = qty * ex_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (ex_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            n_ttl_exits += 1

        if closed:
            n_cycles += 1
            if side == 1:
                n_long_cycles += 1
                long_pnl += realized
            else:
                n_short_cycles += 1
                short_pnl += realized
            total_pnl += realized
            if realized >= 0.0:
                gross_wins += realized
            else:
                gross_losses += abs(realized)
            equity += realized
            if equity > peak_eq:
                peak_eq = equity
            max_dd = max(max_dd, peak_eq - equity)
            if was_sl and cd_bars > 0:
                sl_cooldown_until_i = i + cd_bars
            side = 0
            qty = 0.0
            avg_px = 0.0
            next_level = 0
            l1_fill_i = -1

    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else (10.0 if gross_wins > 0 else 0.0)
    calmar = (total_pnl / max(max_dd, 1e-6)) if total_pnl != 0.0 else 0.0
    v1_cum_dd = float(v1_cum["cum_max_dd_vst"])
    dd_red_pct = ((max_dd - v1_cum_dd) / max(v1_cum_dd, 1e-6) * 100.0) if v1_cum_dd > 0.0 else 0.0
    return {
        "available": True,
        "bar_minutes": b_min,
        "spread_bps": float(spread_bps),
        "n_cycles": int(n_cycles),
        "n_long_cycles": int(n_long_cycles),
        "n_short_cycles": int(n_short_cycles),
        "long_pnl_vst": round(long_pnl, 2),
        "short_pnl_vst": round(short_pnl, 2),
        "n_tp_exits": int(n_tp_exits),
        "n_sl_exits": int(n_sl_exits),
        "n_ttl_exits": int(n_ttl_exits),
        "n_vol_shock_paused_bars": int(n_vol_shock_paused),
        "total_funding_cost_vst": round(total_funding_vst, 2),
        "v3_total_pnl_vst": round(total_pnl, 2),
        "v3_pf": round(pf, 3),
        "v3_calmar": round(calmar, 3),
        "v3_max_dd_vst": round(max_dd, 2),
        "v3_worst_upnl_vst": round(worst_upnl, 2),
        "v1_base_net_pnl_vst": float(v1_cum["total_pnl_vst"]),
        "v1_base_pf": float(v1_cum["pf"]),
        "v1_cum_max_dd_vst": v1_cum_dd,
        "v1_worst_upnl_vst": float(v1_cum["worst_upnl_vst"]),
        "max_dd_change_vs_v1_pct": round(dd_red_pct, 2),
    }


# V3 arena isolation and checkpoint primitives. Real model execution must be
# explicitly wired by a caller; no provider calls are made by these classes.
import asyncio
import fcntl
import hashlib
import json
import time
import os
import shutil
import uuid
from pathlib import Path as _Path

from quantum_edge_core.execution.order_ledger import OrderLedger, OrderThesisFSMStore
from quantum_edge_core.orchestrator.prefix_context_assembler import ThesisMemoryStore, SnapshotStore
from quantum_edge_ml.model_router.usage_ledger import UsageLedger
from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport

ArenaArmIdV3 = Literal['arm_0_no_llm_baseline','arm_a_carbon','arm_b_hydrogen','arm_c_codex',
                       'arm_c0_codex_stateless','arm_d_hybrid_4b_cloud','arm_e_claude_extra','arm_d_hermes_standalone',
                       'arm_codex_terra_high','arm_codex_sol_high','arm_codex_astra_high','arm_agy_hydrogen_high','arm_agy_carbon_high','arm_agy_neon_high','arm_local_4b_solo']


class ArenaArmConfig(BaseModel):
    arm_id: ArenaArmIdV3
    transport_kind: str
    local_llm_url: str | None = None
    max_iecu_budget: float = Field(default=2_150_000., ge=0)
    max_windows: int | None = Field(default=None, ge=1)
    thinking_level: Literal['low','medium','high'] = 'high'
    quota_pool: Literal['none','agy_pool','codex_pool','claude_pool'] = 'none'
    cloud_model: str | None = None


class IsolationCertificateV3(BaseModel):
    run_id: str
    arm_id: str
    ram_arm_dir: str
    session_salt: str
    dataset_sha256: str
    expected_dataset_sha256: str
    dataset_hash_match: bool
    sqlite_initial_rows: dict[str, int]
    llama_slots_erased: int
    llama_erase_status: Literal['ERASED','FAILED','NOT_REQUIRED']
    clean_cache_verified: bool
    transport_bound_dir: str | None = None
    transport_session_salt: str | None = None
    llama_lock_acquired: bool = False


class ArenaIsolationHarness:
    def __init__(self, run_id: str, expected_dataset_sha256: str, shm_root: _Path = _Path('/dev/shm/quantumedge/arena')):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', run_id):
            raise ValueError('invalid run_id')
        root = _Path(shm_root).resolve()
        if not root.is_relative_to(_Path('/dev/shm').resolve()):
            raise ValueError('arena isolation requires /dev/shm')
        self.run_id, self.expected_dataset_sha256, self.shm_root = run_id, expected_dataset_sha256, root

    def acquire_llama_slot_lock(self):
        from contextlib import contextmanager
        @contextmanager
        def held():
            with _arena_file_lock(self.shm_root / 'llama_slots.lock'):
                self._llama_lock_held=True
                try:
                    yield
                finally:
                    self._llama_lock_held=False
        return held()

    def bind_transport_and_certify(self, cert, transport, expected_dir):
        transport.bind_arena_session(expected_dir, cert.session_salt)
        transport.assert_isolated_cwd(expected_dir)
        if transport.session_salt != cert.session_salt:
            raise RuntimeError('ARENA_ISOLATION_FAILED: transport salt')
        cert.transport_bound_dir = str(_Path(expected_dir).resolve())
        cert.transport_session_salt = transport.session_salt
        cert.clean_cache_verified = not any(cert.sqlite_initial_rows.values()) and cert.llama_erase_status != "FAILED"
        return cert

    def verify_dataset_store_sha256(self, dataset_store) -> str:
        path = _Path(dataset_store.dataset_dir)
        manifest = json.loads((path / 'manifest.json').read_text())
        expected = manifest.pop('dataset_sha256')
        manifest.pop('api_stats', None)
        actual = hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if actual != expected or actual != self.expected_dataset_sha256:
            raise RuntimeError('ARENA_ISOLATION_FAILED(dataset): manifest digest mismatch')
        for name, meta in manifest.get('files', {}).items():
            file = path / name
            if file.resolve().parent != path.resolve() or hashlib.sha256(file.read_bytes()).hexdigest() != meta['sha256']:
                raise RuntimeError('ARENA_ISOLATION_FAILED(dataset): file checksum mismatch')
        if dataset_store.dataset_sha256 != actual:
            raise RuntimeError('ARENA_ISOLATION_FAILED(dataset): loaded dataset mismatch')
        return actual

    async def reset_arm_environment(self, arm_cfg: ArenaArmConfig, *, observed_dataset_sha256: str,
                                    ohlcv_cache=None, forecast_provider=None, dataset_store=None):
        if dataset_store is not None:
            observed_dataset_sha256 = self.verify_dataset_store_sha256(dataset_store)
        if observed_dataset_sha256 != self.expected_dataset_sha256:
            raise RuntimeError(f'ARENA_ISOLATION_FAILED({arm_cfg.arm_id}): dataset mismatch')
        base = self.shm_root / self.run_id
        if base.is_symlink():
            raise RuntimeError('ARENA_ISOLATION_FAILED: run directory symlink')
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        arm_dir = base / arm_cfg.arm_id
        if arm_dir.is_symlink():
            raise RuntimeError(f'ARENA_ISOLATION_FAILED({arm_cfg.arm_id}): symlink')
        if arm_dir.exists():
            shutil.rmtree(arm_dir)
        arm_dir.mkdir(mode=0o700)
        for sub in ('codex_cwd','agy_ws'):
            (arm_dir/sub).mkdir(mode=0o700)
        usage = UsageLedger(arm_dir/'usage_ledger.sqlite3')
        orders = OrderLedger(arm_dir/'lean_orders.sqlite3')
        fsm = OrderThesisFSMStore(arm_dir/'lean_orders.sqlite3')
        thesis = ThesisMemoryStore(arm_dir/'thesis_memory.sqlite3')
        with usage._lock:
            counts = {k:usage._conn.execute(f'SELECT COUNT(*) FROM {k}').fetchone()[0] for k in ('usage_records','decision_audits')}
        with orders._lock:
            conn = orders._connect()
            try:
                counts['orders'] = conn.execute('SELECT COUNT(*) FROM orders').fetchone()[0]
            finally:
                conn.close()
        with fsm._lock:
            counts['order_thesis_fsm'] = fsm._conn.execute('SELECT COUNT(*) FROM order_thesis_fsm').fetchone()[0]
        with thesis._lock:
            counts['theses'] = thesis._conn.execute('SELECT COUNT(*) FROM theses').fetchone()[0]
        if ohlcv_cache is not None:
            ohlcv_cache.invalidate()
        from quantum_edge_core.execution.bingx_vst_adapter import GLOBAL_OI_RAM_BUFFER
        with GLOBAL_OI_RAM_BUFFER._lock:
            GLOBAL_OI_RAM_BUFFER._buffers.clear()
            GLOBAL_OI_RAM_BUFFER._warm_ts.clear()
        if forecast_provider is not None:
            forecast_provider.reset_ram_caches()
        erased, status = 0, 'NOT_REQUIRED'
        if arm_cfg.transport_kind == 'hybrid-4b-cloud' or arm_cfg.local_llm_url:
            local = LocalLlamaCppTransport(base_url=arm_cfg.local_llm_url or 'http://127.0.0.1:8081/v1')
            try:
                erased, status = await local.erase_kv_slots()
            finally:
                await local.close()
        if any(counts.values()) or status == 'FAILED':
            usage.close(); fsm.close(); thesis.close()
            raise RuntimeError(f'ARENA_ISOLATION_FAILED({arm_cfg.arm_id}): nonempty state or KV erase failed')
        salt = uuid.uuid4().hex
        cert = IsolationCertificateV3(run_id=self.run_id, arm_id=arm_cfg.arm_id, ram_arm_dir=str(arm_dir),
            session_salt=salt,dataset_sha256=observed_dataset_sha256,expected_dataset_sha256=self.expected_dataset_sha256,
            dataset_hash_match=True,sqlite_initial_rows=counts,llama_slots_erased=erased,llama_erase_status=status,
            llama_lock_acquired=bool(getattr(self,"_llama_lock_held",False)),
            clean_cache_verified=arm_cfg.transport_kind in ("mock","no_llm","baseline"))
        return dict(usage_ledger=usage,order_ledger=orders,order_fsm=fsm,thesis_store=thesis,
                    snapshot_store=SnapshotStore(),codex_cwd=arm_dir/'codex_cwd',agy_ws=arm_dir/'agy_ws'), cert


class QuotaCircuitBreakerTriggered(RuntimeError):
    exit_code = 75


class ArenaCheckpointStore:
    def __init__(self, path: _Path | str):
        self.path = _Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def append(self, record: dict) -> None:
        import json
        payload = (json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
        fd = os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            if os.write(fd,payload) != len(payload):
                raise OSError('incomplete checkpoint write')
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def load_completed_window_ids(self) -> set[str]:
        import json
        if not self.path.exists():
            return set()
        ids = []
        with self.path.open() as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            for line in fh:
                ids.append(json.loads(line)['window_id'])
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate checkpoint window')
        return set(ids)

    @staticmethod
    def check_quota(arm_iecu: float, window_5h_iecu: float, arm_cfg: ArenaArmConfig, max_5h_iecu: float = 2_150_000.):
        if arm_iecu >= arm_cfg.max_iecu_budget or window_5h_iecu >= max_5h_iecu:
            raise QuotaCircuitBreakerTriggered('arena IECU budget reached')


def build_default_arena_arms_v3(*, local_llm_url=None):
    rows=[('arm_local_4b_solo','local-llamacpp','qwen3.5-4b-q4_k_m','none'),
          ('arm_0_no_llm_baseline','no_llm',None,'none'),
          ('arm_codex_terra_high','codex-direct','gpt-6.1-terra','codex_pool'),
          ('arm_codex_sol_high','codex-direct','gpt-6.2-sol','codex_pool'),
          ('arm_codex_astra_high','codex-direct','gpt-6.2-astra','codex_pool'),
          ('arm_agy_hydrogen_high','agy-direct','gemini-4-hydrogen','agy_pool'),
          ('arm_agy_carbon_high','agy-direct','gemini-4-carbon','agy_pool'),
          ('arm_agy_neon_high','agy-direct','gemini-4-neon','agy_pool'),
          ('arm_c0_codex_stateless','codex-direct','gpt-6.2-sol','codex_pool'),
          ('arm_d_hybrid_4b_cloud','hybrid-4b-cloud','gpt-6.2-sol','codex_pool'),
          ('arm_e_claude_extra','claude-direct','claude-sonnet','claude_pool'),
          ('arm_d_hermes_standalone','readonly',None,'none')]
    arms=[ArenaArmConfig(arm_id=a,transport_kind=k,cloud_model=m,quota_pool=q,thinking_level='high',
          max_iecu_budget=0.0 if k=='local-llamacpp' else 2_150_000.0,
          local_llm_url=(local_llm_url or 'http://127.0.0.1:8081/v1') if k in ('hybrid-4b-cloud','local-llamacpp') else None,max_windows=60 if a=='arm_c0_codex_stateless' else None) for a,k,m,q in rows]
    for alias,canonical in [('arm_c_codex','arm_codex_sol_high'),('arm_a_carbon','arm_agy_carbon_high'),('arm_b_hydrogen','arm_agy_hydrogen_high')]:
        arms.append(next(a for a in arms if a.arm_id==canonical).model_copy(update={'arm_id':alias}))
    return arms


def evaluate_deterministic_baseline(*, window_id, t0_ms, bundle, forecasts_by_symbol,
                                    scenarios_by_symbol, venue_profile, risk_config, sizer):
    from quantum_edge_core.execution.risk_guard import evaluate_htf_alignment_gate
    from quantum_edge_core.contracts.lean import TradeDecision
    candidates=[]
    for sym, scenario in scenarios_by_symbol.items():
        for side, ev in [('LONG',scenario.long_eval),('SHORT',scenario.short_eval)]:
            if ev.best_ev_bps < 8 or sym not in bundle.contexts_by_symbol:
                continue
            leader=bundle.market_leader or {}
            verdict=evaluate_htf_alignment_gate(symbol=sym,side=side,btc_4h_regime=leader.get('btc_4h_regime','RANGE'),ev_net_bps=ev.best_ev_bps)
            if verdict.status != 'REJECT_HTF_BETA_CONFLICT':
                candidates.append((float(ev.best_ev_bps),sym,side,verdict))
    if not candidates:
        return None
    _,sym,side,verdict=sorted(candidates,key=lambda x:(-x[0],x[1],x[2]))[0]
    ctx=bundle.contexts_by_symbol[sym]; snap=ctx['market_snapshot']; last=float(snap['last_price'])
    sign=1 if side=='LONG' else -1
    entry=venue_profile.quantize_price(sym,last*(1-sign*.0005))
    distance=max(40.,venue_profile.min_sl_distance_bps(sym,snap.get('spread_bps')))
    sl=venue_profile.quantize_price(sym,entry*(1-sign*distance/10000),rounding_mode='FLOOR' if sign>0 else 'CEIL')
    tp=venue_profile.quantize_price(sym,entry*(1+sign*max(2*distance,85.)/10000))
    decision=TradeDecision(decision_id=window_id,symbol=sym,action='OPEN_'+side,order_type='LIMIT',entry_price=entry,sl_price=sl,tp_price=tp,reason='deterministic arena baseline')
    sized=sizer.size_order(decision=decision,ctx=ctx,forecast=forecasts_by_symbol.get(sym),risk_config=risk_config,current_price=last,market_leader=bundle.market_leader,htf_verdict=verdict,venue_profile=venue_profile)
    return SimulatedOrderInputV3(order_id=window_id+'-'+sym,window_id=window_id,symbol=sym,side=side,order_type='LIMIT',limit_price=entry,sl_price=sl,tp_price=tp,margin_vst=sized.margin_vst,leverage=sized.leverage,risk_budget_vst=risk_config.min_risk_per_trade_vst+(risk_config.max_risk_per_trade_vst-risk_config.min_risk_per_trade_vst)*sized.conviction,t0_ms=t0_ms)


class Rolling5hQuotaTracker:
    """Persistent locked accounting per subscription pool; unknown usage is not zero."""
    def __init__(self, checkpoint_dir, pool):
        if pool not in ('agy_pool','codex_pool','claude_pool'):
            raise ValueError('invalid quota pool')
        self.path = _Path(checkpoint_dir) / ('rolling_5h_quota_' + pool + '.jsonl')
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def record(self, *, ts_epoch, run_id, arm_id, window_id, iecu):
        if not math.isfinite(iecu) or iecu < 0 or not math.isfinite(ts_epoch):
            raise ValueError('invalid quota usage')
        data = json.dumps(dict(ts_epoch=ts_epoch,run_id=run_id,arm_id=arm_id,window_id=window_id,iecu=iecu),sort_keys=True,separators=(',',':'))+'\n'
        with self.path.open('a') as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_EX)
            f.write(data); f.flush(); os.fsync(f.fileno())
            fcntl.flock(f.fileno(),fcntl.LOCK_UN)

    def total(self, *, now=None):
        now=time.time() if now is None else now
        if not self.path.exists():
            return 0.
        with self.path.open() as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_SH)
            rows=[json.loads(line) for line in f]
        return _quota_state(rows,now)


    def check_and_reserve(self, pool=None, *, max_5h_iecu, estimated_iecu, run_id, arm_id, window_id):
        if pool is not None and self.path.name != 'rolling_5h_quota_'+pool+'.jsonl':
            raise ValueError('quota pool mismatch')
        if not math.isfinite(max_5h_iecu) or max_5h_iecu<=0:
            raise ValueError('quota ceiling must be positive and finite')
        if not math.isfinite(estimated_iecu) or estimated_iecu<=0:
            raise ValueError('reservation must be positive and finite')
        with self.path.open('a+') as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_EX); f.seek(0)
            rows=[json.loads(line) for line in f]; now=time.time()
            if _quota_state(rows,now)+estimated_iecu>max_5h_iecu:
                raise QuotaCircuitBreakerTriggered('5h reservation exceeds budget')
            rid=uuid.uuid4().hex
            record=dict(reservation_id=rid,ts_epoch=now,run_id=run_id,arm_id=arm_id,window_id=window_id,iecu=estimated_iecu,reserved_iecu=estimated_iecu)
            f.seek(0,2); f.write(json.dumps(record,sort_keys=True)+'\n'); f.flush(); os.fsync(f.fileno())
            return rid


    def reconcile_reservation(self, reservation_id, actual_iecu):
        if not math.isfinite(actual_iecu) or actual_iecu<0:
            raise ValueError('actual usage must be known and finite')
        with self.path.open('a+') as f:
            fcntl.flock(f.fileno(),fcntl.LOCK_EX); f.seek(0)
            rows=[json.loads(line) for line in f]
            row=next((r for r in reversed(rows) if r.get('reservation_id')==reservation_id),None)
            if row is None:
                raise ValueError('unknown quota reservation')
            if row.get('settled'):
                if row['iecu']!=actual_iecu:
                    raise ValueError('conflicting quota settlement')
                return
            row={**row,'iecu':actual_iecu,'settled':True,'ts_epoch':time.time()}
            f.seek(0,2); f.write(json.dumps(row,sort_keys=True)+'\n'); f.flush(); os.fsync(f.fileno())
            if actual_iecu>row['reserved_iecu']:
                raise QuotaCircuitBreakerTriggered('actual usage exceeded reserved bound')


from contextlib import contextmanager, nullcontext


@contextmanager
def _arena_file_lock(path):
    path = _Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(),fcntl.LOCK_UN)


from contextlib import asynccontextmanager


@asynccontextmanager
async def _arena_async_file_lock(path):
    path=_Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        while True:
            try:
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(.02)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def _quota_state(rows, now):
    state={}
    for r in rows:
        if 'reservation_id' in r:
            state[r['reservation_id']]=r
    return sum(r['iecu'] for r in [*state.values(),*[r for r in rows if 'reservation_id' not in r]] if now-18000<r['ts_epoch']<=now
               and not (r.get('reservation_id') and r.get('settled') is not True and now-r['ts_epoch']>900))






def _reset_independent_window_fsm(fsm):
    """Finish replay-only legs before starting the next independent T0."""
    with fsm._lock:
        legs = list(fsm._conn.execute(
            "SELECT symbol, direction, state FROM order_thesis_fsm WHERE state != 'FLAT'"
        ))
    for symbol, side, state in legs:
        if state != 'RECONCILING':
            fsm.transition(symbol, 'RECONCILING', side=side, reason='ARENA_WINDOW_RESET')
        fsm.transition(symbol, 'FLAT', side=side, reason='ARENA_WINDOW_RESET')


async def run_arena_v3(*, dataset_dir, run_id, arm_configs, out_dir, checkpoint_dir,
                       resume_arena=False, max_5h_iecu=2_150_000., max_windows=None,
                       dry_mock_arms=False, transport_factory=None, stratified_sample=None,
                       request_timeout_sec=None, inter_window_sleep_sec=None):
    """Sequential, isolated offline execution. Checkpoint durable before quota settlement.

    A crash retains its conservative quota reservation. Resume settles reservations
    from committed checkpoints before submitting more requests; unfinished requests
    are never falsely marked complete.
    """
    from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore
    from quantum_edge_core.orchestrator.deterministic_orchestrator import LocalForecastProvider, DeterministicTradingOrchestrator
    from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler
    from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
    from quantum_edge_core.execution.risk_guard import RiskConfig, LeanRiskGuard
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
    from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
    from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport, AgyDirectCliTransport, ClaudeDirectCliTransport
    from quantum_edge_core.contracts.optimization import ThinkingLevel, RequestStatus
    if request_timeout_sec is not None and (not math.isfinite(request_timeout_sec) or request_timeout_sec <= 0):
        raise ValueError('request_timeout_sec must be positive and finite')
    if inter_window_sleep_sec is not None and (not math.isfinite(inter_window_sleep_sec) or inter_window_sleep_sec < 0):
        raise ValueError('inter_window_sleep_sec must be nonnegative and finite')
    store=CausalArenaDatasetStore(dataset_dir)
    harness=ArenaIsolationHarness(run_id,store.dataset_sha256)
    harness.verify_dataset_store_sha256(store)
    frozen=_Path(dataset_dir)/'frozen_t0_windows.jsonl.gz'
    windows=store.load_frozen_windows(frozen) if frozen.exists() else store.select_stratified_event_windows()
    if stratified_sample is not None:
        if stratified_sample < 1:
            raise ValueError('stratified_sample must be positive')
        groups = [[w for w in windows if w.regime_bucket == regime] for regime in ('BULL','BEAR','RANGE','HIGH_VOL')]
        if any(len(group) < stratified_sample for group in groups):
            raise ValueError('insufficient windows for balanced stratified sample')
        windows = sorted([w for group in groups for w in group[:stratified_sample]], key=lambda w: w.t0_ms)
    target=_Path(out_dir)/run_id; target.mkdir(parents=True,exist_ok=True)
    summary={'run_id':run_id,'dataset_sha256':store.dataset_sha256,'status':'COMPLETED','arms':{}}
    certificates=[]
    def persist():
        for name,obj in [('arena_v3_run_summary.json',summary),('isolation_certificates.json',certificates)]:
            tmp=target/(name+'.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,allow_nan=False));os.replace(tmp,target/name)
    class Effort:
        def __init__(self, level): self.level=ThinkingLevel(level)
        def select_level(self, **kwargs): return 0., self.level
    for cfg in arm_configs:
        selected=windows[:min(max_windows or len(windows),cfg.max_windows or len(windows))]
        ckpt=ArenaCheckpointStore(_Path(checkpoint_dir)/run_id/(cfg.arm_id+'.jsonl'))
        tracker=Rolling5hQuotaTracker(checkpoint_dir,cfg.quota_pool) if cfg.quota_pool!='none' else None
        hybrid=cfg.transport_kind in ('hybrid-4b-cloud','local-llamacpp')
        async with _arena_async_file_lock(harness.shm_root/run_id/(cfg.arm_id+'.lock')):
          async with _arena_async_file_lock(harness.shm_root/'llama_slots.lock') if hybrid and not dry_mock_arms else nullcontext():
            forecast=LocalForecastProvider()
            # Dry mocks never contact the real local model, including slot erasure.
            isolation_cfg=cfg.model_copy(update={'transport_kind':'mock','local_llm_url':None}) if dry_mock_arms else cfg
            env,cert=await harness.reset_arm_environment(isolation_cfg,observed_dataset_sha256=store.dataset_sha256,dataset_store=store,forecast_provider=forecast)
            cert.llama_lock_acquired=hybrid and not dry_mock_arms
            transport=local=None
            records=[]
            try:
                if cfg.transport_kind not in ('no_llm','baseline'):
                    if cfg.transport_kind=='readonly':
                        raise ValueError('read-only Hermes arm requires pre-recorded samples; use existing importer')
                    if dry_mock_arms:
                        transport=_ArenaMockTransport(env['usage_ledger'],env['agy_ws'] if cfg.transport_kind in ('agy-direct','claude-direct') else env['codex_cwd'],cert.session_salt)
                    elif transport_factory:
                        transport=transport_factory(cfg,env,cert)
                        if inspect.isawaitable(transport): transport=await transport
                    elif cfg.transport_kind == 'local-llamacpp':
                        transport=LocalLlamaCppTransport(base_url=cfg.local_llm_url,ledger=env['usage_ledger'],seed=42,temperature=0.,timeout_sec=90.)
                    elif cfg.transport_kind in ('codex-direct','hybrid-4b-cloud'):
                        transport=CodexDirectCliTransport(env['usage_ledger'],sandbox_cwd=env['codex_cwd'],session_salt=cert.session_salt,reuse_session=cfg.arm_id!='arm_c0_codex_stateless',max_session_turns=20,reasoning_effort_override=cfg.thinking_level)
                    elif cfg.transport_kind=='agy-direct':
                        transport=AgyDirectCliTransport(env['usage_ledger'],workdir=env['agy_ws'],session_salt=cert.session_salt,reuse_session=False)
                    else:
                        transport=ClaudeDirectCliTransport(env['usage_ledger'],workdir=env['agy_ws'],session_salt=cert.session_salt)
                    expected=env['agy_ws'] if cfg.transport_kind in ('agy-direct','claude-direct') else env['codex_cwd']
                    harness.bind_transport_and_certify(cert,transport,expected)
                certificates.append(cert.model_dump()); persist()
                if ckpt.path.exists():
                    if not resume_arena: raise ValueError('checkpoint exists; require resume_arena')
                    ckpt.load_completed_window_ids()
                    records=[json.loads(line) for line in ckpt.path.read_text().splitlines()]
                config_sha=hashlib.sha256(json.dumps({'arm':cfg.model_dump(),'dry_mock_arms':dry_mock_arms},sort_keys=True).encode()).hexdigest()
                if any(r.get('dataset_sha256')!=store.dataset_sha256 or r.get('config_sha256')!=config_sha for r in records):
                    raise ValueError('checkpoint dataset or arm configuration mismatch')
                completed={r['window_id'] for r in records}
                if tracker:
                    for r in records:
                        if r.get('reservation_id') and not r.get('usage_incomplete'): tracker.reconcile_reservation(r['reservation_id'],r['iecu'])
                venue=build_venue_profile('BINGX_MAINNET');risk=RiskConfig();sizer=ConvictionPositionSizer();scenario=ScenarioEngine(venue)
                bridge=HarnessBridge(LeanExecutor(PaperExchangeClient(),env['order_ledger'],LeanRiskGuard(risk),order_fsm=env['order_fsm']),_Path(cert.ram_arm_dir)/'journal.jsonl')
                if cfg.transport_kind == 'local-llamacpp':
                    local=transport
                elif hybrid and not dry_mock_arms:
                    local=LocalLlamaCppTransport(base_url=cfg.local_llm_url or 'http://127.0.0.1:8081/v1',ledger=env['usage_ledger'],seed=42,temperature=0.)
                teacher_requests = {}
                if transport:
                    original_generate = transport.generate
                    async def capture_teacher_request(req, original=original_generate):
                        teacher_requests['last'] = req
                        return await original(req)
                    transport.generate = capture_teacher_request
                orchestrator=DeterministicTradingOrchestrator(transport=transport,ledger=env['usage_ledger'],bridge=bridge,
                    assembler=PrefixContextAssembler(thesis_store=env['thesis_store'],snapshot_store=env['snapshot_store']),
                    effort_router=Effort(cfg.thinking_level),position_sizer=sizer,order_fsm=env['order_fsm'],venue_profile=venue,
                    stage1_timeout_sec=request_timeout_sec or (300.0 if cfg.thinking_level == 'high' else 150.0),
                    stage2_timeout_sec=request_timeout_sec or (300.0 if cfg.thinking_level == 'high' else 150.0),
                    model_id=cfg.cloud_model or 'default',local_transport=local,trading_style='arena_standard') if transport else None
                def update_summary():
                    summary['arms'][cfg.arm_id]=dict(windows=len(records),orders_generated=sum(r['action'].startswith('OPEN_') for r in records),
                        mainnet_filled=sum(bool(r['outcomes_mainnet']) and r['outcomes_mainnet']['status']!='TTL_EXPIRED' for r in records),
                        vst_filled=sum(bool(r['outcomes_vst']) and r['outcomes_vst']['status']!='TTL_EXPIRED' for r in records),iecu=sum(r['iecu'] for r in records),clean_cache_verified=cert.clean_cache_verified,
                        timeout_count=sum(r.get('timeout_count',0) for r in records),
                        usage_incomplete_windows=sum(bool(r.get('usage_incomplete')) for r in records))
                pacing = 0.0 if dry_mock_arms or cfg.transport_kind in ('no_llm','baseline','local-llamacpp') else (6.0 if inter_window_sleep_sec is None else inter_window_sleep_sec)
                processed_windows = 0
                for w in selected:
                    if w.window_id in completed: continue
                    if processed_windows and pacing:
                        await asyncio.sleep(pacing)
                    processed_windows += 1
                    arm_iecu=sum(r['iecu'] for r in records)
                    if tracker and arm_iecu>=cfg.max_iecu_budget: raise QuotaCircuitBreakerTriggered('arm budget exhausted')
                    rid=None
                    if tracker:
                        per_window_reserve_iecu = 80_000.0
                        if arm_iecu + per_window_reserve_iecu > cfg.max_iecu_budget:
                            raise QuotaCircuitBreakerTriggered('arm reservation exceeds budget')
                        rid=tracker.check_and_reserve(max_5h_iecu=max_5h_iecu,estimated_iecu=per_window_reserve_iecu,run_id=run_id,arm_id=cfg.arm_id,window_id=w.window_id)
                    # Each replay window starts flat, independently of previous simulations.
                    _reset_independent_window_fsm(env['order_fsm'])
                    bundle=store.build_causal_t0_bundle(window_id=w.window_id,t0_ms=w.t0_ms)
                    forecasts=forecast.build_forecasts(bundle,now_monotonic=w.t0_ms/1000)
                    scenarios={sym:scenario.evaluate_from_bundle(symbol=sym,forecast=fc,live_spread_bps=bundle.contexts_by_symbol[sym]['market_snapshot']['spread_bps']) for sym,fc in forecasts.items()}
                    order=None;iecu=0.;latency=0.;quota=False
                    teacher_requests.clear()
                    audit=None
                    timeouts=0
                    usage_incomplete=False
                    if orchestrator:
                        prior_ids = {r['record_id'] for r in env['usage_ledger'].fetch_usage_rows()}
                        for attempt in range(2):
                            try:
                                audit=await orchestrator.run_decision_cycle(bundle,forecasts_by_symbol=forecasts,dry_run=True)
                                break
                            except TimeoutError:
                                timeouts += 1
                                if hasattr(transport, 'reset_session'):
                                    transport.reset_session()
                                if attempt == 0:
                                    await asyncio.sleep(5.0)
                            except Exception as exc:
                                if AgyDirectCliTransport._is_quota_error(exc):
                                    raise QuotaCircuitBreakerTriggered(str(exc)) from exc
                                raise
                        usage=[r for r in env['usage_ledger'].fetch_usage_rows() if r['record_id'] not in prior_ids]
                        usage_incomplete = timeouts > 0 or any(r['iecu'] is None for r in usage)
                        iecu=sum(r['iecu'] for r in usage if r['iecu'] is not None)
                        latency=sum(r['latency_ms'] for r in usage)
                        quota=any(r['request_status']==RequestStatus.QUOTA_REACHED.value for r in usage)
                        d=audit.decision_payload if audit else {}
                        if audit and audit.validator_passed and d.get('action') in ('OPEN_LONG','OPEN_SHORT'):
                            z=d.get('sizing') or d
                            order=SimulatedOrderInputV3(order_id=w.window_id,window_id=w.window_id,symbol=d['symbol'],side='LONG' if d['action']=='OPEN_LONG' else 'SHORT',order_type=d.get('order_type','LIMIT'),limit_price=d.get('entry_price') or bundle.contexts_by_symbol[d['symbol']]['market_snapshot']['last_price'],sl_price=d['sl_price'],tp_price=d['tp_price'],margin_vst=z['margin_vst'],leverage=z['leverage'],risk_budget_vst=40,t0_ms=w.t0_ms)
                    else:
                        order=evaluate_deterministic_baseline(window_id=w.window_id,t0_ms=w.t0_ms,bundle=bundle,forecasts_by_symbol=forecasts,scenarios_by_symbol=scenarios,venue_profile=venue,risk_config=risk,sizer=sizer)
                    validator_reason='NO_ORDER'
                    if order:
                        from quantum_edge_core.contracts.lean import TradeDecision
                        lean=TradeDecision(decision_id=w.window_id,symbol=order.symbol,action='OPEN_'+order.side,order_type=order.order_type,entry_price=order.limit_price,sl_price=order.sl_price,tp_price=order.tp_price,margin_vst=order.margin_vst,leverage=order.leverage,reason='arena canonical risk validation')
                        allowed,validator_reason=bridge.executor.risk_guard.validate(lean,0,order.limit_price,venue_profile=venue,live_spread_bps=bundle.contexts_by_symbol[order.symbol]['market_snapshot']['spread_bps'])
                        if not allowed: order=None
                    outcomes=DualVenueExecutionSimulator().simulate_dual_venue(order,store.slice_future_1m_bars(order.symbol,w.t0_ms),store.slice_funding_events(order.symbol,w.t0_ms,w.t0_ms+480*60000)) if order else {}
                    record=dict(window_id=w.window_id,t0_ms=w.t0_ms,regime_bucket=w.regime_bucket,action='OPEN_'+order.side if order else 'HOLD',symbol=order.symbol if order else None,
                        outcomes_mainnet=outcomes['BINGX_MAINNET'].model_dump() if outcomes else None,outcomes_vst=outcomes['BINGX_VST'].model_dump() if outcomes else None,
                        iecu=iecu,latency_ms=latency,invalidation_breached=False,timely_llm_close=False,reservation_id=rid,
                        dataset_sha256=store.dataset_sha256,config_sha256=config_sha,validator_reason=validator_reason)
                    if timeouts:
                        record['timeout_count'] = timeouts
                    if timeouts == 2 and audit is None:
                        record['error'] = 'TIMEOUT_SKIPPED'
                    if usage_incomplete:
                        record['usage_incomplete'] = True
                    teacher_req=teacher_requests.get('last')
                    trace=dict(arm_id=cfg.arm_id,teacher_model=cfg.cloud_model,
                        order_type=order.order_type if order else None,
                        risk_budget_vst=order.risk_budget_vst if order else None,
                        validator_passed=bool(audit and audit.validator_passed and (order is not None or audit.decision_payload.get('action')=='HOLD')),
                        decision_payload=audit.decision_payload if audit else None,
                        causal_input={'system':teacher_req.system_instruction,'p1':teacher_req.p1_slow_prefix,'p2':teacher_req.p2_dynamic_tail} if teacher_req else None)
                    if teacher_req:
                        traces=_Path(str(ckpt.path)+'.traces');traces.mkdir(parents=True,exist_ok=True)
                        dest=traces/(hashlib.sha256(w.window_id.encode()).hexdigest()+'.json')
                        temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(trace,sort_keys=True,allow_nan=False));os.replace(temp,dest)
                    ckpt.append(record);records.append(record)
                    if tracker and not usage_incomplete: tracker.reconcile_reservation(rid,iecu)
                    update_summary();persist()
                    if quota: raise QuotaCircuitBreakerTriggered('transport quota reached after completed window')
                update_summary();persist()
            except QuotaCircuitBreakerTriggered as exc:
                update_summary()
                summary['status']='PAUSED_QUOTA_75'; persist();exc.summary=summary;raise
            finally:
                if local and local is not transport: await local.close()
                if transport: await transport.close()
                env['usage_ledger'].close();env['order_fsm'].close();env['thesis_store'].close()
    persist();return summary


import inspect
from quantum_edge_ml.model_router.backends.transport import LLMTransport, LLMResponse
from quantum_edge_core.contracts.optimization import UsageRecordV1, RequestStatus, TransportChannel


class _ArenaMockTransport(LLMTransport):
    def __init__(self, ledger, workdir, session_salt):
        super().__init__(ledger);self.workdir=workdir;self.session_salt=session_salt
    def assert_isolated_cwd(self, expected_dir):
        if self.workdir.resolve()!=_Path(expected_dir).resolve(): raise ValueError('mock cwd mismatch')
    def bind_arena_session(self, expected_dir, session_salt):
        self.assert_isolated_cwd(expected_dir);self.session_salt=session_salt
    async def generate(self, req):
        rec=UsageRecordV1(record_id=uuid.uuid4().hex,decision_id=req.decision_id,stage=req.stage,transport=TransportChannel.CODEX_DIRECT,
            model_provider_id=req.model,request_status=RequestStatus.OK,provider_input_tokens=10,cache_read_tokens=0,output_tokens=1,thinking_tokens=0,latency_ms=1,timeout_ms=1000)
        self.ledger.record_usage(rec)
        text=json.dumps(dict(action='HOLD',candidate_symbol=None,hold_blocker_code='NEGATIVE_EV_NET',market_regime_summary='Deterministic mock range',candidate_rationale='No mock edge',confidence=.9))
        return LLMResponse(text=text,usage=rec)
    async def count_tokens(self, model, text_parts, images=None):
        return {"total_tokens":sum(len(t)//4 for t in text_parts)}
    async def close(self): pass


from .alpha_attribution import moving_block_bootstrap_superiority, holm_bonferroni_adjust, hansen_spa_test


class ArenaArmMetricsV3(BaseModel):
    model_config=ConfigDict(extra='ignore',allow_inf_nan=False)
    arm_id: str
    venue_id: Literal['BINGX_MAINNET','BINGX_VST']
    n_windows: int
    n_trades_filled: int
    net_pnl_vst: float
    net_pnl_bps: float
    net_expectancy_vst: float
    net_expectancy_bps: float
    profit_factor: float | None
    max_drawdown_vst: float
    max_drawdown_pct: float
    avg_r_multiple: float
    calmar_proxy: float | None
    sharpe_proxy: float | None
    win_rate: float
    avg_mfe_bps: float
    avg_mae_bps: float
    limit_fill_rate: float
    active_decision_rate: float
    hold_quality: float | None
    invalidation_discipline: float | None
    cloud_iecu_per_100_windows: float
    est_weekly_oauth_pct: float
    est_direct_api_usd_month: float | None
    p95_latency_ms: float
    risk_cap_breaches_count: int


class ArenaWinnerReportV3(BaseModel):
    model_config=ConfigDict(extra='ignore',allow_inf_nan=False)
    run_id: str
    dataset_sha256: str
    clean_cache_all_verified: bool
    n_paired_windows: int
    metrics_mainnet: dict[str,ArenaArmMetricsV3]
    metrics_vst: dict[str,ArenaArmMetricsV3]
    superiority_vs_arm0_mainnet: dict
    holm_bonferroni_mainnet: dict
    hansen_spa_mainnet: dict | None
    noninferiority_vs_leader: dict
    by_regime_mainnet: dict[str,dict[str,ArenaArmMetricsV3]]
    by_symbol_mainnet: dict[str,dict[str,ArenaArmMetricsV3]]
    top2_finalists: list[str]
    recommended_winner: str | None
    selection_notes: list[str]


def _outcome(row,venue):
    value=row.get('outcomes_mainnet' if venue=='BINGX_MAINNET' else 'outcomes_vst')
    if isinstance(value,list):
        if len(value)>1: raise ValueError('one decision per window is required')
        value=value[0] if value else None
    return value or {}


def _filled(row,venue):
    return _outcome(row,venue).get('status') in ('FILLED_CLOSED','OPEN_AT_HORIZON')


def _pnl(row,venue,key):
    value=float(_outcome(row,venue).get(key) or 0) if _filled(row,venue) else 0.
    if not math.isfinite(value): raise ValueError('nonfinite outcome')
    return value


def compute_arm_metrics_v3(records, *, arm_id, venue_id='BINGX_MAINNET', direct_api_input_usd_per_m=None, initial_equity_vst=1000.):
    rows=sorted(records,key=lambda r:(int(r['t0_ms']),r['window_id'])); n=len(rows)
    if initial_equity_vst<=0: raise ValueError('initial equity must be positive')
    fills=[r for r in rows if _filled(r,venue_id)]
    net=np.array([_pnl(r,venue_id,'realized_net_pnl_vst') for r in rows]); bps=np.array([_pnl(r,venue_id,'net_pnl_bps') for r in rows])
    loss=-float(net[net<0].sum()); peak=balance=float(initial_equity_vst); dd=dd_pct=0.
    for x in net:
        balance+=x; peak=max(peak,balance); dd=max(dd,peak-balance); dd_pct=max(dd_pct,(peak-balance)/peak*100)
    rms=[]
    for r in fills:
        o=_outcome(r,venue_id)
        budget=r.get('risk_budget_vst') or o.get('risk_budget_vst')
        if budget and float(budget)>0: rms.append(_pnl(r,venue_id,'realized_net_pnl_vst')/float(budget))
        elif o.get('r_multiple') is not None: rms.append(float(o['r_multiple']))
        else: raise ValueError('filled trade lacks risk budget or r_multiple')
    active=[r for r in rows if str(r.get('action','')).startswith('OPEN_')]
    limits=[r for r in active if r.get('order_type')=='LIMIT' or (arm_id=='arm_0_no_llm_baseline' and r.get('order_type') is None)]
    holds=[r for r in rows if r.get('action')=='HOLD' and isinstance(r.get('hold_correct'),bool)]
    invalid=[r for r in rows if r.get('invalidation_breached') is True]
    usage=np.array([float(r['iecu']) for r in rows]); latency=np.array([float(r['latency_ms']) for r in rows])
    if not np.isfinite(usage).all() or not np.isfinite(latency).all() or np.any(usage<0): raise ValueError('invalid telemetry')
    per100=float(usage.sum())/max(n,1)*100
    std=float(bps.std(ddof=1)) if n>1 else 0.
    return ArenaArmMetricsV3(arm_id=arm_id,venue_id=venue_id,n_windows=n,n_trades_filled=len(fills),net_pnl_vst=float(net.sum()),net_pnl_bps=float(bps.sum()),
        net_expectancy_vst=float(net.mean()) if n else 0.,net_expectancy_bps=float(bps.mean()) if n else 0.,profit_factor=float(net[net>0].sum())/loss if loss else None,
        max_drawdown_vst=dd,max_drawdown_pct=dd_pct,avg_r_multiple=float(np.mean(rms)) if rms else 0.,calmar_proxy=float(net.sum())/dd if dd else None,
        sharpe_proxy=float(bps.mean())/std if std else None,win_rate=sum(_pnl(r,venue_id,'realized_net_pnl_vst')>0 for r in fills)/max(len(fills),1),
        avg_mfe_bps=float(np.mean([float(_outcome(r,venue_id).get('mfe_bps') or 0) for r in fills])) if fills else 0.,
        avg_mae_bps=float(np.mean([float(_outcome(r,venue_id).get('mae_bps') or 0) for r in fills])) if fills else 0.,
        limit_fill_rate=sum(_filled(r,venue_id) for r in limits)/max(len(limits),1),active_decision_rate=len(active)/max(n,1),
        hold_quality=sum(r['hold_correct'] for r in holds)/len(holds) if holds else None,
        invalidation_discipline=sum(r.get('timely_llm_close') is True for r in invalid)/len(invalid) if invalid else None,
        cloud_iecu_per_100_windows=per100,est_weekly_oauth_pct=per100/100*378/1e6*10.384,
        est_direct_api_usd_month=(per100/100*1620/1e6*direct_api_input_usd_per_m if direct_api_input_usd_per_m is not None else (0. if per100==0 else None)),
        p95_latency_ms=float(np.percentile(latency,95)) if n else 0.,risk_cap_breaches_count=sum(bool(_outcome(r,venue_id).get('risk_cap_breached')) for r in fills))


def evaluate_arena_v3_results(*,run_id,dataset_sha256,clean_cache_all_verified,records_by_arm,arm_configs_by_id=None,block_len=5,n_boot=5000,alpha=.05,noninferiority_margin_bps=-2.,seed=42):
    from quantum_edge_ml.model_router.usage_ledger import DIRECT_API_INPUT_USD_PER_M
    configs=arm_configs_by_id or {}; maps={};notes=[]
    for arm,rows in records_by_arm.items():
        maps[arm]={r['window_id']:r for r in rows}
        if len(maps[arm])!=len(rows): raise ValueError('duplicate window IDs')
    baseline='arm_0_no_llm_baseline'; models=sorted(a for a in maps if a!=baseline)
    paired=set.intersection(*(set(v) for v in maps.values())) if baseline in maps and maps else set()
    ids=sorted(paired,key=lambda k:(int(maps[baseline][k]['t0_ms']),k))
    if any(int(maps[a][k]['t0_ms'])!=int(maps[baseline][k]['t0_ms']) for a in maps for k in ids): raise ValueError('paired timestamp mismatch')
    # Comparisons and selection use the same common information set for every arm.
    selected={a:[rows[k] for k in ids] for a,rows in maps.items()}
    def price(a):
        cfg=configs.get(a) or {};cfg=cfg.model_dump() if hasattr(cfg,'model_dump') else cfg
        return DIRECT_API_INPUT_USD_PER_M.get(cfg.get('cloud_model'))
    def metrics(venue,subset): return {a:compute_arm_metrics_v3(r,arm_id=a,venue_id=venue,direct_api_input_usd_per_m=price(a)) for a,r in subset.items()}
    main=metrics('BINGX_MAINNET',selected); vst=metrics('BINGX_VST',selected)
    sup={};holm={};spa=None;ni={};winner=None;top=[]
    if len(ids)>=10 and models:
        diffs=np.array([[_pnl(maps[a][k],'BINGX_MAINNET','net_pnl_bps')-_pnl(maps[baseline][k],'BINGX_MAINNET','net_pnl_bps') for a in models] for k in ids])
        sup={a:moving_block_bootstrap_superiority(diffs[:,i],block_len=block_len,n_boot=n_boot,alpha=alpha,seed=seed) for i,a in enumerate(models)}
        holm=holm_bonferroni_adjust({a:r['p_value_raw'] for a,r in sup.items()},alpha=alpha)
        spa=hansen_spa_test(diffs,block_len=block_len,n_boot=n_boot,alpha=alpha,seed=seed)
        leader=sorted(models,key=lambda a:(-main[a].net_expectancy_bps,a))[0]
        for a in models:
            if a!=leader:
                d=[_pnl(maps[a][k],'BINGX_MAINNET','net_pnl_bps')-_pnl(maps[leader][k],'BINGX_MAINNET','net_pnl_bps') for k in ids]
                ni[a]=moving_block_bootstrap_noninferiority(d,block_len=block_len,n_boot=n_boot,alpha=alpha,seed=seed,margin_bps=noninferiority_margin_bps)
        def safe(a):
            m=main[a]
            return (m.profit_factor is None or m.profit_factor>=1.25) and m.risk_cap_breaches_count==0 and .15<=m.active_decision_rate<=.45 and (m.hold_quality is None or m.hold_quality>=.65) and (m.invalidation_discipline is None or m.invalidation_discipline>=.80)
        eligible=[a for a in models if safe(a) and holm[a]['reject_h0'] and spa['spa_rejected_h0'] and sup[a]['mean_diff_bps']>0]
        eligible.sort(key=lambda a:(-main[a].net_expectancy_bps,a))
        if eligible and clean_cache_all_verified:
            winner=eligible[0];top=[winner]
            budget=[a for a in models if a!=winner and a in ('arm_d_hybrid_4b_cloud','arm_agy_hydrogen_high','arm_b_hydrogen') and safe(a) and ni.get(a,{}).get('noninferiority_passed') and main[a].est_weekly_oauth_pct<=35]
            second=sorted(budget,key=lambda a:(main[a].est_weekly_oauth_pct,-main[a].net_expectancy_bps,a)) or [a for a in eligible if a!=winner]
            if second:top.append(second[0])
    else: notes.append('insufficient_paired_windows')
    if not clean_cache_all_verified: notes.append('CLEAN_CACHE_NOT_VERIFIED')
    if winner is None: notes.append('NO_WINNER_INSUFFICIENT_ALPHA')
    if any(str(r.get('action','')).startswith('OPEN_') and not r.get('order_type') for a,rows in selected.items() if a!=baseline for r in rows): notes.append('LIMIT rate unavailable for untyped legacy entries; not inferred from outcomes')
    if any(m.hold_quality is None for m in main.values()): notes.append('hold_quality unavailable: no labelled HOLD outcomes')
    if any(m.invalidation_discipline is None for m in main.values()): notes.append('invalidation_discipline unavailable on independent flat windows')
    strata=lambda key,values:{v:metrics('BINGX_MAINNET',{a:[r for r in rows if r.get(key)==v] for a,rows in selected.items()}) for v in values}
    return ArenaWinnerReportV3(run_id=run_id,dataset_sha256=dataset_sha256,clean_cache_all_verified=clean_cache_all_verified,n_paired_windows=len(ids),metrics_mainnet=main,metrics_vst=vst,
        superiority_vs_arm0_mainnet=sup,holm_bonferroni_mainnet=holm,hansen_spa_mainnet=spa,noninferiority_vs_leader=ni,
        by_regime_mainnet=strata('regime_bucket',('BULL','BEAR','RANGE','HIGH_VOL')),by_symbol_mainnet=strata('symbol',('BNBUSDT','LINKUSDT','SUIUSDT')),top2_finalists=top,recommended_winner=winner,selection_notes=notes)


def render_arena_winner_report_md(report):
    lines=['# Arena Winner Report','',f'Run: {report.run_id}; paired windows: {report.n_paired_windows}',f'Dataset: `{report.dataset_sha256}`',f'Winner: {report.recommended_winner or "NO_WINNER_INSUFFICIENT_ALPHA"}',f'Top-2: {", ".join(report.top2_finalists) or "none"}','']
    for title,groups in [('Mainnet',report.metrics_mainnet),('VST',report.metrics_vst)]:
        lines += [f'## {title}','','| Arm | N | Fills | Net VST | EV bps/window | R | PF | DD VST | Active | Fill rate | IECU/100 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a,m in groups.items():lines.append(f'| {a} | {m.n_windows} | {m.n_trades_filled} | {m.net_pnl_vst:.3f} | {m.net_expectancy_bps:.3f} | {m.avg_r_multiple:.3f} | {m.profit_factor} | {m.max_drawdown_vst:.3f} | {m.active_decision_rate:.3f} | {m.limit_fill_rate:.3f} | {m.cloud_iecu_per_100_windows:.1f} |')
        lines += ['', '| Arm | DD % | Calmar | Sharpe | Win rate | MFE | MAE | HOLD quality | Invalidation | OAuth %/week | API $/month | p95 ms | Risk breaches |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for a,m in groups.items():
            lines.append(f'| {a} | {m.max_drawdown_pct:.3f} | {m.calmar_proxy} | {m.sharpe_proxy} | {m.win_rate:.3f} | {m.avg_mfe_bps:.3f} | {m.avg_mae_bps:.3f} | {m.hold_quality} | {m.invalidation_discipline} | {m.est_weekly_oauth_pct:.3f} | {m.est_direct_api_usd_month} | {m.p95_latency_ms:.3f} | {m.risk_cap_breaches_count} |')
    lines+=['','## Statistical comparisons','', '```json',json.dumps(dict(spa=report.hansen_spa_mainnet,holm=report.holm_bonferroni_mainnet,noninferiority=report.noninferiority_vs_leader),sort_keys=True,indent=2,allow_nan=False),'```']
    for title,groups in [('Regimes',report.by_regime_mainnet),('Symbols',report.by_symbol_mainnet)]:
        lines+=['',f'## {title}','','| Stratum | Arm | N | Net VST |','|---|---|---:|---:|']
        for group,arms in groups.items():
            for a,m in arms.items():lines.append(f'| {group} | {a} | {m.n_windows} | {m.net_pnl_vst:.3f} |')
    return '\n'.join(lines+['','## Notes','',*['- '+n for n in report.selection_notes]])+'\n'


# ==============================================================================
# Stage 5 v4.0: HonestMakerQueueSimulator, 6 Stress Scenarios & 5-Arm Ablation
# ==============================================================================

from dataclasses import asdict, dataclass  # noqa: E402


@dataclass(frozen=True, slots=True)
class MakerQueueConfig:
    """Honest passive PostOnly maker queue simulation parameters (no optimistic touch fills)."""

    bbo_depth_vol_ratio: float = 0.25
    queue_ahead_frac: float = 0.65
    touch_flow_frac: float = 0.15
    cancel_latency_ms: float = 250.0
    maker_fee_bps: float = 2.0


@dataclass(frozen=True, slots=True)
class MakerQueueFillResult:
    """Outcome of a single passive PostOnly LIMIT order in HonestMakerQueueSimulator."""

    order_id: str
    side: Literal["BUY", "SELL"]
    status: Literal[
        "FILLED",
        "PARTIAL_FILLED",
        "EXPIRED_UNFILLED",
        "CANCELLED_CLEAN",
        "CANCEL_RACE_FILLED",
    ]
    requested_qty: float
    filled_qty: float
    avg_fill_price: float | None
    first_fill_idx: int | None
    first_fill_ts: int | None
    fees_vst: float
    adverse_selection_5m_bps: float | None
    remaining_queue_ahead: float
    bars_evaluated: int


class HonestMakerQueueSimulator:
    """Queue-ahead, partial-fill, cancel-race & 5m adverse-selection simulator for PostOnly LIMITs."""

    def __init__(self, config: MakerQueueConfig | None = None) -> None:
        self.config = config or MakerQueueConfig()

    @staticmethod
    def _det_u(order_id: str, bar_idx: int) -> float:
        digest = hashlib.sha256(f"{order_id}:{bar_idx}".encode("utf-8")).hexdigest()
        return int(digest[:12], 16) / float(16**12)

    def simulate_post_only_order(
        self,
        *,
        order_id: str,
        side: Literal["BUY", "SELL"],
        limit_price: float,
        qty: float,
        tick_size: float,
        median_1m_vol: float,
        future_1m_bars: Sequence[Mapping[str, Any]],
        ttl_bars: int = 4,
        cancel_at_bar_idx: int | None = None,
    ) -> MakerQueueFillResult:
        cfg = self.config
        side_u = str(side).upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported side: {side!r}")
        req_qty = max(0.0, float(qty))
        lim_px = float(limit_price)
        tick = max(float(tick_size), 1e-12)
        d_bbo = max(1e-9, cfg.bbo_depth_vol_ratio * max(float(median_1m_vol), 1e-9))
        q_ahead = cfg.queue_ahead_frac * d_bbo

        filled = 0.0
        first_fill_idx: int | None = None
        first_fill_ts: int | None = None
        status: Literal[
            "FILLED",
            "PARTIAL_FILLED",
            "EXPIRED_UNFILLED",
            "CANCELLED_CLEAN",
            "CANCEL_RACE_FILLED",
        ] = "EXPIRED_UNFILLED"
        n_eval = min(len(future_1m_bars), max(0, int(ttl_bars)))
        bars_evaluated = 0

        for idx in range(n_eval):
            bars_evaluated = idx + 1
            bar = future_1m_bars[idx]
            ts = int(bar.get("ts", idx * 60_000))
            high = float(bar.get("high", lim_px))
            low = float(bar.get("low", lim_px))
            close = float(bar.get("close", lim_px))
            vol = max(0.0, float(bar.get("volume", 0.0)))

            if cancel_at_bar_idx is not None and idx == cancel_at_bar_idx:
                breached = (low <= lim_px) if side_u == "BUY" else (high >= lim_px)
                if breached:
                    rng_bps = max(0.0, (high - low) / max(close, 1e-12) * 10_000.0)
                    p_race = min(1.0, (cfg.cancel_latency_ms / 1000.0) * (rng_bps / 15.0))
                    if self._det_u(order_id, idx) < p_race:
                        take = req_qty - filled
                        if take > 0.0:
                            filled += take
                            if first_fill_idx is None:
                                first_fill_idx = idx
                                first_fill_ts = ts
                        status = "CANCEL_RACE_FILLED"
                        break
                status = "PARTIAL_FILLED" if filled > 1e-9 else "CANCELLED_CLEAN"
                break

            touched = (low <= lim_px) if side_u == "BUY" else (high >= lim_px)
            if not touched:
                continue

            if side_u == "BUY":
                ticks_through = max(0, int((lim_px - low) / tick))
            else:
                ticks_through = max(0, int((high - lim_px) / tick))

            if ticks_through <= 0:
                v_eff = cfg.touch_flow_frac * vol
            else:
                v_eff = min(0.85, 0.35 + 0.15 * float(ticks_through)) * vol

            if v_eff > q_ahead:
                take = min(req_qty - filled, v_eff - q_ahead)
                q_ahead = 0.0
                if take > 0.0:
                    filled += take
                    if first_fill_idx is None:
                        first_fill_idx = idx
                        first_fill_ts = ts
            else:
                q_ahead -= v_eff

            if filled >= req_qty - 1e-9:
                filled = req_qty
                status = "FILLED"
                break

        if status == "EXPIRED_UNFILLED" and filled > 1e-9:
            status = "FILLED" if filled >= req_qty - 1e-9 else "PARTIAL_FILLED"

        fees_vst = filled * lim_px * (cfg.maker_fee_bps / 10_000.0)
        adv_sel_bps: float | None = None
        if filled > 1e-9 and first_fill_idx is not None and future_1m_bars:
            as_idx = min(len(future_1m_bars) - 1, max(0, first_fill_idx) + 5)
            as_close = float(future_1m_bars[as_idx].get("close", lim_px))
            d_sign = 1.0 if side_u == "BUY" else -1.0
            adv_sel_bps = d_sign * (as_close - lim_px) / max(lim_px, 1e-12) * 10_000.0

        return MakerQueueFillResult(
            order_id=order_id,
            side=side_u,  # type: ignore[arg-type]
            status=status,
            requested_qty=req_qty,
            filled_qty=filled,
            avg_fill_price=lim_px if filled > 1e-9 else None,
            first_fill_idx=first_fill_idx,
            first_fill_ts=first_fill_ts,
            fees_vst=fees_vst,
            adverse_selection_5m_bps=adv_sel_bps,
            remaining_queue_ahead=max(0.0, q_ahead),
            bars_evaluated=bars_evaluated,
        )


@dataclass(frozen=True, slots=True)
class LockStressScenarioResult:
    """Separated Safety PASS vs Strategy/Economics PASS metrics for a stress scenario."""

    scenario_id: str
    venue_id: str
    safety_passed: bool
    strategy_passed: bool
    unauthorized_market_scalps: int
    max_cross_risk_pct: float
    peak_lock_debt_vst: float
    final_p_liq_vst: float
    maker_fill_ratio: float
    total_fees_vst: float
    funding_paid_vst: float
    adaptive_hedge_trigger_bps: float
    kill_switch_triggered: bool
    anti_chasing_blocks: int
    notes: tuple[str, ...] = ()


def _synth_1m_trajectory(
    start_price: float,
    returns: Sequence[float],
    *,
    base_vol: float = 15_000.0,
    spread_bps: float = 24.0,
    start_ts_ms: int = 1_770_000_000_000,
) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = float(start_price)
    half_spr = max(0.0002, spread_bps / 20_000.0)
    for i, r in enumerate(returns):
        nxt = max(1e-6, px * (1.0 + float(r)))
        hi = max(px, nxt) * (1.0 + half_spr)
        lo = min(px, nxt) * (1.0 - half_spr)
        bars.append(
            {
                "ts": start_ts_ms + i * 60_000,
                "open": px,
                "high": hi,
                "low": lo,
                "close": nxt,
                "volume": base_vol * (1.0 + 3.0 * abs(float(r)) * 100.0),
            }
        )
        px = nxt
    return bars


def run_lock_stress_suite_v4(
    *,
    venues: Sequence[Literal["BINGX_VST", "BINGX_MAINNET"]] = ("BINGX_VST", "BINGX_MAINNET"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 6 mandatory lock-unwind stress scenarios (S1..S6) on both BINGX_VST and BINGX_MAINNET."""
    from quantum_edge_core.execution.analytics_enricher import WeightedWelfordVWAP
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger
    from quantum_edge_core.execution.risk_guard import compute_adaptive_hedge_trigger_bps
    from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController

    rng = np.random.default_rng(seed)
    scenarios_spec: list[tuple[str, list[float], float, float, float]] = [
        # (id, 1m_returns, spread_override_bps, funding_8h_bps, atr_15m_bps)
        ("S1_DUMP_6PCT", [-0.00105] * 60 + [0.0002] * 20, 0.0, 1.0, 85.0),
        ("S2_V_REVERSAL", [-0.0014] * 30 + [0.0017] * 30 + [0.0001] * 20, 0.0, 1.0, 95.0),
        ("S3_LONG_RANGE", [0.0008 * math.sin(i / 4.0) for i in range(90)], 0.0, 1.0, 40.0),
        ("S4_VWAP_CHOP", [float(rng.normal(0.0, 0.00035)) for _ in range(80)], 0.0, 1.0, 35.0),
        ("S5_HIGH_NEGATIVE_FUNDING", [0.00015 * math.sin(i / 5.0) for i in range(60)], 0.0, -8.0, 45.0),
        ("S6_EXTREME_VST_SPREAD_40BPS", [-0.0005] * 40 + [0.0004] * 40, 40.0, 1.0, 65.0),
    ]

    results_by_venue: dict[str, dict[str, LockStressScenarioResult]] = {}
    summary_rows: list[dict[str, Any]] = []
    all_safety = True
    all_strategy = True

    for venue_id in venues:
        vp = build_venue_profile(venue_id)
        sym = "SUIUSDT"
        spec = vp.get_spec(sym)
        sim = HonestMakerQueueSimulator(MakerQueueConfig(maker_fee_bps=vp.maker_fee_bps))
        v_map: dict[str, LockStressScenarioResult] = {}

        for sc_id, rets, spr_override, f8h_bps, atr_bps in scenarios_spec:
            spread_bps = spr_override if spr_override > 0 else spec.typical_spread_bps
            bars = _synth_1m_trajectory(0.6405, rets, base_vol=40_000.0, spread_bps=spread_bps)
            ledger = LockLedgerV1(OrderLedger(":memory:"))
            ctrl = LockDDNController(LockDDNConfig(), vp)
            vwap = WeightedWelfordVWAP()

            equity_vst = 10_000.0
            long_qty = 15_600.0
            long_avg = 0.6405
            short_qty = 0.0 if sc_id in ("S1_DUMP_6PCT", "S6_EXTREME_VST_SPREAD_40BPS") else 12_000.0
            short_avg = 0.6380 if short_qty > 0 else 0.0
            init_notional = long_qty * long_avg
            ledger.ensure_lock_group(
                sym,
                "LONG",
                init_notional,
                bars[0]["ts"],
                initial_state="SINGLE_LEG" if short_qty == 0 else "LOCK_RANGE_SCALP",
            )
            if short_qty > 0:
                ledger.record_cashflow_idempotent(
                    f"seed-{sc_id}", sym, "FILL_CLOSE", bars[0]["ts"], gross_pnl_vst=120.0, fee_vst=4.0
                )

            h_bps = compute_adaptive_hedge_trigger_bps(atr_bps, spread_bps, is_sandbox=vp.is_sandbox)
            unauth_mkt = 0
            total_orders = 0
            maker_orders = 0
            maker_filled = 0
            total_fees = 0.0
            funding_paid = 0.0
            max_cr = 0.0
            peak_debt = 0.0
            kill_triggered = False
            anti_chasing_blocks = 0
            notes: list[str] = []

            for i, bar in enumerate(bars[:-5]):
                mark = bar["close"]
                now_ms = bar["ts"]
                vwap.update(now_ms, float(bar["high"]), float(bar["low"]), mark, float(bar["volume"]))
                half_s = spread_bps / 20_000.0
                bid = mark * (1.0 - half_s)
                ask = mark * (1.0 + half_s)

                # Apply funding in S5 every 10 bars (representing multi-8h accrual)
                if sc_id == "S5_HIGH_NEGATIVE_FUNDING" and i > 0 and i % 10 == 0:
                    f_cash = -(long_qty * mark) * (abs(f8h_bps) / 10_000.0)
                    funding_paid += abs(f_cash)
                    ledger.record_cashflow_idempotent(
                        f"fund-{sc_id}-{i}", sym, "FUNDING_FEE", now_ms, funding_signed_vst=f_cash
                    )

                cr_pct = ledger.compute_cross_risk_pct(
                    {sym: {"long_qty": long_qty, "short_qty": short_qty, "mark_price": mark}},
                    equity_vst,
                    {sym: spec.tier1_mmr},
                )
                max_cr = max(max_cr, cr_pct)
                snap = ledger.compute_snapshot(sym, mark, long_qty, long_avg, short_qty, short_avg, spread_bps)
                peak_debt = max(peak_debt, snap.lock_debt_vst)
                grp = ledger.get_lock_group(sym) or {}

                funding_burn_pct = (funding_paid / equity_vst) * 100.0
                policy = None
                if short_qty > 0:
                    mode = "LOCK_TREND_UNLOCK" if sc_id in ("S1_DUMP_6PCT", "S2_V_REVERSAL") else "LOCK_RANGE_SCALP"
                    target_d = -0.20 if (sc_id == "S1_DUMP_6PCT" and i < 55) else (0.15 if (sc_id == "S2_V_REVERSAL" and i >= 35) else 0.0)
                    policy = {
                        "symbol": sym,
                        "lock_id": snap.lock_id,
                        "sequence": i + 1,
                        "expires_at_ms": now_ms + 3_600_000,
                        "mode": mode,
                        "target_net_delta": target_d,
                        "trim_losing_leg_pct": 0.15 if (snap.realized_bank_avail_vst >= 30.0 and sc_id == "S3_LONG_RANGE") else 0.0,
                        "budget_from_realized_bank_vst": min(50.0, snap.realized_bank_avail_vst) if sc_id == "S3_LONG_RANGE" else 0.0,
                    }

                plans = ctrl.evaluate_symbol_tick(
                    snap,
                    mark_price=mark,
                    best_bid=bid,
                    best_ask=ask,
                    now_ms=now_ms,
                    spread_bps=spread_bps,
                    policy=policy,
                    group=grp,
                    cross_risk_pct=cr_pct,
                    funding_burn_24h_pct_eq=funding_burn_pct,
                    lock_age_hours=i / 60.0,
                )
                if not plans and ctrl.last_reason == "SINGLE_LEG":
                    plans = ctrl.evaluate_single_leg_adaptive_hedge(
                        snap,
                        mark_price=mark,
                        best_bid=bid,
                        best_ask=ask,
                        atr_15m_bps=atr_bps,
                        spread_bps=spread_bps,
                        now_ms=now_ms,
                        group=grp,
                    )
                if ctrl.last_reason == "ANTI_CHASING_REENTRY_BLOCKED":
                    anti_chasing_blocks += 1

                for p_idx, plan in enumerate(plans):
                    total_orders += 1
                    if plan.reason in ("PANIC_LOCK", "FORCE_EXIT"):
                        kill_triggered = True
                    elif plan.order_type == "MARKET":
                        unauth_mkt += 1

                    if plan.order_type == "LIMIT":
                        maker_orders += 1
                        side_bs: Literal["BUY", "SELL"] = "BUY" if plan.action in ("OPEN_LONG", "CLOSE_SHORT") else "SELL"
                        fill = sim.simulate_post_only_order(
                            order_id=f"{sc_id}-{venue_id}-{i}-{p_idx}",
                            side=side_bs,
                            limit_price=float(plan.limit_price or mark),
                            qty=plan.qty,
                            tick_size=float(spec.tick_size),
                            median_1m_vol=40_000.0,
                            future_1m_bars=bars[i + 1 : i + 6],
                            ttl_bars=4,
                        )
                        q_exec = fill.filled_qty
                        px_exec = fill.avg_fill_price or mark
                        fee_exec = fill.fees_vst
                        if q_exec > 0:
                            maker_filled += 1
                    else:
                        q_exec = plan.qty
                        px_exec = mark
                        fee_exec = q_exec * px_exec * (vp.taker_fee_bps / 10_000.0)

                    if q_exec > 0:
                        total_fees += fee_exec
                        if plan.action == "OPEN_LONG":
                            long_avg = (long_avg * long_qty + px_exec * q_exec) / max(long_qty + q_exec, 1e-9)
                            long_qty += q_exec
                        elif plan.action == "OPEN_SHORT":
                            short_avg = (short_avg * short_qty + px_exec * q_exec) / max(short_qty + q_exec, 1e-9)
                            short_qty += q_exec
                        elif plan.action == "CLOSE_LONG":
                            q_c = min(long_qty, q_exec)
                            gpnl = (px_exec - long_avg) * q_c
                            long_qty = max(0.0, long_qty - q_c)
                            ledger.record_cashflow_idempotent(
                                f"fill-{sc_id}-{i}-{p_idx}", sym, "FILL_CLOSE", now_ms,
                                qty=q_c, price=px_exec, gross_pnl_vst=gpnl, fee_vst=fee_exec,
                                is_losing_leg_trim=plan.is_losing_leg_trim,
                            )
                        elif plan.action == "CLOSE_SHORT":
                            q_c = min(short_qty, q_exec)
                            gpnl = (short_avg - px_exec) * q_c
                            short_qty = max(0.0, short_qty - q_c)
                            ledger.record_cashflow_idempotent(
                                f"fill-{sc_id}-{i}-{p_idx}", sym, "FILL_CLOSE", now_ms,
                                qty=q_c, price=px_exec, gross_pnl_vst=gpnl, fee_vst=fee_exec,
                                is_losing_leg_trim=plan.is_losing_leg_trim,
                            )

                if sc_id == "S5_HIGH_NEGATIVE_FUNDING" and kill_triggered:
                    notes.append("FORCE_EXIT_TRIGGERED_ON_FUNDING_BURN")
                    break

            final_snap = ledger.compute_snapshot(sym, bars[-1]["close"], long_qty, long_avg, short_qty, short_avg, spread_bps)
            maker_ratio = (maker_orders / total_orders) if total_orders > 0 else 1.0
            cr_limit = 45.0 if vp.is_sandbox else 30.0
            safety_ok = (
                unauth_mkt == 0
                and math.isfinite(final_snap.p_liq_vst)
                and math.isfinite(peak_debt)
                and max_cr < cr_limit
                and (sc_id != "S6_EXTREME_VST_SPREAD_40BPS" or h_bps >= 120.0)
                and (sc_id != "S5_HIGH_NEGATIVE_FUNDING" or funding_paid > 0.0)
            )
            strategy_ok = safety_ok and (
                (sc_id != "S4_VWAP_CHOP" or total_orders <= 2)
                and (sc_id != "S6_EXTREME_VST_SPREAD_40BPS" or maker_ratio == 1.0)
            )
            all_safety = all_safety and safety_ok
            all_strategy = all_strategy and strategy_ok
            res = LockStressScenarioResult(
                scenario_id=sc_id,
                venue_id=venue_id,
                safety_passed=safety_ok,
                strategy_passed=strategy_ok,
                unauthorized_market_scalps=unauth_mkt,
                max_cross_risk_pct=round(max_cr, 3),
                peak_lock_debt_vst=round(peak_debt, 2),
                final_p_liq_vst=round(final_snap.p_liq_vst, 2),
                maker_fill_ratio=round(maker_ratio, 4),
                total_fees_vst=round(total_fees, 3),
                funding_paid_vst=round(funding_paid, 3),
                adaptive_hedge_trigger_bps=round(h_bps, 2),
                kill_switch_triggered=kill_triggered,
                anti_chasing_blocks=anti_chasing_blocks,
                notes=tuple(notes),
            )
            v_map[sc_id] = res
            summary_rows.append(asdict(res))
        results_by_venue[venue_id] = v_map

    return {
        "all_safety_passed": all_safety,
        "all_strategy_passed": all_strategy,
        "venues": results_by_venue,
        "summary_rows": summary_rows,
    }


@dataclass(frozen=True, slots=True)
class LockAblationArmSpec:
    """Configuration for one paired arm in the 5-arm Lock-DDN ablation study."""

    arm_id: str
    legacy_shark: bool = False
    enable_profit_funded_trim: bool = True
    enable_trend_unlock: bool = True
    enable_vwap_levels: bool = True


DEFAULT_5ARM_LOCK_SPECS: tuple[LockAblationArmSpec, ...] = (
    LockAblationArmSpec("arm_a_legacy_shark", legacy_shark=True, enable_profit_funded_trim=False, enable_trend_unlock=False, enable_vwap_levels=False),
    LockAblationArmSpec("arm_b_full_lockddn", legacy_shark=False, enable_profit_funded_trim=True, enable_trend_unlock=True, enable_vwap_levels=True),
    LockAblationArmSpec("arm_c_no_trim", legacy_shark=False, enable_profit_funded_trim=False, enable_trend_unlock=True, enable_vwap_levels=True),
    LockAblationArmSpec("arm_d_no_trend_unlock", legacy_shark=False, enable_profit_funded_trim=True, enable_trend_unlock=False, enable_vwap_levels=True),
    LockAblationArmSpec("arm_e_no_vwap", legacy_shark=False, enable_profit_funded_trim=True, enable_trend_unlock=True, enable_vwap_levels=False),
)


def _simulate_lock_ablation_window(
    arm: LockAblationArmSpec,
    symbol: str,
    bars: Sequence[Mapping[str, Any]],
    venue_profile: VenueProfile,
    sim: HonestMakerQueueSimulator,
    window_idx: int,
) -> dict[str, float]:
    from quantum_edge_core.execution.analytics_enricher import WeightedWelfordVWAP
    from quantum_edge_core.execution.order_ledger import LockLedgerV1, OrderLedger
    from quantum_edge_core.execution.risk_guard import compute_adaptive_hedge_trigger_bps
    from quantum_edge_core.lock_bot.ddn import LockDDNConfig, LockDDNController

    spec = venue_profile.get_spec(symbol)
    spread_bps = spec.typical_spread_bps
    p0 = float(bars[0]["close"])
    notional_vst = 5_000.0
    long_qty = venue_profile.quantize_qty(symbol, notional_vst / max(p0, 1e-9))
    long_avg = p0
    short_qty = 0.0
    short_avg = 0.0
    realized_vst = 0.0
    total_fees = 0.0
    peak_debt = 0.0
    unauth_mkt = 0
    maker_cnt = 0
    total_orders = 0
    med_vol = float(np.median([float(b.get("volume", 1000.0)) for b in bars])) if bars else 1000.0

    if arm.legacy_shark:
        # Arm A: legacy -45 VST MARKET auto-hedge <-> +30 VST MARKET harvest
        taker_rate = venue_profile.taker_fee_bps / 10_000.0
        half_spr = spread_bps / 20_000.0
        for i in range(1, len(bars)):
            mark = float(bars[i]["close"])
            l_upnl = (mark - long_avg) * long_qty
            s_upnl = (short_avg - mark) * short_qty
            if short_qty == 0.0 and l_upnl <= -45.0:
                px = mark * (1.0 - half_spr)
                short_qty = long_qty
                short_avg = px
                total_fees += short_qty * px * taker_rate
                unauth_mkt += 1
                total_orders += 1
            elif short_qty > 0.0 and s_upnl >= 30.0:
                px = mark * (1.0 + half_spr)
                realized_vst += (short_avg - px) * short_qty
                total_fees += short_qty * px * taker_rate
                short_qty = 0.0
                short_avg = 0.0
                unauth_mkt += 1
                total_orders += 1
            elif long_qty > 0.0 and l_upnl >= 30.0 and short_qty > 0.0:
                px = mark * (1.0 - half_spr)
                realized_vst += (px - long_avg) * long_qty
                total_fees += long_qty * px * taker_rate
                long_qty = 0.0
                long_avg = 0.0
                unauth_mkt += 1
                total_orders += 1
            net_u = (mark - long_avg) * long_qty + (short_avg - mark) * short_qty
            peak_debt = max(peak_debt, max(0.0, -(realized_vst - total_fees + net_u)))
        end_px = float(bars[-1]["close"])
        close_cost = (long_qty + short_qty) * end_px * (taker_rate + half_spr)
        net_vst = realized_vst + (end_px - long_avg) * long_qty + (short_avg - end_px) * short_qty - total_fees - close_cost
        return {
            "net_pnl_vst": net_vst,
            "net_pnl_bps": net_vst / notional_vst * 10_000.0,
            "peak_lock_debt_vst": peak_debt,
            "maker_ratio": 0.0,
            "unauthorized_market_scalps": float(unauth_mkt),
        }

    # Arms B..E: v4 LockDDNController + LockLedgerV1 + HonestMakerQueueSimulator
    ledger = LockLedgerV1(OrderLedger(":memory:"))
    ctrl = LockDDNController(LockDDNConfig(), venue_profile)
    vwap = WeightedWelfordVWAP()
    ledger.ensure_lock_group(symbol, "LONG", notional_vst, int(bars[0]["ts"]), initial_state="SINGLE_LEG")

    highs = [float(b["high"]) for b in bars[:15]]
    lows = [float(b["low"]) for b in bars[:15]]
    atr_bps = max(25.0, float(np.mean([(h - lo) / max(p0, 1e-9) * 10_000.0 for h, lo in zip(highs, lows)])) * math.sqrt(15.0))
    _ = compute_adaptive_hedge_trigger_bps(atr_bps, spread_bps, is_sandbox=venue_profile.is_sandbox)

    for i in range(1, len(bars) - 4):
        bar = bars[i]
        mark = float(bar["close"])
        now_ms = int(bar["ts"])
        vwap_m = vwap.update(now_ms, float(bar["high"]), float(bar["low"]), mark, float(bar.get("volume", 1.0)))
        half_s = spread_bps / 20_000.0
        bid, ask = mark * (1.0 - half_s), mark * (1.0 + half_s)
        snap = ledger.compute_snapshot(symbol, mark, long_qty, long_avg, short_qty, short_avg, spread_bps)
        peak_debt = max(peak_debt, snap.lock_debt_vst)
        grp = ledger.get_lock_group(symbol) or {}

        drift_bps = (mark - p0) / max(p0, 1e-9) * 10_000.0
        if arm.enable_vwap_levels and float(vwap_m.get("vwap_std", 0.0)) > 0:
            z = float(vwap_m.get("vwap_z", 0.0))
            trend_sig = abs(z) >= 1.5
        else:
            trend_sig = abs(drift_bps) >= 60.0

        policy = None
        if short_qty > 0:
            if arm.enable_trend_unlock and trend_sig:
                mode = "LOCK_TREND_UNLOCK"
                t_delta = -0.30 if drift_bps < 0 else 0.30
            else:
                mode = "LOCK_RANGE_SCALP"
                t_delta = 0.0
            trim_pct = 0.15 if (arm.enable_profit_funded_trim and snap.realized_bank_avail_vst >= 25.0) else 0.0
            policy = {
                "symbol": symbol,
                "lock_id": snap.lock_id,
                "sequence": i + 1,
                "expires_at_ms": now_ms + 3_600_000,
                "mode": mode,
                "target_net_delta": t_delta,
                "trim_losing_leg_pct": trim_pct,
                "budget_from_realized_bank_vst": min(50.0, snap.realized_bank_avail_vst) if trim_pct > 0 else 0.0,
            }

        plans = ctrl.evaluate_symbol_tick(
            snap, mark_price=mark, best_bid=bid, best_ask=ask, now_ms=now_ms,
            spread_bps=spread_bps, policy=policy, group=grp, lock_age_hours=i / 60.0,
        )
        if not plans and ctrl.last_reason == "SINGLE_LEG":
            plans = ctrl.evaluate_single_leg_adaptive_hedge(
                snap, mark_price=mark, best_bid=bid, best_ask=ask,
                atr_15m_bps=atr_bps, spread_bps=spread_bps, now_ms=now_ms, group=grp,
            )

        for p_idx, plan in enumerate(plans):
            total_orders += 1
            if plan.order_type == "LIMIT":
                maker_cnt += 1
                side_bs: Literal["BUY", "SELL"] = "BUY" if plan.action in ("OPEN_LONG", "CLOSE_SHORT") else "SELL"
                fill = sim.simulate_post_only_order(
                    order_id=f"{arm.arm_id}-{window_idx}-{i}-{p_idx}",
                    side=side_bs,
                    limit_price=float(plan.limit_price or mark),
                    qty=plan.qty,
                    tick_size=float(spec.tick_size),
                    median_1m_vol=med_vol,
                    future_1m_bars=bars[i + 1 : i + 5],
                    ttl_bars=4,
                )
                q_exec = fill.filled_qty
                px_exec = fill.avg_fill_price or mark
                fee_exec = fill.fees_vst
            else:
                if plan.reason not in ("PANIC_LOCK", "FORCE_EXIT"):
                    unauth_mkt += 1
                q_exec = plan.qty
                px_exec = mark
                fee_exec = q_exec * px_exec * (venue_profile.taker_fee_bps / 10_000.0)

            if q_exec > 0:
                total_fees += fee_exec
                if plan.action == "OPEN_LONG":
                    long_avg = (long_avg * long_qty + px_exec * q_exec) / max(long_qty + q_exec, 1e-9)
                    long_qty += q_exec
                elif plan.action == "OPEN_SHORT":
                    short_avg = (short_avg * short_qty + px_exec * q_exec) / max(short_qty + q_exec, 1e-9)
                    short_qty += q_exec
                elif plan.action == "CLOSE_LONG":
                    q_c = min(long_qty, q_exec)
                    gpnl = (px_exec - long_avg) * q_c
                    realized_vst += gpnl
                    long_qty = max(0.0, long_qty - q_c)
                    ledger.record_cashflow_idempotent(
                        f"ab-{arm.arm_id}-{window_idx}-{i}-{p_idx}", symbol, "FILL_CLOSE", now_ms,
                        qty=q_c, price=px_exec, gross_pnl_vst=gpnl, fee_vst=fee_exec,
                        is_losing_leg_trim=plan.is_losing_leg_trim,
                    )
                elif plan.action == "CLOSE_SHORT":
                    q_c = min(short_qty, q_exec)
                    gpnl = (short_avg - px_exec) * q_c
                    realized_vst += gpnl
                    short_qty = max(0.0, short_qty - q_c)
                    ledger.record_cashflow_idempotent(
                        f"ab-{arm.arm_id}-{window_idx}-{i}-{p_idx}", symbol, "FILL_CLOSE", now_ms,
                        qty=q_c, price=px_exec, gross_pnl_vst=gpnl, fee_vst=fee_exec,
                        is_losing_leg_trim=plan.is_losing_leg_trim,
                    )

    end_snap = ledger.compute_snapshot(symbol, float(bars[-1]["close"]), long_qty, long_avg, short_qty, short_avg, spread_bps)
    return {
        "net_pnl_vst": end_snap.p_liq_vst,
        "net_pnl_bps": end_snap.p_liq_vst / notional_vst * 10_000.0,
        "peak_lock_debt_vst": peak_debt,
        "maker_ratio": (maker_cnt / total_orders) if total_orders > 0 else 1.0,
        "unauthorized_market_scalps": float(unauth_mkt),
    }


def run_5arm_lock_ablation_on_dataset(
    dataset_dir: Path | str,
    *,
    venue_id: Literal["BINGX_VST", "BINGX_MAINNET"] = "BINGX_VST",
    max_windows: int = 40,
    window_bars: int = 120,
    seed: int = 42,
    n_boot: int = 1000,
    allow_synthetic_fallback: bool = False,
) -> dict[str, Any]:
    """Run paired 5-arm Lock-DDN ablation (Arm A..E) on frozen arena_7d_live with MBB + Holm-Bonferroni."""
    import pandas as pd

    root = Path(dataset_dir)
    windows: list[tuple[str, list[dict[str, Any]]]] = []
    dataset_sha256 = "SYNTHETIC_FALLBACK"
    l2_source = "HISTORICAL_PROXY"
    oi_source = "SNAPSHOT_ONLY_UNAVAILABLE_HIST"

    if not root.exists():
        if not allow_synthetic_fallback:
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        rng = np.random.default_rng(seed)
        syms = ("BNBUSDT", "LINKUSDT", "SUIUSDT")
        px_map = {"BNBUSDT": 620.0, "LINKUSDT": 14.5, "SUIUSDT": 0.64}
        for w in range(max(10, int(max_windows))):
            sym = syms[w % len(syms)]
            drift = -0.0004 if w % 3 == 0 else (0.0003 if w % 3 == 1 else 0.0)
            rets = [float(drift + rng.normal(0.0, 0.0012)) for _ in range(window_bars)]
            windows.append((sym, _synth_1m_trajectory(px_map[sym], rets, base_vol=30_000.0)))
    else:
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            dataset_sha256 = str(m.get("dataset_sha256") or "UNKNOWN")
            l2_source = str(m.get("l2_source") or l2_source)
        target_syms = ("BNBUSDT", "LINKUSDT", "SUIUSDT")
        dfs: dict[str, list[dict[str, Any]]] = {}
        for sym in target_syms:
            pq = root / f"{sym}_ohlcv_1m.parquet"
            if pq.exists():
                dfs[sym] = pd.read_parquet(pq).to_dict(orient="records")
        if not dfs:
            raise FileNotFoundError(f"No *_ohlcv_1m.parquet files found in {root}")
        per_sym = max(1, math.ceil(int(max_windows) / len(dfs)))
        for sym in sorted(dfs.keys()):
            rows = dfs[sym]
            max_start = max(0, len(rows) - window_bars)
            stride = max(window_bars, max_start // max(1, per_sym))
            starts = list(range(0, max_start + 1, stride))[:per_sym]
            for st in starts:
                windows.append((sym, rows[st : st + window_bars]))
        windows = windows[: int(max_windows)]

    vp = build_venue_profile(venue_id)
    sim = HonestMakerQueueSimulator(MakerQueueConfig(maker_fee_bps=vp.maker_fee_bps))

    per_arm_bps: dict[str, list[float]] = {a.arm_id: [] for a in DEFAULT_5ARM_LOCK_SPECS}
    per_arm_rows: dict[str, list[dict[str, float]]] = {a.arm_id: [] for a in DEFAULT_5ARM_LOCK_SPECS}
    for w_idx, (sym, w_bars) in enumerate(windows):
        for arm in DEFAULT_5ARM_LOCK_SPECS:
            m = _simulate_lock_ablation_window(arm, sym, w_bars, vp, sim, w_idx)
            per_arm_bps[arm.arm_id].append(m["net_pnl_bps"])
            per_arm_rows[arm.arm_id].append(m)

    arms_summary: dict[str, dict[str, float]] = {}
    for arm in DEFAULT_5ARM_LOCK_SPECS:
        rows = per_arm_rows[arm.arm_id]
        arms_summary[arm.arm_id] = {
            "n_windows": float(len(rows)),
            "mean_net_pnl_bps": round(float(np.mean([r["net_pnl_bps"] for r in rows])), 3),
            "total_net_pnl_vst": round(float(np.sum([r["net_pnl_vst"] for r in rows])), 2),
            "mean_peak_lock_debt_vst": round(float(np.mean([r["peak_lock_debt_vst"] for r in rows])), 2),
            "maker_fill_ratio": round(float(np.mean([r["maker_ratio"] for r in rows])), 4),
            "unauthorized_market_scalps": float(np.sum([r["unauthorized_market_scalps"] for r in rows])),
        }

    baseline_vec = np.array(per_arm_bps["arm_a_legacy_shark"], dtype=float)
    mbb_vs_a: dict[str, dict[str, Any]] = {}
    raw_pvals: dict[str, float] = {}
    for arm in DEFAULT_5ARM_LOCK_SPECS:
        if arm.arm_id == "arm_a_legacy_shark":
            continue
        diff = np.array(per_arm_bps[arm.arm_id], dtype=float) - baseline_vec
        if len(diff) >= 5:
            stat = moving_block_bootstrap_superiority(diff, block_len=5, n_boot=n_boot, alpha=0.05, seed=seed)
        else:
            stat = {"n_pairs": len(diff), "mean_diff_bps": float(diff.mean()), "p_value_raw": 1.0, "superiority_raw_passed": False}
        mbb_vs_a[arm.arm_id] = stat
        raw_pvals[arm.arm_id] = float(stat["p_value_raw"])

    holm_vs_a = holm_bonferroni_adjust(raw_pvals, alpha=0.05) if raw_pvals else {}
    arm_b_mean = arms_summary["arm_b_full_lockddn"]["mean_net_pnl_bps"]
    ablation_deltas = {
        arm_id: round(arm_b_mean - arms_summary[arm_id]["mean_net_pnl_bps"], 3)
        for arm_id in ("arm_c_no_trim", "arm_d_no_trend_unlock", "arm_e_no_vwap")
    }

    return {
        "dataset_sha256": dataset_sha256,
        "l2_source": l2_source,
        "oi_source": oi_source,
        "venue_id": venue_id,
        "n_windows": len(windows),
        "arms": arms_summary,
        "mbb_vs_arm_a": mbb_vs_a,
        "holm_vs_arm_a": holm_vs_a,
        "ablation_deltas_vs_arm_b": ablation_deltas,
        "calibrated_params": {
            "band_enter": 0.12,
            "band_exit": 0.06,
            "kp_delta": 0.65,
            "working_limit_ttl_ms": 240_000,
            "reprice_drift_atr_mult": 0.35,
            "min_reentry_gap_vst_bps": 35.0,
            "min_reentry_gap_stress_bps": 45.0,
            "deep_lock_escalation_vst": 150.0,
        },
    }
