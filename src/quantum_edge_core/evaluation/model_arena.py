"""Offline, paired-window comparison of recorded decisions from four model arms."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
import re
from typing import Literal, get_args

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
                       'arm_c0_codex_stateless','arm_d_hybrid_4b_cloud','arm_e_claude_extra','arm_d_hermes_standalone']


class ArenaArmConfig(BaseModel):
    arm_id: ArenaArmIdV3
    transport_kind: str
    local_llm_url: str | None = None
    max_iecu_budget: float = Field(default=2_150_000., gt=0)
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


class ArenaIsolationHarness:
    def __init__(self, run_id: str, expected_dataset_sha256: str, shm_root: _Path = _Path('/dev/shm/quantumedge/arena')):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', run_id):
            raise ValueError('invalid run_id')
        root = _Path(shm_root).resolve()
        if not root.is_relative_to(_Path('/dev/shm').resolve()):
            raise ValueError('arena isolation requires /dev/shm')
        self.run_id, self.expected_dataset_sha256, self.shm_root = run_id, expected_dataset_sha256, root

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
            dataset_hash_match=True,sqlite_initial_rows=counts,llama_slots_erased=erased,llama_erase_status=status,clean_cache_verified=True)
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


def build_default_arena_arms_v3(*, local_llm_url: str | None = None) -> list[ArenaArmConfig]:
    return [ArenaArmConfig(arm_id=name, transport_kind=kind,
                local_llm_url=local_llm_url if kind == 'hybrid-4b-cloud' else None,
                max_windows=60 if name == 'arm_c0_codex_stateless' else None)
            for name,kind in [
                ('arm_0_no_llm_baseline','baseline'),('arm_a_carbon','gemini'),
                ('arm_b_hydrogen','gemini'),('arm_c_codex','codex'),
                ('arm_c0_codex_stateless','codex'),('arm_d_hybrid_4b_cloud','hybrid-4b-cloud'),
                ('arm_e_claude_extra','claude'),('arm_d_hermes_standalone','readonly')]]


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
        return sum(float(r['iecu']) for r in rows if now-18000 < r['ts_epoch'] <= now)
