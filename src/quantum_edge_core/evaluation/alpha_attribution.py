"""Read-only realized trade attribution, standardized drift detection, and paired inference."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class TradeRecordInput(_Record):
    trade_id: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    entry_price: float = Field(gt=0)
    exit_price: float = Field(gt=0)
    notional_vst: float = Field(gt=0)
    gross_pnl_vst: float
    fees_vst: float = Field(default=0, ge=0)
    slippage_bps: float = Field(default=0, ge=0)
    funding_vst: float = 0
    mfe_bps: float = 0
    mae_bps: float = 0
    htf_status: Literal["ALIGNED", "COUNTER_TREND_SCALED", "COUNTER_TREND_UNSANCTIONED", "NEUTRAL"] = "NEUTRAL"
    trigger_source: str = "UNKNOWN"
    indicator_tags: list[str] = Field(default_factory=list)
    ts_utc: datetime

    @property
    def net_pnl_vst(self) -> float:
        return self.gross_pnl_vst - self.fees_vst - self.funding_vst - self.notional_vst * self.slippage_bps / 10000

    @property
    def net_bps(self) -> float:
        return self.net_pnl_vst * 10000 / self.notional_vst


class HoldDecisionInput(_Record):
    decision_id: str
    symbol: str
    best_future_move_bps: float
    roundtrip_cost_bps: float = Field(ge=0)
    ts_utc: datetime


class DriftSignal(_Record):
    triggered: bool
    trade_index: int
    ph_stat: float
    rolling_mean_bps: float
    recommended_action: Literal["NONE", "SCALE_0_5X_AND_HIGH_THINKING"]


class AttributionSummaryV1(_Record):
    total_trades: int
    win_rate: float
    gross_pnl_vst: float
    total_fees_vst: float
    total_funding_vst: float
    total_slippage_vst: float
    net_pnl_vst: float
    net_expectancy_bps: float
    profit_factor: float | None
    max_drawdown_vst: float
    avg_mfe_bps: float
    avg_mae_bps: float
    hold_quality: float | None
    unsanctioned_countertrend_count: int
    by_symbol: dict
    by_htf_status: dict
    by_trigger: dict
    by_indicator: dict
    drift_signal: DriftSignal


class StandardizedPageHinkley:
    """One-sided detector for deterioration, using fixed in-control mean and scale."""

    def __init__(self, mu0_bps=10.0, sigma0_bps=20.0, delta_z=0.25, lambda_z=7.8):
        if not all(map(math.isfinite, (mu0_bps, sigma0_bps, delta_z, lambda_z))) or sigma0_bps <= 0 or delta_z < 0 or lambda_z <= 0:
            raise ValueError("Invalid Page-Hinkley parameters")
        self.mu0_bps, self.sigma0_bps = mu0_bps, sigma0_bps
        self.delta_z, self.lambda_z = delta_z, lambda_z
        self.m = self.min_m = 0.0
        self.index = -1
        self.window = deque(maxlen=40)

    def update(self, net_bps: float) -> DriftSignal:
        if not math.isfinite(net_bps):
            raise ValueError("Nonfinite trade return")
        self.index += 1
        self.window.append(net_bps)
        self.m += -(net_bps - self.mu0_bps) / self.sigma0_bps - self.delta_z
        self.min_m = min(self.m, self.min_m)
        ph = self.m - self.min_m
        triggered = bool(ph > self.lambda_z)
        return DriftSignal(triggered=triggered, trade_index=self.index, ph_stat=ph,
                           rolling_mean_bps=sum(self.window) / len(self.window),
                           recommended_action="SCALE_0_5X_AND_HIGH_THINKING" if triggered else "NONE")

    def detect(self, values: Iterable[float]) -> DriftSignal:
        signal = DriftSignal(triggered=False, trade_index=-1, ph_stat=0, rolling_mean_bps=0,
                             recommended_action="NONE")
        for value in values:
            signal = self.update(value)
            if signal.triggered:
                break
        return signal


def moving_block_bootstrap_noninferiority(diff_bps, *, block_len=5, n_boot=5000,
                                           alpha=0.05, margin_bps=-2.0, seed=42):
    """One-sided percentile lower bound for the paired mean with contiguous overlapping blocks."""
    values = np.asarray(diff_bps, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A nonempty finite vector of paired differences is required")
    if block_len < 1 or n_boot < 1 or not 0 < alpha < 1 or not math.isfinite(margin_bps):
        raise ValueError("Invalid bootstrap parameters")
    n = len(values)
    width = min(block_len, n)
    offsets = np.arange(width)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    batch = max(1, min(256, 100000 // n))
    for start in range(0, n_boot, batch):
        count = min(batch, n_boot - start)
        starts = rng.integers(n - width + 1, size=(count, math.ceil(n / width)))
        samples = values[(starts[:, :, None] + offsets).reshape(count, -1)[:, :n]]
        means[start:start + count] = samples.mean(axis=1)
    lower = float(np.quantile(means, alpha))
    return {"mean_diff_bps": float(values.mean()), "lower_bound_bps": lower, "ci_lower_95_bps": lower,
            "margin_bps": margin_bps, "noninferiority_passed": lower > margin_bps,
            "n_pairs": n, "block_len": width, "n_boot": n_boot, "alpha": alpha}


def _metrics(trades: Sequence[TradeRecordInput]):
    n = len(trades)
    net = [t.net_pnl_vst for t in trades]
    positive = sum(max(v, 0) for v in net)
    negative = sum(max(-v, 0) for v in net)
    balance = peak = drawdown = 0.0
    for pnl in net:
        balance += pnl
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    return dict(total_trades=n, win_rate=sum(v > 0 for v in net)/n if n else 0,
                gross_pnl_vst=sum(t.gross_pnl_vst for t in trades),
                total_fees_vst=sum(t.fees_vst for t in trades),
                total_slippage_vst=sum(t.slippage_bps * t.notional_vst / 10000 for t in trades),
                total_funding_vst=sum(t.funding_vst for t in trades),
                net_pnl_vst=sum(net), net_expectancy_bps=sum(t.net_bps for t in trades)/n if n else 0,
                profit_factor=positive/negative if negative else None, max_drawdown_vst=drawdown,
                avg_mfe_bps=sum(t.mfe_bps for t in trades)/n if n else 0,
                avg_mae_bps=sum(t.mae_bps for t in trades)/n if n else 0)


def _rows(path, table):
    if path is None or not Path(path).is_file():
        return
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    if not Path(str(path) + "-wal").exists():
        uri += "&immutable=1"
    elif not Path(str(path) + "-shm").is_file():
        return
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            for row in db.execute(f"SELECT * FROM {table}"):
                yield dict(row)


def _object(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


class AlphaAttributionEngine:
    def __init__(self, *, lambda_z: float = 7.8):
        self.lambda_z = lambda_z

    def evaluate(self, trades, holds=()) -> AttributionSummaryV1:
        def utc_key(t):
            dt = t.ts_utc
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()
        records = sorted((TradeRecordInput.model_validate(t) for t in trades), key=utc_key)
        holds = [HoldDecisionInput.model_validate(h) for h in holds]
        groups = {key: defaultdict(list) for key in ("symbol", "htf_status", "trigger", "indicator")}
        for trade in records:
            groups["symbol"][trade.symbol].append(trade)
            groups["htf_status"][trade.htf_status].append(trade)
            groups["trigger"][trade.trigger_source].append(trade)
            for tag in set(trade.indicator_tags):
                groups["indicator"][tag].append(trade)
        detector = StandardizedPageHinkley(lambda_z=self.lambda_z)
        signal = detector.detect(())
        for trade in records:
            signal = detector.update(trade.net_bps)
        return AttributionSummaryV1(**_metrics(records),
            **{f"by_{kind}": {k: _metrics(v) for k, v in grouped.items()} for kind, grouped in groups.items()},
            hold_quality=sum(h.best_future_move_bps < h.roundtrip_cost_bps + 15 for h in holds)/len(holds) if holds else None,
            unsanctioned_countertrend_count=sum(t.htf_status == "COUNTER_TREND_UNSANCTIONED" for t in records),
            drift_signal=signal)

    @staticmethod
    def load_from_runtime(ledger_db, orders_db, trade_journal_jsonl):
        """Join outcome data by decision id; an order acknowledgement alone is never a realized trade."""
        records = {}
        def merge(row):
            key = row.get("trade_id") or row.get("decision_id")
            if key:
                records.setdefault(str(key), {}).update({k: v for k, v in row.items() if v is not None})
        for row in _rows(orders_db, "orders"):
            merge(row)
        for row in _rows(ledger_db, "decision_audits"):
            merged = {**_object(row.get("decision_json")), **_object(row.get("execution_json")), **row}
            # BUG-16 fix: outcome_pnl_vst in decision_audits is ALREADY net of fees/funding/slippage.
            # Reconstruct gross_pnl_vst = outcome_pnl_vst + fees + funding + slippage so TradeRecordInput.net_pnl_vst == outcome_pnl_vst
            if merged.get("outcome_pnl_vst") is not None and merged.get("gross_pnl_vst") is None:
                fees_v = float(merged.get("fees_vst") or 0.0)
                fund_v = float(merged.get("funding_vst") or 0.0)
                slip_bps = float(merged.get("slippage_bps") or 0.0)
                notional_v = float(merged.get("notional_vst") or 0.0)
                if notional_v <= 0.0 and merged.get("margin_vst") and merged.get("leverage"):
                    notional_v = float(merged["margin_vst"]) * float(merged["leverage"])
                slip_v = notional_v * slip_bps / 10_000.0 if notional_v > 0.0 else 0.0
                merged["gross_pnl_vst"] = float(merged["outcome_pnl_vst"]) + fees_v + fund_v + slip_v
            for source, target in (("outcome_mfe_bps", "mfe_bps"), ("outcome_mae_bps", "mae_bps")):
                if merged.get(source) is not None:
                    merged.setdefault(target, merged[source])
            merge(merged)
        joined_decisions = set()
        if trade_journal_jsonl is not None and Path(trade_journal_jsonl).is_file():
            with Path(trade_journal_jsonl).open(encoding="utf-8") as handle:
                for line in handle:
                    row = _object(line)
                    decision, trade = row.get("decision_id"), row.get("trade_id")
                    if decision and trade and trade != decision:
                        row = {**records.get(str(decision), {}), **row}
                        joined_decisions.add(str(decision))
                    merge(row)
        for decision in joined_decisions:
            records.pop(decision, None)
        trades, holds = [], []
        for key, row in records.items():
            try:
                if row.get("action") == "HOLD" or "best_future_move_bps" in row:
                    holds.append(HoldDecisionInput.model_validate(row))
                else:
                    row.setdefault("trade_id", key)
                    row.setdefault("side", row.get("action"))
                    if not row.get("notional_vst") and row.get("margin_vst") and row.get("leverage"):
                        row["notional_vst"] = float(row["margin_vst"]) * float(row["leverage"])
                    trades.append(TradeRecordInput.model_validate(row))
            except (ValidationError, ValueError, TypeError):
                continue
        return trades, holds


def _validated_bootstrap(values, block_len, n_boot, alpha):
    values = np.asarray(values, dtype=float)
    if values.ndim not in (1,2) or len(values)<10 or not np.isfinite(values).all():
        raise ValueError('bootstrap requires at least 10 finite paired observations')
    if not 0<alpha<1 or block_len<1 or n_boot<1:
        raise ValueError('invalid bootstrap parameters')
    return values, min(int(block_len),len(values))


def _mbb_means(values, width, n_boot, seed):
    n=len(values); rng=np.random.default_rng(seed)
    means=np.empty((n_boot,)+values.shape[1:])
    offsets=np.arange(width)
    for start in range(0,n_boot,128):
        count=min(128,n_boot-start)
        starts=rng.integers(n-width+1,size=(count,math.ceil(n/width)))
        idx=(starts[:,:,None]+offsets).reshape(count,-1)[:,:n]
        means[start:start+count]=values[idx].mean(axis=1)
    return means


def moving_block_bootstrap_superiority(diff_bps, *, block_len=5,n_boot=5000,alpha=.05,seed=42):
    values,width=_validated_bootstrap(diff_bps,block_len,n_boot,alpha)
    if values.ndim!=1: raise ValueError('superiority requires a vector')
    mean=float(values.mean()); raw=_mbb_means(values,width,n_boot,seed)
    p=(1+int(np.sum(raw-mean>=mean)))/(n_boot+1)
    return dict(n_pairs=len(values),mean_diff_bps=mean,ci_lower_95_bps=float(np.quantile(raw,alpha)),
        ci_upper_95_bps=float(np.quantile(raw,1-alpha)),p_value_raw=p,superiority_raw_passed=bool(p<alpha and mean>0))


def holm_bonferroni_adjust(raw_pvalues, *, alpha=.05):
    if not 0<alpha<1 or any(not np.isfinite(p) or not 0<=p<=1 for p in raw_pvalues.values()):
        raise ValueError('invalid p-values or alpha')
    result={}; running=0.; active=True; m=len(raw_pvalues)
    for i,(arm,p) in enumerate(sorted(raw_pvalues.items(),key=lambda x:(x[1],x[0]))):
        adjusted=min(1.,max(running,float(p)*(m-i))); running=adjusted
        reject=bool(active and p<=alpha/(m-i)); active=reject
        result[arm]=dict(p_value_raw=float(p),p_value_holm=adjusted,threshold=alpha/(m-i),reject_h0=reject)
    return result


def hansen_spa_test(diff_matrix_bps, *, block_len=5,n_boot=5000,alpha=.05,seed=42):
    d,width=_validated_bootstrap(diff_matrix_bps,block_len,n_boot,alpha)
    if d.ndim!=2 or d.shape[1]<1: raise ValueError('SPA requires a nonempty model matrix')
    n,k=d.shape; avg=d.mean(axis=0); centered=d-avg
    variance=np.mean(centered**2,axis=0)
    for lag in range(1,min(block_len,n-1)+1):
        variance+=2*(1-lag/(block_len+1))*np.sum(centered[lag:]*centered[:-lag],axis=0)/n
    omega=np.sqrt(np.maximum(variance,1e-12)); t=np.sqrt(n)*avg/omega
    observed=max(0.,float(t.max()))
    cut=-np.sqrt(2*np.log(max(np.log(max(n,3)),1.0001)))
    mu=np.where(t<=cut,avg,0.)
    boot=np.maximum(0.,(_mbb_means(centered+mu,width,n_boot,seed)*np.sqrt(n)/omega).max(axis=1))
    p=(1+int(np.sum(boot>=observed)))/(n_boot+1)
    return dict(n_windows=n,n_models=k,t_spa=observed,p_spa_consistent=p,spa_rejected_h0=bool(p<alpha),best_model_index=int(np.argmax(t)))
