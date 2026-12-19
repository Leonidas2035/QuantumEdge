"""Deterministic 2-Stage Progressive Disclosure Orchestrator & RAM-First PreFetchCoordinator.

Eliminates O(N^2) ReAct loops by gathering all 4 asset contexts in RAM prior to
inference, running a fast Stage-1 cross-asset screen (thinking_level=LOW), and
drilling down on at most 1 candidate in Stage-2 before delegating execution to
the canonical HarnessBridge -> LeanRiskGuard -> LeanExecutor -> OrderLedger pipeline.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Any, Literal, Mapping, Protocol, Sequence, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.contracts.optimization import (
    CritiqueVerdictV1,
    DecisionAuditV1,
    ExternalAdvisoryV1,
    ForecastBundleV1,
    HoldBlockerCode,
    MarketFeatureSetV1,
    ScenarioEvalV1,
    ScreeningDecisionV1,
    SymbolScenariosV1,
    ThinkingLevel,
    TradeDecisionV2,
)
from quantum_edge_core.execution.analytics_enricher import (
    compute_btc_beta, compute_structural_levels, closed_analytics_bars, classify_pava_liqmap_distance,
)
from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats,
    BingXRestRateLimiter,
    GLOBAL_API_BUDGET_STATS,
    OhlcvRamTtlCache,
    _exec_rest_call,
    cancel_vst_order_by_id,
    fetch_full_vst_context,
    fetch_vst_status,
    is_vst_sandbox_client,
    normalize_compact_symbol,
    to_ccxt_swap_symbol,
)
from quantum_edge_core.execution.harness_bridge import HarnessBridge
from quantum_edge_core.execution.market_context_serializer import (
    MarketContextSerializer,
    _compute_macd,
    _compute_rsi_wilder,
    _normalize_bars,
    resolve_tf_hierarchy,
)
from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
from quantum_edge_core.execution.risk_guard import (
    HTFAlignmentVerdict,
    compute_adaptive_hedge_trigger_bps,
    RiskConfig,
    evaluate_htf_alignment_gate,
    align_emergency_sl_beyond_hedge_trigger,
)
from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile
from quantum_edge_core.orchestrator.prompts import build_p0_static_prefix
from quantum_edge_ml.forecasting.scenario_engine import ScenarioEngine
from quantum_edge_ml.model_router.backends.local_llamacpp import LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT, LocalLlamaCppTransport
from quantum_edge_ml.model_router.backends.transport import (
    CodexDirectCliTransport,
    ImageAttachment,
    LLMRequest,
    LLMTransport,
)
from quantum_edge_ml.model_router.reasoning_router import ReasoningEffortRouter
from quantum_edge_ml.model_router.usage_ledger import UsageLedger

logger = logging.getLogger("quantum_edge_core.orchestrator.deterministic_orchestrator")

ModelT = TypeVar("ModelT", bound=BaseModel)


def extract_account_risk_limits(
    bundle: Any,
    override: RiskConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact session risk_limits block for P2.account so the LLM sees actual caps."""
    if isinstance(override, RiskConfig):
        return {
            "max_margin_vst": override.max_margin_vst,
            "max_leverage": override.max_leverage,
            "max_notional_vst": override.max_notional_per_pair_vst,
            "max_open_pos": override.max_open_positions,
        }
    if isinstance(override, Mapping):
        return {
            "max_margin_vst": override.get("max_margin_vst", 1000.0),
            "max_leverage": override.get("max_leverage", 50),
            "max_notional_vst": override.get("max_notional_vst", override.get("max_notional_per_pair_vst", 50_000.0)),
            "max_open_pos": override.get("max_open_pos", override.get("max_open_positions", 3)),
        }
    vst_rl = (getattr(bundle, "vst_status", None) or {}).get("risk_limits")
    if isinstance(vst_rl, Mapping):
        return dict(vst_rl)
    for ctx in (getattr(bundle, "contexts_by_symbol", None) or {}).values():
        ctx_rl = (ctx or {}).get("risk_limits")
        if isinstance(ctx_rl, Mapping) and ctx_rl:
            return {
                "max_margin_vst": ctx_rl.get("max_margin_vst", 1000.0),
                "max_leverage": ctx_rl.get("max_leverage", 50),
                "max_notional_vst": ctx_rl.get(
                    "max_notional_vst",
                    float(ctx_rl.get("max_margin_vst", 1000.0)) * float(ctx_rl.get("max_leverage", 50)),
                ),
                "max_open_pos": ctx_rl.get("max_open_positions", ctx_rl.get("max_open_pos", 3)),
            }
    dflt = RiskConfig()
    return {
        "max_margin_vst": dflt.max_margin_vst,
        "max_leverage": dflt.max_leverage,
        "max_notional_vst": dflt.max_notional_per_pair_vst,
        "max_open_pos": dflt.max_open_positions,
    }


class LocalForecastProvider:
    """In-RAM cached ForecastPipeline manager producing calibrated ForecastBundleV1 per cycle."""

    def __init__(
        self,
        *,
        horizon: Literal["5m", "15m", "1h"] = "15m",
        timeframe: str = "15m",
        horizon_steps: int = 3,
        refit_interval_sec: float = 3600.0,
        random_state: int = 42,
    ) -> None:
        from quantum_edge_ml.forecasting.pipeline import ForecastModelCache

        self.horizon = horizon
        self.timeframe = timeframe
        self.horizon_steps = int(horizon_steps)
        self.refit_interval_sec = float(refit_interval_sec)
        self.random_state = int(random_state)
        self.model_cache = ForecastModelCache(ttl_sec=self.refit_interval_sec)
        self._pipelines: dict[str, tuple[float, Any]] = {}
        self._hmm_1h: dict[str, tuple[float, Any]] = {}
        self.last_used_tf_by_symbol: dict[str, str] = {}
        self.last_hmm_tf_by_symbol: dict[str, str] = {}
        # RAM-only pending-horizon online DtACI resolution buffers: sym -> deque[(resolve_ts_ms, p0, raw_q10_bps, raw_q90_bps)]
        from collections import deque
        self._pending_aci_horizons: dict[str, deque[tuple[float, float, float, float]]] = {}
        self._last_enqueued_bar_ts: dict[str, float] = {}
        self.aci_online_updates_total: int = 0

    def reset_ram_caches(self) -> None:
        self.model_cache.invalidate()
        self._pipelines.clear()
        self._hmm_1h.clear()
        self.last_used_tf_by_symbol.clear()
        self.last_hmm_tf_by_symbol.clear()
        self._pending_aci_horizons.clear()
        self._last_enqueued_bar_ts.clear()
        self.aci_online_updates_total = 0

    @staticmethod
    def _bars_to_ohlcv_df(bars: Sequence[Any]) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for b in bars:
            if isinstance(b, Mapping):
                rows.append(
                    {
                        "ts": float(b.get("ts") if b.get("ts") is not None else b.get("timestamp", 0)),
                        "open": float(b["open"]),
                        "high": float(b["high"]),
                        "low": float(b["low"]),
                        "close": float(b["close"]),
                        "volume": float(b.get("volume", 0.0)),
                    }
                )
            elif isinstance(b, (list, tuple)) and len(b) >= 6:
                rows.append(
                    {
                        "ts": float(b[0]),
                        "open": float(b[1]),
                        "high": float(b[2]),
                        "low": float(b[3]),
                        "close": float(b[4]),
                        "volume": float(b[5]),
                    }
                )
        rows.sort(key=lambda r: r["ts"])
        if not rows:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]).astype(float)
        return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).astype(float)

    def build_forecasts(
        self,
        bundle: PreFetchedBundle,
        *,
        now_monotonic: float | None = None,
    ) -> dict[str, ForecastBundleV1]:
        """Fit/reuse cached in-RAM ForecastPipelines (15m LGBM + 1h CausalHMM) and return ForecastBundleV1."""
        from quantum_edge_ml.forecasting.pipeline import CausalHMMFilter, ForecastPipeline

        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        out: dict[str, ForecastBundleV1] = {}
        for sym, ctx in bundle.contexts_by_symbol.items():
            ohlcv = (ctx or {}).get("ohlcv_by_tf") or {}
            chosen_tf: str | None = None
            bars: Sequence[Any] = ()
            seen_tfs: set[str] = set()
            for cand_tf in (self.timeframe, "15m", "1h", "5m"):
                if cand_tf in seen_tfs:
                    continue
                seen_tfs.add(cand_tf)
                cand_bars = ohlcv.get(cand_tf) or []
                if len(cand_bars) >= 40:
                    chosen_tf = cand_tf
                    bars = cand_bars
                    break
            if len(bars) < 40 or chosen_tf is None:
                continue
            self.last_used_tf_by_symbol[sym] = chosen_tf
            try:
                from collections import deque

                df = self._bars_to_ohlcv_df(bars)
                if len(df) < 40 or df["close"].nunique() < 5:
                    continue
                # BUG-08 fix: NEVER broadcast live scalar microstructure metrics across historical OHLCV rows!
                # BUG-07 fix: strict timestamp inner-join alignment with BTCUSDT bars (never positional [-len(df):]).
                btc_ctx = bundle.contexts_by_symbol.get("BTCUSDT") or {}
                btc_bars = ((btc_ctx.get("ohlcv_by_tf") or {}).get(chosen_tf)) or []
                btc_df: pd.DataFrame | None = None
                if btc_bars:
                    btc_df_cand = self._bars_to_ohlcv_df(btc_bars)
                    if len(btc_df_cand) >= 10:
                        btc_df = btc_df_cand
                        aligned_btc = ForecastPipeline.align_btc_close_by_ts(df, btc_df)
                        if aligned_btc is not None:
                            df["btc_close"] = aligned_btc.values

                cached = self._pipelines.get(sym)
                if cached is None or (now - cached[0]) >= self.refit_interval_sec:
                    pipe = ForecastPipeline.fit_from_ohlcv(
                        df,
                        horizon_steps=self.horizon_steps,
                        random_state=self.random_state,
                    )
                    self._pipelines[sym] = (now, pipe)
                    self.model_cache.put(
                        sym, pipe, horizon=self.horizon, horizon_steps=self.horizon_steps
                    )
                else:
                    pipe = cached[1]

                # Online DtACI resolution: resolve any matured pending horizon on closed bars in RAM
                last_bar_ts = float(df["ts"].iloc[-1]) if "ts" in df.columns and len(df) else 0.0
                last_close = float(df["close"].iloc[-1]) if len(df) else 0.0
                tf_step_ms = {"5m": 300_000.0, "15m": 900_000.0, "1h": 3_600_000.0}.get(chosen_tf, 900_000.0)
                if last_bar_ts > 0.0 and last_close > 0.0:
                    q_buf = self._pending_aci_horizons.get(sym)
                    if q_buf:
                        while q_buf and last_bar_ts >= q_buf[0][0]:
                            _res_ts, p0, raw_lo, raw_hi = q_buf.popleft()
                            if p0 > 0.0:
                                y_true_bps = (last_close - p0) / p0 * 10_000.0
                                pipe.update_aci_online(y_true_bps, raw_lo, raw_hi)
                                self.aci_online_updates_total += 1

                hmm_features_override: np.ndarray | None = None
                self.last_hmm_tf_by_symbol[sym] = chosen_tf
                bars_1h = ohlcv.get("1h") or []
                if len(bars_1h) >= 60:
                    df_1h = self._bars_to_ohlcv_df(bars_1h)
                    if len(df_1h) >= 60 and df_1h["close"].nunique() >= 5:
                        hmm_1h_x, _ = ForecastPipeline.build_causal_features(df_1h)
                        cached_h = self._hmm_1h.get(sym)
                        if cached_h is None or (now - cached_h[0]) >= self.refit_interval_sec:
                            hmm_1h = CausalHMMFilter(
                                n_states=3, random_state=self.random_state
                            ).fit(hmm_1h_x)
                            self._hmm_1h[sym] = (now, hmm_1h)
                        else:
                            hmm_1h = cached_h[1]
                        pipe.hmm_1h = hmm_1h
                        hmm_features_override = hmm_1h_x
                        self.last_hmm_tf_by_symbol[sym] = "1h"

                fc_bundle = pipe.predict_bundle(
                    symbol=sym,
                    ohlcv_df=df,
                    hmm_features=hmm_features_override,
                    horizon=self.horizon,
                    horizon_steps=self.horizon_steps,
                )
                out[sym] = fc_bundle
                # Enqueue new bar horizon into RAM-only DtACI pending buffer
                if (
                    last_bar_ts > 0.0
                    and last_close > 0.0
                    and last_bar_ts > self._last_enqueued_bar_ts.get(sym, -1.0)
                    and pipe.last_raw_q10_bps is not None
                    and pipe.last_raw_q90_bps is not None
                ):
                    q_buf = self._pending_aci_horizons.setdefault(sym, deque(maxlen=64))
                    q_buf.append((
                        last_bar_ts + self.horizon_steps * tf_step_ms,
                        last_close,
                        float(pipe.last_raw_q10_bps),
                        float(pipe.last_raw_q90_bps),
                    ))
                    self._last_enqueued_bar_ts[sym] = last_bar_ts
            except Exception as exc:
                logger.warning("LocalForecastProvider failed soft for %s: %s", sym, exc)
        return out


def scope_vst_status_to_symbols(
    vst_status: Mapping[str, Any],
    allowed_symbols: Sequence[str],
) -> dict[str, Any]:
    """Return a copy of vst_status filtered strictly to allowed_symbols.

    Prevents manual trades or sibling bots on shared demo/live accounts from
    polluting LLM prompts, ReasoningEffortRouter exposure, or LeanRiskGuard caps.
    """
    allowed = {
        normalize_compact_symbol(str(s)) or str(s).strip().upper()
        for s in allowed_symbols
        if str(s).strip()
    }
    scoped = dict(vst_status)
    all_positions = list(vst_status.get("open_positions") or [])
    all_orders = list(vst_status.get("open_orders") or [])

    scoped_positions = [
        dict(p)
        for p in all_positions
        if (normalize_compact_symbol(str(p.get("symbol") or "")) or str(p.get("symbol") or "").strip().upper())
        in allowed
    ]
    scoped_orders = [
        dict(o)
        for o in all_orders
        if (normalize_compact_symbol(str(o.get("symbol") or "")) or str(o.get("symbol") or "").strip().upper())
        in allowed
    ]

    scoped["open_positions"] = scoped_positions
    scoped["open_orders"] = scoped_orders
    scoped["open_positions_count"] = len(scoped_positions)
    scoped["open_orders_count"] = len(scoped_orders)
    scoped["open_positions_symbols"] = sorted(
        {
            normalize_compact_symbol(str(p.get("symbol") or ""))
            for p in scoped_positions
            if p.get("symbol")
        }
    )
    scoped["open_orders_symbols"] = sorted(
        {
            normalize_compact_symbol(str(o.get("symbol") or ""))
            for o in scoped_orders
            if o.get("symbol")
        }
    )
    scoped["allowed_symbols"] = sorted(allowed)
    scoped["ignored_foreign_positions_count"] = len(all_positions) - len(scoped_positions)
    scoped["ignored_foreign_orders_count"] = len(all_orders) - len(scoped_orders)
    return scoped


def format_forecast_for_prompt(
    forecast: ForecastBundleV1 | Mapping[str, Any] | None,
) -> Any:
    """Render ForecastBundleV1 (or compatible dict) via dense compact wire string."""
    if forecast is None:
        return None
    if isinstance(forecast, ForecastBundleV1):
        return forecast.to_compact_prompt_str()
    if isinstance(forecast, Mapping):
        try:
            return ForecastBundleV1.model_validate(forecast).to_compact_prompt_str()
        except Exception:
            return dict(forecast)
    return forecast


def format_external_advisory_line(advisory: Any) -> str:
    """Render compact EXT_MACRO_V1 line for Stage-1/Stage-2 P2 when advisory is available."""
    if advisory is None:
        return ""
    status = getattr(advisory, "status", None)
    if status == "UNAVAILABLE":
        return ""
    if hasattr(advisory, "to_compact_prompt_line"):
        return str(advisory.to_compact_prompt_line())
    if isinstance(advisory, Mapping) and advisory.get("status") != "UNAVAILABLE":
        try:
            return ExternalAdvisoryV1.model_validate(advisory).to_compact_prompt_line()
        except Exception:
            return ""
    return ""


def format_market_feature_line(feat: MarketFeatureSetV1 | Mapping[str, Any] | None) -> str:
    """Render compact FEAT_V1 line for Stage-1/Stage-2 P2 when MarketFeatureSetV1 is available."""
    if feat is None:
        return ""
    if isinstance(feat, MarketFeatureSetV1):
        return feat.to_compact_prompt_line()
    if isinstance(feat, Mapping) and feat.get("symbol"):
        try:
            return MarketFeatureSetV1.model_validate(feat).to_compact_prompt_line()
        except Exception:
            return ""
    return ""


def leg_availability(bundle):
    legs = {(symbol, side): "FREE" for symbol in sorted(bundle.contexts_by_symbol)
            for side in ("LONG", "SHORT")}
    for order in bundle.vst_status.get("open_orders") or []:
        key = (order.get("symbol"), str(order.get("positionSide") or "").upper())
        if key in legs and not order.get("reduceOnly"):
            legs[key] = "PENDING"
    for pos in bundle.vst_status.get("open_positions") or []:
        key = (pos.get("symbol"), str(pos.get("positionSide") or pos.get("side")).upper())
        if key in legs:
            legs[key] = f"OPEN(uPnL={pos.get('unrealized_pnl')})"
    return legs


def format_scenario_line(scen: SymbolScenariosV1 | Mapping[str, Any] | None) -> str:
    """Render compact SCEN_V1 line for Stage-1/Stage-2 P2 when ScenarioEngine eval is present."""
    if scen is None:
        return ""
    if isinstance(scen, SymbolScenariosV1):
        return scen.to_compact_prompt_line()
    if isinstance(scen, Mapping) and scen.get("symbol") and "long_eval" in scen and "short_eval" in scen:
        try:
            return SymbolScenariosV1.model_validate(scen).to_compact_prompt_line()
        except Exception:
            return ""
    return ""


def _range_edge_bps(
    context: Mapping[str, Any],
    forecast: ForecastBundleV1 | Mapping[str, Any],
    btc_regime: str,
    serializer: MarketContextSerializer,
) -> tuple[float, float]:
    """Estimate the available move toward the midpoint of a closed-bar range."""
    snapshot = context.get("market_snapshot") or {}
    price = float(snapshot.get("last_price") or 0.0)
    asof = snapshot.get("ts_utc")
    if price <= 0 or not asof or snapshot.get("is_stale"):
        return 0.0, 0.0
    asof_ms = datetime.fromisoformat(str(asof)).timestamp() * 1000
    fc = forecast.model_dump() if isinstance(forecast, ForecastBundleV1) else forecast
    rp = fc.get("regime_probs") or {}
    inst = ((context.get("microstructure_and_liquidity") or {}).get("institutional_features") or {})
    inst_reg = str(inst.get("regime") or "").strip().upper()
    ker20 = inst.get("ker20", inst.get("ker_20"))
    vz = inst.get("vwap_z")
    p_hmm_dn = float(rp.get("DOWN", 0.0) or 0.0)
    p_hmm_up = float(rp.get("UP", 0.0) or 0.0)
    block_long_bounce = (
        inst_reg == "TREND_DN"
        or p_hmm_dn >= 0.45
        or (isinstance(ker20, (int, float)) and ker20 >= 0.30 and isinstance(vz, (int, float)) and vz < -0.5)
    )
    block_short_bounce = (
        inst_reg == "TREND_UP"
        or p_hmm_up >= 0.45
        or (isinstance(ker20, (int, float)) and ker20 >= 0.30 and isinstance(vz, (int, float)) and vz > 0.5)
    )
    p_side = (fc.get("barrier_probs") or {}).get(
        "neither", rp.get("RANGE", 0.0)
    )
    bars = context.get("ohlcv_by_tf") or {}
    for tf, step_ms in (("15m", 900_000), ("1h", 3_600_000)):
        closed = [
            bar for bar in _normalize_bars(bars.get(tf) or [])
            if 0 < bar["ts"] <= asof_ms - step_ms
        ]
        if len(closed) < 8:
            continue
        if float(p_side or 0.0) < 0.45 and btc_regime != "RANGE":
            adx = serializer.build_structural_profile(tf, closed).get("adx14")
            if adx is None or adx >= 22.0:
                continue
        low = min(bar["low"] for bar in closed[-16:])
        high = max(bar["high"] for bar in closed[-16:])
        if not low <= price <= high or high <= low:
            continue
        range_fraction = (price - low) / (high - low)
        drift_bps = abs((high + low) / 2.0 - price) / price * 10_000
        if range_fraction <= 0.25:
            return (0.0 if block_long_bounce else drift_bps), 0.0
        if range_fraction >= 0.75:
            return 0.0, (0.0 if block_short_bounce else drift_bps)
        return 0.0, 0.0
    return 0.0, 0.0


def compute_btc_leader_pulse_v4(*, live_price, closes_15m, closes_1h):
    values = [live_price, *closes_15m, *closes_1h]
    if not all(math.isfinite(float(v)) and float(v)>0 for v in values):
        raise ValueError("BTC pulse requires finite positive prices")
    def ret(base):
        return (live_price/base-1)*10000
    quarter = ret(closes_15m[-1]) if len(closes_15m) else 0.
    hour = ret(closes_1h[-1]) if len(closes_1h) else 0.
    closed = (closes_1h[-1]/closes_1h[-5]-1)*10000 if len(closes_1h)>=5 else 0.
    live = ret(closes_1h[-4]) if len(closes_1h)>=4 else closed
    conflict = (closed>25 and quarter < -30) or (closed < -25 and quarter>30) or closed*live < -900
    return dict(btc_4h_closed_ret_bps=closed,btc_4h_live_ret_bps=live,
                chg_4h_bps=live,chg_15m_bps=quarter,chg_1h_bps=hour,
                btc_impulse_conflict=bool(conflict),
                btc_4h_regime="UP" if live>=60 else "DOWN" if live<=-60 else "RANGE")


def format_btc_leader_line(market_leader: Mapping[str, Any] | None) -> str:
    """Render compact read-only BTC_LEADER macro pulse line for Stage-1/Stage-2 P2."""
    if not isinstance(market_leader, Mapping) or market_leader.get("px") is None:
        return ""
    closed = market_leader.get("btc_4h_closed_ret_bps", market_leader.get("chg_4h_bps", 0.0))
    quarter = market_leader.get("chg_15m_live_bps", market_leader.get("chg_15m_bps", 0.0))
    four_hour = f"|4h={closed}bps"
    if "chg_4h_live_bps" in market_leader:
        live = market_leader["chg_4h_live_bps"]
        conflict = abs(quarter) >= 40 and (closed * quarter < 0 or (live is not None and closed * live < 0))
        live_text = f"{live}bps" if live is not None else "NA"
        flag = ("Y" if conflict else "N") if live is not None else "NA"
        four_hour = f"|4h_closed={closed}bps|4h_live={live_text}|conflict={flag}"
    if "btc_impulse_conflict" in market_leader:
        # Legacy pulse field remains available to older consumers; v4 is explicit.
        flag = "Y" if market_leader["btc_impulse_conflict"] else "N"
        live = market_leader["btc_4h_live_ret_bps"]
        four_hour = f"|4h_closed={closed:.1f}bps|4h_live={live:.1f}bps|conflict={flag}"
    return (
        f"BTC_LEADER|px={market_leader.get('px')}"
        f"|15m={quarter}bps"
        f"|1h={market_leader.get('chg_1h_bps', 0.0)}bps"
        f"{four_hour}"
        f"|rsi15m={market_leader.get('rsi14_15m', 50.0)}"
        f"|mc15m={market_leader.get('macd_15m', 'FLAT')}"
        f"|trend={market_leader.get('trend', 'RANGE')}"
    )


def compute_btc_liqmap(bars_1h: Sequence[Any], *, now_ms: float, current_price: float) -> dict[str, Any]:
    """Nearest estimated BTC liquidation zones from fully closed hourly bars (LiqMap V2 + PAVA confidence)."""
    from tools.liqmap.cli import (
        _bucket as _liq_bucket,
        _dist_bucket as _liq_dist_bucket,
        _load_confidence as _load_liq_confidence,
    )
    from tools.liqmap.model import build_heatmap as compute_liq_map, classify_regime

    closed = []
    for bar in bars_1h:
        if isinstance(bar, Mapping):
            row = [bar.get('ts', bar.get('timestamp')), *[bar.get(k) for k in ('open','high','low','close','volume')]]
        else:
            row = list(bar[:6])
        if len(row) == 6 and row[0] is not None and float(row[0]) + 3_600_000 <= now_ms:
            if all(v is not None and math.isfinite(float(v)) for v in row) and min(float(v) for v in row[1:5]) > 0:
                closed.append([float(v) for v in row])
    result = {'source': 'OHLCV_MODEL', 'source_type': 'SYNTHETIC_HEURISTIC', 'up': None, 'dn': None}
    if len(closed) < 2 or current_price <= 0:
        return result
    closed.sort(key=lambda row: row[0])
    current_regime = classify_regime(closed, len(closed))
    zones = compute_liq_map(closed, symbol='BTCUSDT')['zones']
    for key, side, above in [('up','SHORT_LIQ',True), ('dn','LONG_LIQ',False)]:
        candidates = [z for z in zones if z['side'] == side and (z['price'] > current_price if above else z['price'] < current_price)]
        if candidates:
            zone = min(candidates, key=lambda z: abs(z['price'] - current_price))
            b = _liq_bucket(zone.get('intensity'))
            d = _liq_dist_bucket(zone.get('dist_pct'))
            cal_conf = _load_liq_confidence(current_regime, d, b, side) if (b and d) else None
            # tools.liqmap.model reports dist_pct in percent. Recompute in bps.
            result[key] = {
                **zone,
                'confidence': cal_conf,
                'calibrated_confidence': cal_conf,
                **classify_pava_liqmap_distance(zone.get('dist_pct'), cal_conf),
                'dist_bps': round((zone['price']/current_price-1)*10000, 2),
            }
    return result


def format_btc_liqmap_line(market_leader: Mapping[str, Any] | None) -> str:
    if not isinstance(market_leader, Mapping) or not isinstance(market_leader.get('liqmap'), Mapping):
        return ''
    liqmap = market_leader['liqmap']
    def zone_text(key):
        zone = liqmap.get(key)
        if not zone:
            return 'NA'
        return f"{zone['price']}({zone['dist_bps']:+.2f}bps,i={zone['intensity']})"
    return f"BTC_LIQMAP|px={market_leader.get('px')}|up={zone_text('up')}|dn={zone_text('dn')}|src=OHLCV_MODEL|source_type=SYNTHETIC_HEURISTIC"


def _build_btc_leader_pulse_from_bars(
    bars_15m: Sequence[Any],
    bars_1h: Sequence[Any] = (),
    *,
    live_price: float | None = None,
    live_tick_ms: float | None = None,
    include_live: bool = True,
    legacy_aliases: bool = True,
    now_ms: float | None = None,
) -> dict[str, Any] | None:
    """Build canonical BTCUSDT leader pulse dict purely from already-fetched OHLCV bars (0 REST calls)."""
    from quantum_edge_ml.forecasting.regime_hmm import StickyCausalHMM

    now_v = time.time() * 1000.0 if now_ms is None else float(now_ms)

    def _to_bar_dicts(raw_bars: Sequence[Any], step_ms: int) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for b in raw_bars or ():
            if isinstance(b, Mapping):
                ts = b.get("ts")
                if ts is None:
                    ts = b.get("timestamp")
                c_val = b.get("close")
                if c_val is None:
                    continue
                if ts is not None and float(ts) + step_ms > now_v:
                    continue
                out.append({
                    "ts": float(ts) if ts is not None else 0.0,
                    "open": float(b.get("open", c_val)),
                    "high": float(b.get("high", c_val)),
                    "low": float(b.get("low", c_val)),
                    "close": float(c_val),
                    "volume": float(b.get("volume", 0.0)),
                })
            elif isinstance(b, (list, tuple)) and len(b) >= 5:
                ts = float(b[0])
                if ts + step_ms > now_v:
                    continue
                out.append({
                    "ts": ts,
                    "open": float(b[1]),
                    "high": float(b[2]),
                    "low": float(b[3]),
                    "close": float(b[4]),
                    "volume": float(b[5]) if len(b) > 5 else 0.0,
                })
        return out

    closed_15m = _to_bar_dicts(bars_15m, 900_000)
    closed_1h = _to_bar_dicts(bars_1h, 3_600_000)
    closes_15m_list = [b["close"] for b in closed_15m]
    if len(closes_15m_list) < 2:
        return None
    closes_1h_list = [b["close"] for b in closed_1h]
    closes_4h_list = closes_1h_list[-1::-4][::-1] if len(closes_1h_list) >= 8 else []

    closes_15m = np.array(closes_15m_list, dtype=np.float64)
    px = float(closes_15m[-1])
    if px <= 0:
        return None
    prev_15m = float(closes_15m[-2])
    chg_15m_bps = ((px - prev_15m) / prev_15m * 10_000.0) if prev_15m > 0 else 0.0

    chg_1h_bps = 0.0
    if len(closes_1h_list) >= 2 and float(closes_1h_list[-2]) > 0:
        c1 = float(closes_1h_list[-2])
        chg_1h_bps = (float(closes_1h_list[-1]) - c1) / c1 * 10_000.0
    elif len(closes_15m) >= 5 and float(closes_15m[-5]) > 0:
        c1 = float(closes_15m[-5])
        chg_1h_bps = (px - c1) / c1 * 10_000.0

    chg_4h_bps = 0.0
    if len(closes_1h_list) >= 5 and float(closes_1h_list[-5]) > 0:
        c4 = float(closes_1h_list[-5])
        chg_4h_bps = (float(closes_1h_list[-1]) - c4) / c4 * 10_000.0
    elif len(closes_15m) >= 17 and float(closes_15m[-17]) > 0:
        c4 = float(closes_15m[-17])
        chg_4h_bps = (px - c4) / c4 * 10_000.0

    rsi14_15m = round(float(_compute_rsi_wilder(closes_15m, 14)[-1]), 1)
    macd_l, sig_l, hist = _compute_macd(closes_15m)
    if float(hist[-1]) > 0 and float(macd_l[-1]) >= float(sig_l[-1]):
        macd_15m = "BULL"
    elif float(hist[-1]) < 0 and float(macd_l[-1]) <= float(sig_l[-1]):
        macd_15m = "BEAR"
    else:
        macd_15m = "FLAT"

    if chg_4h_bps >= 15.0 or (chg_1h_bps >= 10.0 and macd_15m == "BULL"):
        trend = "BULL"
    elif chg_4h_bps <= -15.0 or (chg_1h_bps <= -10.0 and macd_15m == "BEAR"):
        trend = "BEAR"
    else:
        trend = "RANGE"

    btc_4h_regime: Literal["UP", "RANGE", "DOWN"] = "RANGE"
    btc_4h_p_down = 0.25
    btc_4h_p_up = 0.25
    hmm_src = (
        closes_4h_list
        if len(closes_4h_list) >= 40
        else (closes_1h_list if len(closes_1h_list) >= 60 else [])
    )
    if len(hmm_src) >= 40 and len(set(hmm_src)) >= 5:
        try:
            hmm_out = StickyCausalHMM().fit(hmm_src).latest_state(hmm_src)
            btc_4h_regime = hmm_out.dominant_regime
            btc_4h_p_down = round(hmm_out.p_down, 3)
            btc_4h_p_up = round(hmm_out.p_up, 3)
        except Exception:
            pass
    else:
        if chg_4h_bps <= -80.0:
            btc_4h_regime, btc_4h_p_down, btc_4h_p_up = "DOWN", 0.72, 0.10
        elif chg_4h_bps >= 80.0:
            btc_4h_regime, btc_4h_p_down, btc_4h_p_up = "UP", 0.10, 0.72

    live_metrics: dict[str, Any] = {}
    if include_live:
        live_metrics["chg_4h_live_bps"] = None
        if live_price is not None and math.isfinite(float(live_price)) and float(live_price) > 0:
            last = float(live_price)
            tick_ms = float(live_tick_ms) if live_tick_ms is not None else now_v
            if abs(now_v - tick_ms) <= 60_000:
                px = last
                for key, horizon in (("chg_4h_live_bps", 14_400_000), ("chg_15m_live_bps", 900_000)):
                    cutoff = tick_ms - horizon
                    anchor = next(
                        (bar["close"] for bar in reversed(closed_15m)
                         if bar["ts"] > 0 and cutoff - 900_000 < bar["ts"] + 900_000 <= cutoff),
                        None,
                    )
                    if anchor and anchor > 0:
                        live_metrics[key] = round((last / anchor - 1) * 10000, 1)
        if live_metrics.get("chg_4h_live_bps") is None:
            live_metrics["chg_4h_live_bps"] = round(chg_4h_bps, 1)
    canonical = compute_btc_leader_pulse_v4(live_price=px, closes_15m=closes_15m_list, closes_1h=closes_1h_list)
    if legacy_aliases:
        canonical["chg_4h_bps"] = round(chg_4h_bps, 1)
    return {
        "symbol": "BTCUSDT",
        "px": round(px, 2),
        "chg_15m_bps": round(chg_15m_bps, 1),
        "chg_1h_bps": round(chg_1h_bps, 1),
        "chg_4h_bps": round(chg_4h_bps, 1),
        **live_metrics,
        "rsi14_15m": rsi14_15m,
        "macd_15m": macd_15m,
        "trend": trend,
        "btc_4h_regime": btc_4h_regime,
        "btc_4h_p_down": btc_4h_p_down,
        "btc_4h_p_up": btc_4h_p_up,
        **canonical,
        "_closes_15m": closes_15m_list,
        "liqmap": compute_btc_liqmap(closed_1h, now_ms=now_v, current_price=px),
    }


def _resolve_atr_15m_bps(ctx: Mapping[str, Any], price: float) -> float:
    """Resolve real 15m ATR in bps from structural_levels -> institutional_features -> composite_signal -> fallback."""
    micro = ctx.get("microstructure_and_liquidity") or {}
    for sl_src in (ctx.get("structural_levels"), micro.get("structural_levels")):
        if isinstance(sl_src, Mapping):
            val = sl_src.get("atr_15m_bps")
            if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
                return float(val)
    inst = micro.get("institutional_features")
    if isinstance(inst, Mapping):
        val = inst.get("atr_15m_bps")
        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
            return float(val)
    comp = (micro.get("composite_signal") or {}).get("components") or {}
    atr_abs = float(comp.get("atr") or 0.0)
    if price > 0.0 and math.isfinite(atr_abs) and atr_abs > 0.0:
        return atr_abs / price * 10_000.0
    logger.warning("ATR 15m unavailable for %s; falling back to 40.0 bps", (ctx.get("market_snapshot") or {}).get("symbol", "?"))
    return 40.0


def _fetch_btc_leader_pulse(
    client: Any,
    *,
    include_live: bool = True,
    legacy_aliases: bool = True,
    ohlcv_cache: OhlcvRamTtlCache | None = None,
    rate_limiter: BingXRestRateLimiter | None = None,
    api_stats: ApiBudgetStats | None = None,
) -> dict[str, Any] | None:
    """Read-only BTCUSDT macro pulse + 4h StickyCausalHMM regime & 15m closes in RAM."""
    if not hasattr(client, "fetch_ohlcv"):
        return None
    target_stats = api_stats or GLOBAL_API_BUDGET_STATS
    try:
        from quantum_edge_ml.forecasting.regime_hmm import StickyCausalHMM

        ccxt_sym = to_ccxt_swap_symbol("BTCUSDT")

        btc_bars = {}
        now_ms = time.time() * 1000

        def _closed_closes(tf, bars):
            step_ms = {'15m': 900_000, '1h': 3_600_000}[tf]
            closed = [b for b in bars if float(b['ts']) + step_ms <= now_ms]
            btc_bars[tf] = closed
            return [float(b['close']) for b in closed]

        def _get_tf_closes(tf: str, limit: int) -> list[float]:
            if ohlcv_cache is not None:
                cached = ohlcv_cache.get("BTCUSDT", tf, limit)
                if cached is not None:
                    target_stats.inc_cache_hit(1)
                    return _closed_closes(tf, cached)
            raw = (
                _exec_rest_call(
                    client,
                    client.fetch_ohlcv,
                    ccxt_sym,
                    timeframe=tf,
                    limit=limit,
                    rate_limiter=rate_limiter,
                    stats=target_stats,
                )
                or []
            )
            parsed = [
                {
                    "ts": int(b[0]),
                    "open": float(b[1]),
                    "high": float(b[2]),
                    "low": float(b[3]),
                    "close": float(b[4]),
                    "volume": float(b[5]),
                }
                for b in raw
            ]
            if ohlcv_cache is not None and parsed:
                ohlcv_cache.put("BTCUSDT", tf, limit, parsed)
            return _closed_closes(tf, parsed)

        closes_15m_list = _get_tf_closes("15m", 120)
        if len(closes_15m_list) < 2:
            return None
        try:
            closes_1h_list = _get_tf_closes("1h", 240)
        except Exception:
            closes_1h_list = []
        # Derive causal 4h closes aligned to the latest 1h bar (zero extra 4h REST call)
        closes_4h_list = closes_1h_list[-1::-4][::-1] if len(closes_1h_list) >= 8 else []

        closes_15m = np.array(closes_15m_list, dtype=np.float64)
        px = float(closes_15m[-1])
        if px <= 0:
            return None
        prev_15m = float(closes_15m[-2])
        chg_15m_bps = ((px - prev_15m) / prev_15m * 10_000.0) if prev_15m > 0 else 0.0

        chg_1h_bps = 0.0
        if len(closes_1h_list) >= 2 and float(closes_1h_list[-2]) > 0:
            c1 = float(closes_1h_list[-2])
            chg_1h_bps = (float(closes_1h_list[-1]) - c1) / c1 * 10_000.0
        elif len(closes_15m) >= 5 and float(closes_15m[-5]) > 0:
            c1 = float(closes_15m[-5])
            chg_1h_bps = (px - c1) / c1 * 10_000.0

        chg_4h_bps = 0.0
        if len(closes_1h_list) >= 5 and float(closes_1h_list[-5]) > 0:
            c4 = float(closes_1h_list[-5])
            chg_4h_bps = (float(closes_1h_list[-1]) - c4) / c4 * 10_000.0
        elif len(closes_15m) >= 17 and float(closes_15m[-17]) > 0:
            c4 = float(closes_15m[-17])
            chg_4h_bps = (px - c4) / c4 * 10_000.0

        rsi14_15m = round(float(_compute_rsi_wilder(closes_15m, 14)[-1]), 1)
        macd_l, sig_l, hist = _compute_macd(closes_15m)
        if float(hist[-1]) > 0 and float(macd_l[-1]) >= float(sig_l[-1]):
            macd_15m = "BULL"
        elif float(hist[-1]) < 0 and float(macd_l[-1]) <= float(sig_l[-1]):
            macd_15m = "BEAR"
        else:
            macd_15m = "FLAT"

        if chg_4h_bps >= 15.0 or (chg_1h_bps >= 10.0 and macd_15m == "BULL"):
            trend = "BULL"
        elif chg_4h_bps <= -15.0 or (chg_1h_bps <= -10.0 and macd_15m == "BEAR"):
            trend = "BEAR"
        else:
            trend = "RANGE"

        # 4h StickyCausalHMM regime with deterministic fallback on short mock series
        btc_4h_regime: Literal["UP", "RANGE", "DOWN"] = "RANGE"
        btc_4h_p_down = 0.25
        btc_4h_p_up = 0.25
        hmm_src = (
            closes_4h_list
            if len(closes_4h_list) >= 40
            else (closes_1h_list if len(closes_1h_list) >= 60 else [])
        )
        if len(hmm_src) >= 40 and len(set(hmm_src)) >= 5:
            try:
                hmm_out = StickyCausalHMM().fit(hmm_src).latest_state(hmm_src)
                btc_4h_regime = hmm_out.dominant_regime
                btc_4h_p_down = round(hmm_out.p_down, 3)
                btc_4h_p_up = round(hmm_out.p_up, 3)
            except Exception:
                pass
        else:
            if chg_4h_bps <= -80.0:
                btc_4h_regime, btc_4h_p_down, btc_4h_p_up = "DOWN", 0.72, 0.10
            elif chg_4h_bps >= 80.0:
                btc_4h_regime, btc_4h_p_down, btc_4h_p_up = "UP", 0.10, 0.72

        live_metrics = {}
        if include_live:
            live_metrics["chg_4h_live_bps"] = None
            try:
                ticker = _exec_rest_call(client, client.fetch_ticker, ccxt_sym, rate_limiter=rate_limiter, stats=target_stats)
                last = float(ticker.get("last") or 0)
                tick_ms = float(ticker.get("timestamp") or now_ms)
                if math.isfinite(last) and last > 0 and abs(now_ms - tick_ms) <= 60_000:
                    px = last
                    for key, horizon in (("chg_4h_live_bps", 14_400_000), ("chg_15m_live_bps", 900_000)):
                        cutoff = tick_ms - horizon
                        anchor = next((bar["close"] for bar in reversed(btc_bars["15m"])
                                       if cutoff - 900_000 < bar["ts"] + 900_000 <= cutoff), None)
                        if anchor and anchor > 0:
                            live_metrics[key] = round((last / anchor - 1) * 10000, 1)
            except Exception as exc:
                logger.debug("BTC live ticker unavailable: %s", exc)
        canonical = compute_btc_leader_pulse_v4(live_price=px,closes_15m=closes_15m_list,closes_1h=closes_1h_list)
        if legacy_aliases:
            canonical["chg_4h_bps"] = round(chg_4h_bps,1)
        return {
            "symbol": "BTCUSDT",
            "px": round(px, 2),
            "chg_15m_bps": round(chg_15m_bps, 1),
            "chg_1h_bps": round(chg_1h_bps, 1),
            "chg_4h_bps": round(chg_4h_bps, 1),
            **live_metrics,
            "rsi14_15m": rsi14_15m,
            "macd_15m": macd_15m,
            "trend": trend,
            "btc_4h_regime": btc_4h_regime,
            "btc_4h_p_down": btc_4h_p_down,
            "btc_4h_p_up": btc_4h_p_up,
            **canonical,
            "_closes_15m": closes_15m_list,
            "liqmap": compute_btc_liqmap(btc_bars.get('1h', []), now_ms=now_ms, current_price=px),
        }
    except Exception:
        return None


def format_tactical_indicators_line(
    serializer: MarketContextSerializer,
    symbol: str,
    ctx: Mapping[str, Any],
) -> str:
    """Render compact tactical TF indicators (1h/15m/5m or legacy) for Stage-1 screening."""
    ohlcv = (ctx or {}).get("ohlcv_by_tf") or {}
    _, tact_tfs = resolve_tf_hierarchy(ohlcv)
    chunks: list[str] = []
    for tf in tact_tfs:
        bars = ohlcv.get(tf) or []
        if not bars:
            continue
        p = serializer.build_structural_profile(tf, bars)
        chunks.append(
            f"{tf}:rsi={p['rsi14']},adx={p['adx14']},di={p['di_diff']},mc={p['macd_cross']},"
            f"bb={p['bb_pos']},div={p['rsi_div']}/{p['macd_div']}"
        )
    if not chunks:
        return ""
    return f"TAC_IND|{symbol.upper()}|" + "|".join(chunks)


def serialize_stage2_candidate(
    serializer: MarketContextSerializer,
    cand_ctx: Mapping[str, Any],
    *,
    include_images: bool,
    ohlcv_tail: int = 25,
) -> tuple[str, list[ImageAttachment]]:
    """Serialize Stage-2 candidate context without duplicating 25-bar tactical candles."""
    if include_images:
        ser_cand = serializer.serialize_single_asset(
            cand_ctx,
            mode="hybrid_webp",
            ohlcv_tail=ohlcv_tail,
            include_full_liqmap=True,
        )
        return ser_cand.text, ser_cand.images

    snap = cand_ctx.get("market_snapshot") or {}
    sym = str(snap.get("symbol") or "UNKNOWN").upper()
    micro = cand_ctx.get("microstructure_and_liquidity") or {}
    ohlcv = cand_ctx.get("ohlcv_by_tf") or {}
    sections: list[str] = []

    header_obj: dict[str, Any] = {
        "sym": sym,
        "bid": snap.get("bid"),
        "ask": snap.get("ask"),
        "last": snap.get("last_price"),
        "spr_bps": snap.get("spread_bps"),
        "stale": snap.get("is_stale"),
        "deriv": cand_ctx.get("derivatives"),
        "of": (micro.get("orderflow") or {}).get("metrics", {}),
    }
    comp_raw = micro.get("composite_signal")
    if isinstance(comp_raw, Mapping) and comp_raw.get("signal") is not None:
        header_obj["comp"] = {
            "sig": comp_raw.get("signal"),
            "score": comp_raw.get("score"),
            "c": comp_raw.get("components"),
        }
    orderflow = micro.get("orderflow") or {}
    header_obj["of"] = dict(header_obj["of"])
    header_obj["of"]["cvd"] = orderflow.get("cvd_or_delta")
    header_obj["of"]["imbalance_top10"] = orderflow.get("imbalance_top10", header_obj["of"].get("imbalance_top10"))
    sections.append("META:" + json.dumps(header_obj, separators=(",", ":"), sort_keys=True))

    if "liqmap" in micro:
        sections.append(serializer.encode_liqmap_csv(micro["liqmap"]))
    if "orderbook" in cand_ctx:
        sections.append(serializer.encode_orderbook_csv(cand_ctx["orderbook"], top_n=15))

    strat_tfs, tact_tfs = resolve_tf_hierarchy(ohlcv)
    for tf in (*strat_tfs, *tact_tfs):
        bars = ohlcv.get(tf) or []
        if not bars:
            continue
        ref_hash = hashlib.sha256(
            json.dumps(bars, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        prof = serializer.build_structural_profile(tf, bars)
        sections.append(
            f"PROF_{tf}:"
            + serializer.encode_structural_profile_wire(prof)
            + f"|ref={ref_hash}"
        )
        if tf in tact_tfs:
            # Lossless OHLCV_TICK_V1 for tactical TFs only (no duplicate DELTA_BPS_V1)
            sections.append(serializer.encode_ohlcv_tick_delta(sym, tf, bars[-ohlcv_tail:]))

    return "\n".join(sections), []


class EffortRouterProtocol(Protocol):
    """Protocol for Phase 6 adaptive reasoning effort routing."""

    def select_level(
        self,
        *,
        symbol: str,
        ctx: dict[str, Any],
        forecast: dict[str, Any] | None,
        vst_status: dict[str, Any],
        stage: int = 2,
    ) -> tuple[float, ThinkingLevel]: ...


@dataclass(slots=True)
class AssembledStagePrompt:
    """Normalized 3-layer prompt payload consumed by DeterministicTradingOrchestrator."""

    p0_static: str
    p1_slow: str
    p2_dynamic: str
    images: list[ImageAttachment] = field(default_factory=list)
    prefix_hash: str = ""
    context_hash: str = ""


class StagePromptAssemblerProtocol(Protocol):
    """Protocol implemented by StatelessStagePromptAssembler (Phase 3) and PrefixContextAssembler (Phase 4)."""

    def assemble_stage1(
        self,
        *,
        bundle: PreFetchedBundle,
        trigger_summary: str,
        forecasts_by_symbol: dict[str, dict[str, Any] | ForecastBundleV1] | None = None,
    ) -> AssembledStagePrompt: ...

    def assemble_stage2(
        self,
        *,
        bundle: PreFetchedBundle,
        candidate_symbol: str,
        stage1_summary: dict[str, Any],
        forecast: dict[str, Any] | ForecastBundleV1 | None = None,
    ) -> AssembledStagePrompt: ...


@dataclass(slots=True)
class PreFetchedBundle:
    """In-memory multi-asset snapshot gathered before LLM invocation (zero SSD writes)."""

    snapshot_id: str
    vst_status: dict[str, Any]
    contexts_by_symbol: dict[str, dict[str, Any]]
    fetch_ms: float
    market_leader: dict[str, Any] | None = None
    external_advisory: ExternalAdvisoryV1 | None = None
    features_by_symbol: dict[str, MarketFeatureSetV1] = field(default_factory=dict)
    scenarios_by_symbol: dict[str, SymbolScenariosV1] = field(default_factory=dict)
    lock_snapshots: dict[str, Any] = field(default_factory=dict)
    account_risk_ctx: dict[str, Any] | None = None


class PreFetchCoordinator:
    """Parallel in-memory collector for VST status and pair-scoped FullMarketContexts."""

    def __init__(
        self,
        exchange_client: Any,
        symbols: Sequence[str] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"),
        risk_config: RiskConfig | None = None,
        *,
        include_btc_leader: bool = True,
        include_live_btc: bool = True,
        ohlcv_cache: OhlcvRamTtlCache | None = None,
        market_bridge: Any | None = None,
        replay_recorder: Any | None = None,
        rate_limiter: BingXRestRateLimiter | None = None,
        api_stats: ApiBudgetStats | None = None,
        external_intel_client: Any | None = None,
        market_context_observer: Callable[[Mapping[str, Any]], None] | None = None,
        venue_profile: VenueProfile | None = None,
        lock_ledger: Any | None = None,
    ) -> None:
        self.client = exchange_client
        self.symbols = tuple(s.upper() for s in symbols)
        self.risk_config = risk_config or RiskConfig()
        self.include_btc_leader = bool(include_btc_leader)
        self.include_live_btc = include_live_btc
        self.ohlcv_cache = ohlcv_cache if ohlcv_cache is not None else OhlcvRamTtlCache()
        self.market_bridge = market_bridge
        self.replay_recorder = replay_recorder
        self.rate_limiter = rate_limiter
        self.api_stats = api_stats
        self.external_intel_client = external_intel_client
        self.market_context_observer = market_context_observer
        self.venue_profile = venue_profile or build_venue_profile("BINGX_VST")
        self.lock_ledger = lock_ledger

    def reset_ram_caches(self) -> None:
        with self.ohlcv_cache._lock:
            self.ohlcv_cache._store.clear()

    async def fetch_all(self, *, include_analytics: bool = True) -> PreFetchedBundle:
        t0 = time.perf_counter()
        raw_vst_status = await asyncio.to_thread(
            fetch_vst_status,
            self.client,
            fallback_symbols=self.symbols,
            rate_limiter=self.rate_limiter,
            stats=self.api_stats,
        )
        ctx_tasks = [
            asyncio.to_thread(
                fetch_full_vst_context,
                self.client,
                sym,
                self.risk_config,
                ("1m", "5m", "15m", "1h", "4h", "1d"),
                350,
                50,
                include_analytics,
                history_bars_for_ml=350,
                ohlcv_cache=self.ohlcv_cache,
                market_bridge=self.market_bridge,
                shared_vst_status=raw_vst_status,
                rate_limiter=self.rate_limiter,
                api_stats=self.api_stats,
            )
            for sym in self.symbols
        ]
        fetch_btc = self.include_btc_leader and "BTCUSDT" not in self.symbols
        btc_task = (
            asyncio.to_thread(
                _fetch_btc_leader_pulse,
                self.client,
                include_live=(self.include_live_btc or self.risk_config.enable_anti_knife_gate
                              or self.risk_config.trading_style == "shark-lock-ddn"),
                legacy_aliases=False,
                ohlcv_cache=self.ohlcv_cache,
                rate_limiter=self.rate_limiter,
                api_stats=self.api_stats,
            )
            if fetch_btc
            else None
        )
        if btc_task is not None:
            market_leader, *ctx_models = await asyncio.gather(btc_task, *ctx_tasks)
        else:
            ctx_models = list(await asyncio.gather(*ctx_tasks))
            market_leader = None
        vst_status = scope_vst_status_to_symbols(raw_vst_status, self.symbols)
        contexts = {
            sym: m.model_dump(mode="json") for sym, m in zip(self.symbols, ctx_models)
        }
        # BUG-05 fix: when BTCUSDT is in self.symbols, derive market_leader directly from already-fetched bars (0 extra REST calls)
        if market_leader is None and self.include_btc_leader and "BTCUSDT" in contexts:
            btc_ctx = contexts["BTCUSDT"]
            btc_ohlcv = btc_ctx.get("ohlcv_by_tf") or {}
            btc_snap = btc_ctx.get("market_snapshot") or {}
            market_leader = _build_btc_leader_pulse_from_bars(
                btc_ohlcv.get("15m") or [],
                btc_ohlcv.get("1h") or [],
                live_price=btc_snap.get("last_price"),
                include_live=(
                    self.include_live_btc
                    or self.risk_config.enable_anti_knife_gate
                    or self.risk_config.trading_style == "shark-lock-ddn"
                ),
                legacy_aliases=False,
            )
        btc_closes_15m: list[float] = []
        btc_reg: Literal["UP", "RANGE", "DOWN"] = "RANGE"
        btc_p_dn = 0.0
        btc_p_up = 0.0
        if isinstance(market_leader, dict):
            btc_closes_15m = list(market_leader.pop("_closes_15m", None) or [])
            reg_raw = str(market_leader.get("btc_4h_regime") or "RANGE").upper()
            if reg_raw in ("UP", "RANGE", "DOWN"):
                btc_reg = reg_raw  # type: ignore[assignment]
            btc_p_dn = float(market_leader.get("btc_4h_p_down") or 0.0)
            btc_p_up = float(market_leader.get("btc_4h_p_up") or 0.0)
        elif "BTCUSDT" in contexts:
            btc_bars_15m = ((contexts["BTCUSDT"].get("ohlcv_by_tf") or {}).get("15m")) or []
            btc_closes_15m = [float(b["close"]) for b in btc_bars_15m if isinstance(b, Mapping) and b.get("close")]

        features_by_symbol: dict[str, MarketFeatureSetV1] = {}
        now_ms_fetch = time.time() * 1000.0
        for sym, ctx in contexts.items():
            spread = float((ctx.get("market_snapshot") or {}).get("spread_bps") or 0)
            micro = ctx.get("microstructure_and_liquidity") or {}
            avwap_lock_val: float | None = None
            if self.lock_ledger is not None:
                try:
                    lg = self.lock_ledger.get_lock_group(sym)
                    if isinstance(lg, Mapping) and str(lg.get("state") or "FLAT") not in ("FLAT", "SINGLE_LEG"):
                        raw_av = lg.get("avwap_lock") or lg.get("lock_avwap") or lg.get("entry_vwap")
                        if raw_av is not None and math.isfinite(float(raw_av)) and float(raw_av) > 0:
                            avwap_lock_val = float(raw_av)
                except Exception:
                    avwap_lock_val = None
            # BUG-03 fix: deduplicate compute_structural_levels() — reuse analytics result if already computed,
            # otherwise compute once with real venue_profile.is_sandbox & avwap_lock
            existing_sl = micro.get("structural_levels") if isinstance(micro, Mapping) else None
            if (
                isinstance(existing_sl, Mapping)
                and existing_sl.get("status") != "UNAVAILABLE"
                and existing_sl.get("atr_15m_bps") is not None
                and avwap_lock_val is None
            ):
                ctx["structural_levels"] = dict(existing_sl)
            else:
                try:
                    computed_sl = compute_structural_levels(
                        ctx.get("ohlcv_by_tf") or {},
                        spread_bps=spread,
                        is_sandbox=self.venue_profile.is_sandbox,
                        now_ms=now_ms_fetch,
                        avwap_lock=avwap_lock_val,
                    )
                    ctx["structural_levels"] = computed_sl
                    if isinstance(micro, dict):
                        micro["structural_levels"] = computed_sl
                except (ValueError, TypeError, KeyError) as exc:
                    ctx["structural_levels"] = {"status": "UNAVAILABLE", "error": str(exc)}
            mf_raw = dict(micro.get("market_features") or {})
            ohlcv_sym = ctx.get("ohlcv_by_tf") or {}
            sym_bars_15m = ohlcv_sym.get("15m") or ohlcv_sym.get("1h") or []
            btc_bars_ts = ((contexts.get("BTCUSDT") or {}).get("ohlcv_by_tf") or {}).get("15m") or []
            if sym == "BTCUSDT":
                beta_val, corr_val, ra_last, ra_4h = 1.0, 1.0, 0.0, 0.0
            elif len(sym_bars_15m) >= 10 and len(btc_bars_ts) >= 10:
                bm = compute_btc_beta(sym_bars_15m, btc_bars_ts)
                beta_val = bm.beta_to_btc
                corr_val = bm.corr_to_btc
                ra_last = bm.resid_alpha_last_bps
                ra_4h = bm.resid_alpha_4h_bps
            elif len(sym_bars_15m) >= 10 and len(btc_closes_15m) >= 10:
                sym_closes = [float(b["close"]) for b in sym_bars_15m if isinstance(b, Mapping) and b.get("close")]
                bm = compute_btc_beta(sym_closes, btc_closes_15m)
                beta_val = bm.beta_to_btc
                corr_val = bm.corr_to_btc
                ra_last = bm.resid_alpha_last_bps
                ra_4h = bm.resid_alpha_4h_bps
            else:
                beta_val = float(mf_raw.get("beta_to_btc", 1.0))
                corr_val = float(mf_raw.get("corr_to_btc", 0.0))
                ra_last = float(mf_raw.get("resid_alpha_last_bps", 0.0))
                ra_4h = float(mf_raw.get("resid_alpha_4h_bps", 0.0))

            deriv = ctx.get("derivatives") or {}
            liq_sec = micro.get("liqmap") or {}
            feat_obj = MarketFeatureSetV1(
                symbol=sym,
                oi_current=mf_raw.get("oi_current", deriv.get("open_interest")),
                oi_delta_1h_pct=mf_raw.get("oi_delta_1h_pct"),
                oi_delta_4h_pct=mf_raw.get("oi_delta_4h_pct"),
                oi_series_points=int(mf_raw.get("oi_series_points") or liq_sec.get("oi_series_points") or 0),
                liqmap_used_real_oi=bool(mf_raw.get("liqmap_used_real_oi") or liq_sec.get("used_real_oi")),
                beta_to_btc=beta_val,
                corr_to_btc=corr_val,
                resid_alpha_last_bps=ra_last,
                resid_alpha_4h_bps=ra_4h,
                btc_4h_regime=btc_reg,
                btc_4h_p_down=btc_p_dn,
                btc_4h_p_up=btc_p_up,
            )
            features_by_symbol[sym] = feat_obj
            if isinstance(micro, dict):
                micro["market_features"] = feat_obj.model_dump(mode="json")
        external_advisory: ExternalAdvisoryV1 | None = None
        if self.external_intel_client is not None:
            bingx_prices = {
                sym: float(m.market_snapshot.last_price)
                for sym, m in zip(self.symbols, ctx_models)
                if m.market_snapshot.last_price > 0
            }
            try:
                external_advisory = await asyncio.to_thread(
                    self.external_intel_client.get_advisory,
                    self.symbols,
                    bingx_prices=bingx_prices,
                )
            except Exception as exc:
                logger.warning("PreFetchCoordinator external_intel failed soft: %s", exc)
                external_advisory = None
        snap_id = f"snap-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
        bundle = PreFetchedBundle(
            snapshot_id=snap_id,
            vst_status=vst_status,
            contexts_by_symbol=contexts,
            fetch_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            market_leader=market_leader,
            external_advisory=external_advisory,
            features_by_symbol=features_by_symbol,
        )
        if self.market_context_observer is not None:
            self.market_context_observer(contexts)
        if self.replay_recorder is not None and hasattr(self.replay_recorder, "record_bundle"):
            self.replay_recorder.record_bundle(bundle)
        return bundle


class _NullThesisMemoryStore:
    """Zero-SQLite stateless thesis stub enabling StatelessStagePromptAssembler delegation."""

    def compact_expired(self, now_utc: Any = None) -> int:
        _ = now_utc
        return 0

    def max_rowid(self) -> int:
        return 0

    def render_append_only_block(self, max_active: int = 4, max_closed: int = 3) -> str:
        _ = (max_active, max_closed)
        return "THESIS_MEMORY_V1:EMPTY"

    def render_intra_hour_delta_block(self, *, since_rowid: int, max_rows: int = 12) -> str:
        _ = (since_rowid, max_rows)
        return ""

    def get_active_invalidation(self, symbol: str, side: str | None = None) -> float | None:
        _ = (symbol, side)
        return None

    def upsert_from_decision(self, **kwargs: Any) -> None:
        _ = kwargs

    def close(self) -> None:
        return None


class StatelessStagePromptAssembler:
    """Stateless wrapper delegating prompt construction directly to canonical PrefixContextAssembler."""

    def __init__(
        self,
        serializer: MarketContextSerializer | None = None,
        *,
        include_images: bool = False,
        extra_reference_playbook: str = "",
        risk_limits: RiskConfig | Mapping[str, Any] | None = None,
    ) -> None:
        from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler

        self.serializer = serializer or MarketContextSerializer()
        self.include_images = include_images
        self.risk_limits = risk_limits
        self._delegate = PrefixContextAssembler(
            serializer=self.serializer,
            thesis_store=_NullThesisMemoryStore(),  # type: ignore[arg-type]
            include_images=include_images,
            extra_reference_playbook=extra_reference_playbook,
            risk_limits=risk_limits,
        )
        self.p0_static = self._delegate.p0_static

    @property
    def recent_memory(self) -> Any:
        return self._delegate.recent_memory

    @recent_memory.setter
    def recent_memory(self, value: Any) -> None:
        self._delegate.recent_memory = value

    def assemble_stage1(
        self,
        *,
        bundle: PreFetchedBundle,
        trigger_summary: str,
        forecasts_by_symbol: dict[str, dict[str, Any] | ForecastBundleV1] | None = None,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
    ) -> AssembledStagePrompt:
        out = self._delegate.assemble_stage1(
            bundle=bundle,
            trigger_summary=trigger_summary,
            forecasts_by_symbol=forecasts_by_symbol,
            current_seq=current_seq,
            regime_signature=regime_signature,
        )
        return AssembledStagePrompt(
            p0_static=out.p0_static,
            p1_slow=out.p1_slow,
            p2_dynamic=out.p2_dynamic,
            images=out.images,
            prefix_hash=out.prefix_hash,
            context_hash=out.context_hash,
        )

    def assemble_stage2(
        self,
        *,
        bundle: PreFetchedBundle,
        candidate_symbol: str,
        stage1_summary: dict[str, Any],
        forecast: dict[str, Any] | ForecastBundleV1 | None = None,
    ) -> AssembledStagePrompt:
        out = self._delegate.assemble_stage2(
            bundle=bundle,
            candidate_symbol=candidate_symbol,
            stage1_summary=stage1_summary,
            forecast=forecast,
        )
        return AssembledStagePrompt(
            p0_static=out.p0_static,
            p1_slow=out.p1_slow,
            p2_dynamic=out.p2_dynamic,
            images=out.images,
            prefix_hash=out.prefix_hash,
            context_hash=out.context_hash,
        )

    def observe_cache_result(self, cache_read_tokens: int | None) -> bool:
        _ = cache_read_tokens
        return False

    def upsert_thesis(
        self,
        *,
        decision_id: str,
        decision: TradeDecisionV2,
        snapshot_id: str,
    ) -> None:
        _ = (decision_id, decision, snapshot_id)


def parse_structured_model_json(raw_text: str, model_cls: type[ModelT]) -> ModelT:
    """Resiliently parse Pydantic JSON even when wrapped in markdown code fences."""
    stripped = raw_text.strip()
    try:
        return model_cls.model_validate_json(stripped)
    except Exception:
        pass

    candidate = stripped
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            candidate = "\n".join(lines[1:-1]).strip()
            try:
                return model_cls.model_validate_json(candidate)
            except Exception:
                pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(candidate[start : end + 1])
        return model_cls.model_validate(obj)

    return model_cls.model_validate_json(stripped)


def evaluate_stage0_prefilter(
    scenarios_by_symbol: Mapping[str, Any] | None,
    open_positions: Sequence[Mapping[str, Any]] | None,
    lock_snapshots_map: Mapping[str, Any] | None,
    invalidated_symbols: set[Any] | None,
    *,
    min_ev_floor_bps: float = 8.0,
    force_macro_sync: bool = False,
) -> tuple[bool, float, str]:
    """DR v2 Stage-0 Deterministic Pre-Filter (0 LLM tokens).

    Returns ``(should_hold, max_best_ev_bps, reason)``.
    Holds immediately when ALL hold:
      (a) max(best_ev_bps) < min_ev_floor_bps
      (b) no open position has breached invalidation_price
      (c) no symbol holds a genuine dual-leg lock (long_qty > 0 and short_qty > 0)
      (d) no hourly force_macro_sync boundary is due
    """
    max_ev = -1e9
    has_scen = False
    for scen in (scenarios_by_symbol or {}).values():
        if scen is None:
            continue
        if hasattr(scen, "long_eval") and hasattr(scen, "short_eval"):
            cand_ev = max(float(scen.long_eval.best_ev_bps), float(scen.short_eval.best_ev_bps))
        elif hasattr(scen, "best_ev_bps"):
            cand_ev = float(scen.best_ev_bps)
        elif isinstance(scen, Mapping):
            cand_ev = max(float(scen.get("ev_long_bps", -1e9)), float(scen.get("ev_short_bps", -1e9)))
        else:
            continue
        if math.isfinite(cand_ev):
            has_scen = True
            max_ev = max(max_ev, cand_ev)
    if not has_scen:
        max_ev = 0.0

    if force_macro_sync:
        return False, max_ev, "FORCE_MACRO_SYNC"
    if invalidated_symbols:
        return False, max_ev, "INVALIDATION_BREACHED"

    by_sym_sides: dict[str, dict[str, float]] = {}
    for p in open_positions or ():
        if not isinstance(p, Mapping):
            continue
        sym = str(p.get("symbol") or "").upper()
        side = str(p.get("positionSide") or p.get("side") or "").upper()
        qty = float(p.get("contracts") or p.get("qty") or 0.0)
        if sym and qty > 0.0:
            slot = by_sym_sides.setdefault(sym, {"LONG": 0.0, "SHORT": 0.0})
            if "LONG" in side:
                slot["LONG"] += qty
            elif "SHORT" in side:
                slot["SHORT"] += qty
    if any(s["LONG"] > 0.0 and s["SHORT"] > 0.0 for s in by_sym_sides.values()):
        return False, max_ev, "GENUINE_DUAL_LEG_LOCK"

    for snap in (lock_snapshots_map or {}).values():
        if snap is None:
            continue
        get = (lambda k, d=None: snap.get(k, d)) if isinstance(snap, Mapping) else (lambda k, d=None: getattr(snap, k, d))
        l_q = float(get("long_qty", 0.0) or 0.0)
        s_q = float(get("short_qty", 0.0) or 0.0)
        st = str(get("state", "FLAT") or "FLAT").upper()
        if (l_q > 0.0 and s_q > 0.0) or st not in ("FLAT", "FL", "SINGLE_LEG"):
            return False, max_ev, "GENUINE_DUAL_LEG_LOCK"

    if max_ev < float(min_ev_floor_bps):
        return True, max_ev, "DETERMINISTIC_PREFILTER_HOLD"
    return False, max_ev, "EV_ABOVE_FLOOR"


def select_stage2_lock_escalation(
    lock_snapshots: Mapping[str, Any] | None,
    *,
    now_ms: int | None = None,
    min_trim_bank_vst: float = 25.0,
    lock_audit_debt_trigger_vst: float = 100.0,
    btc_impulse_conflict: bool = False,
    history: dict[str, tuple[str | None, int, bool, bool, float]] | None = None,
    lock_escalation_cooldown_ms: int = 300_000,
    invalidation_breached_symbols: set[str] | None = None,
) -> tuple[str | None, str | None]:
    """Independent Stage-2 lock trigger (BUG-14 fix: ONLY genuine dual-leg locks or invalidation breaches)."""
    if not lock_snapshots:
        return None, None
    ts_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    inv_syms = {str(s).upper() for s in (invalidation_breached_symbols or set())}
    triggered = []
    for sym, snap in sorted(lock_snapshots.items()):
        if snap is None:
            continue
        get = (lambda k, d=None: snap.get(k, d)) if isinstance(snap, Mapping) else (lambda k, d=None: getattr(snap, k, d))
        state = str(get("state", "FLAT") or "FLAT").upper()
        if state in ("FLAT", "FL"):
            continue
        key = str(sym).upper()
        l_q = float(get("long_qty", 0.0) or 0.0)
        s_q = float(get("short_qty", 0.0) or 0.0)
        is_dual_leg = (l_q > 0.0 and s_q > 0.0) or state not in ("SINGLE_LEG",)
        # Never escalate healthy SINGLE_LEG positions to cloud Stage-2 (BUG-14)
        if not is_dual_leg and key not in inv_syms:
            continue
        exp_ms = get("policy_expires_at_ms", 0) or 0
        bank_avail = float(get("realized_bank_avail_vst", 0.0) or 0.0)
        debt_vst = float(get("lock_debt_vst", 0.0) or 0.0)
        policy_expired = int(exp_ms) <= ts_ms and (state != "SINGLE_LEG" or int(exp_ms) > 0)
        bank_ready = bank_avail >= float(min_trim_bank_vst)
        debt_high = debt_vst >= float(lock_audit_debt_trigger_vst)
        key = str(sym).upper()
        previous = history.get(key) if history is not None else None
        lock_id = get("lock_id")
        conflict_changed = False
        if previous is not None and previous[0] == lock_id:
            _, last_ts, last_conflict, last_bank_ready, last_debt = previous
            conflict_changed = last_conflict != btc_impulse_conflict
            debt_jump = debt_high and debt_vst > last_debt and debt_vst >= last_debt * 1.25
            if ts_ms - last_ts < lock_escalation_cooldown_ms and not (
                conflict_changed or (bank_ready and not last_bank_ready) or debt_jump
            ):
                continue
        conflict_trigger = (state != "SINGLE_LEG" and btc_impulse_conflict) or conflict_changed
        if policy_expired or bank_ready or debt_high or conflict_trigger:
            reasons = []
            if debt_high:
                reasons.append("DEBT_HIGH")
            if bank_ready:
                reasons.append("BANK_READY")
            if policy_expired:
                reasons.append("POLICY_EXPIRED")
            if conflict_trigger:
                reasons.append("BTC_CONFLICT_CHANGED" if conflict_changed else "BTC_CONFLICT")
            triggered.append(
                ((int(debt_high), int(bank_ready), debt_vst, bank_avail), key, "STAGE2_LOCK_" + "+".join(reasons),
                 (lock_id, ts_ms, btc_impulse_conflict, bank_ready, debt_vst))
            )
    if not triggered:
        return None, None
    triggered.sort(key=lambda item: item[0], reverse=True)
    _, best_sym, best_reason, current = triggered[0]
    if history is not None:
        history[best_sym] = current
    return best_sym, best_reason


class DeterministicTradingOrchestrator:
    """2-Stage Progressive Disclosure orchestrator coupled to HarnessBridge."""

    def __init__(
        self,
        *,
        transport: LLMTransport,
        ledger: UsageLedger,
        bridge: HarnessBridge,
        assembler: Any | None = None,
        effort_router: EffortRouterProtocol | None = None,
        position_sizer: ConvictionPositionSizer | None = None,
        order_fsm: Any | None = None,
        venue_profile: VenueProfile | None = None,
        scenario_engine: ScenarioEngine | None = None,
        enable_scenario_ev_pre_filter: bool = True,
        enable_stage0_prefilter: bool = True,
        stage0_min_ev_floor_bps: float | None = None,
        local_transport: LocalLlamaCppTransport | LLMTransport | None = None,
        dual_local_router: Any | None = None,
        enable_local_stage1: bool = True,
        enable_adversarial_critic: bool = False,
        model_id: str = "gemini-4-carbon",
        stage1_model_id: str | None = None,
        stage1_thinking_override: ThinkingLevel | None = None,
        stage2_thinking_override: ThinkingLevel | None = None,
        hermes_token_diet: bool = False,
        stage1_timeout_sec: float = 90.0,
        local_stage1_timeout_sec: float = 12.0,
        stage2_timeout_sec: float = 150.0,
        forbid_stage1_cloud_fallback: bool = False,
        stage1_cloud_fallback_min_interval_sec: float = 600.0,
        recent_decision_memory: Any | None = None,
        clock_fn: Any = time.monotonic,
        trading_style: Literal['standard', 'arena_standard', 'scalp-hedge', 'shark-cross-hedge', 'shark-lock-ddn'] = 'standard',
        allow_hedge: bool = False,
        no_llm_loss_close: bool = False,
        scalp_tp_vst: float | None = None,
        min_ev_floor_bps: float = 8.0,
        lock_ledger: Any | None = None,
        lock_ddn_controller: Any | None = None,
        tier2_escalation_model_id: str | None = None,
        deep_lock_escalation_vst: float = 150.0,
        min_trim_bank_vst: float = 25.0,
        lock_audit_debt_trigger_vst: float = 100.0,
        lock_escalation_cooldown_ms: int = 300_000,
    ) -> None:
        from quantum_edge_core.orchestrator.prefix_context_assembler import RecentDecisionMemory

        self.transport = transport
        self.ledger = ledger
        self.assembler = assembler or StatelessStagePromptAssembler(include_images=False)
        self.bridge = bridge
        self.effort_router = effort_router
        self.position_sizer = position_sizer
        self.order_fsm = order_fsm or getattr(getattr(bridge, "executor", None), "order_fsm", None)
        self.venue_profile = venue_profile or build_venue_profile("BINGX_VST")
        self.scenario_engine = scenario_engine or ScenarioEngine(self.venue_profile, min_ev_floor_bps=min_ev_floor_bps)
        self.trading_style = trading_style
        self.allow_hedge = allow_hedge
        self.no_llm_loss_close = no_llm_loss_close
        self.scalp_tp_vst = scalp_tp_vst
        self.min_ev_floor_bps = min_ev_floor_bps
        self.enable_scenario_ev_pre_filter = bool(enable_scenario_ev_pre_filter)
        self.enable_stage0_prefilter = bool(enable_stage0_prefilter)
        self.stage0_min_ev_floor_bps = (
            float(min_ev_floor_bps) if stage0_min_ev_floor_bps is None else float(stage0_min_ev_floor_bps)
        )
        self.stage0_prefilter_holds_total: int = 0
        self.stage1_cycles_total: int = 0
        self.stage1_escalations_total: int = 0
        self.local_transport = local_transport
        self.dual_local_router = dual_local_router
        self.enable_local_stage1 = bool(enable_local_stage1)
        self.enable_adversarial_critic = bool(enable_adversarial_critic)
        self.model_id = model_id
        self.stage1_model_id = stage1_model_id or model_id
        self.stage1_thinking_override = stage1_thinking_override
        self.stage2_thinking_override = stage2_thinking_override
        self.hermes_token_diet = hermes_token_diet
        self.stage1_timeout_sec = float(stage1_timeout_sec)
        self.local_stage1_timeout_sec = float(local_stage1_timeout_sec)
        self.stage2_timeout_sec = float(stage2_timeout_sec)
        self.forbid_stage1_cloud_fallback = bool(forbid_stage1_cloud_fallback)
        self.stage1_cloud_fallback_min_interval_sec = max(0.0, float(stage1_cloud_fallback_min_interval_sec))
        self._clock_fn = clock_fn
        self._last_stage1_cloud_fallback_mono: float | None = None
        self.recent_decision_memory = (
            recent_decision_memory
            if recent_decision_memory is not None
            else (
                getattr(self.assembler, "recent_memory", None)
                or RecentDecisionMemory(maxlen=5)
            )
        )
        if hasattr(self.assembler, "recent_memory") and getattr(self.assembler, "recent_memory", None) is None:
            self.assembler.recent_memory = self.recent_decision_memory
        self.lock_ledger = lock_ledger
        self.lock_ddn_controller = lock_ddn_controller
        self.tier2_escalation_model_id = tier2_escalation_model_id or "gemini-4-neon"
        self.deep_lock_escalation_vst = float(deep_lock_escalation_vst)
        self.min_trim_bank_vst = float(min_trim_bank_vst)
        self.lock_audit_debt_trigger_vst = float(lock_audit_debt_trigger_vst)
        self.lock_escalation_cooldown_ms = lock_escalation_cooldown_ms
        self._lock_escalation_history: dict[str, tuple[str | None, int, bool, bool, float]] = {}

    def _get_risk_config(self) -> RiskConfig:
        executor = getattr(self.bridge, "executor", None)
        guard = getattr(executor, "risk_guard", None)
        cfg = getattr(guard, "config", None)
        return cfg if isinstance(cfg, RiskConfig) else RiskConfig()

    def evaluate_symbol_scenario(
        self,
        bundle: PreFetchedBundle,
        symbol: str,
        forecast: ForecastBundleV1 | Mapping[str, Any],
    ) -> SymbolScenariosV1:
        context = bundle.contexts_by_symbol[symbol]
        snapshot = context.get("market_snapshot") or {}
        spread = float(snapshot.get("spread_bps") or self.venue_profile.get_spec(symbol).typical_spread_bps)
        funding = float((context.get("derivatives") or {}).get("funding_rate", 0.0001) or 0.0) * 10_000.0
        micro = context.get("microstructure_and_liquidity") or {}
        price = float(snapshot.get("last_price") or 0.0)
        atr_bps = _resolve_atr_15m_bps(context, price)
        btc_regime = (bundle.market_leader or {}).get("btc_4h_regime", "")
        range_long, range_short = _range_edge_bps(context, forecast, btc_regime, self.assembler.serializer)
        features = {}
        for tf in ("1d", "4h", "15m", "5m"):
            bars = (context.get("ohlcv_by_tf") or {}).get(tf) or []
            if bars:
                profile = self.assembler.serializer.build_structural_profile(tf, bars)
                if profile.get("rsi14") is not None:
                    features["rsi_" + tf] = profile["rsi14"]
                if profile.get("di_diff") is not None:
                    features["di_" + tf] = profile["di_diff"]
        features.update(context.get("indicators") or {})
        features.update(snapshot.get("indicators") or {})
        inst_feats = micro.get("institutional_features") or {}
        for k in ("regime", "ker20", "vwap_z", "resid_alpha_4h_bps"):
            if inst_feats.get(k) is not None:
                features[k] = inst_feats[k]
        if features.get("vwap_z") is None:
            vwap_m = (context.get("structural_levels") or micro.get("structural_levels") or {}).get("vwap_metrics") or {}
            if vwap_m.get("vwap_z") is not None:
                features["vwap_z"] = vwap_m["vwap_z"]
        features["imbalance_top10"] = ((micro.get("orderflow") or {}).get("metrics") or {}).get("imbalance_top10", 0)
        return self.scenario_engine.evaluate_from_bundle(
            symbol=symbol,
            forecast=forecast,
            live_spread_bps=spread,
            funding_8h_bps=funding,
            atr_15m_bps=max(10.0, atr_bps),
            features=features,
            range_long_edge_bps=range_long,
            range_short_edge_bps=range_short,
        )

    def _notify_cache_result(
        self,
        cache_read_tokens: int | None,
        *,
        prompt_tokens: int | None = None,
    ) -> None:
        if hasattr(self.assembler, "snapshot_store") and hasattr(
            self.assembler.snapshot_store, "observe_cache_result"
        ):
            self.assembler.snapshot_store.observe_cache_result(
                cache_read_tokens, prompt_tokens=prompt_tokens, stage="stage2_drill"
            )
        elif hasattr(self.assembler, "observe_cache_result"):
            self.assembler.observe_cache_result(cache_read_tokens)

    def _record_recent_cycle_memory(
        self,
        bundle: PreFetchedBundle,
        *,
        symbol: str,
        action: str,
        blocker: str | None = None,
    ) -> None:
        if self.recent_decision_memory is None:
            return
        sym_u = str(symbol or "").strip().upper()
        rsi_val: float | None = None
        ev_val: float | None = None
        ctx = bundle.contexts_by_symbol.get(sym_u)
        if isinstance(ctx, Mapping):
            bars_15m = (ctx.get("ohlcv_by_tf") or {}).get("15m") or []
            if len(bars_15m) >= 15:
                try:
                    prof = self.assembler.serializer.build_structural_profile("15m", bars_15m)
                    if prof.get("rsi14") is not None:
                        rsi_val = float(prof["rsi14"])
                except Exception:
                    rsi_val = None
        scen = (getattr(bundle, "scenarios_by_symbol", None) or {}).get(sym_u)
        if scen is not None and hasattr(scen, "best_direction"):
            ev_val = float(scen.best_direction().best_ev_bps)
        self.recent_decision_memory.record(
            symbol=sym_u or "NONE",
            action=action,
            rsi_15m=rsi_val,
            ev_bps=ev_val,
            blocker=blocker,
        )

    def _notify_thesis_upsert(
        self,
        *,
        decision_id: str,
        decision: TradeDecisionV2,
        snapshot_id: str,
    ) -> None:
        if hasattr(self.assembler, "thesis_store") and hasattr(
            self.assembler.thesis_store, "upsert_from_decision"
        ):
            self.assembler.thesis_store.upsert_from_decision(
                decision_id=decision_id,
                decision=decision,
                snapshot_id=snapshot_id,
            )
        elif hasattr(self.assembler, "upsert_thesis"):
            self.assembler.upsert_thesis(
                decision_id=decision_id,
                decision=decision,
                snapshot_id=snapshot_id,
            )

    async def run_decision_cycle(
        self,
        bundle: PreFetchedBundle,
        *,
        trigger_summary: str = "HEARTBEAT_1H",
        forecasts_by_symbol: dict[str, dict[str, Any] | ForecastBundleV1] | None = None,
        dry_run: bool = False,
        current_seq: int = 0,
        regime_signature: str = "DEFAULT",
        force_macro_sync: bool = False,
    ) -> DecisionAuditV1:
        decision_id = f"qe-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        usage_ids: list[str] = []

        # Defensive symbol scoping so foreign positions/orders never reach LLM, router, or RiskGuard
        risk_cfg = self._get_risk_config()
        if self.trading_style == "shark-lock-ddn":
            risk_cfg.enable_anti_knife_gate = True
        scoped_vst = scope_vst_status_to_symbols(
            bundle.vst_status, list(bundle.contexts_by_symbol.keys())
        )
        scoped_vst["risk_limits"] = extract_account_risk_limits(bundle, risk_cfg)
        if not dry_run and self.order_fsm is not None and hasattr(self.order_fsm, "reconcile_with_exchange"):
            try:
                rec_events = self.order_fsm.reconcile_with_exchange(
                    scoped_vst.get("open_positions") or [],
                    scoped_vst.get("open_orders") or [],
                    list(bundle.contexts_by_symbol.keys()),
                    **({'allow_hedge': True} if self.allow_hedge else {}),
                )
                t_store = getattr(self.assembler, "thesis_store", None)
                if t_store is not None and hasattr(t_store, "mark_expired_by_symbol"):
                    for ev in rec_events:
                        if ev.get("expired_thesis"):
                            t_store.mark_expired_by_symbol(
                                ev["symbol"],
                                thesis_id=ev.get("thesis_id"),
                                new_state="EXPIRED",
                            )
                        elif ev.get("closed_position"):
                            t_store.mark_expired_by_symbol(
                                ev["symbol"],
                                thesis_id=ev.get("thesis_id"),
                                new_state="CLOSED",
                            )
            except Exception as exc:
                logger.warning("Pre-cycle OrderThesisFSMStore reconciliation skipped: %s", exc)
        open_position_symbols = [p["symbol"] for p in scoped_vst.get("open_positions", [])]
        invalidated_symbols = set()
        t_store = getattr(self.assembler, "thesis_store", None)
        for p in scoped_vst.get("open_positions", []):
            side = str(p.get("positionSide") or p.get("side") or "").upper()
            inv = t_store.get_active_invalidation(p["symbol"], side) if t_store and hasattr(t_store, "get_active_invalidation") else None
            mark = p.get("mark_price") or p.get("markPrice") or ((bundle.contexts_by_symbol.get(p["symbol"]) or {}).get("market_snapshot") or {}).get("last_price")
            if inv and mark and ((side == "LONG" and float(mark) <= inv) or (side == "SHORT" and float(mark) >= inv)):
                invalidated_symbols.add((p["symbol"], side))
        scenarios_map: dict[str, SymbolScenariosV1] = dict(
            getattr(bundle, "scenarios_by_symbol", None) or {}
        )
        if forecasts_by_symbol:
            for s_sym, s_fc in forecasts_by_symbol.items():
                if s_sym in scenarios_map or s_sym not in bundle.contexts_by_symbol:
                    continue
                try:
                    scenarios_map[s_sym] = self.evaluate_symbol_scenario(bundle, s_sym, s_fc)
                except Exception:
                    continue

        scoped_bundle = PreFetchedBundle(
            snapshot_id=bundle.snapshot_id,
            vst_status=scoped_vst,
            contexts_by_symbol=bundle.contexts_by_symbol,
            fetch_ms=bundle.fetch_ms,
            market_leader=bundle.market_leader,
            external_advisory=bundle.external_advisory,
            features_by_symbol=dict(getattr(bundle, "features_by_symbol", None) or {}),
            scenarios_by_symbol=scenarios_map,
            lock_snapshots=dict(getattr(bundle, "lock_snapshots", None) or {}),
            account_risk_ctx=getattr(bundle, "account_risk_ctx", None),
        )

        # === STAGE 0: Deterministic Pre-Filter (0 LLM tokens, 0.0 IECU) ===
        if self.enable_stage0_prefilter and scenarios_map:
            s0_hold, s0_max_ev, s0_reason = evaluate_stage0_prefilter(
                scenarios_map,
                scoped_vst.get("open_positions") or [],
                getattr(scoped_bundle, "lock_snapshots", None),
                invalidated_symbols,
                min_ev_floor_bps=self.stage0_min_ev_floor_bps,
                force_macro_sync=force_macro_sync,
            )
            if s0_hold:
                self.stage0_prefilter_holds_total += 1
                fallback_sym = next(iter(scoped_bundle.contexts_by_symbol.keys()), "BTCUSDT")
                s0_dec = TradeDecisionV2(
                    regime_read=f"Stage-0 pre-filter hold: max EV {s0_max_ev:+.1f} bps < floor {self.stage0_min_ev_floor_bps:.1f} bps.",
                    primary_edge="Zero cloud tokens burned when no pair clears EV floor.",
                    counter_thesis="Escalates automatically on EV breakout, invalidation breach, dual-leg lock, or hourly sync.",
                    action="HOLD",
                    symbol=fallback_sym,
                    hold_blocker_code=HoldBlockerCode.NEGATIVE_EV_NET,
                    thesis_status="CONFIRMED",
                    confidence=0.90,
                )
                s0_payload = s0_dec.model_dump(mode="json")
                s0_payload["stage1_backend"] = "stage0_prefilter"
                s0_payload["max_best_ev_bps"] = round(s0_max_ev, 4)
                audit = DecisionAuditV1(
                    decision_id=decision_id,
                    snapshot_id=scoped_bundle.snapshot_id,
                    context_hash="stage0-prefilter",
                    prefix_hash="stage0-prefilter",
                    model_provider_id="deterministic_stage0",
                    thinking_level=ThinkingLevel.LOW,
                    usage_record_ids=[],
                    decision_payload=s0_payload,
                    validator_passed=True,
                    validator_reason="DETERMINISTIC_PREFILTER_HOLD",
                    execution_result={
                        "status": "SKIPPED_HOLD",
                        "reason": s0_reason,
                        "max_best_ev_bps": round(s0_max_ev, 4),
                    },
                )
                self.ledger.record_decision_audit(audit)
                self._record_recent_cycle_memory(
                    scoped_bundle,
                    symbol=fallback_sym,
                    action="HOLD",
                    blocker="DETERMINISTIC_PREFILTER_HOLD",
                )
                return audit

        self.stage1_cycles_total += 1
        # === STAGE 1: Cross-Asset Screening (Local-First with fail-soft Cloud fallback) ===
        s1_prompt = self.assembler.assemble_stage1(
            bundle=scoped_bundle,
            trigger_summary=trigger_summary,
            forecasts_by_symbol=forecasts_by_symbol,
            current_seq=current_seq,
            regime_signature=regime_signature,
        )
        if (self.hermes_token_diet and isinstance(self.transport, CodexDirectCliTransport)
                and getattr(self.assembler, "last_resync_mode", None) == "RESYNC"):
            self.transport.reset_session()
        s1_req = LLMRequest(
            decision_id=decision_id,
            stage="stage1_screen",
            model=self.stage1_model_id,
            system_instruction=s1_prompt.p0_static,
            p1_slow_prefix=s1_prompt.p1_slow,
            p2_dynamic_tail=s1_prompt.p2_dynamic,
            images=s1_prompt.images,
            thinking_level=self.stage1_thinking_override or ThinkingLevel.LOW,
            max_output_tokens=512 if self.hermes_token_diet else 8_192,
            response_schema=ScreeningDecisionV1.model_json_schema(),
            timeout_sec=self.stage1_timeout_sec,
            prefix_hash=s1_prompt.prefix_hash,
            context_hash=s1_prompt.context_hash,
            snapshot_id=scoped_bundle.snapshot_id,
        )
        stage1_backend = "cloud"
        local_stage1_used = False
        screen: ScreeningDecisionV1 | None = None
        if (self.dual_local_router is not None or self.local_transport is not None) and self.enable_local_stage1:
            try:
                symbols = sorted(set(scoped_vst["allowed_symbols"]).intersection(scoped_bundle.contexts_by_symbol))
                local_instruction = LOCAL_STAGE1_SCREENER_SYSTEM_PROMPT
                if self.trading_style == 'scalp-hedge':
                    local_instruction += ' DRILL_DOWN for EV >= 1.5 bps, or directional HMM >= 0.75 and ADX >= 18, or an underwater position when the setup reverses.'
                local_req = replace(
                    s1_req,
                    system_instruction=local_instruction,
                    max_output_tokens=192,
                    timeout_sec=self.local_stage1_timeout_sec,
                    response_schema=ScreeningDecisionV1.gbnf_json_schema(
                        symbols, open_position_symbols=open_position_symbols
                    ),
                )
                if self.dual_local_router is not None:
                    s1_dual_res = await self.dual_local_router.generate_for_role(
                        "stage1_screener",
                        local_req,
                    )
                    if not s1_dual_res.ok or s1_dual_res.response is None:
                        raise RuntimeError(s1_dual_res.error_code or "DUAL_STAGE1_UNAVAILABLE")
                    s1_local_resp = s1_dual_res.response
                else:
                    assert self.local_transport is not None
                    s1_local_resp = await self.local_transport.generate(local_req)
                usage_ids.append(s1_local_resp.usage.record_id)
                screen = parse_structured_model_json(s1_local_resp.text, ScreeningDecisionV1)
                stage1_backend = "local_llamacpp"
                local_stage1_used = True
            except Exception as local_exc:
                now_fb = float(self._clock_fn())
                fallback_allowed = (
                    not self.forbid_stage1_cloud_fallback
                    and (
                        self._last_stage1_cloud_fallback_mono is None
                        or (now_fb - self._last_stage1_cloud_fallback_mono)
                        >= self.stage1_cloud_fallback_min_interval_sec
                    )
                )
                if not fallback_allowed:
                    fallback_sym = next(iter(scoped_bundle.contexts_by_symbol.keys()), "BTCUSDT")
                    throttled_dec = TradeDecisionV2(
                        regime_read="Local Stage-1 unavailable; cloud fallback throttled to protect quota.",
                        primary_edge="Zero cloud escalation during local LLM outage cooldown.",
                        counter_thesis="Resume screening once local llama-server recovers or fallback interval elapses.",
                        action="HOLD",
                        symbol=fallback_sym,
                        hold_blocker_code=HoldBlockerCode.NO_LIQ_ASYMMETRY,
                        thesis_status="CONFIRMED",
                        confidence=0.80,
                    )
                    thr_payload = throttled_dec.model_dump(mode="json")
                    thr_payload["stage1_backend"] = "local_unavailable_throttled"
                    thr_payload["local_error"] = str(local_exc)[:160]
                    local_model_id = getattr(self.local_transport, "model_name", self.model_id)
                    audit = DecisionAuditV1(
                        decision_id=decision_id,
                        snapshot_id=scoped_bundle.snapshot_id,
                        context_hash=s1_prompt.context_hash,
                        prefix_hash=s1_prompt.prefix_hash,
                        model_provider_id=str(local_model_id),
                        thinking_level=ThinkingLevel.LOW,
                        usage_record_ids=usage_ids,
                        decision_payload=thr_payload,
                        validator_passed=True,
                        validator_reason="LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED",
                        execution_result={
                            "status": "SKIPPED_HOLD",
                            "reason": "LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED",
                        },
                    )
                    self.ledger.record_decision_audit(audit)
                    self._record_recent_cycle_memory(
                        scoped_bundle,
                        symbol=fallback_sym,
                        action="HOLD",
                        blocker="LOCAL_STAGE1_UNAVAILABLE_FALLBACK_THROTTLED",
                    )
                    return audit
                self._last_stage1_cloud_fallback_mono = now_fb
                logger.warning(
                    "Local Stage-1 failed (%s); falling back fail-soft to cloud transport.",
                    local_exc,
                )
                stage1_backend = "cloud_fallback"
                screen = None

        if screen is None:
            s1_resp = await self.transport.generate(s1_req)
            usage_ids.append(s1_resp.usage.record_id)
            screen = parse_structured_model_json(s1_resp.text, ScreeningDecisionV1)
        stage1_usage = s1_local_resp.usage if local_stage1_used else s1_resp.usage

        escalation_reason: str | None = None
        shark = self.trading_style == "shark-cross-hedge"
        lock_ddn_mode = self.trading_style == "shark-lock-ddn"
        legs = leg_availability(scoped_bundle) if (shark or lock_ddn_mode) else {}
        free_symbols = [symbol for (symbol, side), state in legs.items() if state == "FREE"]
        # BUG-14 fix: only shark-cross-hedge may auto-drill free legs; shark-lock-ddn respects valid HOLDs!
        shark_drill = shark and bool(free_symbols) and sum(state != "FREE" for state in legs.values()) < risk_cfg.max_open_positions
        stage1_audit = {"stage1_action": screen.action, "stage1_blocker": screen.hold_blocker_code.value}
        respect_hold = lock_ddn_mode and screen.action == "HOLD" and screen.hold_blocker_code.value in {
            "CONFLICTING_HTF_REGIME", "SPREAD_EXCEEDS_EDGE", "NEGATIVE_EV_NET",
            "ACTIVE_POSITION_ON_TRACK", "NO_LIQ_ASYMMETRY", "EXHAUSTION_HIGH_MAE",
        }
        if respect_hold or (lock_ddn_mode and screen.action == "MANAGE_LOCK"):
            shark_drill = False
        lock_snapshots_map = getattr(scoped_bundle, "lock_snapshots", None)
        if lock_snapshots_map is None and self.lock_ledger is not None:
            computed_locks: dict[str, Any] = {}
            for l_sym in sorted(scoped_bundle.contexts_by_symbol.keys()):
                grp = self.lock_ledger.get_lock_group(l_sym)
                if grp is not None and str(grp.get("state") or "FLAT").upper() != "FLAT":
                    l_legs = self._find_open_positions(scoped_bundle.vst_status, l_sym)
                    l_q = sum(float(p.get("contracts") or 0.0) for p in l_legs if str(p.get("positionSide") or p.get("side") or "").upper() == "LONG")
                    s_q = sum(float(p.get("contracts") or 0.0) for p in l_legs if str(p.get("positionSide") or p.get("side") or "").upper() == "SHORT")
                    l_avg = next((float(p.get("entry_price") or p.get("entryPrice") or 0.0) for p in l_legs if str(p.get("positionSide") or p.get("side") or "").upper() == "LONG"), 0.0)
                    s_avg = next((float(p.get("entry_price") or p.get("entryPrice") or 0.0) for p in l_legs if str(p.get("positionSide") or p.get("side") or "").upper() == "SHORT"), 0.0)
                    l_snap_ctx = (scoped_bundle.contexts_by_symbol[l_sym].get("market_snapshot") or {})
                    l_mark = float(l_snap_ctx.get("last_price") or 0.0)
                    l_spr = float(l_snap_ctx.get("spread_bps") or self.venue_profile.get_spec(l_sym).typical_spread_bps)
                    if l_mark > 0:
                        computed_locks[l_sym] = self.lock_ledger.compute_snapshot(l_sym, l_mark, l_q, l_avg, s_q, s_avg, l_spr)
            lock_snapshots_map = computed_locks or None
        btc_impulse_conflict = bool((scoped_bundle.market_leader or {}).get("btc_impulse_conflict", False))
        now_ms_cycle = int(time.time() * 1000)
        lock_esc_sym: str | None = None
        lock_esc_reason: str | None = None
        if lock_ddn_mode or screen.action == "MANAGE_LOCK":
            lock_esc_sym, lock_esc_reason = select_stage2_lock_escalation(
                lock_snapshots_map,
                now_ms=now_ms_cycle,
                min_trim_bank_vst=self.min_trim_bank_vst,
                lock_audit_debt_trigger_vst=self.lock_audit_debt_trigger_vst,
                btc_impulse_conflict=btc_impulse_conflict,
                history=self._lock_escalation_history if lock_ddn_mode else None,
                lock_escalation_cooldown_ms=self.lock_escalation_cooldown_ms,
                invalidation_breached_symbols={s[0] if isinstance(s, tuple) else str(s) for s in invalidated_symbols},
            )
            if not lock_ddn_mode and lock_esc_sym is None and screen.action == "MANAGE_LOCK" and screen.candidate_symbol:
                lock_esc_sym = screen.candidate_symbol
                lock_esc_reason = "STAGE1_MANAGE_LOCK"
        lock_stage2_forced = bool(lock_esc_sym is not None)
        if lock_stage2_forced:
            escalation_reason = lock_esc_reason
        if local_stage1_used:
            esc_router = (
                self.effort_router
                if (
                    self.effort_router is not None
                    and hasattr(self.effort_router, "should_escalate_to_cloud")
                )
                else ReasoningEffortRouter(model_id=self.model_id)
            )
            open_pos_cnt = int(scoped_bundle.vst_status.get("open_positions_count") or 0)
            has_underwater_pos = any(
                p.get("unrealized_pnl") is not None and float(p["unrealized_pnl"]) < 0.0
                for p in scoped_vst.get("open_positions", [])
            )
            should_escalate, escalation_reason = esc_router.should_escalate_to_cloud(  # type: ignore[attr-defined]
                screen=screen,
                scenarios_by_symbol=scoped_bundle.scenarios_by_symbol,
                open_positions_count=open_pos_cnt,
                force_macro_sync=force_macro_sync,
                invalidation_breached=bool(invalidated_symbols),
                scalp_hedge_mode=(self.trading_style == "scalp-hedge"),
                min_ev_escalate_bps=self.min_ev_floor_bps,
                has_underwater_position=has_underwater_pos,
            )
            if (respect_hold or not should_escalate or (lock_ddn_mode and screen.action == "MANAGE_LOCK")) and not shark_drill and not lock_stage2_forced:
                fallback_sym = next(iter(scoped_bundle.contexts_by_symbol.keys()), "BTCUSDT")
                primary_sym = screen.candidate_symbol or fallback_sym
                reg_str = (
                    screen.market_regime_summary
                    if len(screen.market_regime_summary) >= 8
                    else f"Stage1: {screen.market_regime_summary}"
                )
                edge_str = (
                    screen.candidate_rationale
                    if len(screen.candidate_rationale) >= 8
                    else f"Stage1: {screen.candidate_rationale}"
                )
                hold_blocker = (
                    screen.hold_blocker_code
                    if screen.hold_blocker_code != HoldBlockerCode.NONE
                    else HoldBlockerCode.NO_LIQ_ASYMMETRY
                )
                hold_decision = TradeDecisionV2(
                    regime_read=reg_str,
                    primary_edge=edge_str,
                    counter_thesis="Local Stage-1 screen sufficient; zero cloud escalation.",
                    action="HOLD",
                    symbol=primary_sym,
                    hold_blocker_code=hold_blocker,
                    thesis_status=screen.thesis_status,
                    confidence=screen.confidence,
                )
                hold_payload = dict(hold_decision.model_dump(mode="json"), **stage1_audit, stage2_trigger_reason=None)
                hold_payload["stage1_backend"] = stage1_backend
                hold_payload["escalation_reason"] = escalation_reason
                local_model_id = getattr(self.local_transport, "model_name", self.model_id)
                audit = DecisionAuditV1(
                    decision_id=decision_id,
                    snapshot_id=scoped_bundle.snapshot_id,
                    context_hash=s1_prompt.context_hash,
                    prefix_hash=s1_prompt.prefix_hash,
                    model_provider_id=str(local_model_id),
                    thinking_level=ThinkingLevel.LOW,
                    usage_record_ids=usage_ids,
                    decision_payload=hold_payload,
                    validator_passed=True,
                    validator_reason="LOCAL_STAGE1_FAST_HOLD",
                    execution_result={"status": "SKIPPED_HOLD"},
                )
                self.ledger.record_decision_audit(audit)
                self._record_recent_cycle_memory(
                    scoped_bundle,
                    symbol=primary_sym,
                    action="HOLD",
                    blocker=hold_blocker.value,
                )
                return audit
        elif (screen.action == "HOLD" and not shark_drill or
              lock_ddn_mode and screen.action == "MANAGE_LOCK") and not lock_stage2_forced:
            fallback_sym = next(iter(scoped_bundle.contexts_by_symbol.keys()), "BTCUSDT")
            primary_sym = screen.candidate_symbol or fallback_sym
            reg_str = (
                screen.market_regime_summary
                if len(screen.market_regime_summary) >= 8
                else f"Stage1: {screen.market_regime_summary}"
            )
            edge_str = (
                screen.candidate_rationale
                if len(screen.candidate_rationale) >= 8
                else f"Stage1: {screen.candidate_rationale}"
            )
            hold_decision = TradeDecisionV2(
                regime_read=reg_str,
                primary_edge=edge_str,
                counter_thesis="No asymmetric edge cleared Stage-1 screening.",
                action="HOLD",
                symbol=primary_sym,
                hold_blocker_code=screen.hold_blocker_code,
                thesis_status="CONFIRMED",
                confidence=0.80,
            )
            hold_payload = dict(hold_decision.model_dump(mode="json"), **stage1_audit, stage2_trigger_reason=None)
            if self.local_transport is not None:
                hold_payload["stage1_backend"] = stage1_backend
            audit = DecisionAuditV1(
                decision_id=decision_id,
                snapshot_id=scoped_bundle.snapshot_id,
                context_hash=s1_prompt.context_hash,
                prefix_hash=s1_prompt.prefix_hash,
                model_provider_id=stage1_usage.model_provider_id,
                thinking_level=stage1_usage.thinking_level or s1_req.thinking_level,
                usage_record_ids=usage_ids,
                decision_payload=hold_payload,
                validator_passed=True,
                validator_reason="STAGE1_FAST_HOLD",
                execution_result={"status": "SKIPPED_HOLD"},
            )
            self.ledger.record_decision_audit(audit)
            self._record_recent_cycle_memory(
                scoped_bundle,
                symbol=primary_sym,
                action="HOLD",
                blocker=screen.hold_blocker_code.value,
            )
            return audit

        self.stage1_escalations_total += 1
        # === STAGE 2: Candidate Deep Drill-Down ===
        cand_sym = str(screen.candidate_symbol or "").strip().upper()
        if lock_stage2_forced and lock_esc_sym:
            if lock_ddn_mode or screen.action != "MANAGE_LOCK" or cand_sym not in scoped_bundle.contexts_by_symbol:
                cand_sym = lock_esc_sym
        elif shark_drill and (screen.action in ("HOLD", "MANAGE_LOCK") or cand_sym not in free_symbols):
            cand_sym = max(free_symbols, key=lambda sym: scenarios_map[sym].best_direction().best_ev_bps if sym in scenarios_map else 0)
        if not cand_sym and local_stage1_used:
            # Resolve target symbol when a local HOLD was escalated (e.g. LOW_CONF_HIGH_EV_ESCALATION)
            for pos_obj in scoped_bundle.vst_status.get("open_positions") or []:
                ps = str(pos_obj.get("symbol") or "").strip().upper()
                if ps in scoped_bundle.contexts_by_symbol:
                    cand_sym = ps
                    break
            if not cand_sym and scoped_bundle.scenarios_by_symbol:
                best_sym_ev = float("-inf")
                for s_k, s_v in scoped_bundle.scenarios_by_symbol.items():
                    if s_k in scoped_bundle.contexts_by_symbol:
                        ev_k = float(s_v.best_direction().best_ev_bps)
                        if ev_k > best_sym_ev:
                            best_sym_ev = ev_k
                            cand_sym = s_k
            if not cand_sym:
                cand_sym = next(iter(scoped_bundle.contexts_by_symbol.keys()), "BTCUSDT")
        if cand_sym not in scoped_bundle.contexts_by_symbol:
            oos_reason = f"SYMBOL_OUT_OF_SCOPE:{cand_sym}"
            audit = DecisionAuditV1(
                decision_id=decision_id,
                snapshot_id=scoped_bundle.snapshot_id,
                context_hash=s1_prompt.context_hash,
                prefix_hash=s1_prompt.prefix_hash,
                model_provider_id=stage1_usage.model_provider_id,
                thinking_level=stage1_usage.thinking_level or s1_req.thinking_level,
                usage_record_ids=usage_ids,
                decision_payload=screen.model_dump(mode="json"),
                validator_passed=False,
                validator_reason=oos_reason,
                execution_result={"status": "REJECTED", "reason": oos_reason},
            )
            self.ledger.record_decision_audit(audit)
            self._record_recent_cycle_memory(
                scoped_bundle,
                symbol=cand_sym,
                action="HOLD",
                blocker=oos_reason,
            )
            return audit

        cand_ctx = scoped_bundle.contexts_by_symbol[cand_sym]
        cand_fc = (forecasts_by_symbol or {}).get(cand_sym)
        cand_fc_dict = (
            cand_fc.model_dump()
            if isinstance(cand_fc, ForecastBundleV1)
            else (dict(cand_fc) if isinstance(cand_fc, Mapping) else None)
        )
        cand_scen = scoped_bundle.scenarios_by_symbol.get(cand_sym)

        # Pre-Stage-2 EV Filter: skip expensive Stage-2 call ONLY when both LONG & SHORT are strictly negative EV on a FLAT symbol
        active_cand_pos, _ = self._find_open_position(scoped_bundle.vst_status, cand_sym)
        underwater_cand = any(p.get('unrealized_pnl') is not None and float(p['unrealized_pnl']) < 0
                              for p in self._find_open_positions(scoped_bundle.vst_status, cand_sym))
        if (
            self.enable_scenario_ev_pre_filter and not shark and not lock_stage2_forced
            and (not underwater_cand if self.trading_style == 'scalp-hedge' else active_cand_pos is None)
            and cand_scen is not None
            and not (cand_scen.long_eval.is_range_edge_limit or cand_scen.short_eval.is_range_edge_limit)
            and cand_scen.long_eval.best_ev_bps < (-5.0 if self.trading_style == 'scalp-hedge' else 0.0)
            and cand_scen.short_eval.best_ev_bps < (-5.0 if self.trading_style == 'scalp-hedge' else 0.0)
        ):
            neg_dec = TradeDecisionV2(
                regime_read=screen.market_regime_summary
                if len(screen.market_regime_summary) >= 8
                else f"Scenario pre-filter on {cand_sym}",
                primary_edge=(
                    f"Blocked Stage-2 drill-down: EV_net(L={cand_scen.long_eval.best_ev_bps:+.1f}bps, "
                    f"S={cand_scen.short_eval.best_ev_bps:+.1f}bps) strictly negative."
                ),
                counter_thesis="Favorable spread compression or stronger barrier odds could flip EV positive.",
                action="HOLD",
                symbol=cand_sym,
                hold_blocker_code=HoldBlockerCode.NEGATIVE_EV_NET,
                thesis_status="CONFIRMED",
                confidence=0.80,
            )
            neg_payload = neg_dec.model_dump(mode="json")
            neg_payload["scenario_eval"] = cand_scen.model_dump(mode="json")
            audit = DecisionAuditV1(
                decision_id=decision_id,
                snapshot_id=scoped_bundle.snapshot_id,
                context_hash=s1_prompt.context_hash,
                prefix_hash=s1_prompt.prefix_hash,
                model_provider_id=stage1_usage.model_provider_id,
                thinking_level=stage1_usage.thinking_level or s1_req.thinking_level,
                usage_record_ids=usage_ids,
                decision_payload=neg_payload,
                validator_passed=True,
                validator_reason="SCENARIO_EV_PREFILTER_HOLD",
                execution_result={"status": "SKIPPED_HOLD"},
            )
            self.ledger.record_decision_audit(audit)
            self._record_recent_cycle_memory(
                scoped_bundle,
                symbol=cand_sym,
                action="HOLD",
                blocker=HoldBlockerCode.NEGATIVE_EV_NET.value,
            )
            return audit

        s2_model_id = self.model_id
        tier2_route_reason: str | None = None
        if self.effort_router is not None:
            cand_lock_for_router = (
                (lock_snapshots_map or {}).get(cand_sym)
                if isinstance(lock_snapshots_map, Mapping)
                else None
            )
            router_kw: dict[str, Any] = {}
            if isinstance(self.effort_router, ReasoningEffortRouter):
                router_kw = {
                    "lock_snapshot": cand_lock_for_router,
                    "account_risk_ctx": getattr(scoped_bundle, "account_risk_ctx", None),
                }
            complexity_score, s2_level = self.effort_router.select_level(
                symbol=cand_sym,
                ctx=cand_ctx,
                forecast=cand_fc_dict,
                vst_status=scoped_bundle.vst_status,
                stage=2,
                **router_kw,
            )
        else:
            complexity_score, s2_level = None, ThinkingLevel.MEDIUM

        if lock_ddn_mode or lock_stage2_forced:
            cand_lock_snap = (lock_snapshots_map or {}).get(cand_sym) if isinstance(lock_snapshots_map, Mapping) else None
            cand_debt = (
                float(cand_lock_snap.get("lock_debt_vst", 0.0))
                if isinstance(cand_lock_snap, Mapping)
                else float(getattr(cand_lock_snap, "lock_debt_vst", 0.0) or 0.0)
            ) if cand_lock_snap is not None else 0.0
            acc_r = getattr(scoped_bundle, "account_risk_ctx", None) or {}
            cr_pct = float(acc_r.get("cross_risk_pct", scoped_bundle.vst_status.get("cross_risk_pct", 0.0)) or 0.0)
            t2_router = (
                self.effort_router
                if (self.effort_router is not None and hasattr(self.effort_router, "select_tier2_model_and_effort"))
                else ReasoningEffortRouter(model_id=self.model_id)
            )
            s2_model_id, s2_level, tier2_route_reason = t2_router.select_tier2_model_and_effort(  # type: ignore[attr-defined]
                lock_debt_vst=cand_debt,
                cross_risk_pct=cr_pct,
                is_lock_management=bool(lock_stage2_forced or cand_lock_snap is not None),
                btc_impulse_conflict=btc_impulse_conflict,
                complexity_score=float(complexity_score or 0.0),
                deep_lock_threshold_vst=self.deep_lock_escalation_vst,
                default_model_id=self.model_id,
                escalation_model_id=self.tier2_escalation_model_id,
            )

        s2_level = self.stage2_thinking_override or s2_level
        s2_prompt = self.assembler.assemble_stage2(
            bundle=scoped_bundle,
            candidate_symbol=cand_sym,
            stage1_summary=screen.model_dump(mode="json"),
            forecast=cand_fc,
        )
        s2_req = LLMRequest(
            decision_id=decision_id,
            stage="stage2_drill",
            model=s2_model_id,
            system_instruction=s2_prompt.p0_static,
            p1_slow_prefix=s2_prompt.p1_slow,
            p2_dynamic_tail=s2_prompt.p2_dynamic,
            images=s2_prompt.images,
            thinking_level=s2_level,
            max_output_tokens=1024 if self.hermes_token_diet else 16_384,
            response_schema=TradeDecisionV2.model_json_schema(),
            timeout_sec=self.stage2_timeout_sec,
            prefix_hash=s2_prompt.prefix_hash,
            context_hash=s2_prompt.context_hash,
            snapshot_id=scoped_bundle.snapshot_id,
        )
        t_s2_cloud = time.perf_counter()
        try:
            s2_resp = await self.transport.generate(s2_req)
            if self.dual_local_router is not None:
                self.dual_local_router.record_tier_call(
                    "cloud",
                    s2_resp.usage.latency_ms or ((time.perf_counter() - t_s2_cloud) * 1000.0),
                )
        except Exception as cloud_exc:
            if self.dual_local_router is not None and not isinstance(cloud_exc, ValueError):
                self.dual_local_router.record_fail_closed()
                fc_reason = f"CLOUD_ARBITER_UNAVAILABLE_FAIL_CLOSED:{type(cloud_exc).__name__}"
                fc_dec = TradeDecisionV2(
                    regime_read="Cloud arbiter temporarily unavailable; fail-closed HOLD enforced.",
                    primary_edge="Zero live exposure mutation while cloud arbiter is unreachable.",
                    counter_thesis=str(cloud_exc)[:180] or "Cloud arbiter timeout/connect error.",
                    action="HOLD",
                    symbol=cand_sym,
                    hold_blocker_code=HoldBlockerCode.NO_LIQ_ASYMMETRY,
                    thesis_status="CONFIRMED",
                    confidence=0.50,
                )
                fc_payload = dict(
                    fc_dec.model_dump(mode="json"),
                    **stage1_audit,
                    stage1_backend=stage1_backend,
                    cloud_fail_closed=True,
                    cloud_error=str(cloud_exc)[:300],
                )
                fc_audit = DecisionAuditV1(
                    decision_id=decision_id,
                    snapshot_id=scoped_bundle.snapshot_id,
                    context_hash=s2_prompt.context_hash,
                    prefix_hash=s2_prompt.prefix_hash,
                    model_provider_id=s2_model_id,
                    thinking_level=s2_level,
                    complexity_score=complexity_score,
                    usage_record_ids=usage_ids,
                    decision_payload=fc_payload,
                    validator_passed=False,
                    validator_reason=fc_reason,
                    execution_result={"status": "REJECTED", "reason": fc_reason},
                )
                self.ledger.record_decision_audit(fc_audit)
                return fc_audit
            raise
        usage_ids.append(s2_resp.usage.record_id)
        decision_v2 = parse_structured_model_json(s2_resp.text, TradeDecisionV2)
        self._notify_cache_result(
            s2_resp.usage.cache_read_tokens,
            prompt_tokens=s2_resp.usage.provider_input_tokens,
        )

        if decision_v2.symbol not in scoped_bundle.contexts_by_symbol:
            ok_val, val_reason = False, f"SYMBOL_OUT_OF_SCOPE:{decision_v2.symbol}"
        else:
            target_ctx = scoped_bundle.contexts_by_symbol[decision_v2.symbol]
            ok_val, val_reason = self._post_validate_trade(decision_v2, target_ctx, shark=shark)
        if shark and decision_v2.action == "REDUCE":
            positions = self._find_open_positions(scoped_bundle.vst_status, decision_v2.symbol)
            if len(positions) != 1:
                ok_val, val_reason = False, "SHARK_REDUCE_REQUIRES_SINGLE_LEG"
        exec_res: dict[str, Any] | None = None
        decision_payload = dict(
            decision_v2.model_dump(mode="json"), **stage1_audit,
            stage2_trigger_reason=lock_esc_reason or escalation_reason or (
                "FREE_LEG_DRILL" if screen.action == "HOLD" and shark_drill else screen.action
            ),
        )
        if tier2_route_reason is not None:
            decision_payload["tier2_routing"] = {
                "model": s2_model_id,
                "thinking_level": s2_level.value,
                "reason": tier2_route_reason,
            }
        if self.local_transport is not None:
            decision_payload["stage1_backend"] = stage1_backend
        if escalation_reason is not None:
            decision_payload["escalation_reason"] = escalation_reason

        if ok_val and (decision_v2.action == "SET_LOCK_POLICY" or decision_v2.lock_policy is not None):
            policy_obj = decision_v2.lock_policy
            if policy_obj is None:
                ok_val, val_reason = False, "MISSING_LOCK_POLICY"
                exec_res = {"status": "REJECTED", "reason": val_reason}
            else:
                from quantum_edge_core.lock_bot.ddn import LockPolicyValidator

                policy_dict = policy_obj.model_dump(mode="json")
                pol_sym = policy_obj.symbol
                cand_lock_snap = (lock_snapshots_map or {}).get(pol_sym) if isinstance(lock_snapshots_map, Mapping) else None
                if cand_lock_snap is not None:
                    ok_pol, pol_reason = LockPolicyValidator.validate_policy(
                        policy_dict,
                        cand_lock_snap,
                        now_ms=now_ms_cycle,
                    )
                else:
                    ok_pol, pol_reason = True, "OK"
                if not ok_pol:
                    ok_val, val_reason = False, pol_reason
                    exec_res = {"status": "REJECTED", "reason": pol_reason}
                else:
                    if self.lock_ledger is not None:
                        grp = self.lock_ledger.get_lock_group(pol_sym)
                        cur_state = grp["state"] if grp else "LOCK_RANGE_SCALP"
                        next_state = (
                            policy_dict["mode"]
                            if policy_dict["mode"] in ("LOCK_RANGE_SCALP", "LOCK_TREND_UNLOCK", "PANIC_LOCK")
                            else cur_state
                        )
                        self.lock_ledger.set_lock_state(
                            pol_sym,
                            next_state,
                            policy_json=json.dumps(policy_dict, separators=(",", ":"), sort_keys=True),
                            policy_seq=int(policy_dict["sequence"]),
                        )
                    if self.lock_ddn_controller is not None:
                        if not hasattr(self.lock_ddn_controller, "active_policies"):
                            self.lock_ddn_controller.active_policies = {}
                        self.lock_ddn_controller.active_policies[pol_sym] = policy_dict
                    exec_res = {
                        "status": "LOCK_POLICY_APPLIED",
                        "symbol": pol_sym,
                        "mode": policy_dict["mode"],
                        "sequence": int(policy_dict["sequence"]),
                    }
        elif ok_val and decision_v2.action != "HOLD":
            target_ctx = scoped_bundle.contexts_by_symbol[decision_v2.symbol]
            active_side, pos_qty = self._find_open_position(
                scoped_bundle.vst_status, decision_v2.symbol,
                side=(decision_v2.action.removeprefix('CLOSE_') if self.allow_hedge and decision_v2.action in ('CLOSE_LONG', 'CLOSE_SHORT') else None),
            )
            lean_dict = decision_v2.to_lean_decision_dict(
                decision_id, active_position_side=active_side
            )
            ref_price = float(
                (target_ctx.get("market_snapshot") or {}).get("last_price") or 0.0
            )
            htf_verdict: HTFAlignmentVerdict | None = None
            feat_sym: MarketFeatureSetV1 | None = None
            if decision_v2.action in ("OPEN_LONG", "OPEN_SHORT"):
                side_dir = "LONG" if decision_v2.action == "OPEN_LONG" else "SHORT"
                feat_sym = scoped_bundle.features_by_symbol.get(decision_v2.symbol)
                ml_hdr = scoped_bundle.market_leader if isinstance(scoped_bundle.market_leader, Mapping) else {}
                btc_reg_v = (
                    feat_sym.btc_4h_regime
                    if feat_sym is not None
                    else str(ml_hdr.get("btc_4h_regime") or "RANGE")
                )
                btc_pdn_v = (
                    feat_sym.btc_4h_p_down
                    if feat_sym is not None
                    else float(ml_hdr.get("btc_4h_p_down") or 0.0)
                )
                btc_pup_v = (
                    feat_sym.btc_4h_p_up
                    if feat_sym is not None
                    else float(ml_hdr.get("btc_4h_p_up") or 0.0)
                )
                ev_net_bps = 0.0
                scen_dir: ScenarioEvalV1 | None = None
                scen_pair_sym = scoped_bundle.scenarios_by_symbol.get(decision_v2.symbol)
                if scen_pair_sym is not None:
                    scen_dir = (
                        scen_pair_sym.long_eval
                        if side_dir == "LONG"
                        else scen_pair_sym.short_eval
                    )
                    ev_net_bps = float(scen_dir.best_ev_bps)
                    decision_payload["scenario_eval"] = scen_dir.model_dump(mode="json")
                elif isinstance(cand_fc_dict, Mapping):
                    q_map = cand_fc_dict.get("return_quantiles_bps") or {}
                    q50_val = float(q_map.get("q50", 0.0))
                    spr_val = float((target_ctx.get("market_snapshot") or {}).get("spread_bps") or 0.0)
                    dir_q50 = q50_val if side_dir == "LONG" else -q50_val
                    ev_net_bps = dir_q50 - spr_val - 10.0

                di_1h_aligned = False
                bars_1h_cand = ((target_ctx.get("ohlcv_by_tf") or {}).get("1h")) or []
                if len(bars_1h_cand) >= 15:
                    try:
                        p_1h = MarketContextSerializer().build_structural_profile("1h", bars_1h_cand)
                        di_1h = float(p_1h.get("di_diff") or 0.0)
                        di_1h_aligned = (di_1h > 5.0) if side_dir == "LONG" else (di_1h < -5.0)
                    except Exception:
                        di_1h_aligned = False

                htf_verdict = evaluate_htf_alignment_gate(
                    symbol=decision_v2.symbol,
                    side=side_dir,
                    btc_4h_regime=btc_reg_v,
                    btc_4h_p_down=btc_pdn_v,
                    btc_4h_p_up=btc_pup_v,
                    beta_metrics=feat_sym,
                    ev_net_bps=ev_net_bps,
                    htf_1h_di_aligned=di_1h_aligned,
                    range_mode=scen_dir is not None and scen_dir.is_range_edge_limit,
                    live_spread_bps=float((target_ctx.get("market_snapshot") or {}).get("spread_bps") or 0.0),
                    session_max_leverage=risk_cfg.max_leverage,
                    is_hedge_entry=self.allow_hedge and any(str(p.get('positionSide') or p.get('side') or '').upper() == ('SHORT' if side_dir == 'LONG' else 'LONG') for p in self._find_open_positions(scoped_bundle.vst_status, decision_v2.symbol)),
                )
                decision_payload["htf_alignment"] = {
                    "status": htf_verdict.status,
                    "size_multiplier": htf_verdict.size_multiplier,
                    "max_leverage_cap": htf_verdict.max_leverage_cap,
                    "require_limit_order": htf_verdict.require_limit_order,
                    "reason": htf_verdict.reason,
                }
                if (
                    htf_verdict is not None and htf_verdict.require_limit_order
                    and htf_verdict.status in ("ALIGNED", "COUNTER_TREND_SCALED")
                ):
                    lean_dict["order_type"] = "LIMIT"
                    if decision_v2.order_type == "MARKET":
                        touch = "bid" if side_dir == "LONG" else "ask"
                        lean_dict["entry_price"] = (target_ctx.get("market_snapshot") or {}).get(touch) or ref_price
                    elif lean_dict.get("entry_price") is None:
                        lean_dict["entry_price"] = ref_price

            if lock_ddn_mode and decision_v2.action in ("OPEN_LONG", "OPEN_SHORT") and not any(
                float(p.get("contracts") or 0) > 0
                for p in self._find_open_positions(scoped_vst, decision_v2.symbol)
            ):
                entry = float((lean_dict.get("entry_price") if lean_dict["order_type"] == "LIMIT" else ref_price) or ref_price)
                hedge_bps = float((target_ctx.get("structural_levels") or {}).get("hedge_trigger_bps") or 0)
                if hedge_bps <= 0:
                    levels = compute_structural_levels(
                        target_ctx.get("ohlcv_by_tf") or {},
                        spread_bps=float((target_ctx.get("market_snapshot") or {}).get("spread_bps")
                                         or self.venue_profile.get_spec(decision_v2.symbol).typical_spread_bps),
                        is_sandbox=self.venue_profile.is_sandbox,
                        now_ms=now_ms_cycle,
                    )
                    hedge_bps = levels["hedge_trigger_bps"] or compute_adaptive_hedge_trigger_bps(
                        0.0, float((target_ctx.get("market_snapshot") or {}).get("spread_bps")
                                   or self.venue_profile.get_spec(decision_v2.symbol).typical_spread_bps),
                        is_sandbox=self.venue_profile.is_sandbox,
                    )
                side = decision_v2.action.removeprefix("OPEN_")
                requested_sl = lean_dict.get("sl_price")
                adjusted_sl, adjusted = align_emergency_sl_beyond_hedge_trigger(
                    entry_price=entry, sl_price=requested_sl, side=side, hedge_trigger_bps=hedge_bps,
                )
                if adjusted:
                    aligned_sl = self.venue_profile.quantize_price(
                        decision_v2.symbol, adjusted_sl, "FLOOR" if side == "LONG" else "CEIL"
                    )
                    lean_dict["sl_price"] = lean_dict["stop_loss"] = aligned_sl
                    decision_payload["sl_price"] = aligned_sl
                    decision_payload["emergency_sl_alignment"] = {
                        "reason": "EMERGENCY_SL_BEYOND_HEDGE_TRIGGER",
                        "requested_sl": requested_sl, "submitted_sl": aligned_sl,
                        "hedge_trigger_bps": hedge_bps,
                    }
            if self.position_sizer is not None and decision_v2.action in ("OPEN_LONG", "OPEN_SHORT"):
                sizing = self.position_sizer.size_order(
                    decision=decision_v2.model_copy(update={
                        "order_type": lean_dict["order_type"],
                        "entry_price": lean_dict.get("entry_price"),
                        "sl_price": lean_dict.get("sl_price"),
                    }),
                    ctx=target_ctx,
                    forecast=cand_fc,
                    risk_config=risk_cfg,
                    current_price=ref_price,
                    market_leader=scoped_bundle.market_leader,
                    htf_verdict=htf_verdict,
                    venue_profile=self.venue_profile,
                )
                if shark:
                    lean_dict["qty"] = None
                    pos_qty = None
                lean_dict["margin_vst"] = sizing.margin_vst
                lean_dict["leverage"] = sizing.leverage
                decision_payload["sizing"] = sizing.to_audit_dict()

            # === STAGE 3: Post-Stage-2 Local Adversarial Critic (QE-09 / Dual-Local 3-Tier) ===
            if (
                self.enable_adversarial_critic
                and (self.dual_local_router is not None or self.local_transport is not None)
                and decision_v2.action in ("OPEN_LONG", "OPEN_SHORT")
            ):
                risk_brief: dict[str, Any] | None = None
                entry_for_brief = float(lean_dict.get("entry_price") or decision_v2.entry_price or 0.0)
                sl_for_brief = float(decision_v2.sl_price or 0.0)
                emerg_sl_for_brief = float(lean_dict.get("sl_price") or sl_for_brief or 0.0)
                tp_for_brief = float(decision_v2.tp_price or 0.0)
                lev_for_brief = float(lean_dict.get("leverage") or 1.0)
                snap_for_brief = target_ctx.get("market_snapshot") or {}
                spread_for_brief = snap_for_brief.get("spread_bps")
                if entry_for_brief > 0.0 and sl_for_brief > 0.0 and tp_for_brief > 0.0 and lev_for_brief > 0.0:
                    from quantum_edge_ml.model_router.deterministic_risk_context import (
                        build_deterministic_risk_brief,
                    )

                    bal_vst = (scoped_vst.get("balance_vst") or {})
                    eq_for_brief = float(
                        bal_vst.get("equity")
                        or bal_vst.get("total")
                        or bal_vst.get("free")
                        or risk_cfg.pair_capital_budget_vst
                        or 1000.0
                    )
                    if eq_for_brief <= 0.0:
                        eq_for_brief = 1000.0
                    ord_type_brief = str(lean_dict.get("order_type") or "LIMIT").upper()
                    ord_type_lit: Literal["LIMIT", "MARKET"] = "MARKET" if ord_type_brief == "MARKET" else "LIMIT"
                    fund_rate_brief = float((target_ctx.get("derivatives") or {}).get("funding_rate") or 0.0) * 10_000.0
                    sized_margin_brief = float(lean_dict.get("margin_vst") or 0.0)
                    sized_qty_brief = float(lean_dict.get("qty") or 0.0)
                    risk_brief = build_deterministic_risk_brief(
                        symbol=decision_v2.symbol,
                        side="LONG" if decision_v2.action == "OPEN_LONG" else "SHORT",
                        entry_price=entry_for_brief,
                        sl_price=sl_for_brief,
                        tp_price=tp_for_brief,
                        leverage=lev_for_brief,
                        venue_id=self.venue_profile.venue_id,
                        equity_usdt=eq_for_brief,
                        order_type=ord_type_lit,
                        maker_tp_exit=True,
                        sized_margin_vst=sized_margin_brief if sized_margin_brief > 0.0 else None,
                        sized_qty=sized_qty_brief if sized_qty_brief > 0.0 else None,
                        funding_cost_bps=abs(fund_rate_brief) * 0.25,
                        observed_spread_bps=(
                            float(spread_for_brief)
                            if spread_for_brief is not None and float(spread_for_brief) >= 0.0
                            else None
                        ),
                        emergency_sl_price=emerg_sl_for_brief if emerg_sl_for_brief > 0.0 else None,
                        scenario_eval=decision_payload.get("scenario_eval"),
                    )
                    decision_payload["deterministic_risk_brief"] = risk_brief

                from quantum_edge_ml.model_router.dual_local_router import (
                    evaluate_deterministic_pre_veto,
                )

                pre_veto_hit, pre_veto_code = evaluate_deterministic_pre_veto(risk_brief)
                if pre_veto_hit and pre_veto_code:
                    if self.dual_local_router is not None:
                        self.dual_local_router.record_deterministic_veto()
                    veto_reason = pre_veto_code
                    ok_val = False
                    val_reason = veto_reason
                    exec_res = {"status": "REJECTED", "reason": veto_reason}
                    decision_payload["critic_verdict"] = {
                        "approved": False,
                        "severity": "VETO_DATA_CONFLICT",
                        "counter_thesis_risk": veto_reason,
                        "suggested_size_mult": 0.0,
                    }
                else:
                    critic_sys = (
                        "You are the Adversarial Risk Critic for QuantumEdge 50x Isolated Perpetuals. "
                        "Audit the proposed trade against spread, net EV, HTF alignment, OI/beta features, "
                        "deterministic_risk_brief, and macro regime. Note: requested_sl_price is the planned "
                        "thesis invalidation stop used for R-multiple sizing, while emergency_sl_price is an "
                        "optional wider exchange catastrophe stop beyond the hedge trigger (not a data conflict). "
                        "Return ONLY JSON matching CritiqueVerdictV1: "
                        "severity='PASS' if consistent, 'WARN' (with suggested_size_mult in 0.25..1.0) if "
                        "moderate counter-risk exists, or 'VETO_DATA_CONFLICT' (approved=false) if severe "
                        "contradiction or negative edge/data conflict is present."
                    )
                    critic_payload = {
                        "decision": {
                            "symbol": decision_v2.symbol,
                            "action": decision_v2.action,
                            "order_type": lean_dict.get("order_type", decision_v2.order_type),
                            "entry_price": lean_dict.get("entry_price", decision_v2.entry_price),
                            "requested_sl_price": decision_v2.sl_price,
                            "requested_sl_dist_bps": (
                                risk_brief.get("requested_sl_dist_bps") if risk_brief else None
                            ),
                            "emergency_sl_price": lean_dict.get("sl_price", decision_v2.sl_price),
                            "emergency_sl_dist_bps": (
                                risk_brief.get("emergency_sl_dist_bps") if risk_brief else None
                            ),
                            "tp_price": decision_v2.tp_price,
                            "margin_vst": lean_dict.get("margin_vst"),
                            "leverage": lean_dict.get("leverage"),
                            "confidence": decision_v2.confidence,
                            "regime_read": decision_v2.regime_read,
                            "primary_edge": decision_v2.primary_edge,
                            "counter_thesis": decision_v2.counter_thesis,
                        },
                        "deterministic_risk_brief": risk_brief,
                        "market_snapshot": target_ctx.get("market_snapshot") or {},
                        "scenario_eval": decision_payload.get("scenario_eval"),
                        "market_features": (
                            feat_sym.model_dump(mode="json") if feat_sym is not None else None
                        ),
                        "external_advisory": (
                            scoped_bundle.external_advisory.model_dump(mode="json")
                            if hasattr(scoped_bundle.external_advisory, "model_dump")
                            else scoped_bundle.external_advisory
                        ),
                        "htf_alignment": decision_payload.get("htf_alignment"),
                    }
                    try:
                        if self.dual_local_router is not None:
                            critic_req = LLMRequest(
                                decision_id=decision_id,
                                stage="adversarial_critic",
                                model=self.dual_local_router.config.cpu_model,
                                system_instruction=critic_sys,
                                p2_dynamic_tail=json.dumps(
                                    critic_payload, separators=(",", ":"), sort_keys=True
                                ),
                                images=[],  # CPU critic is strictly text-only
                                thinking_level=ThinkingLevel.LOW,
                                max_output_tokens=384,
                                response_schema=CritiqueVerdictV1.model_json_schema(),
                                snapshot_id=scoped_bundle.snapshot_id,
                            )
                            parsed_v, dual_critic_res = await self.dual_local_router.infer_structured_for_role(
                                "adversarial_critic",
                                critic_req,
                                CritiqueVerdictV1,
                                risk_brief=risk_brief,
                            )
                            if not dual_critic_res.ok or parsed_v is None:
                                raise RuntimeError(
                                    dual_critic_res.error_code or "DUAL_CPU_CRITIC_UNAVAILABLE"
                                )
                            verdict = parsed_v
                            critic_resp = dual_critic_res.response
                        elif hasattr(self.local_transport, "infer_structured"):
                            verdict, critic_resp = await self.local_transport.infer_structured(  # type: ignore[attr-defined]
                                decision_id=decision_id,
                                snapshot_id=scoped_bundle.snapshot_id,
                                stage="adversarial_critic",
                                system_prompt=critic_sys,
                                user_payload=critic_payload,
                                response_model=CritiqueVerdictV1,
                                max_tokens=384,
                            )
                        else:
                            assert self.local_transport is not None
                            critic_req = LLMRequest(
                                decision_id=decision_id,
                                stage="adversarial_critic",
                                model=getattr(self.local_transport, "model_name", self.model_id),
                                system_instruction=critic_sys,
                                p2_dynamic_tail=json.dumps(
                                    critic_payload, separators=(",", ":"), sort_keys=True
                                ),
                                thinking_level=ThinkingLevel.LOW,
                                max_output_tokens=384,
                                response_schema=CritiqueVerdictV1.model_json_schema(),
                                snapshot_id=scoped_bundle.snapshot_id,
                            )
                            critic_resp = await self.local_transport.generate(critic_req)
                            verdict = parse_structured_model_json(critic_resp.text, CritiqueVerdictV1)
                        if critic_resp is not None:
                            usage_ids.append(critic_resp.usage.record_id)
                        decision_payload["critic_verdict"] = verdict.model_dump(mode="json")

                        if verdict.severity == "VETO_DATA_CONFLICT" or not verdict.approved:
                            ok_val = False
                            val_reason = "LOCAL_CRITIC_VETO_DATA_CONFLICT"
                            exec_res = {
                                "status": "REJECTED",
                                "reason": "LOCAL_CRITIC_VETO_DATA_CONFLICT",
                            }
                        elif verdict.severity == "WARN":
                            mult = float(verdict.suggested_size_mult)
                            lean_dict["margin_vst"] = round(
                                float(lean_dict.get("margin_vst") or 0.0) * mult, 4
                            )
                            decision_payload["margin_vst"] = lean_dict["margin_vst"]
                            if lean_dict.get("qty") is not None:
                                lean_dict["qty"] = round(float(lean_dict["qty"]) * mult, 6)
                                decision_payload["qty"] = lean_dict["qty"]
                            if isinstance(decision_payload.get("sizing"), dict):
                                sz_d = decision_payload["sizing"]
                                if sz_d.get("margin_vst") is not None:
                                    sz_d["margin_vst"] = round(float(sz_d["margin_vst"]) * mult, 2)
                                if sz_d.get("notional_vst") is not None:
                                    sz_d["notional_vst"] = round(float(sz_d["notional_vst"]) * mult, 2)
                                if sz_d.get("est_loss_at_sl_vst") is not None:
                                    sz_d["est_loss_at_sl_vst"] = round(
                                        float(sz_d["est_loss_at_sl_vst"]) * mult, 2
                                    )
                                sz_d["critic_size_mult"] = mult
                    except Exception as critic_exc:
                        logger.warning(
                            "Local Adversarial Critic unavailable (%s); continuing fail-soft to LeanRiskGuard.",
                            critic_exc,
                        )
                        decision_payload["critic_verdict"] = {
                            "status": "UNAVAILABLE",
                            "error": str(critic_exc)[:160],
                        }

            if ok_val:
                replaced_entry_ids: list[str] = []
                if (
                    not dry_run
                    and not self.allow_hedge
                    and decision_v2.action in ("OPEN_LONG", "OPEN_SHORT")
                    and decision_v2.order_type == "LIMIT"
                ):
                    ex_client = getattr(
                        getattr(self.bridge, "executor", None), "exchange_client", None
                    )
                    if ex_client is not None and is_vst_sandbox_client(ex_client):
                        for ord_obj in scoped_bundle.vst_status.get("open_orders") or []:
                            if (
                                str(ord_obj.get("symbol") or "").upper() == decision_v2.symbol.upper()
                                and ord_obj.get("reduceOnly") is not True
                                and str(ord_obj.get("rawType") or ord_obj.get("type") or "").upper()
                                == "LIMIT"
                                and ord_obj.get("id")
                            ):
                                oid_str = str(ord_obj["id"])
                                c_res = cancel_vst_order_by_id(
                                    ex_client, decision_v2.symbol, oid_str
                                )
                                if c_res.get("cancelled"):
                                    replaced_entry_ids.append(oid_str)

                lean_dec = TradeDecision.model_validate(lean_dict)
                rg_inst = getattr(getattr(self.bridge, "executor", None), "risk_guard", None)
                if rg_inst is not None and (risk_cfg.enable_anti_knife_gate or self.trading_style=="shark-lock-ddn"):
                    leader = scoped_bundle.market_leader or {}
                    diffs = {}
                    for tf, step in (("1d",86400000),("4h",14400000),("1h",3600000)):
                        rows = closed_analytics_bars((target_ctx.get("ohlcv_by_tf") or {}).get(tf,[]),step)
                        if len(rows)>=15:
                            profile = MarketContextSerializer().build_structural_profile(tf,rows)
                            diffs[f"di_diff_{tf}"] = profile.get("di_diff")
                    if len(diffs)==3 and all(v is not None for v in diffs.values()):
                        micro = target_ctx.get("microstructure_and_liquidity") or {}
                        profile15 = MarketContextSerializer().build_structural_profile("15m",
                            closed_analytics_bars((target_ctx.get("ohlcv_by_tf") or {}).get("15m",[]),900000))
                        rg_inst.bind_next_anti_knife_metadata(lean_dec.decision_id,dict(
                            **diffs, btc_15m_bps=leader.get("chg_15m_bps",0.),
                            btc_4h_live_bps=leader.get("btc_4h_live_ret_bps",0.),
                            btc_impulse_conflict=leader.get("btc_impulse_conflict",False),
                            liq_sweep_reclaim_confirmed=(
                                micro.get("liq_sweep_reclaim_confirmed") is True
                                or (micro.get("liqmap") or {}).get("liq_sweep_reclaim_confirmed") is True
                                or str((micro.get("liqmap") or {}).get("sweep_reclaim_signal") or "NONE") != "NONE"
                            ),
                            cvd_value=float((micro.get("orderflow") or {}).get("cvd_or_delta") or 0),
                            adx_15m=float(profile15["adx14"]) if profile15.get("adx14") is not None else math.nan,
                            is_hedge_or_lock_step=self.allow_hedge and any(
                                str(p.get("positionSide") or p.get("side") or "").upper() !=
                                ("LONG" if lean_dec.action=="OPEN_LONG" else "SHORT")
                                for p in self._find_open_positions(scoped_vst,lean_dec.symbol))))
                if rg_inst is not None and hasattr(rg_inst, "bind_next_htf_verdict"):
                    rg_inst.bind_next_htf_verdict(lean_dec.decision_id, htf_verdict)
                executor = getattr(self.bridge, "executor", None)
                if executor is not None and hasattr(executor, "bind_next_execution_context"):
                    scen = scenarios_map.get(lean_dec.symbol)
                    opposing_ev = None
                    if scen:
                        opposing_ev = (scen.short_eval if lean_dec.action.endswith("LONG") else scen.long_eval).best_ev_bps
                    leg_side = "LONG" if lean_dec.action.endswith("LONG") else "SHORT"
                    sym_positions = self._find_open_positions(scoped_vst, lean_dec.symbol)
                    adverse_bps = 0.0
                    for p_obj in sym_positions:
                        p_side = str(p_obj.get("positionSide") or p_obj.get("side") or "").upper()
                        if p_side == leg_side:
                            ep = float(p_obj.get("entry_price") or p_obj.get("entryPrice") or 0.0)
                            mp = float(p_obj.get("mark_price") or p_obj.get("markPrice") or ref_price or 0.0)
                            if ep > 0.0 and mp > 0.0:
                                adverse_bps = max(
                                    0.0,
                                    ((ep - mp) if leg_side == "LONG" else (mp - ep)) / ep * 10_000.0,
                                )
                    atr_bps_t = _resolve_atr_15m_bps(target_ctx, ref_price)
                    is_inv = (
                        (lean_dec.symbol, leg_side) in invalidated_symbols
                        or str(getattr(decision_v2, "thesis_status", "")).upper() == "INVALIDATED"
                    )
                    adverse_reached = adverse_bps >= max(
                        15.0, float(risk_cfg.adverse_decision_atr_mult) * max(10.0, atr_bps_t)
                    )
                    from quantum_edge_core.execution.risk_guard import resolve_order_lifecycle_state

                    lq = sum(float(p.get("contracts") or 0) for p in sym_positions if "LONG" in str(p.get("positionSide") or p.get("side") or "").upper())
                    sq = sum(float(p.get("contracts") or 0) for p in sym_positions if "SHORT" in str(p.get("positionSide") or p.get("side") or "").upper())
                    lc_state = resolve_order_lifecycle_state(
                        long_qty=lq,
                        short_qty=sq,
                        adverse_bps=adverse_bps,
                        atr_15m_bps=atr_bps_t,
                        thesis_invalidated=is_inv,
                        adverse_decision_atr_mult=risk_cfg.adverse_decision_atr_mult,
                        is_unwinding=(lean_dec.action in ("CLOSE_LONG", "CLOSE_SHORT") and lq > 0 and sq > 0),
                    )
                    decision_payload["lifecycle_state"] = lc_state.value
                    executor.bind_next_execution_context(
                        lean_dec.decision_id,
                        thesis_invalidated=is_inv,
                        adverse_decision_reached=adverse_reached,
                        opposing_hedge_ev_bps=opposing_ev,
                        venue_profile=self.venue_profile,
                        live_spread_bps=(target_ctx.get("market_snapshot") or {}).get("spread_bps"),
                    )
                res = self.bridge.submit_decision(
                    lean_dec,
                    current_price=ref_price,
                    open_positions_count=int(
                        scoped_bundle.vst_status.get("open_positions_count") or 0
                    ),
                    position_qty=pos_qty,
                    **({'open_positions': list(scoped_vst.get('open_positions') or []), 'open_orders': list(scoped_vst.get('open_orders') or [])} if self.allow_hedge or self.no_llm_loss_close else {}),
                )
                exec_res = res.model_dump(mode="json")
                actual = getattr(executor, "last_executed_decision", None)
                if actual is not None and actual.decision_id == lean_dec.decision_id:
                    exec_res["submitted_decision"] = actual.model_dump(mode="json")
                if replaced_entry_ids:
                    exec_res["replaced_entry_order_ids"] = replaced_entry_ids
                if not dry_run and res.status not in ("REJECTED", "UNKNOWN"):
                    self._notify_thesis_upsert(
                        decision_id=decision_id,
                        decision=decision_v2,
                        snapshot_id=scoped_bundle.snapshot_id,
                    )
        elif decision_v2.action == "HOLD":
            exec_res = {"status": "SKIPPED_HOLD"}

        audit = DecisionAuditV1(
            decision_id=decision_id,
            snapshot_id=scoped_bundle.snapshot_id,
            context_hash=s2_prompt.context_hash,
            prefix_hash=s2_prompt.prefix_hash,
            model_provider_id=self.model_id,
            thinking_level=s2_resp.usage.thinking_level or s2_level,
            complexity_score=complexity_score,
            usage_record_ids=usage_ids,
            decision_payload=decision_payload,
            validator_passed=ok_val,
            validator_reason=val_reason,
            execution_result=exec_res,
        )
        self.ledger.record_decision_audit(audit)
        self._record_recent_cycle_memory(
            scoped_bundle,
            symbol=decision_v2.symbol,
            action=decision_v2.action,
            blocker=decision_v2.hold_blocker_code.value if decision_v2.action == "HOLD" else None,
        )
        return audit

    @staticmethod
    def _find_open_positions(vst_status: dict[str, Any], symbol: str) -> list[dict[str, Any]]:
        return [p for p in vst_status.get('open_positions') or [] if str(p.get('symbol') or '').upper() == symbol.upper()]

    @staticmethod
    def _find_open_position(
        vst_status: dict[str, Any], symbol: str, side: str | None = None
    ) -> tuple[Literal["LONG", "SHORT"] | None, float | None]:
        for pos in vst_status.get("open_positions") or []:
            if str(pos.get("symbol") or "").upper() == symbol.upper():
                side_raw = str(pos.get("positionSide") or pos.get("side") or "").upper()
                found_side: Literal["LONG", "SHORT"] | None = (
                    "LONG"
                    if "LONG" in side_raw
                    else ("SHORT" if "SHORT" in side_raw else None)
                )
                if side is None or side == found_side:
                    return found_side, float(pos.get("contracts") or 0.0)
        return None, None

    @staticmethod
    def _post_validate_trade(
        dec: TradeDecisionV2, cand_ctx: dict[str, Any], *, shark: bool = False
    ) -> tuple[bool, str]:
        if dec.action in ("HOLD", "CLOSE_LONG", "CLOSE_SHORT", "REDUCE", "SET_LOCK_POLICY"):
            return True, "OK"
        snap = cand_ctx.get("market_snapshot") or {}
        ref_price = float(dec.entry_price or snap.get("last_price") or 0.0)
        spread_bps = float(snap.get("spread_bps") or 0.0)
        if ref_price <= 0 or dec.sl_price is None or dec.tp_price is None:
            return False, "MISSING_PRICE_OR_SL_TP"
        if dec.action == "OPEN_LONG" and not (dec.sl_price < ref_price < dec.tp_price):
            return False, f"INVALID_LONG_BRACKET({dec.sl_price}, {ref_price}, {dec.tp_price})"
        if dec.action == "OPEN_SHORT" and not (dec.tp_price < ref_price < dec.sl_price):
            return False, f"INVALID_SHORT_BRACKET({dec.tp_price}, {ref_price}, {dec.sl_price})"

        tp_bps = abs(dec.tp_price - ref_price) / ref_price * 10_000.0
        if (
            dec.order_type == "MARKET"
            and spread_bps >= 15.0
            and tp_bps < (55.0 if shark and spread_bps <= 28 else max(70.0, 2.5 * spread_bps))
        ):
            return (
                False,
                f"ALT_MARKET_SPREAD_VIOLATION(spr={spread_bps:.1f}bps,tp={tp_bps:.1f}bps)",
            )
        return True, "OK"


__all__ = [
    "AssembledStagePrompt",
    "DeterministicTradingOrchestrator",
    "EffortRouterProtocol",
    "LocalForecastProvider",
    "PreFetchCoordinator",
    "PreFetchedBundle",
    "StagePromptAssemblerProtocol",
    "StatelessStagePromptAssembler",
    "extract_account_risk_limits",
    "format_btc_leader_line",
    "format_external_advisory_line",
    "format_forecast_for_prompt",
    "format_market_feature_line",
    "format_scenario_line",
    "format_tactical_indicators_line",
    "parse_structured_model_json",
    "scope_vst_status_to_symbols",
    "serialize_stage2_candidate",
]
