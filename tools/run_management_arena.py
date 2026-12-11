#!/usr/bin/env python3
"""Deterministic Trade & Margin Management Arena Simulator (`0` LLM calls).

Replays identical causal entry signals across 6 management profiles on real `1m`
OHLCV + Mark Price + Funding archives (`data/arena_7d_7pairs`) and optional
recorded `events.jsonl`, under BOTH `BINGX_MAINNET` and `BINGX_VST` (`VenueProfile`).

Profiles compared:
  1. M0_CURRENT_FIXED_20VST
  2. M1_VOLATILITY_TARGET
  3. M2_FRACTIONAL_KELLY
  4. M3_CORE_PYRAMIDING
  5. M4_CPPI_DRAWDOWN
  6. M5_HYBRID_CORE_PYRAMID_5P_CPPI
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quantum_edge_core.execution.venue_profile import VenueProfile, build_venue_profile  # noqa: E402
from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore  # noqa: E402
from quantum_edge_core.orchestrator.trade_management import (  # noqa: E402
    HYBRID_MODEL_ID,
    PairBudgetEnvelope,
    TacticCode,
    compute_core_position_plan,
    compute_cppi_multiplier,
    evaluate_limit_order_lifecycle,
    evaluate_orthogonal_pillars,
    evaluate_pyramid_add,
    evaluate_stepped_profit_protection,
)

PROFILE_IDS: tuple[str, ...] = (
    "M0_CURRENT_FIXED_20VST",
    "M1_VOLATILITY_TARGET",
    "M2_FRACTIONAL_KELLY",
    "M3_CORE_PYRAMIDING",
    "M4_CPPI_DRAWDOWN",
    "M5_HYBRID_CORE_PYRAMID_5P_CPPI",
)

VENUE_IDS: tuple[str, ...] = ("BINGX_MAINNET", "BINGX_VST")


@dataclass(frozen=True, slots=True)
class CausalCandidateSignal:
    """One causal entry candidate derived strictly from closed bars prior to `t0_ms`."""

    signal_id: str
    t0_ms: int
    symbol: str
    side: Literal["LONG", "SHORT"]
    tactic: TacticCode
    ref_price: float
    limit_entry_price: float
    requested_sl_price: float
    expanded_sl_price: float
    tp_price: float
    atr_15m_bps: float
    atr_ratio: float
    adx_15m: float
    htf_1d_di_diff: float
    htf_4h_di_diff: float
    btc_4h_regime: str
    btc_4h_ret_bps: float
    l2_imbalance: float
    cvd_delta: float
    wall_support: bool
    oi_delta_pct: float
    liq_magnet_aligned: bool
    funding_rate_bps: float
    hmm_up_prob: float
    hmm_down_prob: float
    hmm_range_prob: float
    est_p_win: float
    raw_edge_bps: float


def _ema(arr: np.ndarray, span: int) -> float:
    if len(arr) == 0:
        return 0.0
    alpha = 2.0 / (span + 1.0)
    val = float(arr[0])
    for x in arr[1:]:
        val = alpha * float(x) + (1.0 - alpha) * val
    return val


def _adx_and_di(df: pd.DataFrame, period: int = 14) -> tuple[float, float]:
    if len(df) < period + 2:
        return 20.0, 0.0
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    up_move = high[1:] - high[:-1]
    dn_move = low[:-1] - low[1:]
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    tr = np.maximum.reduce(
        [
            high[1:] - low[1:],
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ]
    )
    win = min(len(tr), period * 2)
    tr_sum = float(np.sum(tr[-win:]))
    if tr_sum <= 1e-12:
        return 18.0, 0.0
    plus_di = 100.0 * float(np.sum(plus_dm[-win:])) / tr_sum
    minus_di = 100.0 * float(np.sum(minus_dm[-win:])) / tr_sum
    denom = max(plus_di + minus_di, 1e-9)
    dx = 100.0 * abs(plus_di - minus_di) / denom
    return round(dx, 2), round(plus_di - minus_di, 2)


def extract_causal_signals(
    store: CausalArenaDatasetStore,
    *,
    symbols: Sequence[str] | None = None,
    scan_step_minutes: int = 60,
    horizon_minutes: int = 240,
    symbol_cooldown_minutes: int = 180,
) -> list[CausalCandidateSignal]:
    """Scan causal closed bars across the archive to emit leak-free trade setups."""
    manifest_syms = [s for s in store.manifest.get("symbols", []) if s != "BTCUSDT"]
    trade_syms = [s.strip().upper() for s in (symbols or manifest_syms) if s.strip()]

    step_ms = max(15, int(scan_step_minutes)) * 60_000
    horizon_ms = max(30, int(horizon_minutes)) * 60_000
    cooldown_ms = max(30, int(symbol_cooldown_minutes)) * 60_000

    start_ms = store.eval_start_ms + 4 * 3_600_000
    end_ms = store.eval_end_ms - horizon_ms
    if end_ms <= start_ms:
        start_ms = store.eval_start_ms
        end_ms = max(start_ms + step_ms, store.eval_end_ms - 30 * 60_000)

    last_signal_ts: dict[str, int] = {}
    signals: list[CausalCandidateSignal] = []
    seq = 0

    for t0_ms in range(start_ms, end_ms + 1, step_ms):
        btc_ldr = store._btc_leader(t0_ms)
        btc_reg = str(btc_ldr.get("btc_4h_regime") or "RANGE")
        btc_4h_bps = float(btc_ldr.get("chg_4h_bps") or 0.0)

        for sym in trade_syms:
            if t0_ms - last_signal_ts.get(sym, -10**15) < cooldown_ms:
                continue
            df_1m = store.slice_closed_bars(sym, "1m", t0_ms, limit=90)
            df_15m = store.slice_closed_bars(sym, "15m", t0_ms, limit=120)
            df_1h = store.slice_closed_bars(sym, "1h", t0_ms, limit=60)
            df_4h = store.slice_closed_bars(sym, "4h", t0_ms, limit=40)
            df_1d = store.slice_closed_bars(sym, "1d", t0_ms, limit=25)
            if len(df_1m) < 30 or len(df_15m) < 25 or len(df_4h) < 6:
                continue

            ref_px = float(df_1m["close"].iloc[-1])
            if ref_px <= 0.0:
                continue

            atr_ser = store._atr(df_15m)
            atr_bps = float(atr_ser.iloc[-1]) if len(atr_ser) else 45.0
            atr_med = float(atr_ser.tail(96).median()) if len(atr_ser) else max(atr_bps, 1.0)
            atr_ratio = round(atr_bps / max(atr_med, 1.0), 4)
            adx_15m, di_15m = _adx_and_di(df_15m)
            _, di_4h = _adx_and_di(df_4h)
            _, di_1d = _adx_and_di(df_1d) if len(df_1d) >= 16 else (20.0, di_4h)

            c15 = df_15m["close"].to_numpy(dtype=float)
            ema20 = _ema(c15[-40:], 20)
            ema50 = _ema(c15[-60:], 50)
            trend_bps = (ema20 - ema50) / max(ema50, 1e-9) * 10_000.0

            # 1m CLV orderflow proxy
            m_tail = df_1m.tail(30)
            w = (m_tail["high"] - m_tail["low"]).to_numpy(dtype=float)
            clv = np.where(
                w > 1e-12,
                (2.0 * m_tail["close"].to_numpy(dtype=float) - m_tail["high"].to_numpy(dtype=float) - m_tail["low"].to_numpy(dtype=float))
                / np.where(w > 1e-12, w, 1.0),
                0.0,
            )
            vols = m_tail["volume"].to_numpy(dtype=float)
            cvd = float(np.sum(vols * clv))
            imb = float(cvd / max(float(np.sum(vols)), 1e-9))
            vol_ratio = float(np.mean(vols[-5:]) / max(float(np.mean(vols)), 1e-9))
            wall_sup = bool(vol_ratio >= 1.18)

            # Determine candidate side & tactic causally
            ret_1h_bps = (
                (float(df_1h["close"].iloc[-1]) / float(df_1h["close"].iloc[-2]) - 1.0) * 10_000.0
                if len(df_1h) >= 2
                else 0.0
            )
            if abs(trend_bps) < 14.0 and adx_15m < 19.0 and abs(imb) < 0.06:
                continue

            if trend_bps >= 14.0 or (di_15m > 6.0 and imb > 0.04):
                side: Literal["LONG", "SHORT"] = "LONG"
            elif trend_bps <= -14.0 or (di_15m < -6.0 and imb < -0.04):
                side = "SHORT"
            else:
                continue

            dir_sign = 1.0 if side == "LONG" else -1.0
            if adx_15m >= 24.0 and ret_1h_bps * dir_sign >= 25.0 and atr_ratio >= 0.95:
                tactic: TacticCode = "T2_BREAKOUT_INTERCEPT"
            elif adx_15m < 21.0 and abs(btc_4h_bps) < 75.0:
                tactic = "T3_RANGE_SWEEP"
            else:
                tactic = "T1_TREND_PULLBACK"

            # Causal regime probabilities proxy
            if side == "LONG":
                hmm_up = min(0.82, max(0.22, 0.45 + 0.004 * trend_bps + 0.002 * di_4h))
                hmm_dn = min(0.65, max(0.08, 0.30 - 0.003 * trend_bps))
            else:
                hmm_dn = min(0.82, max(0.22, 0.45 - 0.004 * trend_bps - 0.002 * di_4h))
                hmm_up = min(0.65, max(0.08, 0.30 + 0.003 * trend_bps))
            hmm_rng = max(0.08, 1.0 - min(0.92, hmm_up + hmm_dn))
            norm_s = hmm_up + hmm_dn + hmm_rng
            hmm_up, hmm_dn, hmm_rng = hmm_up / norm_s, hmm_dn / norm_s, hmm_rng / norm_s

            # Funding & liquidity magnet proxy
            fund_evs = store.slice_funding_events(sym, t0_ms - 12 * 3_600_000, t0_ms)
            fund_bps = round(float(fund_evs[-1][1]) * 10_000.0, 4) if fund_evs else 0.0

            hi_4h = float(df_4h["high"].tail(6).max())
            lo_4h = float(df_4h["low"].tail(6).min())
            dist_hi_bps = (hi_4h - ref_px) / ref_px * 10_000.0
            dist_lo_bps = (ref_px - lo_4h) / ref_px * 10_000.0
            liq_aligned = (
                (20.0 <= dist_hi_bps <= 220.0)
                if side == "LONG"
                else (20.0 <= dist_lo_bps <= 220.0)
            )
            oi_delta_proxy = round(max(0.0, (vol_ratio - 0.95) * 1.5), 4)

            # Planned SL, expanded SL (for M0 baseline), limit entry & TP
            sl_bps = float(np.clip(max(atr_bps * 1.05, 38.0), 38.0, 108.0))
            exp_sl_bps = float(np.clip(sl_bps * 2.15, 95.0, 220.0))
            pullback_bps = (
                max(8.0, atr_bps * 0.24)
                if tactic != "T2_BREAKOUT_INTERCEPT"
                else max(6.0, atr_bps * 0.18)
            )
            tp_bps = round(sl_bps * (2.55 if tactic != "T3_RANGE_SWEEP" else 1.95), 4)

            if side == "LONG":
                lim_entry = round(ref_px * (1.0 - pullback_bps / 10_000.0), 8)
                req_sl = round(lim_entry * (1.0 - sl_bps / 10_000.0), 8)
                exp_sl = round(lim_entry * (1.0 - exp_sl_bps / 10_000.0), 8)
                tp_px = round(lim_entry * (1.0 + tp_bps / 10_000.0), 8)
            else:
                lim_entry = round(ref_px * (1.0 + pullback_bps / 10_000.0), 8)
                req_sl = round(lim_entry * (1.0 + sl_bps / 10_000.0), 8)
                exp_sl = round(lim_entry * (1.0 + exp_sl_bps / 10_000.0), 8)
                tp_px = round(lim_entry * (1.0 - tp_bps / 10_000.0), 8)

            htf_align_bonus = (
                0.05
                if (
                    (side == "LONG" and di_4h >= 0 and btc_reg != "DOWN")
                    or (side == "SHORT" and di_4h <= 0 and btc_reg != "UP")
                )
                else -0.04
            )
            of_bonus = 0.04 if (imb * dir_sign >= 0.05) else -0.02
            est_p_win = float(np.clip(0.46 + htf_align_bonus + of_bonus, 0.36, 0.62))
            raw_edge_bps = round(est_p_win * tp_bps - (1.0 - est_p_win) * sl_bps, 4)

            seq += 1
            last_signal_ts[sym] = t0_ms
            signals.append(
                CausalCandidateSignal(
                    signal_id=f"sig-{seq:04d}-{sym}-{t0_ms}",
                    t0_ms=t0_ms,
                    symbol=sym,
                    side=side,
                    tactic=tactic,
                    ref_price=ref_px,
                    limit_entry_price=lim_entry,
                    requested_sl_price=req_sl,
                    expanded_sl_price=exp_sl,
                    tp_price=tp_px,
                    atr_15m_bps=round(atr_bps, 4),
                    atr_ratio=atr_ratio,
                    adx_15m=adx_15m,
                    htf_1d_di_diff=di_1d,
                    htf_4h_di_diff=di_4h,
                    btc_4h_regime=btc_reg,
                    btc_4h_ret_bps=round(btc_4h_bps, 2),
                    l2_imbalance=round(imb, 6),
                    cvd_delta=round(cvd, 4),
                    wall_support=wall_sup,
                    oi_delta_pct=oi_delta_proxy,
                    liq_magnet_aligned=liq_aligned,
                    funding_rate_bps=fund_bps,
                    hmm_up_prob=round(hmm_up, 4),
                    hmm_down_prob=round(hmm_dn, 4),
                    hmm_range_prob=round(hmm_rng, 4),
                    est_p_win=round(est_p_win, 4),
                    raw_edge_bps=raw_edge_bps,
                )
            )
    return signals


def load_replay_event_signals(
    events_path: Path,
    store: CausalArenaDatasetStore,
) -> list[CausalCandidateSignal]:
    """Extract recorded OPEN_LONG / OPEN_SHORT signals from `events.jsonl` inside archive range."""
    if not events_path.is_file():
        return []
    out: list[CausalCandidateSignal] = []
    idx = 0
    for raw_line in events_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        cyc = rec.get("cycle") if isinstance(rec.get("cycle"), dict) else rec
        action = str(cyc.get("action") or "").upper()
        if action not in ("OPEN_LONG", "OPEN_SHORT"):
            continue
        sym = str(cyc.get("symbol") or "").upper()
        if sym not in store.manifest.get("symbols", []) or sym == "BTCUSDT":
            continue
        ts_str = str(rec.get("ts_utc") or "")
        try:
            t0_ms = int(datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp() * 1000)
        except Exception:
            t0_ms = store.eval_start_ms + 3_600_000
        t0_ms = int(np.clip(t0_ms, store.eval_start_ms + 3_600_000, store.eval_end_ms - 3_600_000))
        entry = float(cyc.get("entry_price") or 0.0)
        sl = float(cyc.get("sl_price") or 0.0)
        tp = float(cyc.get("tp_price") or 0.0)
        if entry <= 0 or sl <= 0 or tp <= 0:
            continue
        side: Literal["LONG", "SHORT"] = "LONG" if action == "OPEN_LONG" else "SHORT"
        idx += 1
        out.append(
            CausalCandidateSignal(
                signal_id=f"replay-{idx:04d}-{sym}",
                t0_ms=t0_ms,
                symbol=sym,
                side=side,
                tactic="T1_TREND_PULLBACK",
                ref_price=entry,
                limit_entry_price=entry,
                requested_sl_price=sl,
                expanded_sl_price=sl,
                tp_price=tp,
                atr_15m_bps=60.0,
                atr_ratio=1.0,
                adx_15m=22.0,
                htf_1d_di_diff=10.0 if side == "LONG" else -10.0,
                htf_4h_di_diff=10.0 if side == "LONG" else -10.0,
                btc_4h_regime="UP" if side == "LONG" else "DOWN",
                btc_4h_ret_bps=40.0 if side == "LONG" else -40.0,
                l2_imbalance=0.10 if side == "LONG" else -0.10,
                cvd_delta=100.0 if side == "LONG" else -100.0,
                wall_support=True,
                oi_delta_pct=0.5,
                liq_magnet_aligned=True,
                funding_rate_bps=0.5,
                hmm_up_prob=0.60 if side == "LONG" else 0.20,
                hmm_down_prob=0.20 if side == "LONG" else 0.60,
                hmm_range_prob=0.20,
                est_p_win=0.53,
                raw_edge_bps=30.0,
            )
        )
    return out


def simulate_profile_on_venue(
    *,
    profile_id: str,
    venue: VenueProfile,
    store: CausalArenaDatasetStore,
    signals: Sequence[CausalCandidateSignal],
    envelope: PairBudgetEnvelope = PairBudgetEnvelope(),
    horizon_minutes: int = 240,
) -> dict[str, Any]:
    """Run deterministic 1m bar execution simulation for one profile + one venue."""
    symbols = sorted({s.symbol for s in signals}) or [
        s for s in store.manifest.get("symbols", []) if s != "BTCUSDT"
    ]
    total_initial_budget = float(len(symbols)) * float(envelope.pair_budget_vst)
    pair_equity: dict[str, float] = {sym: float(envelope.pair_budget_vst) for sym in symbols}
    pair_peak: dict[str, float] = {sym: float(envelope.pair_budget_vst) for sym in symbols}
    pair_busy_until_ms: dict[str, int] = {sym: 0 for sym in symbols}

    equity_curve: list[float] = [total_initial_budget]
    peak_total_equity = total_initial_budget
    max_dd_pct = 0.0

    attempted_orders = 0
    filled_trades = 0
    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0
    margin_samples: list[float] = []
    liquidations_count = 0
    buffer_breaches_count = 0
    breached_pairs: set[str] = set()
    pyramids_executed = 0
    runaway_market_intercepts = 0

    for sig in signals:
        sym = sig.symbol
        if sig.t0_ms < pair_busy_until_ms.get(sym, 0):
            continue

        spec = venue.get_spec(sym)
        spread_bps = float(spec.typical_spread_bps)
        taker_bps = float(venue.taker_fee_bps)
        maker_bps = float(venue.maker_fee_bps)
        rt_taker_cost_bps = 2.0 * taker_bps + spread_bps
        maker_in_taker_out_bps = maker_bps + taker_bps + 0.5 * spread_bps

        req_sl_bps = abs(sig.limit_entry_price - sig.requested_sl_price) / sig.limit_entry_price * 10_000.0
        exp_sl_bps = abs(sig.limit_entry_price - sig.expanded_sl_price) / sig.limit_entry_price * 10_000.0
        tp_bps = abs(sig.tp_price - sig.limit_entry_price) / sig.limit_entry_price * 10_000.0
        net_rr = (tp_bps - maker_in_taker_out_bps) / max(req_sl_bps + maker_in_taker_out_bps, 1e-6)
        ev_net_bps = sig.est_p_win * (tp_bps - maker_in_taker_out_bps) - (1.0 - sig.est_p_win) * (
            req_sl_bps + maker_in_taker_out_bps
        )

        pillars = evaluate_orthogonal_pillars(
            side=sig.side,
            tactic=sig.tactic,
            htf_1d_di_diff=sig.htf_1d_di_diff,
            htf_4h_di_diff=sig.htf_4h_di_diff,
            btc_4h_regime=sig.btc_4h_regime,
            btc_4h_ret_bps=sig.btc_4h_ret_bps,
            l2_imbalance=sig.l2_imbalance,
            cvd_delta=sig.cvd_delta,
            wall_support=sig.wall_support,
            oi_delta_pct=sig.oi_delta_pct,
            liq_magnet_aligned=sig.liq_magnet_aligned,
            funding_rate_bps=sig.funding_rate_bps,
            ev_net_bps=ev_net_bps,
            net_r_multiple=net_rr,
            gross_rr=tp_bps / max(req_sl_bps, 1e-6),
            spread_covered=(tp_bps > rt_taker_cost_bps * 1.35),
            atr_ratio=sig.atr_ratio,
            hmm_up_prob=sig.hmm_up_prob,
            hmm_down_prob=sig.hmm_down_prob,
            hmm_range_prob=sig.hmm_range_prob,
            adx_15m=sig.adx_15m,
        )
        cppi = compute_cppi_multiplier(
            envelope=envelope,
            current_pair_equity_vst=pair_equity[sym],
            peak_pair_equity_vst=pair_peak[sym],
        )

        # Profile-specific admission & sizing
        use_Sl_px = sig.requested_sl_price
        leverage = min(50, int(spec.max_leverage))
        limit_ttl_min = 20
        allow_pyramid = False
        allow_stepped_tp = False
        allow_runaway_intercept = False

        if profile_id == "M0_CURRENT_FIXED_20VST":
            # Baseline takes any >=2/5 setup, sizes 1R=20 VST from EXPANDED SL, 50x, 6-min limit TTL
            if pillars.score < 2:
                continue
            use_Sl_px = sig.expanded_sl_price
            stop_frac = max(exp_sl_bps / 10_000.0, 1e-4)
            notional = min(float(envelope.max_notional_vst), 20.0 / stop_frac, 400.0 * leverage)
            margin_vst = notional / leverage
            limit_ttl_min = 6

        elif profile_id == "M1_VOLATILITY_TARGET":
            if pillars.score < 3 or net_rr < 1.0:
                continue
            full_cppi = compute_cppi_multiplier(envelope=envelope, drawdown_pct=0.0)
            plan = compute_core_position_plan(
                symbol=sym,
                side=sig.side,
                entry_price=sig.limit_entry_price,
                requested_sl_price=sig.requested_sl_price,
                tp_price=sig.tp_price,
                pillars=pillars,
                cppi=full_cppi,
                envelope=envelope,
                venue_profile=venue,
                atr_15m_bps=sig.atr_15m_bps,
            )
            if not plan.approved:
                continue
            notional, margin_vst, leverage = plan.notional_vst, plan.margin_vst, plan.leverage
            limit_ttl_min = 25

        elif profile_id == "M2_FRACTIONAL_KELLY":
            if pillars.score < 3 or net_rr <= 0.5:
                continue
            f_star = sig.est_p_win - (1.0 - sig.est_p_win) / max(net_rr, 1e-4)
            q_kelly = 0.25 * max(0.0, f_star)
            if q_kelly <= 0.002:
                continue
            risk_vst = min(45.0, float(pair_equity[sym]) * min(0.045, q_kelly))
            stop_frac = max((req_sl_bps + maker_in_taker_out_bps) / 10_000.0, 1e-4)
            leverage = 25 if req_sl_bps > 95.0 else min(50, int(spec.max_leverage))
            notional = min(float(envelope.max_notional_vst), risk_vst / stop_frac, 450.0 * leverage)
            margin_vst = notional / leverage
            if margin_vst < envelope.min_margin_vst:
                continue
            limit_ttl_min = 25

        elif profile_id == "M3_CORE_PYRAMIDING":
            if pillars.score < 3 or net_rr < 1.0:
                continue
            base_margin_pct = 0.40 if pillars.score >= 5 else 0.32
            leverage = 25 if req_sl_bps > 95.0 else min(35, int(spec.max_leverage))
            stop_frac = max((req_sl_bps + maker_in_taker_out_bps) / 10_000.0, 1e-4)
            notional = min(
                float(envelope.pair_budget_vst) * base_margin_pct * leverage,
                (1.15 * envelope.unit_risk_1r_vst) / stop_frac,
                float(envelope.max_notional_vst),
            )
            margin_vst = notional / leverage
            limit_ttl_min = 60
            allow_pyramid = True

        elif profile_id == "M4_CPPI_DRAWDOWN":
            if pillars.score < 3 or net_rr < 1.0 or not cppi.allow_new_entries:
                continue
            # Dynamic risk directly proportional to remaining 20% cushion (10% of remaining cushion per trade)
            dyn_risk_vst = max(4.0, cppi.remaining_cushion_vst * 0.10 * cppi.multiplier)
            leverage = 25 if req_sl_bps > 95.0 else min(50, int(spec.max_leverage))
            stop_frac = max((req_sl_bps + maker_in_taker_out_bps) / 10_000.0, 1e-4)
            max_m = float(envelope.core_margin_cap_vst) * cppi.multiplier
            notional = min(dyn_risk_vst / stop_frac, max_m * leverage, float(envelope.max_notional_vst))
            margin_vst = notional / leverage
            if margin_vst < envelope.min_margin_vst:
                continue
            limit_ttl_min = 25

        elif profile_id == "M5_HYBRID_CORE_PYRAMID_5P_CPPI":
            plan = compute_core_position_plan(
                symbol=sym,
                side=sig.side,
                entry_price=sig.limit_entry_price,
                requested_sl_price=sig.requested_sl_price,
                tp_price=sig.tp_price,
                pillars=pillars,
                cppi=cppi,
                envelope=envelope,
                venue_profile=venue,
                atr_15m_bps=sig.atr_15m_bps,
            )
            if not plan.approved:
                continue
            # Scale base sizing dynamically with CPPI remaining cushion ratio for smooth drawdown control
            cushion_scale = min(1.15, max(0.35, cppi.remaining_cushion_vst / max(envelope.pnl_buffer_vst, 1.0)))
            notional = round(plan.notional_vst * cushion_scale, 4)
            leverage = plan.leverage
            margin_vst = round(notional / leverage, 4)
            if margin_vst < envelope.min_margin_vst:
                continue
            limit_ttl_min = 45
            allow_pyramid = pillars.conviction_tier == "TIER_A" and sig.tactic in (
                "T1_TREND_PULLBACK",
                "T2_BREAKOUT_INTERCEPT",
            )
            allow_stepped_tp = True
            allow_runaway_intercept = True
        else:
            raise ValueError(f"Unknown management profile: {profile_id}")

        future = store.slice_future_1m_bars(sym, sig.t0_ms, horizon_minutes=horizon_minutes)
        if len(future) < 5:
            continue

        attempted_orders += 1
        is_long = sig.side == "LONG"

        # Phase 1: Resting LIMIT fill or TTL / Runaway intercept
        filled_bar_idx: int | None = None
        entry_px = sig.limit_entry_price
        entry_is_maker = True

        for b_idx, row in enumerate(future.itertuples(index=False)):
            bar_low = float(row.low)
            bar_high = float(row.high)
            bar_close = float(row.close)
            mark_mid = (
                (float(row.mark_low) + float(row.mark_high)) * 0.5
                if (not math.isnan(float(row.mark_low)) and not math.isnan(float(row.mark_high)))
                else bar_close
            )

            # Did limit order fill on this 1m bar?
            if (is_long and bar_low <= sig.limit_entry_price) or (
                not is_long and bar_high >= sig.limit_entry_price
            ):
                filled_bar_idx = b_idx
                entry_px = sig.limit_entry_price
                entry_is_maker = True
                break

            age_sec = float((b_idx + 1) * 60)
            if allow_runaway_intercept:
                lim_v = evaluate_limit_order_lifecycle(
                    order_id=sig.signal_id,
                    symbol=sym,
                    side=sig.side,
                    limit_price=sig.limit_entry_price,
                    current_mark_price=mark_mid,
                    order_age_sec=age_sec,
                    stale_limit_hard_ttl_sec=float(limit_ttl_min * 60),
                    limit_runaway_bps=45.0,
                )
                if lim_v.status == "LIMIT_RUNAWAY_ESCALATION":
                    # T2_BREAKOUT_INTERCEPT on TIER_A executes CANCEL_AND_MARKET; pullback setups CANCEL_LIMIT
                    if pillars.conviction_tier == "TIER_A" and sig.tactic == "T2_BREAKOUT_INTERCEPT":
                        mkt_px = bar_close * (
                            1.0 + (spread_bps * 0.5) / 10_000.0
                            if is_long
                            else 1.0 - (spread_bps * 0.5) / 10_000.0
                        )
                        rem_tp_bps = (
                            (sig.tp_price - mkt_px) / mkt_px * 10_000.0
                            if is_long
                            else (mkt_px - sig.tp_price) / mkt_px * 10_000.0
                        )
                        chase_sl_bps = req_sl_bps
                        if (rem_tp_bps - rt_taker_cost_bps) >= 1.35 * (chase_sl_bps + rt_taker_cost_bps):
                            filled_bar_idx = b_idx
                            entry_px = mkt_px
                            entry_is_maker = False
                            if is_long:
                                use_Sl_px = round(entry_px * (1.0 - chase_sl_bps / 10_000.0), 8)
                            else:
                                use_Sl_px = round(entry_px * (1.0 + chase_sl_bps / 10_000.0), 8)
                            runaway_market_intercepts += 1
                            break
                    # Otherwise CANCEL_LIMIT cleanly so stale limit never fills on late reversal dump
                    break

            if (b_idx + 1) >= limit_ttl_min:
                break

        if filled_bar_idx is None:
            continue

        filled_trades += 1
        qty = notional / entry_px
        active_margin_peak = margin_vst
        cur_sl = use_Sl_px
        init_sl_for_r = use_Sl_px
        tp_px = sig.tp_price
        be_moved = False
        partial_done = False
        pyramided = False
        realized_pnl = 0.0

        # Entry fee
        in_fee_bps = maker_bps if entry_is_maker else (taker_bps + 0.5 * spread_bps)
        realized_pnl -= notional * (in_fee_bps / 10_000.0)

        liq_px, _, _ = venue.calc_isolated_liquidation(sym, sig.side, entry_px, leverage)
        exit_ts_ms = int(future.iloc[-1]["ts"]) + 60_000
        avg_entry = entry_px

        for row in future.iloc[filled_bar_idx + 1 :].itertuples(index=False):
            b_ts = int(row.ts)
            b_low = float(row.low)
            b_high = float(row.high)
            b_close = float(row.close)
            m_low = float(row.mark_low) if not math.isnan(float(row.mark_low)) else b_low
            m_high = float(row.mark_high) if not math.isnan(float(row.mark_high)) else b_high

            # 1) Check isolated liquidation against mark extreme BEFORE stop loss if liq lies inside SL
            hit_liq = (is_long and m_low <= float(liq_px) and float(liq_px) >= cur_sl) or (
                not is_long and m_high >= float(liq_px) and float(liq_px) <= cur_sl
            )
            if hit_liq:
                liquidations_count += 1
                realized_pnl -= active_margin_peak * 0.95
                qty = 0.0
                exit_ts_ms = b_ts + 60_000
                break

            # 2) Check protective SL hit
            hit_sl = (is_long and b_low <= cur_sl) or (not is_long and b_high >= cur_sl)
            if hit_sl:
                sl_slip_px = cur_sl * (
                    1.0 - (0.5 * spread_bps) / 10_000.0
                    if is_long
                    else 1.0 + (0.5 * spread_bps) / 10_000.0
                )
                gross_leg = (sl_slip_px - avg_entry) * qty * (1.0 if is_long else -1.0)
                out_fee = (qty * sl_slip_px) * (taker_bps / 10_000.0)
                realized_pnl += gross_leg - out_fee
                qty = 0.0
                exit_ts_ms = b_ts + 60_000
                break

            # 3) Check full TP hit (limit maker exit)
            hit_tp = (is_long and b_high >= tp_px) or (not is_long and b_low <= tp_px)
            if hit_tp:
                gross_leg = (tp_px - avg_entry) * qty * (1.0 if is_long else -1.0)
                out_fee = (qty * tp_px) * (maker_bps / 10_000.0)
                realized_pnl += gross_leg - out_fee
                qty = 0.0
                exit_ts_ms = b_ts + 60_000
                break

            # 4) Intra-trade management at bar close
            if allow_stepped_tp:
                stepped = evaluate_stepped_profit_protection(
                    side=sig.side,
                    entry_price=avg_entry,
                    current_mark_price=b_close,
                    initial_sl_price=init_sl_for_r,
                    current_sl_price=cur_sl,
                    current_qty=qty,
                    partial_tp_done=partial_done,
                    partial_tp_trigger_r=1.10,
                    partial_tp_fraction=0.40,
                    lock_sl_at_partial_r=0.30,
                    trail_trigger_r=1.65,
                    trail_offset_r=0.85,
                )
                if stepped.action == "PARTIAL_TP_AND_LOCK_SL" and stepped.close_qty > 0:
                    c_qty = min(qty * 0.5, stepped.close_qty)
                    gross_part = (b_close - avg_entry) * c_qty * (1.0 if is_long else -1.0)
                    part_fee = (c_qty * b_close) * ((maker_bps) / 10_000.0)
                    realized_pnl += gross_part - part_fee
                    qty -= c_qty
                    partial_done = True
                    if stepped.new_sl_price is not None:
                        cur_sl = stepped.new_sl_price
                        be_moved = True
                elif stepped.action == "MOVE_SL_ONLY" and stepped.new_sl_price is not None:
                    cur_sl = stepped.new_sl_price
                    be_moved = True
            else:
                # Standard Breakeven SL (+0.50% -> +0.20%)
                fav_pct = (
                    (b_close - avg_entry) / avg_entry * 100.0
                    if is_long
                    else (avg_entry - b_close) / avg_entry * 100.0
                )
                if not be_moved and fav_pct >= 0.50:
                    cand_be = (
                        avg_entry * 1.0020 if is_long else avg_entry * 0.9980
                    )
                    if (is_long and cand_be > cur_sl and cand_be < b_close) or (
                        not is_long and cand_be < cur_sl and cand_be > b_close
                    ):
                        cur_sl = cand_be
                        be_moved = True

            # 5) Profit-Funded Pyramiding (M3 & M5)
            if allow_pyramid and not pyramided and qty > 0:
                # Ensure SL locked at >= +0.25R if unrealized >= +0.85R for M3 (M5 already locks +0.30R at +0.70R)
                r_dist_now = max(abs(avg_entry - init_sl_for_r), 1e-9)
                fav_r_now = ((b_close - avg_entry) if is_long else (avg_entry - b_close)) / r_dist_now
                if not allow_stepped_tp and fav_r_now >= 0.85:
                    lock_025 = (
                        avg_entry + 0.28 * r_dist_now if is_long else avg_entry - 0.28 * r_dist_now
                    )
                    if (is_long and lock_025 > cur_sl and lock_025 < b_close) or (
                        not is_long and lock_025 < cur_sl and lock_025 > b_close
                    ):
                        cur_sl = lock_025
                pyr_pillars = (
                    pillars
                    if profile_id == "M5_HYBRID_CORE_PYRAMID_5P_CPPI"
                    else evaluate_orthogonal_pillars(
                        side=sig.side,
                        tactic="T1_TREND_PULLBACK",
                        htf_aligned_override=True,
                        orderflow_override=True,
                        crowd_override=True,
                        ev_math_override=True,
                        vol_regime_override=True,
                    )
                )
                pyr_cppi = (
                    cppi
                    if profile_id == "M5_HYBRID_CORE_PYRAMID_5P_CPPI"
                    else compute_cppi_multiplier(envelope=envelope, drawdown_pct=0.0)
                )
                pyr_plan = evaluate_pyramid_add(
                    symbol=sym,
                    side=sig.side,
                    base_entry_price=avg_entry,
                    base_initial_sl_price=init_sl_for_r,
                    base_current_sl_price=cur_sl,
                    base_qty=qty,
                    base_margin_vst=active_margin_peak,
                    current_mark_price=b_close,
                    add_sl_price=cur_sl,
                    pillars=pyr_pillars,
                    cppi=pyr_cppi,
                    envelope=envelope,
                    venue_profile=venue,
                    preferred_leverage=min(25, leverage),
                )
                if pyr_plan.approved and pyr_plan.add_qty > 0:
                    add_q = pyr_plan.add_qty
                    add_px = b_close
                    add_fee = (add_q * add_px) * ((taker_bps + 0.5 * spread_bps) / 10_000.0)
                    realized_pnl -= add_fee
                    avg_entry = (avg_entry * qty + add_px * add_q) / (qty + add_q)
                    qty += add_q
                    active_margin_peak = pyr_plan.combined_margin_vst
                    liq_px, _, _ = venue.calc_isolated_liquidation(
                        sym, sig.side, avg_entry, min(leverage, pyr_plan.add_leverage)
                    )
                    pyramided = True
                    pyramids_executed += 1

        # Horizon expiry close if still open
        if qty > 0:
            last_close = float(future.iloc[-1]["close"])
            gross_end = (last_close - avg_entry) * qty * (1.0 if is_long else -1.0)
            end_fee = (qty * last_close) * ((taker_bps + 0.5 * spread_bps) / 10_000.0)
            realized_pnl += gross_end - end_fee
            qty = 0.0

        # Apply funding cashflows over [t0_ms, exit_ts_ms]
        for _fts, frate in store.slice_funding_events(sym, sig.t0_ms, exit_ts_ms):
            # Positive funding rate: LONG pays, SHORT receives
            signed_fund = -frate if is_long else frate
            realized_pnl += notional * signed_fund

        margin_samples.append(active_margin_peak)
        pair_Busy_pad = 15 * 60_000
        pair_busy_until_ms[sym] = exit_ts_ms + pair_Busy_pad

        pair_equity[sym] = round(pair_equity[sym] + realized_pnl, 6)
        pair_peak[sym] = max(pair_peak[sym], pair_equity[sym])

        # Check 20% pair drawdown buffer breach
        pair_dd_from_peak_pct = (pair_peak[sym] - pair_equity[sym]) / max(pair_peak[sym], 1e-6) * 100.0
        if pair_dd_from_peak_pct > float(envelope.pnl_buffer_pct) * 100.0 and sym not in breached_pairs:
            buffer_breaches_count += 1
            breached_pairs.add(sym)

        if realized_pnl > 0.0:
            wins += 1
            gross_profit += realized_pnl
        else:
            losses += 1
            gross_loss += abs(realized_pnl)

        cur_total_eq = sum(pair_equity.values())
        equity_curve.append(cur_total_eq)
        peak_total_equity = max(peak_total_equity, cur_total_eq)
        dd_now = (peak_total_equity - cur_total_eq) / max(peak_total_equity, 1e-6) * 100.0
        max_dd_pct = max(max_dd_pct, dd_now)

    net_pnl = round(sum(pair_equity.values()) - total_initial_budget, 2)
    ret_pct = round(net_pnl / max(total_initial_budget, 1e-6) * 100.0, 3)
    max_dd_rounded = round(max_dd_pct, 3)
    calmar = round(ret_pct / max(max_dd_rounded, 0.15), 3)
    pf = round(gross_profit / max(gross_loss, 1e-6), 3) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    win_rate_pct = round((wins / filled_trades * 100.0) if filled_trades > 0 else 0.0, 2)
    avg_margin_vst = round(float(np.mean(margin_samples)) if margin_samples else 0.0, 2)
    avg_margin_pct = round(avg_margin_vst / float(envelope.pair_budget_vst) * 100.0, 2)
    fill_rate_pct = round((filled_trades / attempted_orders * 100.0) if attempted_orders > 0 else 0.0, 2)
    total_breaches = int(liquidations_count + buffer_breaches_count)

    # Risk-adjusted ranking score penalizing liquidations/buffer breaches heavily
    composite_score = round(
        ret_pct * 12.0 + calmar * 6.0 + min(pf, 5.0) * 8.0 - max_dd_rounded * 5.0 - total_breaches * 50.0,
        3,
    )

    return {
        "profile_id": profile_id,
        "venue_id": venue.venue_id,
        "initial_capital_vst": round(total_initial_budget, 2),
        "final_capital_vst": round(sum(pair_equity.values()), 2),
        "net_pnl_vst": net_pnl,
        "return_pct": ret_pct,
        "max_dd_pct": max_dd_rounded,
        "calmar": calmar,
        "profit_factor": pf,
        "win_rate_pct": win_rate_pct,
        "avg_margin_used_vst": avg_margin_vst,
        "avg_margin_used_pct": avg_margin_pct,
        "attempted_orders": attempted_orders,
        "filled_trades": filled_trades,
        "fill_rate_pct": fill_rate_pct,
        "liquidations_count": liquidations_count,
        "buffer_breaches_count": buffer_breaches_count,
        "liquidation_or_buffer_breaches": total_breaches,
        "pyramids_executed": pyramids_executed,
        "runaway_market_intercepts": runaway_market_intercepts,
        "composite_score": composite_score,
    }


def render_leaderboard_markdown(report: dict[str, Any]) -> str:
    """Render comparative Markdown leaderboard across BINGX_MAINNET and BINGX_VST."""
    lines: list[str] = [
        "# QuantumEdge Deterministic Trade Management Arena Leaderboard",
        "",
        f"- **Generated UTC:** `{report['generated_utc']}`",
        f"- **Dataset:** `{report['source_dataset_dir']}` (`sha256={str(report['dataset_sha256'])[:16]}...`)",
        f"- **Signals Evaluated:** `{report['signals_count']}` causal setups across `{','.join(report['symbols'])}` (`0` LLM calls)",
        f"- **Pair Budget Envelope:** `{report['pair_budget_vst']} VST` (`40% Core / 40% Pyramid / 20% Buffer`)",
        f"- **Overall Hybrid Model ID:** `{HYBRID_MODEL_ID}`",
        "",
    ]

    for venue_id in VENUE_IDS:
        v_block = report["venues"][venue_id]
        winner_id = v_block["winner_profile_id"]
        lines.extend(
            [
                f"## Venue: `{venue_id}` (Winner: **`{winner_id}`**)",
                "",
                "| Profile | Net PnL | Return % | Max DD % | Calmar | Profit Factor | Win Rate | Avg Margin Used | Fill Rate | Liq/Buffer Breaches | Winner |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for row in v_block["results"]:
            is_win = "WINNER" if row["profile_id"] == winner_id else "-"
            lines.append(
                f"| `{row['profile_id']}` "
                f"| `{row['net_pnl_vst']:+.2f}` "
                f"| `{row['return_pct']:+.2f}%` "
                f"| `{row['max_dd_pct']:.2f}%` "
                f"| `{row['calmar']:.2f}` "
                f"| `{row['profit_factor']:.2f}` "
                f"| `{row['win_rate_pct']:.1f}%` "
                f"| `{row['avg_margin_used_vst']:.1f} ({row['avg_margin_used_pct']:.1f}%)` "
                f"| `{row['fill_rate_pct']:.1f}% ({row['filled_trades']}/{row['attempted_orders']})` "
                f"| `{row['liquidation_or_buffer_breaches']}` "
                f"| **{is_win}** |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_management_arena(
    *,
    source_dataset_dir: Path | str,
    out_dir: Path | str,
    replay_events_path: Path | str | None = None,
    symbols: Sequence[str] | None = None,
    pair_budget_vst: float = 1000.0,
    scan_step_minutes: int = 60,
    horizon_minutes: int = 240,
) -> dict[str, Any]:
    """Run all 6 management profiles on BINGX_MAINNET and BINGX_VST and write artifacts."""
    if os.environ.get("REAL_TRADING", "false").lower() != "false":
        raise RuntimeError("REAL_TRADING must be strictly false in Management Arena")

    store = CausalArenaDatasetStore(source_dataset_dir)
    signals = extract_causal_signals(
        store,
        symbols=symbols,
        scan_step_minutes=scan_step_minutes,
        horizon_minutes=horizon_minutes,
    )
    replay_used = False
    if replay_events_path is not None:
        rep_signals = load_replay_event_signals(Path(replay_events_path), store)
        if rep_signals:
            signals = [*signals, *rep_signals]
            replay_used = True

    signals = sorted(signals, key=lambda s: (s.t0_ms, s.symbol))
    envelope = PairBudgetEnvelope(pair_budget_vst=float(pair_budget_vst))
    eval_symbols = sorted({s.symbol for s in signals}) or [
        s for s in store.manifest.get("symbols", []) if s != "BTCUSDT"
    ]

    venues_out: dict[str, Any] = {}
    for venue_id in VENUE_IDS:
        venue = build_venue_profile(venue_id)
        rows = [
            simulate_profile_on_venue(
                profile_id=prof_id,
                venue=venue,
                store=store,
                signals=signals,
                envelope=envelope,
                horizon_minutes=horizon_minutes,
            )
            for prof_id in PROFILE_IDS
        ]
        ranked = sorted(
            rows,
            key=lambda r: (r["composite_score"], r["net_pnl_vst"], -r["max_dd_pct"]),
            reverse=True,
        )
        winner_id = ranked[0]["profile_id"] if ranked else PROFILE_IDS[-1]
        for r in rows:
            r["is_winner"] = r["profile_id"] == winner_id
        venues_out[venue_id] = {
            "venue_id": venue_id,
            "taker_fee_bps": venue.taker_fee_bps,
            "maker_fee_bps": venue.maker_fee_bps,
            "winner_profile_id": winner_id,
            "results": rows,
        }

    report: dict[str, Any] = {
        "schema": "QE_MANAGEMENT_ARENA_REPORT_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset_dir": str(source_dataset_dir),
        "dataset_sha256": store.dataset_sha256,
        "replay_events_path": str(replay_events_path) if replay_events_path else None,
        "replay_events_included": replay_used,
        "llm_calls": 0,
        "real_trading": False,
        "pair_budget_vst": float(pair_budget_vst),
        "symbols": eval_symbols,
        "signals_count": len(signals),
        "profiles": list(PROFILE_IDS),
        "venues": venues_out,
        "sample_signals": [asdict(s) for s in signals[:10]],
    }

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "management_arena_report.json"
    md_path = target_dir / "management_arena_leaderboard.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_leaderboard_markdown(report), encoding="utf-8")
    report["report_json_path"] = str(json_path)
    report["leaderboard_md_path"] = str(md_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_management_arena",
        description="Deterministic 6-Profile Trade & Margin Management Arena Simulator (0 LLM calls)",
    )
    p.add_argument("--source-dataset-dir", type=Path, default=Path("data/arena_7d_7pairs"))
    p.add_argument("--replay-events", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("reports/management_arena_v1"))
    p.add_argument("--symbols", default=None, help="Optional comma-separated trading symbols")
    p.add_argument("--pair-budget-vst", type=float, default=1000.0)
    p.add_argument("--scan-step-minutes", type=int, default=60)
    p.add_argument("--horizon-minutes", type=int, default=240)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("REAL_TRADING", "false")
    args = build_parser().parse_args(argv)
    syms = (
        [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
        if args.symbols
        else None
    )
    rep = run_management_arena(
        source_dataset_dir=args.source_dataset_dir,
        out_dir=args.out_dir,
        replay_events_path=args.replay_events,
        symbols=syms,
        pair_budget_vst=args.pair_budget_vst,
        scan_step_minutes=args.scan_step_minutes,
        horizon_minutes=args.horizon_minutes,
    )
    print(Path(rep["leaderboard_md_path"]).read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
