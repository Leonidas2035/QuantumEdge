"""Native Local Causal Structural Indicators Engine (Phase 1 — Zero TradingView Dependency).

Implements 6 strictly causal (`0.00e+00` look-ahead) structural & GoTrade-analog modules:
  1. UnmitigatedLiquidityShelves (`compute_unmitigated_shelves`)
  2. CmeWeekendRangeTracker (`compute_weekend_range_fsm`)
  3. AnomalousWick50Levels (`compute_wick50_levels`)
  4. CausalFvgZones (`compute_causal_fvg`)
  5. GlobalSwingChannel (`compute_global_swing_channel`, exhaustion = EXIT_CAUTION_ONLY)
  6. GoTrendRibbonAndOscillator (`compute_gotrend_ribbon_and_osc`, divergences = EXIT_CAUTION_ONLY)

Zero exchange calls, zero `ccxt.bingx`, zero duplicate `*RiskGuard`/`*Executor` classes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
EPOCH_MONDAY_OFFSET_MS = 4 * DAY_MS  # 1970-01-05T00:00:00Z (Monday 00:00 UTC)

WK_STATE_NAMES: dict[int, str] = {
    0: "INACTIVE",
    1: "WEEKEND",
    2: "ARMED",
    3: "SWEPT_HIGH",
    -3: "SWEPT_LOW",
    4: "RECLAIMED_LONG",
    -4: "RECLAIMED_SHORT",
    5: "BREAKOUT_UP",
    -5: "BREAKOUT_DOWN",
}


@dataclass(frozen=True, slots=True)
class StructuralIndicatorParams:
    """Serializable parameter set for all 6 causal structural indicator modules."""

    asset_group: str = "BTC"
    # Module 1: Unmitigated Liquidity Shelves
    shelf_left_bars: int = 6
    shelf_right_bars: int = 5
    shelf_gamma_atr: float = 0.22
    shelf_merge_atr: float = 0.45
    shelf_max_active_side: int = 20
    # Module 2: CME / Calendar Weekend Range FSM
    weekend_mode: Literal["CME", "CALENDAR"] = "CME"
    weekend_track_days: int = 2
    weekend_sweep_min_bps: float = 10.0
    # Module 3: 50% Anomalous Wicks
    wick_atr_mult: float = 1.25
    wick_dom_min: float = 0.42
    wick_max_active: int = 12
    # Module 4: Causal 3-Bar FVG
    fvg_atr_mult: float = 0.35
    fvg_max_active: int = 16
    # Module 5: Global Swing Channel (Go Trade Strategy Analog)
    swing_fast_len: int = 10
    swing_mid_len: int = 26
    swing_atr_len: int = 14
    swing_inner_mult: float = 0.90
    swing_outer_mult: float = 2.40
    # Module 6: GoTrend 8-EMA Ribbon & Bounded Oscillator
    ribbon_flat_mult: float = 0.35
    div_piv_left: int = 4
    div_piv_right: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuralIndicatorParams:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def for_btc_default(cls) -> StructuralIndicatorParams:
        return cls(
            asset_group="BTC",
            shelf_left_bars=6,
            shelf_right_bars=5,
            shelf_merge_atr=0.45,
            wick_atr_mult=1.25,
            fvg_atr_mult=0.35,
            swing_fast_len=10,
            swing_mid_len=26,
            swing_inner_mult=0.90,
            swing_outer_mult=2.40,
            ribbon_flat_mult=0.35,
        )

    @classmethod
    def for_alts_default(cls) -> StructuralIndicatorParams:
        return cls(
            asset_group="ALTS",
            shelf_left_bars=6,
            shelf_right_bars=5,
            shelf_merge_atr=0.50,
            wick_atr_mult=1.30,
            fvg_atr_mult=0.40,
            swing_fast_len=12,
            swing_mid_len=30,
            swing_inner_mult=1.05,
            swing_outer_mult=2.60,
            ribbon_flat_mult=0.40,
        )

    def with_updates(self, **kwargs: Any) -> StructuralIndicatorParams:
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# Strictly Causal Base Series Helpers (0.00e+00 look-ahead, zero .bfill())
# ---------------------------------------------------------------------------


def compute_wilder_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Strictly causal Wilder ATR (cumulative mean during warmup `0..period-1`)."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    p = max(1, int(period))
    warm = min(n, p)
    csum = 0.0
    for i in range(warm):
        csum += float(tr[i])
        out[i] = csum / float(i + 1)
    alpha = 1.0 / float(p)
    for i in range(p, n):
        out[i] = out[i - 1] + alpha * (float(tr[i]) - out[i - 1])
    return out


def compute_ema(values: np.ndarray, period: int) -> np.ndarray:
    """Strictly causal Exponential Moving Average."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (float(max(1, int(period))) + 1.0)
    cur = float(v[0])
    out[0] = cur
    for i in range(1, n):
        cur = cur + alpha * (float(v[i]) - cur)
        out[i] = cur
    return out


def compute_wilder_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly causal Wilder RSI(14) in `[0, 100]`."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= 1:
        return rsi
    p = max(1, int(period))
    alpha = 1.0 / float(p)
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, n):
        d = float(c[i] - c[i - 1])
        g = d if d > 0.0 else 0.0
        ls = -d if d < 0.0 else 0.0
        if i <= p:
            avg_gain = ((avg_gain * (i - 1)) + g) / float(i)
            avg_loss = ((avg_loss * (i - 1)) + ls) / float(i)
        else:
            avg_gain = avg_gain + alpha * (g - avg_gain)
            avg_loss = avg_loss + alpha * (ls - avg_loss)
        tot = avg_gain + avg_loss
        if tot > 1e-12:
            rsi[i] = 100.0 * (avg_gain / tot)
        else:
            rsi[i] = 50.0
    return rsi


def _extract_cols(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "ts" in df.columns:
        ts = df["ts"].to_numpy(dtype=np.int64)
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = (df.index.asi8 // 1_000_000).to_numpy(dtype=np.int64)
    else:
        ts = np.arange(len(df), dtype=np.int64) * HOUR_MS
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64) if "volume" in df.columns else np.ones(len(df), dtype=np.float64)
    return ts, o, h, l, c, v


def _is_confirmed_pivot_high(high: np.ndarray, tp: int, left: int, right: int) -> bool:
    val = float(high[tp])
    for j in range(tp - left, tp):
        if float(high[j]) > val:
            return False
    for j in range(tp + 1, tp + right + 1):
        if float(high[j]) >= val:
            return False
    return True


def _is_confirmed_pivot_low(low: np.ndarray, tp: int, left: int, right: int) -> bool:
    val = float(low[tp])
    for j in range(tp - left, tp):
        if float(low[j]) < val:
            return False
    for j in range(tp + 1, tp + right + 1):
        if float(low[j]) <= val:
            return False
    return True


# ---------------------------------------------------------------------------
# Module 1: Unmitigated Liquidity Shelves
# ---------------------------------------------------------------------------


def compute_unmitigated_shelves(
    df: pd.DataFrame,
    *,
    left_bars: int = 6,
    right_bars: int = 5,
    gamma: float = 0.22,
    merge_atr: float = 0.45,
    max_active_side: int = 20,
    atr_14: np.ndarray | None = None,
    return_active: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Causal swing-liquidity shelves with explicit `right_bars` lag, cluster merge, and post-confirm mitigation."""
    _, _, h, l, c, v = _extract_cols(df)
    n = len(c)
    lb = max(1, int(left_bars))
    rb = max(1, int(right_bars))
    cap = max(1, int(max_active_side))
    atr = atr_14 if atr_14 is not None else compute_wilder_atr(h, l, c, 14)

    near_s_px = np.full(n, np.nan, dtype=np.float64)
    near_s_dist = np.full(n, np.nan, dtype=np.float64)
    near_s_vol = np.zeros(n, dtype=np.float64)
    near_s_tch = np.zeros(n, dtype=np.int32)

    near_l_px = np.full(n, np.nan, dtype=np.float64)
    near_l_dist = np.full(n, np.nan, dtype=np.float64)
    near_l_vol = np.zeros(n, dtype=np.float64)
    near_l_tch = np.zeros(n, dtype=np.int32)

    magnet_asym = np.zeros(n, dtype=np.float64)
    swept_s_now = np.zeros(n, dtype=bool)
    swept_l_now = np.zeros(n, dtype=bool)

    # Each shelf dict: {anchor, thickness, touches, vol_usd, pivot_bar, confirm_bar}
    short_shelves: list[dict[str, Any]] = []
    long_shelves: list[dict[str, Any]] = []

    for t in range(n):
        hi_t = float(h[t])
        lo_t = float(l[t])
        cl_t = float(c[t])

        # 1) Strict post-confirmation mitigation (`t > confirm_bar`)
        if short_shelves:
            kept_s: list[dict[str, Any]] = []
            for sh in short_shelves:
                if t > int(sh["confirm_bar"]) and hi_t >= float(sh["anchor"]):
                    swept_s_now[t] = True
                else:
                    kept_s.append(sh)
            short_shelves = kept_s

        if long_shelves:
            kept_l: list[dict[str, Any]] = []
            for sh in long_shelves:
                if t > int(sh["confirm_bar"]) and lo_t <= float(sh["anchor"]):
                    swept_l_now[t] = True
                else:
                    kept_l.append(sh)
            long_shelves = kept_l

        # 2) Confirm candidate pivot at `tp = t - rb` (NEVER visible before `t`!)
        tp = t - rb
        if tp >= lb:
            atr_tp = max(float(atr[tp]), 1e-12)
            k0 = max(0, tp - 1)
            k1 = min(t, tp + 1)  # tp + 1 <= t since rb >= 1
            est_vol_usd = float(np.sum(c[k0 : k1 + 1] * v[k0 : k1 + 1]))

            if _is_confirmed_pivot_high(h, tp, lb, rb):
                px_h = float(h[tp])
                # Note: ensure none of the right_bars (tp+1..t) already mitigated px_h;
                # _is_confirmed_pivot_high guarantees h[tp+1..t] < px_h strictly!
                merge_tol = float(merge_atr) * atr_tp
                merged = False
                best_idx = -1
                best_d = merge_tol + 1.0
                for idx_s, sh in enumerate(short_shelves):
                    d = abs(float(sh["anchor"]) - px_h)
                    if d <= merge_tol and d < best_d:
                        best_d = d
                        best_idx = idx_s
                if best_idx >= 0:
                    sh = short_shelves[best_idx]
                    sh["anchor"] = max(float(sh["anchor"]), px_h)
                    sh["thickness"] = float(gamma) * atr_tp
                    sh["touches"] = int(sh["touches"]) + 1
                    sh["vol_usd"] = float(sh["vol_usd"]) + est_vol_usd
                    sh["last_confirm_bar"] = t
                    merged = True
                if not merged:
                    short_shelves.append({
                        "side": "SHORT",
                        "anchor": px_h,
                        "thickness": float(gamma) * atr_tp,
                        "touches": 1,
                        "vol_usd": est_vol_usd,
                        "pivot_bar": tp,
                        "confirm_bar": t,
                    })
                    if len(short_shelves) > cap:
                        short_shelves.pop(0)

            if _is_confirmed_pivot_low(l, tp, lb, rb):
                px_l = float(l[tp])
                merge_tol = float(merge_atr) * atr_tp
                merged = False
                best_idx = -1
                best_d = merge_tol + 1.0
                for idx_l, sh in enumerate(long_shelves):
                    d = abs(float(sh["anchor"]) - px_l)
                    if d <= merge_tol and d < best_d:
                        best_d = d
                        best_idx = idx_l
                if best_idx >= 0:
                    sh = long_shelves[best_idx]
                    sh["anchor"] = min(float(sh["anchor"]), px_l)
                    sh["thickness"] = float(gamma) * atr_tp
                    sh["touches"] = int(sh["touches"]) + 1
                    sh["vol_usd"] = float(sh["vol_usd"]) + est_vol_usd
                    sh["last_confirm_bar"] = t
                    merged = True
                if not merged:
                    long_shelves.append({
                        "side": "LONG",
                        "anchor": px_l,
                        "thickness": float(gamma) * atr_tp,
                        "touches": 1,
                        "vol_usd": est_vol_usd,
                        "pivot_bar": tp,
                        "confirm_bar": t,
                    })
                    if len(long_shelves) > cap:
                        long_shelves.pop(0)

        # 3) Nearest active unmitigated shelves above / below close[t]
        if cl_t > 0.0:
            best_s: dict[str, Any] | None = None
            min_ds = float("inf")
            for sh in short_shelves:
                anc = float(sh["anchor"])
                if anc > cl_t:
                    ds = anc - cl_t
                    if ds < min_ds:
                        min_ds = ds
                        best_s = sh
            score_up = 0.0
            if best_s is not None:
                anc = float(best_s["anchor"])
                dbps = (anc - cl_t) / cl_t * 10_000.0
                near_s_px[t] = anc
                near_s_dist[t] = dbps
                near_s_vol[t] = float(best_s["vol_usd"])
                near_s_tch[t] = int(best_s["touches"])
                score_up = math.log1p(max(0.0, near_s_vol[t])) * float(near_s_tch[t]) / max(dbps, 5.0)

            best_l: dict[str, Any] | None = None
            min_dl = float("inf")
            for sh in long_shelves:
                anc = float(sh["anchor"])
                if anc < cl_t:
                    dl = cl_t - anc
                    if dl < min_dl:
                        min_dl = dl
                        best_l = sh
            score_dn = 0.0
            if best_l is not None:
                anc = float(best_l["anchor"])
                dbps = (cl_t - anc) / cl_t * 10_000.0
                near_l_px[t] = anc
                near_l_dist[t] = dbps
                near_l_vol[t] = float(best_l["vol_usd"])
                near_l_tch[t] = int(best_l["touches"])
                score_dn = math.log1p(max(0.0, near_l_vol[t])) * float(near_l_tch[t]) / max(dbps, 5.0)

            tot_sc = score_up + score_dn
            if tot_sc > 1e-12:
                magnet_asym[t] = (score_up - score_dn) / tot_sc

    out = pd.DataFrame(
        {
            "near_short_shelf_px": near_s_px,
            "near_short_dist_bps": near_s_dist,
            "near_short_vol_usd": near_s_vol,
            "near_short_touches": near_s_tch,
            "near_long_shelf_px": near_l_px,
            "near_long_dist_bps": near_l_dist,
            "near_long_vol_usd": near_l_vol,
            "near_long_touches": near_l_tch,
            "shelf_magnet_asym": magnet_asym,
            "swept_short_shelf_now": swept_s_now,
            "swept_long_shelf_now": swept_l_now,
        },
        index=df.index,
    )
    if return_active:
        return out, {"short_shelves": [dict(x) for x in short_shelves], "long_shelves": [dict(x) for x in long_shelves]}
    return out


# ---------------------------------------------------------------------------
# Module 2: CME / Calendar Weekend Range Finite State Machine
# ---------------------------------------------------------------------------


def compute_weekend_range_fsm(
    df: pd.DataFrame,
    *,
    mode: Literal["CME", "CALENDAR"] = "CME",
    track_days: int = 2,
    sweep_min_bps: float = 10.0,
    bar_duration_ms: int | None = None,
) -> pd.DataFrame:
    """Causal UTC weekend range tracker & post-weekend Sweep-Reclaim / 2-Bar-Breakout FSM."""
    ts, _, h, l, c, _ = _extract_cols(df)
    n = len(c)

    wk_hi = np.full(n, np.nan, dtype=np.float64)
    wk_lo = np.full(n, np.nan, dtype=np.float64)
    wk_mid = np.full(n, np.nan, dtype=np.float64)
    wk_width = np.full(n, np.nan, dtype=np.float64)
    wk_state = np.zeros(n, dtype=np.int32)
    wk_reclaim = np.zeros(n, dtype=np.int32)
    wk_breakout = np.zeros(n, dtype=np.int32)

    ws_off = (4 * DAY_MS + 21 * HOUR_MS) if str(mode).upper() == "CME" else (5 * DAY_MS)
    we_off = ws_off + 48 * HOUR_MS
    track_ms = max(1, int(track_days)) * DAY_MS
    sw_rate = float(sweep_min_bps) / 10_000.0

    cur_hi = np.nan
    cur_lo = np.nan
    has_box = False
    active_week_id = -999_999
    state = 0
    up_close_streak = 0
    dn_close_streak = 0
    reclaim_emitted_hi = False
    reclaim_emitted_lo = False
    breakout_emitted = False
    last_dt_ms = int(bar_duration_ms) if bar_duration_ms is not None else HOUR_MS

    for i in range(n):
        t_open = int(ts[i])
        if bar_duration_ms is None and i > 0:
            diff_ms = int(ts[i] - ts[i - 1])
            if 1_000 <= diff_ms <= DAY_MS:
                last_dt_ms = diff_ms
        t_close = t_open + last_dt_ms

        # Anchor week index relative to `ws_off` so each cycle is `[weekend 48h] -> [post 5d]`
        shifted = t_open - (EPOCH_MONDAY_OFFSET_MS + ws_off)
        cycle_week = int(shifted // WEEK_MS)
        rel_open = int(shifted - cycle_week * WEEK_MS)
        in_weekend = 0 <= rel_open < (48 * HOUR_MS) and (rel_open + last_dt_ms) <= (48 * HOUR_MS)
        post_elapsed = (rel_open + last_dt_ms) - (48 * HOUR_MS)

        hi_i = float(h[i])
        lo_i = float(l[i])
        cl_i = float(c[i])

        if in_weekend:
            if cycle_week != active_week_id or state != 1:
                active_week_id = cycle_week
                cur_hi = hi_i
                cur_lo = lo_i
                has_box = True
                state = 1
                up_close_streak = 0
                dn_close_streak = 0
                reclaim_emitted_hi = False
                reclaim_emitted_lo = False
                breakout_emitted = False
            else:
                if hi_i > cur_hi:
                    cur_hi = hi_i
                if lo_i < cur_lo:
                    cur_lo = lo_i
        else:
            if not has_box or cycle_week != active_week_id or post_elapsed > track_ms or post_elapsed < 0:
                state = 0
            else:
                if state == 1:
                    state = 2  # ARMED upon exiting weekend window

                up_trig = cur_hi * (1.0 + sw_rate)
                dn_trig = cur_lo * (1.0 - sw_rate)

                # Consecutive closes outside `[cur_lo, cur_hi]`
                if cl_i > cur_hi:
                    up_close_streak += 1
                    dn_close_streak = 0
                elif cl_i < cur_lo:
                    dn_close_streak += 1
                    up_close_streak = 0
                else:
                    up_close_streak = 0
                    dn_close_streak = 0

                swept_hi_bar = hi_i >= up_trig
                swept_lo_bar = lo_i <= dn_trig

                if up_close_streak >= 2 and not breakout_emitted:
                    state = 5
                    wk_breakout[i] = 1
                    breakout_emitted = True
                elif dn_close_streak >= 2 and not breakout_emitted:
                    state = -5
                    wk_breakout[i] = -1
                    breakout_emitted = True
                elif not breakout_emitted:
                    if state == 2:
                        if swept_hi_bar and not swept_lo_bar:
                            state = 3
                        elif swept_lo_bar and not swept_hi_bar:
                            state = -3
                        elif swept_hi_bar and swept_lo_bar:
                            state = 3 if abs(cl_i - cur_hi) <= abs(cl_i - cur_lo) else -3

                    if state == 3 and (cur_lo <= cl_i <= cur_hi) and not reclaim_emitted_hi:
                        state = -4  # RECLAIMED_SHORT
                        wk_reclaim[i] = -1
                        reclaim_emitted_hi = True
                    elif state == -3 and (cur_lo <= cl_i <= cur_hi) and not reclaim_emitted_lo:
                        state = 4  # RECLAIMED_LONG
                        wk_reclaim[i] = 1
                        reclaim_emitted_lo = True

        wk_state[i] = state
        if has_box and state != 0:
            mid = 0.5 * (cur_hi + cur_lo)
            wk_hi[i] = cur_hi
            wk_lo[i] = cur_lo
            wk_mid[i] = mid
            wk_width[i] = ((cur_hi - cur_lo) / max(mid, 1e-12)) * 10_000.0

    return pd.DataFrame(
        {
            "wk_hi": wk_hi,
            "wk_lo": wk_lo,
            "wk_mid": wk_mid,
            "wk_width_bps": wk_width,
            "wk_state_code": wk_state,
            "wk_reclaim_sig": wk_reclaim,
            "wk_breakout_sig": wk_breakout,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Module 3: 50% Anomalous Wick Levels
# ---------------------------------------------------------------------------


def compute_wick50_levels(
    df: pd.DataFrame,
    *,
    wick_atr_mult: float = 1.25,
    wick_dom_min: float = 0.42,
    max_wicks: int = 12,
    atr_14: np.ndarray | None = None,
    return_active: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Causal 50%-wick levels with post-birth mitigation and FIFO cap."""
    _, o, h, l, c, _ = _extract_cols(df)
    n = len(c)
    atr = atr_14 if atr_14 is not None else compute_wilder_atr(h, l, c, 14)
    cap = max(1, int(max_wicks))

    near_up_px = np.full(n, np.nan, dtype=np.float64)
    near_up_dist = np.full(n, np.nan, dtype=np.float64)
    near_dn_px = np.full(n, np.nan, dtype=np.float64)
    near_dn_dist = np.full(n, np.nan, dtype=np.float64)
    touch_dir = np.zeros(n, dtype=np.int32)

    active: list[dict[str, Any]] = []

    for t in range(n):
        op_t, hi_t, lo_t, cl_t = float(o[t]), float(h[t]), float(l[t]), float(c[t])
        atr_t = max(float(atr[t]), 1e-12)

        # 1) Mitigate existing wicks strictly on `t > birth_bar`
        if active:
            kept: list[dict[str, Any]] = []
            for w in active:
                w_px = float(w["w50_px"])
                if w["kind"] == "UP":
                    if hi_t >= w_px:
                        if cl_t < w_px and touch_dir[t] == 0:
                            touch_dir[t] = -1  # upper wick resistance rejection
                        continue
                else:
                    if lo_t <= w_px:
                        if cl_t > w_px and touch_dir[t] == 0:
                            touch_dir[t] = 1  # lower wick support bounce
                        continue
                kept.append(w)
            active = kept

        # 2) Check anomalous wick birth on closed bar `t`
        rng = max(hi_t - lo_t, 1e-12)
        body_hi = max(op_t, cl_t)
        body_lo = min(op_t, cl_t)
        up_wick = hi_t - body_hi
        dn_wick = body_lo - lo_t

        if up_wick >= float(wick_atr_mult) * atr_t and (up_wick / rng) >= float(wick_dom_min):
            active.append({"kind": "UP", "w50_px": body_hi + 0.5 * up_wick, "birth_bar": t})
            if len(active) > cap:
                active.pop(0)

        if dn_wick >= float(wick_atr_mult) * atr_t and (dn_wick / rng) >= float(wick_dom_min):
            active.append({"kind": "DN", "w50_px": body_lo - 0.5 * dn_wick, "birth_bar": t})
            if len(active) > cap:
                active.pop(0)

        # 3) Nearest unmitigated W50 above & below close
        if cl_t > 0.0:
            min_u = float("inf")
            min_d = float("inf")
            for w in active:
                w_px = float(w["w50_px"])
                if w["kind"] == "UP" and w_px > cl_t and (w_px - cl_t) < min_u:
                    min_u = w_px - cl_t
                    near_up_px[t] = w_px
                    near_up_dist[t] = (min_u / cl_t) * 10_000.0
                elif w["kind"] == "DN" and w_px < cl_t and (cl_t - w_px) < min_d:
                    min_d = cl_t - w_px
                    near_dn_px[t] = w_px
                    near_dn_dist[t] = (min_d / cl_t) * 10_000.0

    out = pd.DataFrame(
        {
            "near_up_w50_px": near_up_px,
            "near_up_w50_dist_bps": near_up_dist,
            "near_dn_w50_px": near_dn_px,
            "near_dn_w50_dist_bps": near_dn_dist,
            "w50_touch_dir": touch_dir,
        },
        index=df.index,
    )
    if return_active:
        return out, [dict(x) for x in active]
    return out


# ---------------------------------------------------------------------------
# Module 4: Causal 3-Bar Fair Value Gaps (FVG)
# ---------------------------------------------------------------------------


def compute_causal_fvg(
    df: pd.DataFrame,
    *,
    fvg_atr_mult: float = 0.35,
    max_fvgs: int = 16,
    atr_14: np.ndarray | None = None,
    return_active: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Strictly causal 3-bar FVG zones confirmed at bar `t` and mitigated at 50% midpoint on `t > birth_bar`."""
    _, _, h, l, c, _ = _extract_cols(df)
    n = len(c)
    atr = atr_14 if atr_14 is not None else compute_wilder_atr(h, l, c, 14)
    cap = max(1, int(max_fvgs))

    near_bull_mid = np.full(n, np.nan, dtype=np.float64)
    near_bull_dist = np.full(n, np.nan, dtype=np.float64)
    near_bear_mid = np.full(n, np.nan, dtype=np.float64)
    near_bear_dist = np.full(n, np.nan, dtype=np.float64)
    in_bull = np.zeros(n, dtype=bool)
    in_bear = np.zeros(n, dtype=bool)

    active: list[dict[str, Any]] = []

    for t in range(n):
        hi_t, lo_t, cl_t = float(h[t]), float(l[t]), float(c[t])
        atr_t = max(float(atr[t]), 1e-12)

        # 1) Retest check + 50% midpoint mitigation strictly on `t > birth_bar`
        if active:
            kept: list[dict[str, Any]] = []
            for z in active:
                bot, top, mid = float(z["bot"]), float(z["top"]), float(z["mid"])
                if z["kind"] == "BULL":
                    if lo_t <= top and cl_t >= bot:
                        in_bull[t] = True
                    if lo_t <= mid:
                        continue  # mitigated at 50% midpoint
                else:
                    if hi_t >= bot and cl_t <= top:
                        in_bear[t] = True
                    if hi_t >= mid:
                        continue  # mitigated at 50% midpoint
                kept.append(z)
            active = kept

        # 2) Causal 3-bar FVG confirmation at closed bar `t >= 2`
        if t >= 2:
            hi_m2 = float(h[t - 2])
            lo_m2 = float(l[t - 2])
            if lo_t > hi_m2 and (lo_t - hi_m2) >= float(fvg_atr_mult) * atr_t:
                active.append({"kind": "BULL", "bot": hi_m2, "top": lo_t, "mid": 0.5 * (hi_m2 + lo_t), "birth_bar": t})
                if len(active) > cap:
                    active.pop(0)
            elif hi_t < lo_m2 and (lo_m2 - hi_t) >= float(fvg_atr_mult) * atr_t:
                active.append({"kind": "BEAR", "bot": hi_t, "top": lo_m2, "mid": 0.5 * (hi_t + lo_m2), "birth_bar": t})
                if len(active) > cap:
                    active.pop(0)

        # 3) Nearest unmitigated FVG midpoints
        if cl_t > 0.0:
            min_bu = float("inf")
            min_be = float("inf")
            for z in active:
                mid = float(z["mid"])
                if z["kind"] == "BULL" and mid <= cl_t and (cl_t - mid) < min_bu:
                    min_bu = cl_t - mid
                    near_bull_mid[t] = mid
                    near_bull_dist[t] = (min_bu / cl_t) * 10_000.0
                elif z["kind"] == "BEAR" and mid >= cl_t and (mid - cl_t) < min_be:
                    min_be = mid - cl_t
                    near_bear_mid[t] = mid
                    near_bear_dist[t] = (min_be / cl_t) * 10_000.0

    out = pd.DataFrame(
        {
            "near_bull_fvg_mid": near_bull_mid,
            "near_bull_fvg_dist_bps": near_bull_dist,
            "near_bear_fvg_mid": near_bear_mid,
            "near_bear_fvg_dist_bps": near_bear_dist,
            "in_bull_fvg": in_bull,
            "in_bear_fvg": in_bear,
        },
        index=df.index,
    )
    if return_active:
        return out, [dict(x) for x in active]
    return out


# ---------------------------------------------------------------------------
# Module 5: Global Swing Channel (Go Trade Strategy Analog)
# ---------------------------------------------------------------------------


def compute_global_swing_channel(
    df: pd.DataFrame,
    *,
    fast_len: int = 10,
    mid_len: int = 26,
    atr_len: int = 14,
    inner_mult: float = 0.90,
    outer_mult: float = 2.40,
    atr_override: np.ndarray | None = None,
    rsi_override: np.ndarray | None = None,
) -> pd.DataFrame:
    """Causal hysteresis trend channel (`L`/`S`) + outer-band exhaustion caution (`EXIT_CAUTION_ONLY`)."""
    _, o, h, l, c, _ = _extract_cols(df)
    n = len(c)
    ema_f = compute_ema(c, fast_len)
    ema_m = compute_ema(c, mid_len)
    atr = atr_override if atr_override is not None else compute_wilder_atr(h, l, c, atr_len)
    rsi = rsi_override if rsi_override is not None else compute_wilder_rsi(c, 14)

    up_in = ema_m + float(inner_mult) * atr
    dn_in = ema_m - float(inner_mult) * atr
    up_out = ema_m + float(outer_mult) * atr
    dn_out = ema_m - float(outer_mult) * atr

    regime = np.zeros(n, dtype=np.int32)
    flip_sig = np.zeros(n, dtype=np.int32)
    exh_caution = np.zeros(n, dtype=np.int32)

    cur_g = 0
    for t in range(n):
        prev_g = cur_g
        if c[t] > up_in[t] and ema_f[t] > ema_m[t]:
            cur_g = 1
        elif c[t] < dn_in[t] and ema_f[t] < ema_m[t]:
            cur_g = -1
        regime[t] = cur_g
        if cur_g == 1 and prev_g != 1:
            flip_sig[t] = 1
        elif cur_g == -1 and prev_g != -1:
            flip_sig[t] = -1

        rng = max(float(h[t] - l[t]), 1e-12)
        u_share = (float(h[t]) - max(float(o[t]), float(c[t]))) / rng
        l_share = (min(float(o[t]), float(c[t])) - float(l[t])) / rng
        if cur_g == 1 and h[t] > up_out[t] and (rsi[t] >= 72.0 or u_share >= 0.45):
            exh_caution[t] = 1  # role = EXIT_CAUTION_ONLY
        elif cur_g == -1 and l[t] < dn_out[t] and (rsi[t] <= 28.0 or l_share >= 0.45):
            exh_caution[t] = -1  # role = EXIT_CAUTION_ONLY

    return pd.DataFrame(
        {
            "swing_regime": regime,
            "swing_flip_sig": flip_sig,
            "swing_up_in": up_in,
            "swing_dn_in": dn_in,
            "swing_up_out": up_out,
            "swing_dn_out": dn_out,
            "swing_exh_caution": exh_caution,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Module 6: GoTrend 8-EMA Ribbon & Bounded Momentum Oscillator
# ---------------------------------------------------------------------------


def compute_gotrend_ribbon_and_osc(
    df: pd.DataFrame,
    *,
    ribbon_lens: tuple[int, ...] = (13, 18, 24, 32, 42, 55, 72, 95),
    flat_mult: float = 0.35,
    piv_left: int = 4,
    piv_right: int = 3,
    atr_14: np.ndarray | None = None,
    rsi_14: np.ndarray | None = None,
) -> pd.DataFrame:
    """8-EMA Guppy ribbon + bounded RSI/tanh oscillator + lag-confirmed pivot divergences (`EXIT_CAUTION_ONLY`)."""
    _, _, h, l, c, _ = _extract_cols(df)
    n = len(c)
    atr = atr_14 if atr_14 is not None else compute_wilder_atr(h, l, c, 14)
    rsi = rsi_14 if rsi_14 is not None else compute_wilder_rsi(c, 14)

    emas = [compute_ema(c, ln) for ln in ribbon_lens]
    e1, e2, e4, e8 = emas[0], emas[1], emas[3], emas[-1]

    n_pairs = max(1, len(emas) - 1)
    bull_pairs = np.zeros(n, dtype=np.float64)
    bear_pairs = np.zeros(n, dtype=np.float64)
    for k in range(n_pairs):
        bull_pairs += (emas[k] > emas[k + 1]).astype(np.float64)
        bear_pairs += (emas[k] < emas[k + 1]).astype(np.float64)
    align_score = (bull_pairs - bear_pairs) / float(n_pairs)
    spread_atr = (e1 - e8) / np.maximum(atr, 1e-12)

    ribbon_state = np.where(
        (align_score >= 0.70) & (spread_atr >= float(flat_mult)),
        1,
        np.where((align_score <= -0.70) & (spread_atr <= -float(flat_mult)), -1, 0),
    ).astype(np.int32)

    pb_bull = (ribbon_state == 1) & (l <= e4) & (c >= e2)
    pb_bear = (ribbon_state == -1) & (h >= e4) & (c <= e2)

    raw_osc = 0.60 * rsi + 0.40 * (50.0 + 18.0 * np.tanh((c - e4) / np.maximum(2.0 * atr, 1e-12)))
    m_fast = compute_ema(raw_osc, 3)
    m_slow = compute_ema(m_fast, 9)

    bull_div = np.zeros(n, dtype=bool)
    bear_div = np.zeros(n, dtype=bool)
    pl = max(1, int(piv_left))
    pr = max(1, int(piv_right))
    last_hi_tp = -1
    last_lo_tp = -1

    for t in range(pl + pr, n):
        tp = t - pr
        if _is_confirmed_pivot_high(h, tp, pl, pr):
            if last_hi_tp >= 0 and h[tp] > h[last_hi_tp] and m_fast[tp] < (m_fast[last_hi_tp] - 1.5):
                bear_div[t] = True  # confirmed strictly at bar t (`EXIT_CAUTION_ONLY`)
            last_hi_tp = tp
        if _is_confirmed_pivot_low(l, tp, pl, pr):
            if last_lo_tp >= 0 and l[tp] < l[last_lo_tp] and m_fast[tp] > (m_fast[last_lo_tp] + 1.5):
                bull_div[t] = True  # confirmed strictly at bar t (`EXIT_CAUTION_ONLY`)
            last_lo_tp = tp

    return pd.DataFrame(
        {
            "ribbon_align_score": align_score,
            "ribbon_spread_atr": spread_atr,
            "ribbon_state": ribbon_state,
            "ribbon_pb_bull": pb_bull,
            "ribbon_pb_bear": pb_bear,
            "osc_m_fast": m_fast,
            "osc_m_slow": m_slow,
            "osc_bull_div_caution": bull_div,
            "osc_bear_div_caution": bear_div,
        },
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Unified Entrypoint & Compact Phase-3 Agent Snapshot Helper
# ---------------------------------------------------------------------------


def compute_all_structural_indicators(
    df_ohlcv: pd.DataFrame,
    *,
    params: StructuralIndicatorParams | None = None,
) -> pd.DataFrame:
    """Compute all 6 causal structural indicator modules in a single aligned DataFrame."""
    p = params or StructuralIndicatorParams.for_btc_default()
    _, _, h, l, c, _ = _extract_cols(df_ohlcv)
    atr_14 = compute_wilder_atr(h, l, c, 14)
    rsi_14 = compute_wilder_rsi(c, 14)

    m1 = compute_unmitigated_shelves(
        df_ohlcv,
        left_bars=p.shelf_left_bars,
        right_bars=p.shelf_right_bars,
        gamma=p.shelf_gamma_atr,
        merge_atr=p.shelf_merge_atr,
        max_active_side=p.shelf_max_active_side,
        atr_14=atr_14,
    )
    m2 = compute_weekend_range_fsm(
        df_ohlcv,
        mode=p.weekend_mode,
        track_days=p.weekend_track_days,
        sweep_min_bps=p.weekend_sweep_min_bps,
    )
    m3 = compute_wick50_levels(
        df_ohlcv,
        wick_atr_mult=p.wick_atr_mult,
        wick_dom_min=p.wick_dom_min,
        max_wicks=p.wick_max_active,
        atr_14=atr_14,
    )
    m4 = compute_causal_fvg(
        df_ohlcv,
        fvg_atr_mult=p.fvg_atr_mult,
        max_fvgs=p.fvg_max_active,
        atr_14=atr_14,
    )
    atr_sw = atr_14 if p.swing_atr_len == 14 else compute_wilder_atr(h, l, c, p.swing_atr_len)
    m5 = compute_global_swing_channel(
        df_ohlcv,
        fast_len=p.swing_fast_len,
        mid_len=p.swing_mid_len,
        atr_len=p.swing_atr_len,
        inner_mult=p.swing_inner_mult,
        outer_mult=p.swing_outer_mult,
        atr_override=atr_sw,
        rsi_override=rsi_14,
    )
    m6 = compute_gotrend_ribbon_and_osc(
        df_ohlcv,
        flat_mult=p.ribbon_flat_mult,
        piv_left=p.div_piv_left,
        piv_right=p.div_piv_right,
        atr_14=atr_14,
        rsi_14=rsi_14,
    )
    return pd.concat([m1, m2, m3, m4, m5, m6], axis=1)


def extract_latest_structural_snapshot(
    df_ohlcv: pd.DataFrame,
    *,
    params: StructuralIndicatorParams | None = None,
) -> dict[str, Any]:
    """Return compact latest-bar summary + active zones ready for Phase 3 PAIR_V2 & WebP charts."""
    p = params or StructuralIndicatorParams.for_btc_default()
    if df_ohlcv.empty:
        return {"available": False}
    ts, _, h, l, c, _ = _extract_cols(df_ohlcv)
    atr_14 = compute_wilder_atr(h, l, c, 14)
    rsi_14 = compute_wilder_rsi(c, 14)

    m1_df, active_shelves = compute_unmitigated_shelves(
        df_ohlcv,
        left_bars=p.shelf_left_bars,
        right_bars=p.shelf_right_bars,
        gamma=p.shelf_gamma_atr,
        merge_atr=p.shelf_merge_atr,
        max_active_side=p.shelf_max_active_side,
        atr_14=atr_14,
        return_active=True,
    )  # type: ignore[misc]
    m2_df = compute_weekend_range_fsm(
        df_ohlcv,
        mode=p.weekend_mode,
        track_days=p.weekend_track_days,
        sweep_min_bps=p.weekend_sweep_min_bps,
    )
    m3_df, active_wicks = compute_wick50_levels(
        df_ohlcv,
        wick_atr_mult=p.wick_atr_mult,
        wick_dom_min=p.wick_dom_min,
        max_wicks=p.wick_max_active,
        atr_14=atr_14,
        return_active=True,
    )  # type: ignore[misc]
    m4_df, active_fvgs = compute_causal_fvg(
        df_ohlcv,
        fvg_atr_mult=p.fvg_atr_mult,
        max_fvgs=p.fvg_max_active,
        atr_14=atr_14,
        return_active=True,
    )  # type: ignore[misc]
    m5_df = compute_global_swing_channel(
        df_ohlcv,
        fast_len=p.swing_fast_len,
        mid_len=p.swing_mid_len,
        atr_len=p.swing_atr_len,
        inner_mult=p.swing_inner_mult,
        outer_mult=p.swing_outer_mult,
        rsi_override=rsi_14,
    )
    m6_df = compute_gotrend_ribbon_and_osc(
        df_ohlcv,
        flat_mult=p.ribbon_flat_mult,
        piv_left=p.div_piv_left,
        piv_right=p.div_piv_right,
        atr_14=atr_14,
        rsi_14=rsi_14,
    )

    r1, r2, r3, r4, r5, r6 = m1_df.iloc[-1], m2_df.iloc[-1], m3_df.iloc[-1], m4_df.iloc[-1], m5_df.iloc[-1], m6_df.iloc[-1]

    def _clean_f(val: Any) -> float | None:
        try:
            f = float(val)
            return round(f, 6) if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    wk_code = int(r2["wk_state_code"])
    return {
        "available": True,
        "ts_ms": int(ts[-1]),
        "last_close": round(float(c[-1]), 6),
        "summary": {
            "near_short_shelf_px": _clean_f(r1["near_short_shelf_px"]),
            "near_short_dist_bps": _clean_f(r1["near_short_dist_bps"]),
            "near_short_touches": int(r1["near_short_touches"]),
            "near_long_shelf_px": _clean_f(r1["near_long_shelf_px"]),
            "near_long_dist_bps": _clean_f(r1["near_long_dist_bps"]),
            "near_long_touches": int(r1["near_long_touches"]),
            "shelf_magnet_asym": _clean_f(r1["shelf_magnet_asym"]),
            "wk_state": WK_STATE_NAMES.get(wk_code, "INACTIVE"),
            "wk_reclaim_sig": int(r2["wk_reclaim_sig"]),
            "wk_breakout_sig": int(r2["wk_breakout_sig"]),
            "swing_regime": int(r5["swing_regime"]),
            "swing_exh_caution": int(r5["swing_exh_caution"]),
            "swing_exh_role": "EXIT_CAUTION_ONLY",
            "ribbon_state": int(r6["ribbon_state"]),
            "osc_m_fast": _clean_f(r6["osc_m_fast"]),
            "osc_div_caution": (
                1 if bool(r6["osc_bull_div_caution"]) else (-1 if bool(r6["osc_bear_div_caution"]) else 0)
            ),
            "osc_div_role": "EXIT_CAUTION_ONLY",
        },
        "active_short_shelves": active_shelves["short_shelves"],
        "active_long_shelves": active_shelves["long_shelves"],
        "weekend_box": {
            "mode": p.weekend_mode,
            "state": WK_STATE_NAMES.get(wk_code, "INACTIVE"),
            "wk_hi": _clean_f(r2["wk_hi"]),
            "wk_lo": _clean_f(r2["wk_lo"]),
            "wk_mid": _clean_f(r2["wk_mid"]),
            "wk_width_bps": _clean_f(r2["wk_width_bps"]),
        },
        "active_w50_levels": active_wicks,
        "active_fvgs": active_fvgs,
        "swing_channel": {
            "regime": int(r5["swing_regime"]),
            "up_in": _clean_f(r5["swing_up_in"]),
            "dn_in": _clean_f(r5["swing_dn_in"]),
            "up_out": _clean_f(r5["swing_up_out"]),
            "dn_out": _clean_f(r5["swing_dn_out"]),
        },
    }


__all__ = [
    "StructuralIndicatorParams",
    "WK_STATE_NAMES",
    "compute_wilder_atr",
    "compute_ema",
    "compute_wilder_rsi",
    "compute_unmitigated_shelves",
    "compute_weekend_range_fsm",
    "compute_wick50_levels",
    "compute_causal_fvg",
    "compute_global_swing_channel",
    "compute_gotrend_ribbon_and_osc",
    "compute_all_structural_indicators",
    "extract_latest_structural_snapshot",
]
