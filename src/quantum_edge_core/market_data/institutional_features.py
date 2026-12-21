"""18 Causal Institutional Market Microstructure & Regime Physics Indicators (DR v2.0).

Design invariants:
  - 100% causal (0.00e+00 look-ahead leakage: every output at index `t` depends strictly
    on observations `<= t`).
  - Pure NumPy + stdlib on the Fast Path (`< 25 ms` total across 7 pairs on CPU).
  - Robust 30-day non-stationarity normalization via median + `1.4826 * MAD` + `floor_std`.
  - Zero exchange mutations, zero `ccxt.bingx` imports, zero `*RiskGuard`/`*Executor` classes.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np


def _to_float_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.ravel()
    return arr[np.isfinite(arr)]


def robust_zscore(
    value: float,
    history: Sequence[float] | np.ndarray,
    *,
    floor_std: float = 1e-6,
    clip: float = 12.0,
) -> float:
    """Flash-crash-resistant z-score using median and `1.4826 * MAD` with floor guard."""
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    hist = _to_float_array(history)
    if len(hist) < 3:
        return 0.0
    med = float(np.median(hist))
    mad = float(np.median(np.abs(hist - med)))
    scale = max(1.4826 * mad, float(floor_std))
    if scale <= 0.0 or not math.isfinite(scale):
        return 0.0
    z = (val - med) / scale
    return round(float(np.clip(z, -abs(clip), abs(clip))), 6)


# ==============================================================================
# FAST PATH (5s Watcher — target < 25 ms across 7 pairs)
# ==============================================================================


def compute_mlofi_step(
    prev_bids: Sequence[Sequence[float]],
    curr_bids: Sequence[Sequence[float]],
    prev_asks: Sequence[Sequence[float]],
    curr_asks: Sequence[Sequence[float]],
    *,
    levels: int = 5,
) -> dict[str, Any]:
    """Multi-Level Order Flow Imbalance (Cont-Kukanov-Stoikov 2014 / Cont-Cucuringu-Zhang 2023).

    Exact spoof-immune cancellation property: adding +Q at level k on step 1 and
    removing -Q at level k on step 2 sums to exactly `0.0`.
    """
    k_max = max(1, int(levels))
    per_level: list[float] = []
    weights: list[float] = []
    weighted_sum = 0.0

    for k in range(k_max):
        w = 1.0 / float(k + 1)
        weights.append(w)

        if k < len(prev_bids) and k < len(curr_bids):
            pb0, qb0 = float(prev_bids[k][0]), float(prev_bids[k][1])
            pb1, qb1 = float(curr_bids[k][0]), float(curr_bids[k][1])
            if pb1 > pb0:
                d_bid = qb1
            elif pb1 == pb0:
                d_bid = qb1 - qb0
            else:
                d_bid = -qb0
        else:
            d_bid = 0.0

        if k < len(prev_asks) and k < len(curr_asks):
            pa0, qa0 = float(prev_asks[k][0]), float(prev_asks[k][1])
            pa1, qa1 = float(curr_asks[k][0]), float(curr_asks[k][1])
            if pa1 < pa0:
                d_ask = qa1
            elif pa1 == pa0:
                d_ask = qa1 - qa0
            else:
                d_ask = -qa0
        else:
            d_ask = 0.0

        ofi_k = d_bid - d_ask
        per_level.append(round(ofi_k, 8))
        weighted_sum += w * ofi_k

    norm_w = sum(weights) or 1.0
    mlofi = weighted_sum / norm_w
    return {
        "mlofi": round(mlofi, 8),
        "ofi_l1": per_level[0] if per_level else 0.0,
        "per_level": per_level,
        "levels": k_max,
    }


def compute_stoikov_microprice_drift(
    best_bid: float,
    bid_qty: float,
    best_ask: float,
    ask_qty: float,
) -> dict[str, float]:
    """Stoikov (2018) microprice and short-horizon drift in bps from mid-price."""
    bid = float(best_bid)
    ask = float(best_ask)
    bq = max(0.0, float(bid_qty))
    aq = max(0.0, float(ask_qty))
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return {"mid": 0.0, "microprice": 0.0, "imbalance": 0.0, "drift_bps": 0.0}
    mid = 0.5 * (bid + ask)
    tot = bq + aq
    if tot <= 1e-12:
        return {"mid": mid, "microprice": mid, "imbalance": 0.0, "drift_bps": 0.0}
    micro = (bid * aq + ask * bq) / tot
    imb = (bq - aq) / tot
    drift_bps = (micro - mid) / mid * 10_000.0
    return {
        "mid": round(mid, 8),
        "microprice": round(micro, 8),
        "imbalance": round(imb, 6),
        "drift_bps": round(drift_bps, 4),
    }


def detect_orderbook_absorption(
    z_cvd_5m: float,
    price_move_bps: float,
    atr_5m_bps: float,
    wall_persistence_sec: float,
) -> dict[str, Any]:
    """Detect resting-wall orderbook absorption (high directional flow + stalled price)."""
    z = float(z_cvd_5m)
    move = float(price_move_bps)
    atr = max(float(atr_5m_bps), 4.0)
    persist = max(0.0, float(wall_persistence_sec))

    stalled = abs(move) <= 0.35 * atr
    if persist >= 15.0 and stalled and z >= 1.5:
        tag: Literal["ASK_ABSORPTION", "BID_ABSORPTION", "NONE"] = "ASK_ABSORPTION"
        strength = min(1.0, (z / 3.0) * min(1.0, persist / 45.0))
    elif persist >= 15.0 and stalled and z <= -1.5:
        tag = "BID_ABSORPTION"
        strength = min(1.0, (abs(z) / 3.0) * min(1.0, persist / 45.0))
    else:
        tag = "NONE"
        strength = 0.0

    return {
        "absorption_tag": tag,
        "absorption_strength": round(strength, 4),
        "price_to_atr_ratio": round(abs(move) / atr, 4),
        "wall_persistence_sec": round(persist, 2),
    }


def _extract_ohlcv_arrays(
    ohlcv: Sequence[Any] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (open, high, low, close, volume) float64 1D arrays from dicts or sequences."""
    if isinstance(ohlcv, np.ndarray) and ohlcv.ndim == 2 and ohlcv.shape[1] >= 6:
        arr = ohlcv.astype(np.float64, copy=False)
        return arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
    n = len(ohlcv)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty
    first = ohlcv[0]
    if isinstance(first, Mapping):
        o = np.fromiter((float(r.get("open", r["close"])) for r in ohlcv), dtype=np.float64, count=n)
        h = np.fromiter((float(r["high"]) for r in ohlcv), dtype=np.float64, count=n)
        l = np.fromiter((float(r["low"]) for r in ohlcv), dtype=np.float64, count=n)
        c = np.fromiter((float(r["close"]) for r in ohlcv), dtype=np.float64, count=n)
        v = np.fromiter((float(r.get("volume", 0.0)) for r in ohlcv), dtype=np.float64, count=n)
        return o, h, l, c, v
    arr = np.asarray(ohlcv, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 6:
        return arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
    if arr.ndim == 2 and arr.shape[1] == 5:
        return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    raise ValueError("Unsupported OHLCV shape for institutional indicator calculation")


def compute_kyle_lambda_and_vpin_proxy(
    ohlcv_1m: Sequence[Any] | np.ndarray,
    *,
    vpin_window: int = 50,
    lam_window: int = 30,
) -> dict[str, float]:
    """Causal Kyle's Lambda (price impact per unit signed flow) and BVC VPIN proxy."""
    o, h, l, c, v = _extract_ohlcv_arrays(ohlcv_1m)
    n = len(c)
    if n < 5:
        return {
            "kyle_lambda_bps": 0.0,
            "kyle_lambda_z": 0.0,
            "vpin_proxy": 0.0,
            "toxicity_flag": 0.0,
        }

    span = h - l
    clv = np.where(
        span > 1e-12,
        (2.0 * c - h - l) / np.where(span > 1e-12, span, 1.0),
        np.where(c >= o, 1.0, -1.0),
    )
    buy_frac = np.clip(0.5 * (clv + 1.0), 0.0, 1.0)
    v_buy = v * buy_frac
    v_sell = v - v_buy
    v_signed = v_buy - v_sell

    # BVC VPIN proxy over last `vpin_window` bars
    vw = min(n, max(5, int(vpin_window)))
    tot_vol = float(np.sum(v[-vw:]))
    vpin = float(np.sum(np.abs(v_signed[-vw:])) / max(tot_vol, 1e-12))
    vpin = float(np.clip(vpin, 0.0, 1.0))

    # Kyle's Lambda (bps return per normalized median-bar signed volume unit)
    lw = min(n - 1, max(5, int(lam_window)))
    rets_bps = np.diff(np.log(np.maximum(c, 1e-12))) * 10_000.0
    r_win = rets_bps[-lw:]
    f_raw = v_signed[1:][-lw:]
    med_v = max(float(np.median(v[-lw:])), 1e-9)
    f_norm = f_raw / med_v

    denom = float(np.dot(f_norm, f_norm))
    if denom > 1e-12:
        lam_bps = max(0.0, float(np.dot(r_win, f_norm) / denom))
    else:
        lam_bps = 0.0

    # Causal rolling z-score of per-bar impact intensity `|r_t| / (|f_norm| + 0.1)`
    impact_series = np.abs(rets_bps) / (np.abs(v_signed[1:] / med_v) + 0.1)
    lam_z = robust_zscore(
        float(impact_series[-1]),
        impact_series[max(0, len(impact_series) - max(lw * 2, 60)) :],
        floor_std=0.25,
    )

    return {
        "kyle_lambda_bps": round(lam_bps, 4),
        "kyle_lambda_z": round(lam_z, 4),
        "vpin_proxy": round(vpin, 6),
        "toxicity_flag": 1.0 if (vpin >= 0.72 or lam_z >= 2.5) else 0.0,
    }


def compute_vpin_from_trades(
    trades: Sequence[Mapping[str, Any]],
    *,
    bucket_volume: float | None = None,
    n_buckets: int = 50,
) -> dict[str, float]:
    """Exact equal-volume-bucket VPIN from signed trade prints."""
    if not trades:
        return {"vpin": 0.0, "buckets_filled": 0.0, "bucket_volume": 0.0}
    vols = [max(0.0, float(t.get("amount") or t.get("qty") or 0.0)) for t in trades]
    tot_vol = sum(vols)
    if tot_vol <= 1e-12:
        return {"vpin": 0.0, "buckets_filled": 0.0, "bucket_volume": 0.0}

    target_buckets = max(1, int(n_buckets))
    bv = float(bucket_volume) if (bucket_volume is not None and bucket_volume > 0) else (tot_vol / max(10, min(target_buckets, len(trades) // 2 or 1)))
    bv = max(bv, 1e-9)

    bucket_imbs: list[float] = []
    cur_buy = 0.0
    cur_sell = 0.0
    cur_fill = 0.0

    for t, qty in zip(trades, vols):
        if qty <= 0.0:
            continue
        is_buy = str(t.get("side") or "").lower() in ("buy", "b", "long", "1", "+1")
        rem = qty
        while rem > 1e-12:
            take = min(rem, bv - cur_fill)
            if is_buy:
                cur_buy += take
            else:
                cur_sell += take
            cur_fill += take
            rem -= take
            if cur_fill >= bv - 1e-12:
                bucket_imbs.append(abs(cur_buy - cur_sell) / bv)
                cur_buy = 0.0
                cur_sell = 0.0
                cur_fill = 0.0

    if not bucket_imbs:
        vpin = abs(cur_buy - cur_sell) / max(cur_fill, 1e-12)
        return {"vpin": round(float(np.clip(vpin, 0.0, 1.0)), 6), "buckets_filled": 0.0, "bucket_volume": round(bv, 6)}

    tail = bucket_imbs[-target_buckets:]
    vpin = float(np.mean(tail))
    return {
        "vpin": round(float(np.clip(vpin, 0.0, 1.0)), 6),
        "buckets_filled": float(len(tail)),
        "bucket_volume": round(bv, 6),
    }


def compute_hawkes_intensity_ratio(
    trade_timestamps_sec: Sequence[float] | np.ndarray,
    now_sec: float,
    *,
    mu: float = 1.0,
    alpha: float = 0.5,
    beta: float = 1.0,
    max_lookback_sec: float = 2.0,
) -> dict[str, Any]:
    """Self-exciting Hawkes intensity ratio with WS-reconnect stale filter & branching cap."""
    b_val = max(1e-6, float(beta))
    a_val = min(max(0.0, float(alpha)), 0.90 * b_val)  # Cap branching ratio alpha/beta <= 0.90
    mu_val = max(1e-6, float(mu))
    now_s = float(now_sec)

    ts = _to_float_array(trade_timestamps_sec)
    # Filter stale reconnect packets older than `now - max_lookback_sec` (default 2s) and future timestamps
    recent = ts[(ts >= now_s - float(max_lookback_sec)) & (ts <= now_s)]
    if len(recent) == 0:
        return {
            "intensity": round(mu_val, 6),
            "intensity_ratio": 1.0,
            "branching_ratio": round(a_val / b_val, 4),
            "events_used": 0,
            "is_cascade": False,
        }

    dt = now_s - recent
    lam = mu_val + float(np.sum(a_val * np.exp(-b_val * dt)))
    ratio = lam / mu_val
    return {
        "intensity": round(lam, 6),
        "intensity_ratio": round(ratio, 4),
        "branching_ratio": round(a_val / b_val, 4),
        "events_used": int(len(recent)),
        "is_cascade": bool(ratio >= 2.5),
    }


def compute_orderbook_slope_and_depletion(
    bids: Sequence[Sequence[float]],
    asks: Sequence[Sequence[float]],
    *,
    exec_vol_at_level: float = 0.0,
    dropped_qty_at_level: float = 0.0,
    depth: int = 10,
) -> dict[str, Any]:
    """L2 book slope + Level-Depletion vs Trade-Volume proxy (spoof pull vs real sweep)."""
    k = max(1, int(depth))
    b_slice = bids[:k]
    a_slice = asks[:k]

    def _side_slope(levels: Sequence[Sequence[float]]) -> float:
        if len(levels) < 2:
            return 0.0
        p0 = float(levels[0][0])
        if p0 <= 0.0:
            return 0.0
        cum_q = 0.0
        slopes: list[float] = []
        for p_raw, q_raw in levels:
            p, q = float(p_raw), max(0.0, float(q_raw))
            cum_q += q
            dist_bps = abs(p - p0) / p0 * 10_000.0
            if dist_bps > 1e-6:
                slopes.append(cum_q / dist_bps)
        return float(np.mean(slopes)) if slopes else 0.0

    bid_slope = _side_slope(b_slice)
    ask_slope = _side_slope(a_slice)
    slope_imb = (bid_slope - ask_slope) / max(bid_slope + ask_slope, 1e-9)

    exec_v = max(0.0, float(exec_vol_at_level))
    drop_q = max(0.0, float(dropped_qty_at_level))
    if drop_q <= 1e-12:
        depletion_ratio = 1.0 if exec_v > 0 else 0.0
        depletion_tag: Literal["REAL_SWEEP", "MIXED", "SPOOF_PULL", "IDLE"] = (
            "REAL_SWEEP" if exec_v > 0 else "IDLE"
        )
    else:
        depletion_ratio = min(2.0, exec_v / drop_q)
        if depletion_ratio >= 0.60:
            depletion_tag = "REAL_SWEEP"
        elif depletion_ratio <= 0.25:
            depletion_tag = "SPOOF_PULL"
        else:
            depletion_tag = "MIXED"

    return {
        "bid_slope": round(bid_slope, 4),
        "ask_slope": round(ask_slope, 4),
        "slope_imbalance": round(slope_imb, 6),
        "depletion_ratio": round(depletion_ratio, 4),
        "depletion_tag": depletion_tag,
    }


def compute_cross_exchange_lead_lag(
    leader_mid: float | None,
    bingx_mid: float | None,
    median_basis_24h_bps: float = 0.0,
) -> dict[str, Any]:
    """Cross-exchange lead-lag basis excess (fail-soft `LEAD_LAG=NA` when unavailable)."""
    if (
        leader_mid is None
        or bingx_mid is None
        or not math.isfinite(float(leader_mid))
        or not math.isfinite(float(bingx_mid))
        or float(leader_mid) <= 0.0
        or float(bingx_mid) <= 0.0
    ):
        return {
            "status": "LEAD_LAG=NA",
            "raw_basis_bps": None,
            "lead_lag_bps": None,
            "direction": "NA",
        }
    raw_bps = (float(leader_mid) - float(bingx_mid)) / float(bingx_mid) * 10_000.0
    excess = raw_bps - float(median_basis_24h_bps)
    direction = "LEADER_ABOVE" if excess >= 2.0 else ("LEADER_BELOW" if excess <= -2.0 else "ALIGNED")
    return {
        "status": "OK",
        "raw_basis_bps": round(raw_bps, 4),
        "lead_lag_bps": round(excess, 4),
        "direction": direction,
    }


def compute_cusum_bar_trigger(
    returns_bps: Sequence[float] | np.ndarray,
    threshold_bps: float = 35.0,
) -> dict[str, Any]:
    """Symmetric information-driven CUSUM filter (López de Prado) for Alarm wakeups."""
    rets = _to_float_array(returns_bps)
    h = max(1e-6, float(threshold_bps))
    s_pos = 0.0
    s_neg = 0.0
    triggers = 0
    last_signal = 0
    for r in rets:
        s_pos = max(0.0, s_pos + float(r))
        s_neg = min(0.0, s_neg + float(r))
        if s_pos >= h:
            triggers += 1
            last_signal = 1
            s_pos = 0.0
            s_neg = 0.0
        elif s_neg <= -h:
            triggers += 1
            last_signal = -1
            s_pos = 0.0
            s_neg = 0.0
        else:
            last_signal = 0

    return {
        "triggered": bool(last_signal != 0),
        "signal": int(last_signal),
        "s_pos_bps": round(s_pos, 4),
        "s_neg_bps": round(s_neg, 4),
        "total_triggers": triggers,
    }


# ==============================================================================
# SLOW PATH (P1/P2 Hermes Snapshot — Regime Physics, Volatility, Derivatives)
# ==============================================================================


def _hurst_dfa1(log_rets: np.ndarray) -> float:
    n = len(log_rets)
    if n < 24:
        return 0.5
    y = np.cumsum(log_rets - np.mean(log_rets))
    scales = [s for s in (4, 8, 16, 32, 64) if s * 2 <= n]
    if len(scales) < 2:
        return 0.5
    log_s: list[float] = []
    log_f: list[float] = []
    for s in scales:
        m = n // s
        seg = y[: m * s].reshape(m, s)
        x = np.arange(s, dtype=np.float64)
        xm = x - np.mean(x)
        x_var = float(np.dot(xm, xm))
        ym = seg - np.mean(seg, axis=1, keepdims=True)
        slope = (ym @ xm) / max(x_var, 1e-12)
        trend = np.mean(seg, axis=1, keepdims=True) + slope[:, None] * xm[None, :]
        rms = float(np.sqrt(np.mean((seg - trend) ** 2)))
        if rms > 1e-12:
            log_s.append(math.log(float(s)))
            log_f.append(math.log(rms))
    if len(log_s) < 2:
        return 0.5
    ls = np.asarray(log_s, dtype=np.float64)
    lf = np.asarray(log_f, dtype=np.float64)
    ls_c = ls - np.mean(ls)
    denom = float(np.dot(ls_c, ls_c))
    if denom <= 1e-12:
        return 0.5
    h = float(np.dot(ls_c, lf - np.mean(lf)) / denom)
    return float(np.clip(h, 0.05, 0.98))


def _permutation_entropy_m3(values: np.ndarray) -> float:
    n = len(values)
    if n < 6:
        return 1.0
    a = values[:-2]
    b = values[1:-1]
    c = values[2:]
    # 6 ordinal patterns for m=3
    p0 = (a <= b) & (b <= c)
    p1 = (a <= c) & (c < b)
    p2 = (b < a) & (a <= c)
    p3 = (b <= c) & (c < a)
    p4 = (c < a) & (a <= b)
    p5 = (c < b) & (b < a)
    counts = np.array(
        [np.sum(p0), np.sum(p1), np.sum(p2), np.sum(p3), np.sum(p4), np.sum(p5)],
        dtype=np.float64,
    )
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 1.0
    probs = counts[counts > 0] / tot
    ent = -float(np.sum(probs * np.log(probs)))
    return float(np.clip(ent / math.log(6.0), 0.0, 1.0))


def compute_regime_physics(closes: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Regime Physics triad: DFA-1 Hurst + Lo-MacKinlay VR(4) + Bandt-Pompe PE(3) + KER(20)."""
    c = _to_float_array(closes)
    c = c[c > 0.0]
    n = len(c)
    if n < 24:
        return {
            "hurst_dfa": 0.5,
            "vr4": 1.0,
            "pe3": 1.0,
            "ker20": 0.0,
            "regime": "TRANSITION",
        }

    log_c = np.log(c)
    r1 = np.diff(log_c)
    hurst = _hurst_dfa1(r1)

    var1 = float(np.var(r1, ddof=1)) if len(r1) > 2 else 0.0
    r4 = log_c[4:] - log_c[:-4]
    var4 = float(np.var(r4, ddof=1)) if len(r4) > 2 else 0.0
    vr4 = float(np.clip(var4 / max(4.0 * var1, 1e-12), 0.05, 4.0)) if var1 > 1e-12 else 1.0

    pe3 = _permutation_entropy_m3(c[-min(n, 120) :])

    k_win = min(n - 1, 20)
    net_disp = abs(float(c[-1] - c[-1 - k_win]))
    path_len = float(np.sum(np.abs(np.diff(c[-1 - k_win :]))))
    ker20 = float(np.clip(net_disp / max(path_len, 1e-12), 0.0, 1.0))
    slope_sign = 1 if float(c[-1] - c[-1 - k_win]) >= 0.0 else -1

    if pe3 > 0.985 and 0.92 <= vr4 <= 1.08 and ker20 < 0.08:
        regime: Literal["TREND_UP", "TREND_DN", "RANGE", "NOISE", "TRANSITION"] = "NOISE"
    elif (vr4 > 1.12 or hurst > 0.55 or ker20 >= 0.22) and (ker20 >= 0.22 or pe3 <= 0.94):
        regime = "TREND_UP" if slope_sign > 0 else "TREND_DN"
    elif vr4 < 0.88 or hurst < 0.46:
        regime = "RANGE"
    else:
        regime = "TRANSITION"

    return {
        "hurst_dfa": round(hurst, 4),
        "vr4": round(vr4, 4),
        "pe3": round(pe3, 4),
        "ker20": round(ker20, 4),
        "regime": regime,
    }


def compute_bns_semivariance_and_jump(
    closes_1m: Sequence[float] | np.ndarray,
    *,
    window: int = 60,
) -> dict[str, float]:
    """Barndorff-Nielsen & Shephard realized semivariance and jump-ratio test."""
    c = _to_float_array(closes_1m)
    c = c[c > 0.0]
    if len(c) < 6:
        return {
            "rv_bps2": 0.0,
            "bv_bps2": 0.0,
            "jump_ratio": 0.0,
            "signed_jump_ratio": 0.0,
            "rs_plus_bps2": 0.0,
            "rs_minus_bps2": 0.0,
        }
    tail = c[-min(len(c), max(6, int(window) + 1)) :]
    r_bps = np.diff(np.log(tail)) * 10_000.0
    rv = float(np.sum(r_bps * r_bps))
    bv = float((math.pi / 2.0) * np.sum(np.abs(r_bps[1:]) * np.abs(r_bps[:-1])))
    jump_var = max(0.0, rv - bv)
    jump_ratio = float(np.clip(jump_var / max(rv, 1e-12), 0.0, 1.0)) if rv > 1e-12 else 0.0

    rs_plus = float(np.sum(r_bps[r_bps > 0.0] ** 2))
    rs_minus = float(np.sum(r_bps[r_bps < 0.0] ** 2))
    signed_jump = float(np.clip((rs_plus - rs_minus) / max(rv, 1e-12), -1.0, 1.0)) if rv > 1e-12 else 0.0

    return {
        "rv_bps2": round(rv, 4),
        "bv_bps2": round(bv, 4),
        "jump_ratio": round(jump_ratio, 6),
        "signed_jump_ratio": round(signed_jump, 6),
        "rs_plus_bps2": round(rs_plus, 4),
        "rs_minus_bps2": round(rs_minus, 4),
    }


def compute_oi_price_quadrant(
    price_chg_pct: float,
    oi_chg_pct: float,
    *,
    min_oi_pct: float = 0.25,
) -> Literal["LONG_BUILD", "SHORT_COVER", "SHORT_BUILD", "LONG_CAP", "NEUTRAL"]:
    """4-Quadrant OI-Price positioning taxonomy."""
    p = float(price_chg_pct)
    oi = float(oi_chg_pct)
    if not (math.isfinite(p) and math.isfinite(oi)) or abs(oi) < float(min_oi_pct) or abs(p) < 1e-9:
        return "NEUTRAL"
    if p > 0.0 and oi > 0.0:
        return "LONG_BUILD"
    if p > 0.0 and oi < 0.0:
        return "SHORT_COVER"
    if p < 0.0 and oi > 0.0:
        return "SHORT_BUILD"
    return "LONG_CAP"


def compute_perp_spot_divergence(
    perp_px: float,
    spot_px: float,
    cvd_perp_z: float,
    cvd_spot_z: float,
) -> dict[str, Any]:
    """Perp-vs-Spot basis and orderflow divergence detector."""
    pp = float(perp_px)
    sp = float(spot_px)
    if pp <= 0.0 or sp <= 0.0 or not (math.isfinite(pp) and math.isfinite(sp)):
        return {"basis_bps": 0.0, "ps_div": 0.0, "tag": "NEUTRAL"}
    basis_bps = (pp - sp) / sp * 10_000.0
    ps_div = float(cvd_perp_z) - float(cvd_spot_z)
    if abs(ps_div) >= 1.5 and abs(basis_bps) >= 4.0:
        tag: Literal["PERP_LED_SQUEEZE", "SPOT_CONFIRMED", "NEUTRAL"] = "PERP_LED_SQUEEZE"
    elif float(cvd_perp_z) * float(cvd_spot_z) > 0.0 and abs(float(cvd_spot_z)) >= 0.8:
        tag = "SPOT_CONFIRMED"
    else:
        tag = "NEUTRAL"
    return {
        "basis_bps": round(basis_bps, 4),
        "ps_div": round(ps_div, 4),
        "tag": tag,
    }


def compute_bb_kc_squeeze(
    ohlcv_15m: Sequence[Any] | np.ndarray,
    *,
    bb_period: int = 20,
    bb_mult: float = 2.0,
    kc_mult: float = 1.5,
) -> dict[str, Any]:
    """TTM Bollinger-inside-Keltner Volatility Squeeze + realized volatility ratio."""
    _, h, l, c, _ = _extract_ohlcv_arrays(ohlcv_15m)
    n = len(c)
    p = max(5, int(bb_period))
    if n < p + 2:
        return {"state": "OFF", "rv_ratio": 1.0, "bb_width_bps": 0.0, "kc_width_bps": 0.0}

    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])

    def _band_widths_at(idx: int) -> tuple[float, float, float]:
        seg_c = c[idx - p + 1 : idx + 1]
        seg_tr = tr[idx - p + 1 : idx + 1]
        mid = float(np.mean(seg_c))
        std = float(np.std(seg_c))
        atr = float(np.mean(seg_tr))
        bb_half = bb_mult * std
        kc_half = kc_mult * atr
        return bb_half, kc_half, mid

    bb_now, kc_now, mid_now = _band_widths_at(n - 1)
    bb_prev, kc_prev, _ = _band_widths_at(n - 2)
    sq_now = bb_now < kc_now
    sq_prev = bb_prev < kc_prev

    if sq_now:
        state: Literal["ON", "FIRE_UP", "FIRE_DN", "OFF"] = "ON"
    elif sq_prev and not sq_now:
        state = "FIRE_UP" if float(c[-1]) >= mid_now else "FIRE_DN"
    else:
        state = "OFF"

    rets = np.diff(np.log(np.maximum(c, 1e-12)))
    rv_short = float(np.std(rets[-min(len(rets), 12) :]))
    rv_long = float(np.std(rets[-min(len(rets), 96) :]))
    rv_ratio = float(rv_short / max(rv_long, 1e-12)) if rv_long > 1e-12 else 1.0

    return {
        "state": state,
        "rv_ratio": round(rv_ratio, 4),
        "bb_width_bps": round((2.0 * bb_now) / max(mid_now, 1e-9) * 10_000.0, 2),
        "kc_width_bps": round((2.0 * kc_now) / max(mid_now, 1e-9) * 10_000.0, 2),
    }


def compute_cross_sectional_funding_z(
    funding_history_by_symbol: Mapping[str, Sequence[float] | np.ndarray],
    *,
    floor_std: float = 0.00005,
) -> dict[str, dict[str, float]]:
    """30d robust funding z-score and cross-sectional dispersion `Z_i - median_all(Z)`."""
    raw_z: dict[str, float] = {}
    cur_vals: dict[str, float] = {}
    for sym, series in funding_history_by_symbol.items():
        arr = _to_float_array(series)
        if len(arr) == 0:
            raw_z[sym] = 0.0
            cur_vals[sym] = 0.0
            continue
        cur = float(arr[-1])
        cur_vals[sym] = cur
        raw_z[sym] = robust_zscore(cur, arr, floor_std=floor_std)

    if not raw_z:
        return {}
    med_z = float(np.median(list(raw_z.values())))
    return {
        sym: {
            "funding_rate": round(cur_vals[sym], 8),
            "funding_z_30d": round(raw_z[sym], 4),
            "cs_funding_z": round(raw_z[sym] - med_z, 4),
        }
        for sym in raw_z
    }


def compute_funding_window_state(
    utc_timestamp_sec: float,
    funding_8h_bps: float,
) -> dict[str, Any]:
    """8h funding settlement window detector around 00:00 / 08:00 / 16:00 UTC."""
    sec_in_window = int(float(utc_timestamp_sec)) % 28_800
    sec_to_next = 28_800 - sec_in_window
    f_bps = float(funding_8h_bps)

    if sec_to_next <= 2700 and abs(f_bps) >= 3.0:
        state: Literal["PRE_FUND_EXPENSIVE", "POST_FUND_DRIFT", "NORM"] = "PRE_FUND_EXPENSIVE"
    elif sec_in_window <= 1800 and abs(f_bps) >= 2.0:
        state = "POST_FUND_DRIFT"
    else:
        state = "NORM"

    return {
        "state": state,
        "mins_to_settlement": round(sec_to_next / 60.0, 2),
        "mins_since_settlement": round(sec_in_window / 60.0, 2),
        "funding_8h_bps": round(f_bps, 4),
    }


def compute_trade_sign_ac1(
    trade_sides: Sequence[Any],
    *,
    lookback: int = 150,
    bin_ms: int = 100,
) -> dict[str, Any]:
    """Lillo-Mike-Farmer lag-1 trade-sign persistence (supports raw signs or 100ms-binned trades)."""
    if not trade_sides:
        return {"ac1": 0.0, "samples": 0, "is_persistent": False}

    first = trade_sides[0]
    if isinstance(first, Mapping) and ("timestamp" in first or "ts" in first):
        buckets: dict[int, float] = {}
        for item in trade_sides:
            ts = int(item.get("timestamp") or item.get("ts") or 0)
            b_idx = ts // max(1, int(bin_ms))
            s_raw = item.get("side")
            sign = 1.0 if str(s_raw).lower() in ("buy", "b", "long", "1", "+1") else -1.0
            buckets[b_idx] = buckets.get(b_idx, 0.0) + sign
        ordered = [np.sign(buckets[k]) for k in sorted(buckets.keys()) if buckets[k] != 0.0]
        arr = np.asarray(ordered[-int(lookback) :], dtype=np.float64)
    else:
        vals: list[float] = []
        for s in trade_sides[-int(lookback) :]:
            if isinstance(s, (int, float)):
                if s != 0:
                    vals.append(1.0 if s > 0 else -1.0)
            else:
                st = str(s).strip().lower()
                if st in ("buy", "b", "long", "+1", "1"):
                    vals.append(1.0)
                elif st in ("sell", "s", "short", "-1"):
                    vals.append(-1.0)
        arr = np.asarray(vals, dtype=np.float64)

    if len(arr) < 4:
        return {"ac1": 0.0, "samples": int(len(arr)), "is_persistent": False}

    x = arr[:-1] - np.mean(arr[:-1])
    y = arr[1:] - np.mean(arr[1:])
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    ac1 = float(np.clip(np.dot(x, y) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0
    return {
        "ac1": round(ac1, 4),
        "samples": int(len(arr)),
        "is_persistent": bool(ac1 >= 0.20),
    }


def compute_oi_to_depth2_fragility(
    oi_usd: float,
    bid_depth_2pct_usd: float,
    ask_depth_2pct_usd: float,
    history_30d: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Liquidation fragility ratio: Open Interest USD / total +-2% orderbook depth USD."""
    oi = max(0.0, float(oi_usd))
    tot_depth = max(0.0, float(bid_depth_2pct_usd)) + max(0.0, float(ask_depth_2pct_usd))
    if tot_depth <= 1e-9:
        return {"fragility_ratio": 0.0, "fragility_z": 0.0, "is_fragile": False}
    ratio = oi / tot_depth
    z = (
        robust_zscore(ratio, history_30d, floor_std=0.25)
        if history_30d is not None and len(history_30d) >= 3
        else 0.0
    )
    return {
        "fragility_ratio": round(ratio, 4),
        "fragility_z": round(z, 4),
        "is_fragile": bool(z >= 2.0 or ratio >= 25.0),
    }


def classify_anti_retail_interaction(
    *,
    regime: str,
    jump_ratio: float = 0.0,
    oi_quadrant: str = "NEUTRAL",
    absorption_tag: str = "NONE",
    vpin: float = 0.0,
    kyle_lambda_z: float = 0.0,
    squeeze_state: str = "OFF",
) -> dict[str, Any]:
    """Formal anti-retail decision tree: TREND_FOLLOW | SWEEP_AND_RECLAIM | STRICT_HOLD."""
    reg = str(regime or "TRANSITION").upper()
    oi_q = str(oi_quadrant or "NEUTRAL").upper()
    abs_tag = str(absorption_tag or "NONE").upper()
    sq = str(squeeze_state or "OFF").upper()

    if float(vpin) >= 0.78 or float(jump_ratio) >= 0.70 or float(kyle_lambda_z) >= 3.5 or reg == "NOISE":
        return {
            "mode": "STRICT_HOLD",
            "reason": f"TOXIC_OR_NOISE(reg={reg},vpin={vpin:.2f},jump={jump_ratio:.2f},lam_z={kyle_lambda_z:.2f})",
        }

    if reg == "RANGE" and (abs_tag != "NONE" or oi_q in ("SHORT_COVER", "LONG_CAP")):
        return {
            "mode": "SWEEP_AND_RECLAIM",
            "reason": f"RANGE_ABSORPTION_RECLAIM(abs={abs_tag},oi={oi_q})",
        }

    if reg in ("TREND_UP", "TREND_DN") and oi_q in ("LONG_BUILD", "SHORT_BUILD", "NEUTRAL"):
        return {
            "mode": "TREND_FOLLOW",
            "reason": f"HEALTHY_TREND_FLOW(reg={reg},oi={oi_q},sq={sq})",
        }

    if sq in ("FIRE_UP", "FIRE_DN") and float(vpin) < 0.68:
        return {
            "mode": "TREND_FOLLOW",
            "reason": f"VOLATILITY_SQUEEZE_FIRE(sq={sq},oi={oi_q})",
        }

    return {
        "mode": "STRICT_HOLD",
        "reason": f"UNCONFIRMED_INTERACTION(reg={reg},oi={oi_q},abs={abs_tag})",
    }


# Optional Numba JIT fast-path (transparent pure-NumPy fallback when absent)
try:
    from numba import njit as _numba_njit  # type: ignore[import-not-found]
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def _numba_njit(*_args: Any, **_kwargs: Any):  # type: ignore[misc]
        def _wrap(fn):
            return fn
        return _wrap


EXIT_CAUTION_ONLY_FEATURES: frozenset[str] = frozenset({"rsi_14", "bb_pct_b", "macd_hist"})


@_numba_njit(cache=True)
def _gk_variance_loop(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    c_gk = 2.0 * math.log(2.0) - 1.0
    for i in range(n):
        if o[i] > 0.0 and h[i] > 0.0 and l[i] > 0.0 and c[i] > 0.0 and h[i] >= l[i]:
            hl = math.log(h[i] / l[i])
            co = math.log(c[i] / o[i])
            v = 0.5 * hl * hl - c_gk * co * co
            out[i] = v if v > 0.0 else 0.0
    return out


def compute_log_basis_carry_factor(
    close: Sequence[float] | np.ndarray,
    funding_rate_8h: Sequence[float] | np.ndarray,
    *,
    window: int = 24,
) -> np.ndarray:
    """Strictly causal annualized carry + basis pressure factor (MAD z-scored)."""
    c = np.asarray(close, dtype=np.float64)
    f = np.asarray(funding_rate_8h, dtype=np.float64)
    n = min(len(c), len(f))
    out = np.zeros(n, dtype=np.float64)
    if n < 3:
        return out
    w = max(4, int(window))
    # Annualized 8h funding carry (3 settlements/day * 365) + short-term log momentum proxy
    log_c = np.log(np.maximum(c[:n], 1e-12))
    mom = np.zeros(n, dtype=np.float64)
    mom[1:] = np.diff(log_c)
    raw = f[:n] * (3.0 * 365.0) - 0.5 * mom * (3.0 * 365.0 / 24.0)
    for t in range(2, n):
        s = max(0, t - w + 1)
        hist = raw[s : t + 1]
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        scale = max(1.4826 * mad, 1e-4)
        out[t] = float(np.clip((raw[t] - med) / scale, -8.0, 8.0))
    return out


def compute_gk_yz_vol_ratio(
    open_: Sequence[float] | np.ndarray,
    high: Sequence[float] | np.ndarray,
    low: Sequence[float] | np.ndarray,
    close: Sequence[float] | np.ndarray,
    *,
    window: int = 20,
) -> np.ndarray:
    """Strictly causal Garman-Klass / close-to-close volatility ratio (for SL/sizing scaling)."""
    o = np.asarray(open_, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = min(len(o), len(h), len(l), len(c))
    out = np.ones(n, dtype=np.float64)
    if n < 4:
        return out
    gk_var = _gk_variance_loop(o[:n], h[:n], l[:n], c[:n])
    cc_ret = np.zeros(n, dtype=np.float64)
    cc_ret[1:] = np.diff(np.log(np.maximum(c[:n], 1e-12)))
    w = max(4, int(window))
    for t in range(1, n):
        s = max(0, t - w + 1)
        gk_vol = math.sqrt(max(float(np.mean(gk_var[s : t + 1])), 0.0))
        cc_seg = cc_ret[max(1, s) : t + 1]
        cc_vol = float(np.std(cc_seg)) if len(cc_seg) >= 2 else gk_vol
        out[t] = float(np.clip(gk_vol / max(cc_vol, 1e-8), 0.25, 4.0))
    return out


def compute_btc_vol_quantile_spillover(
    btc_close: Sequence[float] | np.ndarray,
    alt_close: Sequence[float] | np.ndarray,
    *,
    window: int = 96,
) -> np.ndarray:
    """Causal rolling quantile rank of BTC realized volatility [0, 1] x aligned alt vol ratio."""
    bc = np.asarray(btc_close, dtype=np.float64)
    ac = np.asarray(alt_close, dtype=np.float64)
    n = min(len(bc), len(ac))
    out = np.zeros(n, dtype=np.float64)
    if n < 10:
        return out
    rb = np.zeros(n, dtype=np.float64)
    ra = np.zeros(n, dtype=np.float64)
    rb[1:] = np.diff(np.log(np.maximum(bc[:n], 1e-12)))
    ra[1:] = np.diff(np.log(np.maximum(ac[:n], 1e-12)))
    w = max(8, int(window))
    rv_b = np.zeros(n, dtype=np.float64)
    rv_a = np.zeros(n, dtype=np.float64)
    short_w = 8
    for t in range(short_w, n):
        rv_b[t] = float(np.std(rb[t - short_w + 1 : t + 1]))
        rv_a[t] = float(np.std(ra[t - short_w + 1 : t + 1]))
    for t in range(short_w + 2, n):
        s = max(short_w, t - w + 1)
        hb = rv_b[s : t + 1]
        ha = rv_a[s : t + 1]
        q_btc = float(np.mean(hb <= rv_b[t]))
        med_a = max(float(np.median(ha)), 1e-8)
        alt_ratio = float(np.clip(rv_a[t] / med_a, 0.25, 3.0))
        out[t] = float(np.clip(q_btc * alt_ratio, 0.0, 3.0))
    return out


def compute_flush_reversion_tail_z(
    close: Sequence[float] | np.ndarray,
    high: Sequence[float] | np.ndarray,
    low: Sequence[float] | np.ndarray,
    bns_jump_ratio: Sequence[float] | np.ndarray,
    oi_delta_pct: Sequence[float] | np.ndarray | None = None,
    *,
    window: int = 48,
) -> np.ndarray:
    """Extreme liquidity-flush reversal score (0.0 in distribution center, fires only at |z_ret| > 2.5)."""
    c = np.asarray(close, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    jr = np.asarray(bns_jump_ratio, dtype=np.float64)
    n = min(len(c), len(h), len(l), len(jr))
    oi = np.asarray(oi_delta_pct, dtype=np.float64)[:n] if oi_delta_pct is not None else None
    out = np.zeros(n, dtype=np.float64)
    if n < 10:
        return out
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = np.diff(np.log(np.maximum(c[:n], 1e-12)))
    w = max(10, int(window))
    for t in range(4, n):
        s = max(1, t - w + 1)
        hist = rets[s : t]
        if len(hist) < 4:
            continue
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        scale = max(1.4826 * mad, 1e-5)
        z_ret = (rets[t] - med) / scale
        if abs(z_ret) <= 2.5 or jr[t] < 0.25:
            continue
        span = max(float(h[t] - l[t]), 1e-12)
        if z_ret < -2.5:
            reclaim = max(0.0, float(c[t] - l[t]) / span)
            oi_boost = 1.2 if (oi is not None and t < len(oi) and oi[t] < 0.0) else 1.0
            out[t] = float(np.clip(abs(z_ret) * reclaim * min(1.5, jr[t] + 0.5) * oi_boost, 0.0, 10.0))
        else:
            reclaim = max(0.0, float(h[t] - c[t]) / span)
            oi_boost = 1.2 if (oi is not None and t < len(oi) and oi[t] < 0.0) else 1.0
            out[t] = -float(np.clip(abs(z_ret) * reclaim * min(1.5, jr[t] + 0.5) * oi_boost, 0.0, 10.0))
    return out


# ==============================================================================
# ARENA v3.3 — 12 STRICTLY CAUSAL OFF-OHLCV INSTITUTIONAL FACTORS
# ==============================================================================

OFF_OHLCV_FACTOR_NAMES: tuple[str, ...] = (
    "perp_spot_basis_bps",
    "perp_spot_basis_z_7d",
    "perp_spot_div_4h_bps",
    "spot_lead_momentum_4h_bps",
    "btc_perp_spot_div_4h_bps",
    "perp_mark_premium_bps",
    "deribit_dvol_z_14d",
    "deribit_dvol_chg_24h_pct",
    "dvol_vrp_spread",
    "oi_delta_4h_pct",
    "oi_delta_24h_pct",
    "oi_z_14d",
    "oi_price_quadrant_4h",
    "oi_capitulation_score",
    "funding_30d_mad_z",
    "funding_cum_72h_bps",
    "funding_xs_rank",
    "ls_crowd_imbalance_z_14d",
)


def _causal_mad_z_series(values: np.ndarray, window: int, floor_std: float = 1e-6, clip: float = 12.0) -> np.ndarray:
    """Strictly causal rolling MAD z-score: out[i] depends ONLY on values[max(0, i-window+1) : i+1]."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    w = max(5, int(window))
    for i in range(n):
        v = arr[i]
        if not math.isfinite(v):
            continue
        s = max(0, i - w + 1)
        hist = arr[s : i + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) < 5:
            continue
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        scale = max(1.4826 * mad, float(floor_std))
        if scale > 0.0 and math.isfinite(scale):
            out[i] = float(np.clip((v - med) / scale, -clip, clip))
    return out


def _asof_idx(ts_arr: np.ndarray, t0_arr: np.ndarray, step_ms: int = 0) -> np.ndarray:
    """Strictly causal asof index: latest k with ts_arr[k] + step_ms <= t0_arr[i], or -1."""
    if len(ts_arr) == 0:
        return np.full(len(t0_arr), -1, dtype=np.int64)
    return np.searchsorted(ts_arr, t0_arr - int(step_ms), side="right") - 1


def compute_off_ohlcv_factor_panel(
    t0_ms_arr: np.ndarray,
    *,
    perp_1h_ts: np.ndarray,
    perp_1h_close: np.ndarray,
    spot_1h_ts: np.ndarray,
    spot_1h_close: np.ndarray,
    mark_1m_ts: np.ndarray,
    mark_1m_close: np.ndarray,
    btc_perp_1h_ts: np.ndarray,
    btc_perp_1h_close: np.ndarray,
    btc_spot_1h_ts: np.ndarray,
    btc_spot_1h_close: np.ndarray,
    dvol_1h_ts: np.ndarray,
    dvol_1h_close: np.ndarray,
    oi_15m_ts: np.ndarray,
    oi_15m_val: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    peer_funding_map: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ls_1h_ts: np.ndarray | None = None,
    ls_1h_buy_ratio: np.ndarray | None = None,
    ls_coverage_pct: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute all 12 strictly causal Off-OHLCV Institutional Factors at timestamps ``t0_ms_arr``.

    Every bar series (1h perp/spot/dvol, 1m mark) uses ``ts + step_ms <= t0_ms``;
    point-in-time series (OI 15m, funding, L/S ratio) use ``ts <= t0_ms``.
    Zero lookahead: mutating any future observation produces exact ``0.00e+00`` diff.
    """
    t0 = np.asarray(t0_ms_arr, dtype=np.int64)
    n = len(t0)
    HOUR_MS = 3_600_000
    MIN_MS = 60_000

    p_ts = np.asarray(perp_1h_ts, dtype=np.int64)
    p_c = np.asarray(perp_1h_close, dtype=np.float64)
    s_ts = np.asarray(spot_1h_ts, dtype=np.int64)
    s_c = np.asarray(spot_1h_close, dtype=np.float64)
    m_ts = np.asarray(mark_1m_ts, dtype=np.int64)
    m_c = np.asarray(mark_1m_close, dtype=np.float64)
    bp_ts = np.asarray(btc_perp_1h_ts, dtype=np.int64)
    bp_c = np.asarray(btc_perp_1h_close, dtype=np.float64)
    bs_ts = np.asarray(btc_spot_1h_ts, dtype=np.int64)
    bs_c = np.asarray(btc_spot_1h_close, dtype=np.float64)
    dv_ts = np.asarray(dvol_1h_ts, dtype=np.int64)
    dv_c = np.asarray(dvol_1h_close, dtype=np.float64)
    oi_ts = np.asarray(oi_15m_ts, dtype=np.int64)
    oi_v = np.asarray(oi_15m_val, dtype=np.float64)
    f_ts = np.asarray(funding_ts, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64)

    # 1-4. Spot-Perp Basis, 7d MAD z-score, 4h Divergence & Spot-Lead Momentum (causal on 1h grid)
    basis_1h = np.zeros(len(p_ts), dtype=np.float64)
    if len(p_ts) > 0 and len(s_ts) > 0:
        s_idx_on_p = np.searchsorted(s_ts, p_ts, side="right") - 1
        valid_s = s_idx_on_p >= 0
        sp_aligned = np.where(valid_s, s_c[np.maximum(s_idx_on_p, 0)], np.nan)
        ok = valid_s & np.isfinite(sp_aligned) & (sp_aligned > 0.0) & np.isfinite(p_c) & (p_c > 0.0)
        basis_1h[ok] = ((p_c[ok] - sp_aligned[ok]) / sp_aligned[ok]) * 10_000.0
    basis_z_1h = _causal_mad_z_series(basis_1h, window=168, floor_std=1.0)

    ip = _asof_idx(p_ts, t0, HOUR_MS)
    is_ = _asof_idx(s_ts, t0, HOUR_MS)
    im = _asof_idx(m_ts, t0, MIN_MS)

    perp_spot_basis_bps = np.zeros(n, dtype=np.float64)
    perp_spot_basis_z_7d = np.zeros(n, dtype=np.float64)
    perp_spot_div_4h_bps = np.zeros(n, dtype=np.float64)
    spot_lead_momentum_4h_bps = np.zeros(n, dtype=np.float64)
    perp_mark_premium_bps = np.zeros(n, dtype=np.float64)

    for i in range(n):
        kp = int(ip[i])
        ks = int(is_[i])
        km = int(im[i])
        if kp >= 0 and ks >= 0 and s_c[ks] > 0.0 and p_c[kp] > 0.0:
            perp_spot_basis_bps[i] = float((p_c[kp] - s_c[ks]) / s_c[ks] * 10_000.0)
            perp_spot_basis_z_7d[i] = float(basis_z_1h[kp])
        if kp >= 4 and ks >= 4 and p_c[kp - 4] > 0.0 and s_c[ks - 4] > 0.0:
            p_ret4 = float((p_c[kp] / p_c[kp - 4] - 1.0) * 10_000.0)
            s_ret4 = float((s_c[ks] / s_c[ks - 4] - 1.0) * 10_000.0)
            div4 = p_ret4 - s_ret4
            perp_spot_div_4h_bps[i] = div4
            # Spot led perp: s_ret4 and -div4 have aligned sign
            if (s_ret4 > 0.0 and div4 < 0.0) or (s_ret4 < 0.0 and div4 > 0.0):
                spot_lead_momentum_4h_bps[i] = s_ret4
        if kp >= 0 and km >= 0 and m_c[km] > 0.0 and p_c[kp] > 0.0:
            perp_mark_premium_bps[i] = float((p_c[kp] - m_c[km]) / m_c[km] * 10_000.0)

    # 5. Cross-asset BTC Perp-Spot 4h Divergence + BTC 24h Spot Return (macro anchor)
    ibp = _asof_idx(bp_ts, t0, HOUR_MS)
    ibs = _asof_idx(bs_ts, t0, HOUR_MS)
    btc_perp_spot_div_4h_bps = np.zeros(n, dtype=np.float64)
    btc_spot_ret_24h_bps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        kbp = int(ibp[i])
        kbs = int(ibs[i])
        if kbp >= 4 and kbs >= 4 and bp_c[kbp - 4] > 0.0 and bs_c[kbs - 4] > 0.0:
            bp_r4 = float((bp_c[kbp] / bp_c[kbp - 4] - 1.0) * 10_000.0)
            bs_r4 = float((bs_c[kbs] / bs_c[kbs - 4] - 1.0) * 10_000.0)
            btc_perp_spot_div_4h_bps[i] = bp_r4 - bs_r4
        if kbs >= 24 and bs_c[kbs - 24] > 0.0:
            btc_spot_ret_24h_bps[i] = float((bs_c[kbs] / bs_c[kbs - 24] - 1.0) * 10_000.0)

    # 7-9. Deribit BTC DVOL 14d MAD z-score, 24h % change, and Volatility Risk Premium (DVOL - RV_7d)
    dvol_z_1h = _causal_mad_z_series(dv_c, window=336, floor_std=1.0) if len(dv_c) else np.zeros(0, dtype=np.float64)
    btc_log_ret_1h = np.zeros(len(bp_c), dtype=np.float64)
    if len(bp_c) > 1:
        btc_log_ret_1h[1:] = np.diff(np.log(np.maximum(bp_c, 1e-12)))
    btc_rv_7d_1h = np.zeros(len(bp_c), dtype=np.float64)
    ann_scale = math.sqrt(24.0 * 365.0) * 100.0
    for k in range(24, len(bp_c)):
        s = max(1, k - 168 + 1)
        seg = btc_log_ret_1h[s : k + 1]
        if len(seg) >= 12:
            btc_rv_7d_1h[k] = float(np.std(seg, ddof=1) * ann_scale)

    idv = _asof_idx(dv_ts, t0, HOUR_MS)
    deribit_dvol_z_14d = np.zeros(n, dtype=np.float64)
    deribit_dvol_chg_24h_pct = np.zeros(n, dtype=np.float64)
    dvol_vrp_spread = np.zeros(n, dtype=np.float64)
    for i in range(n):
        kd = int(idv[i])
        kbp = int(ibp[i])
        if kd >= 0:
            deribit_dvol_z_14d[i] = float(dvol_z_1h[kd])
            if kd >= 24 and dv_c[kd - 24] > 0.0:
                deribit_dvol_chg_24h_pct[i] = float((dv_c[kd] / dv_c[kd - 24] - 1.0) * 100.0)
            if kbp >= 24 and btc_rv_7d_1h[kbp] > 0.0:
                dvol_vrp_spread[i] = float(dv_c[kd] - btc_rv_7d_1h[kbp])

    # 10-11. Multi-horizon Bybit V5 OI positioning + 4-quadrant + capitulation score
    oi_z_series = _causal_mad_z_series(oi_v, window=1344, floor_std=1e-3) if len(oi_v) else np.zeros(0, dtype=np.float64)
    ioi = _asof_idx(oi_ts, t0, 0)
    oi_delta_4h_pct = np.zeros(n, dtype=np.float64)
    oi_delta_24h_pct = np.zeros(n, dtype=np.float64)
    oi_z_14d = np.zeros(n, dtype=np.float64)
    oi_price_quadrant_4h = np.zeros(n, dtype=np.float64)
    oi_capitulation_score = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ko = int(ioi[i])
        kp = int(ip[i])
        if ko >= 0:
            oi_z_14d[i] = float(oi_z_series[ko])
            if ko >= 16 and oi_v[ko - 16] > 0.0:
                oi_delta_4h_pct[i] = float((oi_v[ko] / oi_v[ko - 16] - 1.0) * 100.0)
            if ko >= 96 and oi_v[ko - 96] > 0.0:
                oi_delta_24h_pct[i] = float((oi_v[ko] / oi_v[ko - 96] - 1.0) * 100.0)
            if kp >= 4 and p_c[kp - 4] > 0.0:
                dp4_pct = float((p_c[kp] / p_c[kp - 4] - 1.0) * 100.0)
                doi4 = oi_delta_4h_pct[i]
                if dp4_pct > 0.0 and doi4 < 0.0:
                    oi_price_quadrant_4h[i] = 2.0   # SHORT_COVER
                elif dp4_pct > 0.0 and doi4 > 0.0:
                    oi_price_quadrant_4h[i] = 1.0   # LONG_BUILD
                elif dp4_pct < 0.0 and doi4 > 0.0:
                    oi_price_quadrant_4h[i] = -1.0  # SHORT_BUILD
                elif dp4_pct < 0.0 and doi4 < 0.0:
                    oi_price_quadrant_4h[i] = -2.0  # LONG_CAP
                if doi4 <= -2.5:
                    # Positive = flushed longs (potential bounce); negative = flushed shorts (exhaustion)
                    mag = min(10.0, abs(doi4) * (1.0 + abs(dp4_pct) / 2.0))
                    oi_capitulation_score[i] = mag if dp4_pct < 0.0 else -mag

    # 12. Funding 30d MAD z-score (90x 8h bars), 72h cumulative carry (9x 8h bars), and cross-sectional rank
    f_bps = f_r * 10_000.0
    f_z_series = _causal_mad_z_series(f_bps, window=90, floor_std=0.25) if len(f_bps) else np.zeros(0, dtype=np.float64)
    if_ = _asof_idx(f_ts, t0, 0)
    funding_30d_mad_z = np.zeros(n, dtype=np.float64)
    funding_cum_72h_bps = np.zeros(n, dtype=np.float64)
    for i in range(n):
        kf = int(if_[i])
        if kf >= 0:
            funding_30d_mad_z[i] = float(f_z_series[kf])
            s72 = max(0, kf - 8)
            funding_cum_72h_bps[i] = float(np.sum(f_bps[s72 : kf + 1]))

    funding_xs_rank = np.zeros(n, dtype=np.float64)
    if peer_funding_map:
        peer_z_cols: list[np.ndarray] = []
        for _, (pts, pr) in peer_funding_map.items():
            pts_a = np.asarray(pts, dtype=np.int64)
            pr_b = np.asarray(pr, dtype=np.float64) * 10_000.0
            pz_s = _causal_mad_z_series(pr_b, window=90, floor_std=0.25) if len(pr_b) else np.zeros(0, dtype=np.float64)
            ipf = _asof_idx(pts_a, t0, 0)
            col = np.where(ipf >= 0, pz_s[np.maximum(ipf, 0)], 0.0) if len(pz_s) else np.zeros(n, dtype=np.float64)
            peer_z_cols.append(col)
        if peer_z_cols:
            med_xs = np.median(np.column_stack(peer_z_cols), axis=1)
            funding_xs_rank = funding_30d_mad_z - med_xs

    # Optional L/S Crowd Imbalance 14d MAD z-score (active only when coverage >= 50%)
    ls_crowd_imbalance_z_14d = np.zeros(n, dtype=np.float64)
    if ls_1h_ts is not None and ls_1h_buy_ratio is not None and float(ls_coverage_pct) >= 50.0:
        lts = np.asarray(ls_1h_ts, dtype=np.int64)
        lbr = np.asarray(ls_1h_buy_ratio, dtype=np.float64)
        if len(lts) >= 5:
            imb = (2.0 * lbr) - 1.0  # [-1, +1]
            lz = _causal_mad_z_series(imb, window=336, floor_std=0.02)
            ils = _asof_idx(lts, t0, 0)
            ls_crowd_imbalance_z_14d = np.where(ils >= 0, lz[np.maximum(ils, 0)], 0.0)

    out = {
        "perp_spot_basis_bps": perp_spot_basis_bps,
        "perp_spot_basis_z_7d": perp_spot_basis_z_7d,
        "perp_spot_div_4h_bps": perp_spot_div_4h_bps,
        "spot_lead_momentum_4h_bps": spot_lead_momentum_4h_bps,
        "btc_perp_spot_div_4h_bps": btc_perp_spot_div_4h_bps,
        "btc_spot_ret_24h_bps": btc_spot_ret_24h_bps,
        "perp_mark_premium_bps": perp_mark_premium_bps,
        "deribit_dvol_z_14d": deribit_dvol_z_14d,
        "deribit_dvol_chg_24h_pct": deribit_dvol_chg_24h_pct,
        "dvol_vrp_spread": dvol_vrp_spread,
        "oi_delta_4h_pct": oi_delta_4h_pct,
        "oi_delta_24h_pct": oi_delta_24h_pct,
        "oi_z_14d": oi_z_14d,
        "oi_price_quadrant_4h": oi_price_quadrant_4h,
        "oi_capitulation_score": oi_capitulation_score,
        "funding_30d_mad_z": funding_30d_mad_z,
        "funding_cum_72h_bps": funding_cum_72h_bps,
        "funding_xs_rank": funding_xs_rank,
        "ls_crowd_imbalance_z_14d": ls_crowd_imbalance_z_14d,
    }
    for k, arr in out.items():
        out[k] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return out


ARENA_V35_FACTOR_NAMES: tuple[str, ...] = (
    "log_basis_bps",
    "spot_lead_4h_bps",
    "carry_composite_bps",
    "dvol_vrp_spread",
    "dvol_chg_24h_pct",
    "sa_log_har_spillover",
    "vatsm_signal",
    "donchian_combo_signal",
    "keltner_breakout_oi_signal",
    "confirmed_flush_reclaim_signal",
    "pair_spread_z_link_aave",
    "pair_spread_z_bnb_btc",
)


def compute_pair_spread_mad_z(
    t0_ms_arr: np.ndarray,
    *,
    ts_a: np.ndarray,
    close_a: np.ndarray,
    ts_b: np.ndarray,
    close_b: np.ndarray,
    step_ms: int = 3_600_000,
    window: int = 720,
) -> np.ndarray:
    """Strictly causal rolling 30d/90d MAD z-score of log pair spread ``ln(P_A / P_B)``."""
    t0 = np.asarray(t0_ms_arr, dtype=np.int64)
    n = len(t0)
    ta = np.asarray(ts_a, dtype=np.int64)
    ca = np.asarray(close_a, dtype=np.float64)
    tb = np.asarray(ts_b, dtype=np.int64)
    cb = np.asarray(close_b, dtype=np.float64)
    if n == 0 or len(ta) < 5 or len(tb) < 5:
        return np.zeros(n, dtype=np.float64)

    # Align B causally onto A's closed grid (ts_b <= ts_a)
    ib_on_a = np.searchsorted(tb, ta, side="right") - 1
    valid = (ib_on_a >= 0) & (ca > 0.0)
    b_aligned = np.where(valid, cb[np.maximum(ib_on_a, 0)], np.nan)
    ok = valid & np.isfinite(b_aligned) & (b_aligned > 0.0)
    log_spread = np.zeros(len(ta), dtype=np.float64)
    log_spread[ok] = np.log(ca[ok] / b_aligned[ok])
    z_grid = _causal_mad_z_series(log_spread, window=max(24, int(window)), floor_std=1e-4, clip=5.0)
    ia = _asof_idx(ta, t0, step_ms)
    out = np.where(ia >= 0, z_grid[np.maximum(ia, 0)], 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_arena_v35_factor_panel(
    t0_ms_arr: np.ndarray,
    *,
    perp_1h_ts: np.ndarray,
    perp_1h_open: np.ndarray,
    perp_1h_high: np.ndarray,
    perp_1h_low: np.ndarray,
    perp_1h_close: np.ndarray,
    spot_1h_ts: np.ndarray,
    spot_1h_close: np.ndarray,
    btc_1h_ts: np.ndarray,
    btc_1h_close: np.ndarray,
    dvol_1h_ts: np.ndarray,
    dvol_1h_close: np.ndarray,
    oi_ts: np.ndarray,
    oi_val: np.ndarray,
    funding_ts: np.ndarray,
    funding_rate: np.ndarray,
    link_1h: tuple[np.ndarray, np.ndarray] | None = None,
    aave_1h: tuple[np.ndarray, np.ndarray] | None = None,
    bnb_1h: tuple[np.ndarray, np.ndarray] | None = None,
    mad_window_hours: int = 720,
) -> dict[str, np.ndarray]:
    """Compute all strictly causal Arena v3.5 factors (365-day crypto annualization, rolling 30d/90d MAD z).

    Every closed 1h bar uses ``ts + 3_600_000 <= t0_ms``; OI & funding use ``ts <= t0_ms``.
    Zero lookahead: mutating any observation with ``ts >= t0_ms`` produces exact ``0.00e+00`` diff.
    """
    t0 = np.asarray(t0_ms_arr, dtype=np.int64)
    n = len(t0)
    HOUR_MS = 3_600_000
    if n == 0:
        return {k: np.zeros(0, dtype=np.float64) for k in ARENA_V35_FACTOR_NAMES}

    p_ts = np.asarray(perp_1h_ts, dtype=np.int64)
    p_o = np.asarray(perp_1h_open, dtype=np.float64)
    p_h = np.asarray(perp_1h_high, dtype=np.float64)
    p_l = np.asarray(perp_1h_low, dtype=np.float64)
    p_c = np.asarray(perp_1h_close, dtype=np.float64)
    s_ts = np.asarray(spot_1h_ts, dtype=np.int64)
    s_c = np.asarray(spot_1h_close, dtype=np.float64)
    b_ts = np.asarray(btc_1h_ts, dtype=np.int64)
    b_c = np.asarray(btc_1h_close, dtype=np.float64)
    dv_ts = np.asarray(dvol_1h_ts, dtype=np.int64)
    dv_c = np.asarray(dvol_1h_close, dtype=np.float64)
    o_ts = np.asarray(oi_ts, dtype=np.int64)
    o_v = np.asarray(oi_val, dtype=np.float64)
    f_ts = np.asarray(funding_ts, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64)

    ip = _asof_idx(p_ts, t0, HOUR_MS)
    is_ = _asof_idx(s_ts, t0, HOUR_MS)
    ib = _asof_idx(b_ts, t0, HOUR_MS)
    idv = _asof_idx(dv_ts, t0, HOUR_MS)
    ioi = _asof_idx(o_ts, t0, 0)
    if_ = _asof_idx(f_ts, t0, 0)

    # Precompute 1h log returns & Garman-Klass variance on perp_1h grid (365-day crypto annualization)
    m_p = len(p_c)
    log_ret_1h = np.zeros(m_p, dtype=np.float64)
    if m_p > 1:
        log_ret_1h[1:] = np.log(np.maximum(p_c[1:], 1e-12) / np.maximum(p_c[:-1], 1e-12))
    gk_var_1h = _gk_variance_loop(p_o, p_h, p_l, p_c) if m_p > 0 else np.zeros(0, dtype=np.float64)

    # BTC 1h log returns for 365-day realized vol (7d) and SA-Log-HAR spillover
    m_b = len(b_c)
    btc_ret_1h = np.zeros(m_b, dtype=np.float64)
    if m_b > 1:
        btc_ret_1h[1:] = np.log(np.maximum(b_c[1:], 1e-12) / np.maximum(b_c[:-1], 1e-12))

    # Precompute causal 1h ATR(20) and EMA(20) for Keltner Breakout
    ema20 = np.zeros(m_p, dtype=np.float64)
    atr20 = np.zeros(m_p, dtype=np.float64)
    if m_p > 0:
        alpha = 2.0 / 21.0
        ema20[0] = p_c[0]
        tr = np.zeros(m_p, dtype=np.float64)
        tr[0] = max(p_h[0] - p_l[0], 0.0)
        for k in range(1, m_p):
            ema20[k] = alpha * p_c[k] + (1.0 - alpha) * ema20[k - 1]
            tr[k] = max(p_h[k] - p_l[k], abs(p_h[k] - p_c[k - 1]), abs(p_l[k] - p_c[k - 1]))
        cs_tr = np.cumsum(tr)
        for k in range(m_p):
            w = min(k + 1, 20)
            atr20[k] = (cs_tr[k] - (cs_tr[k - w] if k >= w else 0.0)) / float(w)

    # Precompute cumulative sum of squared returns for fast O(1) rolling RV windows (24h, 7d=168h, 30d=720h)
    cs_r2 = np.cumsum(log_ret_1h * log_ret_1h) if m_p > 0 else np.zeros(0, dtype=np.float64)
    cs_b2 = np.cumsum(btc_ret_1h * btc_ret_1h) if m_b > 0 else np.zeros(0, dtype=np.float64)

    def _window_sum(cs: np.ndarray, idx: int, win: int) -> float:
        if idx < 0 or len(cs) == 0:
            return 0.0
        lo = idx - win
        return float(cs[idx] - (cs[lo] if lo >= 0 else 0.0))

    log_basis_bps = np.zeros(n, dtype=np.float64)
    spot_lead_4h_bps = np.zeros(n, dtype=np.float64)
    carry_composite_bps = np.zeros(n, dtype=np.float64)
    dvol_vrp_spread = np.zeros(n, dtype=np.float64)
    dvol_chg_24h_pct = np.zeros(n, dtype=np.float64)
    sa_log_har_raw = np.zeros(n, dtype=np.float64)
    vatsm_signal = np.zeros(n, dtype=np.float64)
    donchian_combo_signal = np.zeros(n, dtype=np.float64)
    keltner_breakout_oi_signal = np.zeros(n, dtype=np.float64)
    confirmed_flush_reclaim_signal = np.zeros(n, dtype=np.float64)

    donchian_windows_h = (5 * 24, 10 * 24, 20 * 24, 30 * 24, 60 * 24, 90 * 24)

    for i in range(n):
        kp = int(ip[i])
        ks = int(is_[i])
        kb = int(ib[i])
        kd = int(idv[i])
        ko = int(ioi[i])
        kf = int(if_[i])

        # 1) Log-Basis, Spot-Lead 4h & Carry Composite (b_t + 3 * f_8h)
        if kp >= 0 and ks >= 0 and p_c[kp] > 0.0 and s_c[ks] > 0.0:
            b_bps = math.log(p_c[kp] / s_c[ks]) * 10_000.0
            log_basis_bps[i] = b_bps
            f8_bps = (f_r[kf] * 10_000.0) if kf >= 0 else 0.0
            carry_composite_bps[i] = b_bps + 3.0 * f8_bps
        if kp >= 4 and ks >= 4 and p_c[kp - 4] > 0.0 and s_c[ks - 4] > 0.0:
            s_r4 = math.log(s_c[ks] / s_c[ks - 4]) * 10_000.0
            p_r4 = math.log(p_c[kp] / p_c[kp - 4]) * 10_000.0
            div4 = p_r4 - s_r4
            if (s_r4 > 0.0 and div4 < 0.0) or (s_r4 < 0.0 and div4 > 0.0):
                spot_lead_4h_bps[i] = s_r4

        # 2) Deribit VRP (365-day annualization!) & 24h DVOL change
        if kd >= 0:
            if kd >= 24 and dv_c[kd - 24] > 0.0:
                dvol_chg_24h_pct[i] = (dv_c[kd] / dv_c[kd - 24] - 1.0) * 100.0
            if kb >= 24:
                rv7_sum = _window_sum(cs_b2, kb, min(168, kb))
                eff_days = max(1.0, min(168, kb) / 24.0)
                rv7_ann = math.sqrt((365.0 / eff_days) * max(rv7_sum, 0.0)) * 100.0
                dvol_vrp_spread[i] = dv_c[kd] - rv7_ann

        # 3) SA-Log-HAR Quantile Volatility Spillover (365-day annualization)
        if kp >= 24:
            rv_d = max(_window_sum(cs_r2, kp, 24) * 365.0, 1e-10)
            rv_w = max(_window_sum(cs_r2, kp, min(168, kp)) * (365.0 / max(1.0, min(168, kp) / 24.0)), 1e-10)
            rv_m = max(_window_sum(cs_r2, kp, min(720, kp)) * (365.0 / max(1.0, min(720, kp) / 24.0)), 1e-10)
            btc_spill = 0.0
            if kb >= 24:
                rv_bd = max(_window_sum(cs_b2, kb, 24) * 365.0, 1e-10)
                rv_bw = max(_window_sum(cs_b2, kb, min(168, kb)) * (365.0 / max(1.0, min(168, kb) / 24.0)), 1e-10)
                btc_spill = math.log(rv_bd) - math.log(rv_bw)
            sa_log_har_raw[i] = 0.45 * math.log(rv_d) + 0.30 * math.log(rv_w) + 0.15 * math.log(rv_m) + 0.25 * btc_spill

        # 4) VATSM (Volatility-Adjusted Adaptive Lookback Momentum)
        if kp >= 24:
            vol_short = math.sqrt(max(_window_sum(cs_r2, kp, 24) / 24.0, 1e-10))
            w_long = min(720, kp)
            vol_long = math.sqrt(max(_window_sum(cs_r2, kp, w_long) / max(1, w_long), 1e-10))
            v_ratio = min(1.5, vol_short / max(vol_long, 1e-6))
            l_min, l_max = 12, 168
            l_adapt = int(round(l_min + (l_max - l_min) * max(0.0, 1.0 - min(1.0, v_ratio / 1.5))))
            l_adapt = max(l_min, min(l_adapt, kp))
            ret_l = math.log(p_c[kp] / max(p_c[kp - l_adapt], 1e-12))
            vatsm_signal[i] = float(np.clip(ret_l / max(vol_short * math.sqrt(l_adapt), 1e-5), -5.0, 5.0))

        # 5) Donchian Close-Channel Ensemble (5/10/20/30/60/90d)
        if kp >= 24:
            votes = 0.0
            n_win = 0
            for wh in donchian_windows_h:
                eff_w = min(wh, kp)
                if eff_w < 24:
                    continue
                seg = p_c[kp - eff_w : kp]
                hi_c = float(np.max(seg))
                lo_c = float(np.min(seg))
                span = hi_c - lo_c
                if span > 1e-12:
                    pos = 2.0 * ((p_c[kp] - lo_c) / span) - 1.0  # [-1, +1]
                    votes += float(np.clip(pos, -1.0, 1.0))
                    n_win += 1
            if n_win > 0:
                donchian_combo_signal[i] = votes / float(n_win)

        # 6) Keltner Channel Breakout + OI Confirmation
        if kp >= 20 and atr20[kp] > 0.0:
            upper_kc = ema20[kp] + 2.0 * atr20[kp]
            lower_kc = ema20[kp] - 2.0 * atr20[kp]
            doi_4h = 0.0
            if ko >= 4 and o_v[ko - 4] > 0.0:
                doi_4h = (o_v[ko] / o_v[ko - 4] - 1.0) * 100.0
            if p_c[kp] > upper_kc and doi_4h >= 0.0:
                keltner_breakout_oi_signal[i] = min(3.0, (p_c[kp] - upper_kc) / atr20[kp] + 0.5)
            elif p_c[kp] < lower_kc and doi_4h >= 0.0:
                keltner_breakout_oi_signal[i] = -min(3.0, (lower_kc - p_c[kp]) / atr20[kp] + 0.5)

        # 7) Confirmed Liquidation Flush Reclaim (Dashyan 2026)
        if kp >= 24:
            gk_win = gk_var_1h[max(0, kp - 168) : kp]
            sig_gk = math.sqrt(max(float(np.mean(gk_win)) if len(gk_win) else 1e-8, 1e-8))
            flush_z = log_ret_1h[kp] / max(sig_gk, 1e-4)
            # 1h OI change (works for both 15m and 1h OI series by searching ts <= t_oi - 1h)
            doi_1h_pct = 0.0
            if ko >= 1:
                k_prev = int(np.searchsorted(o_ts, o_ts[ko] - HOUR_MS, side="right")) - 1
                if k_prev >= 0 and o_v[k_prev] > 0.0:
                    doi_1h_pct = (o_v[ko] / o_v[k_prev] - 1.0) * 100.0
            rv_24 = max(_window_sum(cs_r2, kp, 24), 1e-10)
            jump_ratio = (log_ret_1h[kp] * log_ret_1h[kp]) / rv_24
            bar_rng = max(p_h[kp] - p_l[kp], 1e-12)
            close_pos = (p_c[kp] - p_l[kp]) / bar_rng
            if (
                flush_z <= -2.5
                and doi_1h_pct <= -2.0
                and jump_ratio >= 0.35
                and close_pos >= 0.40
                and spot_lead_4h_bps[i] > 0.0
            ):
                confirmed_flush_reclaim_signal[i] = min(5.0, abs(flush_z) * close_pos)

    sa_log_har_spillover = _causal_mad_z_series(
        sa_log_har_raw, window=max(24, int(mad_window_hours)), floor_std=0.05, clip=5.0
    )

    pair_spread_z_link_aave = (
        compute_pair_spread_mad_z(
            t0,
            ts_a=link_1h[0],
            close_a=link_1h[1],
            ts_b=aave_1h[0],
            close_b=aave_1h[1],
            step_ms=HOUR_MS,
            window=mad_window_hours,
        )
        if (link_1h is not None and aave_1h is not None)
        else np.zeros(n, dtype=np.float64)
    )
    pair_spread_z_bnb_btc = (
        compute_pair_spread_mad_z(
            t0,
            ts_a=bnb_1h[0],
            close_a=bnb_1h[1],
            ts_b=b_ts,
            close_b=b_c,
            step_ms=HOUR_MS,
            window=mad_window_hours,
        )
        if (bnb_1h is not None and len(b_ts) > 0)
        else np.zeros(n, dtype=np.float64)
    )

    out = {
        "log_basis_bps": log_basis_bps,
        "spot_lead_4h_bps": spot_lead_4h_bps,
        "carry_composite_bps": carry_composite_bps,
        "dvol_vrp_spread": dvol_vrp_spread,
        "dvol_chg_24h_pct": dvol_chg_24h_pct,
        "sa_log_har_spillover": sa_log_har_spillover,
        "vatsm_signal": vatsm_signal,
        "donchian_combo_signal": donchian_combo_signal,
        "keltner_breakout_oi_signal": keltner_breakout_oi_signal,
        "confirmed_flush_reclaim_signal": confirmed_flush_reclaim_signal,
        "pair_spread_z_link_aave": pair_spread_z_link_aave,
        "pair_spread_z_bnb_btc": pair_spread_z_bnb_btc,
    }
    for k, arr in out.items():
        out[k] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return out


__all__ = [
    "ARENA_V35_FACTOR_NAMES",
    "EXIT_CAUTION_ONLY_FEATURES",
    "HAS_NUMBA",
    "OFF_OHLCV_FACTOR_NAMES",
    "classify_anti_retail_interaction",
    "compute_arena_v35_factor_panel",
    "compute_bb_kc_squeeze",
    "compute_bns_semivariance_and_jump",
    "compute_btc_vol_quantile_spillover",
    "compute_cross_exchange_lead_lag",
    "compute_cross_sectional_funding_z",
    "compute_cusum_bar_trigger",
    "compute_flush_reversion_tail_z",
    "compute_funding_window_state",
    "compute_gk_yz_vol_ratio",
    "compute_hawkes_intensity_ratio",
    "compute_kyle_lambda_and_vpin_proxy",
    "compute_log_basis_carry_factor",
    "compute_mlofi_step",
    "compute_off_ohlcv_factor_panel",
    "compute_oi_price_quadrant",
    "compute_oi_to_depth2_fragility",
    "compute_orderbook_slope_and_depletion",
    "compute_pair_spread_mad_z",
    "compute_perp_spot_divergence",
    "compute_regime_physics",
    "compute_stoikov_microprice_drift",
    "compute_trade_sign_ac1",
    "compute_vpin_from_trades",
    "detect_orderbook_absorption",
    "robust_zscore",
]
