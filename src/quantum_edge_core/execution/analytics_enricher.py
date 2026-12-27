"""Market analytics enricher integrating liqmap (with real OI & dedup), orderflow, composite_signal, and BtcBetaMetrics.

Strictly read-only and fail-soft:
- Zero exchange mutations (never places or cancels orders).
- Zero array/byte truncation.
- Strictly causal OI alignment (asof <= bar_ts, zero future leakage) + LiqMap level deduplication.
- Independent fail-soft isolation per analytics module (liqmap, orderflow, composite_signal).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
import math
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.composite_signal.backtest import _score_bucket
from tools.composite_signal.cli import _load_confidence as _load_composite_confidence
from tools.composite_signal.engine import calculate_composite_score
from tools.liqmap.cli import (
    _bucket as _liq_bucket,
    _dist_bucket as _liq_dist_bucket,
    _interpret as _liq_interpret,
    _load_confidence as _load_liq_confidence,
)
from tools.liqmap.model import build_heatmap, classify_regime
from tools.orderflow.detectors import (
    detect_absorption,
    detect_book_imbalance,
    detect_icebergs,
    detect_layering,
    detect_liquidity_grab,
    detect_spoofing,
    detect_trades_delta,
    detect_trades_delta_usd,
)


@dataclass(frozen=True, slots=True)
class BtcBetaMetrics:
    """Rolling cross-sectional beta, correlation, and idiosyncratic residual alpha vs BTCUSDT."""

    beta_to_btc: float = 1.0
    corr_to_btc: float = 0.0
    resid_alpha_last_bps: float = 0.0
    resid_alpha_4h_bps: float = 0.0
    sample_bars: int = 0


def _extract_ts_close_pairs(
    series: Sequence[Any] | np.ndarray,
    timestamps: Sequence[Any] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract aligned (timestamps, closes, has_timestamps) from raw closes or OHLCV rows."""
    if timestamps is not None:
        ts_arr = np.asarray(timestamps, dtype=np.int64)
        cl_arr = np.asarray(series, dtype=np.float64)
        n = min(len(ts_arr), len(cl_arr))
        ts_arr = ts_arr[:n]
        cl_arr = cl_arr[:n]
        mask = np.isfinite(cl_arr) & (cl_arr > 0)
        return ts_arr[mask], cl_arr[mask], True

    if isinstance(series, Sequence) and len(series) > 0:
        first = series[0]
        if isinstance(first, Mapping) and ("close" in first):
            ts_list: list[int] = []
            cl_list: list[float] = []
            for row in series:
                if not isinstance(row, Mapping):
                    continue
                t_raw = row.get("ts") if row.get("ts") is not None else row.get("timestamp")
                c_raw = row.get("close")
                if t_raw is None or c_raw is None:
                    continue
                c_val = float(c_raw)
                if math.isfinite(c_val) and c_val > 0:
                    ts_list.append(int(t_raw))
                    cl_list.append(c_val)
            return np.asarray(ts_list, dtype=np.int64), np.asarray(cl_list, dtype=np.float64), True
        if isinstance(first, (list, tuple)) and len(first) >= 5:
            ts_list = []
            cl_list = []
            for row in series:
                if not isinstance(row, (list, tuple)) or len(row) < 5:
                    continue
                c_val = float(row[4])
                if math.isfinite(c_val) and c_val > 0:
                    ts_list.append(int(row[0]))
                    cl_list.append(c_val)
            return np.asarray(ts_list, dtype=np.int64), np.asarray(cl_list, dtype=np.float64), True

    cl_arr = np.asarray(series, dtype=np.float64)
    cl_arr = cl_arr[np.isfinite(cl_arr) & (cl_arr > 0)]
    return np.arange(len(cl_arr), dtype=np.int64), cl_arr, False


def compute_btc_beta(
    asset_closes: Sequence[Any] | np.ndarray,
    btc_closes: Sequence[Any] | np.ndarray,
    *,
    window: int = 96,
    bars_4h: int = 16,
    asset_timestamps: Sequence[Any] | np.ndarray | None = None,
    btc_timestamps: Sequence[Any] | np.ndarray | None = None,
) -> BtcBetaMetrics:
    """Compute causal rolling beta, correlation, 1-bar & 4h residual alpha (bps).

    When timestamped OHLCV rows or explicit timestamp arrays are supplied, executes a
    strict timestamp inner-join (`int(ts)`) so missing bars in either series never
    corrupt covariance or residual alpha.
    """
    ts_a, a_vals, has_ts_a = _extract_ts_close_pairs(asset_closes, asset_timestamps)
    ts_b, b_vals, has_ts_b = _extract_ts_close_pairs(btc_closes, btc_timestamps)

    if has_ts_a and has_ts_b:
        map_a = {int(t): float(c) for t, c in zip(ts_a, a_vals)}
        map_b = {int(t): float(c) for t, c in zip(ts_b, b_vals)}
        common_ts = sorted(set(map_a.keys()).intersection(map_b.keys()))
        if len(common_ts) < 10:
            return BtcBetaMetrics()
        a_aligned = np.asarray([map_a[t] for t in common_ts], dtype=np.float64)
        b_aligned = np.asarray([map_b[t] for t in common_ts], dtype=np.float64)
    else:
        m = min(len(a_vals), len(b_vals))
        if m < 10:
            return BtcBetaMetrics()
        a_aligned = a_vals[-m:]
        b_aligned = b_vals[-m:]

    r_a = np.diff(np.log(np.maximum(a_aligned, 1e-12)))
    r_b = np.diff(np.log(np.maximum(b_aligned, 1e-12)))
    w = min(len(r_a), max(8, int(window)))
    ra_w = r_a[-w:]
    rb_w = r_b[-w:]

    var_b = float(np.var(rb_w))
    std_a = float(np.std(ra_w))
    std_b = float(np.std(rb_w))

    if var_b > 1e-12 and std_b > 1e-8:
        cov_ab = float(np.mean((ra_w - np.mean(ra_w)) * (rb_w - np.mean(rb_w))))
        beta = float(np.clip(cov_ab / var_b, -3.0, 5.0))
        corr = (
            float(np.clip(cov_ab / max(std_a * std_b, 1e-12), -1.0, 1.0))
            if std_a > 1e-8
            else 0.0
        )
    else:
        beta = 1.0
        corr = 0.0

    resid_last = float((r_a[-1] - beta * r_b[-1]) * 10_000.0)
    k4 = min(len(r_a), max(1, int(bars_4h)))
    cum_a_4h = float(np.sum(r_a[-k4:]))
    cum_b_4h = float(np.sum(r_b[-k4:]))
    resid_4h = float((cum_a_4h - beta * cum_b_4h) * 10_000.0)

    return BtcBetaMetrics(
        beta_to_btc=round(beta, 4),
        corr_to_btc=round(corr, 4),
        resid_alpha_last_bps=round(resid_last, 2),
        resid_alpha_4h_bps=round(resid_4h, 2),
        sample_bars=w,
    )


def _parse_oi_history_points(oi_history: Any) -> list[tuple[float, float]]:
    if not isinstance(oi_history, Sequence) or isinstance(oi_history, (str, bytes)):
        return []
    by_ts: dict[float, float] = {}
    for item in oi_history:
        ts_val: float | None = None
        oi_val: float | None = None
        if isinstance(item, Mapping):
            raw_t = item.get("ts") if item.get("ts") is not None else item.get("timestamp")
            raw_o = (
                item.get("oi")
                if item.get("oi") is not None
                else (
                    item.get("open_interest")
                    if item.get("open_interest") is not None
                    else item.get("openInterest")
                )
            )
            try:
                ts_val = float(raw_t) if raw_t is not None else None
                oi_val = float(raw_o) if raw_o is not None else None
            except (TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                ts_val = float(item[0])
                oi_val = float(item[1])
            except (TypeError, ValueError):
                continue
        if ts_val is not None and oi_val is not None and np.isfinite(ts_val) and np.isfinite(oi_val) and oi_val > 0:
            # Normalize Unix seconds -> milliseconds so asof alignment matches ms OHLCV bars
            if 1e9 <= ts_val < 1e12:
                ts_val = ts_val * 1000.0
            by_ts[ts_val] = oi_val
    return sorted(by_ts.items(), key=lambda p: p[0])


def align_oi_series_to_ohlcv(
    ohlcv_rows: Sequence[Any],
    oi_history: Sequence[Any] | None,
) -> list[float] | None:
    """Strictly causal asof (oi_ts <= bar_ts) alignment of OI to OHLCV bars.

    Returns ``None`` when fewer than 5 OHLCV bars have a valid causal OI observation.
    """
    norm_bars = _normalize_ohlcv_bars(ohlcv_rows)
    if len(norm_bars) < 10:
        return None
    pts = _parse_oi_history_points(oi_history)
    if len(pts) < 2:
        return None

    oi_ts = np.array([p[0] for p in pts], dtype=np.float64)
    oi_vals = np.array([p[1] for p in pts], dtype=np.float64)

    aligned: list[float] = []
    valid_count = 0
    for row in norm_bars:
        bar_t = float(row[0])
        if 1e9 <= bar_t < 1e12:
            bar_t = bar_t * 1000.0
        # searchsorted(..., side="right") - 1 gives largest index with oi_ts[idx] <= bar_t
        idx = int(np.searchsorted(oi_ts, bar_t, side="right")) - 1
        if idx >= 0:
            aligned.append(float(oi_vals[idx]))
            valid_count += 1
        else:
            aligned.append(float("nan"))

    if valid_count < 5:
        return None
    return aligned


def _build_paired_oi_series(
    ohlcv_rows: Sequence[Sequence[float]],
    aligned_oi: Sequence[float] | None,
) -> list[tuple[float, float]] | None:
    if aligned_oi is None or len(aligned_oi) != len(ohlcv_rows):
        return None
    paired = [
        (float(row[0]), float(val))
        for row, val in zip(ohlcv_rows, aligned_oi)
        if val is not None and np.isfinite(val) and float(val) > 0
    ]
    return paired if len(paired) >= 5 else None


def _compute_oi_deltas_from_history(
    oi_current: float | None,
    oi_history: Any,
) -> tuple[float | None, float | None, int]:
    pts = _parse_oi_history_points(oi_history)
    n_pts = len(pts)
    if n_pts == 0:
        return None, None, 0
    cur_val = float(oi_current) if (oi_current is not None and float(oi_current) > 0) else float(pts[-1][1])
    cur_ts = float(pts[-1][0])
    oi_ts = np.array([p[0] for p in pts], dtype=np.float64)
    oi_vals = np.array([p[1] for p in pts], dtype=np.float64)

    def _delta_at_lag_ms(lag_ms: float) -> float | None:
        target_ts = cur_ts - lag_ms
        idx = int(np.searchsorted(oi_ts, target_ts, side="right")) - 1
        if idx < 0:
            return None
        base_oi = float(oi_vals[idx])
        if base_oi <= 0:
            return None
        return round((cur_val - base_oi) / base_oi * 100.0, 3)

    return _delta_at_lag_ms(3_600_000.0), _delta_at_lag_ms(14_400_000.0), n_pts


def _to_ccxt_swap_symbol(symbol: str) -> str:
    sym = symbol.strip()
    if "/" in sym:
        return sym
    upper = sym.upper()
    if upper.endswith("USDT") and len(upper) > 4:
        return f"{upper[:-4]}/USDT:USDT"
    return upper


def _normalize_ohlcv_bars(bars: Sequence[Any]) -> list[list[float]]:
    rows: list[list[float]] = []
    for bar in bars or []:
        if isinstance(bar, Mapping):
            ts = bar.get("ts") if bar.get("ts") is not None else bar.get("timestamp")
            if ts is None:
                continue
            rows.append(
                [
                    float(ts),
                    float(bar["open"]),
                    float(bar["high"]),
                    float(bar["low"]),
                    float(bar["close"]),
                    float(bar.get("volume", 0.0)),
                ]
            )
        elif isinstance(bar, (list, tuple)) and len(bar) >= 6:
            rows.append([float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4]), float(bar[5])])
    rows.sort(key=lambda r: r[0])
    return rows


def _select_timeframe(
    ohlcv_by_tf: Mapping[str, Sequence[Any]],
    preferred: Sequence[str],
    min_bars: int,
) -> tuple[str | None, list[list[float]]]:
    if not isinstance(ohlcv_by_tf, Mapping):
        return None, []
    for tf in preferred:
        if tf in ohlcv_by_tf:
            rows = _normalize_ohlcv_bars(ohlcv_by_tf[tf])
            if len(rows) >= min_bars:
                return tf, rows
    for tf, raw in ohlcv_by_tf.items():
        rows = _normalize_ohlcv_bars(raw)
        if len(rows) >= min_bars:
            return str(tf), rows
    return None, []


def _deduplicate_liqmap_zones(
    zones: Sequence[Mapping[str, Any]],
    *,
    current_regime: str,
) -> list[dict[str, Any]]:
    """Merge duplicate rounded price levels per side (keep max intensity/conf, sum volume)."""
    merged_by_key: dict[tuple[str, float], dict[str, Any]] = {}
    for raw_z in zones:
        z = dict(raw_z)
        side = str(z.get("side") or "")
        price = float(z["price"])
        key = (side, price)
        existing = merged_by_key.get(key)
        if existing is None:
            merged_by_key[key] = z
            continue

        if float(z.get("intensity") or 0.0) > float(existing.get("intensity") or 0.0):
            existing["intensity"] = float(z["intensity"])
            existing["dist_pct"] = z.get("dist_pct", existing.get("dist_pct"))
        if existing.get("volume") is not None or z.get("volume") is not None:
            existing["volume"] = round(
                float(existing.get("volume") or 0.0) + float(z.get("volume") or 0.0), 6
            )
        b = _liq_bucket(existing["intensity"])
        d = _liq_dist_bucket(existing["dist_pct"])
        new_conf = (
            _load_liq_confidence(current_regime, d, b, side) if (b and d) else None
        )
        old_conf = existing.get("confidence")
        z_conf = z.get("confidence")
        cands = [c for c in (old_conf, z_conf, new_conf) if isinstance(c, (int, float))]
        existing["confidence"] = max(cands) if cands else (new_conf or old_conf)

    # Secondary guard: if opposite sides ever rounded onto the exact same price, keep higher intensity
    by_price: dict[float, dict[str, Any]] = {}
    for z in merged_by_key.values():
        p = float(z["price"])
        prev = by_price.get(p)
        if prev is None or float(z.get("intensity") or 0.0) > float(prev.get("intensity") or 0.0):
            by_price[p] = z

    deduped = list(by_price.values())
    deduped.sort(key=lambda item: float(item.get("intensity") or 0.0), reverse=True)
    return deduped


def _compute_liqmap_section(
    symbol: str,
    ohlcv_by_tf: Mapping[str, Sequence[Any]],
    derivatives: Mapping[str, Any] | None = None,
    tick_size: float | None = None,
) -> dict[str, Any]:
    tf_used, ohlcv_rows = _select_timeframe(
        ohlcv_by_tf,
        preferred=("1h", "15m", "4h", "5m", "1m"),
        min_bars=10,
    )
    if not tf_used or len(ohlcv_rows) < 10:
        raise ValueError("Insufficient OHLCV bars (need >= 10) for liqmap heatmap")

    oi_hist = (derivatives or {}).get("oi_history")
    aligned_oi = align_oi_series_to_ohlcv(ohlcv_rows, oi_hist)
    paired_oi = _build_paired_oi_series(ohlcv_rows, aligned_oi)
    if paired_oi is None:
        # When live RAM OI buffer covers < 5 1h bars (e.g. 2h session with 77 90s samples),
        # pass raw normalized ms OI series if >= 5 points overlap the OHLCV window so LiqMap uses real OI.
        raw_pts = _parse_oi_history_points(oi_hist)
        first_bar_ts = float(ohlcv_rows[0][0])
        if 1e9 <= first_bar_ts < 1e12:
            first_bar_ts *= 1000.0
        overlapping = [(t, v) for (t, v) in raw_pts if t >= first_bar_ts]
        if len(overlapping) >= 5:
            paired_oi = overlapping
    used_real_oi = paired_oi is not None

    from quantum_edge_core.execution.venue_profile import build_venue_profile
    eff_tick = tick_size
    if eff_tick is None or float(eff_tick) <= 0:
        eff_tick = float(build_venue_profile("BINGX_MAINNET").get_spec(symbol).tick_size)
    funding_z = float((derivatives or {}).get("funding_z") or 0.0)
    atr_1d_pct = (derivatives or {}).get("atr_1d_pct")

    hm = build_heatmap(
        ohlcv_rows,
        price_bins=140,
        oi_series=paired_oi,
        symbol=symbol,
        tick_size=eff_tick,
        funding_z=funding_z,
        atr_1d_pct=float(atr_1d_pct) if atr_1d_pct is not None else None,
    )
    current_regime = classify_regime(ohlcv_rows, len(ohlcv_rows))
    last_price = float(hm["meta"]["last_price"])
    price_decimals = 6 if last_price < 1.0 else (4 if last_price < 100.0 else 2)

    raw_zones: list[dict[str, Any]] = []
    centers = hm["price_levels"]
    for raw_zone in hm["zones"]:
        z = dict(raw_zone)
        b = _liq_bucket(z["intensity"])
        d = _liq_dist_bucket(z["dist_pct"])
        z["confidence"] = (
            _load_liq_confidence(current_regime, d, b, z["side"]) if (b and d) else None
        )
        raw_zones.append(z)

    zones = _deduplicate_liqmap_zones(raw_zones, current_regime=current_regime)
    for zone in zones:
        zone["calibrated_confidence"] = zone.get("confidence")
        zone.update(classify_pava_liqmap_distance(zone.get("dist_pct"),zone["calibrated_confidence"]))
    longs = [z for z in zones if z["side"] == "LONG_LIQ"]
    shorts = [z for z in zones if z["side"] == "SHORT_LIQ"]
    nearest_long = max(longs, key=lambda z: z["price"]) if longs else None
    nearest_short = min(shorts, key=lambda z: z["price"]) if shorts else None
    strongest = max(zones, key=lambda z: z["intensity"]) if zones else None
    summary = _liq_interpret(last_price, nearest_long, nearest_short, strongest)

    return {
        "status": "OK",
        "symbol": symbol,
        "timeframe": tf_used,
        "regime": current_regime,
        "last_price": round(last_price, price_decimals),
        "source_type": "SYNTHETIC_HEURISTIC",
        "funding_rate": (derivatives or {}).get("funding_rate"),
        "open_interest": (derivatives or {}).get("open_interest"),
        "used_real_oi": used_real_oi,
        "oi_series_points": len(paired_oi) if paired_oi is not None else 0,
        "oi_series": [[t, v] for (t, v) in paired_oi] if paired_oi is not None else [],
        "zones": zones,
        "recent_sweeps_3h": hm["recent_sweeps_3h"],
        "nearest_long_liq": nearest_long,
        "nearest_short_liq": nearest_short,
        "strongest_zone": strongest,
        "meta": hm["meta"],
        "price_levels": hm["price_levels"],
        "current_profile": hm["current_profile"],
        "summary": summary,
        "error": None,
    }


def _extract_valid_trade_events(raw_trades: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_trades, (list, tuple)):
        return []
    events: list[dict[str, Any]] = []
    for item in raw_trades:
        if not isinstance(item, Mapping):
            continue
        price = item.get("price")
        amount = item.get("amount")
        side = str(item.get("side") or "").lower()
        ts = item.get("timestamp")
        if price is None or amount is None or side not in ("buy", "sell"):
            continue
        try:
            events.append(
                {
                    "type": "trade",
                    "timestamp": int(ts) if ts is not None else 0,
                    "price": float(price),
                    "amount": float(amount),
                    "side": side,
                }
            )
        except (TypeError, ValueError):
            continue
    events.sort(key=lambda e: e["timestamp"])
    return events


def _compute_ohlcv_intrabar_delta(ohlcv_rows: Sequence[Sequence[float]], lookback: int = 20) -> float:
    recent = ohlcv_rows[-lookback:] if len(ohlcv_rows) > lookback else ohlcv_rows
    cvd = 0.0
    for _, o, h, l, c, v in recent:
        span = h - l
        if span > 0:
            buy_frac = (c - l) / span
            cvd += v * (2.0 * buy_frac - 1.0)
        elif c > o:
            cvd += v
        elif c < o:
            cvd -= v
    return cvd


def _compute_orderflow_section(
    symbol: str,
    ohlcv_by_tf: Mapping[str, Sequence[Any]],
    orderbook: Mapping[str, Any],
    client: Any = None,
) -> tuple[dict[str, Any], int]:
    provider_gets = 0
    if not isinstance(orderbook, Mapping):
        raise ValueError("Orderbook must be a mapping")

    bids = [[float(p), float(s)] for p, s in (orderbook.get("bids") or [])]
    asks = [[float(p), float(s)] for p, s in (orderbook.get("asks") or [])]
    if not bids and not asks:
        raise ValueError("Orderbook has empty bids and asks")

    book_ts = int(orderbook.get("timestamp") or 0)
    book_snap = {
        "type": "book",
        "timestamp": book_ts,
        "bids": bids,
        "asks": asks,
    }

    imb_top10 = float(detect_book_imbalance(book_snap, depth=10))
    full_depth = max(len(bids), len(asks), 1)
    imb_full = float(detect_book_imbalance(book_snap, depth=full_depth))
    layering = detect_layering(book_snap, large_mult=3.0)

    bid_vol_top10 = sum(s for _, s in bids[:10])
    ask_vol_top10 = sum(s for _, s in asks[:10])
    bid_vol_total = sum(s for _, s in bids)
    ask_vol_total = sum(s for _, s in asks)

    trade_events = _extract_valid_trade_events(orderbook.get("trades"))
    if not trade_events and client is not None and hasattr(client, "fetch_trades"):
        try:
            fetched = client.fetch_trades(_to_ccxt_swap_symbol(symbol), limit=100)
            parsed = _extract_valid_trade_events(fetched)
            if parsed:
                provider_gets += 1
                trade_events = parsed
        except Exception:
            trade_events = []

    window_coverage_sec = 0.0
    cvd_windows: dict[str, float | None] = {"5m": None, "15m": None, "1h": None}
    z_cvd_5m: float | None = None
    delta_short_proxy: float = 0.0
    cvd_usd_window = 0.0
    cvd_ratio_60s = 0.0
    abs_hits: list[dict[str, Any]] = []
    absorption_score = 0.0
    absorption_side = "NONE"

    # Build multi-snapshot book history for iceberg/spoofing detectors (BUG-01)
    raw_recent_books = orderbook.get("recent_books") or []
    hist_books: list[dict[str, Any]] = []
    for rb in raw_recent_books:
        if isinstance(rb, Mapping) and (rb.get("bids") or rb.get("asks")):
            hist_books.append(
                {
                    "type": "book",
                    "timestamp": int(rb.get("timestamp") or book_ts),
                    "bids": [[float(p), float(s)] for p, s in (rb.get("bids") or [])],
                    "asks": [[float(p), float(s)] for p, s in (rb.get("asks") or [])],
                }
            )
    if not hist_books:
        hist_books = [book_snap]

    upstream_of = orderbook.get("orderflow") if isinstance(orderbook.get("orderflow"), Mapping) else {}
    wall_age_opt = None
    if upstream_of:
        ages = [
            float(a)
            for a in (upstream_of.get("nearest_bid_wall_age_sec"), upstream_of.get("nearest_ask_wall_age_sec"))
            if a is not None
        ]
        wall_age_opt = max(ages) if ages else None

    if trade_events:
        first_ts = int(trade_events[0]["timestamp"] or 0)
        last_ts = int(trade_events[-1]["timestamp"] or book_ts or 0)
        if first_ts > 0 and last_ts >= first_ts:
            window_coverage_sec = round((last_ts - first_ts) / 1000.0, 2)
        if book_snap["timestamp"] <= 0:
            book_snap["timestamp"] = first_ts
        events = sorted([*hist_books, *trade_events], key=lambda e: int(e.get("timestamp") or 0))
        signed_vols = [
            float(t["amount"]) * (1.0 if t["side"] == "buy" else -1.0)
            for t in trade_events
        ]
        delta_short_proxy = float(sum(signed_vols))
        cvd_usd_window, cvd_ratio_60s = detect_trades_delta_usd(events, window_ms=60_000)
        tick_sz = float(orderbook.get("tick_size") or 0.01)
        abs_hits = detect_absorption(events, tick_size=tick_sz, wall_age_sec=wall_age_opt)
        if abs_hits:
            best_abs = max(abs_hits, key=lambda h: float(h.get("absorption_score") or 0.0))
            absorption_score = float(best_abs.get("absorption_score") or 0.0)
            absorption_side = str(best_abs.get("absorption_side") or "NONE")
        # Honest timestamp-windowed CVD only when coverage meets each horizon threshold
        for w_label, w_ms, min_cov_s in (("5m", 300_000, 240.0), ("15m", 900_000, 720.0), ("1h", 3_600_000, 2700.0)):
            if window_coverage_sec >= min_cov_s and last_ts > 0:
                w_val = float(detect_trades_delta(events, window_ms=w_ms))
                cvd_windows[w_label] = round(w_val, 6)
        if cvd_windows["5m"] is not None:
            tot_v_5m = sum(
                float(t["amount"])
                for t in trade_events
                if last_ts - int(t["timestamp"] or 0) <= 300_000
            )
            z_cvd_5m = round(cvd_windows["5m"] / max(tot_v_5m, 1e-9) * 3.0, 4)
            cvd_val = float(cvd_windows["5m"])
            delta_source = "trades_tape_windowed"
        else:
            cvd_val = delta_short_proxy
            delta_source = "trades_tape_short_sample"
        icebergs = detect_icebergs(events)
        spoofing = detect_spoofing(events)
        grabs = detect_liquidity_grab(events)
    else:
        tf_fast, fast_rows = _select_timeframe(
            ohlcv_by_tf,
            preferred=("1m", "5m", "15m", "1h", "4h"),
            min_bars=1,
        )
        if fast_rows and len(fast_rows) >= 2:
            window_coverage_sec = round(max(0.0, (float(fast_rows[-1][0]) - float(fast_rows[0][0])) / 1000.0), 2)
        cvd_val = float(_compute_ohlcv_intrabar_delta(fast_rows, lookback=20)) if fast_rows else 0.0
        delta_short_proxy = cvd_val
        icebergs = detect_icebergs(hist_books) if len(hist_books) >= 2 else []
        spoofing = detect_spoofing(hist_books) if len(hist_books) >= 2 else []
        grabs = []
        delta_source = f"ohlcv_{tf_fast or 'na'}_clv_proxy"

    # Prefer live upstream Mainnet WS microstructure metrics when present
    if upstream_of:
        if upstream_of.get("cvd_ratio_60s") is not None and not trade_events:
            cvd_ratio_60s = float(upstream_of["cvd_ratio_60s"])
        if upstream_of.get("absorption_score") is not None and absorption_score == 0.0:
            absorption_score = float(upstream_of["absorption_score"])
            absorption_side = str(upstream_of.get("absorption_side") or "NONE")

    bias = "BID_DOMINANT" if imb_top10 > 0.1 else ("ASK_DOMINANT" if imb_top10 < -0.1 else "BALANCED")
    summary = (
        f"{bias}: imbalance_top10={imb_top10:+.4f}, imbalance_full={imb_full:+.4f}, "
        f"cvd_or_delta={cvd_val:+.4f} ({delta_source}, cov={window_coverage_sec:.0f}s), "
        f"layers(bid={layering['bids_layers']}, ask={layering['asks_layers']})."
    )

    return (
        {
            "status": "OK",
            "metrics": {
                "imbalance_top10": round(imb_top10, 6),
                "imbalance_full": round(imb_full, 6),
                "bid_vol_top10": round(bid_vol_top10, 6),
                "ask_vol_top10": round(ask_vol_top10, 6),
                "bid_vol_total": round(bid_vol_total, 6),
                "ask_vol_total": round(ask_vol_total, 6),
                "bid_levels_count": len(bids),
                "ask_levels_count": len(asks),
                "layering": layering,
                "icebergs": icebergs,
                "spoofing": spoofing,
                "liquidity_grabs": grabs,
                "absorption_hits": abs_hits,
                "absorption_score": round(absorption_score, 4),
                "absorption_side": absorption_side,
                "cvd_usd_window": round(float(cvd_usd_window), 2),
                "cvd_ratio_60s": round(float(cvd_ratio_60s), 6),
                "trades_sampled": len(trade_events),
                "delta_source": delta_source,
                "cvd_source": delta_source,
                "window_coverage_sec": window_coverage_sec,
                "cvd_windows": cvd_windows,
                "z_cvd_5m": z_cvd_5m,
                "delta_short_proxy": round(delta_short_proxy, 6),
            },
            "imbalance": round(imb_top10, 6),
            "cvd_or_delta": round(cvd_val, 6),
            "cvd_ratio_60s": round(float(cvd_ratio_60s), 6),
            "absorption_score": round(absorption_score, 4),
            "absorption_side": absorption_side,
            "cvd_source": delta_source,
            "window_coverage_sec": window_coverage_sec,
            "summary": summary,
            "error": None,
        },
        provider_gets,
    )


def _compute_composite_section(
    symbol: str,
    ohlcv_by_tf: Mapping[str, Sequence[Any]],
    derivatives: Mapping[str, Any] | None,
    liq_zones: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    tf_used, ohlcv_rows = _select_timeframe(
        ohlcv_by_tf,
        preferred=("1h", "15m", "4h", "5m", "1m"),
        min_bars=55,
    )
    if not tf_used or len(ohlcv_rows) < 55:
        raise ValueError("Insufficient OHLCV bars (need >= 55) for composite_signal")

    df = pd.DataFrame(
        ohlcv_rows,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    df.index = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    funding_raw = (derivatives or {}).get("funding_rate")
    funding_rate = float(funding_raw) if funding_raw is not None else 0.0

    aligned_oi = align_oi_series_to_ohlcv(ohlcv_rows, (derivatives or {}).get("oi_history"))
    paired_oi = _build_paired_oi_series(ohlcv_rows, aligned_oi)

    res = calculate_composite_score(
        df,
        funding_rate=funding_rate,
        oi_series=paired_oi,
        liq_zones=liq_zones,
    )
    score = int(res["score"])
    signal = "LONG" if score >= 40 else ("SHORT" if score <= -40 else "NEUTRAL")
    regime = classify_regime(ohlcv_rows, len(ohlcv_rows))
    bucket = _score_bucket(score)
    confidence = _load_composite_confidence(regime, bucket, signal) if signal != "NEUTRAL" else None

    atr_val = float(res.get("atr", 0.0))
    if np.isnan(atr_val):
        atr_val = 0.0

    return {
        "status": "OK",
        "signal": signal,
        "score": score,
        "components": {
            "symbol": symbol,
            "timeframe": tf_used,
            "regime": regime,
            "score_bucket": bucket,
            "calibrated_confidence": confidence,
            "trend": float(res["trend"]),
            "momentum": float(res["momentum"]),
            "volatility": float(res["volatility"]),
            "volume_flow": float(res["volume_flow"]),
            "liq_map": float(res["liq_map"]),
            "atr": round(atr_val, 6),
            "used_real_oi": paired_oi is not None,
        },
        "error": None,
    }


def compute_market_analytics(
    symbol: str,
    ohlcv_by_tf: dict[str, Any],
    orderbook: dict[str, Any],
    derivatives: dict[str, Any],
    ticker: dict[str, Any] | None = None,
    client: Any = None,
    btc_ohlcv_15m: Sequence[Any] | None = None,
    enable_composite_signal: bool = False,
    *,
    is_sandbox: bool = False,
    avwap_lock: float | None = None,
    now_ms: float | None = None,
    btc_ohlcv_4h: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute untruncated liqmap, orderflow, composite_signal, and market_features with fail-soft isolation."""
    _ = ticker
    extra_provider_gets = 0

    try:
        liqmap_section = _compute_liqmap_section(
            symbol=symbol,
            ohlcv_by_tf=ohlcv_by_tf,
            derivatives=derivatives,
            tick_size=orderbook.get("tick_size"),
        )
    except Exception as exc:
        liqmap_section = {
            "status": "UNAVAILABLE",
            "zones": [],
            "nearest_long_liq": None,
            "nearest_short_liq": None,
            "used_real_oi": False,
            "oi_series_points": 0,
            "summary": None,
            "error": str(exc),
        }

    try:
        orderflow_section, of_gets = _compute_orderflow_section(
            symbol=symbol,
            ohlcv_by_tf=ohlcv_by_tf,
            orderbook=orderbook,
            client=client,
        )
        extra_provider_gets += of_gets
    except Exception as exc:
        orderflow_section = {
            "status": "UNAVAILABLE",
            "metrics": {},
            "imbalance": None,
            "cvd_or_delta": None,
            "summary": None,
            "error": str(exc),
        }

    # BUG-02 fix: compute oi_delta_1h_pct BEFORE compute_liqmap_orderflow_signals()!
    oi_cur_raw = (derivatives or {}).get("open_interest")
    oi_cur = float(oi_cur_raw) if oi_cur_raw is not None else None
    d1h, d4h, hist_pts = _compute_oi_deltas_from_history(
        oi_cur, (derivatives or {}).get("oi_history")
    )
    enriched_derivs = dict(derivatives or {})
    if d1h is not None and enriched_derivs.get("oi_delta_1h_pct") is None:
        enriched_derivs["oi_delta_1h_pct"] = d1h
    if d4h is not None and enriched_derivs.get("oi_delta_4h_pct") is None:
        enriched_derivs["oi_delta_4h_pct"] = d4h

    # Synchronize flow keys for BUG-02 sweep_reclaim evaluation
    of_for_sig = dict(orderbook or {})
    if orderflow_section.get("status") == "OK":
        of_metrics = orderflow_section.get("metrics") or {}
        merged_flow = dict(of_for_sig.get("orderflow") or {})
        merged_flow.setdefault("absorption_score", of_metrics.get("absorption_score", 0.0))
        merged_flow.setdefault("absorption_side", of_metrics.get("absorption_side", "NONE"))
        merged_flow.setdefault("cvd_ratio_60s", of_metrics.get("cvd_ratio_60s", 0.0))
        of_for_sig["orderflow"] = merged_flow

    liqmap_section.update(compute_liqmap_orderflow_signals(liqmap_section, of_for_sig, enriched_derivs))
    liq_sweep_confirmed = bool(liqmap_section.get("liq_sweep_reclaim_confirmed", False))
    liq_zones = (
        liqmap_section.get("zones")
        if liqmap_section.get("status") == "OK"
        else None
    )
    try:
        composite_section = _compute_composite_section(
            symbol=symbol,
            ohlcv_by_tf=ohlcv_by_tf,
            derivatives=enriched_derivs,
            liq_zones=liq_zones,
        ) if enable_composite_signal else {"status": "DISABLED", "score": None, "components": {}, "error": None}
    except Exception as exc:
        composite_section = {
            "status": "UNAVAILABLE",
            "signal": None,
            "score": None,
            "components": {},
            "error": str(exc),
        }

    # 4-quadrant OI-price taxonomy (FEAT_V1)
    from quantum_edge_core.market_data.external_signal_feeds import classify_oi_price_quadrant
    _, px_1h_rows = _select_timeframe(ohlcv_by_tf, preferred=("1h", "15m", "5m"), min_bars=2)
    px_delta_1h_pct: float | None = None
    if len(px_1h_rows) >= 2 and float(px_1h_rows[-2][4]) > 0:
        px_delta_1h_pct = (float(px_1h_rows[-1][4]) - float(px_1h_rows[-2][4])) / float(px_1h_rows[-2][4]) * 100.0
    oi_price_quad = classify_oi_price_quadrant(px_delta_1h_pct, d1h)

    beta_metrics = BtcBetaMetrics(
        beta_to_btc=1.0,
        corr_to_btc=1.0 if symbol.strip().upper() == "BTCUSDT" else 0.0,
    )
    if btc_ohlcv_15m:
        _, asset_15m = _select_timeframe(ohlcv_by_tf, preferred=("15m", "1h", "5m"), min_bars=10)
        btc_rows = _normalize_ohlcv_bars(btc_ohlcv_15m)
        if len(asset_15m) >= 10 and len(btc_rows) >= 10:
            beta_metrics = compute_btc_beta(asset_15m, btc_rows)

    market_features = {
        "symbol": symbol.strip().upper(),
        "oi_current": oi_cur,
        "oi_delta_1h_pct": d1h,
        "oi_delta_4h_pct": d4h,
        "oi_price_quadrant": oi_price_quad,
        "funding_z": float(enriched_derivs.get("funding_z") or 0.0),
        "liq_sweep_reclaim_confirmed": liq_sweep_confirmed,
        "oi_series_points": max(int(liqmap_section.get("oi_series_points") or 0), hist_pts),
        "liqmap_used_real_oi": bool(liqmap_section.get("used_real_oi", False)),
        "beta_to_btc": beta_metrics.beta_to_btc,
        "corr_to_btc": beta_metrics.corr_to_btc,
        "resid_alpha_last_bps": beta_metrics.resid_alpha_last_bps,
        "resid_alpha_4h_bps": beta_metrics.resid_alpha_4h_bps,
    }

    try:
        structural_levels = compute_structural_levels(
            ohlcv_by_tf,
            spread_bps=float((ticker or {}).get("spread_bps") or 0),
            is_sandbox=bool(is_sandbox),
            now_ms=now_ms,
            avwap_lock=avwap_lock,
        )
    except (ValueError, TypeError, KeyError) as exc:
        structural_levels = {"status": "UNAVAILABLE", "error": str(exc)}

    try:
        structural_v3 = compute_promoted_structural_v3(
            symbol=symbol,
            ohlcv_by_tf=ohlcv_by_tf,
            btc_ohlcv_4h=btc_ohlcv_4h,
            now_ms=now_ms,
        )
    except Exception:
        structural_v3 = _empty_structural_v3()

    out_analytics: dict[str, Any] = {
        "liqmap": liqmap_section,
        "orderflow": orderflow_section,
        "market_features": market_features,
        "structural_levels": structural_levels,
        "structural_v3": structural_v3,
        "_provider_gets": extra_provider_gets,
    }
    if enable_composite_signal and composite_section is not None:
        out_analytics["composite_signal"] = composite_section
    return out_analytics


# Canonical alias referenced by Roadmap v2.0 QE-06B
enrich_vst_context = compute_market_analytics


__all__ = [
    "BtcBetaMetrics",
    "align_oi_series_to_ohlcv",
    "compute_btc_beta",
    "compute_market_analytics",
    "compute_promoted_structural_v3",
    "enrich_vst_context",
    "load_frozen_structural_params",
]


def closed_analytics_bars(bars, step_ms, *, now_ms=None):
    """Timestamped bars must be closed. Untimestamped rows are caller-confirmed closed."""
    cutoff = time.time()*1000 if now_ms is None else now_ms
    rows = []
    for bar in bars:
        if isinstance(bar, Mapping):
            ts = bar.get("ts", bar.get("timestamp"))
            row = [ts, bar.get("open", bar["close"]), bar["high"], bar["low"], bar["close"], bar.get("volume", 0)]
        else:
            row = list(bar[:6])
            ts = row[0]
        if ts is None or float(ts) + step_ms <= cutoff:
            if not all(math.isfinite(float(v)) for v in row[1:]) or float(row[5]) < 0:
                raise ValueError("Nonfinite or negative-volume market bar")
            rows.append(row)
    return sorted(rows, key=lambda r: float(r[0] or 0))


@dataclass(slots=True)
class WeightedWelfordVWAP:
    """Volume-weighted population variance, reset at UTC midnight."""
    day_bucket: int | None = None
    sum_w: float = 0.
    mean: float = 0.
    m2: float = 0.
    last_ts_ms: int | None = None

    def update(self, ts_ms, high, low, close, volume) -> dict[str, float]:
        if not all(math.isfinite(float(v)) for v in (ts_ms, high, low, close, volume)):
            raise ValueError("VWAP requires finite observations")
        if self.last_ts_ms is not None and ts_ms <= self.last_ts_ms:
            raise ValueError("VWAP bars must have increasing unique timestamps")
        bucket = int(ts_ms)//86_400_000
        if bucket != self.day_bucket:
            self.day_bucket, self.sum_w, self.mean, self.m2 = bucket, 0., 0., 0.
        self.last_ts_ms = int(ts_ms)
        typical = (high+low+close)/3
        if volume > 0 and typical > 0:
            weight = self.sum_w + volume
            delta = typical-self.mean
            mean = self.mean + volume/weight*delta
            self.m2 += volume*delta*(typical-mean)
            self.sum_w, self.mean = weight, mean
        mean = self.mean if self.sum_w > 0 else close
        std = math.sqrt(max(0.,self.m2/self.sum_w)) if self.sum_w > 0 else 0.
        return dict(vwap_d=mean,vwap_std=std,vwap_z=(close-mean)/std if std>1e-12 else 0.,
                    band_1u=mean+std,band_1l=mean-std,band_2u=mean+2*std,band_2l=mean-2*std)

    @classmethod
    def compute_from_bars(cls, bars_1m, *, now_ms=None) -> dict[str, float]:
        cutoff = time.time()*1000 if now_ms is None else now_ms
        accumulator = cls()
        metrics = {}
        for ts, _, high, low, close, volume in closed_analytics_bars(bars_1m,60000,now_ms=cutoff):
            if ts is None:
                raise ValueError("Daily VWAP requires timestamps")
            if int(ts)//86_400_000 == int(cutoff)//86_400_000:
                metrics = accumulator.update(int(ts),float(high),float(low),float(close),float(volume))
        return metrics


def compute_causal_vbp_poc_swings(bars_15m, bars_1h, *, n_bins=24, now_ms=None):
    if n_bins < 1:
        raise ValueError("Positive bin count required")
    result = dict(poc=None,val=None,vah=None,swing_high_1h=None,swing_low_1h=None)
    rows = closed_analytics_bars(bars_15m,900000,now_ms=now_ms)[-192:]
    if len(rows) >= 20:
        low, high = min(float(r[3]) for r in rows), max(float(r[2]) for r in rows)
        if low == high:
            result.update(poc=low, val=low, vah=high)
        else:
            # Causal full-range VBP: distribute each bar's volume uniformly across all bins spanned by [low, high]
            edges = np.linspace(low, high, n_bins + 1, dtype=np.float64)
            hist = np.zeros(n_bins, dtype=np.float64)
            span = high - low
            for r in rows:
                r_hi = float(r[2])
                r_lo = float(r[3])
                r_vol = max(0.0, float(r[5]))
                if r_vol <= 0.0:
                    continue
                if r_hi < r_lo:
                    r_lo, r_hi = r_hi, r_lo
                lo_idx = int(np.clip(math.floor((r_lo - low) / span * n_bins), 0, n_bins - 1))
                hi_idx = int(np.clip(math.floor((r_hi - low) / span * n_bins), 0, n_bins - 1))
                if hi_idx < lo_idx:
                    lo_idx, hi_idx = hi_idx, lo_idx
                bin_share = r_vol / float(hi_idx - lo_idx + 1)
                hist[lo_idx : hi_idx + 1] += bin_share
            if hist.sum() > 0:
                peak = int(hist.argmax())
                left = right = peak
                volume = hist[peak]
                while volume < .7*hist.sum() and (left>0 or right<n_bins-1):
                    if right<n_bins-1 and (left==0 or hist[right+1] > hist[left-1]):
                        right += 1
                        volume += hist[right]
                    else:
                        left -= 1
                        volume += hist[left]
                result.update(poc=float((edges[peak]+edges[peak+1])/2),
                              val=float(edges[left]),vah=float(edges[right+1]))
    hours = closed_analytics_bars(bars_1h,3600000,now_ms=now_ms)[-48:]
    for i in range(len(hours)-3,1,-1):
        neighbors = hours[i-2:i]+hours[i+1:i+3]
        if result["swing_high_1h"] is None and hours[i][2] > max(r[2] for r in neighbors):
            result["swing_high_1h"] = float(hours[i][2])
        if result["swing_low_1h"] is None and hours[i][3] < min(r[3] for r in neighbors):
            result["swing_low_1h"] = float(hours[i][3])
    return result


def classify_pava_liqmap_distance(dist_pct, calibrated_confidence):
    result = dict(source_type="SYNTHETIC_HEURISTIC",pava_tier="UNAVAILABLE",actionable=False)
    if dist_pct is None or not math.isfinite(float(dist_pct)):
        return result
    confidence = float(calibrated_confidence or 0)
    distance = abs(float(dist_pct))
    tier = "IGNORE_FAR_HEURISTIC"
    if distance <= 1 and confidence >= .75:
        tier = "TIER1_HIGH_CONF_MAGNET"
    elif distance <= 2 and confidence >= .65:
        tier = "TIER2_WORKING_ZONE"
    result.update(pava_tier=tier,actionable=tier!="IGNORE_FAR_HEURISTIC")
    return result


def format_struct_v1_line(symbol, vwap_metrics, avwap_lock, vbp_swings, hedge_trigger_bps):
    def fmt(value):
        return "NA" if value is None else f"{value:.6g}"
    return (f"STRUCT_V1|{symbol}|vwD={fmt(vwap_metrics.get('vwap_d'))},s={fmt(vwap_metrics.get('vwap_std'))},"
            f"z={fmt(vwap_metrics.get('vwap_z'))}|avL={fmt(avwap_lock)}|poc={fmt(vbp_swings.get('poc'))},"
            f"va={fmt(vbp_swings.get('val'))}:{fmt(vbp_swings.get('vah'))}|swH={fmt(vbp_swings.get('swing_high_1h'))},"
            f"swL={fmt(vbp_swings.get('swing_low_1h'))}|hTrig={fmt(hedge_trigger_bps)}bps")


def compute_structural_levels(ohlcv_by_tf, *, spread_bps, is_sandbox=False, now_ms=None, avwap_lock=None):
    from quantum_edge_core.execution.risk_guard import compute_adaptive_hedge_trigger_bps
    rows = closed_analytics_bars(ohlcv_by_tf.get("15m",[]),900000,now_ms=now_ms)
    ranges = [max(float(r[2])-float(r[3]),
                  abs(float(r[2])-float(prev[4])),abs(float(r[3])-float(prev[4])))
              for prev,r in zip(rows,rows[1:])][-14:]
    atr_bps = float(np.mean(ranges))/float(rows[-1][4])*10000 if ranges and rows[-1][4] > 0 else None
    return dict(vwap_metrics=WeightedWelfordVWAP.compute_from_bars(ohlcv_by_tf.get("1m",[]),now_ms=now_ms),
                vbp_swings=compute_causal_vbp_poc_swings(ohlcv_by_tf.get("15m",[]),ohlcv_by_tf.get("1h",[]),now_ms=now_ms),
                avwap_lock=avwap_lock, atr_15m_bps=atr_bps,
                hedge_trigger_bps=compute_adaptive_hedge_trigger_bps(atr_bps,spread_bps,is_sandbox=is_sandbox)
                if atr_bps is not None else None)


def compute_liqmap_orderflow_signals(liqmap, orderbook, derivatives):
    zones = liqmap.get("zones", [])
    long = sum(z["intensity"] for z in zones if z["side"]=="LONG_LIQ" and abs(z["dist_pct"])<=2)
    short = sum(z["intensity"] for z in zones if z["side"]=="SHORT_LIQ" and abs(z["dist_pct"])<=2)
    flow = orderbook.get("orderflow") or orderbook
    oi = derivatives.get("oi_delta_1h_pct")
    swept = liqmap.get("recent_sweeps_3h") or {}
    signal = "NONE"
    if oi is None or oi < 0:
        if swept.get("swept_long_intensity",0)>=.45 and (flow.get("absorption_score",0)>=.5 or flow.get("cvd_ratio_60s",0)>.15):
            signal = "BULL_SQUEEZE_SETUP"
        elif swept.get("swept_short_intensity",0)>=.45 and (flow.get("absorption_score",0)>=.5 or flow.get("cvd_ratio_60s",0)<-.15):
            signal = "BEAR_SQUEEZE_SETUP"
    levels = (orderbook.get("bids") or [])[:20] + (orderbook.get("asks") or [])[:20]
    import statistics
    median = statistics.median([float(q) for _,q in levels]) if levels else 0
    price = liqmap.get("last_price",0)
    magnet = min(zones, key=lambda z:abs(z["price"]-price)) if zones else None
    blocked = bool(magnet and median>0 and any(min(price,magnet["price"])<float(p)<max(price,magnet["price"]) and float(q)>=3*median for p,q in levels))
    return dict(
        liq_skew=round((short-long)/max(short+long,1e-9),3),
        path_wall_block=blocked,
        sweep_reclaim_signal=signal,
        liq_sweep_reclaim_confirmed=(signal != "NONE"),
    )


_FROZEN_TUNED_PARAMS_CACHE: dict[str, Any] | None = None

_FALLBACK_FROZEN_PARAMS: dict[str, dict[str, Any]] = {
    "BTC": {
        "asset_group": "BTC",
        "shelf_left_bars": 8,
        "shelf_right_bars": 5,
        "shelf_gamma_atr": 0.22,
        "shelf_merge_atr": 0.60,
        "shelf_max_active_side": 20,
        "weekend_mode": "CME",
        "weekend_track_days": 2,
        "weekend_sweep_min_bps": 10.0,
        "swing_fast_len": 12,
        "swing_mid_len": 30,
        "swing_atr_len": 14,
        "swing_inner_mult": 1.05,
        "swing_outer_mult": 2.60,
        "div_piv_left": 4,
        "div_piv_right": 3,
    },
    "ALTS": {
        "asset_group": "ALTS",
        "shelf_left_bars": 8,
        "shelf_right_bars": 5,
        "shelf_gamma_atr": 0.22,
        "shelf_merge_atr": 0.60,
        "shelf_max_active_side": 20,
        "weekend_mode": "CME",
        "weekend_track_days": 2,
        "weekend_sweep_min_bps": 10.0,
        "swing_fast_len": 10,
        "swing_mid_len": 21,
        "swing_atr_len": 14,
        "swing_inner_mult": 0.85,
        "swing_outer_mult": 2.40,
        "div_piv_left": 4,
        "div_piv_right": 3,
    },
}

_WK_COMPACT_MAP: dict[str, str] = {
    "INACTIVE": "INACTIVE",
    "WEEKEND": "WEEKEND",
    "ARMED": "ARMED",
    "SWEPT_HIGH": "SWEPT_HI",
    "SWEPT_LOW": "SWEPT_LO",
    "RECLAIMED_LONG": "RECL_L",
    "RECLAIMED_SHORT": "RECL_S",
    "BREAKOUT_UP": "BRK_UP",
    "BREAKOUT_DOWN": "BRK_DN",
}


def _empty_structural_v3() -> dict[str, Any]:
    return {
        "shlf_s_px": None,
        "shlf_s_dist_bps": None,
        "shlf_s_tch": None,
        "shlf_l_px": None,
        "shlf_l_dist_bps": None,
        "shlf_l_tch": None,
        "wk_hi": None,
        "wk_lo": None,
        "wk_mid": None,
        "wk_state": None,
        "btc_swing_4h": None,
        "exit_caution": "NONE",
        "exit_caution_role": "EXIT_CAUTION_ONLY",
        "active_short_shelves": [],
        "active_long_shelves": [],
    }


def load_frozen_structural_params(asset_group: str = "ALTS") -> Any:
    """Load frozen Phase 1-2 tuned parameters from JSON with inline fallback (commit 6a1929e)."""
    global _FROZEN_TUNED_PARAMS_CACHE
    import json as _json
    from quantum_edge_core.market_data.structural_indicators import StructuralIndicatorParams

    grp = "BTC" if str(asset_group or "").strip().upper() in ("BTC", "BTCUSDT") else "ALTS"
    if _FROZEN_TUNED_PARAMS_CACHE is None:
        json_path = REPO_ROOT / "reports" / "structural_indicators" / "STRUCTURAL_INDICATORS_TUNED_PARAMS.json"
        loaded: dict[str, Any] = {}
        if json_path.is_file():
            try:
                raw = _json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    loaded = dict(raw)
            except Exception:
                loaded = {}
        _FROZEN_TUNED_PARAMS_CACHE = loaded

    sec = (_FROZEN_TUNED_PARAMS_CACHE or {}).get(grp)
    p_dict = sec.get("params") if isinstance(sec, Mapping) and isinstance(sec.get("params"), Mapping) else _FALLBACK_FROZEN_PARAMS[grp]
    return StructuralIndicatorParams.from_dict(dict(p_dict))


def _rows_to_ohlcv_df(rows: Sequence[Sequence[Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    norm: list[tuple[int, float, float, float, float, float]] = []
    for idx, r in enumerate(rows):
        t_raw = r[0]
        if t_raw is None:
            ts_ms = idx * 3_600_000
        else:
            tf = float(t_raw)
            ts_ms = int(tf * 1000.0) if 1e9 <= tf < 1e12 else int(tf)
        norm.append((ts_ms, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])))
    df = pd.DataFrame(norm, columns=["ts", "open", "high", "low", "close", "volume"])
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _aggregate_1h_to_4h_df(df_1h: pd.DataFrame) -> pd.DataFrame:
    if len(df_1h) < 8:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    b_ts = (df_1h["ts"].to_numpy(dtype=np.int64) // 14_400_000) * 14_400_000
    tmp = df_1h.copy()
    tmp["_b4"] = b_ts
    grouped = (
        tmp.groupby("_b4", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            cnt=("close", "count"),
        )
        .reset_index()
        .rename(columns={"_b4": "ts"})
    )
    # Keep completed 4h buckets (or all if synthetic test timestamps aren't aligned to 4h epoch)
    full = grouped[grouped["cnt"] >= 4]
    use = full if len(full) >= 12 else grouped
    return use[["ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def compute_promoted_structural_v3(
    symbol: str,
    ohlcv_by_tf: Mapping[str, Any] | None,
    *,
    btc_ohlcv_4h: Sequence[Any] | None = None,
    now_ms: float | None = None,
) -> dict[str, Any]:
    """Compute ONLY the 4 Phase 1-2 promoted structural modules with frozen tuned parameters.

    Enforces commit 6a1929e promotion matrix:
      - M1 UnmitigatedLiquidityShelves (BTC + ALTS: 8/5, merge=0.60) -> TP magnet & liquidity target
      - M2 CmeWeekendRangeTracker (BTC + ALTS: CME Fri 21:00..Sun 21:00 UTC, track_days=2)
      - M5 GlobalSwingChannel_Regime (STRICTLY BTCUSDT 4h ONLY: 12/30, 1.05/2.60)
      - M5 GlobalSwingExhaustion + M6 OscillatorDivergences (lag-confirmed divs ONLY) -> EXIT_CAUTION_ONLY
    Strictly omits pruned M3 Wick50, M4 CausalFVG, M6 GoTrendRibbon, raw M_fast, and ALT Swing Regime.
    """
    from quantum_edge_core.market_data.structural_indicators import (
        WK_STATE_NAMES,
        compute_global_swing_channel,
        compute_gotrend_ribbon_and_osc,
        compute_unmitigated_shelves,
        compute_weekend_range_fsm,
        compute_wilder_atr,
        compute_wilder_rsi,
    )

    out = _empty_structural_v3()
    if not isinstance(ohlcv_by_tf, Mapping):
        return out

    sym_u = str(symbol or "").strip().upper()
    is_btc = sym_u == "BTCUSDT"
    params = load_frozen_structural_params("BTC" if is_btc else "ALTS")
    btc_params = params if is_btc else load_frozen_structural_params("BTC")

    raw_1h = ohlcv_by_tf.get("1h") or []
    rows_1h = closed_analytics_bars(raw_1h, 3_600_000, now_ms=now_ms) if raw_1h else []
    df_1h = _rows_to_ohlcv_df(rows_1h)

    raw_4h = ohlcv_by_tf.get("4h") or []
    rows_4h = closed_analytics_bars(raw_4h, 14_400_000, now_ms=now_ms) if raw_4h else []
    df_4h = _rows_to_ohlcv_df(rows_4h) if len(rows_4h) >= 12 else _aggregate_1h_to_4h_df(df_1h)

    # 1) BTC 4h Macro Regime Anchor (`btc_swing_4h`: BULL | BEAR | NEUT) — strictly from BTCUSDT 4h!
    df_btc_4h = pd.DataFrame()
    if is_btc:
        df_btc_4h = df_4h
    elif btc_ohlcv_4h:
        btc_rows_4h = closed_analytics_bars(btc_ohlcv_4h, 14_400_000, now_ms=now_ms)
        df_btc_4h = _rows_to_ohlcv_df(btc_rows_4h)

    if len(df_btc_4h) >= 15:
        btc_sw = compute_global_swing_channel(
            df_btc_4h,
            fast_len=btc_params.swing_fast_len,
            mid_len=btc_params.swing_mid_len,
            atr_len=btc_params.swing_atr_len,
            inner_mult=btc_params.swing_inner_mult,
            outer_mult=btc_params.swing_outer_mult,
        )
        reg_i = int(btc_sw["swing_regime"].iloc[-1])
        out["btc_swing_4h"] = "BULL" if reg_i > 0 else ("BEAR" if reg_i < 0 else "NEUT")

    if len(df_1h) < 15:
        return out

    h1 = df_1h["high"].to_numpy(dtype=np.float64)
    l1 = df_1h["low"].to_numpy(dtype=np.float64)
    c1 = df_1h["close"].to_numpy(dtype=np.float64)
    last_c = float(c1[-1])
    if last_c <= 0.0:
        return out
    atr_1h = compute_wilder_atr(h1, l1, c1, 14)
    rsi_1h = compute_wilder_rsi(c1, 14)

    # 2) M1 Unmitigated Liquidity Shelves (1h)
    m1_df, active_sh = compute_unmitigated_shelves(
        df_1h,
        left_bars=params.shelf_left_bars,
        right_bars=params.shelf_right_bars,
        gamma=params.shelf_gamma_atr,
        merge_atr=params.shelf_merge_atr,
        max_active_side=params.shelf_max_active_side,
        atr_14=atr_1h,
        return_active=True,
    )  # type: ignore[misc]
    r1 = m1_df.iloc[-1]

    def _fin(v: Any, nd: int = 6) -> float | None:
        try:
            f = float(v)
            return round(f, nd) if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    out["shlf_s_px"] = _fin(r1["near_short_shelf_px"], 6)
    out["shlf_s_dist_bps"] = _fin(r1["near_short_dist_bps"], 1)
    out["shlf_s_tch"] = int(r1["near_short_touches"]) if out["shlf_s_px"] is not None else None
    out["shlf_l_px"] = _fin(r1["near_long_shelf_px"], 6)
    out["shlf_l_dist_bps"] = _fin(r1["near_long_dist_bps"], 1)
    out["shlf_l_tch"] = int(r1["near_long_touches"]) if out["shlf_l_px"] is not None else None

    short_list: list[dict[str, Any]] = []
    for sh in active_sh.get("short_shelves") or ():
        anc = float(sh.get("anchor") or 0.0)
        if anc > last_c:
            short_list.append({
                "price": round(anc, 6),
                "dist_bps": round((anc - last_c) / last_c * 10_000.0, 1),
                "touches": int(sh.get("touches") or 1),
                "thickness": round(float(sh.get("thickness") or 0.0), 6),
            })
    short_list.sort(key=lambda x: float(x["dist_bps"]))
    out["active_short_shelves"] = short_list[:3]

    long_list: list[dict[str, Any]] = []
    for sh in active_sh.get("long_shelves") or ():
        anc = float(sh.get("anchor") or 0.0)
        if 0.0 < anc < last_c:
            long_list.append({
                "price": round(anc, 6),
                "dist_bps": round((last_c - anc) / last_c * 10_000.0, 1),
                "touches": int(sh.get("touches") or 1),
                "thickness": round(float(sh.get("thickness") or 0.0), 6),
            })
    long_list.sort(key=lambda x: float(x["dist_bps"]))
    out["active_long_shelves"] = long_list[:3]

    # 3) M2 CME Weekend Range Tracker (1h, track_days=2)
    m2_df = compute_weekend_range_fsm(
        df_1h,
        mode=params.weekend_mode,
        track_days=params.weekend_track_days,
        sweep_min_bps=params.weekend_sweep_min_bps,
    )
    r2 = m2_df.iloc[-1]
    raw_wk_name = WK_STATE_NAMES.get(int(r2["wk_state_code"]), "INACTIVE")
    wk_compact = _WK_COMPACT_MAP.get(raw_wk_name, "INACTIVE")
    out["wk_state"] = wk_compact
    if wk_compact != "INACTIVE":
        out["wk_hi"] = _fin(r2["wk_hi"], 6)
        out["wk_lo"] = _fin(r2["wk_lo"], 6)
        out["wk_mid"] = _fin(r2["wk_mid"], 6)

    # 4) M5 Exhaustion + M6 Lag-Confirmed Pivot Divergences -> strictly EXIT_CAUTION_ONLY
    exh_code = 0
    if len(df_4h) >= 15:
        sw_self_4h = compute_global_swing_channel(
            df_4h,
            fast_len=params.swing_fast_len,
            mid_len=params.swing_mid_len,
            atr_len=params.swing_atr_len,
            inner_mult=params.swing_inner_mult,
            outer_mult=params.swing_outer_mult,
        )
        exh_code = int(sw_self_4h["swing_exh_caution"].iloc[-1])
    if exh_code == 0:
        sw_self_1h = compute_global_swing_channel(
            df_1h,
            fast_len=params.swing_fast_len,
            mid_len=params.swing_mid_len,
            atr_len=params.swing_atr_len,
            inner_mult=params.swing_inner_mult,
            outer_mult=params.swing_outer_mult,
            rsi_override=rsi_1h,
        )
        exh_code = int(sw_self_1h["swing_exh_caution"].iloc[-1])

    m6_df = compute_gotrend_ribbon_and_osc(
        df_1h,
        flat_mult=params.ribbon_flat_mult,
        piv_left=params.div_piv_left,
        piv_right=params.div_piv_right,
        atr_14=atr_1h,
        rsi_14=rsi_1h,
    )
    r6 = m6_df.iloc[-1]
    if exh_code > 0:
        out["exit_caution"] = "EXH_TOP"
    elif exh_code < 0:
        out["exit_caution"] = "EXH_BOT"
    elif bool(r6["osc_bear_div_caution"]):
        out["exit_caution"] = "S_DIV"
    elif bool(r6["osc_bull_div_caution"]):
        out["exit_caution"] = "B_DIV"
    else:
        out["exit_caution"] = "NONE"

    return out
