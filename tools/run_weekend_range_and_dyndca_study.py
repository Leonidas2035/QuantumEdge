"""Offline 4-Year (2022–2026) & 355d 1m Weekend Range / Monday Liquidation Sweep
and Causal Indicator Enhancement Study for XRPUSDT DynDCA v3.

Strictly offline / read-only: NEVER places orders, NEVER modifies datasets, caps CPU threads.
Reuses `tools/liqmap/model.py::build_heatmap` and `DynDCA v3` simulation logic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from quantum_edge_core.evaluation.indicator_arena import classify_4way_regime
from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore
from tools.liqmap.model import build_heatmap
from tools.run_xrp_4y_audit import EPOCHS_4Y, PRESET_P4_V3, _build_causal_1h_regimes_and_atr

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
# Unix epoch 1970-01-01T00:00:00Z was a Thursday (weekday=3, Mon=0..Sun=6)
EPOCH_MONDAY_OFFSET_MS = 4 * DAY_MS  # 1970-01-05T00:00:00Z (first Monday 00:00 UTC)
DEV_4Y_END_MS = int(datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
BLIND_4Y_START_MS = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
DOW_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _merge_parquets(paths: list[Path], cols: list[str]) -> pd.DataFrame:
    frames = [_load_parquet(p)[cols] for p in paths if p.is_file()]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def exact_two_sided_binom_pvalue(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test p-value for p=0.5 without external scipy dependency."""
    if n <= 0:
        return 1.0
    if abs(p - 0.5) < 1e-12:
        # Symmetric exact tail: 2 * sum_{j=0..min(k, n-k)} C(n, j) / 2^n
        m = min(int(k), int(n - k))
        # Use log-sum or Python arbitrary-precision integers (exact for n <= 5000!)
        tail = sum(math.comb(n, j) for j in range(m + 1))
        pval = (2.0 * tail) / (2.0 ** n)
        return min(1.0, float(pval))
    from scipy.stats import binomtest  # fallback if p != 0.5

    return float(binomtest(k, n, p).pvalue)


# ---------------------------------------------------------------------------
# PART 1: Weekend Windows (W_CME & W_CAL), Levels, Sweeps & LiqMap Predictor
# ---------------------------------------------------------------------------


def _iter_weekend_bounds(min_ts_ms: int, max_ts_ms: int, mode: str) -> list[tuple[int, int]]:
    """Generate exact UTC `(w_start_ms, w_end_ms)` 48h weekend intervals covering `[min_ts_ms, max_ts_ms]`.

    - `W_CME`: Friday 21:00 UTC -> Sunday 21:00 UTC (`offset = +4d 21h` from Monday 00:00 UTC)
    - `W_CAL`: Saturday 00:00 UTC -> Monday 00:00 UTC (`offset = +5d 00h` from Monday 00:00 UTC)
    """
    if mode == "W_CME":
        start_offset = 4 * DAY_MS + 21 * HOUR_MS
    elif mode == "W_CAL":
        start_offset = 5 * DAY_MS
    else:
        raise ValueError(f"Unknown weekend mode: {mode}")

    first_week_idx = int((min_ts_ms - EPOCH_MONDAY_OFFSET_MS) // WEEK_MS) - 1
    last_week_idx = int((max_ts_ms - EPOCH_MONDAY_OFFSET_MS) // WEEK_MS) + 1
    bounds: list[tuple[int, int]] = []
    for w in range(first_week_idx, last_week_idx + 1):
        mon_00 = EPOCH_MONDAY_OFFSET_MS + w * WEEK_MS
        ws = mon_00 + start_offset
        we = ws + 48 * HOUR_MS
        if ws >= min_ts_ms and we <= max_ts_ms + HOUR_MS:
            bounds.append((int(ws), int(we)))
    return bounds


def build_weekend_membership_masks(
    ts_ms: np.ndarray,
    bar_ms: int,
    *,
    mode: str = "W_CME",
    pre_close_flatten_ms: int = HOUR_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean masks `(in_weekend, entry_allowed_weekend, force_flatten_bar)` for bars `[ts, ts+bar_ms)`.

    `force_flatten_bar` fires during `[w_end - pre_close_flatten_ms, w_end)` so open weekend
    positions flatten cleanly before Sunday 21:00 / Monday 00:00 sweep open.
    """
    rel = (ts_ms - EPOCH_MONDAY_OFFSET_MS) % WEEK_MS
    if mode == "W_CME":
        ws_off = 4 * DAY_MS + 21 * HOUR_MS  # Fri 21:00
        we_off = 6 * DAY_MS + 21 * HOUR_MS  # Sun 21:00
        in_w = (rel >= ws_off) & ((rel + bar_ms) <= we_off)
        allow_entry = (rel >= ws_off) & ((rel + bar_ms) <= (we_off - pre_close_flatten_ms))
        flatten = in_w & ((rel + bar_ms) > (we_off - pre_close_flatten_ms))
    elif mode == "W_CAL":
        ws_off = 5 * DAY_MS  # Sat 00:00
        we_off = 7 * DAY_MS  # Mon 00:00
        in_w = (rel >= ws_off) & ((rel + bar_ms) <= we_off)
        allow_entry = (rel >= ws_off) & ((rel + bar_ms) <= (we_off - pre_close_flatten_ms))
        flatten = in_w & ((rel + bar_ms) > (we_off - pre_close_flatten_ms))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return in_w, allow_entry, flatten


def build_monday_sweep_window_mask(ts_ms: np.ndarray) -> np.ndarray:
    """Return True during `Sun 21:00 UTC .. Mon 16:00 UTC` (19h Monday sweep window)."""
    rel = (ts_ms - EPOCH_MONDAY_OFFSET_MS) % WEEK_MS
    sun_21 = 6 * DAY_MS + 21 * HOUR_MS
    mon_16 = 16 * HOUR_MS
    return (rel >= sun_21) | (rel < mon_16)


def analyze_weekend_ranges_and_sweeps(
    df_ohlcv: pd.DataFrame,
    *,
    bar_ms: int,
    mode: str = "W_CME",
    sweep_min_bps: float = 10.0,
    reclaim_sweep_bps: float = 15.0,
    df_1h_for_liqmap: pd.DataFrame | None = None,
    df_oi_1h: pd.DataFrame | None = None,
    df_funding: pd.DataFrame | None = None,
    df_ls_1h: pd.DataFrame | None = None,
    symbol: str = "XRPUSDT",
) -> dict[str, Any]:
    """Analyze all complete weekends, post-weekend 24h/48h sweeps, stop-hunt reclaims, and causal predictors."""
    ts = df_ohlcv["ts"].to_numpy(dtype=np.int64)
    op = df_ohlcv["open"].to_numpy(dtype=np.float64)
    hi = df_ohlcv["high"].to_numpy(dtype=np.float64)
    lo = df_ohlcv["low"].to_numpy(dtype=np.float64)
    cl = df_ohlcv["close"].to_numpy(dtype=np.float64)
    n = len(ts)
    if n < 50:
        return {"available": False, "n_weekends": 0}

    in_w_mask, _, _ = build_weekend_membership_masks(ts, bar_ms, mode=mode)
    log_ret_bps = np.zeros(n, dtype=np.float64)
    log_ret_bps[1:] = np.log(np.maximum(cl[1:], 1e-12) / np.maximum(cl[:-1], 1e-12)) * 10_000.0
    bars_per_hour = max(1.0, 3_600_000.0 / float(bar_ms))
    wknd_vol_1h_bps = float(np.std(log_ret_bps[in_w_mask]) * math.sqrt(bars_per_hour)) if np.any(in_w_mask) else 0.0
    wkdy_vol_1h_bps = float(np.std(log_ret_bps[~in_w_mask]) * math.sqrt(bars_per_hour)) if np.any(~in_w_mask) else 1e-9
    vol_ratio = wknd_vol_1h_bps / max(wkdy_vol_1h_bps, 1e-9)

    # Pre-extract 1h series for causal Sunday-close LiqMap & derivatives predictors
    has_1h = df_1h_for_liqmap is not None and not df_1h_for_liqmap.empty
    if has_1h:
        t1h = df_1h_for_liqmap["ts"].to_numpy(dtype=np.int64)  # type: ignore[union-attr]
        arr_1h = df_1h_for_liqmap[["ts", "open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)  # type: ignore[union-attr]
    else:
        t1h = np.zeros(0, dtype=np.int64)
        arr_1h = np.zeros((0, 6), dtype=np.float64)

    oi_ts = df_oi_1h["ts"].to_numpy(dtype=np.int64) if (df_oi_1h is not None and not df_oi_1h.empty) else np.zeros(0, dtype=np.int64)
    oi_v = df_oi_1h["oi"].to_numpy(dtype=np.float64) if (df_oi_1h is not None and not df_oi_1h.empty) else np.zeros(0, dtype=np.float64)
    fn_ts = df_funding["ts"].to_numpy(dtype=np.int64) if (df_funding is not None and not df_funding.empty) else np.zeros(0, dtype=np.int64)
    fn_v = df_funding["funding_rate"].to_numpy(dtype=np.float64) if (df_funding is not None and not df_funding.empty) else np.zeros(0, dtype=np.float64)

    if df_ls_1h is not None and not df_ls_1h.empty:
        ls_ts = df_ls_1h["ts"].to_numpy(dtype=np.int64)
        ls_raw = df_ls_1h["buy_ratio"].to_numpy(dtype=np.float64) / np.maximum(df_ls_1h["sell_ratio"].to_numpy(dtype=np.float64), 1e-6)
        s_ls = pd.Series(ls_raw)
        ls_mean = s_ls.rolling(168, min_periods=24).mean().to_numpy(dtype=np.float64)
        ls_std = s_ls.rolling(168, min_periods=24).std(ddof=0).to_numpy(dtype=np.float64)
        ls_z = np.where(np.isfinite(ls_mean) & (ls_std > 1e-9), (ls_raw - ls_mean) / np.maximum(ls_std, 1e-9), 0.0)
    else:
        ls_ts = np.zeros(0, dtype=np.int64)
        ls_z = np.zeros(0, dtype=np.float64)

    min_wknd_bars = max(1, int(round(0.90 * (48 * HOUR_MS / bar_ms))))
    min_24h_bars = max(1, int(round(0.85 * (24 * HOUR_MS / bar_ms))))
    min_48h_bars = max(1, int(round(0.85 * (48 * HOUR_MS / bar_ms))))

    bounds = _iter_weekend_bounds(int(ts[0]), int(ts[-1]), mode)
    records: list[dict[str, Any]] = []

    for ws, we in bounds:
        i0 = int(np.searchsorted(ts, ws, side="left"))
        i1 = int(np.searchsorted(ts, we - bar_ms, side="right"))
        if (i1 - i0) < min_wknd_bars:
            continue
        wh = float(np.max(hi[i0:i1]))
        wl = float(np.min(lo[i0:i1]))
        wmid = 0.5 * (wh + wl)
        wr_bps = (wh - wl) / max(wmid, 1e-12) * 10_000.0
        w_close = float(cl[i1 - 1])
        range_pos = (w_close - wl) / max(wh - wl, 1e-12)

        # Post-weekend windows: 24h [we, we+24h) and 48h [we, we+48h)
        p24_end = int(np.searchsorted(ts, we + 24 * HOUR_MS - bar_ms, side="right"))
        p48_end = int(np.searchsorted(ts, we + 48 * HOUR_MS - bar_ms, side="right"))
        has_24 = (p24_end - i1) >= min_24h_bars
        has_48 = (p48_end - i1) >= min_48h_bars
        if not has_24:
            continue

        def _classify_post(end_idx: int, bps_thr: float) -> dict[str, Any]:
            up_lvl = wh * (1.0 + bps_thr / 10_000.0)
            dn_lvl = wl * (1.0 - bps_thr / 10_000.0)
            sub_h = hi[i1:end_idx]
            sub_l = lo[i1:end_idx]
            sub_o = op[i1:end_idx]
            hi_hits = np.where(sub_h >= up_lvl)[0]
            lo_hits = np.where(sub_l <= dn_lvl)[0]
            kh = int(hi_hits[0]) if len(hi_hits) > 0 else None
            kl = int(lo_hits[0]) if len(lo_hits) > 0 else None
            if kh is not None and kl is None:
                return {"outcome": "HIGH_ONLY", "first_side": "HIGH", "first_offset": kh}
            if kl is not None and kh is None:
                return {"outcome": "LOW_ONLY", "first_side": "LOW", "first_offset": kl}
            if kh is not None and kl is not None:
                if kh < kl:
                    first = "HIGH"
                elif kl < kh:
                    first = "LOW"
                else:
                    first = "HIGH" if abs(float(sub_o[kh]) - up_lvl) <= abs(float(sub_o[kh]) - dn_lvl) else "LOW"
                return {"outcome": "DOUBLE_SWEEP", "first_side": first, "first_offset": min(kh, kl)}
            return {"outcome": "STAY_INSIDE", "first_side": "NONE", "first_offset": None}

        ev24_10 = _classify_post(p24_end, sweep_min_bps)
        ev24_0 = _classify_post(p24_end, 0.0)
        ev48_10 = _classify_post(p48_end, sweep_min_bps) if has_48 else None
        ev48_0 = _classify_post(p48_end, 0.0) if has_48 else None

        # False breakout / Stop-hunt Reclaim (sweep >= 15 bps inside first 24h)
        ev_rec = _classify_post(p24_end, reclaim_sweep_bps)
        reclaim_info: dict[str, Any] | None = None
        if ev_rec["first_side"] in ("HIGH", "LOW") and ev_rec["first_offset"] is not None:
            k0 = i1 + int(ev_rec["first_offset"])
            t_sw = int(ts[k0])
            f_side = ev_rec["first_side"]
            # Check hourly closes inside [WL, WH] over next 4h, 12h, 24h
            end_24_after = int(np.searchsorted(ts, t_sw + 24 * HOUR_MS, side="right"))
            rec_4h = rec_12h = rec_24h = hit_mid_24h = hit_opp_24h = False
            for k in range(k0, min(n, end_24_after)):
                dt_h = ((int(ts[k]) + bar_ms) - t_sw) / float(HOUR_MS)
                # Evaluate close reclaim at full hour boundaries (apples-to-apples 1m vs 1h)
                is_hour_close = ((int(ts[k]) + bar_ms) % HOUR_MS) == 0
                if is_hour_close and (wl <= float(cl[k]) <= wh):
                    if dt_h <= 4.0 + 1e-6:
                        rec_4h = True
                    if dt_h <= 12.0 + 1e-6:
                        rec_12h = True
                    if dt_h <= 24.0 + 1e-6:
                        rec_24h = True
                if k > k0:
                    if f_side == "HIGH":
                        if float(lo[k]) <= wmid:
                            hit_mid_24h = True
                        if float(lo[k]) <= wl:
                            hit_opp_24h = True
                    else:
                        if float(hi[k]) >= wmid:
                            hit_mid_24h = True
                        if float(hi[k]) >= wh:
                            hit_opp_24h = True
            reclaim_info = {
                "swept_side": f_side,
                "reclaim_4h": rec_4h,
                "reclaim_12h": rec_12h,
                "reclaim_24h": rec_24h,
                "reach_wmid_24h": hit_mid_24h,
                "reach_opposite_24h": hit_opp_24h,
            }

        # Causal Sunday-close LiqMap & Derivatives predictors (strictly ts_close <= we!)
        pred_liq = "NONE"
        pred_crowd = "NONE"
        pred_loc = "HIGH" if range_pos >= 0.50 else "LOW"
        if has_1h:
            j1 = int(np.searchsorted(t1h + HOUR_MS, we, side="right"))
            j0 = max(0, j1 - 168)
            if (j1 - j0) >= 48:
                sub_1h = arr_1h[j0:j1]
                oi_sub = None
                if len(oi_ts) > 0:
                    oi_end = int(np.searchsorted(oi_ts + HOUR_MS, we, side="right"))
                    oi_start = max(0, oi_end - 172)
                    if oi_end - oi_start >= 4:
                        oi_sub = list(zip(oi_ts[oi_start:oi_end].tolist(), oi_v[oi_start:oi_end].tolist()))
                hm = build_heatmap(sub_1h, price_bins=100, oi_series=oi_sub, symbol=symbol)
                short_mag = 0.0
                long_mag = 0.0
                for z in hm.get("zones", []):
                    score = float(z["intensity"]) / max(abs(float(z["dist_pct"])), 0.15)
                    if z["side"] == "SHORT_LIQ":
                        short_mag = max(short_mag, score)
                    else:
                        long_mag = max(long_mag, score)
                if short_mag > 0.0 or long_mag > 0.0:
                    pred_liq = "HIGH" if short_mag >= long_mag else "LOW"

        # Causal derivatives crowding at weekend end (`ts <= we`)
        f_bps = 0.0
        if len(fn_ts) > 0:
            fi = int(np.searchsorted(fn_ts, we, side="right")) - 1
            if fi >= 0:
                f_bps = float(fn_v[fi]) * 10_000.0
        ls_z_val = 0.0
        if len(ls_ts) > 0:
            li = int(np.searchsorted(ls_ts + HOUR_MS, we, side="right")) - 1
            if li >= 0:
                ls_z_val = float(ls_z[li])
        oi_d48 = 0.0
        if len(oi_ts) > 0:
            oi_i = int(np.searchsorted(oi_ts + HOUR_MS, we, side="right")) - 1
            if oi_i >= 48 and oi_v[oi_i - 48] > 0:
                oi_d48 = (oi_v[oi_i] / oi_v[oi_i - 48] - 1.0) * 100.0
        crowd_score = (f_bps / 2.0) + ls_z_val + 0.10 * oi_d48
        if abs(crowd_score) > 1e-9:
            # Crowded longs (>0) -> stop-hunt sweeps WL (LOW) first; crowded shorts (<0) -> sweeps WH (HIGH) first
            pred_crowd = "LOW" if crowd_score > 0.0 else "HIGH"

        records.append({
            "weekend_start_ms": ws,
            "weekend_end_ms": we,
            "weekend_start_utc": datetime.fromtimestamp(ws / 1000.0, tz=timezone.utc).isoformat(),
            "weekend_end_utc": datetime.fromtimestamp(we / 1000.0, tz=timezone.utc).isoformat(),
            "wh": round(wh, 6),
            "wl": round(wl, 6),
            "wmid": round(wmid, 6),
            "wr_bps": round(wr_bps, 2),
            "close_end": round(w_close, 6),
            "range_pos": round(range_pos, 4),
            "ev24_10bps": ev24_10,
            "ev24_0bps": ev24_0,
            "ev48_10bps": ev48_10,
            "ev48_0bps": ev48_0,
            "reclaim": reclaim_info,
            "pred_liqmap": pred_liq,
            "pred_crowding": pred_crowd,
            "pred_location": pred_loc,
            "funding_bps_end": round(f_bps, 3),
            "ls_z_end": round(ls_z_val, 3),
            "oi_delta_48h_pct": round(oi_d48, 2),
        })

    if not records:
        return {"available": False, "n_weekends": 0}

    wr_arr = np.array([r["wr_bps"] for r in records], dtype=np.float64)

    def _agg_events(key: str) -> dict[str, Any]:
        valid = [r[key] for r in records if r[key] is not None]
        m = len(valid)
        if m == 0:
            return {"n": 0}
        hi_only = sum(1 for v in valid if v["outcome"] == "HIGH_ONLY")
        lo_only = sum(1 for v in valid if v["outcome"] == "LOW_ONLY")
        dbl = sum(1 for v in valid if v["outcome"] == "DOUBLE_SWEEP")
        inside = sum(1 for v in valid if v["outcome"] == "STAY_INSIDE")
        dbl_hi = sum(1 for v in valid if v["outcome"] == "DOUBLE_SWEEP" and v["first_side"] == "HIGH")
        dbl_lo = dbl - dbl_hi
        return {
            "n": m,
            "pct_sweep_high_only": round(100.0 * hi_only / m, 2),
            "pct_sweep_low_only": round(100.0 * lo_only / m, 2),
            "pct_double_sweep": round(100.0 * dbl / m, 2),
            "double_high_first_pct": round(100.0 * dbl_hi / max(dbl, 1), 2),
            "double_low_first_pct": round(100.0 * dbl_lo / max(dbl, 1), 2),
            "pct_stay_inside": round(100.0 * inside / m, 2),
            "pct_any_sweep": round(100.0 * (m - inside) / m, 2),
        }

    recs = [r["reclaim"] for r in records if r["reclaim"] is not None]
    n_rec = len(recs)
    reclaim_summary = {
        "n_sweeps_15bps_24h": n_rec,
        "reclaim_4h_pct": round(100.0 * sum(1 for x in recs if x["reclaim_4h"]) / max(n_rec, 1), 2),
        "reclaim_12h_pct": round(100.0 * sum(1 for x in recs if x["reclaim_12h"]) / max(n_rec, 1), 2),
        "reclaim_24h_pct": round(100.0 * sum(1 for x in recs if x["reclaim_24h"]) / max(n_rec, 1), 2),
        "reach_wmid_24h_pct": round(100.0 * sum(1 for x in recs if x["reach_wmid_24h"]) / max(n_rec, 1), 2),
        "reach_opposite_24h_pct": round(100.0 * sum(1 for x in recs if x["reach_opposite_24h"]) / max(n_rec, 1), 2),
    }

    def _eval_predictors(sub_records: list[dict[str, Any]]) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        for pname, pkey in (
            ("LiqMap_Magnet", "pred_liqmap"),
            ("Crowding_Contrarian", "pred_crowding"),
            ("Range_Location", "pred_location"),
        ):
            pairs = [
                (r[pkey], (r["ev48_10bps"] or r["ev24_10bps"])["first_side"])
                for r in sub_records
                if r[pkey] in ("HIGH", "LOW")
                and (r["ev48_10bps"] or r["ev24_10bps"])["first_side"] in ("HIGH", "LOW")
            ]
            nt = len(pairs)
            kk = sum(1 for pr, ac in pairs if pr == ac)
            out_p[pname] = {
                "n": nt,
                "correct": kk,
                "accuracy_pct": round(100.0 * kk / max(nt, 1), 2) if nt else 0.0,
                "binom_pvalue": round(exact_two_sided_binom_pvalue(kk, nt, 0.5), 4) if nt else 1.0,
            }
        return out_p

    dev_recs = [r for r in records if r["weekend_end_ms"] <= DEV_4Y_END_MS]
    blind_recs = [r for r in records if r["weekend_end_ms"] >= BLIND_4Y_START_MS]

    return {
        "available": True,
        "symbol": symbol,
        "mode": mode,
        "n_weekends": len(records),
        "wr_bps_median": round(float(np.median(wr_arr)), 2),
        "wr_bps_mean": round(float(np.mean(wr_arr)), 2),
        "wr_bps_p25": round(float(np.percentile(wr_arr, 25)), 2),
        "wr_bps_p75": round(float(np.percentile(wr_arr, 75)), 2),
        "weekend_vol_1h_bps": round(wknd_vol_1h_bps, 2),
        "weekday_vol_1h_bps": round(wkdy_vol_1h_bps, 2),
        "weekend_to_weekday_vol_ratio": round(vol_ratio, 3),
        "post_24h_10bps": _agg_events("ev24_10bps"),
        "post_24h_0bps": _agg_events("ev24_0bps"),
        "post_48h_10bps": _agg_events("ev48_10bps"),
        "post_48h_0bps": _agg_events("ev48_0bps"),
        "sweep_reclaim_15bps": reclaim_summary,
        "predictors_full": _eval_predictors(records),
        "predictors_dev_2022_2024": _eval_predictors(dev_recs),
        "predictors_blind_2025_2026": _eval_predictors(blind_recs),
        "latest_completed_weekend": records[-1],
    }


# ---------------------------------------------------------------------------
# PART 2: Strictly Causal Indicators & Zero-Lookahead Proofs
# ---------------------------------------------------------------------------


def compute_causal_1h_indicators(
    df_xrp_1h: pd.DataFrame,
    *,
    df_dvol_1h: pd.DataFrame | None = None,
    df_oi_1h: pd.DataFrame | None = None,
    df_funding: pd.DataFrame | None = None,
    df_ls_1h: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal 1h indicators (`<= bar i` ONLY; zero `.bfill()`, zero future lookahead)."""
    ts = df_xrp_1h["ts"].to_numpy(dtype=np.int64)
    h = df_xrp_1h["high"].to_numpy(dtype=np.float64)
    l = df_xrp_1h["low"].to_numpy(dtype=np.float64)
    c = df_xrp_1h["close"].to_numpy(dtype=np.float64)
    n = len(ts)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

    # 1) Volatility ratio: 1h TR short (4h mean) vs 24h TR mean
    atr_4 = pd.Series(tr).rolling(4, min_periods=1).mean().to_numpy(dtype=np.float64)
    atr_24 = pd.Series(tr).rolling(24, min_periods=4).mean().to_numpy(dtype=np.float64)
    vol_ratio_1h_24h = np.where(np.isfinite(atr_24) & (atr_24 > 1e-12), atr_4 / np.maximum(atr_24, 1e-12), 1.0)

    # 2) Wilder ADX(14), +DI, -DI
    up_move = np.zeros(n, dtype=np.float64)
    dn_move = np.zeros(n, dtype=np.float64)
    up_move[1:] = h[1:] - h[:-1]
    dn_move[1:] = l[:-1] - l[1:]
    plus_dm = np.where((up_move > dn_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0.0), dn_move, 0.0)

    p = 14
    alpha = 1.0 / float(p)
    sm_tr = np.zeros(n, dtype=np.float64)
    sm_pdm = np.zeros(n, dtype=np.float64)
    sm_mdm = np.zeros(n, dtype=np.float64)
    if n >= p:
        sm_tr[p - 1] = float(np.mean(tr[:p]))
        sm_pdm[p - 1] = float(np.mean(plus_dm[:p]))
        sm_mdm[p - 1] = float(np.mean(minus_dm[:p]))
        for i in range(p, n):
            sm_tr[i] = sm_tr[i - 1] + alpha * (tr[i] - sm_tr[i - 1])
            sm_pdm[i] = sm_pdm[i - 1] + alpha * (plus_dm[i] - sm_pdm[i - 1])
            sm_mdm[i] = sm_mdm[i - 1] + alpha * (minus_dm[i] - sm_mdm[i - 1])

    plus_di = np.where(sm_tr > 1e-12, 100.0 * sm_pdm / np.maximum(sm_tr, 1e-12), 0.0)
    minus_di = np.where(sm_tr > 1e-12, 100.0 * sm_mdm / np.maximum(sm_tr, 1e-12), 0.0)
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 1e-9, 100.0 * np.abs(plus_di - minus_di) / np.maximum(di_sum, 1e-9), 0.0)
    adx_14 = np.zeros(n, dtype=np.float64)
    if n >= 2 * p:
        adx_14[2 * p - 1] = float(np.mean(dx[p : 2 * p]))
        for i in range(2 * p, n):
            adx_14[i] = adx_14[i - 1] + alpha * (dx[i] - adx_14[i - 1])

    # 3) Choppiness Index(14)
    tr_sum14 = pd.Series(tr).rolling(p, min_periods=p).sum().to_numpy(dtype=np.float64)
    hh14 = pd.Series(h).rolling(p, min_periods=p).max().to_numpy(dtype=np.float64)
    ll14 = pd.Series(l).rolling(p, min_periods=p).min().to_numpy(dtype=np.float64)
    span14 = hh14 - ll14
    ratio_chop = np.where(np.isfinite(tr_sum14) & np.isfinite(span14) & (span14 > 1e-12), tr_sum14 / np.maximum(span14, 1e-12), 1.0)
    chop_14 = np.where(
        np.isfinite(tr_sum14) & (span14 > 1e-12),
        100.0 * np.log10(np.maximum(ratio_chop, 1.0)) / math.log10(float(p)),
        50.0,
    )

    # 4) Deribit BTC DVOL 72h z-score (strictly aligned ts_dvol <= ts_xrp)
    dvol_z_72h = np.zeros(n, dtype=np.float64)
    if df_dvol_1h is not None and not df_dvol_1h.empty:
        dts = df_dvol_1h["ts"].to_numpy(dtype=np.int64)
        dv = df_dvol_1h["dvol_close"].to_numpy(dtype=np.float64)
        s_dv = pd.Series(dv)
        dm = s_dv.rolling(72, min_periods=24).mean().to_numpy(dtype=np.float64)
        ds = s_dv.rolling(72, min_periods=24).std(ddof=0).to_numpy(dtype=np.float64)
        dz = np.where(np.isfinite(dm) & (ds > 1e-9), (dv - dm) / np.maximum(ds, 1e-9), 0.0)
        idx_d = np.searchsorted(dts, ts, side="right") - 1
        dvol_z_72h = np.where(idx_d >= 0, dz[np.maximum(idx_d, 0)], 0.0)

    # 5) OI 4h delta % (strictly aligned ts_oi <= ts_xrp)
    oi_delta_4h_pct = np.zeros(n, dtype=np.float64)
    if df_oi_1h is not None and not df_oi_1h.empty:
        ots = df_oi_1h["ts"].to_numpy(dtype=np.int64)
        ov = df_oi_1h["oi"].to_numpy(dtype=np.float64)
        od4 = np.zeros(len(ov), dtype=np.float64)
        if len(ov) > 4:
            od4[4:] = (ov[4:] / np.maximum(ov[:-4], 1e-9) - 1.0) * 100.0
        idx_o = np.searchsorted(ots, ts, side="right") - 1
        oi_delta_4h_pct = np.where(idx_o >= 0, od4[np.maximum(idx_o, 0)], 0.0)

    # 6) Funding rate bps (settled funding ts <= ts_xrp + HOUR_MS? Strictly <= ts_xrp + HOUR_MS would leak end-of-bar settlement if evaluated at open; use <= ts_xrp!)
    funding_bps = np.zeros(n, dtype=np.float64)
    if df_funding is not None and not df_funding.empty:
        fts = df_funding["ts"].to_numpy(dtype=np.int64)
        fv = df_funding["funding_rate"].to_numpy(dtype=np.float64) * 10_000.0
        idx_f = np.searchsorted(fts, ts, side="right") - 1
        funding_bps = np.where(idx_f >= 0, fv[np.maximum(idx_f, 0)], 0.0)

    # 7) Long/Short Ratio 168h causal z-score
    ls_ratio_z = np.zeros(n, dtype=np.float64)
    if df_ls_1h is not None and not df_ls_1h.empty:
        lts = df_ls_1h["ts"].to_numpy(dtype=np.int64)
        lv = df_ls_1h["buy_ratio"].to_numpy(dtype=np.float64) / np.maximum(df_ls_1h["sell_ratio"].to_numpy(dtype=np.float64), 1e-6)
        slv = pd.Series(lv)
        lm = slv.rolling(168, min_periods=24).mean().to_numpy(dtype=np.float64)
        lsd = slv.rolling(168, min_periods=24).std(ddof=0).to_numpy(dtype=np.float64)
        lz = np.where(np.isfinite(lm) & (lsd > 1e-9), (lv - lm) / np.maximum(lsd, 1e-9), 0.0)
        idx_l = np.searchsorted(lts, ts, side="right") - 1
        ls_ratio_z = np.where(idx_l >= 0, lz[np.maximum(idx_l, 0)], 0.0)

    ret_4h_bps = np.zeros(n, dtype=np.float64)
    if n > 4:
        ret_4h_bps[4:] = (c[4:] / np.maximum(c[:-4], 1e-9) - 1.0) * 10_000.0

    return {
        "ts_open_ms": ts,
        "ts_close_ms": ts + HOUR_MS,
        "vol_ratio_1h_24h": vol_ratio_1h_24h,
        "adx_14": adx_14,
        "plus_di_14": plus_di,
        "minus_di_14": minus_di,
        "chop_14": chop_14,
        "dvol_z_72h": dvol_z_72h,
        "oi_delta_4h_pct": oi_delta_4h_pct,
        "funding_bps": funding_bps,
        "ls_ratio_z": ls_ratio_z,
        "ret_4h_bps": ret_4h_bps,
    }


def align_1h_indicators_to_1m(ind_1h: dict[str, np.ndarray], ts_1m: np.ndarray) -> dict[str, np.ndarray]:
    """Project closed 1h indicators onto 1m timestamps strictly causally (`ts_1h_close <= ts_1m`)."""
    close_1h = ind_1h["ts_close_ms"]
    idx = np.searchsorted(close_1h, ts_1m, side="right") - 1
    valid = idx >= 0
    safe_idx = np.maximum(idx, 0)
    out: dict[str, np.ndarray] = {}
    for k, arr in ind_1h.items():
        if k in ("ts_open_ms", "ts_close_ms"):
            continue
        default_v = 50.0 if k == "chop_14" else (1.0 if k == "vol_ratio_1h_24h" else 0.0)
        out[k] = np.where(valid, arr[safe_idx], default_v)
    return out


def verify_all_indicators_zero_lookahead(
    df_xrp_1h: pd.DataFrame,
    *,
    df_dvol_1h: pd.DataFrame | None = None,
    df_oi_1h: pd.DataFrame | None = None,
    df_funding: pd.DataFrame | None = None,
    df_ls_1h: pd.DataFrame | None = None,
    perturb_factor: float = 1.40,
) -> float:
    """Perturb all future bars (`> mid`) by `+40%` across OHLCV, DVOL, OI, Funding, L/S, and LiqMap; return max diff."""
    mid = len(df_xrp_1h) // 2
    t_mid_close = int(df_xrp_1h["ts"].iloc[mid]) + HOUR_MS

    base = compute_causal_1h_indicators(
        df_xrp_1h, df_dvol_1h=df_dvol_1h, df_oi_1h=df_oi_1h, df_funding=df_funding, df_ls_1h=df_ls_1h
    )

    x_p = df_xrp_1h.copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col in x_p.columns:
            x_p.loc[mid + 1 :, col] *= perturb_factor

    dv_p = None
    if df_dvol_1h is not None and not df_dvol_1h.empty:
        dv_p = df_dvol_1h.copy()
        dv_p.loc[dv_p["ts"] > int(df_xrp_1h["ts"].iloc[mid]), "dvol_close"] *= perturb_factor

    oi_p = None
    if df_oi_1h is not None and not df_oi_1h.empty:
        oi_p = df_oi_1h.copy()
        oi_p.loc[oi_p["ts"] > int(df_xrp_1h["ts"].iloc[mid]), "oi"] *= perturb_factor

    fn_p = None
    if df_funding is not None and not df_funding.empty:
        fn_p = df_funding.copy()
        fn_p.loc[fn_p["ts"] > int(df_xrp_1h["ts"].iloc[mid]), "funding_rate"] *= perturb_factor

    ls_p = None
    if df_ls_1h is not None and not df_ls_1h.empty:
        ls_p = df_ls_1h.copy()
        m_ls = ls_p["ts"] > int(df_xrp_1h["ts"].iloc[mid])
        ls_p.loc[m_ls, "buy_ratio"] = np.minimum(0.99, ls_p.loc[m_ls, "buy_ratio"] * 1.2)
        ls_p.loc[m_ls, "sell_ratio"] = 1.0 - ls_p.loc[m_ls, "buy_ratio"]

    pert = compute_causal_1h_indicators(x_p, df_dvol_1h=dv_p, df_oi_1h=oi_p, df_funding=fn_p, df_ls_1h=ls_p)
    max_diff = 0.0
    for k in ("vol_ratio_1h_24h", "adx_14", "plus_di_14", "minus_di_14", "chop_14", "dvol_z_72h", "oi_delta_4h_pct", "funding_bps", "ls_ratio_z"):
        diff = float(np.max(np.abs(base[k][: mid + 1] - pert[k][: mid + 1])))
        if diff > max_diff:
            max_diff = diff

    # Also verify causal LiqMap Sunday-close slice zero-lookahead
    arr_base = df_xrp_1h[df_xrp_1h["ts"] + HOUR_MS <= t_mid_close].tail(96)[["ts", "open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)
    arr_pert = x_p[x_p["ts"] + HOUR_MS <= t_mid_close].tail(96)[["ts", "open", "high", "low", "close", "volume"]].to_numpy(dtype=np.float64)
    if len(arr_base) >= 24:
        hm1 = build_heatmap(arr_base, price_bins=80, symbol="XRPUSDT")
        hm2 = build_heatmap(arr_pert, price_bins=80, symbol="XRPUSDT")
        pdiff = float(np.max(np.abs(np.asarray(hm1["current_profile"]) - np.asarray(hm2["current_profile"]))))
        max_diff = max(max_diff, pdiff)
    return max_diff


# ---------------------------------------------------------------------------
# PART 2B: DynDCA v3 Cycle-Trace + Weekend-Flatten + Filter Ablation Simulator
# ---------------------------------------------------------------------------


def apply_enhancement_to_regimes(
    base_regs: np.ndarray,
    ts_ms: np.ndarray,
    ind: dict[str, np.ndarray],
    *,
    enable_e1_dvol: bool = False,
    enable_e2_adx_chop: bool = False,
    enable_e3_squeeze: bool = False,
    enable_e6_monday_avoid: bool = False,
) -> np.ndarray:
    """Apply causal entry/direction filters onto `DynDCA v3` 4-way regime array."""
    regs = np.array(base_regs, dtype=object, copy=True)

    if enable_e2_adx_chop:
        adx = ind["adx_14"]
        chop = ind["chop_14"]
        pdi = ind["plus_di_14"]
        mdi = ind["minus_di_14"]
        r4 = ind["ret_4h_bps"]
        strong_trend = (adx >= 25.0) & (chop <= 42.0)
        bull_trend = strong_trend & (pdi > mdi) & (r4 > 0.0)
        bear_trend = strong_trend & (mdi > pdi) & (r4 < 0.0)
        conflicted = strong_trend & (~bull_trend) & (~bear_trend)
        runaway = (adx >= 40.0) & (chop <= 34.0)
        regs = np.where((regs != "VOL_SHOCK") & bull_trend, "TREND_UP", regs)
        regs = np.where((regs != "VOL_SHOCK") & bear_trend, "TREND_DOWN", regs)
        regs = np.where(conflicted | runaway, "VOL_SHOCK", regs)

    if enable_e3_squeeze:
        fbps = ind["funding_bps"]
        oid4 = ind["oi_delta_4h_pct"]
        lsz = ind["ls_ratio_z"]
        # Block SHORT entries during negative-funding OI build-up (short-squeeze setup)
        short_squeeze_risk = (regs == "TREND_DOWN") & (fbps < -1.0) & (oid4 > 2.0)
        # Block LONG entries during extreme crowded longs
        long_crowd_risk = ((regs == "RANGE_CHOP") | (regs == "TREND_UP")) & (fbps > 4.0) & (lsz > 1.8)
        regs = np.where(short_squeeze_risk | long_crowd_risk, "VOL_SHOCK", regs)

    if enable_e1_dvol:
        vol_spike = (ind["dvol_z_72h"] > 1.5) | (ind["vol_ratio_1h_24h"] > 1.75)
        regs = np.where(vol_spike, "VOL_SHOCK", regs)

    if enable_e6_monday_avoid:
        mon_win = build_monday_sweep_window_mask(ts_ms)
        mon_spike = mon_win & ((ind["dvol_z_72h"] > 0.75) | (ind["vol_ratio_1h_24h"] > 1.25))
        regs = np.where(mon_spike, "VOL_SHOCK", regs)

    return regs


def simulate_dyndca_v3_with_trace(
    ts_bar: np.ndarray,
    high_bar: np.ndarray,
    low_bar: np.ndarray,
    close_bar: np.ndarray,
    regimes_bar: np.ndarray,
    *,
    bar_minutes: int,
    atr_bps_bar: np.ndarray,
    funding_ts: np.ndarray | None = None,
    funding_rate: np.ndarray | None = None,
    spread_bps: float = 1.4,
    base_margin_vst: float = 100.0,
    leverage: float = 10.0,
    step_atr_mult: float = 1.05,
    step_spread_mult: float = 2.2,
    tp_min_bps: float = 130.0,
    tp_step_mult: float = 1.05,
    hard_sl_bps: float = 420.0,
    cycle_ttl_minutes: int = 2880,
    max_levels: int = 3,
    cooldown_after_sl_min: int = 120,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    entry_allowed_mask: np.ndarray | None = None,
    force_flatten_mask: np.ndarray | None = None,
    record_cycles: bool = False,
) -> dict[str, Any]:
    """Exact parity wrapper matching `simulate_xrp_dyndca_grid_1m_v3`/`bar_v3` + cycle attribution & weekend flatten."""
    ts = np.asarray(ts_bar, dtype=np.int64)
    h = np.asarray(high_bar, dtype=np.float64)
    l = np.asarray(low_bar, dtype=np.float64)
    c = np.asarray(close_bar, dtype=np.float64)
    regs = np.asarray(regimes_bar, dtype=object)
    atr_arr = np.asarray(atr_bps_bar, dtype=np.float64)
    n = len(c)
    if n < 10:
        return {"available": False, "n_cycles": 0, "v3_total_pnl_vst": 0.0, "v3_pf": 0.0, "v3_max_dd_vst": 0.0, "v3_calmar": 0.0, "cycles": []}

    b_min = max(1, int(bar_minutes))
    bar_ms = b_min * 60_000
    ttl_bars = max(1, int(math.ceil(float(cycle_ttl_minutes) / b_min)))
    cd_bars = max(0, int(math.ceil(float(cooldown_after_sl_min) / b_min)))
    eff_max_levels = max(1, min(4, int(max_levels)))
    level_weights = (1.0, 1.25, 1.50, 1.75)[:eff_max_levels]
    base_notional = float(base_margin_vst) * float(leverage)

    has_funding = funding_ts is not None and funding_rate is not None and len(funding_ts) > 0
    f_ts = np.asarray(funding_ts, dtype=np.int64) if has_funding else np.zeros(0, dtype=np.int64)
    f_r = np.asarray(funding_rate, dtype=np.float64) if has_funding else np.zeros(0, dtype=np.float64)

    total_pnl = gross_wins = gross_losses = equity = peak_eq = max_dd = total_funding = 0.0
    n_cycles = n_sl = n_tp = n_flat = 0
    cycles_log: list[dict[str, Any]] = []

    side = 0
    qty = avg_px = anchor_px = step_bps = cycle_fees = cycle_funding = 0.0
    next_level = cycle_start_i = 0
    l1_fill_i = sl_cooldown_until_i = -1
    entry_ts_cur = 0

    for i in range(n):
        cur_reg = str(regs[i]).upper()
        if side == 0:
            if i < sl_cooldown_until_i:
                continue
            if entry_allowed_mask is not None and not bool(entry_allowed_mask[i]):
                continue
            if cur_reg == "VOL_SHOCK":
                continue
            side = -1 if cur_reg == "TREND_DOWN" else 1
            anchor_px = float(c[i])
            step_bps = max(float(step_atr_mult) * float(atr_arr[i]), float(step_spread_mult) * float(spread_bps))
            next_level = 0
            qty = avg_px = cycle_fees = cycle_funding = 0.0
            cycle_start_i = i
            l1_fill_i = -1
            entry_ts_cur = int(ts[i])

        # Do not add new grid levels on a forced-flatten bar
        can_add = True if force_flatten_mask is None else (not bool(force_flatten_mask[i]))
        while can_add and next_level < eff_max_levels:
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
            if force_flatten_mask is not None and bool(force_flatten_mask[i]):
                side = 0
            continue

        if has_funding and i > l1_fill_i:
            lo_f = int(np.searchsorted(f_ts, int(ts[i]), side="left"))
            hi_f = int(np.searchsorted(f_ts, int(ts[i]) + bar_ms, side="left"))
            if hi_f > lo_f:
                fr_sum = float(np.sum(f_r[lo_f:hi_f]))
                if fr_sum != 0.0:
                    fc = float(side) * (qty * float(c[i])) * fr_sum
                    cycle_funding += fc
                    total_funding += fc

        adv_px = l[i] if side == 1 else h[i]
        upnl_adv = float(side) * qty * (adv_px - avg_px) - cycle_funding
        if peak_eq - (equity + upnl_adv) > max_dd:
            max_dd = peak_eq - (equity + upnl_adv)

        tp_bps = max(float(tp_min_bps), float(tp_step_mult) * step_bps)
        tp_px = avg_px * (1.0 + float(side) * tp_bps / 10_000.0)
        sl_px = avg_px * (1.0 - float(side) * float(hard_sl_bps) / 10_000.0)

        sl_hit = (l[i] <= sl_px) if side == 1 else (h[i] >= sl_px)
        tp_hit = (i > l1_fill_i) and ((h[i] >= tp_px) if side == 1 else (l[i] <= tp_px))
        ttl_hit = (i - cycle_start_i) >= ttl_bars
        flat_hit = (force_flatten_mask is not None) and bool(force_flatten_mask[i])

        closed = False
        was_sl = False
        realized = 0.0
        if sl_hit:
            exit_fee = qty * sl_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (sl_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            was_sl = True
            n_sl += 1
        elif tp_hit:
            exit_fee = qty * tp_px * (maker_fee_bps / 10_000.0)
            realized = float(side) * qty * (tp_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            n_tp += 1
        elif flat_hit or ttl_hit or i == n - 1:
            ex_px = float(c[i])
            exit_fee = qty * ex_px * ((taker_fee_bps + 0.5 * spread_bps) / 10_000.0)
            realized = float(side) * qty * (ex_px - avg_px) - cycle_fees - exit_fee - cycle_funding
            closed = True
            n_flat += 1

        if closed:
            n_cycles += 1
            total_pnl += realized
            if realized >= 0.0:
                gross_wins += realized
            else:
                gross_losses += abs(realized)
            equity += realized
            if equity > peak_eq:
                peak_eq = equity
            max_dd = max(max_dd, peak_eq - equity)
            if record_cycles:
                dow = datetime.fromtimestamp(entry_ts_cur / 1000.0, tz=timezone.utc).weekday()
                cycles_log.append({
                    "entry_ts_ms": entry_ts_cur,
                    "dow": dow,
                    "dow_name": DOW_NAMES[dow],
                    "side": "LONG" if side == 1 else "SHORT",
                    "pnl": realized,
                    "was_sl": was_sl,
                })
            if was_sl and cd_bars > 0:
                sl_cooldown_until_i = i + cd_bars
            side = 0
            qty = 0.0
            avg_px = 0.0
            next_level = 0
            l1_fill_i = -1

    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else (10.0 if gross_wins > 0 else 0.0)
    calmar = (total_pnl / max(max_dd, 1e-6)) if total_pnl != 0.0 else 0.0
    return {
        "available": True,
        "n_cycles": int(n_cycles),
        "n_tp_exits": int(n_tp),
        "n_sl_exits": int(n_sl),
        "n_flatten_or_ttl_exits": int(n_flat),
        "v3_total_pnl_vst": round(total_pnl, 2),
        "v3_pf": round(pf, 3),
        "v3_calmar": round(calmar, 3),
        "v3_max_dd_vst": round(max_dd, 2),
        "total_funding_vst": round(total_funding, 2),
        "cycles": cycles_log,
    }


def summarize_dow_attribution(cycles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate completed cycle performance by UTC entry day-of-week (`Mon..Sun` + `Weekday`/`Weekend`)."""
    buckets: dict[str, list[dict[str, Any]]] = {d: [] for d in DOW_NAMES}
    buckets["Weekday_Mon_Fri"] = []
    buckets["Weekend_Sat_Sun"] = []
    for cy in cycles:
        dn = cy["dow_name"]
        buckets[dn].append(cy)
        if int(cy["dow"]) < 5:
            buckets["Weekday_Mon_Fri"].append(cy)
        else:
            buckets["Weekend_Sat_Sun"].append(cy)

    out: dict[str, dict[str, Any]] = {}
    for k, arr in buckets.items():
        m = len(arr)
        if m == 0:
            out[k] = {"n_cycles": 0, "net_pnl": 0.0, "wr_pct": 0.0, "pf": 0.0, "sl_count": 0}
            continue
        pnls = [float(x["pnl"]) for x in arr]
        wins = sum(p for p in pnls if p >= 0.0)
        losses = sum(abs(p) for p in pnls if p < 0.0)
        wr = 100.0 * sum(1 for p in pnls if p > 0.0) / m
        pf = (wins / losses) if losses > 1e-9 else (10.0 if wins > 0 else 0.0)
        out[k] = {
            "n_cycles": m,
            "net_pnl": round(sum(pnls), 2),
            "wr_pct": round(wr, 1),
            "pf": round(pf, 3),
            "sl_count": sum(1 for x in arr if x["was_sl"]),
        }
    return out


# ---------------------------------------------------------------------------
# Full Research Orchestrator & Report Writer
# ---------------------------------------------------------------------------


def run_study(*, cycle_4y_dir: Path, arena_360d_dir: Path, out_dir: Path) -> dict[str, Any]:
    manifest_360 = json.loads((arena_360d_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_start = int(manifest_360["eval_start_ms"])
    dev_end = int(manifest_360["dev_end_ms"])
    blind_start = int(manifest_360["blind_start_ms"])
    blind_end = int(manifest_360["blind_end_ms"])

    df_xrp_1h_4y = _load_parquet(cycle_4y_dir / "XRPUSDT_ohlcv_1h.parquet")
    df_btc_1h_4y = _load_parquet(cycle_4y_dir / "BTCUSDT_ohlcv_1h.parquet")
    df_dvol_4y = _load_parquet(cycle_4y_dir / "DERIBIT_BTC_dvol_1h.parquet")
    df_oi_4y = _load_parquet(cycle_4y_dir / "XRPUSDT_oi_1h.parquet")
    df_fn_4y = _load_parquet(cycle_4y_dir / "XRPUSDT_funding.parquet")
    df_ls_4y = _load_parquet(cycle_4y_dir / "XRPUSDT_ls_ratio_1h.parquet")

    # 1) Zero-lookahead proof across ALL causal indicators & LiqMap
    zero_la_max = verify_all_indicators_zero_lookahead(
        df_xrp_1h_4y,
        df_dvol_1h=df_dvol_4y,
        df_oi_1h=df_oi_4y,
        df_funding=df_fn_4y,
        df_ls_1h=df_ls_4y,
    )

    # 2) PART 1: Weekend Range & Monday Sweep Study (4Y 1h + 355d 1m + Cross-Asset)
    wknd_4y_xrp_cme = analyze_weekend_ranges_and_sweeps(
        df_xrp_1h_4y, bar_ms=HOUR_MS, mode="W_CME",
        df_1h_for_liqmap=df_xrp_1h_4y, df_oi_1h=df_oi_4y, df_funding=df_fn_4y, df_ls_1h=df_ls_4y, symbol="XRPUSDT",
    )
    wknd_4y_xrp_cal = analyze_weekend_ranges_and_sweeps(
        df_xrp_1h_4y, bar_ms=HOUR_MS, mode="W_CAL",
        df_1h_for_liqmap=df_xrp_1h_4y, df_oi_1h=df_oi_4y, df_funding=df_fn_4y, df_ls_1h=df_ls_4y, symbol="XRPUSDT",
    )

    df_xrp_1m_360 = _load_parquet(arena_360d_dir / "XRPUSDT_ohlcv_1m.parquet")
    df_xrp_1m_eval = df_xrp_1m_360[(df_xrp_1m_360["ts"] >= eval_start) & (df_xrp_1m_360["ts"] <= blind_end)].reset_index(drop=True)
    df_xrp_1h_merged = _merge_parquets(
        [cycle_4y_dir / "XRPUSDT_ohlcv_1h.parquet", arena_360d_dir / "XRPUSDT_ohlcv_1h.parquet"],
        ["ts", "open", "high", "low", "close", "volume"],
    )
    wknd_355d_xrp_cme = analyze_weekend_ranges_and_sweeps(
        df_xrp_1m_eval, bar_ms=60_000, mode="W_CME",
        df_1h_for_liqmap=df_xrp_1h_merged, df_oi_1h=df_oi_4y, df_funding=df_fn_4y, df_ls_1h=df_ls_4y, symbol="XRPUSDT",
    )
    wknd_355d_xrp_cal = analyze_weekend_ranges_and_sweeps(
        df_xrp_1m_eval, bar_ms=60_000, mode="W_CAL",
        df_1h_for_liqmap=df_xrp_1h_merged, df_oi_1h=df_oi_4y, df_funding=df_fn_4y, df_ls_1h=df_ls_4y, symbol="XRPUSDT",
    )

    cross_asset_4y_cme: dict[str, Any] = {"XRPUSDT": wknd_4y_xrp_cme}
    for sym in ("BTCUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT"):
        p_ohlcv = cycle_4y_dir / f"{sym}_ohlcv_1h.parquet"
        p_oi = cycle_4y_dir / f"{sym}_oi_1h.parquet"
        p_fn = cycle_4y_dir / f"{sym}_funding.parquet"
        p_ls = cycle_4y_dir / f"{sym}_ls_ratio_1h.parquet"
        if p_ohlcv.is_file():
            df_s = _load_parquet(p_ohlcv)
            cross_asset_4y_cme[sym] = analyze_weekend_ranges_and_sweeps(
                df_s, bar_ms=HOUR_MS, mode="W_CME",
                df_1h_for_liqmap=df_s,
                df_oi_1h=_load_parquet(p_oi) if p_oi.is_file() else None,
                df_funding=_load_parquet(p_fn) if p_fn.is_file() else None,
                df_ls_1h=_load_parquet(p_ls) if p_ls.is_file() else None,
                symbol=sym,
            )

    # 3) PART 2: Prepare Causal Regimes + Indicators for 4Y 1h and 355d 1m
    ts1h = df_xrp_1h_4y["ts"].to_numpy(dtype=np.int64)
    h1h = df_xrp_1h_4y["high"].to_numpy(dtype=np.float64)
    l1h = df_xrp_1h_4y["low"].to_numpy(dtype=np.float64)
    c1h = df_xrp_1h_4y["close"].to_numpy(dtype=np.float64)
    regs1h_base, atr1h = _build_causal_1h_regimes_and_atr(df_xrp_1h_4y, df_btc_1h_4y)
    f_ts_4y = df_fn_4y["ts"].to_numpy(dtype=np.int64)
    f_r_4y = df_fn_4y["funding_rate"].to_numpy(dtype=np.float64)
    ind_1h_4y = compute_causal_1h_indicators(
        df_xrp_1h_4y, df_dvol_1h=df_dvol_4y, df_oi_1h=df_oi_4y, df_funding=df_fn_4y, df_ls_1h=df_ls_4y
    )

    store_360 = CausalArenaDatasetStore(arena_360d_dir, compact_1m_float32=True)
    from tools.run_indicator_arena import _compute_real_xrp_causal_regimes_and_atr

    x_1m = _compute_real_xrp_causal_regimes_and_atr(store_360)
    if x_1m is None:
        raise RuntimeError("Failed to compute 355d 1m XRP causal regimes")
    t1m, h1m, l1m, c1m, r1m_base, a1m = x_1m

    # Merge 4Y + 360d 1h derivatives for 100% causal coverage across full 355d 1m window
    df_dvol_m = _merge_parquets([cycle_4y_dir / "DERIBIT_BTC_dvol_1h.parquet", arena_360d_dir / "DERIBIT_BTC_dvol_1h.parquet"], ["ts", "dvol_close"])
    df_fn_m = _merge_parquets([cycle_4y_dir / "XRPUSDT_funding.parquet", arena_360d_dir / "XRPUSDT_funding.parquet"], ["ts", "funding_rate"])
    df_ls_m = _merge_parquets([cycle_4y_dir / "XRPUSDT_ls_ratio_1h.parquet", arena_360d_dir / "XRPUSDT_ls_ratio_1h.parquet"], ["ts", "buy_ratio", "sell_ratio"])
    ind_1h_merged = compute_causal_1h_indicators(
        df_xrp_1h_merged, df_dvol_1h=df_dvol_m, df_oi_1h=df_oi_4y, df_funding=df_fn_m, df_ls_1h=df_ls_m
    )
    ind_1m = align_1h_indicators_to_1m(ind_1h_merged, t1m)

    # 3a) Day-of-Week Attribution on P4_baseline & V31_CompactCap_2Lvl
    m_full_1m = (t1m >= eval_start) & (t1m <= blind_end)
    m_dev_1m = (t1m >= eval_start) & (t1m <= dev_end)
    m_oos_1m = (t1m >= blind_start) & (t1m <= blind_end)
    m_dev_4y = ts1h <= DEV_4Y_END_MS
    m_oos_4y = ts1h >= BLIND_4Y_START_MS

    v31_compact_params = dict(step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=145.0, tp_step_mult=1.05, hard_sl_bps=340.0, max_levels=2, cooldown_after_sl_min=120)

    dow_attribution: dict[str, Any] = {}
    for label, preset in (("P4_baseline", PRESET_P4_V3), ("V31_CompactCap_2Lvl", v31_compact_params)):
        dow_attribution[label] = {}
        for vname, sp in (("BINGX_MAINNET_1_4bps", 1.4), ("BINGX_VST_28bps", 28.0)):
            r355 = simulate_dyndca_v3_with_trace(
                t1m[m_full_1m], h1m[m_full_1m], l1m[m_full_1m], c1m[m_full_1m], r1m_base[m_full_1m],
                bar_minutes=1, atr_bps_bar=a1m[m_full_1m], spread_bps=sp, record_cycles=True, **preset,
            )
            r4y = simulate_dyndca_v3_with_trace(
                ts1h, h1h, l1h, c1h, regs1h_base,
                bar_minutes=60, atr_bps_bar=atr1h, funding_ts=f_ts_4y, funding_rate=f_r_4y,
                spread_bps=sp, record_cycles=True, **preset,
            )
            dow_attribution[label][vname] = {
                "native_355d_1m": summarize_dow_attribution(r355["cycles"]),
                "cycle_4y_1h": summarize_dow_attribution(r4y["cycles"]),
            }

    # 3b) Precompute causal regime variants for E0..E6 on both 1m and 1h
    reg_variants_1m: dict[str, np.ndarray] = {
        "E0_P4_Baseline": r1m_base,
        "E1_DVOL_VolGate": apply_enhancement_to_regimes(r1m_base, t1m, ind_1m, enable_e1_dvol=True),
        "E2_ADX_CHOP_Regime": apply_enhancement_to_regimes(r1m_base, t1m, ind_1m, enable_e2_adx_chop=True),
        "E3_Derivatives_SqueezeGuard": apply_enhancement_to_regimes(r1m_base, t1m, ind_1m, enable_e3_squeeze=True),
        "E6_Monday_Avoid_Filter": apply_enhancement_to_regimes(r1m_base, t1m, ind_1m, enable_e6_monday_avoid=True),
    }
    reg_variants_1h: dict[str, np.ndarray] = {
        "E0_P4_Baseline": regs1h_base,
        "E1_DVOL_VolGate": apply_enhancement_to_regimes(regs1h_base, ts1h, ind_1h_4y, enable_e1_dvol=True),
        "E2_ADX_CHOP_Regime": apply_enhancement_to_regimes(regs1h_base, ts1h, ind_1h_4y, enable_e2_adx_chop=True),
        "E3_Derivatives_SqueezeGuard": apply_enhancement_to_regimes(regs1h_base, ts1h, ind_1h_4y, enable_e3_squeeze=True),
        "E6_Monday_Avoid_Filter": apply_enhancement_to_regimes(regs1h_base, ts1h, ind_1h_4y, enable_e6_monday_avoid=True),
    }

    _, wk_allow_1m, wk_flat_1m = build_weekend_membership_masks(t1m, 60_000, mode="W_CME", pre_close_flatten_ms=HOUR_MS)
    _, wk_allow_1h, wk_flat_1h = build_weekend_membership_masks(ts1h, HOUR_MS, mode="W_CME", pre_close_flatten_ms=HOUR_MS)
    _, wkcal_allow_1m, wkcal_flat_1m = build_weekend_membership_masks(t1m, 60_000, mode="W_CAL", pre_close_flatten_ms=HOUR_MS)
    _, wkcal_allow_1h, wkcal_flat_1h = build_weekend_membership_masks(ts1h, HOUR_MS, mode="W_CAL", pre_close_flatten_ms=HOUR_MS)

    scaled_wknd_params = dict(
        step_atr_mult=1.05, step_spread_mult=2.2, tp_min_bps=75.0, tp_step_mult=1.05, hard_sl_bps=260.0, max_levels=3, cooldown_after_sl_min=120
    )

    # Strict DEV_65PCT (355d 1m Mainnet) selection for E7_Combined_Best_DEV
    e0_dev = simulate_dyndca_v3_with_trace(
        t1m[m_dev_1m], h1m[m_dev_1m], l1m[m_dev_1m], c1m[m_dev_1m], r1m_base[m_dev_1m],
        bar_minutes=1, atr_bps_bar=a1m[m_dev_1m], spread_bps=1.4, **PRESET_P4_V3,
    )
    dev_improvers: list[str] = []
    single_scores: list[tuple[float, str]] = []
    for cand_k in ("E1_DVOL_VolGate", "E2_ADX_CHOP_Regime", "E3_Derivatives_SqueezeGuard", "E6_Monday_Avoid_Filter"):
        rc = simulate_dyndca_v3_with_trace(
            t1m[m_dev_1m], h1m[m_dev_1m], l1m[m_dev_1m], c1m[m_dev_1m], reg_variants_1m[cand_k][m_dev_1m],
            bar_minutes=1, atr_bps_bar=a1m[m_dev_1m], spread_bps=1.4, **PRESET_P4_V3,
        )
        single_scores.append((float(rc["v3_total_pnl_vst"]), cand_k))
        if float(rc["v3_total_pnl_vst"]) > float(e0_dev["v3_total_pnl_vst"]) and float(rc["v3_pf"]) >= float(e0_dev["v3_pf"]):
            dev_improvers.append(cand_k)

    if dev_improvers:
        e7_components = dev_improvers
    else:
        single_scores.sort(reverse=True)
        e7_components = [single_scores[0][1]]

    e7_flags = {
        "enable_e1_dvol": "E1_DVOL_VolGate" in e7_components,
        "enable_e2_adx_chop": "E2_ADX_CHOP_Regime" in e7_components,
        "enable_e3_squeeze": "E3_Derivatives_SqueezeGuard" in e7_components,
        "enable_e6_monday_avoid": "E6_Monday_Avoid_Filter" in e7_components,
    }
    reg_variants_1m["E7_Combined_Best_DEV"] = apply_enhancement_to_regimes(r1m_base, t1m, ind_1m, **e7_flags)
    reg_variants_1h["E7_Combined_Best_DEV"] = apply_enhancement_to_regimes(regs1h_base, ts1h, ind_1h_4y, **e7_flags)

    arm_order = (
        "E0_P4_Baseline",
        "E1_DVOL_VolGate",
        "E2_ADX_CHOP_Regime",
        "E3_Derivatives_SqueezeGuard",
        "E4_Weekend_Only_P4",
        "E5_Weekend_Only_ScaledTP",
        "E6_Monday_Avoid_Filter",
        "E7_Combined_Best_DEV",
    )

    def _strip(res: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in res.items() if k != "cycles"}

    ablation_355d: dict[str, dict[str, dict[str, Any]]] = {}
    ablation_4y: dict[str, dict[str, dict[str, Any]]] = {}
    weekend_extra_modes: dict[str, Any] = {}

    for vname, sp in (("BINGX_MAINNET_1_4bps", 1.4), ("BINGX_VST_28bps", 28.0)):
        ablation_355d[vname] = {}
        ablation_4y[vname] = {}
        for arm in arm_order:
            is_wk = arm in ("E4_Weekend_Only_P4", "E5_Weekend_Only_ScaledTP")
            p_kw = scaled_wknd_params if arm == "E5_Weekend_Only_ScaledTP" else PRESET_P4_V3
            rg_1m = r1m_base if is_wk else reg_variants_1m[arm]
            rg_1h = regs1h_base if is_wk else reg_variants_1h[arm]

            ablation_355d[vname][arm] = {}
            for wname, m in (("DEV_65PCT", m_dev_1m), ("BLIND_OOS_35PCT", m_oos_1m), ("FULL_355D", m_full_1m)):
                ablation_355d[vname][arm][wname] = _strip(
                    simulate_dyndca_v3_with_trace(
                        t1m[m], h1m[m], l1m[m], c1m[m], rg_1m[m],
                        bar_minutes=1, atr_bps_bar=a1m[m], spread_bps=sp,
                        entry_allowed_mask=wk_allow_1m[m] if is_wk else None,
                        force_flatten_mask=wk_flat_1m[m] if is_wk else None,
                        **p_kw,
                    )
                )

            ablation_4y[vname][arm] = {}
            for ep_name, s_ms, e_ms in EPOCHS_4Y:
                me = (ts1h >= s_ms) & (ts1h <= e_ms)
                ablation_4y[vname][arm][ep_name] = _strip(
                    simulate_dyndca_v3_with_trace(
                        ts1h[me], h1h[me], l1h[me], c1h[me], rg_1h[me],
                        bar_minutes=60, atr_bps_bar=atr1h[me], funding_ts=f_ts_4y, funding_rate=f_r_4y,
                        spread_bps=sp,
                        entry_allowed_mask=wk_allow_1h[me] if is_wk else None,
                        force_flatten_mask=wk_flat_1h[me] if is_wk else None,
                        **p_kw,
                    )
                )
            for w4_name, m4 in (("DEV_2022_2024", m_dev_4y), ("BLIND_2025_2026", m_oos_4y), ("FULL_4Y_TOTAL", np.ones(len(ts1h), dtype=bool))):
                ablation_4y[vname][arm][w4_name] = _strip(
                    simulate_dyndca_v3_with_trace(
                        ts1h[m4], h1h[m4], l1h[m4], c1h[m4], rg_1h[m4],
                        bar_minutes=60, atr_bps_bar=atr1h[m4], funding_ts=f_ts_4y, funding_rate=f_r_4y,
                        spread_bps=sp,
                        entry_allowed_mask=wk_allow_1h[m4] if is_wk else None,
                        force_flatten_mask=wk_flat_1h[m4] if is_wk else None,
                        **p_kw,
                    )
                )

        # Extra weekend hold-to-TP/SL vs pre-Monday flatten & W_CAL comparison
        weekend_extra_modes[vname] = {
            "W_CME_HoldToTPSL_P4_355d": _strip(simulate_dyndca_v3_with_trace(
                t1m[m_full_1m], h1m[m_full_1m], l1m[m_full_1m], c1m[m_full_1m], r1m_base[m_full_1m],
                bar_minutes=1, atr_bps_bar=a1m[m_full_1m], spread_bps=sp,
                entry_allowed_mask=wk_allow_1m[m_full_1m], force_flatten_mask=None, **PRESET_P4_V3,
            )),
            "W_CAL_PreMonFlatten_Scaled_355d": _strip(simulate_dyndca_v3_with_trace(
                t1m[m_full_1m], h1m[m_full_1m], l1m[m_full_1m], c1m[m_full_1m], r1m_base[m_full_1m],
                bar_minutes=1, atr_bps_bar=a1m[m_full_1m], spread_bps=sp,
                entry_allowed_mask=wkcal_allow_1m[m_full_1m], force_flatten_mask=wkcal_flat_1m[m_full_1m], **scaled_wknd_params,
            )),
            "W_CME_HoldToTPSL_P4_4Y": _strip(simulate_dyndca_v3_with_trace(
                ts1h, h1h, l1h, c1h, regs1h_base,
                bar_minutes=60, atr_bps_bar=atr1h, funding_ts=f_ts_4y, funding_rate=f_r_4y, spread_bps=sp,
                entry_allowed_mask=wk_allow_1h, force_flatten_mask=None, **PRESET_P4_V3,
            )),
        }

    # 4) Honest Out-of-Sample Verdict Computation (Mainnet 1.4 bps)
    mn355 = ablation_355d["BINGX_MAINNET_1_4bps"]
    mn4y = ablation_4y["BINGX_MAINNET_1_4bps"]

    wk_viable = False
    for wk_arm in ("E4_Weekend_Only_P4", "E5_Weekend_Only_ScaledTP"):
        o355 = mn355[wk_arm]["BLIND_OOS_35PCT"]
        o4y = mn4y[wk_arm]["BLIND_2025_2026"]
        if (
            float(o355["v3_total_pnl_vst"]) > 0.0
            and float(o355["v3_pf"]) >= 1.25
            and int(o355["n_cycles"]) >= 10
            and float(o4y["v3_total_pnl_vst"]) > 0.0
            and float(o4y["v3_pf"]) >= 1.25
        ):
            wk_viable = True
    weekend_only_verdict = "VIABLE_HIGH_PF" if wk_viable else "TOO_QUIET_OR_NO_EDGE"

    # Select top DEV enhancement strictly on 355d DEV_65PCT Mainnet, then verify BLIND_OOS + 4Y stability
    cand_24_7 = ("E1_DVOL_VolGate", "E2_ADX_CHOP_Regime", "E3_Derivatives_SqueezeGuard", "E6_Monday_Avoid_Filter", "E7_Combined_Best_DEV")
    best_dev_arm = max(
        cand_24_7,
        key=lambda a: (
            float(mn355[a]["DEV_65PCT"]["v3_total_pnl_vst"]),
            float(mn355[a]["DEV_65PCT"]["v3_pf"]),
            -float(mn355[a]["DEV_65PCT"]["v3_max_dd_vst"]),
        ),
    )
    e0_dev_m = mn355["E0_P4_Baseline"]["DEV_65PCT"]
    e0_oos_m = mn355["E0_P4_Baseline"]["BLIND_OOS_35PCT"]
    e0_4y_m = mn4y["E0_P4_Baseline"]["FULL_4Y_TOTAL"]
    bd_dev = mn355[best_dev_arm]["DEV_65PCT"]
    bd_oos = mn355[best_dev_arm]["BLIND_OOS_35PCT"]
    bd_4y = mn4y[best_dev_arm]["FULL_4Y_TOTAL"]

    beats_dev = float(bd_dev["v3_total_pnl_vst"]) > float(e0_dev_m["v3_total_pnl_vst"])
    beats_oos = (
        float(bd_oos["v3_total_pnl_vst"]) > float(e0_oos_m["v3_total_pnl_vst"])
        or (
            float(bd_oos["v3_total_pnl_vst"]) > 0.0
            and float(bd_oos["v3_pf"]) > float(e0_oos_m["v3_pf"])
            and float(bd_oos["v3_max_dd_vst"]) < float(e0_oos_m["v3_max_dd_vst"])
        )
    )
    stable_4y = (
        float(bd_4y["v3_total_pnl_vst"]) >= 0.90 * float(e0_4y_m["v3_total_pnl_vst"])
        and float(bd_4y["v3_pf"]) >= float(e0_4y_m["v3_pf"])
        and float(bd_4y["v3_max_dd_vst"]) <= float(e0_4y_m["v3_max_dd_vst"])
    )
    if zero_la_max == 0.0 and beats_dev and beats_oos and stable_4y:
        best_enhancement_verdict = f"UPGRADE_V3_WITH_{best_dev_arm.upper()}"
    else:
        best_enhancement_verdict = "KEEP_CLEAN_P4_OR_V31"

    report: dict[str, Any] = {
        "schema": "QE_WEEKEND_RANGE_AND_DYNDCA_V3_STUDY_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "weekend_only_verdict": weekend_only_verdict,
        "best_enhancement_verdict": best_enhancement_verdict,
        "best_dev_24_7_arm": best_dev_arm,
        "e7_combined_components": e7_components,
        "zero_lookahead_max_diff": zero_la_max,
        "weekend_study": {
            "xrp_4y_1h_W_CME": wknd_4y_xrp_cme,
            "xrp_4y_1h_W_CAL": wknd_4y_xrp_cal,
            "xrp_355d_1m_W_CME": wknd_355d_xrp_cme,
            "xrp_355d_1m_W_CAL": wknd_355d_xrp_cal,
            "cross_asset_4y_1h_W_CME": cross_asset_4y_cme,
        },
        "dow_attribution": dow_attribution,
        "weekend_extra_modes": weekend_extra_modes,
        "ablation_355d_1m": ablation_355d,
        "ablation_4y_1h": ablation_4y,
    }

    md_text = _render_markdown(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "WEEKEND_RANGE_AND_DYNDCA_V3_ENHANCEMENTS.json"
    md_path = out_dir / "WEEKEND_RANGE_AND_DYNDCA_V3_ENHANCEMENTS.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    report["md_path"] = str(md_path)
    report["json_path"] = str(json_path)
    return report


def _render_markdown(rep: dict[str, Any]) -> str:
    ws = rep["weekend_study"]
    x4_cme = ws["xrp_4y_1h_W_CME"]
    x4_cal = ws["xrp_4y_1h_W_CAL"]
    x1_cme = ws["xrp_355d_1m_W_CME"]
    x1_cal = ws["xrp_355d_1m_W_CAL"]
    lw = x1_cme["latest_completed_weekend"]

    lines = [
        "# Weekend Range / Monday Liquidation Sweeps & XRP DynDCA v3 Causal Enhancements Audit",
        "",
        f"- **Generated (UTC):** `{rep['generated_utc']}`",
        f"- **`WEEKEND_ONLY_VERDICT`:** **`{rep['weekend_only_verdict']}`**",
        f"- **`BEST_ENHANCEMENT_VERDICT`:** **`{rep['best_enhancement_verdict']}`** (Top DEV 24/7 candidate: `{rep['best_dev_24_7_arm']}`, `E7` components: `{rep['e7_combined_components']}`)",
        f"- **Zero-Lookahead Perturbation Max Diff (+40% future shift across all indicators & LiqMap):** `{rep['zero_lookahead_max_diff']:.2e}`",
        "",
        "## 1. Part 1 — Weekend Range & Post-Weekend Sweep Scorecard",
        "",
        "### 1.1 XRPUSDT (`W_CME`: Fri 21:00–Sun 21:00 UTC vs `W_CAL`: Sat 00:00–Sun 23:59 UTC; `10 bps` breach)",
        "| Dataset / Window | N | Med WR (bps) | P25–P75 WR | Wknd/Wkdy Vol | 24h High% | 24h Low% | 24h Double% (H/L 1st) | 24h Inside% | 48h Any Sweep% | 48h Double% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, blk in (
        ("4Y 1h `W_CME`", x4_cme),
        ("4Y 1h `W_CAL`", x4_cal),
        ("355d 1m `W_CME`", x1_cme),
        ("355d 1m `W_CAL`", x1_cal),
    ):
        p24 = blk["post_24h_10bps"]
        p48 = blk["post_48h_10bps"]
        lines.append(
            f"| {label} | {blk['n_weekends']} | **{blk['wr_bps_median']:.1f}** | {blk['wr_bps_p25']:.0f}–{blk['wr_bps_p75']:.0f} | "
            f"{blk['weekend_to_weekday_vol_ratio']:.2f}x | {p24['pct_sweep_high_only']:.1f}% | {p24['pct_sweep_low_only']:.1f}% | "
            f"{p24['pct_double_sweep']:.1f}% ({p24['double_high_first_pct']:.0f}/{p24['double_low_first_pct']:.0f}) | "
            f"{p24['pct_stay_inside']:.1f}% | **{p48.get('pct_any_sweep', 0.0):.1f}%** | {p48.get('pct_double_sweep', 0.0):.1f}% |"
        )

    lines.extend([
        "",
        "### 1.2 Cross-Asset 4Y 1h `W_CME` Comparison (`10 bps` sweep threshold & `>=15 bps` Sweep-Reclaim)",
        "| Symbol | N | Med WR (bps) | Wknd/Wkdy Vol | 24h Any Sweep% | 24h Double% | 48h Any Sweep% | Reclaim 4h% | Reclaim 12h% | Reclaim 24h% | Reach WMid 24h% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sym in ("XRPUSDT", "BTCUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT"):
        b = ws["cross_asset_4y_1h_W_CME"].get(sym)
        if not b or not b.get("available"):
            continue
        p24 = b["post_24h_10bps"]
        p48 = b["post_48h_10bps"]
        rc = b["sweep_reclaim_15bps"]
        lines.append(
            f"| `{sym}` | {b['n_weekends']} | {b['wr_bps_median']:.1f} | {b['weekend_to_weekday_vol_ratio']:.2f}x | "
            f"{p24['pct_any_sweep']:.1f}% | {p24['pct_double_sweep']:.1f}% | {p48.get('pct_any_sweep', 0.0):.1f}% | "
            f"{rc['reclaim_4h_pct']:.1f}% | {rc['reclaim_12h_pct']:.1f}% | {rc['reclaim_24h_pct']:.1f}% | {rc['reach_wmid_24h_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "### 1.3 Latest Completed Weekend Telemetry Template (`XRPUSDT` `355d 1m` `W_CME`)",
        f"- **Window:** `{lw['weekend_start_utc']}` -> `{lw['weekend_end_utc']}`",
        f"- **`WH`:** `{lw['wh']:.4f}` | **`WL`:** `{lw['wl']:.4f}` | **`WMid`:** `{lw['wmid']:.4f}` | **`WR_bps`:** `{lw['wr_bps']:.1f} bps` | **End Close:** `{lw['close_end']:.4f}` (`pos={lw['range_pos']:.2f}`)",
        "",
        "### 1.4 Which Side Sweeps FIRST? Causal Sunday-Close Predictors (`XRPUSDT` `4Y 1h W_CME`)",
        "| Predictor | DEV 2022–2024 Acc (k/N, p) | BLIND 2025–2026 Acc (k/N, p) | FULL 4Y Acc (k/N, p) |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for pname in ("LiqMap_Magnet", "Crowding_Contrarian", "Range_Location"):
        dv = x4_cme["predictors_dev_2022_2024"][pname]
        bl = x4_cme["predictors_blind_2025_2026"][pname]
        fl = x4_cme["predictors_full"][pname]
        lines.append(
            f"| `{pname}` | {dv['accuracy_pct']:.1f}% ({dv['correct']}/{dv['n']}, p={dv['binom_pvalue']:.4f}) | "
            f"**{bl['accuracy_pct']:.1f}%** ({bl['correct']}/{bl['n']}, p={bl['binom_pvalue']:.4f}) | "
            f"{fl['accuracy_pct']:.1f}% ({fl['correct']}/{fl['n']}, p={fl['binom_pvalue']:.4f}) |"
        )

    lines.extend([
        "",
        "## 2. Part 2.1 — Day-of-Week Attribution (`DynDCA v3 P4_baseline`, Mainnet 1.4 bps & VST 28 bps)",
        "| Entry Day (UTC) | 355d 1m Mainnet (N / PnL / PF / SL) | 355d 1m VST (N / PnL / PF / SL) | 4Y 1h Mainnet (N / PnL / PF / SL) | 4Y 1h VST (N / PnL / PF / SL) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    da_p4_mn = rep["dow_attribution"]["P4_baseline"]["BINGX_MAINNET_1_4bps"]
    da_p4_vs = rep["dow_attribution"]["P4_baseline"]["BINGX_VST_28bps"]
    for dk in (*DOW_NAMES, "Weekday_Mon_Fri", "Weekend_Sat_Sun"):
        a = da_p4_mn["native_355d_1m"][dk]
        b = da_p4_vs["native_355d_1m"][dk]
        c = da_p4_mn["cycle_4y_1h"][dk]
        d = da_p4_vs["cycle_4y_1h"][dk]
        lines.append(
            f"| `{dk}` | {a['n_cycles']} / {a['net_pnl']:+.1f} / {a['pf']:.2f} / {a['sl_count']} | "
            f"{b['n_cycles']} / {b['net_pnl']:+.1f} / {b['pf']:.2f} / {b['sl_count']} | "
            f"{c['n_cycles']} / {c['net_pnl']:+.1f} / {c['pf']:.2f} / {c['sl_count']} | "
            f"{d['n_cycles']} / {d['net_pnl']:+.1f} / {d['pf']:.2f} / {d['sl_count']} |"
        )

    lines.extend([
        "",
        "## 3. Part 2.2 — Causal Indicator & Weekend Enhancement Ablation (`E0..E7`)",
        "",
    ])
    for vkey, vlabel in (("BINGX_MAINNET_1_4bps", "BINGX_MAINNET (1.4 bps)"), ("BINGX_VST_28bps", "BINGX_VST (28 bps)")):
        lines.extend([
            f"### {vlabel}",
            "| Arm | 355d DEV PnL (PF/DD) | 355d BLIND OOS PnL (PF/DD) | 355d FULL PnL (PF/DD/N) | 4Y DEV 22-24 PnL (PF) | 4Y BLIND 25-26 PnL (PF) | 4Y FULL PnL (PF/DD/N) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for arm in rep["ablation_355d_1m"][vkey]:
            d3 = rep["ablation_355d_1m"][vkey][arm]["DEV_65PCT"]
            o3 = rep["ablation_355d_1m"][vkey][arm]["BLIND_OOS_35PCT"]
            f3 = rep["ablation_355d_1m"][vkey][arm]["FULL_355D"]
            d4 = rep["ablation_4y_1h"][vkey][arm]["DEV_2022_2024"]
            o4 = rep["ablation_4y_1h"][vkey][arm]["BLIND_2025_2026"]
            f4 = rep["ablation_4y_1h"][vkey][arm]["FULL_4Y_TOTAL"]
            lines.append(
                f"| `{arm}` | {d3['v3_total_pnl_vst']:+.1f} (`{d3['v3_pf']:.2f}`/`{d3['v3_max_dd_vst']:.0f}`) | "
                f"**{o3['v3_total_pnl_vst']:+.1f}** (`{o3['v3_pf']:.2f}`/`{o3['v3_max_dd_vst']:.0f}`) | "
                f"{f3['v3_total_pnl_vst']:+.1f} (`{f3['v3_pf']:.2f}`/`{f3['v3_max_dd_vst']:.0f}`/{f3['n_cycles']}) | "
                f"{d4['v3_total_pnl_vst']:+.1f} (`{d4['v3_pf']:.2f}`) | "
                f"{o4['v3_total_pnl_vst']:+.1f} (`{o4['v3_pf']:.2f}`) | "
                f"**{f4['v3_total_pnl_vst']:+.1f}** (`{f4['v3_pf']:.2f}`/`{f4['v3_max_dd_vst']:.0f}`/{f4['n_cycles']}) |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Weekend Range & XRP DynDCA v3 Enhancements Audit")
    p.add_argument("--cycle-4y-dir", type=Path, default=Path("data/cycle_4y_btc_universe"))
    p.add_argument("--arena-360d-dir", type=Path, default=Path("data/arena_360d_5pairs"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/xrp_dyndca"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_study(cycle_4y_dir=args.cycle_4y_dir, arena_360d_dir=args.arena_360d_dir, out_dir=args.out_dir)
    print(f"WEEKEND_ONLY_VERDICT={rep['weekend_only_verdict']}")
    print(f"BEST_ENHANCEMENT_VERDICT={rep['best_enhancement_verdict']}")
    print(f"ZERO_LOOKAHEAD_MAX_DIFF={rep['zero_lookahead_max_diff']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
