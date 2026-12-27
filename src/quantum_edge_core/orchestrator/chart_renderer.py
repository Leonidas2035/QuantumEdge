"""High-Res Institutional Multi-TF Dark-Theme Chart Renderer (`1600x1080`, `dpi=150`).

Renders crisp 2x2 (4h / 1h / 15m / 5m) PNG charts (~220-380 KB each) into
`/dev/shm/quantumedge/charts/<run_id>/` featuring:
- Real UTC time labels on X-axis (`HH:MM` on 5m/15m, `MM-DD HH:00` on 1h/4h)
- Compact color legend in figure header
- Candlesticks, EMA9 (cyan), EMA20 (amber), EMA50 (white--), Session VWAP (magenta-.),
  BB(20,2) subtle fill, 24h H/L (orange:), LiqMap S/L magnets with right-axis tags,
  recent Swing H/L markers, and active position ENTRY/SL/TP overlays
- Two clearly labeled sub-strips per panel: Volume (`Vol`) and RSI(14) (70/30 bands)
  + MACD(12,26,9) green/red histogram, with numeric `RSI=.. MACD=.. ATR=..bp` in title.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

_BG_FIG = "#0d1117"
_BG_AX = "#161b22"
_GRID = "#21262d"
_TEXT = "#e6edf3"
_MUTED = "#8b949e"
_UP = "#26a69a"
_DN = "#ef5350"
_EMA9 = "#39c5cf"
_EMA20 = "#d29922"
_EMA50 = "#e6edf3"
_VWAP = "#d2a8ff"
_BB = "#6e7681"
_D1 = "#f0883e"
_LIQ_S = "#56d364"
_LIQ_L = "#ff7b72"
_ENTRY = "#39d353"
_SL = "#ff7b72"
_TP = "#79c0ff"
_RSI = "#79c0ff"


def _extract_ohlcv(raw_bars: Any, limit: int = 56) -> list[tuple[float, float, float, float, float, float]]:
    """Return list of (ts_ms, open, high, low, close, volume)."""
    out: list[tuple[float, float, float, float, float, float]] = []
    for bar in list(raw_bars or [])[-limit:]:
        try:
            if isinstance(bar, Mapping):
                ts = float(bar.get("ts") or bar.get("timestamp") or 0.0)
                o = float(bar.get("open", 0.0))
                h = float(bar.get("high", 0.0))
                l_val = float(bar.get("low", 0.0))
                c = float(bar.get("close", 0.0))
                v = float(bar.get("volume", 0.0))
            elif isinstance(bar, (list, tuple)) and len(bar) >= 5:
                ts = float(bar[0])
                o = float(bar[1])
                h = float(bar[2])
                l_val = float(bar[3])
                c = float(bar[4])
                v = float(bar[5]) if len(bar) >= 6 else 0.0
            else:
                continue
            if c > 0 and h >= l_val > 0:
                out.append((ts, o, h, l_val, c, max(0.0, v)))
        except (TypeError, ValueError):
            continue
    return out


def _ema(values: Sequence[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    res = [float(values[0])]
    for v in values[1:]:
        res.append(alpha * float(v) + (1.0 - alpha) * res[-1])
    return res


def _bb20(values: Sequence[float], period: int = 20) -> tuple[list[float], list[float]]:
    lo: list[float] = []
    hi: list[float] = []
    for i in range(len(values)):
        win = values[max(0, i - period + 1) : i + 1]
        m = sum(win) / len(win)
        var = sum((x - m) ** 2 for x in win) / len(win)
        sd = math.sqrt(max(0.0, var))
        lo.append(m - 2.0 * sd)
        hi.append(m + 2.0 * sd)
    return lo, hi


def _rolling_vwap(bars: Sequence[tuple[float, float, float, float, float, float]]) -> list[float]:
    res: list[float] = []
    cum_pv = 0.0
    cum_v = 0.0
    for _ts, _o, h, l_val, c, v in bars:
        tp = (h + l_val + c) / 3.0
        w = v if v > 0 else 1.0
        cum_pv += tp * w
        cum_v += w
        res.append(cum_pv / max(cum_v, 1e-9))
    return res


def _rsi14(closes: Sequence[float], period: int = 14) -> list[float]:
    n = len(closes)
    if n == 0:
        return []
    if n == 1:
        return [50.0]
    out = [50.0]
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, n):
        diff = float(closes[i]) - float(closes[i - 1])
        gain = max(diff, 0.0)
        loss = max(-diff, 0.0)
        if i <= period:
            avg_gain = ((avg_gain * (i - 1)) + gain) / i
            avg_loss = ((avg_loss * (i - 1)) + loss) / i
        else:
            avg_gain = (avg_gain * (period - 1) + gain) / period
            avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss <= 1e-12:
            out.append(100.0 if avg_gain > 0 else 50.0)
        else:
            rs = avg_gain / avg_loss
            out.append(100.0 - 100.0 / (1.0 + rs))
    return out


def _macd_hist(closes: Sequence[float]) -> list[float]:
    if not closes:
        return []
    e12 = _ema(closes, 12)
    e26 = _ema(closes, 26)
    macd = [a - b for a, b in zip(e12, e26)]
    sig = _ema(macd, 9)
    return [m - s for m, s in zip(macd, sig)]


def _atr14_bps(bars: Sequence[tuple[float, float, float, float, float, float]]) -> float:
    if len(bars) < 2:
        return 0.0
    trs: list[float] = []
    for i in range(1, len(bars)):
        prev_c = bars[i - 1][4]
        h, l_val = bars[i][2], bars[i][3]
        trs.append(max(h - l_val, abs(h - prev_c), abs(l_val - prev_c)))
    win = trs[-14:]
    atr = sum(win) / len(win) if win else 0.0
    last_c = bars[-1][4]
    return (atr / last_c * 10_000.0) if last_c > 0 else 0.0


def _fmt_ts_label(ts_ms: float, tf_label: str) -> str:
    if ts_ms <= 0:
        return ""
    sec = ts_ms / 1000.0 if ts_ms > 1e11 else ts_ms
    try:
        dt = datetime.fromtimestamp(sec, tz=timezone.utc)
        if tf_label in ("5m", "15m") or " 5m" in tf_label or " 15m" in tf_label:
            return dt.strftime("%H:%M")
        return dt.strftime("%m-%d %H:00")
    except Exception:
        return ""


def _compute_2d_liq_heatmap(
    symbol: str,
    bars: Sequence[tuple[float, float, float, float, float, float]],
    *,
    oi_series: Any = None,
    price_bins: int = 96,
) -> tuple[dict[str, Any] | None, str]:
    """Reuse tools/liqmap/model.py::build_heatmap (fail-soft if < 15 bars or error)."""
    has_real_oi = isinstance(oi_series, (list, tuple)) and len(oi_series) >= 2
    liq_source = "LIQ:REAL_OI" if has_real_oi else "LIQ:VOL_PROXY"
    if len(bars) < 15:
        return None, liq_source
    try:
        from tools.liqmap.model import build_heatmap

        rows = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])] for b in bars]
        hm = build_heatmap(
            rows,
            price_bins=int(price_bins),
            oi_series=oi_series if has_real_oi else None,
            symbol=symbol,
        )
        return hm if isinstance(hm, Mapping) else None, liq_source
    except Exception:
        return None, liq_source


def _overlay_heatmap_on_ax(
    ax_price: Any,
    hm: Mapping[str, Any],
    *,
    n_bars: int,
    y_lo: float,
    y_hi: float,
) -> list[dict[str, Any]]:
    """Render semi-transparent CoinGlass-style 2D heatmap (alpha<=0.42) and return top magnets."""
    grid_raw = hm.get("grid")
    meta = hm.get("meta") or {}
    p_min = meta.get("price_min")
    p_max = meta.get("price_max")
    if grid_raw is None or p_min is None or p_max is None:
        return []
    grid = np.asarray(grid_raw, dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        return []
    pos_vals = grid[grid > 0.0]
    if pos_vals.size == 0:
        return []
    scale = float(np.percentile(pos_vals, 98.0))
    if scale <= 1e-12:
        return []
    norm = np.clip(grid / scale, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")
    rgba = cmap(norm)
    # Values < 0.25 fully transparent; [0.25..1.0] mapped smoothly to [0..0.42]
    alpha = np.where(norm < 0.25, 0.0, ((norm - 0.25) / 0.75) * 0.42)
    rgba[..., 3] = alpha
    ax_price.imshow(
        rgba,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(1.0, float(n_bars - 1)), float(p_min), float(p_max)],
        zorder=1,
        interpolation="bilinear",
        clip_on=True,
    )

    zones = hm.get("zones") or []
    short_z = [z for z in zones if isinstance(z, Mapping) and str(z.get("side") or "").upper().startswith("SHORT") and isinstance(z.get("price"), (int, float)) and y_lo <= float(z["price"]) <= y_hi]
    long_z = [z for z in zones if isinstance(z, Mapping) and str(z.get("side") or "").upper().startswith("LONG") and isinstance(z.get("price"), (int, float)) and y_lo <= float(z["price"]) <= y_hi]
    short_z.sort(key=lambda z: -float(z.get("intensity") or 0.0))
    long_z.sort(key=lambda z: -float(z.get("intensity") or 0.0))
    return list(short_z[:2]) + list(long_z[:2])


def _overlay_l2_depth_profile(
    ax_price: Any,
    orderbook: Mapping[str, Any] | None,
    *,
    n_bars: int,
    y_lo: float,
    y_hi: float,
) -> int:
    """Draw right-edge L2 orderbook bid/ask wall histogram inside rightmost 10% of 5m x-axis."""
    if not isinstance(orderbook, Mapping):
        return 0
    bids_raw = orderbook.get("bids") or []
    asks_raw = orderbook.get("asks") or []
    levels: list[tuple[str, float, float]] = []
    for side, rows in (("B", bids_raw), ("A", asks_raw)):
        for row in rows[:20]:
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                try:
                    px, qty = float(row[0]), float(row[1])
                except (TypeError, ValueError):
                    continue
                if qty > 0.0 and y_lo <= px <= y_hi:
                    levels.append((side, px, qty))
    if not levels:
        return 0
    max_q = max(q for _, _, q in levels)
    if max_q <= 0.0:
        return 0
    x_right = float(n_bars) + max(2.0, float(n_bars) * 0.12)
    max_bar_w = max(1.0, float(n_bars) * 0.10)
    bar_h = max((y_hi - y_lo) / 70.0, 1e-8)
    for side, px, qty in levels:
        w_bar = (qty / max_q) * max_bar_w
        col = "#26a69a" if side == "B" else "#ef5350"
        ax_price.barh(
            px,
            w_bar,
            left=x_right - w_bar,
            height=bar_h,
            color=col,
            alpha=0.38,
            edgecolor="none",
            zorder=2,
        )
    return len(levels)


def _resolve_chart_structural_v3(symbol: str, ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Extract or fail-soft compute promoted structural_v3 overlays (zero pruned modules)."""
    micro = ctx.get("microstructure_and_liquidity") or {}
    sv3 = ctx.get("structural_v3") or (micro.get("structural_v3") if isinstance(micro, Mapping) else None)
    if isinstance(sv3, Mapping) and sv3:
        return dict(sv3)
    ohlcv = ctx.get("ohlcv_by_tf")
    if isinstance(ohlcv, Mapping) and (ohlcv.get("1h") or ohlcv.get("4h")):
        try:
            from quantum_edge_core.execution.analytics_enricher import compute_promoted_structural_v3

            return compute_promoted_structural_v3(symbol, ohlcv)
        except Exception:
            return {}
    return {}


def _overlay_promoted_structural_v3(
    ax_price: Any,
    structural_v3: Mapping[str, Any] | None,
    *,
    n_bars: int,
    y_lo: float,
    y_hi: float,
    last_close: float,
    highs: Sequence[float],
    lows: Sequence[float],
    tag_bbox: Mapping[str, Any],
    min_label_sep: float,
    left_occupied_y: list[float],
    right_occupied_y: list[float],
    draw_caution_badge: bool = False,
) -> None:
    """Overlay ONLY the promoted Phase 1-2 structural layers: Shelves, CME Weekend Box, and Exit-Caution badge."""
    if not isinstance(structural_v3, Mapping) or not structural_v3:
        return
    y_span = max(y_hi - y_lo, 1e-8)
    default_thick = y_span * 0.012

    # 1) Top 2-3 nearest unmitigated SHORT_LIQ (red above) & LONG_LIQ (green below) shelves
    for side_tag, key, col in (
        ("SHLF-S", "active_short_shelves", "#ff7b72"),
        ("SHLF-L", "active_long_shelves", "#3fb950"),
    ):
        shelves = structural_v3.get(key) or ()
        for sh in list(shelves)[:3]:
            if not isinstance(sh, Mapping):
                continue
            px = sh.get("price")
            if not isinstance(px, (int, float)) or not (y_lo <= float(px) <= y_hi):
                continue
            py = float(px)
            th = float(sh.get("thickness") or 0.0)
            if th <= 0.0 or th > y_span * 0.08:
                th = default_thick
            band_lo = py if side_tag == "SHLF-S" else max(y_lo, py - th)
            band_hi = min(y_hi, py + th) if side_tag == "SHLF-S" else py
            ax_price.axhspan(band_lo, band_hi, color=col, alpha=0.13, zorder=2)
            ax_price.axhline(py, color=col, linewidth=0.75, linestyle="--", alpha=0.75, zorder=5)
            dist_bp = sh.get("dist_bps")
            if not isinstance(dist_bp, (int, float)) and last_close > 0:
                dist_bp = abs(py - last_close) / last_close * 10_000.0
            sign_c = "+" if side_tag == "SHLF-S" else "-"
            tch = int(sh.get("touches") or 1)
            lbl = f"{side_tag} {sign_c}{float(dist_bp or 0.0):.0f}bp(x{tch})"
            if all(abs(py - oy) >= min_label_sep for oy in left_occupied_y):
                left_occupied_y.append(py)
                ax_price.text(0.35, py, lbl, color=col, fontsize=5.3, ha="left", va="center", bbox=tag_bbox, clip_on=True, zorder=7)
            elif all(abs(py - oy) >= min_label_sep for oy in right_occupied_y):
                right_occupied_y.append(py)
                ax_price.text(n_bars - 0.5, py, lbl, color=col, fontsize=5.3, ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=7)

    # 2) Active CME Weekend Range (WH, WL, dashed WMid) in clean blue during Mon-Tue
    wk_st = str(structural_v3.get("wk_state") or "").upper()
    if wk_st and wk_st not in ("INACTIVE", "NONE"):
        wk_col = "#58a6ff"
        for lvl, lbl, ls, lw in (
            (structural_v3.get("wk_hi"), f"WH({wk_st})", "-", 0.85),
            (structural_v3.get("wk_lo"), "WL", "-", 0.85),
            (structural_v3.get("wk_mid"), "WMid", "--", 0.70),
        ):
            if isinstance(lvl, (int, float)) and y_lo <= float(lvl) <= y_hi:
                ly = float(lvl)
                ax_price.axhline(ly, color=wk_col, linewidth=lw, linestyle=ls, alpha=0.82, zorder=5)
                if all(abs(ly - oy) >= min_label_sep for oy in left_occupied_y):
                    left_occupied_y.append(ly)
                    ax_price.text(0.35, ly, f"{lbl} {ly:.5g}", color=wk_col, fontsize=5.3, ha="left", va="center", bbox=tag_bbox, clip_on=True, zorder=7)

    # 3) Yellow EXIT_CAUTION_ONLY triangle & badge when active
    xc = str(structural_v3.get("exit_caution") or "NONE").upper()
    if draw_caution_badge and xc and xc != "NONE" and n_bars > 0:
        caut_col = "#f2cc60"
        is_top = xc in ("EXH_TOP", "S_DIV")
        y_mark = float(highs[-1]) + y_span * 0.025 if is_top else float(lows[-1]) - y_span * 0.025
        y_mark = min(y_hi - y_span * 0.02, max(y_lo + y_span * 0.02, y_mark))
        ax_price.scatter([n_bars - 1], [y_mark], marker=("v" if is_top else "^"), s=38, color=caut_col, edgecolors="#0d1117", linewidths=0.5, zorder=9)
        ax_price.text(
            0.985,
            0.94,
            f"EXIT CAUTION: {xc}",
            color="#0d1117",
            fontsize=5.8,
            fontweight="bold",
            ha="right",
            va="top",
            transform=ax_price.transAxes,
            bbox=dict(facecolor=caut_col, alpha=0.92, edgecolor="none", boxstyle="round,pad=0.22"),
            zorder=10,
        )


def _draw_tf_panel(
    ax_price: Any,
    ax_vol: Any,
    ax_osc: Any,
    tf_label: str,
    bars: list[tuple[float, float, float, float, float, float]],
    *,
    d1_lo: float | None = None,
    d1_hi: float | None = None,
    liq_magnets: Sequence[Mapping[str, Any]] = (),
    position: Mapping[str, Any] | None = None,
    heatmap: Mapping[str, Any] | None = None,
    orderbook: Mapping[str, Any] | None = None,
    use_cvd_subpanel: bool = False,
    orderflow: Mapping[str, Any] | None = None,
    structural_v3: Mapping[str, Any] | None = None,
    draw_caution_badge: bool = False,
) -> int:
    l2_plotted = 0
    for ax in (ax_price, ax_vol, ax_osc):
        ax.set_facecolor(_BG_AX)
        ax.grid(True, color=_GRID, linewidth=0.45, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color(_GRID)
        ax.tick_params(colors=_MUTED, labelsize=6.5)

    if not bars:
        ax_price.text(0.5, 0.5, f"{tf_label}: NO DATA", color=_MUTED, ha="center", va="center", transform=ax_price.transAxes)
        return 0

    n = len(bars)
    xs = list(range(n))
    closes = [b[4] for b in bars]
    highs = [b[2] for b in bars]
    lows = [b[3] for b in bars]
    vols = [b[5] for b in bars]
    last_c = closes[-1]

    p_lo = min(lows)
    p_hi = max(highs)
    # Expand ylim slightly if active trade SL/TP are within 2.5% of current price
    if isinstance(position, Mapping):
        for k in ("entry", "entry_price", "sl", "sl_price", "tp", "tp_price"):
            v = position.get(k)
            if isinstance(v, (int, float)) and v > 0 and last_c > 0 and abs(float(v) - last_c) / last_c <= 0.025:
                p_lo = min(p_lo, float(v))
                p_hi = max(p_hi, float(v))
    pad = max((p_hi - p_lo) * 0.10, p_hi * 0.001)
    y_lo, y_hi = p_lo - pad, p_hi + pad

    # 2D Liquidation Heatmap (zorder=1 behind candles)
    hm_magnets: list[dict[str, Any]] = []
    if isinstance(heatmap, Mapping):
        hm_magnets = _overlay_heatmap_on_ax(ax_price, heatmap, n_bars=n, y_lo=y_lo, y_hi=y_hi)

    # Candlesticks
    for i, (_ts, o, h, l_val, c, _v) in enumerate(bars):
        col = _UP if c >= o else _DN
        ax_price.plot([i, i], [l_val, h], color=col, linewidth=0.85, zorder=3)
        body_lo = min(o, c)
        body_h = max(abs(c - o), (h - l_val) * 0.04, 1e-9)
        ax_price.add_patch(Rectangle((i - 0.32, body_lo), 0.64, body_h, facecolor=col, edgecolor=col, linewidth=0.4, zorder=4))

    ema9 = _ema(closes, 9)
    ema20 = _ema(closes, 20)
    vwap = _rolling_vwap(bars)
    bb_lo, bb_hi = _bb20(closes, 20)

    ax_price.fill_between(xs, bb_lo, bb_hi, color=_BB, alpha=0.10, zorder=2)
    ax_price.plot(xs, bb_lo, color=_BB, linewidth=0.6, linestyle="--", alpha=0.65, zorder=2)
    ax_price.plot(xs, bb_hi, color=_BB, linewidth=0.6, linestyle="--", alpha=0.65, zorder=2)
    ax_price.plot(xs, ema9, color=_EMA9, linewidth=0.95, zorder=5)
    ax_price.plot(xs, ema20, color=_EMA20, linewidth=0.95, zorder=5)
    if n >= 15:
        ema50 = _ema(closes, 50)
        ax_price.plot(xs, ema50, color=_EMA50, linewidth=0.8, linestyle="--", alpha=0.75, zorder=5)
    ax_price.plot(xs, vwap, color=_VWAP, linewidth=0.85, linestyle="-.", zorder=5)

    # Recent Swing H/L markers (last 16 bars)
    sw_start = max(0, n - 16)
    sw_hi_idx = max(range(sw_start, n), key=lambda idx: highs[idx])
    sw_lo_idx = min(range(sw_start, n), key=lambda idx: lows[idx])
    ax_price.scatter([sw_hi_idx], [highs[sw_hi_idx]], marker="v", s=22, color=_DN, zorder=6)
    ax_price.scatter([sw_lo_idx], [lows[sw_lo_idx]], marker="^", s=22, color=_UP, zorder=6)

    tag_bbox = dict(facecolor="#0e1117", alpha=0.78, edgecolor="none", pad=1.2)
    y_span = max(y_hi - y_lo, 1e-8)
    min_label_sep = 0.055 * y_span
    left_occupied_y: list[float] = []
    right_occupied_y: list[float] = []

    # 24h H/L lines (left-aligned)
    for lvl, tag in ((d1_hi, "24hH"), (d1_lo, "24hL")):
        if lvl is not None and y_lo <= lvl <= y_hi:
            ax_price.axhline(lvl, color=_D1, linewidth=0.75, linestyle=":", alpha=0.85)
            ax_price.text(
                0.3, lvl, f"{tag} {lvl:.5g}", color=_D1, fontsize=5.6,
                ha="left", va="center", bbox=tag_bbox, clip_on=True, zorder=7,
            )
            left_occupied_y.append(float(lvl))

    # Live Position / Active Order Overlay FIRST on right edge (highest priority, zorder=8..9)
    if isinstance(position, Mapping):
        kind = str(position.get("kind") or "POS").upper()
        side_p = str(position.get("side") or "").upper()
        entry_v = position.get("entry") if position.get("entry") is not None else position.get("entry_price")
        sl_v = position.get("sl") if position.get("sl") is not None else position.get("sl_price")
        tp_v = position.get("tp") if position.get("tp") is not None else position.get("tp_price")
        if isinstance(entry_v, (int, float)) and entry_v > 0:
            e_col = "#d29922" if kind == "LIMIT" else _ENTRY
            e_tag = f"LMT@{float(entry_v):.5g}" if kind == "LIMIT" else f"{side_p or 'POS'}@{float(entry_v):.5g}"
            ax_price.axhline(float(entry_v), color=e_col, linewidth=1.15, linestyle="-", alpha=0.95, zorder=8)
            ax_price.text(
                n - 0.5, float(entry_v), e_tag, color=e_col, fontsize=6.0,
                ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=9,
            )
            right_occupied_y.append(float(entry_v))
        if isinstance(sl_v, (int, float)) and sl_v > 0:
            ax_price.axhline(float(sl_v), color=_SL, linewidth=1.0, linestyle="--", alpha=0.92, zorder=8)
            ax_price.text(
                n - 0.5, float(sl_v), f"SL {float(sl_v):.5g}", color=_SL, fontsize=5.8,
                ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=9,
            )
            right_occupied_y.append(float(sl_v))
        if isinstance(tp_v, (int, float)) and tp_v > 0:
            ax_price.axhline(float(tp_v), color="#39c5cf", linewidth=1.0, linestyle="--", alpha=0.92, zorder=8)
            ax_price.text(
                n - 0.5, float(tp_v), f"TP {float(tp_v):.5g}", color="#39c5cf", fontsize=5.8,
                ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=9,
            )
            right_occupied_y.append(float(tp_v))

    # LiqMap magnet lines with anti-collision slot routing (right -> left -> mid-right 0.72*n)
    mags_to_draw = hm_magnets if hm_magnets else list(liq_magnets or [])[:4]
    mid_occupied_y: list[float] = []
    for mag in mags_to_draw:
        m_px = mag.get("price")
        m_side = str(mag.get("side") or "").upper()
        if isinstance(m_px, (int, float)) and y_lo <= float(m_px) <= y_hi:
            py = float(m_px)
            is_short = "SHORT" in m_side or m_side == "S"
            m_col = "#ff7b72" if is_short else "#39c5cf"
            m_lbl = "S-LIQ" if is_short else "L-LIQ"
            ax_price.axhline(py, color=m_col, linewidth=0.7, linestyle=":", alpha=0.80, zorder=6)
            if all(abs(py - oy) >= min_label_sep for oy in right_occupied_y):
                right_occupied_y.append(py)
                ax_price.text(
                    n - 0.5, py, f"{m_lbl} {py:.5g}", color=m_col, fontsize=5.5,
                    ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=7,
                )
            elif all(abs(py - oy) >= min_label_sep for oy in left_occupied_y):
                left_occupied_y.append(py)
                ax_price.text(
                    max(0.3, n * 0.01), py, f"{m_lbl} {py:.5g}", color=m_col, fontsize=5.5,
                    ha="left", va="center", bbox=tag_bbox, clip_on=True, zorder=7,
                )
            elif all(abs(py - oy) >= min_label_sep for oy in mid_occupied_y):
                mid_occupied_y.append(py)
                ax_price.text(
                    n * 0.72, py, f"{m_lbl} {py:.5g}", color=m_col, fontsize=5.5,
                    ha="right", va="center", bbox=tag_bbox, clip_on=True, zorder=7,
                )

    # Promoted Structural v3 Overlays (Shelves, CME Weekend Range, Yellow EXIT_CAUTION badge)
    if structural_v3:
        _overlay_promoted_structural_v3(
            ax_price,
            structural_v3,
            n_bars=n,
            y_lo=y_lo,
            y_hi=y_hi,
            last_close=last_c,
            highs=highs,
            lows=lows,
            tag_bbox=tag_bbox,
            min_label_sep=min_label_sep,
            left_occupied_y=left_occupied_y,
            right_occupied_y=right_occupied_y,
            draw_caution_badge=draw_caution_badge,
        )

    # L2 Orderbook depth profile on 5m panel (rightmost 10% + 12% padding)
    x_right = n + 0.6
    if orderbook is not None:
        l2_plotted = _overlay_l2_depth_profile(ax_price, orderbook, n_bars=n, y_lo=y_lo, y_hi=y_hi)
        if l2_plotted > 0:
            x_right = float(n) + max(2.2, float(n) * 0.125)

    rsi_vals = _rsi14(closes, 14)
    mh_vals = _macd_hist(closes)
    atr_bp = _atr14_bps(bars)
    last_rsi = rsi_vals[-1] if rsi_vals else 50.0
    last_mh = mh_vals[-1] if mh_vals else 0.0

    ax_price.set_xlim(-0.8, x_right)
    ax_price.set_ylim(y_lo, y_hi)
    ax_price.yaxis.tick_right()
    ax_price.tick_params(labelbottom=False)
    if use_cvd_subpanel:
        bar_deltas_t = [
            b[5] * ((2.0 * b[4] - b[2] - b[3]) / max(b[2] - b[3], 1e-12))
            for b in bars
        ]
        last_delta = bar_deltas_t[-1] if bar_deltas_t else 0.0
        cvd_tot = float(sum(bar_deltas_t))
        imb_v = orderflow.get("imbalance_top10") if isinstance(orderflow, Mapping) else None
        if isinstance(imb_v, (int, float)):
            of_tag = f"Imb={float(imb_v):+.2f}"
        else:
            of_tag = f"CVD={'+' if cvd_tot >= 0 else '-'} dVol={last_delta:+.0f}"
        panel_title = f"{tf_label} | C={closes[-1]:.5g} | RSI={last_rsi:.1f} | {of_tag} | ATR={atr_bp:.0f}bp"
    else:
        panel_title = f"{tf_label} | C={closes[-1]:.5g} | RSI={last_rsi:.1f} | MACD={last_mh:+.3g} | ATR={atr_bp:.0f}bp"
    ax_price.set_title(
        panel_title,
        color=_TEXT,
        fontsize=7.6,
        loc="left",
        pad=3,
    )

    # Strip 1: Volume
    max_v = max(vols) if vols and max(vols) > 0 else 1.0
    v_cols = [_UP if bars[i][4] >= bars[i][1] else _DN for i in range(n)]
    ax_vol.bar(xs, vols, width=0.65, color=v_cols, alpha=0.55, zorder=2)
    ax_vol.set_ylim(0.0, max_v * 1.15)
    ax_vol.set_yticks([])
    ax_vol.tick_params(labelbottom=False)
    ax_vol.text(0.01, 0.72, "Vol", color=_MUTED, fontsize=6.0, transform=ax_vol.transAxes)

    # Strip 2: RSI(14) + either Orderflow Delta/CVD (on 5m) or MACD histogram (on 15m/1h)
    ax_osc.plot(xs, rsi_vals, color=_RSI, linewidth=0.9, zorder=4)
    ax_osc.axhline(70.0, color=_DN, linewidth=0.5, linestyle="--", alpha=0.55)
    ax_osc.axhline(30.0, color=_UP, linewidth=0.5, linestyle="--", alpha=0.55)
    ax_osc.set_ylim(5.0, 95.0)
    ax_osc.yaxis.tick_right()
    ax_osc.set_yticks([30, 70])

    ax_twin = ax_osc.twinx()
    if use_cvd_subpanel:
        bar_deltas = [
            b[5] * ((2.0 * b[4] - b[2] - b[3]) / max(b[2] - b[3], 1e-12))
            for b in bars
        ]
        cvd_line = np.cumsum(bar_deltas)
        max_d = max((abs(x) for x in bar_deltas), default=1.0) or 1.0
        max_c = max(float(np.max(np.abs(cvd_line))), 1.0) if len(cvd_line) else 1.0
        d_cols = [_UP if x >= 0 else _DN for x in bar_deltas]
        ax_twin.bar(xs, [x / max_d for x in bar_deltas], width=0.55, color=d_cols, alpha=0.35, zorder=2)
        ax_twin.plot(xs, cvd_line / max_c, color="#39c5cf", linewidth=0.95, zorder=3)
        ax_twin.axhline(0.0, color=_MUTED, linewidth=0.4, alpha=0.45)
        ax_twin.set_ylim(-1.25, 1.25)
        ax_osc.text(0.01, 0.72, "RSI14 / Delta+CVD", color=_MUTED, fontsize=5.8, transform=ax_osc.transAxes)
    else:
        max_m = max((abs(x) for x in mh_vals), default=1.0) or 1.0
        m_cols = [_UP if x >= 0 else _DN for x in mh_vals]
        ax_twin.bar(xs, [x / max_m for x in mh_vals], width=0.55, color=m_cols, alpha=0.40, zorder=2)
        ax_twin.axhline(0.0, color=_MUTED, linewidth=0.4, alpha=0.45)
        ax_twin.set_ylim(-1.25, 1.25)
        ax_osc.text(0.01, 0.72, "RSI14 / MACD", color=_MUTED, fontsize=5.8, transform=ax_osc.transAxes)
    ax_twin.set_yticks([])
    for sp in ax_twin.spines.values():
        sp.set_visible(False)

    # Real UTC time labels on X-axis (5-6 evenly spaced ticks with minimum gap before final bar)
    min_gap = max(3, int(n * 0.14))
    step = max(min_gap, n // 5)
    tick_idxs = [idx for idx in range(0, n, step) if (n - 1 - idx) >= min_gap]
    if not tick_idxs or tick_idxs[-1] != (n - 1):
        tick_idxs.append(n - 1)
    tick_labels = [_fmt_ts_label(bars[idx][0], tf_label) for idx in tick_idxs]
    ax_osc.set_xticks(tick_idxs)
    ax_osc.set_xticklabels(tick_labels, fontsize=6.0, color=_MUTED)
    ax_osc.set_xlim(-0.8, x_right)
    return l2_plotted


def render_symbol_multitf_chart(
    symbol: str,
    ctx: Mapping[str, Any],
    out_path: Path | str,
    *,
    position: Mapping[str, Any] | None = None,
    image_format: str | None = None,
    webp_quality: int = 82,
) -> Path:
    """Render a four-timeframe chart: compact 896x672 JPEG or 1280x864 WebP/PNG."""
    sym_u = str(symbol or "").strip().upper()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = str(image_format or out.suffix.lstrip(".") or "webp").strip().lower()
    if fmt not in ("webp", "png", "jpeg", "jpg"):
        fmt = "webp"

    ohlcv = ctx.get("ohlcv_by_tf") or {}
    bars_4h = _extract_ohlcv(ohlcv.get("4h") or [], limit=48)
    bars_1h = _extract_ohlcv(ohlcv.get("1h") or [], limit=54)
    bars_15m = _extract_ohlcv(ohlcv.get("15m") or [], limit=54)
    bars_5m = _extract_ohlcv(ohlcv.get("5m") or ohlcv.get("15m") or [], limit=54)
    bars_1d = _extract_ohlcv(ohlcv.get("1d") or [], limit=3)

    d1_lo = bars_1d[-1][3] if bars_1d else (min(b[3] for b in bars_1h[-24:]) if bars_1h else None)
    d1_hi = bars_1d[-1][2] if bars_1d else (max(b[2] for b in bars_1h[-24:]) if bars_1h else None)

    micro = ctx.get("microstructure_and_liquidity") or {}
    raw_liq = micro.get("liqmap") or {}
    liq_magnets: list[Mapping[str, Any]] = []
    if isinstance(raw_liq, Mapping):
        for k in ("clusters", "magnets", "levels"):
            if isinstance(raw_liq.get(k), list):
                liq_magnets.extend(m for m in raw_liq[k] if isinstance(m, Mapping))
    elif isinstance(raw_liq, list):
        liq_magnets.extend(m for m in raw_liq if isinstance(m, Mapping))

    # Local CPU vision uses a native 896x672 JPEG; cloud and archival formats retain 1280x864.
    local_jpeg = fmt in ("jpeg", "jpg")
    width, height, dpi = (896, 672, 100) if local_jpeg else (1280, 864, 120)
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=_BG_FIG)
    outer = fig.add_gridspec(2, 2, wspace=0.16, hspace=0.23, left=0.03, right=0.94, top=0.90, bottom=0.05)
    sv3_multi = _resolve_chart_structural_v3(sym_u, ctx)

    panels = [("4h", bars_4h, (0, 0)), ("1h", bars_1h, (0, 1)), ("15m", bars_15m, (1, 0)), ("5m", bars_5m, (1, 1))]
    for tf_lbl, bars, (r, c) in panels:
        inner = outer[r, c].subgridspec(3, 1, height_ratios=[4.4, 0.9, 1.3], hspace=0.05)
        ax_p = fig.add_subplot(inner[0])
        ax_v = fig.add_subplot(inner[1], sharex=ax_p)
        ax_o = fig.add_subplot(inner[2], sharex=ax_p)
        _draw_tf_panel(
            ax_p, ax_v, ax_o, tf_lbl, bars,
            d1_lo=d1_lo, d1_hi=d1_hi, liq_magnets=liq_magnets, position=position,
            structural_v3=(sv3_multi if tf_lbl in ("1h", "5m") else None),
            draw_caution_badge=(tf_lbl in ("1h", "5m")),
        )

    snap = ctx.get("market_snapshot") or {}
    px = snap.get("last_price")
    spr = snap.get("spread_bps")
    pos_tag = ""
    if isinstance(position, Mapping) and position.get("side"):
        pos_tag = f" | POS={position.get('side')}@{position.get('entry_price')} SL={position.get('sl_price')} TP={position.get('tp_price')}"
    d1_tag = f" | 24h={d1_lo:.5g}/{d1_hi:.5g}" if (d1_lo is not None and d1_hi is not None) else ""
    fig.suptitle(
        f"QuantumEdge Terminal | {sym_u} | px={px} spr={spr}bps{d1_tag}{pos_tag}",
        color=_TEXT,
        fontsize=10.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        "Legend:  EMA9 cyan  |  EMA20 amber  |  EMA50 white--  |  VWAP magenta-.  |  BB20 shaded  |  24h H/L orange:  |  LiqMap S/L  |  Swings ▲▼",
        color=_MUTED,
        fontsize=7.3,
        ha="center",
    )
    save_kwargs: dict[str, Any] = {"format": fmt, "facecolor": _BG_FIG, "dpi": 120}
    if fmt == "webp":
        save_kwargs["pil_kwargs"] = {"quality": int(webp_quality), "method": 4}
    elif fmt in ("jpeg", "jpg"):
        save_kwargs["format"] = "jpeg"
        save_kwargs["dpi"] = 100
        save_kwargs["pil_kwargs"] = {"quality": 85, "optimize": True}
    fig.savefig(out, **save_kwargs)
    plt.close(fig)
    return out


def select_chart_symbols(
    bundle: Any,
    *,
    open_positions: Sequence[Mapping[str, Any]] = (),
    max_charts: int = 4,
) -> list[str]:
    """Select BTCUSDT + all open-position symbols + top 2 highest-EV candidates (capped at max_charts)."""
    contexts = getattr(bundle, "contexts_by_symbol", None) or {}
    scenarios = getattr(bundle, "scenarios_by_symbol", None) or {}
    selected: list[str] = []

    def _add(sym: str) -> None:
        su = str(sym or "").strip().upper()
        if su and su in contexts and su not in selected and len(selected) < max_charts:
            selected.append(su)

    _add("BTCUSDT")
    for p in open_positions or ():
        if isinstance(p, Mapping):
            _add(str(p.get("symbol") or ""))

    scored: list[tuple[float, str]] = []
    for sym in sorted(contexts.keys()):
        if sym in selected:
            continue
        sc = scenarios.get(sym)
        best = -999.0
        if sc is not None:
            l_ev = getattr(getattr(sc, "long_eval", None), "best_ev_bps", None)
            s_ev = getattr(getattr(sc, "short_eval", None), "best_ev_bps", None)
            vals = [float(v) for v in (l_ev, s_ev) if isinstance(v, (int, float))]
            if vals:
                best = max(vals)
        scored.append((best, sym))
    scored.sort(key=lambda x: (-x[0], x[1]))
    for _score, sym in scored[:2]:
        _add(sym)
    return selected


def render_hourly_chart_pack(
    bundle: Any,
    out_dir: Path | str | None = None,
    *,
    run_id: str = "hourly",
    open_positions: Sequence[Mapping[str, Any]] = (),
    max_charts: int = 3,
    image_format: str = "webp",
) -> list[Path]:
    """Render up to max_charts multi-timeframe charts in RAM."""
    base = Path(out_dir) if out_dir is not None else (get_ram_tmp_dir("charts") / run_id)
    base.mkdir(parents=True, exist_ok=True)
    fmt = str(image_format or "webp").lower()
    ext = "jpeg" if fmt in ("jpeg", "jpg") else ("png" if fmt == "png" else "webp")
    contexts = getattr(bundle, "contexts_by_symbol", None) or {}
    pos_by_sym = {
        str(p.get("symbol") or "").upper(): p
        for p in (open_positions or ())
        if isinstance(p, Mapping) and p.get("symbol")
    }
    paths: list[Path] = []
    for sym in select_chart_symbols(bundle, open_positions=open_positions, max_charts=max_charts):
        ctx = contexts.get(sym)
        if not isinstance(ctx, Mapping):
            continue
        out_file = base / f"{sym.lower()}_multitf.{ext}"
        paths.append(render_symbol_multitf_chart(sym, ctx, out_file, position=pos_by_sym.get(sym), image_format=ext))
    return paths


def render_local_vision_composite_jpeg(
    bundle: Any,
    out_path: Path | str,
    *,
    open_positions: Sequence[Mapping[str, Any]] = (),
    quality: int = 84,
) -> tuple[Path, list[str]]:
    """Render 1 composite 896x672 JPEG (left: BTCUSDT 1h+15m, right: active/top-1 1h+15m)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    contexts = getattr(bundle, "contexts_by_symbol", None) or {}
    pos_by_sym = {
        str(p.get("symbol") or "").upper(): p
        for p in (open_positions or ())
        if isinstance(p, Mapping) and p.get("symbol")
    }
    symbols = select_chart_symbols(bundle, open_positions=open_positions, max_charts=2)
    if not symbols:
        symbols = sorted(str(k).upper() for k in contexts.keys())[:2]
    if len(symbols) == 1:
        # Single-symbol fallback: render standard 4-TF 896x672 JPEG for that symbol
        sym0 = symbols[0]
        render_symbol_multitf_chart(
            sym0,
            contexts.get(sym0) or {},
            out,
            position=pos_by_sym.get(sym0),
            image_format="jpeg",
        )
        return out, symbols

    width, height, dpi = 896, 672, 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=_BG_FIG)
    outer = fig.add_gridspec(2, 2, wspace=0.16, hspace=0.24, left=0.03, right=0.94, top=0.90, bottom=0.05)

    header_parts: list[str] = []
    for col_idx, sym in enumerate(symbols[:2]):
        ctx = contexts.get(sym) or {}
        ohlcv = ctx.get("ohlcv_by_tf") or {}
        bars_1h = _extract_ohlcv(ohlcv.get("1h") or [], limit=48)
        bars_15m = _extract_ohlcv(ohlcv.get("15m") or [], limit=48)
        bars_1d = _extract_ohlcv(ohlcv.get("1d") or [], limit=3)
        d1_lo = bars_1d[-1][3] if bars_1d else (min(b[3] for b in bars_1h[-24:]) if bars_1h else None)
        d1_hi = bars_1d[-1][2] if bars_1d else (max(b[2] for b in bars_1h[-24:]) if bars_1h else None)

        micro = ctx.get("microstructure_and_liquidity") or {}
        raw_liq = micro.get("liqmap") or {}
        liq_magnets: list[Mapping[str, Any]] = []
        if isinstance(raw_liq, Mapping):
            for k in ("clusters", "magnets", "levels"):
                if isinstance(raw_liq.get(k), list):
                    liq_magnets.extend(m for m in raw_liq[k] if isinstance(m, Mapping))
        elif isinstance(raw_liq, list):
            liq_magnets.extend(m for m in raw_liq if isinstance(m, Mapping))

        pos = pos_by_sym.get(sym)
        for row_idx, (tf_lbl, bars) in enumerate((("1h", bars_1h), ("15m", bars_15m))):
            inner = outer[row_idx, col_idx].subgridspec(3, 1, height_ratios=[4.4, 0.9, 1.3], hspace=0.05)
            ax_p = fig.add_subplot(inner[0])
            ax_v = fig.add_subplot(inner[1], sharex=ax_p)
            ax_o = fig.add_subplot(inner[2], sharex=ax_p)
            _draw_tf_panel(
                ax_p,
                ax_v,
                ax_o,
                f"{sym} {tf_lbl}",
                bars,
                d1_lo=d1_lo,
                d1_hi=d1_hi,
                liq_magnets=liq_magnets,
                position=pos,
            )

        snap = ctx.get("market_snapshot") or {}
        px = snap.get("last_price")
        spr = snap.get("spread_bps")
        pos_tag = f" POS={pos.get('side')}@{pos.get('entry_price')}" if isinstance(pos, Mapping) and pos.get("side") else ""
        header_parts.append(f"{sym} px={px} spr={spr}bp{pos_tag}")

    fig.suptitle(
        "QE Vision Composite | " + "  ||  ".join(header_parts),
        color=_TEXT,
        fontsize=9.8,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        "Left: Leader 1h/15m  |  Right: Active/Top-1 1h/15m  |  EMA9 cyan  EMA20 amber  VWAP magenta  BB20 shaded  24h H/L orange",
        color=_MUTED,
        fontsize=7.0,
        ha="center",
    )
    fig.savefig(
        out,
        format="jpeg",
        facecolor=_BG_FIG,
        dpi=dpi,
        pil_kwargs={"quality": int(quality), "optimize": True},
    )
    plt.close(fig)
    return out, symbols[:2]


def render_tactical_pair_chart_webp(
    symbol: str,
    snapshot_ctx: Mapping[str, Any],
    *,
    position: Mapping[str, Any] | None = None,
    width: int = 896,
    height: int = 672,
    quality: int = 82,
    out_ram_dir: Path | str = "/dev/shm/quantumedge/charts",
) -> dict[str, Any]:
    """Render an 896x672 tactical WebP chart (1h / 15m / 5m) in RAM.

    Returns a dictionary containing raw ``webp_bytes``, ``sha256``, geometry,
    ``bar_ts_5m``, ``visible_levels``, ``ram_path``, ``last_price``, and ``rsi14``.
    """
    sym = str(symbol or "").strip().upper()
    ctx = snapshot_ctx if isinstance(snapshot_ctx, Mapping) else {}
    ohlcv = ctx.get("ohlcv_by_tf") or {}
    bars_1h = _extract_ohlcv(ohlcv.get("1h") or [], limit=48)
    bars_15m = _extract_ohlcv(ohlcv.get("15m") or [], limit=48)
    bars_5m = _extract_ohlcv(ohlcv.get("5m") or [], limit=60)
    bars_1d = _extract_ohlcv(ohlcv.get("1d") or [], limit=3)

    d1_lo = bars_1d[-1][3] if bars_1d else (min(b[3] for b in bars_1h[-24:]) if bars_1h else None)
    d1_hi = bars_1d[-1][2] if bars_1d else (max(b[2] for b in bars_1h[-24:]) if bars_1h else None)
    bar_ts_5m = int(bars_5m[-1][0]) if bars_5m else (int(bars_15m[-1][0]) if bars_15m else 0)

    closes_5m = [b[4] for b in bars_5m] if bars_5m else [b[4] for b in bars_15m]
    rsi_vals = _rsi14(closes_5m)
    rsi14 = round(float(rsi_vals[-1]), 1) if rsi_vals and rsi_vals[-1] is not None else None
    atr_bps = _atr14_bps(bars_5m) if bars_5m else (_atr14_bps(bars_15m) if bars_15m else None)

    snap = ctx.get("market_snapshot") or {}
    last_price = snap.get("last_price")
    if last_price is None and closes_5m:
        last_price = closes_5m[-1]
    if last_price is not None:
        try:
            last_price = float(last_price)
        except (TypeError, ValueError):
            last_price = None
    spr = snap.get("spread_bps")

    micro = ctx.get("microstructure_and_liquidity") or {}
    raw_liq = micro.get("liqmap") or {}
    liq_magnets: list[Mapping[str, Any]] = []
    if isinstance(raw_liq, Mapping):
        for k in ("clusters", "magnets", "levels"):
            if isinstance(raw_liq.get(k), list):
                liq_magnets.extend(m for m in raw_liq[k] if isinstance(m, Mapping))
    elif isinstance(raw_liq, list):
        liq_magnets.extend(m for m in raw_liq if isinstance(m, Mapping))

    visible_levels: dict[str, Any] = {}
    if d1_hi is not None:
        visible_levels["d1_high"] = round(float(d1_hi), 6)
    if d1_lo is not None:
        visible_levels["d1_low"] = round(float(d1_lo), 6)
    if bars_5m:
        visible_levels["sw_high_5m"] = round(float(max(b[2] for b in bars_5m[-20:])), 6)
        visible_levels["sw_low_5m"] = round(float(min(b[3] for b in bars_5m[-20:])), 6)
    if bars_15m:
        visible_levels["sw_high_15m"] = round(float(max(b[2] for b in bars_15m[-20:])), 6)
        visible_levels["sw_low_15m"] = round(float(min(b[3] for b in bars_15m[-20:])), 6)
    if isinstance(position, Mapping) and position.get("side"):
        for pk in ("entry_price", "sl_price", "tp_price"):
            pv = position.get(pk)
            if pv is not None:
                try:
                    visible_levels[f"pos_{pk}"] = round(float(pv), 6)
                except (TypeError, ValueError):
                    pass

    active_trade = ctx.get("active_trade") if isinstance(ctx.get("active_trade"), Mapping) else position
    btc_leader = ctx.get("btc_leader") if isinstance(ctx.get("btc_leader"), Mapping) else {}
    orderbook = ctx.get("orderbook") if isinstance(ctx.get("orderbook"), Mapping) else (micro.get("orderbook") if isinstance(micro.get("orderbook"), Mapping) else None)
    orderflow = ctx.get("orderflow") if isinstance(ctx.get("orderflow"), Mapping) else {"cvd": micro.get("cvd_or_delta"), "imbalance_top10": micro.get("imbalance_top10")}
    oi_series = ctx.get("oi_series") or micro.get("oi_series")

    hm_1h, liq_src_1h = _compute_2d_liq_heatmap(sym, bars_1h, oi_series=oi_series, price_bins=96)
    hm_15m, liq_src_15m = _compute_2d_liq_heatmap(sym, bars_15m, oi_series=oi_series, price_bins=96)
    heatmap_active = bool(hm_1h is not None or hm_15m is not None)
    liq_source = liq_src_15m if hm_15m is not None else liq_src_1h
    sv3_tact = _resolve_chart_structural_v3(sym, ctx)
    if sv3_tact:
        for sk in ("shlf_s_px", "shlf_l_px", "wk_hi", "wk_lo", "wk_mid"):
            if isinstance(sv3_tact.get(sk), (int, float)):
                visible_levels[sk] = round(float(sv3_tact[sk]), 6)
        if sv3_tact.get("exit_caution") and sv3_tact.get("exit_caution") != "NONE":
            visible_levels["exit_caution"] = str(sv3_tact["exit_caution"])

    dpi = 100
    w = max(320, int(width))
    h = max(240, int(height))
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor=_BG_FIG)
    outer = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.22, left=0.03, right=0.94, top=0.86, bottom=0.05)

    # Top-left: 1h (with 2D heatmap + structural_v3), Top-right: 15m (with 2D heatmap + active_trade), Bottom: 5m (L2 depth + CVD + active_trade + structural_v3)
    panel_specs = (
        (outer[0, 0], f"{sym} 1h", bars_1h, hm_1h, None, None, False, True),
        (outer[0, 1], f"{sym} 15m", bars_15m, hm_15m, None, active_trade, False, False),
        (outer[1, :], f"{sym} 5m (Tactical)", bars_5m, None, orderbook, active_trade, True, True),
    )
    l2_walls_plotted = 0
    for gs_slot, title_lbl, bars, hm_obj, ob_obj, pos_obj, use_cvd, show_sv3 in panel_specs:
        inner = gs_slot.subgridspec(3, 1, height_ratios=[4.6, 0.9, 1.3], hspace=0.05)
        ax_p = fig.add_subplot(inner[0])
        ax_v = fig.add_subplot(inner[1], sharex=ax_p)
        ax_o = fig.add_subplot(inner[2], sharex=ax_p)
        plotted = _draw_tf_panel(
            ax_p,
            ax_v,
            ax_o,
            title_lbl,
            bars,
            d1_lo=d1_lo,
            d1_hi=d1_hi,
            liq_magnets=liq_magnets,
            position=pos_obj,
            heatmap=hm_obj,
            orderbook=ob_obj,
            use_cvd_subpanel=use_cvd,
            orderflow=orderflow if use_cvd else None,
            structural_v3=(sv3_tact if show_sv3 else None),
            draw_caution_badge=show_sv3,
        )
        l2_walls_plotted += int(plotted or 0)

    spr_s = f"{float(spr):.1f}bp" if isinstance(spr, (int, float)) else "NA"
    atr_tag = f" ATR5m={atr_bps:.1f}bp" if isinstance(atr_bps, (int, float)) else ""
    rsi_tag = f" RSI5m={rsi14:.1f}" if isinstance(rsi14, (int, float)) else ""
    fig.suptitle(
        f"{sym} Tactical | px={last_price} spr={spr_s}{atr_tag}{rsi_tag}",
        color=_TEXT,
        fontsize=9.6,
        fontweight="bold",
        y=0.978,
    )

    b1 = btc_leader.get("chg_1h_bps")
    b4 = btc_leader.get("chg_4h_bps")
    btc_reg = str(btc_leader.get("btc_4h_regime") or "NA")
    b1_s = f"{float(b1):+.0f}bp" if isinstance(b1, (int, float)) else "NA"
    b4_s = f"{float(b4):+.0f}bp" if isinstance(b4, (int, float)) else "NA"
    oi_d1h = ctx.get("oi_delta_1h_pct")
    oi_str = f"{float(oi_d1h):+.2f}%" if isinstance(oi_d1h, (int, float)) else "NA"
    fund_bps = ctx.get("funding_rate_bps")
    if fund_bps is None and isinstance(snap.get("funding_rate"), (int, float)):
        fund_bps = float(snap["funding_rate"]) * 1e4
    fund_str = f"{float(fund_bps):+.2f}bp" if isinstance(fund_bps, (int, float)) else "NA"
    fig.text(
        0.5,
        0.940,
        f"BTC 1h={b1_s} 4h={b4_s} ({btc_reg}) | OI1h={oi_str} | Fund={fund_str} | {liq_source}",
        color="#d2a8ff",
        fontsize=7.4,
        ha="center",
    )
    fig.text(
        0.5,
        0.906,
        "EMA9/20/50 VWAP BB20 | Heatmap=LiqPools | SHLF-S/L=Shelves | WH/WL/WMid=Wknd | RightBars=L2Depth",
        color=_MUTED,
        fontsize=6.6,
        ha="center",
    )

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="webp",
        facecolor=_BG_FIG,
        dpi=dpi,
        pil_kwargs={"quality": int(quality), "method": 4},
    )
    plt.close(fig)
    webp_bytes = buf.getvalue()
    sha256 = hashlib.sha256(webp_bytes).hexdigest()

    ram_dir = Path(out_ram_dir)
    ram_dir.mkdir(parents=True, exist_ok=True)
    out_file = ram_dir / f"{sym}_tactical.webp"
    tmp_file = ram_dir / f".{sym}_tactical.{os.getpid()}.tmp.webp"
    tmp_file.write_bytes(webp_bytes)
    os.replace(tmp_file, out_file)

    return {
        "webp_bytes": webp_bytes,
        "sha256": sha256,
        "width": w,
        "height": h,
        "bar_ts_5m": bar_ts_5m,
        "visible_levels": visible_levels,
        "ram_path": str(out_file),
        "last_price": last_price,
        "rsi14": rsi14,
        "heatmap_active": heatmap_active,
        "liq_source": liq_source,
        "l2_walls_plotted": l2_walls_plotted,
        "btc_regime": btc_reg,
    }


__all__ = [
    "render_symbol_multitf_chart",
    "render_hourly_chart_pack",
    "render_local_vision_composite_jpeg",
    "render_tactical_pair_chart_webp",
    "select_chart_symbols",
]
