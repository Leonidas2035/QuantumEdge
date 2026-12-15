"""Headless Multi-TF Dark-Theme Candlestick Chart Renderer for Hourly Cloud Strategist.

Renders compact 2x2 (4h / 1h / 15m / 5m) PNG charts (< 250 KB each, < 1.0s per chart)
into `/dev/shm/quantumedge/charts/<run_id>/` with EMA9, EMA20, Session VWAP, BB20,
24h High/Low, volume+MACD sub-strip, and optional open position (ENTRY/SL/TP) overlays.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from quantum_edge_core.execution.storage_policy import get_ram_tmp_dir

_BG_FIG = "#0d1117"
_BG_AX = "#161b22"
_GRID = "#21262d"
_TEXT = "#e6edf3"
_MUTED = "#8b949e"
_UP = "#26a69a"
_DN = "#ef5350"
_EMA9 = "#58a6ff"
_EMA20 = "#d29922"
_VWAP = "#bc8cff"
_BB = "#6e7681"
_ENTRY = "#39d353"
_SL = "#ff7b72"
_TP = "#79c0ff"


def _extract_ohlcv(raw_bars: Any, limit: int = 48) -> list[tuple[float, float, float, float, float]]:
    out: list[tuple[float, float, float, float, float]] = []
    for bar in list(raw_bars or [])[-limit:]:
        try:
            if isinstance(bar, Mapping):
                o = float(bar.get("open", 0.0))
                h = float(bar.get("high", 0.0))
                l_val = float(bar.get("low", 0.0))
                c = float(bar.get("close", 0.0))
                v = float(bar.get("volume", 0.0))
            elif isinstance(bar, (list, tuple)) and len(bar) >= 5:
                o = float(bar[1])
                h = float(bar[2])
                l_val = float(bar[3])
                c = float(bar[4])
                v = float(bar[5]) if len(bar) >= 6 else 0.0
            else:
                continue
            if c > 0 and h >= l_val > 0:
                out.append((o, h, l_val, c, max(0.0, v)))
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


def _rolling_vwap(bars: Sequence[tuple[float, float, float, float, float]]) -> list[float]:
    res: list[float] = []
    cum_pv = 0.0
    cum_v = 0.0
    for _o, h, l_val, c, v in bars:
        tp = (h + l_val + c) / 3.0
        w = v if v > 0 else 1.0
        cum_pv += tp * w
        cum_v += w
        res.append(cum_pv / max(cum_v, 1e-9))
    return res


def _macd_hist(closes: Sequence[float]) -> list[float]:
    if not closes:
        return []
    e12 = _ema(closes, 12)
    e26 = _ema(closes, 26)
    macd = [a - b for a, b in zip(e12, e26)]
    sig = _ema(macd, 9)
    return [m - s for m, s in zip(macd, sig)]


def _draw_tf_panel(
    ax_price: Any,
    ax_sub: Any,
    tf_label: str,
    bars: list[tuple[float, float, float, float, float]],
    *,
    d1_lo: float | None = None,
    d1_hi: float | None = None,
    position: Mapping[str, Any] | None = None,
) -> None:
    ax_price.set_facecolor(_BG_AX)
    ax_sub.set_facecolor(_BG_AX)
    ax_price.grid(True, color=_GRID, linewidth=0.5, alpha=0.8)
    ax_sub.grid(True, color=_GRID, linewidth=0.4, alpha=0.6)

    for ax in (ax_price, ax_sub):
        for spine in ax.spines.values():
            spine.set_color(_GRID)
        ax.tick_params(colors=_MUTED, labelsize=7)

    if not bars:
        ax_price.text(0.5, 0.5, f"{tf_label}: NO DATA", color=_MUTED, ha="center", va="center", transform=ax_price.transAxes)
        return

    n = len(bars)
    xs = list(range(n))
    closes = [b[3] for b in bars]
    highs = [b[1] for b in bars]
    lows = [b[2] for b in bars]
    vols = [b[4] for b in bars]

    # Candlesticks
    for i, (o, h, l_val, c, _v) in enumerate(bars):
        col = _UP if c >= o else _DN
        ax_price.plot([i, i], [l_val, h], color=col, linewidth=0.9, zorder=2)
        body_lo = min(o, c)
        body_h = max(abs(c - o), (h - l_val) * 0.04, 1e-9)
        ax_price.add_patch(Rectangle((i - 0.32, body_lo), 0.64, body_h, facecolor=col, edgecolor=col, linewidth=0.5, zorder=3))

    ema9 = _ema(closes, 9)
    ema20 = _ema(closes, 20)
    vwap = _rolling_vwap(bars)
    bb_lo, bb_hi = _bb20(closes, 20)

    ax_price.plot(xs, ema9, color=_EMA9, linewidth=1.0, label="EMA9", zorder=4)
    ax_price.plot(xs, ema20, color=_EMA20, linewidth=1.0, label="EMA20", zorder=4)
    ax_price.plot(xs, vwap, color=_VWAP, linewidth=0.9, linestyle="-.", label="VWAP", zorder=4)
    ax_price.plot(xs, bb_lo, color=_BB, linewidth=0.7, linestyle="--", alpha=0.8, zorder=3)
    ax_price.plot(xs, bb_hi, color=_BB, linewidth=0.7, linestyle="--", alpha=0.8, zorder=3)

    p_lo = min(lows)
    p_hi = max(highs)
    pad = max((p_hi - p_lo) * 0.08, p_hi * 0.001)

    if d1_lo is not None and p_lo - pad * 2 <= d1_lo <= p_hi + pad * 2:
        ax_price.axhline(d1_lo, color="#f0883e", linewidth=0.7, linestyle=":", alpha=0.8)
    if d1_hi is not None and p_lo - pad * 2 <= d1_hi <= p_hi + pad * 2:
        ax_price.axhline(d1_hi, color="#f0883e", linewidth=0.7, linestyle=":", alpha=0.8)

    if isinstance(position, Mapping):
        for key, col, lbl in (("entry_price", _ENTRY, "ENTRY"), ("sl_price", _SL, "SL"), ("tp_price", _TP, "TP")):
            val = position.get(key)
            if isinstance(val, (int, float)) and val > 0:
                ax_price.axhline(float(val), color=col, linewidth=1.0, linestyle="--", alpha=0.9)
                ax_price.text(n - 0.5, float(val), f" {lbl}", color=col, fontsize=6.5, va="center")

    ax_price.set_xlim(-0.8, n + 0.5)
    ax_price.set_ylim(p_lo - pad, p_hi + pad)
    ax_price.set_title(f"{tf_label} | C={closes[-1]:.5g} | EMA9={ema9[-1]:.5g} | VWAP={vwap[-1]:.5g}", color=_TEXT, fontsize=8, loc="left", pad=3)
    ax_price.tick_params(labelbottom=False)

    # Sub-strip: Volume bars + MACD histogram overlay
    max_v = max(vols) if vols and max(vols) > 0 else 1.0
    vol_norm = [v / max_v for v in vols]
    v_cols = [_UP if bars[i][3] >= bars[i][0] else _DN for i in range(n)]
    ax_sub.bar(xs, vol_norm, width=0.65, color=v_cols, alpha=0.35, zorder=2)

    mh = _macd_hist(closes)
    max_m = max((abs(x) for x in mh), default=1.0) or 1.0
    mh_norm = [x / max_m for x in mh]
    ax_sub_m = ax_sub.twinx()
    ax_sub_m.plot(xs, mh_norm, color="#f2cc60", linewidth=0.8, zorder=4)
    ax_sub_m.axhline(0.0, color=_MUTED, linewidth=0.4, alpha=0.5)
    ax_sub_m.set_ylim(-1.2, 1.2)
    ax_sub_m.set_yticks([])
    for sp in ax_sub_m.spines.values():
        sp.set_visible(False)

    ax_sub.set_xlim(-0.8, n + 0.5)
    ax_sub.set_ylim(0.0, 1.15)
    ax_sub.set_yticks([])


def render_symbol_multitf_chart(
    symbol: str,
    ctx: Mapping[str, Any],
    out_path: Path | str,
    *,
    position: Mapping[str, Any] | None = None,
) -> Path:
    """Render a 2x2 (4h / 1h / 15m / 5m) dark-theme PNG chart for one symbol (< 250 KB)."""
    sym_u = str(symbol or "").strip().upper()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ohlcv = ctx.get("ohlcv_by_tf") or {}
    bars_4h = _extract_ohlcv(ohlcv.get("4h") or [], limit=42)
    bars_1h = _extract_ohlcv(ohlcv.get("1h") or [], limit=48)
    bars_15m = _extract_ohlcv(ohlcv.get("15m") or [], limit=48)
    bars_5m = _extract_ohlcv(ohlcv.get("5m") or ohlcv.get("15m") or [], limit=48)
    bars_1d = _extract_ohlcv(ohlcv.get("1d") or [], limit=3)

    d1_lo = bars_1d[-1][2] if bars_1d else (min(b[2] for b in bars_1h[-24:]) if bars_1h else None)
    d1_hi = bars_1d[-1][1] if bars_1d else (max(b[1] for b in bars_1h[-24:]) if bars_1h else None)

    fig = plt.figure(figsize=(10.5, 7.0), dpi=100, facecolor=_BG_FIG)
    outer = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.22, left=0.06, right=0.97, top=0.92, bottom=0.05)

    panels = [("4h", bars_4h, (0, 0)), ("1h", bars_1h, (0, 1)), ("15m", bars_15m, (1, 0)), ("5m", bars_5m, (1, 1))]
    for tf_lbl, bars, (r, c) in panels:
        inner = outer[r, c].subgridspec(2, 1, height_ratios=[4.0, 1.1], hspace=0.04)
        ax_p = fig.add_subplot(inner[0])
        ax_s = fig.add_subplot(inner[1], sharex=ax_p)
        _draw_tf_panel(ax_p, ax_s, tf_lbl, bars, d1_lo=d1_lo, d1_hi=d1_hi, position=position)

    snap = ctx.get("market_snapshot") or {}
    px = snap.get("last_price")
    spr = snap.get("spread_bps")
    pos_tag = ""
    if isinstance(position, Mapping) and position.get("side"):
        pos_tag = f" | POS={position.get('side')}@{position.get('entry_price')} SL={position.get('sl_price')} TP={position.get('tp_price')}"
    d1_tag = f" | 24h={d1_lo:.5g}/{d1_hi:.5g}" if (d1_lo is not None and d1_hi is not None) else ""
    fig.suptitle(
        f"QuantumEdge Multi-TF | {sym_u} | px={px} spr={spr}bps{d1_tag}{pos_tag}",
        color=_TEXT,
        fontsize=10.5,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out, format="png", facecolor=_BG_FIG, dpi=100)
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
    max_charts: int = 4,
) -> list[Path]:
    """Render up to max_charts (default 4) multi-TF PNGs in RAM and return their file paths."""
    base = Path(out_dir) if out_dir is not None else (get_ram_tmp_dir("charts") / run_id)
    base.mkdir(parents=True, exist_ok=True)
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
        out_file = base / f"{sym.lower()}_multitf.png"
        paths.append(render_symbol_multitf_chart(sym, ctx, out_file, position=pos_by_sym.get(sym)))
    return paths


__all__ = [
    "render_symbol_multitf_chart",
    "render_hourly_chart_pack",
    "select_chart_symbols",
]
