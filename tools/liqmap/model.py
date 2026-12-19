"""
================================================================
QuantumEdge — LIQUIDATION HEATMAP (CoinGlass-style, self-hosted)
================================================================
Папка: /home/layman/QuantumEdge/tools/liqmap/model.py

ЩО ЦЕ:
  Евристична модель карти ліквідацій (як у CoinGlass/Gate). CoinGlass НЕ має
  «справжніх» ліквідацій — вони їх МОДЕЛЮЮТЬ з ціни+обсягу+плечей. Ми робимо
  те саме: з OHLCV+OI будуємо сітку (ціна × час) з інтенсивністю ліквідацій.

ЛОГІКА:
  1. На кожній свічці трейдери відкривали позиції з типовими плечима (10/25/50/100x).
     Обсяг свічки (volume) ~ розмір нових позицій.
  2. Лонги відкриті на свічці мають ліквідаційну ціну НИЖЧЕ входу (entry*(1-1/lev)).
     Шорти — ВИЩЕ входу (entry*(1+1/lev)).
  3. Кожну ліквідаційну ціну «розмазуємо» в цінову корзину, вагу = обсяг * розподіл_плеча.
  4. Не спрацьовані рівні (де ціна ще НЕ проходила після їх утворення) лишаються
     як «магніти» ліквідності. Спрацьовані (ціна вже торкнулась) — гасяться.
  5. Опційно масштабуємо ваги приростом OI (більше OI = більше живих позицій).

РЕЗУЛЬТАТ:
  - grid: 2D інтенсивність (price_bins × time) для теплокарти
  - zones: топ цінових скупчень (магніти) з боком (LONG_LIQ нижче / SHORT_LIQ вище)
  - Не дає інсайду біржі; це модель ліквідності, куди ціну «тягне».
================================================================
"""
from __future__ import annotations
import numpy as np

# Типові плечі роздрібу та їх приблизна вага (сума=1). Емпірика CoinGlass-стилю.
LEVERAGE_MIX = {10: 0.30, 25: 0.30, 50: 0.25, 100: 0.15}

ALT_LEVERAGE_MIX = {5: 0.25, 10: 0.35, 20: 0.25, 50: 0.15}

CLOSING_FEE_RATE = 0.0005
TIME_DECAY_HALF_LIFE_HOURS = 24.0


def _resolve_venue_spec(symbol: str | None = None, tick_size: float | None = None):
    """Resolve canonical VenueProfile, SymbolSpec, tick_size, and tier1_mmr."""
    from quantum_edge_core.execution.venue_profile import build_venue_profile

    profile = build_venue_profile("BINGX_MAINNET")
    sym = (symbol or "BTCUSDT").strip().upper().replace("-", "").replace("/", "")
    spec = profile.get_spec(sym)
    eff_tick = float(tick_size) if (tick_size is not None and float(tick_size) > 0) else float(spec.tick_size)
    return profile, spec, eff_tick


def _round_zone_price(price, tick_size=None):
    from decimal import Decimal, ROUND_HALF_UP
    if tick_size and tick_size > 0:
        tick = Decimal(str(tick_size))
        return float((Decimal(str(price))/tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)*tick)
    return round(price, 5 if price < 1 else 4 if price < 20 else 2 if price < 500 else 1)


def time_decay_weight(age_hours: float, *, half_life_hours: float = TIME_DECAY_HALF_LIFE_HOURS) -> float:
    """Exponential time-decay weight: 2^(-age_hours / 24h). 6h->0.841, 24h->0.500, 48h->0.250, 96h->0.0625."""
    return float(2.0 ** (-max(0.0, float(age_hours)) / max(1e-6, float(half_life_hours))))


def directional_long_share(open_: float, high: float, low: float, close: float, funding_z: float = 0.0) -> float:
    """Directional CLV + funding skew: clip(0.50 + 0.20*CLV + 0.15*tanh(z_f), 0.20, 0.80)."""
    span = float(high) - float(low)
    if span > 1e-12:
        clv = ((float(close) - float(low)) - (float(high) - float(close))) / span
    elif close > open_:
        clv = 1.0
    elif close < open_:
        clv = -1.0
    else:
        clv = 0.0
    val = 0.50 + 0.20 * clv + 0.15 * float(np.tanh(float(funding_z)))
    return float(np.clip(val, 0.20, 0.80))


def distance_decay_scale_pct(atr_1d_pct: float | None) -> float:
    """Volatility-normalized distance decay lambda_d = max(0.8%, 0.65 * ATR_1d_%)."""
    if atr_1d_pct is None or not np.isfinite(float(atr_1d_pct)) or float(atr_1d_pct) <= 0:
        return 1.8
    return max(0.8, 0.65 * float(atr_1d_pct))


def _estimate_atr_1d_pct(arr: np.ndarray) -> float | None:
    """Estimate daily ATR % from OHLCV array [ts, o, h, l, c, v]."""
    if len(arr) < 2:
        return None
    ts, h, l, c = arr[:, 0], arr[:, 2], arr[:, 3], arr[:, 4]
    dt_ms = float(np.median(np.diff(ts))) if len(ts) >= 2 else 3_600_000.0
    if dt_ms <= 0:
        dt_ms = 3_600_000.0
    bars_per_day = max(1, int(round(86_400_000.0 / dt_ms)))
    if len(arr) <= 14:
        tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        atr_bar = float(np.mean(tr))
    else:
        tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        atr_bar = float(np.mean(tr[-min(len(tr), max(14, bars_per_day)):]))
    last_c = float(c[-1])
    if last_c <= 0:
        return None
    return float((atr_bar * np.sqrt(float(bars_per_day))) / last_c * 100.0)


def liq_price(entry: float, lev: int, side: str, *, symbol: str | None = None) -> float:
    """Exact isolated-margin liquidation price via VenueProfile.calc_isolated_liquidation()."""
    profile, _, _ = _resolve_venue_spec(symbol)
    lp, _, _ = profile.calc_isolated_liquidation(
        symbol=symbol or "BTCUSDT",
        side=side.upper(),
        entry_price=float(entry),
        leverage=int(lev),
    )
    return float(lp)


def build_heatmap(
    ohlcv,
    price_bins=140,
    oi_series=None,
    lookback=None,
    tick_size=None,
    symbol=None,
    *,
    funding_z: float = 0.0,
    funding_z_series=None,
    atr_1d_pct: float | None = None,
    enable_time_decay: bool = True,
):
    """
    LiqMap V2 heatmap with exact per-symbol MMR, 24h exponential time-decay,
    directional CLV+funding skew, and volatility-normalized distance decay.
    """
    if lookback:
        ohlcv = ohlcv[-lookback:]
    arr = np.array(ohlcv, dtype=float)
    ts, o, h, l, c, v = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
    n = len(arr)
    last_price = float(c[-1])
    profile, spec, eff_tick = _resolve_venue_spec(symbol, tick_size=tick_size)
    sym_key = spec.symbol

    # Price grid: candle range + 6% buffer
    pmin = float(l.min()) * 0.94
    pmax = float(h.max()) * 1.06
    edges = np.linspace(pmin, pmax, price_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bin_w = edges[1] - edges[0]

    # Causal OI scaling
    oi_mult = np.ones(n)
    if oi_series is not None and len(oi_series) >= 2:
        oi_ts = np.array([x[0] for x in oi_series], dtype=float)
        oi_val = np.array([x[1] for x in oi_series], dtype=float)
        order = np.argsort(oi_ts)
        oi_ts, oi_val = oi_ts[order], oi_val[order]
        for i in range(n):
            j = np.searchsorted(oi_ts, ts[i], side="right") - 1
            if j > 0 and oi_val[j-1] > 0:
                delta = (oi_val[j]/oi_val[j-1]-1)*100
                oi_mult[i] = 0.25 if delta < 0 else 1 + min(1, delta/5)

    # Funding z-score per bar
    if funding_z_series is not None and len(funding_z_series) == n:
        fz_arr = np.asarray(funding_z_series, dtype=float)
    else:
        fz_arr = np.full(n, float(funding_z), dtype=float)

    grid = np.zeros((price_bins, n))
    sweeps = []
    mix = LEVERAGE_MIX if not symbol or sym_key in ("BTCUSDT", "ETHUSDT") else ALT_LEVERAGE_MIX
    ts_end = float(ts[-1])

    for i in range(n):
        entry = (o[i] + c[i]) / 2.0
        age_hours = max(0.0, (ts_end - float(ts[i])) / 3_600_000.0) if enable_time_decay else 0.0
        w_time = time_decay_weight(age_hours) if enable_time_decay else 1.0
        vol = v[i] * oi_mult[i] * w_time
        if vol <= 0:
            continue
        p_long = directional_long_share(o[i], h[i], l[i], c[i], float(fz_arr[i]))
        side_shares = (("long", p_long), ("short", 1.0 - p_long))
        for side, side_share in side_shares:
            for lev, w in mix.items():
                lp, _, _ = profile.calc_isolated_liquidation(
                    symbol=sym_key,
                    side=side.upper(),
                    entry_price=float(entry),
                    leverage=int(lev),
                )
                if lp <= pmin or lp >= pmax:
                    continue
                bidx = int((lp - pmin) / bin_w)
                if bidx < 0 or bidx >= price_bins:
                    continue
                weight = vol * w * side_share
                touched_at = None
                sub_l = l[i+1:]
                sub_h = h[i+1:]
                if len(sub_l) > 0:
                    matches = (sub_l <= lp) if side == "long" else (sub_h >= lp)
                    idx_matches = np.where(matches)[0]
                    if len(idx_matches) > 0:
                        touched_at = int(idx_matches[0] + i + 1)
                if touched_at is not None and touched_at >= n - 3:
                    sweeps.append((touched_at, side, lp, weight))
                end = touched_at if touched_at is not None else n
                grid[bidx, i:end] += weight

    # Smooth along price axis
    kernel = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
    kernel = kernel / kernel.sum()
    for t in range(n):
        grid[:, t] = np.convolve(grid[:, t], kernel, mode="same")

    current = grid[:, -1].copy()
    eff_atr_1d_pct = atr_1d_pct if atr_1d_pct is not None else _estimate_atr_1d_pct(arr)
    zones = _extract_zones(
        current,
        centers,
        last_price,
        tick_size=eff_tick,
        symbol=sym_key,
        atr_1d_pct=eff_atr_1d_pct,
    )

    total = max(sum(x[3] for x in sweeps) + float(current.sum()), 1e-9)
    latest = max(sweeps, key=lambda x:x[0]) if sweeps else None
    return {
        "recent_sweeps_3h": {
            "swept_long_intensity": sum(x[3] for x in sweeps if x[1]=="long")/total,
            "swept_short_intensity": sum(x[3] for x in sweeps if x[1]=="short")/total,
            "last_sweep_side": ("LONG_LIQ" if latest[1]=="long" else "SHORT_LIQ") if latest else None,
            "last_sweep_price": _round_zone_price(latest[2], eff_tick) if latest else None,
            "bars_since_sweep": n-1-latest[0] if latest else None,
        },
        "meta": {
            "n_candles": n,
            "last_price": last_price,
            "price_min": pmin,
            "price_max": pmax,
            "bin_width": float(bin_w),
            "ts_start": float(ts[0]),
            "ts_end": float(ts[-1]),
            "tier1_mmr": float(spec.tier1_mmr),
            "tick_size": float(eff_tick),
            "atr_1d_pct": round(float(eff_atr_1d_pct), 4) if eff_atr_1d_pct is not None else None,
            "dist_decay_scale_pct": round(distance_decay_scale_pct(eff_atr_1d_pct), 4),
            "time_decay_half_life_h": TIME_DECAY_HALF_LIFE_HOURS if enable_time_decay else None,
            "model_version": "LIQMAP_V2",
        },
        "price_levels": centers.tolist(),
        "time_axis": ts.tolist(),
        "grid": grid.tolist(),
        "candles": [[float(ts[i]), float(o[i]), float(h[i]), float(l[i]), float(c[i])] for i in range(n)],
        "current_profile": current.tolist(),
        "zones": zones,
    }


def _extract_zones(profile, centers, last_price, top=8, tick_size=None, symbol=None, *, atr_1d_pct: float | None = None):
    """Extract strongest liquidation magnet zones with volatility-normalized distance decay."""
    if profile.max() <= 0:
        return []

    lambda_d = distance_decay_scale_pct(atr_1d_pct)
    dists = np.abs(centers - last_price) / last_price * 100.0
    decay = np.exp(-dists / lambda_d)
    weighted_profile = profile * decay

    if weighted_profile.max() <= 0:
        return []

    norm = weighted_profile / weighted_profile.max()
    idxs = np.argsort(weighted_profile)[::-1]
    zones = []
    used = []
    for idx in idxs:
        price = float(centers[idx])
        if norm[idx] < 0.15:
            break
        if any(abs(price - u) / last_price < 0.004 for u in used):
            continue
        side = "LONG_LIQ" if price < last_price else "SHORT_LIQ"
        dist_pct = (price - last_price) / last_price * 100.0
        zones.append({
            "price": _round_zone_price(price, tick_size),
            "intensity": round(float(norm[idx]), 3),
            "side": side,
            "dist_pct": round(dist_pct, 2),
        })
        used.append(price)
        if len(zones) >= top:
            break
    return zones


def classify_regime(ohlcv, t, window=48, shift=24):
    """
    Класифікує режим ринку в точці t: 'bull', 'bear', або 'flat'
    (window=48h, shift=24h matches documented 24h MA slope semantics).
    """
    if t < window + shift:
        return 'flat'

    closes = [float(ohlcv[i][4]) for i in range(max(0, t - window - shift), t)]
    if len(closes) < window + shift:
        return 'flat'

    ma_current = sum(closes[-window:]) / window
    ma_prev = sum(closes[:window]) / window
    if ma_prev <= 0:
        return 'flat'

    ma_slope = (ma_current - ma_prev) / ma_prev * 100.0
    if ma_slope > 0.03:
        return 'bull'
    elif ma_slope < -0.03:
        return 'bear'
    else:
        return 'flat'

