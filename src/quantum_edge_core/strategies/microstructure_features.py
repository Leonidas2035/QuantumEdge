"""Offline microstructure features; inputs must come from a trusted market feed."""
from __future__ import annotations

import math
from statistics import mean, median, variance
from typing import Any, Sequence

from quantum_edge_core.market_data.wakeup_gate import HawkesTracker


def compute_hurst_exponent(
    closes: Sequence[float], min_window: int = 8, max_window: int = 64
) -> float:
    """Estimate H from the scaling of the rescaled range of log returns."""
    values = [float(x) for x in closes]
    if min_window < 4 or max_window < min_window or any(
        not math.isfinite(x) or x <= 0 for x in values
    ):
        return 0.5
    logs = [math.log(x) for x in values]
    returns = [b - a for a, b in zip(logs, logs[1:])]
    points = []
    window = min_window
    while window <= min(max_window, len(returns) // 2):
        ranges = []
        for offset in range(0, len(returns) - window + 1, window):
            sample = returns[offset:offset + window]
            center = mean(sample)
            deviation = math.sqrt(mean((r - center) ** 2 for r in sample))
            if deviation <= 1e-15:
                continue
            total = low = high = 0.0
            for value in sample:
                total += value - center
                low, high = min(low, total), max(high, total)
            ranges.append((high - low) / deviation)
        if ranges:
            points.append((math.log(window), math.log(mean(ranges))))
        window *= 2
    if len(points) < 3:
        return 0.5
    xmean, ymean = mean(x for x, _ in points), mean(y for _, y in points)
    slope = sum((x - xmean) * (y - ymean) for x, y in points) / sum(
        (x - xmean) ** 2 for x, _ in points
    )
    return max(0.0, min(1.0, slope))


def compute_ofi_and_cvd_absorption(trades_or_bars: Sequence[dict[str, Any]], orderbook: dict[str, Any]) -> dict[str, float | bool]:
    bids, asks = orderbook.get('bids') or [], orderbook.get('asks') or []
    bid = max(0.0, float(bids[0][1])) if bids else 0.0
    ask = max(0.0, float(asks[0][1])) if asks else 0.0
    ofi = (bid - ask) / (bid + ask) if bid + ask > 0 else 0.0
    buy = sell = 0.0
    prices = []
    for row in trades_or_bars:
        price = row.get('price', row.get('close'))
        if price is not None and float(price) > 0:
            prices.append(float(price))
        if 'buy_volume' in row or 'sell_volume' in row:
            buy += max(0.0, float(row.get('buy_volume') or 0))
            sell += max(0.0, float(row.get('sell_volume') or 0))
        else:
            qty = max(0.0, float(row.get('amount', row.get('volume', 0)) or 0))
            side = str(row.get('side') or '').lower()
            buy += qty if side == 'buy' else 0.0
            sell += qty if side == 'sell' else 0.0
    cvd = 10000 * (buy - sell) / (buy + sell) if buy + sell else 0.0
    change = (prices[-1] / prices[0] - 1) * 10000 if len(prices) >= 2 else 0.0
    enough = len(prices) >= 2 and buy + sell > 0 and bid + ask > 0
    return {'ofi': ofi, 'cvd_delta_bps': cvd,
            'bullish_absorption': bool(enough and cvd <= -2000 and ofi >= .20 and change <= 5),
            'bearish_absorption': bool(enough and cvd >= 2000 and ofi <= -.20 and change >= -5)}


def detect_liquidation_sweep_and_oi_drop(bars_1m: Sequence[dict[str, Any]], oi_series: Sequence[float], funding_rate: float = 0.0) -> dict[str, float | bool]:
    if len(bars_1m) < 4 or len(oi_series) < 2 or float(oi_series[0]) <= 0:
        return {'oi_drop_pct': 0.0, 'long_liq_sweep': False, 'short_liq_sweep': False}
    before = bars_1m[:-1]
    bar = bars_1m[-1]
    oi_drop = max(0.0, (1 - float(oi_series[-1]) / float(oi_series[0])) * 100)
    base = median(float(x.get('volume') or 0) for x in before)
    spike = base > 0 and float(bar.get('volume') or 0) >= 2.2 * base and oi_drop >= .4
    op, hi, lo, close = (float(bar[k]) for k in ('open', 'high', 'low', 'close'))
    body = abs(close - op)
    long_sweep = spike and lo < min(float(x['low']) for x in before) and min(op, close) - lo > body
    short_sweep = spike and hi > max(float(x['high']) for x in before) and hi - max(op, close) > body
    return {'oi_drop_pct': oi_drop, 'long_liq_sweep': bool(long_sweep), 'short_liq_sweep': bool(short_sweep)}


def compute_hawkes_and_yang_zhang_vol(bars_1m: Sequence[dict[str, Any]], trade_timestamps: Sequence[float] | None = None) -> dict[str, float]:
    overnight, intraday, rs = [], [], []
    for prev, bar in zip(bars_1m, bars_1m[1:]):
        o, h, l, c, pc = float(bar['open']), float(bar['high']), float(bar['low']), float(bar['close']), float(prev['close'])
        if min(o, h, l, c, pc) <= 0 or h < max(o, c) or l > min(o, c):
            raise ValueError('Invalid OHLC')
        overnight.append(math.log(o / pc))
        intraday.append(math.log(c / o))
        rs.append(math.log(h / o) * math.log(h / c) + math.log(l / o) * math.log(l / c))
    n = len(rs)
    if n >= 2:
        k = .34 / (1.34 + (n + 1) / (n - 1))
        yz = math.sqrt(max(0.0, variance(overnight) + k * variance(intraday) + (1 - k) * mean(rs))) * 10000
    else:
        yz = 0.0
    times = list(trade_timestamps or [])
    if any(not math.isfinite(float(t)) for t in times) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError('timestamps must be finite and sorted')
    tracker = HawkesTracker()
    ratio = 1.0
    for ts in times:
        ratio = tracker.on_trade(float(ts))
    return {'yang_zhang_bps': yz, 'hawkes_ratio': ratio,
            'grid_spacing_mult': 1.0 + 1.2 * min(1.0, max(0.0, (ratio - 2.5) / 2.5))}
