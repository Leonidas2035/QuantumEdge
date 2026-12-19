"""
L2 Microstructure Engine Calculator (DR v2 FLOW_V1).
Calculates:
  1. Multi-Level Order Flow Imbalance (MLOFI L1-L5, w_m = 1/m, dt <= 2s, MAD z-score)
  2. Distance-Weighted USD L2 Imbalance (top-20, kappa = 0.08 bps^-1)
  3. Rolling USD- & Volatility-Normalized CVD (60s / 5m / 15m, explicit cvd_source)
  4. Equal-Dollar-Bucket VPIN (50 buckets, percentile L/M/H)
  5. Causal O(1) Hawkes Trade-Arrival Intensity (beta=0.20 s^-1, alpha/beta=0.65)
  6. Dual-Side Wall Persistence (nearest persistent bid/ask walls)
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np


def _robust_mad_z(value: float, history: Sequence[float], *, eps: float = 1e-6) -> float:
    if len(history) < 5:
        return 0.0
    arr = np.asarray(history, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    denom = max(1.4826 * mad, eps)
    return float((value - med) / denom)


class MicrostructureCalculator:
    """
    RAM-only microstructure calculator keeping track of Order Book and Trades
    (0 streaming writes to NVMe SSD).
    """

    def __init__(
        self,
        ofi_window_sec: float = 1.0,
        cvd_window_sec: float = 10.0,
        whale_wall_threshold: float = 10.0,
        *,
        adv_7d_usd: float = 50_000_000.0,
        mlofi_max_dt_sec: float = 2.0,
        imb_kappa_bps_inv: float = 0.08,
        hawkes_beta: float = 0.20,
        hawkes_branching: float = 0.65,
        hawkes_mu_default: float = 2.0,
    ) -> None:
        self.ofi_window_ns = int(ofi_window_sec * 1_000_000_000)
        self.cvd_window_ns = int(cvd_window_sec * 1_000_000_000)
        self.whale_wall_threshold = whale_wall_threshold
        self.adv_7d_usd = max(50_000.0, float(adv_7d_usd))
        self.mlofi_max_dt_ns = int(max(0.1, float(mlofi_max_dt_sec)) * 1_000_000_000)
        self.imb_kappa_bps_inv = float(imb_kappa_bps_inv)

        # L1 OFI calculation state (legacy compatibility)
        self.prev_best_bid: Optional[float] = None
        self.prev_best_bid_qty: Optional[float] = None
        self.prev_best_ask: Optional[float] = None
        self.prev_best_ask_qty: Optional[float] = None

        # Multi-level (L1-L5) OFI state
        self._prev_bids_l5: Optional[list[tuple[float, float]]] = None
        self._prev_asks_l5: Optional[list[tuple[float, float]]] = None
        self._prev_book_ts_ns: Optional[int] = None
        self._mlofi_events: deque[tuple[int, float]] = deque(maxlen=4096)
        self._mlofi_depth_hist: deque[float] = deque(maxlen=2048)
        self._mlofi_norm_hist: deque[float] = deque(maxlen=8640)  # rolling ~24h @ 10s

        # Deque for tick-to-tick raw OFI values: stores tuple of (timestamp_ns, ofi_value)
        self._ofi_ticks: deque[tuple[int, float]] = deque()

        # Deque for trade volumes: stores tuple of (timestamp_ns, buy_vol, sell_vol)
        self._trade_ticks: deque[tuple[int, float, float]] = deque()
        # Full USD trade ring buffer kept up to 15m (900s) for rolling 60s/5m/15m CVD
        self._usd_trades: deque[tuple[int, float, float, float]] = deque(maxlen=100_000)
        self._cvd5m_hist: deque[float] = deque(maxlen=4096)

        # VPIN 50 equal-dollar buckets (V_B = ADV_7d / 50)
        self._vpin_bucket_usd: float = self.adv_7d_usd / 50.0
        self._vpin_cur_buy: float = 0.0
        self._vpin_cur_sell: float = 0.0
        self._vpin_buckets: deque[tuple[float, float]] = deque(maxlen=50)
        self._vpin_hist: deque[float] = deque(maxlen=2048)
        self._vpin_last: float = 0.0

        # Causal O(1) Hawkes trade-arrival intensity (DR v2: beta=0.20, alpha/beta=0.65)
        self.hawkes_beta = max(1e-3, float(hawkes_beta))
        self.hawkes_alpha = min(0.99 * self.hawkes_beta, float(hawkes_branching) * self.hawkes_beta)
        self.hawkes_mu = max(1e-3, float(hawkes_mu_default))
        self._hawkes_r: float = 0.0
        self._hawkes_last_ts_s: float = 0.0
        self._trade_arrival_ts_s: deque[float] = deque(maxlen=20_000)

        # Dual-side wall persistence tracking + book history for iceberg/spoofing detectors
        self._wall_identity: Any = None
        self._wall_since: int = 0
        self._bid_wall_state: Optional[tuple[int, float, int]] = None  # (price_tick, px, since_ns)
        self._ask_wall_state: Optional[tuple[int, float, int]] = None
        self._recent_books: deque[dict[str, Any]] = deque(maxlen=32)

    def mark_resync(self) -> None:
        """Reset multi-level OFI reference on resync to avoid bogus delta spikes."""
        self._prev_bids_l5 = None
        self._prev_asks_l5 = None
        self._prev_book_ts_ns = None

    def get_recent_book_snapshots(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return most recent RAM L2 book snapshots for multi-snapshot detectors."""
        n = max(1, int(limit))
        items = list(self._recent_books)
        return items[-n:]

    def _update_vpin(self, buy_usd: float, sell_usd: float) -> None:
        rem_b = max(0.0, float(buy_usd))
        rem_s = max(0.0, float(sell_usd))
        total_rem = rem_b + rem_s
        if total_rem <= 0.0:
            return
        buy_frac = rem_b / total_rem
        bucket_sz = self._vpin_bucket_usd
        while total_rem > 0.0:
            cur_fill = self._vpin_cur_buy + self._vpin_cur_sell
            space = max(0.0, bucket_sz - cur_fill)
            take = min(total_rem, space if space > 0.0 else bucket_sz)
            self._vpin_cur_buy += take * buy_frac
            self._vpin_cur_sell += take * (1.0 - buy_frac)
            total_rem -= take
            if (self._vpin_cur_buy + self._vpin_cur_sell) >= bucket_sz - 1e-9:
                self._vpin_buckets.append((self._vpin_cur_buy, self._vpin_cur_sell))
                self._vpin_cur_buy = 0.0
                self._vpin_cur_sell = 0.0
                num = sum(abs(b - s) for b, s in self._vpin_buckets)
                vpin_val = min(1.0, max(0.0, num / (len(self._vpin_buckets) * bucket_sz)))
                self._vpin_last = vpin_val
                self._vpin_hist.append(vpin_val)

    def current_vpin(self) -> tuple[float, float, Literal["L", "M", "H"]]:
        """Return (vpin_0_1, vpin_pct_0_100, vpin_tier)."""
        if self._vpin_buckets:
            vpin_val = self._vpin_last
        else:
            cur_tot = self._vpin_cur_buy + self._vpin_cur_sell
            vpin_val = abs(self._vpin_cur_buy - self._vpin_cur_sell) / max(cur_tot, 1e-9) if cur_tot > 0 else 0.0
            vpin_val = min(1.0, max(0.0, vpin_val))
        if len(self._vpin_hist) >= 5:
            arr = np.asarray(self._vpin_hist, dtype=np.float64)
            pct = float(np.mean(arr <= vpin_val) * 100.0)
        else:
            pct = float(min(100.0, max(0.0, vpin_val * 100.0)))
        tier: Literal["L", "M", "H"] = "H" if pct >= 85.0 else ("M" if pct >= 50.0 else "L")
        return round(vpin_val, 6), round(pct, 2), tier

    def _update_hawkes(self, ts_sec: float) -> float:
        if self._hawkes_last_ts_s > 0.0 and ts_sec > self._hawkes_last_ts_s:
            dt = ts_sec - self._hawkes_last_ts_s
            self._hawkes_r = math.exp(-self.hawkes_beta * dt) * (self._hawkes_r + 1.0)
        else:
            self._hawkes_r += 1.0
        self._hawkes_last_ts_s = max(self._hawkes_last_ts_s, ts_sec)
        self._trade_arrival_ts_s.append(ts_sec)
        if len(self._trade_arrival_ts_s) >= 20:
            span = self._trade_arrival_ts_s[-1] - self._trade_arrival_ts_s[0]
            if span >= 30.0:
                self.hawkes_mu = max(1e-3, min(100.0, len(self._trade_arrival_ts_s) / span))
        lam = self.hawkes_mu + self.hawkes_alpha * self._hawkes_r
        return lam / max(self.hawkes_mu, 1e-3)

    def current_hawkes_ratio(self, now_sec: float) -> float:
        if self._hawkes_r <= 0.0:
            return 1.0
        dt = max(0.0, float(now_sec) - self._hawkes_last_ts_s)
        lam = self.hawkes_mu + self.hawkes_alpha * (self._hawkes_r * math.exp(-self.hawkes_beta * dt))
        return float(max(0.0, lam / max(self.hawkes_mu, 1e-3)))

    def update_trade(self, ts_ns: int, price: float, size: float, side: str) -> None:
        """
        Record a trade event to update CVD, VPIN, and Hawkes intensity.
        side: 'buy' or 'sell' (case-insensitive)
        """
        size = float(size)
        price = float(price)
        if size <= 0 or price <= 0:
            return

        side_upper = str(side).upper()
        buy_vol = size if side_upper in ("BUY", "1") else 0.0
        sell_vol = size if side_upper in ("SELL", "0") else 0.0
        buy_usd = buy_vol * price
        sell_usd = sell_vol * price

        self._usd_trades.append((ts_ns, buy_usd, sell_usd, price))
        self._trade_ticks.append((ts_ns, buy_vol, sell_vol))
        self._drain_trades(ts_ns)
        self._update_vpin(buy_usd, sell_usd)
        self._update_hawkes(ts_ns / 1e9)

    def _drain_trades(self, current_ts_ns: int) -> None:
        cutoff = current_ts_ns - self.cvd_window_ns
        while self._trade_ticks and self._trade_ticks[0][0] < cutoff:
            self._trade_ticks.popleft()
        cutoff_15m = current_ts_ns - 900_000_000_000
        while self._usd_trades and self._usd_trades[0][0] < cutoff_15m:
            self._usd_trades.popleft()

    def _drain_ofi(self, current_ts_ns: int) -> None:
        cutoff = current_ts_ns - self.ofi_window_ns
        while self._ofi_ticks and self._ofi_ticks[0][0] < cutoff:
            self._ofi_ticks.popleft()

    def _compute_mlofi_l5(
        self,
        bids: List[List[float]],
        asks: List[List[float]],
        ts_ns: int,
    ) -> tuple[float, float]:
        """Compute L1-L5 Multi-Level OFI (w_m = 1/m, dt <= 2s) and normalized rolling sum.

        Spoofing +Q then -Q at the same level cancels to 0.0 over the rolling window.
        """
        cur_b = [(float(lvl[0]), float(lvl[1])) for lvl in bids[:5] if len(lvl) >= 2]
        cur_a = [(float(lvl[0]), float(lvl[1])) for lvl in asks[:5] if len(lvl) >= 2]
        depth_vals = [q for _, q in cur_b] + [q for _, q in cur_a]
        avg_top5_depth = (sum(depth_vals) / max(len(cur_b) + len(cur_a), 1)) if depth_vals else 0.0
        if avg_top5_depth > 0.0:
            self._mlofi_depth_hist.append(avg_top5_depth)

        mlofi_raw = 0.0
        if (
            self._prev_bids_l5 is not None
            and self._prev_asks_l5 is not None
            and self._prev_book_ts_ns is not None
            and 0 <= (ts_ns - self._prev_book_ts_ns) <= self.mlofi_max_dt_ns
        ):
            levels = min(5, max(len(cur_b), len(self._prev_bids_l5)), max(len(cur_a), len(self._prev_asks_l5)))
            for idx in range(levels):
                m = idx + 1
                w_m = 1.0 / m
                if idx < len(cur_b) and idx < len(self._prev_bids_l5):
                    pb, qb = cur_b[idx]
                    ppb, pqb = self._prev_bids_l5[idx]
                    if pb > ppb:
                        eb = qb
                    elif pb == ppb:
                        eb = qb - pqb
                    else:
                        eb = -pqb
                else:
                    eb = 0.0
                if idx < len(cur_a) and idx < len(self._prev_asks_l5):
                    pa, qa = cur_a[idx]
                    ppa, pqa = self._prev_asks_l5[idx]
                    if pa < ppa:
                        ea = qa
                    elif pa == ppa:
                        ea = qa - pqa
                    else:
                        ea = -pqa
                else:
                    ea = 0.0
                mlofi_raw += w_m * (eb - ea)
            self._mlofi_events.append((ts_ns, mlofi_raw))

        self._prev_bids_l5 = cur_b
        self._prev_asks_l5 = cur_a
        self._prev_book_ts_ns = ts_ns

        # Drain old MLOFI events (> 60s)
        cutoff_ns = ts_ns - 60_000_000_000
        while self._mlofi_events and self._mlofi_events[0][0] < cutoff_ns:
            self._mlofi_events.popleft()

        rolling_raw = sum(val for _, val in self._mlofi_events)
        if abs(rolling_raw) < 1e-12:
            rolling_raw = 0.0
        mean_depth = (
            float(np.mean(self._mlofi_depth_hist)) if self._mlofi_depth_hist else max(avg_top5_depth, 1.0)
        )
        mlofi_norm = rolling_raw / max(mean_depth, 1e-9)
        if abs(mlofi_norm) < 1e-12:
            mlofi_norm = 0.0
        return rolling_raw, mlofi_norm

    def compute_weighted_usd_imbalance(
        self,
        bids: List[List[float]],
        asks: List[List[float]],
        *,
        depth: int = 20,
    ) -> float:
        """Distance-weighted USD L2 imbalance over top-20 levels (kappa = 0.08 bps^-1)."""
        if not bids or not asks:
            return 0.0
        try:
            best_bid = float(bids[0][0])
            best_ask = float(asks[0][0])
        except (TypeError, ValueError, IndexError):
            return 0.0
        mid = 0.5 * (best_bid + best_ask)
        if mid <= 0.0:
            return 0.0
        kappa = self.imb_kappa_bps_inv
        b_w = 0.0
        a_w = 0.0
        for lvl in bids[:depth]:
            if len(lvl) < 2:
                continue
            p, q = float(lvl[0]), float(lvl[1])
            if p <= 0 or q < 0:
                continue
            d_bps = abs(p - mid) / mid * 10_000.0
            b_w += math.exp(-kappa * d_bps) * (p * q)
        for lvl in asks[:depth]:
            if len(lvl) < 2:
                continue
            p, q = float(lvl[0]), float(lvl[1])
            if p <= 0 or q < 0:
                continue
            d_bps = abs(p - mid) / mid * 10_000.0
            a_w += math.exp(-kappa * d_bps) * (p * q)
        tot = b_w + a_w
        if tot <= 0.0:
            return 0.0
        return float(max(-1.0, min(1.0, (b_w - a_w) / tot)))

    def update_book(
        self,
        symbol: str,
        bids: List[List[float]],
        asks: List[List[float]],
        ts_ns: int,
    ) -> Dict[str, Any]:
        """
        Record an order book depth update to compute L2 metrics.
        bids: list of [price, qty] levels
        asks: list of [price, qty] levels
        """
        # 1. L1 OFI Calculation (legacy)
        ofi_val = 0.0
        if bids and asks:
            try:
                best_bid = float(bids[0][0])
                best_bid_qty = float(bids[0][1])
                best_ask = float(asks[0][0])
                best_ask_qty = float(asks[0][1])

                if self.prev_best_bid is not None and self.prev_best_ask is not None:
                    if best_bid > self.prev_best_bid:
                        d_bid = best_bid_qty
                    elif best_bid < self.prev_best_bid:
                        d_bid = -self.prev_best_bid_qty
                    else:
                        d_bid = best_bid_qty - self.prev_best_bid_qty

                    if best_ask < self.prev_best_ask:
                        d_ask = best_ask_qty
                    elif best_ask > self.prev_best_ask:
                        d_ask = -self.prev_best_ask_qty
                    else:
                        d_ask = best_ask_qty - self.prev_best_ask_qty

                    ofi_val = d_bid - d_ask

                self.prev_best_bid = best_bid
                self.prev_best_bid_qty = best_bid_qty
                self.prev_best_ask = best_ask
                self.prev_best_ask_qty = best_ask_qty
            except (ValueError, IndexError):
                pass

        # 1b. MLOFI L1-L5 (dt <= 2s, w_m = 1/m)
        mlofi_raw, mlofi_norm = self._compute_mlofi_l5(bids, asks, ts_ns)

        # Append to OFI ticks and drain
        self._ofi_ticks.append((ts_ns, ofi_val))
        self._drain_ofi(ts_ns)
        ofi_1s = sum(tick[1] for tick in self._ofi_ticks)

        # 2. CVD Calculation over last 10s
        self._drain_trades(ts_ns)
        total_buy_vol = sum(tick[1] for tick in self._trade_ticks)
        total_sell_vol = sum(tick[2] for tick in self._trade_ticks)
        cvd_10s = total_buy_vol - total_sell_vol

        # 3. Imbalance top 10 levels + distance-weighted USD imbalance (top 20)
        imbalance_top10 = 0.0
        bid_vol_sum = sum(float(level[1]) for level in bids[:10] if len(level) >= 2)
        ask_vol_sum = sum(float(level[1]) for level in asks[:10] if len(level) >= 2)
        total_vol = bid_vol_sum + ask_vol_sum
        if total_vol > 0:
            imbalance_top10 = (bid_vol_sum - ask_vol_sum) / total_vol
        imbalance_weighted = self.compute_weighted_usd_imbalance(bids, asks, depth=20)

        # 4. Whale Walls
        whale_walls = []
        for side, levels in [("BID", bids), ("ASK", asks)]:
            for level in levels[:50]:
                try:
                    price = float(level[0])
                    qty = float(level[1])
                    if qty >= self.whale_wall_threshold:
                        whale_walls.append({"price": price, "qty": qty, "side": side})
                except (ValueError, IndexError):
                    continue

        # 5. Cache compact RAM book snapshot for multi-snapshot detectors
        if bids or asks:
            self._recent_books.append(
                {
                    "type": "book",
                    "timestamp": int(ts_ns // 1_000_000),
                    "bids": [[float(p), float(q)] for p, q in bids[:20]],
                    "asks": [[float(p), float(q)] for p, q in asks[:20]],
                }
            )

        return {
            "ofi_1s": ofi_1s,
            "ofi5_raw": round(mlofi_raw, 6),
            "ofi5_norm": round(mlofi_norm, 6),
            "cvd_10s": cvd_10s,
            "imbalance_top10": imbalance_top10,
            "imbalance_weighted": round(imbalance_weighted, 6),
            "whale_walls": whale_walls,
        }

    def snapshot_v2(self, symbol, bids, asks, ts_ns, tick_size):
        """Full DR v2 FLOW_V1 metrics (MLOFI, imbW, USD rolling CVD, VPIN, Hawkes, dual-side walls)."""
        metrics = self.update_book(symbol, bids, asks, ts_ns)
        self._drain_trades(ts_ns)
        trades = self._usd_trades

        def _window_buy_sell(win_ns: int) -> tuple[float, float]:
            cutoff = ts_ns - win_ns
            b = sum(x[1] for x in trades if x[0] >= cutoff)
            s = sum(x[2] for x in trades if x[0] >= cutoff)
            return b, s

        b_10s, s_10s = _window_buy_sell(10_000_000_000)
        b_60s, s_60s = _window_buy_sell(60_000_000_000)
        b_5m, s_5m = _window_buy_sell(300_000_000_000)
        b_15m, s_15m = _window_buy_sell(900_000_000_000)

        cvd_usd_10s = b_10s - s_10s
        cvd_usd_60s = b_60s - s_60s
        cvd_usd_5m = b_5m - s_5m
        cvd_usd_15m = b_15m - s_15m
        cvd_ratio_60s = (cvd_usd_60s / max(b_60s + s_60s, 1e-9)) if (b_60s + s_60s) > 0 else 0.0
        cvd_ratio_60s = max(-1.0, min(1.0, cvd_ratio_60s))

        if trades:
            self._cvd5m_hist.append(cvd_usd_5m)
        cvd_z_5m = _robust_mad_z(cvd_usd_5m, self._cvd5m_hist, eps=1000.0) if trades else 0.0

        mlofi_norm = float(metrics.get("ofi5_norm", 0.0))
        if abs(mlofi_norm) > 0.0:
            self._mlofi_norm_hist.append(mlofi_norm)
        ofi5_z = _robust_mad_z(mlofi_norm, self._mlofi_norm_hist, eps=1e-4)

        vpin_val, vpin_pct, vpin_tier = self.current_vpin()
        hawkes_ratio = self.current_hawkes_ratio(ts_ns / 1e9)

        threshold = 50000 if symbol in ("BTCUSDT", "ETHUSDT") else 15000
        mid = (float(bids[0][0]) + float(asks[0][0])) / 2.0 if bids and asks else 0.0
        recent = [x for x in trades if x[0] >= ts_ns - 10_000_000_000]
        stable = bool(recent and mid and abs(mid - recent[0][3]) <= 2 * tick_size)
        abs_buy = sum(x[1] for x in recent)
        abs_sell = sum(x[2] for x in recent)
        absorption_score = min(1.0, (abs_buy + abs_sell) / threshold) if stable else 0.0
        absorption_side: Literal["NONE", "BID", "ASK"] = "NONE"
        if absorption_score >= 0.5:
            absorption_side = "BID" if abs_sell >= abs_buy else "ASK"

        # Legacy single wall_persistence_sec compatibility
        candidates = [
            (float(p) * float(q), side, round(float(p) / tick_size))
            for side, levels in (("BID", bids), ("ASK", asks))
            for p, q in levels[:15]
            if float(p) * float(q) >= threshold
        ]
        wall = max(candidates, default=None)
        identity = wall[1:] if wall else None
        if identity != self._wall_identity:
            self._wall_identity, self._wall_since = identity, ts_ns
        wall_persistence_sec = max(0.0, (ts_ns - self._wall_since) / 1e9) if wall else 0.0

        # Dual-side nearest persistent walls
        bid_cands = [
            (abs(mid - float(p)), float(p), round(float(p) / tick_size))
            for p, q in bids[:20]
            if float(p) * float(q) >= threshold
        ]
        ask_cands = [
            (abs(float(p) - mid), float(p), round(float(p) / tick_size))
            for p, q in asks[:20]
            if float(p) * float(q) >= threshold
        ]
        nearest_bid_px: float | None = None
        nearest_bid_age: float | None = None
        if bid_cands:
            _, bpx, btick = min(bid_cands, key=lambda item: item[0])
            if self._bid_wall_state is None or self._bid_wall_state[0] != btick:
                self._bid_wall_state = (btick, bpx, ts_ns)
            nearest_bid_px = bpx
            nearest_bid_age = max(0.0, (ts_ns - self._bid_wall_state[2]) / 1e9)
        else:
            self._bid_wall_state = None

        nearest_ask_px: float | None = None
        nearest_ask_age: float | None = None
        if ask_cands:
            _, apx, atick = min(ask_cands, key=lambda item: item[0])
            if self._ask_wall_state is None or self._ask_wall_state[0] != atick:
                self._ask_wall_state = (atick, apx, ts_ns)
            nearest_ask_px = apx
            nearest_ask_age = max(0.0, (ts_ns - self._ask_wall_state[2]) / 1e9)
        else:
            self._ask_wall_state = None

        cvd_source = "mainnet_trade_tape" if trades else "none"
        metrics.update(
            ofi5_z=round(ofi5_z, 4),
            cvd_usd_10s=cvd_usd_10s,
            cvd_usd_60s=cvd_usd_60s,
            cvd_usd_5m=cvd_usd_5m,
            cvd_usd_15m=cvd_usd_15m,
            cvd_ratio_60s=round(cvd_ratio_60s, 6),
            cvd_z_5m=round(cvd_z_5m, 4),
            cvd_source=cvd_source,
            vpin=vpin_val,
            vpin_pct=vpin_pct,
            vpin_tier=vpin_tier,
            hawkes_ratio=round(hawkes_ratio, 4),
            absorption_score=round(absorption_score, 4),
            absorption_side=absorption_side,
            wall_persistence_sec=wall_persistence_sec,
            nearest_bid_wall_px=nearest_bid_px,
            nearest_bid_wall_age_sec=round(nearest_bid_age, 2) if nearest_bid_age is not None else None,
            nearest_ask_wall_px=nearest_ask_px,
            nearest_ask_wall_age_sec=round(nearest_ask_age, 2) if nearest_ask_age is not None else None,
        )
        return metrics

    def to_flow_v1(
        self,
        symbol: str,
        bids: List[List[float]],
        asks: List[List[float]],
        ts_ns: int,
        tick_size: float,
        *,
        signal_feed_source: Literal["BINGX_MAINNET_WS", "BYBIT_PUBLIC_WS", "HISTORICAL_PROXY"] = "BINGX_MAINNET_WS",
    ) -> Any:
        """Build typed MicrostructureFlowV1 contract directly from RAM state."""
        from quantum_edge_core.contracts.optimization import MicrostructureFlowV1

        m = self.snapshot_v2(symbol, bids, asks, ts_ns, tick_size)
        return MicrostructureFlowV1(
            symbol=str(symbol).upper(),
            signal_feed_source=signal_feed_source,
            ofi5_z=float(m["ofi5_z"]),
            imbalance_weighted=float(m["imbalance_weighted"]),
            cvd_usd_5m=float(m["cvd_usd_5m"]),
            cvd_ratio_60s=float(m["cvd_ratio_60s"]),
            cvd_z_5m=float(m["cvd_z_5m"]),
            vpin_pct=float(m["vpin_pct"]),
            vpin_tier=m["vpin_tier"],
            hawkes_ratio=float(m["hawkes_ratio"]),
            absorption_score=float(m["absorption_score"]),
            absorption_side=m["absorption_side"],
            nearest_bid_wall_px=m["nearest_bid_wall_px"],
            nearest_bid_wall_age_sec=m["nearest_bid_wall_age_sec"],
            nearest_ask_wall_px=m["nearest_ask_wall_px"],
            nearest_ask_wall_age_sec=m["nearest_ask_wall_age_sec"],
        )
