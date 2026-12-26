"""Wall-Aware Level 15 orderbook filter with persistence/spoofing tracking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import statistics
from typing import Literal, Sequence

from .math_model import quantize_price_ceil, quantize_price_floor


@dataclass(frozen=True)
class WallInfo:
    side: Literal["BID", "ASK"]
    price: float
    qty: float
    multiple_of_median: float
    distance_bps: float
    persistence_updates: int
    spoof_suspected: bool


@dataclass(frozen=True)
class OrderbookAnalysis:
    ts_ms: int
    book_age_ms: int
    best_bid: float
    best_ask: float
    mid_price: float
    spread_bps: float
    bid_depth_15: float
    ask_depth_15: float
    imbalance_15: float
    largest_bid_wall: WallInfo | None
    largest_ask_wall: WallInfo | None
    l2_source: Literal["LIVE_L2", "HISTORICAL_PROXY"]


@dataclass(frozen=True)
class WallDecision:
    allowed: bool
    adjusted_price: Decimal
    adjusted_qty: Decimal
    reason: str
    snapped_front_run: bool = False


class WallAwareBookAnalyzer:
    """Top-15 orderbook wall & spoofing analyzer (never increases slot size)."""

    def __init__(
        self,
        *,
        wall_multiplier: float = 3.0,
        max_book_age_ms: int = 3000,
        max_adverse_imbalance: float = 0.80,
        wall_snap_max_step_frac: float = 0.35,
        min_wall_persistence_updates: int = 2,
        enable_wall_front_run: bool = True,
        tick_size: Decimal = Decimal("0.0001"),
    ) -> None:
        self.wall_multiplier = float(wall_multiplier)
        self.max_book_age_ms = int(max_book_age_ms)
        self.max_adverse_imbalance = float(max_adverse_imbalance)
        self.wall_snap_max_step_frac = float(wall_snap_max_step_frac)
        self.min_wall_persistence_updates = int(min_wall_persistence_updates)
        self.enable_wall_front_run = bool(enable_wall_front_run)
        self.tick_size = tick_size
        self._wall_streak: dict[tuple[str, float], int] = {}
        self._spoof_count: dict[tuple[str, float], int] = {}

    def analyze_orderbook_l15(
        self,
        bids: Sequence[tuple[float, float]],
        asks: Sequence[tuple[float, float]],
        *,
        ts_ms: int,
        now_ms: int | None = None,
        l2_source: Literal["LIVE_L2", "HISTORICAL_PROXY"] = "LIVE_L2",
    ) -> OrderbookAnalysis:
        """Analyze top 15 bids/asks for depth imbalance, persistent walls, and spoofing."""
        cur_now = int(ts_ms if now_ms is None else now_ms)
        age = max(0, cur_now - int(ts_ms))
        top_bids = sorted(((float(p), float(q)) for p, q in bids if float(q) > 0), key=lambda x: -x[0])[:15]
        top_asks = sorted(((float(p), float(q)) for p, q in asks if float(q) > 0), key=lambda x: x[0])[:15]

        if not top_bids or not top_asks:
            return OrderbookAnalysis(
                ts_ms=int(ts_ms),
                book_age_ms=age,
                best_bid=0.0,
                best_ask=0.0,
                mid_price=0.0,
                spread_bps=float("inf"),
                bid_depth_15=0.0,
                ask_depth_15=0.0,
                imbalance_15=0.0,
                largest_bid_wall=None,
                largest_ask_wall=None,
                l2_source=l2_source,
            )

        best_bid = top_bids[0][0]
        best_ask = top_asks[0][0]
        mid = 0.5 * (best_bid + best_ask)
        spread_bps = ((best_ask - best_bid) / mid * 10_000.0) if mid > 0 else float("inf")
        bid_depth = sum(q for _, q in top_bids)
        ask_depth = sum(q for _, q in top_asks)
        denom = bid_depth + ask_depth
        imbalance = ((bid_depth - ask_depth) / denom) if denom > 0 else 0.0

        all_qtys = [q for _, q in top_bids] + [q for _, q in top_asks]
        med_qty = float(statistics.median(all_qtys)) if all_qtys else 0.0

        present_keys: set[tuple[str, float]] = set()
        bid_wall = self._detect_side_wall("BID", top_bids, mid, med_qty, present_keys)
        ask_wall = self._detect_side_wall("ASK", top_asks, mid, med_qty, present_keys)

        # Spoof disappearance tracker: if a previously seen wall vanishes early, increment spoof counter
        for key in list(self._wall_streak.keys()):
            if key not in present_keys:
                prev_streak = self._wall_streak.pop(key)
                if prev_streak <= self.min_wall_persistence_updates:
                    self._spoof_count[key] = self._spoof_count.get(key, 0) + 1

        return OrderbookAnalysis(
            ts_ms=int(ts_ms),
            book_age_ms=age,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid,
            spread_bps=spread_bps,
            bid_depth_15=bid_depth,
            ask_depth_15=ask_depth,
            imbalance_15=imbalance,
            largest_bid_wall=bid_wall,
            largest_ask_wall=ask_wall,
            l2_source=l2_source,
        )

    def _detect_side_wall(
        self,
        side: Literal["BID", "ASK"],
        levels: list[tuple[float, float]],
        mid: float,
        med_qty: float,
        present_keys: set[tuple[str, float]],
    ) -> WallInfo | None:
        if med_qty <= 0.0 or not levels:
            return None
        best_p, best_q = max(levels, key=lambda x: x[1])
        mult = best_q / med_qty
        if mult < self.wall_multiplier:
            return None
        key = (side, round(best_p, 8))
        present_keys.add(key)
        streak = self._wall_streak.get(key, 0) + 1
        self._wall_streak[key] = streak
        spoofed = self._spoof_count.get(key, 0) >= 2
        dist_bps = abs(best_p - mid) / mid * 10_000.0 if mid > 0 else 0.0
        return WallInfo(
            side=side,
            price=best_p,
            qty=best_q,
            multiple_of_median=mult,
            distance_bps=dist_bps,
            persistence_updates=streak,
            spoof_suspected=spoofed,
        )

    def allow_grid_level(
        self,
        level_price: Decimal | float,
        side: str,
        analysis: OrderbookAnalysis,
        *,
        grid_step_abs: Decimal | float = Decimal("0"),
        requested_qty: Decimal | float = Decimal("0"),
        slot_notional_usd: Decimal | float = Decimal("300.0"),
        qty_step: Decimal = Decimal("1"),
    ) -> WallDecision:
        """Gate placement of a grid order using L15 analysis (never exceeds slot_notional_usd)."""
        px = Decimal(str(level_price))
        req_q = Decimal(str(requested_qty))
        # Hard invariant: Wall filter NEVER increases slot size above slot_notional_usd
        max_q_allowed = Decimal(str(slot_notional_usd)) / px if px > 0 else req_q
        safe_q = min(req_q, (max_q_allowed // qty_step) * qty_step) if req_q > 0 else req_q

        if analysis.l2_source == "HISTORICAL_PROXY":
            return WallDecision(True, px, safe_q, "HISTORICAL_PROXY_NEUTRAL")

        if analysis.book_age_ms > self.max_book_age_ms:
            return WallDecision(False, px, safe_q, f"STALE_ORDERBOOK({analysis.book_age_ms}ms>{self.max_book_age_ms}ms)")

        if analysis.mid_price <= 0.0:
            return WallDecision(False, px, safe_q, "EMPTY_ORDERBOOK")

        side_u = side.upper()
        if side_u == "LONG" and analysis.imbalance_15 < -self.max_adverse_imbalance:
            return WallDecision(False, px, safe_q, f"ADVERSE_ASK_IMBALANCE({analysis.imbalance_15:.2f})")
        if side_u == "SHORT" and analysis.imbalance_15 > self.max_adverse_imbalance:
            return WallDecision(False, px, safe_q, f"ADVERSE_BID_IMBALANCE({analysis.imbalance_15:.2f})")

        step_abs = float(grid_step_abs)
        max_snap = step_abs * self.wall_snap_max_step_frac
        adj_px = px
        snapped = False

        if side_u == "LONG" and analysis.largest_bid_wall is not None:
            w = analysis.largest_bid_wall
            if w.spoof_suspected:
                return WallDecision(False, px, safe_q, "SPOOF_BID_WALL_SUSPECTED")
            if w.persistence_updates >= self.min_wall_persistence_updates:
                # Never place buy order directly behind a large opposing sell wall right above it
                if analysis.largest_ask_wall is not None and analysis.largest_ask_wall.price <= float(px):
                    return WallDecision(False, px, safe_q, "BEHIND_OPPOSING_ASK_WALL")
                if self.enable_wall_front_run and step_abs > 0 and float(px) < w.price and (w.price - float(px)) <= max_snap:
                    cand = quantize_price_ceil(Decimal(str(w.price)) + self.tick_size, self.tick_size)
                    if float(cand) < analysis.best_ask:
                        adj_px = cand
                        snapped = True
        elif side_u == "SHORT" and analysis.largest_ask_wall is not None:
            w = analysis.largest_ask_wall
            if w.spoof_suspected:
                return WallDecision(False, px, safe_q, "SPOOF_ASK_WALL_SUSPECTED")
            if w.persistence_updates >= self.min_wall_persistence_updates:
                if analysis.largest_bid_wall is not None and analysis.largest_bid_wall.price >= float(px):
                    return WallDecision(False, px, safe_q, "BEHIND_OPPOSING_BID_WALL")
                if self.enable_wall_front_run and step_abs > 0 and float(px) > w.price and (float(px) - w.price) <= max_snap:
                    cand = quantize_price_floor(Decimal(str(w.price)) - self.tick_size, self.tick_size)
                    if float(cand) > analysis.best_bid:
                        adj_px = cand
                        snapped = True

        # Check opposing wall blocking entry directly behind massive wall
        if side_u == "LONG" and analysis.largest_ask_wall is not None and analysis.largest_ask_wall.price <= float(px):
            return WallDecision(False, px, safe_q, "BEHIND_OPPOSING_ASK_WALL")
        if side_u == "SHORT" and analysis.largest_bid_wall is not None and analysis.largest_bid_wall.price >= float(px):
            return WallDecision(False, px, safe_q, "BEHIND_OPPOSING_BID_WALL")

        return WallDecision(
            True,
            adj_px,
            safe_q,
            "FRONT_RUN_WALL" if snapped else "WALL_FILTER_OK",
            snapped_front_run=snapped,
        )


def build_historical_proxy_analysis(price: float, spread_bps: float, ts_ms: int) -> OrderbookAnalysis:
    """Explicit offline fallback analysis marking L2 data as HISTORICAL_PROXY."""
    half = price * (spread_bps / 20_000.0)
    return OrderbookAnalysis(
        ts_ms=int(ts_ms),
        book_age_ms=0,
        best_bid=price - half,
        best_ask=price + half,
        mid_price=price,
        spread_bps=float(spread_bps),
        bid_depth_15=0.0,
        ask_depth_15=0.0,
        imbalance_15=0.0,
        largest_bid_wall=None,
        largest_ask_wall=None,
        l2_source="HISTORICAL_PROXY",
    )
