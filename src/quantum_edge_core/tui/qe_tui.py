"""Observe feed health, market signals, positions and protection state."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import DEFAULT_SHM, PanelData, display, json_object, read_rows, snapshot


def build(args) -> list[PanelData]:
    shm = args.shm_dir
    session, session_age = snapshot(shm, "session_live")
    if not session:
        session = json_object(args.session_json)
    health, age = snapshot(shm, "hub_health")
    wake, _ = snapshot(shm, "wakeup_state")
    guard, guard_age = snapshot(shm, "positions_guard")
    venue = session.get("venue_id", "BINGX_VST" if session else None)
    status = health.get("status", "online" if health else "unavailable")
    if age is not None and age > 15:
        status = "stale"
    headers = [
        ("Environment", {"BINGX_VST": "VST_SANDBOX", "BINGX_MAINNET": "MAINNET"}.get(venue, venue)),
        ("REAL_TRADING", str(session.get("real_trading", False)).lower()),
        ("MarketDataHub", status), ("Feed age (s)", age),
        ("WS lag (ms)", health.get("ws_lag_ms")), ("Session age (s)", session_age),
        ("Runner", session.get("runner_mode", session.get("mode"))),
        ("Start equity", session.get("start_equity_vst")), ("End equity", session.get("end_equity_vst")),
        ("uPnL", session.get("unrealized_pnl_vst")),
    ]
    pairs = []
    for sym in ("BNBUSDT", "LINKUSDT", "SUIUSDT", "BTCUSDT"):
        market, market_age = snapshot(shm, "market_" + sym)
        state = dict((session.get("pairs") or {}).get(sym, {}))
        if sym == "BTCUSDT":
            state.update(session.get("market_leader") or {})
        state.update(market)
        trigger = (wake.get("last_triggers") or {}).get(sym)
        pairs.append((
            "BTC_LEADER" if sym == "BTCUSDT" else sym,
            state.get("last_price", state.get("price", state.get("px"))),
            state.get("spread_bps"), state.get("trend_1d"),
            state.get("trend_4h", state.get("trend")), state.get("hmm"),
            state.get("vol_zscore"), state.get("beta_to_btc"), state.get("ev_net_long"),
            state.get("ev_net_short"), ", ".join(trigger) if isinstance(trigger, list) else trigger,
            market_age,
        ))
    adv = session.get("external_advisory") or {}
    pairs.append(("CoinGecko", None, None, adv.get("macro_regime_tag"), None, None, None,
                  None, None, None, adv.get("status"), adv.get("age_sec")))
    positions = guard.get("positions", session.get("open_positions")) or []
    protection = []
    for p in positions if isinstance(positions, list) else []:
        if isinstance(p, dict):
            protection.append((p.get("symbol"), p.get("positionSide", p.get("side")),
                               p.get("contracts", p.get("qty")), p.get("markPrice", p.get("mark_price")),
                               p.get("p_liq", p.get("liquidationPrice", p.get("liquidation_price"))),
                               p.get("d_guard", p.get("adaptive_guard_pct"))))
    orders = read_rows(args.orders_db, "SELECT symbol,direction,state,reason FROM order_thesis_fsm ORDER BY symbol")
    order_rows = [tuple(row.values()) for row in orders or []]
    actions = guard.get("recent_actions", guard.get("actions", session.get("watcher_actions"))) or []
    return [
        ("Feed health", ("Metric", "Value"), headers),
        ("Pairs matrix", ("Pair", "Price", "Spread bps", "1d", "4h", "HMM", "Vol Z", "BTC β",
                          "EV L", "EV S", "Last trigger / status", "Age s"), pairs),
        ("Active positions", ("Symbol", "Side", "Qty", "Mark", "P_liq", "d_guard %"), protection),
        ("OrderThesisFSM", ("Symbol", "Side", "State", "Reason"), order_rows if orders is not None
         else [(None, None, "DB unavailable", None)]),
        ("5s protection", ("Snapshot age (s)", "Latest actions"),
         [(guard_age, ", ".join(map(str, actions[-5:])) or None)]),
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--shm-dir", type=Path, default=DEFAULT_SHM)
    parser.add_argument("--orders-db", type=Path, default=Path("runtime/lean_orders.sqlite3"))
    parser.add_argument("--session-json", type=Path)
    args = parser.parse_args(argv)
    return display(lambda: build(args), args.once, 2)


if __name__ == "__main__":
    raise SystemExit(main())
