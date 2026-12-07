#!/usr/bin/env python3
"""Build an offline session audit from durable events, replay and read-only SQLite."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

SYMBOLS = ('BNBUSDT', 'LINKUSDT', 'SUIUSDT')
MAX_MD_BYTES = 250_000


def epoch(value):
    if isinstance(value, (int, float)):
        return float(value) / 1000 if value > 1e11 else float(value)
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).timestamp()
    except ValueError:
        return None


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace('+00:00', 'Z')


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def fmt(value):
    val = number(value)
    return 'NA' if val is None else f'{val:.8g}'


def obj(value):
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value or '{}')
    except (ValueError, TypeError):
        return {}


def jsonl(path, warnings):
    rows = []
    with Path(path).open(encoding='utf-8') as handle:
        for i, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                warnings.append(f'{Path(path).name} line {i} malformed, excluded')
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def table(path, name, warnings):
    # as_uri quotes spaces, # and ? in filenames. No migrations or database writers.
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA query_only=ON')
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
            warnings.append(f'{Path(path).name}: missing {name}')
            return []
        return [dict(row) for row in conn.execute(f'SELECT * FROM {name}')]


def bar_values(bar):
    if isinstance(bar, dict):
        values = [bar.get('ts', bar.get('timestamp')), bar.get('open'), bar.get('high'),
                  bar.get('low'), bar.get('close'), bar.get('volume', 0)]
    else:
        values = list(bar[:6])
    if len(values) < 6:
        return None
    ts = epoch(values[0])
    nums = [number(v) for v in values[1:]]
    if ts is None or any(v is None for v in nums) or min(nums[:4]) <= 0:
        return None
    return [ts, *nums]


def profile(ctx, now):
    from quantum_edge_core.execution.market_context_serializer import MarketContextSerializer
    bars = [v for bar in (ctx.get('ohlcv_by_tf') or {}).get('15m', [])
            if (v := bar_values(bar)) is not None and v[0] + 900 <= now]
    if len(bars) < 15:
        return {}
    # Canonical serializer expects millisecond OHLCV timestamps.
    return MarketContextSerializer().build_structural_profile('15m', [[v[0]*1000, *v[1:]] for v in bars])


def forward_bars(series, now, minutes):
    """Return a complete contiguous horizon of closed 1m bars, or None."""
    first = math.ceil(now / 60) * 60
    last = math.floor((now + minutes*60) / 60) * 60
    expected = list(range(int(first), int(last), 60))
    if not expected or any(t not in series for t in expected):
        return None
    return [series[t] for t in expected]


def excursions(bars, px):
    if not bars or not px:
        return None, None
    return (max(0., (max(b[2] for b in bars)/px-1)*10000),
            max(0., (1-min(b[3] for b in bars)/px)*10000))


def detect_missed(row, series):
    if row['action'] != 'HOLD' or row['spr_bps'] is None or not row['px']:
        return []
    # A full 30-minute prefix is needed. Extend to 60 minutes where recorded.
    bars = forward_bars(series, row['time'], 30)
    if bars is None:
        return []
    next_ts = int(bars[-1][0] + 60)
    while next_ts + 60 <= row['time'] + 3600 and next_ts in series:
        bars.append(series[next_ts])
        next_ts += 60
    threshold = max(60., 2.2*row['spr_bps'])
    found = []
    for side in ('LONG', 'SHORT'):
        adverse = 0.
        for b in bars:
            up, down = excursions([b], row['px'])
            adverse = max(adverse, down if side == 'LONG' else up)
            movement = up if side == 'LONG' else down
            if movement >= threshold:
                if adverse <= 30.:
                    found.append(dict(row, side=side, move=movement, pullback=adverse,
                                      hit_time=b[0]+60, threshold=threshold))
                break
    return found


def load_pack(args):
    warnings = []
    events = jsonl(args.event_log, warnings)
    replay = jsonl(args.replay_jsonl, warnings)
    times = [t for e in events if (t := epoch(e.get('ts_utc'))) is not None]
    if not times:
        raise ValueError('event log needs full UTC timestamps to define the session')
    start, end = min(times), max(times)
    cycles = [dict(e['cycle'], _time=epoch(e['ts_utc'])) for e in events
              if e.get('event') == 'CYCLE_COMPLETE' and isinstance(e.get('cycle'), dict)]
    audits = table(args.ledger_db, 'decision_audits', warnings)
    usage = table(args.ledger_db, 'usage_records', warnings)
    orders = table(args.orders_db, 'orders', warnings)
    closed = table(args.orders_db, 'closed_trades', warnings)
    audit_by_id = {a['decision_id']: a for a in audits}
    cycle_by_snapshot = {c['snapshot_id']: c for c in cycles if c.get('snapshot_id')}
    scoped_audits = [a for a in audits if (t := epoch(a.get('ts_utc'))) is not None and start <= t <= end]
    for a in scoped_audits:
        if a.get('snapshot_id') and a['snapshot_id'] not in cycle_by_snapshot:
            cycle_by_snapshot[a['snapshot_id']] = dict(obj(a.get('decision_json')),
                decision_id=a['decision_id'], _time=epoch(a['ts_utc']))
    decisions = {}
    for c in [*cycles, *scoped_audits]:
        did = c.get('decision_id')
        audit = audit_by_id.get(did, {})
        d = {**c, **obj(audit.get('decision_json'))}
        d['_time'] = c.get('_time', epoch(c.get('ts_utc')))
        if d.get('symbol') in SYMBOLS and d.get('action', '').startswith(('OPEN_', 'CLOSE_')):
            decisions[did or str(d['_time'])] = d
    closed = [r for r in closed if r.get('symbol') in SYMBOLS and
              (t := epoch(r.get('closed_at_utc'))) is not None and start <= t <= end]
    usage = [r for r in usage if (t := epoch(r.get('ts_utc'))) is not None and start <= t <= end]
    orders = [r for r in orders if r.get('symbol') in SYMBOLS and
              (t := epoch(r.get('created_at'))) is not None and start <= t <= end]
    points = {s: {} for s in SYMBOLS}
    bars = {s: {} for s in SYMBOLS}
    for record in replay:
        now = epoch(record.get('recorded_utc'))
        if now is None:
            warnings.append('replay row without recorded_utc excluded')
            continue
        for sym in SYMBOLS:
            ctx = (record.get('contexts_by_symbol') or {}).get(sym)
            if not isinstance(ctx, dict):
                continue
            for raw in (ctx.get('ohlcv_by_tf') or {}).get('1m', []):
                b = bar_values(raw)
                if b and b[0] + 60 <= now and start <= b[0] < end:
                    bars[sym][int(b[0])] = b
            if not start <= now <= end:
                continue
            market = ctx.get('market_snapshot') or {}
            px = number(market.get('last_price', market.get('last')))
            if not px or px <= 0:
                continue
            c = cycle_by_snapshot.get(record.get('snapshot_id'), {})
            audit = audit_by_id.get(c.get('decision_id'), {})
            d = {**c, **obj(audit.get('decision_json'))}
            action = d.get('action', 'UNKNOWN')
            if d.get('symbol') and d['symbol'] != sym and action != 'HOLD':
                action = 'OTHER_PAIR'
            flow = (ctx.get('microstructure_and_liquidity') or {}).get('orderflow') or {}
            metrics = flow.get('metrics') or {}
            indicators = profile(ctx, now)
            scenario = d.get('scenario_eval') or {}
            scenario = scenario if scenario.get('symbol') == sym else {}
            leader = record.get('market_leader') or {}
            current = [b for raw in (ctx.get('ohlcv_by_tf') or {}).get('1m', [])
                       if (b := bar_values(raw)) is not None and b[0] <= now < b[0]+60]
            hi = current[-1][2] if current else None
            lo = current[-1][3] if current else None
            if market.get('spread_bps') is None:
                bid, ask = number(market.get('bid')), number(market.get('ask'))
                spread = (ask-bid)/((ask+bid)/2)*10000 if bid and ask else None
            else:
                spread = number(market['spread_bps'])
            row = dict(time=now, symbol=sym, px=px, hi=hi, lo=lo, spr_bps=spread,
                rsi15=indicators.get('rsi14'), adx15=indicators.get('adx14'), di15=indicators.get('di_diff'),
                imb10=flow.get('imbalance_top10', metrics.get('imbalance_top10')),
                cvd=flow.get('cvd_or_delta', metrics.get('cvd')), action=action,
                blocker=d.get('hold_blocker_code', d.get('validator_reason', 'NA')),
                scen_L=scenario.get('best_ev_bps') if scenario.get('direction') == 'LONG' else None,
                scen_S=scenario.get('best_ev_bps') if scenario.get('direction') == 'SHORT' else None,
                btc15=leader.get('chg_15m_bps'), btc4h=leader.get('chg_4h_bps'))
            points[sym][now] = row
    points = {s: sorted(v.values(), key=lambda p: p['time']) for s, v in points.items()}
    missed = []
    for sym in SYMBOLS:
        for row in points[sym]:
            up, down = excursions(forward_bars(bars[sym], row['time'], 30), row['px'])
            row['fwd30m_up_bps'], row['fwd30m_dn_bps'] = up, down
            missed.extend(detect_missed(row, bars[sym]))
    if not any(points.values()):
        warnings.append('no matching replay quotes within event-log period')
    warnings.append('NA means unavailable. Replay omits all-pair forecast/scenario objects; only saved decision EV is reported.')
    return dict(start=start, end=end, cycles=cycles, events=events, decisions=list(decisions.values()),
                usage=usage, orders=orders, closed=closed, points=points, missed=missed, warnings=warnings)


def cell(value, limit=100):
    return str(value if value is not None else 'NA').replace('|', '/').replace('\n', ' ')[:limit]


def markdown(pack, label, png, text_limit=100, max_md_bytes=MAX_MD_BYTES):
    scoped_pnl = ('NA' if any('missing closed_trades' in w for w in pack['warnings']) else
                  f"{sum(r['realized_net_pnl_vst'] for r in pack['closed']):.6f}")
    lines = ['# Four-hour independent audit pack', '', f'Model: {cell(label)}',
             f"UTC period: {utc(pack['start'])} to {utc(pack['end'])}",
             f"Cycles completed: {len(pack['cycles'])}; cycle errors: {sum(e.get('event') == 'CYCLE_ERROR' for e in pack['events'])}",
             f"IECU known: {sum(r['iecu'] for r in pack['usage'] if r.get('iecu') is not None):.3f}; unknown usage records: {sum(r.get('iecu') is None for r in pack['usage'])}",
             f"Timeout/error requests: {sum(r.get('request_status') == 'TIMEOUT' for r in pack['usage'])}/{sum(r.get('request_status') == 'ERROR' for r in pack['usage'])}",
             f"SCOPED_REALIZED_PNL_VST={scoped_pnl}",
             f"Closed trades: {len(pack['closed'])}; wins/losses: {sum(r['realized_net_pnl_vst'] > 0 for r in pack['closed'])}/{sum(r['realized_net_pnl_vst'] < 0 for r in pack['closed'])}",
             f"Recorded FILLED entry orders: {sum(r.get('status') == 'FILLED' and r.get('action','').startswith('OPEN_') for r in pack['orders'])}",
             f'Chart: {cell(Path(png).name)}', '', '## Trading decisions and closed trades', '',
             '| UTC | Kind/ID | Pair/action | Entry/SL/TP/invalidation | Exit | Fees | Net VST | Exit reason | Regime / edge |',
             '|---|---|---|---|---:|---:|---:|---|---|']
    decision_map = {d.get('decision_id'): d for d in pack['decisions']}
    routine = []
    def flush_routine():
        if routine:
            ids = ', '.join(f"{utc(d['_time'])}/{cell(d.get('decision_id'),50)}" for d in routine)
            lines.append(f"| {utc(routine[0]['_time'])} | STAGE1_FAST_HOLD x{len(routine)} | {cell(routine[0].get('symbol'))}/HOLD | {ids} | NA | NA | NA | NA | identical routine HOLD |")
            routine.clear()
    for d in sorted(pack['decisions'], key=lambda d: d['_time'] or 0):
        routine_hold = d.get('action') == 'HOLD' and d.get('blocker') == 'STAGE1_FAST_HOLD' and not d.get('error')
        if routine_hold:
            if routine and d.get('symbol') != routine[-1].get('symbol'):
                flush_routine()
            routine.append(d)
            continue
        flush_routine()
        levels = '/'.join(fmt(d.get(k)) for k in ('entry_price','sl_price','tp_price','invalidation_price'))
        lines.append(f"| {utc(d['_time'])} | decision/{cell(d.get('decision_id'),50)} | {cell(d.get('symbol'))}/{cell(d.get('action'))} | {levels} | NA | NA | NA | NA | {cell(d.get('regime_read'), text_limit)} / {cell(d.get('primary_edge'), text_limit)} |")
    flush_routine()
    for trade in pack['closed']:
        d = decision_map.get(trade.get('decision_id'), {})
        levels = '/'.join(fmt(v) for v in (trade.get('entry_price'), d.get('sl_price'), d.get('tp_price'), d.get('invalidation_price')))
        lines.append(f"| {cell(trade.get('closed_at_utc'))} | closed/{cell(trade.get('trade_id'),50)} | {trade['symbol']}/{cell(trade.get('side'))} | {levels} | {fmt(trade.get('exit_price'))} | {fmt(trade.get('fees_vst'))} | {fmt(trade.get('realized_net_pnl_vst'))} | {cell(trade.get('exit_reason'))} | {cell(d.get('regime_read'), text_limit)} / {cell(d.get('primary_edge'), text_limit)} |")
    lines += ['', '## Missed Opportunities (ex-post, 0 LLM tokens)', '',
              'Target >= max(60, 2.2*spread) bps within 30–60m; adverse excursion before first target touch <=30 bps. Target-bar adverse extremes are included conservatively. Every qualifying HOLD observation is listed, including overlapping horizons. Missing bars cannot qualify.', '',
              '| UTC | Pair/side | Move bps | Initial pullback bps | Target reached UTC |',
              '|---|---|---:|---:|---|']
    for m in pack['missed']:
        lines.append(f"| {utc(m['time'])} | {m['symbol']}/{m['side']} | {m['move']:.2f} | {m['pullback']:.2f} | {utc(m['hit_time'])} |")
    lines += ['', '## Market CSV', '', 'One observed snapshot per 5m bucket. Forward values require continuous closed 1m bars through the full 30m horizon and exclude any pre-T0 bar. hi/lo are observed current 1m extrema, or NA if unavailable. BTC columns are leader changes in bps. Tail/incomplete horizons are NA.', '']
    fields = ['ts_utc','px','hi','lo','spr_bps','rsi15','adx15','di15','imb10','cvd','scen_L','scen_S','action','blocker','fwd30m_up_bps','fwd30m_dn_bps','BTC_15m','BTC_4h']
    streams = {}
    for sym in SYMBOLS:
        buckets = {int(r['time']//300): r for r in pack['points'][sym]}
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(fields)
        for row in buckets.values():
            vals = [utc(row['time']), *[fmt(row.get(k)) for k in fields[1:12]], cell(row['action'],24), cell(row['blocker'],50),
                    fmt(row['fwd30m_up_bps']), fmt(row['fwd30m_dn_bps']), fmt(row['btc15']), fmt(row['btc4h'])]
            writer.writerow(vals)
        streams[sym] = stream.getvalue()
        lines += [f'### {sym}', '', '```csv', streams[sym].rstrip(), '```', '']
    lines += ['## Data limitations', '', *['- '+cell(w,300) for w in sorted(set(pack['warnings']))], '']
    result = '\n'.join(lines)
    if max_md_bytes and len(result.encode('utf-8')) > max_md_bytes:
        if text_limit:
            return markdown(pack, label, png, 40 if text_limit > 40 else 0, max_md_bytes)
        raise ValueError('Audit exceeds configured byte limit. Use session-specific inputs or a shorter period; no decisions were silently dropped.')
    return result


def plot(pack, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    dt = lambda t: datetime.fromtimestamp(t, timezone.utc)
    try:
        for sym, ax in zip(SYMBOLS, axes):
            rows = pack['points'][sym]
            ax.plot([dt(r['time']) for r in rows], [r['px'] for r in rows], label='Replay price', linewidth=1)
            ax.fill_between([dt(r['time']) for r in rows], [r['lo'] if r['lo'] is not None else math.nan for r in rows], [r['hi'] if r['hi'] is not None else math.nan for r in rows], alpha=.2, label='Observed high/low')
            decision_map = {d.get('decision_id'): d for d in pack['decisions']}
            entries = {}
            for trade in pack['closed']:
                if trade['symbol'] == sym:
                    decision = decision_map.get(trade.get('decision_id'), {})
                    opened = epoch(trade.get('opened_at_utc')) or decision.get('_time')
                    if opened and trade.get('entry_price'):
                        entries[trade.get('entry_order_id') or trade.get('decision_id')] = (
                            opened, trade['entry_price'], trade.get('side'))
            for order in pack['orders']:
                if order['symbol'] == sym and order.get('status') == 'FILLED' and order.get('action','').startswith('OPEN_'):
                    decision = decision_map.get(order.get('decision_id'), {})
                    price = order.get('avg_price') or decision.get('entry_price')
                    if price:
                        entries[order.get('exchange_order_id') or order.get('decision_id')] = (
                            epoch(order['created_at']), price, order['action'].removeprefix('OPEN_'))
            for side, marker, color in [('LONG','^','green'), ('SHORT','v','red')]:
                side_entries = [e for e in entries.values() if e[2] == side]
                ax.scatter([dt(e[0]) for e in side_entries], [e[1] for e in side_entries], marker=marker, color=color, label=side+' filled', zorder=4)
            for reason, marker, color in [('TP','o','green'), ('SL','X','red'), ('OTHER','s','gray')]:
                trades = []
                for trade in pack['closed']:
                    exit_reason = str(trade.get('exit_reason') or '').upper()
                    category = 'TP' if ('TP' in exit_reason or 'PROFIT' in exit_reason) else 'SL' if ('SL' in exit_reason or 'STOP' in exit_reason) else 'OTHER'
                    if trade['symbol'] == sym and category == reason and trade.get('exit_price') is not None:
                        trades.append(trade)
                ax.scatter([dt(epoch(r['closed_at_utc'])) for r in trades], [r['exit_price'] for r in trades], marker=marker, color=color, label=reason+' exit', zorder=5)
            unfilled = [o for o in pack['orders'] if o['symbol']==sym and o.get('status') in ('CANCELED','CANCELLED','EXPIRED')]
            dmap = {d.get('decision_id'):d for d in pack['decisions']}
            limits = [(o,dmap.get(o.get('decision_id'),{})) for o in unfilled]
            limits = [(o,d) for o,d in limits if d.get('order_type')=='LIMIT' and d.get('entry_price') and not o.get('filled_qty')]
            ax.scatter([dt(epoch(o['updated_at'])) for o,d in limits], [d['entry_price'] for o,d in limits], marker='x', color='purple', label='Unfilled LIMIT', zorder=6)
            missed = [m for m in pack['missed'] if m['symbol']==sym]
            ax.scatter([dt(m['time']) for m in missed], [m['px'] for m in missed], marker='*', s=110, color='gold', edgecolors='black', label='Missed ex-post', zorder=7)
            ax.set_xlim(dt(pack['start']), dt(pack['end']))
            ax.set_ylabel(sym)
            ax.grid(alpha=.2)
            ax.legend(loc='best', fontsize=7, ncol=3)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=timezone.utc))
        axes[-1].set_xlabel('UTC')
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=130)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(buf.getvalue())
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('model-label','event-log','replay-jsonl','ledger-db','orders-db','out-md','out-png'):
        parser.add_argument('--'+flag, required=True, type=str if flag=='model-label' else Path)
    parser.add_argument('--max-md-bytes', type=int, default=MAX_MD_BYTES)
    parser.add_argument('--sync-gdrive', action='store_true')
    args = parser.parse_args(argv)
    inputs = [args.event_log, args.replay_jsonl, args.ledger_db, args.orders_db]
    outputs = [args.out_md, args.out_png]
    if len({p.resolve() for p in outputs}) != 2 or any(p.resolve() in {q.resolve() for q in inputs} for p in outputs):
        parser.error('output paths must differ from each other and all input paths')
    try:
        pack = load_pack(args)
        md = markdown(pack, args.model_label, args.out_png, max_md_bytes=args.max_md_bytes)
        plot(pack, args.out_png)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding='utf-8')
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    sync = {}
    if args.sync_gdrive:
        script = Path(__file__).resolve().parent/'sync_report_to_gdrive.sh'
        for file in outputs:
            result = subprocess.run(['bash', str(script), str(file)], capture_output=True, text=True)
            sync[str(file)] = dict(returncode=result.returncode, output=result.stdout.strip(), error=result.stderr.strip())
    print(json.dumps(dict(markdown=str(args.out_md), png=str(args.out_png), md_bytes=len(md.encode()),
                         missed_opportunities=len(pack['missed']), warnings=pack['warnings'], sync=sync)))
    return 1 if any(r['returncode'] for r in sync.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
