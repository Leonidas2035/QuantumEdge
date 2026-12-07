"""Four-hour offline audit using canonical durable output shapes."""
import csv
import hashlib
import io
import json
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.build_4h_audit_pack import load_pack, main, detect_missed, forward_bars, utc


@pytest.fixture
def session_pack():
    root = Path('/dev/shm/quantumedge/audit_pack_tests')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        folder = Path(folder)
        start = 1_800_000_000
        events, replay = [], []
        events.append(dict(event='SESSION_START', ts_utc=utc(start)))
        for i in range(49):
            t = start + i*300
            did = 'd'+str(i)
            action = 'OPEN_LONG' if i==0 else 'HOLD'
            events.append(dict(event='CYCLE_COMPLETE',ts_utc=utc(t),cycle=dict(
                cycle=i,decision_id=did,snapshot_id='s'+str(i),action=action,
                symbol='BNBUSDT' if i==0 else None,hold_blocker_code='NEGATIVE_EV_NET')))
            contexts = {}
            for sym in ('BNBUSDT','LINKUSDT','SUIUSDT'):
                bars = []
                for j in range(max(0,i*5-60),i*5):
                    px = 100 + .015*j
                    bars.append(dict(ts=(start+j*60)*1000,open=px,high=px+.01,low=px-.01,close=px,volume=100))
                px = 100 + .015*i*5
                contexts[sym] = dict(market_snapshot=dict(last_price=px,bid=px-.01,ask=px+.01,spread_bps=2),
                    ohlcv_by_tf={'1m':bars},microstructure_and_liquidity=dict(orderflow=dict(cvd_or_delta=100,metrics={'imbalance_top10':.2})))
            replay.append(dict(schema='QE_REPLAY_BUNDLE_V1',recorded_utc=utc(t),snapshot_id='s'+str(i),contexts_by_symbol=contexts,
                market_leader={'chg_15m_bps':15,'chg_4h_bps':40}))
        events.append(dict(event='SESSION_END',ts_utc=utc(start+14400)))
        (folder/'events.jsonl').write_text('\n'.join(map(json.dumps,events)))
        (folder/'replay.jsonl').write_text('\n'.join(map(json.dumps,replay)))
        # Minimal columns from the canonical tables, plus a foreign XRP closure.
        with sqlite3.connect(folder/'usage.sqlite') as conn:
            conn.execute('CREATE TABLE decision_audits(decision_id TEXT,snapshot_id TEXT,ts_utc TEXT,decision_json TEXT)')
            conn.execute('CREATE TABLE usage_records(record_id TEXT,decision_id TEXT,ts_utc TEXT,iecu REAL,request_status TEXT)')
            d=dict(action='OPEN_LONG',symbol='BNBUSDT',order_type='LIMIT',entry_price=100.,sl_price=99.,tp_price=101.,
                invalidation_price=99.2,regime_read='Rising market',primary_edge='Positive edge',scenario_eval={'symbol':'BNBUSDT','direction':'LONG','best_ev_bps':10.})
            conn.execute('INSERT INTO decision_audits VALUES (?,?,?,?)',('d0','s0',utc(start),json.dumps(d)))
            conn.execute('INSERT INTO usage_records VALUES (?,?,?,?,?)',('u0','d0',utc(start),100.,'OK'))
            conn.execute('INSERT INTO usage_records VALUES (?,?,?,?,?)',('u1','d1',utc(start+300),None,'TIMEOUT'))
        with sqlite3.connect(folder/'orders.sqlite') as conn:
            conn.execute('CREATE TABLE orders(decision_id TEXT,symbol TEXT,action TEXT,status TEXT,created_at TEXT,updated_at TEXT,filled_qty REAL)')
            conn.execute('INSERT INTO orders VALUES (?,?,?,?,?,?,?)',('d0','BNBUSDT','OPEN_LONG','FILLED',utc(start),utc(start),1.))
            conn.execute('CREATE TABLE closed_trades(trade_id TEXT,decision_id TEXT,symbol TEXT,side TEXT,entry_price REAL,exit_price REAL,fees_vst REAL,realized_net_pnl_vst REAL,exit_reason TEXT,closed_at_utc TEXT)')
            for sym,pnl in [('BNBUSDT',12.),('XRPUSDT',999.)]:
                conn.execute('INSERT INTO closed_trades VALUES (?,?,?,?,?,?,?,?,?,?)',(sym,'d0',sym,'LONG',100.,101.,.1,pnl,'TP',utc(start+3600)))
        args = SimpleNamespace(model_label='Fixture',event_log=folder/'events.jsonl',replay_jsonl=folder/'replay.jsonl',
            ledger_db=folder/'usage.sqlite',orders_db=folder/'orders.sqlite',out_md=folder/'audit.md',out_png=folder/'audit.png')
        yield args


def test_four_hour_audit_cli_md_png_and_readonly_inputs(session_pack, capsys):
    args = session_pack
    inputs = [args.event_log,args.replay_jsonl,args.ledger_db,args.orders_db]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs]
    options = [v for key in vars(args) for v in ('--'+key.replace('_','-'),str(getattr(args,key)))]
    assert main(options)==0
    summary=json.loads(capsys.readouterr().out)
    assert summary['missed_opportunities']>0
    assert args.out_png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert args.out_png.stat().st_size>10000
    text=args.out_md.read_text()
    assert len(text.encode())<=45000
    assert 'SCOPED_REALIZED_PNL_VST=12.000000' in text
    assert 'Missed Opportunities' in text and 'ts_utc,px,hi,lo,spr_bps' in text
    assert 'XRPUSDT' not in text and 'Timeout/error requests: 1/0' in text
    assert 'IECU known: 100.000; unknown usage records: 1' in text
    stream=text.split('### BNBUSDT\n\n```csv\n')[1].split('```')[0]
    rows=list(csv.DictReader(io.StringIO(stream)))
    assert rows[1]['action']=='HOLD' and float(rows[1]['cvd'])==100
    assert float(rows[1]['fwd30m_up_bps'])>0
    assert rows[-1]['fwd30m_up_bps']=='NA'
    assert rows[0]['scen_L']=='10' and rows[0]['scen_S']=='NA'
    assert before==[hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs]


def test_missed_setup_detector_rejects_early_pullback_and_incomplete_horizons():
    now=1_800_000_000
    row=dict(time=now,px=100.,spr_bps=2.,action='HOLD',symbol='BNBUSDT')
    series={now+i*60:[now+i*60,100,100.7 if i>=5 else 100.1,99.9,100,1] for i in range(60)}
    found=detect_missed(row,series)
    assert len(found)==1 and found[0]['side']=='LONG' and found[0]['pullback']==pytest.approx(10)
    assert found[0]['hit_time']==now+6*60
    series[now+120][3]=99.6
    assert detect_missed(row,series)==[]
    series.pop(now+120)
    assert forward_bars(series,now,30) is None and detect_missed(row,series)==[]
    assert detect_missed(dict(row,action='UNKNOWN'),series)==[]


def test_audit_rejects_output_input_collision(session_pack):
    a=session_pack
    with pytest.raises(SystemExit):
        main(['--model-label','m','--event-log',str(a.event_log),'--replay-jsonl',str(a.replay_jsonl),
              '--ledger-db',str(a.ledger_db),'--orders-db',str(a.orders_db),
              '--out-md',str(a.event_log),'--out-png',str(a.out_png)])


def test_large_audit_limit_is_configurable_without_losing_decisions(session_pack):
    from tools.build_4h_audit_pack import load_pack,markdown
    pack=load_pack(session_pack)
    template=pack['decisions'][0]
    pack['decisions']=[dict(template,decision_id=f'unique-{i}',primary_edge='x'*90) for i in range(700)]
    text=markdown(pack,'Large',session_pack.out_png,max_md_bytes=0)
    assert len(text.encode())>45000
    assert 'unique-0' in text and 'unique-699' in text
    with pytest.raises(ValueError,match='configured byte limit'):
        markdown(pack,'Large',session_pack.out_png,max_md_bytes=100)
