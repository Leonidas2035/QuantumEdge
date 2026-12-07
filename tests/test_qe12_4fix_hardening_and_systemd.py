"""Offline shutdown races, stable prompt layers, debounce, and rootless supervision."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import threading
from types import SimpleNamespace

import pytest

from quantum_edge_core.orchestrator.event_wakeup import admit_wakeup
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
from quantum_edge_core.ops.sd_notify import sd_notify, SystemdWatchdogHeartbeat
from quantum_edge_core.execution import bingx_vst_adapter as adapter
from quantum_edge_core.execution.position_protection import PositionProtectionWatcher
from tests.test_phase3_orchestrator import _make_4pair_bundle
from tools import run_vst_session as runner

ROOT = Path(__file__).resolve().parents[1]


def test_static_prefix_ten_hours_and_dynamic_liquidity(tmp_path):
    store = ThesisMemoryStore(tmp_path / 'theses.db')
    asm = PrefixContextAssembler(thesis_store=store)
    p0_hashes, p1_by_bucket = set(), {}
    for hour in range(10):
        bundle = _make_4pair_bundle()
        bundle.snapshot_id = f'snap-{hour}'
        bundle.vst_status['balance_vst'] = {'free': 1000 + hour}
        bundle.vst_status['open_positions'] = [{'symbol': 'BTCUSDT', 'contracts': hour}]
        for ctx in bundle.contexts_by_symbol.values():
            ctx['ohlcv_by_tf'] = {'4h': [[(1_800_000_000 - 14400 * (25-i)) * 1000,
                100+hour+i, 102+hour+i, 99+hour+i, 101+hour+i, 10] for i in range(24)]}
            ctx['microstructure_and_liquidity'] = {'liqmap': {'status': 'OK', 'nearest_long_liq': {'price': 123 + hour}}}
        prompt = asm.assemble_stage1(bundle=bundle, trigger_summary=str(hour), current_seq=hour,
                                     regime_signature=str(hour), now_ts=1_800_000_000 + hour * 3600)
        p0_hashes.add(prompt.p0_prefix_hash)
        bucket = int((1_800_000_000 + hour * 3600) // 14400)
        p1_by_bucket.setdefault(bucket, set()).add(prompt.p1_context_hash)
        assert 'MACRO_LIQ|' in prompt.p2_dynamic
        assert f'"price":{123 + hour}' in prompt.p2_dynamic
        assert 'MACRO_LIQ|schema=near_L,near_S,strong|values=P2' in prompt.p1_slow
        assert f'"price":{123 + hour}' not in prompt.p1_slow and 'THESIS_MEMORY' not in prompt.p1_slow
        assert prompt.prefix_hash == hashlib.sha256((prompt.p0_static + '\n' + prompt.p1_slow).encode()).hexdigest()[:16]
    assert len(p0_hashes) == 1
    assert all(len(hashes) == 1 for hashes in p1_by_bucket.values())
    assert len(set.union(*p1_by_bucket.values())) == 3
    store.close()


def test_shutdown_drains_writer_and_retries_conditional_orphan(monkeypatch):
    admitted, release, stopping = threading.Event(), threading.Event(), threading.Event()
    state = {'positions': [], 'orders': [], 'cancels': 0}

    def execute(decision, **kwargs):
        if decision == 'watcher':
            admitted.set()
            assert release.wait(3)
            state['positions'].append(dict(symbol='SUIUSDT', positionSide='LONG', contracts=1,
                                           mark_price=1, entry_price=1))
        else:
            assert decision.action == 'CLOSE_LONG' and kwargs['protective_close']
            state['positions'].clear()
            state['orders'] = [dict(symbol='SUIUSDT', id='conditional', type='STOP_MARKET', amount=1, price=1)]
    executor = SimpleNamespace(execute=execute)
    cleanup_execute, drain = runner.install_submission_barrier(executor, stopping)

    def cancel(client, sym, *, entry_only):
        assert entry_only is False
        state['cancels'] += 1
        if state['cancels'] >= 3:
            state['orders'].clear()
        return {'cancelled_count': 0}

    def status(*a, **kw):
        return dict(open_positions=list(state['positions']), open_orders=list(state['orders']), balance_vst={'total': 1000})
    monkeypatch.setattr(runner, 'cancel_vst_open_orders', cancel)
    monkeypatch.setattr(runner, 'fetch_vst_status', status)

    async def run():
        task = asyncio.create_task(asyncio.to_thread(executor.execute, 'watcher'))
        assert await asyncio.to_thread(admitted.wait, 2)
        stopping.set()
        draining = asyncio.create_task(asyncio.to_thread(drain))
        await asyncio.sleep(.01)
        assert not draining.done()
        release.set()
        await task
        await draining
        with pytest.raises(RuntimeError, match='SESSION_SHUTTING_DOWN'):
            executor.execute('watcher')
        result = await runner.verify_exit_flat(None, ['SUIUSDT'], cleanup_execute, retry_delay_sec=0)
        assert result['exit_flat_verified'] and result['attempts'] == 2 and result['retries'] == 1
        assert result['open_orders_locked_margin_vst'] == 0
        assert not state['positions'] and not state['orders']
    asyncio.run(run())


def test_debounce_same_bar_and_emergencies():
    state = {}
    assert admit_wakeup('SUIUSDT:CVD_Z(3.00)', state, now=0)
    assert not admit_wakeup('BNBUSDT:HAWKES_BURST(4.0x)', state, now=179)
    assert admit_wakeup('BNBUSDT:HAWKES_BURST(4.0x)', state, now=180)
    assert not admit_wakeup('SUIUSDT:CVD_Z(8.00)', state, now=361)
    assert admit_wakeup('SUIUSDT:EMERGENCY_LIQ_PROXIMITY', state, now=362)
    assert admit_wakeup('SUIUSDT:LOCK_DEEP_DRAWDOWN', state, now=363)
    ordinary = {}
    assert sum(admit_wakeup(f'SUIUSDT:TICK_{t}', ordinary, now=t) for t in range(3600)) == 20


def test_flat_polling_and_cross_status_cache(monkeypatch):
    calls = []
    client = SimpleNamespace(fetch_balance=lambda: calls.append('balance') or {'VST': {'total': 1000}})
    monkeypatch.setattr(adapter, '_fetch_raw_positions_and_orders', lambda *a, **kw: calls.append('positions/orders') or dict(
        open_positions_count=0, open_positions_symbols=[], open_positions=[], open_orders_count=0,
        open_orders_symbols=[], open_orders=[], provider_gets=2))
    adapter.fetch_vst_status(client, fallback_symbols=['SUIUSDT'], cache_ttl_sec=3)
    adapter.fetch_vst_status(client, fallback_symbols=['SUIUSDT'], cache_ttl_sec=3)
    assert calls == ['balance', 'positions/orders']
    adapter.invalidate_vst_status_cache(client)
    adapter.fetch_vst_status(client, fallback_symbols=['SUIUSDT'], cache_ttl_sec=3)
    assert len(calls) == 4
    watcher = PositionProtectionWatcher(client, SimpleNamespace(), allowed_symbols=['SUIUSDT'], dry_run=True,
                                        interval_sec=5, idle_interval_sec=20)
    empty = dict(open_positions=[], open_orders=[])
    asyncio.run(watcher.check_once(empty))
    idle_calls = 3600 / watcher.next_sleep_sec
    # An outstanding entry order must retain the 5s cadence even with no position.
    order = dict(id='limit', symbol='SUIUSDT', type='LIMIT', reduceOnly=False, side='buy',
                 positionSide='LONG', amount=1, price=1)
    asyncio.run(watcher.check_once(dict(open_positions=[], open_orders=[order])))
    assert 3600 / watcher.next_sleep_sec >= 4 * idle_calls


def test_notify_real_unix_socket_and_unit_flags(tmp_path, monkeypatch):
    sock_path = str(tmp_path / 'notify.sock')
    monkeypatch.setenv('NOTIFY_SOCKET', sock_path)
    monkeypatch.setenv('WATCHDOG_USEC', '90000000')
    monkeypatch.setenv('WATCHDOG_PID', str(os.getpid()))
    assert SystemdWatchdogHeartbeat().interval_sec == 20
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.bind(sock_path)
        sock.settimeout(1)
        for value in ('READY=1', 'WATCHDOG=1', 'STOPPING=1'):
            assert sd_notify(value)
            assert sock.recv(128).decode() == value
    assert not sd_notify('WATCHDOG=1')
    unit = (ROOT / 'deploy/systemd/user/qe-vst-soak.service').read_text()
    for value in ('REAL_TRADING=false', 'QE_VENUE_ID=BINGX_VST', 'Type=notify', 'WatchdogSec=90s',
                  'TimeoutStopSec=45s', 'KillSignal=SIGTERM', '--close-on-exit', 'NotifyAccess=main'):
        assert value in unit
    for name in ('qe-local-llm', 'qe-market-hub'):
        text = (ROOT / f'deploy/systemd/user/{name}.service').read_text()
        assert 'Restart=on-failure' in text and 'RestartSec=5s' in text
        assert '\nUser=' not in text
    command = unit.split('ExecStart=', 1)[1].split('\n#', 1)[0].replace('\\\n', ' ')
    args = runner.build_parser().parse_args(shlex.split(command)[4:])
    assert args.live_vst and args.close_on_exit and args.protection_idle_interval_sec == 20


def test_real_sigterm_offline_session(tmp_path, monkeypatch):
    monkeypatch.setenv('REAL_TRADING', 'false')
    args = runner.build_parser().parse_args(['--dry-run', '--transport', 'mock', '--duration-minutes', '10',
        '--cycle-interval-sec', '180', '--ledger-db', str(tmp_path/'usage.db'), '--order-ledger-db', str(tmp_path/'orders.db'),
        '--thesis-db', str(tmp_path/'theses.db'), '--journal-path', str(tmp_path/'journal.jsonl'),
        '--session-summary-ram', str(tmp_path/'summary.json'), '--latest-session-ram', str(tmp_path/'latest.json')])
    async def run():
        loop = asyncio.get_running_loop()
        original = signal.getsignal(signal.SIGTERM)
        def terminate_when_ready():
            if signal.getsignal(signal.SIGTERM) is original:
                loop.call_later(.01, terminate_when_ready)
            else:
                signal.raise_signal(signal.SIGTERM)
        loop.call_later(.05, terminate_when_ready)
        result = await asyncio.wait_for(runner.run_persistent_session(args), 15)
        assert result['session_status'] == 'STOPPED_BY_SIGNAL'
        assert signal.getsignal(signal.SIGTERM) is original
    asyncio.run(run())


def test_incomplete_order_inventory_never_reports_flat(monkeypatch):
    monkeypatch.setattr(runner, 'fetch_vst_status', lambda *a, **kw: dict(
        status_complete=False, open_positions=[], open_orders=[]))
    monkeypatch.setattr(runner, 'cancel_vst_open_orders', lambda *a, **kw: {'cancelled_count': 0})
    result = asyncio.run(runner.verify_exit_flat(None, ['SUIUSDT'], lambda *a, **kw: None, retry_delay_sec=0))
    assert not result['exit_flat_verified'] and result['attempts'] == 3
    assert len(result['errors']) == 3
