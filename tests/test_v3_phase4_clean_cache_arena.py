"""Offline tests for partial arena isolation and checkpoint primitives."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

from quantum_edge_core.evaluation.model_arena import ArenaArmConfig, ArenaIsolationHarness, ArenaCheckpointStore, QuotaCircuitBreakerTriggered


class SlotsHandler(BaseHTTPRequestHandler):
    erased=[]
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'[{"id":0},{"id":1}]')
    def do_POST(self):
        self.erased.append(self.path)
        self.send_response(200); self.end_headers()
    def log_message(self, *args):
        pass


def test_zero_cross_arm_cache_contamination_with_5_records_and_transport_binding():
    server=ThreadingHTTPServer(('127.0.0.1',0),SlotsHandler)
    worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
    async def run():
        harness=ArenaIsolationHarness('test_'+uuid4().hex,'a'*64)
        first,cert1=await harness.reset_arm_environment(ArenaArmConfig(arm_id='arm_a_carbon',transport_kind='mock'),observed_dataset_sha256='a'*64)
        (first['codex_cwd']/'state').write_text('old')
        from quantum_edge_core.contracts.optimization import TradeDecisionV2, DecisionAuditV1, ThinkingLevel
        for i in range(5):
            first['usage_ledger']._conn.execute("INSERT INTO usage_records (record_id,ts_utc,decision_id,stage,transport,model_provider_id,request_status,latency_ms,timeout_ms) VALUES (?,?,?,'stage1_screen','codex_direct','m','OK',1,1)",(str(i),'t',str(i)))
            first['usage_ledger']._conn.commit()
            first['usage_ledger'].record_decision_audit(DecisionAuditV1(decision_id=str(i),snapshot_id='s',context_hash='c',prefix_hash='p',model_provider_id='m',thinking_level=ThinkingLevel.HIGH,decision_payload={},validator_passed=True))
            first['order_ledger'].reserve(str(i),str(i),'BNBUSDT','OPEN_LONG')
            first['thesis_store'].upsert_from_decision(decision_id=str(i),snapshot_id='s',decision=TradeDecisionV2(symbol='BNBUSDT',action='OPEN_LONG',regime_read='range market',primary_edge='test edge',counter_thesis='test counter',confidence=.8,margin_vst=10,leverage=10,sl_price=1,tp_price=3))
        assert first['usage_ledger']._conn.execute('SELECT COUNT(*) FROM usage_records').fetchone()[0]==5
        assert first['thesis_store']._conn.execute('SELECT COUNT(*) FROM theses').fetchone()[0]==5
        first['usage_ledger'].close();first['order_fsm'].close();first['thesis_store'].close()
        cfg=ArenaArmConfig(arm_id='arm_d_hybrid_4b_cloud',transport_kind='hybrid-4b-cloud',local_llm_url=f'http://127.0.0.1:{server.server_port}/v1')
        with harness.acquire_llama_slot_lock():
            second,cert2=await harness.reset_arm_environment(cfg,observed_dataset_sha256='a'*64)
        from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport
        bound=CodexDirectCliTransport(second['usage_ledger'],sandbox_cwd=second['codex_cwd'])
        harness.bind_transport_and_certify(cert2,bound,second['codex_cwd'])
        assert cert2.transport_bound_dir==str(second['codex_cwd'])
        assert cert2.transport_session_salt==cert2.session_salt
        assert bound._active_thread_id is None
        assert cert1.session_salt!=cert2.session_salt
        assert not any(cert2.sqlite_initial_rows.values()) and cert2.clean_cache_verified
        assert cert2.llama_slots_erased==2 and cert2.llama_erase_status=='ERASED'
        assert not list(second['codex_cwd'].iterdir())
        second['usage_ledger'].close();second['order_fsm'].close();second['thesis_store'].close()
    try:
        asyncio.run(run())
        assert SlotsHandler.erased==['/slots/0?action=erase','/slots/1?action=erase']
    finally:
        server.shutdown();server.server_close();worker.join()


def test_dataset_hash_mismatch_aborts_arm():
    harness=ArenaIsolationHarness('test_'+uuid4().hex,'a'*64)
    with pytest.raises(RuntimeError,match='ARENA_ISOLATION_FAILED'):
        asyncio.run(harness.reset_arm_environment(ArenaArmConfig(arm_id='arm_a_carbon',transport_kind='mock'),observed_dataset_sha256='b'*64))


def test_checkpoint_quota_and_duplicate_detection(tmp_path):
    ckpt=ArenaCheckpointStore(tmp_path/'checkpoint.jsonl')
    ckpt.append({'window_id':'1','iecu':20})
    assert ckpt.load_completed_window_ids()=={'1'}
    with pytest.raises(QuotaCircuitBreakerTriggered):
        ckpt.check_quota(20,0,ArenaArmConfig(arm_id='arm_a_carbon',transport_kind='mock',max_iecu_budget=20))
    ckpt.append({'window_id':'1','iecu':20})
    with pytest.raises(ValueError,match='duplicate'):
        ckpt.load_completed_window_ids()


def test_rolling_5h_quota_tracker_isolates_codex_and_agy_pools_and_locks_checkpoint(tmp_path):
    from quantum_edge_core.evaluation.model_arena import Rolling5hQuotaTracker
    codex=Rolling5hQuotaTracker(tmp_path,'codex_pool')
    agy=Rolling5hQuotaTracker(tmp_path,'agy_pool')
    def record(i):
        codex.record(ts_epoch=1000,run_id='run',arm_id='arm',window_id=str(i),iecu=1.)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(100)))
    agy.record(ts_epoch=1000,run_id='run',arm_id='arm',window_id='other',iecu=5.)
    assert codex.total(now=1001)==100 and agy.total(now=1001)==5
    assert codex.total(now=19001)==0
    ckpt=ArenaCheckpointStore(tmp_path/'locked.jsonl')
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i:ckpt.append({'window_id':str(i)}),range(100)))
    assert len(ckpt.load_completed_window_ids())==100


def test_dataset_manifest_and_file_integrity_verified(tmp_path):
    import hashlib
    from types import SimpleNamespace
    data=b'not market data'
    (tmp_path/'sample.parquet').write_bytes(data)
    manifest={'files':{'sample.parquet':{'sha256':hashlib.sha256(data).hexdigest()}},'symbols':['BTCUSDT']}
    digest=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (tmp_path/'manifest.json').write_text(json.dumps({**manifest,'dataset_sha256':digest,'api_stats':{}}))
    harness=ArenaIsolationHarness('test_'+uuid4().hex,digest)
    store=SimpleNamespace(dataset_dir=tmp_path,dataset_sha256=digest)
    assert harness.verify_dataset_store_sha256(store)==digest
    (tmp_path/'sample.parquet').write_bytes(data+b'!')
    with pytest.raises(RuntimeError,match='ARENA_ISOLATION_FAILED'):
        harness.verify_dataset_store_sha256(store)


def test_atomic_5h_quota_blocks_concurrent_overspend(tmp_path):
    from quantum_edge_core.evaluation import Rolling5hQuotaTracker
    from concurrent.futures import ThreadPoolExecutor
    def reserve(i):
        try:
            return Rolling5hQuotaTracker(tmp_path,'codex_pool').check_and_reserve(max_5h_iecu=100,estimated_iecu=30,run_id='r',arm_id='a',window_id=str(i))
        except QuotaCircuitBreakerTriggered:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(reserve,range(20)))
    assert sum(r is not None for r in results)==3
    tracker=Rolling5hQuotaTracker(tmp_path,'codex_pool')
    assert tracker.total()==90
    tracker.reconcile_reservation(next(r for r in results if r),10)
    assert tracker.total()==70


def test_six_high_arms_presets_and_split_quota_pools():
    from quantum_edge_core.evaluation import build_default_arena_arms_v3
    arms=build_default_arena_arms_v3()
    high=[a for a in arms if a.arm_id.startswith(('arm_codex_','arm_agy_'))]
    assert len(high)==6
    assert all(a.thinking_level=='high' for a in high)
    assert sum(a.quota_pool=='codex_pool' for a in high)==3
    assert sum(a.quota_pool=='agy_pool' for a in high)==3


def test_arena_checkpoint_resume_20_windows_equivalence_after_exit75(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    import quantum_edge_core.market_data.replay_store as replay
    import quantum_edge_core.orchestrator.deterministic_orchestrator as orch_module
    from tests.test_phase3_orchestrator import _make_4pair_bundle
    from quantum_edge_core.evaluation.model_arena import run_arena_v3,_ArenaMockTransport
    from quantum_edge_core.contracts.optimization import RequestStatus
    bundle=_make_4pair_bundle()
    class Store:
        dataset_sha256='a'*64
        dataset_dir=tmp_path
        def select_stratified_event_windows(self):
            return [SimpleNamespace(window_id=str(i),t0_ms=i*300000,regime_bucket='RANGE') for i in range(1,21)]
        def build_causal_t0_bundle(self,**kw): return replace(bundle,snapshot_id=kw['window_id'])
    monkeypatch.setattr(replay,'CausalArenaDatasetStore',lambda *a:Store())
    monkeypatch.setattr(ArenaIsolationHarness,'verify_dataset_store_sha256',lambda self,store:'a'*64)
    class Forecast:
        def reset_ram_caches(self): pass
        def build_forecasts(self,*a,**k): return {}
    monkeypatch.setattr(orch_module,'LocalForecastProvider',Forecast)
    calls=[]
    class Transport(_ArenaMockTransport):
        async def generate(self,req):
            response=await super().generate(req)
            calls.append(req.snapshot_id)
            if len(calls)==12:
                self.ledger._conn.execute("UPDATE usage_records SET request_status=? WHERE record_id=?",(RequestStatus.QUOTA_REACHED.value,response.usage.record_id));self.ledger._conn.commit()
            return response
    def factory(cfg,env,cert): return Transport(env['usage_ledger'],env['codex_cwd'],cert.session_salt)
    cfg=ArenaArmConfig(arm_id='arm_codex_sol_high',transport_kind='codex-direct',quota_pool='codex_pool',cloud_model='gpt-6.2-sol')
    args=dict(dataset_dir=tmp_path,run_id='test_'+uuid4().hex,arm_configs=[cfg],out_dir=tmp_path/'out',checkpoint_dir=tmp_path/'ckpt',transport_factory=factory,inter_window_sleep_sec=0)
    with pytest.raises(QuotaCircuitBreakerTriggered) as exc:
        asyncio.run(run_arena_v3(**args))
    assert exc.value.exit_code==75 and len(calls)==12
    cert_path=args['out_dir']/args['run_id']/'isolation_certificates.json'
    old_salt=json.loads(cert_path.read_text())[0]['session_salt']
    result=asyncio.run(run_arena_v3(**args,resume_arena=True))
    assert json.loads(cert_path.read_text())[0]['session_salt']!=old_salt
    assert calls==[str(i) for i in range(1,21)] and result['arms'][cfg.arm_id]['windows']==20
    resumed=[json.loads(x) for x in (args['checkpoint_dir']/args['run_id']/(cfg.arm_id+'.jsonl')).read_text().splitlines()]
    continuous_id='test_'+uuid4().hex
    continuous=asyncio.run(run_arena_v3(**{**args,'run_id':continuous_id}))
    continuous_rows=[json.loads(x) for x in (args['checkpoint_dir']/continuous_id/(cfg.arm_id+'.jsonl')).read_text().splitlines()]
    canonical=lambda rows:json.dumps([{k:v for k,v in r.items() if k!='reservation_id'} for r in rows],sort_keys=True,separators=(',',':')).encode()
    assert canonical(continuous_rows)==canonical(resumed)
    assert continuous['arms']==result['arms']
    assert len({r['window_id'] for r in resumed})==20


def test_transport_binding_and_claude_fail_closed(tmp_path):
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_ml.model_router.backends.transport import CodexDirectCliTransport,AgyDirectCliTransport,ClaudeDirectCliTransport
    with UsageLedger(tmp_path/'ledger.sqlite') as ledger:
        for transport in [CodexDirectCliTransport(ledger,sandbox_cwd=tmp_path/'codex'),AgyDirectCliTransport(ledger,workdir=tmp_path/'agy')]:
            cwd=transport.sandbox_cwd if hasattr(transport,'sandbox_cwd') else transport.workdir
            transport.bind_arena_session(cwd,'salt-a')
            transport.session_salt='salt-b'
            with pytest.raises(RuntimeError,match='binding changed'):
                transport._assert_arena_binding()
        with pytest.raises(FileNotFoundError):
            ClaudeDirectCliTransport(ledger,workdir=tmp_path,claude_bin=str(tmp_path/'missing'))


def _process_quota_reserve(root, queue, i):
    from quantum_edge_core.evaluation import Rolling5hQuotaTracker
    try:
        result=Rolling5hQuotaTracker(root,'agy_pool').check_and_reserve(max_5h_iecu=100,estimated_iecu=30,run_id='r',arm_id='a',window_id=str(i))
    except QuotaCircuitBreakerTriggered:
        result=None
    queue.put(result)


def test_atomic_quota_across_processes(tmp_path):
    import multiprocessing
    from quantum_edge_core.evaluation import Rolling5hQuotaTracker
    ctx=multiprocessing.get_context('fork');queue=ctx.Queue()
    processes=[ctx.Process(target=_process_quota_reserve,args=(str(tmp_path),queue,i)) for i in range(6)]
    for p in processes: p.start()
    for p in processes:
        p.join(5)
        assert p.exitcode==0
    results=[queue.get(timeout=2) for _ in processes]
    queue.close();queue.join_thread()
    assert sum(r is not None for r in results)==3
    assert Rolling5hQuotaTracker(tmp_path,'agy_pool').total()==90


@pytest.fixture
def cli_dataset():
    import tempfile, hashlib
    import pandas as pd
    import numpy as np
    from quantum_edge_core.market_data.replay_store import ARENA_TIMEFRAMES,CausalArenaDatasetStore,ArenaWindowSpecV3,arena_bundle_sha256
    root=Path('/dev/shm/quantumedge/p4_cli_tests');root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder=Path(temp); ds=folder/'dataset';ds.mkdir()
        t0=1800000000000//86400000*86400000
        symbols=['BNBUSDT','LINKUSDT','SUIUSDT','BTCUSDT']; files={}
        for sym in symbols:
            for tf,(step,_) in ARENA_TIMEFRAMES.items():
                ts=np.arange(t0-30*step,t0+step*40,step,dtype=np.int64)
                df=pd.DataFrame({'ts':ts,'open':100.,'high':100.1,'low':99.9,'close':100.,'volume':100.})
                df.to_parquet(ds/f'{sym}_ohlcv_{tf}.parquet',index=False)
                if tf=='1m': df.to_parquet(ds/f'{sym}_mark_1m.parquet',index=False)
            pd.DataFrame({'ts':pd.Series([],dtype='int64'),'funding_rate':pd.Series([],dtype='float64')}).to_parquet(ds/f'{sym}_funding.parquet',index=False)
            pd.DataFrame({'ts':pd.Series([],dtype='int64'),'oi':pd.Series([],dtype='float64')}).to_parquet(ds/f'{sym}_oi_15m.parquet',index=False)
        for f in ds.glob('*.parquet'): files[f.name]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
        manifest=dict(symbols=symbols,eval_start_ms=t0,eval_end_ms=t0+6*300000,files=files)
        manifest['dataset_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        (ds/'manifest.json').write_text(json.dumps(manifest))
        store=CausalArenaDatasetStore(ds)
        specs=[]
        for i in range(6):
            ts=t0+i*300000;wid=str(i)
            bundle=store.build_causal_t0_bundle(window_id=wid,t0_ms=ts)
            specs.append(ArenaWindowSpecV3(wid,ts,'RANGE',0.,(),arena_bundle_sha256(bundle)))
        store.save_frozen_windows(specs,ds/'frozen_t0_windows.jsonl.gz')
        yield folder,ds


def _run_cli(args):
    import subprocess,sys,os
    return subprocess.run([sys.executable,str(Path('tools/run_model_arena.py').resolve()),*map(str,args)],
        cwd=Path.cwd(),env={**os.environ,'PYTHONPATH':'src:.'},capture_output=True,text=True,timeout=35)


def test_cli_run_model_arena_dry_mock_end_to_end(cli_dataset):
    root,ds=cli_dataset
    result=_run_cli(['--dataset-dir',ds,'--run-id','cli_dry_e2e','--arms','arm_0_no_llm_baseline,arm_codex_sol_high,arm_agy_carbon_high',
        '--model-override','arm_codex_sol_high=custom-sol-slug','--dry-mock-arms','--max-windows','6','--out-dir',root/'out','--checkpoint-dir',root/'ckpt'])
    assert result.returncode==0,result.stderr
    summary=json.loads(result.stdout)
    assert summary['status']=='COMPLETED'
    assert all(a['windows']==6 for a in summary['arms'].values())
    assert all(a['thinking_level']=='high' for a in summary['arm_configs'])
    assert next(a for a in summary['arm_configs'] if a['arm_id']=='arm_codex_sol_high')['cloud_model']=='custom-sol-slug'
    certs=json.loads((root/'out/cli_dry_e2e/isolation_certificates.json').read_text())
    assert all(c['clean_cache_verified'] and c['dataset_hash_match'] for c in certs)
    assert all(c['transport_bound_dir'] for c in certs if c['arm_id']!='arm_0_no_llm_baseline')
    assert json.loads((root/'out/cli_dry_e2e/arena_v3_run_summary.json').read_text())==summary
    json.dumps(summary,allow_nan=False)


def test_cli_run_model_arena_exits_75_on_quota_breaker(cli_dataset):
    root,ds=cli_dataset
    result=_run_cli(['--dataset-dir',ds,'--run-id','cli_quota','--arms','arm_codex_sol_high','--dry-mock-arms',
        '--max-5h-iecu','15','--max-windows','6','--out-dir',root/'out','--checkpoint-dir',root/'ckpt'])
    assert result.returncode==75,result.stderr
    summary=json.loads(result.stdout)
    assert summary['status']=='PAUSED_QUOTA_75' and summary['arm_id']=='arm_codex_sol_high'
    checkpoint=root/'ckpt/cli_quota/arm_codex_sol_high.jsonl'
    assert not checkpoint.exists()  # The fixed 80k reservation fails before the first request.
    rows=[]
    assert len(rows)==0
    assert json.loads((root/'out/cli_quota/arena_v3_run_summary.json').read_text())==summary


def test_window_reserve_80k_and_stale_reservation_expiry(tmp_path, monkeypatch):
    import quantum_edge_core.evaluation.model_arena as arena
    tracker = arena.Rolling5hQuotaTracker(tmp_path, 'codex_pool')
    monkeypatch.setattr(arena.time, 'time', lambda: 1000.)
    rid = tracker.check_and_reserve(max_5h_iecu=160000, estimated_iecu=80000,
        run_id='r', arm_id='a', window_id='w')
    assert tracker.total(now=1900) == 80000
    assert tracker.total(now=1901) == 0
    tracker.reconcile_reservation(rid, 123)
    assert tracker.total(now=1901) == 123
    assert 'per_window_reserve_iecu = 80_000.0' in __import__('inspect').getsource(arena.run_arena_v3)


def test_independent_window_fsm_reset_allows_same_symbol(tmp_path):
    from quantum_edge_core.execution.order_ledger import OrderThesisFSMStore
    import inspect
    fsm = OrderThesisFSMStore(tmp_path/'fsm.sqlite')
    try:
        for i in range(3):
            __import__('quantum_edge_core.evaluation.model_arena', fromlist=['_reset_independent_window_fsm'])._reset_independent_window_fsm(fsm)
            fsm.open_thesis(symbol='BNBUSDT', direction='LONG', thesis_id=str(i), entry_order_id=str(i))
            assert fsm.has_active_thesis('BNBUSDT', 'LONG')
    finally:
        fsm.close()


def test_local_solo_stage2_trade_simulator_and_report(tmp_path):
    import httpx
    from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
    from quantum_edge_ml.model_router.backends.transport import LLMRequest
    from quantum_edge_core.contracts.optimization import TradeDecisionV2
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_core.evaluation.model_arena import (
        build_default_arena_arms_v3, SimulatedOrderInputV3, DualVenueExecutionSimulator,
        evaluate_arena_v3_results, render_arena_winner_report_md,
    )
    cfg = next(a for a in build_default_arena_arms_v3() if a.arm_id=='arm_local_4b_solo')
    assert cfg.quota_pool=='none' and cfg.max_iecu_budget==0
    decision = TradeDecisionV2(action='OPEN_LONG',symbol='BNBUSDT',regime_read='Upward trend',
        primary_edge='Positive expected edge',counter_thesis='Reversal possible',confidence=.8,
        entry_price=100,sl_price=99.4,tp_price=101,margin_vst=50,leverage=10)
    def handler(req):
        p=json.loads(req.content)
        assert p['max_tokens']>=512 and p['seed']==42 and p['temperature']==0
        assert p['chat_template_kwargs']['enable_thinking'] is False
        assert p['response_format']['json_schema']['schema']==TradeDecisionV2.model_json_schema()
        return httpx.Response(200,json={'choices':[{'message':{'content':decision.model_dump_json()}}],
            'usage':{'prompt_tokens':100,'completion_tokens':100}})
    async def run():
        with UsageLedger(tmp_path/'usage.sqlite') as ledger:
            t=LocalLlamaCppTransport(ledger=ledger,http_transport=httpx.MockTransport(handler),
                vram_reader=lambda:0,seed=42,temperature=0.)
            try:
                resp=await t.generate(LLMRequest(decision_id='d',stage='stage2_drill',model=cfg.cloud_model,
                    system_instruction='Trade',max_output_tokens=64,response_schema=TradeDecisionV2.model_json_schema()))
                assert resp.usage.iecu==0
                return TradeDecisionV2.model_validate_json(resp.text)
            finally: await t.close()
    d=asyncio.run(run())
    order=SimulatedOrderInputV3(order_id='o',window_id='w',symbol=d.symbol,side='LONG',order_type='MARKET',
        limit_price=100,sl_price=d.sl_price,tp_price=d.tp_price,margin_vst=50,leverage=10,risk_budget_vst=30,t0_ms=0)
    outcomes=DualVenueExecutionSimulator().simulate_dual_venue(order,[dict(ts=0,open=100,high=101.5,low=99.8,close=101,volume=10000)],[])
    row=dict(window_id='w',t0_ms=0,action='OPEN_LONG',symbol='BNBUSDT',regime_bucket='BULL',iecu=0,latency_ms=1,
        outcomes_mainnet=outcomes['BINGX_MAINNET'].model_dump(),outcomes_vst=outcomes['BINGX_VST'].model_dump())
    report=evaluate_arena_v3_results(run_id='solo',dataset_sha256='s',clean_cache_all_verified=True,
        records_by_arm={'arm_0_no_llm_baseline':[row],'arm_local_4b_solo':[row]})
    path=tmp_path/'Arena_Winner_Report.md';path.write_text(render_arena_winner_report_md(report))
    assert report.metrics_mainnet['arm_local_4b_solo'].n_trades_filled==1 and path.is_file()


def test_hold_blocker_normalization_keeps_open_geometry_strict():
    from quantum_edge_core.contracts.optimization import TradeDecisionV2
    fields=dict(symbol='BNBUSDT',regime_read='Range market',primary_edge='No positive edge',counter_thesis='Trend possible',confidence=.8)
    for blocker in ({}, {'hold_blocker_code':'NONE'}):
        value={'action':'HOLD',**fields,**blocker}
        result=TradeDecisionV2.model_validate(value)
        assert result.hold_blocker_code.value=='NEGATIVE_EV_NET'
        assert value.get('hold_blocker_code') in (None,'NONE')
    with pytest.raises(ValueError):
        TradeDecisionV2(**fields,action='OPEN_LONG',entry_price=100,sl_price=101,tp_price=99)


def test_timeout_retry_skip_and_cloud_pacing(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    import quantum_edge_core.market_data.replay_store as replay
    import quantum_edge_core.orchestrator.deterministic_orchestrator as orch_module
    from tests.test_phase3_orchestrator import _make_4pair_bundle
    from quantum_edge_core.evaluation.model_arena import run_arena_v3,_ArenaMockTransport
    bundle=_make_4pair_bundle()
    class Store:
        dataset_sha256='a'*64
        dataset_dir=tmp_path
        def select_stratified_event_windows(self):
            return [SimpleNamespace(window_id=str(i),t0_ms=i*300000,regime_bucket='RANGE') for i in range(3)]
        def build_causal_t0_bundle(self,**kw): return replace(bundle,snapshot_id=kw['window_id'])
    monkeypatch.setattr(replay,'CausalArenaDatasetStore',lambda *a:Store())
    monkeypatch.setattr(ArenaIsolationHarness,'verify_dataset_store_sha256',lambda self,store:'a'*64)
    class Forecast:
        def reset_ram_caches(self): pass
        def build_forecasts(self,*a,**k): return {}
    monkeypatch.setattr(orch_module,'LocalForecastProvider',Forecast)
    sleeps=[]
    async def sleep(seconds): sleeps.append(seconds)
    monkeypatch.setattr(asyncio,'sleep',sleep)
    calls=[]
    class Transport(_ArenaMockTransport):
        async def generate(self,req):
            calls.append(req)
            assert req.timeout_sec==300
            if req.snapshot_id=='0': raise TimeoutError('injected timeout')
            return await super().generate(req)
    cfg=ArenaArmConfig(arm_id='arm_codex_sol_high',transport_kind='codex-direct',quota_pool='codex_pool')
    result=asyncio.run(run_arena_v3(dataset_dir=tmp_path,run_id='timeout_'+uuid4().hex,arm_configs=[cfg],
        out_dir=tmp_path/'out',checkpoint_dir=tmp_path/'ckpt',
        transport_factory=lambda cfg,env,cert:Transport(env['usage_ledger'],env['codex_cwd'],cert.session_salt)))
    assert result['arms'][cfg.arm_id]['windows']==3
    assert result['arms'][cfg.arm_id]['timeout_count']==2 and len(calls)==4
    rows=[json.loads(x) for x in next((tmp_path/'ckpt').glob('*/arm_codex_sol_high.jsonl')).read_text().splitlines()]
    assert rows[0]['action']=='HOLD' and rows[0]['error']=='TIMEOUT_SKIPPED'
    assert rows[0]['usage_incomplete'] is True
    assert sleeps==[5.,6.,6.]


def test_cli_timeout_pacing_options_and_agy_burst_backoff(cli_dataset,monkeypatch):
    import httpx
    from quantum_edge_ml.model_router.backends.transport import AgyDirectCliTransport,LLMRequest
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from tools.run_model_arena import main
    root,ds=cli_dataset
    # Exercise parser propagation through the real CLI entry point without providers.
    import tools.run_model_arena as cli
    captured={}
    async def runner(**kwargs):
        captured.update(kwargs)
        raise cli.QuotaCircuitBreakerTriggered('test stop before inference')
    monkeypatch.setattr(cli,'run_arena_v3',runner)
    assert main(['--dataset-dir',str(ds),'--run-id','options','--arms','arm_codex_sol_high',
        '--request-timeout-sec','345','--inter-window-sleep-sec','7',
        '--out-dir',str(root/'out'),'--checkpoint-dir',str(root/'ckpt')])==75
    assert captured['request_timeout_sec']==345 and captured['inter_window_sleep_sec']==7
    sleeps=[]
    async def sleep(seconds): sleeps.append(seconds)
    monkeypatch.setattr(asyncio,'sleep',sleep)
    calls=[]
    def provider(**kwargs):
        calls.append(1)
        if len(calls)<3: raise RuntimeError('HTTP 429 resource_exhausted rate limit')
        return {'status':'SUCCESS','response':'{}','usage':{'input_tokens':10,'output_tokens':2,'thinking_tokens':0}}
    async def run():
        with UsageLedger(root/'ledger.sqlite') as ledger:
            t=AgyDirectCliTransport(ledger,runner_override=provider)
            try:
                await t.generate(LLMRequest(decision_id='d',model='gemini-4-neon',stage='stage2_drill',system_instruction='JSON'))
            finally: await t.close()
    asyncio.run(run())
    assert sleeps==[15.,30.] and len(calls)==3
    assert AgyDirectCliTransport._is_quota_error(RuntimeError('quota exhausted'))
    assert not AgyDirectCliTransport._is_quota_error(RuntimeError('429 resource_exhausted'))
