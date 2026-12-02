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


def test_zero_cross_arm_cache_contamination():
    server=ThreadingHTTPServer(('127.0.0.1',0),SlotsHandler)
    worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
    async def run():
        harness=ArenaIsolationHarness('test_'+uuid4().hex,'a'*64)
        first,cert1=await harness.reset_arm_environment(ArenaArmConfig(arm_id='arm_a_carbon',transport_kind='mock'),observed_dataset_sha256='a'*64)
        (first['codex_cwd']/'state').write_text('old')
        first['usage_ledger']._conn.execute("INSERT INTO usage_records (record_id,ts_utc,decision_id,stage,transport,model_provider_id,request_status,latency_ms,timeout_ms) VALUES ('r','t','d','stage1_screen','codex_direct','m','OK',1,1)")
        first['usage_ledger']._conn.commit()
        first['usage_ledger'].close();first['order_fsm'].close();first['thesis_store'].close()
        cfg=ArenaArmConfig(arm_id='arm_d_hybrid_4b_cloud',transport_kind='hybrid-4b-cloud',local_llm_url=f'http://127.0.0.1:{server.server_port}/v1')
        second,cert2=await harness.reset_arm_environment(cfg,observed_dataset_sha256='a'*64)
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
