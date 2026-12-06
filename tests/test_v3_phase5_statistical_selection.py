"""Offline paired statistical selection and strict teacher export coverage."""
import json
import numpy as np
import pytest
from quantum_edge_core.evaluation import (
    hansen_spa_test,holm_bonferroni_adjust,moving_block_bootstrap_superiority,
    compute_arm_metrics_v3,evaluate_arena_v3_results,
)


def test_hansen_spa_and_holm_reject_pure_noise_and_detect_alpha():
    noise=np.random.RandomState(42).normal(0,20,(180,5))
    result=hansen_spa_test(noise)
    h=holm_bonferroni_adjust({str(i):moving_block_bootstrap_superiority(noise[:,i])['p_value_raw'] for i in range(5)})
    assert result['p_spa_consistent']>=.05 and not result['spa_rejected_h0'] and not any(v['reject_h0'] for v in h.values())
    alpha=noise.copy();alpha[:,0]+=6.5;alpha[:,3]+=6.1
    result2=hansen_spa_test(alpha)
    h=holm_bonferroni_adjust({str(i):moving_block_bootstrap_superiority(alpha[:,i])['p_value_raw'] for i in range(5)})
    assert result2['p_spa_consistent']<.01 and result2['spa_rejected_h0']
    assert max(h[str(i)]['p_value_holm'] for i in (0,3))<.016
    print('SPA_NOISE',result['p_spa_consistent'],'SPA_ALPHA',result2['p_spa_consistent'],'HOLM_ALPHA_MAX',max(h[str(i)]['p_value_holm'] for i in (0,3)))
    with pytest.raises(ValueError): hansen_spa_test(np.full((10,2),np.nan))
    with pytest.raises(ValueError): holm_bonferroni_adjust({'a':1.1})


def row(i,pnl=10,active=True,**kw):
    outcome=dict(status='FILLED_CLOSED',realized_net_pnl_vst=pnl,net_pnl_bps=pnl*2,r_multiple=pnl/30,mfe_bps=20,mae_bps=10,risk_cap_breached=False,exit_reason='TP' if pnl>0 else 'SL') if active else None
    return dict(window_id=str(i),t0_ms=i*300000,regime_bucket=('BULL','BEAR','RANGE','HIGH_VOL')[i%4],symbol=('BNBUSDT','LINKUSDT','SUIUSDT')[i%3],action='OPEN_LONG' if active else 'HOLD',order_type='LIMIT',risk_budget_vst=30,outcomes_mainnet=outcome,outcomes_vst={**outcome,'realized_net_pnl_vst':pnl-1,'net_pnl_bps':(pnl-1)*2} if active else None,iecu=100,latency_ms=i+1,**kw)


def test_17_metrics_stratified_attribution_and_invalidation_discipline():
    records=[row(0,20,invalidation_breached=True,timely_llm_close=True),row(1,-10,invalidation_breached=True,timely_llm_close=False),row(2,active=False,hold_correct=True),row(3,active=False,hold_correct=False)]
    m=compute_arm_metrics_v3(records,arm_id='a',direct_api_input_usd_per_m=2.5)
    assert m.n_windows==4 and m.n_trades_filled==2 and m.net_pnl_vst==10 and m.net_pnl_bps==20
    assert m.net_expectancy_vst==2.5 and m.net_expectancy_bps==5 and m.profit_factor==2
    assert m.max_drawdown_vst==10 and m.max_drawdown_pct==pytest.approx(10/1020*100)
    assert m.avg_r_multiple==pytest.approx((20/30-10/30)/2) and m.calmar_proxy==1
    assert m.win_rate==.5 and m.avg_mfe_bps==20 and m.avg_mae_bps==10
    assert m.limit_fill_rate==1 and m.active_decision_rate==.5 and m.hold_quality==.5 and m.invalidation_discipline==.5
    assert m.cloud_iecu_per_100_windows==10000 and m.est_weekly_oauth_pct==pytest.approx(100*378/1e6*10.384)
    assert m.est_direct_api_usd_month==pytest.approx(100*1620/1e6*2.5) and m.p95_latency_ms==pytest.approx(3.85)
    assert m.sharpe_proxy==pytest.approx(5/np.std([40,-20,0,0],ddof=1)) and m.risk_cap_breaches_count==0
    v=compute_arm_metrics_v3(records,arm_id='a',venue_id='BINGX_VST')
    assert v.net_pnl_vst==8
    report=evaluate_arena_v3_results(run_id='r',dataset_sha256='s',clean_cache_all_verified=True,records_by_arm={'arm_0_no_llm_baseline':records,'a':records})
    assert set(report.by_regime_mainnet)=={'BULL','BEAR','RANGE','HIGH_VOL'} and len(report.by_symbol_mainnet)==3


def test_winner_selection_and_noninferiority_top2_finalists():
    records={'arm_0_no_llm_baseline':[],'a':[],'expensive':[],'arm_d_hybrid_4b_cloud':[]}
    for i in range(180):
        active=i%3==0
        records['arm_0_no_llm_baseline'].append(row(i,0,active))
        records['a'].append(row(i,10,active))
        records['expensive'].append(row(i,9.99,active))
        records['arm_d_hybrid_4b_cloud'].append(row(i,9.9,active))
    kwargs=dict(run_id='r',dataset_sha256='s',clean_cache_all_verified=True,records_by_arm=records,n_boot=1000)
    report=evaluate_arena_v3_results(**kwargs)
    assert report.recommended_winner=='a' and report.top2_finalists==['a','arm_d_hybrid_4b_cloud']
    assert report.noninferiority_vs_leader['arm_d_hybrid_4b_cloud']['ci_lower_95_bps']>-2
    for arm in ['a','expensive','arm_d_hybrid_4b_cloud']:
        records[arm][0]['outcomes_mainnet']['risk_cap_breached']=True
    assert evaluate_arena_v3_results(**kwargs).recommended_winner is None
    equal={'arm_0_no_llm_baseline':[row(i,0,i%3==0) for i in range(30)],'a':[row(i,0,i%3==0) for i in range(30)]}
    assert evaluate_arena_v3_results(**{**kwargs,'records_by_arm':equal}).recommended_winner is None


def test_qlora_winner_export_filters_rejected_and_losing_trades(tmp_path):
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from quantum_edge_core.contracts.optimization import DecisionAuditV1,ThinkingLevel
    from quantum_edge_ml.distillation.qlora_pipeline import export_distillation_jsonl,export_arena_winner_distillation_jsonl
    cases=[('profit',10,'TP',True,'winner'),('loss',-5,'SL',True,'winner'),('rejected',10,'TP',False,'winner'),('other',10,'TP',True,'other'),('hold',0,'HOLD',True,'winner'),('close',-2,'LLM_CLOSE',True,'winner')]
    checkpoints=[]
    with UsageLedger(tmp_path/'db.sqlite') as ledger:
        for i,(name,pnl,reason,valid,model) in enumerate(cases):
            d={'action':'HOLD' if name=='hold' else 'CLOSE_LONG' if name=='close' else 'OPEN_LONG','hold_correct':name=='hold'}
            e={'exit_reason':reason,'invalidation_breached':name=='close','status':'FILLED'}
            ledger.record_decision_audit(DecisionAuditV1(decision_id=name,snapshot_id='s',context_hash='c',prefix_hash='p',model_provider_id=model,thinking_level=ThinkingLevel.HIGH,decision_payload=d,execution_result=e,validator_passed=valid,outcome_pnl_vst=pnl))
            checkpoints.append({**row(i,pnl),'window_id':name,'arm_id':model,'validator_passed':valid,'decision_payload':d,'causal_input':{'snapshot':'s'},'invalidation_breached':name=='close','hold_correct':name=='hold','outcomes_mainnet':{'realized_net_pnl_vst':pnl,'exit_reason':reason}})
    result=export_distillation_jsonl(tmp_path/'db.sqlite',tmp_path/'out.jsonl',min_samples=1,winner_model_filter='winner',require_positive_or_disciplined_outcome=True)
    assert result['exported_count']==3
    assert {json.loads(x)['decision_id'] for x in (tmp_path/'out.jsonl').read_text().splitlines()}=={'profit','hold','close'}
    cp=tmp_path/'cp.jsonl';cp.write_text('\n'.join(json.dumps(r) for r in checkpoints))
    result=export_arena_winner_distillation_jsonl(cp,tmp_path/'arena.jsonl',winner_arm_id='winner')
    assert result['exported_count']==3


from test_v3_phase4_clean_cache_arena import cli_dataset

def test_cli_run_model_arena_generates_winner_report_md_json_and_qlora(cli_dataset):
    from test_v3_phase4_clean_cache_arena import _run_cli
    root,ds=cli_dataset
    import hashlib
    import pandas as pd
    from quantum_edge_core.market_data.replay_store import CausalArenaDatasetStore,ArenaWindowSpecV3,arena_bundle_sha256
    manifest=json.loads((ds/'manifest.json').read_text());manifest.pop('dataset_sha256')
    start=manifest['eval_start_ms'];manifest['eval_end_ms']=start+12*300000
    for path in [*ds.glob('*_ohlcv_1m.parquet'),*ds.glob('*_mark_1m.parquet')]:
        frame=pd.read_parquet(path)
        more=frame.tail(1).loc[frame.tail(1).index.repeat(500)].reset_index(drop=True)
        more['ts']=np.arange(int(frame.ts.iloc[-1])+60000,int(frame.ts.iloc[-1])+501*60000,60000,dtype=np.int64)
        pd.concat([frame,more],ignore_index=True).to_parquet(path,index=False)
        manifest['files'][path.name]['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['dataset_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    (ds/'manifest.json').write_text(json.dumps(manifest))
    store=CausalArenaDatasetStore(ds)
    specs=[ArenaWindowSpecV3(str(i),start+i*300000,'RANGE',0.,(),arena_bundle_sha256(store.build_causal_t0_bundle(window_id=str(i),t0_ms=start+i*300000))) for i in range(12)]
    store.save_frozen_windows(specs,ds/'frozen_t0_windows.jsonl.gz')
    result=_run_cli(['--dataset-dir',ds,'--run-id','p5_cli','--dry-mock-arms','--max-windows','12','--out-dir',root/'out','--checkpoint-dir',root/'ckpt','--export-qlora-dir',root/'qlora'])
    assert result.returncode==0,result.stderr
    report=json.loads((root/'out/p5_cli/arena_winner_report.json').read_text())
    assert report['recommended_winner'] is None
    assert report['n_paired_windows']==12 and report['hansen_spa_mainnet']['p_spa_consistent']==1
    assert (root/'out/p5_cli/Arena_Winner_Report.md').is_file()
    assert (root/'qlora/p5_cli_NO_WINNER_sft.jsonl').read_text()==''
    json.dumps(report,allow_nan=False)
