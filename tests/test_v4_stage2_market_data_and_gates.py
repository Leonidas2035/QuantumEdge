"""Causal structural features and opt-in primary entry guards, entirely offline."""
import asyncio
import copy
from decimal import Decimal
import json

import numpy as np
import pytest

from quantum_edge_core.contracts.lean import TradeDecision
from quantum_edge_core.execution.analytics_enricher import (
    WeightedWelfordVWAP, compute_causal_vbp_poc_swings, classify_pava_liqmap_distance,
    compute_structural_levels, format_struct_v1_line, compute_market_analytics,
)
from quantum_edge_core.execution.risk_guard import (
    compute_adaptive_hedge_trigger_bps, evaluate_anti_knife_entry_gate, LeanRiskGuard, RiskConfig,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import compute_btc_leader_pulse_v4
from quantum_edge_core.orchestrator.prefix_context_assembler import PrefixContextAssembler, ThesisMemoryStore
from tools.benchmark_count_tokens import estimate_gemini_sp_tokens
from tests.test_phase3_orchestrator import _make_4pair_bundle

DAY = 18000 * 86400000


def bars(n, step, *, start=DAY):
    return [[start+i*step, 2+i*.0001, 2.01+i*.0001, 1.99+i*.0001,
             2.001+i*.0001, 100+i] for i in range(n)]


def dict_bars(rows):
    return [dict(zip(("ts","open","high","low","close","volume"), r)) for r in rows]


def test_weighted_welford_vwap_matches_batch_and_resets_0000_utc():
    samples=bars(300,60000)
    accumulator=WeightedWelfordVWAP()
    typical=np.array([(r[2]+r[3]+r[4])/3 for r in samples])
    weights=np.array([r[5] for r in samples])
    maximum=0.
    for i,r in enumerate(samples):
        metrics=accumulator.update(r[0],r[2],r[3],r[4],r[5])
        mean=np.average(typical[:i+1],weights=weights[:i+1])
        std=np.sqrt(np.average((typical[:i+1]-mean)**2,weights=weights[:i+1]))
        err=max(abs(metrics["vwap_d"]-mean),abs(metrics["vwap_std"]-std))
        maximum=max(maximum,err)
        assert err<1e-12
    print(f"WELFORD_ABS_ERR_MAX={maximum:.17g}")
    result=accumulator.update(DAY+86400000,5,5,5,10)
    assert (accumulator.sum_w,accumulator.mean,accumulator.m2)==(10,5,0)
    assert result["vwap_std"]==0
    assert WeightedWelfordVWAP.compute_from_bars(samples,now_ms=DAY+300*60000)==metrics
    assert not WeightedWelfordVWAP.compute_from_bars(samples,now_ms=DAY+86400000)


def test_causal_vbp_poc_and_swings_zero_lookahead():
    t0=DAY+40*3600000
    h=bars(50,3600000)
    h[35][2]=4.
    h[35][3]=1.
    m=bars(200,900000)
    expected=compute_causal_vbp_poc_swings(m,h,now_ms=t0)
    assert expected["swing_high_1h"]==4 and expected["swing_low_1h"]==1
    assert expected["val"] <= expected["poc"] <= expected["vah"]
    assert expected==compute_causal_vbp_poc_swings(dict_bars(m),dict_bars(h),now_ms=t0)
    original=copy.deepcopy((m,h))
    for rows,step in ((m,900000),(h,3600000)):
        for row in rows:
            if row[0]+step>t0:
                row[1:5]=[p*1.5 for p in row[1:5]]
                row[5]*=100
    assert json.dumps(expected,sort_keys=True)==json.dumps(compute_causal_vbp_poc_swings(m,h,now_ms=t0),sort_keys=True)
    # Confirmation requires both right-hand bars to be closed.
    at_confirmation=DAY+38*3600000
    assert compute_causal_vbp_poc_swings([],original[1],now_ms=at_confirmation)["swing_high_1h"]==4
    assert compute_causal_vbp_poc_swings([],original[1],now_ms=at_confirmation-1)["swing_high_1h"] is None
    assert compute_causal_vbp_poc_swings([],[])["poc"] is None


def test_pava_liqmap_distance_tags_synthetic_heuristic_tiers():
    for distance,confidence,tier,actionable in [
        (.5,.8,"TIER1_HIGH_CONF_MAGNET",True),(-1,.75,"TIER1_HIGH_CONF_MAGNET",True),
        (1.5,.65,"TIER2_WORKING_ZONE",True),(3,.95,"IGNORE_FAR_HEURISTIC",False),
        (None,.99,"UNAVAILABLE",False),(.5,None,"IGNORE_FAR_HEURISTIC",False),
    ]:
        result=classify_pava_liqmap_distance(distance,confidence)
        assert result==dict(source_type="SYNTHETIC_HEURISTIC",pava_tier=tier,actionable=actionable)
    data={"1h":dict_bars(bars(100,3600000))}
    enriched=compute_market_analytics("SUIUSDT",data,{}, {})
    assert enriched["liqmap"]["source_type"]=="SYNTHETIC_HEURISTIC"
    assert all("pava_tier" in zone and "intensity" in zone for zone in enriched["liqmap"]["zones"])


def test_live_btc_4h_conflict_detection():
    price=100
    # Independent anchors reproduce the supplied closed/live returns simultaneously.
    hour=[100, price/.9955,100,100,102.752]
    pulse=compute_btc_leader_pulse_v4(live_price=price,closes_15m=[price/.98982],closes_1h=hour)
    assert pulse["btc_4h_closed_ret_bps"]==pytest.approx(275.2)
    assert pulse["btc_4h_live_ret_bps"]==pytest.approx(-45)
    assert pulse["chg_15m_bps"]==pytest.approx(-101.8)
    assert pulse["btc_impulse_conflict"]
    falling=compute_btc_leader_pulse_v4(live_price=98,closes_15m=[99],closes_1h=[104,103,102,101,100])
    assert not falling["btc_impulse_conflict"] and falling["btc_4h_regime"]=="DOWN"
    assert falling["chg_4h_bps"]==falling["btc_4h_live_ret_bps"]


def test_anti_knife_gate_replays_all_8_decisions_of_0412():
    inputs=dict(di_diff_1d=-20,di_diff_4h=-25,di_diff_1h=-15,btc_15m_bps=-101.8,
                btc_4h_live_bps=-45,btc_impulse_conflict=True,cvd_value=-10,adx_15m=30)
    for cycle,entry in [(2,509.50),(4,504.90),(10,500.70)]:
        assert evaluate_anti_knife_entry_gate(action="OPEN_LONG",**inputs)==(False,"BLOCK_ANTI_KNIFE_LONG_VS_HTF_BTC_BEAR")
    for symbol,cycle,entry in [("SUI",1,.6383),("LINK",3,8.482),("LINK",6,8.447),("LINK",48,8.207)]:
        assert evaluate_anti_knife_entry_gate(action="OPEN_SHORT",**inputs)==(True,"OK")
    sweep=dict(inputs,liq_sweep_reclaim_confirmed=True,cvd_value=13.1,adx_15m=19.7)
    assert evaluate_anti_knife_entry_gate(action="OPEN_LONG",**sweep)==(True,"ALLOW_SWEEP_RECLAIM_ABSORPTION")
    assert evaluate_anti_knife_entry_gate(action="OPEN_LONG",is_hedge_or_lock_step=True,**inputs)==(True,"BYPASS_NON_PRIMARY")
    mirror=dict(inputs,di_diff_1d=20,di_diff_4h=25,di_diff_1h=15,btc_15m_bps=100,btc_4h_live_bps=45)
    assert not evaluate_anti_knife_entry_gate(action="OPEN_SHORT",**mirror)[0]
    guard=LeanRiskGuard(RiskConfig(enable_anti_knife_gate=True))
    decision=TradeDecision(decision_id="knife",symbol="BNBUSDT",action="OPEN_LONG",reason="test")
    guard.bind_next_anti_knife_metadata("knife",inputs)
    assert guard.validate(decision,0,509.5)==(False,"BLOCK_ANTI_KNIFE_LONG_VS_HTF_BTC_BEAR")
    assert LeanRiskGuard().validate(decision,0,509.5,anti_knife_metadata=inputs)[1].startswith("INVALID_MARGIN")


def test_adaptive_hedge_trigger_prevents_sui_06405_false_hedge_and_handles_stress40():
    assert compute_adaptive_hedge_trigger_bps(65,29.71)==89.13
    assert compute_adaptive_hedge_trigger_bps(65,1.20,is_sandbox=False)==74.75
    assert compute_adaptive_hedge_trigger_bps(65,40)==120
    assert compute_adaptive_hedge_trigger_bps(48,22.35)==67.05
    assert compute_adaptive_hedge_trigger_bps(58,27.15)==81.45
    assert 34.5 < compute_adaptive_hedge_trigger_bps(65,29.71)
    for spread in range(1,101):
        assert compute_adaptive_hedge_trigger_bps(65,spread)>=3*spread


def test_structural_levels_stage2_wire_preserves_prefix_and_opt_in_guard_path(tmp_path):
    from quantum_edge_core.execution.position_sizer import ConvictionPositionSizer
    from quantum_edge_core.execution.harness_bridge import HarnessBridge, PaperExchangeClient
    from quantum_edge_core.execution.lean_executor import LeanExecutor
    from quantum_edge_core.execution.order_ledger import OrderLedger
    from quantum_edge_core.orchestrator.deterministic_orchestrator import DeterministicTradingOrchestrator
    from quantum_edge_ml.model_router.usage_ledger import UsageLedger
    from tests.test_qe09_local_llm_router_and_qlora import _CountingCloudTransport
    bundle=_make_4pair_bundle()
    symbol="SOLUSDT"
    ctx=bundle.contexts_by_symbol[symbol]
    ctx["structural_levels"]=compute_structural_levels({"1m":bars(50,60000),"15m":bars(100,900000),"1h":bars(30,3600000)},
                                                       spread_bps=25,now_ms=DAY+40*3600000,avwap_lock=2.1)
    with ThesisMemoryStore(tmp_path/"thesis") as store:
        assembler=PrefixContextAssembler(thesis_store=store,persona="hermes")
        a=assembler.assemble_stage1(bundle=bundle,trigger_summary="test")
        b=assembler.assemble_stage2(bundle=bundle,candidate_symbol=symbol,stage1_summary={})
        assert "STRUCT_V1|SOLUSDT|" in b.p2_dynamic and "avL=2.1" in b.p2_dynamic
        assert (a.p0_static,a.p1_slow)==(b.p0_static,b.p1_slow)
        assert estimate_gemini_sp_tokens(a.p0_static+"\n"+a.p1_slow)<=7500
        with UsageLedger(tmp_path/"usage") as ledger:
            guard=LeanRiskGuard(RiskConfig(enable_anti_knife_gate=True))
            bridge=HarnessBridge(LeanExecutor(PaperExchangeClient(),OrderLedger(tmp_path/"orders"),risk_guard=guard),
                                  tmp_path/"journal")
            for tf in ("1d","4h","1h","15m"):
                step={"1d":86400000,"4h":14400000,"1h":3600000,"15m":900000}[tf]
                rows=bars(70,step,start=0)
                for i,row in enumerate(rows):
                    row[1:5]=[200-i,201-i,199-i,200-i]
                ctx["ohlcv_by_tf"][tf]=dict_bars(rows)
            bundle.market_leader=dict(px=100,btc_4h_regime="DOWN",btc_4h_live_ret_bps=-45,chg_15m_bps=-101.8)
            screen=dict(market_regime_summary="Bearish market",action="DRILL_DOWN",candidate_symbol=symbol,
                        candidate_rationale="Test primary entry",confidence=.8)
            decision=dict(regime_read="Bearish market",primary_edge="Countertrend reclaim",counter_thesis="Further decline",
                          action="OPEN_LONG",symbol=symbol,confidence=.8,order_type="LIMIT",entry_price=143,
                          sl_price=142,tp_price=145,margin_vst=20,leverage=1)
            transport=_CountingCloudTransport(ledger,[json.dumps(screen),json.dumps(decision)])
            orch=DeterministicTradingOrchestrator(transport=transport,ledger=ledger,bridge=bridge,
                assembler=assembler,enable_scenario_ev_pre_filter=False)
            result=asyncio.run(orch.run_decision_cycle(bundle))
            assert result.execution_result["error"]=="BLOCK_ANTI_KNIFE_LONG_VS_HTF_BTC_BEAR"
            assert not bridge.executor.exchange_client.submitted_orders
