# QE_V2_P3_QE07_QE08_PURGED_CV_SCENARIO_ENGINE_AND_TSFM_SHADOW_BENCHMARK_V1

## 1. Executive Summary & Architectural Invariants
Реалізовано **Phase 3 / Stages QE-07 + QE-08** Дорожньої карти розвитку QuantumEdge Hybrid v2.0 у межах існуючих пакетів [`src/quantum_edge_ml/forecasting/`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/__init__.py), [`src/quantum_edge_core/contracts/`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/__init__.py), [`src/quantum_edge_core/orchestrator/`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/deterministic_orchestrator.py) та CLI [`tools/benchmark_tsfm_shadow.py`](file:///home/layman/QuantumEdge/tools/benchmark_tsfm_shadow.py) без дублювання наявних ML-модулів (`test_zero_duplication_guards.py` — `5 passed`):
- **Гілка:** `feat/qe-v2-07-08-cv-scenario-tsfm` (від `origin/feat/qe-v2-06b-features-hmm-gjr-htf`, `BASE_SHA=c06056d3f654b5c2b25a072da62a83e5de52048b`).
- **Strict Constraints Guard:** жодних `pip install`, жодних завантажень ваг моделей, жодних живих викликів BingX / CoinGecko / OAuth `agy`, усі тести синхронні або через `asyncio.run()`.
- **Fail-Soft Shadow Isolation:** встановлені опціональні TSFM-пакети — `NONE` (`chronos=False`, `timesfm=False`, `torch=False`, `lightgbm=True`, `pyarrow=True`); усі три адаптери безпечно деградують у `UNAVAILABLE` на `cpu` без впливу на живий торгівельний цикл.

---

## 2. Leakage-Free `PurgedWalkForwardCV` та Уніфікований `AdaptiveConformalCalibrator` (QE-07)
У [`src/quantum_edge_ml/forecasting/purged_cv.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/purged_cv.py) створено єдине канонічне джерело правди для часової крос-валідації, калібрування невизначеності та ймовірнісних скорингових правил:
- **`PurgedWalkForwardCV` і `WalkForwardFold`:** гарантують відсутність витоку міток через `purge_gap=label_horizon` та додатковий буфер `embargo_bars` (`min(test_idx) - max(train_idx) == label_horizon + embargo_bars + 1`).
- **Дедуплікація [`src/quantum_edge_ml/forecasting/pipeline.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/pipeline.py):** локальні дублікати `AdaptiveConformalCalibrator`, `purged_walk_forward_splits` та функцій оцінки замінено імпортом із [`purged_cv.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/purged_cv.py) зі збереженням 100% зворотної сумісності (`3-arg` і `5-arg` сигнатури `update()`, а також `calibrate_interval()` / `adjust_interval()`).
- **ACI-CQR Стрес-Тест 2.2× Шоку Волатильності (σ: 1.0 → 2.2 на t=500, target=0.80, n_post=440):**
  - Без калібрування (`raw_cov_80`): **`0.4591`** (`< 0.60`);
  - Із [`AdaptiveConformalCalibrator`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/purged_cv.py) (`gamma=0.03`, `window=100`): **`0.8068`** (`0.76 <= cov <= 0.84`).
- **Скорингові метрики та `run_purged_walk_forward_baseline`:** реалізовано `pinball_loss`, `crps_from_quantiles`, `brier_score`, `log_loss`, `expected_calibration_error`, `interval_coverage`, `CalibrationMetrics` і `compute_calibration_metrics`.

---

## 3. `ScenarioEngine` (`EV_net_bps`), VST vs Mainnet Паритет та Інтеграція в Оркестратор
У [`src/quantum_edge_ml/forecasting/scenario_engine.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/scenario_engine.py) та контрактах [`optimization.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/optimization.py) (`ScenarioEvalV1`, `SymbolScenariosV1`, `HoldBlockerCode.NEGATIVE_EV_NET`) реалізовано детермінований розрахунок чистого математичного очікування:

| Режим / Майданчик | Символ | Спред (bps) | `rt_cost_market_bps` | `rt_cost_limit_bps` | `ev_net_market_bps` | `ev_net_limit_filled_bps` | `ev_uncond_limit_bps` | Рекомендація |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`BINGX_VST`** (Demo) | `LINKUSDT` | 25.00 | 39.00 | 21.50 | **+6.32** | **+23.82** | **+17.15** | **`LIMIT`** |
| **`BINGX_MAINNET`** | `BTCUSDT` | 0.35 | 14.35 | 9.18 | **+30.97** | **+36.15** | **+26.03** | **`MARKET`** |

*(Параметри порівняння: `LONG`, `p_bull=0.62`, `p_bear=0.23`, `p_side=0.15`, `tp_bps=90.0`, `sl_bps=45.0`, `funding_8h_bps=1.0`, `hold_hours=1.0`, `limit_fill_prob=0.72`.)*

- **Stage-2 Negative-EV Pre-Filter ([`deterministic_orchestrator.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/deterministic_orchestrator.py)):** при `enable_scenario_ev_pre_filter=True`, якщо `ScenarioEngine` оцінює `best_ev_bps < 0.0` по обох напрямках для символу без відкритої позиції, LLM Stage 2 не викликається (`tr.stages == ["stage1_screen"]`), а рішення фіксується як `HOLD` із `validator_reason="SCENARIO_EV_PREFILTER_HOLD"` і `hold_blocker_code=HoldBlockerCode.NEGATIVE_EV_NET`.
- **Передача реального `EV_net_bps` у `HTFAlignmentGate`:** `DeterministicTradingOrchestrator` передає обчислений `best_ev_bps` вибраного напрямку у `evaluate_htf_alignment_gate()` замість захардкодженої оцінки.
- **Компактні рядки `SCEN_V1` та бюджети SP-токенів ([`prefix_context_assembler.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/prefix_context_assembler.py)):**
  - `P0 = 4,963` (`>= 4,096`)
  - `P1 = 1,720`
  - `P0 + P1 = 6,683` (`<= 7,500`)
  - `P2_S2 = 4,131` (`>= 2,050`)

---

## 4. Ізольовані Shadow-Only TSFM Адаптери & Disagreement (QE-08)
У [`src/quantum_edge_ml/forecasting/tsfm_shadow.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/tsfm_shadow.py) реалізовано:
- **`Chronos2ShadowAdapter`**, **`TimesFM25ShadowAdapter`**, **`KronosSmallShadowAdapter`**, **`TSFMShadowManager`** та **`TSFMShadowResult`**: ізольовані адаптери, що не змінюють живих торгових ордерів чи розміру позицій.
- **`check_cuda_vram_guard(max_vram_mib=7372)`:** перед і під час CUDA-інференсу перевіряє споживання VRAM; при перевищенні 7,372 MiB (тестовано на 7,950 MiB) повертає `status="OOM_GUARD"` замість падіння процесу.
- **`compute_ensemble_disagreement()` та телеметрія:** порівнює медіанний зсув і знак `shadow_q50` відносно `lgbm_q50_bps` / `lgbm_iqr_bps` (при конфлікті знаків виставляє `HIGH` ≥ 0.65); результати `disagreement_level` / `disagreement_score` транслюються у [`run_vst_session.py`](file:///home/layman/QuantumEdge/tools/run_vst_session.py) та [`qe_briefing.py`](file:///home/layman/QuantumEdge/tools/qe_briefing.py).
- **`evaluate_tsfm_promotion_gate()`:** суворий гейт допуску в production (відхиляє моделі без статистичного покращення `CRPS`, `Pinball` та `Brier`).

---

## 5. Результати Офлайн-Бенчмарку (`tools/benchmark_tsfm_shadow.py --synthetic`)
Вивід команди `.venv/bin/python tools/benchmark_tsfm_shadow.py --synthetic`:
```text
BENCHMARK_BASELINE | n_bars=600 folds=4 eval_n=476 CRPS=36.3223 PinballMean=16.0692 Pinball(10/50/90)=10.948/24.437/12.823 Brier=0.2424 LogLoss=0.6883 ECE=0.0866 Coverage80=0.7899 (raw=0.6681)
SHADOW_ADAPTER | chronos-2 | device=cpu | status=UNAVAILABLE | latency_ms=0.08 | peak_vram_mib=0.0
SHADOW_ADAPTER | timesfm-2.5-200m | device=cpu | status=UNAVAILABLE | latency_ms=0.04 | peak_vram_mib=0.0
SHADOW_ADAPTER | kronos-small | device=cpu | status=UNAVAILABLE | latency_ms=0.03 | peak_vram_mib=0.0
PROMOTION_VERDICT | promote=False | reason=NO_SHADOW_TSFM_PACKAGES_INSTALLED_FAIL_SOFT
```
На 600 синтетичних барах (4 walk-forward фолди, `eval_n=476`) ACI-CQR піднімає емпіричне 80% покриття базової LightGBM моделі з `0.6681` (raw) до **`0.7899`** (`ECE=0.0866`, `CRPS=36.3223`), тоді як неінстальовані TSFM-пакети (`INSTALLED_TSFM_PACKAGES=NONE`) детерміновано відпрацьовують `UNAVAILABLE` і блокують promotion.

---

## 6. Підсумки Верифікації (Offline Verification Suite)
- **`compileall`:** `.venv/bin/python -m compileall -q src/quantum_edge_core src/quantum_edge_ml tools/benchmark_tsfm_shadow.py tools/run_vst_session.py tools/qe_briefing.py tests/test_qe07_qe08_cv_scenario_tsfm.py` → **PASS** (`COMPILEALL=PASS`).
- **Нові тести QE-07 + QE-08 ([`tests/test_qe07_qe08_cv_scenario_tsfm.py`](file:///home/layman/QuantumEdge/tests/test_qe07_qe08_cv_scenario_tsfm.py)):** **`6 passed in 10.94s`** (`0 failed`).
- **25-файловий офлайн регресійний прогін (`--hypothesis-seed=42`):** усі 25 модулів QuantumEdge Hybrid (`test_account_rest_snapshot.py`, `test_analytics_enrichment.py`, `test_antigravity_bridge_verifier.py`, `test_bingx_intent_and_safety.py`, `test_bingx_vst_harness_cli.py`, `test_full_context_and_bridge.py`, `test_lean_execution_core.py`, `test_live_vst_fixes.py`, `test_phase0`..`test_phase9`, `test_qe04`..`test_qe07_qe08`, `test_sync_report_to_gdrive.py`, `test_zero_duplication_guards.py`) завершилися з **`exit code 0`** (`190 dots` / `0 failures`).
- **Зауваження щодо позаконтурного legacy-тесту:** при запуску невідфільтрованої директорії `tests/` legacy `tests/test_iron_lock_removal.py` (який звертається до `localhost:9000` QuestDB і викликає un-awaited `BotEngine.handle_supervisor_command`) не належить до контуру Hybrid і не входить до 25-файлового регресійного набору.
