# QE_V2_P2_QE06B_MARKET_FEATURES_REAL_OI_STABILIZED_HMM_GJR_AND_HTF_GATE_V1

## 1. Executive Summary & Architectural Invariants
Реалізовано **Phase 2 / Stage QE-06B** Дорожньої карти розвитку QuantumEdge Hybrid v2.0 в існуючому пакеті [`src/quantum_edge_ml/forecasting/`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/__init__.py) та [`src/quantum_edge_core/execution/risk_guard.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/risk_guard.py) без створення паралельних дублікатів (`test_zero_duplication_guards.py` — `5 passed`):
- **Гілка:** `feat/qe-v2-06b-features-hmm-gjr-htf` (від `origin/feat/qe-v2-06a-safety-venue-fsm`, `BASE_SHA=176d0c090a770daeee536db768f02f0db86c53b9`)
- **Профіль ризику власника:** збережено ізольоване плече `max_leverage=50` на всіх трендово-узгоджених (`ALIGNED`) угодах `BNBUSDT`, `LINKUSDT`, `SUIUSDT`.
- **Верифікація:** `188 passed, 1 skipped` у повному 25-файловому офлайн-наборі (0 живих мережевих запитів до BingX/CoinGecko, 0 OAuth `agy` викликів, 0 `pip install`).

---

## 2. Стабілізований `StickyCausalHMM` (`regime_hmm.py`)
У [`src/quantum_edge_ml/forecasting/regime_hmm.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/regime_hmm.py) впроваджено `CausalRegimeOutput` та `StickyCausalHMM`:
- **Каузальні фічі + робастна вінзоризація:** `[log_ret, rolling_vol_12]` із MAD-кліпінгом (`±3.0 * 1.4826 * MAD`) і z-стандартизацією строго за параметрами `fit()` (без перерахунку глобальних статистик на тестовому вікні).
- **Sticky MAP-EM та канонічне впорядкування:** апріор самопереходів `trans_prior = 1 + sticky_kappa * I` (`sticky_kappa=12.0`), підлога дисперсії `min_covar=0.05`, канонічне сортування станів `μ_DOWN < μ_RANGE < μ_UP` (нуль label switching і нуль колапсу `DOWN` у single-bar викид).
- **Строго forward-only фільтр `P(S_t | O_{1:t})`:** ін’єкція шоку `+8σ` на `t >= 250` у 400-барній серії дає `max(|post_base[:250] - post_shock[:250]|) == 0.0`; на трирежимній серії `UP -> RANGE -> DOWN` з `±280 bps` викидами середня `P(DOWN)` у ведмежому сегменті становить **`0.9972`** (`> 0.60`).

---

## 3. Стабілізований `StabilizedGJRGARCH` (`volatility_gjr.py`) та Кап Квантилів `ForecastPipeline`
У [`src/quantum_edge_ml/forecasting/volatility_gjr.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/volatility_gjr.py) та [`pipeline.py`](file:///home/layman/QuantumEdge/src/quantum_edge_ml/forecasting/pipeline.py):
- **Усунення вибухів Student-t Monte-Carlo (`vol=308.2 bps`, `vol_z=+15.24`):** MAD-вінзоризація вхідних `log_rets`, перевірка стаціонарності та невід’ємності параметрів `arch` GJR-GARCH(1,1,1)-t (`convergence_flag == 0`, `0.05 < α + 0.5γ + β < 0.995`) із детермінованим variance-targeted фолбеком `(0.06, 0.08, 0.84)` (`persistence=0.94`).
- **Аналітичний багатокроковий прогноз та стелі:** `var_k = uncond_var + persistence**(k-1) * (var_1 - uncond_var)`, жорстка стеля `sigma_h_bps <= 3.0 * realized_h_bps`, робастний 96-барний медіанно-MAD `vol_zscore` у межах `[-4.0, +4.0]` (на тестовій серії з `±220 bps` шипами: `sigma_h_bps=41.93`, `realized_h_bps=41.85`, `persistence=0.93509`, `vol_zscore=+0.921`).
- **Кап квантилів LightGBM/ACI:** у `ForecastPipeline.predict_bundle()` квантилі `q05..q95` обмежуються діапазоном `[-4.0 * cond_vol_bps, +4.0 * cond_vol_bps]` із збереженням неспадної монотонності.

---

## 4. `MarketFeatureSetV1`, Реальний Каузальний `OI` у `LiqMap` + Дедуплікація та `Rolling BTC-Beta`
- **Контракт [`MarketFeatureSetV1`](file:///home/layman/QuantumEdge/src/quantum_edge_core/contracts/optimization.py#L413-L458):** поля `oi_current`, `oi_delta_1h_pct`, `oi_delta_4h_pct`, `oi_series_points`, `liqmap_used_real_oi`, `beta_to_btc`, `corr_to_btc`, `resid_alpha_last_bps`, `resid_alpha_4h_bps`, `btc_4h_regime`, `btc_4h_p_down`, `btc_4h_p_up` і компактний рядок `FEAT_V1|<SYM>|...` (`68` SP-токенів).
- **RAM-буфер OI та глибина історії ML ([`bingx_vst_adapter.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/bingx_vst_adapter.py)):** потокобезпечний `OiRamHistoryBuffer` (`deque(maxlen=360)` на символ у RAM, 0 записів на SSD, fail-soft warm-start із `fetch_open_interest_history`) та `history_bars_for_ml=300` для `15m`/`1h` у `OhlcvRamTtlCache`.
- **Каузальне вирівнювання OI, реальний OI у LiqMap/Composite та дедуплікація ([`analytics_enricher.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/analytics_enricher.py)):**
  - `align_oi_series_to_ohlcv()` виконує строгий `asof <= bar_ts` пошук без витоку майбутнього (`None` при `< 10` точках);
  - реальний `paired_oi` передається у `build_heatmap(...)` та `calculate_composite_score(...)`;
  - `_deduplicate_liqmap_zones()` об’єднує дубльовані після округлення цінові рівні (зберігаючи максимальні `intensity`/`confidence` і сумуючи обсяг);
  - `compute_btc_beta()` обчислює 96-барні `beta_to_btc`, `corr_to_btc` і 4-годинну ідіосинкратичну альфу `resid_alpha_4h_bps`.

---

## 5. М’який `HTFAlignmentGate` та Скрізна Інтеграція
- У [`src/quantum_edge_core/execution/risk_guard.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/risk_guard.py) реалізовано `HTFAlignmentVerdict` і `evaluate_htf_alignment_gate()` та підключено до `LeanRiskGuard.validate()`:
  - **Трендові або нейтральні входи (`ALIGNED`):** `size_multiplier=1.0`, `max_leverage_cap=50`, `require_limit_order=False` (5/5 трендових `SHORT` на `BTC 4h DOWN` збережено в повному обсязі);
  - **Високобета контртрендові падаючі ножі без власної альфи (`REJECT_HTF_BETA_CONFLICT`):** при `dom_prob >= 0.70`, `beta >= 0.85`, `corr >= 0.55`, відсутності `alpha_ok` (`|ra4h| >= 35 bps`) і `htf_1h_di_aligned` вхід блокується (6/6 контртрендових `LONG` проти `BTC 4h DOWN` відхилено);
  - **Контртрендові сетапи з сильною власною альфою (`COUNTER_TREND_SCALED`):** `size_multiplier=0.35`, `max_leverage_cap=10`, `require_limit_order=True` (застосовується в [`ConvictionPositionSizer`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/position_sizer.py) та [`DeterministicTradingOrchestrator`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/deterministic_orchestrator.py)).
- Виходи (`CLOSE_LONG`, `CLOSE_SHORT`) та `HOLD` ніколи не блокуються гейтом.
- Рядки `FEAT_V1|...` додано в `P2` Stage 1 і Stage 2 у [`PrefixContextAssembler`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/prefix_context_assembler.py) (бюджети збережено: `P0 = 4,949 >= 4,096`, `P0 + P1 = 6,669 <= 7,500`, `P2_S2 = 4,155 >= 2,050`), а телеметрію `htf_status`, `beta`, `ra4h`, `real_oi` виведено у [`tools/run_vst_session.py`](file:///home/layman/QuantumEdge/tools/run_vst_session.py) та [`tools/qe_briefing.py`](file:///home/layman/QuantumEdge/tools/qe_briefing.py).

---

## 6. Підсумки Верифікації (25-File Offline Regression Suite)
- `compileall`: `.venv/bin/python -m compileall -q src/quantum_edge_core src/quantum_edge_ml tools/run_vst_session.py tools/qe_briefing.py tools/qe_harness_cli.py tests/test_qe06b_features_hmm_gjr_htf.py` -> **PASS** (exit code 0).
- Тести QE-06B ([`tests/test_qe06b_features_hmm_gjr_htf.py`](file:///home/layman/QuantumEdge/tests/test_qe06b_features_hmm_gjr_htf.py)): **`5 passed in 4.49s`**.
- Повний 25-файловий регресійний прогін (`--hypothesis-seed=42`): **`188 passed, 1 skipped in 52.42s`** (`TOTAL_FAILED=0`).
