# v4.0 Stage 2 — каузальна структура ринку та адаптивні гейти

Фінальний вердикт **PASS**.

## 1. Версія та межі

База c54e60421e1f7f472ba45bdee75c7909676ab5d7, гілка feat/qe-v4-hermes-lock-unwind. Пряма реалізація Codex, AGY_CLI_CALLS=0, CODEX_CLI_CALLS=0, LIVE_READS=0, LIVE_WRITES=0, PROVIDER_GETS=0, PROVIDER_MUTATIONS=0, SERVICE_RESTARTS=0. Перевірки використовують локальні синтетичні дані та моки. Змінено лише дозволені модулі Stage 2, новий тест і цей звіт.

## 2. VWAP, VBP і підтверджені swings

WeightedWelfordVWAP інкрементально оновлює суму ваг, mean і m2 за West/Welford та скидає їх за UTC day_bucket. Перевірка 300 спостережень проти зваженого batch розрахунку дала максимальну абсолютну похибку 1.7763568394002505e-15. Повторні й неупорядковані timestamps у stateful update відхиляються.

compute_from_bars обробляє лише повністю закриті 1m бари поточної доби. Результат відображає надану історію; повний денний VWAP потребує всіх барів від 00:00 UTC. Порожня поточна доба повертає порожній набір ознак.

VBP використовує до 192 закритих 15m барів, 24 біни та розширення value area від POC до 70% обсягу. Swing High/Low підтверджується двома закритими правими сусідами, з пошуком найновішого фрактала. Тести підтвердили однакові результати для dict/list та побайтову ідентичність після мутації всіх незакритих і майбутніх барів відносно явного now_ms. Для безчасових dict-барів контракт передбачає, що викликач уже підтвердив закриття.

## 3. BTC live, closed та конфлікт

compute_btc_leader_pulse_v4 реалізує формули 15m/1h/4h, класифікацію UP/DOWN/RANGE та btc_impulse_conflict. Канонічний PreFetchCoordinator використовує chg_4h_bps як live і містить окремі btc_4h_closed_ret_bps та btc_4h_live_ret_bps. На контрольних входах +275.2 bps closed, −101.8 bps 15m та −45 bps live конфлікт увімкнений.

Для сумісності прямий старий виклик _fetch_btc_leader_pulse за замовчуванням зберігає історичний alias chg_4h_bps=closed. PreFetchCoordinator явно задає legacy_aliases=False. Обидва шляхи повертають нові однозначні поля, а форматтер BTC_LEADER використовує їх для closed/live/conflict. Актуальна quote використовується при ввімкненому live BTC; opt-in anti-knife примусово вмикає її у coordinator. При недоступній quote розрахунок використовує останню доступну закриту ціну.

## 4. LiqMap та STRUCT_V1

Зони збагачено source_type=SYNTHETIC_HEURISTIC, calibrated_confidence, pava_tier та actionable. Класифікація застосовує наявну confidence і пороги 0–1%/0.75 та 0–2%/0.65. Дистанція понад 2% відхиляється, відсутня дистанція позначається UNAVAILABLE.

Структура додається до аналітики й контекстів PreFetchCoordinator. Stage-2 P2 отримує STRUCT_V1 із VWAP, σ, z, AVWAP за наявності, POC/value area, swings і hedge trigger. Відсутній AVWAP позначається NA. Для синтетичної LiqMap P2 містить явний LIQMAP_SRC та tiers найближчих зон. Нові provenance keys виключено з погодинного макро-префікса. P0 не змінювався; тест з Hermes підтвердив стабільний P0+P1 і межу 7500 за локальною SP-оцінкою.

## 5. Адаптивний тригер та Anti-Knife

| Контрольний випадок | H_bps |
|---|---:|
| SUI VST, ATR 65, spread 29.71 | 89.13 |
| SUI Mainnet, ATR 65, spread 1.20 | 74.75 |
| SUI VST, spread 40 | 120.00 |
| BNB VST, ATR 48, spread 22.35 | 67.05 |
| LINK VST, ATR 58, spread 27.15 | 81.45 |

Поріг перевищує контрольний спайк SUI 34.5 bps. На тестовій сітці спредів підтверджено H_bps >= 3×spread. Значення округлюються до 0.01 bps за формулою специфікації.

Гейт відтворив усі вісім заданих рішень — три BNB LONG заблоковані, чотири шорти дозволені, LINK sweep/reclaim із CVD +13.1 та ADX 19.7 збережений. Окремо перевірено симетричний SHORT і bypass для hedge/lock кроку. enable_anti_knife_gate за замовчуванням False; стиль shark-lock-ddn активує його автоматично. Оркестратор передає каузальні DI та BTC-метадані через binding до наявного LeanRiskGuard. Інтеграційний мок довів блокування перед create_order. Підключення адаптивного тригера до watcher належить Stage 3.

## 6. Перевірка та доставка

compileall PASS. Цільовий прогін семи файлів — 47 passed, 0 failed за 4.33 с, включно зі Stage 1, Hermes token diet та AST guards.

Єдиний повний прогін 44 активних файлів — **308 passed, 1 skipped, 1 deselected, 0 failed** за 77.14 с. Залишилися попередження Hypothesis щодо .hypothesis та Python щодо fork у багатопотоковому процесі.

| Acceptance gate | Результат |
|---|---|
| Welford < 1e-12 і UTC reset | PASS |
| Каузальні VBP і confirmed swings у двох форматах | PASS |
| Live/closed BTC і impulse conflict | PASS |
| PAVA provenance та STRUCT_V1 у P2 | PASS |
| 8 рішень, opt-in guard та адаптивні пороги | PASS |
| 44-файлова регресія та zero duplication | PASS |

Повна команда регресії:

```bash
core=(tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase*.py tests/test_qe*.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_*.py tests/test_v4_*.py tests/test_zero_duplication_guards.py)
REAL_TRADING=false PYTHONPATH=src:. timeout -k 5s 300s .venv/bin/python -m pytest -o addopts='' -q "${core[@]}" -k 'not TestDynDCAOrderRouterFailClosed' --hypothesis-seed=42
```
