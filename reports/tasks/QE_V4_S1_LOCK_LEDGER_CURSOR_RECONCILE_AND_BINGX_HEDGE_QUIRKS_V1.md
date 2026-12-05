# v4.0 Stage 1 — LockLedger та BingX Hedge

## 1. Версія, межі й статус

База fe28c938ac258713173da6c00e6221da45770827, гілка feat/qe-v4-hermes-lock-unwind. Виконано пряме офлайн-впровадження Codex. AGY_CLI_CALLS=0, CODEX_CLI_CALLS=0, LIVE_READS=0, LIVE_WRITES=0, SERVICE_RESTARTS=0. Попередні untracked звіти збережено.

Фінальний вердикт **PASS**. У S1B поверх 23e738f52249fdad698a1d432d3b46973c8aae7f власник дозволив узгодити Hedge wire assertions у чотирьох тестових файлах. Усі шість раніше відхилених сценаріїв проходять. SOURCE_CODE_MODIFIED=false.

## 2. Бухгалтерський контракт

LockLedgerV1 використовує канонічний OrderLedger, його lock та SQLite connection. Таблиці lock_groups і lock_cashflow_events працюють у тому самому файлі з WAL, synchronous=NORMAL та temp_store=MEMORY. Файлова та :memory: конфігурації перевірені. Перед cashflow потрібний ensure_lock_group; реконсиліатор забезпечує цей виклик.

Кожна подія, її вплив на реалізований результат, банк, funding, комісії та запис у closed_trades комітяться однією транзакцією. Повторний exchange ID не змінює облік. Банк резервується під BEGIN IMMEDIATE, перевірено двома конкурентними connection. Snapshot розрізняє P_mark, P_liq, борг, delta_0 та delta_g. CrossRisk використовує валовий номінал обох ніг.

## 3. Контрольний SUI і закон збереження

| Профіль | P_liq до | P_liq після 5 978 SUI | C_exit до | C_exit після |
|---|---:|---:|---:|---:|
| VST, spread 28, slip 2 bps | -352.11554532 | -345.08027624 | 93.41654532 | 85.64072160 |
| Mainnet, spread 1, slip 0.5 bps | -285.38944152 | -283.90833224 | 26.69044152 | 24.46877760 |

Точні значення обчислено з невокруглених величин формули. Незначні відмінності останніх знаків від проміжно округлених чисел специфікації зникають при відображенні до копійок. Trim не створює прибуток. Максимальна похибка U+R у контрольному прогоні 300 Hypothesis-прикладів із seed 42 становила 1.2505552149377763e-12 VST. Банк і борг залишаються невід’ємними, обсяг trim обмежений бюджетом та 25% ноги, валовий номінал і C_exit зменшуються.

## 4. Реконсиліація та завершення сесії

Пагінація fetch із limit=200 повертає перекривні сторінки з дедуплікацією exchange ID. Повна сторінка без просування timestamp викликає явну помилку, щоб неповний результат не вважався повним. last_reconciled_ts_ms зберігається в lock_groups. Watcher повторно читає від початку сесії, щоб охопити пізно опубліковані події до high-water timestamp. Відсутня комісія або відсутній realized PnL без entry price зберігають подію для повторної спроби через явну помилку.

Синтетично відтворено 10 SUI та 7 LINK харвестів, по одному фінальному закриттю кожного символу та signed funding. Покриття 100%, повторне застосування 0 філів, відхилення від синтетичної equity delta менше 0.01 VST. Це перевірка відтвореного сценарію, фактичні біржові історичні дані 04.12 під час завдання не запитувалися.

closed_trades містить рядки FILL_CLOSE та окремі ENTRY_FEE/FUNDING_FEE для повноти суми фінансових потоків. Споживачі, які рахують кількість угод, мають відбирати FILL_CLOSE. Підсумок PnL сумує усі рухи. Ідентифікатор decision зіставляється з exchange_order_id за наявності запису orders; для знайдених audit rows оновлюється outcome.

У run_vst_session фінальний await reconcile_all_pending_fills розташований після close-on-exit та перед фінальним підсумком. Мережева помилка записується як FINAL_RECONCILE_FAILED і дозволяє зберегти звіт. Eventual consistency біржі може вимагати повторної реконсиліації.

## 5. Протокол BingX

fetch_positions викликається без symbols. Внутрішня семантика reduce-only збережена у mapped intent та last_is_reduce_only виконавця. У Hedge create_order ключ reduceOnly пропущений, а pair side/positionSide задає точну ногу. One-Way helper зберігає reduceOnly. PostOnly та IOC взаємовиключні.

move_vst_stop_loss створює новий ордер до скасування усіх унікальних старих ID, з підтримкою старого old_order_id. За відсутнього нового ID старі стопи залишаються. Watcher передає всі керовані SL своєї ноги. Помилки скасування логуються.

## 6. Перевірка та доставка

compileall PASS. Новий Stage-1 файл — 6 passed, включно з 300 Hypothesis-прикладами, конкурентним резервом, рестартом і пагінацією. AST-гарди пройшли.

S1B цільовий прогін шести файлів — **34 passed**, 0 failed за 4.68 с. Єдиний повний прогін **43 активних файлів** із seed 42 — **301 passed, 1 skipped, 1 deselected, 0 failed** за 76.34 с. Наявні попередження Hypothesis про .hypothesis та Python про fork у багатопотоковому процесі.

Оновлено шість раніше відхилених сценаріїв у tests/test_full_context_and_bridge.py, tests/test_live_vst_fixes.py, tests/test_qe06a_safety_venue_fsm.py і tests/test_v3_shark_cross_hedge_and_agy_fix.py. Сценарій двох входів містить два окремі місця перевірки. Перевіряються відсутність reduceOnly у wire, hedged=True, точні side/positionSide та last_is_reduce_only. Усі перевірки SL/TP, кількості контрактів і послідовності автохеджу збережено. Git diff підтвердив нуль змін у src/ і tools/.

| Acceptance gate | Результат |
|---|---|
| Знакова бухгалтерія, SUI VST/Mainnet, 300 Hypothesis | PASS |
| Ідемпотентний облік філів/funding і рестарт | PASS |
| Unfiltered positions, Hedge wire, PostOnly/IOC, усі старі SL | PASS |
| AST zero duplication | PASS |
| Повна регресія 43 файлів, TOTAL_FAILED=0 | PASS |

Повна команда відтворення:

```bash
core=(tests/test_analytics_enrichment.py tests/test_bingx_intent_and_safety.py tests/test_bingx_vst_harness_cli.py tests/test_codex_direct_transport.py tests/test_full_context_and_bridge.py tests/test_lean_execution_core.py tests/test_live_vst_fixes.py tests/test_phase*.py tests/test_qe*.py tests/test_scalp_hedge_profile.py tests/test_sync_report_to_gdrive.py tests/test_v3_*.py tests/test_v4_*.py tests/test_zero_duplication_guards.py)
REAL_TRADING=false PYTHONPATH=src:. timeout -k 5s 300s .venv/bin/python -m pytest -o addopts='' -q "${core[@]}" -k 'not TestDynDCAOrderRouterFailClosed' --hypothesis-seed=42
```
