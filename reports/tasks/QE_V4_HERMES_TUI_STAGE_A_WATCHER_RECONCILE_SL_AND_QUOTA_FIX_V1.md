# QuantumEdge v4.0 · Stage A

## 1. Обсяг і базова версія

Завдання `QE_V4_HERMES_TUI_STAGE_A_WATCHER_RECONCILE_SL_AND_QUOTA_FIX_V1` виконано поверх `c843c5210ba551ea2a75fbaa833b116bbf913645` у `feat/qe-v4-hermes-lock-unwind`. Змінено п’ять виробничих файлів у дозволеному scope. `REAL_TRADING=false`. Викликів AGY CLI, Codex CLI, біржі та провайдерів моделей під час реалізації і тестів було 0. Сервіси не перезапускались.

## 2. Спостережуваність watcher-а та ринкові дані

Watcher окремо рахує спроби, завершені тіки, помилки тіків та збої реконсиліації. Помилка обліку не перериває захист. `WATCHER_ERROR` фіксує клас винятку й кадри стека без тексту винятку при першій помилці або зміні класу. [position_protection.py:538](../../src/quantum_edge_core/execution/position_protection.py#L538) · [run_vst_session.py:894](../../tools/run_vst_session.py#L894)

ATR 15m надходить із передзавантаженого контексту. BBO береться зі свіжого дозволеного Hub depth або зі стакана VST через чинний rate limiter. Прострочені чи відсутні котировки дають `STALE_OR_MISSING_BBO` і блокують штатні DDN-кроки. Скасування простроченої заявки та незалежні аварійні умови зберігаються. [run_vst_session.py:794](../../tools/run_vst_session.py#L794)

## 3. Реконсиліація та карантин

Нормалізація передує дедуплікації. Коли біржового ID немає, резервний ключ містить order ID, час, напрямок, кількість і ціну. Сторона відновлюється за точним зв’язком з ордером у ledger або за entry ID у FSM. Невизначений запис переходить у `lock_fill_quarantine` у тій самій SQLite. Повторна обробка з новими даними може вивести його з карантину. Нульовий timestamp відкриття дає нульовий вік замка. [bingx_vst_adapter.py:1588](../../src/quantum_edge_core/execution/bingx_vst_adapter.py#L1588) · [position_protection.py:1130](../../src/quantum_edge_core/execution/position_protection.py#L1130)

Два записи без біржового ID, які збігаються за всіма полями резервного ключа, неможливо надійно відрізнити від повторної доставки.

## 4. Геометрія аварійного SL

Для первинної ноги у `shark-lock-ddn` вузький стоп розширюється до `max(2 × H_bps, 120 bps)` з округленням назовні до тіку. Сайзер отримує скоригований SL. Decision audit фіксує початковий SL, скориговану ціну та H. [risk_guard.py:17](../../src/quantum_edge_core/execution/risk_guard.py#L17) · [deterministic_orchestrator.py:2207](../../src/quantum_edge_core/orchestrator/deterministic_orchestrator.py#L2207)

| Символ | SL пілоту, bps | H, bps | Новий мінімум SL, bps |
| --- | ---: | ---: | ---: |
| LINKUSDT | 47.44 | 93.44 | 186.88 |
| BNBUSDT | 60.27 | 92.59 | 185.18 |
| SUIUSDT | 104.57 | 116.37 | 232.74 |

Ціновий запас дає watcher-у можливість подати хедж. Порядок виконання під час гепу, затримки даних або відмови PostOnly потребує перевірки у VST.

## 5. Stage-2 та моделі

Вільна нога більше не перебиває валідний ринковий HOLD. `SINGLE_LEG` із нульовою датою закінчення policy без матеріальних сигналів не дає `POLICY_EXPIRED`. П’ятихвилинний cooldown на символ допускає повторну ескалацію при зміні BTC-конфлікту, переході порога банку або зростанні боргу щонайменше на 25%. Decision audit містить дію та блокер Stage-1 і причину Stage-2. Старт і звіт відображають конфігуровані ролі моделей, а звіт також містить моделі, зареєстровані в UsageLedger. [deterministic_orchestrator.py:1300](../../src/quantum_edge_core/orchestrator/deterministic_orchestrator.py#L1300) · [run_vst_session.py:301](../../tools/run_vst_session.py#L301)

## 6. Офлайн-верифікація

- `compileall` пройшов.
- Цільова регресія `34 passed`, включно з 5 AST-гардами дедуплікації.
- Повна регресія активного ядра (49 файлів) `334 passed, 1 skipped, 2 deselected, 0 failed`. Використано попередній набір файлів активного ядра та задані виключення тестів.
- У мок-сесії перевірено назву `gemini-4-hydrogen-medium` у консолі, `SESSION_START` та Markdown. Десять послідовних Stage-1 HOLD дали нуль викликів Stage-2.
- Наступний етап `QE_V4_HERMES_TUI_STAGE_B_1H_CONTROL_VST_AND_NATIVE_TUI_CHECK`.
