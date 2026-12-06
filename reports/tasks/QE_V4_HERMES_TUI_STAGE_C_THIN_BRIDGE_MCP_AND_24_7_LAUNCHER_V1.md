# QuantumEdge v4.0 · Stage C

## 1. Обсяг

Завдання `QE_V4_HERMES_TUI_STAGE_C_THIN_BRIDGE_MCP_AND_24_7_LAUNCHER_V1` виконано поверх `a240b7c634d2261bbf177eca2f50fd261d60ad1e` на гілці `feat/qe-v4-hermes-lock-unwind`. Уся верифікація пройшла офлайн з паперовим виконавцем і loopback HTTP. Викликів біржі, провайдерів моделей, AGY та Codex CLI було 0. Глобальний профіль Hermes залишився недоторканим.

## 2. Закриття дефектів watcher-а

У журналі Stage B зафіксовано `bingx_vst_adapter.py:1665`, де адаптер очікував список у `data` відповіді income history. Watcher приймає вкладений список і звичайний список через наявний VST-клієнт і REST wrapper. До-сесійні філи та фандинг пропускаються, а окремі записи без комісії, даних для обчислення PnL, валідного timestamp чи ідентифікатора фандингу потрапляють у той самий SQLite-карантин із кодом причини. Тести перевірили збереження валідних записів поруч із пошкодженими й нуль помилок реконсиліації на повторних тіках. [position_protection.py](../../src/quantum_edge_core/execution/position_protection.py)

Watcher оновлює BBO для активних символів і замків із дозволеного Hub depth або адаптера BingX VST. Мінімальний інтервал між REST-спробами для символу становить 4,5 с. Вік BBO лімітується 5 с для WebSocket і 15 с для VST REST, ATR може використовуватись до 20 хв. Дійсно застарілі дані залишають `STALE_OR_MISSING_BBO` і блокують штатні DDN-кроки. [run_vst_session.py](../../tools/run_vst_session.py)

## 3. Міст політик і режим зовнішнього директора

Сервер слухає лише `127.0.0.1`. Для всіх запитів потрібен випадковий 32-байтовий токен із файлу `0600`. Розмір зрізу обмежено 12 000 ASCII-байт. Мутації перевіряють актуальність snapshot ID, ліміт 6 запитів за 60 с і ключ ідемпотентності в RAM. Кеш зберігає до 1000 ключів до години, а ордери також мають детермінований ID для чинного журналу заявок. Повторне використання ключа з іншими аргументами дає конфлікт.

`SET_LOCK_POLICY` перевіряє lock ID, sequence, TTL і фінансові умови через `LockPolicyValidator`. `SUBMIT_TRADE_INTENT` використовує той самий `HarnessBridge → LeanExecutor → LeanRiskGuard`. Pause блокує нові стратегічні входи, зберігаючи незалежний захист watcher-а. Режим `external-tui` публікує дані й прогнози в RAM без внутрішніх викликів LLM. Штатний native `qe_tui` і далі читає зведення сесії та стан watcher-а. [policy_bridge.py](../../src/quantum_edge_core/orchestrator/policy_bridge.py)

## 4. MCP та бюджет профілю

У subprocess-тесті протокол stdio погодився на версію клієнта, повернув рівно `qe_get_snapshot` і `qe_submit_policy` та проксіював обидва виклики до локального сервера. Профіль дозволяє лише MCP QuantumEdge для CLI і TUI. Toolsets terminal, file, web, browser та skills вимкнені.

| Компонент | Оцінка SP-токенів |
| --- | ---: |
| SOUL | 888 |
| MEMORY | 178 |
| USER | 119 |
| Дві схеми MCP | 519 |
| Разом | 1704 |

Це результат локального детермінованого оцінювача для файлів і схем. Він не включає системний текст, який встановлена версія Hermes чи провайдер можуть додавати самостійно. Лаунчер перевірено в режимі `--check-only`. Трасування файлових системних викликів дало 0 звернень до глобального профілю, а тест на контрольному профілі відхилив прямий шлях і симлінк. Інтерактивний Hermes і модельний маршрут запуску залишаються предметом контрольного тесту. [qe_hermes_mcp_server.py](../../tools/qe_hermes_mcp_server.py) · [run_hermes_tui_director.sh](../../tools/run_hermes_tui_director.sh)

## 5. Запуск у двох терміналах

Термінал 1, єдина сесія BingX VST. Після завершення за сигналом `--close-on-exit` виконує штатне закриття позицій зі scope.

```bash
cd /home/layman/QuantumEdge
mkdir -p runtime/hermes_director_session
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python tools/run_vst_session.py \
  --live-vst --director-mode external-tui --policy-bridge-port 8765 \
  --trading-style shark-lock-ddn --margin-mode CROSS --transport mock \
  --symbols BNBUSDT,LINKUSDT,SUIUSDT --fail-on-foreign-positions \
  --run-until-stopped --cycle-interval-sec 60 --protection-interval-sec 5 \
  --protection-idle-interval-sec 5 --max-leverage 25 --shark-margin-vst 400 \
  --ledger-db runtime/hermes_director_session/usage.sqlite3 \
  --order-ledger-db runtime/hermes_director_session/lean_orders.sqlite3 \
  --thesis-db runtime/hermes_director_session/thesis.sqlite3 \
  --journal-path runtime/hermes_director_session/journal.jsonl \
  --event-log-path runtime/hermes_director_session/events.jsonl --close-on-exit
```

Термінал 2, підготовка ізольованого профілю та інтерактивний директор. Конфігурація доступу до моделі має бути надана для ізольованого процесу. Лаунчер не копіює глобальний профіль Hermes. Детермінований daemon продовжує працювати між ходами інтерактивного TUI.

```bash
cd /home/layman/QuantumEdge
env -u HERMES_HOME tools/run_hermes_tui_director.sh --check-only --bridge-port 8765
tools/run_hermes_tui_director.sh --model google/gemini-4-hydrogen --bridge-port 8765
```

## 6. Регресія

`compileall` і `bash -n` пройшли. Цільовий набір дав `35 passed`, включно з усіма п’ятьма AST-гардами. Повний прогін 50 файлів активного ядра дав `341 passed, 1 skipped, 2 deselected, 0 failed` із заданими виключеннями. Чинні тестові стоп-умови й суворий VST lock перевірено без біржових викликів.

### Доповнення · локальний Antigravity-проксі

Для Hermes TUI використовуйте `provider=custom`, `http://127.0.0.1:8045/v1` і `gemini-4-hydrogen-medium`. Ця команда замінює попередній приклад запуску з ідентифікатором моделі `google/gemini-4-hydrogen`. Лаунчер створює в ізольованому профілі конфіг і файл оточення з правами `0600`, очищає обидва списки fallback та встановлює службове значення для OpenAI-сумісного клієнта. Авторизацію Gemini виконує Antigravity за проксі. Офлайн-перевірка `--check-only` виконує лише локальний `GET /v1/models`, а `--skip-proxy-check` вимикає цей запит.

**Термінал 1 · QuantumEdge VST**

```bash
cd /home/layman/QuantumEdge
mkdir -p runtime/hermes_director_session
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python tools/run_vst_session.py \
  --live-vst --director-mode external-tui --policy-bridge-port 8765 \
  --trading-style shark-lock-ddn --margin-mode CROSS --transport mock \
  --symbols BNBUSDT,LINKUSDT,SUIUSDT --fail-on-foreign-positions \
  --run-until-stopped --cycle-interval-sec 60 --protection-interval-sec 5 \
  --protection-idle-interval-sec 5 --max-leverage 25 --shark-margin-vst 400 \
  --ledger-db runtime/hermes_director_session/usage.sqlite3 \
  --order-ledger-db runtime/hermes_director_session/lean_orders.sqlite3 \
  --thesis-db runtime/hermes_director_session/thesis.sqlite3 \
  --journal-path runtime/hermes_director_session/journal.jsonl \
  --event-log-path runtime/hermes_director_session/events.jsonl --close-on-exit
```

**Термінал 2 · Antigravity OpenAI proxy**

```bash
cd /home/layman/QuantumEdge
PYTHONPATH=src:. .venv/bin/python -m tools.agy_openai_proxy \
  --host 127.0.0.1 --port 8045 --default-model gemini-4-hydrogen-medium
```

**Термінал 3 · ізольований Hermes TUI**

```bash
cd /home/layman/QuantumEdge
env -u HERMES_HOME tools/run_hermes_tui_director.sh --check-only
tools/run_hermes_tui_director.sh --provider custom \
  --base-url http://127.0.0.1:8045/v1 --model gemini-4-hydrogen-medium --bridge-port 8765
```

Офлайн-тести перевірили конфіг, права файлів і маршрут `/v1/models` на тестовому loopback-сервері. Статичний бюджет профілю становить 1 704 оцінкові SP-токени. Живий запит до моделі або запуск TUI не виконувалися.
