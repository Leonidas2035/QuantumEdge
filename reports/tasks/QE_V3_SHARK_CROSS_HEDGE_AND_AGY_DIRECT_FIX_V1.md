# Shark CROSS hedge на BingX VST

## 1. Версія та межі

База `610e7bc2e93f4c276e7b2d360ac2c46d47691ef6`, гілка `feat/qe-v3-p6-sim2live-and-14gates`. Codex виконав реалізацію з дозволу власника. Біржових запитів, викликів AGY та перезапусків сервісів під час розробки — 0. Попередня перевірка AGY підтвердила синтаксис `--print=<prompt>` у коміті `8458662c`.

## 2. Маржа та захист рахунку

Виконавець виставляє CROSSED перед входом та кешує успішний результат для клієнта й символу. Watcher у CROSS використовує біржову ціну ліквідації з порогом 1,5% і поріг просадки 35% від найбільшої спостереженої equity за час роботи процесу. Обов’язкові захисні SL і TP залишаються частиною рішення моделі. У Shark допускається широкий SL та збиток понад 42 VST на ногу.

## 3. Позиції та рішення

FSM резервує сторону транзакційно, враховуючи активні й очікувані ноги у загальному ліміті. Обидва етапи моделі отримують LEGS_AVAIL. За наявної вільної сторони модель отримує Stage-2 навіть після Stage-1 HOLD. Сценарний EV та HTF залишаються у контексті. Мок-тест перевіряє, що HTF-конфлікт допускає вхід з номіналом 25 000 VST, а CLOSE_LONG при −20 VST дає BLOCKED_NO_LOSS_CLOSE_SHARK.

## 4. Робота watcher

За замовчуванням TTL вхідного LIMIT становить 6 хв. При −45 VST watcher може подати зустрічний MARKET на ту саму кількість контрактів із аварійним SL 8% і TP 1%. При оціненому прибутку від 30 VST після витрат на закриття watcher подає reduce-only вихід лише по відповідній стороні. Оцінка витрат включає taker-комісію й половину спреду. Фактичний прибуток залежить від ціни виконання.

## 5. Офлайн-перевірка

compileall пройшов. У шести цільових файлах пройшли 42 тести, включно з перевірками дедуплікації. Перевірено ізоляцію напрямків ордера, пропуск повторного хеджу та відмову від оцінки ізольованої ліквідації у CROSS.
Фінальний вердикт **PASS**. Одноразова регресія 41 активного файлу з seed 42 завершилася за 75,67 с: 290 passed, 1 skipped, 1 deselected, 0 failed.

## 6. Команда 4h VST

Набір аргументів перевірено через build_parser().parse_args(). Запуск виконує оператор. Кожен виклик створює окремий каталог сесії в RAM, а підсумок зберігається у reports/live_4h.

```bash
cd /home/layman/QuantumEdge &&
mkdir -p /dev/shm/quantumedge reports/live_4h &&
run_dir=$(mktemp -d /dev/shm/quantumedge/shark_neon_XXXXXX) &&
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python -m tools.run_vst_session \
  --live-vst --transport agy-direct --trading-style shark-cross-hedge --margin-mode CROSS \
  --stage1-model gemini-4-hydrogen-medium --model gemini-4-neon-high \
  --symbols BNBUSDT,LINKUSDT,SUIUSDT --fail-on-foreign-positions \
  --shark-margin-vst 500 --shark-tp-vst 30 --auto-hedge-loss-vst 45 \
  --max-open-legs 6 --max-leverage 50 --limit-order-ttl-min 6 \
  --duration-minutes 240 --cycle-interval-sec 240 --stage2-timeout 300 --close-on-exit \
  --ledger-db "$run_dir/usage.sqlite" --order-ledger-db "$run_dir/orders.sqlite" \
  --thesis-db "$run_dir/theses.sqlite" --journal-path "$run_dir/journal.jsonl" \
  --event-log-path "$run_dir/events.jsonl" --record-replay "$run_dir/replay.jsonl" \
  --report-out "reports/live_4h/${run_dir##*/}.md"
```
