# QuantumEdge v3.0 · Pre-Gemini 4

## 1. База та режим перевірки

Гілка `feat/qe-v3-p6-sim2live-and-14gates`, базовий коміт `c691cb2f08f4332988f8bf1f5c85b7e75c4c533b`. Верифікація офлайн із моками subprocess і біржі. Викликів інференсу, запитів до біржі та перезапусків сервісів не було. Єдиний виклик бінарника AGY був локальною довідкою `agy --help`.

## 2. Промпти та контекст ринку

P0 описує трендові входи на відкаті й пасивні LIMIT від краю діапазону. Легенда фіксує знаки CVD та imbalance, одиниці MFE/MAE, spread і EV та призначення `BTC_LIQMAP`. На контрольному контексті оцінка SentencePiece становить 5 186 токенів P0, 6 906 токенів P0+P1 при межі 7 500 і 4 178 токенів P2 Stage-2. Обидві стадії отримують `REGIME_HINT=RANGE_EDGE_LIMIT` із напрямом, очікуваним відскоком, часткою виконання та витратами.

## 3. EV, HTF і ризик

Діапазон береться із закритих 15m/1h барів. Бонус відскоку до середини додається до LIMIT EV лише для відповідного краю, зберігаючи спред, комісії, funding і ймовірність виконання. При 25 bps спреду й p_side=0.55 пасивний сценарій проходить до Stage-2 у тесті. Підтверджений флет дає множник 1.0, активний профіль сесії дає 0.65 і до 25x для помірного контртренду, а корельований конфлікт із сильним BTC без власної альфи блокується. Оцінка планового SL для контрольного LINKUSDT у флеті становить 33.63 VST при 50x. Попередні захисти BTC_LIQMAP, приховування CoinGecko basis після 30 секунд і відсікання LIMIT за 15 bps перевірено повторно.

## 4. Розведення AGY і квота

`--stage1-model gemini-4-hydrogen-medium --model gemini-4-neon-high --reuse-session` у VST CLI зберігає точні слаги й окремі сесії. Тест на мок-процесі підтвердив п’ять лічильників токенів, їхні NULL після 429 та повтор після 15 секунд без чужого resume. Явне вичерпання квоти передається в cooldown, а коротке обмеження повторюється з обмеженим backoff і переходить у cooldown, якщо зберігається. У `agy --help` є `--print`, `--sandbox`, `--disable-slash-commands`, `--json-schema` і `--resume`. Загальний вимикач інструментів у довідці відсутній. CLI запитує один JSON-об’єкт і використовує схему, sandbox та вимкнені slash-команди. Поведінка провайдера й фактична економія квоти очікують перевірки на VST.

## 5. Регресія й доставка

`compileall` пройшов. Єдиний повний запуск 40 активних файлів дав 279 passed, 5 failed, 1 skipped і 1 deselected. Причинами були додатковий поріг економії токенів старого тесту і відсутнє поле reasoning у мок-транспорті. Після виправлень розширений цільовий прогін дав **85 passed**, включно з усіма п’ятьма початковими відмовами та AST-гардами. Статус **PARTIAL** фіксує, що повний набір запускали один раз, до фінальних виправлень. Попередні untracked звіти залишено на місці.

## 6. Команда 4h VST

Аргументи перевірено офлайн. Виконання створює новий каталог сесії в RAM.

```bash
cd /home/layman/QuantumEdge
mkdir -p /dev/shm/quantumedge reports/live_4h
run_dir="$(mktemp -d /dev/shm/quantumedge/gemini4_neon_XXXXXX)"
REAL_TRADING=false PYTHONPATH=src:. .venv/bin/python tools/run_vst_session.py \
  --live-vst --transport agy-direct --trading-style arena_standard \
  --stage1-model gemini-4-hydrogen-medium --model gemini-4-neon-high --reuse-session \
  --stage1-timeout 120 --stage2-timeout 300 --quota-cooldown-sec 600 \
  --symbols BNBUSDT,LINKUSDT,SUIUSDT --fail-on-foreign-positions \
  --min-risk-vst 25 --max-risk-vst 40 --max-leverage 50 --limit-order-ttl-min 20 \
  --duration-minutes 240 --cycle-interval-sec 240 --enable-coingecko \
  --event-log-path "$run_dir/events.jsonl" --record-replay "$run_dir/replay.jsonl" \
  --ledger-db "$run_dir/usage_ledger.sqlite3" --order-ledger-db "$run_dir/lean_orders.sqlite3" \
  --thesis-db "$run_dir/thesis_memory.sqlite3" --journal-path "$run_dir/journal.jsonl" \
  --close-on-exit --report-out "reports/live_4h/QE_4H_${run_dir##*/}.md"
```
