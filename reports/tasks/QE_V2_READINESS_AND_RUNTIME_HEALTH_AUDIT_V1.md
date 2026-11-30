# QuantumEdge v2.0 — аудит готовності та стану runtime

**Вердикт: NO_GO для 20-хвилинної VST-канарки.** Аутентифікований стан рахунку не встановлено. Команда status завершилася з `AuthenticationError: bingx requires "apiKey" credential`. Доступних змінних BingX у середовищі не було, а завантаження dotenv було вимкнено відповідно до заборони читати .env. Баланс, кількість позицій та ордерів невідомі. Мутацій біржі не виконувалося.

До перевірки локально була гілка main на 94be91c6f03e631f5fa2f0aee60d6e2a4acc7d7e, робоче дерево було чистим. Після fetch виконано switch на feat/qe-v2-11-12-attribution-arena-systemd на 92c564492a6daf67a48555d3e0051baa878b3705, що збігається з origin. Гілка на 37 комітів попереду origin/main, а origin/feat/qe-direct-cli-sizer-session є її предком.

Скрипт deploy/scripts/start_local_llm.sh присутній, executable, має LF та проходить bash -n. Усі п’ять запитаних CLI, два TUI і чотири systemd-шаблони присутні. У venv доступні rich, httpx, zmq, ccxt, lightgbm, pydantic, scipy і arch. llama-server 1.1.0-dev build 12774 бачить CUDA0 NVIDIA GeForce RTX 4060. GGUF має 2 740 937 888 байтів та ігнорується Git.

Після запуску на вільному порту health повернув ok. nvidia-smi зафіксував 3 678 / 8 188 MiB і 38 °C. Один локальний запит через oneOf JSON Schema повернув валідне рішення HOLD без тегів think за 2 678,66 мс. Тестовий сервер отримав SIGTERM, завершився, порт 8081 знову вільний. Це одинична перевірка функціональності, не вимірювання p95.

Compileall, обидва TUI --once і синтетичні CLI атрибуції та арени завершилися успішно. Цільова регресія — 24 passed, 1 попередження Hypothesis щодо збору каталогу .hypothesis, зокрема всі 5 AST-сторожів пройшли. Тимчасові артефакти перевірки збережено в /dev/shm/quantumedge/. Код не змінювався, комітів і push не було. Для повторної перевірки FLAT потрібні VST-облікові дані, передані в середовищі без читання .env, та окреме виконання read-only status.
