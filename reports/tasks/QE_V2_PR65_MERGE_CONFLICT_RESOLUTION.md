# PR #65 — інтеграція origin/main у V2

Merge-коміт `bdb6b1805ff5937cefdbcf97524e48e24afbd3b1` має батьків V2 `92c564492a6daf67a48555d3e0051baa878b3705` та main `94be91c6f03e631f5fa2f0aee60d6e2a4acc7d7e`. До злиття лінії містили 37 і 12 унікальних комітів відповідно. Десять із 12 main-комітів мають patch-equivalent у V2 за `git rev-list --cherry-pick`; два інші — recovery `fd86f30` і security/report `94be91c`. Це свідчення еквівалентності патчів, а не повна доказова перевірка кожного runtime-шляху.

| Конфліктний файл | Main | V2 | Рішення |
|---|---|---|---|
| .gitignore | recovery-ігнори та *.sqlite3 | GGUF, локальні runtime та секрети | об’єднано правила; GGUF перевірено git check-ignore |
| contracts/__init__.py | експорт lean-контрактів | експорт розширених контрактів | V2, що містить активні контракти |
| contracts/lean.py | lean та виправлення CLOSE | розширення схем V2 | V2, перевірено повною регресією |
| execution/__init__.py | експорт execution і analytics | V2-поверхня execution | V2 |
| execution/analytics_enricher.py | liqmap, orderflow, composite | ті самі контури та пізніші ознаки | V2 |
| execution/bingx_vst_adapter.py | VST, triggerPrice і analytics | це та entry_only, venue, захист позицій | V2 |
| execution/full_market_context.py | повний контекст і SL/TP | розширений контекст V2 | V2 |
| execution/lean_executor.py | lean execution і SL/TP | V2 execution та FSM | V2 |
| execution/order_ledger.py | SQLite ledger | ledger та OrderThesisFSMStore | V2 |
| execution/risk_guard.py | правила ризику, XRP | розширений V2 risk guard | V2 |
| telegram_notifier.py | санітизований варіант | попередній варіант із hardcoded credential | безпечна версія main, значення не виводилося |
| tools/agy_openai_proxy.py | проксі, timeout і SSE | розширений V2 proxy | V2 |
| tools/qe_harness_cli.py | VST CLI та analytics | розширений V2 CLI | V2 |

Коміти main також збережені як історія другого батька. Security-коміт додав ігнор SQLite і звіт QE_DIAG_01; версію Telegram з main перевірено через AST без друку токенів. Застарілий токен присутній в історії батьківського коміту, тому очищення поточного файла саме по собі не є відкликанням облікових даних. Перевірено наявність у V2 обробки triggerPrice, XRP, reduceOnly, timeout/SSE та аналітичних модулів. Обидва звіти PR і readiness збережені поза merge-комітом і додаються окремим документаційним комітом.

Compileall і git diff --check пройшли. Швидка перевірка: 14 passed; повний набір 28 файлів: 213 passed, 1 попередження Hypothesis про правила збору .hypothesis, 0 failed. Zero Duplication Guards пройшли. Реальні біржові запити, agy CLI і рестарти сервісів у цьому завданні не виконувалися. GGUF залишається ігнорованим і не доданий до Git.
