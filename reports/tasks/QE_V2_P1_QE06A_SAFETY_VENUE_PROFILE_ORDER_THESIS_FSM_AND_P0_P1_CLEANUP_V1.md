# QE_V2_P1_QE06A_SAFETY_VENUE_PROFILE_ORDER_THESIS_FSM_AND_P0_P1_CLEANUP_V1

## 1. Executive Summary & Architectural Discipline
Реалізовано **Phase 1 / Stage QE-06A** Дорожньої карти розвитку QuantumEdge Hybrid v2.0 шляхом хірургічної еволюції in-place без дублювання існуючих компонентів (`test_zero_duplication_guards.py` — `5 passed`):
- **Гілка:** `feat/qe-v2-06a-safety-venue-fsm` (від `origin/feat/qe-d2-05-coingecko-intel`, `BASE_SHA=e4f5eda4bad286c1dd3d2498124363d38941b774`)
- **Профіль ризику власника:** збережено ізольоване плече `max_leverage=50` (1,000 VST × 50x = 50,000 VST номіналу на пару) для `BNBUSDT`, `LINKUSDT`, `SUIUSDT`.
- **Активний транспорт:** `AgyDirectCliTransport` без модифікації `google_gemini.py` чи `agy_openai_proxy.py`, 0 живих біржових або OAuth запитів під час верифікації.
- **RAM-First / SSD Protection:** усі SQLite з’єднання в `OrderLedger` та `OrderThesisFSMStore` використовують `apply_sqlite_wal_pragmas()` (`journal_mode=WAL`, `synchronous=NORMAL`, `temp_store=MEMORY`).

---

## 2. Канонічний `VenueProfile` та 50x Ізольована Адаптивна Ліквідація
У [`src/quantum_edge_core/execution/venue_profile.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/venue_profile.py) створено `SymbolSpec`, `VenueProfile` і `build_venue_profile()` (реекспортовано в [`execution/__init__.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/__init__.py)):
- Паритет `BINGX_VST` (sandbox спреди альтів `22–28 bps`, maker `2.0 bps` / taker `5.0 bps`, `closing_fee_rate=0.0005`, `limit_order_ttl_sec=1200.0`) проти `BINGX_MAINNET` (`0.25–1.40 bps`).
- Явний бар’єр `allow_signal_spread_override = (signal_feed_venue == execution_venue)`, який унеможливлює підміну широкого спреду виконання VST (`22–28 bps`) вузьким спредом Mainnet WS (`0.35 bps`).
- Точна формула ізольованої ліквідації:
  - `P_liq_LONG = max(0.0, (E - m_per_unit) / (1 - MMR - t_close))`
  - `P_liq_SHORT = (E + m_per_unit) / (1 + MMR + t_close)`
  - `adaptive_guard_pct = max(0.25, min(2.0, 0.35 * initial_dist_pct))`
- Інтегровано у [`PositionProtectionWatcher`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/position_protection.py): при `liquidation_price=None` (як у BingX VST) автоматично розраховується синтетична ціна ліквідації та адаптивний поріг `min(max_liq_distance_pct, adaptive_guard_pct)`.

### Таблиця ліквідаційних порогів `5x–50x` (`BINGX_VST`, `t_close=0.05%`)

| Символ (Entry, MMR) | Плече | `P_liq` LONG | `initial_dist_pct` LONG | `adaptive_guard_pct` LONG | `P_liq` SHORT | `initial_dist_pct` SHORT | `adaptive_guard_pct` SHORT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BTCUSDT` (`95000.0`, `0.4%`) | `5x` | `76343.5460` | `19.638%` | `2.000%` | `113489.2982` | `19.462%` | `2.000%` |
| `BTCUSDT` (`95000.0`, `0.4%`) | `10x` | `85886.4892` | `9.593%` | `2.000%` | `104031.8566` | `9.507%` | `2.000%` |
| `BTCUSDT` (`95000.0`, `0.4%`) | `20x` | `90657.9608` | `4.571%` | `1.600%` | `99303.1359` | `4.530%` | `1.585%` |
| `BTCUSDT` (`95000.0`, `0.4%`) | `35x` | `92702.8772` | `2.418%` | `0.846%` | `97276.5413` | `2.396%` | `0.839%` |
| `BTCUSDT` (`95000.0`, `0.4%`) | `50x` | `93520.8438` | `1.557%` | `0.545%` | `96465.9034` | `1.543%` | `0.540%` |
| `BNBUSDT` (`620.0`, `0.5%`) | `5x` | `498.7431` | `19.558%` | `2.000%` | `739.9304` | `19.344%` | `2.000%` |
| `BNBUSDT` (`620.0`, `0.5%`) | `10x` | `561.0860` | `9.502%` | `2.000%` | `678.2695` | `9.398%` | `2.000%` |
| `BNBUSDT` (`620.0`, `0.5%`) | `20x` | `592.2574` | `4.475%` | `1.566%` | `647.4391` | `4.426%` | `1.549%` |
| `BNBUSDT` (`620.0`, `0.5%`) | `35x` | `605.6166` | `2.320%` | `0.812%` | `634.2260` | `2.295%` | `0.803%` |
| `BNBUSDT` (`620.0`, `0.5%`) | `50x` | `610.9603` | `1.458%` | `0.510%` | `628.9408` | `1.442%` | `0.505%` |
| `LINKUSDT` (`15.2`, `0.5%`) | `5x` | `12.2272` | `19.558%` | `2.000%` | `18.1402` | `19.344%` | `2.000%` |
| `LINKUSDT` (`15.2`, `0.5%`) | `10x` | `13.7557` | `9.502%` | `2.000%` | `16.6285` | `9.398%` | `2.000%` |
| `LINKUSDT` (`15.2`, `0.5%`) | `20x` | `14.5199` | `4.475%` | `1.566%` | `15.8727` | `4.426%` | `1.549%` |
| `LINKUSDT` (`15.2`, `0.5%`) | `35x` | `14.8474` | `2.320%` | `0.812%` | `15.5488` | `2.295%` | `0.803%` |
| `LINKUSDT` (`15.2`, `0.5%`) | `50x` | `14.9784` | `1.458%` | `0.510%` | `15.4192` | `1.442%` | `0.505%` |
| `SUIUSDT` (`3.15`, `1.0%`) | `5x` | `2.5467` | `19.151%` | `2.000%` | `3.7407` | `18.753%` | `2.000%` |
| `SUIUSDT` (`3.15`, `1.0%`) | `10x` | `2.8651` | `9.045%` | `2.000%` | `3.4290` | `8.857%` | `2.000%` |
| `SUIUSDT` (`3.15`, `1.0%`) | `20x` | `3.0243` | `3.992%` | `1.397%` | `3.2731` | `3.909%` | `1.368%` |
| `SUIUSDT` (`3.15`, `1.0%`) | `35x` | `3.0925` | `1.826%` | `0.639%` | `3.2063` | `1.788%` | `0.626%` |
| `SUIUSDT` (`3.15`, `1.0%`) | `50x` | `3.1198` | `0.960%` | `0.336%` | `3.1796` | `0.940%` | `0.329%` |

Для всіх комбінацій `1x..50x` (400 пар `(symbol, leverage, side)`) строго виконується інваріант `0.25 <= adaptive_guard_pct < initial_dist_pct`.

---

## 3. Недоторканність Захисних Ордерів (`entry_only=True`) та `20 хв` Limit TTL
- У [`bingx_vst_adapter.py::cancel_vst_open_orders`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/bingx_vst_adapter.py#L517-L579) встановлено `entry_only: bool = True` за замовчуванням: будь-які ордери з `reduceOnly=True` або типами `STOP_MARKET`, `TAKE_PROFIT_MARKET`, `STOP`, `TAKE_PROFIT`, `TRAILING_STOP_MARKET` пропускаються (`skipped_protective_order_ids`) і НІКОЛИ не скасовуються під час очистки вхідних ліміток.
- У [`tools/qe_harness_cli.py`](file:///home/layman/QuantumEdge/tools/qe_harness_cli.py) підкоманда `cancel-open-orders` за замовчуванням працює з `entry_only=True`; додано явний прапорець `--include-protective` для операторського режиму `entry_only=False`.
- У `PositionProtectionWatcher` очистка орфанів на `FLAT`-символах та фінальна очистка `close_on_exit` у `run_vst_session.py` після закриття позицій явно передають `entry_only=False`.
- Дефолтний TTL лімітних ордерів знижено з `45 хв` (`2700s`) до **`20 хв` (`1200s`)** у [`PositionProtectionWatcher`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/position_protection.py) та `--limit-order-ttl-min 20.0` у [`tools/run_vst_session.py`](file:///home/layman/QuantumEdge/tools/run_vst_session.py).

---

## 4. Персистентний `OrderThesisFSMStore` (SQLite WAL) та Реконсиліація `ThesisMemoryStore`
- У [`src/quantum_edge_core/execution/order_ledger.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/order_ledger.py) реалізовано `OrderThesisState` (`FLAT`, `PENDING_LIMIT`, `OPEN_UNPROTECTED`, `OPEN_PROTECTED`, `CLOSING`, `RECONCILING`), таблицю переходів `ALLOWED_FSM_TRANSITIONS` і клас `OrderThesisFSMStore` (таблиця `order_thesis_fsm` у `lean_orders.sqlite3` під WAL pragmas):
  - `open_thesis(...)` гарантує single-active-thesis на символ (кидає `ValueError` при спробі відкрити другу активну тезу без переходу в `FLAT`);
  - `transition(...)` блокує нелегальні переходи (зокрема `FLAT -> CLOSING` кидає `ValueError`);
  - `list_expired_pending_limits(now_utc)` повертає прострочені `PENDING_LIMIT` за TTL `1200s`;
  - `reconcile_with_exchange(...)` звіряє стан із біржовими позиціями/ордерами (`PENDING_LIMIT -> FLAT` при зникненні ордера без позиції, `OPEN_PROTECTED` при наявності SL, `OPEN_UNPROTECTED` без SL).
- У [`ThesisMemoryStore`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/prefix_context_assembler.py) додано `mark_expired_by_symbol()`, який інтегровано через DI у `LeanExecutor`, `PositionProtectionWatcher`, `DeterministicTradingOrchestrator` та `tools/run_vst_session.py` для миттєвого переведення фантомних `ACTIVE`-тез у `EXPIRED`/`CLOSED`.

---

## 5. Синхронізація `MarketHub` та Очистка `P0 / P1` Токенів
1. **MarketHub & Cross-Venue Guard:**
   - [`src/quantum_edge_core/market_data/config.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/market_data/config.py): канонічний дефолт `DEFAULT_QE_HUB_SYMBOLS = ("BNBUSDT", "LINKUSDT", "SUIUSDT", "BTCUSDT")` з підтримкою `QE_HUB_SYMBOLS` та `MARKET_DATA_SYMBOLS`.
   - [`src/quantum_edge_core/market_data/hub_bridge.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/market_data/hub_bridge.py) та [`bingx_vst_adapter.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/execution/bingx_vst_adapter.py): при `BINGX_VST != BINGX_MAINNET` знімок ZMQ повертає `spread_override_allowed=False`, тому `fetch_full_vst_context()` бере фактичний спред/стакан виконання з VST.
2. **Очистка `P0 / P1` та Онтологія `LIQMAP`:**
   - З [`PrefixContextAssembler._build_p1_slow`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/prefix_context_assembler.py) видалено сирі 30-барові таблиці `DELTA_BPS_V1` для `1d` і `4h` (збережено структурні профілі `MACRO|<sym>|1d/4h|...`, `MACRO_LIQ` та `THESIS_MEMORY_V1`).
   - У [`prompts.py`](file:///home/layman/QuantumEdge/src/quantum_edge_core/orchestrator/prompts.py) додано секцію **`LIQMAP ONTOLOGY`** (`LONG_LIQ` під ціною = каскадний магніт / ціль для `OPEN_SHORT`, а не підтримка для ловлі ножів; `SHORT_LIQ` над ціною = магніт шорт-сквізу / ціль для `OPEN_LONG`) та оновлено всі 4 канонічні Few-Shot приклади під `SUIUSDT`, `BNBUSDT`, `LINKUSDT`.

### Порівняння SP-токенів Gemini 4 (`estimate_gemini_sp_tokens` на 4-парному бандлі)

| Шар промпту | До QE-06A (Pre-Cleanup) | Аудит-база (`QE_D2_05B`) | Після QE-06A | Дельта / Статус |
|---|---:|---:|---:|---|
| `P0` (`p0_static`) | `4,553` | `~4,174` | **`4,949`** | `>= 4,096` PASS (додано `LIQMAP ONTOLOGY` + `BNB/LINK/SUI` few-shots) |
| `P1` (`p1_slow`) | `4,934` | `~4,934` | **`1,720`** | **`-3,214` SP-токенів у P1 (-65.1%)** |
| `P0 + P1` (Cached Prefix) | `9,487` | `9,108` | **`6,669`** | **`-2,439` vs `9,108` (`-2,818` vs `9,487`)**, `<= 7,500` PASS |
| `P2` Stage-2 (`p2_dynamic`) | `4,086` | `4,086` | **`4,086`** | `>= 2,050` PASS |

---

## 6. Верифікація (Compileall + 24-File Offline Regression Suite)
- `compileall`: `.venv/bin/python -m compileall -q src/quantum_edge_core src/quantum_edge_ml tools/qe_harness_cli.py tools/run_vst_session.py tools/qe_briefing.py tests/test_qe06a_safety_venue_fsm.py` -> **PASS** (exit code 0).
- Новий тестовий модуль [`tests/test_qe06a_safety_venue_fsm.py`](file:///home/layman/QuantumEdge/tests/test_qe06a_safety_venue_fsm.py) (включно з Hypothesis property-based тестом переходів FSM): **`6 passed in 1.24s`**.
- Повний 24-файловий регресійний прогін (`--hypothesis-seed=42`): **`183 passed, 1 skipped in 39.77s`** (`TOTAL_FAILED=0`, `test_zero_duplication_guards.py` — `5 passed`).
