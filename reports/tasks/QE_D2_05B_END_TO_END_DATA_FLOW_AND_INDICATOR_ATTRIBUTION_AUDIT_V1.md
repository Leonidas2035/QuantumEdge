# QE_D2_05B_END_TO_END_DATA_FLOW_AND_INDICATOR_ATTRIBUTION_AUDIT_V1 — Повний Data-Flow Аудит та Історична Атрибуція Індикаторів

## 1. Підсумкова картка аудиту (`KEY=VALUE`)

```ini
TASK=QE_D2_05B_END_TO_END_DATA_FLOW_AND_INDICATOR_ATTRIBUTION_AUDIT_V1
FINAL_VERDICT=PASS

BASE_BRANCH=feat/qe-d2-05-coingecko-intel
BASE_SHA=e4f5eda4bad286c1dd3d2498124363d38941b774

MARKETHUB_RUNNING_LIVE=false
MARKETHUB_DEFAULT_SYMBOLS=BTCUSDT
SYMBOL_MISMATCH_FOUND=true
SPREAD_ANOMALY_ROOT_CAUSE=BINGX_VST_SANDBOX_SYNTHETIC_MM_QUOTE_SPREAD_22_29BPS_VS_MAINNET_WEB_UI_0_35BPS
LIQMAP_SOURCE_TYPE=SYNTHETIC_ESTIMATE
COINGECKO_LIVE_STATUS=OK

DRY_CYCLE_ACTION=OPEN_SHORT
DRY_CYCLE_SYMBOL=SUIUSDT
DRY_CYCLE_TOTAL_LATENCY_SEC=57.88
DRY_CYCLE_PRICE_DRIFT_BPS=-7.5267
DRY_CYCLE_P0_P1_SP_TOKENS=9108
DRY_CYCLE_P2_S1_SP_TOKENS=2014
DRY_CYCLE_P2_S2_SP_TOKENS=4210
DRY_CYCLE_NATIVE_IECU=58504.0

HISTORICAL_TRADES_ANALYZED=16
TOP_PROFIT_INDICATORS=HTF_1D_1H_15M_DI_ALIGNMENT_WITH_ADX_GE_25,BTC_LEADER_4H_MACRO_BETA_ALIGNMENT,COMPOSITE_SIGNAL_ABS_GE_44,PASSIVE_LIMIT_AT_L2_WHALE_WALL,TRIPLE_BARRIER_FAV_PROB_GE_0_60
TOP_LOSS_FAILURE_MODES=COUNTER_TREND_LONGS_VS_BTC_4H_BEAR_AND_1D_1H_NEG_DI,HMM_DEGENERATE_ZERO_DOWN_PROB_FALSE_EARLY_UP,TACTICAL_5M_15M_OVERSOLD_RSI_BULL_DIV_TRAPS,LIQMAP_LONG_LIQ_MISTAKEN_FOR_SUPPORT_SHELF,STALE_LIMIT_ADVERSE_SELECTION_AND_MARKET_EXIT_SPREAD_PENALTY
CRITICAL_DATA_GAPS_COUNT=7

SOURCE_CODE_MODIFIED=false
PROVIDER_MUTATIONS=0
GIT_PUSHED=false
REAL_TRADING=false

DETAILED_REPORT_FILE=/home/layman/QuantumEdge/reports/tasks/QE_D2_05B_END_TO_END_DATA_FLOW_AND_INDICATOR_ATTRIBUTION_AUDIT_V1.md
GDRIVE_SYNC_STATUS=SYNCED
NEXT_GATE=REVIEW_DATAFLOW_AUDIT_AND_LAUNCH_QE06_FEATURE_ENGINEERING
```

---

## 2. Карта повного Data Flow 1 живого циклу (End-to-End Lineage, Латентність і Зміщення Ціни)

### 2.1 Архітектурна схема руху кожного байта даних
```text
[Зовнішні джерела (Read-Only)]
  ├─ BingX VST Sandbox REST (open-api-vst.bingx.com) ──► 35 REST-викликів на холодний старт:
  │    ├─ fetch_balance + fetch_positions + fetch_open_orders (1x спільний vst_status)
  │    ├─ По кожній парі (BNBUSDT, LINKUSDT, SUIUSDT):
  │    │    ├─ fetch_order_book(limit=50), fetch_ticker()
  │    │    ├─ fetch_ohlcv(100 bars × 5 TFs: 5m, 15m, 1h, 4h, 1d) ──► OhlcvRamTtlCache (TTL 30s..3600s)
  │    │    ├─ fetch_funding_rate(), fetch_open_interest(), fetch_trades(100), fetch_my_trades(20)
  │    └─ _fetch_btc_leader_pulse('BTCUSDT': 30×15m + 20×1h bars) ──► BTC_LEADER macro line
  ├─ MarketDataHub (hub.py ZMQ :5555) ──► HubSnapshotBridge (RAM RingMarketBuffer) [ЗАРАЗ OFFLINE -> fallback REST]
  └─ CoinGecko API v3 (/global + /simple/price, TTL=600s) ──► CoinGeckoIntelClient -> ExternalAdvisoryV1 (EXT_MACRO_V1)
         │
         ▼
[Крок 1: PreFetchCoordinator.fetch_all() (deterministic_orchestrator.py:623-698)]
  ├─ compute_market_analytics() (analytics_enricher.py:372):
  │    ├─ liqmap (tools/liqmap/model.py:45) ──► 100×1h OHLCV синтетична сітка 140 бінів (LEVERAGE_MIX 10/25/50/100x)
  │    ├─ orderflow (tools/orderflow/detectors.py) ──► L2 top-10/full imbalance, layering, 100 trades CVD (10m window)
  │    └─ composite_signal (tools/composite_signal/engine.py) ──► score [-100..+100] (trend, mom, liq_map, vol_flow, vol)
  └─ scope_vst_status_to_symbols() (:236) ──► відтинає будь-які сторонні символи поза allowed_symbols
         │
         ▼
[Крок 2: LocalForecastProvider.build_forecasts() (deterministic_orchestrator.py:162-233)]
  └─ ForecastPipeline (pipeline.py): 1h CausalHMMFilter (3 стани) + 15m EGARCH(1,1,1)-t + MultiHeadLGBM + ACI-CQR ──► FORECAST_V1
         │
         ▼
[Крок 3: MarketContextSerializer + PrefixContextAssembler (prefix_context_assembler.py:323-609)]
  ├─ P0 (Static Constitution + Few-Shots + JSON Schemas): 10,065 chars / 4,553 SP tokens
  ├─ P1 (Hourly Macro 1d/4h PROF + DELTA_BPS_V1 + MACRO_LIQ + THESIS_MEMORY_V1): 5,474 chars / 4,554 SP tokens
  ├─ P2_S1 (3-pair PAIR_SUM + FORECAST_V1 + TAC_IND 1h/15m/5m + 5m DELTA_BPS + BTC_LEADER + EXT_MACRO_V1): 2,790 chars / 2,014 SP tokens
  └─ P2_S2 (1-pair Deep Drill: META + LIQMAP CSV + L2_TOP15 + PROF 5 TFs + 25-bar OHLCV_TICK_V1): 5,371 chars / 4,210 SP tokens
         │
         ▼
[Крок 4: AgyDirectCliTransport + ReasoningEffortRouter (transport.py:283, reasoning_router.py)]
  ├─ Stage 1 (`gemini-4-carbon-low`, thinking=LOW): ScreeningDecisionV1 ──► DRILL_DOWN SUIUSDT (8.90s, 19,071 in_tok)
  └─ Stage 2 (`gemini-4-carbon-medium`, complexity=0.2676 -> MEDIUM): TradeDecisionV2 ──► OPEN_SHORT SUIUSDT (40.79s, 21,113 in_tok + 3,145 think_tok)
         │
         ▼
[Крок 5: Post-Validation -> ConvictionPositionSizer -> LeanRiskGuard -> LeanExecutor -> Watcher -> Telemetry]
  ├─ _post_validate_trade (:1288): перевірка SL/Entry/TP брекету та спредового бар'єра (>=70 bps для MARKET при spr>=15 bps)
  ├─ ConvictionPositionSizer (position_sizer.py:229): 6 факторів ризику -> risk=0.4155, conv=0.5845 -> clamp 600 VST -> 445.5 VST × 50x (notional 22,275 VST)
  ├─ HarnessBridge -> LeanRiskGuard (risk_guard.py) -> LeanExecutor (order_ledger.py + bingx_vst_adapter.py)
  ├─ PositionProtectionWatcher (position_protection.py): 5s/25s цикл (orphan cleanup, 45m LIMIT TTL, 20s SL grace, +0.50%->+0.20% BE_SL)
  └─ Запис у UsageLedger (`usage_records` + `decision_audits`), `ThesisMemoryStore`, `lean_trade_journal.jsonl` -> читання через `tools/qe_briefing.py`.
```

### 2.2 Точний хронометраж живого `--dry-run` циклу (`decision_id = qe-1795867613-ee0fe3f7`) та зміщення ціни

| Етап конвеєра | Файл / Клас | Час (с) | Частка циклу | Деталі виконання |
|---|---|---:|---:|---|
| `t_coingecko` | `CoinGeckoIntelClient.get_advisory` | `0.4757` | `0.82%` | 2 HTTP GET (`/global`, `/simple/price`), далі RAM TTL 600s |
| `t_prefetch` | `PreFetchCoordinator.fetch_all` | `6.6712` | `11.52%` | 35 паралельних REST-запитів до BingX VST (`rate_per_sec=5.0, burst=8`) |
| `t_forecast` | `LocalForecastProvider.build_forecasts` | `1.0189` | `1.76%` | Fit 3× `ForecastPipeline` (15m LGBM/EGARCH) + 3× `1h CausalHMM` у RAM |
| `t_assemble_s1` | `PrefixContextAssembler.assemble_stage1` | `0.0159` | `0.03%` | Побудова `P0` + `P1` + `P2_S1` (`prefix_hash=4c7138343a9cddb4`) |
| `t_stage1` | `AgyDirectCliTransport` (`carbon-low`) | `8.8954` | `15.37%` | `19,071` in_tok, `215` out_tok, `0` think_tok -> `DRILL_DOWN SUIUSDT` |
| `t_assemble_s2` | `PrefixContextAssembler.assemble_stage2` | `0.0059` | `0.01%` | Детермінована серіалізація `SUIUSDT` (`OHLCV_TICK_V1`, `L2_TOP15`, `LIQMAP`) |
| `t_stage2` | `AgyDirectCliTransport` (`carbon-medium`) | `40.7935` | `70.48%` | `21,113` in_tok, `3,145` think_tok, `304` out_tok -> `OPEN_SHORT SUIUSDT` |
| `t_sizing` | `ConvictionPositionSizer` + `RiskGuard` | `0.0012` | `<0.01%` | `risk_score=0.4155` -> `margin=445.5 VST`, `lev=50x`, `paper-1` `SUBMITTED` |
| **`t_total`** | **Повний цикл прийняття рішення** | **`57.8777`** | **`100.0%`** | *(Окремо `PositionProtectionWatcher.check_once()` займає `0.4245s`)* |

- **Зміщення ціни (`Price Staleness / Drift`) за `49.69s` інференсу ШІ (`12:06:52Z -> 12:07:43Z`):**
  На момент `t_prefetch` ціна `SUIUSDT` становила `0.6643`, а на момент виходу Stage 2 (`12:07:43Z`) — `0.6638` (**зміщення `-7.5267 bps`** вниз). Оскільки модель обрала пасивний `OPEN_SHORT LIMIT @ 0.6652` перед ask-стінкою `0.6654`, дрейф `-7.53 bps` не спричинив прослизання, але віддалив ринок від лімітки на `21.1 bps` (підтверджуючи критичну важливість низької латентності Stage 2 — при `LOW` effort у `QE_OPT_CANARY_02` Stage 2 тривав `11.1–14.8s`, тоді як `MEDIUM` з `3,145` thinking tokens зайняв `40.8s`).

---

## 3. Перевірка гіпотези розсинхронізації символів (`MarketHub` vs `Orchestrator`)

1. **Чи запущений `MarketDataHub` (`hub.py`) зараз на хості?**
   - **Ні (`MARKETHUB_RUNNING_LIVE=false`).** Перевірка процесів підтвердила `NO_MARKETHUB_RUNNING`. Саме тому в 8-годинній нічній сесії `QE_LIVE_8H` лічильник `API_WS_UPDATES` дорівнював `0`, а всі 100% даних бралися через REST fallback у `bingx_vst_adapter.py:895-941`.
2. **Які символи за замовчуванням зашиті в `MarketDataHub` (`SYMBOL_MISMATCH_FOUND=true` у конфігурації `MarketHub`):**
   - `src/quantum_edge_core/market_data/config.py:214`: `HubConfig.symbols` за замовчуванням бере `os.getenv("MARKET_DATA_SYMBOLS", "BTCUSDT")` (лише **`BTCUSDT`**!).
   - `src/quantum_edge_core/market_data/config.py:111`: `OrderbookConfig.symbols` за замовчуванням дорівнює **`"BTCUSDT,ETHUSDT"`**.
   - `src/quantum_edge_core/market_data/hub.py:148`: `self.alpha_engine = AlphaEngine(symbol="BTCUSDT")` (жорсткий хардкод).
   - **Наслідок:** якщо просто запустити `hub.py` без явних змінних `MARKET_DATA_SYMBOLS=BNBUSDT,LINKUSDT,SUIUSDT` та `MARKET_DATA_ORDERBOOK_SYMBOLS=BNBUSDT,LINKUSDT,SUIUSDT`, `MarketHub` збиратиме `BTCUSDT`/`ETHUSDT`, а `HubSnapshotBridge` (`hub_bridge.py:180`) повертатиме `None` для `BNB/LINK/SUI`!
   - Додатковий залишковий дефолт: у `bingx_vst_adapter.py:588` та `:796` параметр `fallback_symbols` у `_fetch_raw_positions_and_orders` / `fetch_vst_status` досі має старий кортеж `("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")` (хоча `PreFetchCoordinator:628` і `PositionProtectionWatcher:148` коректно передають актуальний `self.symbols`).
3. **Чи є змішування/забруднення даних між символами всередині робочого циклу?**
   - **Категорично НІ (`0` переплутувань контексту).** Усі кеші та структури індексуються строго за нормалізованим компактним символом:
     * `HubSnapshotBridge._latest[sym]` (`hub_bridge.py:80-85, 191`);
     * `OhlcvRamTtlCache._store[(sym, tf, limit)]` (`bingx_vst_adapter.py:257`);
     * `LocalForecastProvider._pipelines[sym]` та `_hmm_1h[sym]` (`deterministic_orchestrator.py:194, 212`);
     * `PreFetchCoordinator` передає `BTCUSDT` виключно в окреме поле `bundle.market_leader` (`BTC_LEADER|...`), яке ніколи не потрапляє у `contexts_by_symbol` (`deterministic_orchestrator.py:650-670`), а `prompts.py:24` прямо забороняє емітувати ордери по `BTCUSDT`.

---

## 4. Розслідування аномалії спреду (`0.35 bps` vs `22.5 bps`) та достовірності `LiqMap` / `Orderflow` / `CoinGecko`

### 4.1 Точна причина аномалії спреду (`SPREAD_ANOMALY_ROOT_CAUSE`)
Пряме read-only порівняння `fetch_ticker` та `fetch_order_book(limit=10)` на `create_bingx_vst_client()` показало:

| Пара | VST `ticker.bid` / `ask` | VST `ticker` спред | VST `orderbook.bids[0]` / `asks[0]` | VST `orderbook` спред | Веб-термінал BingX |
|---|---|---:|---|---:|---:|
| **`BNBUSDT`** | `549.64` / `550.87` (`last=550.17`) | `$1.23` (**`22.35 bps`**) | `[549.64, 75.87]` / `[550.88, 53.35]` | `$1.24` (**`22.53 bps`**) | `$0.02` (`~0.35 bps`) |
| **`LINKUSDT`** | `9.145` / `9.169` (`last=9.158`) | `$0.024` (**`26.21 bps`**) | `[9.145, 2814.3]` / `[9.170, 3156.0]` | `$0.025` (**`27.30 bps`**) | `~1–2 bps` |
| **`SUIUSDT`** | `0.6632` / `0.6651` (`last=0.6643`) | `$0.0019` (**`28.61 bps`**) | `[0.6633, 74089]` / `[0.6652, 112072]` | `$0.0019` (**`28.60 bps`**) | `~1.5 bps` |

**Висновок (не баг формули, а архітектурна особливість пісочниці BingX VST):**
1. Формула `((ask - bid) / mid) * 10_000` у `bingx_vst_adapter.py:937-939` рахує **абсолютно точно**.
2. Коли викликається `client.set_sandbox_mode(True)` (`bingx_vst_adapter.py:387`), CCXT перемикає публічні ендпоінти котирувань на тестовий сервер **`https://open-api-vst.bingx.com`**, де працює **синтетичний демо-маркетмейкер** зі штучним спредом `±11–14 bps` (`22.5–28.6 bps` повний спред) навколо `lastPrice` для всіх альткоїнів (`BNB`, `LINK`, `SUI`, `ETH`, `SOL`, `XRP`). Натомість веб-інтерфейс BingX показує графік і стакан **реального mainnet** (`open-api.bingx.com` / `wss://open-api-swap.bingx.com/swap-market`), де спред `BNBUSDT` становить `$0.01–$0.02` (`0.2–0.4 bps`).
3. **Прихована пастка при ввімкненні `MarketHub`:** `BingXLiveFeed` (`feeds/bingx.py:56`) підключається до **mainnet WS** (`wss://open-api-swap.bingx.com/swap-market`). Якщо увімкнути `MarketHub` під час VST-торгівлі, ШІ бачитиме вузький mainnet-спред `0.35 bps` і почне відправляти `MARKET`-ордери в `open-api-vst.bingx.com`, де вони реально виконуватимуться за синтетичним VST-стаканом зі штрафом `22.5 bps`! А зараз у `prompts.py:18` написано `Tight-spread (< 5 bps, e.g., BNBUSDT, BTCUSDT)` — хоча на VST `BNBUSDT` має `22.5 bps`.

### 4.2 Аудит достовірності `LiqMap`, `Orderflow` та `CoinGecko`
- **`LiqMap` (`LIQMAP_SOURCE_TYPE=SYNTHETIC_ESTIMATE`):**
  У `tools/liqmap/model.py:8-103` прямо задокументовано, що це **синтетична евристична оцінка** зі 100 свічок `1h` (`analytics_enricher.py:100-108`) за фіксованою сумішшю роздрібних плечей `{10x: 0.30, 25x: 0.30, 50x: 0.25, 100x: 0.15}` та припущенням `50% long / 50% short` на обсязі свічки. Більше того:
  1. Попри те, що `bingx_vst_adapter.py:1018-1039` реально завантажує `open_interest` з біржі (`7.28M` SUI), `analytics_enricher.py:108` викликає `build_heatmap(..., oi_series=None)` — тобто **реальний Open Interest у `LiqMap` ігнорується**!
  2. Через округлення сусідніх зон до `nearest_center` у `analytics_enricher.py:118-121` у `LIQMAP` CSV потрапляють **дублікати однакових цін** (напр. `L,0.650462` двічі й `L,0.640351` двічі для `SUIUSDT`).
- **`Orderflow` (`HYBRID`: реальний VST L2 + 100 останніх угод):**
  `analytics_enricher.py:234-254` викликає `client.fetch_trades(symbol, limit=100)` (`delta_source="trades_tape"`, `trades_sampled=100`) і рахує `CVD` за вікном 10 хвилин. Проте на активному ринку `100` тіків покривають лише **5–30 секунд** стрічки (а не повні 10 хвилин!), а стакан у VST генерується демо-маркетмейкером.
- **`CoinGecko` (`COINGECKO_LIVE_STATUS=OK`):**
  Повернув реальні глобальні дані (`mcap=$2039.56B`, `24h=-5.74%`, `btc_dom=58.44%`, `reg=RISK_OFF`) і крос-біржовий базис (`BNB:+5.8bps, LINK:+2.2bps, SUI:-2.9bps`), який модель **прямо використала** у `regime_read` (`"Macro RISK_OFF and BTC BEAR..."`).

---

## 5. Що саме бачить ШІ — Точна розбивка токенів (`P0/P1/P2`) та розбір живого рішення

### 5.1 Розбивка обсягу промптів за блоками та Token-to-Signal Efficiency

| Шар / Підблок | Символів (`chars`) | Локальні SP токени | Нативні токени (`agy`) | Як часто ШІ спирається / Корисність сигналу |
|---|---:|---:|---:|---|
| **`P0` (Конституція + 4 Few-Shots + JSON Schemas)** | `10,065` | `4,553` | *(у складі 19,071)* | **Висока** для правил і схем, але JSON-схеми дублюються текстом, а приклади містять старі пари (`SOL/ETH`) |
| **`P1` (`MACRO` 1d/4h `PROF` + `DELTA_BPS_V1` 30 барів + `MACRO_LIQ` + `THESIS_MEMORY`)** | `5,474` | `4,554` | *(у складі 19,071)* | `MACRO PROF` (`1d/4h adx, di_diff`) — **критично висока**; сирі 30 барів `1d/4h DELTA_BPS_V1` (`~2,800 SP tok` з числами!) — **майже 0% використання** (вже згорнуті в `PROF`)! |
| **Разом префікс `P0 + P1`** | **`15,539`** | **`9,108`** | *(+ `~7,950` системної обгортки CLI `agy`!)* | Нативний оверхед внутрішнього системного промпту самого бінарника `agy` додає `~7.9k` вхідних токенів! |
| **`P2_S1` (Stage 1 Screening, 3 пари)** | **`2,790`** | **`2,014`** | **`19,071` всього Stage 1** | **Дуже висока щільність:** `PAIR_SUM` (`287`), `FORECAST_V1` (`510`), `TAC_IND` (`402`), `5m DELTA_BPS` (`476`), `BTC_LEADER` (`64`), `EXT_MACRO_V1` (`78`) |
| **`P2_S2` (Stage 2 Drill-Down, 1 пара `SUIUSDT`)** | **`5,371`** | **`4,210`** | **`21,113` всього Stage 2** | `PROF_1d..5m` (`968`), `OHLCV_TICK_V1` 25×3 бари (`1,398`), `META` (`526`), `L2_TOP15` (`478`), `LIQMAP CSV` (`230`), `HEADER+STAGE1` (`253`), `FORECAST+MACRO` (`312`) |

### 5.2 Реальний фрагмент даних `SUIUSDT`, поданий моделі, та її рішення
**Фрагмент вхідного промпту (`P1` + `P2_S1`):**
```text
MACRO|SUIUSDT|1d|{"atr14_bps":731.2,"ema20_bps":-786.6,"ema50_bps":-1835.8,"hi":1.2912,"last":0.6637,"lo":0.5882,"n":100,"ret_full_bps":-2140.9,"tf":"1d","vwap":0.906808}|ind=rsi=34.3,mh=64.95,mc=BULL,bb=0.288,bw=3580.6,adx=39.2,di=-11.0,div=NONE/NONE
BTC_LEADER|px=59304.0|15m=16.1bps|1h=16.1bps|4h=-40.5bps|rsi15m=25.7|mc15m=BEAR|trend=BEAR
EXT_MACRO_V1|src=coingecko|st=OK|mcap=2040B(-5.7%)|btcd=58.4%|vol24h=65B|reg=RISK_OFF|basis=BNB:+5.8bps,LINK:+2.2bps,SUI:-2.9bps
PAIR_SUM|{"comp_score":-68,"comp_sig":"SHORT","cvd":-16.0,"funding":0.0001,"last":0.6637,"of_imb10":-0.073366,"spr_bps":28.6209,"sym":"SUIUSDT"}
TAC_IND|SUIUSDT|1h:rsi=40.8,adx=33.4,di=-15.5,mc=FLAT,bb=0.122,div=BULL/NONE|15m:rsi=39.1,adx=40.2,di=-12.9,mc=FLAT,bb=0.254,div=NONE/NONE|5m:rsi=47.7,adx=23.8,di=-2.5,mc=BULL,bb=0.653,div=NONE/NONE
```

**Прийняте рішення (`qe-1795867613-ee0fe3f7`):**
- **Дія:** `OPEN_SHORT SUIUSDT`, `LIMIT @ 0.6652`, `SL = 0.6726` (`+111.2 bps`), `TP = 0.6515` (`-206.0 bps`, R:R = `1.85x`), `confidence = 0.74`.
- **`regime_read`:** *"Macro RISK_OFF and BTC BEAR; SUI 1d/4h/15m bearish trend (adx 39-40, di<0) stalling at 15m EMA20."*
- **`primary_edge`:** *"Passive LIMIT at 0.6652 ahead of 416k ask wall (0.6654) bypasses 28.6bps spread; comp -67, P(down)=0.84 targeting 0.6505 LONG_LIQ (-221bps)."*
- **`counter_thesis`:** *"1h bullish RSI divergence and oversold BTC 15m bounce could squeeze price above 15m VWAP at 0.6716."* (`invalidation_price = 0.6720`).
- **Робота `ConvictionPositionSizer`:** знизив запитану ШІ маржу з `600.0 VST` до **`445.5 VST` × `50x`** (`notional = 22,275 VST`, `est_loss_at_sl = 333.8 VST`) через високий `volatility_tail_risk = 0.7199` (спричинений вибухом EGARCH Student-t!).

---

## 6. Історична атрибуція індикаторів: Прибуткові vs Збиткові угоди (16 реальних round-trip угод)

Звірка всіх реальних біржових виконань (`fetch_my_trades`) із записами `decision_audits` у `usage_ledger_{1h,2h,8h}_live01.sqlite3` та `lean_trade_journal.jsonl` виявила важливий факт: у фінальному звіті `QE_LIVE_8H` видиме просідання балансу (`-3,241 VST`) включало `~2,811 VST` замороженої маржі відкритих лімітних ордерів, які після завершення 8h-вікна виконалися в тренд і принесли **`+705.91 VST` чистого прибутку (`T15`, `T16`)**! Сумарно за всі 16 закритих угод система в плюсі (**`+52.47 VST` net** після сплати **`275.76 VST`** комісій).

### 6.1 Повна таблиця 16 виконаних угод та індикаторів у момент входу

| # | Сесія | Пара / Бік | Вхід -> Вихід | Net PnL (VST) | Причина виходу | Ключові індикатори в момент входу |
|---|---|---|---|---:|---|---|
| `T01` | `15m_Hermes` | `BTC LONG` | `58317.6 -> 58231.6` | `-12.36` | `TIME_EXIT_MKT` | `MARKET` вхід у флет без HTF/BTC фільтра |
| `T02` | `Canary` | `BTC LONG` | `60188.4 -> 60198.7` | `-0.41` | `CANARY_CLOSE` | Технічна 81-секундна канарка перевірки SL/TP |
| **`T03`** | **`QE_D2_10`** | **`BTC LONG`** | **`60146.0 -> 60640.5`** | **`+32.56`** | **`TP_HIT`** | **4h імпульс + `comp +44` + спред `0.25 bps` + `SHORT_LIQ 60656`** |
| `T04` | `1h_live01` | `BNB LONG` | `562.20 -> 562.02` | `-34.80` | `SESS_END_MKT` | 4h/1h > EMA, `tb_u=0.49`; примусовий `MARKET`-вихід з'їв `22.5 bps` спред + `23.87 VST` комісії |
| `T05` | `2h_live01` | `SUI LONG` | `0.6688 -> 0.6684` | `-60.80` | `STOP_OR_EXIT` | **Контртренд LONG** проти `BTC 4h BEAR` і `1h DI<0`; хибний `15m EARLY HMM U=0.66` |
| `T06` | `2h_live01` | `LINK SHORT` | `9.3240 -> 9.3270` | `-27.81` | `SQUEEZE_EXIT` | `1d/1h DI<0`, але `4h > EMA20` та занадто близький вхід під короткий сфіз |
| **`T07`** | **`2h_live01`** | **`SUI SHORT`** | **`0.6709 -> 0.6674`** | **`+339.40`** | **`PROFIT_CLOSE`** | **`1d/1h DI -11.2/-16.6` + `BTC 4h -256bps BEAR` + `comp -14` + `345k ask wall` + `CVD -29.3k`** |
| `T08` | `2h_live01` | `LINK LONG` | `9.3170 -> 9.3110` | `-73.09` | `STOP_OR_EXIT` | **Контртренд LONG** проти `1h DI -13.0` і `BTC 4h BEAR`; пастка `5m bull MACD div` |
| `T09` | `2h_live01` | `BNB LONG` | `551.90 -> 549.02` | `-175.10` | `SESS_END_LOSS` | **Ловля ножа LONG** (`1d RSI 28.8`, `15m EARLY HMM U=0.65`) проти `BTC 4h BEAR` і `1h DI<0` |
| `T10` | `2h_live01` | `LINK LONG` | `9.3000 -> 9.2790` | `-210.97` | `SESS_END_LOSS` | **Контртренд LONG** проти `BTC 4h -300bps BEAR` при `barrier_edge_risk = 0.898` (`tb_u` слабкий)! |
| `T11` | `8h_live01` | `BNB SHORT` | `553.30 -> 555.00` | `-112.07` | `LLM_CLOSE_SHORT` | Передчасна паніка ШІ: закрив шорт по `MARKET @ 555.0` через хибний `15m HMM flip U=0.70` (далі BNB впав до `549.8`!) |
| `T12` | `8h_live01` | `LINK LONG` | `9.2100 -> 9.1950` | `-174.42` | `WATCHER_EMERG_7S` | Застаріла **6.3-годинна** лімітка налилась під пролив + гонка Watcher'а за 7 с до прикріплення SL (виправлено в `QE-04C`) |
| `T13` | `8h_live01` | `BNB LONG` | `553.35 -> 550.43` | `-201.06` | `LLM_INV_CLOSE` | Застаріла **5.4-годинна контртрендова** лімітка налилась під дамп `BTC -75bps` при `1d/1h DI<0` |
| **`T14`** | **`8h_live01`** | **`SUI SHORT`** | **`0.6664 -> 0.6659`** | **`+57.51`** | **`BE_SL_HIT`** | **`1d/1h/15m DI<0` + `ADX 28.9` + `comp -47` + `BTC 4h -68bps BEAR` + `531k ask wall` -> BE `+0.20%`** |
| **`T15`** | **`8h_post`** | **`BNB SHORT`** | **`552.70 -> 549.79`** | **`+144.99`** | **`PROFIT_CLOSE`** | **`1d/1h/15m DI -22/-15/-23` + `comp -56` + `BTC 4h -45bps BEAR` + `P(down_first)=0.76`** |
| **`T16`** | **`8h_post`** | **`LINK SHORT`** | **`9.1878 -> 9.1550`** | **`+560.92`** | **`PROFIT_CLOSE`** | **`1d/4h/1h DI -6/-2/-20` + `comp -56` + `BTC 4h -69..-75bps BEAR` + `P(down)=0.64..0.72` + `20k ask wall`** |

### 6.2 Синтез: Які індикатори генерують прибуток, а які — збитки (Noise / False Positives)
- **Індикатори з високою додатною альфою (`5/5` перемог = `+1,135.38 VST`):**
  1. **Узгодження знаку `di_diff` на `1d + 1h + 15m` при `ADX >= 25`:** 100% великих прибуткових угод (`T07`, `T14`, `T15`, `T16`) мали односпрямований `di_diff < 0` на старших і тактичних ТФ.
  2. **`BTC_LEADER 4h` Macro-Beta фільтр:** усі прибуткові шорти альткоїнів відкривалися при `BTC 4h <= -45 bps (BEAR)`. Жоден контртрендовий `LONG` альткоїна проти `BTC 4h BEAR` не закрився в плюс (`0/6`, сумарний збиток **`-895.44 VST`**!).
  3. **`composite_signal` (`|score| >= 44` у бік HTF тренду) + `Triple-Barrier P(fav_first) >= 0.60`:** дали найкращі R:R пробої (`T03`, `T14`, `T15`, `T16`).
  4. **Пасивний `LIMIT` перед великою `L2_TOP15` стінкою (`ask wall` / `bid wall`):** економить `22–29 bps` спреду VST та знижує комісію входу з `0.05%` (taker) до `0.02%` (maker).
- **Токсичні / шумові індикатори (головні генератори збитків):**
  1. **Вироджений `CausalHMMFilter` (`D=0.00`, хронічний `EARLY TREND_UP`):** через те, що на 100 барах один із 3 станів `GaussianHMM` фіксується на екстремальному хвості, ймовірність `P(DOWN)` майже завжди дорівнює **`0.00`**, а будь-який мікровідскік на 2 свічки дає `TREND_UP 0.65–0.70 (EARLY)`. Це спровокувало і контртрендові лонги (`T05`, `T09`), і панічне закриття виграшного шорта BNB на хаї відскоку (`T11`, `-112 VST`).
  2. **5m/15m перепроданість `RSI < 28` та тактичні `rsi_div/macd_div = BULL` проти `1d/1h` тренду:** класична пастка ловлі ножів у сильному тренді (`T08`, `T09`).
  3. **Трактування `LONG_LIQ` як «рівня підтримки» (`above LONG_LIQ shelf`):** ШІ неодноразово ставив `OPEN_LONG LIMIT` трохи вище зони `LONG_LIQ` (`T08`, `T10`, `T12`), хоча `LONG_LIQ` під ціною — це **магніт каскадного пробою вниз**, який притягує ціну і виносить стоп!

---

## 7. Аудит життєвого циклу ордерів (`Order State Machine`) та `Data Blind Spots`

### 7.1 Життєвий цикл ордерів та ризик `cancel-open-orders`
- **Поточний контур під час циклу (`DeterministicTradingOrchestrator:1210-1233` + `PositionProtectionWatcher:180-260`):**
  * Заміна лімітки в оркестраторі безпечна: скасовує лише `reduceOnly is not True and rawType == "LIMIT"` через `cancel_vst_order_by_id()`.
  * Watcher безпечний: скасовує `reduceOnly` орфани **лише коли на символі немає активної позиції** (`sym not in active_pos_symbols`, `:189`), а прострочені вхідні лімітки (`> 45m`) скасовує лише при `reduceOnly is not True and rawType == "LIMIT"` (`:237-238`).
  * Перенесення стопа в беззбиток (`move_vst_stop_loss`, `bingx_vst_adapter.py:1196-1298`) реалізовано еталонно (**create-first, cancel-second** з перевіркою підтвердженого `new_order_id`).
- **КРИТИЧНА ПРОГАЛИНА в CLI `cancel-open-orders` (`bingx_vst_adapter.py:495-538`, `qe_harness_cli.py:119-147`):**
  Функція `cancel_vst_open_orders(client, symbol)` скасовує **ВСІ** відкриті ордери на парі **без перевірки `reduceOnly` / `STOP_MARKET` / `TAKE_PROFIT_MARKET`**! Якщо оператор (або зовнішній скрипт завершення) викличе `qe_harness_cli.py cancel-open-orders --symbol BNBUSDT --live-vst` при відкритій позиції `BNBUSDT`, він **знищить активні захисні SL та TP**, залишивши 50x позицію голою! Прапорець `--entry-only` наразі відсутній і є обов'язковим.
- **Прогалина синхронізації `OrderLedger` та `ThesisMemoryStore` при відкладеному виконанні `LIMIT`:**
  Коли лімітний ордер виставляється зі статусом `SUBMITTED`, `OrderLedger` ніколи не оновлює його статус до `FILLED` чи `EXPIRED` після фактичного виконання/скасування у Watcher'і, а `ThesisMemoryStore` записує тезу як `ACTIVE` одразу при `SUBMITTED` (навіть якщо лімітка так і не налилась і протухла за TTL!).

### 7.2 Повний реєстр `7` критичних прогалин даних (`Data Blind Spots`)
1. **`liquidation_price = null` у відповіді BingX VST `fetch_positions`:** через це перевірка `near_liq` у `PositionProtectionWatcher` (`position_protection.py:290-294`) на VST ніколи не спрацьовує! Потрібен розрахунковий fallback для ISOLATED позицій: `entry * (1 - 0.995/lev)` для LONG та `entry * (1 + 0.995/lev)` для SHORT.
2. **Вибух волатильності `EGARCH(1,1,1)-t` та квантилів LGBM на вибірці `N=100` барів (`pipeline.py:270-295`):** оцінка Student-t на 99 прибутковостях дає важкі хвости (`vol=308.2 bps`, `vol_z=+15.24`), що роздуває квантилі `q05` до нереалістичних `-1954.6 bps` (`-19.5%` за 45 хв) і завищує `volatility_tail_risk`.
3. **Колапс стану `DOWN` у `CausalHMMFilter` (`P(DOWN)=0.00` + `hmmlearn` non-convergence):** `GaussianHMM(n_components=3)` на 100 свічках виділяє 1 стан під поодинокий екстремальний викид, залишаючи `P(DOWN)=0.00` у звичайному ведмежому тренді.
4. **`MarketDataHub` вимкнений (`ws_updates=0`) + розбіжність дефолтних символів (`BTCUSDT`) і mainnet WS vs VST стакана.**
5. **`LiqMap` ігнорує завантажений `open_interest` (`oi_series=None`) та генерує дублікати цінових рівнів** у CSV-виводі `analytics_enricher.py:108, 118-121`.
6. **`derivatives.long_short_ratio = null`, статичний `funding_rate = 0.0001` у пісочниці VST та вимкнений `ShadowTSFM` (`backend="none"`, `dis=0.00` завжди).**
7. **Марнотратство токенів у `P1` (`2,439+ SP tokens` на сирі 30 барів `1d/4h DELTA_BPS_V1`):** `1d` і `4h` вже стиснуті в `MACRO PROF` (`ema20/50, vwap, atr, rsi, macd, bb, adx, di_diff, div`); видалення сирих `1d/4h DELTA_BPS_V1` із `P1` заощадить `~2,800` токенів на кожному виклику без втрати якості!

---

## 8. Пріоритезований план правок перед `QE-06: Feature Engineering`

### P0 — Critical (Безпека позицій та усунення математичних вибухів)
1. **Стабілізувати `EGARCHVolatilityModel` та `CausalHMMFilter` (`QE-06`):**
   - Збільшити вікно навчання `ForecastPipeline` з `100` до `300–500` барів (`15m` та `1h`), замінити нестабільний на малих вибірках `dist="t"` без обмеження `nu` на `dist="normal"` (або GJR-GARCH з капом `vol_bps <= 3.0 * hist_vol`), а для `CausalHMMFilter` стандартизувати ознаки з winsorization (`±3σ`), щоб усунути `P(DOWN)=0.00` та `Model is not converging`.
2. **Додати `--entry-only` (за замовчуванням) у `cancel_vst_open_orders` / `qe_harness_cli.py cancel-open-orders`:**
   - Заборонити скасування `reduceOnly=True` / `STOP_MARKET` / `TAKE_PROFIT_MARKET` ордерів, поки на символі існує відкрита позиція (якщо не передано явний аварійний прапорець `--include-protective`).
3. **Додати розрахунковий fallback `liquidation_price` для ISOLATED позицій у `PositionProtectionWatcher`:**
   - Якщо біржа повертає `liquidation_price=null`, обчислювати `est_liq_price = entry * (1 ∓ (1/leverage - 0.005))`, щоб захист `near_liq <= 2.0%` реально працював на BingX VST.

### P1 — High (Підвищення Win Rate та якості сигналів)
4. **Жорсткий HTF + Macro-Beta гейт проти контртрендових входів:**
   - Заборонити (або вимагати `confidence >= 0.82` + `1h di_diff > 0`) відкриття `OPEN_LONG` на альткоїнах, коли одночасно `BTC_LEADER 4h <= -40 bps (BEAR)` і `1d/1h di_diff < 0` (це відсіче 100% головного кластера історичних збитків `-721 VST`), а в `P0` уточнити, що `LONG_LIQ` під ціною — це каскадний магніт пробою, а не «підтримка».
5. **Оновити `P0` для `BNBUSDT` на VST + прибрати дублікати в `LiqMap`:**
   - Прибрати `BNBUSDT` зі списку `< 5 bps` у `prompts.py:18` (або визначати режим динамічно виключно за фактичним `spr_bps`), дедуплікувати рівні `zones` у `analytics_enricher.py:120` та скоротити `limit_order_ttl_sec` із `45` хв до `20` хв.

### P2 — Nice-to-Have (Інфраструктура та економія квоти)
6. **Синхронізувати `HubConfig.symbols` / `OrderbookConfig.symbols` з `QUANTUMEDGE_DEFAULT_UNIVERSE` (`BNBUSDT,LINKUSDT,SUIUSDT`)** та додати прапорець відповідності середовища (`mainnet WS` дозволяти лише при `mainnet`, або в VST використовувати `Hub` тільки для тригерів `WakeupGate`, а не для `bid/ask` спреду).
7. **Стиснути `P1` на `~2,800 SP tokens`:** прибрати сирі 30-барові таблиці `DELTA_BPS_V1` для `1d` і `4h` із `P1` (залишивши `MACRO PROF` + `MACRO_LIQ` + `THESIS_MEMORY`), та оновлювати статус тез у `ThesisMemoryStore` при експірації ліміток.
