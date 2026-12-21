"""One-shot, unauthenticated public archive download & Track-2 index CLI; never submits orders.

Arena v3.0 Phase 1 upgrades:
  - Deterministic complete-bucket ``resample_1m_to_5m()`` bypassing BingX 30d 5m cap for 60d archives
  - BingX rate-limit hygiene (<= 0.85 req/s) with 100410 / 109429 backoff handling
  - Read-only 60d paginated Bybit V5 15m Open Interest (``oi_source="BYBIT_V5_HIST_PROXY"``)
  - Public BingX ``v2/quote/contracts`` precision snapshot reconciled against ``VenueProfile``
  - Chronological 44d Dev / 1d Purge / 15d Blind split metadata & ``blind_holdout_sha256``
  - ``--index-track2`` submode invoking ``Track2MicrostructureIndexer``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from quantum_edge_core.execution.bingx_vst_adapter import (
    ApiBudgetStats,
    BingXRestRateLimiter,
    create_public_bingx_mainnet_client,
    to_ccxt_swap_symbol as _to_ccxt_swap_symbol,
)
from quantum_edge_core.execution.venue_profile import (
    build_venue_profile,
    reconcile_specs_with_exchange_contracts,
)
from quantum_edge_core.market_data.external_signal_feeds import (
    fetch_bybit_v5_account_ratio_history,
    fetch_bybit_v5_earliest_listing_ts,
    fetch_bybit_v5_funding_history,
    fetch_bybit_v5_klines_history,
    fetch_bybit_v5_open_interest_history,
    fetch_bybit_v5_spot_klines_history,
    fetch_deribit_dvol_history,
)
from quantum_edge_core.market_data.replay_store import ARENA_TIMEFRAMES, CausalArenaDatasetStore
from quantum_edge_core.market_data.track2_indexer import (
    DEFAULT_TRACK2_INDEX_DIR,
    Track2MicrostructureIndexer,
)

OHLCV_COLUMNS = ["ts", "open", "high", "low", "close", "volume"]
BINGX_CONTRACTS_URL = "https://open-api.bingx.com/openApi/swap/v2/quote/contracts"
CORE_POOL_CANDIDATES = ("BNBUSDT", "LINKUSDT", "AAVEUSDT")
ANCHOR_POOL = ("BTCUSDT",)
ISOLATED_DYNDCA_POOL = ("XRPUSDT",)
FIVE_MIN_MS = 300_000
ONE_DAY_MS = 86_400_000


def _frame(rows, columns):
    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        return pd.DataFrame(
            {c: pd.Series(dtype="int64" if c == "ts" else "float64") for c in columns}
        )
    df["ts"] = df["ts"].astype("int64")
    for c in columns[1:]:
        df[c] = df[c].astype("float64")
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def resample_1m_to_tf(df_1m: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    """Deterministically resample complete ``tf_minutes``x 1m open-aligned buckets into closed OHLCV bars.

    Only buckets containing ALL ``tf_minutes`` underlying 1m bars (``count == tf_minutes``) are emitted.
    Zero partial or fabricated candles.
    """
    n_min = int(tf_minutes)
    if n_min < 1:
        raise ValueError(f"tf_minutes must be >= 1, got {tf_minutes}")
    if df_1m is None or df_1m.empty:
        return _frame([], OHLCV_COLUMNS)
    work = df_1m[OHLCV_COLUMNS].copy()
    work["ts"] = work["ts"].astype("int64")
    work = work.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    # Require strictly open-aligned 1m timestamps inside each bucket
    work = work[(work["ts"] % 60_000) == 0].copy()
    if work.empty:
        return _frame([], OHLCV_COLUMNS)
    step_ms = n_min * 60_000
    work["bucket_ts"] = (work["ts"] // step_ms) * step_ms
    grouped = work.groupby("bucket_ts", sort=True)
    counts = grouped["ts"].count()
    complete_buckets = counts[counts == n_min].index
    if len(complete_buckets) == 0:
        return _frame([], OHLCV_COLUMNS)
    sub = work[work["bucket_ts"].isin(complete_buckets)]
    agg = (
        sub.groupby("bucket_ts", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .reset_index()
        .rename(columns={"bucket_ts": "ts"})
    )
    agg["ts"] = agg["ts"].astype("int64")
    for col in OHLCV_COLUMNS[1:]:
        agg[col] = agg[col].astype("float64")
    return agg[OHLCV_COLUMNS].reset_index(drop=True)


def resample_1m_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Deterministically resample complete 5x 1m open-aligned buckets into closed 5m OHLCV bars."""
    return resample_1m_to_tf(df_1m, 5)


def _call_with_bingx_backoff(limiter, fn, *args, max_retries: int = 4, sleep_fn=time.sleep, **kwargs):
    """Wrap rate-limited BingX call with explicit pause on 100410 (300s ban) / 109429."""
    for attempt in range(max_retries):
        try:
            return limiter.call_with_rate_limit(fn, *args, **kwargs)
        except Exception as exc:
            msg = str(exc)
            is_100410 = "100410" in msg
            is_109429 = "109429" in msg or "429" in msg or "Rate limit" in msg
            if attempt >= max_retries - 1 or not (is_100410 or is_109429):
                raise
            wait_s = 300.0 if is_100410 else min(60.0, 5.0 * (2**attempt))
            sleep_fn(wait_s)
    raise RuntimeError("BingX backoff retry loop exhausted")


def fetch_ohlcv_paginated(
    client,
    limiter,
    symbol,
    tf,
    start_ms,
    end_ms,
    *,
    mark=False,
    limit: int | None = None,
    progress_every: int = 50,
):
    step = ARENA_TIMEFRAMES[tf][0]
    page_limit = int(limit) if limit is not None else (1440 if tf == "1m" else 1000)
    cursor, rows = start_ms, []
    page_idx = 0
    while cursor < end_ms:
        page_end = min(end_ms, cursor + page_limit * step)
        params = {"until": page_end - 1}
        if mark:
            params["price"] = "mark"  # Mapped to public markPriceKlines.
        page = _call_with_bingx_backoff(
            limiter, client.fetch_ohlcv, _to_ccxt_swap_symbol(symbol), tf, cursor, page_limit, params
        )
        rows.extend(r[:6] for r in page if cursor <= int(r[0]) < page_end)
        cursor = page_end
        page_idx += 1
        if progress_every > 0 and page_idx % progress_every == 0:
            kind = "mark_1m" if mark else tf
            print(
                f"[bingx_paginated] {symbol} {kind} page={page_idx} rows={len(rows)} cursor={cursor}/{end_ms}",
                flush=True,
            )
    return _frame(rows, OHLCV_COLUMNS)


def normalize_mark_open_timestamps(df):
    """CCXT BingX parse_ohlcv uses closeTime; map inclusive minute-end to open."""
    result = df.copy()
    if result.empty:
        return result
    remainder = result.ts % 60_000
    if not remainder.isin([0, 59_999]).all():
        raise ValueError("unrecognized mark kline timestamp alignment")
    result["ts"] = (result.ts // 60_000 * 60_000).astype("int64")
    return result.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def fetch_mark_klines_paginated(client, limiter, symbol, start_ms, end_ms):
    try:
        return (
            normalize_mark_open_timestamps(
                fetch_ohlcv_paginated(client, limiter, symbol, "1m", start_ms, end_ms, mark=True)
            ),
            None,
        )
    except Exception as exc:
        return _frame([], OHLCV_COLUMNS), type(exc).__name__ + ": " + str(exc)[:200]


def fetch_funding_history_paginated(client, limiter, symbol, start_ms, end_ms):
    rows, cursor = [], start_ms
    while cursor < end_ms:
        page = _call_with_bingx_backoff(
            limiter, client.fetch_funding_rate_history, _to_ccxt_swap_symbol(symbol), cursor, 1000
        )
        batch = [r for r in page if r.get("timestamp") is not None and cursor <= r["timestamp"] < end_ms]
        rows.extend((r["timestamp"], r["fundingRate"]) for r in batch)
        if not batch:
            break
        cursor = max(int(r["timestamp"]) for r in batch) + 1
        if len(page) < 1000:
            break
    return _frame(rows, ["ts", "funding_rate"])


def fetch_oi_history_failsoft(
    client,
    limiter,
    symbol,
    start_ms,
    end_ms,
    *,
    use_bybit_oi: bool = True,
    bybit_transport: httpx.BaseTransport | None = None,
):
    """Fetch 15m OI history: Bybit V5 primary (BYBIT_V5_HIST_PROXY) -> CCXT -> snapshot-only."""
    if use_bybit_oi:
        try:
            bybit_rows = fetch_bybit_v5_open_interest_history(
                symbol,
                start_ms=start_ms,
                end_ms=end_ms,
                interval="15min",
                transport=bybit_transport,
            )
            if bybit_rows:
                return _frame([(r["ts"], r["oi"]) for r in bybit_rows], ["ts", "oi"]), "BYBIT_V5_HIST_PROXY"
        except Exception:
            pass
    rows, cursor = [], start_ms
    if client is not None and getattr(client, "has", {}).get("fetchOpenInterestHistory"):
        try:
            while cursor < end_ms:
                page = _call_with_bingx_backoff(
                    limiter, client.fetch_open_interest_history, _to_ccxt_swap_symbol(symbol), "15m", cursor, 200
                )
                batch = [
                    (r["timestamp"], r.get("openInterestAmount") or r.get("openInterestValue"))
                    for r in page
                    if r.get("timestamp") is not None and cursor <= r["timestamp"] < end_ms
                ]
                rows.extend(batch)
                if not batch or len(page) < 200:
                    break
                cursor = max(r[0] for r in batch) + 1
            if rows:
                return _frame(rows, ["ts", "oi"]), "HISTORICAL"
        except Exception:
            pass
    if client is not None and hasattr(client, "fetch_open_interest"):
        try:
            r = _call_with_bingx_backoff(limiter, client.fetch_open_interest, _to_ccxt_swap_symbol(symbol))
            value = r.get("openInterestAmount") or r.get("openInterestValue")
            if value is not None and r.get("timestamp") is not None:
                return _frame([(r["timestamp"], value)], ["ts", "oi"]), "BINGX_SNAPSHOT_ONLY"
        except Exception:
            pass
    return _frame([], ["ts", "oi"]), "BINGX_SNAPSHOT_ONLY"


def fetch_bingx_contracts_snapshot(
    symbols: list[str],
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_sec: float = 8.0,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Fail-soft read-only fetch of BingX public v2/quote/contracts + VenueProfile reconciliation.

    Always returns a complete precision map (falling back to canonical ``VenueProfile``
    if any exchange field is omitted or the public endpoint is unreachable).
    """
    want = {s.upper() for s in symbols}
    captured_utc = datetime.now(timezone.utc).isoformat()
    profile = build_venue_profile("BINGX_MAINNET")
    rows: list[Any] = []
    source_tag = "VENUE_PROFILE_FALLBACK"
    try:
        with httpx.Client(transport=transport, timeout=timeout_sec) as cli:
            resp = cli.get(BINGX_CONTRACTS_URL)
            resp.raise_for_status()
            raw_data = resp.json().get("data") or []
            if isinstance(raw_data, list):
                rows = raw_data
                source_tag = "BINGX_V2_QUOTE_CONTRACTS"
    except Exception:
        rows = []
    if rows:
        reconciled_profile, discrepancies = reconcile_specs_with_exchange_contracts(profile, rows)
    else:
        reconciled_profile, discrepancies = profile, []
    snap: dict[str, dict[str, Any]] = {}
    for sym in sorted(want):
        spec = reconciled_profile.get_spec(sym)
        snap[sym] = {
            "symbol": sym,
            "tick_size": str(spec.tick_size),
            "qty_step": str(spec.qty_step),
            "max_leverage": int(spec.max_leverage),
            "mmr": float(spec.tier1_mmr),
            "tier1_mmr": float(spec.tier1_mmr),
            "captured_utc": captured_utc,
            "source": source_tag,
        }
    return snap, discrepancies


def compute_split_bounds(
    start_ms: int,
    end_ms: int,
    *,
    dev_days: int = 44,
    purge_days: int = 1,
    blind_days: int = 15,
) -> dict[str, int]:
    """Compute chronological Dev / Purge / Blind split bounds in epoch ms."""
    total_ms = end_ms - start_ms
    req_ms = (dev_days + purge_days + blind_days) * ONE_DAY_MS
    if total_ms >= req_ms:
        dev_start = start_ms
        dev_end = start_ms + dev_days * ONE_DAY_MS
        purge_start = dev_end
        purge_end = purge_start + purge_days * ONE_DAY_MS
        blind_start = purge_end
        blind_end = end_ms
    else:
        # Proportional fallback for shorter archives (e.g. 7d legacy test runs)
        dev_start = start_ms
        dev_end = start_ms + int(total_ms * 0.70)
        purge_start = dev_end
        purge_end = purge_start + min(ONE_DAY_MS, max(3_600_000, int(total_ms * 0.05)))
        blind_start = min(end_ms, purge_end)
        blind_end = end_ms
    return {
        "dev_start_ms": int(dev_start),
        "dev_end_ms": int(dev_end),
        "purge_start_ms": int(purge_start),
        "purge_end_ms": int(purge_end),
        "blind_start_ms": int(blind_start),
        "blind_end_ms": int(blind_end),
    }


def validate_continuity(df, step_ms, eval_start_ms, eval_end_ms):
    if df.empty:
        return dict(
            rows_total=0,
            rows_eval=0,
            monotonic=True,
            missing_bars=0,
            missing_bars_pct=0.0,
            duplicates=0,
        )
    ts = df.ts.to_numpy(dtype=np.int64)
    start = ((eval_start_ms + step_ms - 1) // step_ms) * step_ms
    expected = np.arange(start, eval_end_ms - step_ms + 1, step_ms, dtype=np.int64)
    actual = ts[(ts >= eval_start_ms) & (ts + step_ms <= eval_end_ms)]
    missing = len(np.setdiff1d(expected, actual))
    return dict(
        rows_total=len(df),
        rows_eval=len(actual),
        monotonic=bool(df.ts.is_monotonic_increasing),
        missing_bars=int(missing),
        missing_bars_pct=100 * missing / max(1, len(expected)),
        duplicates=int(df.ts.duplicated().sum()),
    )


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", default="BNBUSDT,LINKUSDT,AAVEUSDT,BTCUSDT,XRPUSDT")
    p.add_argument(
        "--preset",
        choices=["360d"],
        default=None,
        help="Named archive preset: '360d' sets days=355, dev=270, purge=3, blind=82, with-off-ohlcv",
    )
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--dev-days", type=int, default=44)
    p.add_argument("--purge-days", type=int, default=1)
    p.add_argument("--blind-days", type=int, default=15)
    p.add_argument("--end-utc")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--freeze-windows", action="store_true")
    p.add_argument(
        "--resample-5m-from-1m",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Resample 5m bars from complete 5x 1m buckets (auto-enabled when days > 25)",
    )
    p.add_argument(
        "--resample-15m-from-1m",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Resample 15m bars from complete 15x 1m buckets (auto-enabled when days > 80)",
    )
    p.add_argument("--no-bybit-oi", action="store_true", help="Disable Bybit V5 historical OI proxy")
    p.add_argument("--index-track2", action="store_true", help="Run isolated Track2MicrostructureIndexer mode")
    p.add_argument("--track2-src", type=Path, default=Path("data/track2_live_archive"))
    p.add_argument("--track2-max-chunks", type=int, default=None)
    p.add_argument(
        "--augment-off-ohlcv",
        action="store_true",
        help="Append-only off-OHLCV historical augmenter (Spot 1h, Deribit DVOL 1h, Bybit L/S ratio 1h) without modifying manifest.json",
    )
    p.add_argument(
        "--with-off-ohlcv",
        action="store_true",
        help="Automatically run off-OHLCV augmentation right after Track-1 BingX archive creation",
    )
    p.add_argument("--off-ohlcv-warmup-days", type=int, default=14)
    p.add_argument(
        "--build-cycle-4y",
        action="store_true",
        help="Build 4-year multi-cycle BTC universe archive (Bybit V5 Linear+Spot+OI+Funding+L/S + Deribit DVOL)",
    )
    p.add_argument(
        "--start-date",
        default="2022-01-01",
        help="Start UTC date (YYYY-MM-DD) for --build-cycle-4y",
    )
    p.add_argument(
        "--include-btc-1m",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include 4-year BTCUSDT 1m linear OHLCV in --build-cycle-4y (default: True)",
    )
    return p


def augment_off_ohlcv_archive(
    out_dir: Path | str,
    *,
    warmup_days: int = 14,
    transport: httpx.BaseTransport | None = None,
    sleep_sec: float = 0.05,
) -> dict[str, Any]:
    """Append-only off-OHLCV augmenter for an existing immutable Arena archive.

    NEVER modifies existing ``manifest.json`` or any existing Parquet files.
    Writes strictly additive files + ``manifest_off_ohlcv.json``.
    """
    root = Path(out_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Existing immutable archive manifest not found: {manifest_path}")
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    symbols = [str(s).upper() for s in base_manifest["symbols"]]
    eval_start_ms = int(base_manifest["eval_start_ms"])
    eval_end_ms = int(base_manifest["eval_end_ms"])
    fetch_start_ms = eval_start_ms - max(1, int(warmup_days)) * ONE_DAY_MS
    fetch_end_ms = eval_end_ms

    expected_1h = max(1, int((eval_end_ms - eval_start_ms) // 3_600_000))
    files_meta: dict[str, dict[str, Any]] = {}
    spot_sources: dict[str, str] = {}
    ls_coverages: dict[str, float] = {}
    spot_coverages: dict[str, float] = {}
    dvol_coverages: dict[str, float] = {}

    def _save_additive(name: str, df: pd.DataFrame, *, source: str) -> dict[str, Any]:
        path = root / name
        df.to_parquet(path, index=False)
        if not df.empty and "ts" in df.columns:
            ts_arr = df["ts"].to_numpy(dtype=np.int64)
            n_eval = int(np.sum((ts_arr >= eval_start_ms) & (ts_arr <= eval_end_ms)))
        else:
            n_eval = 0
        cov_pct = round(min(100.0, 100.0 * n_eval / float(expected_1h)), 2)
        meta = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows_total": int(len(df)),
            "rows_eval": n_eval,
            "coverage_pct": cov_pct,
            "source": source,
        }
        files_meta[name] = meta
        return meta

    for sym in symbols:
        df_spot = fetch_bybit_v5_spot_klines_history(
            sym,
            start_ms=fetch_start_ms,
            end_ms=fetch_end_ms,
            interval="60",
            transport=transport,
            sleep_sec=sleep_sec,
        )
        sp_src = str(df_spot.attrs.get("source") or "BYBIT_V5_SPOT")
        spot_sources[sym] = sp_src
        m_sp = _save_additive(f"{sym}_spot_1h.parquet", df_spot, source=sp_src)
        spot_coverages[sym] = float(m_sp["coverage_pct"])

        df_ls = fetch_bybit_v5_account_ratio_history(
            sym,
            start_ms=fetch_start_ms,
            end_ms=fetch_end_ms,
            period="1h",
            transport=transport,
            sleep_sec=sleep_sec,
        )
        m_ls = _save_additive(f"{sym}_ls_ratio_1h.parquet", df_ls, source="BYBIT_V5_ACCOUNT_RATIO")
        ls_coverages[sym] = float(m_ls["coverage_pct"])

    for cur in ("BTC", "ETH"):
        df_dvol = fetch_deribit_dvol_history(
            cur,
            start_ms=fetch_start_ms,
            end_ms=fetch_end_ms,
            resolution=3600,
            transport=transport,
            sleep_sec=sleep_sec,
        )
        m_dv = _save_additive(f"DERIBIT_{cur}_dvol_1h.parquet", df_dvol, source="DERIBIT_PUBLIC_V2")
        dvol_coverages[cur] = float(m_dv["coverage_pct"])

    unique_spot_sources = sorted(set(spot_sources.values()))
    top_spot_source = unique_spot_sources[0] if len(unique_spot_sources) == 1 else "MIXED_BYBIT_OKX_SPOT"
    off_manifest: dict[str, Any] = {
        "schema": "QE_ARENA_OFF_OHLCV_V33",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "parent_dataset_sha256": base_manifest.get("dataset_sha256"),
        "parent_blind_holdout_sha256": base_manifest.get("blind_holdout_sha256"),
        "symbols": symbols,
        "eval_start_ms": eval_start_ms,
        "eval_end_ms": eval_end_ms,
        "warmup_days": int(warmup_days),
        "spot_source": top_spot_source,
        "spot_sources": spot_sources,
        "dvol_source": "DERIBIT_PUBLIC_V2",
        "ls_ratio_source": "BYBIT_V5_ACCOUNT_RATIO",
        "coverage_summary": {
            "spot_1h_pct": spot_coverages,
            "dvol_1h_pct": dvol_coverages,
            "ls_ratio_1h_pct": ls_coverages,
        },
        "files": files_meta,
    }
    off_manifest["off_ohlcv_sha256"] = hashlib.sha256(
        json.dumps(off_manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (root / "manifest_off_ohlcv.json").write_text(
        json.dumps(off_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return off_manifest


def _ms_to_iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).isoformat()


def _build_macro_epochs(end_ms: int) -> dict[str, dict[str, Any]]:
    """Build the 4 named multi-cycle BTC macro epochs (2022–2026) for Arena v3.5."""
    def _utc_ms(iso_str: str) -> int:
        return int(datetime.fromisoformat(iso_str).timestamp() * 1000)

    e1_s = _utc_ms("2022-01-01T00:00:00+00:00")
    e1_e = _utc_ms("2022-12-31T23:59:59+00:00")
    e2_s = _utc_ms("2023-01-01T00:00:00+00:00")
    e2_e = _utc_ms("2023-12-31T23:59:59+00:00")
    e3_s = _utc_ms("2024-01-01T00:00:00+00:00")
    e3_e = _utc_ms("2024-12-31T23:59:59+00:00")
    e4_s = _utc_ms("2025-01-01T00:00:00+00:00")
    e4_e = max(int(end_ms), e4_s)
    return {
        "E1_2022_BEAR": {
            "start_utc": "2022-01-01",
            "end_utc": "2022-12-31",
            "start_ms": e1_s,
            "end_ms": e1_e,
        },
        "E2_2023_RECOVERY": {
            "start_utc": "2023-01-01",
            "end_utc": "2023-12-31",
            "start_ms": e2_s,
            "end_ms": e2_e,
        },
        "E3_2024_ETF_HALVING": {
            "start_utc": "2024-01-01",
            "end_utc": "2024-12-31",
            "start_ms": e3_s,
            "end_ms": e3_e,
        },
        "E4_2025_2026_INSTITUTIONAL": {
            "start_utc": "2025-01-01",
            "end_utc": _ms_to_iso_utc(e4_e)[:10],
            "start_ms": e4_s,
            "end_ms": e4_e,
        },
    }


def build_cycle_4y_dataset(
    out_dir: Path | str,
    *,
    symbols: list[str] | tuple[str, ...] = ("BTCUSDT", "BNBUSDT", "LINKUSDT", "AAVEUSDT", "XRPUSDT"),
    start_date: str = "2022-01-01",
    end_utc: str | None = None,
    include_btc_1m: bool = True,
    transport: httpx.BaseTransport | None = None,
    rate_limit_rps: float = 12.0,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Build immutable 4-year multi-cycle BTC universe archive (Bybit V5 + Deribit DVOL).

    Strictly enforces ``effective_start_ms = max(requested_start_ms, earliest_listing_ts_ms)``
    per symbol — NEVER fabricates or forward-fills pre-listing bars. Zero Binance Spot REST calls.
    """
    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("refusing to overwrite an existing immutable 4y dataset")
    root.mkdir(parents=True, exist_ok=True)

    clean_syms = list(dict.fromkeys(s.strip().upper() for s in symbols if str(s).strip()))
    if not clean_syms or any(not s.endswith("USDT") or not s.isalnum() for s in clean_syms):
        raise ValueError("invalid symbols")

    start_dt = datetime.fromisoformat(f"{start_date}T00:00:00+00:00") if "T" not in start_date else datetime.fromisoformat(start_date.replace("Z", "+00:00"))
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(end_utc.replace("Z", "+00:00")) if end_utc else datetime.now(timezone.utc)
    if end_dt.tzinfo is None:
        raise ValueError("end_utc must include timezone")

    req_start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000) // 3_600_000 * 3_600_000
    if end_ms <= req_start_ms:
        raise ValueError("end_utc must be after start_date")

    files_meta: dict[str, dict[str, Any]] = {}
    earliest_listing_by_sym: dict[str, int] = {}
    effective_start_by_sym: dict[str, int] = {}
    coverage_summary: dict[str, dict[str, float]] = {
        "linear_1h_pct": {},
        "spot_1h_pct": {},
        "oi_1h_pct": {},
        "funding_8h_pct": {},
        "ls_ratio_1h_pct": {},
        "dvol_1h_pct": {},
    }

    def _save_4y(name: str, df: pd.DataFrame, *, step_ms: int, eff_start: int, source: str) -> dict[str, Any]:
        path = root / name
        df.to_parquet(path, index=False)
        cont = validate_continuity(df, step_ms, eff_start, end_ms) if step_ms > 0 else {
            "rows_total": int(len(df)),
            "rows_eval": int(len(df)),
            "monotonic": bool(df["ts"].is_monotonic_increasing) if (not df.empty and "ts" in df.columns) else True,
            "missing_bars": 0,
            "missing_bars_pct": 0.0,
            "duplicates": int(df["ts"].duplicated().sum()) if (not df.empty and "ts" in df.columns) else 0,
        }
        expected_rows = max(1, int((end_ms - eff_start) // max(1, step_ms)))
        if not df.empty and "ts" in df.columns:
            ts_arr = df["ts"].to_numpy(dtype=np.int64)
            n_in = int(np.sum((ts_arr >= eff_start) & (ts_arr <= end_ms)))
        else:
            n_in = 0
        cov_pct = round(min(100.0, 100.0 * n_in / float(expected_rows)), 2)
        meta = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source": source,
            "coverage_pct": cov_pct,
            **cont,
        }
        files_meta[name] = meta
        return meta

    tf_specs = (("1h", "60", 3_600_000), ("4h", "240", 14_400_000), ("1d", "D", 86_400_000))
    sleep_s = (1.0 / float(rate_limit_rps)) if (rate_limit_rps and float(rate_limit_rps) > 0.0 and transport is None) else 0.0

    for sym in clean_syms:
        listing_lin = fetch_bybit_v5_earliest_listing_ts(
            sym, category="linear", transport=transport, sleep_fn=sleep_fn
        )
        listing_spot = fetch_bybit_v5_earliest_listing_ts(
            sym, category="spot", transport=transport, sleep_fn=sleep_fn
        )
        # Earliest reliable listing for linear derivatives; clamp start strictly to >= listing ts
        earliest_ts = listing_lin if listing_lin > 0 else listing_spot
        earliest_listing_by_sym[sym] = int(earliest_ts)
        eff_start_ms = max(req_start_ms, int(earliest_ts)) if earliest_ts > 0 else req_start_ms
        effective_start_by_sym[sym] = int(eff_start_ms)
        spot_eff_start_ms = max(req_start_ms, int(listing_spot)) if listing_spot > 0 else eff_start_ms

        for tf_name, bybit_iv, step_ms in tf_specs:
            df_lin = fetch_bybit_v5_klines_history(
                sym,
                category="linear",
                interval=bybit_iv,
                start_ms=eff_start_ms,
                end_ms=end_ms,
                rate_limit_rps=rate_limit_rps if transport is None else 0.0,
                transport=transport,
                sleep_fn=sleep_fn,
            )
            m_lin = _save_4y(
                f"{sym}_ohlcv_{tf_name}.parquet",
                df_lin,
                step_ms=step_ms,
                eff_start=eff_start_ms,
                source="BYBIT_V5_LINEAR",
            )
            if tf_name == "1h":
                coverage_summary["linear_1h_pct"][sym] = float(m_lin["coverage_pct"])

            df_spot = fetch_bybit_v5_klines_history(
                sym,
                category="spot",
                interval=bybit_iv,
                start_ms=spot_eff_start_ms,
                end_ms=end_ms,
                rate_limit_rps=rate_limit_rps if transport is None else 0.0,
                transport=transport,
                sleep_fn=sleep_fn,
            )
            m_sp = _save_4y(
                f"{sym}_spot_{tf_name}.parquet",
                df_spot,
                step_ms=step_ms,
                eff_start=spot_eff_start_ms,
                source="BYBIT_V5_SPOT",
            )
            if tf_name == "1h":
                coverage_summary["spot_1h_pct"][sym] = float(m_sp["coverage_pct"])

        if include_btc_1m and sym == "BTCUSDT":
            df_btc_1m = fetch_bybit_v5_klines_history(
                sym,
                category="linear",
                interval="1",
                start_ms=eff_start_ms,
                end_ms=end_ms,
                rate_limit_rps=rate_limit_rps if transport is None else 0.0,
                transport=transport,
                sleep_fn=sleep_fn,
            )
            _save_4y(
                f"{sym}_ohlcv_1m.parquet",
                df_btc_1m,
                step_ms=60_000,
                eff_start=eff_start_ms,
                source="BYBIT_V5_LINEAR",
            )

        # 1h OI (fail-soft)
        try:
            oi_rows = fetch_bybit_v5_open_interest_history(
                sym,
                start_ms=eff_start_ms,
                end_ms=end_ms,
                interval="1h",
                transport=transport,
                max_pages=250,
                sleep_sec=sleep_s,
            )
            df_oi = _frame([(r["ts"], r["oi"]) for r in oi_rows], ["ts", "oi"])
        except Exception:
            df_oi = _frame([], ["ts", "oi"])
        m_oi = _save_4y(
            f"{sym}_oi_1h.parquet",
            df_oi,
            step_ms=3_600_000,
            eff_start=eff_start_ms,
            source="BYBIT_V5_OI_1H",
        )
        coverage_summary["oi_1h_pct"][sym] = float(m_oi["coverage_pct"])

        # 8h Funding (fail-soft)
        try:
            df_fund = fetch_bybit_v5_funding_history(
                sym,
                start_ms=eff_start_ms,
                end_ms=end_ms,
                rate_limit_rps=rate_limit_rps if transport is None else 0.0,
                transport=transport,
                sleep_fn=sleep_fn,
            )
        except Exception:
            df_fund = _frame([], ["ts", "funding_rate"])
        m_fn = _save_4y(
            f"{sym}_funding.parquet",
            df_fund,
            step_ms=8 * 3_600_000,
            eff_start=eff_start_ms,
            source="BYBIT_V5_FUNDING",
        )
        coverage_summary["funding_8h_pct"][sym] = float(m_fn["coverage_pct"])

        # 1h L/S account ratio (fail-soft)
        try:
            df_ls = fetch_bybit_v5_account_ratio_history(
                sym,
                start_ms=eff_start_ms,
                end_ms=end_ms,
                period="1h",
                transport=transport,
                max_pages=100,
                sleep_sec=sleep_s,
            )
        except Exception:
            df_ls = _frame([], ["ts", "buy_ratio", "sell_ratio"])
        m_ls = _save_4y(
            f"{sym}_ls_ratio_1h.parquet",
            df_ls,
            step_ms=3_600_000,
            eff_start=eff_start_ms,
            source="BYBIT_V5_ACCOUNT_RATIO",
        )
        coverage_summary["ls_ratio_1h_pct"][sym] = float(m_ls["coverage_pct"])

    # Deribit 4y DVOL 1h (BTC & ETH)
    for cur in ("BTC", "ETH"):
        try:
            df_dv = fetch_deribit_dvol_history(
                cur,
                start_ms=req_start_ms,
                end_ms=end_ms,
                resolution=3600,
                transport=transport,
                sleep_sec=sleep_s,
            )
        except Exception:
            df_dv = _frame([], ["ts", "dvol_open", "dvol_high", "dvol_low", "dvol_close"])
        m_dv = _save_4y(
            f"DERIBIT_{cur}_dvol_1h.parquet",
            df_dv,
            step_ms=3_600_000,
            eff_start=req_start_ms,
            source="DERIBIT_PUBLIC_V2",
        )
        coverage_summary["dvol_1h_pct"][cur] = float(m_dv["coverage_pct"])

    core_symbols = [s for s in clean_syms if s in CORE_POOL_CANDIDATES]
    anchor_symbols = [s for s in clean_syms if s in ANCHOR_POOL]
    isolated_dyndca_symbols = [s for s in clean_syms if s in ISOLATED_DYNDCA_POOL]

    manifest_4y: dict[str, Any] = {
        "schema": "QE_CYCLE_4Y_DATASET_V35",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": clean_syms,
        "core_symbols": core_symbols,
        "anchor_symbols": anchor_symbols,
        "isolated_dyndca_symbols": isolated_dyndca_symbols,
        "requested_start_ms": req_start_ms,
        "eval_start_ms": req_start_ms,
        "eval_end_ms": end_ms,
        "start_utc": _ms_to_iso_utc(req_start_ms),
        "end_utc": _ms_to_iso_utc(end_ms),
        "include_btc_1m": bool(include_btc_1m),
        "l2_source": "HISTORICAL_PROXY",
        "oi_source": "BYBIT_V5_OI_1H",
        "dvol_source": "DERIBIT_PUBLIC_V2",
        "earliest_listing_ts_ms": earliest_listing_by_sym,
        "effective_start_ms": effective_start_by_sym,
        "macro_epochs": _build_macro_epochs(end_ms),
        "coverage_summary": coverage_summary,
        "files": files_meta,
    }
    manifest_4y["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest_4y, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (root / "cycle_4y_manifest.json").write_text(
        json.dumps(manifest_4y, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_4y


def _build_blind_holdout_sha256(manifest: dict[str, Any]) -> str:
    payload = {
        "files": {k: v.get("sha256") for k, v in sorted(manifest.get("files", {}).items())},
        "split_bounds": {
            k: manifest.get(k)
            for k in (
                "dev_start_ms",
                "dev_end_ms",
                "purge_start_ms",
                "purge_end_ms",
                "blind_start_ms",
                "blind_end_ms",
            )
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_bingx_native_archive(
    *,
    out_dir: Path | str,
    symbols: list[str],
    days: int = 60,
    dev_days: int = 44,
    purge_days: int = 1,
    blind_days: int = 15,
    end_utc: str | None = None,
    resample_5m_from_1m: bool | None = None,
    resample_15m_from_1m: bool | None = None,
    no_bybit_oi: bool = False,
    with_off_ohlcv: bool = False,
    off_ohlcv_warmup_days: int = 14,
    freeze_windows: bool = False,
    client: Any = None,
    limiter: Any = None,
    contracts_transport: httpx.BaseTransport | None = None,
    bybit_oi_transport: httpx.BaseTransport | None = None,
    off_ohlcv_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Build immutable BingX Native Track-1 archive (60d/180d/360d) with optional integrated Off-OHLCV."""
    out_path = Path(out_dir)
    if days < 1:
        raise ValueError("days must be positive")
    clean_syms = list(dict.fromkeys(s.strip().upper() for s in symbols if str(s).strip()))
    if not clean_syms or any(not s.endswith("USDT") or not s.isalnum() for s in clean_syms):
        raise ValueError("invalid symbols")
    if freeze_windows and "BTCUSDT" not in clean_syms:
        raise ValueError("BTCUSDT is required for causal regime windows")
    end = datetime.fromisoformat(end_utc.replace("Z", "+00:00")) if end_utc else datetime.now(timezone.utc)
    if end.tzinfo is None:
        raise ValueError("end-utc must include timezone")
    end_ms = int(end.timestamp() * 1000) // FIVE_MIN_MS * FIVE_MIN_MS
    start_ms = end_ms - days * ONE_DAY_MS
    if out_path.exists() and any(out_path.iterdir()):
        raise FileExistsError("refusing to overwrite an existing immutable dataset")
    out_path.mkdir(parents=True, exist_ok=True)

    use_resample_5m = bool(resample_5m_from_1m) if resample_5m_from_1m is not None else (days > 25)
    use_resample_15m = bool(resample_15m_from_1m) if resample_15m_from_1m is not None else (days > 80)
    split_bounds = compute_split_bounds(
        start_ms,
        end_ms,
        dev_days=dev_days,
        purge_days=purge_days,
        blind_days=blind_days,
    )
    core_symbols = [s for s in clean_syms if s in CORE_POOL_CANDIDATES]
    anchor_symbols = [s for s in clean_syms if s in ANCHOR_POOL]
    isolated_dyndca_symbols = [s for s in clean_syms if s in ISOLATED_DYNDCA_POOL]

    stats = ApiBudgetStats()
    # BingX IP rate-limit hygiene: <= 0.85 req/s on 1/s endpoints (klines, fundingRate)
    eff_limiter = limiter if limiter is not None else BingXRestRateLimiter(rate_per_sec=0.85, burst=1, stats=stats)
    eff_client = client if client is not None else create_public_bingx_mainnet_client()
    contracts_snap, contracts_diff = fetch_bingx_contracts_snapshot(clean_syms, transport=contracts_transport)

    # Persist contracts_precision_snapshot.json alongside manifest.json
    contracts_snap_path = out_path / "contracts_precision_snapshot.json"
    contracts_snap_payload = {
        "schema": "QE_CONTRACTS_PRECISION_SNAPSHOT_V35",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": contracts_snap,
        "discrepancies": contracts_diff,
    }
    contracts_snap_path.write_text(
        json.dumps(contracts_snap_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    contracts_snap_sha = hashlib.sha256(contracts_snap_path.read_bytes()).hexdigest()

    manifest: dict[str, Any] = dict(
        schema="QE_ARENA_60D_DATASET_V3" if days > 7 else "QE_ARENA_7D_DATASET_V3",
        symbols=clean_syms,
        core_symbols=core_symbols,
        anchor_symbols=anchor_symbols,
        isolated_dyndca_symbols=isolated_dyndca_symbols,
        eval_start_ms=start_ms,
        eval_end_ms=end_ms,
        days=days,
        **split_bounds,
        dev_window_utc=[_ms_to_iso_utc(split_bounds["dev_start_ms"]), _ms_to_iso_utc(split_bounds["dev_end_ms"])],
        purge_window_utc=[_ms_to_iso_utc(split_bounds["purge_start_ms"]), _ms_to_iso_utc(split_bounds["purge_end_ms"])],
        blind_window_utc=[_ms_to_iso_utc(split_bounds["blind_start_ms"]), _ms_to_iso_utc(split_bounds["blind_end_ms"])],
        l2_source="HISTORICAL_PROXY",
        index_source="MARK_PROXY",
        oi_source="BYBIT_V5_HIST_PROXY" if not no_bybit_oi else "BINGX_SNAPSHOT_ONLY",
        oi_sources={},
        resample_5m_from_1m=use_resample_5m,
        resample_15m_from_1m=use_resample_15m,
        contracts_precision_snapshot_file="contracts_precision_snapshot.json",
        contracts_precision_snapshot_sha256=contracts_snap_sha,
        exchange_contracts_snapshot=contracts_snap,
        exchange_contracts_discrepancies=contracts_diff,
        files={},
    )

    def save(name, df, extra=None):
        path = out_path / name
        df.to_parquet(path, index=False)
        manifest["files"][name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows_total": len(df),
            **(extra or {}),
        }

    for symbol in clean_syms:
        df_1m_cache: pd.DataFrame | None = None
        for tf, (step, warmup) in ARENA_TIMEFRAMES.items():
            if tf == "1m":
                eff_warmup = warmup
                if use_resample_5m:
                    eff_warmup = max(eff_warmup, 350 * 5 + 5)
                if use_resample_15m:
                    eff_warmup = max(eff_warmup, 350 * 15 + 15)
                df_1m_cache = fetch_ohlcv_paginated(
                    eff_client, eff_limiter, symbol, "1m", (start_ms // step) * step - eff_warmup * step, end_ms
                )
                save(f"{symbol}_ohlcv_1m.parquet", df_1m_cache, validate_continuity(df_1m_cache, step, start_ms, end_ms))
                print(symbol, "1m", manifest["files"][f"{symbol}_ohlcv_1m.parquet"], flush=True)
            elif tf == "5m" and use_resample_5m and df_1m_cache is not None:
                df_5m = resample_1m_to_tf(df_1m_cache, 5)
                save(
                    f"{symbol}_ohlcv_5m.parquet",
                    df_5m,
                    {"resampled_from_1m": True, **validate_continuity(df_5m, step, start_ms, end_ms)},
                )
                print(symbol, "5m(resampled)", manifest["files"][f"{symbol}_ohlcv_5m.parquet"], flush=True)
            elif tf == "15m" and use_resample_15m and df_1m_cache is not None:
                df_15m = resample_1m_to_tf(df_1m_cache, 15)
                save(
                    f"{symbol}_ohlcv_15m.parquet",
                    df_15m,
                    {"resampled_from_1m": True, **validate_continuity(df_15m, step, start_ms, end_ms)},
                )
                print(symbol, "15m(resampled)", manifest["files"][f"{symbol}_ohlcv_15m.parquet"], flush=True)
            else:
                df = fetch_ohlcv_paginated(
                    eff_client, eff_limiter, symbol, tf, (start_ms // step) * step - warmup * step, end_ms
                )
                save(f"{symbol}_ohlcv_{tf}.parquet", df, validate_continuity(df, step, start_ms, end_ms))
                print(symbol, tf, manifest["files"][f"{symbol}_ohlcv_{tf}.parquet"], flush=True)

        mark, error = fetch_mark_klines_paginated(eff_client, eff_limiter, symbol, start_ms - 400 * 60_000, end_ms)
        save(
            f"{symbol}_mark_1m.parquet",
            mark,
            {
                "error": error,
                "timestamp_semantics": "OPEN_MS_NORMALIZED_FROM_CCXT_CLOSE_TIME",
                **validate_continuity(mark, 60_000, start_ms, end_ms),
            },
        )
        funding = fetch_funding_history_paginated(eff_client, eff_limiter, symbol, start_ms - 8 * 3_600_000, end_ms)
        save(f"{symbol}_funding.parquet", funding)
        oi, source = fetch_oi_history_failsoft(
            eff_client,
            eff_limiter,
            symbol,
            start_ms - 350 * 900_000,
            end_ms,
            use_bybit_oi=(not no_bybit_oi),
            bybit_transport=bybit_oi_transport,
        )
        manifest["oi_sources"][symbol] = source
        save(f"{symbol}_oi_15m.parquet", oi, {"oi_source": source})

    # Reconcile top-level oi_source if every symbol fell back to snapshot-only
    if manifest["oi_sources"] and all(v != "BYBIT_V5_HIST_PROXY" for v in manifest["oi_sources"].values()):
        manifest["oi_source"] = "BINGX_SNAPSHOT_ONLY"

    manifest["blind_holdout_sha256"] = _build_blind_holdout_sha256(manifest)
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest["api_stats"] = stats.snapshot()
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if freeze_windows:
        store = CausalArenaDatasetStore(out_path)
        specs = store.select_stratified_event_windows(
            trading_symbols=tuple(core_symbols or [s for s in clean_syms if s not in ("BTCUSDT", "XRPUSDT")])
        )
        store.save_frozen_windows(specs, out_path / "frozen_t0_windows.jsonl.gz")
        print("FROZEN_WINDOWS", len(specs), flush=True)
    if with_off_ohlcv:
        off_man = augment_off_ohlcv_archive(
            out_path,
            warmup_days=off_ohlcv_warmup_days,
            transport=off_ohlcv_transport,
            sleep_sec=0.0 if off_ohlcv_transport is not None else 0.05,
        )
        print("OFF_OHLCV_SHA256", off_man["off_ohlcv_sha256"], flush=True)
    print("DATASET_SHA256", manifest["dataset_sha256"], flush=True)
    return manifest


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.index_track2:
        indexer = Track2MicrostructureIndexer()
        out_dir = args.out_dir or DEFAULT_TRACK2_INDEX_DIR
        t2_manifest = indexer.index_directory(
            args.track2_src,
            out_dir,
            max_chunks=args.track2_max_chunks,
        )
        print("TRACK2_SHA256", t2_manifest["track2_sha256"], flush=True)
        return 0

    if args.augment_off_ohlcv:
        off_man = augment_off_ohlcv_archive(
            args.out_dir,
            warmup_days=args.off_ohlcv_warmup_days,
        )
        print("OFF_OHLCV_SHA256", off_man["off_ohlcv_sha256"], flush=True)
        print("COVERAGE_SUMMARY", json.dumps(off_man["coverage_summary"], sort_keys=True), flush=True)
        return 0

    symbols = list(dict.fromkeys(s.strip().upper() for s in args.symbols.split(",") if s.strip()))

    if args.build_cycle_4y:
        man_4y = build_cycle_4y_dataset(
            args.out_dir,
            symbols=symbols,
            start_date=args.start_date,
            end_utc=args.end_utc,
            include_btc_1m=bool(args.include_btc_1m),
        )
        print("CYCLE_4Y_SHA256", man_4y["dataset_sha256"], flush=True)
        print("COVERAGE_SUMMARY", json.dumps(man_4y["coverage_summary"], sort_keys=True), flush=True)
        return 0

    days = args.days
    dev_days = args.dev_days
    purge_days = args.purge_days
    blind_days = args.blind_days
    with_off_ohlcv = bool(args.with_off_ohlcv)
    if args.preset == "360d":
        days = 355
        dev_days = 270
        purge_days = 3
        blind_days = 82
        with_off_ohlcv = True

    build_bingx_native_archive(
        out_dir=args.out_dir,
        symbols=symbols,
        days=days,
        dev_days=dev_days,
        purge_days=purge_days,
        blind_days=blind_days,
        end_utc=args.end_utc,
        resample_5m_from_1m=args.resample_5m_from_1m,
        resample_15m_from_1m=args.resample_15m_from_1m,
        no_bybit_oi=bool(args.no_bybit_oi),
        with_off_ohlcv=with_off_ohlcv,
        off_ohlcv_warmup_days=args.off_ohlcv_warmup_days,
        freeze_windows=bool(args.freeze_windows),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
