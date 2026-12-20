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


def fetch_ohlcv_paginated(client, limiter, symbol, tf, start_ms, end_ms, *, mark=False):
    step = ARENA_TIMEFRAMES[tf][0]
    cursor, rows = start_ms, []
    while cursor < end_ms:
        page_end = min(end_ms, cursor + 1000 * step)
        params = {"until": page_end - 1}
        if mark:
            params["price"] = "mark"  # Mapped to public markPriceKlines.
        page = _call_with_bingx_backoff(
            limiter, client.fetch_ohlcv, _to_ccxt_swap_symbol(symbol), tf, cursor, 1000, params
        )
        rows.extend(r[:6] for r in page if cursor <= int(r[0]) < page_end)
        cursor = page_end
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
    """Fail-soft read-only fetch of BingX public v2/quote/contracts + VenueProfile reconciliation."""
    want = {s.upper() for s in symbols}
    try:
        with httpx.Client(transport=transport, timeout=timeout_sec) as cli:
            resp = cli.get(BINGX_CONTRACTS_URL)
            resp.raise_for_status()
            rows = resp.json().get("data") or []
    except Exception:
        return {}, []
    if not isinstance(rows, list):
        return {}, []
    profile = build_venue_profile("BINGX_MAINNET")
    reconciled_profile, discrepancies = reconcile_specs_with_exchange_contracts(profile, rows)
    snap: dict[str, dict[str, Any]] = {}
    for sym in sorted(want):
        spec = reconciled_profile.get_spec(sym)
        snap[sym] = {
            "symbol": sym,
            "tick_size": str(spec.tick_size),
            "qty_step": str(spec.qty_step),
            "max_leverage": int(spec.max_leverage),
            "tier1_mmr": float(spec.tier1_mmr),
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
    p.add_argument("--no-bybit-oi", action="store_true", help="Disable Bybit V5 60d historical OI proxy")
    p.add_argument("--index-track2", action="store_true", help="Run isolated Track2MicrostructureIndexer mode")
    p.add_argument("--track2-src", type=Path, default=Path("data/track2_live_archive"))
    p.add_argument("--track2-max-chunks", type=int, default=None)
    p.add_argument(
        "--augment-off-ohlcv",
        action="store_true",
        help="Append-only off-OHLCV historical augmenter (Spot 1h, Deribit DVOL 1h, Bybit L/S ratio 1h) without modifying manifest.json",
    )
    p.add_argument("--off-ohlcv-warmup-days", type=int, default=14)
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

    if args.days < 1:
        raise ValueError("days must be positive")
    symbols = list(dict.fromkeys(s.strip().upper() for s in args.symbols.split(",") if s.strip()))
    if not symbols or any(not s.endswith("USDT") or not s.isalnum() for s in symbols):
        raise ValueError("invalid symbols")
    if args.freeze_windows and "BTCUSDT" not in symbols:
        raise ValueError("BTCUSDT is required for causal regime windows")
    end = datetime.fromisoformat(args.end_utc.replace("Z", "+00:00")) if args.end_utc else datetime.now(timezone.utc)
    if end.tzinfo is None:
        raise ValueError("end-utc must include timezone")
    end_ms = int(end.timestamp() * 1000) // FIVE_MIN_MS * FIVE_MIN_MS
    start_ms = end_ms - args.days * ONE_DAY_MS
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("refusing to overwrite an existing immutable dataset")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    use_resample_5m = bool(args.resample_5m_from_1m) if args.resample_5m_from_1m is not None else (args.days > 25)
    use_resample_15m = bool(args.resample_15m_from_1m) if args.resample_15m_from_1m is not None else (args.days > 80)
    split_bounds = compute_split_bounds(
        start_ms,
        end_ms,
        dev_days=args.dev_days,
        purge_days=args.purge_days,
        blind_days=args.blind_days,
    )
    core_symbols = [s for s in symbols if s in CORE_POOL_CANDIDATES]
    anchor_symbols = [s for s in symbols if s in ANCHOR_POOL]
    isolated_dyndca_symbols = [s for s in symbols if s in ISOLATED_DYNDCA_POOL]

    stats = ApiBudgetStats()
    # BingX IP rate-limit hygiene: <= 0.85 req/s on 1/s endpoints (klines, fundingRate)
    limiter = BingXRestRateLimiter(rate_per_sec=0.85, burst=1, stats=stats)
    client = create_public_bingx_mainnet_client()
    contracts_snap, contracts_diff = fetch_bingx_contracts_snapshot(symbols)

    manifest: dict[str, Any] = dict(
        schema="QE_ARENA_60D_DATASET_V3" if args.days > 7 else "QE_ARENA_7D_DATASET_V3",
        symbols=symbols,
        core_symbols=core_symbols,
        anchor_symbols=anchor_symbols,
        isolated_dyndca_symbols=isolated_dyndca_symbols,
        eval_start_ms=start_ms,
        eval_end_ms=end_ms,
        days=args.days,
        **split_bounds,
        l2_source="HISTORICAL_PROXY",
        index_source="MARK_PROXY",
        oi_source="BYBIT_V5_HIST_PROXY" if not args.no_bybit_oi else "BINGX_SNAPSHOT_ONLY",
        oi_sources={},
        resample_5m_from_1m=use_resample_5m,
        resample_15m_from_1m=use_resample_15m,
        exchange_contracts_snapshot=contracts_snap,
        exchange_contracts_discrepancies=contracts_diff,
        files={},
    )

    def save(name, df, extra=None):
        path = args.out_dir / name
        df.to_parquet(path, index=False)
        manifest["files"][name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows_total": len(df),
            **(extra or {}),
        }

    for symbol in symbols:
        df_1m_cache: pd.DataFrame | None = None
        for tf, (step, warmup) in ARENA_TIMEFRAMES.items():
            if tf == "1m":
                eff_warmup = warmup
                if use_resample_5m:
                    eff_warmup = max(eff_warmup, 350 * 5 + 5)
                if use_resample_15m:
                    eff_warmup = max(eff_warmup, 350 * 15 + 15)
                df_1m_cache = fetch_ohlcv_paginated(
                    client, limiter, symbol, "1m", (start_ms // step) * step - eff_warmup * step, end_ms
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
                    client, limiter, symbol, tf, (start_ms // step) * step - warmup * step, end_ms
                )
                save(f"{symbol}_ohlcv_{tf}.parquet", df, validate_continuity(df, step, start_ms, end_ms))
                print(symbol, tf, manifest["files"][f"{symbol}_ohlcv_{tf}.parquet"], flush=True)

        mark, error = fetch_mark_klines_paginated(client, limiter, symbol, start_ms - 400 * 60_000, end_ms)
        save(
            f"{symbol}_mark_1m.parquet",
            mark,
            {
                "error": error,
                "timestamp_semantics": "OPEN_MS_NORMALIZED_FROM_CCXT_CLOSE_TIME",
                **validate_continuity(mark, 60_000, start_ms, end_ms),
            },
        )
        funding = fetch_funding_history_paginated(client, limiter, symbol, start_ms - 8 * 3_600_000, end_ms)
        save(f"{symbol}_funding.parquet", funding)
        oi, source = fetch_oi_history_failsoft(
            client, limiter, symbol, start_ms - 350 * 900_000, end_ms, use_bybit_oi=(not args.no_bybit_oi)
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
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.freeze_windows:
        store = CausalArenaDatasetStore(args.out_dir)
        specs = store.select_stratified_event_windows(
            trading_symbols=tuple(core_symbols or [s for s in symbols if s not in ("BTCUSDT", "XRPUSDT")])
        )
        store.save_frozen_windows(specs, args.out_dir / "frozen_t0_windows.jsonl.gz")
        print("FROZEN_WINDOWS", len(specs), flush=True)
    print("DATASET_SHA256", manifest["dataset_sha256"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
