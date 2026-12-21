"""RAM-First MarketSnapshotRecorder and deterministic MarketReplayReader (QE-04).

Uses ``BufferedJsonlArchiver`` from ``storage_policy.py`` so recorded market
bundles stay strictly in RAM until batch-flushed or explicitly closed (zero
per-cycle streaming writes to SSD).
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from quantum_edge_core.execution.storage_policy import (
    BufferedJsonlArchiver,
    get_ram_tmp_dir,
)
from quantum_edge_core.orchestrator.deterministic_orchestrator import PreFetchedBundle


class MarketSnapshotRecorder:
    """RAM-buffered recorder persisting PreFetchedBundles in batches for replay/ablation."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        flush_max_items: int = 32,
        flush_interval_sec: float = 60.0,
    ) -> None:
        target = (
            Path(path)
            if path is not None
            else get_ram_tmp_dir("replay") / f"replay_{int(time.time())}_{uuid.uuid4().hex[:6]}.jsonl"
        )
        self._archiver = BufferedJsonlArchiver(
            target,
            flush_max_items=flush_max_items,
            flush_interval_sec=flush_interval_sec,
        )
        self.records_appended: int = 0

    @property
    def path(self) -> Path:
        return self._archiver.path

    @property
    def pending_count(self) -> int:
        return self._archiver.pending_count

    def record_bundle(
        self,
        bundle: PreFetchedBundle | Any,
        *,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> bool:
        """Append a PreFetchedBundle to the in-RAM buffer; returns True if batch flushed."""
        row: dict[str, Any] = {
            "schema": "QE_REPLAY_BUNDLE_V1",
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "snapshot_id": str(getattr(bundle, "snapshot_id", "")),
            "fetch_ms": float(getattr(bundle, "fetch_ms", 0.0) or 0.0),
            "vst_status": dict(getattr(bundle, "vst_status", None) or {}),
            "contexts_by_symbol": dict(getattr(bundle, "contexts_by_symbol", None) or {}),
            "market_leader": getattr(bundle, "market_leader", None),
        }
        if extra_meta:
            row["meta"] = dict(extra_meta)
        self.records_appended += 1
        return self._archiver.append(row)

    def flush(self) -> int:
        return self._archiver.flush()

    def close(self) -> int:
        return self._archiver.close()

    def __enter__(self) -> MarketSnapshotRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MarketReplayReader:
    """Deterministic reader reconstructing PreFetchedBundle sequences from JSONL archives."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def iter_records(self) -> Iterator[dict[str, Any]]:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj

    def load_bundles(self) -> list[PreFetchedBundle]:
        bundles: list[PreFetchedBundle] = []
        for rec in self.iter_records():
            bundles.append(
                PreFetchedBundle(
                    snapshot_id=str(rec.get("snapshot_id") or "replay-snap"),
                    vst_status=dict(rec.get("vst_status") or {}),
                    contexts_by_symbol=dict(rec.get("contexts_by_symbol") or {}),
                    fetch_ms=float(rec.get("fetch_ms") or 0.0),
                    market_leader=rec.get("market_leader"),
                )
            )
        return bundles


__all__ = ["MarketReplayReader", "MarketSnapshotRecorder"]

# Track-1 historical arena store. Future-path methods are deliberately separate
# from the information set supplied to decision models.
import gzip
import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quantum_edge_core.execution.venue_profile import build_venue_profile

ARENA_TIMEFRAMES = {
    '1m': (60_000, 400), '5m': (300_000, 350), '15m': (900_000, 350),
    '1h': (3_600_000, 320), '4h': (14_400_000, 150), '1d': (86_400_000, 100),
}


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def arena_bundle_sha256(bundle: PreFetchedBundle) -> str:
    return hashlib.sha256(_canonical_bytes(asdict(bundle))).hexdigest()


@dataclass(frozen=True, slots=True)
class ArenaWindowSpecV3:
    window_id: str
    t0_ms: int
    regime_bucket: str
    event_score: float
    trigger_reasons: tuple[str, ...]
    bundle_sha256: str


class CausalArenaDatasetStore:
    """Immutable-on-disk archive read into RAM; all decision slices end at bar close.

    Auto-detects both BingX Native archives (``manifest.json``: 7d/60d/180d/360d + optional
    ``contracts_precision_snapshot.json``) and 4-year multi-cycle archives
    (``cycle_4y_manifest.json``: ``QE_CYCLE_4Y_DATASET_V35``).
    """

    def __init__(self, dataset_dir: Path | str, *, compact_1m_float32: bool = True):
        self.dataset_dir = Path(dataset_dir)
        self.compact_1m_float32: bool = bool(compact_1m_float32)

        man_path = self.dataset_dir / 'manifest.json'
        man_4y_path = self.dataset_dir / 'cycle_4y_manifest.json'
        if man_path.is_file():
            self.manifest = json.loads(man_path.read_text(encoding='utf-8'))
            self.is_cycle_4y: bool = str(self.manifest.get('schema') or '') == 'QE_CYCLE_4Y_DATASET_V35'
        elif man_4y_path.is_file():
            self.manifest = json.loads(man_4y_path.read_text(encoding='utf-8'))
            self.is_cycle_4y = True
        else:
            raise FileNotFoundError(
                f'Neither manifest.json nor cycle_4y_manifest.json found in {self.dataset_dir}'
            )

        self.eval_start_ms = int(self.manifest['eval_start_ms'])
        self.eval_end_ms = int(self.manifest['eval_end_ms'])
        self.dataset_sha256 = self.manifest['dataset_sha256']
        self.l2_source = str(self.manifest.get('l2_source') or 'HISTORICAL_PROXY')
        self.oi_source = str(self.manifest.get('oi_source') or 'BINGX_SNAPSHOT_ONLY')
        # Chronological Dev / Purge / Blind bounds (backward compatible with legacy 7d & 4y manifests)
        total_ms = self.eval_end_ms - self.eval_start_ms
        self.dev_start_ms = int(self.manifest.get('dev_start_ms', self.eval_start_ms))
        self.dev_end_ms = int(self.manifest.get('dev_end_ms', self.eval_start_ms + int(total_ms * 0.70)))
        self.purge_start_ms = int(self.manifest.get('purge_start_ms', self.dev_end_ms))
        self.purge_end_ms = int(self.manifest.get('purge_end_ms', self.purge_start_ms))
        self.blind_start_ms = int(self.manifest.get('blind_start_ms', self.purge_end_ms))
        self.blind_end_ms = int(self.manifest.get('blind_end_ms', self.eval_end_ms))
        self.dev_bounds: tuple[int, int] = (self.dev_start_ms, self.dev_end_ms)
        self.purge_bounds: tuple[int, int] = (self.purge_start_ms, self.purge_end_ms)
        self.blind_bounds: tuple[int, int] = (self.blind_start_ms, self.blind_end_ms)

        raw_syms = tuple(s.upper() for s in self.manifest['symbols'])
        manifest_core = self.manifest.get('core_symbols')
        if manifest_core is not None:
            self.core_symbols: tuple[str, ...] = tuple(
                s.upper() for s in manifest_core if s.upper() not in ('BTCUSDT', 'XRPUSDT')
            )
        else:
            self.core_symbols = tuple(s for s in raw_syms if s not in ('BTCUSDT', 'XRPUSDT'))
        self.anchor_symbols: tuple[str, ...] = tuple(
            s.upper() for s in (self.manifest.get('anchor_symbols') or [s for s in raw_syms if s == 'BTCUSDT'])
        )
        self.isolated_dyndca_symbols: tuple[str, ...] = tuple(
            s.upper() for s in (self.manifest.get('isolated_dyndca_symbols') or [s for s in raw_syms if s == 'XRPUSDT'])
        )
        self.blind_holdout_sha256: str | None = self.manifest.get('blind_holdout_sha256')

        # Listing guards & macro-epoch metadata (Arena v3.5 4y support)
        self.earliest_listing_ts_ms: dict[str, int] = {
            str(k).upper(): int(v)
            for k, v in (self.manifest.get('earliest_listing_ts_ms') or {}).items()
            if v is not None and int(v) > 0
        }
        self.macro_epochs: dict[str, dict[str, Any]] = dict(self.manifest.get('macro_epochs') or {})

        # Optional contracts_precision_snapshot.json (360d BingX native)
        snap_path = self.dataset_dir / 'contracts_precision_snapshot.json'
        self.contracts_precision_snapshot: dict[str, Any] | None = (
            json.loads(snap_path.read_text(encoding='utf-8')) if snap_path.is_file() else None
        )

        self._ohlcv, self._mark_1m, self._funding, self._oi_15m = {}, {}, {}, {}
        ohlcv_cols = ['ts', 'open', 'high', 'low', 'close', 'volume']
        for symbol in self.manifest['symbols']:
            for tf in ARENA_TIMEFRAMES:
                fname = f'{symbol}_ohlcv_{tf}.parquet'
                if self.is_cycle_4y and not (self.dataset_dir / fname).is_file():
                    self._ohlcv[symbol, tf] = self._empty_typed_df(ohlcv_cols, float32=(tf == '1m' and self.compact_1m_float32))
                else:
                    self._ohlcv[symbol, tf] = self._read(fname, float32=(tf == '1m' and self.compact_1m_float32))

            mark_name = f'{symbol}_mark_1m.parquet'
            if self.is_cycle_4y and not (self.dataset_dir / mark_name).is_file():
                self._mark_1m[symbol] = self._empty_typed_df(ohlcv_cols, float32=self.compact_1m_float32)
            else:
                self._mark_1m[symbol] = self._read(mark_name, float32=self.compact_1m_float32)

            fund_name = f'{symbol}_funding.parquet'
            if self.is_cycle_4y and not (self.dataset_dir / fund_name).is_file():
                self._funding[symbol] = self._empty_typed_df(['ts', 'funding_rate'])
            else:
                self._funding[symbol] = self._read(fund_name)

            oi15_name = f'{symbol}_oi_15m.parquet'
            oi1h_name = f'{symbol}_oi_1h.parquet'
            if (self.dataset_dir / oi15_name).is_file():
                self._oi_15m[symbol] = self._read(oi15_name)
            elif (self.dataset_dir / oi1h_name).is_file():
                self._oi_15m[symbol] = self._read(oi1h_name)
            else:
                self._oi_15m[symbol] = self._empty_typed_df(['ts', 'oi'])

        self._selection_symbols = self.core_symbols or tuple(s for s in self.manifest['symbols'] if s != 'BTCUSDT')

        # Optional append-only Arena v3.3 Off-OHLCV archive (OR integrated 4y Spot/DVOL/L/S files)
        off_man_path = self.dataset_dir / 'manifest_off_ohlcv.json'
        self.off_ohlcv_manifest: dict[str, Any] | None = (
            json.loads(off_man_path.read_text(encoding='utf-8')) if off_man_path.is_file() else None
        )
        self.has_off_ohlcv: bool = (self.off_ohlcv_manifest is not None) or self.is_cycle_4y
        self._spot_1h: dict[str, pd.DataFrame] = {}
        self._dvol_1h: dict[str, pd.DataFrame] = {}
        self._ls_ratio_1h: dict[str, pd.DataFrame] = {}
        if self.has_off_ohlcv:
            man_for_off = self.off_ohlcv_manifest if self.off_ohlcv_manifest is not None else self.manifest
            for symbol in self.manifest['symbols']:
                self._spot_1h[symbol] = self._read_off_ohlcv(
                    f'{symbol}_spot_1h.parquet',
                    ['ts', 'open', 'high', 'low', 'close', 'volume'],
                    manifest_override=man_for_off,
                )
                self._ls_ratio_1h[symbol] = self._read_off_ohlcv(
                    f'{symbol}_ls_ratio_1h.parquet',
                    ['ts', 'buy_ratio', 'sell_ratio'],
                    manifest_override=man_for_off,
                )
            for cur in ('BTC', 'ETH'):
                self._dvol_1h[cur] = self._read_off_ohlcv(
                    f'DERIBIT_{cur}_dvol_1h.parquet',
                    ['ts', 'dvol_open', 'dvol_high', 'dvol_low', 'dvol_close'],
                    manifest_override=man_for_off,
                )

    @staticmethod
    def _empty_typed_df(columns: list[str], *, float32: bool = False) -> pd.DataFrame:
        f_dtype = 'float32' if float32 else 'float64'
        return pd.DataFrame({c: pd.Series(dtype='int64' if c == 'ts' else f_dtype) for c in columns})

    def _is_before_listing(self, symbol: str, t0_ms: int) -> bool:
        earliest = self.earliest_listing_ts_ms.get(str(symbol or '').upper(), 0)
        return earliest > 0 and int(t0_ms) < earliest

    def get_macro_epoch(self, ts_ms: int) -> str:
        """Causal macro-epoch classifier for multi-cycle 4y evaluation (2022–2026)."""
        t = int(ts_ms)
        if self.macro_epochs:
            for name, bounds in self.macro_epochs.items():
                try:
                    if int(bounds['start_ms']) <= t <= int(bounds['end_ms']):
                        return str(name)
                except (KeyError, TypeError, ValueError):
                    continue
        yr = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc).year
        if yr < 2022:
            return 'PRE_2022'
        if yr == 2022:
            return 'E1_2022_BEAR'
        if yr == 2023:
            return 'E2_2023_RECOVERY'
        if yr == 2024:
            return 'E3_2024_ETF_HALVING'
        return 'E4_2025_2026_INSTITUTIONAL'

    def estimate_ram_bytes(self) -> int:
        """Return exact in-RAM byte footprint of all loaded DataFrames in this store."""
        total = 0
        for mapping in (self._ohlcv, self._mark_1m, self._funding, self._oi_15m, self._spot_1h, self._dvol_1h, self._ls_ratio_1h):
            for df in mapping.values():
                if isinstance(df, pd.DataFrame):
                    total += int(df.memory_usage(deep=True).sum())
        return total

    def assert_domain_isolation(self) -> None:
        """Verify AG-03 domain isolation invariants on loaded archive."""
        if 'XRPUSDT' in self.core_symbols or 'BTCUSDT' in self.core_symbols:
            raise ValueError(f'Domain isolation breached: core_symbols={self.core_symbols}')
        if self.l2_source != 'HISTORICAL_PROXY':
            raise ValueError(f'Unexpected Track-1 l2_source={self.l2_source!r}; expected HISTORICAL_PROXY')
        if self.blind_holdout_sha256 is not None:
            payload = {
                'files': {k: v.get('sha256') for k, v in sorted(self.manifest.get('files', {}).items())},
                'split_bounds': {
                    'dev_start_ms': self.dev_start_ms,
                    'dev_end_ms': self.dev_end_ms,
                    'purge_start_ms': self.purge_start_ms,
                    'purge_end_ms': self.purge_end_ms,
                    'blind_start_ms': self.blind_start_ms,
                    'blind_end_ms': self.blind_end_ms,
                },
            }
            computed = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
            if computed != self.blind_holdout_sha256:
                raise ValueError('blind_holdout_sha256 integrity check failed')

    def _read_off_ohlcv(
        self,
        name: str,
        columns: list[str],
        *,
        manifest_override: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        path = self.dataset_dir / name
        if not path.is_file():
            return pd.DataFrame({c: pd.Series(dtype='int64' if c == 'ts' else 'float64') for c in columns})
        man = manifest_override if manifest_override is not None else (self.off_ohlcv_manifest or {})
        meta = (man.get('files') or {}).get(name, {})
        if meta.get('sha256') and hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError(f'Off-OHLCV archive checksum mismatch: {name}')
        df = pd.read_parquet(path)
        if df.empty:
            return pd.DataFrame({c: pd.Series(dtype='int64' if c == 'ts' else 'float64') for c in columns})
        if 'ts' not in df or df['ts'].duplicated().any() or not df['ts'].is_monotonic_increasing:
            raise ValueError(f'Unsorted or duplicate timestamps: {name}')
        return df

    def slice_causal_spot_1h(self, symbol: str, t0_ms: int, limit: int | None = None) -> pd.DataFrame:
        """Strictly causal closed 1h Spot bars (ts + 3_600_000 <= t0_ms) with listing guard."""
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'open', 'high', 'low', 'close', 'volume'])
        df = self._spot_1h.get(symbol)
        if df is None or df.empty:
            return self._empty_typed_df(['ts', 'open', 'high', 'low', 'close', 'volume'])
        stop = int(np.searchsorted(df.ts.to_numpy(dtype=np.int64), int(t0_ms) - 3_600_000, side='right'))
        start = max(0, stop - int(limit)) if limit is not None else 0
        return df.iloc[start:stop].copy()

    def slice_causal_dvol_1h(self, currency: str, t0_ms: int, limit: int | None = None) -> pd.DataFrame:
        """Strictly causal closed 1h Deribit DVOL bars (ts + 3_600_000 <= t0_ms)."""
        df = self._dvol_1h.get(str(currency or 'BTC').upper())
        if df is None or df.empty:
            return self._empty_typed_df(['ts', 'dvol_open', 'dvol_high', 'dvol_low', 'dvol_close'])
        stop = int(np.searchsorted(df.ts.to_numpy(dtype=np.int64), int(t0_ms) - 3_600_000, side='right'))
        start = max(0, stop - int(limit)) if limit is not None else 0
        return df.iloc[start:stop].copy()

    def slice_causal_ls_ratio_1h(self, symbol: str, t0_ms: int, limit: int | None = None) -> pd.DataFrame:
        """Strictly causal asof 1h Bybit L/S account ratio slice (ts <= t0_ms) with listing guard."""
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'buy_ratio', 'sell_ratio'])
        df = self._ls_ratio_1h.get(symbol)
        if df is None or df.empty:
            return self._empty_typed_df(['ts', 'buy_ratio', 'sell_ratio'])
        stop = int(np.searchsorted(df.ts.to_numpy(dtype=np.int64), int(t0_ms), side='right'))
        start = max(0, stop - int(limit)) if limit is not None else 0
        return df.iloc[start:stop].copy()

    def off_ohlcv_ls_coverage_pct(self, symbol: str) -> float:
        """Return recorded L/S ratio coverage % for symbol (0.0 if absent)."""
        man = self.off_ohlcv_manifest if self.off_ohlcv_manifest is not None else (self.manifest if self.is_cycle_4y else None)
        if man is None:
            return 0.0
        cov = ((man.get('coverage_summary') or {}).get('ls_ratio_1h_pct') or {})
        return float(cov.get(symbol, 0.0) or 0.0)

    def slice_causal_oi(self, symbol: str, t0_ms: int, limit: int | None = None) -> pd.DataFrame:
        """Strict causal asof OI slice (ts <= t0_ms) with listing guard."""
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'oi'])
        df = self._oi_15m[symbol]
        out = df[df.ts <= int(t0_ms)].copy()
        return out.tail(int(limit)).copy() if limit is not None else out

    def slice_causal_funding(self, symbol: str, t0_ms: int, limit: int | None = None) -> pd.DataFrame:
        """Strict causal asof funding slice (ts <= t0_ms) with listing guard."""
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'funding_rate'])
        df = self._funding[symbol]
        out = df[df.ts <= int(t0_ms)].copy()
        return out.tail(int(limit)).copy() if limit is not None else out

    def compute_btc_4h_live_ret_bps(self, t0_ms: int) -> float:
        """Rolling 4h BTC return strictly from the last 240 fully closed 1m bars (0.00e+00 lookahead)."""
        if ('BTCUSDT', '1m') not in self._ohlcv:
            return 0.0
        bars = self.slice_closed_bars('BTCUSDT', '1m', t0_ms, limit=241)
        if len(bars) < 2:
            return 0.0
        px_now = float(bars.close.iloc[-1])
        px_prev = float(bars.close.iloc[0])
        if px_prev <= 0.0:
            return 0.0
        return float((px_now / px_prev - 1.0) * 10_000.0)

    def filter_dev_events_before_blind_seam(
        self,
        events_df: pd.DataFrame,
        *,
        t0_col: str = 't0_ms',
        t1_col: str = 't1_ms',
    ) -> pd.DataFrame:
        """Remove any Dev event whose vertical barrier crosses into Purge/Blind (t1 > blind_start or t0 >= purge_start)."""
        if events_df is None or events_df.empty:
            return events_df.copy() if events_df is not None else pd.DataFrame()
        mask = events_df[t0_col].astype('int64') < self.purge_start_ms
        if t1_col in events_df.columns:
            mask = mask & (events_df[t1_col].astype('int64') <= self.blind_start_ms)
        return events_df.loc[mask].reset_index(drop=True)

    def _read(self, name, *, float32: bool = False):
        path = self.dataset_dir / name
        meta = self.manifest.get('files', {}).get(name, {})
        if meta.get('sha256') and hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError(f'Archive checksum mismatch: {name}')
        df = pd.read_parquet(path)
        if 'ts' not in df or df['ts'].duplicated().any() or not df['ts'].is_monotonic_increasing:
            raise ValueError(f'Unsorted or duplicate timestamps: {name}')
        if float32 and not df.empty:
            df = df.copy()
            df['ts'] = df['ts'].astype('int64')
            for col in df.columns:
                if col != 'ts' and pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].astype('float32')
        return df

    def slice_closed_bars(self, symbol, tf, t0_ms, limit=300):
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'open', 'high', 'low', 'close', 'volume'], float32=(tf == '1m' and self.compact_1m_float32))
        df = self._ohlcv[symbol, tf]
        if df.empty:
            return df.copy()
        stop = np.searchsorted(df.ts.to_numpy(dtype=np.int64), int(t0_ms) - ARENA_TIMEFRAMES[tf][0], side='right')
        return df.iloc[max(0, stop-limit):stop].copy()

    def slice_future_1m_bars(self, symbol, t0_ms, horizon_minutes=480):
        if self._is_before_listing(symbol, t0_ms):
            return self._empty_typed_df(['ts', 'open', 'high', 'low', 'close', 'volume', 'mark_low', 'mark_high'], float32=self.compact_1m_float32)
        df = self._ohlcv[symbol, '1m']
        out = df[(df.ts >= t0_ms) & (df.ts < t0_ms + horizon_minutes*60_000)].copy()
        mark = self._mark_1m[symbol][['ts','low','high']].rename(columns={'low':'mark_low','high':'mark_high'})
        return out.merge(mark, on='ts', how='left', validate='one_to_one')

    def slice_funding_events(self, symbol, start_ms, end_ms):
        df = self._funding[symbol]
        return [(int(r.ts), float(r.funding_rate)) for r in df[(df.ts >= start_ms) & (df.ts < end_ms)].itertuples()]

    def _btc_leader(self, t0_ms):
        df = self.slice_closed_bars('BTCUSDT', '5m', t0_ms, 49)
        def change(n):
            return float((df.close.iloc[-1]/df.close.iloc[-n-1]-1)*10000) if len(df)>n else 0.
        c4 = change(48)
        return dict(chg_15m_bps=change(3), chg_1h_bps=change(12), chg_4h_bps=c4,
                    btc_4h_regime='UP' if c4>=60 else 'DOWN' if c4<=-60 else 'RANGE')

    @staticmethod
    def _atr(df):
        previous = df.close.shift(1)
        tr = pd.concat([df.high-df.low, (df.high-previous).abs(), (df.low-previous).abs()], axis=1).max(axis=1)
        return tr.rolling(14, min_periods=1).mean()/df.close*10000

    def build_causal_t0_bundle(self, *, window_id, t0_ms, venue_id='BINGX_MAINNET', trading_symbols=('BNBUSDT','LINKUSDT','SUIUSDT')):
        if not self.eval_start_ms <= t0_ms <= self.eval_end_ms:
            raise ValueError('t0 outside evaluation interval')
        venue = build_venue_profile(venue_id)
        contexts = {}
        for symbol in trading_symbols:
            bars = {tf:self.slice_closed_bars(symbol, tf, t0_ms) for tf in ARENA_TIMEFRAMES}
            minute = bars['1m'].tail(60)
            if minute.empty:
                raise ValueError(f'No closed history: {symbol}')
            last = float(minute.close.iloc[-1])
            atr = self._atr(bars['15m'])
            now = float(atr.iloc[-1]) if len(atr) else 0.
            med = float(atr.tail(192).median()) if len(atr) else 1.
            spread = round(venue.get_spec(symbol).typical_spread_bps * float(np.clip(.85+.30*now/max(med,1.), .80,1.60)),4)
            width = minute.high-minute.low
            clv = np.where(width>0, (2*minute.close-minute.high-minute.low)/width.replace(0,np.nan), np.where(minute.close>=minute.open,1.,-1.))
            cvd = float(np.sum(minute.volume.to_numpy()*clv))
            imb = cvd/max(float(minute.volume.sum()),1e-9)
            metrics = dict(delta_source='1m_clv_proxy',cvd=round(cvd,4),imbalance_top10=round(imb,6),layering={'asks_layers':0,'bids_layers':0})
            markdf = self._mark_1m[symbol]
            markdf = markdf[markdf.ts+60_000<=t0_ms]
            mark = float(markdf.close.iloc[-1]) if len(markdf) else last
            oi = self.slice_causal_oi(symbol, t0_ms)
            source = self.manifest.get('oi_sources', {}).get(symbol, self.oi_source)
            history = (
                [{'ts': int(r.ts), 'oi': float(r.oi)} for r in oi.itertuples()]
                if source in ('HISTORICAL', 'BYBIT_V5_HIST_PROXY') and len(oi) >= 5
                else []
            )
            funding = self.slice_causal_funding(symbol, t0_ms)
            contexts[symbol] = dict(
                market_snapshot=dict(symbol=symbol,bid=last*(1-spread/20000),ask=last*(1+spread/20000),last_price=last,spread_bps=spread,ts_utc=datetime.fromtimestamp(t0_ms/1000,timezone.utc).isoformat(),is_stale=False,source='BINGX_HISTORICAL_PROXY'),
                ohlcv_by_tf={tf:df.to_dict('records') for tf,df in bars.items()},
                orderbook=dict(bids=[],asks=[],ask_layers=[],bid_layers=[],l2_source='HISTORICAL_PROXY'),
                derivatives=dict(mark_price=mark,index_price=mark,index_source='MARK_PROXY',mark_source='MARK_KLINES' if len(markdf) else 'OHLCV_PROXY',oi_source=source,oi_history=history,open_interest=history[-1]['oi'] if history else None,funding_rate=float(funding.funding_rate.iloc[-1]) if len(funding) else None),
                microstructure_and_liquidity=dict(l2_source='HISTORICAL_PROXY',orderflow=dict(metrics=metrics,cvd_or_delta=round(cvd,4),imbalance=round(imb,6)),liqmap=dict(used_real_oi=bool(history),real_oi='Y' if history else 'N',zones=[])))
        return PreFetchedBundle(snapshot_id=window_id,vst_status=dict(open_positions=[],open_orders=[],open_positions_count=0,allowed_symbols=list(trading_symbols)),contexts_by_symbol=contexts,fetch_ms=0.,market_leader=self._btc_leader(t0_ms))

    def select_stratified_event_windows(self, *, trading_symbols=('BNBUSDT','LINKUSDT','SUIUSDT'), per_regime_quota=40, cooldown_bars_5m=6):
        self._selection_symbols = tuple(trading_symbols)
        return EventDrivenReplayFilter(self).select(trading_symbols,per_regime_quota,cooldown_bars_5m)

    def save_frozen_windows(self, specs, out_path):
        records = [asdict(s) for s in specs]
        header = dict(schema='QE_ARENA_FROZEN_WINDOWS_V3',dataset_sha256=self.dataset_sha256,trading_symbols=self._selection_symbols,
                      windows_sha256=hashlib.sha256(_canonical_bytes(records)).hexdigest())
        # No gzip timestamp or filename: byte-identical archives across invocations.
        with Path(out_path).open('wb') as raw:
            with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as out:
                out.write(b'\n'.join(_canonical_bytes(r) for r in [header,*records])+b'\n')

    def load_frozen_windows(self, path):
        with gzip.open(path,'rt') as f:
            rows = [json.loads(line) for line in f]
        header, records = rows[0], rows[1:]
        if header['dataset_sha256']!=self.dataset_sha256 or header['windows_sha256']!=hashlib.sha256(_canonical_bytes(records)).hexdigest():
            raise ValueError('Frozen window checksum mismatch')
        specs = [ArenaWindowSpecV3(**{**r,'trigger_reasons':tuple(r['trigger_reasons'])}) for r in records]
        for s in specs:
            bundle = self.build_causal_t0_bundle(window_id=s.window_id,t0_ms=s.t0_ms,trading_symbols=header['trading_symbols'])
            if arena_bundle_sha256(bundle)!=s.bundle_sha256:
                raise ValueError('Frozen bundle checksum mismatch')
        return specs


class EventDrivenReplayFilter:
    """Causal features followed by deterministic ex-post stratified selection."""
    def __init__(self, store):
        self.store = store

    def select(self, symbols, quota, cooldown):
        if quota<1 or cooldown<6:
            raise ValueError('positive quota and at least 30-minute cooldown required')
        store = self.store
        rows = []
        features = {}
        for symbol in symbols:
            m15 = store._ohlcv[symbol,'15m']
            atr = store._atr(m15)
            m5 = store._ohlcv[symbol,'5m']
            features[symbol] = (m15.ts.to_numpy(), atr.to_numpy(), atr.rolling(192,min_periods=1).quantile(.75).to_numpy(),
                m5.ts.to_numpy(), m5.close.to_numpy(), m5.volume.to_numpy(), m5.volume.shift(1).rolling(48,min_periods=1).median().to_numpy())
        mean_atr = pd.concat([pd.Series(features[s][1],index=features[s][0]) for s in symbols],axis=1).mean(axis=1)
        aggregate_q75 = mean_atr.rolling(192,min_periods=1).quantile(.75)
        cusum_up = {s:0. for s in symbols}
        cusum_down = {s:0. for s in symbols}
        for t0 in range(store.eval_start_ms,store.eval_end_ms,300_000):
            btc = store._btc_leader(t0)
            atrs, medians, score, reasons = [], [], 0., []
            for symbol in symbols:
                ts15, atr, q75, ts5, closes, volumes, medvol = features[symbol]
                i15 = np.searchsorted(ts15,t0-900_000,side='right')-1
                i5 = np.searchsorted(ts5,t0-300_000,side='right')-1
                if i15>=0:
                    atrs.append(float(atr[i15])); medians.append(float(q75[i15]))
                if i5<1:
                    continue
                ret = float(np.log(closes[i5]/closes[i5-1]))
                threshold = max(.0025,.75*(atr[i15] if i15>=0 else 0)/10000)
                cusum_up[symbol] = max(0.,cusum_up[symbol]+ret)
                cusum_down[symbol] = min(0.,cusum_down[symbol]+ret)
                if max(cusum_up[symbol],-cusum_down[symbol])>=threshold:
                    score+=2.; reasons.append(symbol+':CUSUM')
                    cusum_up[symbol]=cusum_down[symbol]=0.
                if medvol[i5]>0 and volumes[i5]>=2.2*medvol[i5]:
                    score+=1.5; reasons.append(symbol+':VOLUME_SPIKE')
            ai = np.searchsorted(mean_atr.index.to_numpy(),t0-900_000,side='right')-1
            high = abs(btc['chg_1h_bps'])>=120 or (ai>=0 and mean_atr.iloc[ai]>=aggregate_q75.iloc[ai])
            regime = 'HIGH_VOL' if high else 'BULL' if btc['chg_4h_bps']>=60 else 'BEAR' if btc['chg_4h_bps']<=-60 else 'RANGE'
            rows.append((t0,regime,score,tuple(reasons)))
        selected = []
        counts = {r:0 for r in ('BULL','BEAR','RANGE','HIGH_VOL')}
        for t0,regime,score,reasons in sorted(rows,key=lambda r:(-r[2],r[0])):
            if counts[regime]>=quota or any(abs(t0-r[0])<cooldown*300_000 for r in selected):
                continue
            selected.append((t0,regime,score,reasons)); counts[regime]+=1
        specs=[]
        for t0,regime,score,reasons in sorted(selected):
            wid=f'arena-{t0}'
            bundle=store.build_causal_t0_bundle(window_id=wid,t0_ms=t0,trading_symbols=symbols)
            specs.append(ArenaWindowSpecV3(wid,t0,regime,score,reasons,arena_bundle_sha256(bundle)))
        return specs


from quantum_edge_core.market_data.track2_indexer import Track2MicrostructureIndexer

__all__ += ['ArenaWindowSpecV3', 'CausalArenaDatasetStore', 'EventDrivenReplayFilter', 'Track2MicrostructureIndexer']
