"""Causal Quantitative Forecasting Layer (HMM + Stabilized GJR-GARCH + Multi-Head LightGBM + Warm ACI-CQR + RAM Model Cache).

Runs 100% locally on CPU/GPU with zero LLM tokens and zero look-ahead leakage,
producing a compact calibrated ForecastBundleV1 (~220-260 tokens/pair).
Wave 2 enhancements:
  - Chronological ACI-CQR warm-up during ``fit_from_ohlcv()`` (``len(aci.scores) >= 20`` on cycle #1)
    + ``update_aci_online()`` for closed-candle online conformal adaptation.
  - Thread-safe ``ForecastModelCache`` (default TTL 3600s, < 5 ms ``predict_bundle()`` on cache hits).
  - Expanded 19-feature strictly causal LightGBM matrix (RSI-14, 20-bar VWAP distance, causal HMM
    regime posteriors/entropy, BTC leader returns, orderflow imbalance/CVD, OI delta, funding).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import threading
import time
from typing import Any, Callable, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from quantum_edge_core.contracts.optimization import ForecastBundleV1
from quantum_edge_ml.forecasting.purged_cv import (
    AdaptiveConformalCalibrator,
    CalibrationMetrics,
    PurgedWalkForwardCV,
    WalkForwardFold,
    compute_calibration_metrics,
    purged_walk_forward_splits,
)
from quantum_edge_ml.forecasting.regime_hmm import CausalRegimeOutput, StickyCausalHMM
from quantum_edge_ml.forecasting.volatility_gjr import (
    StabilizedGJRGARCH,
    VolatilityForecastV1,
)


def _causal_rsi14_norm(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly backward-looking Wilder RSI(period) scaled to [-1.0, +1.0] via (rsi - 50) / 50."""
    c = np.asarray(closes, dtype=np.float64)
    n = len(c)
    out = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return out
    alpha = 1.0 / float(max(1, period))
    avg_gain = 0.0
    avg_loss = 0.0
    for i in range(1, n):
        delta = c[i] - c[i - 1]
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        if i == 1:
            avg_gain = gain
            avg_loss = loss
        else:
            avg_gain = (1.0 - alpha) * avg_gain + alpha * gain
            avg_loss = (1.0 - alpha) * avg_loss + alpha * loss
        denom = avg_gain + avg_loss
        if denom <= 1e-12:
            rsi = 50.0
        else:
            rsi = 100.0 * (avg_gain / denom)
        out[i] = (rsi - 50.0) / 50.0
    return out


def _causal_online_hmm_proxy(ret_3: np.ndarray, vol_10: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly backward-looking softmax regime proxy used only before a fitted CausalHMMFilter is bound."""
    z = np.clip(ret_3 / np.maximum(vol_10 * math.sqrt(3.0), 1e-4), -4.0, 4.0)
    e_dn = np.exp(-z)
    e_rg = np.ones_like(z)
    e_up = np.exp(z)
    s = e_dn + e_rg + e_up
    p_dn = e_dn / s
    p_rg = e_rg / s
    p_up = e_up / s
    ent = -(
        p_dn * np.log(np.maximum(p_dn, 1e-12))
        + p_rg * np.log(np.maximum(p_rg, 1e-12))
        + p_up * np.log(np.maximum(p_up, 1e-12))
    ) / math.log(3.0)
    return p_up, p_dn, np.clip(ent, 0.0, 1.0)


def _extract_causal_optional_col(df: pd.DataFrame, col: str, n: int) -> np.ndarray:
    """Extract optional exogenous column using forward-fill ONLY (never bfill / never future values)."""
    if col not in df.columns:
        return np.zeros(n, dtype=np.float64)
    s = pd.to_numeric(df[col], errors="coerce").ffill().fillna(0.0)
    arr = s.values.astype(np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)


def compute_triple_barrier_labels(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    cond_vol_series: np.ndarray,
    *,
    horizon_steps: int = 3,
    k_up: float = 1.0,
    k_dn: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute volatility-normalized return, Triple-Barrier {-1,0,+1}, MFE (bps), and MAE (bps)."""
    c = np.asarray(closes, dtype=np.float64)
    h = np.asarray(highs, dtype=np.float64)
    l = np.asarray(lows, dtype=np.float64)
    v = np.asarray(cond_vol_series, dtype=np.float64)
    n = len(c)
    if n <= horizon_steps:
        raise ValueError(f"Need > {horizon_steps} bars to compute Triple-Barrier labels (got {n}).")

    # Auto-detect whether cond_vol_series is in bps (e.g. 25.0) or decimal return (e.g. 0.0025)
    vol_frac = (v / 10_000.0) if float(np.nanmedian(np.abs(v))) > 0.25 else v
    valid_n = n - horizon_steps

    y_zret = np.empty(valid_n, dtype=np.float64)
    y_tb = np.zeros(valid_n, dtype=np.int64)
    y_mfe_bps = np.empty(valid_n, dtype=np.float64)
    y_mae_bps = np.empty(valid_n, dtype=np.float64)

    for t in range(valid_n):
        p0 = max(c[t], 1e-12)
        sig = max(float(vol_frac[t]), 1e-4)
        up_bar = p0 * (1.0 + k_up * sig)
        dn_bar = p0 * (1.0 - k_dn * sig)

        hit_up = horizon_steps + 1
        hit_dn = horizon_steps + 1
        for j in range(1, horizon_steps + 1):
            if hit_up > horizon_steps and h[t + j] >= up_bar:
                hit_up = j
            if hit_dn > horizon_steps and l[t + j] <= dn_bar:
                hit_dn = j

        if hit_up < hit_dn:
            y_tb[t] = 1
        elif hit_dn < hit_up:
            y_tb[t] = -1
        elif hit_up <= horizon_steps and hit_up == hit_dn:
            y_tb[t] = 1 if c[t + hit_up] >= p0 else -1
        else:
            y_tb[t] = 0

        ret_h = (c[t + horizon_steps] - p0) / p0
        y_zret[t] = ret_h / sig
        max_hi = float(np.max(h[t + 1 : t + horizon_steps + 1]))
        min_lo = float(np.min(l[t + 1 : t + horizon_steps + 1]))
        y_mfe_bps[t] = max(0.0, (max_hi - p0) / p0 * 10_000.0)
        y_mae_bps[t] = min(0.0, (min_lo - p0) / p0 * 10_000.0)

    return {
        "y_zret": y_zret,
        "y_tb": y_tb,
        "y_mfe_bps": y_mfe_bps,
        "y_mae_bps": y_mae_bps,
    }


class CausalHMMFilter:
    """Strictly causal forward-only HMM filter backed by StickyCausalHMM (zero Baum-Welch smoothing)."""

    def __init__(
        self,
        n_states: int = 3,
        random_state: int = 42,
        *,
        sticky_kappa: float = 12.0,
        min_covar: float = 0.05,
        n_iter: int = 40,
        mad_clip_k: float = 3.0,
    ) -> None:
        self.n_states = n_states
        self.sticky_hmm = StickyCausalHMM(
            sticky_kappa=sticky_kappa,
            min_covar=min_covar,
            n_iter=n_iter,
            mad_clip_k=mad_clip_k,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X_train: np.ndarray) -> CausalHMMFilter:
        self.sticky_hmm.fit_features(np.asarray(X_train, dtype=np.float64))
        self._is_fitted = True
        return self

    def filter_causal(self, X: np.ndarray) -> np.ndarray:
        """Forward recursion in log-space: step t depends strictly on X[:t+1]."""
        if not self._is_fitted:
            raise RuntimeError("CausalHMMFilter is not fitted.")
        return self.sticky_hmm.filter_causal_features(np.asarray(X, dtype=np.float64))


class EGARCHVolatilityModel:
    """Conditional volatility model backed by StabilizedGJRGARCH (analytic multi-step, capped)."""

    def __init__(
        self,
        seed: int = 42,
        *,
        mad_clip_k: float = 3.0,
        max_persistence: float = 0.995,
        max_vol_mult: float = 3.0,
    ) -> None:
        self.seed = seed
        self.gjr = StabilizedGJRGARCH(
            mad_clip_k=mad_clip_k,
            max_persistence=max_persistence,
            max_vol_mult=max_vol_mult,
        )

    def forecast_vol_bps(
        self,
        log_returns: np.ndarray,
        *,
        horizon_steps: int = 3,
        simulations: int = 500,
    ) -> tuple[float, float]:
        return self.gjr.forecast_vol_bps(
            log_returns, horizon_steps=horizon_steps, simulations=simulations
        )


class ShadowTSFMChallenger:
    """Fail-soft shadow wrapper for Chronos-2 / Kronos disagreement scoring (zero execution authority)."""

    def __init__(
        self,
        backend: Literal["none", "chronos2", "kronos"] = "none",
        device: str = "cpu",
        mock_predictor_fn: Callable[[pd.DataFrame, int], float] | None = None,
    ) -> None:
        self.backend = backend
        self.device = device
        self._mock_predictor_fn = mock_predictor_fn
        self._pipe: Any = None

    def lazy_load(self) -> bool:
        if self._mock_predictor_fn is not None:
            return True
        if self.backend == "none":
            return False
        if self._pipe is not None:
            return True
        try:
            if self.backend == "chronos2":
                from chronos import Chronos2Pipeline  # type: ignore[import-not-found]

                self._pipe = Chronos2Pipeline.from_pretrained(
                    "amazon/chronos-2", device_map=self.device
                )
                return True
            if self.backend == "kronos":
                from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore[import-not-found]

                tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
                mdl = Kronos.from_pretrained("NeoQuasar/Kronos-small")
                self._pipe = KronosPredictor(mdl, tok, device=self.device)
                return True
        except Exception:
            self._pipe = None
        return False

    def compute_disagreement(
        self,
        *,
        lgbm_q50_bps: float,
        ohlcv_df: pd.DataFrame,
        horizon_steps: int = 3,
        cond_vol_bps: float = 30.0,
    ) -> float:
        if not self.lazy_load() or len(ohlcv_df) < 32:
            return 0.0
        try:
            last_p = float(ohlcv_df["close"].iloc[-1])
            if self._mock_predictor_fn is not None:
                tsfm_p50 = float(self._mock_predictor_fn(ohlcv_df, horizon_steps))
            elif self.backend == "chronos2":
                df = pd.DataFrame(
                    {
                        "item_id": "asset",
                        "timestamp": pd.date_range(
                            "2026-01-01", periods=len(ohlcv_df), freq="5min"
                        ),
                        "target": ohlcv_df["close"].values.astype(np.float64),
                    }
                )
                pred = self._pipe.predict_df(
                    df,
                    prediction_length=horizon_steps,
                    quantile_levels=[0.1, 0.5, 0.9],
                    id_column="item_id",
                    timestamp_column="timestamp",
                    target="target",
                )
                tsfm_p50 = float(pred["0.5"].iloc[-1])
            else:
                x_ts = pd.Series(
                    pd.date_range("2026-01-01", periods=len(ohlcv_df), freq="5min")
                )
                y_ts = pd.Series(
                    pd.date_range(
                        x_ts.iloc[-1] + pd.Timedelta(minutes=5),
                        periods=horizon_steps,
                        freq="5min",
                    )
                )
                pred = self._pipe.predict(
                    df=ohlcv_df[["open", "high", "low", "close", "volume"]],
                    x_timestamp=x_ts,
                    y_timestamp=y_ts,
                    pred_len=horizon_steps,
                )
                tsfm_p50 = float(pred["close"].iloc[-1])
            tsfm_q50_bps = (tsfm_p50 - last_p) / max(last_p, 1e-12) * 10_000.0
            return float(
                np.clip(
                    abs(lgbm_q50_bps - tsfm_q50_bps) / max(2.0 * cond_vol_bps, 10.0),
                    0.0,
                    1.0,
                )
            )
        except Exception:
            return 0.0


class MultiHeadLGBMForecaster:
    """Multi-head LightGBM: 7 sorted quantiles + 3-class Triple Barrier + MFE/MAE quantiles."""

    QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

    def __init__(self, random_state: int = 42, n_estimators: int = 80) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.q_models: dict[float, lgb.LGBMRegressor] = {}
        self.tb_model: lgb.LGBMClassifier | None = None
        self._present_tb_classes: np.ndarray = np.array([0, 1, 2], dtype=np.int64)
        self.mfe_models: dict[float, lgb.LGBMRegressor] = {}
        self.mae_models: dict[float, lgb.LGBMRegressor] = {}

    def fit_causal(
        self,
        X_train: np.ndarray,
        y_zret: np.ndarray,
        y_tb: np.ndarray,
        y_mfe_bps: np.ndarray,
        y_mae_bps: np.ndarray,
    ) -> MultiHeadLGBMForecaster:
        X_arr = np.asarray(X_train, dtype=np.float64)
        min_child = max(5, min(20, len(X_arr) // 5))
        base_kw: dict[str, Any] = dict(
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=min_child,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        for tau in self.QUANTILES:
            self.q_models[tau] = lgb.LGBMRegressor(
                objective="quantile", alpha=tau, **base_kw
            ).fit(X_arr, y_zret)

        y_enc = np.asarray(y_tb, dtype=np.int64) + 1  # {-1,0,+1} -> {0,1,2}
        present = np.unique(y_enc)
        self._present_tb_classes = present
        if len(present) == 3:
            self.tb_model = lgb.LGBMClassifier(
                objective="multiclass", num_class=3, **base_kw
            ).fit(X_arr, y_enc)
        elif len(present) == 2:
            self.tb_model = lgb.LGBMClassifier(objective="binary", **base_kw).fit(
                X_arr, (y_enc == present[1]).astype(np.int64)
            )
        else:
            self.tb_model = None

        for tau in (0.50, 0.90):
            self.mfe_models[tau] = lgb.LGBMRegressor(
                objective="quantile", alpha=tau, **base_kw
            ).fit(X_arr, y_mfe_bps)
            self.mae_models[tau] = lgb.LGBMRegressor(
                objective="quantile", alpha=tau, **base_kw
            ).fit(X_arr, y_mae_bps)
        return self

    def predict_row(self, x_row: np.ndarray, cond_vol_bps: float) -> dict[str, Any]:
        row_2d = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        raw_q = np.sort(
            [float(self.q_models[tau].predict(row_2d)[0]) for tau in self.QUANTILES]
        )
        q_bps = {
            f"q{int(tau * 100):02d}": round(float(val) * cond_vol_bps, 1)
            for tau, val in zip(self.QUANTILES, raw_q)
        }

        probs_3 = np.zeros(3, dtype=np.float64)
        if self.tb_model is None and len(self._present_tb_classes) == 1:
            probs_3[int(self._present_tb_classes[0])] = 1.0
        elif self.tb_model is not None and len(self._present_tb_classes) == 2:
            p_bin = self.tb_model.predict_proba(row_2d)[0]
            probs_3[int(self._present_tb_classes[0])] = float(p_bin[0])
            probs_3[int(self._present_tb_classes[1])] = float(p_bin[1])
        elif self.tb_model is not None:
            probs_3 = np.asarray(self.tb_model.predict_proba(row_2d)[0], dtype=np.float64)
        else:
            probs_3 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        p_sum = float(np.sum(probs_3))
        if p_sum > 0:
            probs_3 = probs_3 / p_sum

        mfe50, mfe90 = sorted(
            max(0.0, float(self.mfe_models[t].predict(row_2d)[0])) for t in (0.50, 0.90)
        )
        mae90, mae50 = sorted(
            min(0.0, float(self.mae_models[t].predict(row_2d)[0])) for t in (0.50, 0.90)
        )
        p_dn = round(float(probs_3[0]), 3)
        p_up = round(float(probs_3[2]), 3)
        p_ne = round(max(0.0, 1.0 - p_dn - p_up), 3)
        return {
            "quantiles_bps": q_bps,
            "barrier_probs": {
                "down_first": p_dn,
                "neither": p_ne,
                "up_first": p_up,
            },
            "mfe_bps": {"q50": round(mfe50, 1), "q90": round(mfe90, 1)},
            "mae_bps": {"q50": round(mae50, 1), "q90": round(mae90, 1)},
        }


class ForecastPipeline:
    """Unified facade generating ForecastBundleV1 (CausalHMM + EGARCH + LGBM + Warm ACI-CQR + Shadow TSFM)."""

    FEATURE_NAMES: tuple[str, ...] = (
        "ret_1",
        "ret_3",
        "ret_6",
        "ret_12",
        "vol_6",
        "vol_20",
        "body_ratio",
        "vol_rel",
        "rsi_14",
        "dist_from_vwap_bps",
        "hmm_p_up",
        "hmm_p_down",
        "hmm_entropy",
        "btc_ret_3",
        "btc_ret_12",
        "imbalance_top10",
        "cvd_ratio_60s",
        "oi_delta_4h",
        "funding_rate",
    )

    def __init__(
        self,
        *,
        hmm: CausalHMMFilter,
        egarch: EGARCHVolatilityModel,
        lgbm: MultiHeadLGBMForecaster,
        aci: AdaptiveConformalCalibrator,
        shadow_tsfm: ShadowTSFMChallenger | None = None,
    ) -> None:
        self.hmm = hmm
        self.egarch = egarch
        self.lgbm = lgbm
        self.aci = aci
        self.shadow_tsfm = shadow_tsfm or ShadowTSFMChallenger(backend="none")
        self.last_raw_q10_bps: float | None = None
        self.last_raw_q90_bps: float | None = None

    @staticmethod
    def build_causal_features(
        ohlcv_df: pd.DataFrame,
        *,
        hmm: CausalHMMFilter | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract strictly backward-looking HMM (T, 3) and LightGBM (T, 19) feature matrices."""
        c_arr = ohlcv_df["close"].values.astype(np.float64)
        o_arr = ohlcv_df["open"].values.astype(np.float64)
        h_arr = ohlcv_df["high"].values.astype(np.float64)
        l_arr = ohlcv_df["low"].values.astype(np.float64)
        v_arr = ohlcv_df["volume"].values.astype(np.float64)
        n = len(c_arr)

        closes = pd.Series(c_arr)
        opens = pd.Series(o_arr)
        highs = pd.Series(h_arr)
        lows = pd.Series(l_arr)
        vols = pd.Series(v_arr)

        log_p = np.log(np.maximum(closes, 1e-12))
        ret_1 = log_p.diff(1).fillna(0.0)
        ret_3 = log_p.diff(3).fillna(0.0)
        ret_6 = log_p.diff(6).fillna(0.0)
        ret_12 = log_p.diff(12).fillna(0.0)

        vol_6 = ret_1.rolling(6, min_periods=1).std(ddof=0).fillna(0.0005)
        vol_10 = ret_1.rolling(10, min_periods=1).std(ddof=0).fillna(0.0005)
        vol_20 = ret_1.rolling(20, min_periods=1).std(ddof=0).fillna(0.0005)

        rng_frac = ((highs - lows) / np.maximum(closes, 1e-12)).fillna(0.0)
        body_ratio = ((closes - opens) / np.maximum(highs - lows, 1e-12)).clip(-1.0, 1.0).fillna(0.0)
        vol_ma20 = vols.rolling(20, min_periods=1).mean().replace(0.0, 1.0)
        vol_rel = (vols / vol_ma20).fillna(1.0)

        hmm_X = np.column_stack([ret_1.values, vol_10.values, rng_frac.values])

        rsi_14 = _causal_rsi14_norm(c_arr, period=14)

        tp_px = (highs + lows + closes) / 3.0
        pv_20 = (tp_px * vols).rolling(20, min_periods=1).sum()
        vv_20 = vols.rolling(20, min_periods=1).sum()
        vwap_20 = np.where(vv_20.values > 1e-12, pv_20.values / np.maximum(vv_20.values, 1e-12), c_arr)
        dist_from_vwap_bps = (c_arr - vwap_20) / np.maximum(vwap_20, 1e-12) * 10_000.0

        if hmm is not None and getattr(hmm, "_is_fitted", False):
            post = hmm.filter_causal(hmm_X)
            p_dn = post[:, 0]
            p_rg = post[:, 1]
            p_up = post[:, 2]
            hmm_ent = -(
                p_dn * np.log(np.maximum(p_dn, 1e-12))
                + p_rg * np.log(np.maximum(p_rg, 1e-12))
                + p_up * np.log(np.maximum(p_up, 1e-12))
            ) / math.log(3.0)
            hmm_ent = np.clip(hmm_ent, 0.0, 1.0)
        else:
            p_up, p_dn, hmm_ent = _causal_online_hmm_proxy(ret_3.values, vol_10.values)

        if "btc_ret_3" in ohlcv_df.columns:
            btc_ret_3 = _extract_causal_optional_col(ohlcv_df, "btc_ret_3", n)
        elif "btc_close" in ohlcv_df.columns:
            btc_c = np.maximum(_extract_causal_optional_col(ohlcv_df, "btc_close", n), 1e-12)
            btc_ret_3 = pd.Series(np.log(btc_c)).diff(3).fillna(0.0).values
        else:
            btc_ret_3 = np.zeros(n, dtype=np.float64)

        if "btc_ret_12" in ohlcv_df.columns:
            btc_ret_12 = _extract_causal_optional_col(ohlcv_df, "btc_ret_12", n)
        elif "btc_close" in ohlcv_df.columns:
            btc_c = np.maximum(_extract_causal_optional_col(ohlcv_df, "btc_close", n), 1e-12)
            btc_ret_12 = pd.Series(np.log(btc_c)).diff(12).fillna(0.0).values
        else:
            btc_ret_12 = np.zeros(n, dtype=np.float64)

        imbalance_top10 = _extract_causal_optional_col(ohlcv_df, "imbalance_top10", n)
        cvd_ratio_60s = _extract_causal_optional_col(ohlcv_df, "cvd_ratio_60s", n)
        oi_delta_4h = _extract_causal_optional_col(ohlcv_df, "oi_delta_4h", n)
        funding_rate = _extract_causal_optional_col(ohlcv_df, "funding_rate", n)

        lgbm_X = np.column_stack(
            [
                ret_1.values,
                ret_3.values,
                ret_6.values,
                ret_12.values,
                vol_6.values,
                vol_20.values,
                body_ratio.values,
                vol_rel.values,
                rsi_14,
                dist_from_vwap_bps,
                p_up,
                p_dn,
                hmm_ent,
                btc_ret_3,
                btc_ret_12,
                imbalance_top10,
                cvd_ratio_60s,
                oi_delta_4h,
                funding_rate,
            ]
        )
        return hmm_X, lgbm_X

    def update_aci_online(
        self,
        y_true_bps: float,
        raw_q10_bps: float,
        raw_q90_bps: float,
    ) -> float:
        """Update live conformal calibrator on closed candle and return updated alpha_t."""
        lo, hi = (
            (float(raw_q10_bps), float(raw_q90_bps))
            if float(raw_q10_bps) <= float(raw_q90_bps)
            else (float(raw_q90_bps), float(raw_q10_bps))
        )
        self.aci.update(float(y_true_bps), lo, hi)
        return float(self.aci.alpha_t)

    @classmethod
    def fit_from_ohlcv(
        cls,
        ohlcv_df: pd.DataFrame,
        *,
        horizon_steps: int = 3,
        random_state: int = 42,
        shadow_tsfm: ShadowTSFMChallenger | None = None,
    ) -> ForecastPipeline:
        """Fit a complete causal ForecastPipeline on historical OHLCV bars with ACI-CQR warm-up."""
        hmm_X, _ = cls.build_causal_features(ohlcv_df)
        closes = ohlcv_df["close"].values.astype(np.float64)
        highs = ohlcv_df["high"].values.astype(np.float64)
        lows = ohlcv_df["low"].values.astype(np.float64)

        ret_s = pd.Series(np.log(np.maximum(closes, 1e-12))).diff().fillna(0.0)
        cond_vol_train = (
            ret_s.rolling(20, min_periods=2).std(ddof=0).fillna(0.001).values
            * math.sqrt(horizon_steps)
        )
        labels = compute_triple_barrier_labels(
            closes, highs, lows, cond_vol_train, horizon_steps=horizon_steps
        )
        valid_n = len(labels["y_zret"])
        aci = AdaptiveConformalCalibrator()

        # Chronological purged ACI-CQR warm-up so len(aci.scores) >= 20 from cycle #1
        if valid_n >= 100:
            cal_n = min(40, valid_n // 4)
            train_cal_end = valid_n - cal_n - horizon_steps
            if cal_n >= 20 and train_cal_end >= 30:
                hmm_cal = CausalHMMFilter(n_states=3, random_state=random_state).fit(
                    hmm_X[:train_cal_end]
                )
                _, lgbm_X_cal = cls.build_causal_features(ohlcv_df, hmm=hmm_cal)
                min_child_cal = max(5, min(20, train_cal_end // 5))
                cal_kw: dict[str, Any] = dict(
                    n_estimators=50,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=min_child_cal,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=1,
                    verbose=-1,
                )
                m_q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **cal_kw).fit(
                    lgbm_X_cal[:train_cal_end], labels["y_zret"][:train_cal_end]
                )
                m_q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **cal_kw).fit(
                    lgbm_X_cal[:train_cal_end], labels["y_zret"][:train_cal_end]
                )
                cal_start = valid_n - cal_n
                X_tail = lgbm_X_cal[cal_start:valid_n]
                q10_preds = m_q10.predict(X_tail)
                q90_preds = m_q90.predict(X_tail)
                for offset, t_idx in enumerate(range(cal_start, valid_n)):
                    vol_t_bps = max(float(cond_vol_train[t_idx]) * 10_000.0, 5.0)
                    y_true_bps = float(labels["y_zret"][t_idx]) * vol_t_bps
                    raw_lo = float(q10_preds[offset]) * vol_t_bps
                    raw_hi = float(q90_preds[offset]) * vol_t_bps
                    if raw_lo > raw_hi:
                        raw_lo, raw_hi = raw_hi, raw_lo
                    aci.update(y_true_bps, raw_lo, raw_hi)

        hmm = CausalHMMFilter(n_states=3, random_state=random_state).fit(hmm_X[:valid_n])
        _, lgbm_X_full = cls.build_causal_features(ohlcv_df, hmm=hmm)
        egarch = EGARCHVolatilityModel(seed=random_state)
        lgbm = MultiHeadLGBMForecaster(random_state=random_state).fit_causal(
            lgbm_X_full[:valid_n],
            labels["y_zret"],
            labels["y_tb"],
            labels["y_mfe_bps"],
            labels["y_mae_bps"],
        )
        return cls(hmm=hmm, egarch=egarch, lgbm=lgbm, aci=aci, shadow_tsfm=shadow_tsfm)

    def predict_bundle(
        self,
        *,
        symbol: str,
        ohlcv_df: pd.DataFrame,
        hmm_features: np.ndarray | None = None,
        lgbm_feature_row: np.ndarray | None = None,
        horizon: Literal["5m", "15m", "1h"] = "15m",
        horizon_steps: int = 3,
    ) -> ForecastBundleV1:
        if hmm_features is None or lgbm_feature_row is None:
            auto_hmm, auto_lgbm = self.build_causal_features(ohlcv_df, hmm=self.hmm)
            hmm_features = hmm_features if hmm_features is not None else auto_hmm
            lgbm_feature_row = (
                lgbm_feature_row if lgbm_feature_row is not None else auto_lgbm[-1]
            )

        log_ret = np.diff(np.log(np.maximum(ohlcv_df["close"].values.astype(np.float64), 1e-12)))
        vol_bps_raw, vol_z = self.egarch.forecast_vol_bps(log_ret, horizon_steps=horizon_steps)
        vol_bps = round(max(float(vol_bps_raw), 5.0), 1)
        post = self.hmm.filter_causal(hmm_features)
        p_down, p_range, p_up = (
            float(post[-1, 0]),
            float(post[-1, 1]),
            float(post[-1, 2]),
        )
        ent = -sum(p * math.log(max(p, 1e-12)) for p in (p_down, p_range, p_up)) / math.log(
            3.0
        )

        dom_idx = int(np.argmax(post[-1]))
        run_len = 0
        for row in reversed(post):
            if int(np.argmax(row)) == dom_idx:
                run_len += 1
            else:
                break
        maturity: Literal["EARLY", "ESTABLISHED", "MATURE", "EXHAUSTION"] = (
            "EARLY"
            if run_len <= 3
            else (
                "ESTABLISHED"
                if run_len <= 10
                else ("MATURE" if run_len <= 24 else "EXHAUSTION")
            )
        )

        pred = self.lgbm.predict_row(lgbm_feature_row.reshape(1, -1), vol_bps)
        q = dict(pred["quantiles_bps"])
        self.last_raw_q10_bps = float(q["q10"])
        self.last_raw_q90_bps = float(q["q90"])
        q10_adj, q90_adj = self.aci.adjust_interval(q["q10"], q["q90"])
        q["q10"], q["q90"] = round(q10_adj, 1), round(q90_adj, 1)
        q["q05"] = min(q["q05"], q["q10"])
        q["q95"] = max(q["q95"], q["q90"])
        # Anti-explosion quantile cap [-4 * sigma_h_bps, +4 * sigma_h_bps] + monotonic sort
        q_cap = round(4.0 * vol_bps, 1)
        q_keys = ("q05", "q10", "q25", "q50", "q75", "q90", "q95")
        clipped_sorted = np.sort(
            np.clip([float(q[k]) for k in q_keys], -q_cap, q_cap)
        )
        q = {k: round(float(v), 1) for k, v in zip(q_keys, clipped_sorted)}

        dis = self.shadow_tsfm.compute_disagreement(
            lgbm_q50_bps=q["q50"],
            ohlcv_df=ohlcv_df,
            horizon_steps=horizon_steps,
            cond_vol_bps=vol_bps,
        )
        dis_lvl: Literal["LOW", "MEDIUM", "HIGH"] = (
            "HIGH" if dis >= 0.65 else ("MEDIUM" if dis >= 0.30 else "LOW")
        )
        return ForecastBundleV1(
            symbol=symbol.upper(),
            horizon=horizon,
            regime_probs={
                "UP": round(p_up, 3),
                "RANGE": round(p_range, 3),
                "DOWN": round(p_down, 3),
            },
            regime_maturity=maturity,
            regime_entropy=round(float(np.clip(ent, 0.0, 1.0)), 3),
            cond_vol_bps=round(vol_bps, 1),
            vol_zscore=round(vol_z, 2),
            return_quantiles_bps=q,
            barrier_probs=pred["barrier_probs"],
            expected_mfe_bps=pred["mfe_bps"],
            expected_mae_bps=pred["mae_bps"],
            tsfm_disagreement=round(dis, 3),
            disagreement_level=dis_lvl,
            aci_alpha_t=round(self.aci.alpha_t, 3),
        )


class ForecastModelCache:
    """Thread-safe RAM TTL cache of fitted ``ForecastPipeline`` instances (< 5 ms inference on hits)."""

    def __init__(
        self,
        *,
        ttl_sec: float = 3600.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_sec = max(1.0, float(ttl_sec))
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, int], tuple[float, ForecastPipeline]] = {}
        self._hits: int = 0
        self._misses: int = 0

    @staticmethod
    def _make_key(symbol: str, horizon: str, horizon_steps: int) -> tuple[str, str, int]:
        return (str(symbol).strip().upper(), str(horizon), int(horizon_steps))

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._entries),
            }

    def invalidate(self, symbol: str | None = None) -> None:
        with self._lock:
            if symbol is None:
                self._entries.clear()
                return
            sym_u = str(symbol).strip().upper()
            for k in [key for key in self._entries if key[0] == sym_u]:
                del self._entries[k]

    def get(
        self,
        symbol: str,
        *,
        horizon: str = "15m",
        horizon_steps: int = 3,
    ) -> ForecastPipeline | None:
        key = self._make_key(symbol, horizon, horizon_steps)
        now = float(self._clock_fn())
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and (now - entry[0]) < self.ttl_sec:
                self._hits += 1
                return entry[1]
            self._misses += 1
            return None

    def put(
        self,
        symbol: str,
        pipeline: ForecastPipeline,
        *,
        horizon: str = "15m",
        horizon_steps: int = 3,
    ) -> None:
        key = self._make_key(symbol, horizon, horizon_steps)
        now = float(self._clock_fn())
        with self._lock:
            self._entries[key] = (now, pipeline)

    def get_or_fit(
        self,
        symbol: str,
        ohlcv_df: pd.DataFrame,
        *,
        horizon: Literal["5m", "15m", "1h"] = "15m",
        horizon_steps: int = 3,
        random_state: int = 42,
        shadow_tsfm: ShadowTSFMChallenger | None = None,
    ) -> tuple[ForecastPipeline, bool]:
        """Return ``(pipeline, was_cache_hit)``; fits only on cold cache or TTL expiry."""
        cached = self.get(symbol, horizon=horizon, horizon_steps=horizon_steps)
        if cached is not None:
            return cached, True
        fitted = ForecastPipeline.fit_from_ohlcv(
            ohlcv_df,
            horizon_steps=horizon_steps,
            random_state=random_state,
            shadow_tsfm=shadow_tsfm,
        )
        self.put(symbol, fitted, horizon=horizon, horizon_steps=horizon_steps)
        return fitted, False

    def predict_bundle(
        self,
        *,
        symbol: str,
        ohlcv_df: pd.DataFrame,
        horizon: Literal["5m", "15m", "1h"] = "15m",
        horizon_steps: int = 3,
        random_state: int = 42,
        hmm_features: np.ndarray | None = None,
    ) -> ForecastBundleV1:
        pipe, _ = self.get_or_fit(
            symbol,
            ohlcv_df,
            horizon=horizon,
            horizon_steps=horizon_steps,
            random_state=random_state,
        )
        return pipe.predict_bundle(
            symbol=symbol,
            ohlcv_df=ohlcv_df,
            hmm_features=hmm_features,
            horizon=horizon,
            horizon_steps=horizon_steps,
        )


__all__ = [
    "AdaptiveConformalCalibrator",
    "CalibrationMetrics",
    "CausalHMMFilter",
    "CausalRegimeOutput",
    "EGARCHVolatilityModel",
    "ForecastBundleV1",
    "ForecastModelCache",
    "ForecastPipeline",
    "MultiHeadLGBMForecaster",
    "PurgedWalkForwardCV",
    "ShadowTSFMChallenger",
    "StabilizedGJRGARCH",
    "VolatilityForecastV1",
    "WalkForwardFold",
    "compute_calibration_metrics",
    "compute_triple_barrier_labels",
    "purged_walk_forward_splits",
]
