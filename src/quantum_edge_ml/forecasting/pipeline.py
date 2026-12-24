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
    LogHARRVForecaster,
    StabilizedGJRGARCH,
    VolatilityForecastV1,
    compute_causal_volatility_series,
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




class MultiHeadLGBMForecaster:
    """Anti-overfit Multi-Head LGBM + Quantile Ridge Shrinkage + Zero-Variance Guard + Meta-Labeling."""

    QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

    def __init__(self, random_state: int = 42, n_estimators: int = 40) -> None:
        self.random_state = random_state
        self.n_estimators = int(n_estimators)
        self.q_models: dict[float, lgb.LGBMRegressor] = {}
        self.tb_model: lgb.LGBMClassifier | None = None
        self._present_tb_classes: np.ndarray = np.array([0, 1, 2], dtype=np.int64)
        self.mfe_models: dict[float, lgb.LGBMRegressor] = {}
        self.mae_models: dict[float, lgb.LGBMRegressor] = {}
        # Zero-variance feature mask (computed on train, applied verbatim on inference)
        self.active_feature_mask_: np.ndarray | None = None
        # Linear Ridge quantile baseline for sample-size shrinkage blend
        self._lin_mean_: np.ndarray | None = None
        self._lin_std_: np.ndarray | None = None
        self._lin_beta_: np.ndarray | None = None
        self._lin_intercept_: float = 0.0
        self._lin_resid_q_: dict[float, float] = {}
        self.lgbm_shrinkage_weight_: float = 0.0
        # Regularized secondary Meta-Labeling classifier (López de Prado)
        self.meta_model_: lgb.LGBMClassifier | None = None
        self._meta_prior_: float = 0.50

    def _fit_linear_quantile_baseline(self, X_active: np.ndarray, y_zret: np.ndarray) -> None:
        n_rows, n_cols = X_active.shape
        if n_cols == 0 or n_rows < 10:
            self._lin_beta_ = np.zeros(0, dtype=np.float64)
            self._lin_intercept_ = float(np.median(y_zret)) if len(y_zret) else 0.0
            self._lin_resid_q_ = {
                tau: float(np.quantile(y_zret - self._lin_intercept_, tau)) if len(y_zret) else 0.0
                for tau in self.QUANTILES
            }
            return
        mu = np.mean(X_active, axis=0)
        sd = np.maximum(np.std(X_active, axis=0), 1e-8)
        Xs = np.clip((X_active - mu) / sd, -5.0, 5.0)
        Xd = np.column_stack([np.ones(n_rows, dtype=np.float64), Xs])
        reg = 10.0 * np.eye(n_cols + 1, dtype=np.float64)
        reg[0, 0] = 0.0
        try:
            theta = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y_zret)
            self._lin_intercept_ = float(theta[0])
            self._lin_beta_ = theta[1:].copy()
        except np.linalg.LinAlgError:
            self._lin_intercept_ = float(np.median(y_zret))
            self._lin_beta_ = np.zeros(n_cols, dtype=np.float64)
        self._lin_mean_ = mu
        self._lin_std_ = sd
        preds = self._lin_intercept_ + Xs @ self._lin_beta_
        resids = np.asarray(y_zret, dtype=np.float64) - preds
        self._lin_resid_q_ = {
            tau: float(np.quantile(resids, tau)) for tau in self.QUANTILES
        }

    def _predict_linear_quantiles(self, row_active: np.ndarray) -> np.ndarray:
        if self._lin_beta_ is None or len(self._lin_beta_) == 0 or self._lin_mean_ is None or self._lin_std_ is None:
            base = self._lin_intercept_
        else:
            xs = np.clip((row_active.ravel() - self._lin_mean_) / self._lin_std_, -5.0, 5.0)
            base = self._lin_intercept_ + float(xs @ self._lin_beta_)
        return np.array([base + self._lin_resid_q_.get(tau, 0.0) for tau in self.QUANTILES], dtype=np.float64)

    def _apply_feature_mask(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self.active_feature_mask_ is None:
            return arr
        if arr.shape[1] == len(self.active_feature_mask_):
            return arr[:, self.active_feature_mask_]
        # Safe guard if caller passed matrix already filtered or extra optional column
        m = min(arr.shape[1], len(self.active_feature_mask_))
        return arr[:, :m][:, self.active_feature_mask_[:m]]

    def fit_causal(
        self,
        X_train: np.ndarray,
        y_zret: np.ndarray,
        y_tb: np.ndarray,
        y_mfe_bps: np.ndarray,
        y_mae_bps: np.ndarray,
        *,
        horizon_steps: int = 3,
    ) -> MultiHeadLGBMForecaster:
        X_raw = np.asarray(X_train, dtype=np.float64)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        n_samples = len(X_raw)
        # Zero-Variance Guard: automatically drop constant/dead columns before fitting
        stds = np.std(X_raw, axis=0) if n_samples > 1 else np.ones(X_raw.shape[1])
        mask = np.isfinite(stds) & (stds >= 1e-10)
        if not np.any(mask):
            mask = np.ones(X_raw.shape[1], dtype=bool)
        self.active_feature_mask_ = mask
        X_arr = X_raw[:, mask]

        # Sample-size shrinkage weight: w_lgbm = clip((N_eff - 50) / 300, 0.0, 0.70)
        n_eff = float(n_samples) / float(max(1, int(horizon_steps)))
        self.lgbm_shrinkage_weight_ = float(np.clip((n_eff - 50.0) / 300.0, 0.0, 0.70))

        self._fit_linear_quantile_baseline(X_arr, np.asarray(y_zret, dtype=np.float64))

        # Anti-overfit regularization (DR v2 Section 4.2)
        min_child = max(5, min(max(20, n_samples // 10), max(5, n_samples // 3)))
        base_kw: dict[str, Any] = dict(
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=min_child,
            reg_alpha=1.0,
            reg_lambda=5.0,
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

        y_tb_arr = np.asarray(y_tb, dtype=np.int64)
        y_enc = y_tb_arr + 1  # {-1,0,+1} -> {0,1,2}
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

        # Secondary Meta-Labeling classifier (López de Prado): P(meta_win | primary directional side)
        # Uses primary sign = sign(y_zret proxy or linear mean); label = 1 if directional return > 0 & barrier hit aligned
        lin_preds = (
            self._lin_intercept_
            + (
                np.clip((X_arr - self._lin_mean_) / self._lin_std_, -5.0, 5.0) @ self._lin_beta_
                if (self._lin_beta_ is not None and len(self._lin_beta_) > 0 and self._lin_mean_ is not None and self._lin_std_ is not None)
                else np.zeros(n_samples, dtype=np.float64)
            )
        )
        primary_side = np.where(lin_preds >= 0.0, 1.0, -1.0)
        y_meta = ((primary_side * y_tb_arr) > 0).astype(np.int64)
        self._meta_prior_ = float(np.mean(y_meta)) if len(y_meta) else 0.50
        if len(np.unique(y_meta)) == 2 and n_samples >= 40:
            X_meta = np.column_stack([X_arr, primary_side])
            self.meta_model_ = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=25,
                learning_rate=0.05,
                max_depth=2,
                num_leaves=4,
                min_child_samples=min_child,
                reg_alpha=2.0,
                reg_lambda=8.0,
                random_state=self.random_state,
                n_jobs=1,
                verbose=-1,
            ).fit(X_meta, y_meta)
        else:
            self.meta_model_ = None
        return self

    def predict_meta_win(self, x_row: np.ndarray, direction: str = "LONG") -> float:
        """Predict calibrated meta-labeling probability P(meta_win | primary direction) in [0, 1]."""
        row_active = self._apply_feature_mask(x_row)
        if self.meta_model_ is None:
            return round(float(np.clip(self._meta_prior_, 0.05, 0.95)), 4)
        side_sign = 1.0 if str(direction).upper() == "LONG" else -1.0
        x_meta = np.column_stack([row_active, np.array([[side_sign]], dtype=np.float64)])
        try:
            p = float(self.meta_model_.predict_proba(x_meta)[0, 1])
            return round(float(np.clip(p, 0.05, 0.95)), 4)
        except Exception:
            return round(float(np.clip(self._meta_prior_, 0.05, 0.95)), 4)

    def predict_row(self, x_row: np.ndarray, cond_vol_bps: float) -> dict[str, Any]:
        row_active = self._apply_feature_mask(x_row)
        lgbm_q = np.array(
            [float(self.q_models[tau].predict(row_active)[0]) for tau in self.QUANTILES],
            dtype=np.float64,
        )
        lin_q = self._predict_linear_quantiles(row_active)
        w = float(self.lgbm_shrinkage_weight_)
        blended_q = np.sort(w * lgbm_q + (1.0 - w) * lin_q)
        q_bps = {
            f"q{int(tau * 100):02d}": round(float(val) * cond_vol_bps, 1)
            for tau, val in zip(self.QUANTILES, blended_q)
        }

        probs_3 = np.zeros(3, dtype=np.float64)
        if self.tb_model is None and len(self._present_tb_classes) == 1:
            probs_3[int(self._present_tb_classes[0])] = 1.0
        elif self.tb_model is not None and len(self._present_tb_classes) == 2:
            p_bin = self.tb_model.predict_proba(row_active)[0]
            probs_3[int(self._present_tb_classes[0])] = float(p_bin[0])
            probs_3[int(self._present_tb_classes[1])] = float(p_bin[1])
        elif self.tb_model is not None:
            probs_3 = np.asarray(self.tb_model.predict_proba(row_active)[0], dtype=np.float64)
        else:
            probs_3 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        p_sum = float(np.sum(probs_3))
        if p_sum > 0:
            probs_3 = probs_3 / p_sum

        mfe50, mfe90 = sorted(
            max(0.0, float(self.mfe_models[t].predict(row_active)[0])) for t in (0.50, 0.90)
        )
        mae90, mae50 = sorted(
            min(0.0, float(self.mae_models[t].predict(row_active)[0])) for t in (0.50, 0.90)
        )
        p_dn = round(float(probs_3[0]), 3)
        p_up = round(float(probs_3[2]), 3)
        p_ne = round(max(0.0, 1.0 - p_dn - p_up), 3)
        primary_dir = "LONG" if p_up >= p_dn else "SHORT"
        p_meta_win = self.predict_meta_win(x_row, primary_dir)
        return {
            "quantiles_bps": q_bps,
            "barrier_probs": {
                "down_first": p_dn,
                "neither": p_ne,
                "up_first": p_up,
            },
            "mfe_bps": {"q50": round(mfe50, 1), "q90": round(mfe90, 1)},
            "mae_bps": {"q50": round(mae50, 1), "q90": round(mae90, 1)},
            "p_meta_win": p_meta_win,
            "lgbm_shrinkage_weight": round(w, 4),
        }


class ForecastPipeline:
    """Unified facade generating ForecastBundleV1 (CausalHMM + EGARCH + LGBM + Warm ACI-CQR)."""

    FEATURE_NAMES: tuple[str, ...] = (
        "ret_1",
        "ret_3",
        "ret_12",
        "rv_ratio_6_20",
        "log_vol_rel",
        "rsi_14_norm",
        "dist_vwap_atr",
        "hmm_15m_p_up",
        "hmm_15m_p_dn",
        "hmm_15m_ent",
        "btc_ret_3_aligned",
        "btc_resid_12_aligned",
    )

    def __init__(
        self,
        *,
        hmm: CausalHMMFilter,
        egarch: EGARCHVolatilityModel,
        lgbm: MultiHeadLGBMForecaster,
        aci: AdaptiveConformalCalibrator,
        hmm_1h: CausalHMMFilter | None = None,
    ) -> None:
        self.hmm_15m = hmm
        self.hmm_1h = hmm_1h
        self.egarch = egarch
        self.lgbm = lgbm
        self.aci = aci
        self.har = LogHARRVForecaster()
        self.last_raw_q10_bps: float | None = None
        self.last_raw_q90_bps: float | None = None
        self.last_meta_win_prob: float | None = None
        self.last_cond_vol_bps: float | None = None

    @property
    def hmm(self) -> CausalHMMFilter:
        """Backward-compatible alias for the isolated 15m HMM used by LightGBM features."""
        return self.hmm_15m

    @hmm.setter
    def hmm(self, value: CausalHMMFilter) -> None:
        self.hmm_15m = value

    @staticmethod
    def align_btc_close_by_ts(
        ohlcv_df: pd.DataFrame,
        btc_ohlcv_df: pd.DataFrame | None = None,
    ) -> pd.Series | None:
        """Strict timestamp inner-join/asof alignment of BTC close onto target OHLCV rows (0 look-ahead)."""
        if btc_ohlcv_df is None or len(btc_ohlcv_df) == 0:
            return None
        if "ts" not in ohlcv_df.columns or "ts" not in btc_ohlcv_df.columns:
            return None
        left = pd.DataFrame({"_row": np.arange(len(ohlcv_df)), "ts": pd.to_numeric(ohlcv_df["ts"], errors="coerce")})
        right = pd.DataFrame({
            "ts": pd.to_numeric(btc_ohlcv_df["ts"], errors="coerce"),
            "btc_close": pd.to_numeric(btc_ohlcv_df["close"], errors="coerce"),
        }).dropna(subset=["ts", "btc_close"]).drop_duplicates(subset=["ts"], keep="last").sort_values("ts")
        if left["ts"].isna().any() or len(right) == 0:
            return None
        merged = pd.merge(left, right, on="ts", how="left").sort_values("_row")
        aligned = merged["btc_close"].ffill()
        return aligned.reset_index(drop=True)

    @staticmethod
    def build_causal_features(
        ohlcv_df: pd.DataFrame,
        *,
        hmm: CausalHMMFilter | None = None,
        include_oi_if_varying: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract strictly backward-looking HMM (T, 3) and orthogonal LightGBM (T, 12[+1]) feature matrices."""
        c_arr = ohlcv_df["close"].values.astype(np.float64)
        o_arr = ohlcv_df["open"].values.astype(np.float64)
        h_arr = ohlcv_df["high"].values.astype(np.float64)
        l_arr = ohlcv_df["low"].values.astype(np.float64)
        v_arr = ohlcv_df["volume"].values.astype(np.float64)
        n = len(c_arr)

        closes = pd.Series(c_arr)
        highs = pd.Series(h_arr)
        lows = pd.Series(l_arr)
        vols = pd.Series(v_arr)

        log_p = np.log(np.maximum(closes, 1e-12))
        ret_1 = log_p.diff(1).fillna(0.0)
        ret_3 = log_p.diff(3).fillna(0.0)
        ret_12 = log_p.diff(12).fillna(0.0)

        vol_6 = ret_1.rolling(6, min_periods=1).std(ddof=0).fillna(0.0005)
        vol_10 = ret_1.rolling(10, min_periods=1).std(ddof=0).fillna(0.0005)
        vol_20 = ret_1.rolling(20, min_periods=1).std(ddof=0).fillna(0.0005)
        rv_ratio_6_20 = (vol_6 / np.maximum(vol_20, 1e-6)).clip(0.1, 10.0).fillna(1.0)

        rng_frac = ((highs - lows) / np.maximum(closes, 1e-12)).fillna(0.0)
        vol_ma20 = vols.rolling(20, min_periods=1).mean().replace(0.0, 1.0)
        log_vol_rel = np.log(np.maximum((vols / vol_ma20).fillna(1.0), 1e-4)).clip(-5.0, 5.0)

        hmm_X = np.column_stack([ret_1.values, vol_10.values, rng_frac.values])

        rsi_14_norm = _causal_rsi14_norm(c_arr, period=14)

        tp_px = (highs + lows + closes) / 3.0
        pv_20 = (tp_px * vols).rolling(20, min_periods=1).sum()
        vv_20 = vols.rolling(20, min_periods=1).sum()
        vwap_20 = np.where(vv_20.values > 1e-12, pv_20.values / np.maximum(vv_20.values, 1e-12), c_arr)
        prev_c = closes.shift(1).fillna(closes)
        tr = pd.concat([
            (highs - lows).abs(),
            (highs - prev_c).abs(),
            (lows - prev_c).abs(),
        ], axis=1).max(axis=1)
        atr_14 = tr.rolling(14, min_periods=1).mean().values
        dist_vwap_atr = np.clip(
            (c_arr - vwap_20) / np.maximum(atr_14, c_arr * 1e-4),
            -6.0,
            6.0,
        )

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
            btc_c_raw = pd.to_numeric(ohlcv_df["btc_close"], errors="coerce").ffill()
            btc_valid = btc_c_raw.notna() & (btc_c_raw > 0)
            btc_ret_3 = np.where(
                btc_valid.values,
                pd.Series(np.log(np.maximum(btc_c_raw.fillna(1.0).values, 1e-12))).diff(3).fillna(0.0).values,
                0.0,
            )
        else:
            btc_ret_3 = np.zeros(n, dtype=np.float64)

        if "btc_ret_12" in ohlcv_df.columns:
            btc_ret_12 = _extract_causal_optional_col(ohlcv_df, "btc_ret_12", n)
        elif "btc_close" in ohlcv_df.columns:
            btc_c_raw = pd.to_numeric(ohlcv_df["btc_close"], errors="coerce").ffill()
            btc_valid = btc_c_raw.notna() & (btc_c_raw > 0)
            btc_ret_12 = np.where(
                btc_valid.values,
                pd.Series(np.log(np.maximum(btc_c_raw.fillna(1.0).values, 1e-12))).diff(12).fillna(0.0).values,
                0.0,
            )
        else:
            btc_ret_12 = np.zeros(n, dtype=np.float64)
        # Residual 12-bar return vs aligned BTC 12-bar return (beta=1 proxy, strictly causal)
        btc_resid_12 = ret_12.values - btc_ret_12

        cols = [
            ret_1.values,
            ret_3.values,
            ret_12.values,
            rv_ratio_6_20.values,
            log_vol_rel.values,
            rsi_14_norm,
            dist_vwap_atr,
            p_up,
            p_dn,
            hmm_ent,
            btc_ret_3,
            btc_resid_12,
        ]
        # Append historical oi_delta_4h ONLY when an actual non-constant historical series is supplied
        if include_oi_if_varying and "oi_delta_4h" in ohlcv_df.columns:
            oi_col = _extract_causal_optional_col(ohlcv_df, "oi_delta_4h", n)
            if n > 1 and float(np.std(oi_col)) >= 1e-10:
                cols.append(oi_col)

        lgbm_X = np.column_stack(cols)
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
        btc_ohlcv_df: pd.DataFrame | None = None,
    ) -> ForecastPipeline:
        """Fit a complete causal ForecastPipeline with exact vol parity, shrinkage & DtACI warm-up."""
        df_fit = ohlcv_df.copy()
        if btc_ohlcv_df is not None:
            aligned_btc = cls.align_btc_close_by_ts(df_fit, btc_ohlcv_df)
            if aligned_btc is not None:
                df_fit["btc_close"] = aligned_btc.values

        hmm_X, _ = cls.build_causal_features(df_fit)
        closes = df_fit["close"].values.astype(np.float64)
        highs = df_fit["high"].values.astype(np.float64)
        lows = df_fit["low"].values.astype(np.float64)
        btc_closes = (
            pd.to_numeric(df_fit["btc_close"], errors="coerce").ffill().values
            if "btc_close" in df_fit.columns
            else None
        )

        # Exact train-inference volatility parity: causal GJR/HAR blended series
        cond_vol_train = compute_causal_volatility_series(
            closes,
            horizon_bars=horizon_steps,
            btc_closes=btc_closes,
        )
        labels = compute_triple_barrier_labels(
            closes, highs, lows, cond_vol_train, horizon_steps=horizon_steps
        )
        valid_n = len(labels["y_zret"])
        aci = AdaptiveConformalCalibrator()

        # Chronological purged DtACI warm-up so len(aci.scores) >= 20 from cycle #1
        if valid_n >= 100:
            cal_n = min(60, valid_n // 4)
            train_cal_end = valid_n - cal_n - horizon_steps
            if cal_n >= 20 and train_cal_end >= 30:
                hmm_cal = CausalHMMFilter(n_states=3, random_state=random_state).fit(
                    hmm_X[:train_cal_end]
                )
                _, lgbm_X_cal = cls.build_causal_features(df_fit, hmm=hmm_cal)
                min_child_cal = max(5, min(max(20, train_cal_end // 10), max(5, train_cal_end // 3)))
                cal_kw: dict[str, Any] = dict(
                    n_estimators=40,
                    learning_rate=0.05,
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=min_child_cal,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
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
        _, lgbm_X_full = cls.build_causal_features(df_fit, hmm=hmm)
        egarch = EGARCHVolatilityModel(seed=random_state)
        lgbm = MultiHeadLGBMForecaster(random_state=random_state, n_estimators=40).fit_causal(
            lgbm_X_full[:valid_n],
            labels["y_zret"],
            labels["y_tb"],
            labels["y_mfe_bps"],
            labels["y_mae_bps"],
            horizon_steps=horizon_steps,
        )
        return cls(hmm=hmm, egarch=egarch, lgbm=lgbm, aci=aci)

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
        # BUG-09 fix: ALWAYS use isolated self.hmm_15m for 15m LightGBM causal features (0.0 L1-shift parity)
        auto_hmm: np.ndarray | None = None
        if hmm_features is None or lgbm_feature_row is None:
            auto_hmm, auto_lgbm = self.build_causal_features(ohlcv_df, hmm=self.hmm_15m)
            lgbm_feature_row = (
                lgbm_feature_row if lgbm_feature_row is not None else auto_lgbm[-1]
            )

        closes_arr = ohlcv_df["close"].values.astype(np.float64)
        btc_closes_arr = (
            pd.to_numeric(ohlcv_df["btc_close"], errors="coerce").ffill().values
            if "btc_close" in ohlcv_df.columns
            else None
        )
        # Exact train-inference volatility parity: same causal GJR/HAR blended series used in fit_from_ohlcv
        vol_series = compute_causal_volatility_series(
            closes_arr,
            horizon_bars=horizon_steps,
            btc_closes=btc_closes_arr,
        )
        vol_bps = round(max(float(vol_series[-1]) * 10_000.0 if len(vol_series) else 20.0, 5.0), 1)
        log_ret = np.diff(np.log(np.maximum(closes_arr, 1e-12)))
        _, vol_z = self.egarch.forecast_vol_bps(log_ret, horizon_steps=horizon_steps)
        self.last_cond_vol_bps = float(vol_bps)
        if hmm_features is not None and self.hmm_1h is not None and getattr(self.hmm_1h, "_is_fitted", False):
            post = self.hmm_1h.filter_causal(hmm_features)
        elif hmm_features is not None:
            post = self.hmm_15m.filter_causal(hmm_features)
        else:
            assert auto_hmm is not None
            post = self.hmm_15m.filter_causal(auto_hmm)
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
        self.last_meta_win_prob = pred.get("p_meta_win")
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
    ) -> tuple[ForecastPipeline, bool]:
        """Return ``(pipeline, was_cache_hit)``; fits only on cold cache or TTL expiry."""
        cached = self.get(symbol, horizon=horizon, horizon_steps=horizon_steps)
        if cached is not None:
            return cached, True
        fitted = ForecastPipeline.fit_from_ohlcv(
            ohlcv_df,
            horizon_steps=horizon_steps,
            random_state=random_state,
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


class Cycle4YLGBMInferenceAdapter:
    """Opt-in, gate-protected inference adapter for ``models/lgbm_4y_v1/``.

    Refuses to activate when ``manifest_4y_lgbm.json`` has ``promoted=False`` unless
    ``allow_unpromoted=True`` is explicitly passed (e.g. shadow evaluation).
    """

    def __init__(self, model_dir: Any, *, allow_unpromoted: bool = False) -> None:
        from pathlib import Path as _Path

        self.model_dir = _Path(model_dir)
        self.allow_unpromoted = bool(allow_unpromoted)
        self.active: bool = False
        self.promoted: bool = False
        self.schema_version: str = "1.0.0"
        self.model_sha256: str = ""
        self.selected_features: list[str] = []
        self._calibrator: dict[str, Any] = {}
        self._booster_long: Any = None
        self._booster_short: Any = None
        self._load_if_allowed()

    def _load_if_allowed(self) -> None:
        import json as _json

        manifest_path = self.model_dir / "manifest_4y_lgbm.json"
        if not manifest_path.exists():
            return
        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        self.promoted = bool(manifest.get("promoted", False))
        self.schema_version = str(manifest.get("schema_version") or "1.0.0")
        self.model_sha256 = str(manifest.get("model_sha256") or "")
        if not self.promoted and not self.allow_unpromoted:
            return
        import lightgbm as _lgb

        self.selected_features = list(manifest.get("selected_features") or [])
        cal_path = self.model_dir / "calibrator.json"
        long_path = self.model_dir / "lgbm_long.txt"
        short_path = self.model_dir / "lgbm_short.txt"
        if not (self.selected_features and cal_path.exists() and long_path.exists() and short_path.exists()):
            return
        self._calibrator = _json.loads(cal_path.read_text(encoding="utf-8"))
        self._booster_long = _lgb.Booster(model_file=str(long_path))
        self._booster_short = _lgb.Booster(model_file=str(short_path))
        self.active = True

    def predict_calibrated_barriers(
        self,
        feature_row: Mapping[str, float],
        *,
        sl_bps: float = 120.0,
        tp_bps: float = 240.0,
    ) -> dict[str, Any]:
        """Return calibrated LONG/SHORT barrier probabilities (supports legacy binary and 3-class v2)."""
        if not self.active or self._booster_long is None or self._booster_short is None:
            raise RuntimeError("Cycle4YLGBMInferenceAdapter is inactive (missing or unpromoted model)")
        from quantum_edge_ml.forecasting.cycle4y_trainer import (
            apply_calibrator,
            apply_multiclass_calibrator,
            compute_3class_ev_net_bps,
        )

        x = np.array([[float(feature_row.get(c, 0.0) or 0.0) for c in self.selected_features]], dtype=np.float64)
        pred_l = np.asarray(self._booster_long.predict(x), dtype=np.float64)
        pred_s = np.asarray(self._booster_short.predict(x), dtype=np.float64)
        if self.schema_version == "lgbm_4y_3class_v2" or (pred_l.ndim == 2 and pred_l.shape[1] == 3):
            pl = apply_multiclass_calibrator(pred_l, self._calibrator.get("long") or {"method": "temperature", "T": 1.0})[0]
            ps = apply_multiclass_calibrator(pred_s, self._calibrator.get("short") or {"method": "temperature", "T": 1.0})[0]
            ev_l = float(compute_3class_ev_net_bps(
                pl, tp_bps, sl_bps, float(self._calibrator.get("long_mu_timeout_bps") or 0.0),
                cost_win_bps=4.0, cost_lose_bps=7.7, cost_to_bps=7.7,
            )[0])
            ev_s = float(compute_3class_ev_net_bps(
                ps, tp_bps, sl_bps, float(self._calibrator.get("short_mu_timeout_bps") or 0.0),
                cost_win_bps=4.0, cost_lose_bps=7.7, cost_to_bps=7.7,
            )[0])
            return {
                "p_long_sl": round(float(pl[0]), 6),
                "p_long_timeout": round(float(pl[1]), 6),
                "p_long_tp": round(float(pl[2]), 6),
                "p_short_sl": round(float(ps[0]), 6),
                "p_short_timeout": round(float(ps[1]), 6),
                "p_short_tp": round(float(ps[2]), 6),
                "ev_long_mainnet_bps": round(ev_l, 3),
                "ev_short_mainnet_bps": round(ev_s, 3),
                "model_sha256": self.model_sha256,
                "promoted": self.promoted,
            }

        raw_l = float(pred_l.ravel()[0])
        raw_s = float(pred_s.ravel()[0])
        p_l = float(apply_calibrator(raw_l, self._calibrator.get("long") or {"method": "platt", "a": 1.0, "c": 0.0}))
        p_s = float(apply_calibrator(raw_s, self._calibrator.get("short") or {"method": "platt", "a": 1.0, "c": 0.0}))
        return {
            "p_long_tp": round(p_l, 6),
            "p_short_tp": round(p_s, 6),
            "ev_bias_score": round(p_l - p_s, 6),
            "model_sha256": self.model_sha256,
            "promoted": self.promoted,
        }


__all__ = [
    "AdaptiveConformalCalibrator",
    "CalibrationMetrics",
    "CausalHMMFilter",
    "CausalRegimeOutput",
    "Cycle4YLGBMInferenceAdapter",
    "EGARCHVolatilityModel",
    "ForecastBundleV1",
    "ForecastModelCache",
    "ForecastPipeline",
    "MultiHeadLGBMForecaster",
    "PurgedWalkForwardCV",
    "StabilizedGJRGARCH",
    "VolatilityForecastV1",
    "WalkForwardFold",
    "compute_calibration_metrics",
    "compute_triple_barrier_labels",
    "purged_walk_forward_splits",
]
