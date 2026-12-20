"""Leakage-free Purged Walk-Forward CV, Unified ACI-CQR Calibrator & Calibration Metrics (QE-07)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single purged + embargoed walk-forward CV fold."""

    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    purge_gap: int


class PurgedWalkForwardCV:
    """Expanding chronological walk-forward splitter with mandatory purge & embargo gap."""

    def __init__(
        self,
        *,
        n_splits: int = 5,
        label_horizon: int = 12,
        embargo_bars: int = 6,
    ) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if label_horizon < 1:
            raise ValueError(f"label_horizon must be >= 1, got {label_horizon}")
        if embargo_bars < 0:
            raise ValueError(f"embargo_bars must be >= 0, got {embargo_bars}")
        self.n_splits = int(n_splits)
        self.label_horizon = int(label_horizon)
        self.embargo_bars = int(embargo_bars)

    def split(self, n_samples: int) -> list[WalkForwardFold]:
        """Generate expanding-window folds guaranteeing zero label-horizon overlap."""
        n = int(n_samples)
        fold_size = n // (self.n_splits + 1)
        if fold_size <= self.label_horizon + self.embargo_bars:
            raise ValueError(
                "Insufficient samples for requested n_splits / label_horizon / embargo_bars."
            )
        folds: list[WalkForwardFold] = []
        gap = self.label_horizon + self.embargo_bars
        for k in range(1, self.n_splits + 1):
            test_start = k * fold_size
            test_end = min(n, test_start + fold_size)
            train_end = max(0, test_start - gap)
            if train_end <= 0 or test_end <= test_start:
                raise ValueError(
                    f"Empty train/test fold at split {k}: train_end={train_end}, test=({test_start},{test_end})"
                )
            train_idx = np.arange(0, train_end, dtype=np.int64)
            test_idx = np.arange(test_start, test_end, dtype=np.int64)
            if int(train_idx[-1]) + self.label_horizon >= int(test_idx[0]):
                raise AssertionError(
                    f"Look-ahead leakage in fold {k}: max(train)+horizon >= min(test)"
                )
            folds.append(
                WalkForwardFold(
                    fold_id=k - 1,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    purge_gap=self.label_horizon,
                )
            )
        return folds


def purged_walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    label_horizon: int = 12,
    embargo_bars: int = 6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning (train_idx, test_idx) tuples from PurgedWalkForwardCV."""
    cv = PurgedWalkForwardCV(
        n_splits=n_splits,
        label_horizon=label_horizon,
        embargo_bars=embargo_bars,
    )
    return [(f.train_idx, f.test_idx) for f in cv.split(n_samples)]


@dataclass(slots=True)
class AdaptiveConformalCalibrator:
    """Online Multi-Expert Dynamically-Tuned ACI (DtACI; Gibbs & Candès, JMLR 2024) + CQR.

    Maintains K=6 parallel learning-rate experts updated via pinball loss exponential weights,
    automatically adapting step size across calm regimes and sudden volatility shocks while
    preserving full backward compatibility with the legacy ``alpha_t`` / ``scores`` API.
    """

    alpha_target: float = 0.20
    gamma: float = 0.02
    window: int = 100
    alpha_t: float = 0.20
    gammas: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
    sigma_mix: float = 0.02
    eta: float = 2.0
    scores: deque[float] = field(default_factory=lambda: deque(maxlen=100))
    _expert_alphas: list[float] = field(default_factory=list)
    _expert_weights: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.scores.maxlen != self.window:
            self.scores = deque(self.scores, maxlen=self.window)
        k = max(1, len(self.gammas))
        if len(self._expert_alphas) != k:
            self._expert_alphas = [float(self.alpha_t)] * k
        if len(self._expert_weights) != k:
            self._expert_weights = [1.0 / float(k)] * k

    def _select_alpha(self) -> float:
        if not self._expert_alphas or not self._expert_weights:
            return float(self.alpha_t)
        w = np.asarray(self._expert_weights, dtype=np.float64)
        a = np.asarray(self._expert_alphas, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            return float(self.alpha_t)
        return float(np.clip(np.dot(w / w_sum, a), 0.005, 0.995))

    def _quantile_for_alpha(self, arr: np.ndarray, alpha_val: float) -> float:
        q_lvl = float(np.clip(1.0 - float(alpha_val), 0.0, 1.0))
        n = len(arr)
        adj_lvl = min(1.0, math.ceil((n + 1) * q_lvl) / n) if q_lvl < 1.0 else 1.0
        return (
            float(np.quantile(arr, adj_lvl, method="higher"))
            if adj_lvl < 1.0
            else float(np.max(arr))
        )

    def calibrate_interval(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        """Adjust raw quantile bounds using conformal non-conformity score quantile."""
        if len(self.scores) < 20:
            return float(q_lo), float(q_hi)
        arr = np.asarray(self.scores, dtype=np.float64)
        q_hat = self._quantile_for_alpha(arr, self.alpha_t)
        return float(q_lo) - q_hat, float(q_hi) + q_hat

    # Backward-compatible alias used in Phase 6 tests and ForecastPipeline
    adjust_interval = calibrate_interval

    def update(
        self,
        y_true: float,
        raw_q_lo: float,
        raw_q_hi: float,
        cal_q_lo: float | None = None,
        cal_q_hi: float | None = None,
    ) -> None:
        """Observe realized outcome and update all K DtACI experts and mixture weights."""
        y_f = float(y_true)
        lo_r, hi_r = float(raw_q_lo), float(raw_q_hi)
        score_t = max(lo_r - y_f, y_f - hi_r)

        if len(self.scores) >= 20:
            arr = np.asarray(self.scores, dtype=np.float64)
            # Compute per-expert pinball loss on current outcome BEFORE updating alphas
            k_n = len(self.gammas)
            losses = np.empty(k_n, dtype=np.float64)
            errs = np.empty(k_n, dtype=np.float64)
            for idx_k in range(k_n):
                a_k = self._expert_alphas[idx_k]
                q_k = self._quantile_for_alpha(arr, a_k)
                err_k = 0.0 if (lo_r - q_k <= y_f <= hi_r + q_k) else 1.0
                errs[idx_k] = err_k
                # DtACI pinball loss L(beta_t, alpha_k) for beta_t = 1{err_k==1}
                # Equivalently rho_{alpha_target}(a_k - err_k_effective)
                beta_t = self.alpha_target - err_k
                losses[idx_k] = max(
                    self.alpha_target * (err_k - a_k),
                    (self.alpha_target - 1.0) * (err_k - a_k),
                )
                self._expert_alphas[idx_k] = float(
                    np.clip(a_k + self.gammas[idx_k] * beta_t, 0.005, 0.995)
                )
            w_prev = np.asarray(self._expert_weights, dtype=np.float64)
            scaled = -self.eta * (losses - float(np.min(losses)))
            w_raw = w_prev * np.exp(np.clip(scaled, -30.0, 0.0))
            z = float(np.sum(w_raw))
            if z > 0.0 and math.isfinite(z):
                w_norm = w_raw / z
            else:
                w_norm = np.full(k_n, 1.0 / float(k_n), dtype=np.float64)
            w_mix = (1.0 - self.sigma_mix) * w_norm + (self.sigma_mix / float(k_n))
            self._expert_weights = [float(x) for x in w_mix]
            self.alpha_t = self._select_alpha()
        else:
            if cal_q_lo is None or cal_q_hi is None:
                lo_eff, hi_eff = self.calibrate_interval(lo_r, hi_r)
            else:
                lo_eff, hi_eff = float(cal_q_lo), float(cal_q_hi)
            err_t = 0.0 if (lo_eff <= y_f <= hi_eff) else 1.0
            for idx_k, g_k in enumerate(self.gammas):
                self._expert_alphas[idx_k] = float(
                    np.clip(
                        self._expert_alphas[idx_k] + g_k * (self.alpha_target - err_t),
                        0.005,
                        0.995,
                    )
                )
            self.alpha_t = self._select_alpha()

        self.scores.append(score_t)


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    """Quantile pinball (check) loss averaged over samples."""
    y = np.asarray(y_true, dtype=np.float64)
    q = np.asarray(q_pred, dtype=np.float64)
    u = y - q
    return float(np.mean(np.maximum(float(tau) * u, (float(tau) - 1.0) * u)))


def crps_from_quantiles(
    y_true: np.ndarray,
    quantile_preds_dict: Mapping[float | str, np.ndarray],
) -> float:
    """Approximate Continuous Ranked Probability Score via trapezoidal quantile integration."""
    y = np.asarray(y_true, dtype=np.float64)
    parsed: list[tuple[float, np.ndarray]] = []
    for k, arr in quantile_preds_dict.items():
        tau = (
            float(k)
            if isinstance(k, (int, float))
            else float(str(k).lstrip("qQ")) / (100.0 if float(str(k).lstrip("qQ")) > 1.0 else 1.0)
        )
        parsed.append((tau, np.asarray(arr, dtype=np.float64)))
    parsed.sort(key=lambda item: item[0])
    if not parsed:
        return 0.0
    pinballs = [pinball_loss(y, q_arr, tau) for tau, q_arr in parsed]
    if len(parsed) >= 2:
        taus = np.array([t for t, _ in parsed], dtype=np.float64)
        return float(2.0 * np.trapezoid(pinballs, taus) / max(taus[-1] - taus[0], 1e-6))
    return 2.0 * pinballs[0]


def brier_score(y_true_probs: np.ndarray, y_pred_probs: np.ndarray) -> float:
    """Binary or multiclass Brier score."""
    pred_p = np.asarray(y_pred_probs, dtype=np.float64)
    true_raw = np.asarray(y_true_probs)
    if pred_p.ndim == 1:
        p_clip = np.clip(pred_p, 1e-12, 1.0 - 1e-12)
        y_bin = true_raw.astype(np.float64)
        return float(np.mean((p_clip - y_bin) ** 2))
    n_rows, n_cls = pred_p.shape
    p_clip = np.clip(pred_p, 1e-12, 1.0)
    p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
    if true_raw.ndim == 1:
        onehot = np.zeros((n_rows, n_cls), dtype=np.float64)
        onehot[np.arange(n_rows), true_raw.astype(np.int64)] = 1.0
    else:
        onehot = true_raw.astype(np.float64)
    return float(np.mean(np.sum((p_clip - onehot) ** 2, axis=1)))


def log_loss(y_true_probs: np.ndarray, y_pred_probs: np.ndarray) -> float:
    """Binary or multiclass log-loss (cross-entropy)."""
    pred_p = np.asarray(y_pred_probs, dtype=np.float64)
    true_raw = np.asarray(y_true_probs)
    if pred_p.ndim == 1:
        p_clip = np.clip(pred_p, 1e-12, 1.0 - 1e-12)
        y_bin = true_raw.astype(np.float64)
        return float(-np.mean(y_bin * np.log(p_clip) + (1.0 - y_bin) * np.log(1.0 - p_clip)))
    n_rows, n_cls = pred_p.shape
    p_clip = np.clip(pred_p, 1e-12, 1.0)
    p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
    if true_raw.ndim == 1:
        onehot = np.zeros((n_rows, n_cls), dtype=np.float64)
        onehot[np.arange(n_rows), true_raw.astype(np.int64)] = 1.0
    else:
        onehot = true_raw.astype(np.float64)
    return float(-np.mean(np.sum(onehot * np.log(p_clip), axis=1)))


def expected_calibration_error(
    y_true_probs: np.ndarray,
    y_pred_probs: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    pred_p = np.asarray(y_pred_probs, dtype=np.float64)
    true_raw = np.asarray(y_true_probs)
    if pred_p.ndim == 1:
        p_clip = np.clip(pred_p, 1e-12, 1.0 - 1e-12)
        y_bin = true_raw.astype(np.float64)
        conf = np.where(p_clip >= 0.5, p_clip, 1.0 - p_clip)
        correct = ((p_clip >= 0.5).astype(np.float64) == y_bin).astype(np.float64)
    else:
        n_rows, n_cls = pred_p.shape
        p_clip = np.clip(pred_p, 1e-12, 1.0)
        p_clip = p_clip / np.sum(p_clip, axis=1, keepdims=True)
        if true_raw.ndim == 1:
            true_idx = true_raw.astype(np.int64)
        else:
            true_idx = np.argmax(true_raw.astype(np.float64), axis=1)
        pred_idx = np.argmax(p_clip, axis=1)
        conf = np.max(p_clip, axis=1)
        correct = (pred_idx == true_idx).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = max(len(conf), 1)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(conf[mask]))
            ece += (cnt / n_tot) * abs(acc_b - conf_b)
    return float(ece)


def interval_coverage(
    y_true: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
) -> float:
    """Empirical coverage rate P(q_lo <= y_true <= q_hi)."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(q_lo, dtype=np.float64)
    hi = np.asarray(q_hi, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    return float(np.mean((y >= lo) & (y <= hi)))


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    """Structured calibration & probabilistic accuracy metrics."""

    pinball_q10: float
    pinball_q50: float
    pinball_q90: float
    crps_approx: float
    brier_score: float
    log_loss: float
    ece: float
    coverage_80: float

    def to_dict(self) -> dict[str, float]:
        return {
            "pinball_q10": self.pinball_q10,
            "pinball_q50": self.pinball_q50,
            "pinball_q90": self.pinball_q90,
            "crps_approx": self.crps_approx,
            "brier_score": self.brier_score,
            "log_loss": self.log_loss,
            "ece": self.ece,
            "coverage_80": self.coverage_80,
        }


def compute_calibration_metrics(
    y_true_probs: np.ndarray,
    y_pred_probs: np.ndarray,
    y_true_vals: np.ndarray,
    quantile_preds_dict: Mapping[float | str, np.ndarray],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier score, LogLoss, Pinball loss, CRPS approx, ECE, and coverage_80."""
    y_val = np.asarray(y_true_vals, dtype=np.float64)
    brier = brier_score(y_true_probs, y_pred_probs)
    ll = log_loss(y_true_probs, y_pred_probs)
    ece = expected_calibration_error(y_true_probs, y_pred_probs, n_bins=n_bins)
    crps = crps_from_quantiles(y_val, quantile_preds_dict)

    pb_map: dict[float, float] = {}
    q_by_tau: dict[float, np.ndarray] = {}
    for k, q_arr in quantile_preds_dict.items():
        tau = (
            float(k)
            if isinstance(k, (int, float))
            else float(str(k).lstrip("qQ")) / (100.0 if float(str(k).lstrip("qQ")) > 1.0 else 1.0)
        )
        arr = np.asarray(q_arr, dtype=np.float64)
        q_by_tau[round(tau, 2)] = arr
        pb_map[round(tau, 2)] = pinball_loss(y_val, arr, tau)

    pinball_mean = float(np.mean(list(pb_map.values()))) if pb_map else 0.0
    cov80 = (
        interval_coverage(y_val, q_by_tau[0.10], q_by_tau[0.90])
        if (0.10 in q_by_tau and 0.90 in q_by_tau)
        else 0.0
    )
    return {
        "brier_score": round(brier, 6),
        "log_loss": round(ll, 6),
        "pinball_loss": round(pinball_mean, 6),
        "pinball_q10": round(pb_map.get(0.10, pinball_mean), 6),
        "pinball_q50": round(pb_map.get(0.50, pinball_mean), 6),
        "pinball_q90": round(pb_map.get(0.90, pinball_mean), 6),
        "crps_approx": round(crps, 6),
        "ece": round(ece, 6),
        "coverage_80": round(cov80, 6),
    }


def run_purged_walk_forward_baseline(
    bars_15m: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    horizon_bars: int = 3,
    n_splits: int = 4,
    embargo_bars: int = 6,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run strictly chronological purged walk-forward CV on the canonical ForecastPipeline."""
    from quantum_edge_ml.forecasting.pipeline import (
        CausalHMMFilter,
        EGARCHVolatilityModel,
        ForecastPipeline,
        MultiHeadLGBMForecaster,
        compute_triple_barrier_labels,
    )

    df = (
        bars_15m.copy()
        if isinstance(bars_15m, pd.DataFrame)
        else pd.DataFrame(
            [
                {
                    "open": float(b["open"]),
                    "high": float(b["high"]),
                    "low": float(b["low"]),
                    "close": float(b["close"]),
                    "volume": float(b.get("volume", 1.0)),
                }
                for b in bars_15m
            ]
        )
    )
    df = df[["open", "high", "low", "close", "volume"]].astype(float).reset_index(drop=True)
    n_bars = len(df)
    h = max(1, int(horizon_bars))
    cv = PurgedWalkForwardCV(
        n_splits=n_splits,
        label_horizon=h,
        embargo_bars=embargo_bars,
    )
    folds = cv.split(n_bars - h)

    hmm_X_all, lgbm_X_all = ForecastPipeline.build_causal_features(df)
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values

    ret_s = pd.Series(np.log(np.maximum(closes, 1e-12))).diff().fillna(0.0)
    cond_vol_all = (
        ret_s.rolling(20, min_periods=2).std(ddof=0).fillna(0.001).values * math.sqrt(h)
    )
    labels_all = compute_triple_barrier_labels(
        closes, highs, lows, cond_vol_all, horizon_steps=h
    )
    y_ret_bps_all = (
        (closes[h:] - closes[:-h]) / np.maximum(closes[:-h], 1e-12) * 10_000.0
    )

    y_true_ret_bps: list[float] = []
    q10_raw_list: list[float] = []
    q10_cal_list: list[float] = []
    q50_list: list[float] = []
    q90_raw_list: list[float] = []
    q90_cal_list: list[float] = []
    p_up_list: list[float] = []
    y_up_list: list[int] = []

    for fold in folds:
        tr_idx = fold.train_idx
        te_idx = fold.test_idx
        if len(tr_idx) < 30:
            continue
        hmm = CausalHMMFilter(n_states=3, random_state=random_state).fit(hmm_X_all[tr_idx])
        # BUG-11 fix: pass fold-fitted hmm_15m into build_causal_features (zero leakage, no dead `_ = hmm`)
        _, lgbm_X_fold = ForecastPipeline.build_causal_features(df, hmm=hmm)
        egarch = EGARCHVolatilityModel(seed=random_state)
        lgbm = MultiHeadLGBMForecaster(random_state=random_state, n_estimators=40).fit_causal(
            lgbm_X_fold[tr_idx],
            labels_all["y_zret"][tr_idx],
            labels_all["y_tb"][tr_idx],
            labels_all["y_mfe_bps"][tr_idx],
            labels_all["y_mae_bps"][tr_idx],
        )
        aci = AdaptiveConformalCalibrator(alpha_target=0.20, gamma=0.04, window=100)

        for idx_t in te_idx:
            win_start = max(0, int(idx_t) - 240)
            log_ret_t = np.diff(np.log(np.maximum(closes[win_start : int(idx_t) + 1], 1e-12)))
            vol_bps, _ = egarch.forecast_vol_bps(log_ret_t, horizon_steps=h)
            pred = lgbm.predict_row(lgbm_X_fold[int(idx_t)], vol_bps)
            q_map = pred["quantiles_bps"]
            raw_lo, raw_mid, raw_hi = float(q_map["q10"]), float(q_map["q50"]), float(q_map["q90"])
            cal_lo, cal_hi = aci.calibrate_interval(raw_lo, raw_hi)
            y_real = float(y_ret_bps_all[int(idx_t)])
            y_tb_t = int(labels_all["y_tb"][int(idx_t)])

            y_true_ret_bps.append(y_real)
            q10_raw_list.append(raw_lo)
            q10_cal_list.append(cal_lo)
            q50_list.append(raw_mid)
            q90_raw_list.append(raw_hi)
            q90_cal_list.append(cal_hi)
            p_up_list.append(float(pred["barrier_probs"]["up_first"]))
            y_up_list.append(1 if y_tb_t == 1 else 0)

            aci.update(y_real, raw_lo, raw_hi, cal_lo, cal_hi)

    y_arr = np.asarray(y_true_ret_bps, dtype=np.float64)
    p_up_arr = np.asarray(p_up_list, dtype=np.float64)
    y_up_arr = np.asarray(y_up_list, dtype=np.int64)
    cal_q_dict = {
        "q10": np.asarray(q10_cal_list, dtype=np.float64),
        "q50": np.asarray(q50_list, dtype=np.float64),
        "q90": np.asarray(q90_cal_list, dtype=np.float64),
    }
    raw_q_dict = {
        "q10": np.asarray(q10_raw_list, dtype=np.float64),
        "q50": np.asarray(q50_list, dtype=np.float64),
        "q90": np.asarray(q90_raw_list, dtype=np.float64),
    }
    cal_metrics = compute_calibration_metrics(y_up_arr, p_up_arr, y_arr, cal_q_dict)
    cal_metrics["raw_coverage_80"] = round(
        interval_coverage(y_arr, raw_q_dict["q10"], raw_q_dict["q90"]), 6
    )
    cal_metrics["n_eval_samples"] = int(len(y_arr))
    cal_metrics["n_folds"] = int(len(folds))
    return cal_metrics


class CombinatorialPurgedKFoldCV:
    """Combinatorial Purged K-Fold CV (CPCV(N, k); López de Prado, 2018).

    Generates all C(n_groups, k_test) purged + embargoed splits (15 splits for CPCV(6, 2))
    and exposes ``n_paths`` backtest paths (5 paths for CPCV(6, 2)).
    """

    def __init__(
        self,
        *,
        n_groups: int = 6,
        k_test: int = 2,
        purge_bars: int = 3,
        embargo_bars: int = 6,
    ) -> None:
        if n_groups < 3:
            raise ValueError(f"n_groups must be >= 3, got {n_groups}")
        if not 1 <= k_test < n_groups:
            raise ValueError(f"k_test must be in [1, {n_groups - 1}], got {k_test}")
        if purge_bars < 0 or embargo_bars < 0:
            raise ValueError("purge_bars and embargo_bars must be >= 0")
        self.n_groups = int(n_groups)
        self.k_test = int(k_test)
        self.purge_bars = int(purge_bars)
        self.embargo_bars = int(embargo_bars)

    @property
    def n_splits(self) -> int:
        return math.comb(self.n_groups, self.k_test)

    @property
    def n_paths(self) -> int:
        return math.comb(self.n_groups - 1, self.k_test - 1)

    def split(self, n_samples: int) -> list[WalkForwardFold]:
        from itertools import combinations

        n = int(n_samples)
        if n < self.n_groups * max(1, self.purge_bars + self.embargo_bars + 2):
            raise ValueError(f"Insufficient samples ({n}) for CPCV({self.n_groups},{self.k_test})")

        bounds = np.array_split(np.arange(n, dtype=np.int64), self.n_groups)
        folds: list[WalkForwardFold] = []
        gap = self.purge_bars + self.embargo_bars
        for fold_id, test_groups in enumerate(combinations(range(self.n_groups), self.k_test)):
            test_mask = np.zeros(n, dtype=bool)
            for g in test_groups:
                test_mask[bounds[g]] = True
            train_mask = ~test_mask
            # Purge before every test block & embargo after every test block
            for g in test_groups:
                g_start = int(bounds[g][0])
                g_end = int(bounds[g][-1]) + 1
                if g_start > 0 and self.purge_bars > 0:
                    p_lo = max(0, g_start - self.purge_bars)
                    train_mask[p_lo:g_start] = False
                if g_end < n and gap > 0:
                    e_hi = min(n, g_end + gap)
                    train_mask[g_end:e_hi] = False
            tr_idx = np.nonzero(train_mask)[0].astype(np.int64)
            te_idx = np.nonzero(test_mask)[0].astype(np.int64)
            if len(tr_idx) == 0 or len(te_idx) == 0:
                raise ValueError(f"Empty CPCV fold {fold_id}")
            folds.append(
                WalkForwardFold(
                    fold_id=fold_id,
                    train_idx=tr_idx,
                    test_idx=te_idx,
                    purge_gap=gap,
                )
            )
        return folds


def compute_pbo(performance_matrix: np.ndarray) -> float:
    """Probability of Backtest Overfitting (Bailey et al., 2017) from CPCV IS/OOS matrix.

    Accepts ``(n_splits, n_strategies)`` matrix of per-split OOS scores OR a tuple
    ``(is_scores, oos_scores)`` of identical shape ``(n_splits, n_strategies)``.
    For a single ``(n_splits, n_strategies)`` matrix, uses CSCV even/odd half-split ranking.
    """
    if isinstance(performance_matrix, (tuple, list)) and len(performance_matrix) == 2:
        mat_is = np.asarray(performance_matrix[0], dtype=np.float64)
        mat_oos = np.asarray(performance_matrix[1], dtype=np.float64)
    else:
        mat = np.asarray(performance_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
            return 0.5
        n_s = mat.shape[0]
        # Construct leave-one-split-out IS mean vs held-out OOS row for each split
        total = np.sum(mat, axis=0, keepdims=True)
        mat_is = (total - mat) / float(n_s - 1)
        mat_oos = mat

    n_splits, n_strat = mat_is.shape
    if n_splits < 1 or n_strat < 2:
        return 0.5
    overfit_count = 0
    for s in range(n_splits):
        best_is = int(np.argmax(mat_is[s]))
        oos_row = mat_oos[s]
        # Rank OOS score of IS winner (0 = worst, 1 = best)
        rank = float(np.sum(oos_row < oos_row[best_is]) + 0.5 * np.sum(oos_row == oos_row[best_is]))
        omega_c = float(np.clip(rank / float(n_strat), 1e-6, 1.0 - 1e-6))
        if omega_c <= 0.5:
            overfit_count += 1
    return float(overfit_count / float(n_splits))


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 10,
    sr_benchmark: float = 0.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado, 2014) adjusted for skewness, kurtosis & multiplicity."""
    from scipy.stats import norm

    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr_hat = float(np.mean(r)) / std
    z = (r - float(np.mean(r))) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    m = max(1, int(n_trials))
    if m > 1:
        euler_gamma = 0.5772156649015329
        sr_var = 1.0 / max(n - 1, 1)
        sr0 = math.sqrt(sr_var) * (
            (1.0 - euler_gamma) * float(norm.ppf(1.0 - 1.0 / m))
            + euler_gamma * float(norm.ppf(1.0 - 1.0 / (m * math.e)))
        )
        eff_bench = max(float(sr_benchmark), sr0)
    else:
        eff_bench = float(sr_benchmark)

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2)
    denom = math.sqrt(max(denom_sq, 1e-6))
    z_stat = (sr_hat - eff_bench) * math.sqrt(float(n - 1)) / denom
    return float(np.clip(norm.cdf(z_stat), 0.0, 1.0))


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_blocks: int = 10,
) -> dict[str, Any]:
    """Vectorized Combinatorially Symmetric Cross-Validation (CSCV) PBO (Bailey et al., 2017).

    Evaluates all C(n_blocks, n_blocks // 2) symmetric IS/OOS splits (252 for S=10)
    using exact block sufficient statistics (count, sum, sum of squares) in pure NumPy.
    """
    from itertools import combinations

    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < max(2, int(n_blocks)) or mat.shape[1] < 2:
        raise ValueError(
            f"returns_matrix must be 2D with T >= n_blocks ({n_blocks}) and K >= 2, got {mat.shape}"
        )
    s_blocks = int(n_blocks)
    if s_blocks < 2 or s_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be an even integer >= 2, got {s_blocks}")

    n_obs, n_strat = mat.shape
    blocks = np.array_split(mat, s_blocks, axis=0)

    b_count = np.empty((s_blocks, n_strat), dtype=np.float64)
    b_sum = np.empty((s_blocks, n_strat), dtype=np.float64)
    b_sq = np.empty((s_blocks, n_strat), dtype=np.float64)
    for b_idx, blk in enumerate(blocks):
        finite = np.isfinite(blk)
        clean = np.where(finite, blk, 0.0)
        b_count[b_idx] = finite.sum(axis=0)
        b_sum[b_idx] = clean.sum(axis=0)
        b_sq[b_idx] = (clean * clean).sum(axis=0)

    half = s_blocks // 2
    combos = list(combinations(range(s_blocks), half))
    n_splits = len(combos)
    mask_is = np.zeros((n_splits, s_blocks), dtype=np.float64)
    for i, c in enumerate(combos):
        mask_is[i, list(c)] = 1.0
    mask_oos = 1.0 - mask_is

    def _split_sharpe(mask: np.ndarray) -> np.ndarray:
        cnt = mask @ b_count
        sm = mask @ b_sum
        sq = mask @ b_sq
        mean = np.where(cnt > 0.0, sm / np.maximum(cnt, 1.0), 0.0)
        var = np.where(
            cnt > 1.0,
            np.maximum((sq - sm * mean) / np.maximum(cnt - 1.0, 1.0), 0.0),
            0.0,
        )
        std = np.sqrt(var)
        return np.where((cnt > 1.0) & (std > 1e-12), mean / np.maximum(std, 1e-12), 0.0)

    is_sr = _split_sharpe(mask_is)
    oos_sr = _split_sharpe(mask_oos)

    best_is_idx = np.argmax(is_sr, axis=1)
    row_idx = np.arange(n_splits)
    best_oos_sr = oos_sr[row_idx, best_is_idx]

    less = np.sum(oos_sr < best_oos_sr[:, None], axis=1)
    equal = np.sum(oos_sr == best_oos_sr[:, None], axis=1)
    omega = np.clip((less + 0.5 * equal) / float(n_strat), 1e-6, 1.0 - 1e-6)
    logits = np.log(omega / (1.0 - omega))

    pbo = float(np.mean(logits <= 0.0))
    return {
        "pbo": pbo,
        "n_splits": int(n_splits),
        "logit_median": float(np.median(logits)),
        "passes_pbo": bool(pbo < 0.25),
    }


def compute_spectral_n_eff(returns_matrix: np.ndarray) -> float:
    """Spectral effective number of independent trials via correlation-matrix entropy."""
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] <= 1 or mat.shape[0] < 3:
        return 1.0
    n_strat = mat.shape[1]
    clean = np.where(np.isfinite(mat), mat, 0.0)
    stds = np.std(clean, axis=0, ddof=1)
    valid = stds > 1e-12
    n_valid = int(np.sum(valid))
    if n_valid <= 1:
        return 1.0
    corr = np.corrcoef(clean[:, valid], rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    eigvals = np.linalg.eigvalsh(corr)
    pos = eigvals[eigvals > 1e-12]
    if len(pos) == 0:
        return 1.0
    p = pos / float(np.sum(pos))
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.clip(math.exp(entropy), 1.0, float(n_strat)))


def compute_deflated_sharpe_and_mintrl(
    sr_hat: float,
    *,
    t_obs: int,
    sr_var: float,
    n_eff: float,
    skew: float = 0.0,
    raw_kurtosis: float = 3.0,
    sr_star: float = 0.0,
    z_alpha: float = 1.6448536,
) -> dict[str, Any]:
    """Deflated Sharpe Ratio (DSR) & Minimum Track Record Length (MinTRL) (Bailey & López de Prado, 2014)."""
    from scipy.stats import norm

    sr = float(sr_hat)
    t = float(max(int(t_obs), 0))
    m = max(1.0, float(n_eff))
    var_sr = max(0.0, float(sr_var))
    skew_f = float(skew)
    kurt_f = float(raw_kurtosis)
    bench = float(sr_star)
    z_a = float(z_alpha)

    if m > 1.0 and var_sr > 0.0:
        euler_gamma = 0.5772156649015329
        sr_0 = bench + math.sqrt(var_sr) * (
            (1.0 - euler_gamma) * float(norm.ppf(1.0 - 1.0 / m))
            + euler_gamma * float(norm.ppf(1.0 - 1.0 / (m * math.e)))
        )
    else:
        sr_0 = bench

    denom_sq = 1.0 - skew_f * sr + ((kurt_f - 1.0) / 4.0) * (sr ** 2)
    denom = math.sqrt(max(denom_sq, 1e-6))
    z_stat = (sr - sr_0) * math.sqrt(max(t - 1.0, 0.0)) / denom
    dsr = float(np.clip(norm.cdf(z_stat), 0.0, 1.0))

    if sr > bench:
        mintrl = 1.0 + max(denom_sq, 1e-6) * ((z_a / (sr - bench)) ** 2)
    else:
        mintrl = float("inf")

    return {
        "dsr": dsr,
        "sr_0": float(sr_0),
        "n_eff": float(m),
        "mintrl": float(mintrl),
        "passes_dsr": bool(dsr >= 0.95 and t >= mintrl),
    }


__all__ = [
    "AdaptiveConformalCalibrator",
    "CalibrationMetrics",
    "CombinatorialPurgedKFoldCV",
    "PurgedWalkForwardCV",
    "WalkForwardFold",
    "brier_score",
    "compute_calibration_metrics",
    "compute_cscv_pbo",
    "compute_deflated_sharpe_and_mintrl",
    "compute_deflated_sharpe_ratio",
    "compute_pbo",
    "compute_spectral_n_eff",
    "crps_from_quantiles",
    "expected_calibration_error",
    "interval_coverage",
    "log_loss",
    "pinball_loss",
    "purged_walk_forward_splits",
    "run_purged_walk_forward_baseline",
]
