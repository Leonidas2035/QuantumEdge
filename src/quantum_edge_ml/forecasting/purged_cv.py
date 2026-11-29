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
    """Unified Online Adaptive Conformal Inference (Gibbs & Candes, 2021) + CQR."""

    alpha_target: float = 0.20
    gamma: float = 0.02
    window: int = 100
    alpha_t: float = 0.20
    scores: deque[float] = field(default_factory=lambda: deque(maxlen=100))

    def __post_init__(self) -> None:
        if self.scores.maxlen != self.window:
            self.scores = deque(self.scores, maxlen=self.window)

    def calibrate_interval(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        """Adjust raw quantile bounds using conformal non-conformity score quantile."""
        if len(self.scores) < 20:
            return float(q_lo), float(q_hi)
        arr = np.asarray(self.scores, dtype=np.float64)
        q_lvl = float(np.clip(1.0 - self.alpha_t, 0.0, 1.0))
        n = len(arr)
        adj_lvl = min(1.0, math.ceil((n + 1) * q_lvl) / n) if q_lvl < 1.0 else 1.0
        q_hat = (
            float(np.quantile(arr, adj_lvl, method="higher"))
            if adj_lvl < 1.0
            else float(np.max(arr))
        )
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
        """Observe realized outcome and update online miscoverage level alpha_t."""
        if cal_q_lo is None or cal_q_hi is None:
            lo_eff, hi_eff = self.calibrate_interval(raw_q_lo, raw_q_hi)
        else:
            lo_eff, hi_eff = float(cal_q_lo), float(cal_q_hi)
        err_t = 0.0 if (lo_eff <= float(y_true) <= hi_eff) else 1.0
        score_t = max(float(raw_q_lo) - float(y_true), float(y_true) - float(raw_q_hi))
        self.scores.append(score_t)
        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.alpha_target - err_t), 0.005, 0.995)
        )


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
        egarch = EGARCHVolatilityModel(seed=random_state)
        lgbm = MultiHeadLGBMForecaster(random_state=random_state, n_estimators=50).fit_causal(
            lgbm_X_all[tr_idx],
            labels_all["y_zret"][tr_idx],
            labels_all["y_tb"][tr_idx],
            labels_all["y_mfe_bps"][tr_idx],
            labels_all["y_mae_bps"][tr_idx],
        )
        aci = AdaptiveConformalCalibrator(alpha_target=0.20, gamma=0.04, window=100)
        _ = hmm

        for idx_t in te_idx:
            win_start = max(0, int(idx_t) - 240)
            log_ret_t = np.diff(np.log(np.maximum(closes[win_start : int(idx_t) + 1], 1e-12)))
            vol_bps, _ = egarch.forecast_vol_bps(log_ret_t, horizon_steps=h)
            pred = lgbm.predict_row(lgbm_X_all[int(idx_t)], vol_bps)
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


__all__ = [
    "AdaptiveConformalCalibrator",
    "CalibrationMetrics",
    "PurgedWalkForwardCV",
    "WalkForwardFold",
    "brier_score",
    "compute_calibration_metrics",
    "crps_from_quantiles",
    "expected_calibration_error",
    "interval_coverage",
    "log_loss",
    "pinball_loss",
    "purged_walk_forward_splits",
    "run_purged_walk_forward_baseline",
]
