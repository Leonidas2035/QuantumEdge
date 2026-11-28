"""Sticky MAP-EM Causal Hidden Markov Model for zero-leakage regime filtering (QE-06B).

Eliminates single-bar outlier state collapse (chronic P(DOWN)=0.00 on N=100 bars)
via MAD winsorization, Dirichlet self-transition priors (1 + sticky_kappa * I),
variance flooring, canonical state ordering (DOWN < RANGE < UP), and strictly
forward-only log-space filtering P(S_t | O_{1:t}) with zero backward smoothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True, slots=True)
class CausalRegimeOutput:
    """Point-in-time strictly causal 3-state regime summary."""

    p_down: float
    p_range: float
    p_up: float
    dominant_regime: Literal["DOWN", "RANGE", "UP"]
    regime_entropy: float
    p_transition_next: float
    delta_p_max: float


class StickyCausalHMM:
    """3-state diagonal-Gaussian Sticky MAP-EM HMM with strictly causal forward filter."""

    n_states: int = 3

    def __init__(
        self,
        *,
        sticky_kappa: float = 12.0,
        min_covar: float = 0.05,
        n_iter: int = 40,
        mad_clip_k: float = 3.0,
        random_state: int = 42,
    ) -> None:
        self.sticky_kappa = max(0.0, float(sticky_kappa))
        self.min_covar = max(1e-4, float(min_covar))
        self.n_iter = max(5, int(n_iter))
        self.mad_clip_k = max(1.0, float(mad_clip_k))
        self.random_state = int(random_state)

        self._clip_lo: np.ndarray | None = None
        self._clip_hi: np.ndarray | None = None
        self._feat_mean: np.ndarray | None = None
        self._feat_std: np.ndarray | None = None

        self.startprob_: np.ndarray = np.full(3, 1.0 / 3.0, dtype=np.float64)
        self.transmat_: np.ndarray = np.array(
            [
                [0.86, 0.10, 0.04],
                [0.08, 0.84, 0.08],
                [0.04, 0.10, 0.86],
            ],
            dtype=np.float64,
        )
        self.means_: np.ndarray = np.array(
            [[-0.85, 0.15], [0.0, -0.20], [0.85, 0.15]], dtype=np.float64
        )
        self.covars_: np.ndarray = np.full((3, 2), 0.50, dtype=np.float64)
        self._is_fitted: bool = False

    @staticmethod
    def extract_causal_close_features(closes: Sequence[float] | np.ndarray) -> np.ndarray:
        """Build strictly backward-looking [log_ret, rolling_vol_12] matrix from closes.

        Each row t depends EXCLUSIVELY on closes[:t+1] (zero future leakage).
        """
        c = np.asarray(closes, dtype=np.float64)
        n = len(c)
        if n == 0:
            return np.zeros((0, 2), dtype=np.float64)
        log_p = np.log(np.maximum(c, 1e-12))
        log_ret = np.zeros(n, dtype=np.float64)
        if n > 1:
            log_ret[1:] = np.diff(log_p)

        roll_vol = np.zeros(n, dtype=np.float64)
        for t in range(n):
            start = max(0, t - 11)
            win = log_ret[start : t + 1]
            roll_vol[t] = float(np.std(win, ddof=0)) if len(win) >= 2 else abs(float(log_ret[t]))
        return np.column_stack([log_ret, roll_vol])

    def _fit_scaler(self, x_raw: np.ndarray) -> np.ndarray:
        n_rows, n_cols = x_raw.shape
        clip_lo = np.empty(n_cols, dtype=np.float64)
        clip_hi = np.empty(n_cols, dtype=np.float64)
        mean = np.empty(n_cols, dtype=np.float64)
        std = np.empty(n_cols, dtype=np.float64)
        x_clipped = np.empty_like(x_raw, dtype=np.float64)

        for j in range(n_cols):
            col = x_raw[:, j]
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med)))
            rob_sig = max(1.4826 * mad, float(np.std(col)) * 0.20, 1e-8)
            lo = med - self.mad_clip_k * rob_sig
            hi = med + self.mad_clip_k * rob_sig
            clip_lo[j] = lo
            clip_hi[j] = hi
            c_col = np.clip(col, lo, hi)
            x_clipped[:, j] = c_col
            mean[j] = float(np.mean(c_col))
            std[j] = max(float(np.std(c_col)), 1e-6)

        self._clip_lo = clip_lo
        self._clip_hi = clip_hi
        self._feat_mean = mean
        self._feat_std = std
        _ = n_rows
        return (x_clipped - mean) / std

    def _transform_causal(self, x_raw: np.ndarray) -> np.ndarray:
        if (
            self._clip_lo is None
            or self._clip_hi is None
            or self._feat_mean is None
            or self._feat_std is None
        ):
            raise RuntimeError("StickyCausalHMM scaler is not fitted.")
        clipped = np.clip(x_raw, self._clip_lo, self._clip_hi)
        return (clipped - self._feat_mean) / self._feat_std

    @staticmethod
    def _diag_gaussian_loglik(z: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
        """Compute (T, K) log emission probabilities under diagonal Gaussians."""
        # z: (T, D), means: (K, D), covars: (K, D)
        safe_var = np.maximum(covars, 1e-6)
        diff = z[:, None, :] - means[None, :, :]  # (T, K, D)
        log_det = np.sum(np.log(2.0 * math.pi * safe_var), axis=1)  # (K,)
        quad = np.sum((diff * diff) / safe_var[None, :, :], axis=2)  # (T, K)
        return -0.5 * (log_det[None, :] + quad)

    def fit_features(self, x_train: np.ndarray) -> StickyCausalHMM:
        """Fit Sticky MAP-EM parameters offline on training feature matrix (T, D)."""
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        t_len, n_dim = arr.shape
        if t_len < 12:
            self._clip_lo = np.full(n_dim, -10.0)
            self._clip_hi = np.full(n_dim, 10.0)
            self._feat_mean = np.zeros(n_dim)
            self._feat_std = np.ones(n_dim)
            self.means_ = np.zeros((3, n_dim), dtype=np.float64)
            self.means_[:, 0] = np.array([-0.8, 0.0, 0.8])
            self.covars_ = np.full((3, n_dim), max(0.5, self.min_covar), dtype=np.float64)
            self._is_fitted = True
            return self

        z = self._fit_scaler(arr)

        # Quantile-seeded initialization on standardized primary return axis z[:, 0]
        r0 = z[:, 0]
        q33, q67 = float(np.quantile(r0, 0.30)), float(np.quantile(r0, 0.70))
        masks = [r0 <= q33, (r0 > q33) & (r0 < q67), r0 >= q67]
        means = np.zeros((3, n_dim), dtype=np.float64)
        covars = np.full((3, n_dim), max(0.35, self.min_covar), dtype=np.float64)
        default_centers = (-0.85, 0.0, 0.85)
        for k in range(3):
            if int(np.sum(masks[k])) >= 3:
                means[k] = np.mean(z[masks[k]], axis=0)
                covars[k] = np.maximum(np.var(z[masks[k]], axis=0), self.min_covar)
            else:
                means[k, 0] = default_centers[k]

        startprob = np.full(3, 1.0 / 3.0, dtype=np.float64)
        prior_trans = np.ones((3, 3), dtype=np.float64) + self.sticky_kappa * np.eye(3)
        transmat = prior_trans / np.sum(prior_trans, axis=1, keepdims=True)

        # Minimum pseudo-count weight preventing single-state starvation on small N
        min_state_weight = max(2.5, 0.04 * t_len)
        anchor_centers = np.zeros((3, n_dim), dtype=np.float64)
        anchor_centers[:, 0] = np.array([-0.85, 0.0, 0.85])

        prev_ll = -np.inf
        for _ in range(self.n_iter):
            log_lik = self._diag_gaussian_loglik(z, means, covars)
            log_start = np.log(np.clip(startprob, 1e-30, 1.0))
            log_trans = np.log(np.clip(transmat, 1e-30, 1.0))

            # Forward pass (offline training E-step only)
            log_alpha = np.empty((t_len, 3), dtype=np.float64)
            log_alpha[0] = log_start + log_lik[0]
            for t in range(1, t_len):
                log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0) + log_lik[t]
            total_ll = float(logsumexp(log_alpha[-1]))

            # Backward pass (used ONLY during offline parameter estimation, NEVER in filter_causal!)
            log_beta = np.zeros((t_len, 3), dtype=np.float64)
            for t in range(t_len - 2, -1, -1):
                log_beta[t] = logsumexp(
                    log_trans + log_lik[t + 1][None, :] + log_beta[t + 1][None, :],
                    axis=1,
                )

            log_gamma = log_alpha + log_beta
            log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            # Expected transitions xi_sum
            xi_sum = np.zeros((3, 3), dtype=np.float64)
            for t in range(t_len - 1):
                log_xi_t = (
                    log_alpha[t][:, None]
                    + log_trans
                    + log_lik[t + 1][None, :]
                    + log_beta[t + 1][None, :]
                )
                log_xi_t -= logsumexp(log_xi_t)
                xi_sum += np.exp(log_xi_t)

            # Sticky MAP M-step
            startprob = (gamma[0] + 0.5) / float(np.sum(gamma[0] + 0.5))
            trans_num = xi_sum + prior_trans
            transmat = trans_num / np.sum(trans_num, axis=1, keepdims=True)

            weights = np.sum(gamma, axis=0)  # (3,)
            for k in range(3):
                wk = float(weights[k])
                # Prior shrinkage keeps low-occupancy states from collapsing onto a single outlier
                prior_w = max(1.5, min_state_weight - wk) if wk < min_state_weight else 1.5
                denom = wk + prior_w
                means[k] = (np.sum(gamma[:, k : k + 1] * z, axis=0) + prior_w * anchor_centers[k]) / denom
                diff_k = z - means[k][None, :]
                var_num = np.sum(gamma[:, k : k + 1] * (diff_k * diff_k), axis=0) + prior_w * 0.50
                covars[k] = np.maximum(var_num / denom, self.min_covar)

            if abs(total_ll - prev_ll) < 1e-5:
                break
            prev_ll = total_ll

        # Canonical state ordering: DOWN (0) < RANGE (1) < UP (2) by mean return axis 0
        order = np.argsort(means[:, 0])
        means = means[order].copy()
        covars = covars[order].copy()
        startprob = startprob[order].copy()
        transmat = transmat[np.ix_(order, order)].copy()

        # Guarantee strict ordering μ_DOWN < μ_RANGE < μ_UP even on degenerate flat inputs
        if means[1, 0] <= means[0, 0]:
            means[0, 0] = means[1, 0] - 1e-3
        if means[2, 0] <= means[1, 0]:
            means[2, 0] = means[1, 0] + 1e-3

        self.startprob_ = startprob
        self.transmat_ = transmat
        self.means_ = means
        self.covars_ = covars
        self._is_fitted = True
        return self

    def fit(self, closes_or_features: Sequence[float] | np.ndarray) -> StickyCausalHMM:
        """Fit StickyCausalHMM from either 1D close prices or a 2D feature matrix."""
        arr = np.asarray(closes_or_features, dtype=np.float64)
        if arr.ndim == 1:
            feats = self.extract_causal_close_features(arr)
            return self.fit_features(feats)
        return self.fit_features(arr)

    def filter_causal_features(self, x_features: np.ndarray) -> np.ndarray:
        """Strictly forward-only filtering P(S_t | O_{1:t}) in log-space (zero backward pass)."""
        if not self._is_fitted:
            raise RuntimeError("StickyCausalHMM is not fitted.")
        arr = np.asarray(x_features, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        t_len = len(arr)
        if t_len == 0:
            return np.zeros((0, 3), dtype=np.float64)

        z = self._transform_causal(arr)
        log_lik = self._diag_gaussian_loglik(z, self.means_, self.covars_)
        log_start = np.log(np.clip(self.startprob_, 1e-300, 1.0))
        log_trans = np.log(np.clip(self.transmat_, 1e-300, 1.0))

        post = np.empty((t_len, 3), dtype=np.float64)
        log_alpha = log_start + log_lik[0]
        log_alpha -= logsumexp(log_alpha)
        post[0] = np.exp(log_alpha)

        for t in range(1, t_len):
            log_pred = logsumexp(log_alpha[:, None] + log_trans, axis=0)
            log_alpha = log_pred + log_lik[t]
            log_alpha -= logsumexp(log_alpha)
            post[t] = np.exp(log_alpha)
        return post

    def filter_causal_series(self, closes: Sequence[float] | np.ndarray) -> np.ndarray:
        """Filter 1D close price series causally: post[t] depends strictly on closes[:t+1]."""
        feats = self.extract_causal_close_features(closes)
        if not self._is_fitted:
            self.fit_features(feats)
        return self.filter_causal_features(feats)

    def latest_state(self, closes: Sequence[float] | np.ndarray) -> CausalRegimeOutput:
        """Return CausalRegimeOutput at the final bar of closes."""
        post = self.filter_causal_series(closes)
        if len(post) == 0:
            return CausalRegimeOutput(
                p_down=1.0 / 3.0,
                p_range=1.0 / 3.0,
                p_up=1.0 / 3.0,
                dominant_regime="RANGE",
                regime_entropy=1.0,
                p_transition_next=0.15,
                delta_p_max=0.0,
            )
        p_down, p_range, p_up = (
            float(post[-1, 0]),
            float(post[-1, 1]),
            float(post[-1, 2]),
        )
        labels: tuple[Literal["DOWN", "RANGE", "UP"], ...] = ("DOWN", "RANGE", "UP")
        dom_idx = int(np.argmax(post[-1]))
        dom_reg = labels[dom_idx]
        ent = -sum(p * math.log(max(p, 1e-12)) for p in (p_down, p_range, p_up)) / math.log(3.0)
        next_probs = post[-1] @ self.transmat_
        p_trans_next = float(np.clip(1.0 - float(next_probs[dom_idx]), 0.0, 1.0))
        delta_p = (
            float(np.max(np.abs(post[-1] - post[-2])))
            if len(post) >= 2
            else 0.0
        )
        return CausalRegimeOutput(
            p_down=round(p_down, 6),
            p_range=round(p_range, 6),
            p_up=round(p_up, 6),
            dominant_regime=dom_reg,
            regime_entropy=round(float(np.clip(ent, 0.0, 1.0)), 6),
            p_transition_next=round(p_trans_next, 6),
            delta_p_max=round(delta_p, 6),
        )


__all__ = ["CausalRegimeOutput", "StickyCausalHMM"]
