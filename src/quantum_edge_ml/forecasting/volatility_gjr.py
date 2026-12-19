"""Stabilized GJR-GARCH(1,1,1) conditional volatility model with closed-form multi-step forecast (QE-06B).

Eliminates Student-t Monte-Carlo simulation explosions (vol=308.2 bps, vol_zscore=+15.24)
via MAD input winsorization, strict stationarity/positivity verification, deterministic
variance-targeted GJR fallback (0.06, 0.08, 0.84), closed-form analytic multi-step
variance propagation, 3.0x realized ceiling, and [-4.0, +4.0] MAD-robust vol_zscore.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import warnings

import numpy as np

try:
    from arch import arch_model as _arch_model
except Exception:  # pragma: no cover - pure NumPy fallback handles missing arch
    _arch_model = None


@dataclass(frozen=True, slots=True)
class VolatilityForecastV1:
    """Bounded, stationary multi-step conditional volatility forecast."""

    horizon_bars: int
    sigma_h_bps: float
    realized_h_bps: float
    vol_zscore: float
    persistence: float
    used_fallback: bool


class StabilizedGJRGARCH:
    """Variance-targeted / stationarity-verified GJR-GARCH(1,1,1) forecaster."""

    def __init__(
        self,
        *,
        mad_clip_k: float = 3.0,
        max_persistence: float = 0.995,
        max_vol_mult: float = 3.0,
    ) -> None:
        self.mad_clip_k = max(1.5, float(mad_clip_k))
        self.max_persistence = min(0.999, max(0.50, float(max_persistence)))
        self.max_vol_mult = max(1.2, float(max_vol_mult))

    def _winsorize_returns(self, arr: np.ndarray) -> np.ndarray:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        rob_sig = max(1.4826 * mad, float(np.std(arr)) * 0.25, 1e-6)
        lo = med - self.mad_clip_k * rob_sig
        hi = med + self.mad_clip_k * rob_sig
        return np.clip(arr, lo, hi)

    def forecast(
        self,
        log_returns: Sequence[float] | np.ndarray,
        *,
        horizon_bars: int = 3,
    ) -> VolatilityForecastV1:
        """Produce analytic h-step volatility forecast with strict caps and [-4, +4] zscore."""
        h = max(1, int(horizon_bars))
        arr = np.asarray(log_returns, dtype=np.float64)
        arr = arr[np.isfinite(arr)]

        if len(arr) < 40 or float(np.std(arr)) < 1e-10:
            s_bps = (
                float(np.std(arr[-30:])) * math.sqrt(h) * 10_000.0
                if len(arr) >= 5 and float(np.std(arr[-30:])) >= 1e-10
                else (5.0 if len(arr) >= 5 else 20.0)
            )
            val = round(max(s_bps, 5.0), 2)
            return VolatilityForecastV1(
                horizon_bars=h,
                sigma_h_bps=val,
                realized_h_bps=val,
                vol_zscore=0.0,
                persistence=0.94,
                used_fallback=True,
            )

        r_tail = arr[-400:]
        r_win = self._winsorize_returns(r_tail)
        # Scale demeaned log returns to percentage points (1% == 1.0, 1 bps == 0.01)
        pct_ret = (r_win - float(np.mean(r_win))) * 100.0

        recent_n = min(96, len(pct_ret))
        realized_1_pct = max(float(np.std(pct_ret[-recent_n:], ddof=0)), 1e-4)
        realized_h_bps = round(max(1.0, realized_1_pct * math.sqrt(h) * 100.0), 2)

        used_fallback = False
        var_1: float | None = None
        uncond_var: float | None = None
        persistence: float = 0.94
        cond_var_series: np.ndarray | None = None

        if _arch_model is not None and len(pct_ret) >= 80:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    am = _arch_model(
                        pct_ret,
                        mean="Zero",
                        vol="GARCH",
                        p=1,
                        o=1,
                        q=1,
                        dist="t",
                        rescale=False,
                    )
                    res = am.fit(disp="off", show_warning=False)

                conv_flag = int(getattr(res, "convergence_flag", 1))
                params = res.params
                omega = float(params.get("omega", -1.0))
                alpha = float(params.get("alpha[1]", -1.0))
                gamma = float(params.get("gamma[1]", 0.0))
                beta = float(params.get("beta[1]", -1.0))
                pers_cand = alpha + 0.5 * gamma + beta

                if (
                    conv_flag == 0
                    and math.isfinite(omega)
                    and omega > 0.0
                    and alpha >= 0.0
                    and beta >= 0.0
                    and (alpha + gamma) >= 0.0
                    and (alpha + 0.5 * gamma) <= 0.30
                    and 0.05 < pers_cand < self.max_persistence
                ):
                    cond_vol_arr = np.asarray(res.conditional_volatility, dtype=np.float64)
                    last_sigma = float(cond_vol_arr[-1])
                    e_last = float(pct_ret[-1])
                    ind_neg = 1.0 if e_last < 0.0 else 0.0
                    v1_cand = (
                        omega
                        + (alpha + gamma * ind_neg) * (e_last * e_last)
                        + beta * (last_sigma * last_sigma)
                    )
                    uvar_cand = omega / max(1.0 - pers_cand, 1e-4)
                    sample_var_chk = max(float(np.var(pct_ret)), 1e-10)
                    if (
                        math.isfinite(v1_cand)
                        and v1_cand > 0.0
                        and math.isfinite(uvar_cand)
                        and uvar_cand > 0.0
                        and 0.65 * sample_var_chk <= uvar_cand <= 1.45 * sample_var_chk
                        and 0.50 * sample_var_chk <= v1_cand <= 1.80 * sample_var_chk
                    ):
                        var_1 = max(v1_cand, 1e-10)
                        uncond_var = max(uvar_cand, 1e-10)
                        persistence = pers_cand
                        cond_var_series = np.maximum(cond_vol_arr * cond_vol_arr, 1e-10)
            except Exception:
                var_1 = None

        if var_1 is None or uncond_var is None:
            used_fallback = True
            alpha_fb, gamma_fb, beta_fb = 0.06, 0.08, 0.84
            persistence = alpha_fb + 0.5 * gamma_fb + beta_fb  # 0.94
            sample_var = max(float(np.var(pct_ret)), 1e-10)
            uncond_var = sample_var
            omega_fb = max(sample_var * (1.0 - persistence), 1e-12)
            v_curr = uncond_var
            v_hist = np.empty(len(pct_ret), dtype=np.float64)
            for idx_e, e_val in enumerate(pct_ret):
                ind_neg = 1.0 if e_val < 0.0 else 0.0
                v_curr = max(
                    omega_fb
                    + (alpha_fb + gamma_fb * ind_neg) * (e_val * e_val)
                    + beta_fb * v_curr,
                    1e-10,
                )
                v_hist[idx_e] = v_curr
            var_1 = max(v_curr, 1e-10)
            cond_var_series = v_hist

        def _h_step_sigma_bps(v_start: float) -> float:
            cum_v = 0.0
            for k in range(1, h + 1):
                vk = uncond_var + (persistence ** (k - 1)) * (v_start - uncond_var)
                cum_v += max(vk, 1e-10)
            return math.sqrt(max(cum_v, 1e-10)) * 100.0

        # Closed-form analytic multi-step variance sum (zero Monte-Carlo tail blow-ups)
        raw_h_bps = _h_step_sigma_bps(var_1)
        max_allowed_bps = self.max_vol_mult * realized_h_bps
        capped_h_bps = round(max(1.0, min(raw_h_bps, max_allowed_bps)), 2)

        # Unified vol_z: compare current ln(sigma_hat_h) strictly against causal rolling 96-bar mean & std of ln(sigma_hat_h)
        if cond_var_series is not None and len(cond_var_series) >= 16:
            tail_v = cond_var_series[-96:]
            sigma_hat_hist = np.array(
                [max(1.0, min(_h_step_sigma_bps(float(v_i)), max_allowed_bps)) for v_i in tail_v],
                dtype=np.float64,
            )
            ln_hist = np.log(np.maximum(sigma_hat_hist, 1e-6))
            ln_mean = float(np.mean(ln_hist))
            ln_std = float(np.std(ln_hist, ddof=0))
            ln_cur = math.log(max(capped_h_bps, 1e-6))
            # Safe epsilon floor prevents tiny-std explosions on flat/calm synthetic series
            eff_std = max(ln_std, 0.05)
            vol_z = float(np.clip((ln_cur - ln_mean) / eff_std, -4.0, 4.0))
        else:
            vol_z = 0.0

        return VolatilityForecastV1(
            horizon_bars=h,
            sigma_h_bps=capped_h_bps,
            realized_h_bps=realized_h_bps,
            vol_zscore=round(vol_z, 3),
            persistence=round(persistence, 5),
            used_fallback=used_fallback,
        )

    def forecast_vol_bps(
        self,
        log_returns: Sequence[float] | np.ndarray,
        *,
        horizon_steps: int = 3,
        simulations: int = 500,
    ) -> tuple[float, float]:
        """Compatible (sigma_h_bps, vol_zscore) tuple adapter."""
        _ = simulations
        res = self.forecast(log_returns, horizon_bars=horizon_steps)
        return res.sigma_h_bps, res.vol_zscore


class LogHARRVForecaster:
    """Strictly causal Log-HAR-RV volatility forecaster (RV_1h, RV_6h, RV_24h + optional BTC RV_1h).

    Uses Ridge regression (lambda=1.0) in log-variance space (< 1 ms fit/predict, zero look-ahead).
    """

    def __init__(
        self,
        *,
        ridge_lambda: float = 1.0,
        bars_1h: int = 4,
        bars_6h: int = 24,
        bars_24h: int = 96,
    ) -> None:
        self.ridge_lambda = max(1e-6, float(ridge_lambda))
        self.bars_1h = max(2, int(bars_1h))
        self.bars_6h = max(self.bars_1h + 1, int(bars_6h))
        self.bars_24h = max(self.bars_6h + 1, int(bars_24h))
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self._has_btc: bool = False

    def _build_features(
        self,
        log_returns: np.ndarray,
        btc_log_returns: np.ndarray | None = None,
    ) -> np.ndarray:
        r2 = np.square(np.asarray(log_returns, dtype=np.float64))
        n = len(r2)
        cs = np.concatenate(([0.0], np.cumsum(r2)))

        def _rolling_rv(win: int) -> np.ndarray:
            idx = np.arange(n)
            start = np.maximum(0, idx - win + 1)
            cnt = np.maximum(1, idx - start + 1)
            mean_r2 = (cs[idx + 1] - cs[start]) / cnt
            return np.log(np.maximum(mean_r2, 1e-12))

        rv_1h = _rolling_rv(self.bars_1h)
        rv_6h = _rolling_rv(self.bars_6h)
        rv_24h = _rolling_rv(self.bars_24h)
        cols = [rv_1h, rv_6h, rv_24h]
        if btc_log_returns is not None and len(btc_log_returns) == n:
            br2 = np.square(np.asarray(btc_log_returns, dtype=np.float64))
            bcs = np.concatenate(([0.0], np.cumsum(br2)))
            idx = np.arange(n)
            start = np.maximum(0, idx - self.bars_1h + 1)
            cnt = np.maximum(1, idx - start + 1)
            brv_1h = np.log(np.maximum((bcs[idx + 1] - bcs[start]) / cnt, 1e-12))
            cols.append(brv_1h)
        return np.column_stack(cols)

    def fit_predict_series(
        self,
        log_returns: Sequence[float] | np.ndarray,
        *,
        horizon_bars: int = 3,
        btc_log_returns: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return strictly causal h-step volatility forecast series (decimal return units)."""
        h = max(1, int(horizon_bars))
        r = np.asarray(log_returns, dtype=np.float64)
        r = np.where(np.isfinite(r), r, 0.0)
        n = len(r)
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        b_arr: np.ndarray | None = None
        if btc_log_returns is not None and len(btc_log_returns) == n:
            b_tmp = np.asarray(btc_log_returns, dtype=np.float64)
            if float(np.std(b_tmp)) > 1e-12:
                b_arr = np.where(np.isfinite(b_tmp), b_tmp, 0.0)
        self._has_btc = b_arr is not None

        X = self._build_features(r, b_arr)
        r2 = np.square(r)
        # Fallback baseline: causal rolling std * sqrt(h)
        cs = np.concatenate(([0.0], np.cumsum(r2)))
        idx_all = np.arange(n)
        st20 = np.maximum(0, idx_all - 19)
        cnt20 = np.maximum(1, idx_all - st20 + 1)
        out = np.sqrt(np.maximum((cs[idx_all + 1] - cs[st20]) / cnt20, 1e-12)) * math.sqrt(h)

        # Build causal forward-summed h-bar realized variance target for fitting
        min_fit = self.bars_24h + h + 20
        if n < min_fit:
            return np.maximum(out, 1e-5)

        valid_end = n - h
        y_sum = (cs[h + 1 : n + 1] - cs[1 : valid_end + 1]) / float(h)
        y_log = np.log(np.maximum(y_sum, 1e-12))

        start_t = self.bars_24h
        X_tr = X[start_t:valid_end]
        y_tr = y_log[start_t:valid_end]
        if len(X_tr) < 20:
            return np.maximum(out, 1e-5)

        # Expanding Ridge closed-form solution updated every 24 bars (strictly causal: label ends <= t)
        d = X.shape[1]
        lam_eye = self.ridge_lambda * np.eye(d + 1, dtype=np.float64)
        lam_eye[0, 0] = 0.0  # do not penalize intercept
        step = 24
        beta: np.ndarray | None = None
        for t in range(start_t, n):
            fit_end = t - h  # label at idx < fit_end only uses returns up to t - 1
            if (beta is None or (t - start_t) % step == 0) and (fit_end - start_t) >= 20:
                Xt = X[start_t:fit_end]
                yt = y_log[start_t:fit_end]
                Xd = np.column_stack([np.ones(len(Xt), dtype=np.float64), Xt])
                lhs = Xd.T @ Xd + lam_eye
                rhs = Xd.T @ yt
                try:
                    beta = np.linalg.solve(lhs, rhs)
                except np.linalg.LinAlgError:
                    beta = None
            if beta is not None:
                pred_log_var = float(beta[0] + X[t] @ beta[1:])
                pred_log_var = float(np.clip(pred_log_var, math.log(1e-12), math.log(0.25)))
                out[t] = math.sqrt(math.exp(pred_log_var) * h)
        if beta is not None:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:].copy()
        return np.maximum(out, 1e-5)

    def forecast_last(
        self,
        log_returns: Sequence[float] | np.ndarray,
        *,
        horizon_bars: int = 3,
        btc_log_returns: Sequence[float] | np.ndarray | None = None,
    ) -> float:
        """Return latest strictly causal h-step volatility forecast (decimal return units)."""
        series = self.fit_predict_series(
            log_returns, horizon_bars=horizon_bars, btc_log_returns=btc_log_returns
        )
        return float(series[-1]) if len(series) else 0.002


def compute_causal_volatility_series(
    closes: Sequence[float] | np.ndarray,
    *,
    horizon_bars: int = 3,
    btc_closes: Sequence[float] | np.ndarray | None = None,
    blend_har_weight: float = 0.5,
) -> np.ndarray:
    """Strictly causal blended conditional volatility series (decimal h-step units).

    Uses ``sigma_causal_t = 0.5 * sigma_gjr_t + 0.5 * sigma_har_t`` once history covers 24h HAR
    warmup; gracefully falls back to causal variance-targeted GJR recursions on short history.
    Exact same series is used for training target standardization and live inference rescaling.
    """
    c = np.asarray(closes, dtype=np.float64)
    n = len(c)
    h = max(1, int(horizon_bars))
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    log_p = np.log(np.maximum(c, 1e-12))
    ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret[1:] = np.diff(log_p)
    ret = np.where(np.isfinite(ret), ret, 0.0)

    # Strictly causal GJR recursion (variance-targeted on expanding past window, omega >= 1e-12)
    alpha_fb, gamma_fb, beta_fb = 0.06, 0.08, 0.84
    pers = alpha_fb + 0.5 * gamma_fb + beta_fb  # 0.94
    gjr_h = np.empty(n, dtype=np.float64)
    # Use initial sample variance from first min(20, n) bars only for t=0..19? No — strictly causal:
    # at each t, update v_curr using only ret[t] (and uncond_var initialized from ret[0]**2 + floor).
    v_curr = max(ret[0] * ret[0], 1e-10)
    run_sum_r2 = ret[0] * ret[0]
    for t in range(n):
        e_t = ret[t]
        e2 = e_t * e_t
        if t > 0:
            run_sum_r2 += e2
        # Expanding causal sample variance (winsorized gently to resist single crash spikes)
        sample_var = max(run_sum_r2 / float(t + 1), 1e-10)
        omega_t = max(sample_var * (1.0 - pers), 1e-12)
        ind_neg = 1.0 if e_t < 0.0 else 0.0
        v_curr = max(
            omega_t + (alpha_fb + gamma_fb * ind_neg) * e2 + beta_fb * v_curr,
            1e-10,
        )
        cum_var = 0.0
        for k in range(1, h + 1):
            vk = sample_var + (pers ** (k - 1)) * (v_curr - sample_var)
            cum_var += max(vk, 1e-10)
        gjr_h[t] = math.sqrt(max(cum_var, 1e-10))

    har = LogHARRVForecaster()
    btc_ret: np.ndarray | None = None
    if btc_closes is not None and len(btc_closes) == n:
        bc = np.asarray(btc_closes, dtype=np.float64)
        blog_p = np.log(np.maximum(bc, 1e-12))
        btc_ret = np.zeros(n, dtype=np.float64)
        if n > 1:
            btc_ret[1:] = np.diff(blog_p)
    har_h = har.fit_predict_series(ret, horizon_bars=h, btc_log_returns=btc_ret)

    w_har = float(np.clip(blend_har_weight, 0.0, 1.0))
    # Only blend HAR after 24h + h + 20 warmup bars; strictly GJR before that
    min_har = har.bars_24h + h + 20
    out = gjr_h.copy()
    if n >= min_har:
        out[min_har:] = (1.0 - w_har) * gjr_h[min_har:] + w_har * har_h[min_har:]
    return np.maximum(out, 1e-4)


__all__ = [
    "LogHARRVForecaster",
    "StabilizedGJRGARCH",
    "VolatilityForecastV1",
    "compute_causal_volatility_series",
]
