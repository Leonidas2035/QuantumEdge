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


__all__ = ["StabilizedGJRGARCH", "VolatilityForecastV1"]
