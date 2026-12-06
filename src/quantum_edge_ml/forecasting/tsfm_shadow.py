"""Isolated Shadow-Only TSFM Benchmark & Ensemble Disagreement Adapters (QE-08).

Zero execution authority:
- Defaults to CPU execution to protect RTX 4060 8 GB VRAM.
- Enforces CUDA VRAM guard (<= 7,372 MiB -> status='OOM_GUARD') whenever device='cuda'.
- Fails soft with status='UNAVAILABLE' when optional Chronos-2 / TimesFM-2.5 / Kronos
  packages are absent (no runtime pip installs or unrequested weight downloads).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib.util
import math
import subprocess
import time
from typing import Any, Literal

import numpy as np
import pandas as pd


MAX_SAFE_RTX4060_VRAM_MIB: int = 7_372


@dataclass(frozen=True, slots=True)
class TSFMShadowResult:
    """Standardized output contract from an isolated Shadow TSFM adapter."""

    model_name: str
    device: str
    status: Literal["OK", "UNAVAILABLE", "OOM_GUARD", "ERROR"]
    q10_ret_bps: float | None = None
    q50_ret_bps: float | None = None
    q90_ret_bps: float | None = None
    latency_ms: float = 0.0
    peak_vram_mib: float = 0.0
    error: str | None = None


def _default_vram_reader() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0
        vals = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
        return max(vals) if vals else 0
    except Exception:
        return 0


def check_cuda_vram_guard(
    max_vram_mib: int = MAX_SAFE_RTX4060_VRAM_MIB,
    *,
    vram_reader: Callable[[], int] | None = None,
) -> tuple[int, bool]:
    """Return (used_vram_mib, is_safe) against the RTX 4060 8GB ceiling."""
    reader = vram_reader or _default_vram_reader
    try:
        used_mib = int(reader())
    except Exception:
        used_mib = 0
    return used_mib, used_mib <= int(max_vram_mib)


def compute_ensemble_disagreement(
    lgbm_q50_bps: float,
    lgbm_iqr_bps: float,
    shadow_results: Sequence[TSFMShadowResult | Mapping[str, Any]],
) -> tuple[float, Literal["LOW", "MEDIUM", "HIGH"]]:
    """Compute bounded [0, 1] disagreement between baseline LGBM and valid shadow TSFMs."""
    valid_q50: list[float] = []
    for item in shadow_results or ():
        if isinstance(item, TSFMShadowResult):
            st, q50 = item.status, item.q50_ret_bps
        elif isinstance(item, Mapping):
            st, q50 = item.get("status"), item.get("q50_ret_bps")
        else:
            continue
        if st == "OK" and q50 is not None and math.isfinite(float(q50)):
            valid_q50.append(float(q50))

    if not valid_q50:
        return 0.0, "LOW"

    base_q50 = float(lgbm_q50_bps)
    scale = max(abs(float(lgbm_iqr_bps)), 15.0)
    diffs = [abs(base_q50 - s_q50) / scale for s_q50 in valid_q50]
    sign_conflict = any(
        (base_q50 > 5.0 and s_q50 < -5.0) or (base_q50 < -5.0 and s_q50 > 5.0)
        for s_q50 in valid_q50
    )
    raw_score = max(diffs) * 0.6 + (0.45 if sign_conflict else 0.0)
    score = round(float(np.clip(raw_score, 0.0, 1.0)), 3)
    level: Literal["LOW", "MEDIUM", "HIGH"] = (
        "HIGH" if score >= 0.65 else ("MEDIUM" if score >= 0.30 else "LOW")
    )
    return score, level


def evaluate_tsfm_promotion_gate(
    baseline: Mapping[str, float],
    shadow: Mapping[str, float],
    *,
    min_crps_improvement_pct: float = 2.0,
) -> dict[str, Any]:
    """Enforce strict offline validation gate before any TSFM can leave shadow mode."""
    base_crps = float(baseline.get("crps_approx", float("inf")))
    sh_crps = float(shadow.get("crps_approx", float("inf")))
    base_brier = float(baseline.get("brier_score", float("inf")))
    sh_brier = float(shadow.get("brier_score", float("inf")))

    if not all(math.isfinite(v) for v in (base_crps, sh_crps, base_brier, sh_brier)):
        return {
            "promote": False,
            "crps_delta_pct": 0.0,
            "brier_delta": 0.0,
            "reason": "NON_FINITE_METRICS",
        }

    crps_improvement_pct = ((base_crps - sh_crps) / max(base_crps, 1e-9)) * 100.0
    brier_delta = sh_brier - base_brier

    if sh_crps >= base_crps or crps_improvement_pct < float(min_crps_improvement_pct):
        return {
            "promote": False,
            "crps_delta_pct": round(crps_improvement_pct, 3),
            "brier_delta": round(brier_delta, 6),
            "reason": (
                f"CRPS_NO_IMPROVEMENT(shadow={sh_crps:.4f}, baseline={base_crps:.4f}, "
                f"delta={crps_improvement_pct:+.2f}% < +{min_crps_improvement_pct:.1f}%)"
            ),
        }

    if sh_brier > base_brier:
        return {
            "promote": False,
            "crps_delta_pct": round(crps_improvement_pct, 3),
            "brier_delta": round(brier_delta, 6),
            "reason": f"BRIER_DEGRADED(shadow={sh_brier:.4f} > baseline={base_brier:.4f})",
        }

    return {
        "promote": True,
        "crps_delta_pct": round(crps_improvement_pct, 3),
        "brier_delta": round(brier_delta, 6),
        "reason": "PROMOTION_GATE_PASSED",
    }


class _BaseLazyTSFMAdapter:
    """Shared lazy adapter enforcing CPU default, CUDA VRAM guard, and missing-pkg fail-soft."""

    model_name: str = "base"
    repo_id: str = ""
    license_id: str = ""
    required_module: str = ""

    def __init__(
        self,
        *,
        device: str = "cpu",
        max_vram_mib: int = MAX_SAFE_RTX4060_VRAM_MIB,
        vram_reader: Callable[[], int] | None = None,
        predict_override: Callable[[pd.DataFrame, int], tuple[float, float, float]] | None = None,
    ) -> None:
        self.device = str(device or "cpu")
        self.max_vram_mib = int(max_vram_mib)
        self._vram_reader = vram_reader
        self._predict_override = predict_override
        self._pipe: Any = None

    def is_package_available(self) -> bool:
        if self._predict_override is not None:
            return True
        if not self.required_module:
            return False
        return importlib.util.find_spec(self.required_module) is not None

    def _run_native_inference(
        self, ohlcv_df: pd.DataFrame, horizon_steps: int
    ) -> tuple[float, float, float]:
        raise NotImplementedError("Subclasses must implement native inference when installed.")

    def predict_quantiles_bps(
        self,
        ohlcv_df: pd.DataFrame,
        *,
        horizon_steps: int = 3,
    ) -> TSFMShadowResult:
        t0 = time.perf_counter()
        peak_vram = 0.0
        if self.device.lower().startswith("cuda"):
            used_mib, is_safe = check_cuda_vram_guard(
                self.max_vram_mib, vram_reader=self._vram_reader
            )
            peak_vram = float(used_mib)
            if not is_safe:
                return TSFMShadowResult(
                    model_name=self.model_name,
                    device=self.device,
                    status="OOM_GUARD",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    peak_vram_mib=peak_vram,
                    error=f"VRAM_GUARD_EXCEEDED({used_mib} MiB > {self.max_vram_mib} MiB)",
                )

        if self._predict_override is None and not self.is_package_available():
            return TSFMShadowResult(
                model_name=self.model_name,
                device=self.device,
                status="UNAVAILABLE",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                peak_vram_mib=peak_vram,
                error=f"Optional package '{self.required_module}' not installed in environment.",
            )

        if len(ohlcv_df) < 16 or "close" not in ohlcv_df.columns:
            return TSFMShadowResult(
                model_name=self.model_name,
                device=self.device,
                status="ERROR",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                peak_vram_mib=peak_vram,
                error="Insufficient OHLCV bars for shadow inference.",
            )

        try:
            if self._predict_override is not None:
                q10, q50, q90 = self._predict_override(ohlcv_df, int(horizon_steps))
            else:
                q10, q50, q90 = self._run_native_inference(ohlcv_df, int(horizon_steps))
            q_lo, q_mid, q_hi = sorted((float(q10), float(q50), float(q90)))
            if self.device.lower().startswith("cuda"):
                post_vram, _ = check_cuda_vram_guard(
                    self.max_vram_mib, vram_reader=self._vram_reader
                )
                peak_vram = max(peak_vram, float(post_vram))
            return TSFMShadowResult(
                model_name=self.model_name,
                device=self.device,
                status="OK",
                q10_ret_bps=round(q_lo, 2),
                q50_ret_bps=round(q_mid, 2),
                q90_ret_bps=round(q_hi, 2),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                peak_vram_mib=peak_vram,
            )
        except Exception as exc:
            return TSFMShadowResult(
                model_name=self.model_name,
                device=self.device,
                status="ERROR",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                peak_vram_mib=peak_vram,
                error=str(exc),
            )


class Chronos2ShadowAdapter(_BaseLazyTSFMAdapter):
    """Amazon Chronos-2 shadow adapter (Apache-2.0, CPU default)."""

    model_name = "chronos-2"
    repo_id = "amazon/chronos-2"
    license_id = "Apache-2.0"
    required_module = "chronos"

    def _run_native_inference(
        self, ohlcv_df: pd.DataFrame, horizon_steps: int
    ) -> tuple[float, float, float]:
        from chronos import Chronos2Pipeline  # type: ignore[import-not-found]

        if self._pipe is None:
            self._pipe = Chronos2Pipeline.from_pretrained(self.repo_id, device_map=self.device)
        last_p = float(ohlcv_df["close"].iloc[-1])
        df = pd.DataFrame(
            {
                "item_id": "asset",
                "timestamp": pd.date_range("2026-01-01", periods=len(ohlcv_df), freq="15min"),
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
        return (
            (float(pred["0.1"].iloc[-1]) - last_p) / max(last_p, 1e-12) * 10_000.0,
            (float(pred["0.5"].iloc[-1]) - last_p) / max(last_p, 1e-12) * 10_000.0,
            (float(pred["0.9"].iloc[-1]) - last_p) / max(last_p, 1e-12) * 10_000.0,
        )


class TimesFM25ShadowAdapter(_BaseLazyTSFMAdapter):
    """Google TimesFM 2.5 (200M PyTorch) shadow adapter (Apache-2.0, CPU default)."""

    model_name = "timesfm-2.5-200m"
    repo_id = "google/timesfm-2.5-200m-pytorch"
    license_id = "Apache-2.0"
    required_module = "timesfm"

    def _run_native_inference(
        self, ohlcv_df: pd.DataFrame, horizon_steps: int
    ) -> tuple[float, float, float]:
        import timesfm  # type: ignore[import-not-found]

        if self._pipe is None:
            self._pipe = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.repo_id)
        last_p = float(ohlcv_df["close"].iloc[-1])
        arr = ohlcv_df["close"].values.astype(np.float64)[-512:]
        point_fc, quant_fc = self._pipe.forecast(horizon=horizon_steps, inputs=[arr])
        p50 = float(point_fc[0][-1])
        q_row = quant_fc[0][-1]
        p10 = float(q_row[1]) if len(q_row) > 2 else p50
        p90 = float(q_row[-1]) if len(q_row) > 2 else p50
        return (
            (p10 - last_p) / max(last_p, 1e-12) * 10_000.0,
            (p50 - last_p) / max(last_p, 1e-12) * 10_000.0,
            (p90 - last_p) / max(last_p, 1e-12) * 10_000.0,
        )


class KronosSmallShadowAdapter(_BaseLazyTSFMAdapter):
    """NeoQuasar Kronos-small K-line foundation model adapter (MIT, CPU default)."""

    model_name = "kronos-small"
    repo_id = "NeoQuasar/Kronos-small"
    license_id = "MIT"
    required_module = "model"

    def _run_native_inference(
        self, ohlcv_df: pd.DataFrame, horizon_steps: int
    ) -> tuple[float, float, float]:
        from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore[import-not-found]

        if self._pipe is None:
            tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
            mdl = Kronos.from_pretrained(self.repo_id)
            self._pipe = KronosPredictor(mdl, tok, device=self.device)
        last_p = float(ohlcv_df["close"].iloc[-1])
        x_ts = pd.Series(pd.date_range("2026-01-01", periods=len(ohlcv_df), freq="15min"))
        y_ts = pd.Series(
            pd.date_range(
                x_ts.iloc[-1] + pd.Timedelta(minutes=15),
                periods=horizon_steps,
                freq="15min",
            )
        )
        pred = self._pipe.predict(
            df=ohlcv_df[["open", "high", "low", "close", "volume"]],
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=horizon_steps,
        )
        p50 = float(pred["close"].iloc[-1])
        spread = float(np.std(ohlcv_df["close"].pct_change().dropna().values[-20:])) * math.sqrt(horizon_steps) * 10_000.0
        q50_bps = (p50 - last_p) / max(last_p, 1e-12) * 10_000.0
        return q50_bps - 1.28 * max(spread, 10.0), q50_bps, q50_bps + 1.28 * max(spread, 10.0)


class TSFMShadowManager:
    """Orchestrates shadow-only TSFM adapters + ensemble disagreement scoring."""

    def __init__(
        self,
        adapters: Sequence[_BaseLazyTSFMAdapter] | None = None,
        *,
        device: str = "cpu",
        max_vram_mib: int = MAX_SAFE_RTX4060_VRAM_MIB,
    ) -> None:
        self.adapters: list[_BaseLazyTSFMAdapter] = (
            list(adapters)
            if adapters is not None
            else [
                Chronos2ShadowAdapter(device=device, max_vram_mib=max_vram_mib),
                TimesFM25ShadowAdapter(device=device, max_vram_mib=max_vram_mib),
                KronosSmallShadowAdapter(device=device, max_vram_mib=max_vram_mib),
            ]
        )

    def evaluate_symbol(
        self,
        ohlcv_df: pd.DataFrame,
        *,
        lgbm_q50_bps: float,
        lgbm_iqr_bps: float,
        horizon_steps: int = 3,
    ) -> dict[str, Any]:
        results = [
            adapter.predict_quantiles_bps(ohlcv_df, horizon_steps=horizon_steps)
            for adapter in self.adapters
        ]
        score, level = compute_ensemble_disagreement(
            lgbm_q50_bps, lgbm_iqr_bps, results
        )
        return {
            "shadow_results": results,
            "disagreement_score": score,
            "disagreement_level": level,
        }


__all__ = [
    "Chronos2ShadowAdapter",
    "KronosSmallShadowAdapter",
    "MAX_SAFE_RTX4060_VRAM_MIB",
    "TSFMShadowManager",
    "TSFMShadowResult",
    "TimesFM25ShadowAdapter",
    "check_cuda_vram_guard",
    "compute_ensemble_disagreement",
    "evaluate_tsfm_promotion_gate",
]
