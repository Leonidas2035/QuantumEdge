"""Adaptive ReasoningEffortRouter selecting thinking_level via DecisionComplexityScore + hysteresis."""

from __future__ import annotations

from typing import Any, Mapping

from quantum_edge_core.contracts.optimization import ScreeningDecisionV1, ThinkingLevel
from quantum_edge_ml.model_router.backends.google_gemini import clamp_thinking_level


class ReasoningEffortRouter:
    """Routes Stage-2 thinking_level on the same frontier model using hysteresis-stabilized complexity."""

    WEIGHTS: dict[str, float] = {
        "signal_conflict": 0.25,
        "regime_entropy": 0.15,
        "vol_anomaly": 0.15,
        "exposure": 0.15,
        "liq_risk": 0.15,
        "forecast_disagreement": 0.15,
    }

    def __init__(self, model_id: str = "gemini-4-carbon", hysteresis: float = 0.05) -> None:
        self.model_id = model_id
        self.h = hysteresis
        self._last_level_by_sym: dict[str, ThinkingLevel] = {}

    def compute_complexity(
        self,
        *,
        ctx: dict[str, Any],
        forecast: dict[str, Any] | None,
        vst_status: dict[str, Any],
    ) -> float:
        micro = ctx.get("microstructure_and_liquidity") or {}
        comp_score = float((micro.get("composite_signal") or {}).get("score") or 0.0)
        of_imb = float((micro.get("orderflow") or {}).get("imbalance") or 0.0)
        signal_conflict = (
            1.0
            if (comp_score * of_imb < -5.0)
            else (0.4 if abs(comp_score) < 15.0 else 0.1)
        )

        regime_entropy = float((forecast or {}).get("regime_entropy", 0.5))
        vol_z = abs(float((forecast or {}).get("vol_zscore", 0.0)))
        vol_anomaly = min(1.0, vol_z / 3.0)

        open_cnt = int(vst_status.get("open_positions_count") or 0)
        if open_cnt <= 1:
            exposure = 0.0
        elif open_cnt == 2:
            exposure = 0.35
        else:
            exposure = 0.60

        spread_bps = float((ctx.get("market_snapshot") or {}).get("spread_bps") or 0.0)
        liq_risk = min(1.0, max(0.0, spread_bps - 25.0) / 35.0)

        f_map = forecast or {}
        disagreement = float(
            f_map.get(
                "tsfm_disagreement",
                f_map.get("forecast_disagreement", f_map.get("disagreement_score", 0.0)),
            ) or 0.0
        )

        feats = {
            "signal_conflict": signal_conflict,
            "regime_entropy": regime_entropy,
            "vol_anomaly": vol_anomaly,
            "exposure": exposure,
            "liq_risk": liq_risk,
            "forecast_disagreement": disagreement,
        }
        return round(
            sum(self.WEIGHTS[k] * max(0.0, min(1.0, feats[k])) for k in self.WEIGHTS),
            4,
        )

    def select_level_from_score(
        self,
        symbol: str,
        d_val: float,
        *,
        stage: int = 2,
    ) -> tuple[float, ThinkingLevel]:
        """Apply hysteresis thresholds (0.30 / 0.65 / 0.85 +/- h) and model caps to a score."""
        if stage == 1:
            return 0.0, ThinkingLevel.LOW
        sym = symbol.upper()
        score = round(float(max(0.0, min(1.0, d_val))), 4)
        prev = self._last_level_by_sym.get(sym, ThinkingLevel.MEDIUM)
        nxt = prev

        if prev == ThinkingLevel.LOW:
            if score >= 0.85 + self.h:
                nxt = ThinkingLevel.XHIGH
            elif score >= 0.65 + self.h:
                nxt = ThinkingLevel.HIGH
            elif score >= 0.30 + self.h:
                nxt = ThinkingLevel.MEDIUM
        elif prev == ThinkingLevel.MEDIUM:
            if score >= 0.85 + self.h:
                nxt = ThinkingLevel.XHIGH
            elif score >= 0.65 + self.h:
                nxt = ThinkingLevel.HIGH
            elif score < 0.30 - self.h:
                nxt = ThinkingLevel.LOW
        elif prev == ThinkingLevel.HIGH:
            if score >= 0.85 + self.h:
                nxt = ThinkingLevel.XHIGH
            elif score < 0.30 - self.h:
                nxt = ThinkingLevel.LOW
            elif score < 0.65 - self.h:
                nxt = ThinkingLevel.MEDIUM
        elif prev == ThinkingLevel.XHIGH:
            if score < 0.30 - self.h:
                nxt = ThinkingLevel.LOW
            elif score < 0.65 - self.h:
                nxt = ThinkingLevel.MEDIUM
            elif score < 0.85 - self.h:
                nxt = ThinkingLevel.HIGH

        nxt = clamp_thinking_level(self.model_id, nxt)
        self._last_level_by_sym[sym] = nxt
        return score, nxt

    def select_level(
        self,
        *,
        symbol: str,
        ctx: dict[str, Any],
        forecast: dict[str, Any] | None,
        vst_status: dict[str, Any],
        stage: int = 2,
    ) -> tuple[float, ThinkingLevel]:
        if stage == 1:
            return 0.0, ThinkingLevel.LOW
        d_val = self.compute_complexity(ctx=ctx, forecast=forecast, vst_status=vst_status)
        return self.select_level_from_score(symbol, d_val, stage=stage)

    @staticmethod
    def _extract_max_best_ev_bps(scenarios_by_symbol: Mapping[str, Any] | None) -> float:
        if not scenarios_by_symbol:
            return float("-inf")
        best = float("-inf")
        for item in scenarios_by_symbol.values():
            if item is None:
                continue
            if hasattr(item, "best_direction"):
                ev = float(item.best_direction().best_ev_bps)
            elif hasattr(item, "best_ev_bps"):
                ev = float(item.best_ev_bps)
            elif isinstance(item, Mapping):
                if "best_ev_bps" in item:
                    ev = float(item["best_ev_bps"])
                else:
                    le = item.get("long_eval") or {}
                    se = item.get("short_eval") or {}
                    ev = max(
                        float(le.get("best_ev_bps", float("-inf"))),
                        float(se.get("best_ev_bps", float("-inf"))),
                    )
            else:
                continue
            if ev > best:
                best = ev
        return best

    def should_escalate_to_cloud(
        self,
        *,
        screen: ScreeningDecisionV1,
        scenarios_by_symbol: Mapping[str, Any] | None = None,
        open_positions_count: int = 0,
        force_macro_sync: bool = False,
        min_ev_escalate_bps: float = 8.0,
        scalp_hedge_mode: bool = False,
        has_underwater_position: bool = False,
        invalidation_breached: bool = False,
    ) -> tuple[bool, str]:
        """Deterministically decide whether local Stage-1 escalates to cloud Stage-2."""
        if invalidation_breached and open_positions_count > 0:
            return True, "INVALIDATION_BREACH_ESCALATION"
        if force_macro_sync:
            return True, "SCHEDULED_MACRO_SYNC"

        act = getattr(screen, "stage1_action", screen.action)
        if act == "DRILL_DOWN":
            return True, "LOCAL_STAGE1_CANDIDATE"

        t_status = getattr(screen, "thesis_status", "CONFIRMED")
        if t_status in ("WEAKENED", "INVALIDATED") and int(open_positions_count) > 0:
            return True, "LOCAL_POSITION_ALERT"
        if act == "MANAGE_OPEN_POSITION":
            return (
                (True, "LOCAL_POSITION_ALERT")
                if int(open_positions_count) > 0
                else (True, "LOCAL_STAGE1_CANDIDATE")
            )

        max_ev = self._extract_max_best_ev_bps(scenarios_by_symbol)
        conf = float(getattr(screen, "confidence", 0.80))
        if act == "HOLD" and conf < 0.65 and max_ev >= max(12.0, min_ev_escalate_bps):
            return True, "LOW_CONF_HIGH_EV_ESCALATION"

        return False, "LOCAL_STAGE1_SUFFICIENT_HOLD"

    def select_tier2_model_and_effort(
        self,
        *,
        lock_debt_vst: float = 0.0,
        cross_risk_pct: float = 0.0,
        is_lock_management: bool = False,
        btc_impulse_conflict: bool = False,
        complexity_score: float = 0.0,
        deep_lock_threshold_vst: float = 150.0,
        default_model_id: str | None = None,
        escalation_model_id: str = "gemini-4-neon",
    ) -> tuple[str, ThinkingLevel, str]:
        """Select Tier-2 model & thinking level: Carbon Medium by default, Neon High on deep lock/conflict."""
        escalate = (
            float(lock_debt_vst) >= float(deep_lock_threshold_vst)
            or float(cross_risk_pct) >= 15.0
            or (bool(is_lock_management) and bool(btc_impulse_conflict))
            or float(complexity_score) >= 0.65
        )
        if escalate:
            esc_model = str(escalation_model_id or "gemini-4-neon")
            return (
                esc_model,
                clamp_thinking_level(esc_model, ThinkingLevel.HIGH),
                "ESCALATE_NEON_HIGH_DEEP_LOCK_OR_CONFLICT",
            )
        base_model = str(default_model_id or self.model_id or "gemini-4-carbon")
        return (
            base_model,
            clamp_thinking_level(base_model, ThinkingLevel.MEDIUM),
            "DEFAULT_CARBON_MEDIUM",
        )


__all__ = ["ReasoningEffortRouter"]
