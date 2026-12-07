"""Adaptive ReasoningEffortRouter selecting thinking_level via recalibrated 5-factor live complexity (Wave 2)."""

from __future__ import annotations

from typing import Any, Mapping

from quantum_edge_core.contracts.optimization import ScreeningDecisionV1, ThinkingLevel
from quantum_edge_ml.model_router.backends.google_gemini import clamp_thinking_level


class ReasoningEffortRouter:
    """Routes Stage-2 thinking_level on frontier models using 100%-live 5-factor complexity + hysteresis."""

    WEIGHTS: dict[str, float] = {
        "regime_entropy": 0.20,
        "vol_anomaly": 0.20,
        "exposure_and_lock_debt": 0.25,
        "htf_vs_orderflow_conflict": 0.20,
        "spread_vs_atr_ratio": 0.15,
    }

    def __init__(self, model_id: str = "gemini-4-carbon", hysteresis: float = 0.05) -> None:
        self.model_id = model_id
        self.h = hysteresis
        self._last_level_by_sym: dict[str, ThinkingLevel] = {}

    @staticmethod
    def _extract_atr_15m_bps(ctx: Mapping[str, Any], forecast: Mapping[str, Any] | None) -> float:
        snap = ctx.get("market_snapshot") or {}
        micro = ctx.get("microstructure_and_liquidity") or {}
        comp_parts = ((micro.get("composite_signal") or {}).get("components")) or {}
        px = float(snap.get("last_price") or 0.0)
        atr_abs = float(comp_parts.get("atr") or 0.0)
        if px > 0.0 and atr_abs > 0.0:
            return max(10.0, atr_abs / px * 10_000.0)
        for src in (ctx, ctx.get("indicators") or {}, snap.get("indicators") or {}):
            if isinstance(src, Mapping) and src.get("atr_15m_bps") is not None:
                return max(10.0, float(src["atr_15m_bps"]))
        if forecast and forecast.get("cond_vol_bps") is not None:
            return max(10.0, float(forecast["cond_vol_bps"]))
        return 45.0

    @staticmethod
    def _compute_htf_vs_orderflow_conflict(ctx: Mapping[str, Any]) -> float:
        micro = ctx.get("microstructure_and_liquidity") or {}
        mf = micro.get("market_features") or ctx.get("market_features") or {}
        ind = ctx.get("indicators") or (ctx.get("market_snapshot") or {}).get("indicators") or {}

        htf_bias = 0.0
        if mf.get("di_4h") is not None or ind.get("di_4h") is not None:
            di_4h = float(mf.get("di_4h") if mf.get("di_4h") is not None else ind.get("di_4h"))
            htf_bias = max(-1.0, min(1.0, di_4h / 20.0))
        else:
            btc_reg = str(mf.get("btc_4h_regime") or ctx.get("btc_4h_regime") or "").strip().upper()
            if btc_reg == "UP":
                htf_bias = 0.8
            elif btc_reg == "DOWN":
                htf_bias = -0.8
            else:
                comp_score = float((micro.get("composite_signal") or {}).get("score") or 0.0)
                if abs(comp_score) > 1e-6:
                    htf_bias = max(-1.0, min(1.0, comp_score / 40.0))

        of_sec = micro.get("orderflow") or {}
        of_metrics = of_sec.get("metrics") or {}
        imb_raw = (
            of_metrics.get("imbalance_top10")
            if of_metrics.get("imbalance_top10") is not None
            else of_sec.get("imbalance")
        )
        cvd_raw = (
            of_metrics.get("cvd_ratio_60s")
            if of_metrics.get("cvd_ratio_60s") is not None
            else of_sec.get("cvd_ratio_60s")
        )
        imb_val = float(imb_raw) if imb_raw is not None else 0.0
        cvd_val = float(cvd_raw) if cvd_raw is not None else 0.0
        of_bias = imb_val if abs(imb_val) >= abs(cvd_val) else cvd_val

        prod = htf_bias * of_bias
        if prod < -0.05:
            return min(1.0, 0.65 + min(0.35, abs(prod)))
        if abs(htf_bias) < 0.15 or abs(of_bias) < 0.05:
            return 0.20
        return 0.05

    def compute_complexity(
        self,
        *,
        ctx: dict[str, Any],
        forecast: dict[str, Any] | None,
        vst_status: dict[str, Any],
        lock_snapshot: Any | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
    ) -> float:
        f_map = forecast or {}
        regime_entropy = float(f_map.get("regime_entropy", 0.5))
        vol_z = abs(float(f_map.get("vol_zscore", 0.0)))
        vol_anomaly = min(1.0, vol_z / 2.5)

        open_cnt = int(vst_status.get("open_positions_count") or 0)
        if open_cnt <= 0:
            pos_exp = 0.0
        elif open_cnt == 1:
            pos_exp = 0.25
        elif open_cnt == 2:
            pos_exp = 0.50
        else:
            pos_exp = 0.75
        has_underwater = any(
            isinstance(p, Mapping)
            and p.get("unrealized_pnl") is not None
            and float(p["unrealized_pnl"]) < 0.0
            for p in (vst_status.get("open_positions") or [])
        )
        if has_underwater:
            pos_exp = min(1.0, pos_exp + 0.20)

        eff_lock = lock_snapshot if lock_snapshot is not None else ctx.get("lock_snapshot")
        lock_debt_vst = float(vst_status.get("lock_debt_vst") or 0.0)
        if eff_lock is not None:
            raw_debt = (
                eff_lock.get("lock_debt_vst", 0.0)
                if isinstance(eff_lock, Mapping)
                else getattr(eff_lock, "lock_debt_vst", 0.0)
            )
            lock_debt_vst = max(lock_debt_vst, float(raw_debt or 0.0))

        eff_acc = account_risk_ctx if account_risk_ctx is not None else (ctx.get("account_risk_ctx") or {})
        cross_risk_pct = float(
            (eff_acc.get("cross_risk_pct") if isinstance(eff_acc, Mapping) else None)
            or vst_status.get("cross_risk_pct")
            or 0.0
        )
        lock_norm = min(1.0, max(0.0, lock_debt_vst) / 150.0)
        cr_norm = min(1.0, max(0.0, cross_risk_pct) / 20.0)
        exposure_and_lock_debt = min(
            1.0,
            max(pos_exp, lock_norm, cr_norm) + 0.25 * min(1.0, lock_norm + cr_norm),
        )

        htf_conflict = self._compute_htf_vs_orderflow_conflict(ctx)

        spread_bps = float((ctx.get("market_snapshot") or {}).get("spread_bps") or 0.0)
        atr_15m_bps = self._extract_atr_15m_bps(ctx, f_map)
        spread_vs_atr_ratio = min(
            1.0,
            max(0.0, (spread_bps / max(atr_15m_bps, 10.0)) - 0.15) / 0.45,
        )

        feats = {
            "regime_entropy": regime_entropy,
            "vol_anomaly": vol_anomaly,
            "exposure_and_lock_debt": exposure_and_lock_debt,
            "htf_vs_orderflow_conflict": htf_conflict,
            "spread_vs_atr_ratio": spread_vs_atr_ratio,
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
        lock_snapshot: Any | None = None,
        account_risk_ctx: Mapping[str, Any] | None = None,
    ) -> tuple[float, ThinkingLevel]:
        if stage == 1:
            return 0.0, ThinkingLevel.LOW
        d_val = self.compute_complexity(
            ctx=ctx,
            forecast=forecast,
            vst_status=vst_status,
            lock_snapshot=lock_snapshot,
            account_risk_ctx=account_risk_ctx,
        )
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
        pos_cnt = int(open_positions_count)
        if invalidation_breached and pos_cnt > 0:
            return True, "INVALIDATION_BREACH_ESCALATION"
        if force_macro_sync:
            return True, "SCHEDULED_MACRO_SYNC"

        act = getattr(screen, "stage1_action", screen.action)
        if act == "DRILL_DOWN":
            return True, "LOCAL_STAGE1_CANDIDATE"

        t_status = getattr(screen, "thesis_status", "CONFIRMED")
        if t_status in ("WEAKENED", "INVALIDATED") and pos_cnt > 0:
            return True, "LOCAL_POSITION_ALERT"

        if act == "MANAGE_OPEN_POSITION":
            if pos_cnt > 0:
                if has_underwater_position:
                    return True, "LOCAL_UNDERWATER_POSITION_ALERT"
                return True, "LOCAL_POSITION_ALERT"
            cand = str(getattr(screen, "candidate_symbol", None) or "").strip()
            if not cand:
                return False, "NO_OPEN_POSITION_TO_MANAGE"
            return True, "LOCAL_STAGE1_CANDIDATE"

        conf = float(getattr(screen, "confidence", 0.80))
        if has_underwater_position and pos_cnt > 0 and (scalp_hedge_mode or conf < 0.70):
            return True, "UNDERWATER_POSITION_ESCALATION"

        max_ev = self._extract_max_best_ev_bps(scenarios_by_symbol)
        ev_floor = (
            max(4.0, float(min_ev_escalate_bps))
            if scalp_hedge_mode
            else max(12.0, float(min_ev_escalate_bps))
        )
        if act == "HOLD" and conf < 0.65 and max_ev >= ev_floor:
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
