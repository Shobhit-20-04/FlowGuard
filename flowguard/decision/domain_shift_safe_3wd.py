"""
FlowGuard Domain-Shift-Aware SAFE-3WD Decision Engine (DEF-05)
=============================================================

Extends SAFE-3WD with label-free per-flow shift scores without altering the
original SafeThreeWayDecisionEngine baseline.

Decision rule combines:
- Propagated risk mean & uncertainty (interval / k_sigma * sigma_R)
- Normalized label-free shift score s_i from UnsupervisedShiftDetector
- Capacity-constrained calibration strictly on source calibration data
"""

from typing import Optional, Union
import numpy as np
import pandas as pd

from flowguard.decision.safe_3wd import ThreeWayDecisionResult
from flowguard.uncertainty.propagator import RiskProfile


class DomainShiftAwareSafe3WD:
    """
    Domain-Shift-Aware Selective Three-Way Decision Policy.
    Defers flows to INVESTIGATE when either:
      - Uncertainty-adjusted risk overlaps [tau_safe, tau_attack], OR
      - Risk variance exceeds max_acceptable_variance, OR
      - Label-free shift score exceeds shift_threshold (unless suppressed by capacity).
    """

    def __init__(
        self,
        tau_safe: float = 0.20,
        tau_attack: float = 0.80,
        max_acceptable_variance: float = 0.20,
        k_sigma: float = 1.0,
        shift_threshold: float = 4.0,
        shift_penalty_weight: float = 0.02,
    ):
        for name, val in [
            ("tau_safe", tau_safe),
            ("tau_attack", tau_attack),
            ("max_acceptable_variance", max_acceptable_variance),
            ("k_sigma", k_sigma),
            ("shift_threshold", shift_threshold),
            ("shift_penalty_weight", shift_penalty_weight),
        ]:
            if not np.isfinite(float(val)):
                raise ValueError(f"{name} must be finite, got {val!r}.")
        if not (0.0 < float(tau_safe) <= float(tau_attack) < 1.0):
            raise ValueError(
                f"Invalid thresholds: require 0 < tau_safe ({tau_safe}) <= tau_attack ({tau_attack}) < 1."
            )
        if float(max_acceptable_variance) < 0.0:
            raise ValueError(f"max_acceptable_variance must be >= 0, got {max_acceptable_variance}.")
        if float(k_sigma) < 0.0:
            raise ValueError(f"k_sigma must be >= 0, got {k_sigma}.")
        if float(shift_threshold) < 0.0:
            raise ValueError(f"shift_threshold must be >= 0, got {shift_threshold}.")
        if float(shift_penalty_weight) < 0.0:
            raise ValueError(f"shift_penalty_weight must be >= 0, got {shift_penalty_weight}.")

        self.tau_safe = float(tau_safe)
        self.tau_attack = float(tau_attack)
        self.max_acceptable_variance = float(max_acceptable_variance)
        self.k_sigma = float(k_sigma)
        self.shift_threshold = float(shift_threshold)
        self.shift_penalty_weight = float(shift_penalty_weight)

    def decide(
        self,
        risk_profile: RiskProfile,
        shift_scores: Optional[np.ndarray] = None,
    ) -> ThreeWayDecisionResult:
        r_mean = np.asarray(risk_profile.risk_mean, dtype=np.float64).ravel()
        r_var = np.asarray(risk_profile.risk_variance, dtype=np.float64).ravel()
        r_min = np.asarray(risk_profile.risk_min, dtype=np.float64).ravel()
        r_max = np.asarray(risk_profile.risk_max, dtype=np.float64).ravel()
        r_spread = np.asarray(risk_profile.risk_spread, dtype=np.float64).ravel()
        n = len(r_mean)

        if len(r_var) != n or len(r_min) != n or len(r_max) != n or len(r_spread) != n:
            raise ValueError("All RiskProfile arrays must have identical length.")

        if n == 0:
            return ThreeWayDecisionResult(
                decisions=np.empty(0, dtype=object),
                numeric_decisions=np.empty(0, dtype=np.int32),
                accepted_predictions=np.empty(0, dtype=np.int32),
                confidences=np.empty(0, dtype=np.float64),
                risk_min=r_min,
                risk_max=r_max,
                risk_mean=r_mean,
                risk_variance=r_var,
                risk_spread=r_spread,
            )

        finite_var = r_var[np.isfinite(r_var)]
        if np.any(finite_var < -1e-12):
            raise ValueError(f"risk_variance cannot be negative (min={float(np.min(finite_var))}).")

        finite_mean = r_mean[np.isfinite(r_mean)]
        if np.any(finite_mean < -1e-6) or np.any(finite_mean > 1.0 + 1e-6):
            raise ValueError(
                f"risk_mean probabilities must lie in [0, 1], got [{float(np.min(finite_mean))}, {float(np.max(finite_mean))}]."
            )

        if shift_scores is None:
            s_arr = np.zeros(n, dtype=np.float64)
        else:
            s_arr = np.asarray(shift_scores, dtype=np.float64).ravel()
            if len(s_arr) != n:
                raise ValueError(
                    f"shift_scores length ({len(s_arr)}) does not match risk_profile length ({n})."
                )

        # Non-finite risk or shift values are never accepted as BENIGN or ATTACK; they route to INVESTIGATE
        valid_mask = np.isfinite(r_mean) & np.isfinite(r_var) & np.isfinite(s_arr)
        r_mean_safe = np.where(valid_mask, np.clip(r_mean, 0.0, 1.0), 0.5)
        r_var_safe = np.where(valid_mask, np.maximum(0.0, r_var), np.inf)
        s_arr_safe = np.where(np.isfinite(s_arr), np.maximum(0.0, s_arr), np.inf)

        sigma_r = np.sqrt(np.where(np.isfinite(r_var_safe), r_var_safe, 0.0))
        eff_sigma = sigma_r + self.shift_penalty_weight * np.where(np.isfinite(s_arr_safe), s_arr_safe, 0.0)
        var_ok = valid_mask & (r_var_safe <= self.max_acceptable_variance) & (s_arr_safe <= self.shift_threshold)

        benign_mask = (r_mean_safe + self.k_sigma * eff_sigma < self.tau_safe) & var_ok
        attack_mask = (r_mean_safe - self.k_sigma * eff_sigma > self.tau_attack) & var_ok & (~benign_mask)

        decisions = np.full(n, "INVESTIGATE", dtype=object)
        numeric_decisions = np.full(n, 2, dtype=np.int32)
        accepted_predictions = np.full(n, -1, dtype=np.int32)

        decisions[benign_mask] = "BENIGN"
        numeric_decisions[benign_mask] = 0
        accepted_predictions[benign_mask] = 0

        decisions[attack_mask] = "ATTACK"
        numeric_decisions[attack_mask] = 1
        accepted_predictions[attack_mask] = 1

        confidences = np.zeros(n, dtype=np.float64)
        confidences[benign_mask] = 1.0 - r_mean_safe[benign_mask]
        confidences[attack_mask] = r_mean_safe[attack_mask]

        return ThreeWayDecisionResult(
            decisions=decisions,
            numeric_decisions=numeric_decisions,
            accepted_predictions=accepted_predictions,
            confidences=confidences,
            risk_min=r_min,
            risk_max=r_max,
            risk_mean=r_mean,
            risk_variance=r_var,
            risk_spread=r_spread,
        )


class DomainShiftAwareCalibrator:
    """
    Calibrates DomainShiftAwareSafe3WD strictly on source calibration data
    under an optional investigation-capacity constraint.
    """

    def __init__(
        self,
        max_investigation_rate: float = 0.50,
        cost_fn: float = 10.0,
        cost_fp: float = 1.0,
        cost_inv: float = 0.15,
        grid_steps: int = 15,
    ):
        self.max_investigation_rate = float(max_investigation_rate)
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.cost_inv = float(cost_inv)
        self.grid_steps = int(grid_steps)

        self.is_fitted: bool = False
        self.constraint_satisfied_: bool = False
        self.optimal_params_: tuple = (0.20, 0.80, 0.20, 1.0, 4.0, 0.02)
        self.best_cost_: float = float("inf")

    def fit(
        self,
        calibration_risk_profile: RiskProfile,
        y_calibration: Union[pd.Series, np.ndarray],
        cal_shift_scores: Optional[np.ndarray] = None,
    ) -> "DomainShiftAwareCalibrator":
        y_cal = np.asarray(y_calibration, dtype=np.int32).ravel()
        n = len(y_cal)
        if n == 0 or n != len(calibration_risk_profile.risk_mean):
            raise ValueError("Invalid calibration inputs for DomainShiftAwareCalibrator.")

        r_mean = calibration_risk_profile.risk_mean
        r_var = calibration_risk_profile.risk_variance
        sigma_r = np.sqrt(np.maximum(0.0, r_var))
        s_arr = np.zeros(n) if cal_shift_scores is None else np.asarray(cal_shift_scores, dtype=np.float64)

        is_atk = (y_cal == 1)
        is_ben = (y_cal == 0)

        s_q95 = float(np.quantile(s_arr, 0.95)) if np.any(s_arr > 0) else 4.0
        s_q99 = float(np.quantile(s_arr, 0.99)) if np.any(s_arr > 0) else 6.0
        shift_thresh_grid = [s_q95, s_q99, 1e6]
        penalty_grid = [0.0, 0.02, 0.05]
        k_grid = [1.0, 0.5, 0.25, 0.0]
        var_grid = [0.05, 0.10, 0.20, 1.0]
        ts_grid = np.linspace(0.05, 0.50, self.grid_steps)
        ta_grid = np.linspace(0.50, 0.95, self.grid_steps)

        best_cost = float("inf")
        best_p = None
        min_inv = float("inf")
        fb_cost = float("inf")
        fb_p = None

        for s_th in shift_thresh_grid:
            s_ok = s_arr <= s_th
            for pen in penalty_grid:
                eff_sig = sigma_r + pen * s_arr
                for vt in var_grid:
                    v_ok = (r_var <= vt) & s_ok
                    for k_s in k_grid:
                        for ts in ts_grid:
                            ben_m = (r_mean + k_s * eff_sig < ts) & v_ok
                            for ta in ta_grid:
                                if ta < ts:
                                    continue
                                atk_m = (r_mean - k_s * eff_sig > ta) & v_ok & (~ben_m)
                                inv_m = ~(ben_m | atk_m)
                                fn = int(np.sum(is_atk & ben_m))
                                fp = int(np.sum(is_ben & atk_m))
                                inv = int(np.sum(inv_m))
                                inv_rate = inv / n
                                cost = (self.cost_fn * fn + self.cost_fp * fp + self.cost_inv * inv) / n
                                if inv_rate <= self.max_investigation_rate + 1e-12:
                                    if cost < best_cost:
                                        best_cost = cost
                                        best_p = (float(ts), float(ta), float(vt), float(k_s), float(s_th), float(pen))
                                elif inv_rate < min_inv or (np.isclose(inv_rate, min_inv) and cost < fb_cost):
                                    min_inv = inv_rate
                                    fb_cost = cost
                                    fb_p = (float(ts), float(ta), float(vt), float(k_s), float(s_th), float(pen))

        if best_p is not None:
            self.constraint_satisfied_ = True
            self.optimal_params_ = best_p
            self.best_cost_ = best_cost
        else:
            self.constraint_satisfied_ = False
            self.optimal_params_ = fb_p
            self.best_cost_ = fb_cost
        self.is_fitted = True
        return self

    def create_engine(self) -> DomainShiftAwareSafe3WD:
        if not self.is_fitted:
            raise RuntimeError("DomainShiftAwareCalibrator must be fitted first!")
        ts, ta, vt, k_s, s_th, pen = self.optimal_params_
        return DomainShiftAwareSafe3WD(
            tau_safe=ts, tau_attack=ta, max_acceptable_variance=vt,
            k_sigma=k_s, shift_threshold=s_th, shift_penalty_weight=pen,
        )
