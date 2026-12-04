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
        r_mean = risk_profile.risk_mean
        r_var = risk_profile.risk_variance
        sigma_r = np.sqrt(np.maximum(0.0, r_var))
        s_arr = np.zeros_like(r_mean) if shift_scores is None else np.asarray(shift_scores, dtype=np.float64)

        eff_sigma = sigma_r + self.shift_penalty_weight * s_arr
        var_ok = (r_var <= self.max_acceptable_variance) & (s_arr <= self.shift_threshold)

        benign_mask = (r_mean + self.k_sigma * eff_sigma < self.tau_safe) & var_ok
        attack_mask = (r_mean - self.k_sigma * eff_sigma > self.tau_attack) & var_ok & (~benign_mask)

        decisions = np.full(len(r_mean), "INVESTIGATE", dtype=object)
        numeric_decisions = np.full(len(r_mean), 2, dtype=np.int32)
        accepted_predictions = np.full(len(r_mean), -1, dtype=np.int32)

        decisions[benign_mask] = "BENIGN"
        numeric_decisions[benign_mask] = 0
        accepted_predictions[benign_mask] = 0

        decisions[attack_mask] = "ATTACK"
        numeric_decisions[attack_mask] = 1
        accepted_predictions[attack_mask] = 1

        confidences = np.zeros(len(r_mean), dtype=np.float64)
        confidences[benign_mask] = 1.0 - r_mean[benign_mask]
        confidences[attack_mask] = r_mean[attack_mask]

        return ThreeWayDecisionResult(
            decisions=decisions,
            numeric_decisions=numeric_decisions,
            accepted_predictions=accepted_predictions,
            confidences=confidences,
            risk_min=risk_profile.risk_min,
            risk_max=risk_profile.risk_max,
            risk_mean=r_mean,
            risk_variance=r_var,
            risk_spread=risk_profile.risk_spread,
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
