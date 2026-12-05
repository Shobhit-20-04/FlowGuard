"""
FlowGuard DEF-06: Two-Stage Safety-Override & Capacity-Constrained SAFE-3WD
=========================================================================

Separates selective intrusion detection into two explicit stages:

Stage A (Safety Classification — capacity-independent):
    Evaluates whether each flow can be safely accepted as BENIGN (0),
    classified as ATTACK (1), or requires INVESTIGATE (2) based on
    propagated risk mean, input-reconstruction variance, and label-free
    domain-shift scores. Non-finite inputs always route to INVESTIGATE.

Stage B (Investigation Capacity Management — explicit OVERFLOW):
    When Stage A investigation demand exceeds operational capacity B in [0, 1],
    flows are prioritized by a defensible risk-ranking strategy up to
    floor(B * N) slots. Excess flows are explicitly assigned OVERFLOW (3)
    with accepted_prediction = -1. They are NEVER silently converted to BENIGN,
    and constraint_satisfied is reported as False whenever capacity is exceeded.

Optimization Formulation (empirical finite-grid search on source calibration):
    min_pi (C_FN * FN + C_FP * FP + C_INV * INV + C_OV * OVERFLOW) / N
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from flowguard.uncertainty.propagator import RiskProfile

VALID_PRIORITY_STRATEGIES = {
    "safety_hierarchy",
    "risk_mean",
    "uncertainty_first",
    "expected_fn_cost",
    "fifo",
}


@dataclass
class SafetyOverrideDecisionResult:
    """
    Encapsulates Stage A (safety) and Stage B (capacity-constrained) outputs.
    Numeric codes: 0=BENIGN, 1=ATTACK, 2=INVESTIGATE, 3=OVERFLOW.
    accepted_predictions: 0=BENIGN, 1=ATTACK, -1=INVESTIGATE or OVERFLOW.
    """

    decisions: np.ndarray
    numeric_decisions: np.ndarray
    accepted_predictions: np.ndarray
    confidences: np.ndarray
    stage_a_decisions: np.ndarray
    stage_a_numeric: np.ndarray
    risk_min: np.ndarray
    risk_max: np.ndarray
    risk_mean: np.ndarray
    risk_variance: np.ndarray
    risk_spread: np.ndarray
    shift_scores: np.ndarray
    available_capacity: float
    requested_investigation_rate: float
    actual_investigation_rate: float
    overflow_rate: float
    overflow_count: int
    constraint_satisfied: bool
    high_risk_retention_rate: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "decision": self.decisions,
                "numeric_decision": self.numeric_decisions,
                "accepted_prediction": self.accepted_predictions,
                "stage_a_decision": self.stage_a_decisions,
                "confidence": self.confidences,
                "risk_min": self.risk_min,
                "risk_max": self.risk_max,
                "risk_mean": self.risk_mean,
                "risk_variance": self.risk_variance,
                "risk_spread": self.risk_spread,
                "shift_score": self.shift_scores,
            }
        )

    def summary(self) -> Dict[str, Any]:
        n_total = len(self.decisions)
        n_benign = int(np.sum(self.numeric_decisions == 0))
        n_attack = int(np.sum(self.numeric_decisions == 1))
        n_inv = int(np.sum(self.numeric_decisions == 2))
        n_ov = int(np.sum(self.numeric_decisions == 3))
        return {
            "total_flows": n_total,
            "benign_count": n_benign,
            "attack_count": n_attack,
            "investigate_count": n_inv,
            "overflow_count": n_ov,
            "accepted_coverage": float((n_benign + n_attack) / max(1, n_total)),
            "requested_investigation_rate": float(self.requested_investigation_rate),
            "available_capacity": float(self.available_capacity),
            "actual_investigation_rate": float(self.actual_investigation_rate),
            "overflow_rate": float(self.overflow_rate),
            "constraint_satisfied": bool(self.constraint_satisfied),
            "high_risk_retention_rate": float(self.high_risk_retention_rate),
        }


class SafetyOverrideSafe3WD:
    """
    Two-Stage Safety-Override & Capacity-Constrained SAFE-3WD Engine (DEF-06).
    """

    def __init__(
        self,
        tau_safe: float = 0.20,
        tau_attack: float = 0.80,
        max_acceptable_variance: float = 0.20,
        k_sigma: float = 1.0,
        shift_threshold: float = 4.0,
        shift_penalty_weight: float = 0.02,
        capacity_budget: float = 1.0,
        priority_strategy: str = "safety_hierarchy",
        high_risk_threshold: float = 0.70,
    ):
        for name, val in [
            ("tau_safe", tau_safe),
            ("tau_attack", tau_attack),
            ("max_acceptable_variance", max_acceptable_variance),
            ("k_sigma", k_sigma),
            ("shift_threshold", shift_threshold),
            ("shift_penalty_weight", shift_penalty_weight),
            ("capacity_budget", capacity_budget),
            ("high_risk_threshold", high_risk_threshold),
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
        if not (0.0 <= float(capacity_budget) <= 1.0):
            raise ValueError(f"capacity_budget must be in [0, 1], got {capacity_budget}.")
        if not (0.0 < float(high_risk_threshold) < 1.0):
            raise ValueError(f"high_risk_threshold must be in (0, 1), got {high_risk_threshold}.")
        if priority_strategy not in VALID_PRIORITY_STRATEGIES:
            raise ValueError(
                f"Unknown priority_strategy {priority_strategy!r}. "
                f"Choose from {sorted(VALID_PRIORITY_STRATEGIES)}."
            )

        self.tau_safe = float(tau_safe)
        self.tau_attack = float(tau_attack)
        self.max_acceptable_variance = float(max_acceptable_variance)
        self.k_sigma = float(k_sigma)
        self.shift_threshold = float(shift_threshold)
        self.shift_penalty_weight = float(shift_penalty_weight)
        self.capacity_budget = float(capacity_budget)
        self.priority_strategy = str(priority_strategy)
        self.high_risk_threshold = float(high_risk_threshold)

    def _compute_priority_scores(
        self,
        cand_idx: np.ndarray,
        r_mean_safe: np.ndarray,
        sigma_r: np.ndarray,
        r_var_safe: np.ndarray,
        s_arr_safe: np.ndarray,
        valid_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Computes descending priority scores for Stage B investigation queue selection.
        Higher score = higher priority for receiving limited investigation slots.
        """
        rm = r_mean_safe[cand_idx]
        sr = sigma_r[cand_idx]
        rv = r_var_safe[cand_idx]
        sa = s_arr_safe[cand_idx]
        vm = valid_mask[cand_idx]

        if self.priority_strategy == "fifo":
            return -cand_idx.astype(np.float64)

        if self.priority_strategy == "risk_mean":
            return np.where(vm, rm, 1.0 + 1e-3)

        if self.priority_strategy == "uncertainty_first":
            return sr + 0.05 * np.minimum(sa, 20.0) + np.where(~vm, 100.0, 0.0)

        if self.priority_strategy == "expected_fn_cost":
            # Expected false negative exposure combining mean risk + upper uncertainty tail
            return np.where(vm, rm + 0.5 * sr, 2.0)

        # Default: "safety_hierarchy"
        # Tier 4: High-risk attack candidates (r_mean >= high_risk_threshold or non-finite risk)
        # Tier 3: Elevated suspicion (r_mean >= tau_safe)
        # Tier 2: High variance or high domain shift
        # Tier 1: Remaining investigation candidates
        tier = np.ones(len(cand_idx), dtype=np.float64)
        high_unc_shift = (rv > self.max_acceptable_variance) | (sa > self.shift_threshold) | (~vm)
        elevated = vm & (rm >= self.tau_safe)
        high_risk = (~vm) | (rm >= self.high_risk_threshold)

        tier = np.where(high_unc_shift, 2.0, tier)
        tier = np.where(elevated, 3.0, tier)
        tier = np.where(high_risk, 4.0, tier)

        tie_breaker = rm + 0.25 * sr + 0.02 * np.minimum(sa, 20.0)
        return tier * 100.0 + tie_breaker

    def decide(
        self,
        risk_profile: RiskProfile,
        shift_scores: Optional[np.ndarray] = None,
        capacity_budget: Optional[float] = None,
    ) -> SafetyOverrideDecisionResult:
        cap = self.capacity_budget if capacity_budget is None else float(capacity_budget)
        if not np.isfinite(cap) or not (0.0 <= cap <= 1.0):
            raise ValueError(f"capacity_budget must be finite and in [0, 1], got {cap!r}.")

        r_mean = np.asarray(risk_profile.risk_mean, dtype=np.float64).ravel()
        r_var = np.asarray(risk_profile.risk_variance, dtype=np.float64).ravel()
        r_min = np.asarray(risk_profile.risk_min, dtype=np.float64).ravel()
        r_max = np.asarray(risk_profile.risk_max, dtype=np.float64).ravel()
        r_spread = np.asarray(risk_profile.risk_spread, dtype=np.float64).ravel()
        n = len(r_mean)

        if len(r_var) != n or len(r_min) != n or len(r_max) != n or len(r_spread) != n:
            raise ValueError("All RiskProfile arrays must have identical length.")

        if n == 0:
            empty_s = np.empty(0, dtype=np.float64)
            empty_obj = np.empty(0, dtype=object)
            empty_i32 = np.empty(0, dtype=np.int32)
            return SafetyOverrideDecisionResult(
                decisions=empty_obj,
                numeric_decisions=empty_i32,
                accepted_predictions=empty_i32,
                confidences=empty_s,
                stage_a_decisions=empty_obj,
                stage_a_numeric=empty_i32,
                risk_min=r_min,
                risk_max=r_max,
                risk_mean=r_mean,
                risk_variance=r_var,
                risk_spread=r_spread,
                shift_scores=empty_s,
                available_capacity=cap,
                requested_investigation_rate=0.0,
                actual_investigation_rate=0.0,
                overflow_rate=0.0,
                overflow_count=0,
                constraint_satisfied=True,
                high_risk_retention_rate=1.0,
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

        # Stage A: Safety Classification (independent of investigation capacity)
        valid_mask = np.isfinite(r_mean) & np.isfinite(r_var) & np.isfinite(s_arr)
        r_mean_safe = np.where(valid_mask, np.clip(r_mean, 0.0, 1.0), 0.5)
        r_var_safe = np.where(valid_mask, np.maximum(0.0, r_var), np.inf)
        s_arr_safe = np.where(np.isfinite(s_arr), np.maximum(0.0, s_arr), np.inf)

        sigma_r = np.sqrt(np.where(np.isfinite(r_var_safe), r_var_safe, 0.0))
        eff_sigma = sigma_r + self.shift_penalty_weight * np.where(np.isfinite(s_arr_safe), s_arr_safe, 0.0)
        var_ok = valid_mask & (r_var_safe <= self.max_acceptable_variance) & (s_arr_safe <= self.shift_threshold)

        benign_mask = (r_mean_safe + self.k_sigma * eff_sigma < self.tau_safe) & var_ok
        attack_mask = (r_mean_safe - self.k_sigma * eff_sigma > self.tau_attack) & var_ok & (~benign_mask)
        inv_demand_mask = ~(benign_mask | attack_mask)

        stage_a_decisions = np.full(n, "INVESTIGATE", dtype=object)
        stage_a_numeric = np.full(n, 2, dtype=np.int32)
        stage_a_decisions[benign_mask] = "BENIGN"
        stage_a_numeric[benign_mask] = 0
        stage_a_decisions[attack_mask] = "ATTACK"
        stage_a_numeric[attack_mask] = 1

        # Stage B: Capacity Management & Explicit OVERFLOW
        decisions = stage_a_decisions.copy()
        numeric_decisions = stage_a_numeric.copy()
        accepted_predictions = np.full(n, -1, dtype=np.int32)
        accepted_predictions[benign_mask] = 0
        accepted_predictions[attack_mask] = 1

        cand_idx = np.flatnonzero(inv_demand_mask)
        n_demand = len(cand_idx)
        max_slots = int(np.floor(cap * n + 1e-12))

        high_risk_in_demand = cand_idx[(~valid_mask[cand_idx]) | (r_mean_safe[cand_idx] >= self.high_risk_threshold)]
        n_high_risk_demand = len(high_risk_in_demand)

        if n_demand <= max_slots:
            overflow_count = 0
            constraint_satisfied = True
            actual_inv_count = n_demand
            retained_high_risk = n_high_risk_demand
        else:
            constraint_satisfied = False
            overflow_count = n_demand - max_slots
            actual_inv_count = max_slots
            if max_slots == 0:
                overflow_idx = cand_idx
                kept_idx = np.empty(0, dtype=np.intp)
            else:
                scores = self._compute_priority_scores(
                    cand_idx, r_mean_safe, sigma_r, r_var_safe, s_arr_safe, valid_mask
                )
                # Stable descending sort so ties are deterministic
                order = np.argsort(-scores, kind="mergesort")
                kept_idx = cand_idx[order[:max_slots]]
                overflow_idx = cand_idx[order[max_slots:]]

            decisions[overflow_idx] = "OVERFLOW"
            numeric_decisions[overflow_idx] = 3
            # accepted_predictions stays -1 for OVERFLOW (never converted to BENIGN)
            if n_high_risk_demand > 0:
                kept_set = set(kept_idx.tolist())
                retained_high_risk = sum(1 for i in high_risk_in_demand if int(i) in kept_set)
            else:
                retained_high_risk = 0

        high_risk_retention = float(retained_high_risk / n_high_risk_demand) if n_high_risk_demand > 0 else 1.0

        confidences = np.zeros(n, dtype=np.float64)
        confidences[benign_mask] = 1.0 - r_mean_safe[benign_mask]
        confidences[attack_mask] = r_mean_safe[attack_mask]

        return SafetyOverrideDecisionResult(
            decisions=decisions,
            numeric_decisions=numeric_decisions,
            accepted_predictions=accepted_predictions,
            confidences=confidences,
            stage_a_decisions=stage_a_decisions,
            stage_a_numeric=stage_a_numeric,
            risk_min=r_min,
            risk_max=r_max,
            risk_mean=r_mean,
            risk_variance=r_var,
            risk_spread=r_spread,
            shift_scores=np.where(np.isfinite(s_arr), np.maximum(0.0, s_arr), np.inf),
            available_capacity=cap,
            requested_investigation_rate=float(n_demand / n),
            actual_investigation_rate=float(actual_inv_count / n),
            overflow_rate=float(overflow_count / n),
            overflow_count=int(overflow_count),
            constraint_satisfied=bool(constraint_satisfied),
            high_risk_retention_rate=high_risk_retention,
        )

    @staticmethod
    def evaluate_decisions(
        result: SafetyOverrideDecisionResult,
        y_true: Union[pd.Series, np.ndarray],
        cost_fn: float = 10.0,
        cost_fp: float = 1.0,
        cost_inv: float = 0.15,
        cost_ov: float = 2.0,
    ) -> Dict[str, Any]:
        """Evaluates Stage A/B selective decisions, full 4-state confusion accounting, and cost components."""
        y_t = np.asarray(y_true, dtype=np.int32).ravel()
        n = len(y_t)
        if n != len(result.numeric_decisions):
            raise ValueError("y_true length does not match SafetyOverrideDecisionResult length.")
        if n == 0:
            return {
                "requested_investigation_rate": 0.0,
                "available_capacity": result.available_capacity,
                "actual_investigation_rate": 0.0,
                "overflow_rate": 0.0,
                "direct_attack_recall": 0.0,
                "accepted_prediction_fnr": 0.0,
                "attack_fn_rate": 0.0,
                "attack_investigation_rate": 0.0,
                "attack_overflow_rate": 0.0,
                "benign_overflow_rate": 0.0,
                "attack_capture_rate": 0.0,
                "unresolved_attack_rate": 0.0,
                "false_positive_rate": 0.0,
                "accepted_coverage": 0.0,
                "selective_risk": 0.0,
                "cost_fn_component": 0.0,
                "cost_fp_component": 0.0,
                "cost_inv_component": 0.0,
                "cost_ov_component": 0.0,
                "operational_cost": 0.0,
                "demand_attack_investigation_retention": 1.0,
                "constraint_satisfied": True,
                "total_samples": 0,
                "total_attacks": 0,
                "total_benign": 0,
                "tp_attack_to_attack": 0,
                "fn_attack_to_benign": 0,
                "attack_to_investigate": 0,
                "attack_to_overflow": 0,
                "fp_benign_to_attack": 0,
                "tn_benign_to_benign": 0,
                "benign_to_investigate": 0,
                "benign_to_overflow": 0,
                "benign_count": 0,
                "attack_count": 0,
                "investigate_count": 0,
                "overflow_count": 0,
            }

        is_benign = result.numeric_decisions == 0
        is_attack = result.numeric_decisions == 1
        is_inv = result.numeric_decisions == 2
        is_ov = result.numeric_decisions == 3
        is_accepted = result.accepted_predictions != -1

        tp = int(np.sum((y_t == 1) & is_attack))
        fn = int(np.sum((y_t == 1) & is_benign))
        atk_inv = int(np.sum((y_t == 1) & is_inv))
        atk_ov = int(np.sum((y_t == 1) & is_ov))

        fp = int(np.sum((y_t == 0) & is_attack))
        tn = int(np.sum((y_t == 0) & is_benign))
        ben_inv = int(np.sum((y_t == 0) & is_inv))
        ben_ov = int(np.sum((y_t == 0) & is_ov))

        n_inv = int(np.sum(is_inv))
        n_ov = int(np.sum(is_ov))
        n_acc = int(np.sum(is_accepted))

        total_attacks = int(np.sum(y_t == 1))
        total_benign = int(np.sum(y_t == 0))

        direct_attack_recall = float(tp / total_attacks) if total_attacks > 0 else 0.0
        accepted_prediction_fnr = float(fn / total_attacks) if total_attacks > 0 else 0.0
        attack_investigation_rate = float(atk_inv / total_attacks) if total_attacks > 0 else 0.0
        attack_overflow_rate = float(atk_ov / total_attacks) if total_attacks > 0 else 0.0
        benign_overflow_rate = float(ben_ov / total_benign) if total_benign > 0 else 0.0
        attack_capture_rate = float((tp + atk_inv) / total_attacks) if total_attacks > 0 else 0.0
        unresolved_attack_rate = float((fn + atk_ov) / total_attacks) if total_attacks > 0 else 0.0
        fpr = float(fp / total_benign) if total_benign > 0 else 0.0
        accepted_coverage = float(n_acc / n)
        selective_risk = float((fn + fp) / n_acc) if n_acc > 0 else 0.0

        c_fn_comp = float(cost_fn * fn / n)
        c_fp_comp = float(cost_fp * fp / n)
        c_inv_comp = float(cost_inv * n_inv / n)
        c_ov_comp = float(cost_ov * n_ov / n)
        op_cost = c_fn_comp + c_fp_comp + c_inv_comp + c_ov_comp

        # True attacks in Stage-A INVESTIGATE demand that were retained in Stage-B INVESTIGATE
        atk_in_demand = int(np.sum((y_t == 1) & (result.stage_a_numeric == 2)))
        demand_atk_inv_retention = float(atk_inv / atk_in_demand) if atk_in_demand > 0 else 1.0

        return {
            "requested_investigation_rate": float(result.requested_investigation_rate),
            "available_capacity": float(result.available_capacity),
            "actual_investigation_rate": float(result.actual_investigation_rate),
            "overflow_rate": float(result.overflow_rate),
            "direct_attack_recall": direct_attack_recall,
            "accepted_prediction_fnr": accepted_prediction_fnr,
            "attack_fn_rate": accepted_prediction_fnr,
            "attack_investigation_rate": attack_investigation_rate,
            "attack_overflow_rate": attack_overflow_rate,
            "benign_overflow_rate": benign_overflow_rate,
            "attack_capture_rate": attack_capture_rate,
            "unresolved_attack_rate": unresolved_attack_rate,
            "false_positive_rate": fpr,
            "accepted_coverage": accepted_coverage,
            "selective_risk": selective_risk,
            "cost_fn_component": c_fn_comp,
            "cost_fp_component": c_fp_comp,
            "cost_inv_component": c_inv_comp,
            "cost_ov_component": c_ov_comp,
            "operational_cost": op_cost,
            "demand_attack_investigation_retention": demand_atk_inv_retention,
            "constraint_satisfied": bool(result.constraint_satisfied),
            "total_samples": n,
            "total_attacks": total_attacks,
            "total_benign": total_benign,
            "tp_attack_to_attack": tp,
            "fn_attack_to_benign": fn,
            "attack_to_investigate": atk_inv,
            "attack_to_overflow": atk_ov,
            "fp_benign_to_attack": fp,
            "tn_benign_to_benign": tn,
            "benign_to_investigate": ben_inv,
            "benign_to_overflow": ben_ov,
            "benign_count": int(np.sum(is_benign)),
            "attack_count": int(np.sum(is_attack)),
            "investigate_count": n_inv,
            "overflow_count": n_ov,
        }


class SafetyOverrideCalibrator:
    """
    Empirical finite-grid calibrator for SafetyOverrideSafe3WD fitted strictly on
    source calibration data. Minimizes:
        (C_FN * FN + C_FP * FP + C_INV * INV + C_OV * OVERFLOW) / N
    """

    def __init__(
        self,
        capacity_budget: float = 0.50,
        priority_strategy: str = "safety_hierarchy",
        cost_fn: float = 10.0,
        cost_fp: float = 1.0,
        cost_inv: float = 0.15,
        cost_ov: float = 2.0,
        grid_steps: int = 12,
        random_state: int = 42,
    ):
        if not np.isfinite(capacity_budget) or not (0.0 <= float(capacity_budget) <= 1.0):
            raise ValueError(f"capacity_budget must be in [0, 1], got {capacity_budget!r}.")
        if priority_strategy not in VALID_PRIORITY_STRATEGIES:
            raise ValueError(f"Invalid priority_strategy {priority_strategy!r}.")
        self.capacity_budget = float(capacity_budget)
        self.priority_strategy = str(priority_strategy)
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.cost_inv = float(cost_inv)
        self.cost_ov = float(cost_ov)
        self.grid_steps = int(grid_steps)
        self.random_state = int(random_state)

        self.is_fitted: bool = False
        self.optimal_params_: Tuple[float, float, float, float, float, float] = (
            0.20,
            0.80,
            0.20,
            1.0,
            4.0,
            0.02,
        )
        self.best_cost_: float = float("inf")
        self.calibration_constraint_satisfied_: bool = False

    def fit(
        self,
        calibration_risk_profile: RiskProfile,
        y_calibration: Union[pd.Series, np.ndarray],
        cal_shift_scores: Optional[np.ndarray] = None,
    ) -> "SafetyOverrideCalibrator":
        y_cal = np.asarray(y_calibration, dtype=np.int32).ravel()
        n = len(y_cal)
        if n == 0 or n != len(calibration_risk_profile.risk_mean):
            raise ValueError("Invalid calibration inputs for SafetyOverrideCalibrator.")

        r_mean = np.asarray(calibration_risk_profile.risk_mean, dtype=np.float64).ravel()
        r_var = np.asarray(calibration_risk_profile.risk_variance, dtype=np.float64).ravel()
        s_arr = (
            np.zeros(n, dtype=np.float64)
            if cal_shift_scores is None
            else np.maximum(0.0, np.asarray(cal_shift_scores, dtype=np.float64).ravel())
        )
        if len(s_arr) != n:
            raise ValueError("cal_shift_scores length does not match calibration_risk_profile.")

        finite_s = s_arr[np.isfinite(s_arr)]
        s_q95 = float(np.quantile(finite_s, 0.95)) if len(finite_s) > 0 and np.any(finite_s > 0) else 4.0
        s_q99 = float(np.quantile(finite_s, 0.99)) if len(finite_s) > 0 and np.any(finite_s > 0) else 6.0

        # Keep tau_safe <= 0.35 and tau_attack >= 0.65 so capacity budget never forces
        # extreme unsafe acceptance of suspicious flows.
        ts_grid = np.linspace(0.05, 0.35, self.grid_steps)
        ta_grid = np.linspace(0.65, 0.95, self.grid_steps)
        var_grid = [0.05, 0.15, 0.30]
        k_grid = [1.0, 0.5]
        shift_thresh_grid = [s_q95, s_q99, 10.0]
        penalty_grid = [0.0, 0.02]

        best_cost = float("inf")
        best_params = None
        best_sat = False

        for s_th in shift_thresh_grid:
            for pen in penalty_grid:
                for vt in var_grid:
                    for k_s in k_grid:
                        for ts in ts_grid:
                            for ta in ta_grid:
                                engine = SafetyOverrideSafe3WD(
                                    tau_safe=float(ts),
                                    tau_attack=float(ta),
                                    max_acceptable_variance=float(vt),
                                    k_sigma=float(k_s),
                                    shift_threshold=float(s_th),
                                    shift_penalty_weight=float(pen),
                                    capacity_budget=self.capacity_budget,
                                    priority_strategy=self.priority_strategy,
                                )
                                res = engine.decide(calibration_risk_profile, shift_scores=s_arr)
                                metrics = engine.evaluate_decisions(
                                    res,
                                    y_cal,
                                    cost_fn=self.cost_fn,
                                    cost_fp=self.cost_fp,
                                    cost_inv=self.cost_inv,
                                    cost_ov=self.cost_ov,
                                )
                                cost = metrics["operational_cost"]
                                if cost < best_cost:
                                    best_cost = cost
                                    best_params = (
                                        float(ts),
                                        float(ta),
                                        float(vt),
                                        float(k_s),
                                        float(s_th),
                                        float(pen),
                                    )
                                    best_sat = bool(metrics["constraint_satisfied"])

        self.optimal_params_ = best_params
        self.best_cost_ = float(best_cost)
        self.calibration_constraint_satisfied_ = best_sat
        self.is_fitted = True
        return self

    def create_engine(self) -> SafetyOverrideSafe3WD:
        if not self.is_fitted:
            raise RuntimeError("SafetyOverrideCalibrator must be fitted first!")
        ts, ta, vt, k_s, s_th, pen = self.optimal_params_
        return SafetyOverrideSafe3WD(
            tau_safe=ts,
            tau_attack=ta,
            max_acceptable_variance=vt,
            k_sigma=k_s,
            shift_threshold=s_th,
            shift_penalty_weight=pen,
            capacity_budget=self.capacity_budget,
            priority_strategy=self.priority_strategy,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capacity_budget": self.capacity_budget,
            "priority_strategy": self.priority_strategy,
            "cost_fn": self.cost_fn,
            "cost_fp": self.cost_fp,
            "cost_inv": self.cost_inv,
            "cost_ov": self.cost_ov,
            "grid_steps": self.grid_steps,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted,
            "optimal_params": list(self.optimal_params_),
            "best_cost": self.best_cost_,
            "calibration_constraint_satisfied": self.calibration_constraint_satisfied_,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SafetyOverrideCalibrator":
        obj = cls(
            capacity_budget=data["capacity_budget"],
            priority_strategy=data["priority_strategy"],
            cost_fn=data["cost_fn"],
            cost_fp=data["cost_fp"],
            cost_inv=data["cost_inv"],
            cost_ov=data["cost_ov"],
            grid_steps=data["grid_steps"],
            random_state=data.get("random_state", 42),
        )
        obj.is_fitted = bool(data["is_fitted"])
        obj.optimal_params_ = tuple(float(x) for x in data["optimal_params"])
        obj.best_cost_ = float(data["best_cost"])
        obj.calibration_constraint_satisfied_ = bool(data["calibration_constraint_satisfied"])
        return obj

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SafetyOverrideCalibrator":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
