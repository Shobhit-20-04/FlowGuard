"""
FlowGuard Cost-Sensitive Threshold Calibrator & Artifact Management
===================================================================

Optimizes SAFE-3WD decision boundaries (tau_safe, tau_attack, sigma_thresh)
strictly on the Calibration Set via cost-sensitive operational risk minimization:
  min Cost = C_FN * FN + C_FP * FP + C_INV * INV

Provides the standardized CalibrationArtifact serialization bundle to guarantee
reproducibility and strict model-calibration pairing.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.uncertainty.propagator import RiskProfile

logger = logging.getLogger(__name__)


@dataclass
class CalibrationArtifact:
    """
    Serializable record of calibrated SAFE-3WD decision thresholds, operational cost assumptions,
    and associated model/schema hashes.
    """
    policy: str
    tau_safe: float
    tau_attack: float
    sigma_thresh: float
    cost_matrix: Dict[str, float]
    min_coverage: float
    best_cost: float
    constraint_satisfied: bool
    sampling_rate: float
    calibration_seed: int
    k_sigma: float = 1.0
    alpha_confidence: Optional[float] = 0.90
    model_artifact_identifier: str = "unknown"
    model_binary_hash: Optional[str] = None
    feature_schema_hash: Optional[str] = None
    split_name: str = "calibration"
    timestamp: str = ""
    version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Union[str, Path]) -> Path:
        """Saves calibration artifact as JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved CalibrationArtifact to {p.resolve()}")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CalibrationArtifact":
        """Loads and parses calibration artifact JSON."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Calibration artifact not found: {p.resolve()}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def verify_compatibility(self, model_bundle: Any) -> None:
        """
        Validates that this calibration artifact is compatible with the provided model bundle.
        Raises ValueError if feature schema hashes disagree.
        """
        if self.feature_schema_hash and hasattr(model_bundle, "schema_hash"):
            if self.feature_schema_hash != model_bundle.schema_hash:
                raise ValueError(
                    f"Model-Calibration Incompatibility: Schema hash mismatch! "
                    f"Calibration schema: {self.feature_schema_hash}, "
                    f"Model schema: {model_bundle.schema_hash}"
                )

        if self.model_binary_hash and hasattr(model_bundle, "model_metadata"):
            saved_bin_hash = model_bundle.model_metadata.get("model_binary_hash")
            if saved_bin_hash and self.model_binary_hash != saved_bin_hash:
                logger.warning(
                    f"Model binary hash mismatch: calibration artifact was fitted with model "
                    f"{self.model_binary_hash[:12]} but loaded model is {saved_bin_hash[:12]}."
                )

    def create_engine(self) -> SafeThreeWayDecisionEngine:
        """Instantiates SafeThreeWayDecisionEngine using calibrated parameters."""
        return SafeThreeWayDecisionEngine(
            tau_safe=self.tau_safe,
            tau_attack=self.tau_attack,
            max_acceptable_variance=self.sigma_thresh,
            policy=self.policy,
            k_sigma=self.k_sigma,
            alpha_confidence=self.alpha_confidence,
        )


class CostSensitiveThresholdCalibrator:
    """
    Calibrates optimal three-way decision boundaries using the held-out calibration split.
    """
    def __init__(
        self,
        cost_fn: float = 10.0,
        cost_fp: float = 1.0,
        cost_inv: float = 0.15,
        min_coverage: float = 0.40,
        grid_steps: int = 25,
        policy: str = "quantile",
        k_sigma: float = 1.0,
        alpha_confidence: Optional[float] = 0.90,
    ):
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.cost_inv = float(cost_inv)
        self.min_coverage = float(min_coverage)
        self.grid_steps = int(grid_steps)
        self.policy = policy
        self.k_sigma = float(k_sigma)
        self.alpha_confidence = float(alpha_confidence) if alpha_confidence is not None else None

        # Calibrated parameters
        self.is_fitted: bool = False
        self.constraint_satisfied_: bool = False
        self.optimal_tau_safe_: float = 0.20
        self.optimal_tau_attack_: float = 0.80
        self.optimal_sigma_thresh_: float = 0.05
        self.best_cost_: float = float("inf")
        self.calibration_history_: List[Dict[str, float]] = []

    def fit(
        self,
        calibration_risk_profile: RiskProfile,
        y_calibration: Union[pd.Series, np.ndarray],
    ) -> "CostSensitiveThresholdCalibrator":
        """
        Searches the risk space on the Calibration Split to find the optimal decision thresholds.

        Parameters
        ----------
        calibration_risk_profile : RiskProfile
            RiskProfile propagated from calibration flows.
        y_calibration : Union[pd.Series, np.ndarray]
            Ground truth labels (0: Benign, 1: Attack) for calibration flows.

        Returns
        -------
        CostSensitiveThresholdCalibrator
            Fitted calibrator ready to instantiate SafeThreeWayDecisionEngine.
        """
        y_cal = np.asarray(y_calibration).ravel()
        n_samples = len(y_cal)
        if n_samples == 0:
            raise ValueError("Cannot fit CostSensitiveThresholdCalibrator on an empty calibration set.")
        if n_samples != len(calibration_risk_profile.risk_min):
            raise ValueError(
                f"Calibration length mismatch: y_calibration ({n_samples}) != "
                f"calibration_risk_profile ({len(calibration_risk_profile.risk_min)})."
            )
        if not set(np.unique(y_cal)).issubset({0, 1}):
            raise ValueError(f"y_calibration must be binary {{0, 1}}, got unique values {np.unique(y_cal).tolist()}.")

        r_min = calibration_risk_profile.risk_min
        r_max = calibration_risk_profile.risk_max
        r_mean = calibration_risk_profile.risk_mean
        r_var = calibration_risk_profile.risk_variance
        sigma_r = np.sqrt(np.maximum(0.0, r_var))

        # Quantile bounds for quantile policy
        if self.policy == "quantile":
            if self.alpha_confidence is not None and self.alpha_confidence < 1.0:
                alpha = self.alpha_confidence
                q_low = 100.0 * (1.0 - alpha) / 2.0
                q_high = 100.0 * (1.0 + alpha) / 2.0
                if getattr(calibration_risk_profile, "risk_q_low", None) is not None and getattr(calibration_risk_profile, "alpha_confidence", None) == alpha:
                    r_lower = calibration_risk_profile.risk_q_low
                    r_upper = calibration_risk_profile.risk_q_high
                elif getattr(calibration_risk_profile, "raw_risk_matrix", None) is not None and calibration_risk_profile.raw_risk_matrix.shape[1] > 1:
                    r_lower = np.percentile(calibration_risk_profile.raw_risk_matrix, q_low, axis=1)
                    r_upper = np.percentile(calibration_risk_profile.raw_risk_matrix, q_high, axis=1)
                elif np.isclose(alpha, 0.90) and getattr(calibration_risk_profile, "risk_q05", None) is not None:
                    r_lower = calibration_risk_profile.risk_q05
                    r_upper = calibration_risk_profile.risk_q95
                else:
                    r_lower = r_min
                    r_upper = r_max
            else:
                r_lower = r_min
                r_upper = r_max

        # Search grid
        tau_safe_candidates = np.linspace(0.05, 0.45, self.grid_steps)
        tau_attack_candidates = np.linspace(0.55, 0.95, self.grid_steps)
        var_thresh_candidates = [0.02, 0.05, 0.10, 0.20]

        best_feasible_cost = float("inf")
        best_feasible_params = (0.20, 0.80, 0.05)
        feasible_found = False

        # Infeasible fallback: configuration with maximum coverage
        best_fallback_cost = float("inf")
        best_fallback_params = (0.20, 0.80, 0.05)
        max_fallback_coverage = -1.0

        history = []

        is_attack_true = (y_cal == 1)
        is_benign_true = (y_cal == 0)

        for v_thresh in var_thresh_candidates:
            var_ok = (r_var <= v_thresh)

            for t_safe in tau_safe_candidates:
                if self.policy == "quantile":
                    benign_mask = (r_upper < t_safe) & var_ok
                else:
                    benign_mask = (r_mean + self.k_sigma * sigma_r < t_safe) & var_ok

                for t_attack in tau_attack_candidates:
                    if t_attack < t_safe:
                        continue

                    if self.policy == "quantile":
                        attack_mask = (r_lower > t_attack) & var_ok
                    else:
                        attack_mask = (r_mean - self.k_sigma * sigma_r > t_attack) & var_ok

                    inv_mask = ~(benign_mask | attack_mask)

                    # Errors & Volumes
                    fn = int(np.sum(is_attack_true & benign_mask))
                    fp = int(np.sum(is_benign_true & attack_mask))
                    inv = int(np.sum(inv_mask))
                    accepted = int(np.sum(benign_mask | attack_mask))

                    coverage = accepted / max(1, n_samples)

                    # Pure operational cost
                    cost = (
                        (self.cost_fn * fn)
                        + (self.cost_fp * fp)
                        + (self.cost_inv * inv)
                    ) / max(1, n_samples)

                    is_feasible = (coverage >= self.min_coverage)

                    history.append({
                        "tau_safe": float(t_safe),
                        "tau_attack": float(t_attack),
                        "sigma_thresh": float(v_thresh),
                        "cost": float(cost),
                        "coverage": float(coverage),
                        "is_feasible": is_feasible,
                        "false_negatives": fn,
                        "false_positives": fp,
                        "investigated": inv,
                    })

                    if is_feasible:
                        if cost < best_feasible_cost:
                            best_feasible_cost = cost
                            best_feasible_params = (float(t_safe), float(t_attack), float(v_thresh))
                            feasible_found = True
                    else:
                        # Fallback heuristic: maximize coverage, break ties by operational cost
                        if coverage > max_fallback_coverage or (np.isclose(coverage, max_fallback_coverage) and cost < best_fallback_cost):
                            max_fallback_coverage = coverage
                            best_fallback_cost = cost
                            best_fallback_params = (float(t_safe), float(t_attack), float(v_thresh))

        if feasible_found:
            self.optimal_tau_safe_, self.optimal_tau_attack_, self.optimal_sigma_thresh_ = best_feasible_params
            self.best_cost_ = best_feasible_cost
            self.constraint_satisfied_ = True
        else:
            self.optimal_tau_safe_, self.optimal_tau_attack_, self.optimal_sigma_thresh_ = best_fallback_params
            self.best_cost_ = best_fallback_cost
            self.constraint_satisfied_ = False
            logger.warning(
                f"Calibrator: min_coverage constraint ({self.min_coverage:.2f}) could not be satisfied. "
                f"Selected maximum achievable coverage fallback ({max_fallback_coverage:.2f})."
            )

        self.calibration_history_ = history
        self.is_fitted = True

        return self

    def create_calibrated_engine(self) -> SafeThreeWayDecisionEngine:
        """
        Returns a SafeThreeWayDecisionEngine instantiated with the calibrated optimal thresholds.
        """
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted before creating engine!")

        return SafeThreeWayDecisionEngine(
            tau_safe=self.optimal_tau_safe_,
            tau_attack=self.optimal_tau_attack_,
            max_acceptable_variance=self.optimal_sigma_thresh_,
            policy=self.policy,
            k_sigma=self.k_sigma,
            alpha_confidence=self.alpha_confidence,
        )

    def to_artifact(
        self,
        sampling_rate: float,
        calibration_seed: int = 42,
        model_artifact_identifier: str = "unknown",
        model_binary_hash: Optional[str] = None,
        feature_schema_hash: Optional[str] = None,
        split_name: str = "calibration",
    ) -> CalibrationArtifact:
        """
        Packages calibrated parameters into a reproducible CalibrationArtifact.
        """
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted before creating CalibrationArtifact!")

        return CalibrationArtifact(
            policy=self.policy,
            tau_safe=self.optimal_tau_safe_,
            tau_attack=self.optimal_tau_attack_,
            sigma_thresh=self.optimal_sigma_thresh_,
            k_sigma=self.k_sigma,
            alpha_confidence=self.alpha_confidence,
            cost_matrix={
                "cost_fn": self.cost_fn,
                "cost_fp": self.cost_fp,
                "cost_inv": self.cost_inv,
            },
            min_coverage=self.min_coverage,
            best_cost=self.best_cost_,
            constraint_satisfied=self.constraint_satisfied_,
            sampling_rate=float(sampling_rate),
            calibration_seed=int(calibration_seed),
            model_artifact_identifier=model_artifact_identifier,
            model_binary_hash=model_binary_hash,
            feature_schema_hash=feature_schema_hash,
            split_name=split_name,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            version="1.0.0",
        )


class CapacityConstrainedThresholdCalibrator:
    """
    Capacity-constrained SAFE-3WD calibrator (DEF-03).

    Minimizes operational cost strictly on the held-out calibration split subject to
    an explicit investigation-budget constraint:
      investigation_rate <= max_investigation_rate  (equivalently coverage >= 1 - max_investigation_rate)

    Searches over (policy, k_sigma / alpha_confidence, tau_safe, tau_attack, sigma_thresh)
    so that tight operational budgets (e.g. 10%, 25%, 50% investigation capacity) are
    explicitly evaluated alongside the resulting risk-coverage trade-off.
    """

    def __init__(
        self,
        max_investigation_rate: float = 0.25,
        cost_fn: float = 10.0,
        cost_fp: float = 1.0,
        cost_inv: float = 0.15,
        grid_steps: int = 19,
    ):
        if not (0.0 <= max_investigation_rate <= 1.0):
            raise ValueError(f"max_investigation_rate must be in [0, 1], got {max_investigation_rate}")
        self.max_investigation_rate = float(max_investigation_rate)
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.cost_inv = float(cost_inv)
        self.grid_steps = int(grid_steps)

        self.is_fitted: bool = False
        self.constraint_satisfied_: bool = False
        self.optimal_policy_: str = "moment"
        self.optimal_k_sigma_: float = 1.0
        self.optimal_alpha_confidence_: Optional[float] = 0.90
        self.optimal_tau_safe_: float = 0.20
        self.optimal_tau_attack_: float = 0.80
        self.optimal_sigma_thresh_: float = 0.25
        self.best_cost_: float = float("inf")
        self.calibration_coverage_: float = 0.0
        self.calibration_investigation_rate_: float = 1.0

    def fit(
        self,
        calibration_risk_profile: RiskProfile,
        y_calibration: Union[pd.Series, np.ndarray],
    ) -> "CapacityConstrainedThresholdCalibrator":
        y_cal = np.asarray(y_calibration).ravel()
        n_samples = len(y_cal)
        if n_samples == 0:
            raise ValueError("Cannot fit CapacityConstrainedThresholdCalibrator on an empty calibration set.")
        if n_samples != len(calibration_risk_profile.risk_mean):
            raise ValueError("Calibration length mismatch between RiskProfile and y_calibration.")
        if not set(np.unique(y_cal)).issubset({0, 1}):
            raise ValueError(f"y_calibration must be binary {{0, 1}}, got {np.unique(y_cal).tolist()}.")

        r_mean = calibration_risk_profile.risk_mean
        r_var = calibration_risk_profile.risk_variance
        sigma_r = np.sqrt(np.maximum(0.0, r_var))
        is_attack_true = (y_cal == 1)
        is_benign_true = (y_cal == 0)

        tau_safe_grid = np.linspace(0.05, 0.50, self.grid_steps)
        tau_attack_grid = np.linspace(0.50, 0.95, self.grid_steps)
        var_grid = [0.02, 0.05, 0.10, 0.20, 1.0]
        k_sigma_grid = [1.5, 1.0, 0.5, 0.25, 0.0]

        best_cost = float("inf")
        best_params = None
        best_cov = 0.0
        best_inv_rate = 1.0

        # Fallback if no combo meets max_investigation_rate (pick minimum investigation rate)
        min_inv_seen = float("inf")
        fallback_cost = float("inf")
        fallback_params = None
        fallback_cov = 0.0

        for k_sig in k_sigma_grid:
            for v_thresh in var_grid:
                var_ok = (r_var <= v_thresh)
                for t_safe in tau_safe_grid:
                    benign_mask = (r_mean + k_sig * sigma_r < t_safe) & var_ok
                    for t_attack in tau_attack_grid:
                        if t_attack < t_safe:
                            continue
                        attack_mask = (r_mean - k_sig * sigma_r > t_attack) & var_ok
                        inv_mask = ~(benign_mask | attack_mask)

                        fn = int(np.sum(is_attack_true & benign_mask))
                        fp = int(np.sum(is_benign_true & attack_mask))
                        inv = int(np.sum(inv_mask))
                        inv_rate = inv / n_samples
                        cov = 1.0 - inv_rate
                        cost = (self.cost_fn * fn + self.cost_fp * fp + self.cost_inv * inv) / n_samples

                        if inv_rate <= self.max_investigation_rate + 1e-12:
                            if cost < best_cost:
                                best_cost = cost
                                best_params = ("moment", float(k_sig), float(t_safe), float(t_attack), float(v_thresh))
                                best_cov = cov
                                best_inv_rate = inv_rate
                        elif inv_rate < min_inv_seen or (np.isclose(inv_rate, min_inv_seen) and cost < fallback_cost):
                            min_inv_seen = inv_rate
                            fallback_cost = cost
                            fallback_params = ("moment", float(k_sig), float(t_safe), float(t_attack), float(v_thresh))
                            fallback_cov = cov

        if best_params is not None:
            self.constraint_satisfied_ = True
            pol, k_s, ts, ta, vt = best_params
            self.best_cost_ = best_cost
            self.calibration_coverage_ = best_cov
            self.calibration_investigation_rate_ = best_inv_rate
        else:
            self.constraint_satisfied_ = False
            pol, k_s, ts, ta, vt = fallback_params
            self.best_cost_ = fallback_cost
            self.calibration_coverage_ = fallback_cov
            self.calibration_investigation_rate_ = min_inv_seen

        self.optimal_policy_ = pol
        self.optimal_k_sigma_ = k_s
        self.optimal_tau_safe_ = ts
        self.optimal_tau_attack_ = ta
        self.optimal_sigma_thresh_ = vt
        self.is_fitted = True
        return self

    def create_calibrated_engine(self) -> SafeThreeWayDecisionEngine:
        if not self.is_fitted:
            raise RuntimeError("CapacityConstrainedThresholdCalibrator must be fitted first!")
        return SafeThreeWayDecisionEngine(
            tau_safe=self.optimal_tau_safe_,
            tau_attack=self.optimal_tau_attack_,
            max_acceptable_variance=self.optimal_sigma_thresh_,
            policy=self.optimal_policy_,
            k_sigma=self.optimal_k_sigma_,
            alpha_confidence=None,
        )

