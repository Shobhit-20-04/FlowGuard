"""
FlowGuard Feature Uncertainty Propagation Engine
=================================================

Propagates an ensemble of S plausible true flow representations through a
trained base classifier f_theta to compute empirical risk distributions,
bounding intervals [R_min, R_max], input-reconstruction risk spread, and
empirical Monte Carlo prediction intervals.

Note on Uncertainty Decomposition:
When f_theta is fixed and only reconstructed inputs {X_hat^(s)} vary, the resulting
risk variance Var_s[f_theta(X_hat^(s))] measures sampling-induced input reconstruction
uncertainty propagated through f_theta, NOT model epistemic (parameter) uncertainty
and NOT calibrated aleatoric probability uncertainty.
"""

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
import pandas as pd

from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


@dataclass
class RiskProfile:
    """
    Encapsulates the propagated empirical risk distribution across S Monte Carlo
    flow reconstructions.
    """
    risk_min: np.ndarray       # Shape (N,): Minimum sample risk score R_min = min_s r^(s)
    risk_max: np.ndarray       # Shape (N,): Maximum sample risk score R_max = max_s r^(s)
    risk_mean: np.ndarray      # Shape (N,): Expected risk mu_R = E_s[r^(s)]
    risk_variance: np.ndarray  # Shape (N,): Input-reconstruction risk variance Var_s[r^(s)]
    risk_std: np.ndarray       # Shape (N,): Input-reconstruction risk std sigma_R
    risk_spread: np.ndarray    # Shape (N,): Sample range Delta_R = R_max - R_min
    risk_median: np.ndarray    # Shape (N,): Median risk score
    raw_risk_matrix: np.ndarray  # Shape (N, S): Full Monte Carlo risk evaluations
    risk_q05: Optional[np.ndarray] = None  # Shape (N,): 5th percentile (lower 90% empirical MC prediction bound)
    risk_q95: Optional[np.ndarray] = None  # Shape (N,): 95th percentile (upper 90% empirical MC prediction bound)
    alpha_confidence: float = 0.90          # Nominal empirical MC interval level alpha in (0, 1)
    risk_q_low: Optional[np.ndarray] = None # Shape (N,): Lower empirical MC quantile Q((1-alpha)/2)
    risk_q_high: Optional[np.ndarray] = None # Shape (N,): Upper empirical MC quantile Q((1+alpha)/2)

    def to_dataframe(self, include_prediction_interval: bool = False, include_credible_interval: bool = False) -> pd.DataFrame:
        """
        Converts summary uncertainty statistics into a pandas DataFrame.
        `include_credible_interval` is retained as a backward-compatible alias for
        `include_prediction_interval`.
        """
        data = {
            "risk_min": self.risk_min,
            "risk_max": self.risk_max,
            "risk_mean": self.risk_mean,
            "risk_variance": self.risk_variance,
            "risk_std": self.risk_std,
            "risk_spread": self.risk_spread,
            "risk_median": self.risk_median,
        }
        if include_prediction_interval or include_credible_interval:
            if self.risk_q_low is not None and self.risk_q_high is not None:
                data["risk_q_low"] = self.risk_q_low
                data["risk_q_high"] = self.risk_q_high
            if self.risk_q05 is not None and self.risk_q95 is not None:
                data["risk_q05"] = self.risk_q05
                data["risk_q95"] = self.risk_q95
        return pd.DataFrame(data)


def _resolve_classes(classifier: Any) -> Optional[np.ndarray]:
    """Extracts classes_ metadata from a classifier or its wrapped .model attribute."""
    cls = getattr(classifier, "classes_", None)
    if cls is None and hasattr(classifier, "model"):
        cls = getattr(classifier.model, "classes_", None)
    if cls is None:
        return None
    return np.asarray(cls)


def _extract_attack_probabilities(
    classifier: Any,
    X_stacked: pd.DataFrame,
    expected_len: int,
    attack_class: Any = 1,
) -> np.ndarray:
    """
    Safely extracts P(Attack | X) from classifier.predict_proba(X_stacked) using
    classes_ metadata rather than assuming column 1 is always the attack class.
    """
    if not hasattr(classifier, "predict_proba"):
        raise ValueError("Base classifier must support predict_proba()!")

    probs_raw = np.asarray(classifier.predict_proba(X_stacked), dtype=np.float64)
    if not np.all(np.isfinite(probs_raw)):
        raise ValueError("predict_proba() returned NaN or infinite probabilities.")
    classes = _resolve_classes(classifier)

    if probs_raw.ndim == 1:
        if len(probs_raw) != expected_len:
            raise ValueError(
                f"predict_proba() returned {len(probs_raw)} rows, expected {expected_len}."
            )
        if classes is not None and len(classes) != 2:
            raise ValueError(
                f"Expected binary classifier (2 classes), got classes_={classes.tolist()}."
            )
        probs = probs_raw
    elif probs_raw.ndim == 2:
        if probs_raw.shape[0] != expected_len:
            raise ValueError(
                f"predict_proba() returned {probs_raw.shape[0]} rows, expected {expected_len}."
            )
        n_classes = probs_raw.shape[1]
        if n_classes != 2:
            raise ValueError(
                f"Only binary classifiers are supported for attack probability extraction; "
                f"got {n_classes} probability columns."
            )
        if classes is None or len(classes) != 2:
            raise ValueError(
                "Cannot safely map 2D predict_proba() output to attack probability: "
                "classifier is missing valid 2-element classes_ metadata."
            )
        # Identify attack class column explicitly
        matches = [i for i, c in enumerate(classes) if c == attack_class]
        if not matches and attack_class == 1:
            matches = [
                i for i, c in enumerate(classes)
                if isinstance(c, str) and c.strip().upper() == "ATTACK"
            ]
        if len(matches) != 1:
            raise ValueError(
                f"Cannot uniquely identify attack class {attack_class!r} in classes_={classes.tolist()}."
            )
        probs = probs_raw[:, matches[0]]
    else:
        raise ValueError(f"predict_proba() must return 1D or 2D array, got shape {probs_raw.shape}.")

    if not np.all(np.isfinite(probs)):
        raise ValueError("predict_proba() returned NaN or infinite probabilities.")
    if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        raise ValueError(
            f"predict_proba() returned out-of-range probabilities in "
            f"[{float(np.min(probs)):.6g}, {float(np.max(probs)):.6g}]."
        )
    return np.clip(probs, 0.0, 1.0)


class UncertaintyPropagator:
    """
    Propagates sampling-induced feature reconstruction uncertainty through
    non-linear intrusion classifiers.
    """
    def __init__(
        self,
        base_classifier: Any,
        sdum: SamplingDistortionUncertaintyModel,
        n_mc_samples: int = 30,
        alpha_confidence: float = 0.90,
        attack_class: Any = 1,
    ):
        if int(n_mc_samples) < 1:
            raise ValueError(f"n_mc_samples must be >= 1, got {n_mc_samples}")
        alpha = float(alpha_confidence)
        if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise ValueError(f"alpha_confidence must be finite and in (0, 1), got {alpha_confidence}")

        self.base_classifier = base_classifier
        self.sdum = sdum
        self.n_mc_samples = int(n_mc_samples)
        self.alpha_confidence = alpha
        self.attack_class = attack_class

    def propagate(
        self,
        X_sampled: pd.DataFrame,
        sampling_rate: float,
        n_mc_samples: Optional[int] = None,
        alpha_confidence: Optional[float] = None,
        random_state: Optional[int] = None,
    ) -> RiskProfile:
        """
        Propagates degraded flow records through SDUM reconstruction and base classifier inference.
        When `random_state` is provided, seeds SDUM's RNG explicitly for order-independent results.
        """
        S = int(n_mc_samples if n_mc_samples is not None else self.n_mc_samples)
        if S < 1:
            raise ValueError(f"n_mc_samples must be >= 1, got {S}")

        alpha = float(alpha_confidence if alpha_confidence is not None else self.alpha_confidence)
        if not np.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
            raise ValueError(f"alpha_confidence must be finite and in (0, 1), got {alpha}")

        n_rows = len(X_sampled)
        if n_rows == 0:
            empty_1d = np.zeros(0, dtype=np.float64)
            return RiskProfile(
                risk_min=empty_1d,
                risk_max=empty_1d,
                risk_mean=empty_1d,
                risk_variance=empty_1d,
                risk_std=empty_1d,
                risk_spread=empty_1d,
                risk_median=empty_1d,
                raw_risk_matrix=np.zeros((0, S), dtype=np.float64),
                risk_q05=empty_1d,
                risk_q95=empty_1d,
                alpha_confidence=alpha,
                risk_q_low=empty_1d,
                risk_q_high=empty_1d,
            )

        if random_state is not None:
            self.sdum.rng = np.random.default_rng(random_state)

        # 1. Generate S plausible true flow realizations via SDUM
        reconstructed_dfs = self.sdum.reconstruct_flow_ensemble(
            X_sampled=X_sampled,
            sampling_rate=sampling_rate,
            n_mc_samples=S,
        )

        # 2. Vectorized Batch Inference:
        # Concatenate all S realizations into a single matrix of shape (S * N, D)
        stacked_df = pd.concat(reconstructed_dfs, axis=0, ignore_index=True)
        probs_flat = _extract_attack_probabilities(
            self.base_classifier,
            stacked_df,
            expected_len=S * n_rows,
            attack_class=self.attack_class,
        )

        # Reshape flat predictions (S * N,) into (S, N) -> transpose to (N, S)
        # so row i corresponds to original flow i and column s to MC draw s.
        risk_matrix = probs_flat.reshape((S, n_rows)).T

        # 3. Compute Per-Flow Input-Reconstruction Risk Statistics & Empirical MC Prediction Intervals
        q_low_pct = 100.0 * (1.0 - alpha) / 2.0
        q_high_pct = 100.0 * (1.0 + alpha) / 2.0

        r_min = np.min(risk_matrix, axis=1)
        r_max = np.max(risk_matrix, axis=1)
        r_mean = np.mean(risk_matrix, axis=1)
        r_var = np.var(risk_matrix, axis=1, ddof=1) if S > 1 else np.zeros(n_rows, dtype=np.float64)
        r_std = np.sqrt(np.maximum(0.0, r_var))
        r_spread = r_max - r_min
        r_median = np.median(risk_matrix, axis=1)
        r_q_low = np.percentile(risk_matrix, q_low_pct, axis=1) if S > 1 else r_min.copy()
        r_q_high = np.percentile(risk_matrix, q_high_pct, axis=1) if S > 1 else r_max.copy()
        r_q05 = np.percentile(risk_matrix, 5.0, axis=1) if S > 1 else r_min.copy()
        r_q95 = np.percentile(risk_matrix, 95.0, axis=1) if S > 1 else r_max.copy()

        return RiskProfile(
            risk_min=r_min,
            risk_max=r_max,
            risk_mean=r_mean,
            risk_variance=r_var,
            risk_std=r_std,
            risk_spread=r_spread,
            risk_median=r_median,
            risk_q05=r_q05,
            risk_q95=r_q95,
            alpha_confidence=alpha,
            risk_q_low=r_q_low,
            risk_q_high=r_q_high,
            raw_risk_matrix=risk_matrix,
        )
