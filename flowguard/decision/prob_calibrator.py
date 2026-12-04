"""
FlowGuard Prevalence-Aware Probability Calibrator
=================================================

Provides post-hoc probability calibration methods fitted strictly on the held-out
calibration split (never on test data):
- uncalibrated: identity pass-through
- platt: logistic sigmoid regression on log-odds
- isotonic: non-parametric monotonic IsotonicRegression (when sample size permits)
- temperature: 1-parameter temperature scaling on logits
- prior_shift: Bayes / Saerens et al. (2002) prior-odds adjustment from calibration
  prevalence pi_cal to target prevalence pi_target.

Important theoretical distinction:
Prior-odds adjustment is exact ONLY under pure prior-probability shift
(P_test(X | Y) == P_cal(X | Y) with P_test(Y) != P_cal(Y)). Under sampling-rate
shift or mechanism shift, P(X_obs | Y) changes, so prior correction alone cannot
eliminate miscalibration.
"""

from typing import Optional
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def adjust_probabilities_for_prior_shift(
    probs: np.ndarray,
    source_prevalence: float,
    target_prevalence: float,
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Applies Bayes prior-odds correction (Saerens et al., 2002) to calibrated
    posterior probabilities P_src(Y=1 | X):
        P_tgt(Y=1 | X) = [r * P_src] / [r * P_src + (1 - P_src)]
    where r = [pi_tgt / (1 - pi_tgt)] / [pi_src / (1 - pi_src)].
    """
    pi_s = float(np.clip(source_prevalence, eps, 1.0 - eps))
    pi_t = float(np.clip(target_prevalence, eps, 1.0 - eps))
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)

    odds_ratio = (pi_t / (1.0 - pi_t)) / (pi_s / (1.0 - pi_s))
    num = odds_ratio * p
    den = num + (1.0 - p)
    return np.clip(num / np.maximum(den, eps), 0.0, 1.0)


class PrevalenceAwareProbabilityCalibrator:
    """
    Post-hoc binary probability calibrator fitted strictly on calibration data.
    """

    VALID_METHODS = {"uncalibrated", "platt", "isotonic", "temperature", "beta"}

    def __init__(
        self,
        method: str = "platt",
        min_isotonic_samples: int = 200,
    ):
        method_norm = method.lower().strip()
        if method_norm not in self.VALID_METHODS:
            raise ValueError(f"Unsupported calibration method {method!r}. Choose from {sorted(self.VALID_METHODS)}.")
        self.method = method_norm
        self.min_isotonic_samples = int(min_isotonic_samples)

        self.is_fitted: bool = False
        self.calibration_prevalence_: float = 0.5
        self.calibration_size_: int = 0
        self.temperature_: float = 1.0
        self._platt_lr: Optional[LogisticRegression] = None
        self._isotonic: Optional[IsotonicRegression] = None
        self._beta_lr: Optional[LogisticRegression] = None

    def fit(
        self,
        probs_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> "PrevalenceAwareProbabilityCalibrator":
        """Fits probability calibrator strictly on calibration probabilities and labels."""
        p = np.clip(np.asarray(probs_cal, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
        y = np.asarray(y_cal, dtype=np.int32).ravel()

        if len(p) == 0 or len(p) != len(y):
            raise ValueError(f"Invalid calibration arrays: len(probs)={len(p)}, len(y)={len(y)}.")
        unique_y = set(np.unique(y).tolist())
        if not unique_y.issubset({0, 1}):
            raise ValueError(f"y_cal must be binary {{0, 1}}, got {sorted(unique_y)}.")
        if len(unique_y) < 2 and self.method != "uncalibrated":
            raise ValueError("Calibration set must contain both classes (0 and 1) to fit a calibrator.")

        self.calibration_size_ = int(len(y))
        self.calibration_prevalence_ = float(np.mean(y))

        if self.method == "uncalibrated":
            pass
        elif self.method == "platt":
            logits = logit(p).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(logits, y)
            self._platt_lr = lr
        elif self.method == "beta":
            # Kull et al. (2017) 3-parameter Beta calibration: logistic on [log(p), -log(1-p)]
            X_beta = np.column_stack([np.log(p), -np.log(1.0 - p)])
            lr_b = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr_b.fit(X_beta, y)
            self._beta_lr = lr_b
        elif self.method == "isotonic":
            if len(y) < self.min_isotonic_samples:
                raise ValueError(
                    f"Isotonic calibration requires at least {self.min_isotonic_samples} samples "
                    f"to avoid overfitting; got {len(y)}."
                )
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._isotonic = iso
        elif self.method == "temperature":
            logits = logit(p)

            def _nll(temp: float) -> float:
                scaled = expit(logits / temp)
                scaled = np.clip(scaled, 1e-12, 1.0 - 1e-12)
                return float(-np.mean(y * np.log(scaled) + (1.0 - y) * np.log(1.0 - scaled)))

            res = minimize_scalar(_nll, bounds=(0.05, 10.0), method="bounded")
            self.temperature_ = float(res.x)

        self.is_fitted = True
        return self

    def transform(
        self,
        probs: np.ndarray,
        target_prevalence: Optional[float] = None,
    ) -> np.ndarray:
        """
        Applies fitted calibration mapping and optional Bayes prior-shift adjustment.
        """
        if not self.is_fitted:
            raise RuntimeError("Calibrator must be fitted on calibration data before calling transform()!")

        p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-7, 1.0 - 1e-7)
        if self.method == "uncalibrated":
            cal_p = p
        elif self.method == "platt":
            logits = logit(p).reshape(-1, 1)
            # Explicitly resolve class 1 column from LogisticRegression.classes_
            idx1 = int(np.where(self._platt_lr.classes_ == 1)[0][0])
            cal_p = self._platt_lr.predict_proba(logits)[:, idx1]
        elif self.method == "beta":
            X_beta = np.column_stack([np.log(p), -np.log(1.0 - p)])
            idx1 = int(np.where(self._beta_lr.classes_ == 1)[0][0])
            cal_p = self._beta_lr.predict_proba(X_beta)[:, idx1]
        elif self.method == "isotonic":
            cal_p = self._isotonic.predict(p)
        elif self.method == "temperature":
            cal_p = expit(logit(p) / self.temperature_)
        else:
            raise RuntimeError(f"Unknown method {self.method}")

        cal_p = np.clip(cal_p, 0.0, 1.0)
        if target_prevalence is not None:
            cal_p = adjust_probabilities_for_prior_shift(
                cal_p,
                source_prevalence=self.calibration_prevalence_,
                target_prevalence=target_prevalence,
            )
        return cal_p
