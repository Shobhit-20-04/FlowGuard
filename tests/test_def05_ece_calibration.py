"""
Tests for DEF-05-ECE: Probability Ordering, Calibration Leakage Prevention,
and Prevalence-Aware Probability Calibration.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.decision.prob_calibrator import (
    PrevalenceAwareProbabilityCalibrator,
    adjust_probabilities_for_prior_shift,
)
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_class_conditional_calibration,
    compute_expected_calibration_error,
    compute_log_loss,
    compute_reliability_diagram_data,
)
from flowguard.models.base_classifier import BaseIntrusionClassifier


class _MockBinaryModel:
    def __init__(self, classes, probs):
        self.classes_ = np.asarray(classes)
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, X):
        return self._probs[: len(X)]


def test_base_classifier_respects_classes_ordering():
    X = pd.DataFrame({"f0": [1.0, 2.0, 3.0]})

    # Standard [0, 1] ordering -> column 1 is attack
    clf_std = BaseIntrusionClassifier.__new__(BaseIntrusionClassifier)
    clf_std.is_fitted = True
    clf_std.model = _MockBinaryModel([0, 1], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]])
    np.testing.assert_allclose(clf_std.predict_proba(X), [0.1, 0.8, 0.6])

    # Reversed [1, 0] ordering -> column 0 is attack!
    clf_rev = BaseIntrusionClassifier.__new__(BaseIntrusionClassifier)
    clf_rev.is_fitted = True
    clf_rev.model = _MockBinaryModel([1, 0], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]])
    np.testing.assert_allclose(clf_rev.predict_proba(X), [0.9, 0.2, 0.4])

    # String ["Attack", "Benign"] ordering -> column 0 is attack!
    clf_str = BaseIntrusionClassifier.__new__(BaseIntrusionClassifier)
    clf_str.is_fitted = True
    clf_str.model = _MockBinaryModel(["Attack", "Benign"], [[0.85, 0.15], [0.05, 0.95], [0.5, 0.5]])
    np.testing.assert_allclose(clf_str.predict_proba(X), [0.85, 0.05, 0.5])


def test_base_classifier_rejects_missing_or_ambiguous_classes():
    X = pd.DataFrame({"f0": [1.0, 2.0]})
    clf_bad = BaseIntrusionClassifier.__new__(BaseIntrusionClassifier)
    clf_bad.is_fitted = True
    clf_bad.model = _MockBinaryModel(["Normal", "Anomaly"], [[0.9, 0.1], [0.2, 0.8]])
    with pytest.raises(ValueError, match="Cannot uniquely identify attack class"):
        clf_bad.predict_proba(X)


def test_calibrator_leakage_and_validation_guards():
    cal = PrevalenceAwareProbabilityCalibrator("platt")
    with pytest.raises(RuntimeError, match="must be fitted"):
        cal.transform(np.array([0.2, 0.8]))

    # Single-class calibration set rejected
    with pytest.raises(ValueError, match="both classes"):
        cal.fit(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0]))

    # Isotonic rejected when sample size is too small
    iso = PrevalenceAwareProbabilityCalibrator("isotonic", min_isotonic_samples=200)
    with pytest.raises(ValueError, match="requires at least 200"):
        iso.fit(np.linspace(0.1, 0.9, 50), np.array([0, 1] * 25))


def test_prior_shift_adjustment_recovers_shifted_posterior():
    # Generate synthetic Bayes-consistent scores: P(Y=1|X) at pi_src=0.25
    rng = np.random.default_rng(42)
    n = 4000
    y_cal = rng.binomial(1, 0.25, size=n)
    # Likelihood ratio from two Gaussians
    x_cal = np.where(y_cal == 1, rng.normal(1.5, 1.0, size=n), rng.normal(0.0, 1.0, size=n))
    # True posterior under pi_src=0.25
    from scipy.stats import norm
    lr_cal = norm.pdf(x_cal, 1.5, 1.0) / norm.pdf(x_cal, 0.0, 1.0)
    p_src_true = (0.25 * lr_cal) / (0.25 * lr_cal + 0.75)

    cal = PrevalenceAwareProbabilityCalibrator("platt").fit(p_src_true, y_cal)

    # Test under pure prior shift pi_tgt=0.05
    y_test = rng.binomial(1, 0.05, size=n)
    x_test = np.where(y_test == 1, rng.normal(1.5, 1.0, size=n), rng.normal(0.0, 1.0, size=n))
    lr_test = norm.pdf(x_test, 1.5, 1.0) / norm.pdf(x_test, 0.0, 1.0)
    p_test_src_scale = (0.25 * lr_test) / (0.25 * lr_test + 0.75)

    p_uncorr = cal.transform(p_test_src_scale, target_prevalence=None)
    p_corr = cal.transform(p_test_src_scale, target_prevalence=0.05)

    ece_uncorr = compute_expected_calibration_error(y_test, p_uncorr, n_bins=15)
    ece_corr = compute_expected_calibration_error(y_test, p_corr, n_bins=15)
    assert ece_corr < ece_uncorr
    assert abs(float(np.mean(p_corr)) - float(np.mean(y_test))) < 0.015


def test_calibration_metrics_and_class_conditional():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.70, 0.85, 0.95])
    aece = compute_adaptive_ece(y, p, n_bins=3)
    ll = compute_log_loss(y, p)
    cc = compute_class_conditional_calibration(y, p, n_bins=5)
    rel = compute_reliability_diagram_data(y, p, n_bins=5)

    assert 0.0 <= aece <= 1.0
    assert ll > 0.0
    assert np.isclose(cc["attack_prevalence"], 0.5)
    assert cc["benign_mean_attack_prob"] < cc["attack_mean_attack_prob"]
    assert len(rel) == 5
