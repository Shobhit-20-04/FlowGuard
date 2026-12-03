"""Regression tests for defects identified during the comprehensive FlowGuard audit."""

import numpy as np
from flowguard.evaluation.metrics import compute_classification_metrics


def test_classification_metrics_reports_finite_ece():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6])
    y_pred = (y_prob >= 0.5).astype(int)
    m = compute_classification_metrics(y_true, y_pred, y_prob=y_prob)
    assert "expected_calibration_error" in m
    assert np.isfinite(m["expected_calibration_error"])
    assert 0.0 <= m["expected_calibration_error"] <= 1.0
