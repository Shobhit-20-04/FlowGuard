"""
Tests for DEF-05: Unsupervised Shift Detection, Beta Calibration,
Calibration Slope/Intercept, and Domain-Shift-Aware SAFE-3WD.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.decision.domain_shift_safe_3wd import (
    DomainShiftAwareCalibrator,
    DomainShiftAwareSafe3WD,
)
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.evaluation.metrics import compute_calibration_slope_intercept, compute_selective_metrics
from flowguard.uncertainty.propagator import RiskProfile
from flowguard.uncertainty.shift_detector import UnsupervisedShiftDetector


def _make_rp(means: np.ndarray, stds: np.ndarray) -> RiskProfile:
    rng = np.random.default_rng(7)
    mat = np.clip(means[:, None] + stds[:, None] * rng.normal(size=(len(means), 20)), 0.0, 1.0)
    return RiskProfile(
        risk_min=np.min(mat, axis=1), risk_max=np.max(mat, axis=1),
        risk_mean=np.mean(mat, axis=1), risk_variance=np.var(mat, axis=1),
        risk_std=np.std(mat, axis=1), risk_spread=np.max(mat, axis=1) - np.min(mat, axis=1),
        risk_median=np.median(mat, axis=1), raw_risk_matrix=mat,
        risk_q05=np.percentile(mat, 5.0, axis=1), risk_q95=np.percentile(mat, 95.0, axis=1),
        alpha_confidence=0.90, risk_q_low=np.percentile(mat, 5.0, axis=1), risk_q_high=np.percentile(mat, 95.0, axis=1),
    )


def test_unsupervised_shift_detector_source_only_and_reproducible():
    rng = np.random.default_rng(42)
    X_src = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 500), "f2": rng.normal(10.0, 2.0, 500)})
    X_tgt_same = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 200), "f2": rng.normal(10.0, 2.0, 200)})
    X_tgt_shift = pd.DataFrame({"f1": rng.normal(5.0, 1.0, 200), "f2": rng.normal(30.0, 2.0, 200)})

    det = UnsupervisedShiftDetector(reference_quantile=0.95, random_state=42)
    with pytest.raises(RuntimeError, match="must be fitted"):
        det.score_flows(X_tgt_same)

    det.fit(X_src)
    s_same = det.score_flows(X_tgt_same)
    s_shift = det.score_flows(X_tgt_shift)
    assert np.all(s_same >= 0.0)
    assert float(np.mean(s_shift)) > float(np.mean(s_same))

    diag_shift = det.diagnose_batch(X_tgt_shift)
    assert diag_shift["mean_ks_stat"] > 0.5
    assert diag_shift["flagged_shift_fraction"] > 0.5


def test_beta_calibration_and_slope_intercept():
    rng = np.random.default_rng(123)
    p = rng.uniform(0.05, 0.95, size=500)
    y = rng.binomial(1, p)
    bcal = PrevalenceAwareProbabilityCalibrator("beta").fit(p, y)
    p_cal = bcal.transform(p)
    assert np.all((p_cal >= 0.0) & (p_cal <= 1.0))

    si = compute_calibration_slope_intercept(y, p_cal)
    assert np.isfinite(si["calibration_slope"]) and 0.5 < si["calibration_slope"] < 1.5
    assert np.isfinite(si["calibration_intercept"]) and abs(si["calibration_intercept"]) < 0.5


def test_domain_shift_aware_safe3wd_and_calibrator_budget():
    rng = np.random.default_rng(99)
    y_cal = np.array([0] * 150 + [1] * 50, dtype=np.int32)
    means = np.where(y_cal == 1, rng.uniform(0.6, 0.95, 200), rng.uniform(0.05, 0.4, 200))
    rp_cal = _make_rp(means, rng.uniform(0.05, 0.15, 200))
    shift_cal = rng.uniform(0.0, 2.0, 200)

    cal = DomainShiftAwareCalibrator(max_investigation_rate=0.25, grid_steps=10).fit(rp_cal, y_cal, shift_cal)
    assert cal.constraint_satisfied_ is True
    eng = cal.create_engine()
    res = eng.decide(rp_cal, shift_cal)
    sel = compute_selective_metrics(y_cal, res.decisions, res.accepted_predictions)
    assert sel["investigation_rate"] <= 0.25 + 1e-9

    # Extreme shift score triggers INVESTIGATE on explicit DomainShiftAwareSafe3WD
    eng_strict = DomainShiftAwareSafe3WD(tau_safe=0.3, tau_attack=0.7, shift_threshold=3.0)
    rp_one = _make_rp(np.array([0.05, 0.05]), np.array([0.01, 0.01]))
    res_one = eng_strict.decide(rp_one, np.array([0.5, 10.0]))
    assert res_one.decisions[0] == "BENIGN"
    assert res_one.decisions[1] == "INVESTIGATE"
