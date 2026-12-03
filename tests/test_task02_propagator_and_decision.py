"""
Regression tests for Task 2: Uncertainty Propagation & SAFE-3WD Decision Audit.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def _make_sdum():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "protocol": rng.choice([6.0, 17.0], size=80),
        "total_fwd_packets": rng.integers(1, 20, size=80).astype(float),
        "total_bwd_packets": rng.integers(0, 10, size=80).astype(float),
        "total_fwd_bytes": rng.uniform(0.0, 2000.0, size=80),
        "total_bwd_bytes": rng.uniform(0.0, 2000.0, size=80),
        "flow_duration": rng.uniform(100.0, 10000.0, size=80),
    })
    return SamplingDistortionUncertaintyModel(n_mc_samples=5, random_state=42).fit(df)


class _DummyClf:
    def __init__(self, classes, probs_fn):
        if classes is not None:
            self.classes_ = np.array(classes)
        self._fn = probs_fn

    def predict_proba(self, X):
        return self._fn(X)


def test_propagator_respects_classes_ordering():
    sdum = _make_sdum()
    X = pd.DataFrame({
        "protocol": [6.0, 17.0],
        "total_fwd_packets": [2.0, 5.0],
        "total_bwd_packets": [1.0, 3.0],
        "total_fwd_bytes": [100.0, 400.0],
        "total_bwd_bytes": [50.0, 200.0],
        "flow_duration": [1000.0, 3000.0],
    })

    # Fixed deterministic probability function based on row index / total_fwd_packets
    def p_atk_fn(df):
        return np.clip(df["total_fwd_packets"].values / 100.0, 0.0, 1.0)

    clf_01 = _DummyClf([0, 1], lambda df: np.column_stack([1.0 - p_atk_fn(df), p_atk_fn(df)]))
    clf_10 = _DummyClf([1, 0], lambda df: np.column_stack([p_atk_fn(df), 1.0 - p_atk_fn(df)]))
    clf_str = _DummyClf(["ATTACK", "BENIGN"], lambda df: np.column_stack([p_atk_fn(df), 1.0 - p_atk_fn(df)]))

    prof_01 = UncertaintyPropagator(clf_01, sdum, n_mc_samples=6).propagate(X, 0.20, random_state=99)
    prof_10 = UncertaintyPropagator(clf_10, sdum, n_mc_samples=6).propagate(X, 0.20, random_state=99)
    prof_str = UncertaintyPropagator(clf_str, sdum, n_mc_samples=6).propagate(X, 0.20, random_state=99)

    assert np.allclose(prof_01.raw_risk_matrix, prof_10.raw_risk_matrix)
    assert np.allclose(prof_01.raw_risk_matrix, prof_str.raw_risk_matrix)


def test_propagator_rejects_missing_classes_nonbinary_and_bad_probs():
    sdum = _make_sdum()
    X = pd.DataFrame({
        "protocol": [6.0],
        "total_fwd_packets": [2.0],
        "total_bwd_packets": [1.0],
        "total_fwd_bytes": [100.0],
        "total_bwd_bytes": [50.0],
        "flow_duration": [1000.0],
    })

    clf_no_cls = _DummyClf(None, lambda df: np.tile([0.2, 0.8], (len(df), 1)))
    with pytest.raises(ValueError, match="missing valid 2-element classes_"):
        UncertaintyPropagator(clf_no_cls, sdum, n_mc_samples=3).propagate(X, 0.5)

    clf_3cls = _DummyClf([0, 1, 2], lambda df: np.tile([0.2, 0.5, 0.3], (len(df), 1)))
    with pytest.raises(ValueError, match="Only binary classifiers"):
        UncertaintyPropagator(clf_3cls, sdum, n_mc_samples=3).propagate(X, 0.5)

    clf_nan = _DummyClf([0, 1], lambda df: np.tile([np.nan, 0.5], (len(df), 1)))
    with pytest.raises(ValueError, match="NaN or infinite"):
        UncertaintyPropagator(clf_nan, sdum, n_mc_samples=3).propagate(X, 0.5)

    clf_oob = _DummyClf([0, 1], lambda df: np.tile([-0.5, 1.5], (len(df), 1)))
    with pytest.raises(ValueError, match="out-of-range"):
        UncertaintyPropagator(clf_oob, sdum, n_mc_samples=3).propagate(X, 0.5)


def test_propagator_empty_single_sample_and_order_independence():
    sdum = _make_sdum()
    clf = _DummyClf([0, 1], lambda df: np.column_stack([np.full(len(df), 0.7), np.full(len(df), 0.3)]))
    prop = UncertaintyPropagator(clf, sdum, n_mc_samples=4)

    empty_df = pd.DataFrame(columns=["protocol", "total_fwd_packets", "total_bwd_packets", "total_fwd_bytes", "total_bwd_bytes", "flow_duration"])
    prof_empty = prop.propagate(empty_df, sampling_rate=0.10)
    assert len(prof_empty.risk_mean) == 0
    assert prof_empty.raw_risk_matrix.shape == (0, 4)

    one_df = pd.DataFrame({
        "protocol": [6.0], "total_fwd_packets": [3.0], "total_bwd_packets": [1.0],
        "total_fwd_bytes": [120.0], "total_bwd_bytes": [40.0], "flow_duration": [500.0],
    })
    prof_s1 = prop.propagate(one_df, sampling_rate=0.10, n_mc_samples=1, random_state=77)
    assert prof_s1.raw_risk_matrix.shape == (1, 1)
    assert prof_s1.risk_variance[0] == 0.0

    # Order independence when random_state is passed explicitly
    p_a = prop.propagate(one_df, sampling_rate=0.10, random_state=123)
    _ = prop.propagate(one_df, sampling_rate=0.50, random_state=999)
    p_b = prop.propagate(one_df, sampling_rate=0.10, random_state=123)
    assert np.allclose(p_a.raw_risk_matrix, p_b.raw_risk_matrix)


def test_calibrator_infeasible_coverage_and_validation():
    r_min = np.array([0.4, 0.45, 0.42, 0.48])
    r_max = np.array([0.6, 0.65, 0.62, 0.68])
    prof = RiskProfile(
        risk_min=r_min, risk_max=r_max, risk_mean=0.5 * (r_min + r_max),
        risk_variance=np.full(4, 0.01), risk_std=np.full(4, 0.1),
        risk_spread=r_max - r_min, risk_median=0.5 * (r_min + r_max),
        raw_risk_matrix=np.column_stack([r_min, r_max]),
    )
    cal = CostSensitiveThresholdCalibrator(min_coverage=0.95, grid_steps=5)
    cal.fit(prof, np.array([0, 1, 0, 1]))
    assert cal.constraint_satisfied_ is False

    with pytest.raises(ValueError, match="empty"):
        cal.fit(prof, np.array([]))
    with pytest.raises(ValueError, match="binary"):
        cal.fit(prof, np.array([0, 1, 2, 0]))
    with pytest.raises((ValueError, AssertionError)):
        SafeThreeWayDecisionEngine(tau_safe=0.9, tau_attack=0.2)
