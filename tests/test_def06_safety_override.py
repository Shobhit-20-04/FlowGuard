"""
DEF-06 Regression & Safety-Override Test Suite
==============================================
Covers all mandatory Phase 7 edge cases, safety guarantees, capacity overflow,
priority ranking, serialization, and leakage-free calibration.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.decision.domain_shift_safe_3wd import DomainShiftAwareSafe3WD
from flowguard.decision.safety_override_safe_3wd import (
    SafetyOverrideCalibrator,
    SafetyOverrideSafe3WD,
)
from flowguard.uncertainty.propagator import RiskProfile
from flowguard.uncertainty.shift_detector import (
    SourceOnlyNoveltyDetector,
    UnsupervisedShiftDetector,
)


def _make_rp(means, vars_=None):
    r_mean = np.asarray(means, dtype=np.float64)
    r_var = np.full_like(r_mean, 0.01) if vars_ is None else np.asarray(vars_, dtype=np.float64)
    r_std = np.sqrt(np.maximum(0.0, r_var))
    r_min = np.clip(r_mean - r_std, 0.0, 1.0)
    r_max = np.clip(r_mean + r_std, 0.0, 1.0)
    return RiskProfile(
        risk_min=r_min,
        risk_max=r_max,
        risk_mean=r_mean,
        risk_variance=r_var,
        risk_std=r_std,
        risk_spread=r_max - r_min,
        risk_median=r_mean,
        raw_risk_matrix=r_mean[:, None],
    )


def test_zero_investigation_capacity():
    rp = _make_rp([0.02, 0.50, 0.75, 0.98], [0.001, 0.01, 0.01, 0.001])
    eng = SafetyOverrideSafe3WD(capacity_budget=0.0)
    res = eng.decide(rp)
    # 0.02 -> BENIGN, 0.98 -> ATTACK, 0.50 & 0.75 -> OVERFLOW (never BENIGN!)
    assert list(res.decisions) == ["BENIGN", "OVERFLOW", "OVERFLOW", "ATTACK"]
    assert list(res.numeric_decisions) == [0, 3, 3, 1]
    assert list(res.accepted_predictions) == [0, -1, -1, 1]
    assert res.actual_investigation_rate == 0.0
    assert res.requested_investigation_rate == 0.5
    assert res.overflow_rate == 0.5
    assert res.constraint_satisfied is False


def test_full_investigation_capacity():
    rp = _make_rp([0.02, 0.50, 0.75, 0.98], [0.001, 0.01, 0.01, 0.001])
    eng = SafetyOverrideSafe3WD(capacity_budget=1.0)
    res = eng.decide(rp)
    assert list(res.decisions) == ["BENIGN", "INVESTIGATE", "INVESTIGATE", "ATTACK"]
    assert res.overflow_count == 0
    assert res.constraint_satisfied is True


def test_capacity_exactly_equal_to_demand():
    rp = _make_rp([0.02, 0.50, 0.75, 0.98], [0.001, 0.01, 0.01, 0.001])
    eng = SafetyOverrideSafe3WD(capacity_budget=0.50)
    res = eng.decide(rp)
    assert list(res.decisions) == ["BENIGN", "INVESTIGATE", "INVESTIGATE", "ATTACK"]
    assert res.overflow_count == 0
    assert res.constraint_satisfied is True
    assert res.actual_investigation_rate == pytest.approx(0.50)


def test_capacity_exceeded_and_high_risk_competing():
    # 4 flows all in Stage A INVESTIGATE: two high-risk attacks (0.78, 0.74) and two lower (0.30, 0.40)
    rp = _make_rp([0.30, 0.74, 0.40, 0.78], [0.01, 0.01, 0.01, 0.01])
    eng = SafetyOverrideSafe3WD(capacity_budget=0.50, priority_strategy="safety_hierarchy")
    res = eng.decide(rp)
    assert res.constraint_satisfied is False
    assert res.overflow_count == 2
    # The two high-risk flows (idx 1 and idx 3) must retain INVESTIGATE; idx 0 and 2 must be OVERFLOW
    assert res.decisions[1] == "INVESTIGATE"
    assert res.decisions[3] == "INVESTIGATE"
    assert res.decisions[0] == "OVERFLOW"
    assert res.decisions[2] == "OVERFLOW"
    assert res.high_risk_retention_rate == pytest.approx(1.0)


def test_uncertain_benign_looking_flows_not_accepted():
    # Low risk_mean (0.05), but high variance (0.35 > 0.20) -> must NOT become BENIGN
    rp = _make_rp([0.05, 0.05], [0.35, 0.001])
    eng = SafetyOverrideSafe3WD(capacity_budget=0.0)
    res = eng.decide(rp)
    assert res.decisions[0] == "OVERFLOW"
    assert res.accepted_predictions[0] == -1
    assert res.decisions[1] == "BENIGN"


def test_extreme_shift_scores_positive_and_negative():
    rp = _make_rp([0.05, 0.05, 0.05], [0.001, 0.001, 0.001])
    # Negative shift score must be clipped to >= 0 (never shrink uncertainty); huge shift routes to INVESTIGATE/OVERFLOW
    eng = SafetyOverrideSafe3WD(capacity_budget=1.0, shift_threshold=4.0)
    res = eng.decide(rp, shift_scores=np.array([-100.0, 1e6, 0.0]))
    assert res.decisions[0] == "BENIGN"
    assert res.decisions[1] == "INVESTIGATE"
    assert res.decisions[2] == "BENIGN"

    # DomainShiftAwareSafe3WD must also clip negative shift scores safely
    d5 = DomainShiftAwareSafe3WD(shift_threshold=4.0)
    res5 = d5.decide(rp, shift_scores=np.array([-100.0, 1e6, 0.0]))
    assert list(res5.decisions) == ["BENIGN", "INVESTIGATE", "BENIGN"]


def test_nan_and_infinite_values_route_to_investigate_never_benign():
    rp = _make_rp([np.nan, 0.05, 0.05, 0.05], [0.001, np.inf, 0.001, 0.001])
    eng = SafetyOverrideSafe3WD(capacity_budget=1.0)
    res = eng.decide(rp, shift_scores=np.array([0.0, 0.0, np.nan, np.inf]))
    assert all(d == "INVESTIGATE" for d in res.decisions)
    assert all(p == -1 for p in res.accepted_predictions)


def test_empty_and_single_flow_input():
    rp_empty = _make_rp([], [])
    eng = SafetyOverrideSafe3WD(capacity_budget=0.25)
    res_empty = eng.decide(rp_empty)
    assert len(res_empty.decisions) == 0
    assert res_empty.constraint_satisfied is True

    rp_single = _make_rp([0.50], [0.01])
    res_single = eng.decide(rp_single)
    assert list(res_single.decisions) == ["OVERFLOW"]  # floor(0.25 * 1) = 0 slots
    assert res_single.constraint_satisfied is False


def test_invalid_risk_variance_and_invalid_thresholds():
    rp_neg_var = _make_rp([0.50], [-0.05])
    eng = SafetyOverrideSafe3WD()
    with pytest.raises(ValueError, match="negative"):
        eng.decide(rp_neg_var)

    with pytest.raises(ValueError):
        SafetyOverrideSafe3WD(tau_safe=0.85, tau_attack=0.70)
    with pytest.raises(ValueError):
        SafetyOverrideSafe3WD(capacity_budget=1.5)
    with pytest.raises(ValueError):
        SafetyOverrideSafe3WD(max_acceptable_variance=-0.1)
    with pytest.raises(ValueError):
        DomainShiftAwareSafe3WD(tau_safe=0.0, tau_attack=0.8)


def test_reproducibility_and_serialization(tmp_path):
    rng = np.random.default_rng(42)
    r_mean = rng.uniform(0.0, 1.0, size=100)
    y_cal = (r_mean > 0.5).astype(np.int32)
    rp = _make_rp(r_mean, np.full(100, 0.01))

    c1 = SafetyOverrideCalibrator(capacity_budget=0.25, grid_steps=5, random_state=42).fit(rp, y_cal)
    c2 = SafetyOverrideCalibrator(capacity_budget=0.25, grid_steps=5, random_state=42).fit(rp, y_cal)
    assert c1.optimal_params_ == c2.optimal_params_
    assert c1.best_cost_ == pytest.approx(c2.best_cost_)

    save_path = tmp_path / "safety_override_cal.json"
    c1.save(save_path)
    c_loaded = SafetyOverrideCalibrator.load(save_path)
    assert c_loaded.optimal_params_ == c1.optimal_params_
    assert np.array_equal(c_loaded.create_engine().decide(rp).numeric_decisions, c1.create_engine().decide(rp).numeric_decisions)


def test_no_target_label_leakage_in_detectors():
    rng = np.random.default_rng(7)
    X_src = pd.DataFrame(rng.normal(0.0, 1.0, size=(200, 4)), columns=["f1", "f2", "f3", "f4"])
    X_tgt = pd.DataFrame(rng.normal(3.0, 1.0, size=(50, 4)), columns=["f1", "f2", "f3", "f4"])

    det = UnsupervisedShiftDetector(random_state=7).fit(X_src)
    scores = det.score_flows(X_tgt)
    assert len(scores) == 50
    assert np.mean(scores) > 0.5

    nov = SourceOnlyNoveltyDetector(method="isolation_forest", random_state=7).fit(X_src)
    nov_scores = nov.score_flows(X_tgt)
    assert len(nov_scores) == 50


def test_confusion_accounting_and_cost_component_invariants():
    # 6 flows: 3 attacks (indices 1,3,5) and 3 benign (indices 0,2,4)
    # idx 0: 0.02 (ben -> BENIGN)
    # idx 1: 0.98 (atk -> ATTACK)
    # idx 2: 0.30 (ben -> demand -> OVERFLOW at cap=0.25 -> 1 slot)
    # idx 3: 0.78 (atk -> demand -> INVESTIGATE, highest priority)
    # idx 4: 0.03 (ben -> BENIGN)
    # idx 5: 0.45 (atk -> demand -> OVERFLOW)
    rp = _make_rp([0.02, 0.98, 0.30, 0.78, 0.03, 0.45], [0.001, 0.001, 0.01, 0.01, 0.001, 0.01])
    y_true = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    eng = SafetyOverrideSafe3WD(capacity_budget=0.25, priority_strategy="safety_hierarchy")
    res = eng.decide(rp)
    ev = eng.evaluate_decisions(res, y_true, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, cost_ov=2.0)

    assert ev["total_samples"] == 6
    assert ev["total_attacks"] == 3
    assert ev["total_benign"] == 3
    assert (
        ev["tp_attack_to_attack"]
        + ev["fn_attack_to_benign"]
        + ev["attack_to_investigate"]
        + ev["attack_to_overflow"]
        == ev["total_attacks"]
    )
    assert (
        ev["fp_benign_to_attack"]
        + ev["tn_benign_to_benign"]
        + ev["benign_to_investigate"]
        + ev["benign_to_overflow"]
        == ev["total_benign"]
    )
    assert ev["tp_attack_to_attack"] == 1
    assert ev["attack_to_investigate"] == 1
    assert ev["attack_to_overflow"] == 1
    assert ev["fn_attack_to_benign"] == 0
    assert ev["attack_capture_rate"] == pytest.approx(2.0 / 3.0)
    assert ev["unresolved_attack_rate"] == pytest.approx(1.0 / 3.0)
    assert ev["attack_capture_rate"] + ev["unresolved_attack_rate"] == pytest.approx(1.0)
    assert (
        ev["cost_fn_component"]
        + ev["cost_fp_component"]
        + ev["cost_inv_component"]
        + ev["cost_ov_component"]
        == pytest.approx(ev["operational_cost"])
    )

