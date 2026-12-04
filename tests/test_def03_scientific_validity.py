"""
Tests for DEF-03: Capacity-Constrained SAFE-3WD Calibration, Leakage Control,
Grouped Capture Separation, and Single-Packet IAT Non-Identifiability.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.decision.calibrator import CapacityConstrainedThresholdCalibrator
from flowguard.evaluation.metrics import compute_selective_metrics
from flowguard.sampling.pcap_sampler import ParsedPacket, export_bidirectional_flows
from flowguard.uncertainty.propagator import RiskProfile


def _make_risk_profile(means: np.ndarray, stds: np.ndarray) -> RiskProfile:
    rng = np.random.default_rng(42)
    mat = np.clip(means[:, None] + stds[:, None] * rng.normal(size=(len(means), 20)), 0.0, 1.0)
    return RiskProfile(
        risk_min=np.min(mat, axis=1),
        risk_max=np.max(mat, axis=1),
        risk_mean=np.mean(mat, axis=1),
        risk_variance=np.var(mat, axis=1),
        risk_std=np.std(mat, axis=1),
        risk_spread=np.max(mat, axis=1) - np.min(mat, axis=1),
        risk_median=np.median(mat, axis=1),
        raw_risk_matrix=mat,
        risk_q05=np.percentile(mat, 5.0, axis=1),
        risk_q95=np.percentile(mat, 95.0, axis=1),
        alpha_confidence=0.90,
        risk_q_low=np.percentile(mat, 5.0, axis=1),
        risk_q_high=np.percentile(mat, 95.0, axis=1),
    )


def test_capacity_constrained_calibrator_enforces_budget_and_guards():
    cal = CapacityConstrainedThresholdCalibrator(max_investigation_rate=0.25)
    with pytest.raises(RuntimeError, match="must be fitted"):
        cal.create_calibrated_engine()

    rng = np.random.default_rng(123)
    y_cal = np.array([0] * 150 + [1] * 50, dtype=np.int32)
    means = np.where(y_cal == 1, rng.uniform(0.55, 0.95, size=200), rng.uniform(0.05, 0.45, size=200))
    stds = rng.uniform(0.05, 0.20, size=200)
    rp_cal = _make_risk_profile(means, stds)

    cal.fit(rp_cal, y_cal)
    assert cal.constraint_satisfied_ is True
    assert cal.calibration_investigation_rate_ <= 0.25 + 1e-9

    eng = cal.create_calibrated_engine()
    res = eng.decide(rp_cal)
    sel = compute_selective_metrics(y_cal, res.decisions, res.accepted_predictions)
    assert sel["investigation_rate"] <= 0.25 + 1e-9
    assert np.isclose(sel["coverage"] + sel["investigation_rate"], 1.0)


def test_single_packet_flow_iat_is_zero_and_non_identifiable():
    pkt = ParsedPacket(
        timestamp_us=1_000_000.0,
        src_ip="10.0.0.1",
        dst_ip="10.0.0.2",
        src_port=12345,
        dst_port=80,
        protocol=6,
        length_bytes=74,
        payload_bytes=20,
        header_bytes=40,
        tcp_flags=0x10,
        raw_header=b"\x00" * 16,
        raw_payload=b"\x00" * 74,
    )
    df = export_bidirectional_flows([pkt])
    assert len(df) == 1
    assert df["total_fwd_packets"].iloc[0] + df["total_bwd_packets"].iloc[0] == 1
    assert df["flow_iat_mean"].iloc[0] == 0.0
    assert df["flow_duration"].iloc[0] == 0.0


def test_leakage_control_feature_set_excludes_capture_fingerprints():
    from experiments.run_def03_scientific_audit import ALL_14_FEATURES, LEAKAGE_CTRL_11_FEATURES

    assert "protocol" in ALL_14_FEATURES
    for forbidden in ("protocol", "fwd_header_len", "bwd_header_len"):
        assert forbidden not in LEAKAGE_CTRL_11_FEATURES
