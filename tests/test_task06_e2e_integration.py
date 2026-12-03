"""
End-to-End Integration Test (Task 6):
Input flows -> Chronological FlowDataLoader -> PacketSamplingSimulator ->
SDUM (DEF-04 + DEF-05) -> BaseIntrusionClassifier -> UncertaintyPropagator ->
CostSensitiveThresholdCalibrator (calibration split) -> SafeThreeWayDecisionEngine ->
Metrics & JSON/CSV export.
"""

import json
import numpy as np
import pandas as pd

from flowguard.data.loader import FlowDataLoader
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.evaluation.metrics import compute_classification_metrics
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def test_end_to_end_flowguard_pipeline_and_export(tmp_path):
    rng = np.random.default_rng(2026)
    n = 180
    is_atk = np.array([0] * 120 + [1] * 60)
    rng.shuffle(is_atk)

    timestamps = [f"01/03/2018 01:{i // 60:02d}:{i % 60:02d}" for i in range(n)]
    fwd_pkts = np.where(is_atk == 1, rng.integers(8, 30, size=n), rng.integers(1, 6, size=n))
    bwd_pkts = np.where(is_atk == 1, rng.integers(4, 15, size=n), rng.integers(0, 4, size=n))
    fwd_bytes = np.where(is_atk == 1, fwd_pkts * rng.uniform(80.0, 200.0, size=n), np.where(rng.random(n) < 0.4, 0.0, fwd_pkts * 40.0))
    bwd_bytes = bwd_pkts * 60.0

    raw_df = pd.DataFrame({
        "timestamp": timestamps,
        "protocol": np.where(is_atk == 1, 6.0, rng.choice([6.0, 17.0], size=n)),
        "total_fwd_packets": fwd_pkts.astype(float),
        "total_bwd_packets": bwd_pkts.astype(float),
        "subflow_fwd_pkts": fwd_pkts.astype(float),
        "subflow_bwd_pkts": bwd_pkts.astype(float),
        "total_fwd_bytes": fwd_bytes.astype(float),
        "total_bwd_bytes": bwd_bytes.astype(float),
        "subflow_fwd_bytes": fwd_bytes.astype(float),
        "subflow_bwd_bytes": bwd_bytes.astype(float),
        "flow_duration": rng.uniform(500.0, 50000.0, size=n),
        "flow_iat_mean": rng.uniform(50.0, 2000.0, size=n),
        "flow_iat_std": rng.uniform(10.0, 500.0, size=n),
        "label": np.where(is_atk == 1, "Infilteration", "Benign"),
    })

    # 1. Chronological split & preprocessing
    loader = FlowDataLoader(processed_dir=str(tmp_path / "proc"), split_strategy="chronological", random_seed=42)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = loader.process_and_partition(raw_df, save_to_disk=True)
    assert loader.split_strategy_used_ == "chronological_timestamp"
    assert (tmp_path / "proc" / "split_manifest.json").exists()

    # 2. Train base classifier + fit SDUM strictly on Train
    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=40).fit(X_tr, y_tr)
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42).fit(X_tr)
    prop = UncertaintyPropagator(base_classifier=clf, sdum=sdum, n_mc_samples=10)

    # 3. Packet sampling on Calibration & Test
    sim_cal = PacketSamplingSimulator(seed=101)
    sim_te = PacketSamplingSimulator(seed=202)
    X_cal_deg = sim_cal.sample_random(X_cal, sampling_rate=0.10, drop_unobserved=False)
    X_te_deg = sim_te.sample_random(X_te, sampling_rate=0.10, drop_unobserved=False)

    # 4. Monte Carlo propagation
    cal_prof = prop.propagate(X_cal_deg, sampling_rate=0.10, random_state=101)
    te_prof = prop.propagate(X_te_deg, sampling_rate=0.10, random_state=202)
    assert cal_prof.raw_risk_matrix.shape == (len(X_cal), 10)
    assert te_prof.raw_risk_matrix.shape == (len(X_te), 10)

    # 5. Calibrate SAFE-3WD strictly on Calibration & evaluate on Test
    calibrator = CostSensitiveThresholdCalibrator(cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, min_coverage=0.10, grid_steps=8)
    calibrator.fit(cal_prof, y_cal.values)
    engine = calibrator.create_calibrated_engine()
    dec = engine.decide(te_prof)
    ev = engine.evaluate(te_prof, y_te.values, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
    cls_m = compute_classification_metrics(y_te.values, (te_prof.risk_mean >= 0.5).astype(int), y_prob=te_prof.risk_mean)

    # 6. Consistency & export
    assert len(dec.decisions) == len(X_te)
    assert ev["total_samples"] == len(X_te)
    assert np.isclose(ev["coverage"] + ev["investigation_rate"], 1.0)
    assert np.isfinite(cls_m["expected_calibration_error"])
    assert np.isfinite(ev["normalized_cost_per_flow"])

    out_json = tmp_path / "e2e_summary.json"
    out_json.write_text(json.dumps({"selective": ev, "classification": cls_m}, indent=2), encoding="utf-8")
    dec.to_dataframe().to_csv(tmp_path / "e2e_decisions.csv", index=False)
    assert out_json.exists() and (tmp_path / "e2e_decisions.csv").exists()
