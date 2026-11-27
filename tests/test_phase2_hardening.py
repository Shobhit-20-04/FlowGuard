"""
FlowGuard Phase 2 Hardening Test Suite
======================================

Validates the Phase 2 research hardening improvements:
- ModelArtifactBundle lifecycle, serialization, and feature schema validation
- CalibrationArtifact lifecycle and model compatibility checks
- SDUM physical traffic constraints and non-negativity enforcement
- DataLeakageAuditor diagnostic checks
- Experiment manifest generation
- Deterministic reproducibility guarantees
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flowguard.data.leakage_auditor import DataLeakageAuditor
from flowguard.data.synthetic import SyntheticFlowGenerator
from flowguard.decision.calibrator import CalibrationArtifact, CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.lifecycle import ModelArtifactBundle, create_model_artifact_bundle
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel
from flowguard.utils.manifest import generate_experiment_manifest


@pytest.fixture
def sample_flow_data():
    from flowguard.data.preprocessor import FlowDataPreprocessor
    gen = SyntheticFlowGenerator(seed=42)
    df = gen.generate_flow_batch(n_samples=500, attack_ratio=0.25)
    prep = FlowDataPreprocessor()
    X, y = prep.fit_transform(df)
    return X, y


def test_model_artifact_bundle_save_load_schema_validation(sample_flow_data, tmp_path):
    X, y = sample_flow_data
    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=10)
    clf.fit(X, y)

    bundle = create_model_artifact_bundle(
        classifier=clf,
        X_train=X,
        y_train=y,
        model_type="lightgbm",
        random_seed=42,
        training_time_seconds=0.15,
        train_metrics={"accuracy": 1.0, "log_loss": 0.001},
    )

    bundle_dir = tmp_path / "lightgbm_bundle"
    saved_path = bundle.save(bundle_dir)

    assert (saved_path / "model.joblib").exists()
    assert (saved_path / "model_metadata.json").exists()
    assert (saved_path / "feature_schema.json").exists()
    assert (saved_path / "training_manifest.json").exists()

    loaded_bundle = ModelArtifactBundle.load(bundle_dir)
    assert loaded_bundle.schema_hash == bundle.schema_hash
    assert loaded_bundle.feature_names == bundle.feature_names

    probs = loaded_bundle.predict_proba(X)
    assert len(probs) == len(X)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Test schema incompatibility detection
    X_bad = X.drop(columns=[X.columns[0]])
    with pytest.raises(ValueError, match="Missing 1 features"):
        loaded_bundle.validate_schema(X_bad)


def test_calibration_artifact_compatibility_check(sample_flow_data, tmp_path):
    X, y = sample_flow_data
    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=10)
    clf.fit(X, y)

    bundle = create_model_artifact_bundle(
        classifier=clf,
        X_train=X,
        y_train=y,
        model_type="lightgbm",
        random_seed=42,
        training_time_seconds=0.15,
    )

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=5, random_state=42)
    sdum.fit(X)
    propagator = UncertaintyPropagator(base_classifier=clf, sdum=sdum, n_mc_samples=5)
    risk_profile = propagator.propagate(X.iloc[:50], sampling_rate=0.10)

    calibrator = CostSensitiveThresholdCalibrator(cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
    calibrator.fit(risk_profile, y.iloc[:50])

    artifact = calibrator.to_artifact(
        sampling_rate=0.10,
        model_artifact_identifier="test_model",
        feature_schema_hash=bundle.schema_hash,
    )

    calib_json = tmp_path / "calibration.json"
    artifact.save(calib_json)
    loaded_art = CalibrationArtifact.load(calib_json)

    # Compatible verification
    loaded_art.verify_compatibility(bundle)

    # Tampered verification
    loaded_art.feature_schema_hash = "tampered_hash_12345"
    with pytest.raises(ValueError, match="Model-Calibration Incompatibility"):
        loaded_art.verify_compatibility(bundle)


def test_sdum_physical_constraints_enforcement(sample_flow_data):
    X, _ = sample_flow_data
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42, preserve_correlation=True)
    sdum.fit(X)

    reconstructed_dfs = sdum.reconstruct_flow_ensemble(X, sampling_rate=0.05, n_mc_samples=10)
    assert len(reconstructed_dfs) == 10

    for df_s in reconstructed_dfs:
        # Non-negative counts
        if "total_fwd_packets" in df_s.columns:
            assert np.all(df_s["total_fwd_packets"].values >= 1)
        if "total_bwd_packets" in df_s.columns:
            assert np.all(df_s["total_bwd_packets"].values >= 0)

        # Minimum bytes per packet
        if "total_fwd_bytes" in df_s.columns and "total_fwd_packets" in df_s.columns:
            assert np.all(df_s["total_fwd_bytes"].values >= df_s["total_fwd_packets"].values * 20.0)

        # Duration non-negative
        if "flow_duration" in df_s.columns:
            assert np.all(df_s["flow_duration"].values >= 0.0)

        # Zero NaNs / Infs
        num_vals = df_s.select_dtypes(include=[np.number]).values
        assert not np.isnan(num_vals).any()
        assert not np.isinf(num_vals).any()


def test_data_leakage_auditor_diagnostics():
    auditor = DataLeakageAuditor(data_dir="data/processed")
    summary = auditor.run_full_audit()

    assert summary["overall_status"] in ["PASSED", "WARNING"]
    assert summary["total_checks"] == 8
    assert summary["failed"] == 0
    assert summary["passed"] >= 6


def test_experiment_manifest_generation(tmp_path):
    manifest_path = generate_experiment_manifest(
        experiment_id="TEST-EXP-01",
        output_dir=tmp_path,
        dataset_info={"n_samples": 1000},
        metrics={"accuracy": 0.98},
    )

    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["experiment_id"] == "TEST-EXP-01"
    assert "provenance" in data
    assert "git" in data["provenance"]
    assert "environment" in data["provenance"]


def test_reproducibility_deterministic_outcomes(sample_flow_data):
    X, y = sample_flow_data
    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=10)
    clf.fit(X, y)

    sdum1 = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42)
    sdum1.fit(X)
    prop1 = UncertaintyPropagator(base_classifier=clf, sdum=sdum1, n_mc_samples=10)
    risk1 = prop1.propagate(X.iloc[:20], sampling_rate=0.10)

    sdum2 = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42)
    sdum2.fit(X)
    prop2 = UncertaintyPropagator(base_classifier=clf, sdum=sdum2, n_mc_samples=10)
    risk2 = prop2.propagate(X.iloc[:20], sampling_rate=0.10)

    np.testing.assert_allclose(risk1.risk_mean, risk2.risk_mean, atol=1e-9)
    np.testing.assert_allclose(risk1.risk_variance, risk2.risk_variance, atol=1e-9)
