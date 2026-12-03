"""
Regression tests for Task 3: Data Pipeline, Temporal Splitting, Schema & Leakage Audit.
"""

import json
import numpy as np
import pandas as pd
import pytest

from flowguard.data.loader import FlowDataLoader
from flowguard.data.real_datasets import CSE_CIC_IDS_2018_FILES, RealDatasetPipeline
from flowguard.models.baselines import DeterministicRescalingBaseline
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def test_verify_dataset_availability_rejects_unrelated_and_empty_csvs(tmp_path):
    # Unrelated CSV must NOT mark dataset as available
    (tmp_path / "unrelated_manifest.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    # Empty expected CSV must be flagged as empty and NOT counted as available
    sub = tmp_path / "CSE-CIC-IDS2018" / "flow_csv"
    sub.mkdir(parents=True)
    (sub / CSE_CIC_IDS_2018_FILES[0]).write_text("", encoding="utf-8")

    pipe = RealDatasetPipeline(raw_data_dir=str(tmp_path))
    st = pipe.verify_dataset_availability("cse-cic-ids2018")
    assert st["available"] is False
    assert st["is_complete"] is False
    assert st["is_partial"] is False
    assert len(st["empty_files"]) == 1
    assert len(st["unexpected_csvs"]) == 1

    # Add 1 valid expected CSV -> available=True, is_partial=True, is_complete=False
    (sub / CSE_CIC_IDS_2018_FILES[1]).write_text("Dst Port,Label\n80,Benign\n", encoding="utf-8")
    st2 = pipe.verify_dataset_availability("cse-cic-ids2018")
    assert st2["available"] is True
    assert st2["is_partial"] is True
    assert st2["is_complete"] is False
    assert st2["total_files_found"] == 1


def test_chronological_split_dayfirst_quarantine_and_fallback(tmp_path):
    # 1. Valid DD/MM/YYYY timestamps + 1 invalid timestamp row
    df = pd.DataFrame({
        "timestamp": [
            "01/03/2018 01:00:00", "01/03/2018 01:00:00",
            "02/03/2018 01:00:00", "03/03/2018 01:00:00",
            "04/03/2018 01:00:00", "05/03/2018 01:00:00",
            "BAD_TIMESTAMP",
        ],
        "total_fwd_packets": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 99.0],
        "total_fwd_bytes": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 999.0],
        "label": ["Benign", "Benign", "Benign", "DDoS", "Benign", "DDoS", "DDoS"],
    })
    loader = FlowDataLoader(processed_dir=str(tmp_path / "proc"), split_strategy="chronological")
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = loader.process_and_partition(df, save_to_disk=True)

    assert loader.split_strategy_used_ == "chronological_timestamp"
    assert loader.quarantined_count_ == 1
    assert len(X_tr) + len(X_cal) + len(X_te) == 6  # Quarantined row excluded from all splits
    assert (tmp_path / "proc" / "split_manifest.json").exists()
    manifest = json.loads((tmp_path / "proc" / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["split_strategy_used"] == "chronological_timestamp"
    assert manifest["quarantined_count"] == 1

    # 2. Missing timestamp column -> explicit sequential_fallback
    df_nots = df.drop(columns=["timestamp"]).iloc[:6].copy()
    loader2 = FlowDataLoader(processed_dir=str(tmp_path / "proc2"), split_strategy="chronological")
    loader2.process_and_partition(df_nots, save_to_disk=False)
    assert loader2.split_strategy_used_ == "sequential_fallback"


def test_subflow_pkts_canonical_consistency():
    train = pd.DataFrame({
        "protocol": [6.0, 6.0, 17.0, 6.0],
        "total_fwd_packets": [2.0, 5.0, 1.0, 10.0],
        "total_bwd_packets": [1.0, 3.0, 0.0, 5.0],
        "subflow_fwd_pkts": [2.0, 5.0, 1.0, 10.0],
        "subflow_bwd_pkts": [1.0, 3.0, 0.0, 5.0],
        "total_fwd_bytes": [0.0, 400.0, 40.0, 1000.0],
        "total_bwd_bytes": [0.0, 200.0, 0.0, 500.0],
        "flow_duration": [100.0, 2000.0, 50.0, 5000.0],
    })
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=3, random_state=42).fit(train)
    obs = train.iloc[[0]].copy()
    obs["total_fwd_packets"] = 1.0
    obs["subflow_fwd_pkts"] = 1.0
    ens = sdum.reconstruct_flow_ensemble(obs, sampling_rate=0.20, n_mc_samples=3)
    for df_s in ens:
        assert np.array_equal(df_s["subflow_fwd_pkts"].values, df_s["total_fwd_packets"].values)
        assert np.array_equal(df_s["subflow_bwd_pkts"].values, df_s["total_bwd_packets"].values)

    b2 = DeterministicRescalingBaseline(base_model=None).impute(obs, sampling_rate=0.20)
    assert np.isclose(b2["subflow_fwd_pkts"].iloc[0], b2["total_fwd_packets"].iloc[0])
