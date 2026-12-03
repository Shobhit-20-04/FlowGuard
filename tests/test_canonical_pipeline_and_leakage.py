"""
Tests for Canonical Feature Pipeline, Cross-Dataset Schema Mapping,
Protocol A/B Splitting, and Data Leakage Prevention.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.data.preprocessor import FlowDataPreprocessor
from flowguard.data.real_datasets import (
    RealDatasetPipeline,
    normalize_attack_label,
    normalize_raw_column_name,
)


def _make_mock_2018_csv(tmp_path) -> str:
    """Creates a realistic mini CSE-CIC-IDS2018 CSV with embedded headers, Inf, NaN, and -1 sentinels."""
    csv_path = tmp_path / "mini_2018.csv"
    rows = [
        "Dst Port,Protocol,Timestamp,Flow Duration,Tot Fwd Pkts,Tot Bwd Pkts,TotLen Fwd Pkts,TotLen Bwd Pkts,Flow Byts/s,Flow Pkts/s,Init Fwd Win Byts,Init Bwd Win Byts,Label",
        "80,6,01/03/2018 01:00:00,1000,10,5,1200,600,1800000,15000,65535,8192,Benign",
        "443,6,01/03/2018 01:01:00,2000,20,10,2400,1200,inf,inf,29200,-1,Benign",
        "22,6,01/03/2018 01:02:00,0,1,0,60,0,NaN,inf,-1,-1,Infilteration",
        # Embedded repeated header row:
        "Dst Port,Protocol,Timestamp,Flow Duration,Tot Fwd Pkts,Tot Bwd Pkts,TotLen Fwd Pkts,TotLen Bwd Pkts,Flow Byts/s,Flow Pkts/s,Init Fwd Win Byts,Init Bwd Win Byts,Label",
        "8080,6,01/03/2018 01:03:00,5000,15,8,900,400,260000,4600,8192,8192,DoS Hulk",
        "53,17,01/03/2018 01:04:00,3000,4,4,200,300,166666,2666,-1,-1,Benign",
        "445,6,01/03/2018 01:05:00,4000,8,6,500,350,212500,3500,8192,8192,Infilteration",
        "80,6,01/03/2018 01:06:00,6000,12,9,1000,700,283333,3500,14600,8192,Benign",
        "80,6,01/03/2018 01:07:00,7000,14,10,1100,800,271428,3428,14600,8192,DoS Hulk",
        "80,6,01/03/2018 01:08:00,8000,16,12,1300,900,275000,3500,14600,8192,Benign",
    ]
    # Add 20 more rows so stratified Protocol B split has sufficient class counts
    for idx in range(10, 30):
        lbl = "DoS Hulk" if idx % 3 == 0 else "Benign"
        rows.append(f"80,6,01/03/2018 01:{idx:02d}:00,{1000+idx*100},10,5,1000,500,200000,3000,14600,8192,{lbl}")
    csv_path.write_text("\n".join(rows), encoding="utf-8")
    return str(csv_path)


def test_cross_dataset_schema_mapping():
    assert normalize_raw_column_name("Total Fwd Packets") == "total_fwd_packets"
    assert normalize_raw_column_name("Tot Fwd Pkts") == "total_fwd_packets"
    assert normalize_raw_column_name("Total Length of Fwd Packets") == "total_fwd_bytes"
    assert normalize_raw_column_name("TotLen Fwd Pkts") == "total_fwd_bytes"
    assert normalize_raw_column_name("Init_Win_bytes_forward") == "init_win_bytes_fwd"
    assert normalize_raw_column_name("Init Fwd Win Byts") == "init_win_bytes_fwd"


def test_label_normalization_never_silently_maps_unknown():
    assert normalize_attack_label("Benign") == "BENIGN"
    assert normalize_attack_label("  BENIGN ") == "BENIGN"
    assert normalize_attack_label("Infilteration") == "ATTACK"
    assert normalize_attack_label("DDoS") == "ATTACK"
    assert normalize_attack_label("UNKNOWN_NEW_CLASS") == "UNKNOWN"
    assert normalize_attack_label("") == "UNKNOWN"
    assert normalize_attack_label(None) == "UNKNOWN"


def test_real_pipeline_strips_headers_and_defers_imputation(tmp_path):
    csv_path = _make_mock_2018_csv(tmp_path)
    pipe = RealDatasetPipeline(raw_data_dir=str(tmp_path), processed_dir=str(tmp_path / "proc"))
    df = pipe.load_and_standardize_csv(csv_path, drop_identifiers=False, preserve_raw_label=True)

    # 29 data rows (1 embedded header stripped)
    assert len(df) == 29
    assert "total_fwd_packets" in df.columns
    assert "total_fwd_bytes" in df.columns
    # Inf and NaN must remain NaN before splitting (no pre-split imputation leakage!)
    assert df["flow_bytes_per_s"].isna().sum() == 2
    assert df["flow_packets_per_s"].isna().sum() == 2
    # -1 sentinel preserved
    assert (df["init_win_bytes_fwd"] == -1).sum() >= 2


def test_protocol_a_temporal_and_protocol_b_unseen_attack(tmp_path):
    csv_path = _make_mock_2018_csv(tmp_path)
    pipe = RealDatasetPipeline(raw_data_dir=str(tmp_path), processed_dir=str(tmp_path / "proc"))
    df = pipe.load_and_standardize_csv(csv_path, drop_identifiers=False, preserve_raw_label=True)

    # Protocol A: Temporal Generalization (drop raw_label before temporal split)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = pipe.prepare_temporal_split(
        df.drop(columns=["raw_label"]), save_to_disk=False
    )
    assert len(X_tr) + len(X_cal) + len(X_te) == 29
    assert X_tr.isna().sum().sum() == 0
    assert X_te.isna().sum().sum() == 0

    # Protocol B: Unseen Attack Generalization (hold out 'Infilteration')
    (Xb_tr, yb_tr), (Xb_cal, yb_cal), (Xb_te, yb_te) = pipe.prepare_unseen_attack_split(
        df, held_out_attacks=["Infilteration"], random_seed=42, save_to_disk=False
    )
    assert len(Xb_tr) > 0 and len(Xb_te) >= 2
    assert Xb_tr.isna().sum().sum() == 0
    assert Xb_te.isna().sum().sum() == 0
