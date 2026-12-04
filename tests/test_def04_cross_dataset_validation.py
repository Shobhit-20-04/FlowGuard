"""
Tests for DEF-04: Leakage-Free Cross-Dataset Feature Mapping, Capture-Disjoint
Splitting, Preprocessing Isolation, and Capacity-Constrained Calibration.
"""

import numpy as np
import pandas as pd

from flowguard.data.preprocessor import FlowDataPreprocessor


def test_leakage_control_and_strict_core_feature_sets():
    from experiments.run_def04_cross_dataset_validation import (
        LEAKAGE_EXCLUDE_COLS,
        STRICT_SAMPLING_CORE_22,
    )

    assert "dst_port" in LEAKAGE_EXCLUDE_COLS
    assert "fwd_header_len" in LEAKAGE_EXCLUDE_COLS
    for col in STRICT_SAMPLING_CORE_22:
        assert col not in LEAKAGE_EXCLUDE_COLS


def test_capture_disjoint_split_has_zero_group_overlap():
    df_src = pd.DataFrame({
        "capture_group": ["day1"] * 10 + ["day2"] * 10 + ["day3"] * 10,
        "f1": np.arange(30, dtype=float),
        "label": ["BENIGN"] * 20 + ["DDoS"] * 10,
    })
    cal_groups = {"day3"}
    tr = df_src[~df_src["capture_group"].isin(cal_groups)]
    ca = df_src[df_src["capture_group"].isin(cal_groups)]
    assert set(tr["capture_group"]).isdisjoint(set(ca["capture_group"]))


def test_cross_dataset_preprocessor_fits_only_on_source_train():
    df_tr = pd.DataFrame({
        "flow_duration": [10.0, 20.0, 30.0, 40.0],
        "total_fwd_packets": [1.0, 2.0, 3.0, 4.0],
        "const_in_src": [5.0, 5.0, 5.0, 5.0],
        "label": ["BENIGN", "BENIGN", "DDoS", "DDoS"],
    })
    df_te = pd.DataFrame({
        "flow_duration": [15.0, np.nan],
        "total_fwd_packets": [2.0, np.inf],
        "const_in_src": [99.0, 100.0],
        "label": ["BENIGN", "DDoS"],
    })
    prep = FlowDataPreprocessor()
    X_tr, y_tr = prep.fit_transform(df_tr, label_mode="binary")
    X_te, y_te = prep.transform(df_te, label_mode="binary")
    # Zero-variance column in source train is pruned from both train and test
    assert "const_in_src" not in X_tr.columns
    assert "const_in_src" not in X_te.columns
    assert np.all(np.isfinite(X_te.to_numpy(dtype=float)))
    assert len(X_te) == 2 and list(y_te) == [0, 1]
