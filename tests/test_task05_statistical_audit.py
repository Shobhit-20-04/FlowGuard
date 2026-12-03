"""
Regression tests for Task 5: Statistical Validation & Experiment Provenance Audit.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.run_statistical_audit import (
    build_dynamic_evidence_index,
    extract_verified_seed_pairs,
)


def test_extract_verified_seed_pairs_aligns_and_rejects_mismatches():
    # Unordered but matching seeds -> aligned identically by sorted seed
    df_ok = pd.DataFrame({
        "method": ["FG", "FG", "FG", "B2", "B2", "B2"],
        "seed": [456, 42, 123, 123, 456, 42],
        "cost": [0.3, 0.1, 0.2, 0.8, 0.9, 0.7],
    })
    a, b, seeds = extract_verified_seed_pairs(df_ok, "method", "FG", "B2", "cost", "cost")
    assert seeds == [42, 123, 456]
    assert np.allclose(a, [0.1, 0.2, 0.3])
    assert np.allclose(b, [0.7, 0.8, 0.9])

    # Mismatched seed IDs with equal length -> must raise ValueError
    df_mismatch = pd.DataFrame({
        "method": ["FG", "FG", "B2", "B2"],
        "seed": [42, 123, 42, 999],
        "cost": [0.1, 0.2, 0.7, 0.8],
    })
    with pytest.raises(ValueError, match="Seed mismatch"):
        extract_verified_seed_pairs(df_mismatch, "method", "FG", "B2", "cost", "cost")

    # Duplicate seeds -> must raise ValueError
    df_dup = pd.DataFrame({
        "method": ["FG", "FG", "B2", "B2"],
        "seed": [42, 42, 42, 123],
        "cost": [0.1, 0.2, 0.7, 0.8],
    })
    with pytest.raises(ValueError, match="Duplicate seeds"):
        extract_verified_seed_pairs(df_dup, "method", "FG", "B2", "cost", "cost")

    # Non-finite values -> must raise ValueError
    df_nan = pd.DataFrame({
        "method": ["FG", "FG", "B2", "B2"],
        "seed": [42, 123, 42, 123],
        "cost": [0.1, np.nan, 0.7, 0.8],
    })
    with pytest.raises(ValueError, match="Non-finite"):
        extract_verified_seed_pairs(df_nan, "method", "FG", "B2", "cost", "cost")


def test_dynamic_evidence_index_retains_blocked_and_historical_statuses():
    rows = build_dynamic_evidence_index("testsha")
    by_id = {r["experiment_id"]: r for r in rows}
    assert by_id["PHYSICAL_PCAP_VALIDATION"]["status"] == "BLOCKED"
    from flowguard.data.real_datasets import RealDatasetPipeline
    cic2017_avail = RealDatasetPipeline().verify_dataset_availability("cic-ids-2017")["available"]
    if cic2017_avail:
        assert by_id["CIC_IDS_2017_BENCHMARK"]["status"] in {"PENDING_EXECUTION", "VERIFIED"}
    else:
        assert by_id["CIC_IDS_2017_BENCHMARK"]["status"] == "BLOCKED"
    assert by_id["REAL_2018_BENCHMARK"]["status"] == "HISTORICAL_PRE_DEF04_05"
    assert by_id["DEF04_MULTISEED_PACKET_RECONSTRUCTION"]["status"] == "VERIFIED"
    assert by_id["DEF05_MULTISEED_BYTE_CALIBRATION"]["status"] == "VERIFIED"
