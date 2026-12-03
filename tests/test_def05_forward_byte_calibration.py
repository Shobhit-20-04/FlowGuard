"""
Regression & robustness tests for DEF-05:
Forward-Byte Reconstruction (Conditional Hurdle + Empirical Packet-Payload Model)
and Uncertainty Calibration.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def _make_training_flows(n: int = 400, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    proto = rng.choice([6.0, 17.0], size=n, p=[0.7, 0.3])
    n_fwd = rng.choice([1, 2, 3, 5, 10, 25], size=n)
    n_bwd = np.where(rng.uniform(size=n) < 0.35, 0, rng.integers(1, 12, size=n))

    # Protocol 6 has 50% zero-payload flows; Protocol 17 has 0% zero-payload flows
    is_zero_fwd = (proto == 6.0) & (rng.uniform(size=n) < 0.5)
    lpp_fwd = np.where(is_zero_fwd, 0.0, np.where(proto == 17.0, 42.0, 120.0) + rng.uniform(0.0, 30.0, size=n))
    b_fwd = n_fwd * lpp_fwd

    is_zero_bwd = (n_bwd == 0) | ((proto == 6.0) & (rng.uniform(size=n) < 0.4))
    b_bwd = np.where(is_zero_bwd, 0.0, n_bwd * 85.0)

    return pd.DataFrame({
        "protocol": proto,
        "total_fwd_packets": n_fwd.astype(float),
        "total_bwd_packets": n_bwd.astype(float),
        "total_fwd_bytes": b_fwd.astype(float),
        "total_bwd_bytes": b_bwd.astype(float),
        "subflow_fwd_bytes": b_fwd.astype(float),
        "subflow_bwd_bytes": b_bwd.astype(float),
        "fwd_header_len": (n_fwd * 20.0).astype(float),
        "bwd_header_len": (n_bwd * 20.0).astype(float),
        "flow_duration": rng.uniform(100.0, 50000.0, size=n),
    })


def test_def05_zero_payload_preserved_without_20byte_floor():
    """Observed k_fwd > 0 with total_fwd_bytes == 0.0 must stay 0.0 (no 20-byte IP header floor)."""
    train = _make_training_flows()
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42).fit(train)

    obs = pd.DataFrame({
        "protocol": [6.0, 6.0],
        "total_fwd_packets": [1.0, 3.0],
        "total_bwd_packets": [0.0, 2.0],
        "total_fwd_bytes": [0.0, 0.0],
        "total_bwd_bytes": [0.0, 0.0],
        "subflow_fwd_bytes": [0.0, 0.0],
        "subflow_bwd_bytes": [0.0, 0.0],
        "fwd_header_len": [20.0, 60.0],
        "bwd_header_len": [0.0, 40.0],
        "flow_duration": [500.0, 1500.0],
    })
    ens = sdum.reconstruct_flow_ensemble(obs, sampling_rate=0.10, n_mc_samples=10)
    for df_s in ens:
        assert np.all(df_s["total_fwd_bytes"].values == 0.0)
        assert np.all(df_s["subflow_fwd_bytes"].values == 0.0)
        # Header lengths still respect >= n_hat_fwd * 20.0
        assert np.all(df_s["fwd_header_len"].values >= df_s["total_fwd_packets"].values * 20.0)


def test_def05_legacy_mode_preserves_baseline_behavior():
    """legacy_compound_gamma mode must remain available and preserve the legacy 20-byte floor."""
    train = _make_training_flows()
    sdum_old = SamplingDistortionUncertaintyModel(
        n_mc_samples=5, random_state=42, byte_reconstruction_mode="legacy_compound_gamma"
    ).fit(train)

    obs = pd.DataFrame({
        "protocol": [6.0],
        "total_fwd_packets": [1.0],
        "total_bwd_packets": [0.0],
        "total_fwd_bytes": [0.0],
        "total_bwd_bytes": [0.0],
        "flow_duration": [500.0],
    })
    ens = sdum_old.reconstruct_flow_ensemble(obs, sampling_rate=0.10, n_mc_samples=5)
    for df_s in ens:
        assert np.all(df_s["total_fwd_bytes"].values >= df_s["total_fwd_packets"].values * 20.0)


def test_def05_observed_positive_bytes_one_and_multi_packet():
    """Observed k_fwd >= 1 with obs_bytes > 0 scales per-flow observed payload/pkt by n_hat."""
    train = _make_training_flows()
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=15, random_state=7).fit(train)

    obs = pd.DataFrame({
        "protocol": [6.0, 17.0],
        "total_fwd_packets": [1.0, 4.0],
        "total_bwd_packets": [0.0, 2.0],
        "total_fwd_bytes": [512.0, 800.0],
        "total_bwd_bytes": [0.0, 200.0],
        "flow_duration": [1000.0, 5000.0],
    })
    ens = sdum.reconstruct_flow_ensemble(obs, sampling_rate=0.20, n_mc_samples=15)
    for df_s in ens:
        n_f = df_s["total_fwd_packets"].values
        b_f = df_s["total_fwd_bytes"].values
        assert np.isclose(b_f[0], n_f[0] * 512.0)
        assert np.isclose(b_f[1], n_f[1] * 200.0)


def test_def05_unobserved_k0_hurdle_and_protocol_conditioning():
    """When k_fwd == 0, TCP flows produce both 0 and positive draws; UDP flows produce >0 draws."""
    train = _make_training_flows(n=600)
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=40, random_state=99).fit(train)

    obs = pd.DataFrame({
        "protocol": [6.0, 17.0],
        "total_fwd_packets": [0.0, 0.0],
        "total_bwd_packets": [1.0, 1.0],
        "total_fwd_bytes": [0.0, 0.0],
        "total_bwd_bytes": [85.0, 85.0],
        "flow_duration": [1000.0, 1000.0],
    })
    ens = sdum.reconstruct_flow_ensemble(obs, sampling_rate=0.01, n_mc_samples=40)
    tcp_draws = np.array([d["total_fwd_bytes"].iloc[0] for d in ens])
    udp_draws = np.array([d["total_fwd_bytes"].iloc[1] for d in ens])

    assert np.any(tcp_draws == 0.0)
    assert np.any(tcp_draws > 0.0)
    assert np.all(udp_draws > 0.0)


def test_def05_p1_and_very_small_p_and_large_and_out_of_support():
    """Checks p=1.0 exactness, p=0.001 stability, large flows, and unseen protocol fallback."""
    train = _make_training_flows()
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=5, random_state=11).fit(train)

    obs_p1 = pd.DataFrame({
        "protocol": [6.0, 17.0],
        "total_fwd_packets": [3.0, 5.0],
        "total_bwd_packets": [0.0, 2.0],
        "total_fwd_bytes": [0.0, 210.0],
        "total_bwd_bytes": [0.0, 170.0],
        "flow_duration": [500.0, 1200.0],
    })
    ens_p1 = sdum.reconstruct_flow_ensemble(obs_p1, sampling_rate=1.0, n_mc_samples=5)
    for df_s in ens_p1:
        assert np.allclose(df_s["total_fwd_bytes"].values, obs_p1["total_fwd_bytes"].values)
        assert np.allclose(df_s["total_fwd_packets"].values, obs_p1["total_fwd_packets"].values)

    obs_edge = pd.DataFrame({
        "protocol": [47.0, 6.0],  # 47 = unseen GRE protocol -> fallback; large flow
        "total_fwd_packets": [0.0, 5000.0],
        "total_bwd_packets": [1.0, 100.0],
        "total_fwd_bytes": [0.0, 500000.0],
        "total_bwd_bytes": [50.0, 10000.0],
        "flow_duration": [100.0, 100000.0],
    })
    ens_small = sdum.reconstruct_flow_ensemble(obs_edge, sampling_rate=0.001, n_mc_samples=5)
    for df_s in ens_small:
        assert np.all(np.isfinite(df_s["total_fwd_bytes"].values))
        assert np.all(df_s["total_fwd_bytes"].values >= 0.0)


def test_def05_missing_invalid_and_seed_determinism_and_no_leakage():
    """Invalid/NaN values do not corrupt fit; identical seeds match exactly; tables depend only on fit()."""
    train = _make_training_flows()
    train_dirty = train.copy()
    train_dirty.loc[0, "total_fwd_bytes"] = np.nan
    train_dirty.loc[1, "total_fwd_bytes"] = -50.0
    train_dirty.loc[2, "protocol"] = np.nan

    s1 = SamplingDistortionUncertaintyModel(n_mc_samples=8, random_state=555).fit(train_dirty)
    s2 = SamplingDistortionUncertaintyModel(n_mc_samples=8, random_state=555).fit(train_dirty)
    s3 = SamplingDistortionUncertaintyModel(n_mc_samples=8, random_state=556).fit(train_dirty)

    obs = pd.DataFrame({
        "protocol": [6.0, 17.0, np.nan],
        "total_fwd_packets": [0.0, 0.0, 1.0],
        "total_bwd_packets": [1.0, 1.0, 0.0],
        "total_fwd_bytes": [0.0, 0.0, 40.0],
        "total_bwd_bytes": [50.0, 50.0, 0.0],
        "flow_duration": [500.0, 500.0, 500.0],
    })
    e1 = s1.reconstruct_flow_ensemble(obs, sampling_rate=0.05, n_mc_samples=8)
    e2 = s2.reconstruct_flow_ensemble(obs, sampling_rate=0.05, n_mc_samples=8)
    e3 = s3.reconstruct_flow_ensemble(obs, sampling_rate=0.05, n_mc_samples=8)

    for d1, d2 in zip(e1, e2):
        pd.testing.assert_frame_equal(d1, d2)

    diffs = [not np.allclose(d1["total_fwd_bytes"].values, d3["total_fwd_bytes"].values) for d1, d3 in zip(e1, e3)]
    assert any(diffs)

    # Confirm learned tables are immutable wrt test calls (no test leakage)
    pi0_before, lpp_before = s1.fwd_byte_table_[(None, None)]
    _ = s1.reconstruct_flow_ensemble(obs, sampling_rate=0.01, n_mc_samples=8)
    pi0_after, lpp_after = s1.fwd_byte_table_[(None, None)]
    assert pi0_before == pi0_after
    assert np.array_equal(lpp_before, lpp_after)
