"""
Analytical & Regression Tests for DEF-04: Sparse Forward-Packet Empirical Bayes Posterior.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.special import comb

from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def test_empirical_binomial_posterior_analytical_match():
    """Verifies exact Bayes normalization and analytical PMF for k in {0, 1, 2}."""
    unique_counts = np.array([1, 2, 3, 5, 10], dtype=np.int64)
    prior_pmf = np.array([0.40, 0.25, 0.15, 0.15, 0.05], dtype=np.float64)
    p = 0.05

    for k in [0, 1, 2]:
        support, cdf = SamplingDistortionUncertaintyModel._compute_empirical_binomial_posterior_cdf(
            unique_counts, prior_pmf, k=k, p=p
        )
        assert np.isclose(cdf[-1], 1.0)
        pmf = np.diff(np.concatenate([[0.0], cdf]))
        assert np.all(pmf >= 0.0)
        assert np.isclose(np.sum(pmf), 1.0)

        # Independent brute-force Bayes reference
        mask = unique_counts >= max(1, k)
        sup_ref = unique_counts[mask]
        unnorm = np.array([
            prior_pmf[mask][i] * comb(int(sup_ref[i]), k) * (p ** k) * ((1.0 - p) ** (int(sup_ref[i]) - k))
            for i in range(len(sup_ref))
        ])
        pmf_ref = unnorm / np.sum(unnorm)
        assert np.allclose(pmf, pmf_ref, atol=1e-9)


def test_short_flow_training_distribution_prevents_overestimation():
    """On short-flow training data (mean ~3 pkts), k=1 at p=0.01 must NOT jump to ~100."""
    rng = np.random.default_rng(42)
    fwd_train = rng.choice([1, 2, 3, 5, 8], size=1000, p=[0.4, 0.25, 0.2, 0.1, 0.05]).astype(float)
    bwd_train = rng.choice([1, 2, 3, 4], size=1000).astype(float)
    df_train = pd.DataFrame({
        "total_fwd_packets": fwd_train,
        "total_bwd_packets": bwd_train,
        "total_fwd_bytes": fwd_train * 100.0,
        "total_bwd_bytes": bwd_train * 100.0,
    })

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=500, random_state=42, prior="scale_invariant")
    sdum.fit(df_train)

    for k_obs in [0, 1, 2]:
        df_samp = pd.DataFrame({
            "total_fwd_packets": [k_obs],
            "total_bwd_packets": [0],
            "total_fwd_bytes": [100.0 * max(1, k_obs)],
            "total_bwd_bytes": [0.0],
        })
        ens = sdum.reconstruct_flow_ensemble(df_samp, sampling_rate=0.01, n_mc_samples=300)
        draws = np.array([d["total_fwd_packets"].iloc[0] for d in ens])
        assert np.all(draws >= max(1, k_obs))
        assert np.all(draws <= 8)  # Strictly respects finite training support!
        assert np.mean(draws) < 6.0


def test_def04_boundary_p1_and_small_p_and_reproducibility():
    df_train = pd.DataFrame({
        "total_fwd_packets": [1, 2, 4, 6, 10],
        "total_bwd_packets": [0, 1, 2, 4, 8],
        "total_fwd_bytes": [100, 200, 400, 600, 1000],
        "total_bwd_bytes": [0, 100, 200, 400, 800],
    })
    df_samp = pd.DataFrame({
        "total_fwd_packets": [1, 2],
        "total_bwd_packets": [0, 0],
        "total_fwd_bytes": [100.0, 200.0],
        "total_bwd_bytes": [0.0, 0.0],
    })

    s1 = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=99)
    s1.fit(df_train)
    s2 = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=99)
    s2.fit(df_train)

    # p=1.0 exact identity
    e_p1 = s1.reconstruct_flow_ensemble(df_samp, sampling_rate=1.0, n_mc_samples=5)
    assert np.allclose(e_p1[0]["total_fwd_packets"].values, [1, 2])

    # Small p reproducibility
    e1 = s1.reconstruct_flow_ensemble(df_samp, sampling_rate=1e-4, n_mc_samples=10)
    e2 = s2.reconstruct_flow_ensemble(df_samp, sampling_rate=1e-4, n_mc_samples=10)
    assert np.array_equal(e1[0]["total_fwd_packets"].values, e2[0]["total_fwd_packets"].values)


def test_empty_training_support_raises_value_error():
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=10, random_state=42)
    with pytest.raises(ValueError):
        sdum.fit(pd.DataFrame({"total_fwd_packets": [0.0, 0.0], "total_bwd_packets": [0.0, 0.0]}))

    with pytest.raises(ValueError):
        SamplingDistortionUncertaintyModel._compute_empirical_binomial_posterior_cdf(
            np.array([1, 2], dtype=np.int64), np.array([0.5, 0.5]), k=5, p=0.1
        )
