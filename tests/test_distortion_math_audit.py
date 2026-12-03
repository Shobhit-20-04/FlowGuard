"""
Dedicated Mathematical Audit Tests for flowguard/sampling/distortion_math.py (Task 1).
Tests analytical vs numerical reference derivations, boundary cases, domain validation,
feasibility checks, and stationary consistency.
"""

import numpy as np
import pytest

from flowguard.sampling.distortion_math import (
    binomial_count_moments,
    gilbert_elliott_parameters,
    inverted_count_posterior_moments,
    invert_sampled_iat_moments,
    sampled_iat_moments,
    validate_sampling_rate,
)


@pytest.mark.parametrize("bad_p", [0.0, -0.05, 1.01, np.nan, np.inf, -np.inf])
def test_consistent_sampling_rate_rejection_across_all_functions(bad_p):
    with pytest.raises(ValueError):
        validate_sampling_rate(bad_p)
    with pytest.raises(ValueError):
        binomial_count_moments(100.0, bad_p)
    with pytest.raises(ValueError):
        inverted_count_posterior_moments(10.0, bad_p)
    with pytest.raises(ValueError):
        sampled_iat_moments(50.0, 10.0, bad_p)
    with pytest.raises(ValueError):
        invert_sampled_iat_moments(500.0, 100.0, bad_p)


@pytest.mark.parametrize("p", [0.01, 0.10, 0.25, 0.50, 0.90])
def test_zero_observation_posterior_matches_numerical_reference(p):
    """Verify k=0 analytical moments against direct truncated numerical summation over n >= 1."""
    n_grid = np.arange(1, 50000, dtype=np.float64)

    # 1. Scale-invariant (Haldane) prior P(N) proportional to 1/N
    unnorm_h = ((1.0 - p) ** n_grid) / n_grid
    pmf_h = unnorm_h / np.sum(unnorm_h)
    ref_mean_h = float(np.sum(n_grid * pmf_h))
    ref_var_h = float(np.sum(((n_grid - ref_mean_h) ** 2) * pmf_h))

    mean_h, var_h = inverted_count_posterior_moments(0.0, p, prior="scale_invariant")
    assert np.isfinite(mean_h) and np.isfinite(var_h)
    assert np.isclose(mean_h, ref_mean_h, rtol=1e-6)
    assert np.isclose(var_h, ref_var_h, rtol=1e-5)

    # 2. Uniform prior P(N) proportional to 1 on N >= 1
    unnorm_u = (1.0 - p) ** n_grid
    pmf_u = unnorm_u / np.sum(unnorm_u)
    ref_mean_u = float(np.sum(n_grid * pmf_u))
    ref_var_u = float(np.sum(((n_grid - ref_mean_u) ** 2) * pmf_u))

    mean_u, var_u = inverted_count_posterior_moments(0.0, p, prior="uniform")
    assert np.isclose(mean_u, ref_mean_u, rtol=1e-6)
    assert np.isclose(var_u, ref_var_u, rtol=1e-5)


def test_zero_observation_at_p1_raises():
    with pytest.raises(ValueError):
        inverted_count_posterior_moments(0.0, 1.0, prior="scale_invariant")
    with pytest.raises(ValueError):
        inverted_count_posterior_moments(0.0, 1.0, prior="uniform")


@pytest.mark.parametrize("k", [1.0, 10.0, 1_000_000.0])
@pytest.mark.parametrize("p", [1e-4, 0.01, 0.50, 1.0])
def test_positive_observation_and_large_counts(k, p):
    mean_h, var_h = inverted_count_posterior_moments(k, p, prior="scale_invariant")
    assert np.isfinite(mean_h) and np.isfinite(var_h)
    assert np.isclose(mean_h, k / p)
    assert np.isclose(var_h, k * (1.0 - p) / (p ** 2))

    mean_u, var_u = inverted_count_posterior_moments(k, p, prior="uniform")
    assert np.isfinite(mean_u) and np.isfinite(var_u)
    assert np.isclose(mean_u, (k + 1.0 - p) / p)
    assert np.isclose(var_u, (k + 1.0) * (1.0 - p) / (p ** 2))


@pytest.mark.parametrize("loss_rate,burst_len", [
    (0.0, 1.0),
    (0.001, 5.0),
    (0.05, 1.0),
    (0.10, 5.0),
    (0.50, 10.0),
    (0.75, 5.0),
    (0.10, 100.0),
])
def test_gilbert_elliott_exact_stationary_consistency(loss_rate, burst_len):
    params = gilbert_elliott_parameters(loss_rate=loss_rate, burst_length=burst_len)
    assert 0.0 <= params["p_GB"] <= 1.0
    assert 0.0 < params["p_BG"] <= 1.0
    assert np.isclose(params["pi_Good"] + params["pi_Bad"], 1.0, atol=1e-12)
    assert np.isclose(params["effective_loss_rate"], loss_rate, atol=1e-12)
    # Detailed balance: pi_Good * p_GB == pi_Bad * p_BG
    assert np.isclose(params["pi_Good"] * params["p_GB"], params["pi_Bad"] * params["p_BG"], atol=1e-12)
    assert np.isclose(1.0 / params["p_BG"], burst_len, atol=1e-12)


@pytest.mark.parametrize("loss_rate,burst_len", [
    (0.80, 2.0),   # max feasible = 2/3 = 0.6667 < 0.80
    (0.60, 1.0),   # max feasible = 1/2 = 0.5000 < 0.60
    (-0.01, 5.0),
    (1.0, 5.0),
    (1.2, 5.0),
    (0.10, 0.5),
    (np.nan, 5.0),
    (0.10, np.inf),
])
def test_gilbert_elliott_rejects_infeasible_and_invalid(loss_rate, burst_len):
    with pytest.raises(ValueError):
        gilbert_elliott_parameters(loss_rate=loss_rate, burst_length=burst_len)


@pytest.mark.parametrize("p", [0.01, 0.10, 0.50, 1.0])
def test_iat_moment_roundtrip_and_p1_zero_std(p):
    mu_true, std_true = 120.0, 35.0
    mu_s, var_s = sampled_iat_moments(mu_true, std_true, p)
    mu_rec, std_rec = invert_sampled_iat_moments(mu_s, np.sqrt(var_s), p)
    assert np.isclose(mu_rec, mu_true, rtol=1e-6)
    assert np.isclose(std_rec, std_true, rtol=1e-6)

    # At p=1.0 with std=0.0, no min_std bias should be injected
    mu_1, std_1 = invert_sampled_iat_moments(50.0, 0.0, 1.0)
    assert mu_1 == 50.0 and std_1 == 0.0
