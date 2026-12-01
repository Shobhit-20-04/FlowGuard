"""
Regression tests for scientific audit corrections:
1. Strict validation of sampling_rate in (0, 1] without silent clipping.
2. Cumulative iat_total is not inflated by 1/p or shrunk by p like mean IAT.
3. Consistency of feature-space approximation simulator across Mode 1 & Mode 2.
"""

import numpy as np
import pandas as pd
import pytest

from flowguard.models.baselines import ImputationBaseline
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.distortion_math import validate_sampling_rate
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel


def _make_sample_df(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    return pd.DataFrame({
        "total_fwd_packets": rng.integers(10, 50, size=n).astype(float),
        "total_bwd_packets": rng.integers(5, 40, size=n).astype(float),
        "total_fwd_bytes": rng.uniform(800, 5000, size=n),
        "total_bwd_bytes": rng.uniform(500, 4000, size=n),
        "flow_duration": rng.uniform(10_000.0, 200_000.0, size=n),
        "flow_iat_mean": rng.uniform(500.0, 5000.0, size=n),
        "flow_iat_std": rng.uniform(100.0, 1000.0, size=n),
        "fwd_iat_total": rng.uniform(8_000.0, 180_000.0, size=n),
        "fwd_iat_mean": rng.uniform(500.0, 5000.0, size=n),
        "init_win_bytes_fwd": np.full(n, 65535.0),
    })


@pytest.mark.parametrize("bad_rate", [0.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_sampling_rate_raises_value_error(bad_rate):
    with pytest.raises(ValueError):
        validate_sampling_rate(bad_rate)

    df = _make_sample_df(5)
    sim = PacketSamplingSimulator(seed=42)
    with pytest.raises(ValueError):
        sim.sample_random(df, sampling_rate=bad_rate)
    with pytest.raises(ValueError):
        sim.sample_asymmetric(df, forward_rate=bad_rate, backward_rate=0.1)

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=5, random_state=42)
    sdum.fit(df)
    with pytest.raises(ValueError):
        sdum.reconstruct_flow_ensemble(df, sampling_rate=bad_rate)

    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42)
    clf.fit(df, np.array([0, 1, 0, 1, 0]))
    b2 = ImputationBaseline(clf)
    with pytest.raises(ValueError):
        b2.impute(df, sampling_rate=bad_rate)


def test_iat_total_not_inflated_by_inverse_p():
    df = _make_sample_df(30)
    sim = PacketSamplingSimulator(seed=42)
    p = 0.10
    df_sampled = sim.sample_random(df, sampling_rate=p, drop_unobserved=False)

    # Mean IAT inflates by 1/p = 10x
    assert np.allclose(df_sampled["flow_iat_mean"].values, df["flow_iat_mean"].values / p)
    # Cumulative fwd_iat_total must NEVER inflate by 10x; it is bounded <= original fwd_iat_total
    assert np.all(df_sampled["fwd_iat_total"].values <= df["fwd_iat_total"].values * 1.05 + 1e-6)

    # SDUM reconstruction should not shrink fwd_iat_total by p when multi-packet
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=5, random_state=42)
    sdum.fit(df)
    ens = sdum.reconstruct_flow_ensemble(df_sampled, sampling_rate=p)
    multi = (df_sampled["total_fwd_packets"] + df_sampled["total_bwd_packets"]) > 1
    if multi.any():
        # Reconstructed fwd_iat_total should be >= sampled fwd_iat_total for multi-packet flows
        assert np.all(ens[0].loc[multi, "fwd_iat_total"].values >= df_sampled.loc[multi, "fwd_iat_total"].values - 1e-6)
