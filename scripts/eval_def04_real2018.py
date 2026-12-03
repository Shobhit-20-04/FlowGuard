"""
Evaluates DEF-04 corrected SDUM on real CSE-CIC-IDS2018 (01-03-2018) Protocol A
and compares against archived previous SDUM (RECONSTRUCTION_METRICS.csv) and B2.
"""

import numpy as np
import pandas as pd

from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import DeterministicRescalingBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

train_df = pd.read_parquet("data/processed_real_2018/train.parquet")
test_df = pd.read_parquet("data/processed_real_2018/test.parquet")
prev_rec = pd.read_csv("experiments/results_real_2018/RECONSTRUCTION_METRICS.csv")

X_train = train_df.drop(columns=["target_label"])
X_test_full = test_df.drop(columns=["target_label"])

rng = np.random.default_rng(42)
test_idx = rng.choice(len(X_test_full), size=5000, replace=False)
X_test = X_test_full.iloc[test_idx].reset_index(drop=True)

sdum = SamplingDistortionUncertaintyModel(n_mc_samples=30, random_state=42)
sdum.fit(X_train)
b2 = DeterministicRescalingBaseline(base_model=None)

rows = []
for p_rate in [0.10, 0.05, 0.01]:
    sim = PacketSamplingSimulator(seed=42)
    X_deg = sim.sample_random(X_test, sampling_rate=p_rate, drop_unobserved=False)
    ens = sdum.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=30)
    b2_imp = b2.impute(X_deg, sampling_rate=p_rate)

    k_tot = (X_deg["total_fwd_packets"] + X_deg["total_bwd_packets"]).values
    sparse_mask = k_tot <= 2

    for col in ["total_fwd_packets", "total_bwd_packets", "total_fwd_bytes", "total_bwd_bytes"]:
        y_true = X_test[col].values.astype(float)
        y_b2 = b2_imp[col].values.astype(float)
        ens_mat = np.stack([d[col].values.astype(float) for d in ens], axis=1)
        y_new = np.mean(ens_mat, axis=1)
        q05 = np.percentile(ens_mat, 5.0, axis=1)
        q95 = np.percentile(ens_mat, 95.0, axis=1)

        mae_new = float(np.mean(np.abs(y_new - y_true)))
        rmse_new = float(np.sqrt(np.mean((y_new - y_true) ** 2)))
        mae_b2 = float(np.mean(np.abs(y_b2 - y_true)))
        scale_ref = float(np.mean(np.abs(y_true)) + 1e-6)
        cov90 = float(np.mean((y_true >= q05) & (y_true <= q95)))

        mae_sparse = float(np.mean(np.abs(y_new[sparse_mask] - y_true[sparse_mask]))) if sparse_mask.any() else 0.0
        mae_b2_sparse = float(np.mean(np.abs(y_b2[sparse_mask] - y_true[sparse_mask]))) if sparse_mask.any() else 0.0

        prev_row = prev_rec[(prev_rec["sampling_rate"] == p_rate) & (prev_rec["feature"] == col)]
        mae_prev = float(prev_row["sdum_mae"].iloc[0]) if len(prev_row) else float("nan")

        rows.append({
            "p": p_rate,
            "feature": col,
            "prev_sdum_mae": mae_prev,
            "new_sdum_mae": mae_new,
            "b2_mae": mae_b2,
            "new_sdum_rmse": rmse_new,
            "new_norm_mae": mae_new / scale_ref,
            "ci90_cov": cov90,
            "sparse_new_mae": mae_sparse,
            "sparse_b2_mae": mae_b2_sparse,
        })

df_res = pd.DataFrame(rows)
df_res.to_csv("experiments/results_real_2018/def04_before_after_reconstruction.csv", index=False)
print(df_res.to_string(index=False))
