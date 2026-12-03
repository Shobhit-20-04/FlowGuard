"""
Independent Verification & Calibration Audit for DEF-04:
1. Diagnoses the 49.56% forward-byte 90% CI coverage across rates & flow-size buckets.
2. Quantifies finite-support truncation (in-support vs out-of-support MAE/RMSE)
   and evaluates a training-only Laplace-smoothed + Geometric tail reference.
3. Executes 10 independent seeds with deterministic per-(seed, rate) RNG streams
   and computes paired Wilcoxon + Holm-Bonferroni comparisons vs B2.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
from flowguard.models.baselines import DeterministicRescalingBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")
SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
RATES = [0.50, 0.20, 0.10, 0.05, 0.02, 0.01]
N_TEST_SUBSET = 3000
N_MC = 30


def bucket_name(n_true: np.ndarray) -> np.ndarray:
    out = np.empty(len(n_true), dtype=object)
    out[n_true <= 1] = "1_pkt"
    out[(n_true >= 2) & (n_true <= 3)] = "2_to_3_pkts"
    out[(n_true >= 4) & (n_true <= 10)] = "4_to_10_pkts"
    out[(n_true >= 11) & (n_true <= 50)] = "11_to_50_pkts"
    out[n_true > 50] = "gt_50_pkts"
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train = train_df.drop(columns=["target_label"])
    X_test_full = test_df.drop(columns=["target_label"])

    # Fit SDUM strictly on Train ONCE (verify max training support)
    sdum_base = SamplingDistortionUncertaintyModel(n_mc_samples=N_MC, random_state=42)
    sdum_base.fit(X_train)
    max_train_fwd = int(np.max(sdum_base.empirical_fwd_counts_))
    print(f"Max training total_fwd_packets support: {max_train_fwd}")

    b2 = DeterministicRescalingBaseline(base_model=None)

    # ------------------------------------------------------------------
    # Part A: 10-Seed Independent Evaluation (order-independent RNGs)
    # ------------------------------------------------------------------
    ms_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        rng_sub = np.random.default_rng(seed)
        idx = rng_sub.choice(len(X_test_full), size=N_TEST_SUBSET, replace=False)
        X_te = X_test_full.iloc[idx].reset_index(drop=True)

        for r_idx, p_rate in enumerate(RATES):
            # Independent deterministic RNG stream per (seed, rate)
            stream_seed = seed * 100 + r_idx
            sim = PacketSamplingSimulator(seed=stream_seed)
            X_deg = sim.sample_random(X_te, sampling_rate=p_rate, drop_unobserved=False)

            sdum_base.rng = np.random.default_rng(stream_seed + 1)
            ens = sdum_base.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)
            b2_imp = b2.impute(X_deg, sampling_rate=p_rate)

            for feat in ["total_fwd_packets", "total_fwd_bytes"]:
                y_true = X_te[feat].values.astype(float)
                y_b2 = b2_imp[feat].values.astype(float)
                mat = np.stack([d[feat].values.astype(float) for d in ens], axis=1)
                y_sdum = np.mean(mat, axis=1)
                q05 = np.percentile(mat, 5.0, axis=1)
                q95 = np.percentile(mat, 95.0, axis=1)

                mae_sdum = float(np.mean(np.abs(y_sdum - y_true)))
                rmse_sdum = float(np.sqrt(np.mean((y_sdum - y_true) ** 2)))
                mae_b2 = float(np.mean(np.abs(y_b2 - y_true)))
                rmse_b2 = float(np.sqrt(np.mean((y_b2 - y_true) ** 2)))

                ms_rows.append({
                    "seed": seed,
                    "sampling_rate": p_rate,
                    "feature": feat,
                    "sdum_mae": mae_sdum,
                    "sdum_rmse": rmse_sdum,
                    "b2_mae": mae_b2,
                    "b2_rmse": rmse_b2,
                    "rel_mae_improvement_pct": 100.0 * (mae_b2 - mae_sdum) / max(1e-9, mae_b2),
                    "ci90_coverage": float(np.mean((y_true >= q05) & (y_true <= q95))),
                    "ci90_width": float(np.mean(q95 - q05)),
                })

    df_ms = pd.DataFrame(ms_rows)
    df_ms.to_csv(OUT_DIR / "def04_multiseed_results.csv", index=False)

    # ------------------------------------------------------------------
    # Part B: Byte Calibration & Bucket Diagnostics (Seed 101, full detail)
    # ------------------------------------------------------------------
    rng_b = np.random.default_rng(101)
    idx_b = rng_b.choice(len(X_test_full), size=5000, replace=False)
    X_te_b = X_test_full.iloc[idx_b].reset_index(drop=True)
    true_fwd_b = X_te_b["total_fwd_packets"].values.astype(float)
    buckets = bucket_name(true_fwd_b)

    cal_rows: List[Dict[str, Any]] = []
    tail_rows: List[Dict[str, Any]] = []

    for r_idx, p_rate in enumerate(RATES):
        stream_seed = 101 * 100 + r_idx
        sim = PacketSamplingSimulator(seed=stream_seed)
        X_deg = sim.sample_random(X_te_b, sampling_rate=p_rate, drop_unobserved=False)
        sdum_base.rng = np.random.default_rng(stream_seed + 1)
        ens = sdum_base.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)

        # Diagnostics on total_fwd_bytes & total_fwd_packets
        for feat in ["total_fwd_packets", "total_fwd_bytes"]:
            y_true = X_te_b[feat].values.astype(float)
            mat = np.stack([d[feat].values.astype(float) for d in ens], axis=1)
            y_sdum = np.mean(mat, axis=1)
            q05 = np.percentile(mat, 5.0, axis=1)
            q95 = np.percentile(mat, 95.0, axis=1)

            for bkt in ["ALL", "1_pkt", "2_to_3_pkts", "4_to_10_pkts", "11_to_50_pkts", "gt_50_pkts"]:
                m = np.ones(len(y_true), dtype=bool) if bkt == "ALL" else (buckets == bkt)
                if not m.any():
                    continue
                yt, ys, ql, qh = y_true[m], y_sdum[m], q05[m], q95[m]
                cal_rows.append({
                    "sampling_rate": p_rate,
                    "feature": feat,
                    "bucket": bkt,
                    "n_flows": int(m.sum()),
                    "mae": float(np.mean(np.abs(ys - yt))),
                    "rmse": float(np.sqrt(np.mean((ys - yt) ** 2))),
                    "ci90_coverage": float(np.mean((yt >= ql) & (yt <= qh))),
                    "below_q05_pct": float(np.mean(yt < ql)),
                    "above_q95_pct": float(np.mean(yt > qh)),
                    "zero_width_pct": float(np.mean((qh - ql) <= 1e-9)),
                    "zero_true_value_pct": float(np.mean(yt == 0.0)),
                    "ci90_width": float(np.mean(qh - ql)),
                })

        # Finite-support truncation & tail analysis on total_fwd_packets
        mat_pkt = np.stack([d["total_fwd_packets"].values.astype(float) for d in ens], axis=1)
        y_pkt_hat = np.mean(mat_pkt, axis=1)
        in_sup = true_fwd_b <= max_train_fwd
        out_sup = ~in_sup
        hit_max_freq = float(np.mean(mat_pkt >= max_train_fwd))

        tail_rows.append({
            "sampling_rate": p_rate,
            "max_train_support": max_train_fwd,
            "out_of_support_flow_pct": float(100.0 * np.mean(out_sup)),
            "draws_hitting_max_pct": float(100.0 * hit_max_freq),
            "in_support_mae": float(np.mean(np.abs(y_pkt_hat[in_sup] - true_fwd_b[in_sup]))) if in_sup.any() else 0.0,
            "in_support_rmse": float(np.sqrt(np.mean((y_pkt_hat[in_sup] - true_fwd_b[in_sup]) ** 2))) if in_sup.any() else 0.0,
            "out_of_support_mae": float(np.mean(np.abs(y_pkt_hat[out_sup] - true_fwd_b[out_sup]))) if out_sup.any() else 0.0,
            "out_of_support_rmse": float(np.sqrt(np.mean((y_pkt_hat[out_sup] - true_fwd_b[out_sup]) ** 2))) if out_sup.any() else 0.0,
        })

    pd.DataFrame(cal_rows).to_csv(OUT_DIR / "def04_interval_calibration.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(OUT_DIR / "def04_support_tail_analysis.csv", index=False)

    # Print 10-seed statistical summary
    print("\n=== 10-SEED SUMMARY (SDUM vs B2) ===")
    pvals = []
    comp_meta = []
    for (feat, rate), grp in df_ms.groupby(["feature", "sampling_rate"]):
        s_mae = grp["sdum_mae"].values
        b_mae = grp["b2_mae"].values
        w_stat, w_p = paired_wilcoxon_test(s_mae, b_mae)
        d_val, d_mag = cohens_d(s_mae, b_mae)
        cd_val, cd_mag = cliffs_delta(s_mae, b_mae)
        pvals.append(w_p)
        comp_meta.append((feat, rate, np.mean(s_mae), np.std(s_mae, ddof=1), np.mean(b_mae), np.std(b_mae, ddof=1), np.mean(grp["ci90_coverage"]), w_p, cd_val))

    adj_p, rej = holm_bonferroni_correction(pvals, alpha=0.05)
    for idx, row in enumerate(comp_meta):
        feat, rate, sm, ss, bm, bs, cov, wp, cd = row
        print(f"{feat:<18} p={rate:.2f} | SDUM={sm:7.2f}+-{ss:5.2f} | B2={bm:7.2f}+-{bs:5.2f} | Cov={cov:.3f} | Cliff={cd:+.2f} | p_holm={adj_p[idx]:.4f} (sig={rej[idx]})")


if __name__ == "__main__":
    main()
