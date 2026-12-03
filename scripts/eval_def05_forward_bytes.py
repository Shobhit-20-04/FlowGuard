"""
DEF-05 Independent Evaluation & Calibration Script:
1. Evaluates DEF-05 Conditional Hurdle + Empirical Packet-Payload SDUM vs
   Legacy DEF-04 SDUM vs B2 Deterministic Inverse-Probability Scaling.
2. Runs 10 independent seeds across 6 sampling rates [0.50, 0.20, 0.10, 0.05, 0.02, 0.01]
   with order-independent per-(seed, rate) RNG streams.
3. Computes paired Wilcoxon + Holm-Bonferroni + Cliff's delta comparisons.
4. Audits zero-payload prediction, bucketed calibration (packet-count & payload-size),
   and DEF-04 forward-packet non-regression.
5. Generates publication-ready figures in docs/research/figures/.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
from flowguard.models.baselines import DeterministicRescalingBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")
FIG_DIR = Path("docs/research/figures")

SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
RATES = [0.50, 0.20, 0.10, 0.05, 0.02, 0.01]
N_TEST_SUBSET = 3000
N_MC = 30


def pkt_bucket(n_true: np.ndarray) -> np.ndarray:
    out = np.empty(len(n_true), dtype=object)
    out[n_true <= 1] = "1_pkt"
    out[(n_true >= 2) & (n_true <= 3)] = "2_to_3_pkts"
    out[(n_true >= 4) & (n_true <= 10)] = "4_to_10_pkts"
    out[(n_true >= 11) & (n_true <= 50)] = "11_to_50_pkts"
    out[n_true > 50] = "gt_50_pkts"
    return out


def payload_bucket(b_true: np.ndarray) -> np.ndarray:
    out = np.empty(len(b_true), dtype=object)
    out[b_true <= 0.0] = "zero_payload"
    out[(b_true > 0.0) & (b_true <= 100.0)] = "small_1_100B"
    out[(b_true > 100.0) & (b_true <= 1000.0)] = "medium_101_1000B"
    out[b_true > 1000.0] = "large_gt_1000B"
    return out


def _metrics_from_matrix(y_true: np.ndarray, mat: np.ndarray) -> Dict[str, float]:
    y_mean = np.mean(mat, axis=1)
    y_med = np.median(mat, axis=1)
    q05 = np.percentile(mat, 5.0, axis=1)
    q95 = np.percentile(mat, 95.0, axis=1)
    return {
        "mae_mean": float(np.mean(np.abs(y_mean - y_true))),
        "mae_med": float(np.mean(np.abs(y_med - y_true))),
        "rmse": float(np.sqrt(np.mean((y_mean - y_true) ** 2))),
        "medae_mean": float(np.median(np.abs(y_mean - y_true))),
        "medae_med": float(np.median(np.abs(y_med - y_true))),
        "pi90_coverage": float(np.mean((y_true >= q05) & (y_true <= q95))),
        "below_q05_pct": float(np.mean(y_true < q05)),
        "above_q95_pct": float(np.mean(y_true > q95)),
        "zero_width_pct": float(np.mean((q95 - q05) <= 1e-9)),
        "zero_true_value_pct": float(np.mean(y_true == 0.0)),
        "pi90_width": float(np.mean(q95 - q05)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    X_train = train_df.drop(columns=["target_label"])
    X_test_full = test_df.drop(columns=["target_label"])

    # Fit both models strictly on Train ONCE
    sdum_def05 = SamplingDistortionUncertaintyModel(
        n_mc_samples=N_MC, random_state=42, byte_reconstruction_mode="conditional_hurdle"
    ).fit(X_train)
    sdum_legacy = SamplingDistortionUncertaintyModel(
        n_mc_samples=N_MC, random_state=42, byte_reconstruction_mode="legacy_compound_gamma"
    ).fit(X_train)
    b2 = DeterministicRescalingBaseline(base_model=None)

    # ------------------------------------------------------------------
    # Part A: 10-Seed Independent Evaluation
    # ------------------------------------------------------------------
    ms_rows: List[Dict[str, Any]] = []
    for seed in SEEDS:
        rng_sub = np.random.default_rng(seed)
        idx = rng_sub.choice(len(X_test_full), size=N_TEST_SUBSET, replace=False)
        X_te = X_test_full.iloc[idx].reset_index(drop=True)

        for r_idx, p_rate in enumerate(RATES):
            stream_seed = seed * 100 + r_idx
            sim = PacketSamplingSimulator(seed=stream_seed)
            X_deg = sim.sample_random(X_te, sampling_rate=p_rate, drop_unobserved=False)

            sdum_def05.rng = np.random.default_rng(stream_seed + 1)
            ens_new = sdum_def05.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)

            sdum_legacy.rng = np.random.default_rng(stream_seed + 1)
            ens_old = sdum_legacy.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)

            b2_imp = b2.impute(X_deg, sampling_rate=p_rate)

            for feat in ["total_fwd_bytes", "total_fwd_packets", "total_bwd_bytes"]:
                yt = X_te[feat].values.astype(float)
                yb2 = b2_imp[feat].values.astype(float)
                m_new = np.stack([d[feat].values.astype(float) for d in ens_new], axis=1)
                m_old = np.stack([d[feat].values.astype(float) for d in ens_old], axis=1)
                st_new = _metrics_from_matrix(yt, m_new)
                st_old = _metrics_from_matrix(yt, m_old)

                ms_rows.append({
                    "seed": seed,
                    "sampling_rate": p_rate,
                    "feature": feat,
                    "def05_mae_mean": st_new["mae_mean"],
                    "def05_mae_med": st_new["mae_med"],
                    "def05_rmse": st_new["rmse"],
                    "def05_medae_med": st_new["medae_med"],
                    "def05_pi90_coverage": st_new["pi90_coverage"],
                    "def05_pi90_width": st_new["pi90_width"],
                    "def05_below_q05_pct": st_new["below_q05_pct"],
                    "def05_above_q95_pct": st_new["above_q95_pct"],
                    "legacy_mae_mean": st_old["mae_mean"],
                    "legacy_rmse": st_old["rmse"],
                    "legacy_medae_med": st_old["medae_med"],
                    "legacy_pi90_coverage": st_old["pi90_coverage"],
                    "legacy_pi90_width": st_old["pi90_width"],
                    "legacy_below_q05_pct": st_old["below_q05_pct"],
                    "legacy_above_q95_pct": st_old["above_q95_pct"],
                    "b2_mae": float(np.mean(np.abs(yb2 - yt))),
                    "b2_rmse": float(np.sqrt(np.mean((yb2 - yt) ** 2))),
                    "b2_medae": float(np.median(np.abs(yb2 - yt))),
                })

    df_ms = pd.DataFrame(ms_rows)
    df_ms.to_csv(OUT_DIR / "def05_multiseed_results.csv", index=False)

    # ------------------------------------------------------------------
    # Part B: Seed 101 Detailed Calibration, Zero-Payload & Bucket Audits (n=5,000)
    # ------------------------------------------------------------------
    rng_b = np.random.default_rng(101)
    idx_b = rng_b.choice(len(X_test_full), size=5000, replace=False)
    X_te_b = X_test_full.iloc[idx_b].reset_index(drop=True)
    pb_true = pkt_bucket(X_te_b["total_fwd_packets"].values.astype(float))
    pay_b_true = payload_bucket(X_te_b["total_fwd_bytes"].values.astype(float))

    cal_rows: List[Dict[str, Any]] = []
    zp_rows: List[Dict[str, Any]] = []
    bkt_rows: List[Dict[str, Any]] = []

    for r_idx, p_rate in enumerate(RATES):
        stream_seed = 101 * 100 + r_idx
        sim = PacketSamplingSimulator(seed=stream_seed)
        X_deg = sim.sample_random(X_te_b, sampling_rate=p_rate, drop_unobserved=False)

        sdum_def05.rng = np.random.default_rng(stream_seed + 1)
        ens_new = sdum_def05.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)

        sdum_legacy.rng = np.random.default_rng(stream_seed + 1)
        ens_old = sdum_legacy.reconstruct_flow_ensemble(X_deg, sampling_rate=p_rate, n_mc_samples=N_MC)

        b2_imp = b2.impute(X_deg, sampling_rate=p_rate)

        yt = X_te_b["total_fwd_bytes"].values.astype(float)
        yb2 = b2_imp["total_fwd_bytes"].values.astype(float)
        m_new = np.stack([d["total_fwd_bytes"].values.astype(float) for d in ens_new], axis=1)
        m_old = np.stack([d["total_fwd_bytes"].values.astype(float) for d in ens_old], axis=1)

        # Calibration slices
        slices = {
            "ALL": np.ones(len(yt), dtype=bool),
            "zero_payload": (yt == 0.0),
            "positive_payload": (yt > 0.0),
        }
        for bkt in ["1_pkt", "2_to_3_pkts", "4_to_10_pkts", "11_to_50_pkts", "gt_50_pkts"]:
            slices[bkt] = (pb_true == bkt)

        for s_name, mask in slices.items():
            if not mask.any():
                continue
            for model_name, mat in [("def05", m_new), ("legacy", m_old)]:
                st = _metrics_from_matrix(yt[mask], mat[mask])
                cal_rows.append({
                    "sampling_rate": p_rate,
                    "model": model_name,
                    "slice": s_name,
                    "n_flows": int(mask.sum()),
                    **st,
                })

        # Zero-payload classification / hurdle prediction performance
        y_is_zero = (yt == 0.0).astype(int)
        p_zero_def05 = np.mean(m_new <= 1e-9, axis=1)
        p_zero_legacy = np.mean(m_old <= 1e-9, axis=1)
        pred_zero_def05 = (p_zero_def05 >= 0.5).astype(int)
        tp = int(np.sum((pred_zero_def05 == 1) & (y_is_zero == 1)))
        fp = int(np.sum((pred_zero_def05 == 1) & (y_is_zero == 0)))
        fn = int(np.sum((pred_zero_def05 == 0) & (y_is_zero == 1)))
        tn = int(np.sum((pred_zero_def05 == 0) & (y_is_zero == 0)))

        zp_rows.append({
            "sampling_rate": p_rate,
            "n_flows": len(yt),
            "true_zero_pct": float(np.mean(y_is_zero)),
            "def05_mean_p_zero": float(np.mean(p_zero_def05)),
            "legacy_mean_p_zero": float(np.mean(p_zero_legacy)),
            "def05_auroc": float(roc_auc_score(y_is_zero, p_zero_def05)),
            "def05_brier": float(brier_score_loss(y_is_zero, p_zero_def05)),
            "def05_accuracy": float((tp + tn) / len(yt)),
            "def05_precision": float(tp / max(1, tp + fp)),
            "def05_recall": float(tp / max(1, tp + fn)),
            "def05_f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
            "false_zero_rate": float(fp / max(1, fp + tn)),
            "false_positive_payload_rate": float(fn / max(1, tp + fn)),
        })

        # Bucket analysis (packet-count and payload-size)
        for b_type, b_arr, b_list in [
            ("packet_bucket", pb_true, ["1_pkt", "2_to_3_pkts", "4_to_10_pkts", "11_to_50_pkts", "gt_50_pkts"]),
            ("payload_bucket", pay_b_true, ["zero_payload", "small_1_100B", "medium_101_1000B", "large_gt_1000B"]),
        ]:
            for b_val in b_list:
                m = (b_arr == b_val)
                if not m.any():
                    continue
                st_new = _metrics_from_matrix(yt[m], m_new[m])
                st_old = _metrics_from_matrix(yt[m], m_old[m])
                bkt_rows.append({
                    "sampling_rate": p_rate,
                    "bucket_type": b_type,
                    "bucket": b_val,
                    "n_flows": int(m.sum()),
                    "def05_mae_mean": st_new["mae_mean"],
                    "def05_mae_med": st_new["mae_med"],
                    "def05_pi90_coverage": st_new["pi90_coverage"],
                    "def05_below_q05": st_new["below_q05_pct"],
                    "def05_above_q95": st_new["above_q95_pct"],
                    "legacy_mae_mean": st_old["mae_mean"],
                    "legacy_pi90_coverage": st_old["pi90_coverage"],
                    "b2_mae": float(np.mean(np.abs(yb2[m] - yt[m]))),
                })

    pd.DataFrame(cal_rows).to_csv(OUT_DIR / "def05_interval_calibration.csv", index=False)
    pd.DataFrame(zp_rows).to_csv(OUT_DIR / "def05_zero_payload_analysis.csv", index=False)
    pd.DataFrame(bkt_rows).to_csv(OUT_DIR / "def05_bucket_analysis.csv", index=False)

    # ------------------------------------------------------------------
    # Part C: Print Statistical Summary (Holm-Bonferroni across 10 seeds)
    # ------------------------------------------------------------------
    print("\n=== 10-Seed Summary: total_fwd_bytes (DEF-05 vs Legacy vs B2) ===")
    sub_fb = df_ms[df_ms["feature"] == "total_fwd_bytes"]
    pvals_b2_med, pvals_leg_cov = [], []
    for p_rate in RATES:
        s = sub_fb[sub_fb["sampling_rate"] == p_rate]
        _, pv_b2 = paired_wilcoxon_test(s["def05_mae_med"].values, s["b2_mae"].values)
        _, pv_cov = paired_wilcoxon_test(s["def05_pi90_coverage"].values, s["legacy_pi90_coverage"].values)
        pvals_b2_med.append(pv_b2)
        pvals_leg_cov.append(pv_cov)
    holm_b2_p, _ = holm_bonferroni_correction(pvals_b2_med, alpha=0.05)
    holm_cov_p, _ = holm_bonferroni_correction(pvals_leg_cov, alpha=0.05)

    for i, p_rate in enumerate(RATES):
        s = sub_fb[sub_fb["sampling_rate"] == p_rate]
        d_b2, _ = cliffs_delta(s["def05_mae_med"].values, s["b2_mae"].values)
        print(
            f"p={p_rate:.2f}: DEF05_MedMAE={s['def05_mae_med'].mean():.2f}+/-{s['def05_mae_med'].std():.2f}, "
            f"DEF05_MeanMAE={s['def05_mae_mean'].mean():.2f}+/-{s['def05_mae_mean'].std():.2f}, "
            f"Leg_MAE={s['legacy_mae_mean'].mean():.2f}, B2_MAE={s['b2_mae'].mean():.2f}, "
            f"PI90={s['def05_pi90_coverage'].mean():.3f} (Leg={s['legacy_pi90_coverage'].mean():.3f}, p_holm={holm_cov_p[i]:.4f}), "
            f"B2_vs_MedMAE(Cliff={d_b2:+.2f}, p_holm={holm_b2_p[i]:.4f})"
        )

    print("\n=== 10-Seed DEF-04 Regression Check: total_fwd_packets ===")
    sub_fp = df_ms[df_ms["feature"] == "total_fwd_packets"]
    for p_rate in RATES:
        s = sub_fp[sub_fp["sampling_rate"] == p_rate]
        print(
            f"p={p_rate:.2f}: DEF05_MAE={s['def05_mae_mean'].mean():.3f}, "
            f"Legacy_MAE={s['legacy_mae_mean'].mean():.3f}, "
            f"DEF05_PI90={s['def05_pi90_coverage'].mean():.3f}, "
            f"Legacy_PI90={s['legacy_pi90_coverage'].mean():.3f}"
        )

    # ------------------------------------------------------------------
    # Part D: Generate Figures
    # ------------------------------------------------------------------
    # Figure 1: Calibration & Tails by Sampling Rate
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rates_str = [f"{r:.2f}" for r in RATES]
    x = np.arange(len(RATES))

    cov_new = [sub_fb[sub_fb["sampling_rate"] == r]["def05_pi90_coverage"].mean() * 100 for r in RATES]
    cov_old = [sub_fb[sub_fb["sampling_rate"] == r]["legacy_pi90_coverage"].mean() * 100 for r in RATES]
    axes[0].plot(x, cov_new, "o-", linewidth=2, label="DEF-05 Conditional Hurdle", color="#1f77b4")
    axes[0].plot(x, cov_old, "s--", linewidth=2, label="DEF-04 Legacy Compound Gamma", color="#d62728")
    axes[0].axhline(90.0, color="black", linestyle=":", linewidth=1.5, label="Nominal 90% Target")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rates_str)
    axes[0].set_xlabel("Sampling Rate (p)")
    axes[0].set_ylabel("90% Prediction Interval Coverage (%)")
    axes[0].set_title("Forward-Byte 90% PI Coverage Across Sampling Rates")
    axes[0].set_ylim(35, 100)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    bel_new = [sub_fb[sub_fb["sampling_rate"] == r]["def05_below_q05_pct"].mean() * 100 for r in RATES]
    abv_new = [sub_fb[sub_fb["sampling_rate"] == r]["def05_above_q95_pct"].mean() * 100 for r in RATES]
    bel_old = [sub_fb[sub_fb["sampling_rate"] == r]["legacy_below_q05_pct"].mean() * 100 for r in RATES]
    abv_old = [sub_fb[sub_fb["sampling_rate"] == r]["legacy_above_q95_pct"].mean() * 100 for r in RATES]
    axes[1].plot(x, bel_new, "o-", label="DEF-05 Below q05", color="#1f77b4")
    axes[1].plot(x, abv_new, "^-", label="DEF-05 Above q95", color="#2ca02c")
    axes[1].plot(x, bel_old, "s--", label="Legacy Below q05", color="#d62728")
    axes[1].plot(x, abv_old, "v--", label="Legacy Above q95", color="#ff7f0e")
    axes[1].axhline(5.0, color="black", linestyle=":", linewidth=1.5, label="Nominal 5% Tail")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rates_str)
    axes[1].set_xlabel("Sampling Rate (p)")
    axes[1].set_ylabel("Tail Miss Rate (%)")
    axes[1].set_title("Lower & Upper Tail Miss Rates")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "def05_calibration_by_rate.png", dpi=180)
    plt.close()

    # Figure 2: MAE Comparison & Bucket Calibration
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    mae_med = [sub_fb[sub_fb["sampling_rate"] == r]["def05_mae_med"].mean() for r in RATES]
    mae_mean = [sub_fb[sub_fb["sampling_rate"] == r]["def05_mae_mean"].mean() for r in RATES]
    mae_old = [sub_fb[sub_fb["sampling_rate"] == r]["legacy_mae_mean"].mean() for r in RATES]
    mae_b2 = [sub_fb[sub_fb["sampling_rate"] == r]["b2_mae"].mean() for r in RATES]

    axes[0].plot(x, mae_med, "o-", linewidth=2, label="DEF-05 (Posterior Median)", color="#1f77b4")
    axes[0].plot(x, mae_mean, "d-.", linewidth=1.5, label="DEF-05 (Posterior Mean)", color="#17becf")
    axes[0].plot(x, mae_old, "s--", linewidth=1.8, label="DEF-04 Legacy", color="#d62728")
    axes[0].plot(x, mae_b2, "^:", linewidth=2, label="B2 (1/p Scaling)", color="#9467bd")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rates_str)
    axes[0].set_xlabel("Sampling Rate (p)")
    axes[0].set_ylabel("Forward-Byte MAE (bytes)")
    axes[0].set_title("Forward-Byte MAE Across Sampling Rates (10 Seeds)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    df_bkt = pd.DataFrame(bkt_rows)
    sub_bkt = df_bkt[(df_bkt["sampling_rate"] == 0.01) & (df_bkt["bucket_type"] == "packet_bucket")]
    bx = np.arange(len(sub_bkt))
    w = 0.36
    axes[1].bar(bx - w/2, sub_bkt["def05_pi90_coverage"] * 100, width=w, label="DEF-05", color="#1f77b4")
    axes[1].bar(bx + w/2, sub_bkt["legacy_pi90_coverage"] * 100, width=w, label="DEF-04 Legacy", color="#d62728")
    axes[1].axhline(90.0, color="black", linestyle=":", linewidth=1.5)
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(sub_bkt["bucket"].tolist(), rotation=15)
    axes[1].set_ylabel("90% PI Coverage (%)")
    axes[1].set_title("90% PI Coverage by Packet-Count Bucket (p=0.01)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "def05_error_and_buckets.png", dpi=180)
    plt.close()
    print("\nSaved all DEF-05 CSVs and figures successfully.")


if __name__ == "__main__":
    main()
