"""
Generates Publication Figures and Tables strictly from verified CSV artifacts
in experiments/results_real_2018/ and experiments/results_journal/.
Does NOT fabricate blocked plots (cross-dataset CIC-IDS2017 or physical PCAP).
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

PKG_DIR = Path("docs/research/publication_package")
FIG_DIR = PKG_DIR / "PUBLICATION_FIGURES"
TBL_DIR = PKG_DIR / "TABLES"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

REAL_DIR = Path("experiments/results_real_2018")
JRNL_DIR = Path("experiments/results_journal")


def main() -> None:
    bc = pd.read_csv(REAL_DIR / "BASELINE_COMPARISON.csv")
    fg = pd.read_csv(REAL_DIR / "FLOWGUARD_METRICS.csv")
    rec = pd.read_csv(REAL_DIR / "RECONSTRUCTION_METRICS.csv")
    rc = pd.read_csv(REAL_DIR / "risk_coverage_sweep.csv")
    rel = pd.read_csv(REAL_DIR / "calibration_reliability_bins.csv")
    mc = pd.read_csv(REAL_DIR / "mc_convergence_real_2018.csv")
    abl = pd.read_csv(JRNL_DIR / "exp5_ablations_summary.csv")
    ci = pd.read_csv("data/manifests/CONFIDENCE_INTERVALS.csv")

    # Save canonical TABLES/
    bc.to_csv(TBL_DIR / "table1_real2018_baseline_comparison.csv", index=False)
    rec.to_csv(TBL_DIR / "table2_real2018_reconstruction.csv", index=False)
    mc.groupby("M").agg(
        mean_mae=("mean_mae_vs_ref", "mean"),
        q95_mae=("q95_mae_vs_ref", "mean"),
        agree_mean=("decision_agreement", "mean"),
        cost_mean=("operational_cost", "mean"),
        latency_us=("latency_us", "mean"),
        peak_memory_mb=("peak_memory_mb", "mean"),
    ).reset_index().to_csv(TBL_DIR / "table3_real2018_mc_convergence.csv", index=False)
    abl.to_csv(TBL_DIR / "table4_synthetic_ablations.csv", index=False)

    # Fig 1: System Architecture Diagram
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    boxes = [
        (0.02, 0.35, 0.16, 0.35, "1. Sampled Flow\n(k_fwd, k_bwd, V, IAT)\nFeature-Space / PCAP"),
        (0.22, 0.35, 0.20, 0.35, "2. SDUM Inversion\nNegBin + Emp. Bayes\nCompound Gamma + Copula"),
        (0.46, 0.35, 0.20, 0.35, "3. MC Propagation\nM=30 Draws -> LightGBM\nInput-Reconst. Risk [q05,q95]"),
        (0.70, 0.35, 0.27, 0.35, "4. SAFE-3WD Decision\nACCEPT Benign / BLOCK Attack\nDEFER -> Automated Triage"),
    ]
    for x, y, w, h, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc="#e8f1fa", ec="#1f4e79", lw=1.5)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold")
    for x0, x1 in [(0.19, 0.215), (0.43, 0.455), (0.67, 0.695)]:
        ax.annotate("", xy=(x1, 0.525), xytext=(x0, 0.525), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1f4e79"))
    ax.set_title("FlowGuard System Architecture & Reconstruction-to-Decision Pipeline", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_system_architecture.png", dpi=200)
    plt.close(fig)

    # Fig 2: Reconstruction Error Comparison (Real CSE-CIC-IDS2018)
    sub_rec = rec[rec["sampling_rate"].isin([0.10, 0.05, 0.01]) & rec["feature"].isin(["total_fwd_packets", "total_bwd_packets"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, feat in zip(axes, ["total_fwd_packets", "total_bwd_packets"]):
        df_f = sub_rec[sub_rec["feature"] == feat].sort_values("sampling_rate")
        x = np.arange(len(df_f))
        w = 0.35
        ax.bar(x - w / 2, df_f["sdum_mae"], w, label="SDUM (M=30)", color="#1f77b4")
        ax.bar(x + w / 2, df_f["b2_mae"], w, label="B2: 1/p Rescaling", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels([f"p={r:.2f}" for r in df_f["sampling_rate"]])
        ax.set_ylabel("MAE (packets)")
        ax.set_title(f"{feat}")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Packet-Count Reconstruction MAE | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000, Seed 42) | Bernoulli Feature-Space", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_reconstruction_error.png", dpi=200)
    plt.close(fig)

    # Fig 3: Operational Cost vs Sampling Rate with 95% CIs
    ci_bern = ci[ci["condition"].isin(["bernoulli", "unseen_bernoulli_0.005"])].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "B4: Tree Ensemble", "FlowGuard (SDUM+SAFE-3WD)"]:
        sub = ci_bern[ci_bern["method"] == m].sort_values("sampling_rate")
        y = sub["cost_mean"].values
        yerr = np.vstack([np.maximum(0, y - sub["cost_ci95_low"].values), np.maximum(0, sub["cost_ci95_high"].values - y)])
        ax.errorbar(sub["sampling_rate"], y, yerr=yerr, marker="o", capsize=3, label=m)
    ax.set_xscale("log")
    ax.set_xlabel("Bernoulli Sampling Rate p (log scale)")
    ax.set_ylabel("Normalized Operational Cost per Flow (C_FN=10, C_FP=1, C_INV=0.15)")
    ax.set_title("Operational Cost vs Sampling Rate (with 95% Bootstrap CI)\nCSE-CIC-IDS2018 (01-03-2018) Protocol A Test (n=5000, 3 seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_sampling_rate_cost_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 4: Honest F1 vs Operational Cost across Baselines at p=0.01
    sub_01 = bc[(bc["condition"] == "bernoulli") & (bc["sampling_rate"] == 0.01)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(sub_01))
    w = 0.35
    ax.bar(x - w / 2, sub_01["f1_mean"], w, label="Forced-Binary F1 (cov=1.0)", color="#2ca02c")
    ax.bar(x + w / 2, sub_01["cost_mean"], w, label="Operational Cost / Flow", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(sub_01["method"], rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Score / Cost")
    ax.set_title("F1 vs Operational Cost at p=0.01 Bernoulli | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000, 3 seeds) | B3 leads F1; FlowGuard minimizes Cost")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_baseline_f1_vs_cost.png", dpi=200)
    plt.close(fig)

    # Fig 5: Ablation Comparison (Synthetic Journal Suite)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(abl))
    ax.bar(x, abl["cost_mean"], yerr=[abl["cost_mean"] - abl["cost_ci95_low"], abl["cost_ci95_high"] - abl["cost_mean"]], capsize=3, color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(abl["variant"], rotation=25, ha="right", fontsize=7.5)
    ax.set_ylabel("Operational Cost per Flow (95% CI)")
    ax.set_title("Component Ablation Study [SYNTHETIC BENCHMARK - 50k Flows]\nexp5_ablations_summary.csv | Bernoulli p=0.01")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_ablation_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 6: Risk-Coverage
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for p_rate, ls in [(0.10, "-"), (0.01, "--")]:
        sub_rc = rc[rc["sampling_rate"] == p_rate].sort_values("coverage")
        ax.plot(sub_rc["coverage"], sub_rc["accepted_accuracy"], linestyle=ls, marker="o", label=f"Accepted Acc (p={p_rate:.2f})")
        ax.plot(sub_rc["coverage"], sub_rc["direct_fnr"], linestyle=ls, marker="x", label=f"Direct FNR (p={p_rate:.2f})")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Rate")
    ax.set_title("Risk-Coverage Curves | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000, Seed 42) | SAFE-3WD")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_risk_coverage_curves.png", dpi=200)
    plt.close(fig)

    # Fig 7: Coverage vs Investigation Rate across Bernoulli rates
    fg_b = fg[fg["condition"] == "bernoulli"].sort_values("sampling_rate")
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.plot(fg_b["sampling_rate"], fg_b["coverage_mean"], "g-o", label="Coverage (Accept Benign + Block Attack)")
    ax.plot(fg_b["sampling_rate"], fg_b["investigation_rate_mean"], "r--s", label="Investigation Rate (Defer)")
    ax.set_xscale("log")
    ax.set_xlabel("Bernoulli Sampling Rate p (log scale)")
    ax.set_ylabel("Fraction of Flows")
    ax.set_title("Coverage vs Investigation Rate | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000, 3 seeds) | SAFE-3WD (M=30)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_coverage_vs_investigation.png", dpi=200)
    plt.close(fig)

    # Fig 8: Uncertainty Calibration
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for p_rate, mk in [(1.00, "o"), (0.10, "s"), (0.01, "^")]:
        sub_b = rel[(rel["sampling_rate"] == p_rate) & (rel["count"] > 0)]
        ax.plot(sub_b["mean_conf"], sub_b["empirical_acc"], marker=mk, label=f"Bernoulli p={p_rate:.2f}")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Attack Fraction")
    ax.set_title("15-Bin Reliability Diagram | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000, Seed 42) | LightGBM + SDUM (M=30)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_uncertainty_calibration.png", dpi=200)
    plt.close(fig)

    # Fig 9: MC Convergence & Runtime
    mc_sum = mc.groupby("M").agg(agree=("decision_agreement", "mean"), lat=("latency_us", "mean")).reset_index()
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(mc_sum["M"], mc_sum["agree"], "b-o", label="Decision Agreement vs M=1000")
    ax1.set_xscale("log")
    ax1.set_xlabel("Monte Carlo Samples M (log scale)")
    ax1.set_ylabel("Decision Agreement", color="b")
    ax2 = ax1.twinx()
    ax2.plot(mc_sum["M"], mc_sum["lat"], "m--^", label="Latency (us/flow)")
    ax2.set_ylabel("Latency (microseconds/flow)", color="m")
    ax1.set_title("Monte Carlo Convergence & Latency | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=200, p=0.05 Bernoulli, 3 seeds)")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_mc_convergence_runtime.png", dpi=200)
    plt.close(fig)

    print("Generated 9 publication figures and 4 tables in docs/research/publication_package/")


if __name__ == "__main__":
    main()
