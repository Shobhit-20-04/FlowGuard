"""
Generates final 10-seed statistical comparisons, publication tables (CSV + Markdown
with provenance metadata), publication figures, and the Experiment Provenance Index
directly from verified raw outputs.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)


def _summarize_with_ci(df: pd.DataFrame, group_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols):
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        row["n_seeds"] = int(grp["seed"].nunique()) if "seed" in grp.columns else len(grp)
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                m, lo, hi = compute_bootstrap_ci(vals, n_bootstraps=2000, random_state=42)
                row[f"{col}_mean"] = m
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_ci_low"] = lo
                row[f"{col}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_seed_matched_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs strictly seed-matched paired Wilcoxon tests + Holm-Bonferroni FWER
    correction + Cliff's delta + Cohen's d across all (mechanism, sampling_rate)
    comparing FlowGuard (SDUM+SAFE-3WD) and FlowGuard+Platt against each baseline.
    """
    raw_rows: List[Dict[str, Any]] = []
    baselines = ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "B4: Tree Ensemble"]
    fg_methods = ["FlowGuard (SDUM+SAFE-3WD)", "FlowGuard+Platt (Calibrated)"]
    metrics = [
        ("operational_cost", "lower_better"),
        ("pr_auc", "higher_better"),
        ("ece_15", "lower_better"),
        ("adaptive_ece_15", "lower_better"),
        ("brier_score", "lower_better"),
        ("selective_accuracy", "higher_better"),
    ]

    for (mech, rate), cond_df in df.groupby(["mechanism", "sampling_rate"]):
        for fg_m in fg_methods:
            fg_sub = cond_df[cond_df["method"] == fg_m].set_index("seed")
            for base_m in baselines:
                b_sub = cond_df[cond_df["method"] == base_m].set_index("seed")
                common_seeds = sorted(set(fg_sub.index).intersection(set(b_sub.index)))
                if len(common_seeds) != 10:
                    raise ValueError(f"Expected 10 matched seeds for {mech}@{rate} {fg_m} vs {base_m}, got {len(common_seeds)}")
                for metric, direction in metrics:
                    a = fg_sub.loc[common_seeds, metric].to_numpy(dtype=float)
                    b = b_sub.loc[common_seeds, metric].to_numpy(dtype=float)
                    stat, p_val = paired_wilcoxon_test(a, b)
                    cd, cd_interp = cliffs_delta(a, b)
                    d_val, d_interp = cohens_d(a, b)
                    diff = float(np.mean(a - b))
                    fg_better = (diff < 0) if direction == "lower_better" else (diff > 0)
                    raw_rows.append({
                        "mechanism": mech,
                        "sampling_rate": rate,
                        "flowguard_variant": fg_m,
                        "baseline": base_m,
                        "metric": metric,
                        "direction": direction,
                        "n_paired_seeds": len(common_seeds),
                        "fg_mean": float(np.mean(a)),
                        "baseline_mean": float(np.mean(b)),
                        "mean_diff_fg_minus_base": diff,
                        "flowguard_outperforms": bool(fg_better),
                        "wilcoxon_stat": stat,
                        "p_value_raw": p_val,
                        "cliffs_delta": cd,
                        "cliffs_interp": cd_interp,
                        "cohens_d": d_val,
                        "cohens_interp": d_interp,
                    })

    res_df = pd.DataFrame(raw_rows)
    # Apply Holm-Bonferroni per (flowguard_variant, metric) family
    res_df["p_value_holm"] = np.nan
    res_df["significant_holm_0.05"] = False
    for (_, _), idx in res_df.groupby(["flowguard_variant", "metric"]).groups.items():
        pvals = res_df.loc[idx, "p_value_raw"].tolist()
        adj_p, rej = holm_bonferroni_correction(pvals, alpha=0.05)
        res_df.loc[idx, "p_value_holm"] = adj_p
        res_df.loc[idx, "significant_holm_0.05"] = rej
    return res_df


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def _write_md_table(df: pd.DataFrame, path: Path, title: str, provenance: str) -> None:
    lines = [f"# {title}", "", f"**Provenance:** {provenance}", "", _df_to_md(df), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    res_dir = Path("results/publication_final")
    tab_dir = Path("tables/publication_final")
    fig_dir = Path("figures/publication_final")
    res_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(res_dir / "final_10seed_raw_results.csv")
    recon_raw = pd.read_csv(res_dir / "final_10seed_reconstruction_raw.csv")

    metric_cols = [
        "accuracy", "precision", "recall", "f1_score", "fpr", "fnr",
        "roc_auc", "pr_auc", "ece_15", "adaptive_ece_15", "brier_score", "log_loss",
        "coverage", "investigation_rate", "selective_accuracy", "selective_risk",
        "operational_cost", "inference_time_ms", "throughput_flows_per_sec",
    ]
    summary_df = _summarize_with_ci(raw_df, ["mechanism", "sampling_rate", "method"], metric_cols)
    summary_df.to_csv(res_dir / "final_10seed_summary.csv", index=False)

    recon_summary = _summarize_with_ci(
        recon_raw,
        ["mechanism", "sampling_rate", "method"],
        ["fwd_packets_mae", "fwd_packets_rmse", "fwd_bytes_mae", "fwd_bytes_rmse"],
    )
    recon_summary.to_csv(res_dir / "final_10seed_reconstruction_summary.csv", index=False)

    paired_df = _paired_seed_matched_tests(raw_df)
    paired_df.to_csv(res_dir / "final_10seed_paired_stats.csv", index=False)

    seeds_str = str(sorted(raw_df["seed"].unique().tolist()))
    prov_base = f"Source: results/publication_final/final_10seed_raw_results.csv | Dataset: data/processed/{{train,calibration,test}}.parquet | Seeds: {seeds_str}"

    # Table 1: Classification & Calibration (Bernoulli rates)
    t1 = summary_df[summary_df["mechanism"] == "bernoulli"][[
        "sampling_rate", "method", "f1_score_mean", "roc_auc_mean", "pr_auc_mean",
        "ece_15_mean", "adaptive_ece_15_mean", "brier_score_mean", "log_loss_mean",
    ]].round(4)
    t1.to_csv(tab_dir / "table1_classification_and_calibration.csv", index=False)
    _write_md_table(t1, tab_dir / "table1_classification_and_calibration.md", "Table 1: 10-Seed Classification & Calibration Metrics (Bernoulli)", prov_base)

    # Table 2: Selective & Operational Cost
    t2 = summary_df[[
        "mechanism", "sampling_rate", "method", "coverage_mean", "investigation_rate_mean",
        "selective_accuracy_mean", "selective_risk_mean", "operational_cost_mean", "operational_cost_ci_low", "operational_cost_ci_high",
    ]].round(4)
    t2.to_csv(tab_dir / "table2_selective_and_cost.csv", index=False)
    _write_md_table(t2, tab_dir / "table2_selective_and_cost.md", "Table 2: 10-Seed Selective Coverage, Risk & Operational Cost (C_FN=10, C_FP=1, C_INV=0.15)", prov_base)

    # Table 3: Reconstruction Quality
    t3 = recon_summary[[
        "mechanism", "sampling_rate", "method", "fwd_packets_mae_mean", "fwd_packets_rmse_mean",
        "fwd_bytes_mae_mean", "fwd_bytes_rmse_mean",
    ]].round(4)
    t3.to_csv(tab_dir / "table3_reconstruction_quality.csv", index=False)
    _write_md_table(t3, tab_dir / "table3_reconstruction_quality.md", "Table 3: 10-Seed Reconstruction MAE & RMSE (SDUM vs B2 1/p)", f"Source: results/publication_final/final_10seed_reconstruction_raw.csv | Seeds: {seeds_str}")

    # Table 4: Paired Statistical Tests
    t4 = paired_df[[
        "mechanism", "sampling_rate", "flowguard_variant", "baseline", "metric",
        "fg_mean", "baseline_mean", "flowguard_outperforms", "p_value_holm", "significant_holm_0.05", "cliffs_delta", "cohens_d",
    ]].round(5)
    t4.to_csv(tab_dir / "table4_paired_statistical_tests.csv", index=False)
    _write_md_table(t4, tab_dir / "table4_paired_statistical_tests.md", "Table 4: Seed-Matched Paired Wilcoxon + Holm-Bonferroni + Effect Sizes", prov_base)

    # Table 5: Runtime & Throughput
    t5 = summary_df[summary_df["mechanism"] == "bernoulli"][[
        "sampling_rate", "method", "inference_time_ms_mean", "throughput_flows_per_sec_mean",
    ]].round(2)
    t5.to_csv(tab_dir / "table5_runtime_and_throughput.csv", index=False)
    _write_md_table(t5, tab_dir / "table5_runtime_and_throughput.md", "Table 5: 10-Seed Inference Runtime (ms / 2500 flows) & Throughput (flows/s)", prov_base)

    # Table 6: DEF Synthesis + Provenance Index
    prov_index = pd.DataFrame([
        {"artifact_id": "DEF-01", "scope": "CSE-CIC-IDS2018 Multi-Day (4 days), Chronological & Cross-Day", "source_file": "results/def01/def01_multiday_summary.csv", "seeds": "[101, 202, 303, 404, 505]", "status": "VERIFIED (CIC-IDS2017 BLOCKED)"},
        {"artifact_id": "DEF-02", "scope": "Physical PCAP Parser, Samplers & Flow Exporter", "source_file": "results/def02/FLOW_MATCHING_AUDIT.csv", "seeds": "N/A (0 PCAPs)", "status": "BLOCKED (0 local PCAPs; fixture verified)"},
        {"artifact_id": "DEF-04/05", "scope": "Sparse Forward Packet Posterior & Conditional Hurdle Bytes", "source_file": "experiments/results_real_2018/def04_multiseed_results.csv", "seeds": "[101..1010] (10 seeds)", "status": "VERIFIED"},
        {"artifact_id": "DEF-05-ECE", "scope": "Prevalence-Aware Calibration, Prior vs Conditional Shift & SAFE-3WD", "source_file": "results/def05_ece/prevalence_calibration_summary.csv", "seeds": "[42, 101, 202, 303, 404]", "status": "VERIFIED"},
        {"artifact_id": "FINAL-10SEED", "scope": "Unified 10-Seed Replication (Classification, Calibration, Cost, Recon, Runtime)", "source_file": "results/publication_final/final_10seed_raw_results.csv", "seeds": seeds_str, "status": "VERIFIED"},
    ])
    prov_index.to_csv(tab_dir / "EXPERIMENT_PROVENANCE_INDEX.csv", index=False)
    prov_index.to_csv(res_dir / "EXPERIMENT_PROVENANCE_INDEX.csv", index=False)

    # Figures
    bern = summary_df[summary_df["mechanism"] == "bernoulli"].sort_values("sampling_rate", ascending=False)
    rates_lbl = [f"{r:.2f}" for r in sorted(bern["sampling_rate"].unique(), reverse=True)]
    x = np.arange(len(rates_lbl))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "FlowGuard (SDUM+SAFE-3WD)", "FlowGuard+Platt (Calibrated)"]:
        sub = bern[bern["method"] == method].sort_values("sampling_rate", ascending=False)
        axes[0].plot(x, sub["operational_cost_mean"], marker="o", label=method)
        axes[1].plot(x, sub["selective_accuracy_mean"], marker="s", label=method)
    for ax, ylabel, title in zip(axes, ["Operational Cost / Flow", "Selective Accuracy"], ["10-Seed Operational Cost vs Sampling Rate", "10-Seed Selective Accuracy vs Sampling Rate"]):
        ax.set_xticks(x)
        ax.set_xticklabels(rates_lbl)
        ax.set_xlabel("Bernoulli Sampling Rate (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_10seed_cost_and_selective_accuracy.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in ["B1: Oblivious", "B3: Sampling-Augmented", "FlowGuard (SDUM+SAFE-3WD)", "FlowGuard+Platt (Calibrated)"]:
        sub = bern[bern["method"] == method].sort_values("sampling_rate", ascending=False)
        axes[0].plot(x, sub["ece_15_mean"], marker="o", label=method)
        axes[1].plot(x, sub["brier_score_mean"], marker="s", label=method)
    for ax, ylabel, title in zip(axes, ["ECE (15 Equal-Width Bins)", "Brier Score"], ["10-Seed ECE vs Sampling Rate", "10-Seed Brier Score vs Sampling Rate"]):
        ax.set_xticks(x)
        ax.set_xticklabels(rates_lbl)
        ax.set_xlabel("Bernoulli Sampling Rate (p)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_10seed_calibration_ece_and_brier.png", dpi=150)
    plt.close(fig)

    # Fig 3: Reconstruction MAE
    r_bern = recon_summary[recon_summary["mechanism"] == "bernoulli"].sort_values("sampling_rate", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in ["B2: Rescaling (1/p)", "SDUM"]:
        sub = r_bern[r_bern["method"] == m].sort_values("sampling_rate", ascending=False)
        ax.plot(x, sub["fwd_packets_mae_mean"], marker="o", label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(rates_lbl)
    ax.set_xlabel("Bernoulli Sampling Rate (p)")
    ax.set_ylabel("Forward Packet Count MAE")
    ax.set_title("10-Seed Reconstruction MAE: SDUM vs B2 (1/p)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_10seed_reconstruction_mae_rmse.png", dpi=150)
    plt.close(fig)

    print("Generated all publication_final tables, figures, and provenance index.")


if __name__ == "__main__":
    main()
