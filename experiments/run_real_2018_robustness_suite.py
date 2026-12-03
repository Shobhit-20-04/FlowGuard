"""
FlowGuard Robustness, Uncertainty Calibration, Operational Triage & MC Convergence Suite
=======================================================================================

Evaluates on validated CSE-CIC-IDS2018 (Thursday-01-03-2018) Protocol A splits
(data/processed_real_2018/) without modifying the test set:
1. Protocol-conditioned & temporal distribution shift
2. Uncertainty calibration (ECE 15-bin, Brier, reliability bins, input vs model epistemic)
3. Selective risk-coverage sweeps across thresholds
4. Secondary triage tier modeling (PCAP, EDR, secondary ML, human analyst)
5. Monte Carlo convergence (M = 10, 20, 30, 50, 100, 250, 500, 1000) with memory & latency
6. Publication-quality labeled plots
"""

import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
    compute_brier_score,
    compute_expected_calibration_error,
)
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import TreeEnsembleUncertaintyBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")
FIG_DIR = OUT_DIR / "figures"


def compute_reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        rows.append({
            "bin_idx": i,
            "bin_lower": float(lo),
            "bin_upper": float(hi),
            "count": cnt,
            "empirical_acc": float(np.mean(y_true[mask])) if cnt > 0 else float("nan"),
            "mean_conf": float(np.mean(y_prob[mask])) if cnt > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    cal_df = pd.read_parquet(DATA_DIR / "calibration.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train = train_df.drop(columns=["target_label"])
    y_train = train_df["target_label"]

    rng = np.random.default_rng(42)
    test_idx = rng.choice(len(test_df), size=5000, replace=False)
    X_test = test_df.drop(columns=["target_label"]).iloc[test_idx].reset_index(drop=True)
    y_test = test_df["target_label"].values[test_idx]

    cal_idx = rng.choice(len(cal_df), size=5000, replace=False)
    X_cal = cal_df.drop(columns=["target_label"]).iloc[cal_idx].reset_index(drop=True)
    y_cal = cal_df["target_label"].values[cal_idx]

    base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=150)
    base_clf.fit(X_train, y_train)

    b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=42)
    b4.fit(X_train, y_train)

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=30, random_state=42)
    sdum.fit(X_train)
    prop = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=30, alpha_confidence=0.90)
    sim = PacketSamplingSimulator(seed=42)

    # 1. Protocol & Temporal Shift Evaluation (p = 0.05)
    shift_rows = []
    for split_name, X_sp, y_sp in [("Calibration (Middle Window)", X_cal, y_cal), ("Test (Latest Window)", X_test, y_test)]:
        X_deg = sim.sample_random(X_sp, sampling_rate=0.05, drop_unobserved=False)
        prof = prop.propagate(X_deg, sampling_rate=0.05)
        eng = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05)
        ev = eng.evaluate(prof, y_sp, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
        shift_rows.append({
            "shift_axis": "Temporal Window",
            "slice": split_name,
            "n_samples": len(y_sp),
            "attack_rate": float(np.mean(y_sp)),
            "coverage": ev["coverage"],
            "selective_accuracy": ev["selective_accuracy"],
            "direct_fnr": ev["definite_fn_rate"],
            "cost_per_flow": ev["normalized_cost_per_flow"],
        })

    if "protocol" in X_test.columns:
        for proto_val, proto_lbl in [(6, "TCP (proto=6)"), (17, "UDP (proto=17)"), (0, "Other/HOPOPT (proto=0)")]:
            mask = X_test["protocol"].values == proto_val
            if int(np.sum(mask)) < 20:
                continue
            X_sub = X_test[mask].reset_index(drop=True)
            y_sub = y_test[mask]
            X_deg = sim.sample_random(X_sub, sampling_rate=0.05, drop_unobserved=False)
            prof = prop.propagate(X_deg, sampling_rate=0.05)
            eng = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05)
            ev = eng.evaluate(prof, y_sub, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
            shift_rows.append({
                "shift_axis": "Protocol Slice",
                "slice": proto_lbl,
                "n_samples": len(y_sub),
                "attack_rate": float(np.mean(y_sub)),
                "coverage": ev["coverage"],
                "selective_accuracy": ev["selective_accuracy"],
                "direct_fnr": ev["definite_fn_rate"],
                "cost_per_flow": ev["normalized_cost_per_flow"],
            })
    pd.DataFrame(shift_rows).to_csv(OUT_DIR / "robustness_shift_eval.csv", index=False)

    # 2. Uncertainty Calibration & Epistemic vs Input-Reconstruction Separation
    cal_summary_rows = []
    rel_bins_all = []
    for p_rate in [1.00, 0.10, 0.05, 0.01]:
        X_deg = sim.sample_random(X_test, sampling_rate=p_rate, drop_unobserved=False)
        prof = prop.propagate(X_deg, sampling_rate=p_rate)
        p_b4, var_b4, _, _ = b4.predict_with_uncertainty(X_deg)

        ece_fg = compute_expected_calibration_error(y_test, prof.risk_mean, n_bins=15)
        brier_fg = compute_brier_score(y_test, prof.risk_mean)
        ece_b4 = compute_expected_calibration_error(y_test, p_b4, n_bins=15)
        brier_b4 = compute_brier_score(y_test, p_b4)

        err_fg = np.abs((prof.risk_mean >= 0.5).astype(int) - y_test)
        corr_input_err = float(spearmanr(prof.risk_std, err_fg).statistic) if np.std(prof.risk_std) > 0 else 0.0
        corr_epist_err = float(spearmanr(np.sqrt(np.maximum(0.0, var_b4)), err_fg).statistic) if np.std(var_b4) > 0 else 0.0

        cal_summary_rows.append({
            "sampling_rate": p_rate,
            "fg_ece_15bin": ece_fg,
            "fg_brier": brier_fg,
            "fg_mean_input_std": float(np.mean(prof.risk_std)),
            "fg_mean_ci90_width": float(np.mean(prof.risk_q95 - prof.risk_q05)),
            "b4_ece_15bin": ece_b4,
            "b4_brier": brier_b4,
            "b4_mean_epistemic_std": float(np.mean(np.sqrt(np.maximum(0.0, var_b4)))),
            "spearman_input_std_vs_err": corr_input_err,
            "spearman_epistemic_std_vs_err": corr_epist_err,
        })

        bins_df = compute_reliability_bins(y_test, prof.risk_mean, n_bins=15)
        bins_df["sampling_rate"] = p_rate
        rel_bins_all.append(bins_df)

    pd.DataFrame(cal_summary_rows).to_csv(OUT_DIR / "uncertainty_calibration_summary.csv", index=False)
    rel_all_df = pd.concat(rel_bins_all, ignore_index=True)
    rel_all_df.to_csv(OUT_DIR / "calibration_reliability_bins.csv", index=False)

    # 3. Risk-Coverage Sweep at p=0.10 and p=0.01
    rc_rows = []
    for p_rate in [0.10, 0.01]:
        X_deg = sim.sample_random(X_test, sampling_rate=p_rate, drop_unobserved=False)
        prof = prop.propagate(X_deg, sampling_rate=p_rate)
        for tau_s in [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.49]:
            tau_a = 1.0 - tau_s
            eng = SafeThreeWayDecisionEngine(tau_safe=tau_s, tau_attack=tau_a, max_acceptable_variance=0.25, policy="quantile", alpha_confidence=0.90)
            ev = eng.evaluate(prof, y_test, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
            rc_rows.append({
                "sampling_rate": p_rate,
                "tau_safe": tau_s,
                "tau_attack": tau_a,
                "coverage": ev["coverage"],
                "investigation_rate": ev["investigation_rate"],
                "accepted_accuracy": ev["selective_accuracy"],
                "selective_risk": ev["selective_risk"],
                "direct_fnr": ev["definite_fn_rate"],
                "operational_cost": ev["normalized_cost_per_flow"],
            })
    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(OUT_DIR / "risk_coverage_sweep.csv", index=False)

    # 4. Secondary Triage Tier Modeling (Assumed Parameters, Strictly Separated)
    triage_tiers = [
        ("Automated PCAP Retrieval", 0.95, 0.01, 0.10),
        ("Host EDR Queries", 0.92, 0.02, 0.15),
        ("Secondary ML Classifier", 0.85, 0.05, 0.05),
        ("Human SOC Analyst", 0.98, 0.005, 2.00),
    ]
    triage_rows = []
    for p_rate in [1.00, 0.10, 0.05, 0.01]:
        X_deg = sim.sample_random(X_test, sampling_rate=p_rate, drop_unobserved=False)
        prof = prop.propagate(X_deg, sampling_rate=p_rate)
        eng = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05, policy="quantile", alpha_confidence=0.90)
        for tier_name, t_tpr, t_fpr, t_cost in triage_tiers:
            ev = eng.evaluate(prof, y_test, cost_fn=10.0, cost_fp=1.0, cost_inv=t_cost, secondary_triage_tpr=t_tpr, secondary_triage_fpr=t_fpr)
            res_fn = (1.0 - t_tpr) * ev["attack_investigated_count"]
            sec_fp = t_fpr * ev["benign_investigated_count"]
            total_post_cost = (10.0 * (ev["false_negatives_definite"] + res_fn) + 1.0 * (ev["false_positives_definite"] + sec_fp) + t_cost * ev["investigated_count"]) / len(y_test)
            triage_rows.append({
                "sampling_rate": p_rate,
                "triage_tier": tier_name,
                "assumed_tpr": t_tpr,
                "assumed_fpr": t_fpr,
                "assumed_inv_cost": t_cost,
                "investigation_rate": ev["investigation_rate"],
                "expected_residual_fn": res_fn,
                "expected_secondary_fp": sec_fp,
                "post_triage_dr_assumed": ev["post_triage_detection_rate"],
                "post_triage_total_cost": total_post_cost,
            })
    triage_df = pd.DataFrame(triage_rows)
    triage_df.to_csv(OUT_DIR / "secondary_triage_scenarios.csv", index=False)

    # 5. Monte Carlo Convergence on Real CSE-CIC-IDS2018 (M = 10..1000, 3 seeds)
    X_mc = X_test.iloc[:500].copy()
    y_mc = y_test[:500]
    X_mc_deg = sim.sample_random(X_mc, sampling_rate=0.05, drop_unobserved=False)
    eng_mc = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05, policy="quantile", alpha_confidence=0.90)

    sdum_ref = SamplingDistortionUncertaintyModel(n_mc_samples=1000, random_state=42)
    sdum_ref.fit(X_train)
    prop_ref = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_ref, n_mc_samples=1000, alpha_confidence=0.90)
    ref_prof = prop_ref.propagate(X_mc_deg, sampling_rate=0.05)
    ref_dec = eng_mc.decide(ref_prof).numeric_decisions

    mc_rows = []
    for m_val in [10, 20, 30, 50, 100, 250, 500, 1000]:
        for s_val in [42, 123, 456]:
            sdum_m = SamplingDistortionUncertaintyModel(n_mc_samples=m_val, random_state=s_val)
            sdum_m.fit(X_train)
            prop_m = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_m, n_mc_samples=m_val, alpha_confidence=0.90)
            tracemalloc.start()
            t0 = time.perf_counter()
            prof_m = prop_m.propagate(X_mc_deg, sampling_rate=0.05)
            dec_m = eng_mc.decide(prof_m).numeric_decisions
            dt = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            ev_m = eng_mc.evaluate(prof_m, y_mc, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
            mc_rows.append({
                "M": m_val,
                "seed": s_val,
                "mean_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_mean - ref_prof.risk_mean))),
                "var_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_variance - ref_prof.risk_variance))),
                "q95_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_q95 - ref_prof.risk_q95))),
                "decision_agreement": float(np.mean(dec_m == ref_dec)),
                "coverage": ev_m["coverage"],
                "operational_cost": ev_m["normalized_cost_per_flow"],
                "latency_us": (dt / len(X_mc_deg)) * 1e6,
                "peak_memory_mb": peak_bytes / (1024 * 1024),
            })
    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(OUT_DIR / "mc_convergence_real_2018.csv", index=False)

    # 6. Publication-Quality Plots (Explicitly labeled)
    # Fig 1: Reliability Diagram
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for p_rate, mk in [(1.00, "o"), (0.10, "s"), (0.01, "^")]:
        sub_b = rel_all_df[(rel_all_df["sampling_rate"] == p_rate) & (rel_all_df["count"] > 0)]
        ax.plot(sub_b["mean_conf"], sub_b["empirical_acc"], marker=mk, label=f"Bernoulli p={p_rate:.2f}")
    ax.set_xlabel("Mean Predicted Attack Probability")
    ax.set_ylabel("Empirical Attack Fraction")
    ax.set_title("Reliability Diagram | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | LightGBM + SDUM (M=30)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_reliability_calibration.png", dpi=200)
    plt.close(fig)

    # Fig 2: Risk-Coverage Curves
    fig, ax1 = plt.subplots(figsize=(6.5, 5))
    for p_rate, ls in [(0.10, "-"), (0.01, "--")]:
        sub_rc = rc_df[rc_df["sampling_rate"] == p_rate].sort_values("coverage")
        ax1.plot(sub_rc["coverage"], sub_rc["accepted_accuracy"], linestyle=ls, marker="o", label=f"Accepted Acc (p={p_rate:.2f})")
        ax1.plot(sub_rc["coverage"], 1.0 - sub_rc["direct_fnr"], linestyle=ls, marker="x", alpha=0.75, label=f"1 - Direct FNR (p={p_rate:.2f})")
    ax1.set_xlabel("Coverage (Fraction of Flows Accepted Without Deferral)")
    ax1.set_ylabel("Rate")
    ax1.set_title("Risk-Coverage Curves | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | Bernoulli Feature-Space | SAFE-3WD")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_risk_coverage_tradeoff.png", dpi=200)
    plt.close(fig)

    # Fig 3: Secondary Triage Total Post-Triage Cost
    fig, ax = plt.subplots(figsize=(7, 5))
    for tier_name, _, _, _ in triage_tiers:
        sub_t = triage_df[triage_df["triage_tier"] == tier_name].sort_values("sampling_rate")
        ax.plot(sub_t["sampling_rate"], sub_t["post_triage_total_cost"], marker="o", label=tier_name)
    ax.set_xscale("log")
    ax.set_xlabel("Bernoulli Sampling Rate p (log scale)")
    ax.set_ylabel("Assumed Post-Triage Cost per Flow")
    ax.set_title("Secondary Triage Scenario Cost | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | Assumed Tier TPR/FPR/Cost")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_secondary_triage_cost.png", dpi=200)
    plt.close(fig)

    # Fig 4: Monte Carlo Convergence
    mc_sum = mc_df.groupby("M").agg(
        agree=("decision_agreement", "mean"),
        q95_mae=("q95_mae_vs_ref", "mean"),
        lat=("latency_us", "mean"),
    ).reset_index()
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(mc_sum["M"], mc_sum["agree"], "b-o", label="Decision Agreement vs M=1000")
    ax1.set_xscale("log")
    ax1.set_xlabel("Monte Carlo Samples M (log scale)")
    ax1.set_ylabel("Decision Agreement", color="b")
    ax2 = ax1.twinx()
    ax2.plot(mc_sum["M"], mc_sum["q95_mae"], "r--s", label="q95 MAE vs M=1000")
    ax2.set_ylabel("q95 MAE", color="r")
    ax1.set_title("Monte Carlo Convergence | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=500, p=0.05 Bernoulli, 3 seeds)")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_mc_convergence_real2018.png", dpi=200)
    plt.close(fig)

    print("Robustness, calibration, triage, MC convergence, and figures complete.")


if __name__ == "__main__":
    main()
