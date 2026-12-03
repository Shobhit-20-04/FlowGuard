"""
FlowGuard Real-World Intrusion Detection Benchmark & Baseline Evaluation
=======================================================================

Evaluates B1 (Oblivious), B2 (1/p Rescaling), B3 (Sampling-Augmented),
B4 (Tree Ensemble Uncertainty), and FlowGuard (SDUM + SAFE-3WD) on the
validated CSE-CIC-IDS2018 (Thursday-01-03-2018) Protocol A temporal splits.

All sampling mechanisms use PacketSamplingSimulator (feature-space approximation).
CIC-IDS2017 is currently BLOCKED (0 raw CSVs present).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    compute_bootstrap_ci,
    paired_wilcoxon_test,
)
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
    compute_classification_metrics,
    compute_selective_metrics,
)
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import (
    DeterministicRescalingBaseline,
    ObliviousBaseline,
    SamplingAugmentedBaseline,
    TreeEnsembleUncertaintyBaseline,
)
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")
RAW_DIR = OUT_DIR / "RAW_SEED_RESULTS"
CM_DIR = OUT_DIR / "CONFUSION_MATRICES"
CFG_DIR = OUT_DIR / "BENCHMARK_CONFIGS"

SEEDS = [42, 123, 456]
BERNOULLI_RATES = [1.00, 0.50, 0.20, 0.10, 0.05, 0.02, 0.01]
COST_FN = 10.0
COST_FP = 1.0
COST_INV = 0.15
SEC_TPR = 0.90  # Assumed scenario parameter (not observed FlowGuard detection)
SEC_FPR = 0.02  # Assumed scenario parameter
N_MC = 30
EVAL_SUBSET = 5000
CAL_SUBSET = 5000


def _compute_cost(fp: int, fn: int, inv: int, n_total: int) -> float:
    return float((COST_FN * fn + COST_FP * fp + COST_INV * inv) / max(1, n_total))


def _eval_binary_model(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    seed: int,
    condition: str,
    rate: float,
) -> Dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred, y_prob=y_prob)
    cost = _compute_cost(m["false_positives"], m["false_negatives"], 0, len(y_true))
    return {
        "seed": seed,
        "condition": condition,
        "sampling_rate": rate,
        "method": name,
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1_score": m["f1_score"],
        "roc_auc": m.get("roc_auc", float("nan")),
        "pr_auc": m.get("pr_auc", float("nan")),
        "fpr": m["false_positive_rate"],
        "fnr": m["false_negative_rate"],
        "brier_score": m.get("brier_score", float("nan")),
        "ece": m.get("expected_calibration_error", m.get("ece", float("nan"))),
        "coverage": 1.0,
        "investigation_rate": 0.0,
        "accepted_accuracy": m["accuracy"],
        "selective_risk": 1.0 - m["accuracy"],
        "operational_cost": cost,
        "tp": m["true_positives"],
        "tn": m["true_negatives"],
        "fp": m["false_positives"],
        "fn": m["false_negatives"],
        "inv_count": 0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": "CSE-CIC-IDS2018 (Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv)",
        "data_dir": str(DATA_DIR),
        "protocol": "Protocol A (Chronological Temporal Split)",
        "sampling_simulator": "PacketSamplingSimulator (feature-space approximation)",
        "seeds": SEEDS,
        "bernoulli_rates": BERNOULLI_RATES,
        "extra_conditions": ["periodic_M20", "asymmetric_0.10_0.01", "burst_loss_0.15_b5", "unseen_bernoulli_0.005"],
        "n_mc_samples": N_MC,
        "cost_matrix": {"cost_fn": COST_FN, "cost_fp": COST_FP, "cost_inv": COST_INV},
        "secondary_triage_assumption": {"tpr": SEC_TPR, "fpr": SEC_FPR},
        "eval_subset": EVAL_SUBSET,
        "cal_subset": CAL_SUBSET,
    }
    with open(CFG_DIR / "benchmark_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    cal_df = pd.read_parquet(DATA_DIR / "calibration.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train = train_df.drop(columns=["target_label"])
    y_train = train_df["target_label"]
    X_cal_full = cal_df.drop(columns=["target_label"])
    y_cal_full = cal_df["target_label"].values
    X_test_full = test_df.drop(columns=["target_label"])
    y_test_full = test_df["target_label"].values

    all_rows: List[Dict[str, Any]] = []
    fg_rows: List[Dict[str, Any]] = []
    rec_rows: List[Dict[str, Any]] = []
    cm_records: List[Dict[str, Any]] = []

    recon_cols = [
        "total_fwd_packets",
        "total_bwd_packets",
        "total_fwd_bytes",
        "total_bwd_bytes",
        "flow_duration",
        "flow_iat_mean",
    ]

    for seed in SEEDS:
        print(f"=== Running Seed {seed} ===")
        rng = np.random.default_rng(seed)

        # Deterministic stratified-style or seeded index subsets for cal & test
        cal_idx = rng.choice(len(X_cal_full), size=min(CAL_SUBSET, len(X_cal_full)), replace=False)
        test_idx = rng.choice(len(X_test_full), size=min(EVAL_SUBSET, len(X_test_full)), replace=False)
        X_cal = X_cal_full.iloc[cal_idx].reset_index(drop=True)
        y_cal = y_cal_full[cal_idx]
        X_test = X_test_full.iloc[test_idx].reset_index(drop=True)
        y_test = y_test_full[test_idx]

        # Fit shared base classifier (used by B1, B2, and FlowGuard)
        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=150)
        base_clf.fit(X_train, y_train)

        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed)
        b3.fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed)
        b4.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=N_MC, random_state=seed)
        sdum.fit(X_train)
        prop = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=N_MC, alpha_confidence=0.90)

        sim = PacketSamplingSimulator(seed=seed)

        # Define evaluation conditions
        conditions = [("bernoulli", r) for r in BERNOULLI_RATES] + [
            ("unseen_bernoulli_0.005", 0.005),
            ("periodic_M20", 0.05),
            ("asymmetric_0.10_0.01", 0.055),
            ("burst_loss_0.15_b5", 0.85),
        ]

        for cond_name, rate_param in conditions:
            # Generate degraded Calibration and Test sets with identical simulator seed per condition
            if cond_name in ("bernoulli", "unseen_bernoulli_0.005"):
                X_cal_deg = sim.sample_random(X_cal, sampling_rate=rate_param, drop_unobserved=False)
                X_test_deg = sim.sample_random(X_test, sampling_rate=rate_param, drop_unobserved=False)
                eff_p = rate_param
            elif cond_name == "periodic_M20":
                X_cal_deg = sim.sample_periodic(X_cal, sampling_interval=20, phase_randomization=True)
                X_test_deg = sim.sample_periodic(X_test, sampling_interval=20, phase_randomization=True)
                eff_p = 0.05
            elif cond_name == "asymmetric_0.10_0.01":
                X_cal_deg = sim.sample_asymmetric(X_cal, forward_rate=0.10, backward_rate=0.01)
                X_test_deg = sim.sample_asymmetric(X_test, forward_rate=0.10, backward_rate=0.01)
                eff_p = 0.055
            else:
                X_cal_deg = sim.sample_burst_loss(X_cal, loss_rate=0.15, burst_length=5.0)
                X_test_deg = sim.sample_burst_loss(X_test, loss_rate=0.15, burst_length=5.0)
                eff_p = 0.85

            # 1. B1 Oblivious
            p_b1 = b1.predict_proba(X_test_deg)
            y_b1 = (p_b1 >= 0.5).astype(int)
            all_rows.append(_eval_binary_model("B1: Oblivious", y_test, y_b1, p_b1, seed, cond_name, eff_p))

            # 2. B2 Deterministic 1/p Rescaling
            p_b2 = b2.predict_proba(X_test_deg, sampling_rate=eff_p)
            y_b2 = (p_b2 >= 0.5).astype(int)
            all_rows.append(_eval_binary_model("B2: Rescaling (1/p)", y_test, y_b2, p_b2, seed, cond_name, eff_p))

            # 3. B3 Sampling-Augmented
            p_b3 = b3.predict_proba(X_test_deg)
            y_b3 = (p_b3 >= 0.5).astype(int)
            all_rows.append(_eval_binary_model("B3: Sampling-Augmented", y_test, y_b3, p_b3, seed, cond_name, eff_p))

            # 4. B4 Tree Ensemble Uncertainty
            p_b4, var_b4, dec_b4, acc_pred_b4 = b4.predict_with_uncertainty(X_test_deg)
            sel_b4 = compute_selective_metrics(y_test, dec_b4, acc_pred_b4)
            is_acc_b4 = acc_pred_b4 != -1
            fp_b4 = int(np.sum((y_test == 0) & (acc_pred_b4 == 1)))
            fn_b4 = int(np.sum((y_test == 1) & (acc_pred_b4 == 0)))
            tp_b4 = int(np.sum((y_test == 1) & (acc_pred_b4 == 1)))
            tn_b4 = int(np.sum((y_test == 0) & (acc_pred_b4 == 0)))
            inv_b4 = int(np.sum(acc_pred_b4 == -1))
            cost_b4 = _compute_cost(fp_b4, fn_b4, inv_b4, len(y_test))
            m_b4 = compute_classification_metrics(y_test, (p_b4 >= 0.5).astype(int), y_prob=p_b4)
            all_rows.append({
                "seed": seed,
                "condition": cond_name,
                "sampling_rate": eff_p,
                "method": "B4: Tree Ensemble",
                "accuracy": m_b4["accuracy"],
                "precision": m_b4["precision"],
                "recall": m_b4["recall"],
                "f1_score": m_b4["f1_score"],
                "roc_auc": m_b4.get("roc_auc", float("nan")),
                "pr_auc": m_b4.get("pr_auc", float("nan")),
                "fpr": m_b4["false_positive_rate"],
                "fnr": m_b4["false_negative_rate"],
                "brier_score": m_b4.get("brier_score", float("nan")),
                "ece": m_b4.get("expected_calibration_error", m_b4.get("ece", float("nan"))),
                "coverage": sel_b4["coverage"],
                "investigation_rate": sel_b4["investigation_rate"],
                "accepted_accuracy": sel_b4["selective_accuracy"],
                "selective_risk": sel_b4["selective_risk"],
                "operational_cost": cost_b4,
                "tp": tp_b4,
                "tn": tn_b4,
                "fp": fp_b4,
                "fn": fn_b4,
                "inv_count": inv_b4,
            })

            # 5. FlowGuard (SDUM + SAFE-3WD calibrated strictly on Calibration split)
            cal_prof = prop.propagate(X_cal_deg, sampling_rate=eff_p)
            calibrator = CostSensitiveThresholdCalibrator(
                cost_fn=COST_FN,
                cost_fp=COST_FP,
                cost_inv=COST_INV,
                min_coverage=0.10,
                grid_steps=15,
                policy="quantile",
                alpha_confidence=0.90,
            )
            calibrator.fit(cal_prof, y_cal)
            engine = SafeThreeWayDecisionEngine(
                tau_safe=calibrator.optimal_tau_safe_,
                tau_attack=calibrator.optimal_tau_attack_,
                max_acceptable_variance=calibrator.optimal_sigma_thresh_,
                policy="quantile",
                alpha_confidence=0.90,
            )

            test_prof = prop.propagate(X_test_deg, sampling_rate=eff_p)
            fg_eval = engine.evaluate(
                test_prof,
                y_test,
                cost_fn=COST_FN,
                cost_fp=COST_FP,
                cost_inv=COST_INV,
                secondary_triage_tpr=SEC_TPR,
                secondary_triage_fpr=SEC_FPR,
            )
            m_fg = compute_classification_metrics(y_test, (test_prof.risk_mean >= 0.5).astype(int), y_prob=test_prof.risk_mean)
            all_rows.append({
                "seed": seed,
                "condition": cond_name,
                "sampling_rate": eff_p,
                "method": "FlowGuard (SDUM+SAFE-3WD)",
                "accuracy": m_fg["accuracy"],
                "precision": m_fg["precision"],
                "recall": m_fg["recall"],
                "f1_score": m_fg["f1_score"],
                "roc_auc": m_fg.get("roc_auc", float("nan")),
                "pr_auc": m_fg.get("pr_auc", float("nan")),
                "fpr": fg_eval["direct_fpr"],
                "fnr": fg_eval["definite_fn_rate"],
                "brier_score": m_fg.get("brier_score", float("nan")),
                "ece": m_fg.get("expected_calibration_error", m_fg.get("ece", float("nan"))),
                "coverage": fg_eval["coverage"],
                "investigation_rate": fg_eval["investigation_rate"],
                "accepted_accuracy": fg_eval["selective_accuracy"],
                "selective_risk": fg_eval["selective_risk"],
                "operational_cost": fg_eval["normalized_cost_per_flow"],
                "tp": fg_eval["true_positives_definite"],
                "tn": fg_eval["true_negatives_definite"],
                "fp": fg_eval["false_positives_definite"],
                "fn": fg_eval["false_negatives_definite"],
                "inv_count": fg_eval["investigated_count"],
            })
            fg_rows.append({
                "seed": seed,
                "condition": cond_name,
                "sampling_rate": eff_p,
                **fg_eval,
                "cal_constraint_satisfied": calibrator.constraint_satisfied_,
            })

            # Save confusion matrices for seed 42
            if seed == SEEDS[0]:
                for lbl, tp_v, tn_v, fp_v, fn_v, inv_v in [
                    ("B1", all_rows[-5]["tp"], all_rows[-5]["tn"], all_rows[-5]["fp"], all_rows[-5]["fn"], 0),
                    ("B2", all_rows[-4]["tp"], all_rows[-4]["tn"], all_rows[-4]["fp"], all_rows[-4]["fn"], 0),
                    ("B3", all_rows[-3]["tp"], all_rows[-3]["tn"], all_rows[-3]["fp"], all_rows[-3]["fn"], 0),
                    ("B4", tp_b4, tn_b4, fp_b4, fn_b4, inv_b4),
                    ("FlowGuard", fg_eval["true_positives_definite"], fg_eval["true_negatives_definite"], fg_eval["false_positives_definite"], fg_eval["false_negatives_definite"], fg_eval["investigated_count"]),
                ]:
                    cm_records.append({
                        "condition": cond_name,
                        "sampling_rate": eff_p,
                        "method": lbl,
                        "TP": tp_v,
                        "TN": tn_v,
                        "FP": fp_v,
                        "FN": fn_v,
                        "INVESTIGATE": inv_v,
                    })

            # 6. Feature Reconstruction Metrics (Seed 42 Bernoulli)
            if seed == SEEDS[0] and cond_name == "bernoulli" and eff_p < 1.0:
                ens = sdum.reconstruct_flow_ensemble(X_test_deg, sampling_rate=eff_p, n_mc_samples=N_MC)
                b2_imp = b2.impute(X_test_deg, sampling_rate=eff_p)
                for col in recon_cols:
                    if col not in X_test.columns:
                        continue
                    y_true_c = X_test[col].values.astype(float)
                    y_b2_c = b2_imp[col].values.astype(float)
                    ens_mat = np.stack([df_e[col].values.astype(float) for df_e in ens], axis=1)
                    y_sdum_mean = np.mean(ens_mat, axis=1)
                    q05 = np.percentile(ens_mat, 5.0, axis=1)
                    q95 = np.percentile(ens_mat, 95.0, axis=1)

                    mae_sdum = float(np.mean(np.abs(y_sdum_mean - y_true_c)))
                    rmse_sdum = float(np.sqrt(np.mean((y_sdum_mean - y_true_c) ** 2)))
                    mae_b2 = float(np.mean(np.abs(y_b2_c - y_true_c)))
                    scale_ref = float(np.mean(np.abs(y_true_c)) + 1e-6)
                    cov90 = float(np.mean((y_true_c >= q05) & (y_true_c <= q95)))

                    rec_rows.append({
                        "sampling_rate": eff_p,
                        "feature": col,
                        "sdum_mae": mae_sdum,
                        "sdum_rmse": rmse_sdum,
                        "sdum_norm_mae": mae_sdum / scale_ref,
                        "sdum_90ci_coverage": cov90,
                        "b2_mae": mae_b2,
                        "b2_norm_mae": mae_b2 / scale_ref,
                    })

    # Save raw seed results
    df_all = pd.DataFrame(all_rows)
    df_fg = pd.DataFrame(fg_rows)
    df_rec = pd.DataFrame(rec_rows)
    df_cm = pd.DataFrame(cm_records)

    df_all.to_csv(RAW_DIR / "all_seed_results.csv", index=False)
    df_fg.to_csv(RAW_DIR / "flowguard_seed_results.csv", index=False)
    df_cm.to_csv(CM_DIR / "confusion_matrices_seed42.csv", index=False)
    df_rec.to_csv(OUT_DIR / "RECONSTRUCTION_METRICS.csv", index=False)

    # Aggregated BASELINE_COMPARISON.csv
    agg = df_all.groupby(["condition", "sampling_rate", "method"]).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        f1_mean=("f1_score", "mean"),
        f1_std=("f1_score", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        pr_auc_mean=("pr_auc", "mean"),
        fpr_mean=("fpr", "mean"),
        fnr_mean=("fnr", "mean"),
        coverage_mean=("coverage", "mean"),
        inv_rate_mean=("investigation_rate", "mean"),
        accepted_acc_mean=("accepted_accuracy", "mean"),
        cost_mean=("operational_cost", "mean"),
        cost_std=("operational_cost", "std"),
    ).reset_index()
    agg.to_csv(OUT_DIR / "BASELINE_COMPARISON.csv", index=False)

    # Aggregated FLOWGUARD_METRICS.csv & SELECTIVE_DECISION_METRICS.csv
    fg_agg = df_fg.groupby(["condition", "sampling_rate"]).agg(
        coverage_mean=("coverage", "mean"),
        coverage_std=("coverage", "std"),
        investigation_rate_mean=("investigation_rate", "mean"),
        selective_accuracy_mean=("selective_accuracy", "mean"),
        selective_risk_mean=("selective_risk", "mean"),
        direct_detection_rate_mean=("direct_detection_rate", "mean"),
        direct_fpr_mean=("direct_fpr", "mean"),
        definite_fn_rate_mean=("definite_fn_rate", "mean"),
        cost_mean=("normalized_cost_per_flow", "mean"),
        cost_std=("normalized_cost_per_flow", "std"),
        post_triage_dr_assumed_mean=("post_triage_detection_rate", "mean"),
        post_triage_fpr_assumed_mean=("post_triage_fpr", "mean"),
    ).reset_index()
    fg_agg.to_csv(OUT_DIR / "FLOWGUARD_METRICS.csv", index=False)

    sel_df = agg[["condition", "sampling_rate", "method", "coverage_mean", "inv_rate_mean", "accepted_acc_mean", "cost_mean", "cost_std"]]
    sel_df.to_csv(OUT_DIR / "SELECTIVE_DECISION_METRICS.csv", index=False)

    print("Benchmark complete. Outputs saved to", OUT_DIR)


if __name__ == "__main__":
    main()
