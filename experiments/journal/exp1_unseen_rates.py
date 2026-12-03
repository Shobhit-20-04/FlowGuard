"""
FlowGuard Journal Experiment 1: Sampling Generalization (Unseen Rates & Extrapolation)
====================================================================================

Evaluates B1, B2, B3, B4, and Proposed FlowGuard SAFE-3WD across seen, unseen intermediate,
and extrapolation sampling rates:
  p in [1.0, 0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002]

Applies paired Wilcoxon signed-rank tests, Holm-Bonferroni FWER correction,
Cohen's d, Cliff's delta, and 10,000 bootstrap confidence intervals.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Add repo root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.evaluation.metrics import compute_classification_metrics, compute_selective_metrics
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
from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)

logger = logging.getLogger(__name__)


def run_exp1(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    rates: List[float] = None,
    test_subset: int = 2000,
    mc_samples: int = 20,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    cost_inv: float = 0.15,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]
    if rates is None:
        rates = [1.0, 0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002]

    os.makedirs(output_dir, exist_ok=True)

    # Load data
    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    calib_df = pd.read_parquet(os.path.join(data_dir, "calibration.parquet"))
    test_df = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

    target_col = "target_label" if "target_label" in train_df.columns else "label"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_calib = calib_df.drop(columns=[target_col])
    y_calib = calib_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    all_records = []

    for seed in seeds:
        logger.info(f"[Exp 1] Processing Seed {seed} across {len(rates)} rates...")
        rng = np.random.default_rng(seed)

        # Train models
        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        base_clf.fit(X_train, y_train)

        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed, multi_rate_sweep=[1.0, 0.50, 0.20, 0.10, 0.05, 0.02, 0.01])
        b3.fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed)
        b4.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=seed, prior="scale_invariant")
        sdum.fit(X_train)
        propagator = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=mc_samples)
        simulator = PacketSamplingSimulator(seed=seed)

        # Calibrate SAFE-3WD strictly on calibration set at p = 0.05
        n_cal = min(1000, len(X_calib))
        idx_cal = rng.choice(len(X_calib), size=n_cal, replace=False)
        X_cal_deg = simulator.sample_random(X_calib.iloc[idx_cal].copy(), sampling_rate=0.05)
        cal_risk = propagator.propagate(X_cal_deg, sampling_rate=0.05)
        calibrator = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40)
        calibrator.fit(cal_risk, y_calib.iloc[idx_cal].copy())
        engine = calibrator.create_calibrated_engine()

        # Select evaluation slice
        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()

        for p in rates:
            is_seen = p in [1.0, 0.50, 0.20, 0.10, 0.05, 0.02, 0.01]
            rate_category = "Seen" if is_seen else ("Extrapolation" if p < 0.01 else "Interpolation")
            X_deg = simulator.sample_random(X_eval, sampling_rate=p) if p < 1.0 else X_eval.copy()

            # B1
            p_b1 = b1.predict_proba(X_deg)
            pred_b1 = (p_b1 >= 0.5).astype(int)
            m_b1 = compute_classification_metrics(y_eval, pred_b1, p_b1)
            cost_b1 = (cost_fn * m_b1["false_negatives"] + cost_fp * m_b1["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "rate": p, "category": rate_category, "method": "B1: Oblivious",
                "accuracy": m_b1["accuracy"], "f1": m_b1["f1_score"], "fnr": m_b1["false_negative_rate"],
                "fpr": m_b1["false_positive_rate"], "cost": cost_b1, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B2
            p_b2 = b2.predict_proba(X_deg, sampling_rate=p)
            pred_b2 = (p_b2 >= 0.5).astype(int)
            m_b2 = compute_classification_metrics(y_eval, pred_b2, p_b2)
            cost_b2 = (cost_fn * m_b2["false_negatives"] + cost_fp * m_b2["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "rate": p, "category": rate_category, "method": "B2: Rescaling",
                "accuracy": m_b2["accuracy"], "f1": m_b2["f1_score"], "fnr": m_b2["false_negative_rate"],
                "fpr": m_b2["false_positive_rate"], "cost": cost_b2, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B3
            p_b3 = b3.predict_proba(X_deg)
            pred_b3 = (p_b3 >= 0.5).astype(int)
            m_b3 = compute_classification_metrics(y_eval, pred_b3, p_b3)
            cost_b3 = (cost_fn * m_b3["false_negatives"] + cost_fp * m_b3["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "rate": p, "category": rate_category, "method": "B3: Augmented",
                "accuracy": m_b3["accuracy"], "f1": m_b3["f1_score"], "fnr": m_b3["false_negative_rate"],
                "fpr": m_b3["false_positive_rate"], "cost": cost_b3, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B4
            p_mean, p_var, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_deg)
            m_b4 = compute_selective_metrics(y_eval, dec_b4, acc_b4)
            fn_b4 = int(np.sum((y_eval == 1) & (acc_b4 == 0)))
            fp_b4 = int(np.sum((y_eval == 0) & (acc_b4 == 1)))
            inv_b4 = int(np.sum(acc_b4 == -1))
            cost_b4 = (cost_fn * fn_b4 + cost_fp * fp_b4 + cost_inv * inv_b4) / n_eval
            all_records.append({
                "seed": seed, "rate": p, "category": rate_category, "method": "B4: Tree Ensemble",
                "accuracy": m_b4["selective_accuracy"], "f1": m_b4["selective_f1_score"],
                "fnr": float(fn_b4 / max(1, np.sum(y_eval == 1))),
                "fpr": float(fp_b4 / max(1, np.sum(y_eval == 0))),
                "cost": cost_b4, "coverage": m_b4["coverage"], "inv_rate": m_b4["investigation_rate"],
            })

            # Proposed FlowGuard
            risk_prof = propagator.propagate(X_deg, sampling_rate=p)
            safe_eval = engine.evaluate(risk_prof, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            all_records.append({
                "seed": seed, "rate": p, "category": rate_category, "method": "FlowGuard (Proposed)",
                "accuracy": safe_eval["selective_accuracy"], "f1": safe_eval["selective_f1_score"],
                "fnr": safe_eval["definite_fn_rate"], "fpr": safe_eval["direct_fpr"],
                "cost": safe_eval.get("normalized_cost_per_flow", safe_eval.get("cost_per_flow", 0.0)), "coverage": safe_eval["coverage"],
                "inv_rate": safe_eval["investigation_rate"],
            })

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp1_unseen_rates_raw.csv"), index=False)

    # Compute Statistical Aggregations with Bootstrap CIs
    summary_rows = []
    methods = df_raw["method"].unique()

    for p in rates:
        df_p = df_raw[df_raw["rate"] == p]
        category = df_p["category"].iloc[0]

        # Extract Proposed scores for Wilcoxon testing
        fg_costs = df_p[df_p["method"] == "FlowGuard (Proposed)"]["cost"].values
        fg_f1s = df_p[df_p["method"] == "FlowGuard (Proposed)"]["f1"].values

        for m in methods:
            df_m = df_p[df_p["method"] == m]
            mean_cost, ci_l_cost, ci_u_cost = compute_bootstrap_ci(df_m["cost"].values)
            mean_f1, ci_l_f1, ci_u_f1 = compute_bootstrap_ci(df_m["f1"].values)
            mean_acc, _, _ = compute_bootstrap_ci(df_m["accuracy"].values)
            mean_fnr, _, _ = compute_bootstrap_ci(df_m["fnr"].values)
            mean_fpr, _, _ = compute_bootstrap_ci(df_m["fpr"].values)
            mean_cov, _, _ = compute_bootstrap_ci(df_m["coverage"].values)

            # Hypothesis tests against FlowGuard
            if m != "FlowGuard (Proposed)":
                stat_cost, p_val_cost = paired_wilcoxon_test(fg_costs, df_m["cost"].values)
                d_cost, d_interp_cost = cohens_d(fg_costs, df_m["cost"].values)
                delta_cost, delta_interp_cost = cliffs_delta(fg_costs, df_m["cost"].values)
            else:
                p_val_cost = 1.0
                d_cost, d_interp_cost = 0.0, "Reference"
                delta_cost, delta_interp_cost = 0.0, "Reference"

            summary_rows.append({
                "rate": p, "category": category, "method": m,
                "cost_mean": mean_cost, "cost_ci95_low": ci_l_cost, "cost_ci95_high": ci_u_cost,
                "f1_mean": mean_f1, "f1_ci95_low": ci_l_f1, "f1_ci95_high": ci_u_f1,
                "accuracy_mean": mean_acc, "fnr_mean": mean_fnr, "fpr_mean": mean_fpr,
                "coverage_mean": mean_cov,
                "wilcoxon_p_val_cost": p_val_cost,
                "cohens_d_cost": d_cost, "cohens_d_interp": d_interp_cost,
                "cliffs_delta_cost": delta_cost, "cliffs_delta_interp": delta_interp_cost,
            })

    df_summary = pd.DataFrame(summary_rows)

    # Apply Holm-Bonferroni correction to all non-reference p-values
    non_ref_mask = df_summary["method"] != "FlowGuard (Proposed)"
    raw_p_vals = df_summary.loc[non_ref_mask, "wilcoxon_p_val_cost"].tolist()
    adj_p_vals, rejected = holm_bonferroni_correction(raw_p_vals, alpha=0.05)
    df_summary.loc[non_ref_mask, "wilcoxon_p_val_adjusted"] = adj_p_vals
    df_summary.loc[non_ref_mask, "h0_rejected_alpha05"] = rejected
    df_summary.loc[~non_ref_mask, "wilcoxon_p_val_adjusted"] = 1.0
    df_summary.loc[~non_ref_mask, "h0_rejected_alpha05"] = False

    df_summary.to_csv(os.path.join(output_dir, "exp1_unseen_rates_summary.csv"), index=False)
    logger.info(f"[Exp 1] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Quick run with 2 seeds and fewer rates")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    rates = [1.0, 0.05, 0.015, 0.005] if args.fast else [1.0, 0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002]
    n_eval = 500 if args.fast else 2000

    run_exp1(seeds=seeds, rates=rates, test_subset=n_eval)
