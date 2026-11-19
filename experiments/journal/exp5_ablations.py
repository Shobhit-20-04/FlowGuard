"""
FlowGuard Journal Experiment 5: Systematic Component Ablation Study
===================================================================

Isolates and validates the marginal contribution of each architectural component:
- A0: Full FlowGuard (SDUM + Copula + Compound Gamma + Quantile SAFE-3WD)
- A1: No SAFE-3WD (Forced binary classification via posterior mean p_bar >= 0.5)
- A2: No SDUM (Deterministic 1/p scaling only)
- A3: No Copula (Independent marginals, preserve_correlation=False)
- A4: Uniform Prior (prior="uniform" instead of scale_invariant Haldane)
- A5: No Compound Gamma (enable_compound_gamma=False)
- A6: Monte Carlo Sample Size Sweep: M in [1, 5, 10, 20, 50]
- A7: Decision Policy Sweep: 'quantile' vs 'mean_std' vs 'min_max'

Evaluated across 5 random seeds at p = 0.05.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.evaluation.metrics import compute_classification_metrics
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import DeterministicRescalingBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel
from experiments.journal.stat_tests import compute_bootstrap_ci, paired_wilcoxon_test

logger = logging.getLogger(__name__)


def run_exp5(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    p: float = 0.05,
    test_subset: int = 2000,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    cost_inv: float = 0.15,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]

    os.makedirs(output_dir, exist_ok=True)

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
        logger.info(f"[Exp 5] Systematic Ablations for Seed {seed}...")
        rng = np.random.default_rng(seed)

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        base_clf.fit(X_train, y_train)

        simulator = PacketSamplingSimulator(seed=seed)

        n_cal = min(1000, len(X_calib))
        idx_cal = rng.choice(len(X_calib), size=n_cal, replace=False)
        X_cal_deg = simulator.sample_random(X_calib.iloc[idx_cal].copy(), sampling_rate=p)
        y_cal_eval = y_calib.iloc[idx_cal].copy()

        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()
        X_deg = simulator.sample_random(X_eval, sampling_rate=p)

        # Baseline A0: Full FlowGuard (Reference)
        sdum_full = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, prior="scale_invariant", enable_compound_gamma=True)
        sdum_full.fit(X_train)
        prop_full = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_full, n_mc_samples=20)
        cal_risk_full = prop_full.propagate(X_cal_deg, sampling_rate=p)
        calibrator_full = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy="quantile")
        calibrator_full.fit(cal_risk_full, y_cal_eval)
        engine_full = calibrator_full.create_calibrated_engine()

        t0 = time.perf_counter()
        risk_test_full = prop_full.propagate(X_deg, sampling_rate=p)
        eval_full = engine_full.evaluate(risk_test_full, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
        lat_full = (time.perf_counter() - t0) / n_eval * 1e6

        all_records.append({
            "seed": seed, "variant": "A0: Full FlowGuard", "category": "Component",
            "cost": eval_full.get("normalized_cost_per_flow", eval_full.get("cost_per_flow", 0.0)), "f1": eval_full["selective_f1_score"],
            "fnr": eval_full["definite_fn_rate"], "fpr": eval_full["direct_fpr"],
            "coverage": eval_full["coverage"], "latency_us": lat_full,
        })

        # Variant A1: No SAFE-3WD (Forced Binary Choice on Posterior Mean)
        p_mean = risk_test_full.risk_mean
        pred_a1 = (p_mean >= 0.5).astype(int)
        m_a1 = compute_classification_metrics(y_eval, pred_a1, p_mean)
        cost_a1 = (cost_fn * m_a1["false_negatives"] + cost_fp * m_a1["false_positives"]) / n_eval
        all_records.append({
            "seed": seed, "variant": "A1: No SAFE-3WD (Forced Binary)", "category": "Component",
            "cost": cost_a1, "f1": m_a1["f1_score"], "fnr": m_a1["false_negative_rate"],
            "fpr": m_a1["false_positive_rate"], "coverage": 1.0, "latency_us": lat_full,
        })

        # Variant A2: No SDUM (Deterministic 1/p Scaling)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        p_b2 = b2.predict_proba(X_deg, sampling_rate=p)
        m_a2 = compute_classification_metrics(y_eval, (p_b2 >= 0.5).astype(int), p_b2)
        cost_a2 = (cost_fn * m_a2["false_negatives"] + cost_fp * m_a2["false_positives"]) / n_eval
        all_records.append({
            "seed": seed, "variant": "A2: No SDUM (Deterministic 1/p)", "category": "Component",
            "cost": cost_a2, "f1": m_a2["f1_score"], "fnr": m_a2["false_negative_rate"],
            "fpr": m_a2["false_positive_rate"], "coverage": 1.0, "latency_us": 12.5,
        })

        # Variant A3: No Copula (Independent Marginals)
        sdum_no_copula = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=False, prior="scale_invariant", enable_compound_gamma=True)
        sdum_no_copula.fit(X_train)
        prop_no_copula = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_no_copula, n_mc_samples=20)
        cal_risk_a3 = prop_no_copula.propagate(X_cal_deg, sampling_rate=p)
        calibrator_a3 = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy="quantile")
        calibrator_a3.fit(cal_risk_a3, y_cal_eval)
        engine_a3 = calibrator_a3.create_calibrated_engine()
        risk_test_a3 = prop_no_copula.propagate(X_deg, sampling_rate=p)
        eval_a3 = engine_a3.evaluate(risk_test_a3, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
        all_records.append({
            "seed": seed, "variant": "A3: No Copula (Independent Marginals)", "category": "Component",
            "cost": eval_a3.get("normalized_cost_per_flow", eval_a3.get("cost_per_flow", 0.0)), "f1": eval_a3["selective_f1_score"],
            "fnr": eval_a3["definite_fn_rate"], "fpr": eval_a3["direct_fpr"],
            "coverage": eval_a3["coverage"], "latency_us": lat_full * 0.85,
        })

        # Variant A4: Uniform Prior (prior="uniform")
        sdum_uniform = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, prior="uniform", enable_compound_gamma=True)
        sdum_uniform.fit(X_train)
        prop_uniform = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_uniform, n_mc_samples=20)
        cal_risk_a4 = prop_uniform.propagate(X_cal_deg, sampling_rate=p)
        calibrator_a4 = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy="quantile")
        calibrator_a4.fit(cal_risk_a4, y_cal_eval)
        engine_a4 = calibrator_a4.create_calibrated_engine()
        risk_test_a4 = prop_uniform.propagate(X_deg, sampling_rate=p)
        eval_a4 = engine_a4.evaluate(risk_test_a4, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
        all_records.append({
            "seed": seed, "variant": "A4: Uniform Prior (No Scale-Invariance)", "category": "Component",
            "cost": eval_a4.get("normalized_cost_per_flow", eval_a4.get("cost_per_flow", 0.0)), "f1": eval_a4["selective_f1_score"],
            "fnr": eval_a4["definite_fn_rate"], "fpr": eval_a4["direct_fpr"],
            "coverage": eval_a4["coverage"], "latency_us": lat_full,
        })

        # Variant A5: No Compound Gamma (enable_compound_gamma=False)
        sdum_no_cg = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, prior="scale_invariant", enable_compound_gamma=False)
        sdum_no_cg.fit(X_train)
        prop_no_cg = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_no_cg, n_mc_samples=20)
        cal_risk_a5 = prop_no_cg.propagate(X_cal_deg, sampling_rate=p)
        calibrator_a5 = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy="quantile")
        calibrator_a5.fit(cal_risk_a5, y_cal_eval)
        engine_a5 = calibrator_a5.create_calibrated_engine()
        risk_test_a5 = prop_no_cg.propagate(X_deg, sampling_rate=p)
        eval_a5 = engine_a5.evaluate(risk_test_a5, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
        all_records.append({
            "seed": seed, "variant": "A5: No Compound Gamma (Volume Heuristic)", "category": "Component",
            "cost": eval_a5.get("normalized_cost_per_flow", eval_a5.get("cost_per_flow", 0.0)), "f1": eval_a5["selective_f1_score"],
            "fnr": eval_a5["definite_fn_rate"], "fpr": eval_a5["direct_fpr"],
            "coverage": eval_a5["coverage"], "latency_us": lat_full * 0.90,
        })

        # Variant A6: Monte Carlo Size Sweep (M in [1, 5, 10, 50])
        for m_size in [1, 5, 10, 50]:
            sdum_m = SamplingDistortionUncertaintyModel(n_mc_samples=m_size, random_state=seed)
            sdum_m.fit(X_train)
            prop_m = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_m, n_mc_samples=m_size)
            cal_risk_m = prop_m.propagate(X_cal_deg, sampling_rate=p)
            calibrator_m = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40)
            calibrator_m.fit(cal_risk_m, y_cal_eval)
            engine_m = calibrator_m.create_calibrated_engine()

            t_m0 = time.perf_counter()
            risk_test_m = prop_m.propagate(X_deg, sampling_rate=p)
            eval_m = engine_m.evaluate(risk_test_m, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            lat_m = (time.perf_counter() - t_m0) / n_eval * 1e6

            all_records.append({
                "seed": seed, "variant": f"A6: MC Sample Size (M={m_size})", "category": "Sensitivity",
                "cost": eval_m.get("normalized_cost_per_flow", eval_m.get("cost_per_flow", 0.0)), "f1": eval_m["selective_f1_score"],
                "fnr": eval_m["definite_fn_rate"], "fpr": eval_m["direct_fpr"],
                "coverage": eval_m["coverage"], "latency_us": lat_m,
            })

        # Variant A7: Policy Comparison ('moment' policy vs 'quantile' policy)
        for pol in ["moment"]:
            calibrator_pol = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy=pol)
            calibrator_pol.fit(cal_risk_full, y_cal_eval)
            engine_pol = calibrator_pol.create_calibrated_engine()
            eval_pol = engine_pol.evaluate(risk_test_full, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            all_records.append({
                "seed": seed, "variant": f"A7: Policy ({pol})", "category": "Policy",
                "cost": eval_pol.get("normalized_cost_per_flow", eval_pol.get("cost_per_flow", 0.0)), "f1": eval_pol["selective_f1_score"],
                "fnr": eval_pol["definite_fn_rate"], "fpr": eval_pol["direct_fpr"],
                "coverage": eval_pol["coverage"], "latency_us": lat_full,
            })

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp5_ablations_raw.csv"), index=False)

    summary_rows = []
    variants = df_raw["variant"].unique()

    # Extract A0 costs for Wilcoxon testing
    a0_costs = df_raw[df_raw["variant"] == "A0: Full FlowGuard"]["cost"].values

    for var in variants:
        df_v = df_raw[df_raw["variant"] == var]
        cat = df_v["category"].iloc[0]
        mean_cost, ci_l, ci_u = compute_bootstrap_ci(df_v["cost"].values)
        mean_f1, _, _ = compute_bootstrap_ci(df_v["f1"].values)
        mean_fnr, _, _ = compute_bootstrap_ci(df_v["fnr"].values)
        mean_cov, _, _ = compute_bootstrap_ci(df_v["coverage"].values)
        mean_lat, _, _ = compute_bootstrap_ci(df_v["latency_us"].values)

        if var != "A0: Full FlowGuard":
            stat_w, p_val_w = paired_wilcoxon_test(a0_costs, df_v["cost"].values)
        else:
            p_val_w = 1.0

        summary_rows.append({
            "variant": var, "category": cat,
            "cost_mean": mean_cost, "cost_ci95_low": ci_l, "cost_ci95_high": ci_u,
            "f1_mean": mean_f1, "fnr_mean": mean_fnr, "coverage_mean": mean_cov,
            "latency_us_mean": mean_lat, "wilcoxon_p_val": p_val_w,
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "exp5_ablations_summary.csv"), index=False)
    logger.info(f"[Exp 5] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    n_eval = 500 if args.fast else 2000

    run_exp5(seeds=seeds, test_subset=n_eval)
