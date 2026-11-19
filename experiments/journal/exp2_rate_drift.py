"""
FlowGuard Journal Experiment 2: Dynamic Sampling Rate Drift & Zero-Retraining Adaptation
========================================================================================

Evaluates system resilience when the operational sampling rate drifts dynamically
due to router ASIC throttling:
- Nominal expected rate: p_nom = 0.05
- Drifted operational rates: p_actual in [0.05, 0.03, 0.02, 0.01, 0.005]
- Evaluates:
  1. Static B3 (blind to real-time drift)
  2. FlowGuard with Dynamic Parameter Update (0 retraining passes)
  3. FlowGuard under Mismatched Stale Rate Estimation (error tolerance)
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.evaluation.metrics import compute_classification_metrics
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import SamplingAugmentedBaseline
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel
from experiments.journal.stat_tests import compute_bootstrap_ci, paired_wilcoxon_test

logger = logging.getLogger(__name__)


def run_exp2(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    actual_rates: List[float] = None,
    test_subset: int = 2000,
    mc_samples: int = 20,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    cost_inv: float = 0.15,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]
    if actual_rates is None:
        actual_rates = [0.05, 0.03, 0.02, 0.01, 0.005]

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
        logger.info(f"[Exp 2] Rate Drift evaluation for Seed {seed}...")
        rng = np.random.default_rng(seed)

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        base_clf.fit(X_train, y_train)

        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed)
        b3.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=seed, prior="scale_invariant")
        sdum.fit(X_train)
        propagator = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=mc_samples)
        simulator = PacketSamplingSimulator(seed=seed)

        # Calibrate SAFE-3WD at nominal rate p = 0.05
        n_cal = min(1000, len(X_calib))
        idx_cal = rng.choice(len(X_calib), size=n_cal, replace=False)
        X_cal_deg = simulator.sample_random(X_calib.iloc[idx_cal].copy(), sampling_rate=0.05)
        cal_risk = propagator.propagate(X_cal_deg, sampling_rate=0.05)
        calibrator = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40)
        calibrator.fit(cal_risk, y_calib.iloc[idx_cal].copy())
        engine = calibrator.create_calibrated_engine()

        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()

        for p_actual in actual_rates:
            drift_pct = (p_actual - 0.05) / 0.05 * 100.0
            X_deg = simulator.sample_random(X_eval, sampling_rate=p_actual)

            # 1. B3 Static
            p_b3 = b3.predict_proba(X_deg)
            pred_b3 = (p_b3 >= 0.5).astype(int)
            m_b3 = compute_classification_metrics(y_eval, pred_b3, p_b3)
            cost_b3 = (cost_fn * m_b3["false_negatives"] + cost_fp * m_b3["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "p_actual": p_actual, "drift_percent": drift_pct,
                "adaptation_mode": "B3: Static Augmented",
                "accuracy": m_b3["accuracy"], "f1": m_b3["f1_score"],
                "fnr": m_b3["false_negative_rate"], "fpr": m_b3["false_positive_rate"],
                "cost": cost_b3, "coverage": 1.0, "inv_rate": 0.0,
            })

            # 2. FlowGuard with Dynamic Zero-Retrain Adaptation
            risk_dynamic = propagator.propagate(X_deg, sampling_rate=p_actual)
            eval_dynamic = engine.evaluate(risk_dynamic, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            all_records.append({
                "seed": seed, "p_actual": p_actual, "drift_percent": drift_pct,
                "adaptation_mode": "FlowGuard (Dynamic Rate Update)",
                "accuracy": eval_dynamic["selective_accuracy"], "f1": eval_dynamic["selective_f1_score"],
                "fnr": eval_dynamic["definite_fn_rate"], "fpr": eval_dynamic["direct_fpr"],
                "cost": eval_dynamic.get("normalized_cost_per_flow", eval_dynamic.get("cost_per_flow", 0.0)), "coverage": eval_dynamic["coverage"],
                "inv_rate": eval_dynamic["investigation_rate"],
            })

            # 3. FlowGuard with Stale Mismatched Rate (Assumes p = 0.05)
            risk_stale = propagator.propagate(X_deg, sampling_rate=0.05)
            eval_stale = engine.evaluate(risk_stale, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            all_records.append({
                "seed": seed, "p_actual": p_actual, "drift_percent": drift_pct,
                "adaptation_mode": "FlowGuard (Stale Rate Assumption: p=0.05)",
                "accuracy": eval_stale["selective_accuracy"], "f1": eval_stale["selective_f1_score"],
                "fnr": eval_stale["definite_fn_rate"], "fpr": eval_stale["direct_fpr"],
                "cost": eval_stale.get("normalized_cost_per_flow", eval_stale.get("cost_per_flow", 0.0)), "coverage": eval_stale["coverage"],
                "inv_rate": eval_stale["investigation_rate"],
            })

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp2_rate_drift_raw.csv"), index=False)

    summary_rows = []
    modes = df_raw["adaptation_mode"].unique()

    for p in actual_rates:
        df_p = df_raw[df_raw["p_actual"] == p]
        drift_val = df_p["drift_percent"].iloc[0]

        for mode in modes:
            df_m = df_p[df_p["adaptation_mode"] == mode]
            mean_cost, ci_l, ci_u = compute_bootstrap_ci(df_m["cost"].values)
            mean_f1, _, _ = compute_bootstrap_ci(df_m["f1"].values)
            mean_fnr, _, _ = compute_bootstrap_ci(df_m["fnr"].values)
            mean_cov, _, _ = compute_bootstrap_ci(df_m["coverage"].values)

            summary_rows.append({
                "p_actual": p, "drift_percent": drift_val, "adaptation_mode": mode,
                "cost_mean": mean_cost, "cost_ci95_low": ci_l, "cost_ci95_high": ci_u,
                "f1_mean": mean_f1, "fnr_mean": mean_fnr, "coverage_mean": mean_cov,
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "exp2_rate_drift_summary.csv"), index=False)
    logger.info(f"[Exp 2] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    rates = [0.05, 0.02, 0.005] if args.fast else [0.05, 0.03, 0.02, 0.01, 0.005]
    n_eval = 500 if args.fast else 2000

    run_exp2(seeds=seeds, actual_rates=rates, test_subset=n_eval)
