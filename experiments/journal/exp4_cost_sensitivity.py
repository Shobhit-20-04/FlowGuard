"""
FlowGuard Journal Experiment 4: Cost Sensitivity & Operational Risk Analysis
===========================================================================

Evaluates operational decision cost over diverse SOC economic regimes:
- Breach cost ratio: C_FN / C_FP in [5, 10, 20, 50, 100]
- Analyst triage cost: C_INV / C_FP in [0.05, 0.15, 0.50, 1.0, 2.0]
- Sampling rate: p = 0.05 (harsh decimation)

Demonstrates how SAFE-3WD adaptively minimizes empirical operational risk.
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
from experiments.journal.stat_tests import compute_bootstrap_ci

logger = logging.getLogger(__name__)


def run_exp4(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    fn_costs: List[float] = None,
    inv_costs: List[float] = None,
    p: float = 0.05,
    test_subset: int = 2000,
    mc_samples: int = 20,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]
    if fn_costs is None:
        fn_costs = [5.0, 10.0, 20.0, 50.0, 100.0]
    if inv_costs is None:
        inv_costs = [0.05, 0.15, 0.50, 1.0, 2.0]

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
        logger.info(f"[Exp 4] Cost Sensitivity for Seed {seed}...")
        rng = np.random.default_rng(seed)

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        base_clf.fit(X_train, y_train)

        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed)
        b3.fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed)
        b4.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=seed, prior="scale_invariant")
        sdum.fit(X_train)
        propagator = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=mc_samples)
        simulator = PacketSamplingSimulator(seed=seed)

        n_cal = min(1000, len(X_calib))
        idx_cal = rng.choice(len(X_calib), size=n_cal, replace=False)
        X_cal_deg = simulator.sample_random(X_calib.iloc[idx_cal].copy(), sampling_rate=p)
        cal_risk = propagator.propagate(X_cal_deg, sampling_rate=p)

        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()
        X_deg = simulator.sample_random(X_eval, sampling_rate=p)

        # Precompute baseline predictions once
        p_b1 = b1.predict_proba(X_deg)
        m_b1 = compute_classification_metrics(y_eval, (p_b1 >= 0.5).astype(int), p_b1)

        p_b2 = b2.predict_proba(X_deg, sampling_rate=p)
        m_b2 = compute_classification_metrics(y_eval, (p_b2 >= 0.5).astype(int), p_b2)

        p_b3 = b3.predict_proba(X_deg)
        m_b3 = compute_classification_metrics(y_eval, (p_b3 >= 0.5).astype(int), p_b3)

        p_mean, p_var, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_deg)
        fn_b4 = int(np.sum((y_eval == 1) & (acc_b4 == 0)))
        fp_b4 = int(np.sum((y_eval == 0) & (acc_b4 == 1)))
        inv_b4 = int(np.sum(acc_b4 == -1))

        # Propagate test risk profile once
        test_risk_prof = propagator.propagate(X_deg, sampling_rate=p)

        # Sweep over economic cost regimes
        for c_fn in fn_costs:
            for c_inv in inv_costs:
                # B1, B2, B3 costs
                cost_b1 = (c_fn * m_b1["false_negatives"] + 1.0 * m_b1["false_positives"]) / n_eval
                cost_b2 = (c_fn * m_b2["false_negatives"] + 1.0 * m_b2["false_positives"]) / n_eval
                cost_b3 = (c_fn * m_b3["false_negatives"] + 1.0 * m_b3["false_positives"]) / n_eval
                cost_b4 = (c_fn * fn_b4 + 1.0 * fp_b4 + c_inv * inv_b4) / n_eval

                # Re-calibrate SAFE-3WD for specific cost regime
                calibrator = CostSensitiveThresholdCalibrator(
                    cost_fn=c_fn, cost_fp=1.0, cost_inv=c_inv, min_coverage=0.40, grid_steps=15
                )
                calibrator.fit(cal_risk, y_calib.iloc[idx_cal].copy())
                engine = calibrator.create_calibrated_engine()
                safe_eval = engine.evaluate(test_risk_prof, y_eval, cost_fn=c_fn, cost_fp=1.0, cost_inv=c_inv)

                all_records.extend([
                    {"seed": seed, "c_fn": c_fn, "c_inv": c_inv, "method": "B1: Oblivious", "cost": cost_b1, "coverage": 1.0, "fnr": m_b1["false_negative_rate"]},
                    {"seed": seed, "c_fn": c_fn, "c_inv": c_inv, "method": "B2: Rescaling", "cost": cost_b2, "coverage": 1.0, "fnr": m_b2["false_negative_rate"]},
                    {"seed": seed, "c_fn": c_fn, "c_inv": c_inv, "method": "B3: Augmented", "cost": cost_b3, "coverage": 1.0, "fnr": m_b3["false_negative_rate"]},
                    {"seed": seed, "c_fn": c_fn, "c_inv": c_inv, "method": "B4: Tree Ensemble", "cost": cost_b4, "coverage": float(1.0 - inv_b4/n_eval), "fnr": float(fn_b4/max(1, np.sum(y_eval==1)))},
                    {"seed": seed, "c_fn": c_fn, "c_inv": c_inv, "method": "FlowGuard (Proposed)", "cost": safe_eval.get("normalized_cost_per_flow", safe_eval.get("cost_per_flow", 0.0)), "coverage": safe_eval["coverage"], "fnr": safe_eval["definite_fn_rate"]},
                ])

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp4_cost_sensitivity_raw.csv"), index=False)

    summary_rows = []
    methods = df_raw["method"].unique()

    for c_fn in fn_costs:
        for c_inv in inv_costs:
            df_slice = df_raw[(df_raw["c_fn"] == c_fn) & (df_raw["c_inv"] == c_inv)]
            for m in methods:
                df_m = df_slice[df_slice["method"] == m]
                mean_cost, ci_l, ci_u = compute_bootstrap_ci(df_m["cost"].values)
                mean_cov, _, _ = compute_bootstrap_ci(df_m["coverage"].values)
                mean_fnr, _, _ = compute_bootstrap_ci(df_m["fnr"].values)
                summary_rows.append({
                    "c_fn": c_fn, "c_inv": c_inv, "method": m,
                    "cost_mean": mean_cost, "cost_ci95_low": ci_l, "cost_ci95_high": ci_u,
                    "coverage_mean": mean_cov, "fnr_mean": mean_fnr,
                })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "exp4_cost_sensitivity_summary.csv"), index=False)
    logger.info(f"[Exp 4] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    fn_costs = [10.0, 50.0] if args.fast else [5.0, 10.0, 20.0, 50.0, 100.0]
    inv_costs = [0.15, 1.0] if args.fast else [0.05, 0.15, 0.50, 1.0, 2.0]
    n_eval = 500 if args.fast else 2000

    run_exp4(seeds=seeds, fn_costs=fn_costs, inv_costs=inv_costs, test_subset=n_eval)
