"""
FlowGuard Journal Experiment 3: Sampling Mechanism Robustness (Bursts & Asymmetry)
=================================================================================

Evaluates system resilience under real-world non-ideal sampling conditions:
1. Uniform Bernoulli Control (p = 0.05)
2. Gilbert-Elliott Correlated Burst Loss (loss_rate=0.05, burst_len=3.0)
3. Gilbert-Elliott Correlated Burst Loss (loss_rate=0.05, burst_len=8.0)
4. Asymmetric Directional Sampling (p_fwd=0.10, p_bwd=0.01)
5. Asymmetric Directional Sampling (p_fwd=0.01, p_bwd=0.10)
6. Asymmetric Directional Sampling (p_fwd=0.05, p_bwd=0.01)

Evaluates: B1, B2, B3, B4, and FlowGuard across 5 independent random seeds.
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
from experiments.journal.stat_tests import compute_bootstrap_ci, paired_wilcoxon_test

logger = logging.getLogger(__name__)


def run_exp3(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    test_subset: int = 2000,
    mc_samples: int = 20,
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

    regimes = [
        {"id": "ROB-01", "name": "Uniform Random (Control)", "type": "uniform", "p": 0.05},
        {"id": "ROB-02", "name": "Bursty Short (Burst=3)", "type": "burst", "loss_rate": 0.05, "burst_length": 3.0, "p_eff": 0.05},
        {"id": "ROB-03", "name": "Bursty Long (Burst=8)", "type": "burst", "loss_rate": 0.05, "burst_length": 8.0, "p_eff": 0.05},
        {"id": "ROB-04", "name": "Asymmetric Fwd-Heavy (0.10 / 0.01)", "type": "asym", "p_fwd": 0.10, "p_bwd": 0.01, "p_eff": 0.055},
        {"id": "ROB-05", "name": "Asymmetric Bwd-Heavy (0.01 / 0.10)", "type": "asym", "p_fwd": 0.01, "p_bwd": 0.10, "p_eff": 0.055},
        {"id": "ROB-06", "name": "Asymmetric Moderate (0.05 / 0.01)", "type": "asym", "p_fwd": 0.05, "p_bwd": 0.01, "p_eff": 0.03},
    ]

    all_records = []

    for seed in seeds:
        logger.info(f"[Exp 3] Sampling Robustness for Seed {seed}...")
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
        X_cal_deg = simulator.sample_random(X_calib.iloc[idx_cal].copy(), sampling_rate=0.05)
        cal_risk = propagator.propagate(X_cal_deg, sampling_rate=0.05)
        calibrator = CostSensitiveThresholdCalibrator(cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40)
        calibrator.fit(cal_risk, y_calib.iloc[idx_cal].copy())
        engine = calibrator.create_calibrated_engine()

        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()

        for reg in regimes:
            # Generate degraded traffic according to regime
            if reg["type"] == "uniform":
                X_deg = simulator.sample_random(X_eval, sampling_rate=reg["p"])
                p_eff = reg["p"]
            elif reg["type"] == "burst":
                X_deg = simulator.sample_burst_loss(X_eval, loss_rate=reg["loss_rate"], burst_length=reg["burst_length"])
                p_eff = reg["p_eff"]
            elif reg["type"] == "asym":
                X_deg = simulator.sample_asymmetric(X_eval, forward_rate=reg["p_fwd"], backward_rate=reg["p_bwd"])
                p_eff = reg["p_eff"]

            # B1
            p_b1 = b1.predict_proba(X_deg)
            pred_b1 = (p_b1 >= 0.5).astype(int)
            m_b1 = compute_classification_metrics(y_eval, pred_b1, p_b1)
            cost_b1 = (cost_fn * m_b1["false_negatives"] + cost_fp * m_b1["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "regime_id": reg["id"], "regime_name": reg["name"], "method": "B1: Oblivious",
                "accuracy": m_b1["accuracy"], "f1": m_b1["f1_score"],
                "fnr": m_b1["false_negative_rate"], "fpr": m_b1["false_positive_rate"],
                "cost": cost_b1, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B2
            p_b2 = b2.predict_proba(X_deg, sampling_rate=p_eff)
            pred_b2 = (p_b2 >= 0.5).astype(int)
            m_b2 = compute_classification_metrics(y_eval, pred_b2, p_b2)
            cost_b2 = (cost_fn * m_b2["false_negatives"] + cost_fp * m_b2["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "regime_id": reg["id"], "regime_name": reg["name"], "method": "B2: Rescaling",
                "accuracy": m_b2["accuracy"], "f1": m_b2["f1_score"],
                "fnr": m_b2["false_negative_rate"], "fpr": m_b2["false_positive_rate"],
                "cost": cost_b2, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B3
            p_b3 = b3.predict_proba(X_deg)
            pred_b3 = (p_b3 >= 0.5).astype(int)
            m_b3 = compute_classification_metrics(y_eval, pred_b3, p_b3)
            cost_b3 = (cost_fn * m_b3["false_negatives"] + cost_fp * m_b3["false_positives"]) / n_eval
            all_records.append({
                "seed": seed, "regime_id": reg["id"], "regime_name": reg["name"], "method": "B3: Augmented",
                "accuracy": m_b3["accuracy"], "f1": m_b3["f1_score"],
                "fnr": m_b3["false_negative_rate"], "fpr": m_b3["false_positive_rate"],
                "cost": cost_b3, "coverage": 1.0, "inv_rate": 0.0,
            })

            # B4
            p_mean, p_var, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_deg)
            m_b4 = compute_selective_metrics(y_eval, dec_b4, acc_b4)
            fn_b4 = int(np.sum((y_eval == 1) & (acc_b4 == 0)))
            fp_b4 = int(np.sum((y_eval == 0) & (acc_b4 == 1)))
            inv_b4 = int(np.sum(acc_b4 == -1))
            cost_b4 = (cost_fn * fn_b4 + cost_fp * fp_b4 + cost_inv * inv_b4) / n_eval
            all_records.append({
                "seed": seed, "regime_id": reg["id"], "regime_name": reg["name"], "method": "B4: Tree Ensemble",
                "accuracy": m_b4["selective_accuracy"], "f1": m_b4["selective_f1_score"],
                "fnr": float(fn_b4 / max(1, np.sum(y_eval == 1))),
                "fpr": float(fp_b4 / max(1, np.sum(y_eval == 0))),
                "cost": cost_b4, "coverage": m_b4["coverage"], "inv_rate": m_b4["investigation_rate"],
            })

            # FlowGuard
            risk_prof = propagator.propagate(X_deg, sampling_rate=p_eff)
            safe_eval = engine.evaluate(risk_prof, y_eval, cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv)
            all_records.append({
                "seed": seed, "regime_id": reg["id"], "regime_name": reg["name"], "method": "FlowGuard (Proposed)",
                "accuracy": safe_eval["selective_accuracy"], "f1": safe_eval["selective_f1_score"],
                "fnr": safe_eval["definite_fn_rate"], "fpr": safe_eval["direct_fpr"],
                "cost": safe_eval.get("normalized_cost_per_flow", safe_eval.get("cost_per_flow", 0.0)), "coverage": safe_eval["coverage"],
                "inv_rate": safe_eval["investigation_rate"],
            })

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp3_burst_loss_raw.csv"), index=False)

    summary_rows = []
    methods = df_raw["method"].unique()

    for reg in regimes:
        reg_id = reg["id"]
        reg_name = reg["name"]
        df_r = df_raw[df_raw["regime_id"] == reg_id]

        for m in methods:
            df_m = df_r[df_r["method"] == m]
            mean_cost, ci_l, ci_u = compute_bootstrap_ci(df_m["cost"].values)
            mean_f1, _, _ = compute_bootstrap_ci(df_m["f1"].values)
            mean_fnr, _, _ = compute_bootstrap_ci(df_m["fnr"].values)
            mean_fpr, _, _ = compute_bootstrap_ci(df_m["fpr"].values)
            mean_cov, _, _ = compute_bootstrap_ci(df_m["coverage"].values)

            summary_rows.append({
                "regime_id": reg_id, "regime_name": reg_name, "method": m,
                "cost_mean": mean_cost, "cost_ci95_low": ci_l, "cost_ci95_high": ci_u,
                "f1_mean": mean_f1, "fnr_mean": mean_fnr, "fpr_mean": mean_fpr,
                "coverage_mean": mean_cov,
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "exp3_burst_loss_summary.csv"), index=False)
    logger.info(f"[Exp 3] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    n_eval = 500 if args.fast else 2000

    run_exp3(seeds=seeds, test_subset=n_eval)
