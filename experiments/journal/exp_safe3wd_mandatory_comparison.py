"""
FlowGuard SAFE-3WD Mandatory Comparative Protocol
=================================================

Phase G & H: Evaluates the 4 mandatory paradigm conditions on identical test traffic:
Condition 1: Binary Classifier Thresholding (Oblivious B1, fixed tau = 0.5)
Condition 2: Selective Classifier Without SDUM (H7: Raw sampled features + Selective rejection)
Condition 3: SDUM Without Selective Policy (H6: Bayesian Copula Posterior Mean, tau = 0.5, 100% coverage)
Condition 4: Full FlowGuard (H8: SDUM + Calibrated SAFE-3WD)

Disaggregated Metrics Evaluated:
- Coverage Rate
- Selective Accuracy
- Direct Detection Rate (TPR on accepted traffic)
- Direct False Positive Rate (FPR on accepted traffic)
- Direct False Negative Rate (FNR on accepted traffic)
- Attack Investigation Rate
- Benign Investigation Rate
- Total Investigation Rate
- Post-Triage Detection Rate
- Post-Triage FPR
- Normalized Cost Per Flow
- Total Operational Cost
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from flowguard.data.loader import FlowDataLoader
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import compute_classification_metrics, compute_selective_metrics
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

logger = logging.getLogger(__name__)


def evaluate_mandatory_safe3wd_comparative(
    data_dir: str = "data/processed",
    sampling_rates: List[float] = None,
    seeds: List[int] = None,
    test_subset: int = 2500,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    cost_inv: float = 0.15,
    secondary_tpr: float = 0.90,
    secondary_fpr: float = 0.02,
    output_dir: str = "experiments/results_journal",
) -> pd.DataFrame:
    if sampling_rates is None:
        sampling_rates = [0.10, 0.05, 0.02, 0.01]
    if seeds is None:
        seeds = [42, 101, 202]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=== FlowGuard SAFE-3WD Mandatory Comparative Protocol ===")
    loader = FlowDataLoader(processed_dir=data_dir, random_seed=42)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = loader.load_splits()

    all_records = []

    for seed in seeds:
        print(f"\n[Seed {seed}] Fitting models on training flows...")
        rng = np.random.default_rng(seed)

        clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        clf.fit(X_tr, y_tr)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=25, random_state=seed, preserve_correlation=True)
        sdum.fit(X_tr)

        propagator = UncertaintyPropagator(base_classifier=clf, sdum=sdum, n_mc_samples=25)
        simulator = PacketSamplingSimulator(seed=seed)

        # Subset test flows
        n_eval = min(test_subset, len(X_te))
        idx_eval = rng.choice(len(X_te), size=n_eval, replace=False)
        X_test = X_te.iloc[idx_eval].copy().reset_index(drop=True)
        y_test = y_te.iloc[idx_eval].copy().reset_index(drop=True)

        n_cal = min(1500, len(X_cal))
        idx_cal = rng.choice(len(X_cal), size=n_cal, replace=False)
        X_calib = X_cal.iloc[idx_cal].copy().reset_index(drop=True)
        y_calib = y_cal.iloc[idx_cal].copy().reset_index(drop=True)

        for p in sampling_rates:
            print(f"  --> Evaluating rate p = {p:.3f}...")
            X_test_deg = simulator.sample_random(X_test, sampling_rate=p)
            X_cal_deg = simulator.sample_random(X_calib, sampling_rate=p)

            # -----------------------------------------------------------------
            # Condition 1: Binary Classifier Thresholding (Oblivious B1)
            # -----------------------------------------------------------------
            probs_b1 = clf.predict_proba(X_test_deg)
            preds_b1 = (probs_b1 >= 0.5).astype(int)
            b1_metrics = compute_classification_metrics(y_test, preds_b1, probs_b1)
            b1_fn = int(np.sum((y_test == 1) & (preds_b1 == 0)))
            b1_fp = int(np.sum((y_test == 0) & (preds_b1 == 1)))
            b1_cost = (cost_fn * b1_fn + cost_fp * b1_fp) / len(y_test)

            all_records.append({
                "seed": seed,
                "sampling_rate": p,
                "condition": "1. Oblivious Binary (B1)",
                "coverage": 1.0,
                "selective_accuracy": b1_metrics["accuracy"],
                "direct_detection_rate": b1_metrics["recall"],
                "direct_fpr": b1_metrics["false_positive_rate"],
                "direct_fnr": b1_metrics["false_negative_rate"],
                "attack_inv_rate": 0.0,
                "benign_inv_rate": 0.0,
                "total_inv_rate": 0.0,
                "post_triage_detection_rate": b1_metrics["recall"],
                "post_triage_fpr": b1_metrics["false_positive_rate"],
                "cost_per_flow": b1_cost,
            })

            # -----------------------------------------------------------------
            # Condition 2: Selective Classifier Without SDUM (H7)
            # Evaluates raw sampled features with selective margin rejection:
            # Reject if |P(Attack|X_deg) - 0.5| < margin
            # -----------------------------------------------------------------
            probs_cal_raw = clf.predict_proba(X_cal_deg)
            # Calibrate rejection margin on calibration split
            margins = np.linspace(0.05, 0.45, 20)
            best_margin = 0.20
            best_raw_cost = float("inf")
            for m in margins:
                acc_cal = np.abs(probs_cal_raw - 0.5) >= m
                preds_acc = (probs_cal_raw[acc_cal] >= 0.5).astype(int)
                fn_c = int(np.sum((y_calib[acc_cal] == 1) & (preds_acc == 0)))
                fp_c = int(np.sum((y_calib[acc_cal] == 0) & (preds_acc == 1)))
                inv_c = int(np.sum(~acc_cal))
                c_val = (cost_fn * fn_c + cost_fp * fp_c + cost_inv * inv_c) / len(y_calib)
                if np.mean(acc_cal) >= 0.40 and c_val < best_raw_cost:
                    best_raw_cost = c_val
                    best_margin = m

            acc_test_raw = np.abs(probs_b1 - 0.5) >= best_margin
            decisions_h7 = np.where(acc_test_raw, np.where(probs_b1 >= 0.5, "ATTACK", "BENIGN"), "INVESTIGATE")
            preds_h7 = np.where(acc_test_raw, (probs_b1 >= 0.5).astype(int), -1)
            h7_sel = compute_selective_metrics(y_test.values, decisions_h7, preds_h7)

            fn_h7 = int(np.sum((y_test == 1) & (preds_h7 == 0)))
            fp_h7 = int(np.sum((y_test == 0) & (preds_h7 == 1)))
            inv_h7 = int(np.sum(preds_h7 == -1))
            inv_att_h7 = int(np.sum((y_test == 1) & (preds_h7 == -1)))
            inv_ben_h7 = int(np.sum((y_test == 0) & (preds_h7 == -1)))
            n_att = max(1, int(np.sum(y_test == 1)))
            n_ben = max(1, int(np.sum(y_test == 0)))

            tp_h7_acc = int(np.sum((y_test == 1) & (preds_h7 == 1)))
            h7_fpr = float(fp_h7 / max(1, n_ben))
            pt_det_h7 = (tp_h7_acc + inv_att_h7 * secondary_tpr) / n_att
            pt_fpr_h7 = (fp_h7 + inv_ben_h7 * secondary_fpr) / n_ben
            h7_cost = (cost_fn * fn_h7 + cost_fp * fp_h7 + cost_inv * inv_h7) / len(y_test)

            all_records.append({
                "seed": seed,
                "sampling_rate": p,
                "condition": "2. Selective Without SDUM (H7)",
                "coverage": h7_sel["coverage"],
                "selective_accuracy": h7_sel["selective_accuracy"],
                "direct_detection_rate": h7_sel["selective_recall"],
                "direct_fpr": h7_fpr,
                "direct_fnr": 1.0 - h7_sel["selective_recall"],
                "attack_inv_rate": inv_att_h7 / n_att,
                "benign_inv_rate": inv_ben_h7 / n_ben,
                "total_inv_rate": inv_h7 / len(y_test),
                "post_triage_detection_rate": pt_det_h7,
                "post_triage_fpr": pt_fpr_h7,
                "cost_per_flow": h7_cost,
            })

            # -----------------------------------------------------------------
            # Condition 3: SDUM Without Selective Policy (H6)
            # Propagates S realizations, computes posterior mean risk, evaluates at tau=0.5
            # -----------------------------------------------------------------
            risk_test = propagator.propagate(X_test_deg, sampling_rate=p)
            probs_h6 = risk_test.risk_mean
            preds_h6 = (probs_h6 >= 0.5).astype(int)
            h6_metrics = compute_classification_metrics(y_test, preds_h6, probs_h6)
            h6_fn = int(np.sum((y_test == 1) & (preds_h6 == 0)))
            h6_fp = int(np.sum((y_test == 0) & (preds_h6 == 1)))
            h6_cost = (cost_fn * h6_fn + cost_fp * h6_fp) / len(y_test)

            all_records.append({
                "seed": seed,
                "sampling_rate": p,
                "condition": "3. SDUM Without Selective (H6)",
                "coverage": 1.0,
                "selective_accuracy": h6_metrics["accuracy"],
                "direct_detection_rate": h6_metrics["recall"],
                "direct_fpr": h6_metrics["false_positive_rate"],
                "direct_fnr": h6_metrics["false_negative_rate"],
                "attack_inv_rate": 0.0,
                "benign_inv_rate": 0.0,
                "total_inv_rate": 0.0,
                "post_triage_detection_rate": h6_metrics["recall"],
                "post_triage_fpr": h6_metrics["false_positive_rate"],
                "cost_per_flow": h6_cost,
            })

            # -----------------------------------------------------------------
            # Condition 4: Full FlowGuard (H8: SDUM + Calibrated SAFE-3WD)
            # -----------------------------------------------------------------
            risk_cal = propagator.propagate(X_cal_deg, sampling_rate=p)
            calibrator = CostSensitiveThresholdCalibrator(
                cost_fn=cost_fn, cost_fp=cost_fp, cost_inv=cost_inv, min_coverage=0.40, policy="quantile"
            )
            calibrator.fit(risk_cal, y_calib)
            engine = calibrator.create_calibrated_engine()
            res_h8 = engine.evaluate(
                risk_profile=risk_test,
                y_true=y_test,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
                cost_inv=cost_inv,
                secondary_triage_tpr=secondary_tpr,
                secondary_triage_fpr=secondary_fpr,
            )

            all_records.append({
                "seed": seed,
                "sampling_rate": p,
                "condition": "4. Full FlowGuard (H8: SDUM + SAFE-3WD)",
                "coverage": res_h8["coverage"],
                "selective_accuracy": res_h8["selective_accuracy"],
                "direct_detection_rate": res_h8["direct_detection_rate"],
                "direct_fpr": res_h8["direct_fpr"],
                "direct_fnr": res_h8.get("definite_fn_rate", res_h8.get("direct_fnr", 0.0)),
                "attack_inv_rate": res_h8.get("attack_investigation_rate", 0.0),
                "benign_inv_rate": res_h8.get("benign_investigation_rate", 0.0),
                "total_inv_rate": res_h8["investigation_rate"],
                "post_triage_detection_rate": res_h8.get("post_triage_detection_rate", 0.0),
                "post_triage_fpr": res_h8.get("post_triage_fpr", 0.0),
                "cost_per_flow": res_h8["normalized_cost_per_flow"],
            })

    results_df = pd.DataFrame(all_records)
    csv_out = out_path / "safe3wd_mandatory_comparison.csv"
    results_df.to_csv(csv_out, index=False)
    print(f"\nSaved SAFE-3WD Mandatory Comparison Results to: {csv_out.resolve()}")

    # Summary aggregated over seeds
    agg_df = results_df.groupby(["sampling_rate", "condition"]).agg({
        "coverage": ["mean", "std"],
        "selective_accuracy": ["mean", "std"],
        "direct_fnr": ["mean", "std"],
        "total_inv_rate": ["mean", "std"],
        "post_triage_detection_rate": ["mean", "std"],
        "cost_per_flow": ["mean", "std"],
    }).reset_index()

    summary_csv = out_path / "safe3wd_mandatory_comparison_summary.csv"
    agg_df.to_csv(summary_csv, index=False)
    print(f"Saved Aggregated Summary to: {summary_csv.resolve()}")

    return results_df


if __name__ == "__main__":
    df = evaluate_mandatory_safe3wd_comparative()
