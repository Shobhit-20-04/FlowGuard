"""
FlowGuard Journal Experiment 6: Probability Calibration & Reliability Assessment
================================================================================

Quantifies probability calibration and uncertainty reliability:
- Expected Calibration Error (ECE, 10 equal-width bins)
- Maximum Calibration Error (MCE)
- Brier Score (BS = Reliability - Resolution + Uncertainty)
- Empirical calibration bin points for Reliability Diagrams

Evaluates: B1, B2, B3, B4, and FlowGuard across p in [1.0, 0.10, 0.05, 0.01].
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flowguard.evaluation.metrics import compute_classification_metrics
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


def compute_calibration_stats(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, float, List[Dict[str, float]]]:
    """
    Computes ECE, MCE, Brier Score, and per-bin reliability data.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(probs, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)

    brier_score = float(np.mean((p - y) ** 2))

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_records = []

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (p >= low) & (p <= high) if i == n_bins - 1 else (p >= low) & (p < high)
        bin_count = int(np.sum(mask))

        if bin_count > 0:
            bin_acc = float(np.mean(y[mask]))
            bin_conf = float(np.mean(p[mask]))
            gap = abs(bin_acc - bin_conf)
            ece += (bin_count / n) * gap
            mce = max(mce, gap)
            bin_records.append({
                "bin_idx": i, "bin_low": low, "bin_high": high,
                "bin_count": bin_count, "bin_acc": bin_acc, "bin_conf": bin_conf, "gap": gap,
            })
        else:
            bin_records.append({
                "bin_idx": i, "bin_low": low, "bin_high": high,
                "bin_count": 0, "bin_acc": 0.0, "bin_conf": (low + high) / 2.0, "gap": 0.0,
            })

    return float(ece), float(mce), brier_score, bin_records


def run_exp6(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    seeds: List[int] = None,
    rates: List[float] = None,
    test_subset: int = 2000,
    mc_samples: int = 20,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [42, 101, 202, 303, 404]
    if rates is None:
        rates = [1.0, 0.10, 0.05, 0.01]

    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

    target_col = "target_label" if "target_label" in train_df.columns else "label"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    all_records = []
    all_bin_records = []

    for seed in seeds:
        logger.info(f"[Exp 6] Calibration assessment for Seed {seed}...")
        rng = np.random.default_rng(seed)

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=100)
        base_clf.fit(X_train, y_train)

        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed)
        b3.fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed)
        b4.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=seed)
        sdum.fit(X_train)
        propagator = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=mc_samples)
        simulator = PacketSamplingSimulator(seed=seed)

        n_eval = min(test_subset, len(X_test))
        idx_eval = rng.choice(len(X_test), size=n_eval, replace=False)
        X_eval = X_test.iloc[idx_eval].copy()
        y_eval = y_test.iloc[idx_eval].copy()

        for p in rates:
            X_deg = simulator.sample_random(X_eval, sampling_rate=p) if p < 1.0 else X_eval.copy()

            # B1
            p_b1 = b1.predict_proba(X_deg)
            ece_b1, mce_b1, bs_b1, bins_b1 = compute_calibration_stats(y_eval.values, p_b1)
            all_records.append({"seed": seed, "rate": p, "method": "B1: Oblivious", "ece": ece_b1, "mce": mce_b1, "brier_score": bs_b1})

            # B2
            p_b2 = b2.predict_proba(X_deg, sampling_rate=p)
            ece_b2, mce_b2, bs_b2, bins_b2 = compute_calibration_stats(y_eval.values, p_b2)
            all_records.append({"seed": seed, "rate": p, "method": "B2: Rescaling", "ece": ece_b2, "mce": mce_b2, "brier_score": bs_b2})

            # B3
            p_b3 = b3.predict_proba(X_deg)
            ece_b3, mce_b3, bs_b3, bins_b3 = compute_calibration_stats(y_eval.values, p_b3)
            all_records.append({"seed": seed, "rate": p, "method": "B3: Augmented", "ece": ece_b3, "mce": mce_b3, "brier_score": bs_b3})

            # B4
            p_b4_mean, _, _, _ = b4.predict_with_uncertainty(X_deg)
            ece_b4, mce_b4, bs_b4, bins_b4 = compute_calibration_stats(y_eval.values, p_b4_mean)
            all_records.append({"seed": seed, "rate": p, "method": "B4: Tree Ensemble", "ece": ece_b4, "mce": mce_b4, "brier_score": bs_b4})

            # Proposed FlowGuard Posterior Mean
            risk_prof = propagator.propagate(X_deg, sampling_rate=p)
            p_fg = risk_prof.risk_mean
            ece_fg, mce_fg, bs_fg, bins_fg = compute_calibration_stats(y_eval.values, p_fg)
            all_records.append({"seed": seed, "rate": p, "method": "FlowGuard (Proposed)", "ece": ece_fg, "mce": mce_fg, "brier_score": bs_fg})

            # Collect representative bin records from Seed 42 for plotting
            if seed == 42:
                for b_rec in bins_b1:
                    all_bin_records.append({"rate": p, "method": "B1: Oblivious", **b_rec})
                for b_rec in bins_b3:
                    all_bin_records.append({"rate": p, "method": "B3: Augmented", **b_rec})
                for b_rec in bins_fg:
                    all_bin_records.append({"rate": p, "method": "FlowGuard (Proposed)", **b_rec})

    df_raw = pd.DataFrame(all_records)
    df_raw.to_csv(os.path.join(output_dir, "exp6_calibration_raw.csv"), index=False)

    df_bins = pd.DataFrame(all_bin_records)
    df_bins.to_csv(os.path.join(output_dir, "exp6_reliability_bins.csv"), index=False)

    summary_rows = []
    methods = df_raw["method"].unique()

    for p in rates:
        df_p = df_raw[df_raw["rate"] == p]
        for m in methods:
            df_m = df_p[df_p["method"] == m]
            mean_ece, ci_l_ece, ci_u_ece = compute_bootstrap_ci(df_m["ece"].values)
            mean_mce, _, _ = compute_bootstrap_ci(df_m["mce"].values)
            mean_bs, ci_l_bs, ci_u_bs = compute_bootstrap_ci(df_m["brier_score"].values)
            summary_rows.append({
                "rate": p, "method": m,
                "ece_mean": mean_ece, "ece_ci95_low": ci_l_ece, "ece_ci95_high": ci_u_ece,
                "mce_mean": mean_mce,
                "brier_score_mean": mean_bs, "brier_ci95_low": ci_l_bs, "brier_ci95_high": ci_u_bs,
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(output_dir, "exp6_calibration_summary.csv"), index=False)
    logger.info(f"[Exp 6] Completed. Saved results to {output_dir}")
    return {"raw": df_raw, "bins": df_bins, "summary": df_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    seeds = [42, 101] if args.fast else [42, 101, 202, 303, 404]
    rates = [1.0, 0.05, 0.01] if args.fast else [1.0, 0.10, 0.05, 0.01]
    n_eval = 500 if args.fast else 2000

    run_exp6(seeds=seeds, rates=rates, test_subset=n_eval)
