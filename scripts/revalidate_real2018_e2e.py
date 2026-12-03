"""
Task 7: 10-Seed Real-Data End-to-End Revalidation on CSE-CIC-IDS2018 (01-03-2018).
Evaluates B1, B2, B3, B4, and FlowGuard (post-DEF-04/DEF-05 SDUM + SAFE-3WD)
with independent per-(seed, condition) deterministic RNG streams.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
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

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")

SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
CONDITIONS = [
    ("bernoulli", 1.00),
    ("bernoulli", 0.20),
    ("bernoulli", 0.05),
    ("bernoulli", 0.01),
    ("periodic_M20", 0.05),
    ("asymmetric_0.10_0.01", 0.055),
    ("burst_loss_0.15_b5", 0.85),
]
COST_FN, COST_FP, COST_INV = 10.0, 1.0, 0.15
N_CAL, N_TEST, N_MC = 3000, 3000, 30


def _cost(fp: int, fn: int, inv: int, n_tot: int) -> float:
    return float((COST_FN * fn + COST_FP * fp + COST_INV * inv) / max(1, n_tot))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    cal_df = pd.read_parquet(DATA_DIR / "calibration.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train, y_train = train_df.drop(columns=["target_label"]), train_df["target_label"]
    X_cal_full, y_cal_full = cal_df.drop(columns=["target_label"]), cal_df["target_label"].values
    X_test_full, y_test_full = test_df.drop(columns=["target_label"]), test_df["target_label"].values

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=N_MC, random_state=42).fit(X_train)
    rows: List[Dict[str, Any]] = []

    for seed in SEEDS:
        t_seed0 = time.perf_counter()
        rng_s = np.random.default_rng(seed)
        cal_idx = rng_s.choice(len(X_cal_full), size=N_CAL, replace=False)
        te_idx = rng_s.choice(len(X_test_full), size=N_TEST, replace=False)
        X_cal, y_cal = X_cal_full.iloc[cal_idx].reset_index(drop=True), y_cal_full[cal_idx]
        X_te, y_te = X_test_full.iloc[te_idx].reset_index(drop=True), y_test_full[te_idx]

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=150).fit(X_train, y_train)
        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed).fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed).fit(X_train, y_train)
        prop = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=N_MC)

        for c_idx, (cond, eff_p) in enumerate(CONDITIONS):
            stream_seed = seed * 100 + c_idx
            sim_cal = PacketSamplingSimulator(seed=stream_seed)
            sim_te = PacketSamplingSimulator(seed=stream_seed + 50)

            if cond == "bernoulli":
                X_cal_deg = sim_cal.sample_random(X_cal, sampling_rate=eff_p, drop_unobserved=False)
                X_te_deg = sim_te.sample_random(X_te, sampling_rate=eff_p, drop_unobserved=False)
            elif cond == "periodic_M20":
                X_cal_deg = sim_cal.sample_periodic(X_cal, sampling_interval=20, phase_randomization=True)
                X_te_deg = sim_te.sample_periodic(X_te, sampling_interval=20, phase_randomization=True)
            elif cond == "asymmetric_0.10_0.01":
                X_cal_deg = sim_cal.sample_asymmetric(X_cal, forward_rate=0.10, backward_rate=0.01)
                X_te_deg = sim_te.sample_asymmetric(X_te, forward_rate=0.10, backward_rate=0.01)
            else:
                X_cal_deg = sim_cal.sample_burst_loss(X_cal, loss_rate=0.15, burst_length=5.0)
                X_te_deg = sim_te.sample_burst_loss(X_te, loss_rate=0.15, burst_length=5.0)

            # B1, B2, B3
            for m_name, probs in [
                ("B1: Oblivious", b1.predict_proba(X_te_deg)),
                ("B2: Rescaling (1/p)", b2.predict_proba(X_te_deg, sampling_rate=eff_p)),
                ("B3: Sampling-Augmented", b3.predict_proba(X_te_deg)),
            ]:
                preds = (probs >= 0.5).astype(int)
                cm = compute_classification_metrics(y_te, preds, y_prob=probs)
                rows.append({
                    "seed": seed, "condition": cond, "sampling_rate": eff_p, "method": m_name,
                    "accuracy": cm["accuracy"], "precision": cm["precision"], "recall": cm["recall"],
                    "f1_score": cm["f1_score"], "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                    "brier_score": cm["brier_score"], "ece": cm["expected_calibration_error"],
                    "coverage": 1.0, "investigation_rate": 0.0, "selective_risk": 1.0 - cm["accuracy"],
                    "operational_cost": _cost(cm["false_positives"], cm["false_negatives"], 0, len(y_te)),
                })

            # B4
            p_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_te_deg)
            sel_b4 = compute_selective_metrics(y_te, dec_b4, acc_b4)
            cm_b4 = compute_classification_metrics(y_te, (p_b4 >= 0.5).astype(int), y_prob=p_b4)
            fp_b4 = int(np.sum((y_te == 0) & (acc_b4 == 1)))
            fn_b4 = int(np.sum((y_te == 1) & (acc_b4 == 0)))
            inv_b4 = int(np.sum(acc_b4 == -1))
            rows.append({
                "seed": seed, "condition": cond, "sampling_rate": eff_p, "method": "B4: Tree Ensemble",
                "accuracy": cm_b4["accuracy"], "precision": cm_b4["precision"], "recall": cm_b4["recall"],
                "f1_score": cm_b4["f1_score"], "roc_auc": cm_b4["roc_auc"], "pr_auc": cm_b4["pr_auc"],
                "brier_score": cm_b4["brier_score"], "ece": cm_b4["expected_calibration_error"],
                "coverage": sel_b4["coverage"], "investigation_rate": sel_b4["investigation_rate"],
                "selective_risk": sel_b4["selective_risk"],
                "operational_cost": _cost(fp_b4, fn_b4, inv_b4, len(y_te)),
            })

            # FlowGuard
            cal_prof = prop.propagate(X_cal_deg, sampling_rate=eff_p, random_state=stream_seed + 1)
            calibrator = CostSensitiveThresholdCalibrator(
                cost_fn=COST_FN, cost_fp=COST_FP, cost_inv=COST_INV, min_coverage=0.10, grid_steps=15
            ).fit(cal_prof, y_cal)
            eng = calibrator.create_calibrated_engine()
            te_prof = prop.propagate(X_te_deg, sampling_rate=eff_p, random_state=stream_seed + 2)
            ev = eng.evaluate(te_prof, y_te, cost_fn=COST_FN, cost_fp=COST_FP, cost_inv=COST_INV)
            cm_fg = compute_classification_metrics(y_te, (te_prof.risk_mean >= 0.5).astype(int), y_prob=te_prof.risk_mean)
            rows.append({
                "seed": seed, "condition": cond, "sampling_rate": eff_p, "method": "FlowGuard (SDUM+SAFE-3WD)",
                "accuracy": cm_fg["accuracy"], "precision": cm_fg["precision"], "recall": cm_fg["recall"],
                "f1_score": cm_fg["f1_score"], "roc_auc": cm_fg["roc_auc"], "pr_auc": cm_fg["pr_auc"],
                "brier_score": cm_fg["brier_score"], "ece": cm_fg["expected_calibration_error"],
                "coverage": ev["coverage"], "investigation_rate": ev["investigation_rate"],
                "selective_risk": ev["selective_risk"],
                "operational_cost": ev["normalized_cost_per_flow"],
            })

        print(f"Completed seed {seed} in {time.perf_counter() - t_seed0:.1f}s")

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "task07_e2e_10seed_results.csv", index=False)

    # Summary & paired Wilcoxon vs B3 on operational_cost
    sum_rows = []
    for (cond, rate, method), grp in df_res.groupby(["condition", "sampling_rate", "method"]):
        c_m, c_lo, c_hi = compute_bootstrap_ci(grp["operational_cost"].values, n_bootstraps=1000, random_state=42)
        sum_rows.append({
            "condition": cond, "sampling_rate": rate, "method": method, "n_seeds": len(grp),
            "acc_mean": grp["accuracy"].mean(), "f1_mean": grp["f1_score"].mean(),
            "roc_auc_mean": grp["roc_auc"].mean(), "pr_auc_mean": grp["pr_auc"].mean(),
            "brier_mean": grp["brier_score"].mean(), "ece_mean": grp["ece"].mean(),
            "coverage_mean": grp["coverage"].mean(), "inv_rate_mean": grp["investigation_rate"].mean(),
            "sel_risk_mean": grp["selective_risk"].mean(),
            "cost_mean": c_m, "cost_std": grp["operational_cost"].std(ddof=1),
            "cost_ci95_lo": c_lo, "cost_ci95_hi": c_hi,
        })
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "task07_e2e_summary.csv", index=False)

    # Paired Wilcoxon FG vs B3 operational_cost
    pvals = []
    cond_keys = []
    for (cond, rate), grp in df_res.groupby(["condition", "sampling_rate"]):
        fg = grp[grp["method"] == "FlowGuard (SDUM+SAFE-3WD)"].sort_values("seed")["operational_cost"].values
        b3v = grp[grp["method"] == "B3: Sampling-Augmented"].sort_values("seed")["operational_cost"].values
        _, pv = paired_wilcoxon_test(fg, b3v)
        pvals.append(pv)
        cond_keys.append((cond, rate, fg.mean(), b3v.mean(), cliffs_delta(fg, b3v)[0]))
    holm_p, rej = holm_bonferroni_correction(pvals, alpha=0.05)
    print("\n=== 10-Seed Paired Wilcoxon: FlowGuard vs B3 Operational Cost ===")
    for i, (cond, rate, fgm, b3m, cd) in enumerate(cond_keys):
        print(f"  {cond:20s} p={rate:.3f}: FG={fgm:.4f} vs B3={b3m:.4f}, Cliff={cd:+.2f}, p_holm={holm_p[i]:.4f} (sig={rej[i]})")


if __name__ == "__main__":
    main()
