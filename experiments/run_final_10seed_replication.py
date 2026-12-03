"""
FlowGuard Final 10-Seed Experiment Replication & Publication Table Refresh
==========================================================================

Runs a unified, deterministic 10-seed replication across:
  seeds = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
using independent SeedSequence RNG streams per (seed, mechanism, rate, method)
on data/processed/{train,calibration,test}.parquet.

Computes:
- Reconstruction MAE & RMSE (SDUM vs B2 1/p Rescaling)
- Classification metrics (Accuracy, Precision, Recall, F1, FPR, FNR, ROC-AUC, PR-AUC)
- Calibration metrics (ECE-15, Adaptive ECE-15, Brier Score, Log Loss)
- Selective & SAFE-3WD metrics (Coverage, Investigation Rate, Selective Accuracy/Risk, Operational Cost)
- Runtime (ms) & Throughput (flows/s)
"""

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_brier_score,
    compute_classification_metrics,
    compute_expected_calibration_error,
    compute_log_loss,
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
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
CONDITIONS = [
    ("bernoulli", 1.00),
    ("bernoulli", 0.20),
    ("bernoulli", 0.10),
    ("bernoulli", 0.05),
    ("bernoulli", 0.01),
    ("periodic", 0.10),
    ("asymmetric", 0.10),
]


def _derive_seed(base_seed: int, *tags: int) -> int:
    ss = np.random.SeedSequence([base_seed, *tags])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _sample_df(X: pd.DataFrame, mech: str, rate: float, seed: int) -> pd.DataFrame:
    sim = PacketSamplingSimulator(seed=seed)
    if mech == "bernoulli":
        return X.copy() if rate >= 1.0 else sim.sample_random(X, sampling_rate=rate)
    if mech == "periodic":
        return sim.sample_periodic(X, sampling_interval=max(2, int(round(1.0 / rate))))
    if mech == "asymmetric":
        return sim.sample_asymmetric(X, forward_rate=rate, backward_rate=max(0.01, rate * 0.2))
    raise ValueError(f"Unknown mechanism {mech}")


def _calibrate_rp(rp: RiskProfile, cal: PrevalenceAwareProbabilityCalibrator) -> RiskProfile:
    n, s = rp.raw_risk_matrix.shape
    mat = cal.transform(rp.raw_risk_matrix.ravel()).reshape(n, s)
    return RiskProfile(
        risk_min=np.min(mat, axis=1),
        risk_max=np.max(mat, axis=1),
        risk_mean=np.mean(mat, axis=1),
        risk_variance=np.var(mat, axis=1),
        risk_std=np.std(mat, axis=1),
        risk_spread=np.max(mat, axis=1) - np.min(mat, axis=1),
        risk_median=np.median(mat, axis=1),
        raw_risk_matrix=mat,
        risk_q05=np.percentile(mat, 5.0, axis=1),
        risk_q95=np.percentile(mat, 95.0, axis=1),
        alpha_confidence=rp.alpha_confidence,
        risk_q_low=np.percentile(mat, 100.0 * (1.0 - rp.alpha_confidence) / 2.0, axis=1),
        risk_q_high=np.percentile(mat, 100.0 * (1.0 + rp.alpha_confidence) / 2.0, axis=1),
    )


def _compute_cost(y_true: np.ndarray, decisions: np.ndarray, acc_preds: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    is_inv = (decisions == "INVESTIGATE") | (decisions == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc_preds[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc_preds[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


def main() -> None:
    out_dir = Path("results/publication_final")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet("data/processed/train.parquet")
    cal_df = pd.read_parquet("data/processed/calibration.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")

    target_col = "target_label" if "target_label" in train_df.columns else "label"
    X_train, y_train = train_df.drop(columns=[target_col]), train_df[target_col].astype(np.int32)
    X_cal, y_cal = cal_df.drop(columns=[target_col]), cal_df[target_col].to_numpy(dtype=np.int32)
    X_test, y_test = test_df.drop(columns=[target_col]), test_df[target_col].to_numpy(dtype=np.int32)

    all_rows: List[Dict[str, Any]] = []
    recon_rows: List[Dict[str, Any]] = []

    mc_samples = 20
    n_test_sub = 2500
    n_cal_sub = 2000

    for seed in SEEDS:
        logger.info(f"[10-Seed Replication] Running seed={seed}...")
        rng = np.random.default_rng(_derive_seed(seed, 1))
        cal_idx = rng.choice(len(X_cal), size=min(n_cal_sub, len(X_cal)), replace=False)
        test_idx = rng.choice(len(X_test), size=min(n_test_sub, len(X_test)), replace=False)
        X_cal_s, y_cal_s = X_cal.iloc[cal_idx].reset_index(drop=True), y_cal[cal_idx]
        X_test_s, y_test_s = X_test.iloc[test_idx].reset_index(drop=True), y_test[test_idx]

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=_derive_seed(seed, 2), n_estimators=120)
        base_clf.fit(X_train, y_train)
        assert set(base_clf.classes_.tolist()) == {0, 1}

        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=_derive_seed(seed, 3))
        b3.fit(X_train, y_train)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=_derive_seed(seed, 4))
        b4.fit(X_train, y_train)

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=_derive_seed(seed, 5))
        sdum.fit(X_train)
        prop = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=mc_samples, attack_class=1)

        for cond_idx, (mech, rate) in enumerate(CONDITIONS):
            X_c_d = _sample_df(X_cal_s, mech, rate, _derive_seed(seed, 100 + cond_idx, 1))
            X_t_d = _sample_df(X_test_s, mech, rate, _derive_seed(seed, 100 + cond_idx, 2))

            # Reconstruction quality (SDUM vs B2 1/p) on test split
            if "total_fwd_packets" in X_test_s.columns and "total_fwd_bytes" in X_test_s.columns:
                samples = sdum.reconstruct_flow_ensemble(X_t_d, sampling_rate=rate)
                # samples shape: (N, M, D) or DataFrame list
                if hasattr(samples, "shape") and len(samples.shape) == 3:
                    fwd_pkt_idx = list(X_test_s.columns).index("total_fwd_packets")
                    fwd_byt_idx = list(X_test_s.columns).index("total_fwd_bytes")
                    sdum_pkt_mean = np.mean(samples[:, :, fwd_pkt_idx], axis=1)
                    sdum_byt_mean = np.mean(samples[:, :, fwd_byt_idx], axis=1)
                else:
                    # fallback if reconstruct returns list of DataFrames
                    sdum_pkt_mean = np.mean([df["total_fwd_packets"].to_numpy() for df in samples], axis=0)
                    sdum_byt_mean = np.mean([df["total_fwd_bytes"].to_numpy() for df in samples], axis=0)

                gt_pkt = X_test_s["total_fwd_packets"].to_numpy(dtype=float)
                gt_byt = X_test_s["total_fwd_bytes"].to_numpy(dtype=float)
                b2_pkt = X_t_d["total_fwd_packets"].to_numpy(dtype=float) / max(rate, 1e-6)
                b2_byt = X_t_d["total_fwd_bytes"].to_numpy(dtype=float) / max(rate, 1e-6)

                for m_r, pred_p, pred_b in [("B2: Rescaling (1/p)", b2_pkt, b2_byt), ("SDUM", sdum_pkt_mean, sdum_byt_mean)]:
                    recon_rows.append({
                        "seed": seed,
                        "mechanism": mech,
                        "sampling_rate": rate,
                        "method": m_r,
                        "fwd_packets_mae": float(np.mean(np.abs(pred_p - gt_pkt))),
                        "fwd_packets_rmse": float(np.sqrt(np.mean((pred_p - gt_pkt) ** 2))),
                        "fwd_bytes_mae": float(np.mean(np.abs(pred_b - gt_byt))),
                        "fwd_bytes_rmse": float(np.sqrt(np.mean((pred_b - gt_byt) ** 2))),
                    })

            # Evaluate each detection method with timing
            def _record_binary(m_name: str, probs: np.ndarray, elapsed_s: float) -> None:
                preds = (probs >= 0.5).astype(np.int32)
                cm = compute_classification_metrics(y_test_s, preds, probs)
                decs = np.where(preds == 1, "ATTACK", "BENIGN")
                all_rows.append({
                    "seed": seed, "mechanism": mech, "sampling_rate": rate, "method": m_name,
                    "accuracy": cm["accuracy"], "precision": cm["precision"], "recall": cm["recall"],
                    "f1_score": cm["f1_score"], "fpr": cm["false_positive_rate"], "fnr": cm["false_negative_rate"],
                    "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                    "ece_15": compute_expected_calibration_error(y_test_s, probs, n_bins=15),
                    "adaptive_ece_15": compute_adaptive_ece(y_test_s, probs, n_bins=15),
                    "brier_score": compute_brier_score(y_test_s, probs),
                    "log_loss": compute_log_loss(y_test_s, probs),
                    "coverage": 1.0, "investigation_rate": 0.0,
                    "selective_accuracy": cm["accuracy"], "selective_risk": 1.0 - cm["accuracy"],
                    "operational_cost": _compute_cost(y_test_s, decs, preds),
                    "inference_time_ms": elapsed_s * 1000.0,
                    "throughput_flows_per_sec": len(X_t_d) / max(elapsed_s, 1e-9),
                })

            t0 = time.perf_counter()
            p_b1 = b1.predict_proba(X_t_d)
            _record_binary("B1: Oblivious", p_b1, time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_b2 = b2.predict_proba(X_t_d, sampling_rate=rate)
            _record_binary("B2: Rescaling (1/p)", p_b2, time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_b3 = b3.predict_proba(X_t_d)
            _record_binary("B3: Sampling-Augmented", p_b3, time.perf_counter() - t0)

            t0 = time.perf_counter()
            p_b4, _, decs_b4, acc_b4 = b4.predict_with_uncertainty(X_t_d)
            elapsed_b4 = time.perf_counter() - t0
            preds_b4 = (p_b4 >= 0.5).astype(np.int32)
            cm_b4 = compute_classification_metrics(y_test_s, preds_b4, p_b4)
            sel_b4 = compute_selective_metrics(y_test_s, decs_b4, acc_b4)
            all_rows.append({
                "seed": seed, "mechanism": mech, "sampling_rate": rate, "method": "B4: Tree Ensemble",
                "accuracy": cm_b4["accuracy"], "precision": cm_b4["precision"], "recall": cm_b4["recall"],
                "f1_score": cm_b4["f1_score"], "fpr": cm_b4["false_positive_rate"], "fnr": cm_b4["false_negative_rate"],
                "roc_auc": cm_b4["roc_auc"], "pr_auc": cm_b4["pr_auc"],
                "ece_15": compute_expected_calibration_error(y_test_s, p_b4, n_bins=15),
                "adaptive_ece_15": compute_adaptive_ece(y_test_s, p_b4, n_bins=15),
                "brier_score": compute_brier_score(y_test_s, p_b4),
                "log_loss": compute_log_loss(y_test_s, p_b4),
                "coverage": sel_b4["coverage"], "investigation_rate": sel_b4["investigation_rate"],
                "selective_accuracy": sel_b4["selective_accuracy"], "selective_risk": sel_b4["selective_risk"],
                "operational_cost": _compute_cost(y_test_s, decs_b4, acc_b4),
                "inference_time_ms": elapsed_b4 * 1000.0,
                "throughput_flows_per_sec": len(X_t_d) / max(elapsed_b4, 1e-9),
            })

            # FlowGuard (SDUM + SAFE-3WD)
            rp_cal = prop.propagate(X_c_d, sampling_rate=rate)
            t0 = time.perf_counter()
            rp_test = prop.propagate(X_t_d, sampling_rate=rate)
            t_prop = time.perf_counter() - t0

            tcal = CostSensitiveThresholdCalibrator(cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, min_coverage=0.40, grid_steps=15)
            tcal.fit(rp_cal, y_cal_s)
            eng = SafeThreeWayDecisionEngine(
                tau_safe=tcal.optimal_tau_safe_,
                tau_attack=tcal.optimal_tau_attack_,
                max_acceptable_variance=tcal.optimal_sigma_thresh_,
                policy="quantile",
            )
            t1 = time.perf_counter()
            res_fg = eng.decide(rp_test)
            t_fg = t_prop + (time.perf_counter() - t1)

            probs_fg = rp_test.risk_mean
            preds_fg = (probs_fg >= 0.5).astype(np.int32)
            cm_fg = compute_classification_metrics(y_test_s, preds_fg, probs_fg)
            sel_fg = compute_selective_metrics(y_test_s, res_fg.decisions, res_fg.accepted_predictions)
            all_rows.append({
                "seed": seed, "mechanism": mech, "sampling_rate": rate, "method": "FlowGuard (SDUM+SAFE-3WD)",
                "accuracy": cm_fg["accuracy"], "precision": cm_fg["precision"], "recall": cm_fg["recall"],
                "f1_score": cm_fg["f1_score"], "fpr": cm_fg["false_positive_rate"], "fnr": cm_fg["false_negative_rate"],
                "roc_auc": cm_fg["roc_auc"], "pr_auc": cm_fg["pr_auc"],
                "ece_15": compute_expected_calibration_error(y_test_s, probs_fg, n_bins=15),
                "adaptive_ece_15": compute_adaptive_ece(y_test_s, probs_fg, n_bins=15),
                "brier_score": compute_brier_score(y_test_s, probs_fg),
                "log_loss": compute_log_loss(y_test_s, probs_fg),
                "coverage": sel_fg["coverage"], "investigation_rate": sel_fg["investigation_rate"],
                "selective_accuracy": sel_fg["selective_accuracy"], "selective_risk": sel_fg["selective_risk"],
                "operational_cost": _compute_cost(y_test_s, res_fg.decisions, res_fg.accepted_predictions),
                "inference_time_ms": t_fg * 1000.0,
                "throughput_flows_per_sec": len(X_t_d) / max(t_fg, 1e-9),
            })

            # FlowGuard + Platt Probability Calibration (DEF-05-ECE)
            pcal = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_cal.risk_mean, y_cal_s)
            rp_cal_p = _calibrate_rp(rp_cal, pcal)
            t0 = time.perf_counter()
            rp_test_p = _calibrate_rp(rp_test, pcal)
            tcal_p = CostSensitiveThresholdCalibrator(cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, min_coverage=0.40, grid_steps=15)
            tcal_p.fit(rp_cal_p, y_cal_s)
            eng_p = SafeThreeWayDecisionEngine(
                tau_safe=tcal_p.optimal_tau_safe_,
                tau_attack=tcal_p.optimal_tau_attack_,
                max_acceptable_variance=tcal_p.optimal_sigma_thresh_,
                policy="quantile",
            )
            res_fgp = eng_p.decide(rp_test_p)
            t_fgp = t_prop + (time.perf_counter() - t0)

            probs_fgp = rp_test_p.risk_mean
            preds_fgp = (probs_fgp >= 0.5).astype(np.int32)
            cm_fgp = compute_classification_metrics(y_test_s, preds_fgp, probs_fgp)
            sel_fgp = compute_selective_metrics(y_test_s, res_fgp.decisions, res_fgp.accepted_predictions)
            all_rows.append({
                "seed": seed, "mechanism": mech, "sampling_rate": rate, "method": "FlowGuard+Platt (Calibrated)",
                "accuracy": cm_fgp["accuracy"], "precision": cm_fgp["precision"], "recall": cm_fgp["recall"],
                "f1_score": cm_fgp["f1_score"], "fpr": cm_fgp["false_positive_rate"], "fnr": cm_fgp["false_negative_rate"],
                "roc_auc": cm_fgp["roc_auc"], "pr_auc": cm_fgp["pr_auc"],
                "ece_15": compute_expected_calibration_error(y_test_s, probs_fgp, n_bins=15),
                "adaptive_ece_15": compute_adaptive_ece(y_test_s, probs_fgp, n_bins=15),
                "brier_score": compute_brier_score(y_test_s, probs_fgp),
                "log_loss": compute_log_loss(y_test_s, probs_fgp),
                "coverage": sel_fgp["coverage"], "investigation_rate": sel_fgp["investigation_rate"],
                "selective_accuracy": sel_fgp["selective_accuracy"], "selective_risk": sel_fgp["selective_risk"],
                "operational_cost": _compute_cost(y_test_s, res_fgp.decisions, res_fgp.accepted_predictions),
                "inference_time_ms": t_fgp * 1000.0,
                "throughput_flows_per_sec": len(X_t_d) / max(t_fgp, 1e-9),
            })

    pd.DataFrame(all_rows).to_csv(out_dir / "final_10seed_raw_results.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(out_dir / "final_10seed_reconstruction_raw.csv", index=False)
    logger.info(f"Saved raw 10-seed replication results to {out_dir}")


if __name__ == "__main__":
    main()
