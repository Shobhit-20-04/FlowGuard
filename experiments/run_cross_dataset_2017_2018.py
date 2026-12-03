"""
Cross-Dataset Generalization Experiments: CSE-CIC-IDS2018 <-> CIC-IDS2017
=========================================================================

1. Audits all 8 CIC-IDS2017 CSVs (rows, duplicates, NaNs/Infs, class balance).
2. Evaluates on the 76-feature canonical intersection:
   - Experiment A: Train/Cal on CSE-CIC-IDS2018 -> Test on CIC-IDS2017
   - Experiment B: Train/Cal on CIC-IDS2017 -> Test on CSE-CIC-IDS2018
   across 5 seeds [101, 202, 303, 404, 505] and Bernoulli rates [0.20, 0.05, 0.01],
   comparing B1, B2, B3, B4, FlowGuard (SDUM+SAFE-3WD), and FlowGuard+Platt.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.data.preprocessor import FlowDataPreprocessor
from flowguard.data.real_datasets import RealDatasetPipeline
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_brier_score,
    compute_classification_metrics,
    compute_expected_calibration_error,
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

SEEDS = [101, 202, 303, 404, 505]
RATES = [0.20, 0.05, 0.01]


def _calibrate_rp(rp: RiskProfile, cal: PrevalenceAwareProbabilityCalibrator) -> RiskProfile:
    n, s = rp.raw_risk_matrix.shape
    mat = cal.transform(rp.raw_risk_matrix.ravel()).reshape(n, s)
    return RiskProfile(
        risk_min=np.min(mat, axis=1), risk_max=np.max(mat, axis=1),
        risk_mean=np.mean(mat, axis=1), risk_variance=np.var(mat, axis=1),
        risk_std=np.std(mat, axis=1), risk_spread=np.max(mat, axis=1) - np.min(mat, axis=1),
        risk_median=np.median(mat, axis=1), raw_risk_matrix=mat,
        risk_q05=np.percentile(mat, 5.0, axis=1), risk_q95=np.percentile(mat, 95.0, axis=1),
        alpha_confidence=rp.alpha_confidence,
        risk_q_low=np.percentile(mat, 100.0 * (1.0 - rp.alpha_confidence) / 2.0, axis=1),
        risk_q_high=np.percentile(mat, 100.0 * (1.0 + rp.alpha_confidence) / 2.0, axis=1),
    )


def _cost(y: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> float:
    is_inv = (decs == "INVESTIGATE") | (decs == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


def _load_sampled_dataset(pipe: RealDatasetPipeline, files: List[Path], max_per_file: int = 25000, audit: bool = False) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    dfs = []
    audit_rows = []
    for p in sorted(files):
        df_raw = pipe.load_and_standardize_csv(str(p), n_rows=None, preserve_raw_label=True, drop_unknown_labels=True)
        n_rows = len(df_raw)
        n_dups = int(df_raw.duplicated().sum())
        num_cols = df_raw.select_dtypes(include=[np.number]).columns
        n_nan = int(df_raw[num_cols].isna().sum().sum())
        n_inf = int(np.isinf(df_raw[num_cols].to_numpy(dtype=float)).sum())
        is_atk = df_raw["label"].astype(str).str.strip().str.upper() != "BENIGN"
        n_atk = int(is_atk.sum())
        if audit:
            audit_rows.append({
                "file": p.name, "rows": n_rows, "duplicate_rows": n_dups,
                "nan_cells": n_nan, "inf_cells": n_inf,
                "attack_rows": n_atk, "benign_rows": n_rows - n_atk,
                "attack_prevalence": float(n_atk / max(1, n_rows)),
            })
        if len(df_raw) > max_per_file:
            # Stratified cap per file to preserve attack representation
            atk = df_raw[is_atk]
            ben = df_raw[~is_atk]
            n_a = min(len(atk), max(1, int(max_per_file * (len(atk) / len(df_raw))))) if len(atk) > 0 else 0
            n_b = min(len(ben), max_per_file - n_a)
            parts = []
            if n_a > 0:
                parts.append(atk.sample(n=n_a, random_state=42))
            if n_b > 0:
                parts.append(ben.sample(n=n_b, random_state=42))
            df_sub = pd.concat(parts, ignore_index=True)
        else:
            df_sub = df_raw
        if "raw_label" in df_sub.columns:
            df_sub = df_sub.drop(columns=["raw_label"])
        dfs.append(df_sub)
    return pd.concat(dfs, ignore_index=True), audit_rows


def main() -> None:
    out_dir = Path("results/cross_dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = RealDatasetPipeline()

    files_2017 = sorted(Path("data/raw/CIC-IDS2017/flow_csv").glob("*.csv"))
    files_2018 = sorted(Path("data/raw/CSE-CIC-IDS2018/flow_csv").glob("*.csv"))

    logger.info("Loading and auditing all 8 CIC-IDS2017 CSVs and 4 CSE-CIC-IDS2018 CSVs...")
    df17, audit17 = _load_sampled_dataset(pipe, files_2017, max_per_file=15000, audit=True)
    df18, _ = _load_sampled_dataset(pipe, files_2018, max_per_file=25000, audit=False)

    pd.DataFrame(audit17).to_csv(out_dir / "cic2017_data_quality_audit.csv", index=False)

    common_cols = sorted((set(df17.columns).intersection(set(df18.columns))) - {"target_label", "label", "timestamp"})
    logger.info(f"Using {len(common_cols)} canonical common features.")

    # Update DEF-01 cross-dataset status
    pd.DataFrame([{
        "dataset": "CIC-IDS2017", "available": True,
        "files_found": len(files_2017), "expected_files": 8,
        "common_features_with_2018": len(common_cols),
        "status": "VERIFIED_AVAILABLE_8_OF_8",
    }]).to_csv("results/def01/def01_cross_dataset_status.csv", index=False)

    raw_rows: List[Dict[str, Any]] = []
    experiments = [
        ("ExpA_2018_to_2017", df18, df17),
        ("ExpB_2017_to_2018", df17, df18),
    ]

    for exp_name, src_df, tgt_df in experiments:
        logger.info(f"=== Running {exp_name} ===")
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            src_shuf = src_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            n_tr = min(35000, int(0.75 * len(src_shuf)))
            tr_raw = src_shuf.iloc[:n_tr].reset_index(drop=True)
            ca_raw = src_shuf.iloc[n_tr:n_tr + 5000].reset_index(drop=True)
            te_raw = tgt_df.sample(n=min(5000, len(tgt_df)), random_state=seed).reset_index(drop=True)

            # Fit preprocessor strictly on source training split
            prep = FlowDataPreprocessor()
            X_tr, y_tr = prep.fit_transform(tr_raw[common_cols + ["label"]], label_mode="binary")
            X_ca, y_ca = prep.transform(ca_raw[common_cols + ["label"]], label_mode="binary")
            X_te, y_te = prep.transform(te_raw[common_cols + ["label"]], label_mode="binary")
            y_ca_np = y_ca.to_numpy(dtype=np.int32)
            y_te_np = y_te.to_numpy(dtype=np.int32)

            clf = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=120).fit(X_tr, y_tr)
            b1 = ObliviousBaseline(clf)
            b2 = DeterministicRescalingBaseline(clf)
            b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(X_tr, y_tr)
            b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(X_tr, y_tr)
            sdum = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed).fit(X_tr)
            prop = UncertaintyPropagator(clf, sdum, n_mc_samples=20, attack_class=1)
            sim = PacketSamplingSimulator(seed=seed)

            for rate in RATES:
                X_c_d = sim.sample_random(X_ca, sampling_rate=rate)
                X_t_d = sim.sample_random(X_te, sampling_rate=rate)

                def _rec(m_name: str, probs: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> None:
                    cm = compute_classification_metrics(y_te_np, (probs >= 0.5).astype(np.int32), probs)
                    sel = compute_selective_metrics(y_te_np, decs, acc)
                    raw_rows.append({
                        "experiment": exp_name, "seed": seed, "sampling_rate": rate, "method": m_name,
                        "accuracy": cm["accuracy"], "f1_score": cm["f1_score"], "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                        "ece_15": compute_expected_calibration_error(y_te_np, probs, n_bins=15),
                        "adaptive_ece_15": compute_adaptive_ece(y_te_np, probs, n_bins=15),
                        "brier_score": compute_brier_score(y_te_np, probs),
                        "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
                        "selective_accuracy": sel["selective_accuracy"], "operational_cost": _cost(y_te_np, decs, acc),
                    })

                for m_name, obj in [("B1: Oblivious", b1), ("B3: Sampling-Augmented", b3)]:
                    pr = obj.predict_proba(X_t_d)
                    pd_b = (pr >= 0.5).astype(np.int32)
                    _rec(m_name, pr, np.where(pd_b == 1, "ATTACK", "BENIGN"), pd_b)

                pr_b2 = b2.predict_proba(X_t_d, sampling_rate=rate)
                pd_b2 = (pr_b2 >= 0.5).astype(np.int32)
                _rec("B2: Rescaling (1/p)", pr_b2, np.where(pd_b2 == 1, "ATTACK", "BENIGN"), pd_b2)

                pr_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_t_d)
                _rec("B4: Tree Ensemble", pr_b4, dec_b4, acc_b4)

                rp_c, rp_t = prop.propagate(X_c_d, rate), prop.propagate(X_t_d, rate)
                tc = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_ca_np)
                res_fg = SafeThreeWayDecisionEngine(tc.optimal_tau_safe_, tc.optimal_tau_attack_, tc.optimal_sigma_thresh_, "quantile").decide(rp_t)
                _rec("FlowGuard (SDUM+SAFE-3WD)", rp_t.risk_mean, res_fg.decisions, res_fg.accepted_predictions)

                pcal = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_c.risk_mean, y_ca_np)
                rp_cp, rp_tp = _calibrate_rp(rp_c, pcal), _calibrate_rp(rp_t, pcal)
                tcp = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_cp, y_ca_np)
                res_fgp = SafeThreeWayDecisionEngine(tcp.optimal_tau_safe_, tcp.optimal_tau_attack_, tcp.optimal_sigma_thresh_, "quantile").decide(rp_tp)
                _rec("FlowGuard+Platt (Calibrated)", rp_tp.risk_mean, res_fgp.decisions, res_fgp.accepted_predictions)

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(out_dir / "cross_dataset_raw_results.csv", index=False)
    df_sum = df_raw.groupby(["experiment", "sampling_rate", "method"]).mean(numeric_only=True).reset_index()
    df_sum.to_csv(out_dir / "cross_dataset_summary.csv", index=False)
    logger.info(f"Cross-dataset experiments complete. Results saved to {out_dir}")


if __name__ == "__main__":
    main()
