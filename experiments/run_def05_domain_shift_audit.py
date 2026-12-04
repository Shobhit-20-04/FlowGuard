"""
DEF-05: Domain-Shift-Aware Calibration, Prevalence Robustness & Unknown-Attack Audit
====================================================================================

Executes Phases 1-11:
1. Reproduces & diagnoses DEF-04 01-03-2018 Platt failure.
2. Evaluates UnsupervisedShiftDetector (label-free detection vs false alarms).
3. Compares Uncalibrated, Platt, Isotonic, Temperature, Beta, and Prior-Adjusted
   calibration (ECE, Adaptive ECE, Brier, Log Loss, Slope, Intercept).
4. Evaluates Prevalence Shift (1%..50%) & Combined Feature+Prevalence Shift.
5. Runs Leave-One-Attack-Category-Out unseen-attack experiments.
6. Evaluates DomainShiftAwareSafe3WD vs Original SAFE-3WD vs B1-B4 across
   Cap<=10%, 25%, 50%, and Unconstrained on cross-dataset & cross-day splits.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import cliffs_delta, compute_bootstrap_ci, paired_wilcoxon_test
from experiments.run_def04_cross_dataset_validation import LEAKAGE_EXCLUDE_COLS, _load_capture_files
from flowguard.data.preprocessor import FlowDataPreprocessor
from flowguard.data.real_datasets import RealDatasetPipeline
from flowguard.decision.calibrator import CapacityConstrainedThresholdCalibrator, CostSensitiveThresholdCalibrator
from flowguard.decision.domain_shift_safe_3wd import DomainShiftAwareCalibrator
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_brier_score,
    compute_calibration_slope_intercept,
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
from flowguard.uncertainty.shift_detector import UnsupervisedShiftDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEEDS = [101, 202, 303]


def _cost(y: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> float:
    is_inv = (decs == "INVESTIGATE") | (decs == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


def _calibrate_rp(rp: RiskProfile, cal: PrevalenceAwareProbabilityCalibrator, target_prev: float = None) -> RiskProfile:
    n, s = rp.raw_risk_matrix.shape
    mat = cal.transform(rp.raw_risk_matrix.ravel(), target_prevalence=target_prev).reshape(n, s)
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


def _cal_metrics(y: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    si = compute_calibration_slope_intercept(y, probs)
    return {
        "ece_15": compute_expected_calibration_error(y, probs, n_bins=15),
        "adaptive_ece_15": compute_adaptive_ece(y, probs, n_bins=15),
        "brier_score": compute_brier_score(y, probs),
        "log_loss": compute_log_loss(y, probs),
        **si,
    }


def main() -> None:
    out_dir = Path("results/def05")
    for sub in ["shift_diagnostics", "prevalence_shift", "calibration", "unknown_attacks", "selective_decisions", "cross_dataset", "ablations", "statistics"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    pipe = RealDatasetPipeline()
    logger.info("Loading CIC-IDS2017 and CSE-CIC-IDS2018...")
    caps17, _ = _load_capture_files(pipe, "data/raw/CIC-IDS2017/flow_csv/*.csv", "CIC-IDS2017", max_per_file=6000)
    caps18, _ = _load_capture_files(pipe, "data/raw/CSE-CIC-IDS2018/flow_csv/*.csv", "CSE-CIC-IDS2018", max_per_file=12000)

    df17 = pd.concat(caps17.values(), ignore_index=True)
    df18 = pd.concat(caps18.values(), ignore_index=True)
    common = sorted((set(df17.columns).intersection(set(df18.columns))) - {"label", "raw_label", "timestamp", "capture_group"})
    leak_ctrl_cols = [c for c in common if c not in LEAKAGE_EXCLUDE_COLS]

    # Capture-disjoint splits
    tr18_raw = pd.concat([caps18[k] for k in sorted(caps18)[:-1]], ignore_index=True)
    ca18_raw = caps18[sorted(caps18)[-1]].reset_index(drop=True)  # 01-03-2018 Infiltration
    cal17_names = {"Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"}
    tr17_raw = pd.concat([v for k, v in caps17.items() if k not in cal17_names], ignore_index=True)
    ca17_raw = pd.concat([v for k, v in caps17.items() if k in cal17_names], ignore_index=True)

    # =========================================================================
    # PHASE 1: Reproduce & Diagnose DEF-04 01-03-2018 Platt Failure
    # =========================================================================
    prep_diag = FlowDataPreprocessor()
    X_tr18, y_tr18 = prep_diag.fit_transform(tr18_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    X_ca18, y_ca18 = prep_diag.transform(ca18_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    X_te17, y_te17 = prep_diag.transform(df17[leak_ctrl_cols + ["label"]], label_mode="binary")
    y_ca18_np, y_te17_np = y_ca18.to_numpy(np.int32), y_te17.to_numpy(np.int32)

    clf_d = BaseIntrusionClassifier("lightgbm", random_state=101, n_estimators=120).fit(X_tr18, y_tr18)
    sdum_d = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=101).fit(X_tr18)
    prop_d = UncertaintyPropagator(clf_d, sdum_d, n_mc_samples=20)
    sim_d = PacketSamplingSimulator(seed=101)
    rp_c18 = prop_d.propagate(sim_d.sample_random(X_ca18, 0.05), 0.05)
    rp_t17 = prop_d.propagate(sim_d.sample_random(X_te17, 0.05), 0.05)

    diag_rows = []
    for m_cal in ["uncalibrated", "platt", "isotonic", "temperature", "beta"]:
        cal_o = PrevalenceAwareProbabilityCalibrator(m_cal).fit(rp_c18.risk_mean, y_ca18_np)
        p_t = cal_o.transform(rp_t17.risk_mean)
        cm = compute_classification_metrics(y_te17_np, (p_t >= 0.5).astype(np.int32), p_t)
        diag_rows.append({
            "cal_capture": "01-03-2018_Infiltration", "target": "CIC-IDS2017", "rate": 0.05,
            "method": m_cal, "cal_prev": float(np.mean(y_ca18_np)), "test_prev": float(np.mean(y_te17_np)),
            "raw_cal_benign_mean": float(np.mean(rp_c18.risk_mean[y_ca18_np == 0])),
            "raw_cal_attack_mean": float(np.mean(rp_c18.risk_mean[y_ca18_np == 1])),
            "test_p50": float(np.median(p_t)), "test_p99": float(np.percentile(p_t, 99)),
            "f1_at_0.5": cm["f1_score"], "pr_auc": cm["pr_auc"],
            **_cal_metrics(y_te17_np, p_t),
        })
    pd.DataFrame(diag_rows).to_csv(out_dir / "calibration" / "def04_failure_diagnosis_and_methods.csv", index=False)

    # =========================================================================
    # PHASE 2 & 5: Label-Free Shift Detection Evaluation
    # =========================================================================
    shift_det = UnsupervisedShiftDetector(reference_quantile=0.95, random_state=42).fit(X_tr18, rp_c18.risk_std)
    shift_rows = []
    te17_ben = X_te17[y_te17_np == 0]
    te17_atk = X_te17[y_te17_np == 1]
    for name, X_sub, has_shift in [
        ("Source_Cal_01-03_All", X_ca18, False),
        ("Target_2017_BenignOnly", te17_ben, True),
        ("Target_2017_AttackOnly", te17_atk, True),
        ("Target_2017_All", X_te17, True),
    ]:
        d = shift_det.diagnose_batch(X_sub)
        d["split"] = name
        d["expected_shift"] = has_shift
        shift_rows.append(d)
    pd.DataFrame(shift_rows).to_csv(out_dir / "shift_diagnostics" / "shift_diagnostics_summary.csv", index=False)

    # =========================================================================
    # PHASE 4: Prevalence Shift Stress Test (1%..50% under 2018->2017 shift)
    # =========================================================================
    prev_rows = []
    rng_p = np.random.default_rng(42)
    pos_idx, neg_idx = np.where(y_te17_np == 1)[0], np.where(y_te17_np == 0)[0]
    platt_c = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_c18.risk_mean, y_ca18_np)
    beta_c = PrevalenceAwareProbabilityCalibrator("beta").fit(rp_c18.risk_mean, y_ca18_np)
    iso_c = PrevalenceAwareProbabilityCalibrator("isotonic").fit(rp_c18.risk_mean, y_ca18_np)
    for tgt_prev in [0.01, 0.05, 0.10, 0.25, 0.50]:
        n_pos = int(round(3000 * tgt_prev))
        n_neg = 3000 - n_pos
        idx = np.concatenate([rng_p.choice(pos_idx, n_pos, replace=n_pos > len(pos_idx)), rng_p.choice(neg_idx, n_neg, replace=n_neg > len(neg_idx))])
        y_s = y_te17_np[idx]
        p_raw_s = rp_t17.risk_mean[idx]
        for m_n, pr_s in [
            ("uncalibrated", p_raw_s),
            ("platt", platt_c.transform(p_raw_s)),
            ("beta", beta_c.transform(p_raw_s)),
            ("isotonic", iso_c.transform(p_raw_s)),
            ("platt_prior_adjusted_oracle", platt_c.transform(p_raw_s, target_prevalence=tgt_prev)),
        ]:
            prev_rows.append({"target_prevalence": tgt_prev, "method": m_n, **_cal_metrics(y_s, pr_s)})
    pd.DataFrame(prev_rows).to_csv(out_dir / "prevalence_shift" / "prevalence_stress_results.csv", index=False)

    # =========================================================================
    # PHASE 6: Leave-One-Attack-Category-Out (Unseen Attack Handling)
    # =========================================================================
    loco_rows = []
    # 2018 families: DoS (16-02), DDoS (21-02), Infilteration (28-02 + 01-03)
    # Exclude held-out day(s) from BOTH train and cal!
    loco_specs = [
        ("HoldOut_DoS_16-02", ["Friday-16-02-2018_TrafficForML_CICFlowMeter.csv"], ["Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv", "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv"], ["Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"]),
        ("HoldOut_DDoS_21-02", ["Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv"], ["Friday-16-02-2018_TrafficForML_CICFlowMeter.csv", "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv"], ["Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"]),
    ]
    for tag, hold_f, tr_f, ca_f in loco_specs:
        tr_l = pd.concat([caps18[f] for f in tr_f], ignore_index=True)
        ca_l = pd.concat([caps18[f] for f in ca_f], ignore_index=True)
        te_l = pd.concat([caps18[f] for f in hold_f], ignore_index=True)
        p_l = FlowDataPreprocessor()
        X_trl, y_trl = p_l.fit_transform(tr_l[leak_ctrl_cols + ["label"]], label_mode="binary")
        X_cal, y_cal = p_l.transform(ca_l[leak_ctrl_cols + ["label"]], label_mode="binary")
        X_tel, y_tel = p_l.transform(te_l[leak_ctrl_cols + ["label"]], label_mode="binary")
        y_cal_np, y_tel_np = y_cal.to_numpy(np.int32), y_tel.to_numpy(np.int32)

        clf_l = BaseIntrusionClassifier("lightgbm", random_state=101, n_estimators=100).fit(X_trl, y_trl)
        sd_l = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=101).fit(X_trl)
        pr_l = UncertaintyPropagator(clf_l, sd_l, n_mc_samples=20)
        sim_l = PacketSamplingSimulator(seed=101)
        X_cal_d, X_tel_d = sim_l.sample_random(X_cal, 0.05), sim_l.sample_random(X_tel, 0.05)
        rp_cl, rp_tl = pr_l.propagate(X_cal_d, 0.05), pr_l.propagate(X_tel_d, 0.05)

        sdet_l = UnsupervisedShiftDetector(random_state=101).fit(X_trl, rp_cl.risk_std)
        s_cl = sdet_l.score_flows(X_cal_d, rp_cl.risk_std)
        s_tl = sdet_l.score_flows(X_tel_d, rp_tl.risk_std)

        # Original SAFE-3WD vs DomainShiftAwareSafe3WD
        tc_o = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_cl, y_cal_np)
        res_o = tc_o.create_calibrated_engine().decide(rp_tl)
        dsa_cal = DomainShiftAwareCalibrator(max_investigation_rate=0.50, grid_steps=12).fit(rp_cl, y_cal_np, s_cl)
        res_dsa = dsa_cal.create_engine().decide(rp_tl, s_tl)

        atk_m = y_tel_np == 1
        for m_n, res_obj in [("Original_SAFE3WD", res_o), ("DomainShiftAware_Cap50", res_dsa)]:
            sel = compute_selective_metrics(y_tel_np, res_obj.decisions, res_obj.accepted_predictions)
            loco_rows.append({
                "held_out_category": tag, "method": m_n,
                "unseen_attack_inv_rate": float(np.mean(res_obj.numeric_decisions[atk_m] == 2)),
                "unseen_attack_false_accept_benign": float(np.mean(res_obj.numeric_decisions[atk_m] == 0)),
                "overall_inv_rate": sel["investigation_rate"], "selective_risk": sel["selective_risk"],
                "operational_cost": _cost(y_tel_np, res_obj.decisions, res_obj.accepted_predictions),
                "mean_shift_score_attack": float(np.mean(s_tl[atk_m])),
                "mean_shift_score_benign": float(np.mean(s_tl[~atk_m])),
            })
    pd.DataFrame(loco_rows).to_csv(out_dir / "unknown_attacks" / "leave_one_category_out.csv", index=False)

    # =========================================================================
    # PHASE 7, 8, 10: Cross-Dataset & Capacity-Constrained Domain-Shift-Aware SAFE-3WD
    # =========================================================================
    main_rows = []
    for exp_name, tr_r, ca_r, te_r in [
        ("ExpA_2017_to_2018", tr17_raw, ca17_raw, df18.sample(n=5000, random_state=42)),
        ("ExpB_2018_to_2017", tr18_raw, ca18_raw, df17.sample(n=5000, random_state=42)),
    ]:
        p_e = FlowDataPreprocessor()
        X_tr_e, y_tr_e = p_e.fit_transform(tr_r[leak_ctrl_cols + ["label"]], label_mode="binary")
        X_ca_e, y_ca_e = p_e.transform(ca_r[leak_ctrl_cols + ["label"]], label_mode="binary")
        X_te_e, y_te_e = p_e.transform(te_r[leak_ctrl_cols + ["label"]], label_mode="binary")
        y_ca_np, y_te_np = y_ca_e.to_numpy(np.int32), y_te_e.to_numpy(np.int32)

        for seed in SEEDS:
            clf_e = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=100).fit(X_tr_e, y_tr_e)
            b1 = ObliviousBaseline(clf_e)
            b2 = DeterministicRescalingBaseline(clf_e)
            b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(X_tr_e, y_tr_e)
            b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(X_tr_e, y_tr_e)
            sd_e = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed).fit(X_tr_e)
            pr_e = UncertaintyPropagator(clf_e, sd_e, n_mc_samples=20)
            sim_e = PacketSamplingSimulator(seed=seed)

            for rate in [0.20, 0.05, 0.01]:
                Xc_d, Xt_d = sim_e.sample_random(X_ca_e, rate), sim_e.sample_random(X_te_e, rate)
                rp_c, rp_t = pr_e.propagate(Xc_d, rate), pr_e.propagate(Xt_d, rate)
                sdet = UnsupervisedShiftDetector(random_state=seed).fit(X_tr_e, rp_c.risk_std)
                s_c, s_t = sdet.score_flows(Xc_d, rp_c.risk_std), sdet.score_flows(Xt_d, rp_t.risk_std)

                def _rec_m(m_name: str, probs: np.ndarray, decs: np.ndarray, acc: np.ndarray, sat: bool = True) -> None:
                    cm = compute_classification_metrics(y_te_np, (probs >= 0.5).astype(np.int32), probs)
                    sel = compute_selective_metrics(y_te_np, decs, acc)
                    main_rows.append({
                        "experiment": exp_name, "seed": seed, "sampling_rate": rate, "method": m_name,
                        "f1_score": cm["f1_score"], "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                        "ece_15": compute_expected_calibration_error(y_te_np, probs, n_bins=15),
                        "brier_score": compute_brier_score(y_te_np, probs),
                        "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
                        "selective_risk": sel["selective_risk"], "operational_cost": _cost(y_te_np, decs, acc),
                        "constraint_satisfied": sat,
                    })

                for bn, bo in [("B1: Oblivious", b1), ("B3: Sampling-Augmented", b3)]:
                    p_b = bo.predict_proba(Xt_d)
                    pd_b = (p_b >= 0.5).astype(np.int32)
                    _rec_m(bn, p_b, np.where(pd_b == 1, "ATTACK", "BENIGN"), pd_b)
                p_b2 = b2.predict_proba(Xt_d, sampling_rate=rate)
                pd_b2 = (p_b2 >= 0.5).astype(np.int32)
                _rec_m("B2: Rescaling (1/p)", p_b2, np.where(pd_b2 == 1, "ATTACK", "BENIGN"), pd_b2)
                p_b4, _, db4, ab4 = b4.predict_with_uncertainty(Xt_d)
                _rec_m("B4: Tree Ensemble", p_b4, db4, ab4)

                # Original FlowGuard
                tc_0 = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_ca_np)
                r0 = tc_0.create_calibrated_engine().decide(rp_t)
                _rec_m("Original_FlowGuard", rp_t.risk_mean, r0.decisions, r0.accepted_predictions, tc_0.constraint_satisfied_)

                # Beta-Calibrated Prevalence-Aware + Capacity-Constrained & Domain-Shift-Aware
                bcal = PrevalenceAwareProbabilityCalibrator("beta").fit(rp_c.risk_mean, y_ca_np)
                rp_cb, rp_tb = _calibrate_rp(rp_c, bcal), _calibrate_rp(rp_t, bcal)
                for cap in [0.10, 0.25, 0.50]:
                    cc_b = CapacityConstrainedThresholdCalibrator(max_investigation_rate=cap, grid_steps=12).fit(rp_cb, y_ca_np)
                    rcb = cc_b.create_calibrated_engine().decide(rp_tb)
                    _rec_m(f"FlowGuard+Beta (Cap<={int(cap*100)}%)", rp_tb.risk_mean, rcb.decisions, rcb.accepted_predictions, cc_b.constraint_satisfied_)

                    dsa_c = DomainShiftAwareCalibrator(max_investigation_rate=cap, grid_steps=12).fit(rp_cb, y_ca_np, s_c)
                    rdsa = dsa_c.create_engine().decide(rp_tb, s_t)
                    _rec_m(f"DomainShiftAware (Cap<={int(cap*100)}%)", rp_tb.risk_mean, rdsa.decisions, rdsa.accepted_predictions, dsa_c.constraint_satisfied_)

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(out_dir / "cross_dataset" / "def05_cross_dataset_and_capacity.csv", index=False)
    df_main.groupby(["experiment", "sampling_rate", "method"]).mean(numeric_only=True).reset_index().to_csv(
        out_dir / "selective_decisions" / "domain_shift_safe3wd_summary.csv", index=False
    )

    # Plots
    prev_df = pd.read_csv(out_dir / "prevalence_shift" / "prevalence_stress_results.csv")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for m in ["uncalibrated", "platt", "beta", "isotonic", "platt_prior_adjusted_oracle"]:
        sub = prev_df[prev_df["method"] == m].sort_values("target_prevalence")
        ax.plot(sub["target_prevalence"], sub["ece_15"], marker="o", lw=1.6, label=m)
    ax.set_xlabel("Target Attack Prevalence")
    ax.set_ylabel("ECE (15 Bins)")
    ax.set_title("Cross-Dataset Calibration Under Prevalence Shift (2018 -> 2017, p=0.05)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_def05_calibration_methods.png", dpi=150)
    plt.close(fig)

    logger.info("DEF-05 domain-shift audit complete.")


if __name__ == "__main__":
    main()
