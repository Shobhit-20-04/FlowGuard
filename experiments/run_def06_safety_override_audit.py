"""
DEF-06: Safety-Override Architecture, Capacity-Constrained Selective Decisions,
Source-Only Novelty Audit, and Paired Statistical Validation.

Uses capture-disjoint splits from CIC-IDS2017 and CSE-CIC-IDS2018 with strict
LEAKAGE_EXCLUDE_COLS filtering and zero target-test label leakage.

Outputs under results/def06/:
  - capacity_scenarios/capacity_and_priority_comparison.csv
  - cost_sensitivity/cost_sensitivity_results.csv
  - novelty_audit/unseen_attack_novelty_audit.csv
  - sampling_mechanisms/sampling_mechanisms_comparison.csv
  - cross_dataset/def06_cross_dataset_per_seed.csv
  - cross_dataset/def06_paired_statistical_tests.csv
  - fig1_def06_capacity_override.png
  - def06_provenance_summary.json
"""

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.run_def04_cross_dataset_validation import LEAKAGE_EXCLUDE_COLS, _load_capture_files
from flowguard.data.preprocessor import FlowDataPreprocessor
from flowguard.data.real_datasets import RealDatasetPipeline
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.domain_shift_safe_3wd import DomainShiftAwareCalibrator
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.decision.safety_override_safe_3wd import (
    SafetyOverrideCalibrator,
    SafetyOverrideSafe3WD,
)
from flowguard.evaluation.metrics import compute_brier_score, compute_expected_calibration_error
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
from flowguard.uncertainty.shift_detector import (
    SourceOnlyNoveltyDetector,
    UnsupervisedShiftDetector,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DEF06_Audit")

OUT_DIR = ROOT / "results" / "def06"
SEEDS = [101, 202, 303]


def _apply_cal(rp: RiskProfile, cal_obj: PrevalenceAwareProbabilityCalibrator) -> RiskProfile:
    mat = np.column_stack(
        [cal_obj.transform(rp.raw_risk_matrix[:, s]) for s in range(rp.raw_risk_matrix.shape[1])]
    )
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


def _degrade(sim: PacketSamplingSimulator, X: pd.DataFrame, rate: float, mechanism: str = "random") -> pd.DataFrame:
    if mechanism in ("bernoulli", "random"):
        return sim.degrade(X, mechanism="random", sampling_rate=rate, drop_unobserved=False)
    if mechanism == "periodic":
        return sim.degrade(X, mechanism="periodic", sampling_interval=max(1, int(round(1.0 / rate))))
    if mechanism == "asymmetric":
        return sim.degrade(X, mechanism="asymmetric", forward_rate=rate, backward_rate=max(0.005, rate * 0.25))
    if mechanism == "gilbert_elliott":
        return sim.degrade(X, mechanism="gilbert_elliott", loss_rate=min(0.50, 1.0 - rate), burst_length=5.0)
    raise ValueError(f"Unknown mechanism {mechanism!r}")


def _fit_core_pipeline(
    tr_raw: pd.DataFrame,
    cal_raw: pd.DataFrame,
    leak_ctrl_cols: List[str],
    rate: float,
    seed: int,
    mechanism: str = "bernoulli",
) -> Dict[str, Any]:
    prep = FlowDataPreprocessor()
    X_tr, y_tr_s = prep.fit_transform(tr_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    X_cal_clean, y_cal_s = prep.transform(cal_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    y_tr = y_tr_s.to_numpy(dtype=np.int32)
    y_cal = y_cal_s.to_numpy(dtype=np.int32)

    sim = PacketSamplingSimulator(seed=seed)
    X_cal_deg = _degrade(sim, X_cal_clean, rate=rate, mechanism=mechanism)

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed)
    sdum.fit(X_tr)

    clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed)
    clf.fit(X_tr, y_tr)

    prop = UncertaintyPropagator(base_classifier=clf, sdum=sdum, n_mc_samples=20)
    rp_cal_raw = prop.propagate(X_cal_deg, sampling_rate=rate, random_state=seed)

    beta_cal = PrevalenceAwareProbabilityCalibrator(method="beta").fit(rp_cal_raw.risk_mean, y_cal)
    platt_cal = PrevalenceAwareProbabilityCalibrator(method="platt").fit(rp_cal_raw.risk_mean, y_cal)

    rp_cal_beta = _apply_cal(rp_cal_raw, beta_cal)
    rp_cal_platt = _apply_cal(rp_cal_raw, platt_cal)

    shift_det = UnsupervisedShiftDetector(random_state=seed).fit(X_cal_deg, rp_cal_beta.risk_std)
    s_cal = shift_det.score_flows(X_cal_deg, rp_cal_beta.risk_std)

    return {
        "prep": prep,
        "sim": sim,
        "sdum": sdum,
        "clf": clf,
        "prop": prop,
        "beta_cal": beta_cal,
        "platt_cal": platt_cal,
        "shift_det": shift_det,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_cal_clean": X_cal_clean,
        "X_cal_deg": X_cal_deg,
        "y_cal": y_cal,
        "rp_cal_raw": rp_cal_raw,
        "rp_cal_beta": rp_cal_beta,
        "rp_cal_platt": rp_cal_platt,
        "s_cal": s_cal,
    }


def _compute_paired_stats(df_seed: pd.DataFrame) -> pd.DataFrame:
    """Computes paired comparisons (DEF06 vs baselines) across matched seeds."""
    rows = []
    comparisons = [
        ("DEF06_SafetyOverride_Cap25", "Original_FlowGuard"),
        ("DEF06_SafetyOverride_Cap25", "DEF05_DomainShiftAware_Cap25"),
        ("DEF06_SafetyOverride_Cap25", "B1: Oblivious"),
        ("DEF06_SafetyOverride_Cap25", "B4: Tree Ensemble"),
    ]
    for (exp, rate), grp in df_seed.groupby(["experiment", "sampling_rate"]):
        for m_a, m_b in comparisons:
            ga = grp[grp["method"] == m_a].sort_values("seed")
            gb = grp[grp["method"] == m_b].sort_values("seed")
            if len(ga) != len(gb) or len(ga) < 2:
                continue
            for metric in ["operational_cost", "selective_risk", "attack_fn_rate"]:
                va = ga[metric].to_numpy(dtype=np.float64)
                vb = gb[metric].to_numpy(dtype=np.float64)
                diff = va - vb
                mean_d = float(np.mean(diff))
                std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
                se_d = std_d / np.sqrt(len(diff))
                ci_half = 1.96 * se_d
                cohen_d = float(mean_d / max(std_d, 1e-9))
                if np.allclose(diff, 0.0):
                    t_p, w_p = 1.0, 1.0
                else:
                    _, t_p = stats.ttest_rel(va, vb)
                    try:
                        _, w_p = stats.wilcoxon(va, vb)
                    except ValueError:
                        w_p = 1.0
                rows.append(
                    {
                        "experiment": exp,
                        "sampling_rate": rate,
                        "method_a": m_a,
                        "method_b": m_b,
                        "metric": metric,
                        "mean_a": float(np.mean(va)),
                        "mean_b": float(np.mean(vb)),
                        "mean_diff_a_minus_b": mean_d,
                        "std_diff": std_d,
                        "ci95_low": mean_d - ci_half,
                        "ci95_high": mean_d + ci_half,
                        "cohen_d": cohen_d,
                        "paired_t_pvalue": float(t_p),
                        "wilcoxon_pvalue": float(w_p),
                        "n_seeds": len(diff),
                    }
                )
    df_out = pd.DataFrame(rows)
    if len(df_out) > 0:
        df_out["holm_t_pvalue"] = 1.0
        for metric, idx in df_out.groupby("metric").groups.items():
            pvals = df_out.loc[idx, "paired_t_pvalue"].to_numpy()
            order = np.argsort(pvals)
            m = len(pvals)
            adj = np.empty(m, dtype=np.float64)
            running_max = 0.0
            for rank, pos in enumerate(order):
                val = min(1.0, pvals[pos] * (m - rank))
                running_max = max(running_max, val)
                adj[pos] = running_max
            df_out.loc[idx, "holm_t_pvalue"] = adj
    return df_out


def main() -> None:
    t0 = time.time()
    for sub in [
        "capacity_scenarios",
        "cost_sensitivity",
        "novelty_audit",
        "sampling_mechanisms",
        "cross_dataset",
    ]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    logger.info("Loading capture-disjoint CIC-IDS2017 and CSE-CIC-IDS2018...")
    ds_pipe = RealDatasetPipeline()
    caps17, _ = _load_capture_files(ds_pipe, "data/raw/CIC-IDS2017/flow_csv/*.csv", "CIC-IDS2017", max_per_file=6000)
    caps18, _ = _load_capture_files(ds_pipe, "data/raw/CSE-CIC-IDS2018/flow_csv/*.csv", "CSE-CIC-IDS2018", max_per_file=12000)

    df17 = pd.concat(caps17.values(), ignore_index=True)
    df18 = pd.concat(caps18.values(), ignore_index=True)
    common = sorted((set(df17.columns).intersection(set(df18.columns))) - {"label", "raw_label", "timestamp", "capture_group"})
    leak_ctrl_cols = [c for c in common if c not in LEAKAGE_EXCLUDE_COLS]

    # Capture-disjoint splits
    tr18_raw = pd.concat([caps18[k] for k in sorted(caps18)[:-1]], ignore_index=True)
    ca18_raw = caps18[sorted(caps18)[-1]].reset_index(drop=True)
    cal17_names = {
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    }
    tr17_raw = pd.concat([v for k, v in caps17.items() if k not in cal17_names], ignore_index=True)
    ca17_raw = pd.concat([v for k, v in caps17.items() if k in cal17_names], ignore_index=True)

    # 1. Capacity Scenarios & Priority Strategies (ExpA 2017->2018 and ExpB 2018->2017 at p=0.05)
    logger.info("Running Phase 2.2 & 2.3: Capacity scenarios & priority strategies...")
    cap_rows = []
    cost_rows = []
    capacities = [
        ("Unconstrained", 1.00),
        ("Cap_50%", 0.50),
        ("Cap_25%", 0.25),
        ("Cap_10%", 0.10),
        ("Severe_Overload_2%", 0.02),
        ("Zero_Capacity", 0.00),
    ]
    strategies = ["safety_hierarchy", "risk_mean", "uncertainty_first", "expected_fn_cost", "fifo"]

    for exp_name, tr_raw, cal_raw, tgt_raw in [
        ("ExpA_2017_to_2018", tr17_raw, ca17_raw, df18),
        ("ExpB_2018_to_2017", tr18_raw, ca18_raw, df17),
    ]:
        pipe = _fit_core_pipeline(tr_raw, cal_raw, leak_ctrl_cols, rate=0.05, seed=202)
        te_sub = tgt_raw.sample(n=min(5000, len(tgt_raw)), random_state=202).reset_index(drop=True)
        X_te_clean, y_te_s = pipe["prep"].transform(te_sub[leak_ctrl_cols + ["label"]], label_mode="binary")
        y_te = y_te_s.to_numpy(dtype=np.int32)
        X_te_deg = _degrade(pipe["sim"], X_te_clean, rate=0.05, mechanism="bernoulli")
        rp_te_raw = pipe["prop"].propagate(X_te_deg, sampling_rate=0.05, random_state=202)
        rp_te_beta = _apply_cal(rp_te_raw, pipe["beta_cal"])
        s_te = pipe["shift_det"].score_flows(X_te_deg, rp_te_beta.risk_std)

        cal_stage_a = SafetyOverrideCalibrator(
            capacity_budget=1.0, grid_steps=5, random_state=202
        ).fit(pipe["rp_cal_beta"], pipe["y_cal"], pipe["s_cal"])
        ts, ta, vt, k_s, s_th, pen = cal_stage_a.optimal_params_

        for cap_label, cap_val in capacities:
            for strat in strategies:
                eng = SafetyOverrideSafe3WD(
                    tau_safe=ts,
                    tau_attack=ta,
                    max_acceptable_variance=vt,
                    k_sigma=k_s,
                    shift_threshold=s_th,
                    shift_penalty_weight=pen,
                    capacity_budget=cap_val,
                    priority_strategy=strat,
                )
                res = eng.decide(rp_te_beta, shift_scores=s_te)
                m = eng.evaluate_decisions(res, y_te)
                m["experiment"] = exp_name
                m["capacity_scenario"] = cap_label
                m["priority_strategy"] = strat
                cap_rows.append(m)

        # Cost sensitivity at Cap_25%
        cost_regimes = [
            ("Balanced", 10.0, 1.0, 0.15, 2.0),
            ("High_FN_Penalty", 25.0, 1.0, 0.15, 5.0),
            ("Tight_Budget", 10.0, 2.0, 0.50, 2.0),
        ]
        for reg_name, c_fn, c_fp, c_inv, c_ov in cost_regimes:
            eng = SafetyOverrideSafe3WD(
                tau_safe=ts,
                tau_attack=ta,
                max_acceptable_variance=vt,
                k_sigma=k_s,
                shift_threshold=s_th,
                shift_penalty_weight=pen,
                capacity_budget=0.25,
                priority_strategy="safety_hierarchy",
            )
            res = eng.decide(rp_te_beta, shift_scores=s_te)
            m = eng.evaluate_decisions(res, y_te, cost_fn=c_fn, cost_fp=c_fp, cost_inv=c_inv, cost_ov=c_ov)
            m["experiment"] = exp_name
            m["cost_regime"] = reg_name
            m["method"] = "DEF06_SafetyOverride_Cap25"
            cost_rows.append(m)

            d5_cal = DomainShiftAwareCalibrator(
                max_investigation_rate=0.25, cost_fn=c_fn, cost_fp=c_fp, cost_inv=c_inv, grid_steps=8
            ).fit(pipe["rp_cal_beta"], pipe["y_cal"], pipe["s_cal"])
            d5_res = d5_cal.create_engine().decide(rp_te_beta, shift_scores=s_te)
            d5_inv = d5_res.numeric_decisions == 2
            d5_ben = d5_res.numeric_decisions == 0
            d5_atk = d5_res.numeric_decisions == 1
            d5_fn = int(np.sum((y_te == 1) & d5_ben))
            d5_fp = int(np.sum((y_te == 0) & d5_atk))
            n_te = len(y_te)
            d5_acc = int(np.sum(d5_res.accepted_predictions != -1))
            cost_rows.append(
                {
                    "experiment": exp_name,
                    "cost_regime": reg_name,
                    "method": "DEF05_DomainShiftAware_Cap25",
                    "requested_investigation_rate": float(np.mean(d5_inv)),
                    "available_capacity": 0.25,
                    "actual_investigation_rate": float(np.mean(d5_inv)),
                    "overflow_rate": 0.0,
                    "attack_fn_rate": float(d5_fn / max(1, int(np.sum(y_te == 1)))),
                    "false_positive_rate": float(d5_fp / max(1, int(np.sum(y_te == 0)))),
                    "accepted_coverage": float(d5_acc / n_te),
                    "selective_risk": float((d5_fn + d5_fp) / max(1, d5_acc)),
                    "operational_cost": float((c_fn * d5_fn + c_fp * d5_fp + c_inv * int(np.sum(d5_inv))) / n_te),
                    "high_risk_attack_retention": float(
                        np.sum((y_te == 1) & d5_inv) / max(1, int(np.sum((y_te == 1) & d5_inv)))
                    ),
                    "constraint_satisfied": bool(np.mean(d5_inv) <= 0.25 + 1e-9),
                    "benign_count": int(np.sum(d5_ben)),
                    "attack_count": int(np.sum(d5_atk)),
                    "investigate_count": int(np.sum(d5_inv)),
                    "overflow_count": 0,
                }
            )

    pd.DataFrame(cap_rows).to_csv(OUT_DIR / "capacity_scenarios" / "capacity_and_priority_comparison.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(OUT_DIR / "cost_sensitivity" / "cost_sensitivity_results.csv", index=False)

    # 2. Phase 3: Source-Only Novelty / OOD Audit for Unseen Attack Categories
    logger.info("Running Phase 3: Source-Only Novelty Audit on Leave-One-Category-Out...")
    novelty_rows = []
    dos_key = "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv"
    ddos_key = "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv"
    src18_raw = pd.concat([v for k, v in caps18.items() if k not in {dos_key, ddos_key}], ignore_index=True)
    prep18 = FlowDataPreprocessor()
    X_tr18, y_tr18_s = prep18.fit_transform(src18_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    y_tr18 = y_tr18_s.to_numpy(dtype=np.int32)
    X_tr18_ben = X_tr18.loc[y_tr18 == 0].reset_index(drop=True)

    det_global = UnsupervisedShiftDetector(random_state=42).fit(X_tr18)
    det_benign_l2 = SourceOnlyNoveltyDetector(method="benign_robust_l2", random_state=42).fit(X_tr18_ben)
    det_isof = SourceOnlyNoveltyDetector(method="isolation_forest", random_state=42).fit(X_tr18_ben)

    for tag, key in [("HoldOut_DoS_16-02", dos_key), ("HoldOut_DDoS_21-02", ddos_key)]:
        if key not in caps18:
            continue
        ho_raw = caps18[key]
        X_ho, y_ho_s = prep18.transform(ho_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
        y_ho = y_ho_s.to_numpy(dtype=np.int32)
        for mname, det in [
            ("global_robust_l2", det_global),
            ("benign_robust_l2", det_benign_l2),
            ("isolation_forest", det_isof),
        ]:
            scores = det.score_flows(X_ho)
            auroc = float(roc_auc_score(y_ho, scores)) if len(np.unique(y_ho)) == 2 else float("nan")
            novelty_rows.append(
                {
                    "held_out_category": tag,
                    "novelty_detector": mname,
                    "auroc_unseen_attack_vs_benign": auroc,
                    "mean_score_attack": float(np.mean(scores[y_ho == 1])),
                    "mean_score_benign": float(np.mean(scores[y_ho == 0])),
                    "top10pct_attack_capture": float(np.mean(scores[y_ho == 1] >= np.quantile(scores, 0.90))),
                }
            )
    pd.DataFrame(novelty_rows).to_csv(OUT_DIR / "novelty_audit" / "unseen_attack_novelty_audit.csv", index=False)

    # 3. Phase 4.2: Sampling Mechanisms on CIC-IDS2017 (capture-disjoint)
    logger.info("Running Phase 4.2: Sampling mechanisms comparison on CIC-IDS2017...")
    mech_rows = []
    # Use a distinct 2017 capture for test if available, else hold out cal17 vs tr17
    te17_keys = [k for k in sorted(caps17) if k not in cal17_names][-1:]
    tr17_m_keys = [k for k in sorted(caps17) if k not in cal17_names and k not in te17_keys]
    tr17_m_raw = pd.concat([caps17[k] for k in tr17_m_keys], ignore_index=True)
    te17_m_raw = pd.concat([caps17[k] for k in te17_keys], ignore_index=True)

    pipe17 = _fit_core_pipeline(tr17_m_raw, ca17_raw, leak_ctrl_cols, rate=0.05, seed=101, mechanism="bernoulli")
    cal_sa_17 = SafetyOverrideCalibrator(capacity_budget=0.25, grid_steps=5, random_state=101).fit(
        pipe17["rp_cal_beta"], pipe17["y_cal"], pipe17["s_cal"]
    )
    eng_17 = cal_sa_17.create_engine()
    X_te17_clean, y_te17_s = pipe17["prep"].transform(te17_m_raw[leak_ctrl_cols + ["label"]], label_mode="binary")
    y_te17 = y_te17_s.to_numpy(dtype=np.int32)

    for mech in ["bernoulli", "periodic", "asymmetric", "gilbert_elliott"]:
        X_te_m = _degrade(pipe17["sim"], X_te17_clean, rate=0.05, mechanism=mech)
        rp_m = _apply_cal(
            pipe17["prop"].propagate(X_te_m, sampling_rate=0.05, random_state=101),
            pipe17["beta_cal"],
        )
        s_m = pipe17["shift_det"].score_flows(X_te_m, rp_m.risk_std)
        res_m = eng_17.decide(rp_m, shift_scores=s_m)
        ev_m = eng_17.evaluate_decisions(res_m, y_te17)
        ev_m["sampling_mechanism"] = mech
        ev_m["sampling_rate"] = 0.05
        ev_m["ece_15"] = compute_expected_calibration_error(y_te17, rp_m.risk_mean, n_bins=15)
        ev_m["brier_score"] = compute_brier_score(y_te17, rp_m.risk_mean)
        mech_rows.append(ev_m)
    pd.DataFrame(mech_rows).to_csv(OUT_DIR / "sampling_mechanisms" / "sampling_mechanisms_comparison.csv", index=False)

    # 4. Phase 4.1 & 4.4: 8-Method Cross-Dataset Comparison across 3 Matched Seeds
    logger.info("Running Phase 4.1 & 4.4: 8-method cross-dataset comparison (3 seeds x 3 rates)...")
    seed_rows = []
    for exp_name, tr_raw, cal_raw, tgt_raw in [
        ("ExpA_2017_to_2018", tr17_raw, ca17_raw, df18),
        ("ExpB_2018_to_2017", tr18_raw, ca18_raw, df17),
    ]:
        for seed in SEEDS:
            te_sub = tgt_raw.sample(n=min(4000, len(tgt_raw)), random_state=seed).reset_index(drop=True)
            for rate in [0.01, 0.05, 0.20]:
                pipe = _fit_core_pipeline(tr_raw, cal_raw, leak_ctrl_cols, rate=rate, seed=seed)
                X_te_clean, y_te_s = pipe["prep"].transform(te_sub[leak_ctrl_cols + ["label"]], label_mode="binary")
                y_te = y_te_s.to_numpy(dtype=np.int32)
                X_te_deg = _degrade(pipe["sim"], X_te_clean, rate=rate, mechanism="bernoulli")
                rp_te_raw = pipe["prop"].propagate(X_te_deg, sampling_rate=rate, random_state=seed)
                rp_te_beta = _apply_cal(rp_te_raw, pipe["beta_cal"])
                rp_te_platt = _apply_cal(rp_te_raw, pipe["platt_cal"])
                s_te = pipe["shift_det"].score_flows(X_te_deg, rp_te_beta.risk_std)

                b1 = ObliviousBaseline(pipe["clf"])
                b2 = DeterministicRescalingBaseline(pipe["clf"])
                y_tr_series = pd.Series(pipe["y_tr"])
                b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(pipe["X_tr"], y_tr_series)
                b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(pipe["X_tr"], y_tr_series)

                for b_name, probs_b in [
                    ("B1: Oblivious", b1.predict_proba(X_te_deg)),
                    ("B2: Rescaling (1/p)", b2.predict_proba(X_te_deg, sampling_rate=rate)),
                    ("B3: Sampling-Augmented", b3.predict_proba(X_te_deg)),
                    ("B4: Tree Ensemble", b4.predict_with_uncertainty(X_te_deg)[0]),
                ]:
                    preds_b = (probs_b >= 0.5).astype(np.int32)
                    fn = int(np.sum((y_te == 1) & (preds_b == 0)))
                    fp = int(np.sum((y_te == 0) & (preds_b == 1)))
                    n_te = len(y_te)
                    seed_rows.append(
                        {
                            "experiment": exp_name,
                            "seed": seed,
                            "sampling_rate": rate,
                            "method": b_name,
                            "accepted_coverage": 1.0,
                            "actual_investigation_rate": 0.0,
                            "overflow_rate": 0.0,
                            "attack_fn_rate": float(fn / max(1, int(np.sum(y_te == 1)))),
                            "false_positive_rate": float(fp / max(1, int(np.sum(y_te == 0)))),
                            "selective_risk": float((fn + fp) / n_te),
                            "operational_cost": float((10.0 * fn + 1.0 * fp) / n_te),
                            "ece_15": compute_expected_calibration_error(y_te, probs_b, n_bins=15),
                            "brier_score": compute_brier_score(y_te, probs_b),
                            "constraint_satisfied": True,
                        }
                    )

                for m_name, rp_use in [("Original_SAFE3WD", rp_te_raw), ("Original_FlowGuard", rp_te_platt)]:
                    rp_cal_use = pipe["rp_cal_raw"] if m_name == "Original_SAFE3WD" else pipe["rp_cal_platt"]
                    cal_s3 = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=10).fit(rp_cal_use, pipe["y_cal"])
                    res_s3 = cal_s3.create_calibrated_engine().decide(rp_use)
                    is_ben = res_s3.numeric_decisions == 0
                    is_atk = res_s3.numeric_decisions == 1
                    is_inv = res_s3.numeric_decisions == 2
                    fn = int(np.sum((y_te == 1) & is_ben))
                    fp = int(np.sum((y_te == 0) & is_atk))
                    n_acc = int(np.sum(res_s3.accepted_predictions != -1))
                    n_te = len(y_te)
                    seed_rows.append(
                        {
                            "experiment": exp_name,
                            "seed": seed,
                            "sampling_rate": rate,
                            "method": m_name,
                            "accepted_coverage": float(n_acc / n_te),
                            "actual_investigation_rate": float(np.mean(is_inv)),
                            "overflow_rate": 0.0,
                            "attack_fn_rate": float(fn / max(1, int(np.sum(y_te == 1)))),
                            "false_positive_rate": float(fp / max(1, int(np.sum(y_te == 0)))),
                            "selective_risk": float((fn + fp) / max(1, n_acc)),
                            "operational_cost": float((10.0 * fn + 1.0 * fp + 0.15 * int(np.sum(is_inv))) / n_te),
                            "ece_15": compute_expected_calibration_error(y_te, rp_use.risk_mean, n_bins=15),
                            "brier_score": compute_brier_score(y_te, rp_use.risk_mean),
                            "constraint_satisfied": True,
                        }
                    )

                d5_cal = DomainShiftAwareCalibrator(max_investigation_rate=0.25, grid_steps=8).fit(
                    pipe["rp_cal_beta"], pipe["y_cal"], pipe["s_cal"]
                )
                d5_res = d5_cal.create_engine().decide(rp_te_beta, shift_scores=s_te)
                d5_ben = d5_res.numeric_decisions == 0
                d5_atk = d5_res.numeric_decisions == 1
                d5_inv = d5_res.numeric_decisions == 2
                fn = int(np.sum((y_te == 1) & d5_ben))
                fp = int(np.sum((y_te == 0) & d5_atk))
                n_acc = int(np.sum(d5_res.accepted_predictions != -1))
                n_te = len(y_te)
                seed_rows.append(
                    {
                        "experiment": exp_name,
                        "seed": seed,
                        "sampling_rate": rate,
                        "method": "DEF05_DomainShiftAware_Cap25",
                        "accepted_coverage": float(n_acc / n_te),
                        "actual_investigation_rate": float(np.mean(d5_inv)),
                        "overflow_rate": 0.0,
                        "attack_fn_rate": float(fn / max(1, int(np.sum(y_te == 1)))),
                        "false_positive_rate": float(fp / max(1, int(np.sum(y_te == 0)))),
                        "selective_risk": float((fn + fp) / max(1, n_acc)),
                        "operational_cost": float((10.0 * fn + 1.0 * fp + 0.15 * int(np.sum(d5_inv))) / n_te),
                        "ece_15": compute_expected_calibration_error(y_te, rp_te_beta.risk_mean, n_bins=15),
                        "brier_score": compute_brier_score(y_te, rp_te_beta.risk_mean),
                        "constraint_satisfied": bool(np.mean(d5_inv) <= 0.25 + 1e-9),
                    }
                )

                d6_cal = SafetyOverrideCalibrator(capacity_budget=0.25, grid_steps=5, random_state=seed).fit(
                    pipe["rp_cal_beta"], pipe["y_cal"], pipe["s_cal"]
                )
                d6_eng = d6_cal.create_engine()
                d6_res = d6_eng.decide(rp_te_beta, shift_scores=s_te)
                d6_ev = d6_eng.evaluate_decisions(d6_res, y_te)
                seed_rows.append(
                    {
                        "experiment": exp_name,
                        "seed": seed,
                        "sampling_rate": rate,
                        "method": "DEF06_SafetyOverride_Cap25",
                        "accepted_coverage": d6_ev["accepted_coverage"],
                        "actual_investigation_rate": d6_ev["actual_investigation_rate"],
                        "overflow_rate": d6_ev["overflow_rate"],
                        "attack_fn_rate": d6_ev["attack_fn_rate"],
                        "false_positive_rate": d6_ev["false_positive_rate"],
                        "selective_risk": d6_ev["selective_risk"],
                        "operational_cost": d6_ev["operational_cost"],
                        "ece_15": compute_expected_calibration_error(y_te, rp_te_beta.risk_mean, n_bins=15),
                        "brier_score": compute_brier_score(y_te, rp_te_beta.risk_mean),
                        "constraint_satisfied": d6_ev["constraint_satisfied"],
                    }
                )

    df_seed = pd.DataFrame(seed_rows)
    df_seed.to_csv(OUT_DIR / "cross_dataset" / "def06_cross_dataset_per_seed.csv", index=False)
    df_stats = _compute_paired_stats(df_seed)
    df_stats.to_csv(OUT_DIR / "cross_dataset" / "def06_paired_statistical_tests.csv", index=False)

    df_cap = pd.DataFrame(cap_rows)
    df_sub = df_cap[(df_cap["experiment"] == "ExpB_2018_to_2017") & (df_cap["priority_strategy"] == "safety_hierarchy")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(df_sub))
    ax[0].bar(x - 0.18, df_sub["actual_investigation_rate"], width=0.35, label="Actual Inv Rate")
    ax[0].bar(x + 0.18, df_sub["overflow_rate"], width=0.35, label="Explicit Overflow Rate")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(df_sub["capacity_scenario"], rotation=25, ha="right", fontsize=8)
    ax[0].set_ylabel("Flow Fraction")
    ax[0].set_title("DEF-06 Investigation vs Explicit Overflow (2018->2017)")
    ax[0].legend()

    ax[1].plot(x, df_sub["attack_fn_rate"], marker="o", label="Attack FN Rate")
    ax[1].plot(x, df_sub["selective_risk"], marker="s", label="Selective Risk")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(df_sub["capacity_scenario"], rotation=25, ha="right", fontsize=8)
    ax[1].set_ylabel("Rate")
    ax[1].set_title("Safety Preservation Across Capacity Tiers")
    ax[1].legend()
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_def06_capacity_override.png", dpi=150)
    plt.close(fig)

    elapsed = time.time() - t0
    prov = {
        "experiment": "DEF-06 Safety-Override & Capacity-Constrained Audit",
        "seeds": SEEDS,
        "sampling_rates": [0.01, 0.05, 0.20],
        "datasets": ["CIC-IDS2017 (capture-disjoint)", "CSE-CIC-IDS2018 (capture-disjoint)"],
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "elapsed_seconds": round(elapsed, 2),
    }
    with open(OUT_DIR / "def06_provenance_summary.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)

    logger.info(f"DEF-06 audit complete in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
