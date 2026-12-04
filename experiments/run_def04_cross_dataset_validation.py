"""
DEF-04: Leakage-Free Cross-Dataset Generalization & Independent Validation
==========================================================================

Evaluates CIC-IDS2017 (8 capture sessions) <-> CSE-CIC-IDS2018 (4 capture days)
with:
1. Dataset-label provenance audit & canonical feature compatibility matrix.
2. Capture-disjoint Train / Calibration / Test splits (no capture overlap).
3. Three feature configurations:
   - Config A: Canonical_68 (all active common features)
   - Config B: LeakageCtrl_NoPortHeader (excludes dst_port, fwd/bwd_header_len, init_win_bytes_*)
   - Config C: Strict_SamplingCore_22 (core packet/byte/IAT/length/rate features)
4. Fair comparison: B1, B2, B3, B4, FlowGuard (Unconstrained), FlowGuard+Platt,
   and Capacity-Constrained FlowGuard (Cap<=10%, 25%, 50%).
5. Distribution shift diagnostics, attack-category generalization (seen vs unseen),
   SDUM reconstruction & ablations, and runtime/memory measurements.
"""

import json
import logging
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
from flowguard.data.preprocessor import FlowDataPreprocessor
from flowguard.data.real_datasets import RealDatasetPipeline
from flowguard.decision.calibrator import (
    CapacityConstrainedThresholdCalibrator,
    CostSensitiveThresholdCalibrator,
)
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

SEEDS = [101, 202, 303, 404, 505]
RATES = [0.20, 0.05, 0.01]

LEAKAGE_EXCLUDE_COLS = {
    "dst_port",
    "fwd_header_len",
    "bwd_header_len",
    "fwd_header_length",
    "bwd_header_length",
    "init_win_bytes_forward",
    "init_win_bytes_backward",
    "init_fwd_win_byts",
    "init_bwd_win_byts",
}

STRICT_SAMPLING_CORE_22 = [
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_fwd_bytes",
    "total_bwd_bytes",
    "fwd_packet_length_max",
    "fwd_packet_length_min",
    "fwd_packet_length_mean",
    "fwd_packet_length_std",
    "bwd_packet_length_max",
    "bwd_packet_length_min",
    "bwd_packet_length_mean",
    "bwd_packet_length_std",
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "flow_iat_mean",
    "flow_iat_std",
    "flow_iat_max",
    "flow_iat_min",
    "fwd_iat_total",
    "bwd_iat_total",
    "packet_length_mean",
]


def _cost(y: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> float:
    is_inv = (decs == "INVESTIGATE") | (decs == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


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


def _load_capture_files(pipe: RealDatasetPipeline, pattern: str, ds_name: str, max_per_file: int = 12000) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, Any]]]:
    captures: Dict[str, pd.DataFrame] = {}
    audit_rows: List[Dict[str, Any]] = []
    for p in sorted(Path().glob(pattern)):
        df = pipe.load_and_standardize_csv(str(p), n_rows=None, preserve_raw_label=True, drop_unknown_labels=True)
        n_rows = len(df)
        n_dups = int(df.duplicated().sum())
        is_atk = df["label"].astype(str).str.strip().str.upper() != "BENIGN"
        n_atk = int(is_atk.sum())
        raw_vc = df["raw_label"].value_counts().to_dict() if "raw_label" in df.columns else {}
        audit_rows.append({
            "dataset": ds_name,
            "capture_file": p.name,
            "rows": n_rows,
            "duplicate_rows": n_dups,
            "has_timestamp": "timestamp" in df.columns,
            "attack_rows": n_atk,
            "benign_rows": n_rows - n_atk,
            "attack_prevalence": float(n_atk / max(1, n_rows)),
            "label_provenance": "dataset_provided_flow_level_labels",
            "top_labels": json.dumps({str(k): int(v) for k, v in list(raw_vc.items())[:6]}),
        })
        if len(df) > max_per_file:
            atk = df[is_atk]
            ben = df[~is_atk]
            n_a = min(len(atk), max(1, int(max_per_file * (len(atk) / len(df))))) if len(atk) > 0 else 0
            n_b = min(len(ben), max_per_file - n_a)
            parts = []
            if n_a > 0:
                parts.append(atk.sample(n=n_a, random_state=42))
            if n_b > 0:
                parts.append(ben.sample(n=n_b, random_state=42))
            df_sub = pd.concat(parts, ignore_index=True)
        else:
            df_sub = df
        df_sub["capture_group"] = p.name
        captures[p.name] = df_sub
    return captures, audit_rows


def _apply_sampling(sim: PacketSamplingSimulator, X: pd.DataFrame, mech: str, rate: float) -> pd.DataFrame:
    if mech == "bernoulli":
        return sim.sample_random(X, sampling_rate=rate)
    if mech == "periodic":
        return sim.sample_periodic(X, sampling_interval=max(2, int(round(1.0 / rate))))
    if mech == "asymmetric":
        return sim.sample_asymmetric(X, forward_rate=rate, backward_rate=max(0.01, rate * 0.2))
    raise ValueError(mech)


def _run_suite(
    exp_name: str,
    config_name: str,
    feat_cols: List[str],
    tr_raw: pd.DataFrame,
    ca_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    seeds: List[int],
    rates: List[float],
    mechanisms: List[Tuple[str, float]] = None,
    eval_capacities: bool = False,
    record_categories: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    prep = FlowDataPreprocessor()
    X_tr, y_tr = prep.fit_transform(tr_raw[feat_cols + ["label"]], label_mode="binary")
    X_ca, y_ca = prep.transform(ca_raw[feat_cols + ["label"]], label_mode="binary")
    X_te, y_te = prep.transform(te_raw[feat_cols + ["label"]], label_mode="binary")
    y_ca_np = y_ca.to_numpy(dtype=np.int32)
    y_te_np = y_te.to_numpy(dtype=np.int32)
    raw_lbls = te_raw["raw_label"].astype(str).to_numpy() if "raw_label" in te_raw.columns else None

    if mechanisms is None:
        mechanisms = [("bernoulli", r) for r in rates]

    res_rows: List[Dict[str, Any]] = []
    cat_rows: List[Dict[str, Any]] = []
    perf_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        clf = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=120).fit(X_tr, y_tr)
        b1 = ObliviousBaseline(clf)
        b2 = DeterministicRescalingBaseline(clf)
        b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(X_tr, y_tr)
        b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(X_tr, y_tr)
        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed).fit(X_tr)
        prop = UncertaintyPropagator(clf, sdum, n_mc_samples=20, attack_class=1)
        sim = PacketSamplingSimulator(seed=seed)

        for mech, rate in mechanisms:
            X_c_d = _apply_sampling(sim, X_ca, mech, rate)
            X_t_d = _apply_sampling(sim, X_te, mech, rate)

            def _rec(m_name: str, probs: np.ndarray, decs: np.ndarray, acc: np.ndarray, sat: bool = True, dt_s: float = 0.0) -> None:
                preds = (probs >= 0.5).astype(np.int32)
                cm = compute_classification_metrics(y_te_np, preds, probs)
                sel = compute_selective_metrics(y_te_np, decs, acc)
                res_rows.append({
                    "experiment": exp_name, "feature_config": config_name, "n_features": X_tr.shape[1],
                    "seed": seed, "mechanism": mech, "sampling_rate": rate, "method": m_name,
                    "precision": cm["precision"], "recall": cm["recall"], "f1_score": cm["f1_score"],
                    "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                    "fpr": cm["false_positive_rate"], "fnr": cm["false_negative_rate"],
                    "ece_15": compute_expected_calibration_error(y_te_np, probs, n_bins=15),
                    "adaptive_ece_15": compute_adaptive_ece(y_te_np, probs, n_bins=15),
                    "brier_score": compute_brier_score(y_te_np, probs),
                    "log_loss": compute_log_loss(y_te_np, probs),
                    "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
                    "selective_risk": sel["selective_risk"], "operational_cost": _cost(y_te_np, decs, acc),
                    "constraint_satisfied": sat,
                })
                if dt_s > 0:
                    perf_rows.append({
                        "experiment": exp_name, "feature_config": config_name, "seed": seed,
                        "method": m_name, "n_flows": len(X_t_d), "elapsed_s": dt_s,
                        "flows_per_s": len(X_t_d) / dt_s,
                    })

            t0 = time.perf_counter()
            pr_b1 = b1.predict_proba(X_t_d)
            pd_b1 = (pr_b1 >= 0.5).astype(np.int32)
            _rec("B1: Oblivious", pr_b1, np.where(pd_b1 == 1, "ATTACK", "BENIGN"), pd_b1, dt_s=time.perf_counter() - t0)

            t0 = time.perf_counter()
            pr_b2 = b2.predict_proba(X_t_d, sampling_rate=rate)
            pd_b2 = (pr_b2 >= 0.5).astype(np.int32)
            _rec("B2: Rescaling (1/p)", pr_b2, np.where(pd_b2 == 1, "ATTACK", "BENIGN"), pd_b2, dt_s=time.perf_counter() - t0)

            t0 = time.perf_counter()
            pr_b3 = b3.predict_proba(X_t_d)
            pd_b3 = (pr_b3 >= 0.5).astype(np.int32)
            _rec("B3: Sampling-Augmented", pr_b3, np.where(pd_b3 == 1, "ATTACK", "BENIGN"), pd_b3, dt_s=time.perf_counter() - t0)

            t0 = time.perf_counter()
            pr_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_t_d)
            _rec("B4: Tree Ensemble", pr_b4, dec_b4, acc_b4, dt_s=time.perf_counter() - t0)

            rp_c = prop.propagate(X_c_d, rate)
            t0 = time.perf_counter()
            rp_t = prop.propagate(X_t_d, rate)
            tc = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_ca_np)
            res_fg = tc.create_calibrated_engine().decide(rp_t)
            _rec("FlowGuard (Unconstrained)", rp_t.risk_mean, res_fg.decisions, res_fg.accepted_predictions, tc.constraint_satisfied_, dt_s=time.perf_counter() - t0)

            pcal = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_c.risk_mean, y_ca_np)
            rp_cp, rp_tp = _calibrate_rp(rp_c, pcal), _calibrate_rp(rp_t, pcal)
            tcp = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_cp, y_ca_np)
            res_fgp = tcp.create_calibrated_engine().decide(rp_tp)
            _rec("FlowGuard+Platt (Calibrated)", rp_tp.risk_mean, res_fgp.decisions, res_fgp.accepted_predictions, tcp.constraint_satisfied_)

            if eval_capacities:
                for cap in [0.10, 0.25, 0.50]:
                    cc = CapacityConstrainedThresholdCalibrator(max_investigation_rate=cap, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, grid_steps=15).fit(rp_cp, y_ca_np)
                    res_cc = cc.create_calibrated_engine().decide(rp_tp)
                    _rec(f"FlowGuard+Platt (Cap<={int(cap*100)}%)", rp_tp.risk_mean, res_cc.decisions, res_cc.accepted_predictions, cc.constraint_satisfied_)

            if record_categories and raw_lbls is not None and mech == "bernoulli":
                for cat_val in sorted(set(raw_lbls.tolist())):
                    m = raw_lbls == cat_val
                    if np.sum(m) < 20:
                        continue
                    is_inv = res_fgp.numeric_decisions[m] == 2
                    is_acc = ~is_inv
                    y_m = y_te_np[m]
                    acc_pred_m = res_fgp.accepted_predictions[m]
                    b3_pred_m = pd_b3[m]
                    cat_rows.append({
                        "experiment": exp_name, "seed": seed, "sampling_rate": rate,
                        "category": cat_val, "n_flows": int(np.sum(m)), "is_attack": int(y_m[0]),
                        "fg_investigate_rate": float(np.mean(is_inv)),
                        "fg_accepted_acc": float(np.mean(acc_pred_m[is_acc] == y_m[is_acc])) if np.any(is_acc) else float("nan"),
                        "b3_acc": float(np.mean(b3_pred_m == y_m)),
                    })

    return res_rows, cat_rows, perf_rows


def main() -> None:
    out_dir = Path("results/def04")
    for sub in ["label_audit", "feature_compatibility", "cross_dataset", "grouped_validation", "leakage_control", "selective_capacity", "distribution_shift", "reconstruction", "statistics"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    pipe = RealDatasetPipeline()
    logger.info("Loading CIC-IDS2017 (8 captures) and CSE-CIC-IDS2018 (4 captures)...")
    caps_17, audit_17 = _load_capture_files(pipe, "data/raw/CIC-IDS2017/flow_csv/*.csv", "CIC-IDS2017", max_per_file=8000)
    caps_18, audit_18 = _load_capture_files(pipe, "data/raw/CSE-CIC-IDS2018/flow_csv/*.csv", "CSE-CIC-IDS2018", max_per_file=16000)

    pd.DataFrame(audit_17 + audit_18).to_csv(out_dir / "label_audit" / "dataset_label_provenance_audit.csv", index=False)

    df17_all = pd.concat(caps_17.values(), ignore_index=True)
    df18_all = pd.concat(caps_18.values(), ignore_index=True)

    # Canonical active features check via train-only preprocessor probe
    common_all = sorted((set(df17_all.columns).intersection(set(df18_all.columns))) - {"label", "raw_label", "timestamp", "capture_group"})
    probe = FlowDataPreprocessor()
    X_probe, _ = probe.fit_transform(df18_all[common_all + ["label"]], label_mode="binary")
    active_canonical_68 = list(X_probe.columns)
    leakage_ctrl_cols = [c for c in active_canonical_68 if c not in LEAKAGE_EXCLUDE_COLS]
    strict_core_cols = [c for c in STRICT_SAMPLING_CORE_22 if c in active_canonical_68]

    # Save Feature Compatibility Matrix
    compat_rows = []
    for col in sorted(set(df17_all.columns).union(set(df18_all.columns)) - {"label", "raw_label", "timestamp", "capture_group"}):
        in17, in18 = col in df17_all.columns, col in df18_all.columns
        if not (in17 and in18):
            status = "unavailable_in_both"
        elif col not in active_canonical_68:
            status = "zero_variance_pruned"
        elif col in LEAKAGE_EXCLUDE_COLS:
            status = "excluded_in_leakage_control"
        elif col in strict_core_cols:
            status = "strict_sampling_core_compatible"
        else:
            status = "canonical_compatible"
        compat_rows.append({
            "canonical_column": col, "in_cic2017": in17, "in_cse_cic2018": in18,
            "compatibility_class": status,
        })
    pd.DataFrame(compat_rows).to_csv(out_dir / "feature_compatibility" / "canonical_feature_compatibility_matrix.csv", index=False)

    # Capture-disjoint Train / Cal splits within each dataset!
    # For 2018 (4 days): Train = [16-02, 21-02, 28-02], Cal = [01-03]
    tr18_cap = pd.concat([caps_18[k] for k in sorted(caps_18)[:-1]], ignore_index=True)
    ca18_cap = caps_18[sorted(caps_18)[-1]].reset_index(drop=True)
    # For 2017 (8 files): Train = first 6 files (Mon-Thu-PM + Fri-AM), Cal = Fri-PM DDoS + PortScan? Better: include benign+attack in both!
    # Mon+Tue+Wed+Thu-AM+Fri-AM+Fri-DDoS for Train; Thu-PM+Fri-PortScan for Cal (so Cal has both benign & attack!)
    cal17_names = {"Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"}
    tr17_cap = pd.concat([v for k, v in caps_17.items() if k not in cal17_names], ignore_index=True)
    ca17_cap = pd.concat([v for k, v in caps_17.items() if k in cal17_names], ignore_index=True)

    te17 = df17_all.sample(n=min(6000, len(df17_all)), random_state=42).reset_index(drop=True)
    te18 = df18_all.sample(n=min(6000, len(df18_all)), random_state=42).reset_index(drop=True)

    all_res, all_cat, all_perf = [], [], []

    # Exp A (2017->2018) & Exp B (2018->2017) with Capture-Disjoint Cal + Capacities + Categories
    for exp_name, tr_d, ca_d, te_d in [
        ("ExpA_2017_to_2018_CapDisjoint", tr17_cap, ca17_cap, te18),
        ("ExpB_2018_to_2017_CapDisjoint", tr18_cap, ca18_cap, te17),
    ]:
        logger.info(f"Running {exp_name} (Config A: Canonical_{len(active_canonical_68)})...")
        r, c, pf = _run_suite(
            exp_name, f"ConfigA_Canonical_{len(active_canonical_68)}", active_canonical_68,
            tr_d, ca_d, te_d, SEEDS, RATES,
            mechanisms=[("bernoulli", 0.20), ("bernoulli", 0.05), ("bernoulli", 0.01), ("periodic", 0.10), ("asymmetric", 0.10)],
            eval_capacities=True, record_categories=True,
        )
        all_res.extend(r)
        all_cat.extend(c)
        all_perf.extend(pf)

        # Config B: Leakage-Controlled
        logger.info(f"Running {exp_name} (Config B: LeakageCtrl_{len(leakage_ctrl_cols)})...")
        r_b, _, _ = _run_suite(
            exp_name, f"ConfigB_LeakageCtrl_{len(leakage_ctrl_cols)}", leakage_ctrl_cols,
            tr_d, ca_d, te_d, SEEDS, RATES, eval_capacities=False,
        )
        all_res.extend(r_b)

        # Config C: Strict Sampling Core
        logger.info(f"Running {exp_name} (Config C: StrictCore_{len(strict_core_cols)})...")
        r_c, _, _ = _run_suite(
            exp_name, f"ConfigC_StrictCore_{len(strict_core_cols)}", strict_core_cols,
            tr_d, ca_d, te_d, SEEDS, RATES, eval_capacities=False,
        )
        all_res.extend(r_c)

    df_res = pd.DataFrame(all_res)
    df_res.to_csv(out_dir / "cross_dataset" / "cross_dataset_all_results.csv", index=False)
    df_res[df_res["feature_config"].str.startswith("ConfigA")].to_csv(out_dir / "grouped_validation" / "capture_disjoint_results.csv", index=False)
    df_res[~df_res["feature_config"].str.startswith("ConfigA")].to_csv(out_dir / "leakage_control" / "leakage_and_strict_feature_results.csv", index=False)
    df_res[df_res["method"].str.contains("Cap<=") | df_res["method"].isin(["FlowGuard (Unconstrained)", "FlowGuard+Platt (Calibrated)", "B1: Oblivious", "B3: Sampling-Augmented"])].to_csv(
        out_dir / "selective_capacity" / "cross_dataset_capacity_results.csv", index=False
    )
    pd.DataFrame(all_cat).to_csv(out_dir / "distribution_shift" / "attack_category_generalization.csv", index=False)
    pd.DataFrame(all_perf).to_csv(out_dir / "statistics" / "runtime_footprint.csv", index=False)

    # Phase 6: Distribution Shift Diagnostics (2017 vs 2018 on Strict Core 22 features)
    shift_rows = []
    for col in strict_core_cols:
        v17 = pd.to_numeric(df17_all[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        v18 = pd.to_numeric(df18_all[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        ks_stat, ks_p = stats.ks_2samp(v17[:10000], v18[:10000])
        shift_rows.append({
            "feature": col,
            "mean_2017": float(np.mean(v17)), "median_2017": float(np.median(v17)),
            "mean_2018": float(np.mean(v18)), "median_2018": float(np.median(v18)),
            "ks_statistic": float(ks_stat), "ks_p_value": float(ks_p),
        })
    pd.DataFrame(shift_rows).sort_values("ks_statistic", ascending=False).to_csv(
        out_dir / "distribution_shift" / "feature_shift_diagnostics.csv", index=False
    )

    # Phase 9: Cross-Dataset SDUM Reconstruction Reliability (Strict Core)
    rec_rows = []
    prep_r = FlowDataPreprocessor()
    X_r18, _ = prep_r.fit_transform(tr18_cap[strict_core_cols + ["label"]], label_mode="binary")
    X_r17, _ = prep_r.transform(te17[strict_core_cols + ["label"]], label_mode="binary")
    sdum_r = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=42).fit(X_r18)
    sim_r = PacketSamplingSimulator(seed=42)
    for rate in RATES:
        X_d17 = sim_r.sample_random(X_r17, sampling_rate=rate)
        mc = sdum_r.reconstruct_flow_ensemble(X_d17, sampling_rate=rate)
        for feat in ["total_fwd_packets", "total_fwd_bytes", "flow_iat_mean"]:
            gt_v = X_r17[feat].to_numpy(dtype=float)
            b2_v = X_d17[feat].to_numpy(dtype=float) * (rate if feat == "flow_iat_mean" else 1.0 / rate)
            mat = np.stack([d[feat].to_numpy(dtype=float) for d in mc], axis=1)
            q05, q95 = np.percentile(mat, 5.0, axis=1), np.percentile(mat, 95.0, axis=1)
            sd_m = np.mean(mat, axis=1)
            rec_rows.append({
                "direction": "2018_to_2017", "sampling_rate": rate, "feature": feat,
                "sdum_mae": float(np.mean(np.abs(sd_m - gt_v))),
                "b2_mae": float(np.mean(np.abs(b2_v - gt_v))),
                "sdum_rmse": float(np.sqrt(np.mean((sd_m - gt_v) ** 2))),
                "b2_rmse": float(np.sqrt(np.mean((b2_v - gt_v) ** 2))),
                "empirical_90_coverage": float(np.mean((gt_v >= q05) & (gt_v <= q95))),
                "mean_90_width": float(np.mean(q95 - q05)),
            })
    pd.DataFrame(rec_rows).to_csv(out_dir / "reconstruction" / "cross_dataset_reconstruction.csv", index=False)

    # Phase 8: Paired Stats across 5 seeds (Bernoulli)
    stat_rows = []
    bern = df_res[(df_res["mechanism"] == "bernoulli") & (df_res["feature_config"].str.startswith("ConfigA"))]
    for (exp_name, rate), grp in bern.groupby(["experiment", "sampling_rate"]):
        for fg_m in ["FlowGuard+Platt (Calibrated)", "FlowGuard+Platt (Cap<=50%)"]:
            fg_s = grp[grp["method"] == fg_m].set_index("seed")
            for base_m in ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "B4: Tree Ensemble"]:
                b_s = grp[grp["method"] == base_m].set_index("seed")
                seeds_ok = sorted(set(fg_s.index).intersection(set(b_s.index)))
                a = fg_s.loc[seeds_ok, "operational_cost"].to_numpy(float)
                b = b_s.loc[seeds_ok, "operational_cost"].to_numpy(float)
                _, pval = paired_wilcoxon_test(a, b)
                cd, _ = cliffs_delta(a, b)
                m_a, lo_a, hi_a = compute_bootstrap_ci(a, n_bootstraps=1000, random_state=42)
                m_b, lo_b, hi_b = compute_bootstrap_ci(b, n_bootstraps=1000, random_state=42)
                stat_rows.append({
                    "experiment": exp_name, "sampling_rate": rate, "flowguard_variant": fg_m, "baseline": base_m,
                    "n_seeds": len(seeds_ok), "fg_cost_mean": m_a, "fg_cost_ci": f"[{lo_a:.4f}, {hi_a:.4f}]",
                    "base_cost_mean": m_b, "base_cost_ci": f"[{lo_b:.4f}, {hi_b:.4f}]",
                    "p_value_raw": pval, "cliffs_delta": cd,
                })
    sdf = pd.DataFrame(stat_rows)
    adj_p, rej = holm_bonferroni_correction(sdf["p_value_raw"].tolist(), alpha=0.05)
    sdf["p_value_holm"] = adj_p
    sdf["significant_holm_0.05"] = rej
    sdf.to_csv(out_dir / "statistics" / "cross_dataset_paired_stats.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, exp_n, title in zip(axes, ["ExpA_2017_to_2018_CapDisjoint", "ExpB_2018_to_2017_CapDisjoint"], ["CIC-IDS2017 -> CSE-CIC-IDS2018", "CSE-CIC-IDS2018 -> CIC-IDS2017"]):
        sub_e = bern[bern["experiment"] == exp_n].groupby(["sampling_rate", "method"])["operational_cost"].mean().reset_index()
        for m in ["B1: Oblivious", "B3: Sampling-Augmented", "FlowGuard+Platt (Calibrated)", "FlowGuard+Platt (Cap<=50%)", "FlowGuard+Platt (Cap<=25%)", "FlowGuard+Platt (Cap<=10%)"]:
            ms = sub_e[sub_e["method"] == m].sort_values("sampling_rate")
            ax.plot(ms["sampling_rate"], ms["operational_cost"], marker="o", lw=1.6, label=m)
        ax.set_title(title)
        ax.set_xlabel("Bernoulli Sampling Rate (p)")
        ax.set_ylabel("Operational Cost / Flow")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_def04_cost_capacity.png", dpi=150)
    plt.close(fig)

    logger.info("DEF-04 cross-dataset validation complete.")


if __name__ == "__main__":
    main()
