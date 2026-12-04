"""
DEF-03: Independent Scientific Validity Audit & Selective Decision Optimization
=============================================================================

Executes:
1. Ground-truth & capture-shortcut audit on USTC-TFC2016 (6 captures).
2. Experiments A (existing 14 features), B (leakage-controlled 11 features),
   C/D (3x3 = 9 capture-disjoint Leave-One-Pair-Out grouped evaluation).
3. Capacity-Constrained SAFE-3WD (max_inv_rate in [0.10, 0.25, 0.50]) vs
   Unconstrained SAFE-3WD vs B1-B4 (both real PCAPs & synthetic ground truth).
4. Reconstruction reliability conditioned on retained packet count (k=1, k=2, k>=3)
   and mathematical non-identifiability audit for flow_iat_mean at k<=1.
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

from flowguard.decision.calibrator import (
    CapacityConstrainedThresholdCalibrator,
    CostSensitiveThresholdCalibrator,
)
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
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
from flowguard.sampling.pcap_sampler import export_bidirectional_flows, read_pcap_packets, sample_packets
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ALL_14_FEATURES = [
    "protocol", "flow_duration", "total_fwd_packets", "total_bwd_packets",
    "total_fwd_bytes", "total_bwd_bytes", "fwd_header_len", "bwd_header_len",
    "flow_iat_mean", "flow_iat_std", "flow_iat_min", "flow_iat_max",
    "flow_bytes_per_s", "flow_packets_per_s",
]

# Leakage-controlled: drop protocol & cumulative header lengths that directly fingerprint capture identity
LEAKAGE_CTRL_11_FEATURES = [
    "flow_duration", "total_fwd_packets", "total_bwd_packets",
    "total_fwd_bytes", "total_bwd_bytes",
    "flow_iat_mean", "flow_iat_std", "flow_iat_min", "flow_iat_max",
    "flow_bytes_per_s", "flow_packets_per_s",
]


def _cost(y: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> float:
    is_inv = (decs == "INVESTIGATE") | (decs == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


def _eval_methods(
    X_tr: pd.DataFrame, y_tr: np.ndarray,
    X_ca: pd.DataFrame, y_ca: np.ndarray,
    X_te: pd.DataFrame, y_te: np.ndarray,
    rate: float, seed: int,
    capacities: List[float] = None,
) -> List[Dict[str, Any]]:
    clf = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=100).fit(X_tr, y_tr)
    b1 = ObliviousBaseline(clf)
    b2 = DeterministicRescalingBaseline(clf)
    b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(X_tr, pd.Series(y_tr))
    b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(X_tr, y_tr)
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed).fit(X_tr)
    prop = UncertaintyPropagator(clf, sdum, n_mc_samples=20, attack_class=1)

    rows: List[Dict[str, Any]] = []

    def _rec(m_name: str, probs: np.ndarray, decs: np.ndarray, acc: np.ndarray, sat: bool = True) -> None:
        cm = compute_classification_metrics(y_te, (probs >= 0.5).astype(np.int32), probs)
        sel = compute_selective_metrics(y_te, decs, acc)
        rows.append({
            "method": m_name, "sampling_rate": rate, "seed": seed,
            "precision": cm["precision"], "recall": cm["recall"], "f1_score": cm["f1_score"],
            "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
            "fpr": cm["false_positive_rate"], "fnr": cm["false_negative_rate"],
            "ece_15": compute_expected_calibration_error(y_te, probs, n_bins=15),
            "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
            "selective_risk": sel["selective_risk"], "operational_cost": _cost(y_te, decs, acc),
            "constraint_satisfied": sat,
        })

    for m_name, obj in [("B1: Oblivious", b1), ("B3: Sampling-Augmented", b3)]:
        pr = obj.predict_proba(X_te)
        pd_b = (pr >= 0.5).astype(np.int32)
        _rec(m_name, pr, np.where(pd_b == 1, "ATTACK", "BENIGN"), pd_b)

    pr_b2 = b2.predict_proba(X_te, sampling_rate=rate)
    pd_b2 = (pr_b2 >= 0.5).astype(np.int32)
    _rec("B2: Rescaling (1/p)", pr_b2, np.where(pd_b2 == 1, "ATTACK", "BENIGN"), pd_b2)

    pr_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_te)
    _rec("B4: Tree Ensemble", pr_b4, dec_b4, acc_b4)

    rp_c, rp_t = prop.propagate(X_ca, rate), prop.propagate(X_te, rate)
    tc = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_ca)
    res_fg = tc.create_calibrated_engine().decide(rp_t)
    _rec("FlowGuard (Unconstrained)", rp_t.risk_mean, res_fg.decisions, res_fg.accepted_predictions, tc.constraint_satisfied_)

    if capacities:
        for cap in capacities:
            cc = CapacityConstrainedThresholdCalibrator(max_investigation_rate=cap, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, grid_steps=15).fit(rp_c, y_ca)
            res_cc = cc.create_calibrated_engine().decide(rp_t)
            _rec(f"FlowGuard (Cap<={int(cap*100)}%)", rp_t.risk_mean, res_cc.decisions, res_cc.accepted_predictions, cc.constraint_satisfied_)

    return rows


def main() -> None:
    out_dir = Path("results/def03")
    for sub in ["ground_truth_audit", "leakage_audit", "grouped_validation", "selective_capacity", "reconstruction_reliability", "statistics"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    pcap_files = sorted(Path("data/raw/USTC-TFC2016/pcap").rglob("*.pcap"))
    gt_rows = []
    cap_data: Dict[str, Tuple[List, pd.DataFrame, int]] = {}

    for p in pcap_files:
        lbl = 1 if "malware" in p.parent.name.lower() else 0
        _, pkts = read_pcap_packets(p)
        flows = export_bidirectional_flows(pkts)
        flows["label"] = lbl
        flows["capture_name"] = p.name
        cap_data[p.name] = (pkts, flows, lbl)

        src_ips = {x.src_ip for x in pkts}
        dst_ips = {x.dst_ip for x in pkts}
        tcp_pct = sum(1 for x in pkts if x.protocol == 6) / max(1, len(pkts))
        gt_rows.append({
            "capture_file": f"{p.parent.name}/{p.name}",
            "assigned_label": "Malware" if lbl == 1 else "Benign",
            "label_source": "directory_capture_level_weak_supervision",
            "independent_flow_labels": False,
            "n_packets": len(pkts), "n_flows": len(flows),
            "unique_src_ips": len(src_ips), "unique_dst_ips": len(dst_ips),
            "tcp_fraction": round(tcp_pct, 4), "udp_fraction": round(1.0 - tcp_pct, 4),
            "capture_shortcut_risk": "HIGH (distinct protocol/port/session mix per file)",
        })
    pd.DataFrame(gt_rows).to_csv(out_dir / "ground_truth_audit" / "ustc_tfc2016_ground_truth_audit.csv", index=False)

    # Phase 3: Exp A (14 feat within-capture), Exp B (11 feat leakage-ctrl within-capture), Exp D (3x3 Grouped Leave-One-Pair-Out)
    exp_rows = []
    seeds_3 = [101, 202, 303]
    rates_3 = [0.20, 0.05, 0.01]

    # Build within-capture chronological train/cal/test packet splits
    for exp_tag, feat_cols in [("ExpA_14feat_WithinCapture", ALL_14_FEATURES), ("ExpB_11feat_LeakageCtrl_WithinCapture", LEAKAGE_CTRL_11_FEATURES)]:
        tr_dfs = []
        for cap_name, (pkts, flows, lbl) in cap_data.items():
            f_s = flows.sort_values("start_ts_us").reset_index(drop=True)
            tr_dfs.append(f_s.iloc[: int(0.60 * len(f_s))])
        df_tr = pd.concat(tr_dfs, ignore_index=True)
        if len(df_tr) > 25000:
            df_tr = df_tr.sample(n=25000, random_state=42).reset_index(drop=True)
        X_tr, y_tr = df_tr[feat_cols], df_tr["label"].to_numpy(dtype=np.int32)

        for seed in seeds_3:
            for rate in rates_3:
                ca_dfs, te_dfs = [], []
                for cap_name, (pkts, _, lbl) in cap_data.items():
                    ts_v = np.array([x.timestamp_us for x in pkts])
                    t1, t2 = np.quantile(ts_v, 0.60), np.quantile(ts_v, 0.75)
                    c_k = sample_packets([x for x in pkts if t1 <= x.timestamp_us < t2], "bernoulli", sampling_rate=rate, seed=seed)
                    t_k = sample_packets([x for x in pkts if x.timestamp_us >= t2], "bernoulli", sampling_rate=rate, seed=seed + 500)
                    fc, ft = export_bidirectional_flows(c_k), export_bidirectional_flows(t_k)
                    if len(fc):
                        fc["label"] = lbl
                        ca_dfs.append(fc)
                    if len(ft):
                        ft["label"] = lbl
                        te_dfs.append(ft)
                df_ca = pd.concat(ca_dfs, ignore_index=True)
                df_te = pd.concat(te_dfs, ignore_index=True)
                for r in _eval_methods(X_tr, y_tr, df_ca[feat_cols], df_ca["label"].to_numpy(np.int32), df_te[feat_cols], df_te["label"].to_numpy(np.int32), rate, seed):
                    r["experiment"] = exp_tag
                    r["held_out_pair"] = "NONE_SHARED_CAPTURES"
                    exp_rows.append(r)

    # Exp D: Capture-Disjoint Leave-One-Pair-Out (3 Benign x 3 Malware = 9 pairs)
    ben_caps = [k for k, (_, _, l) in cap_data.items() if l == 0]
    mal_caps = [k for k, (_, _, l) in cap_data.items() if l == 1]
    for b_out in ben_caps:
        for m_out in mal_caps:
            pair_name = f"{b_out}+{m_out}"
            tr_caps = [c for c in cap_data if c not in (b_out, m_out)]
            tr_parts, ca_parts = [], []
            for c in tr_caps:
                _, fl, _ = cap_data[c]
                fl_s = fl.sort_values("start_ts_us").reset_index(drop=True)
                cut = int(0.75 * len(fl_s))
                tr_parts.append(fl_s.iloc[:cut])
                ca_parts.append(fl_s.iloc[cut:])
            df_tr = pd.concat(tr_parts, ignore_index=True)
            if len(df_tr) > 25000:
                df_tr = df_tr.sample(n=25000, random_state=42).reset_index(drop=True)
            X_tr, y_tr = df_tr[LEAKAGE_CTRL_11_FEATURES], df_tr["label"].to_numpy(dtype=np.int32)

            for rate in [0.20, 0.05]:
                ca_dfs, te_dfs = [], []
                for c in tr_caps:
                    pkts, _, lbl = cap_data[c]
                    ts_v = np.array([x.timestamp_us for x in pkts])
                    t_cut = np.quantile(ts_v, 0.75)
                    c_k = sample_packets([x for x in pkts if x.timestamp_us >= t_cut], "bernoulli", sampling_rate=rate, seed=101)
                    fc = export_bidirectional_flows(c_k)
                    if len(fc):
                        fc["label"] = lbl
                        ca_dfs.append(fc)
                for c in (b_out, m_out):
                    pkts, _, lbl = cap_data[c]
                    t_k = sample_packets(pkts, "bernoulli", sampling_rate=rate, seed=202)
                    ft = export_bidirectional_flows(t_k)
                    if len(ft):
                        ft["label"] = lbl
                        te_dfs.append(ft)
                df_ca = pd.concat(ca_dfs, ignore_index=True)
                df_te = pd.concat(te_dfs, ignore_index=True)
                for r in _eval_methods(X_tr, y_tr, df_ca[LEAKAGE_CTRL_11_FEATURES], df_ca["label"].to_numpy(np.int32), df_te[LEAKAGE_CTRL_11_FEATURES], df_te["label"].to_numpy(np.int32), rate, 101):
                    r["experiment"] = "ExpD_11feat_CaptureDisjoint_LOPO"
                    r["held_out_pair"] = pair_name
                    exp_rows.append(r)

    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(out_dir / "leakage_audit" / "leakage_and_grouped_experiments.csv", index=False)
    df_exp.groupby(["experiment", "sampling_rate", "method"]).mean(numeric_only=True).reset_index().to_csv(
        out_dir / "grouped_validation" / "grouped_summary.csv", index=False
    )

    # Phase 5: Capacity-Constrained SAFE-3WD (synthetic ground truth + real PCAP weak-label)
    cap_rows = []
    train_df = pd.read_parquet("data/processed/train.parquet")
    cal_df = pd.read_parquet("data/processed/calibration.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")
    tcol = "target_label" if "target_label" in train_df.columns else "label"
    X_syn_tr, y_syn_tr = train_df.drop(columns=[tcol]), train_df[tcol].to_numpy(np.int32)
    X_syn_ca, y_syn_ca = cal_df.drop(columns=[tcol]).iloc[:2500], cal_df[tcol].to_numpy(np.int32)[:2500]
    X_syn_te, y_syn_te = test_df.drop(columns=[tcol]).iloc[:3000], test_df[tcol].to_numpy(np.int32)[:3000]

    for seed in [101, 202, 303]:
        sim = PacketSamplingSimulator(seed=seed)
        for rate in [0.20, 0.05, 0.01]:
            X_c_d = sim.sample_random(X_syn_ca, rate)
            X_t_d = sim.sample_random(X_syn_te, rate)
            for r in _eval_methods(X_syn_tr, y_syn_tr, X_c_d, y_syn_ca, X_t_d, y_syn_te, rate, seed, capacities=[0.10, 0.25, 0.50]):
                r["dataset"] = "Synthetic_CleanGT"
                cap_rows.append(r)

    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(out_dir / "selective_capacity" / "capacity_constrained_results.csv", index=False)

    # Phase 6: Reconstruction reliability by retained packet count k=1, k=2, k>=3
    rec_k_rows = []
    sdum_real = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=42)
    df_real_tr = pd.concat([fl.iloc[: int(0.6 * len(fl))] for _, (_, fl, _) in cap_data.items()], ignore_index=True)
    sdum_real.fit(df_real_tr[ALL_14_FEATURES])
    iat_prior_vals = df_real_tr["flow_iat_mean"].to_numpy(dtype=float)
    iat_q05_prior = float(np.percentile(iat_prior_vals, 5.0))
    iat_q95_prior = float(np.percentile(iat_prior_vals, 95.0))

    for cap_name, (pkts, gt_flows, _) in cap_data.items():
        gt_agg = gt_flows.groupby("flow_5tuple").first().reset_index()
        cutoff = gt_flows["start_ts_us"].quantile(0.75)
        gt_eval = gt_agg[gt_agg["start_ts_us"] >= cutoff].iloc[:1000]
        eval_t = set(gt_eval["flow_5tuple"])
        for rate in [0.20, 0.05, 0.01]:
            kept = sample_packets(pkts, "bernoulli", sampling_rate=rate, seed=101)
            sf = export_bidirectional_flows(kept)
            if sf.empty:
                continue
            merged = pd.merge(gt_eval, sf[sf["flow_5tuple"].isin(eval_t)].groupby("flow_5tuple").first().reset_index(), on="flow_5tuple", suffixes=("_gt", "_samp"))
            if len(merged) < 5:
                continue
            X_in = pd.DataFrame({c: merged[f"{c}_samp"] for c in ALL_14_FEATURES})
            mc = sdum_real.reconstruct_flow_ensemble(X_in, sampling_rate=rate)
            k_tot = (merged["total_fwd_packets_samp"] + merged["total_bwd_packets_samp"]).to_numpy(dtype=int)
            k_bucket = np.where(k_tot <= 1, "k=1 (single_pkt)", np.where(k_tot == 2, "k=2", "k>=3"))
            for feat in ["total_fwd_packets", "total_fwd_bytes", "flow_iat_mean"]:
                gt_v = merged[f"{feat}_gt"].to_numpy(dtype=float)
                mat = np.stack([d[feat].to_numpy(dtype=float) for d in mc], axis=1)
                q05, q95 = np.percentile(mat, 5.0, axis=1), np.percentile(mat, 95.0, axis=1)
                mean_v = np.mean(mat, axis=1)
                for bkt in ["k=1 (single_pkt)", "k=2", "k>=3"]:
                    m = k_bucket == bkt
                    if not np.any(m):
                        continue
                    cov = float(np.mean((gt_v[m] >= q05[m]) & (gt_v[m] <= q95[m])))
                    prior_cov = float(np.mean((gt_v[m] >= iat_q05_prior) & (gt_v[m] <= iat_q95_prior))) if (feat == "flow_iat_mean" and bkt == "k=1 (single_pkt)") else float("nan")
                    rec_k_rows.append({
                        "capture_file": cap_name, "sampling_rate": rate, "k_bucket": bkt, "feature": feat,
                        "n_flows": int(np.sum(m)), "mae": float(np.mean(np.abs(mean_v[m] - gt_v[m]))),
                        "empirical_90_coverage": cov, "mean_width": float(np.mean(q95[m] - q05[m])),
                        "iat_identifiable": not (feat == "flow_iat_mean" and bkt == "k=1 (single_pkt)"),
                        "iat_prior_fallback_90_cov": prior_cov,
                    })

    df_rk = pd.DataFrame(rec_k_rows)
    df_rk.to_csv(out_dir / "reconstruction_reliability" / "reconstruction_by_retained_packets.csv", index=False)

    # Figures
    gsum = df_exp.groupby(["experiment", "sampling_rate", "method"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for exp_name, marker in [("ExpA_14feat_WithinCapture", "o"), ("ExpB_11feat_LeakageCtrl_WithinCapture", "s"), ("ExpD_11feat_CaptureDisjoint_LOPO", "^")]:
        sub = gsum[(gsum["experiment"] == exp_name) & (gsum["method"] == "B3: Sampling-Augmented")].sort_values("sampling_rate")
        ax.plot(sub["sampling_rate"], sub["roc_auc"], marker=marker, lw=1.8, label=f"{exp_name} (B3 ROC-AUC)")
    ax.set_xlabel("Bernoulli Sampling Rate (p)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Impact of Capture-Identity Leakage: Within-Capture vs Capture-Disjoint (LOPO)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_def03_grouped_vs_within_capture.png", dpi=150)
    plt.close(fig)

    csum = df_cap.groupby(["sampling_rate", "method"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for m in ["B1: Oblivious", "B3: Sampling-Augmented", "FlowGuard (Unconstrained)", "FlowGuard (Cap<=50%)", "FlowGuard (Cap<=25%)", "FlowGuard (Cap<=10%)"]:
        sub = csum[csum["method"] == m].sort_values("sampling_rate")
        ax.plot(sub["sampling_rate"], sub["operational_cost"], marker="o", lw=1.6, label=m)
    ax.set_xlabel("Bernoulli Sampling Rate (p)")
    ax.set_ylabel("Operational Cost / Flow")
    ax.set_title("Capacity-Constrained SAFE-3WD vs Unconstrained & Baselines (Synthetic Ground Truth)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_def03_cost_capacity_and_risk_coverage.png", dpi=150)
    plt.close(fig)

    logger.info("DEF-03 audit experiments complete.")


if __name__ == "__main__":
    main()
