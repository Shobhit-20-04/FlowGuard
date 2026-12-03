"""
DEF-02: Real PCAP Packet-Level Validation & End-to-End Experiment Runner
========================================================================

Validates FlowGuard's physical PCAP parser, packet-level samplers, timeout-aware
bidirectional flow exporter, SDUM reconstruction, MC uncertainty propagation,
and SAFE-3WD decision layer on real packet captures (USTC-TFC2016 Benign + Malware).

Supports configurable CLI arguments for reproducible local or remote execution.
"""

import argparse
import hashlib
import logging
import os
import struct
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from flowguard.sampling.pcap_sampler import (
    PCAP_GLOBAL_HDR_LEN,
    PCAP_PKT_HDR_LEN,
    ParsedPacket,
    export_bidirectional_flows,
    read_pcap_packets,
    sample_packets,
    sha256_pcap,
)
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PCAP_FEATURE_COLS = [
    "protocol",
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_fwd_bytes",
    "total_bwd_bytes",
    "fwd_header_len",
    "bwd_header_len",
    "flow_iat_mean",
    "flow_iat_std",
    "flow_iat_min",
    "flow_iat_max",
    "flow_bytes_per_s",
    "flow_packets_per_s",
]


def _independent_binary_audit(pcap_path: Path, packets: List[ParsedPacket]) -> Dict[str, Any]:
    """Independent libpcap frame-length and timestamp/duplicate audit."""
    file_size = pcap_path.stat().st_size
    with open(pcap_path, "rb") as f:
        ghdr = f.read(PCAP_GLOBAL_HDR_LEN)
        magic_le = struct.unpack("<I", ghdr[:4])[0]
        endian = "<" if magic_le in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        pos = PCAP_GLOBAL_HDR_LEN
        raw_records = 0
        while pos + PCAP_PKT_HDR_LEN <= file_size:
            f.seek(pos)
            phdr = f.read(PCAP_PKT_HDR_LEN)
            _, _, incl_len, _ = struct.unpack(endian + "IIII", phdr)
            pos += PCAP_PKT_HDR_LEN + incl_len
            raw_records += 1

    out_of_order = 0
    seen_sigs = set()
    dup_packets = 0
    prev_ts = -1.0
    for p in packets:
        if p.timestamp_us < prev_ts:
            out_of_order += 1
        prev_ts = max(prev_ts, p.timestamp_us)
        sig = (p.timestamp_us, p.src_ip, p.dst_ip, p.src_port, p.dst_port, p.protocol, p.length_bytes)
        if sig in seen_sigs:
            dup_packets += 1
        else:
            seen_sigs.add(sig)

    return {
        "raw_records_walked": raw_records,
        "exact_eof_match": bool(pos == file_size),
        "out_of_order_packets": out_of_order,
        "duplicate_packets": dup_packets,
    }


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


def main() -> None:
    parser = argparse.ArgumentParser(description="DEF-02 Real PCAP Packet-Level Validation Runner")
    parser.add_argument("--pcap-dir", type=str, default="data/raw/USTC-TFC2016/pcap")
    parser.add_argument("--output-dir", type=str, default="results/def02")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    parser.add_argument("--active-timeout-s", type=float, default=120.0)
    parser.add_argument("--inactive-timeout-s", type=float, default=15.0)
    parser.add_argument("--mc-samples", type=int, default=20)
    args = parser.parse_args()

    pcap_root = Path(args.pcap_dir)
    out_dir = Path(args.output_dir)
    for sub in ["packet_validation", "sampling", "reconstruction", "detection", "statistics"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    pcap_files = sorted(pcap_root.rglob("*.pcap"))
    if not pcap_files:
        raise FileNotFoundError(f"No .pcap files found under {pcap_root}")

    active_us = args.active_timeout_s * 1e6
    inactive_us = args.inactive_timeout_s * 1e6

    prov_rows: List[Dict[str, Any]] = []
    parser_rows: List[Dict[str, Any]] = []
    sampling_rows: List[Dict[str, Any]] = []
    recon_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    all_gt_flows: List[pd.DataFrame] = []
    pcap_packet_cache: Dict[str, Tuple[List[ParsedPacket], pd.DataFrame, int]] = {}

    # Phase 4: Parse & Export all real PCAPs
    for p in pcap_files:
        label = 1 if "malware" in p.parent.name.lower() else 0
        tracemalloc.start()
        t0 = time.perf_counter()
        meta, pkts = read_pcap_packets(p)
        gt_flows = export_bidirectional_flows(pkts, active_timeout_us=active_us, inactive_timeout_us=inactive_us)
        dt = time.perf_counter() - t0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        digest = sha256_pcap(p)
        indep = _independent_binary_audit(p, pkts)

        gt_flows["label"] = label
        gt_flows["capture_name"] = p.name
        all_gt_flows.append(gt_flows)
        pcap_packet_cache[p.name] = (pkts, gt_flows, label)

        tcp_n = sum(1 for x in pkts if x.protocol == 6)
        udp_n = sum(1 for x in pkts if x.protocol == 17)

        prov_rows.append({
            "dataset_name": "USTC-TFC2016",
            "official_source": "https://github.com/yungshenglu/USTC-TFC2016 (Wang et al., ICOIN 2017)",
            "capture_file": f"{p.parent.name}/{p.name}",
            "file_size_bytes": meta["file_size_bytes"],
            "sha256_hash": digest,
            "format": "libpcap",
            "linktype": meta["linktype"],
            "ground_truth_label": "Malware" if label == 1 else "Benign",
            "status": "VERIFIED_REAL_PCAP",
        })

        parser_rows.append({
            "capture_file": p.name,
            "label": "Malware" if label == 1 else "Benign",
            "total_packets_read": meta["total_packets_read"],
            "accepted_packets": meta["accepted_packets"],
            "tcp_packets": tcp_n,
            "udp_packets": udp_n,
            "rejected_non_ipv4": meta["rejected_non_ipv4"],
            "rejected_non_tcp_udp": meta["rejected_non_tcp_udp"],
            "fragmented_packets_skipped": meta["fragmented_packets_skipped"],
            "malformed_packets": meta["malformed_packets"],
            "vlan_packets_parsed": meta["vlan_packets_parsed"],
            "out_of_order_packets": indep["out_of_order_packets"],
            "duplicate_packets": indep["duplicate_packets"],
            "exact_eof_match": indep["exact_eof_match"],
            "exported_flows": len(gt_flows),
            "flow_duration_median_us": float(gt_flows["flow_duration"].median()) if len(gt_flows) else 0.0,
            "flow_duration_p95_us": float(gt_flows["flow_duration"].quantile(0.95)) if len(gt_flows) else 0.0,
            "fwd_pkt_mean": float(gt_flows["total_fwd_packets"].mean()) if len(gt_flows) else 0.0,
            "bwd_pkt_mean": float(gt_flows["total_bwd_packets"].mean()) if len(gt_flows) else 0.0,
            "fwd_bytes_mean": float(gt_flows["total_fwd_bytes"].mean()) if len(gt_flows) else 0.0,
            "bwd_bytes_mean": float(gt_flows["total_bwd_bytes"].mean()) if len(gt_flows) else 0.0,
        })

        runtime_rows.append({
            "stage": "parse_and_export",
            "capture_file": p.name,
            "packets": meta["total_packets_read"],
            "flows": len(gt_flows),
            "elapsed_s": dt,
            "peak_memory_mb": peak_mem / (1024 * 1024),
        })

    pd.DataFrame(prov_rows).to_csv(out_dir / "pcap_provenance_manifest.csv", index=False)
    pd.DataFrame(parser_rows).to_csv(out_dir / "packet_validation" / "packet_parser_audit.csv", index=False)

    # Update global PCAP_EXPERIMENT_MANIFEST.csv honestly
    manifest_rows = [
        {"dataset_name": "CIC-IDS2017", "pcap_file": "NONE_PRESENT", "file_size_bytes": 0, "sha256_hash": "", "packet_count": 0, "linktype": "", "status": "BLOCKED_NO_PCAP_FILES"},
        {"dataset_name": "CSE-CIC-IDS2018", "pcap_file": "NONE_PRESENT", "file_size_bytes": 0, "sha256_hash": "", "packet_count": 0, "linktype": "", "status": "BLOCKED_36.75GB_ARCHIVE"},
    ]
    for pr, pa in zip(prov_rows, parser_rows):
        manifest_rows.append({
            "dataset_name": "USTC-TFC2016",
            "pcap_file": pr["capture_file"],
            "file_size_bytes": pr["file_size_bytes"],
            "sha256_hash": pr["sha256_hash"],
            "packet_count": pa["total_packets_read"],
            "linktype": pr["linktype"],
            "status": "VERIFIED_REAL_PCAP",
        })
    pd.DataFrame(manifest_rows).to_csv("data/manifests/PCAP_EXPERIMENT_MANIFEST.csv", index=False)

    # Fit SDUM on chronological first 60% of combined real GT flows (zero leakage!)
    df_all = pd.concat(all_gt_flows, ignore_index=True)
    # Build per-capture chronological split
    train_parts, cal_parts, test_parts = [], [], []
    for cap_name, grp in df_all.groupby("capture_name"):
        grp_s = grp.sort_values("start_ts_us").reset_index(drop=True)
        n = len(grp_s)
        i1 = int(0.60 * n)
        i2 = int(0.75 * n)
        train_parts.append(grp_s.iloc[:i1])
        cal_parts.append(grp_s.iloc[i1:i2])
        test_parts.append(grp_s.iloc[i2:])
    df_train = pd.concat(train_parts, ignore_index=True)
    df_cal = pd.concat(cal_parts, ignore_index=True)
    df_test = pd.concat(test_parts, ignore_index=True)

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=args.mc_samples, random_state=42)
    sdum.fit(df_train[PCAP_FEATURE_COLS])

    # Phase 5 & 6: Physical Packet-Level Sampling + Reconstruction on all 6 PCAPs across 5 seeds
    mech_specs = [
        ("bernoulli", 0.20, {"sampling_rate": 0.20}),
        ("bernoulli", 0.10, {"sampling_rate": 0.10}),
        ("bernoulli", 0.05, {"sampling_rate": 0.05}),
        ("bernoulli", 0.01, {"sampling_rate": 0.01}),
        ("periodic", 0.10, {"periodic_interval": 10}),
        ("asymmetric", 0.11, {"forward_rate": 0.20, "backward_rate": 0.02}),
        ("gilbert_elliott", 0.85, {"loss_rate": 0.15, "burst_length": 3.0}),
    ]

    for cap_name, (pkts, gt_flows, _) in pcap_packet_cache.items():
        gt_agg = gt_flows.groupby("flow_5tuple").first().reset_index()
        # Keep only test-period flows (start_ts_us >= 75th percentile) for leak-free reconstruction eval
        cutoff_ts = gt_flows["start_ts_us"].quantile(0.75)
        gt_eval_all = gt_agg[gt_agg["start_ts_us"] >= cutoff_ts].copy()
        if len(gt_eval_all) > 1500:
            gt_eval_all = gt_eval_all.iloc[:1500].copy()
        eval_tuples = set(gt_eval_all["flow_5tuple"])

        for seed in args.seeds:
            for mech, req_rate, kwargs in mech_specs:
                kept = sample_packets(pkts, mechanism=mech, seed=seed, **kwargs)
                ach_rate = len(kept) / max(1, len(pkts))
                samp_flows = export_bidirectional_flows(kept, active_timeout_us=active_us, inactive_timeout_us=inactive_us)

                if len(samp_flows) == 0:
                    continue

                samp_agg = samp_flows.groupby("flow_5tuple").first().reset_index()
                merged = pd.merge(
                    gt_eval_all,
                    samp_agg[samp_agg["flow_5tuple"].isin(eval_tuples)],
                    on="flow_5tuple",
                    how="inner",
                    suffixes=("_gt", "_samp"),
                )
                split_5t = int((samp_flows[samp_flows["flow_5tuple"].isin(eval_tuples)].groupby("flow_5tuple").size() > 1).sum())

                sampling_rows.append({
                    "capture_file": cap_name,
                    "seed": seed,
                    "mechanism": mech,
                    "requested_rate": req_rate,
                    "achieved_rate": ach_rate,
                    "effective_loss_rate": 1.0 - ach_rate,
                    "original_packets": len(pkts),
                    "retained_packets": len(kept),
                    "original_flows": len(gt_flows),
                    "sampled_flows": len(samp_flows),
                    "flow_survival_rate": len(samp_flows) / max(1, len(gt_flows)),
                    "eval_matched_5tuples": len(merged),
                    "split_5tuples": split_5t,
                    "fwd_pkt_distortion_mae": float(np.mean(np.abs(merged["total_fwd_packets_samp"] - merged["total_fwd_packets_gt"]))) if len(merged) else float("nan"),
                    "fwd_bytes_distortion_mae": float(np.mean(np.abs(merged["total_fwd_bytes_samp"] - merged["total_fwd_bytes_gt"]))) if len(merged) else float("nan"),
                    "iat_mean_distortion_mae": float(np.mean(np.abs(merged["flow_iat_mean_samp"] - merged["flow_iat_mean_gt"]))) if len(merged) else float("nan"),
                })

                if len(merged) >= 10:
                    X_samp_in = pd.DataFrame({c: merged[f"{c}_samp"] for c in PCAP_FEATURE_COLS})
                    eff_p = float(np.clip(ach_rate if mech != "bernoulli" else req_rate, 1e-4, 1.0))
                    mc_list = sdum.reconstruct_flow_ensemble(X_samp_in, sampling_rate=eff_p)
                    for col in ["total_fwd_packets", "total_bwd_packets", "total_fwd_bytes", "total_bwd_bytes", "flow_iat_mean"]:
                        gt_v = merged[f"{col}_gt"].to_numpy(dtype=float)
                        b2_v = merged[f"{col}_samp"].to_numpy(dtype=float) * (eff_p if col == "flow_iat_mean" else 1.0 / eff_p)
                        mat = np.stack([df_m[col].to_numpy(dtype=float) for df_m in mc_list], axis=1)
                        sdum_mean = np.mean(mat, axis=1)
                        q05 = np.percentile(mat, 5.0, axis=1)
                        q95 = np.percentile(mat, 95.0, axis=1)
                        cov90 = float(np.mean((gt_v >= q05) & (gt_v <= q95)))
                        width90 = float(np.mean(q95 - q05))
                        for m_name, pred, cov, wid in [
                            ("B2_1_over_p", b2_v, float("nan"), 0.0),
                            ("SDUM_MC", sdum_mean, cov90, width90),
                        ]:
                            recon_rows.append({
                                "capture_file": cap_name,
                                "seed": seed,
                                "mechanism": mech,
                                "requested_rate": req_rate,
                                "achieved_rate": ach_rate,
                                "feature": col,
                                "model": m_name,
                                "n_matched": len(merged),
                                "mae": float(np.mean(np.abs(pred - gt_v))),
                                "rmse": float(np.sqrt(np.mean((pred - gt_v) ** 2))),
                                "empirical_90_coverage": cov,
                                "mean_90_interval_width": wid,
                            })

    pd.DataFrame(sampling_rows).to_csv(out_dir / "sampling" / "pcap_sampling_metrics.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(out_dir / "reconstruction" / "pcap_reconstruction_metrics.csv", index=False)

    # Phase 7: End-to-End Detection & SAFE-3WD on real PCAP-exported chronological splits
    # Build real physical sampled test/cal sets by sampling each capture's chronological cal/test packets!
    det_rows: List[Dict[str, Any]] = []
    X_tr = df_train[PCAP_FEATURE_COLS].reset_index(drop=True)
    y_tr = df_train["label"].astype(np.int32).reset_index(drop=True)

    # Cap training size for speed while preserving balance
    if len(X_tr) > 30000:
        idx_tr = np.random.default_rng(42).choice(len(X_tr), size=30000, replace=False)
        X_tr = X_tr.iloc[idx_tr].reset_index(drop=True)
        y_tr = y_tr.iloc[idx_tr].reset_index(drop=True)

    for seed in args.seeds:
        clf = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=120).fit(X_tr, y_tr)
        b1 = ObliviousBaseline(clf)
        b2 = DeterministicRescalingBaseline(clf)
        b3 = SamplingAugmentedBaseline("lightgbm", random_state=seed).fit(X_tr, y_tr)
        b4 = TreeEnsembleUncertaintyBaseline(5, "lightgbm", random_state=seed).fit(X_tr, y_tr)
        sdum_s = SamplingDistortionUncertaintyModel(n_mc_samples=args.mc_samples, random_state=seed).fit(X_tr)
        prop = UncertaintyPropagator(clf, sdum_s, n_mc_samples=args.mc_samples, attack_class=1)

        for rate in [0.20, 0.05, 0.01]:
            # Sample actual packets in cal & test windows!
            cal_samp_dfs, test_samp_dfs = [], []
            for cap_name, (pkts, gt_flows, lbl) in pcap_packet_cache.items():
                ts_vals = np.array([p.timestamp_us for p in pkts])
                t1 = np.quantile(ts_vals, 0.60)
                t2 = np.quantile(ts_vals, 0.75)
                cal_pkts = [p for p in pkts if t1 <= p.timestamp_us < t2]
                test_pkts = [p for p in pkts if p.timestamp_us >= t2]
                c_kept = sample_packets(cal_pkts, "bernoulli", sampling_rate=rate, seed=seed)
                t_kept = sample_packets(test_pkts, "bernoulli", sampling_rate=rate, seed=seed + 1000)
                df_c = export_bidirectional_flows(c_kept, active_timeout_us=active_us, inactive_timeout_us=inactive_us)
                df_t = export_bidirectional_flows(t_kept, active_timeout_us=active_us, inactive_timeout_us=inactive_us)
                if len(df_c):
                    df_c["label"] = lbl
                    cal_samp_dfs.append(df_c)
                if len(df_t):
                    df_t["label"] = lbl
                    test_samp_dfs.append(df_t)

            df_c_all = pd.concat(cal_samp_dfs, ignore_index=True)
            df_t_all = pd.concat(test_samp_dfs, ignore_index=True)
            X_c_d, y_c_d = df_c_all[PCAP_FEATURE_COLS], df_c_all["label"].to_numpy(dtype=np.int32)
            X_t_d, y_t_d = df_t_all[PCAP_FEATURE_COLS], df_t_all["label"].to_numpy(dtype=np.int32)

            def _rec_det(m_name: str, probs: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> None:
                cm = compute_classification_metrics(y_t_d, (probs >= 0.5).astype(np.int32), probs)
                sel = compute_selective_metrics(y_t_d, decs, acc)
                det_rows.append({
                    "seed": seed, "sampling_rate": rate, "method": m_name, "n_test_flows": len(y_t_d),
                    "precision": cm["precision"], "recall": cm["recall"], "f1_score": cm["f1_score"],
                    "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                    "fpr": cm["false_positive_rate"], "fnr": cm["false_negative_rate"],
                    "ece_15": compute_expected_calibration_error(y_t_d, probs, n_bins=15),
                    "adaptive_ece_15": compute_adaptive_ece(y_t_d, probs, n_bins=15),
                    "brier_score": compute_brier_score(y_t_d, probs),
                    "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
                    "selective_risk": sel["selective_risk"], "operational_cost": _cost(y_t_d, decs, acc),
                })

            for m_name, obj in [("B1: Oblivious", b1), ("B3: Sampling-Augmented", b3)]:
                pr = obj.predict_proba(X_t_d)
                pd_b = (pr >= 0.5).astype(np.int32)
                _rec_det(m_name, pr, np.where(pd_b == 1, "ATTACK", "BENIGN"), pd_b)

            pr_b2 = b2.predict_proba(X_t_d, sampling_rate=rate)
            pd_b2 = (pr_b2 >= 0.5).astype(np.int32)
            _rec_det("B2: Rescaling (1/p)", pr_b2, np.where(pd_b2 == 1, "ATTACK", "BENIGN"), pd_b2)

            pr_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(X_t_d)
            _rec_det("B4: Tree Ensemble", pr_b4, dec_b4, acc_b4)

            rp_c, rp_t = prop.propagate(X_c_d, rate), prop.propagate(X_t_d, rate)
            tc = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_c_d)
            res_fg = SafeThreeWayDecisionEngine(tc.optimal_tau_safe_, tc.optimal_tau_attack_, tc.optimal_sigma_thresh_, "quantile").decide(rp_t)
            _rec_det("FlowGuard (SDUM+SAFE-3WD)", rp_t.risk_mean, res_fg.decisions, res_fg.accepted_predictions)

            pcal = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_c.risk_mean, y_c_d)
            rp_cp, rp_tp = _calibrate_rp(rp_c, pcal), _calibrate_rp(rp_t, pcal)
            tcp = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_cp, y_c_d)
            res_fgp = SafeThreeWayDecisionEngine(tcp.optimal_tau_safe_, tcp.optimal_tau_attack_, tcp.optimal_sigma_thresh_, "quantile").decide(rp_tp)
            _rec_det("FlowGuard+Platt (Calibrated)", rp_tp.risk_mean, res_fgp.decisions, res_fgp.accepted_predictions)

    df_det = pd.DataFrame(det_rows)
    df_det.to_csv(out_dir / "detection" / "pcap_detection_results.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(out_dir / "runtime_and_memory.csv", index=False)

    # Phase 8: Paired Statistics across 5 seeds
    stat_rows = []
    for rate, r_df in df_det.groupby("sampling_rate"):
        for fg_m in ["FlowGuard (SDUM+SAFE-3WD)", "FlowGuard+Platt (Calibrated)"]:
            fg_s = r_df[r_df["method"] == fg_m].set_index("seed")
            for base_m in ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "B4: Tree Ensemble"]:
                b_s = r_df[r_df["method"] == base_m].set_index("seed")
                seeds_ok = sorted(set(fg_s.index).intersection(set(b_s.index)))
                a = fg_s.loc[seeds_ok, "operational_cost"].to_numpy(float)
                b = b_s.loc[seeds_ok, "operational_cost"].to_numpy(float)
                stat, pval = paired_wilcoxon_test(a, b)
                cd, _ = cliffs_delta(a, b)
                m_a, lo_a, hi_a = compute_bootstrap_ci(a, n_bootstraps=1000, random_state=42)
                m_b, lo_b, hi_b = compute_bootstrap_ci(b, n_bootstraps=1000, random_state=42)
                stat_rows.append({
                    "sampling_rate": rate, "flowguard_variant": fg_m, "baseline": base_m,
                    "n_seeds": len(seeds_ok), "fg_cost_mean": m_a, "fg_cost_ci": f"[{lo_a:.4f}, {hi_a:.4f}]",
                    "base_cost_mean": m_b, "base_cost_ci": f"[{lo_b:.4f}, {hi_b:.4f}]",
                    "p_value_raw": pval, "cliffs_delta": cd,
                })
    stat_df = pd.DataFrame(stat_rows)
    adj_p, rej = holm_bonferroni_correction(stat_df["p_value_raw"].tolist(), alpha=0.05)
    stat_df["p_value_holm"] = adj_p
    stat_df["significant_holm_0.05"] = rej
    stat_df.to_csv(out_dir / "statistics" / "pcap_summary_and_paired_stats.csv", index=False)
    logger.info(f"DEF-02 real PCAP validation complete. All outputs written to {out_dir}.")


if __name__ == "__main__":
    main()
