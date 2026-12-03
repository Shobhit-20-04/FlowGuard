"""
FlowGuard Physical PCAP Packet-Level Validation Runner
=====================================================

Audits data/raw/CIC-IDS2017/pcap/ and data/raw/CSE-CIC-IDS2018/pcap/.
If no real PCAP files are present, marks real-PCAP validation BLOCKED
and writes honest BLOCKED manifests without substituting CSV data.
When real PCAP files are present, runs the complete ground-truth pipeline:
  Original PCAP -> Full-capture flow export -> Physical packet sampling ->
  Sampled flow export & matching -> SDUM reconstruction -> Error vs ground truth.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.sampling.pcap_sampler import (
    export_bidirectional_flows,
    read_pcap_packets,
    sample_packets,
    sha256_pcap,
)
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

PCAP_DIRS = {
    "CIC-IDS2017": Path("data/raw/CIC-IDS2017/pcap"),
    "CSE-CIC-IDS2018": Path("data/raw/CSE-CIC-IDS2018/pcap"),
}
MANIFEST_PATH = Path("data/manifests/PCAP_EXPERIMENT_MANIFEST.csv")
OUT_DIR = Path("experiments/results_pcap")
DEF02_OUT_DIR = Path("results/def02")


def evaluate_pcap_file(
    pcap_path: Path,
    seed: int = 42,
    sdum_train_df: pd.DataFrame = None,
) -> Dict[str, pd.DataFrame]:
    """
    Runs the complete physical PCAP validation pipeline on a single .pcap file.
    """
    meta, pkts = read_pcap_packets(pcap_path)
    df_orig = export_bidirectional_flows(pkts)
    if len(df_orig) == 0:
        raise ValueError(f"No valid bidirectional IPv4 TCP/UDP flows exported from {pcap_path}.")

    feat_cols = ["protocol", "flow_duration", "total_fwd_packets", "total_bwd_packets", "total_fwd_bytes", "total_bwd_bytes", "flow_iat_mean", "flow_iat_std"]
    train_src = sdum_train_df if sdum_train_df is not None else df_orig[feat_cols]
    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed).fit(train_src)

    mechanisms = [
        ("bernoulli", 0.20, {"sampling_rate": 0.20}),
        ("bernoulli", 0.05, {"sampling_rate": 0.05}),
        ("periodic", 0.10, {"periodic_interval": 10}),
        ("asymmetric", 0.11, {"forward_rate": 0.20, "backward_rate": 0.02}),
        ("gilbert_elliott", 0.85, {"loss_rate": 0.15, "burst_length": 3.0}),
    ]

    pkt_rows: List[Dict[str, Any]] = []
    match_rows: List[Dict[str, Any]] = []
    rec_rows: List[Dict[str, Any]] = []

    orig_counts = df_orig.groupby("flow_5tuple").size().to_dict()

    for mech, target_ret, kwargs in mechanisms:
        kept = sample_packets(pkts, mechanism=mech, seed=seed, **kwargs)
        pkt_rows.append({
            "pcap_file": pcap_path.name,
            "mechanism": mech,
            "target_retention": target_ret,
            "original_packets": len(pkts),
            "retained_packets": len(kept),
            "achieved_retention": float(len(kept) / max(1, len(pkts))),
        })
        df_samp = export_bidirectional_flows(kept)
        samp_counts = df_samp.groupby("flow_5tuple").size().to_dict() if len(df_samp) > 0 else {}
        matched = sum(1 for k, c in samp_counts.items() if k in orig_counts and c == 1)
        split = sum(1 for k, c in samp_counts.items() if k in orig_counts and c > 1)
        unobs = sum(1 for k in orig_counts if k not in samp_counts)
        match_rows.append({
            "pcap_file": pcap_path.name, "mechanism": mech, "target_retention": target_ret,
            "original_flows": len(df_orig), "sampled_flows": len(df_samp),
            "exact_matched_5tuples": matched, "split_5tuples": split, "unobserved_5tuples": unobs,
        })

        if len(df_samp) > 0:
            merged = df_orig.merge(df_samp, on="flow_5tuple", suffixes=("_orig", "_samp"), how="inner")
            if len(merged) > 0:
                X_deg = pd.DataFrame({c: merged[f"{c}_samp"].values for c in feat_cols})
                sdum.rng = np.random.default_rng(seed + 1)
                ens = sdum.reconstruct_flow_ensemble(X_deg, sampling_rate=max(0.01, target_ret), n_mc_samples=20)
                for f_name in ["total_fwd_packets", "total_bwd_packets", "total_fwd_bytes", "flow_duration", "flow_iat_mean"]:
                    y_true = merged[f"{f_name}_orig"].values.astype(float)
                    y_pred = np.mean(np.stack([d[f_name].values.astype(float) for d in ens], axis=1), axis=1)
                    rec_rows.append({
                        "pcap_file": pcap_path.name, "mechanism": mech, "target_retention": target_ret,
                        "feature": f_name, "n_matched": len(merged),
                        "mae": float(np.mean(np.abs(y_pred - y_true))),
                        "rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
                    })

    return {
        "packet_metrics": pd.DataFrame(pkt_rows),
        "flow_matching": pd.DataFrame(match_rows),
        "reconstruction": pd.DataFrame(rec_rows),
        "parser_meta": pd.DataFrame([meta]),
    }


def main() -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEF02_OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, object]] = []
    discovered_pcaps: List[tuple] = []

    for ds_name, pdir in PCAP_DIRS.items():
        pcaps = sorted([p for p in pdir.rglob("*") if p.is_file() and p.suffix.lower() in (".pcap", ".pcapng")])
        if not pcaps:
            manifest_rows.append({
                "dataset_name": ds_name, "pcap_file": "NONE_PRESENT", "file_size_bytes": 0,
                "sha256_hash": "", "packet_count": 0, "linktype": "", "status": "BLOCKED_NO_PCAP_FILES",
            })
        else:
            for p in pcaps:
                meta, pkts = read_pcap_packets(p)
                manifest_rows.append({
                    "dataset_name": ds_name, "pcap_file": str(p).replace("\\", "/"),
                    "file_size_bytes": meta["file_size_bytes"], "sha256_hash": sha256_pcap(p),
                    "packet_count": len(pkts), "linktype": meta["linktype"], "status": "VERIFIED_LOCAL",
                })
                discovered_pcaps.append((ds_name, p))

    pd.DataFrame(manifest_rows).to_csv(MANIFEST_PATH, index=False)

    if not discovered_pcaps:
        for out_dir in (OUT_DIR, DEF02_OUT_DIR):
            pd.DataFrame([{
                "status": "BLOCKED",
                "reason": "0 .pcap/.pcapng files in data/raw/CIC-IDS2017/pcap/ and data/raw/CSE-CIC-IDS2018/pcap/ (smallest S3 pcap.zip is 36.75 GB)",
                "original_flows": 0, "sampled_flows": 0, "matched_flows": 0, "split_flows": 0, "unmatched_flows": 0,
            }]).to_csv(out_dir / "FLOW_MATCHING_AUDIT.csv", index=False)
            pd.DataFrame([{
                "status": "BLOCKED", "mechanism": "NONE", "sampling_rate": "",
                "original_packets": 0, "retained_packets": 0, "packet_retention_ratio": "",
            }]).to_csv(out_dir / "PACKET_LEVEL_METRICS.csv", index=False)
            pd.DataFrame([{
                "status": "BLOCKED", "feature": "NONE", "mae": "", "rmse": "",
            }]).to_csv(out_dir / "FLOW_RECONSTRUCTION_METRICS.csv", index=False)
        print("PCAP validation status: BLOCKED (0 PCAP files present). Honest BLOCKED manifests written.")
        return

    all_pkt, all_match, all_rec = [], [], []
    for _, p in discovered_pcaps:
        res = evaluate_pcap_file(p, seed=42)
        all_pkt.append(res["packet_metrics"])
        all_match.append(res["flow_matching"])
        all_rec.append(res["reconstruction"])

    for out_dir in (OUT_DIR, DEF02_OUT_DIR):
        pd.concat(all_pkt, ignore_index=True).to_csv(out_dir / "PACKET_LEVEL_METRICS.csv", index=False)
        pd.concat(all_match, ignore_index=True).to_csv(out_dir / "FLOW_MATCHING_AUDIT.csv", index=False)
        pd.concat(all_rec, ignore_index=True).to_csv(out_dir / "FLOW_RECONSTRUCTION_METRICS.csv", index=False)
    print(f"Completed physical PCAP validation across {len(discovered_pcaps)} capture(s).")


if __name__ == "__main__":
    main()
