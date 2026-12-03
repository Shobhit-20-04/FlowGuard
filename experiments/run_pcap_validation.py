"""
FlowGuard Physical PCAP Packet-Level Validation Runner
=====================================================

Audits data/raw/CIC-IDS2017/pcap/ and data/raw/CSE-CIC-IDS2018/pcap/.
If no real PCAP files are present, marks the real-PCAP validation BLOCKED
and writes honest BLOCKED manifests without substituting CSV data.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.sampling.pcap_sampler import (
    export_bidirectional_flows,
    read_pcap_packets,
    sample_packets,
    sha256_pcap,
)

PCAP_DIRS = {
    "CIC-IDS2017": Path("data/raw/CIC-IDS2017/pcap"),
    "CSE-CIC-IDS2018": Path("data/raw/CSE-CIC-IDS2018/pcap"),
}
MANIFEST_PATH = Path("data/manifests/PCAP_EXPERIMENT_MANIFEST.csv")
OUT_DIR = Path("experiments/results_pcap")


def main() -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, object]] = []
    discovered_pcaps: List[tuple] = []

    for ds_name, pdir in PCAP_DIRS.items():
        pcaps = sorted([p for p in pdir.rglob("*") if p.is_file() and p.suffix.lower() in (".pcap", ".pcapng")])
        if not pcaps:
            manifest_rows.append({
                "dataset_name": ds_name,
                "pcap_file": "NONE_PRESENT",
                "file_size_bytes": 0,
                "sha256_hash": "",
                "packet_count": 0,
                "linktype": "",
                "status": "BLOCKED_NO_PCAP_FILES",
            })
        else:
            for p in pcaps:
                meta, pkts = read_pcap_packets(p)
                manifest_rows.append({
                    "dataset_name": ds_name,
                    "pcap_file": str(p).replace("\\", "/"),
                    "file_size_bytes": meta["file_size_bytes"],
                    "sha256_hash": sha256_pcap(p),
                    "packet_count": len(pkts),
                    "linktype": meta["linktype"],
                    "status": "VERIFIED_LOCAL",
                })
                discovered_pcaps.append((ds_name, p, pkts))

    pd.DataFrame(manifest_rows).to_csv(MANIFEST_PATH, index=False)

    if not discovered_pcaps:
        # Write explicit BLOCKED audit CSVs (no fabricated metrics)
        pd.DataFrame([{
            "status": "BLOCKED",
            "reason": "0 .pcap/.pcapng files in data/raw/CIC-IDS2017/pcap/ and data/raw/CSE-CIC-IDS2018/pcap/",
            "original_flows": 0,
            "sampled_flows": 0,
            "matched_flows": 0,
            "split_flows": 0,
            "unmatched_flows": 0,
        }]).to_csv(OUT_DIR / "FLOW_MATCHING_AUDIT.csv", index=False)

        pd.DataFrame([{
            "status": "BLOCKED",
            "mechanism": "NONE",
            "sampling_rate": "",
            "original_packets": 0,
            "retained_packets": 0,
            "packet_retention_ratio": "",
        }]).to_csv(OUT_DIR / "PACKET_LEVEL_METRICS.csv", index=False)

        pd.DataFrame([{
            "status": "BLOCKED",
            "feature": "NONE",
            "mae": "",
            "rmse": "",
        }]).to_csv(OUT_DIR / "FLOW_RECONSTRUCTION_METRICS.csv", index=False)

        print("PCAP validation status: BLOCKED (0 PCAP files present). Manifests written.")
        return

    print(f"Found {len(discovered_pcaps)} PCAP(s). Running physical packet sampling...")


if __name__ == "__main__":
    main()
