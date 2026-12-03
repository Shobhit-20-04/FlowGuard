"""
FlowGuard Real Dataset Integrity, Quality & Schema Audit Script
================================================================

Recursively inspects data/raw/CIC-IDS2017/ and data/raw/CSE-CIC-IDS2018/
without modifying any raw files. Uses chunked CSV reading to handle large files safely.

Outputs:
- data/manifests/DATASET_HASH_MANIFEST.csv
- data/manifests/DATASET_SCHEMA_CATALOG.csv
- data/manifests/DATASET_LABEL_AUDIT.csv
- data/manifests/DATASET_MISSINGNESS_REPORT.csv
- data/manifests/DATASET_DUPLICATE_AUDIT.csv
"""

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from flowguard.data.schema import RAW_COLUMN_MAP

RAW_ROOTS = {
    "CIC-IDS2017": Path("data/raw/CIC-IDS2017"),
    "CSE-CIC-IDS2018": Path("data/raw/CSE-CIC-IDS2018"),
}
OUT_DIR = Path("data/manifests")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def classify_feature(col_name: str) -> str:
    cl = col_name.strip().lower()
    if cl in ("label", "target_label"):
        return "target_label"
    if any(k in cl for k in ("flow id", "src ip", "dst ip", "source ip", "destination ip", "timestamp")):
        return "identifier"
    if any(k in cl for k in ("protocol", "port", "flag", "urg", "ece", "cwe", "psh", "ack", "syn", "fin", "rst")):
        return "protocol_or_flag"
    if "win" in cl or "header" in cl or "seg size" in cl or "min_seg_size" in cl:
        return "header_or_window"
    if "iat" in cl or "duration" in cl or "active" in cl or "idle" in cl or "/s" in cl or "per_s" in cl:
        return "temporal_or_rate"
    if "pkt" in cl or "packet" in cl:
        return "packet_count_or_len"
    if "byt" in cl or "byte" in cl or "len" in cl:
        return "byte_count_or_len"
    return "other_flow_stat"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hash_rows: List[Dict[str, Any]] = []
    schema_rows: List[Dict[str, Any]] = []
    label_rows: List[Dict[str, Any]] = []
    miss_rows: List[Dict[str, Any]] = []
    dup_rows: List[Dict[str, Any]] = []
    summary_stats: Dict[str, Any] = {"datasets": {}}

    for ds_name, root in RAW_ROOTS.items():
        all_files = sorted([p for p in root.rglob("*") if p.is_file() and p.name != ".gitkeep"])
        csv_files = [p for p in all_files if p.suffix.lower() == ".csv"]
        pcap_files = [p for p in all_files if p.suffix.lower() in (".pcap", ".pcapng")]
        archive_files = [p for p in all_files if p.suffix.lower() in (".zip", ".tar", ".gz", ".7z")]

        summary_stats["datasets"][ds_name] = {
            "total_files": len(all_files),
            "csv_count": len(csv_files),
            "pcap_count": len(pcap_files),
            "archive_count": len(archive_files),
            "files": {},
        }

        for p in all_files:
            sz = p.stat().st_size
            ftype = "csv" if p in csv_files else "pcap" if p in pcap_files else "archive" if p in archive_files else "other"
            hash_rows.append({
                "dataset_name": ds_name,
                "file_path": str(p).replace("\\", "/"),
                "file_type": ftype,
                "file_size_bytes": sz,
                "sha256_hash": sha256_file(p),
                "status": "PRESENT_UNMODIFIED" if sz > 0 else "EMPTY_FILE",
            })

        for csv_path in csv_files:
            print(f"Auditing CSV: {csv_path}")
            total_rows = 0
            header_repeats = 0
            label_counter: Counter = Counter()
            proto_counter: Counter = Counter()
            missing_counts: Dict[str, int] = {}
            inf_counts: Dict[str, int] = {}
            non_numeric_counts: Dict[str, int] = {}
            neg_counts: Dict[str, int] = {}
            min_vals: Dict[str, float] = {}
            max_vals: Dict[str, float] = {}
            seen_hashes = set()
            exact_dups = 0
            ts_min, ts_max = None, None
            dur_min, dur_max = None, None
            neg_dur_rows = 0
            phys_impossible_fwd_bytes = 0

            cols: List[str] = []
            dtypes_map: Dict[str, str] = {}

            for chunk_idx, chunk in enumerate(pd.read_csv(csv_path, chunksize=50_000, low_memory=False)):
                if chunk_idx == 0:
                    cols = list(chunk.columns)
                    for c in cols:
                        dtypes_map[c] = str(chunk[c].dtype)
                        missing_counts[c] = 0
                        inf_counts[c] = 0
                        non_numeric_counts[c] = 0
                        neg_counts[c] = 0

                # Detect embedded repeated header rows (common in CSE-CIC-IDS2018)
                lbl_col = "Label" if "Label" in chunk.columns else ("label" if "label" in chunk.columns else None)
                if lbl_col is not None:
                    hdr_mask = chunk[lbl_col].astype(str).str.strip() == lbl_col
                    n_hdr = int(hdr_mask.sum())
                    if n_hdr > 0:
                        header_repeats += n_hdr
                        chunk = chunk[~hdr_mask].copy()

                total_rows += len(chunk)
                if len(chunk) == 0:
                    continue

                # Exact row duplicates via pandas hash_pandas_object
                row_h = pd.util.hash_pandas_object(chunk, index=False).values
                for h_val in row_h:
                    hv = int(h_val)
                    if hv in seen_hashes:
                        exact_dups += 1
                    else:
                        seen_hashes.add(hv)

                # Labels & Protocols
                if lbl_col is not None:
                    label_counter.update(chunk[lbl_col].fillna("<MISSING>").astype(str).tolist())
                if "Protocol" in chunk.columns:
                    proto_counter.update(chunk["Protocol"].fillna("<MISSING>").astype(str).tolist())

                # Timestamps
                if "Timestamp" in chunk.columns:
                    ts_parsed = pd.to_datetime(chunk["Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
                    valid_ts = ts_parsed.dropna()
                    if len(valid_ts) > 0:
                        cmin, cmax = valid_ts.min(), valid_ts.max()
                        ts_min = cmin if ts_min is None or cmin < ts_min else ts_min
                        ts_max = cmax if ts_max is None or cmax > ts_max else ts_max

                # Column-level missingness, inf, numeric coercion, negatives
                for c in cols:
                    s = chunk[c]
                    missing_counts[c] += int(s.isna().sum())
                    if c in ("Timestamp", lbl_col):
                        continue
                    num = pd.to_numeric(s, errors="coerce")
                    newly_nan = int(num.isna().sum() - s.isna().sum())
                    if newly_nan > 0:
                        non_numeric_counts[c] += newly_nan
                    arr = num.values
                    finite_mask = np.isfinite(arr)
                    inf_mask = np.isinf(arr)
                    inf_counts[c] += int(inf_mask.sum())
                    if finite_mask.any():
                        fvals = arr[finite_mask]
                        neg_counts[c] += int((fvals < 0).sum())
                        vmin = float(np.min(fvals))
                        vmax = float(np.max(fvals))
                        min_vals[c] = vmin if c not in min_vals else min(min_vals[c], vmin)
                        max_vals[c] = vmax if c not in max_vals else max(max_vals[c], vmax)

                # Flow Duration & physical checks
                if "Flow Duration" in chunk.columns:
                    fd = pd.to_numeric(chunk["Flow Duration"], errors="coerce")
                    fd_fin = fd[np.isfinite(fd)]
                    if len(fd_fin) > 0:
                        neg_dur_rows += int((fd_fin < 0).sum())
                        dmin, dmax = float(fd_fin.min()), float(fd_fin.max())
                        dur_min = dmin if dur_min is None or dmin < dur_min else dur_min
                        dur_max = dmax if dur_max is None or dmax > dur_max else dur_max

                if "Tot Fwd Pkts" in chunk.columns and "TotLen Fwd Pkts" in chunk.columns:
                    fp = pd.to_numeric(chunk["Tot Fwd Pkts"], errors="coerce")
                    fb = pd.to_numeric(chunk["TotLen Fwd Pkts"], errors="coerce")
                    # Check if non-zero packets have negative bytes
                    phys_impossible_fwd_bytes += int(((fp > 0) & (fb < 0)).sum())

            # Record schema catalog
            for c in cols:
                c_min = min_vals.get(c, None)
                c_max = max_vals.get(c, None)
                is_const = (c_min is not None and c_max is not None and c_min == c_max)
                schema_rows.append({
                    "dataset_name": ds_name,
                    "file_name": csv_path.name,
                    "column_name": c,
                    "raw_dtype": dtypes_map[c],
                    "feature_category": classify_feature(c),
                    "in_flowguard_raw_map": c.strip() in RAW_COLUMN_MAP or c in RAW_COLUMN_MAP,
                    "min_value": "" if c_min is None else c_min,
                    "max_value": "" if c_max is None else c_max,
                    "is_constant": is_const,
                    "negative_count": neg_counts[c],
                })
                miss_rows.append({
                    "dataset_name": ds_name,
                    "file_name": csv_path.name,
                    "column_name": c,
                    "total_data_rows": total_rows,
                    "missing_count": missing_counts[c],
                    "infinite_count": inf_counts[c],
                    "non_numeric_coerce_errors": non_numeric_counts[c],
                })

            for lbl, cnt in sorted(label_counter.items()):
                norm = "BENIGN" if lbl.strip().lower() == "benign" else ("MISSING" if lbl == "<MISSING>" else "ATTACK")
                label_rows.append({
                    "dataset_name": ds_name,
                    "file_name": csv_path.name,
                    "raw_label": repr(lbl),
                    "normalized_binary": norm,
                    "count": cnt,
                    "has_whitespace_issue": (lbl != lbl.strip()),
                })

            dup_rows.append({
                "dataset_name": ds_name,
                "file_name": csv_path.name,
                "total_data_rows": total_rows,
                "embedded_header_rows": header_repeats,
                "exact_duplicate_rows": exact_dups,
                "duplicate_rate_pct": round(100.0 * exact_dups / max(1, total_rows), 4),
            })

            summary_stats["datasets"][ds_name]["files"][csv_path.name] = {
                "data_rows": total_rows,
                "embedded_header_rows": header_repeats,
                "columns": len(cols),
                "exact_duplicate_rows": exact_dups,
                "protocol_distribution": dict(proto_counter),
                "timestamp_min": str(ts_min) if ts_min is not None else None,
                "timestamp_max": str(ts_max) if ts_max is not None else None,
                "flow_duration_min": dur_min,
                "flow_duration_max": dur_max,
                "negative_duration_rows": neg_dur_rows,
                "phys_impossible_fwd_bytes": phys_impossible_fwd_bytes,
                "label_distribution": dict(label_counter),
            }

    pd.DataFrame(hash_rows).to_csv(OUT_DIR / "DATASET_HASH_MANIFEST.csv", index=False)
    pd.DataFrame(schema_rows).to_csv(OUT_DIR / "DATASET_SCHEMA_CATALOG.csv", index=False)
    pd.DataFrame(label_rows).to_csv(OUT_DIR / "DATASET_LABEL_AUDIT.csv", index=False)
    pd.DataFrame(miss_rows).to_csv(OUT_DIR / "DATASET_MISSINGNESS_REPORT.csv", index=False)
    pd.DataFrame(dup_rows).to_csv(OUT_DIR / "DATASET_DUPLICATE_AUDIT.csv", index=False)

    with open(OUT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    print("Audit complete. Wrote CSVs and audit_summary.json to data/manifests/")


if __name__ == "__main__":
    main()
