"""
FlowGuard Real-World Dataset Acquisition & Provenance Script
=============================================================

Supports:
1. Paginated, resumable, duplicate-safe acquisition of CSE-CIC-IDS2018 processed flow CSVs
   from the official public AWS S3 bucket (s3://cse-cic-ids2018/, region ca-central-1)
   using AWS CLI v2 (--no-sign-request) for fresh downloads or resumable HTTPS via curl.
2. Local SHA-256 hashing and provenance manifest generation (data/manifests/DATASET_PROVENANCE_MANIFEST.csv)
   for CSE-CIC-IDS2018, CIC-IDS2017, and PCAP directories without overwriting pre-existing download dates.
"""

import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set

S3_BUCKET_HTTPS = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com"
S3_BUCKET_URI = "s3://cse-cic-ids2018"
S3_REGION = "ca-central-1"
CSE_2018_PREFIX = "Processed Traffic Data for ML Algorithms/"

CSE_2018_FLOW_DIR = Path("data/raw/CSE-CIC-IDS2018/flow_csv")
CSE_2018_META_DIR = Path("data/raw/CSE-CIC-IDS2018/metadata")
CSE_2018_PCAP_DIR = Path("data/raw/CSE-CIC-IDS2018/pcap")
CIC_2017_INCOMING_DIR = Path("data/raw/CIC-IDS2017/incoming")
CIC_2017_FLOW_DIR = Path("data/raw/CIC-IDS2017/flow_csv")
CIC_2017_PCAP_DIR = Path("data/raw/CIC-IDS2017/pcap")
MANIFEST_PATH = Path("data/manifests/DATASET_PROVENANCE_MANIFEST.csv")


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def list_cse2018_s3_csvs(urlopen_fn=urllib.request.urlopen) -> List[Dict[str, object]]:
    """
    Lists all official processed-flow CSVs in s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/
    using S3 ListObjectsV2 continuation-token pagination and key deduplication.
    """
    prefix_q = urllib.parse.quote(CSE_2018_PREFIX)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    items: List[Dict[str, object]] = []
    seen_keys: Set[str] = set()
    continuation_token: Optional[str] = None

    while True:
        url = f"{S3_BUCKET_HTTPS}/?list-type=2&prefix={prefix_q}"
        if continuation_token:
            url += f"&continuation-token={urllib.parse.quote(continuation_token, safe='')}"

        with urlopen_fn(url, timeout=30) as resp:
            root = ET.fromstring(resp.read())

        for node in root.findall("s3:Contents", ns):
            key = node.find("s3:Key", ns).text
            size = int(node.find("s3:Size", ns).text)
            etag_node = node.find("s3:ETag", ns)
            etag = etag_node.text.strip('"') if etag_node is not None and etag_node.text else ""
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if key.lower().endswith(".csv") and size > 0:
                items.append({
                    "key": key,
                    "filename": os.path.basename(key),
                    "size_bytes": size,
                    "etag": etag,
                    "https_url": f"{S3_BUCKET_HTTPS}/{urllib.parse.quote(key)}",
                    "s3_uri": f"{S3_BUCKET_URI}/{key}",
                })

        is_trunc_node = root.find("s3:IsTruncated", ns)
        is_truncated = is_trunc_node is not None and (is_trunc_node.text or "").strip().lower() == "true"
        if not is_truncated:
            break
        tok_node = root.find("s3:NextContinuationToken", ns)
        if tok_node is None or not tok_node.text:
            break
        continuation_token = tok_node.text.strip()

    return sorted(items, key=lambda x: int(x["size_bytes"]))


def download_file_resumable(item: Dict[str, object], dest_dir: Path) -> Dict[str, object]:
    """
    Downloads a single S3 object using AWS CLI v2 if no partial file exists, else resumable curl.
    Never claims an existing file is cryptographically verified solely because its size matches.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / str(item["filename"])
    expected_size = int(item["size_bytes"])

    if dest_path.exists():
        cur_size = dest_path.stat().st_size
        if cur_size == expected_size:
            local_sha = compute_sha256(dest_path)
            return {
                "filename": item["filename"],
                "status": "ALREADY_EXISTS_SIZE_MATCHED_LOCAL_HASH",
                "path": str(dest_path),
                "size_bytes": expected_size,
                "local_sha256": local_sha,
                "newly_downloaded": False,
                "error": "",
            }
        if cur_size > expected_size:
            dest_path.unlink()

    aws_bin = shutil.which("aws")
    if aws_bin and not dest_path.exists():
        cmd = [
            aws_bin, "s3", "cp",
            str(item["s3_uri"]),
            str(dest_path),
            "--no-sign-request",
            "--region", S3_REGION,
        ]
    else:
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if not curl_bin:
            return {
                "filename": item["filename"],
                "status": "FAILED",
                "path": str(dest_path),
                "size_bytes": 0,
                "newly_downloaded": False,
                "error": "Neither aws CLI nor curl is installed.",
            }
        cmd = [
            curl_bin,
            "-4",
            "-C", "-",
            "-L", "-f",
            "--connect-timeout", "15",
            "--speed-limit", "1024",
            "--speed-time", "20",
            "--retry", "3",
            "--retry-delay", "5",
            "-o", str(dest_path),
            str(item["https_url"]),
        ]

    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return {
            "filename": item["filename"],
            "status": "FAILED",
            "path": str(dest_path),
            "size_bytes": dest_path.stat().st_size if dest_path.exists() else 0,
            "newly_downloaded": False,
            "error": f"Exit code {proc.returncode}",
        }

    actual_size = dest_path.stat().st_size if dest_path.exists() else 0
    if actual_size != expected_size:
        return {
            "filename": item["filename"],
            "status": "INCOMPLETE",
            "path": str(dest_path),
            "size_bytes": actual_size,
            "newly_downloaded": False,
            "error": f"Expected {expected_size} bytes, got {actual_size} bytes.",
        }

    local_sha = compute_sha256(dest_path)
    return {
        "filename": item["filename"],
        "status": "DOWNLOADED_SIZE_VERIFIED_LOCAL_HASH",
        "path": str(dest_path),
        "size_bytes": actual_size,
        "local_sha256": local_sha,
        "newly_downloaded": True,
        "error": "",
    }


def _load_existing_download_dates(manifest_path: Path) -> Dict[str, str]:
    dates: Dict[str, str] = {}
    if not manifest_path.exists():
        return dates
    try:
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                loc = row.get("extraction_location", "")
                d = row.get("download_date", "")
                if loc and d:
                    dates[loc] = d
    except Exception:
        pass
    return dates


def build_provenance_manifest(
    manifest_path: Path = MANIFEST_PATH,
    newly_downloaded_paths: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    """
    Scans raw dataset folders (CSVs, archives, metadata, PCAPs) and writes
    DATASET_PROVENANCE_MANIFEST.csv from actual local files without overwriting
    pre-existing download_date values.
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    prior_dates = _load_existing_download_dates(manifest_path)
    newly = newly_downloaded_paths or set()
    rows: List[Dict[str, str]] = []
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _resolve_date(rel_loc: str, p: Path) -> str:
        if rel_loc in newly:
            return now_iso
        if rel_loc in prior_dates:
            return prior_dates[rel_loc]
        return dt.datetime.fromtimestamp(p.stat().st_mtime, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Scan CSE-CIC-IDS2018 (CSVs, metadata, PCAPs)
    cse_files = sorted(
        [p for p in CSE_2018_FLOW_DIR.glob("*.csv") if p.is_file()]
        + ([p for p in CSE_2018_META_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"] if CSE_2018_META_DIR.exists() else [])
        + ([p for p in CSE_2018_PCAP_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"] if CSE_2018_PCAP_DIR.exists() else [])
    )
    if cse_files:
        for p in cse_files:
            rel_loc = str(p).replace("\\", "/")
            sz = p.stat().st_size
            sha = compute_sha256(p)
            rows.append({
                "dataset_name": "CSE-CIC-IDS2018",
                "official_source": f"https://www.unb.ca/cic/datasets/ids-2018.html | s3://cse-cic-ids2018/{CSE_2018_PREFIX}{p.name}",
                "download_date": _resolve_date(rel_loc, p),
                "original_archive_name": p.name,
                "file_size_bytes": str(sz),
                "sha256_hash": sha,
                "extraction_location": rel_loc,
                "license_citation": "CIC / CSE (Sharafaldin et al., ICISSP 2018) - Academic Research Use",
                "acquisition_status": "VERIFIED_LOCAL_SHA256" if sz > 0 else "EMPTY_FILE",
            })
    else:
        rows.append({
            "dataset_name": "CSE-CIC-IDS2018",
            "official_source": "https://www.unb.ca/cic/datasets/ids-2018.html | s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/",
            "download_date": "",
            "original_archive_name": "NONE_DOWNLOADED",
            "file_size_bytes": "0",
            "sha256_hash": "",
            "extraction_location": "data/raw/CSE-CIC-IDS2018/flow_csv/",
            "license_citation": "CIC / CSE (Sharafaldin et al., ICISSP 2018) - Academic Research Use",
            "acquisition_status": "NOT_ACQUIRED",
        })

    # 2. Scan CIC-IDS2017 (incoming archives, extracted flow CSVs, PCAPs)
    cic_files = sorted(
        ([p for p in CIC_2017_INCOMING_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"] if CIC_2017_INCOMING_DIR.exists() else [])
        + ([p for p in CIC_2017_FLOW_DIR.glob("*.csv") if p.is_file()] if CIC_2017_FLOW_DIR.exists() else [])
        + ([p for p in CIC_2017_PCAP_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"] if CIC_2017_PCAP_DIR.exists() else [])
    )
    if cic_files:
        for p in cic_files:
            rel_loc = str(p).replace("\\", "/")
            sz = p.stat().st_size
            sha = compute_sha256(p)
            rows.append({
                "dataset_name": "CIC-IDS2017",
                "official_source": "https://www.unb.ca/cic/datasets/ids-2017.html | https://cicresearch.ca/CICDataset/CIC-IDS-2017/",
                "download_date": _resolve_date(rel_loc, p),
                "original_archive_name": p.name,
                "file_size_bytes": str(sz),
                "sha256_hash": sha,
                "extraction_location": rel_loc,
                "license_citation": "CIC (Sharafaldin et al., ICISSP 2018) - Academic Research Use",
                "acquisition_status": "VERIFIED_LOCAL_SHA256" if sz > 0 else "EMPTY_FILE",
            })
    else:
        rows.append({
            "dataset_name": "CIC-IDS2017",
            "official_source": "https://www.unb.ca/cic/datasets/ids-2017.html | https://cicresearch.ca/CICDataset/CIC-IDS-2017/",
            "download_date": "",
            "original_archive_name": "MANUAL_PORTAL_DOWNLOAD_REQUIRED",
            "file_size_bytes": "0",
            "sha256_hash": "",
            "extraction_location": "data/raw/CIC-IDS2017/incoming/",
            "license_citation": "CIC (Sharafaldin et al., ICISSP 2018) - Academic Research Use",
            "acquisition_status": "AWAITING_MANUAL_DOWNLOAD",
        })

    fieldnames = [
        "dataset_name",
        "official_source",
        "download_date",
        "original_archive_name",
        "file_size_bytes",
        "sha256_hash",
        "extraction_location",
        "license_citation",
        "acquisition_status",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="FlowGuard Real Dataset Acquisition Tool")
    parser.add_argument("--list-2018", action="store_true", help="List CSE-CIC-IDS2018 processed CSVs in S3")
    parser.add_argument("--download-2018", action="store_true", help="Download CSE-CIC-IDS2018 processed CSVs")
    parser.add_argument("--max-files", type=int, default=0, help="Optional limit on number of smallest files to download (0 = all)")
    parser.add_argument("--manifest-only", action="store_true", help="Rebuild provenance manifest from local files")
    args = parser.parse_args()

    if args.list_2018:
        items = list_cse2018_s3_csvs()
        for it in items:
            print(f"{it['filename']:<60} {int(it['size_bytes'])/1024/1024:>8.2f} MB")
        return 0

    if args.download_2018:
        items = list_cse2018_s3_csvs()
        if args.max_files > 0:
            items = items[: args.max_files]
        failures = []
        newly_downloaded: Set[str] = set()
        for idx, it in enumerate(items, 1):
            print(f"[{idx}/{len(items)}] Acquiring {it['filename']} ({int(it['size_bytes'])/1024/1024:.2f} MB)...")
            res = download_file_resumable(it, CSE_2018_FLOW_DIR)
            print(f"   -> {res['status']} ({res['size_bytes']} bytes)")
            if res.get("newly_downloaded"):
                newly_downloaded.add(str(res["path"]).replace("\\", "/"))
            if res["status"] in ("FAILED", "INCOMPLETE"):
                failures.append(res)
                print(f"   ERROR: {res['error']}")
        build_provenance_manifest(newly_downloaded_paths=newly_downloaded)
        if failures:
            print(f"\nCompleted with {len(failures)} failure(s).")
            return 1
        print("\nAll requested CSE-CIC-IDS2018 flow CSVs acquired and verified.")
        return 0

    if args.manifest_only:
        rows = build_provenance_manifest()
        print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
