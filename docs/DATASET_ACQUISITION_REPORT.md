# FlowGuard — Real-World Dataset Acquisition Report

**Workspace:** `D:\FlowGuard`  
**Date (UTC):** `2026-12-01T17:54:34Z`  
**Disk Capacity (`D:\`):** `127.17 GB` free (`98.82 GB` used)  

---

## 1. Environment & Tooling Inspection
- **AWS CLI v2 (`aws`):** Not installed on host.
- **HTTPS Transfer (`curl.exe 8.23.0`):** Available and used with `-4 -C - -L -f --speed-limit 1024 --speed-time 20` for resumable, duplicate-safe anonymous S3 HTTPS downloads.
- **Reusable Acquisition Script:** [acquire_datasets.py](file:///D:/FlowGuard/scripts/acquire_datasets.py)

---

## 2. Directory Structure Created
All required raw storage and manifest directories were created without modifying existing `data/processed/` files:
- `data/raw/CIC-IDS2017/{incoming,flow_csv,pcap,metadata}/`
- `data/raw/CSE-CIC-IDS2018/{incoming,flow_csv,pcap,metadata}/`
- `data/manifests/`

---

## 3. Acquisition Status Summary

### A. CSE-CIC-IDS2018 (`s3://cse-cic-ids2018/`, region `ca-central-1`)
- **Prefix Inspected:** `Processed Traffic Data for ML Algorithms/` (10 official labeled flow CSVs, `6.41 GB` total; PCAP prefix `Original Network Traffic and Log data/` intentionally excluded).
- **Files Actually Downloaded & Verified:** **1 of 10** (smallest file downloaded to validate end-to-end resumable transfer, byte-size check, and SHA-256 hashing; remaining 9 files not downloaded yet due to ~274 KB/s host bandwidth to `ca-central-1`):
  - `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`
    - **Location:** `data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`
    - **Size:** `107,842,858` bytes (`102.85 MB`)
    - **SHA-256:** `b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf`
    - **Status:** `VERIFIED_LOCAL`
- **Remaining 9 Files (Ready for Resumable Acquisition via `python scripts/acquire_datasets.py --download-2018`):**
  - `Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv` (`199.56 MB`)
  - `Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv` (`313.66 MB`)
  - `Friday-16-02-2018_TrafficForML_CICFlowMeter.csv` (`318.26 MB`)
  - `Friday-02-03-2018_TrafficForML_CICFlowMeter.csv` (`336.04 MB`)
  - `Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv` (`341.63 MB`)
  - `Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv` (`358.53 MB`)
  - `Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv` (`364.91 MB`)
  - `Friday-23-02-2018_TrafficForML_CICFlowMeter.csv` (`365.11 MB`)
  - `Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv` (`3867.08 MB`)

### B. CIC-IDS2017 (`https://www.unb.ca/cic/datasets/ids-2017.html`)
- **Files Downloaded:** **0** (`AWAITING_MANUAL_DOWNLOAD`).
- **Action Required:** Manually download `MachineLearningCSV.zip` from `https://cicresearch.ca/CICDataset/CIC-IDS-2017/` into `data/raw/CIC-IDS2017/incoming/` and extract CSVs into `data/raw/CIC-IDS2017/flow_csv/`.

---

## 4. Git Protection & Validation
- Updated [.gitignore](file:///D:/FlowGuard/.gitignore) with narrow rules (`data/raw/*/incoming/*`, `data/raw/*/flow_csv/*`, `data/raw/*/pcap/*`, `data/raw/*/metadata/*`, `!data/raw/*/*/.gitkeep`).
- Verified via `git check-ignore` that `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` is ignored while `data/manifests/DATASET_PROVENANCE_MANIFEST.csv` is trackable.
- **Total Raw Storage Used:** `107,842,858` bytes (`102.85 MB`).
- **Failed/Incomplete Downloads:** `0` remaining (an earlier interrupted partial file was cleaned up prior to the verified download).
- **Duplicate Archives:** `0`.
