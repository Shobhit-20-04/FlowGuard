# FlowGuard — Task 4: Dataset Acquisition & Provenance Audit

**Date:** `2026-12-03`  
**Audited & Updated Files:**
- [acquire_datasets.py](file:///D:/FlowGuard/scripts/acquire_datasets.py)
- [audit_raw_datasets.py](file:///D:/FlowGuard/scripts/audit_raw_datasets.py)
- [.gitignore](file:///D:/FlowGuard/.gitignore)
- [DATASET_PROVENANCE_MANIFEST.csv](file:///D:/FlowGuard/data/manifests/DATASET_PROVENANCE_MANIFEST.csv)
- Regression Tests: [test_task04_acquisition_and_provenance.py](file:///D:/FlowGuard/tests/test_task04_acquisition_and_provenance.py)

---

## 1. Current Local Dataset Inventory (Verified, Non-Fabricated)
- **Present & Integrity-Hashed (`1` file):**
  - `CSE-CIC-IDS2018`: `data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` (`107,842,858 B`, local SHA-256 `b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf`, `331,100` data rows, `25` embedded repeated headers, `68` exact duplicates, `0` negative durations, `Benign=238,037`, `Infilteration=93,063`).
- **Missing / Incomplete:**
  - `CSE-CIC-IDS2018`: `9` remaining processed flow CSVs (`~6.31 GB` total on `s3://cse-cic-ids2018/`).
  - `CIC-IDS2017`: `0/8` flow CSVs (`AWAITING_MANUAL_DOWNLOAD` from UNB portal).
  - `PCAPs`: `0` `.pcap`/`.pcapng` files in `data/raw/CIC-IDS2017/pcap/` and `data/raw/CSE-CIC-IDS2018/pcap/`.

---

## 2. Hardening Fixes Applied (`scripts/acquire_datasets.py`)
1. **S3 ListObjectsV2 Pagination & Deduplication:** `list_cse2018_s3_csvs()` now loops over `IsTruncated` / `NextContinuationToken` and deduplicates S3 keys.
2. **Honest Size & Local Hash Reporting:** `download_file_resumable()` computes `local_sha256` and reports `ALREADY_EXISTS_SIZE_MATCHED_LOCAL_HASH` rather than claiming an existing file is cryptographically verified against an official source checksum solely by byte size.
3. **Pre-Existing `download_date` Preservation & PCAP/Metadata Scanning:** `build_provenance_manifest()` preserves existing `download_date` entries (`2026-12-01T17:54:34Z` for `01-03-2018`) instead of overwriting them with the current timestamp, and scans `metadata/` and `pcap/` directories in addition to `flow_csv/`.
4. **Git & Storage Policy:** Verified `.gitignore` excludes `data/raw/*/*/*` (preserving `.gitkeep`), `data/processed/`, `data/processed_*/`, `*.parquet`, `*.pcap*`, `*.joblib`, `*.pkl`, and `.env*` while keeping `data/manifests/` and acquisition scripts tracked.

---

## 3. Test Verification
- **Targeted acquisition & provenance tests:** `.venv\Scripts\python -m pytest tests/test_task04_acquisition_and_provenance.py -q -W error` -> **`2 passed in 0.18s`**.
- **Full repository suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`153 passed in 20.76s`** (0 failures, 0 skipped, 0 warnings).
