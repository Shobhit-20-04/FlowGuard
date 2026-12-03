# FlowGuard — Real-World Dataset Acquisition Instructions

This guide documents the official acquisition, storage, and provenance verification workflow for **CIC-IDS2017** and **CSE-CIC-IDS2018** in FlowGuard.

> **Important:** Raw datasets (`data/raw/*/incoming/*`, `data/raw/*/flow_csv/*`, `data/raw/*/pcap/*`, `data/raw/*/metadata/*`) are strictly excluded by `.gitignore` and must **never** be pushed to GitHub.

---

## 1. Directory Layout

```text
data/
├── manifests/
│   └── DATASET_PROVENANCE_MANIFEST.csv
└── raw/
    ├── CIC-IDS2017/
    │   ├── incoming/     # Place manually downloaded ZIP/CSV archives here
    │   ├── flow_csv/     # Extracted labeled CICFlowMeter CSVs
    │   ├── pcap/         # Optional raw PCAPs (do not download initially)
    │   └── metadata/     # Checksums, notes, readme files
    └── CSE-CIC-IDS2018/
        ├── incoming/     # Temporary/incoming staging
        ├── flow_csv/     # Official processed flow CSVs from AWS S3
        ├── pcap/         # Optional raw PCAPs (do not download initially)
        └── metadata/     # S3 object metadata & checksums
```

---

## 2. CSE-CIC-IDS2018 (Official Public AWS S3 Bucket)

- **Official Page:** https://www.unb.ca/cic/datasets/ids-2018.html
- **Public S3 Bucket:** `s3://cse-cic-ids2018/` (Region: `ca-central-1`)
- **Processed Flow CSV Prefix:** `Processed Traffic Data for ML Algorithms/` (10 CSV files, ~6.41 GB total)

### Option A: Using FlowGuard's Resumable Acquisition Script (Recommended)
```bash
# List available processed flow CSVs and sizes
python scripts/acquire_datasets.py --list-2018

# Download all 10 processed flow CSVs (resumable, duplicate-safe, SHA-256 verified)
python scripts/acquire_datasets.py --download-2018
```
The script automatically uses `aws s3 cp --no-sign-request --region ca-central-1` if AWS CLI v2 is installed, or falls back to resumable IPv4 HTTPS transfer via `curl -4 -C -`.

### Option B: Direct AWS CLI v2 Command
```bash
aws s3 sync "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" \
  data/raw/CSE-CIC-IDS2018/flow_csv/ \
  --no-sign-request --region ca-central-1
```

---

## 3. CIC-IDS2017 (Manual Official Portal Download)

- **Official Page:** https://www.unb.ca/cic/datasets/ids-2017.html
- **Official Download Portal:** https://cicresearch.ca/CICDataset/CIC-IDS-2017/

Because CIC-IDS2017 is distributed via the official UNB/CIC web portal, **do not** use automated scraping or bypass access controls:
1. Visit https://www.unb.ca/cic/datasets/ids-2017.html or https://cicresearch.ca/CICDataset/CIC-IDS-2017/.
2. Download **`MachineLearningCSV.zip`** (labeled flow CSVs, 8 daily files) — do not download the full PCAP archives initially.
3. Place the downloaded archive into:
   `data/raw/CIC-IDS2017/incoming/MachineLearningCSV.zip`
4. Extract the 8 CSV files into:
   `data/raw/CIC-IDS2017/flow_csv/`
   Expected CSV filenames (`flowguard/data/real_datasets.py`):
   - `Monday-WorkingHours.pcap_ISCX.csv`
   - `Tuesday-WorkingHours.pcap_ISCX.csv`
   - `Wednesday-workingHours.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
   - `Friday-WorkingHours-Morning.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

---

## 4. Provenance Manifest Regeneration

After placing or downloading files, regenerate `data/manifests/DATASET_PROVENANCE_MANIFEST.csv` with actual SHA-256 hashes and byte sizes:
```bash
python scripts/acquire_datasets.py --manifest-only
```
