# FlowGuard — Real Dataset Integrity, Quality & Schema Audit Report

**Audit Date:** `2026-12-01`  
**Audit Script:** [audit_raw_datasets.py](file:///D:/FlowGuard/scripts/audit_raw_datasets.py)  
**Reproduce Command:** `.venv\Scripts\python scripts/audit_raw_datasets.py`  
**Raw Data Integrity Policy:** Zero modifications performed on any raw file.

---

## 1. Recursive Raw Inventory

| Dataset | CSV Files | PCAP Files | Archives | Logs | Status |
|:---|:---:|:---:|:---:|:---:|:---|
| **CIC-IDS2017** (`data/raw/CIC-IDS2017/`) | 0 | 0 | 0 | 0 | **BLOCKED** (`AWAITING_MANUAL_DOWNLOAD`) |
| **CSE-CIC-IDS2018** (`data/raw/CSE-CIC-IDS2018/`) | 1 | 0 | 0 | 0 | **PARTIAL_ACQUISITION** (1 of 10 S3 CSVs local) |

- **Audited File:** `data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`
  - **Size:** `107,842,858` bytes (`102.85 MB`)
  - **SHA-256:** `b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf`
- **PCAP Integrity:** **0** `.pcap`/`.pcapng` files exist under `data/raw/`. Packet-level PCAP integrity inspection is **NOT APPLICABLE / BLOCKED** (packet-level validity is not inferred from CSVs).

---

## 2. Chunked CSV Inspection (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`)

Audited in `50,000`-row chunks (`audit_summary.json`):
- **Data Rows:** `331,100`
- **Embedded Repeated Header Rows:** `25` rows where `Label == "Label"` (causes `pandas.read_csv` to infer `str`/`object` dtypes across all 79 numeric columns if not stripped prior to parsing!).
- **Columns:** `80`
- **Exact Duplicate Data Rows:** `68` (`0.0205%`)
- **Timestamp Range:** `2018-03-01 01:00:00` to `2018-03-01 12:59:59`
- **Flow Duration Range:** `0.0` to `119,999,992.0` microseconds (~120s CICFlowMeter active timeout; `0` negative durations)
- **Protocol Distribution:** TCP (`6`): `212,899` (`64.30%`), UDP (`17`): `111,052` (`33.54%`), HOPOPT/Other (`0`): `7,149` (`2.16%`)

---

## 3. Label Audit

| Raw Label | Whitespace/Case Issue | Normalized Binary | Row Count | Share |
|:---|:---:|:---|---:|---:|
| `'Benign'` | No | `BENIGN` | `238,037` | `71.89%` |
| `'Infilteration'` | CIC spelling (`Infilteration`) | `ATTACK` | `93,063` | `28.11%` |

- **Missing/Unknown Labels:** `0` (excluding the 25 embedded header rows).

---

## 4. Feature Quality & Physical Validity Audit

1. **Missing & Infinite Values (`DATASET_MISSINGNESS_REPORT.csv`):**
   - `Flow Byts/s`: `1,834` `NaN` + `1,085` `Inf` values (total `2,919` non-finite rows).
   - `Flow Pkts/s`: `0` `NaN` + `2,919` `Inf` values (caused by `Flow Duration == 0.0`).
   - All other 78 columns: `0` `NaN`, `0` `Inf`, `0` non-numeric coerce errors after stripping the 25 embedded headers.
2. **Constant Zero Columns (8 columns):**
   `Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Byts/b Avg`, `Fwd Pkts/b Avg`, `Fwd Blk Rate Avg`, `Bwd Byts/b Avg`, `Bwd Pkts/b Avg`, `Bwd Blk Rate Avg` are identically `0.0`.
3. **Negative Sentinel Values (2 columns):**
   - `Init Fwd Win Byts`: `118,201` rows with `-1.0` (CICFlowMeter sentinel for absent TCP window, e.g., UDP/HOPOPT).
   - `Init Bwd Win Byts`: `159,458` rows with `-1.0`.
   - Packet counts (`Tot Fwd Pkts`, `Tot Bwd Pkts`) and byte counts (`TotLen Fwd Pkts`, `TotLen Bwd Pkts`): `0` negative values, `0` physically impossible `pkts > 0 & bytes < 0` rows.
4. **Leakage-Prone Identifiers:**
   `Timestamp` (`str`) and `Dst Port` (`int/str`) are present; `Flow ID`, `Src IP`, `Dst IP`, and `Src Port` are already absent from this CSE-CIC-IDS2018 ML CSV.

---

## 5. Generated Audit Artifacts (`data/manifests/`)
- [DATASET_HASH_MANIFEST.csv](file:///D:/FlowGuard/data/manifests/DATASET_HASH_MANIFEST.csv)
- [DATASET_SCHEMA_CATALOG.csv](file:///D:/FlowGuard/data/manifests/DATASET_SCHEMA_CATALOG.csv)
- [DATASET_LABEL_AUDIT.csv](file:///D:/FlowGuard/data/manifests/DATASET_LABEL_AUDIT.csv)
- [DATASET_MISSINGNESS_REPORT.csv](file:///D:/FlowGuard/data/manifests/DATASET_MISSINGNESS_REPORT.csv)
- [DATASET_DUPLICATE_AUDIT.csv](file:///D:/FlowGuard/data/manifests/DATASET_DUPLICATE_AUDIT.csv)
- [CROSS_DATASET_COMPATIBILITY.md](file:///D:/FlowGuard/docs/CROSS_DATASET_COMPATIBILITY.md)
