# FlowGuard — Cross-Dataset Schema Compatibility Analysis (CIC-IDS2017 vs. CSE-CIC-IDS2018)

**Evidence Basis:**
- **CSE-CIC-IDS2018:** Directly observed from `data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` (`80` columns, `331,100` data rows).
- **CIC-IDS2017:** Reference canonical mapping in [schema.py](file:///D:/FlowGuard/flowguard/data/schema.py) (`RAW_COLUMN_MAP`) and [real_datasets.py](file:///D:/FlowGuard/flowguard/data/real_datasets.py). Raw CIC-IDS2017 CSVs are **BLOCKED** (`AWAITING_MANUAL_DOWNLOAD`), so live CIC-IDS2017 row-level semantics are not yet directly verified.

---

## 1. Critical Schema & Ingestion Incompatibilities Discovered

### A. 50 / 80 CSE-CIC-IDS2018 Columns Missing from `RAW_COLUMN_MAP`
`flowguard/data/schema.py` (`RAW_COLUMN_MAP`) currently maps CIC-IDS2017 verbose CICFlowMeter v3 names, whereas CSE-CIC-IDS2018 uses abbreviated CICFlowMeter v4 names. **50 of 80** columns in `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` do not match `RAW_COLUMN_MAP`:

| Canonical FlowGuard Name | CIC-IDS2017 (`RAW_COLUMN_MAP`) | CSE-CIC-IDS2018 (Observed CSV) | Impact if Unmapped |
|:---|:---|:---|:---|
| `total_fwd_packets` | `Total Fwd Packets` | `Tot Fwd Pkts` | SDUM/Simulator cannot locate `total_fwd_packets`! |
| `total_bwd_packets` | `Total Backward Packets` | `Tot Bwd Pkts` | SDUM/Simulator cannot locate `total_bwd_packets`! |
| `total_fwd_bytes` | `Total Length of Fwd Packets` | `TotLen Fwd Pkts` | Compound Gamma volume reconstruction fails! |
| `total_bwd_bytes` | `Total Length of Bwd Packets` | `TotLen Bwd Pkts` | Compound Gamma volume reconstruction fails! |
| `flow_bytes_per_s` | `Flow Bytes/s` | `Flow Byts/s` | Dynamic rate recalculation mismatch |
| `flow_packets_per_s` | `Flow Packets/s` | `Flow Pkts/s` | Dynamic rate recalculation mismatch |
| `init_win_bytes_fwd` | `Init_Win_bytes_forward` | `Init Fwd Win Byts` | Window-size exclusion guard risk |
| `init_win_bytes_bwd` | `Init_Win_bytes_backward` | `Init Bwd Win Byts` | Window-size exclusion guard risk |
| `fwd_iat_total` / `bwd_iat_total` | `Fwd IAT Total` / `Bwd IAT Total` | `Fwd IAT Tot` / `Bwd IAT Tot` | Temporal feature mismatch |
| `subflow_fwd_packets` / `bytes` | `Subflow Fwd Packets` / `Bytes` | `Subflow Fwd Pkts` / `Byts` | Physical constraint mismatch |

### B. Embedded Header Rows in CSE-CIC-IDS2018
`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` contains **25 embedded header rows** (`Label == "Label"`), forcing `pandas.read_csv()` to load all numeric columns as `str`/`object`. `RealDatasetPipeline.load_and_standardize_csv()` must explicitly filter `df[label_col] != label_col` before numeric coercion.

### C. Identifier & Filename Differences
- **Identifiers:** CSE-CIC-IDS2018 ML CSVs already omit `Flow ID`, `Src IP`, `Dst IP`, `Src Port` (retaining only `Dst Port`, `Protocol`, `Timestamp`). CIC-IDS2017 `TrafficLabelling` CSVs include `Flow ID`, `Source IP`, `Destination IP`, `Source Port`.
- **Filenames:** `flowguard/data/real_datasets.py` (`CSE_CIC_IDS_2018_FILES`) expects `03-01-2018.csv`, whereas the official AWS S3 bucket stores `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`.

### D. Label Case & Spelling Differences
- **CIC-IDS2017:** Uses uppercase `'BENIGN'`.
- **CSE-CIC-IDS2018:** Uses title-case `'Benign'` and CIC typo `'Infilteration'`. (`normalize_attack_label()` handles `'benign'` case-insensitively, so both map cleanly to `'BENIGN'` / `'ATTACK'`).

### E. Negative Sentinel Values
- CSE-CIC-IDS2018 encodes absent TCP windows as `-1` (`Init Fwd Win Byts`: `118,201` rows; `Init Bwd Win Byts`: `159,458` rows). Preprocessing must preserve `-1` as a valid sentinel or impute separately without treating it as a physical byte count.
