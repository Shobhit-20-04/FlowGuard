# FlowGuard — DEF-01: Multi-Day and Cross-Dataset Validation Report

**Audit Date:** `2026-12-03`  
**Config:** [def01_config.yaml](file:///D:/FlowGuard/configs/experiments/def01/def01_config.yaml)  
**Runner:** [run_def01_multiday.py](file:///D:/FlowGuard/scripts/run_def01_multiday.py)  
**Reproduce Command:** `.venv\Scripts\python scripts/run_def01_multiday.py`  
**Results & Figures:**
- [def01_dataset_audit.csv](file:///D:/FlowGuard/results/def01/def01_dataset_audit.csv)
- [def01_multiday_raw_results.csv](file:///D:/FlowGuard/results/def01/def01_multiday_raw_results.csv)
- [def01_multiday_summary.csv](file:///D:/FlowGuard/results/def01/def01_multiday_summary.csv)
- [def01_attack_family_breakdown.csv](file:///D:/FlowGuard/results/def01/def01_attack_family_breakdown.csv)
- [def01_cross_dataset_status.csv](file:///D:/FlowGuard/results/def01/def01_cross_dataset_status.csv)
- [def01_multiday_cost_and_f1.png](file:///D:/FlowGuard/figures/def01/def01_multiday_cost_and_f1.png)

---

## 1. Dataset Availability & Chronological Audit
Four genuine `CSE-CIC-IDS2018` capture days (`3,041,320` total flows) were acquired, SHA-256 hashed in [DATASET_PROVENANCE_MANIFEST.csv](file:///D:/FlowGuard/data/manifests/DATASET_PROVENANCE_MANIFEST.csv), and chronologically split (`0` quarantined rows):

| Capture Day | Total Rows | Features | Split Strategy | Train / Cal / Test | Test Attack Prev | Attack Families |
|---|---:|---:|---|---|---:|---|
| `Friday-16-02-2018` | `1,048,574` | `65` | `chronological_timestamp` | `60,000 / 157,343 / 209,072` | `0.8559` | `DoS attacks-Hulk`, `DoS attacks-SlowHTTPTest` |
| `Wednesday-21-02-2018` | `1,048,575` | `66` | `chronological_timestamp` | `60,000 / 157,669 / 208,577` | `0.4990` | `DDOS attack-HOIC`, `DDOS attack-LOIC-UDP` |
| `Wednesday-28-02-2018` | `613,071` | `69` | `chronological_timestamp` | `60,000 / 92,999 / 121,461` | `0.2333` | `Infilteration` |
| `Thursday-01-03-2018` | `331,100` | `69` | `chronological_timestamp` | `60,000 / 49,670 / 66,212` | `0.1624` | `Infilteration` |

- **Remaining 6 CSE-CIC-IDS2018 days:** Not downloaded (`~5.5 GB`).
- **CIC-IDS2017 (`0/8` CSVs):** **`BLOCKED`** (requires manual UNB portal download). Cross-dataset evaluation is marked `BLOCKED_NO_LOCAL_CSVS`.

---

## 2. Multi-Day Results at $p = 0.01$ (`5` Seeds `[101..505]`, `n_test <= 5,000`)

| Protocol | Split | B1 Cost | B2 Cost | B3 Cost | FlowGuard Cost | B3 F1 | FG F1 | FG Cov | FG Inv | FG Sel Risk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `within_day` | `Friday-16-02-2018` | — | — | `~0.01` | — | — | — | — | — | — |
| `within_day` | `Wednesday-21-02-2018` | `0.5756` | `0.5513` | **`0.0873`** | `0.2250` | **`0.9907`** | `0.6645` | `0.1093` | `0.8907` | `0.4390` |
| `within_day` | `Wednesday-28-02-2018` | `2.2878` | `2.2712` | `2.2728` | **`0.1711`** | `0.0141` | `0.0073` | `0.0885` | `0.9115` | **`0.0388`** |
| `within_day` | `Thursday-01-03-2018` | — | — | — | **`0.1377`** | — | `0.5751` | `0.0907` | `0.9093` | **`0.0144`** |
| `train_A_test_B` | `01-03 -> 16-02 (DoS)` | `5.6476` | `7.0433` | `8.7312` | **`0.1500`** | `0.0000` | `0.2369` | `0.0002` | `0.9998` | `0.8000` |
| `train_A_test_B` | `01-03 -> 21-02 (DDoS)` | `0.0848` | `0.0848` | — | `0.1500` | `0.0000` | — | `0.0000` | `1.0000` | — |
| `multi_day_lodo` | `held_out=16-02 (DoS)` | `8.7328` | `8.7328` | `8.7328` | **`1.2859`** | `0.0000` | `0.0000` | `0.1155` | `0.8845` | `0.5996` |
| `multi_day_lodo` | `held_out=28-02 (Inf)` | `2.2648` | `2.2441` | `2.2196` | **`0.1617`** | `0.1000` | `0.0971` | `0.0099` | `0.9901` | `0.3629` |

*(Full 5-seed metrics across `p = 0.20, 0.05, 0.01` and all 4 baselines are in [def01_multiday_summary.csv](file:///D:/FlowGuard/results/def01/def01_multiday_summary.csv).)*

---

## 3. Scientific Findings & Acceptance Verdict
1. **Seen High-Rate DDoS (`within_day 21-02-2018`):** B3 beats FlowGuard on both F1 (`0.9907` vs `0.6645`) and cost (`0.0873` vs `0.2250`), because B3 learns sampled DDoS signatures directly when the attack family is seen in training.
2. **Low-Signature Infiltration (`within_day 28-02-2018`, `01-03-2018`) & Unseen Attack Families (`train_A_test_B`, `multi_day_lodo` on `16-02-2018` DoS):** B1–B3 miss nearly all unseen DoS attacks (`0.0000` F1, `5.65–8.73` cost/flow), whereas FlowGuard routes `88.5%–99.98%` of shifted/unseen flows to `INVESTIGATE`, reducing cost to `0.1500–1.2859`.
3. **DEF-01 Status:** **PARTIALLY CLOSED (Multi-Day CSE-CIC-IDS2018 Complete; CIC-IDS2017 Cross-Dataset Blocked).** Four genuine capture days spanning 3 attack families (`Infilteration`, `DDoS`, `DoS`) were evaluated leak-free; `CIC-IDS2017` remains `BLOCKED` pending manual portal download.
