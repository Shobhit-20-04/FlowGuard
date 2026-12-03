# FlowGuard — Data Split & Evaluation Protocol Report

**Protocols Implemented:** [real_datasets.py](file:///D:/FlowGuard/flowguard/data/real_datasets.py) (`prepare_temporal_split`, `prepare_unseen_attack_split`)  
**Leakage Audit Report:** [LEAKAGE_AUDIT_REPORT.md](file:///D:/FlowGuard/docs/LEAKAGE_AUDIT_REPORT.md)

---

## 1. Protocol A: Temporal Generalization (Executed on Real CSE-CIC-IDS2018 CSV)
Splits are partitioned chronologically by `Timestamp` (`T_train < T_calib < T_test`) via `FlowDataLoader(split_strategy="chronological")` before any preprocessor fitting:

| Split | Rows | Active Features | Benign (`0`) | Attack (`1` - Infilteration) | Attack Share |
|:---|---:|---:|---:|---:|---:|
| **Train** | `215,218` | `69` | `160,907` | `54,311` | `25.24%` |
| **Calibration** | `49,670` | `69` | `21,669` | `28,001` | `56.37%` |
| **Test** | `66,212` | `69` | `55,461` | `10,751` | `16.24%` |
| **Total** | `331,100` | `69` | `238,037` | `93,063` | `28.11%` |

- **Leakage Audit (`flowguard.cli data audit-leakage --data-dir data/processed_real_2018`):** `6` checks passed, `1` warning (duplicate minimal flow hashes across splits in raw traffic), **`0` failures**.

---

## 2. Protocol B: Unseen Attack Generalization (`prepare_unseen_attack_split`)
- **Design:** Explicitly holds out specified attack families (using `raw_label`) into `Test` (alongside held-out `Benign` test flows), while fitting `FlowDataPreprocessor` strictly on `Train` (remaining `Benign` + seen attack families).
- **Status on Local Real Data:** Tested and verified in [test_canonical_pipeline_and_leakage.py](file:///D:/FlowGuard/tests/test_canonical_pipeline_and_leakage.py). Full multi-family real-data execution requires downloading additional CSE-CIC-IDS2018 days (currently only `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` with `'Infilteration'` is local).
