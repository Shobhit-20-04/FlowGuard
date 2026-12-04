# DEF-04: Leakage-Free Cross-Dataset Generalization & Independent Validation Report

**Date:** `2026-12-04`  
**Runner:** [run_def04_cross_dataset_validation.py](file:///d:/FlowGuard/experiments/run_def04_cross_dataset_validation.py)  
**Reproduce Command:** `.venv\Scripts\python experiments/run_def04_cross_dataset_validation.py`

---

## 1. Dataset Label Provenance & Feature Compatibility (Phases 1–2)

- **Datasets Audited (`results/def04/label_audit/dataset_label_provenance_audit.csv`):**
  - `CIC-IDS2017`: 8 official MachineLearningCVE CSVs (`2,830,743` total rows, `557,646` attack rows, `dataset_provided_flow_level_labels`).
  - `CSE-CIC-IDS2018`: 4 acquired capture-day CSVs (`3,041,320` total rows, `dataset_provided_flow_level_labels`).
- **Feature Compatibility (`results/def04/feature_compatibility/canonical_feature_compatibility_matrix.csv`):**
  - `ConfigA_Canonical_68`: 68 active features in both datasets (after dropping `fwd_header_length.1` and `protocol` which exist in only one dataset, plus zero-variance pruning on source training split).
  - `ConfigB_LeakageCtrl_66`: Excludes `dst_port`, `fwd_header_len`, `bwd_header_len`, `init_win_bytes_forward`, `init_win_bytes_backward` (stack/port/OS fingerprints).
  - `ConfigC_StrictCore_13`: Strictly core packet/byte/IAT/length/rate features (`flow_duration`, `total_fwd/bwd_packets`, `total_fwd/bwd_bytes`, `fwd/bwd_packet_length_{max,min,mean,std}`, `flow_bytes/packets_per_s`, `flow_iat_{mean,std,max,min}`, `fwd/bwd_iat_total`, `packet_length_mean` present after zero-variance check).
- **Capture-Disjoint Split Design:**
  - `ExpA_2017_to_2018_CapDisjoint`: Train on 6 `CIC-IDS2017` files, calibrate on 2 held-out `CIC-IDS2017` files (`Thursday-Infilteration`, `Friday-PortScan`), test on `CSE-CIC-IDS2018`.
  - `ExpB_2018_to_2017_CapDisjoint`: Train on 3 `CSE-CIC-IDS2018` days (`16-02`, `21-02`, `28-02`), calibrate on held-out `01-03-2018`, test on `CIC-IDS2017`.

---

## 2. Cross-Dataset Generalization & Capacity-Constrained Results (Phases 3–5)

From `results/def04/cross_dataset/cross_dataset_all_results.csv` (`5` seeds `[101..505]`, `ConfigA_Canonical_68`, Bernoulli):

### ExpA (`CIC-IDS2017 -> CSE-CIC-IDS2018`)
- Under severe reverse distribution shift, `B1`, `B2`, `B3`, and `B4` collapse (`F1 = 0.0000–0.0045`, `operational_cost = 4.0744–4.0834`).
- `FlowGuard+Platt (Calibrated)` cuts `ECE-15` (`0.4060 -> 0.2067` at `p=0.01`) and reduces `operational_cost` to **`1.9986`** (`p=0.01`, `selective_risk = 0.3171`, `inv_rate = 0.4391`) and **`2.7357`** (`p=0.05`).
- `FlowGuard+Platt (Cap<=50%)` satisfies budget (`inv_rate = 0.2265–0.3289`) with `cost = 2.8312–3.2051` (still lower than all `B1`–`B4` at `4.08`).

### ExpB (`CSE-CIC-IDS2018 -> CIC-IDS2017`)
- `FlowGuard (Unconstrained)` (`cost = 0.7756–0.9819`, `inv_rate = 38.4%–43.9%`) and `FlowGuard+Platt (Cap<=50%)` (`cost = 0.8818–0.9877`, `inv_rate = 34.1%–36.7%`, `Cliff's delta = -1.00` vs all `B1`–`B4`) outperform `B1`–`B4` (`cost = 1.3884–1.8972`) across `p in {0.01, 0.05, 0.20}`.
- **Baseline Wins:** On forced-binary metrics at `p=0.20`, `B1` achieves higher `F1` (`0.3952` vs `0.2494` FlowGuard) and `B4` achieves higher `ROC-AUC` (`0.7317`) and `PR-AUC` (`0.4442`).

---

## 3. Distribution Shift, Attack Categories & Reconstruction (Phases 6–9)

- **Severe Covariate Shift (`results/def04/distribution_shift/feature_shift_diagnostics.csv`):**
  - `flow_bytes_per_s` (`KS = 0.8552`, median `5,700.65` in 2017 vs `289.19` in 2018), `total_fwd_bytes` (`KS = 0.7506`), `total_bwd_bytes` (`KS = 0.6574`), `flow_iat_min` (`KS = 0.5658`).
- **Attack-Category Generalization (`attack_category_generalization.csv`):**
  - When `FlowGuard+Platt` is calibrated on `01-03-2018` (Infiltration only), Platt compression lowers `INVESTIGATE` rates on `CIC-IDS2017` `DDoS`/`DoS Hulk`/`PortScan` (`3.67%–6.11%`), yielding `0.0000` accepted attack accuracy — confirming that calibration day selection critically affects unseen-category deferral.
- **Cross-Dataset SDUM Reconstruction (`2018 -> 2017`, `results/def04/reconstruction/cross_dataset_reconstruction.csv`):**
  - `total_fwd_packets`: `SDUM` beats `B2 (1/p)` at all 3 rates (`p=0.01`: `MAE 3.9731 vs 8.2612`, `83.20%` empirical 90% coverage; `p=0.20`: `2.1799 vs 3.1620`, `90.33%` coverage).
  - `total_fwd_bytes`: `SDUM` achieves `90.67%–91.05%` empirical 90% coverage across all 3 rates (`p=0.01`: `MAE 567.74 vs 759.99`, `-25.3%`).
  - `flow_iat_mean`: `84.88%–93.25%` coverage with `mean_width = 0.0000` on median-zero flows (confirming non-identifiability when `k <= 1`).

---

## 4. Statistical Limitations & Verification

- **Experimental Units:** `N_seeds = 5` repeated sampling runs across `N_datasets = 2` (`8` captures in 2017, `4` days in 2018). Because `N_seeds = 5`, minimum two-sided Wilcoxon `p_raw = 0.0625` (`p_holm = 1.0` after multiple-comparison correction), even when `Cliff's delta = -1.00`.
- **Regression Tests:** [test_def04_cross_dataset_validation.py](file:///d:/FlowGuard/tests/test_def04_cross_dataset_validation.py) (`3 passed`).
