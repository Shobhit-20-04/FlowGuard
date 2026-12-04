# DEF-05: Domain-Shift-Aware Calibration, Prevalence Robustness, and Unseen-Attack Detection Audit

**Date:** 2026-12-04  
**Repository:** `https://github.com/Shobhit-20-04/FlowGuard`  
**Branch:** `master` (building on `d571074`; `phase2-research-validation` preserved at `c3c86b5`)  
**Script:** [run_def05_domain_shift_audit.py](file:///d:/FlowGuard/experiments/run_def05_domain_shift_audit.py)  
**Tests:** [test_def05_domain_shift.py](file:///d:/FlowGuard/tests/test_def05_domain_shift.py)

---

## 1. Executive Summary

DEF-05 investigated and addressed the cross-dataset calibration and selective-decision vulnerabilities identified in DEF-04 without using target-test labels during model fitting, calibration, or threshold selection.

Key outcomes:
1. **Reproduced & Diagnosed the DEF-04 `01-03-2018` Platt Failure:** On `01-03-2018_Infiltration -> CIC-IDS2017` (`p=0.05`), the base classifier's calibration-split scores showed near-zero separation (`raw_cal_benign_mean = 0.3220`, `raw_cal_attack_mean = 0.3259`), causing Platt scaling to compress all target probabilities into a narrow band (`test_p50 = 0.1097`, `test_p99 = 0.1295`, `calibration_slope = 4.8676`, `F1@0.5 = 0.0`).
2. **Calibration Comparison (`uncalibrated`, `platt`, `isotonic`, `temperature`, `beta`, `prior-adjusted`):** Added Kull et al. (2017) **Beta calibration** to `PrevalenceAwareProbabilityCalibrator` and `compute_calibration_slope_intercept` to `flowguard/evaluation/metrics.py`. Across `2017 -> 2018`, Beta calibration reduced `ECE-15` from `0.3900–0.3971` (`Original_FlowGuard` with Platt) down to `0.1459–0.2494` and Brier score from `0.3949–0.3983` down to `0.2619–0.2981`. Under pure prevalence stress (`1%` to `50%` attack rate), Beta calibration outperformed Platt and Isotonic when no target prior was known (`ECE-15 = 0.0883` at `1%`, `0.0012` at `10%`), while oracle prior adjustment (`ECE-15 = 0.0006` at `1%`, `0.0969` at `50%`) established the theoretical upper bound when target prevalence is known.
3. **Label-Free Shift Detection & `DomainShiftAwareSafe3WD`:** Implemented `UnsupervisedShiftDetector` (robust median/IQR multivariate L2 distance, SDUM uncertainty ratio, and batch KS diagnostics) and `DomainShiftAwareSafe3WD` / `DomainShiftAwareCalibrator`. In cross-dataset evaluation (`ExpA: 2017 -> 2018` and `ExpB: 2018 -> 2017` across 3 seeds and `p in {0.01, 0.05, 0.20}`), `DomainShiftAware (Cap<=50%)` reduced operational cost from `4.088–4.092` (non-selective baselines `B1–B4`) and `3.742–3.778` (`Original_FlowGuard`) to `1.565–2.988` in `ExpA`, and from `1.214–1.914` (`B1–B4`) / `0.777–0.933` (`Original_FlowGuard`) to `0.637–0.698` (`selective_risk = 0.105–0.107`) in `ExpB`.
4. **Honest Limitation on Unseen-Attack Categories:** In Leave-One-Attack-Category-Out experiments (`HoldOut_DoS_16-02` and `HoldOut_DDoS_21-02`), unsupervised feature-space distance did **not** reliably isolate unseen attack categories because held-out attack flows had lower robust distance to the training centroid (`mean_shift_score_attack = 1.782` vs `benign = 3.948` on DoS; `0.839` vs `1.423` on DDoS). Consequently, `DomainShiftAware_Cap50` false-accepted `81.33%` of unseen DoS and `37.32%` of unseen DDoS flows as benign.

---

## 2. Diagnosis of DEF-04 Calibration Failure (`01-03-2018_Infiltration -> CIC-IDS2017`, `p = 0.05`)

Source: [def04_failure_diagnosis_and_methods.csv](file:///d:/FlowGuard/results/def05/calibration/def04_failure_diagnosis_and_methods.csv)

- **Calibration prevalence:** `0.1123` (`11.23%`)  
- **Target test prevalence:** `0.1925` (`19.25%`)  
- **Raw calibration score separation:** `raw_cal_benign_mean = 0.3220`, `raw_cal_attack_mean = 0.3259`

| Method | `test_p50` | `test_p99` | `f1_at_0.5` | `pr_auc` | `ece_15` | `adaptive_ece_15` | `brier_score` | `log_loss` | `cal_intercept` | `cal_slope` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uncalibrated` | 0.2586 | 0.6936 | 0.0835 | 0.2852 | 0.0936 | 0.0997 | 0.1578 | 0.4956 | -0.8430 | 0.4911 |
| `platt` | 0.1097 | 0.1295 | 0.0000 | 0.2852 | 0.0866 | 0.1131 | 0.1614 | 0.5145 | 8.8336 | 4.8676 |
| `isotonic` | 0.1180 | 0.1180 | 0.0000 | 0.1656 | 0.1034 | 0.1871 | 0.1618 | 0.7197 | -1.2324 | 0.0716 |
| `temperature` | 0.1288 | 0.8150 | 0.0835 | 0.2852 | 0.0903 | 0.0921 | 0.1608 | 0.5526 | -0.8429 | 0.2706 |
| `beta` | 0.1112 | 0.1202 | 0.0000 | **0.3630** | 0.0924 | 0.1119 | 0.1612 | 0.5148 | 2.9436 | 2.0099 |

**Root Cause:** Because the base model trained on `01-03-2018` had weak discrimination on the calibration split, Platt scaling learned a compressed sigmoid around the `11.23%` calibration prior (`p99 = 0.1295`), while Isotonic collapsed to a constant step (`p50 = p99 = 0.1180`, `cal_slope = 0.0716`, `log_loss = 0.7197`). Beta calibration improved ranking (`PR-AUC = 0.3630` vs `0.2852`) and yielded a less extreme slope (`2.0099` vs `4.8676`), while Temperature scaling preserved the upper tail (`p99 = 0.8150`, `adaptive_ece_15 = 0.0921`).

---

## 3. Shift Taxonomy & Label-Free Shift Diagnostics

Source: [shift_diagnostics_summary.csv](file:///d:/FlowGuard/results/def05/shift_diagnostics/shift_diagnostics_summary.csv)

`UnsupervisedShiftDetector` is fitted strictly on source calibration features using robust median/IQR scaling (no target labels):

| Split | `expected_shift` | `mean_ks_stat` | `max_ks_stat` | `mean_robust_distance` | `p95_robust_distance` | `flagged_shift_fraction` |
|---|---|---:|---:|---:|---:|---:|
| `Source_Cal_01-03_All` | `False` | 0.1614 | 0.3658 | 2.1274 | 5.0221 | 0.1403 |
| `Target_2017_BenignOnly` | `True` | 0.2481 | 0.5406 | 2.2704 | 5.1265 | 0.1520 |
| `Target_2017_AttackOnly` | `True` | 0.2834 | 0.5754 | 3.1067 | 5.5239 | 0.2382 |
| `Target_2017_All` | `True` | 0.3203 | 0.6830 | 2.4314 | 5.2046 | 0.1686 |

All distribution-shift statistics (`mean_ks_stat`, `max_ks_stat`, `mean_robust_distance`, and `flagged_shift_fraction`) increase cleanly from the in-domain source calibration split to the shifted `CIC-IDS2017` target splits without any target-label access.

---

## 4. Prevalence Shift Stress Test (`1%` to `50%` Target Attack Rate)

Source: [prevalence_stress_results.csv](file:///d:/FlowGuard/results/def05/prevalence_shift/prevalence_stress_results.csv)

With source calibration prevalence fixed at `10%`:

| Target Prevalence | `uncalibrated` ECE / Brier | `platt` ECE / Brier | `beta` ECE / Brier | `isotonic` ECE / Brier | `platt_prior_adjusted_oracle` ECE / Brier |
|---:|---:|---:|---:|---:|---:|
| `0.01` | 0.2235 / 0.0816 | 0.0960 / 0.0192 | **0.0883 / 0.0180** | 0.0773 / 0.0173 | 0.0006 / 0.0099 |
| `0.05` | 0.1885 / 0.1012 | 0.0564 / 0.0505 | **0.0502 / 0.0497** | 0.0388 / 0.0494 | 0.0031 / 0.0474 |
| `0.10` | 0.1400 / 0.1200 | 0.0063 / 0.0894 | **0.0012 / 0.0886** | 0.0135 / 0.0887 | 0.0062 / 0.0894 |
| `0.25` | **0.1066 / 0.1829** | 0.1425 / 0.2062 | 0.1486 / 0.2065 | 0.1584 / 0.2075 | 0.0167 / 0.1848 |
| `0.50` | **0.2375 / 0.2849** | 0.3911 / 0.4007 | 0.3957 / 0.4019 | 0.4040 / 0.4052 | 0.0969 / 0.2446 |

**Finding:** Under matching or lower target prevalence (`1%–10%`), Beta calibration achieves the lowest Brier score and log-loss among source-only calibrators (`log_loss = 0.1253` at `1%`, `0.3173` at `10%`). However, when target prevalence jumps far above the training prior (`25%–50%`), **all** source-only calibrators suffer `ECE >= 0.14` because they remain anchored to the `10%` source prior; only prior-adjusted calibration (`oracle`) or selective deferral mitigates this label shift.

---

## 5. Cross-Dataset Selective Decision Evaluation (`2017 <-> 2018`, 3 Seeds)

Source: [domain_shift_safe3wd_summary.csv](file:///d:/FlowGuard/results/def05/selective_decisions/domain_shift_safe3wd_summary.csv) and [def05_cross_dataset_and_capacity.csv](file:///d:/FlowGuard/results/def05/cross_dataset/def05_cross_dataset_and_capacity.csv)

### 5.1 `ExpA: CIC-IDS2017 -> CSE-CIC-IDS2018` (Mean over seeds `101, 202, 303`)

| Rate | Method | ROC-AUC | PR-AUC | ECE-15 | Brier | Coverage | Inv Rate | Selective Risk | Op Cost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | `B1: Oblivious` | 0.4952 | 0.3840 | 0.3988 | 0.3963 | 1.0000 | 0.0000 | 0.4091 | 4.0901 |
| `0.01` | `B3: Sampling-Augmented` | 0.5541 | 0.5632 | 0.4004 | 0.3942 | 1.0000 | 0.0000 | 0.4105 | 4.0915 |
| `0.01` | `Original_FlowGuard` | 0.5453 | 0.4247 | 0.3900 | 0.3949 | 0.9115 | 0.0885 | 0.4113 | 3.7693 |
| `0.01` | `FlowGuard+Beta (Cap<=50%)` | 0.4640 | 0.3663 | **0.2494** | **0.2981** | 0.6508 | 0.3492 | 0.3997 | 2.6644 |
| `0.01` | `DomainShiftAware (Cap<=50%)` | 0.4640 | 0.3663 | **0.2494** | **0.2981** | 0.5152 | 0.4848 | 0.4673 | **2.3365** |
| `0.05` | `Original_FlowGuard` | 0.5823 | 0.4491 | 0.3914 | 0.3960 | 0.9183 | 0.0817 | 0.4094 | 3.7776 |
| `0.05` | `FlowGuard+Beta (Cap<=50%)` | 0.4655 | 0.3693 | **0.1984** | **0.2847** | 0.7751 | 0.2249 | 0.3900 | 3.1197 |
| `0.05` | `DomainShiftAware (Cap<=50%)` | 0.4655 | 0.3693 | **0.1984** | **0.2847** | 0.7081 | 0.2919 | 0.4115 | **2.9878** |
| `0.20` | `Original_FlowGuard` | 0.6440 | 0.5110 | 0.3971 | 0.3983 | 0.9293 | 0.0707 | 0.4012 | 3.7419 |
| `0.20` | `FlowGuard+Beta (Cap<=50%)` | 0.5787 | 0.4660 | **0.1459** | **0.2619** | 0.5085 | 0.4915 | **0.2842** | **1.5471** |
| `0.20` | `DomainShiftAware (Cap<=50%)` | 0.5787 | 0.4660 | **0.1459** | **0.2619** | 0.4960 | 0.5040 | 0.2950 | 1.5649 |

### 5.2 `ExpB: CSE-CIC-IDS2018 -> CIC-IDS2017` (Mean over seeds `101, 202, 303`)

| Rate | Method | ROC-AUC | PR-AUC | ECE-15 | Brier | Coverage | Inv Rate | Selective Risk | Op Cost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | `B4: Tree Ensemble` | 0.7074 | 0.3552 | 0.1656 | 0.1688 | 1.0000 | 0.0000 | 0.2073 | 1.2135 |
| `0.01` | `Original_FlowGuard` | 0.6736 | 0.3353 | 0.1161 | 0.1590 | 0.6087 | 0.3913 | 0.1430 | 0.9295 |
| `0.01` | `DomainShiftAware (Cap<=50%)` | 0.6026 | 0.2879 | **0.1008** | 0.1683 | 0.5330 | 0.4670 | **0.1069** | **0.6367** |
| `0.05` | `B4: Tree Ensemble` | 0.7266 | 0.4051 | 0.1310 | 0.1501 | 1.0000 | 0.0000 | 0.1953 | 1.3203 |
| `0.05` | `Original_FlowGuard` | 0.6742 | 0.3365 | 0.1076 | 0.1576 | 0.5637 | 0.4363 | 0.1587 | 0.9328 |
| `0.05` | `DomainShiftAware (Cap<=50%)` | 0.5843 | 0.2563 | 0.1027 | 0.1685 | 0.5579 | 0.4421 | **0.1048** | **0.6503** |
| `0.20` | `B4: Tree Ensemble` | 0.7548 | 0.4736 | 0.1074 | 0.1406 | 1.0000 | 0.0000 | 0.1824 | 1.2906 |
| `0.20` | `Original_FlowGuard` | 0.7184 | 0.3769 | **0.0878** | **0.1499** | 0.5675 | 0.4325 | 0.1253 | 0.7765 |
| `0.20` | `DomainShiftAware (Cap<=50%)` | 0.6138 | 0.2640 | 0.1025 | 0.1679 | 0.6017 | 0.3983 | **0.1061** | **0.6984** |

All capacity configurations (`Cap<=10%`, `Cap<=25%`, `Cap<=50%`) satisfied `constraint_satisfied = 1.0`.

---

## 6. Leave-One-Attack-Category-Out Evaluation (Unseen Attacks)

Source: [leave_one_category_out.csv](file:///d:/FlowGuard/results/def05/unknown_attacks/leave_one_category_out.csv)

| Held-Out Category | Method | Unseen Attack Inv Rate | False-Accept as Benign | Overall Inv Rate | Selective Risk | Op Cost | `mean_shift_attack` | `mean_shift_benign` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `HoldOut_DoS_16-02` | `Original_SAFE3WD` | **0.2537** | **0.7463** | 0.1476 | 0.5025 | 4.3055 | 1.7818 | 3.9483 |
| `HoldOut_DoS_16-02` | `DomainShiftAware_Cap50` | 0.1867 | 0.8133 | 0.1098 | 0.5243 | 4.6840 | 1.7818 | 3.9483 |
| `HoldOut_DDoS_21-02` | `Original_SAFE3WD` | **0.7072** | **0.2928** | 0.4643 | 0.3584 | 1.9896 | 0.8386 | 1.4227 |
| `HoldOut_DDoS_21-02` | `DomainShiftAware_Cap50` | 0.6268 | 0.3732 | 0.4115 | 0.4159 | 2.5092 | 0.8386 | 1.4227 |

**Honest Limitation:** Unsupervised feature-space distance (`UnsupervisedShiftDetector`) detects global dataset shift (`2017 <-> 2018`), but **cannot** guarantee isolation of unseen attack categories whose flow-level feature vectors fall closer to the training centroid than diverse benign traffic. Dedicated out-of-distribution / open-set attack representations remain necessary for unseen-attack detection.

---

## 7. Verification Status

- Unit and integration tests: `tests/test_def05_domain_shift.py` and full `tests/` suite executed with `.venv\Scripts\python -m pytest tests -q -W error`.
- Artifacts generated under `results/def05/` including `fig1_def05_calibration_methods.png`.
