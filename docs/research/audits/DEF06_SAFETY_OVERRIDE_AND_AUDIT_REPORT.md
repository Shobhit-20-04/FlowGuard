# DEF-06: Safety-Override Architecture, Capacity-Constrained Selective Decisions, Important File Audit & Verification Report

**Date:** 2026-12-04  
**Repository:** `https://github.com/Shobhit-20-04/FlowGuard`  
**Starting Commit SHA:** `3aae26c` (`master == origin/master`; `phase2-research-validation` preserved at `c3c86b5`)  
**Script:** [run_def06_safety_override_audit.py](file:///d:/FlowGuard/experiments/run_def06_safety_override_audit.py)  
**Tests:** [test_def06_safety_override.py](file:///d:/FlowGuard/tests/test_def06_safety_override.py)

---

## A. DEF-06 Technical Report

### 1. Motivation & Mathematical Formulation
In DEF-05, `DomainShiftAwareCalibrator` searched for thresholds `(tau_safe, tau_attack, ...)` that satisfied `inv_rate <= B` on source calibration data. Under tight investigation budgets (`B <= 0.25`) and cross-dataset shift, this allowed the calibrator to relax Stage-A thresholds (`tau_safe` up to `0.50`), silently converting uncertain/suspicious flows into `BENIGN` and raising `attack_fn_rate` to `0.5868` (`ExpA`) and `0.8691` (`ExpB`).

DEF-06 separates decisions into two explicit stages in [safety_override_safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/safety_override_safe_3wd.py):
- **Stage A (Safety Classification — capacity-independent):** Classifies each flow into `BENIGN` (`0`), `ATTACK` (`1`), or `INVESTIGATE` (`2`) using propagated risk mean, input-reconstruction variance, and label-free shift score. Non-finite inputs (`NaN`/`Inf`) always route to `INVESTIGATE`.
- **Stage B (Investigation Capacity Management — explicit `OVERFLOW`):** Given investigation capacity budget $B \in [0, 1]$, at most $\lfloor B \cdot N \rfloor$ Stage-A `INVESTIGATE` flows are retained using a priority ranking strategy (`safety_hierarchy`, `risk_mean`, `uncertainty_first`, `expected_fn_cost`, or `fifo`). Any excess demand is explicitly assigned `OVERFLOW` (`numeric_decision = 3`, `accepted_prediction = -1`), **never** silently converted to `BENIGN`. Whenever Stage-A demand exceeds $\lfloor B \cdot N \rfloor$, `constraint_satisfied` is reported as `False`.

`SafetyOverrideCalibrator` performs an **empirical finite-grid constrained search** (not a global optimality proof) strictly on source calibration data minimizing:
$$\min_{\pi} \frac{C_{FN}\,\mathrm{FN} + C_{FP}\,\mathrm{FP} + C_{INV}\,\mathrm{INV} + C_{OV}\,\mathrm{OVERFLOW}}{N}$$
with safety bounds `tau_safe <= 0.35` and `tau_attack >= 0.65`.

### 2. Capacity Scenarios & Priority Ranking (`p = 0.05`, seed `202`)
Source: [capacity_and_priority_comparison.csv](file:///d:/FlowGuard/results/def06/capacity_scenarios/capacity_and_priority_comparison.csv)

- Across all 6 scenarios (`Unconstrained`, `Cap_50%`, `Cap_25%`, `Cap_10%`, `Severe_Overload_2%`, `Zero_Capacity`):
  - `attack_fn_rate` remained **100% invariant** (`0.2538` in `ExpA_2017_to_2018`, `0.0107` in `ExpB_2018_to_2017`) and `selective_risk` remained **invariant** (`0.3093` in `ExpA`, `0.0575` in `ExpB`) because `OVERFLOW` is never converted to `BENIGN`.
  - In `ExpB_2018_to_2017` at `Cap_50%`, `safety_hierarchy` retained **`80.26%`** of high-risk attacks vs `49.78%` for `fifo` and `50.43%` for `risk_mean`. At `Cap_25%`, `safety_hierarchy` retained **`42.08%`** vs `25.92%` for `fifo` and `30.26%` for `risk_mean`.

### 3. Cost Sensitivity (`Cap_25%`, 3 Cost Regimes)
Source: [cost_sensitivity_results.csv](file:///d:/FlowGuard/results/def06/cost_sensitivity/cost_sensitivity_results.csv)

| Experiment | Cost Regime | Method | Attack FN Rate | Selective Risk | Op Cost | Overflow Rate |
|---|---|---|---:|---:|---:|---:|
| `ExpA_2017_to_2018` | `Balanced` | `DEF06_SafetyOverride_Cap25` | **0.2538** | **0.3093** | **1.9043** | 0.4144 |
| `ExpA_2017_to_2018` | `Balanced` | `DEF05_DomainShiftAware_Cap25` | 0.5868 | 0.4133 | 2.5015 | 0.0000 |
| `ExpA_2017_to_2018` | `High_FN_Penalty` | `DEF06_SafetyOverride_Cap25` | **0.2538** | **0.3093** | **4.7045** | 0.4144 |
| `ExpA_2017_to_2018` | `High_FN_Penalty` | `DEF05_DomainShiftAware_Cap25` | 0.5868 | 0.4133 | 6.1015 | 0.0000 |
| `ExpB_2018_to_2017` | `Balanced` | `DEF06_SafetyOverride_Cap25` | **0.0107** | **0.0575** | **1.4879** | 0.7152 |
| `ExpB_2018_to_2017` | `Balanced` | `DEF05_DomainShiftAware_Cap25` | 0.8691 | 0.1876 | 1.6405 | 0.0000 |

### 4. Source-Only Novelty Audit on Unseen Attacks (Phase 3)
Source: [unseen_attack_novelty_audit.csv](file:///d:/FlowGuard/results/def06/novelty_audit/unseen_attack_novelty_audit.csv)

| Held-Out Category | Novelty Detector | AUROC (Unseen Attack vs Benign) | Mean Score (Attack) | Mean Score (Benign) |
|---|---|---:|---:|---:|
| `HoldOut_DoS_16-02` | `global_robust_l2` | 0.0280 | 0.1367 | 0.9464 |
| `HoldOut_DoS_16-02` | `benign_robust_l2` | 0.0277 | 0.1418 | 0.9352 |
| `HoldOut_DoS_16-02` | `isolation_forest` | 0.0159 | 0.8000 | 0.9248 |
| `HoldOut_DDoS_21-02` | `global_robust_l2` | 0.0034 | 0.1307 | 0.8473 |
| `HoldOut_DDoS_21-02` | `benign_robust_l2` | 0.0034 | 0.0721 | 0.8336 |
| `HoldOut_DDoS_21-02` | `isolation_forest` | 0.0034 | 0.8216 | 0.9376 |

**Preserved Negative Finding:** Neither source-benign robust L2 nor IsolationForest isolates held-out DoS/DDoS categories (`AUROC < 0.03`), because their flow-level feature vectors fall inside the support of heterogeneous benign traffic.

### 5. Sampling Mechanisms & Paired Statistical Analysis (Phase 4)
- **Sampling Mechanisms (`CIC-IDS2017`, `p=0.05`, `Cap_25%`):** [sampling_mechanisms_comparison.csv](file:///d:/FlowGuard/results/def06/sampling_mechanisms/sampling_mechanisms_comparison.csv) — `false_positive_rate = 0.0` across all 4 mechanisms (`bernoulli`, `periodic`, `asymmetric`, `gilbert_elliott`), with `selective_risk` of `0.3316`, `0.1099`, `0.0687`, and `0.1473` respectively.
- **Paired Statistical Tests (`n = 3` matched seeds `101, 202, 303`):** [def06_paired_statistical_tests.csv](file:///d:/FlowGuard/results/def06/cross_dataset/def06_paired_statistical_tests.csv) — In `ExpA (p=0.01)`, `DEF06_SafetyOverride_Cap25` reduced `operational_cost` vs `B1` by `-2.4978` (`holm_t_pvalue = 0.0052`) and vs `Original_FlowGuard` by `-0.5748` (`holm_t_pvalue = 0.0095`). In `ExpB (p=0.20)`, `DEF06` reduced `operational_cost` vs `DEF05` by `-0.4252` (`holm_t_pvalue = 0.0015`) and `attack_fn_rate` by `-0.2783` (`holm_t_pvalue = 0.0018`).

---

## B. Important File Audit Report

| File | Status | Issues Found & Fixes Applied | Verification |
|---|---|---|---|
| [domain_shift_safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/domain_shift_safe_3wd.py) | **Hardened** | Missing threshold validation, negative `risk_variance` acceptance, missing `shift_scores` length check, unclipped negative `shift_scores`, unsafe `NaN`/`Inf` handling. Fixed all in `__init__` and `decide()`. | `test_def06_safety_override.py` |
| [shift_detector.py](file:///d:/FlowGuard/flowguard/uncertainty/shift_detector.py) | **Hardened + Extended** | Missing column checks, empty DataFrame handling, `target_risk_std` length/NaN checks, non-finite feature handling. Added `SourceOnlyNoveltyDetector`. | `test_def06_safety_override.py` |
| [safety_override_safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/safety_override_safe_3wd.py) | **New (DEF-06)** | Implements two-stage `SafetyOverrideSafe3WD` (`OVERFLOW` state), 5 priority strategies, `SafetyOverrideCalibrator` with JSON serialization. | `test_def06_safety_override.py` |
| [safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/safe_3wd.py) | **Verified** | Original SAFE-3WD semantics preserved untouched; `classes_` and interval bounds intact. | Full `pytest` suite |
| [propagator.py](file:///d:/FlowGuard/flowguard/uncertainty/propagator.py) | **Verified** | Explicitly resolves attack probability column via `classes_` (`_extract_attack_probabilities`), validates finiteness and `[0, 1]` bounds. | Full `pytest` suite |
| [prob_calibrator.py](file:///d:/FlowGuard/flowguard/decision/prob_calibrator.py) | **Verified** | Resolves `classes_` explicitly in Platt and Beta transforms; clips probabilities cleanly. | Full `pytest` suite |
| [distortion_math.py](file:///d:/FlowGuard/flowguard/sampling/distortion_math.py) | **Verified** | Exact Haldane/uniform NegBin moments and Gilbert-Elliott feasibility bounds (`p_GB <= 1`). | Full `pytest` suite |
| [pcap_sampler.py](file:///d:/FlowGuard/flowguard/sampling/pcap_sampler.py) | **Verified** | Pure-Python libpcap parser with explicit malformed/non-IPv4 counters; rejects PCAPNG. | Full `pytest` suite |
| [leakage_auditor.py](file:///d:/FlowGuard/flowguard/data/leakage_auditor.py) | **Verified** | Checks exact duplicate hashes, identifier overlap, temporal boundaries, and target leakage. | Full `pytest` suite |
| [lifecycle.py](file:///d:/FlowGuard/flowguard/models/lifecycle.py) | **Verified** | Deterministic bundle hashing, git/env metadata, feature schema verification. | Full `pytest` suite |
| [metrics.py](file:///d:/FlowGuard/flowguard/evaluation/metrics.py) | **Verified** | ECE, adaptive ECE, Brier, log-loss, and `compute_calibration_slope_intercept` verified. | Full `pytest` suite |

---

## C–E. Experiment Artifacts, Tests & GitHub Integration

- **Provenance JSON:** [def06_provenance_summary.json](file:///d:/FlowGuard/results/def06/def06_provenance_summary.json) (elapsed `213.48s`, Python `3.11.9`, seeds `[101, 202, 303]`).
- **Plot:** [fig1_def06_capacity_override.png](file:///d:/FlowGuard/results/def06/fig1_def06_capacity_override.png).
- **Test Execution:** `.venv\Scripts\python -m pytest tests -q -W error` (185 tests including 11 new DEF-06 tests) + `.venv\Scripts\python -m flowguard.cli --help`.
- **GitHub Integration:** Verified normal merge/commit on `master` with `phase2-research-validation` preserved at `c3c86b5`.

---

## F. Remaining Research Gaps

1. **Unseen-Attack Representation:** Flow-level summary statistics cannot isolate unseen DoS/DDoS categories via unsupervised distance or IsolationForest (`AUROC < 0.03`). Sequence/payload or representation-learning OOD detectors remain open future work.
2. **Online Target-Prior Estimation:** Under severe label shift (`25%–50%` target prevalence), source-only calibrators remain anchored to source priors until target prevalence is estimated (e.g., via BBSE/EM).
3. **Physical PCAP End-to-End Integration:** `SafetyOverrideSafe3WD` was evaluated on capture-disjoint `CIC-IDS2017` and `CSE-CIC-IDS2018` flow CSVs with feature-space sampling; direct physical PCAP-level evaluation of `SafetyOverrideSafe3WD` on `USTC-TFC2016` remains future work.
