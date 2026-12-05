# DEF-07: Final Independent Scientific Validation, Metric Integrity, Reproducibility & Release Freeze Report

**Date:** 2026-12-05  
**Repository:** `https://github.com/Shobhit-20-04/FlowGuard`  
**Target Branch:** `master`  
**Starting Commit SHA:** `47c3d42ecb35372820da7511346449a25d285932`  
**Final Local Commit SHA:** *Recorded after commit on `master` (see Section 19 & GitHub Release Gate)*  
**Preserved Development Branch:** `phase2-research-validation` (`c3c86b5256f7972327d10ca93e02df6f8586654b`)

---

## 1. Final Release Classification

**CONDITIONAL PASS**

The FlowGuard implementation, 4-state confusion accounting, cost decomposition, capacity-constrained safety-override semantics, regression test suite (`186 passed`), CLI, and repository hygiene are verified and consistent. Explicitly documented scientific limitations remain (Section 17) and are preserved without exaggeration.

---

## 2. Repository State & Git Safety

- Local `master` started cleanly at `47c3d42ecb35372820da7511346449a25d285932 == origin/master`.
- `phase2-research-validation` remains preserved at `c3c86b5256f7972327d10ca93e02df6f8586654b`.
- `backup/pre-def06-3aae26c` preserved at `3aae26c`; a DEF-07 pre-release backup reference `backup/pre-def07-47c3d42` is created before committing DEF-07.
- Untracked local datasets (`data/raw/`) and local research notes remain excluded from commits.

---

## 3. Important Files Audited

All core implementation modules were verified without unnecessary rewrites:
- [safety_override_safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/safety_override_safe_3wd.py) (updated in DEF-07 for complete 4-state confusion accounting, cost components, and unambiguous retention metric naming)
- [domain_shift_safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/domain_shift_safe_3wd.py) (DEF-05 policy + DEF-06 validation hardening verified)
- [safe_3wd.py](file:///d:/FlowGuard/flowguard/decision/safe_3wd.py) (original SAFE-3WD semantics preserved untouched)
- [shift_detector.py](file:///d:/FlowGuard/flowguard/uncertainty/shift_detector.py) (`UnsupervisedShiftDetector` & `SourceOnlyNoveltyDetector` verified)
- [propagator.py](file:///d:/FlowGuard/flowguard/uncertainty/propagator.py) (`classes_` metadata resolution verified)
- [sdum.py](file:///d:/FlowGuard/flowguard/uncertainty/sdum.py), [distortion_math.py](file:///d:/FlowGuard/flowguard/sampling/distortion_math.py), [pcap_sampler.py](file:///d:/FlowGuard/flowguard/sampling/pcap_sampler.py), [leakage_auditor.py](file:///d:/FlowGuard/flowguard/data/leakage_auditor.py), [lifecycle.py](file:///d:/FlowGuard/flowguard/models/lifecycle.py), [metrics.py](file:///d:/FlowGuard/flowguard/evaluation/metrics.py), [prob_calibrator.py](file:///d:/FlowGuard/flowguard/decision/prob_calibrator.py) (verified)

---

## 4. Defects Discovered & Corrections Applied

1. **Zero-`ATTACK`-Prediction Root Cause (Phase 1.1 — Verified Genuine Behavior):**
   - Direct inspection of `ExpA_2017_to_2018` (`5,000` test flows: `2,045` attacks, `2,955` benign) and `ExpB_2018_to_2017` (`5,000` test flows: `932` attacks, `4,068` benign) at `p = 0.05` confirmed valid binary labels.
   - `SafetyOverrideCalibrator` selected `tau_attack = 0.725` (`ExpA`) and `0.65` (`ExpB`) on source calibration splits, while target Beta-calibrated `risk_mean` reached a maximum of **`0.6832`** in `ExpA` and **`0.1203`** in `ExpB`.
   - Therefore, `attack_count = 0` (`direct_attack_recall = 0.0`, `false_positive_rate = 0.0`) is genuine model/calibration/policy behavior under cross-dataset shift, not a label or export bug. Direct cross-dataset `ATTACK` blocking was not demonstrated in these experiments.
2. **Incomplete Attack Confusion Accounting (Phase 1.2 — Fixed):**
   - `SafetyOverrideSafe3WD.evaluate_decisions()` previously lacked explicit 4-state per-class counts and rate metrics.
   - Added `total_samples`, `total_attacks`, `total_benign`, `tp_attack_to_attack`, `fn_attack_to_benign`, `attack_to_investigate`, `attack_to_overflow`, `fp_benign_to_attack`, `tn_benign_to_benign`, `benign_to_investigate`, `benign_to_overflow`, `direct_attack_recall`, `accepted_prediction_fnr`, `attack_investigation_rate`, `attack_overflow_rate`, `benign_overflow_rate`, `attack_capture_rate` (blocked or investigated), and `unresolved_attack_rate` (benign-accepted or overflowed).
   - Verified `N_attack == tp + fn + atk_inv + atk_ov`, `N_benign == fp + tn + ben_inv + ben_ov`, and `total == benign + attack + investigate + overflow` across **all 216 rows** of the 3 regenerated `results/def06/` CSVs (`60 + 12 + 144`).
3. **Retention Metric Naming Ambiguity (Phase 1.3 — Fixed):**
   - Separated `SafetyOverrideDecisionResult.high_risk_retention_rate` (label-free Stage-A high-risk demand retention) from `evaluate_decisions()["demand_attack_investigation_retention"]` (true attacks in Stage-A `INVESTIGATE` retained in Stage-B `INVESTIGATE`) and `attack_capture_rate` (counts both direct `ATTACK` blocks and `INVESTIGATE` retentions).
4. **Cost-Component Transparency (Phase 3 — Fixed):**
   - Added explicit `cost_fn_component`, `cost_fp_component`, `cost_inv_component`, `cost_ov_component` across all methods in `cost_sensitivity_results.csv` and `def06_cross_dataset_per_seed.csv`, confirming exact sum equality with `operational_cost`.
5. **README Contradiction (Phase 7 — Fixed):**
   - Corrected stale `14 test modules (84 tests)` and `185 passed` references in [README.md](file:///d:/FlowGuard/README.md) to `29 test modules (186 passed)` and added explicit documentation of `OVERFLOW`, zero-`ATTACK` cross-dataset behavior, and novelty/PCAP limitations.

---

## 5. Capacity, Overflow, Cost & Statistical Summary

- **Capacity & Overflow ([capacity_and_priority_comparison.csv](file:///d:/FlowGuard/results/def06/capacity_scenarios/capacity_and_priority_comparison.csv)):** Across `Unconstrained (1.0)`, `50%`, `25%`, `10%`, `2%`, and `0%` capacity, `N_investigate <= floor(B * N)` held strictly, `accepted_prediction_fnr` (`0.2538` in `ExpA`, `0.0107` in `ExpB`) and `selective_risk` (`0.3093` in `ExpA`, `0.0575` in `ExpB`) remained invariant, and `constraint_satisfied` was `False` whenever demand exceeded capacity.
- **Cost & Unresolved Attack Trade-off ([cost_sensitivity_results.csv](file:///d:/FlowGuard/results/def06/cost_sensitivity/cost_sensitivity_results.csv)):** At `Cap_25%` (`Balanced`), `DEF06_SafetyOverride_Cap25` achieved lower `operational_cost` than `DEF05_DomainShiftAware_Cap25` (`1.9043` vs `2.5015` in `ExpA`; `1.4879` vs `1.6405` in `ExpB`) and lower `accepted_prediction_fnr` (`0.2538` vs `0.5868` in `ExpA`; `0.0107` vs `0.8691` in `ExpB`). However, in `ExpA`, `DEF06`'s `attack_overflow_rate` (`0.4528`) raised `unresolved_attack_rate` (`0.7066` vs `DEF05`'s `0.5868`), whereas in `ExpB`, `DEF06` lowered `unresolved_attack_rate` (`0.5837` vs `0.8691`).
- **Novelty Audit ([unseen_attack_novelty_audit.csv](file:///d:/FlowGuard/results/def06/novelty_audit/unseen_attack_novelty_audit.csv)):** Confirmed `global_robust_l2`, `benign_robust_l2`, and `isolation_forest` all yielded `AUROC < 0.03` (`0.0159–0.0280` on `HoldOut_DoS_16-02`; `0.0034` on `HoldOut_DDoS_21-02`) because held-out attack flow vectors fall inside the benign feature support.
- **Paired Statistical Validation ([def06_paired_statistical_tests.csv](file:///d:/FlowGuard/results/def06/cross_dataset/def06_paired_statistical_tests.csv)):** Exploratory paired comparisons over `n = 3` matched seeds (`101, 202, 303`) with Holm-Bonferroni correction; `n = 3` yields a minimum two-sided Wilcoxon p-value of `0.25` and is not claimed as universal superiority.

---

## 6. Test & Verification Results

- **Focused DEF-06 Suite:** `.venv\Scripts\python -m pytest tests/test_def06_safety_override.py -q -W error` → **`12 passed in 2.23s`** (exit code `0`).
- **Full Regression Suite:** `.venv\Scripts\python -m pytest tests -q -W error` → **`186 passed in 25.85s`** across 29 test modules (exit code `0`, zero warnings).
- **CLI Smoke Check:** `.venv\Scripts\python -m flowguard.cli --help` → exit code `0`.

---

## 7. Remaining Limitations & Unverified Claims

1. **Direct Cross-Dataset Attack Blocking:** Not demonstrated in the `ExpA`/`ExpB` capacity runs (`attack_count = 0`).
2. **Unseen-Attack Isolation:** Unsupervised flow-level novelty detectors do not isolate held-out DoS/DDoS categories (`AUROC < 0.03`).
3. **Target-Prevalence Estimation:** Severe label shift (`25%–50%` prevalence) still requires target-prior estimation or selective deferral.
4. **Physical PCAP Integration for DEF-06:** `SafetyOverrideSafe3WD` was evaluated on capture-disjoint flow CSVs with feature-space sampling; direct end-to-end physical PCAP evaluation of `SafetyOverrideSafe3WD` on `USTC-TFC2016` remains unverified.
