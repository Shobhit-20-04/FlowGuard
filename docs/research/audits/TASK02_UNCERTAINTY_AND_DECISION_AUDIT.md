# FlowGuard — Task 2: Uncertainty Propagation & Decision Calibration Audit

**Date:** `2026-12-03`  
**Audited & Updated Modules:**
- [propagator.py](file:///D:/FlowGuard/flowguard/uncertainty/propagator.py)
- [safe_3wd.py](file:///D:/FlowGuard/flowguard/decision/safe_3wd.py)
- [calibrator.py](file:///D:/FlowGuard/flowguard/decision/calibrator.py)
- Regression Tests: [test_task02_propagator_and_decision.py](file:///D:/FlowGuard/tests/test_task02_propagator_and_decision.py)

---

## 1. Classifier Probability Semantics & Monte Carlo Fixes (`propagator.py`)
- **Original Defect:** `UncertaintyPropagator.propagate()` blindly indexed `probs_flat[:, 1]` for 2D `predict_proba()` outputs without checking `classes_`, lacked `NaN`/`Inf`/range checks, crashed on empty DataFrames (`n_rows == 0`), used `assert` for `alpha_confidence`, and lacked an explicit `random_state` parameter for order-independent propagation.
- **Corrections:**
  - Added `_extract_attack_probabilities()` which inspects `classes_` (on the classifier or wrapped `.model`), resolves the exact attack class column (`[0, 1]`, `[1, 0]`, `['ATTACK', 'BENIGN']`), rejects missing `classes_`, non-binary classes, `NaN`/`Inf`, and out-of-range probabilities (`ValueError`).
  - Added explicit `ValueError` validation for `n_mc_samples >= 1` and `alpha_confidence in (0, 1)`.
  - Added clean empty-DataFrame (`n_rows == 0`) handling and optional `random_state` parameter to seed `sdum.rng` deterministically per `propagate()` call.
- **Terminology Update:** Replaced `"credible bound"` / `"Quantile Credible Interval"` terminology in `propagator.py` and `safe_3wd.py` with **empirical Monte Carlo prediction interval / quantile bounds**, explicitly distinguishing sampling-induced input-reconstruction variance from model epistemic uncertainty and calibrated aleatoric probability uncertainty.

---

## 2. SAFE-3WD Decision & Calibrator Audit (`safe_3wd.py`, `calibrator.py`)
- **Classification of SAFE-3WD:** `SafeThreeWayDecisionEngine` + `CostSensitiveThresholdCalibrator` is a **finite-grid, cost-sensitive quantile/moment threshold heuristic** (NOT a closed-form Bayes-optimal decision rule).
- **Leakage & Fallback Checks:** Thresholds `(tau_safe, tau_attack, sigma_thresh)` are fitted strictly on `calibration` data (`CostSensitiveThresholdCalibrator.fit()`). Added explicit validation for empty, length-mismatched, or non-binary `y_calibration`. Verified that when `min_coverage` cannot be satisfied, `constraint_satisfied_` is set to `False` and the calibrator falls back to maximum achievable coverage.

---

## 3. Real CSE-CIC-IDS2018 (`01-03-2018`) Calibration Findings (`n=5,000`, Seed `101`, `M=30`)

| Rate ($p$) | Raw ECE (15-bin) | Raw Brier | Cal-Split Isotonic ECE | Cal-Split Isotonic Brier | SAFE-3WD Coverage | SAFE-3WD Inv Rate | Selective Risk | Cost (`c_inv=0.15`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00` | `0.1170` | `0.0958` | `0.3394` | `0.2066` | `0.1338` | `0.8662` | `0.0179` | `0.1341` |
| `0.20` | `0.1442` | `0.1059` | `0.3463` | `0.2133` | `0.0984` | `0.9016` | `0.0346` | `0.1386` |
| `0.05` | `0.1557` | `0.1106` | `0.3508` | `0.2168` | `0.0914` | `0.9086` | `0.0219` | `0.1383` |
| `0.01` | `0.1669` | `0.1160` | `0.3582` | `0.2243` | `0.0894` | `0.9106` | `0.0201` | `0.1384` |

- **Key Finding (`DEF-05-ECE`):** Raw LightGBM 15-bin ECE is `0.1170–0.1669`. Critically, **naive Isotonic calibration on `calibration.parquet` worsens ECE to `0.3394–0.3582`** because `calibration.parquet` has `56.37%` attack prevalence vs `25.24%` in `train` and `16.24%` in `test`. Post-hoc calibration under temporal shift requires **training cross-validation calibration + prior-odds prevalence adjustment**, not direct fitting on a shifted calibration block.
- **Cost Sensitivity (`p=0.01`):** `c_inv=0.05 -> Cost=0.0472` (`Inv=0.9112`); `c_inv=0.15 -> Cost=0.1384`; `c_inv=0.30 -> Cost=0.2750`.

---

## 4. Test Verification
- **Targeted uncertainty & decision suite:** `.venv\Scripts\python -m pytest tests/test_task02_propagator_and_decision.py tests/test_sdum_and_uncertainty.py tests/test_decision_safe_3wd.py -q -W error` -> **`12 passed in 2.81s`**
- **Full repository suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`148 passed in 20.54s`** (0 failures, 0 skipped, 0 warnings).
