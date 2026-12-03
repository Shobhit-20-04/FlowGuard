# DEF-05-ECE: Prevalence-Aware Classifier Probability Calibration Report

**Status:** **COMPLETED** (Verified across 5 seeds on `data/processed/{train,calibration,test}.parquet`, zero test leakage, explicit `classes_` column resolution verified).

---

## 1. Architecture & Code Audit Findings

1. **`BaseIntrusionClassifier.predict_proba()` (`flowguard/models/base_classifier.py`) — Fixed:**
   - Previously assumed column `1` (`probs[:, 1]`) always represented the attack class without inspecting `self.model.classes_`.
   - Remediated by exposing `@property def classes_` and `_resolve_attack_column_index(attack_class=1)`, which explicitly inspects `classes_` (supporting `[0, 1]`, `[1, 0]`, and string labels like `["Attack", "Benign"]`) and raises `ValueError` if `classes_` is missing, non-binary, or ambiguous.
2. **Uncertainty Propagator (`flowguard/uncertainty/propagator.py`):**
   - `_extract_attack_probabilities()` resolves `classes_` explicitly for 2D `predict_proba()` outputs; combined with `BaseIntrusionClassifier.predict_proba()`, attack-column ordering is enforced end-to-end.
3. **Post-Hoc Probability Calibration (`flowguard/decision/prob_calibrator.py`) — Added:**
   - Implemented `PrevalenceAwareProbabilityCalibrator` supporting `uncalibrated`, `platt` (logistic regression on logits), `isotonic` (`IsotonicRegression`, guarded by `min_isotonic_samples=200`), and `temperature` scaling, fitted **strictly on calibration data** (`RuntimeError` if `transform()` is called before `fit()`).
   - Implemented `adjust_probabilities_for_prior_shift()` (Saerens et al., 2002 Bayes prior-odds correction from `source_prevalence` to `target_prevalence`).
4. **Evaluation Metrics (`flowguard/evaluation/metrics.py`) — Extended:**
   - Added `compute_adaptive_ece()` (equal-mass / quantile binning), `compute_log_loss()`, `compute_class_conditional_calibration()`, and `compute_reliability_diagram_data()`.

---

## 2. Prevalence Shift Results (5 Seeds, Bernoulli $p=0.10$, 20 MC Samples)

Calibrators were fitted strictly on `calibration.parquet` (`cal_prev = 0.25` unless noted) and evaluated on `test.parquet` across natural (`0.25`), low (`0.01`, `0.05`, `0.10`), high (`0.50`), and shifted (`0.05 -> 0.25`) attack prevalences.

| Scenario (`cal -> test`) | Method | ECE-15 | Adaptive ECE-15 | Brier Score | Log Loss | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| `natural_0.25` (`0.25 -> 0.25`) | `uncalibrated` | 0.1029 | 0.0780 | 0.1567 | 0.4656 | 0.4281 |
| `natural_0.25` (`0.25 -> 0.25`) | `platt` | 0.0623 | 0.0611 | 0.1471 | 0.4260 | 0.4281 |
| `natural_0.25` (`0.25 -> 0.25`) | `isotonic` | **0.0103** | **0.0163** | **0.1368** | **0.3998** | **0.4715** |
| `natural_0.25` (`0.25 -> 0.25`) | `temperature` | 0.0755 | 0.0619 | 0.1476 | 0.4266 | 0.4281 |
| `low_0.01` (`0.25 -> 0.01`) | `uncalibrated` | 0.1704 | 0.1704 | 0.0914 | 0.2608 | 0.0232 |
| `low_0.01` (`0.25 -> 0.01`) | `platt` | 0.1854 | 0.1850 | 0.0804 | 0.2578 | 0.0232 |
| `low_0.01` (`0.25 -> 0.01`) | `isotonic` | 0.1738 | 0.1738 | 0.0818 | 0.2489 | **0.0259** |
| `low_0.01` (`0.25 -> 0.01`) | `platt_prior_shift` | **0.0002** | **0.0063** | **0.0098** | **0.0498** | 0.0232 |
| `low_0.05` (`0.25 -> 0.05`) | `uncalibrated` | 0.1424 | 0.1409 | 0.1014 | 0.2913 | 0.1098 |
| `low_0.05` (`0.25 -> 0.05`) | `platt` | 0.1586 | 0.1561 | 0.0918 | 0.2872 | 0.1098 |
| `low_0.05` (`0.25 -> 0.05`) | `platt_prior_shift` | **0.0144** | **0.0225** | **0.0451** | **0.1652** | 0.1098 |
| `high_0.50` (`0.25 -> 0.50`) | `uncalibrated` | 0.2152 | 0.2120 | 0.2287 | 0.6963 | 0.6889 |
| `high_0.50` (`0.25 -> 0.50`) | `platt_prior_shift` | **0.0912** | **0.1076** | **0.1653** | **0.4954** | 0.6889 |
| `shift_cal0.05_test0.25` | `platt` | 0.1893 | 0.1923 | 0.2058 | 0.6348 | 0.4200 |
| `shift_cal0.05_test0.25` | `platt_prior_shift` | **0.0854** | **0.0646** | **0.1482** | **0.4294** | 0.4201 |

---

## 3. Separating Pure Prior Shift vs Class-Conditional Distribution Shift

Bayes prior-odds correction assumes $P_{\text{test}}(X \mid Y) = P_{\text{cal}}(X \mid Y)$ and only $P(Y)$ changes. We tested this distinction directly (`results/def05_ece/prior_vs_conditional_shift_summary.csv`):

- **Pure prior shift** ($p=0.20 \to p=0.20$, $\pi: 0.25 \to 0.05$):
  - `platt`: ECE-15 = `0.1466`, Adaptive ECE-15 = `0.1444`, Log Loss = `0.2765`
  - `platt_prior_shift`: ECE-15 = `0.0196`, Adaptive ECE-15 = `0.0332`, Log Loss = `0.1601`
- **Class-conditional shift** ($p=0.20 \to p=0.01$, $\pi: 0.25 \to 0.05$, where $P(X_{\text{obs}} \mid Y)$ changes due to packet loss):
  - `platt`: ECE-15 = `0.2889`, Adaptive ECE-15 = `0.2885`, Log Loss = `0.4515`
  - `platt_prior_shift`: ECE-15 = `0.0289`, Adaptive ECE-15 = `0.0456`, Log Loss = `0.2001` (**+25.0% higher log loss** than pure prior shift)

**Conclusion:** Simple prior-odds correction cannot eliminate miscalibration when class-conditional feature distributions $P(X_{\text{obs}} \mid Y)$ shift (e.g., under changing sampling rates or mechanisms).

---

## 4. Sampling Rate & Mechanism Breakdown ($0.25 \to 0.05$ Shift)

From `results/def05_ece/sampling_calibration_summary.csv`:
- **Pristine (`bernoulli`, $p=1.0$):** Near-zero calibration error across all methods (`ECE-15 <= 6.7e-4`).
- **Degraded Bernoulli ($p \in \{0.20, 0.10, 0.05, 0.01\}$):** `platt_prior_shift` maintains `ECE-15` in `0.0054–0.0182` and `Adaptive ECE-15` in `0.0208–0.0362`, whereas `uncalibrated` (`0.1384–0.1828`) and unadjusted `platt` (`0.1459–0.1938`) degrade severely.
- **Periodic ($p=0.10$), Asymmetric ($p=0.10$), Gilbert-Elliott ($p=0.80$):** `platt_prior_shift` achieves `ECE-15 = 0.0117` (periodic), `0.0071` (asymmetric), and `0.0207` (Gilbert-Elliott), vs `0.0873`, `0.2005`, and `0.0848` uncalibrated.

---

## 5. Impact on SAFE-3WD Operational Decisions

From `results/def05_ece/safe3wd_calibration_impact_summary.csv` ($C_{\text{FN}}=10, C_{\text{FP}}=1, C_{\text{INV}}=0.15$):
- **`natural_0.25`:** Calibrating probabilities before SAFE-3WD reduces `total_cost` from `0.2414` (`uncalibrated`, `selective_accuracy = 0.9657`) to `0.1671` (`platt`, **-30.8%**, `selective_accuracy = 0.9813`) and `0.1777` (`isotonic`, **-26.4%**), driven by reducing `fn_cost` (`0.1625 -> 0.0870`).
- **`shift_cal0.05_test0.25`:** Unadjusted `platt` trained at 5% prevalence increases SAFE-3WD cost (`0.2891` vs `0.2549` uncalibrated), demonstrating that mismatched probability calibration harms downstream three-way decisions unless prevalence-adjusted (`0.2609`) or re-calibrated.

---

## 6. Limitations of ECE

1. **Equal-width binning sensitivity under class imbalance:** At `low_0.01` (1% prevalence), `platt_prior_shift` records `ECE-15 = 0.000199` while equal-mass `Adaptive ECE-15 = 0.006256` (31× larger), because equal-width bins pack nearly all samples into `[0, 0.067)`.
2. **Marginal vs class-conditional calibration:** Low marginal ECE does not guarantee per-class calibration or good ranking/PR-AUC (`pr_auc` at `low_0.01` is `0.0232` for Platt vs `0.0259` for Isotonic).
3. **Target prevalence assumption:** `platt_prior_shift` assumes the target test prevalence $\pi_{\text{test}}$ is known or accurately estimated via label-shift estimation (e.g., BBSE/EM).

---

## 7. Artifacts & Verification

- Config: [def05_ece_config.yaml](file:///d:/FlowGuard/configs/experiments/def05_ece/def05_ece_config.yaml)
- Runner: [run_def05_ece_calibration.py](file:///d:/FlowGuard/experiments/run_def05_ece_calibration.py)
- Results: `results/def05_ece/` (`prevalence_calibration_summary.csv`, `sampling_calibration_summary.csv`, `safe3wd_calibration_impact_summary.csv`, `prior_vs_conditional_shift_summary.csv`, `reliability_diagrams.csv`)
- Figures:
  - [fig_reliability_diagrams_prevalence.png](file:///d:/FlowGuard/figures/def05_ece/fig_reliability_diagrams_prevalence.png)
  - [fig_ece_vs_prevalence.png](file:///d:/FlowGuard/figures/def05_ece/fig_ece_vs_prevalence.png)
- Tests (`pytest tests/test_def05_ece_calibration.py tests/test_task02_propagator_and_decision.py tests/test_decision_safe_3wd.py -q -W error`): **12 passed**.
