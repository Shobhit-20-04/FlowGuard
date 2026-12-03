# FlowGuard: Final Independent Journal Submission Readiness Audit

**Audit Date:** `2026-12-03`  
**Reviewer Role:** External Peer Reviewer & Reproducibility Auditor  
**Audited Git HEAD:** `b743640` (`audit(phase2): complete Tasks 1-9 mathematical, calibration, pipeline, provenance, and 10-seed real-data validation`)

---

## Overall Verdict: **CONDITIONALLY READY — MINOR ISSUES**

*(Note: If the target journal requires physical real-PCAP packet-level validation and cross-dataset `CIC-IDS2017 <-> CSE-CIC-IDS2018` evaluation as mandatory acceptance criteria rather than explicitly scoped limitations, the verdict is **NOT READY — MAJOR EVIDENCE GAPS** due to local absence of CIC-IDS2017 CSVs and real PCAP captures.)*

---

## 1. Closure Verification of Defect Register (DEF-01 through DEF-05-ECE)

| Defect ID | Closure Report | Verified Status | Independent Audit Finding |
|---|---|---|---|
| **DEF-01** | [DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md](file:///d:/FlowGuard/docs/research/audits/DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md) | **PARTIAL (`CSE-CIC-IDS2018` 4-Day Verified; `CIC-IDS2017` Blocked)** | 4 genuine capture days (`3,041,320` flows, 3 attack families) chronologically split and evaluated over 5 seeds (`[101..505]`). `0/8` CIC-IDS2017 CSVs locally (`BLOCKED_NO_LOCAL_CSVS`). |
| **DEF-02** | [DEF02_REAL_PCAP_VALIDATION_REPORT.md](file:///d:/FlowGuard/docs/research/audits/DEF02_REAL_PCAP_VALIDATION_REPORT.md) | **BLOCKED (Code Remediated; 0 Real PCAPs)** | `pcap_sampler.py` fixes fake `0.0.0.0:0` flows, adds PCAPNG `ValueError`, VLAN `0x8100`, fragment skipping, L4 payload vs frame byte separation, and explicit counters. `0` real PCAPs locally (smallest S3 `pcap.zip` = `36.75 GB`). |
| **DEF-04** | [DEF04_CORRECTION_REPORT.md](file:///d:/FlowGuard/docs/research/DEF04_CORRECTION_REPORT.md) | **VERIFIED** | Empirical Bayes Binomial posterior for sparse forward counts (`k in {0, 1, 2}`), Haldane/Uniform Negative Binomial for `k >= 3`. |
| **DEF-05** | [DEF05_FORWARD_BYTE_CALIBRATION_REPORT.md](file:///d:/FlowGuard/docs/research/DEF05_FORWARD_BYTE_CALIBRATION_REPORT.md) | **VERIFIED** | Conditional hurdle + empirical payload-per-packet model removes invalid 20-byte IP-header floor on L4 payload bytes. |
| **DEF-05-ECE** | [DEF05_ECE_CALIBRATION_REPORT.md](file:///d:/FlowGuard/docs/research/audits/DEF05_ECE_CALIBRATION_REPORT.md) | **VERIFIED** | Fixed `BaseIntrusionClassifier.predict_proba()` `classes_` ordering bug; added leak-free Platt/Isotonic/Temperature/Prior-Shift calibration; evaluated 5 seeds across `1%–50%` prevalence & separated pure prior shift from class-conditional shift. |
| **10-Seed Refresh** | [FINAL_10_SEED_REPLICATION_REPORT.md](file:///d:/FlowGuard/docs/research/audits/FINAL_10_SEED_REPLICATION_REPORT.md) | **VERIFIED** | Regenerated all publication tables, figures, paired Wilcoxon + Holm-Bonferroni tests, Cliff's $\delta$, and provenance index across 10 seeds (`[101..1010]`). |

---

## 2. Independent Verification Results

1. **Critical Test Suite Re-run (`pytest ... -q -W error`):**
   - **73 passed, 1 failed** across the 9 critical audit test modules (`test_distortion_math_audit.py`, `test_def04_sparse_forward_posterior.py`, `test_def05_forward_byte_calibration.py`, `test_def05_ece_calibration.py`, `test_pcap_sampler.py`, `test_task02_propagator_and_decision.py`, `test_task03_data_pipeline_audit.py`, `test_task04_acquisition_and_provenance.py`, `test_task05_statistical_audit.py`).
   - **Full suite:** **163 passed, 1 failed**.
   - **Exact failure:** `tests/test_task04_acquisition_and_provenance.py::test_existing_file_reports_local_hash_and_preserves_download_date` fails because `cse_rows[0]` now matches a newly downloaded `CSE-CIC-IDS2018` CSV sorted alphabetically before `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`.
2. **Independent Table & Figure Regeneration:**
   - Re-ran `.venv\Scripts\python experiments/generate_final_publication_artifacts.py` -> exited with code `0` and deterministically regenerated `tables/publication_final/*.csv`, `tables/publication_final/*.md`, `figures/publication_final/*.png`, and `EXPERIMENT_PROVENANCE_INDEX.csv`.
3. **Honesty Check (Negative Results & Baseline Wins):**
   - Confirmed both [FINAL_10_SEED_REPLICATION_REPORT.md](file:///d:/FlowGuard/docs/research/audits/FINAL_10_SEED_REPLICATION_REPORT.md) and [DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md](file:///d:/FlowGuard/docs/research/audits/DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md) explicitly report where `B3: Sampling-Augmented` outperforms FlowGuard on static/seen sampling regimes (`cost = 0.0006–0.0120` vs `0.0846–0.2062` on synthetic Bernoulli; `0.0873` vs `0.2250` on `Wednesday-21-02-2018` DDoS), where `B1/B2/B4` win on mild synthetic `periodic`/`asymmetric` distortions, and where `FlowGuard+Platt` is required to fix uncalibrated `FlowGuard` at `p=0.20` (`0.3951 -> 0.0846`).

---

## 3. Prioritized Remaining Issues Before Submission

1. **[P0 — Git Provenance] Commit Tasks 11–14 Changes:** `git status -s` shows all Tasks 11–14 scripts, source fixes, configs, results, tables, figures, and audit reports are uncommitted relative to `HEAD` (`b743640`). Commit all verified artifacts so the manuscript cites an immutable Git SHA.
2. **[P1 — Test Hygiene] Fix `test_task04_acquisition_and_provenance.py`:** Update line 76 to filter `cse_rows` by `original_archive_name == "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"` instead of indexing `cse_rows[0]`, bringing the full suite to `164/164` passing.
3. **[P1 — Doc Sync] Archive or Update `docs/research/publication_package/FINAL_RESEARCH_RESULTS.md`:** That pre-Task-11 document still states single-day (`01-03-2018`) and pre-DEF-05-ECE metrics; supersede it explicitly with [FINAL_10_SEED_REPLICATION_REPORT.md](file:///d:/FlowGuard/docs/research/audits/FINAL_10_SEED_REPLICATION_REPORT.md) and [DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md](file:///d:/FlowGuard/docs/research/audits/DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md).
4. **[P2 — External Data Scope] Document Scope Boundaries in Manuscript:** Explicitly state in the Threats to Validity section that (a) `CIC-IDS2017` cross-dataset transfer and (b) raw `.pcap` packet-sequence validation remain `BLOCKED` locally (`0` files).
