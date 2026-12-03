# FlowGuard — Task 8: Research Documentation & Publication Readiness Report

**Audit Date:** `2026-12-03`  
**Updated Core Docs:** [README.md](file:///D:/FlowGuard/README.md), [METHODOLOGY.md](file:///D:/FlowGuard/docs/METHODOLOGY.md)

---

## 1. Claim-to-Evidence Matrix

| Research Claim | Supporting Implementation | Supporting Experiment | Evidence Status | Limitation |
|---|---|---|---|---|
| Exact Binomial / NegBin & `k=0` Logarithmic/Geometric packet inversion | `distortion_math.py`, `sdum.py` | `test_distortion_math_audit.py` (50,000-term numerical ref) | **Verified** | Assumes i.i.d. Bernoulli sampling |
| DEF-04 fixes sparse forward-packet overestimation | `sdum.py#_compute_empirical_binomial_posterior_cdf` | `def04_multiseed_results.csv` (10 seeds, $p_{\text{holm}}=0.0234$) | **Verified** | Bounded by $\max \mathcal{S}_{\text{train}} = 1,857$; single-day CSV |
| DEF-05 fixes forward-byte calibration & zero-payload handling | `sdum.py#_sample_conditional_bytes` | `def05_multiseed_results.csv` (10 seeds, 90% PI `87.4%–91.1%`, $p_{\text{holm}}=0.0117$) | **Verified** | `11_to_50_pkts` at $p=0.01$ remains `58.5%` covered; single-day CSV |
| FlowGuard reduces operational cost & selective risk vs B1–B4 | `safe_3wd.py`, `calibrator.py`, `revalidate_real2018_e2e.py` | `task07_e2e_summary.csv` (10 seeds, `0.1325–0.1430` vs B3 `0.8550–0.8687`, $p_{\text{holm}}=0.0137$) | **Partially verified** | Single capture day; requires `86.4%–93.3%` deferral; feature-space simulation |
| Synthetic reconstruction & $M \ge 30$ MC convergence | `sdum.py`, `propagator.py` | `results_journal/reconstruction_quality_benchmark.csv`, `mc_convergence_sweep.csv` | **Synthetic-only** | Synthetic distribution assumptions |
| Physical PCAP packet-level validation | `pcap_sampler.py`, `run_pcap_validation.py` | `PCAP_EXPERIMENT_MANIFEST.csv` (`0` PCAPs) | **Blocked** | `0` real `.pcap` files local; post-discovery runner stub |
| Cross-dataset generalization (`CIC-IDS2017 <-> CSE-CIC-IDS2018`) | `real_datasets.py`, `schema.py` | `DATASET_PROVENANCE_MANIFEST.csv` (`0/8` 2017 CSVs) | **Blocked** | Missing 2017 CSVs and 9/10 2018 days |
| Classifier probabilities are well-calibrated (low ECE) | `base_classifier.py`, `calibrator.py` | `task07_e2e_summary.csv` (15-bin ECE `0.1205–0.1706`) | **Incorrect / Refuted** | Uncalibrated LightGBM + temporal prevalence shift (`25.2% -> 56.4% -> 16.2%`) |
| FlowGuard beats B3 on forced-binary F1 / ROC-AUC | `baselines.py` | `task07_e2e_summary.csv` (B3 F1 `0.6158` vs FG `0.5975` at $p=0.01$) | **Incorrect / Refuted** | B3 wins forced-binary classification under sampling |
| SAFE-3WD is closed-form Bayes-optimal | `safe_3wd.py` | Code inspection (`#L130-L174`) | **Unsupported** | Cost-calibrated quantile/moment interval heuristic |

---

## 2. Publication Package & Figure/Table Audit
- **Verified & Current Figures:** `docs/research/figures/def05_calibration_by_rate.png` and `def05_error_and_buckets.png` trace directly to `def05_multiseed_results.csv` and `def05_bucket_analysis.csv` (`10` seeds `101..1010`, `n=3,000`/seed).
- **Stale Publication Tables Flagged (`docs/research/publication_package/TABLES/`):**
  - `table1_real2018_baseline_comparison.csv` and `table2_real2018_reconstruction.csv` reflect the **pre-DEF-04/DEF-05 `n=3` seed** run (`BASELINE_COMPARISON.csv`, `RECONSTRUCTION_METRICS.csv`) and are superseded by `task07_e2e_summary.csv`, `def04_multiseed_results.csv`, and `def05_multiseed_results.csv`.
  - `table3_real2018_mc_convergence.csv` and `table4_synthetic_ablations.csv` trace to `mc_convergence_real_2018.csv` and `results_journal/exp5_ablations_summary.csv` respectively.
- **Documentation Structure:** Historical reports in `docs/research/publication_audit/` and `docs/research/independent_audit/` are preserved (not overwritten) for audit traceability, while current verified findings reside in `docs/research/comprehensive_audit/` and `docs/research/audits/TASK01..TASK08`.

---

## 3. Honest Publication-Readiness Verdict
- **Internal Departmental / Advisor Review:** **READY** (`156/156` tests passing under `-W error`, sound mathematics, 10-seed DEF-04/DEF-05/E2E revalidation on `CSE-CIC-IDS2018 01-03-2018`, complete audit trail).
- **External Peer-Reviewed Journal Submission:** **NOT READY** until:
  1. Remaining 9 CSE-CIC-IDS2018 days and CIC-IDS2017 CSVs are acquired and evaluated (`DEF-01`).
  2. At least one real `.pcap` capture is evaluated through a completed `run_pcap_validation.py` (`DEF-02`).
  3. Base classifier probability calibration (`ECE = 0.121–0.171`) is resolved using prevalence-aware CV calibration (`DEF-05-ECE`).
  4. `publication_package/TABLES/` and manuscript draft are refreshed with the 10-seed post-DEF-05 results (`task07_e2e_summary.csv`).
