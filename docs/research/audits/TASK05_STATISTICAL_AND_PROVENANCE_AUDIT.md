# FlowGuard — Task 5: Statistical Validation & Experiment Provenance Audit

**Date:** `2026-12-03`  
**Audited & Updated Files:**
- [run_statistical_audit.py](file:///D:/FlowGuard/scripts/run_statistical_audit.py)
- [stat_tests.py](file:///D:/FlowGuard/experiments/journal/stat_tests.py)
- [EXPERIMENT_EVIDENCE_INDEX.csv](file:///D:/FlowGuard/data/manifests/EXPERIMENT_EVIDENCE_INDEX.csv)
- Regression Tests: [test_task05_statistical_audit.py](file:///D:/FlowGuard/tests/test_task05_statistical_audit.py)

---

## 1. Verified Defects & Fixes
1. **Seed-Pairing Verification (`extract_verified_seed_pairs()`):**
   - *Original Issue:* `run_statistical_audit.py` only checked `len(x_fg) == len(x_b)` after `.sort_values("seed")`, without verifying identical seed IDs, uniqueness (no duplicate seeds), or finiteness.
   - *Correction:* `extract_verified_seed_pairs()` explicitly rejects missing methods, duplicate seeds, mismatched seed IDs, and non-finite values, and logs the verified seed list in `pairing_unit`.
2. **Dynamic Evidence Index (`build_dynamic_evidence_index()`):**
   - *Original Issue:* `EXPERIMENT_EVIDENCE_INDEX.csv` was built from hardcoded dictionaries and labeled the pre-DEF-04/05 3-seed benchmark as `VERIFIED`.
   - *Correction:* Now reads actual configs (`benchmark_config.json`), dataset provenance (`DATASET_PROVENANCE_MANIFEST.csv`), PCAP manifest (`PCAP_EXPERIMENT_MANIFEST.csv`), and raw CSVs (`all_seed_results.csv`, `def04_multiseed_results.csv`, `def05_multiseed_results.csv`). Retains `BLOCKED` for PCAP and CIC-IDS2017, marks `REAL_2018_BENCHMARK` as `HISTORICAL_PRE_DEF04_05`, and marks 10-seed `DEF04` and `DEF05` audits as `VERIFIED`.

---

## 2. Statistical Methodology & Small-Sample Limitations
- **Resampling Unit:** Bootstrap CIs (`compute_bootstrap_ci`) and paired Wilcoxon tests (`paired_wilcoxon_test`) operate strictly on **independent random-seed replicates**, never treating individual flows within a seed as independent replicates.
- **Small-Sample Limitation (`n=3` vs `n=10`):**
  - On `REAL_2018_BENCHMARK` (`n=3` seeds: `42, 123, 456`), the minimum achievable two-sided Wilcoxon $p$-value is `0.25` (so `holm_adjusted_p = 1.0`, `significant_alpha_0_05 = False` across all `44` tests despite Cliff's $\delta = -1.0$).
  - On `DEF-04` and `DEF-05` (`n=10` seeds: `101..1010`), paired Wilcoxon + Holm-Bonferroni achieves `p_holm = 0.0234` (DEF-04) and `p_holm = 0.0117` (DEF-05).
- **Baseline Fairness Transparency:** Reported results explicitly separate forced-binary B1–B3 (`coverage = 1.0`, where B3 wins forced-binary F1 `0.580` vs `0.554` at $p=0.01$) from selective SAFE-3WD (`coverage = 0.065–0.127`, `87%–94%` investigation rate).

---

## 3. Test Verification
- **Targeted statistical & provenance tests:** `.venv\Scripts\python -m pytest tests/test_task05_statistical_audit.py -q -W error` -> **`2 passed in 1.10s`**.
- **Full repository suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`155 passed in 20.59s`** (0 failures, 0 skipped, 0 warnings).
