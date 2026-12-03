# FlowGuard — Results Consistency & Discrepancy Audit

**Policy:** Historical raw evidence in `experiments/results_journal/` is preserved untouched. All discrepancies are traced to their exact measurement, configuration, or codebase-evolution differences.

---

## 1. Reconciled Historical & Live Discrepancies

| Discrepancy | Observed Values | Root Cause & Exact Reconciliation |
|:---|:---|:---|
| **Automated Test Count** | `64` vs `77` vs `78` vs **`90`** | `64` was an early README count; `77` was the Phase 2 baseline (`44b54f1`); `78` was a historical doc miscount; adding `test_scientific_audit_regressions.py` (`7`), `test_canonical_pipeline_and_leakage.py` (`4`), and `test_pcap_sampler.py` (`2`) brings the current verified suite to **`90` tests**. |
| **Test Execution Time** | `19.64s` vs `39.06s` vs `64.44s` | Wall-clock variance across different background CPU loads on the Windows host (e.g., `18.99s`–`20.76s` for 77–84 tests; `45.85s`–`48.68s` under higher load for 88 tests). |
| **$M=20$ Latency** | `238.29 us` vs `324.24 us` | `exp7_m_scaling.csv` measures the `UncertaintyPropagator` $M$-scaling loop (`238.29 us/flow`), whereas `exp7_component_breakdown.csv` sums all 3 pipeline stages separately (`209.11 us` SDUM + `111.63 us` LightGBM + `3.51 us` SAFE-3WD = `324.24 us/flow`). |
| **Synthetic Benchmark Cost** | `0.1677` vs `0.2186` | `0.1677` is from `safe3wd_mandatory_comparison_summary.csv` at $p=0.01$; `0.2186` is `A0: Full FlowGuard` from `exp5_ablations_summary.csv` under its ablation subset and threshold configuration. |
| **Dataset Row Counts** | `50,000` vs `331,100` vs `0` | `data/processed/` holds `50,000` synthetic flows (`32.5k / 7.5k / 10k`, `56` cols); `data/processed_real_2018/` holds `331,100` real CSE-CIC-IDS2018 (`01-03-2018`) flows (`215,218 / 49,670 / 66,212`, `69` active cols); `CIC-IDS2017` has `0` files (`BLOCKED`). |
