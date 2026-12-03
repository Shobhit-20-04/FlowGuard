# FlowGuard — Statistical Validation Report

**Source Data:** [all_seed_results.csv](file:///D:/FlowGuard/experiments/results_real_2018/RAW_SEED_RESULTS/all_seed_results.csv)  
**Generated Tables:**
- [STATISTICAL_TEST_RESULTS.csv](file:///D:/FlowGuard/data/manifests/STATISTICAL_TEST_RESULTS.csv) (`44` paired comparisons)
- [CONFIDENCE_INTERVALS.csv](file:///D:/FlowGuard/data/manifests/CONFIDENCE_INTERVALS.csv) (`55` 95% bootstrap CIs)
- [EFFECT_SIZES.csv](file:///D:/FlowGuard/data/manifests/EFFECT_SIZES.csv) (`44` Cohen's $d$ & Cliff's $\delta$ records)

---

## 1. Statistical Design & Honest Sample-Size Disclosure
- **Pairing & Resampling Unit:** Random seed replicate (`42, 123, 456`, $n = 3$ paired replicates per condition). Individual network flows are **not** bootstrapped or treated as independent replications.
- **Bootstrap Strategy:** `1,000` empirical bootstrap resamples per `(condition, sampling_rate, method)` with `random_state = 42`.
- **Non-Parametric Hypothesis Testing & Power Limitation:**
  Two-sided paired Wilcoxon signed-rank tests (`zero_method="wilcox"`) with Holm-Bonferroni FWER correction ($\alpha = 0.05$) were computed across all `44` `(FlowGuard vs Baseline)` pairs.
  - **Honest Finding:** Because $n = 3$ paired seeds has a mathematical minimum two-sided Wilcoxon $p$-value of $2 \times (1/2)^3 = 0.25$, **none** of the 44 comparisons reach `significant_alpha_0_05 = True` under a two-sided Wilcoxon test (`raw_p_value = 0.25`, `holm_adjusted_p = 1.0`), even though **all 44 comparisons** exhibit **Large negative effect sizes** (Cliff's $\delta = -1.0$, Cohen's $d < -2.0$, e.g. $d = -8.39$ vs B3 and $d = -13.91$ vs B1 at $p=0.01$ Bernoulli).
  - **Actionable Note:** Achieving non-parametric Wilcoxon $p < 0.05$ after Holm-Bonferroni correction requires $n \ge 6$–$10$ independent seeds.

## 2. Classification of Evidence
- **Real CSE-CIC-IDS2018 (`01-03-2018`) Benchmark, Robustness & MC Convergence:** **`[VERIFIED]`**
- **Synthetic Journal Suite (`results_journal/`):** **`[HISTORICAL]`**
- **Physical PCAP & CIC-IDS2017 Validation:** **`[BLOCKED]`**
