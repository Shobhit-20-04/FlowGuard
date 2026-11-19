"""
FlowGuard Statistical Testing & Rigor Library
=============================================

Provides non-parametric paired hypothesis testing, multiple-testing correction,
bootstrap confidence intervals, and effect size calculations for journal benchmarks:
- Paired Wilcoxon Signed-Rank Test
- Holm-Bonferroni Family-Wise Error Rate (FWER) step-down correction
- Cliff's Delta (non-parametric effect size)
- Standardized Cohen's d effect size
- 10,000-sample empirical bootstrap confidence intervals
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import stats


def compute_bootstrap_ci(
    data: Union[List[float], np.ndarray],
    n_bootstraps: int = 10000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Computes empirical bootstrap confidence interval for the sample mean.

    Returns
    -------
    Tuple[mean, ci_lower, ci_upper]
    """
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) == 1:
        return float(arr[0]), float(arr[0]), float(arr[0])

    rng = np.random.default_rng(random_state)
    boot_means = np.empty(n_bootstraps, dtype=np.float64)

    n = len(arr)
    for b in range(n_bootstraps):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[b] = np.mean(sample)

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    mean_val = float(np.mean(arr))

    return mean_val, ci_lower, ci_upper


def paired_wilcoxon_test(
    scores_a: Union[List[float], np.ndarray],
    scores_b: Union[List[float], np.ndarray],
    alternative: str = "two-sided",
) -> Tuple[float, float]:
    """
    Executes a two-sided paired Wilcoxon signed-rank test.

    Returns
    -------
    Tuple[statistic, p_value]
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b

    # If all differences are zero, p-value is 1.0
    if np.all(diff == 0.0):
        return 0.0, 1.0

    # Scipy wilcoxon handles zero differences with zero_method="wilcox"
    try:
        res = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        # Fallback when sample size is very small or all diffs zero
        return 0.0, 1.0


def holm_bonferroni_correction(
    p_values: List[float],
    alpha: float = 0.05,
) -> Tuple[List[float], List[bool]]:
    """
    Applies Holm-Bonferroni step-down procedure to control Family-Wise Error Rate (FWER).

    Returns
    -------
    Tuple[adjusted_p_values, rejected_hypotheses_mask]
    """
    m = len(p_values)
    if m == 0:
        return [], []

    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    adj_p = [0.0] * m
    rejected = [False] * m

    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed_p):
        k = rank + 1
        threshold = alpha / (m - k + 1)
        raw_adj = p_val * (m - k + 1)
        # Monotonicity enforcement
        adj_val = min(1.0, max(running_max, raw_adj))
        running_max = adj_val
        adj_p[orig_idx] = adj_val
        rejected[orig_idx] = p_val <= threshold

    return adj_p, rejected


def cliffs_delta(
    x1: Union[List[float], np.ndarray],
    x2: Union[List[float], np.ndarray],
) -> Tuple[float, str]:
    """
    Computes Cliff's Delta non-parametric effect size.

    Returns
    -------
    Tuple[delta, interpretation]
    """
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 0.0, "Undefined"

    # Vectorized comparison matrix
    diff_matrix = np.subtract.outer(a, b)
    greater = np.sum(diff_matrix > 0)
    less = np.sum(diff_matrix < 0)
    delta = float((greater - less) / (n1 * n2))

    abs_d = abs(delta)
    if abs_d < 0.147:
        interp = "Negligible"
    elif abs_d < 0.330:
        interp = "Small"
    elif abs_d < 0.474:
        interp = "Medium"
    else:
        interp = "Large"

    return delta, interp


def cohens_d(
    x1: Union[List[float], np.ndarray],
    x2: Union[List[float], np.ndarray],
) -> Tuple[float, str]:
    """
    Computes Cohen's d standardized effect size.

    Returns
    -------
    Tuple[d, interpretation]
    """
    a = np.asarray(x1, dtype=np.float64)
    b = np.asarray(x2, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0, "Undefined"

    var1 = np.var(a, ddof=1)
    var2 = np.var(b, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if s_pooled == 0.0:
        return 0.0, "Zero Variance"

    d = float((np.mean(a) - np.mean(b)) / s_pooled)
    abs_d = abs(d)
    if abs_d < 0.20:
        interp = "Negligible"
    elif abs_d < 0.50:
        interp = "Small"
    elif abs_d < 0.80:
        interp = "Medium"
    else:
        interp = "Large"

    return d, interp
