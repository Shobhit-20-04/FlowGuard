"""
Unit & Integration Tests for FlowGuard Journal Publication Suite
================================================================

Validates statistical testing routines, calibration metrics, and artifact generation:
- Paired Wilcoxon Signed-Rank Test
- Holm-Bonferroni FWER step-down correction
- Cliff's Delta non-parametric effect size
- Cohen's d standardized effect size
- Empirical bootstrap confidence interval calculation
- Calibration statistics (ECE, MCE, Brier score)
"""

import os
import numpy as np
import pytest

from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)
from experiments.journal.exp6_calibration import compute_calibration_stats


def test_compute_bootstrap_ci_coverage():
    """Verifies that bootstrap confidence intervals bound sample mean correctly."""
    data = [10.0, 11.0, 10.5, 9.5, 10.2, 10.8, 9.9, 10.1]
    mean_val, ci_low, ci_high = compute_bootstrap_ci(data, n_bootstraps=2000, random_state=42)

    assert np.isclose(mean_val, np.mean(data))
    assert ci_low <= mean_val <= ci_high
    assert ci_low >= 9.0
    assert ci_high <= 12.0


def test_paired_wilcoxon_test():
    """Verifies Wilcoxon signed-rank test calculation and fallback handling."""
    # Clearly distinct pairs with N=6 (minimum sample size for two-sided p < 0.05)
    scores_a = [0.10, 0.12, 0.11, 0.09, 0.10, 0.08]
    scores_b = [0.50, 0.48, 0.52, 0.49, 0.51, 0.53]
    stat, p_val = paired_wilcoxon_test(scores_a, scores_b)
    assert p_val < 0.05

    # Identical pairs (diff = 0)
    stat_zero, p_val_zero = paired_wilcoxon_test(scores_a, scores_a)
    assert p_val_zero == 1.0


def test_holm_bonferroni_correction():
    """Verifies Holm-Bonferroni FWER step-down adjustment."""
    raw_p = [0.001, 0.012, 0.045, 0.20, 0.80]
    adj_p, rejected = holm_bonferroni_correction(raw_p, alpha=0.05)

    assert len(adj_p) == len(raw_p)
    assert len(rejected) == len(raw_p)
    # Adjusted p-values must be >= raw p-values and <= 1.0
    for r, a in zip(raw_p, adj_p):
        assert a >= r
        assert a <= 1.0
    # Smallest p-value should be rejected
    assert rejected[0] is True
    # Largest p-value should not be rejected
    assert rejected[-1] is False


def test_cliffs_delta_effect_size():
    """Verifies Cliff's Delta computation across distinct distributions."""
    x1 = [1, 2, 3, 4, 5]
    x2 = [10, 11, 12, 13, 14]
    delta, interp = cliffs_delta(x1, x2)
    assert delta == -1.0
    assert interp == "Large"

    delta_id, interp_id = cliffs_delta(x1, x1)
    assert delta_id == 0.0
    assert interp_id == "Negligible"


def test_cohens_d_effect_size():
    """Verifies Cohen's d effect size computation."""
    x1 = [10.0, 10.5, 9.8, 10.2]
    x2 = [5.0, 5.2, 4.9, 5.1]
    d, interp = cohens_d(x1, x2)
    assert d > 2.0
    assert interp == "Large"


def test_compute_calibration_stats():
    """Verifies ECE, MCE, and Brier Score calculations."""
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    # Well calibrated predictions
    probs_good = np.array([0.9, 0.85, 0.1, 0.15, 0.8, 0.2, 0.75, 0.05])
    ece_good, mce_good, bs_good, bins_good = compute_calibration_stats(y_true, probs_good, n_bins=5)

    assert 0.0 <= ece_good <= 1.0
    assert 0.0 <= mce_good <= 1.0
    assert bs_good < 0.10  # low Brier score for good predictions
    assert len(bins_good) == 5

    # Completely inverted predictions (terrible calibration)
    probs_bad = 1.0 - probs_good
    ece_bad, mce_bad, bs_bad, _ = compute_calibration_stats(y_true, probs_bad, n_bins=5)
    assert bs_bad > bs_good
    assert ece_bad > ece_good


def test_journal_artifacts_exist():
    """Verifies that all 8 publication figures and experimental summary CSVs exist."""
    fig_dir = "experiments/journal/figures"
    results_dir = "experiments/results_journal"

    expected_figures = [
        "fig1_unseen_rates_generalization",
        "fig2_rate_drift_resilience",
        "fig3_burst_loss_and_asymmetry",
        "fig4_cost_sensitivity_surface",
        "fig5_ablation_component_waterfall",
        "fig6_reliability_diagrams_ece",
        "fig7_latency_vs_mc_samples",
        "fig8_risk_coverage_tradeoff",
    ]

    for fig_name in expected_figures:
        pdf_path = os.path.join(fig_dir, f"{fig_name}.pdf")
        png_path = os.path.join(fig_dir, f"{fig_name}.png")
        assert os.path.exists(pdf_path), f"Missing vector PDF: {pdf_path}"
        assert os.path.exists(png_path), f"Missing 300 DPI PNG: {png_path}"

    expected_results = [
        "exp1_unseen_rates_summary.csv",
        "exp2_rate_drift_summary.csv",
        "exp3_burst_loss_summary.csv",
        "exp4_cost_sensitivity_summary.csv",
        "exp5_ablations_summary.csv",
        "exp6_calibration_summary.csv",
        "exp7_m_scaling.csv",
    ]

    for res_name in expected_results:
        res_path = os.path.join(results_dir, res_name)
        assert os.path.exists(res_path), f"Missing summary artifact: {res_path}"
