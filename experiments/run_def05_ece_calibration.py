"""
DEF-05-ECE: Prevalence-Aware Classifier Probability Calibration Experiment
========================================================================

Evaluates FlowGuard classifier and UncertaintyPropagator probability calibration
across natural, low, high, and shifted attack prevalences, separating pure
prior-probability shift from class-conditional sampling-rate / mechanism shift.

Fits all calibrators strictly on calibration data (zero test leakage) and
measures ECE, Adaptive ECE, Brier Score, Log Loss, PR-AUC, Class-Conditional
Calibration, Reliability Diagrams, and SAFE-3WD decision cost impact.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import compute_bootstrap_ci
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.prob_calibrator import PrevalenceAwareProbabilityCalibrator
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_brier_score,
    compute_class_conditional_calibration,
    compute_expected_calibration_error,
    compute_log_loss,
    compute_reliability_diagram_data,
    compute_selective_metrics,
)
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel
from sklearn.metrics import average_precision_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _resample_prevalence(
    X: pd.DataFrame,
    y: pd.Series,
    target_prevalence: float,
    n_samples: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Subsamples/resamples (with replacement only if class count < needed) to achieve exact target prevalence."""
    y_arr = np.asarray(y, dtype=np.int32)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    n_pos = max(1, int(round(n_samples * target_prevalence)))
    n_neg = max(1, n_samples - n_pos)

    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=(n_pos > len(pos_idx)))
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=(n_neg > len(neg_idx)))

    idx = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(idx)
    return X.iloc[idx].reset_index(drop=True), y_arr[idx]


def _apply_sampling(
    sim: PacketSamplingSimulator,
    X: pd.DataFrame,
    mechanism: str,
    rate: float,
) -> pd.DataFrame:
    if rate >= 1.0 and mechanism == "bernoulli":
        return X.copy()
    if mechanism == "bernoulli":
        return sim.sample_random(X, sampling_rate=rate)
    if mechanism == "periodic":
        interval = max(2, int(round(1.0 / max(rate, 1e-4))))
        return sim.sample_periodic(X, sampling_interval=interval)
    if mechanism == "asymmetric":
        return sim.sample_asymmetric(X, forward_rate=rate, backward_rate=max(0.01, rate * 0.2))
    if mechanism == "gilbert_elliott":
        return sim.sample_burst_loss(X, loss_rate=1.0 - rate, burst_length=3.0)
    raise ValueError(f"Unsupported mechanism: {mechanism}")


def _calibrate_risk_profile(
    rp: RiskProfile,
    calibrator: PrevalenceAwareProbabilityCalibrator,
    target_prevalence: float = None,
) -> RiskProfile:
    """Applies fitted monotonic probability calibrator element-wise to raw MC risk matrix."""
    n, s = rp.raw_risk_matrix.shape
    flat_cal = calibrator.transform(rp.raw_risk_matrix.ravel(), target_prevalence=target_prevalence)
    mat = flat_cal.reshape(n, s)
    return RiskProfile(
        risk_min=np.min(mat, axis=1),
        risk_max=np.max(mat, axis=1),
        risk_mean=np.mean(mat, axis=1),
        risk_variance=np.var(mat, axis=1),
        risk_std=np.std(mat, axis=1),
        risk_spread=np.max(mat, axis=1) - np.min(mat, axis=1),
        risk_median=np.median(mat, axis=1),
        raw_risk_matrix=mat,
        risk_q05=np.percentile(mat, 5.0, axis=1),
        risk_q95=np.percentile(mat, 95.0, axis=1),
        alpha_confidence=rp.alpha_confidence,
        risk_q_low=np.percentile(mat, 100.0 * (1.0 - rp.alpha_confidence) / 2.0, axis=1),
        risk_q_high=np.percentile(mat, 100.0 * (1.0 + rp.alpha_confidence) / 2.0, axis=1),
    )


def _evaluate_probs(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    cc = compute_class_conditional_calibration(y_true, probs, n_bins=10)
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "ece_15": compute_expected_calibration_error(y_true, probs, n_bins=15),
        "adaptive_ece_15": compute_adaptive_ece(y_true, probs, n_bins=15),
        "brier_score": compute_brier_score(y_true, probs),
        "log_loss": compute_log_loss(y_true, probs),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        **cc,
    }


def _evaluate_safe3wd_cost(
    rp: RiskProfile,
    y_true: np.ndarray,
    engine_calibrator: CostSensitiveThresholdCalibrator,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    cost_inv: float = 0.15,
) -> Dict[str, float]:
    from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine

    engine = SafeThreeWayDecisionEngine(
        tau_safe=engine_calibrator.optimal_tau_safe_,
        tau_attack=engine_calibrator.optimal_tau_attack_,
        max_acceptable_variance=engine_calibrator.optimal_sigma_thresh_,
        policy="quantile",
    )
    res = engine.decide(rp)
    sel = compute_selective_metrics(y_true, res.decisions, res.accepted_predictions)

    y_arr = np.asarray(y_true, dtype=np.int32)
    is_inv = res.numeric_decisions == 2
    is_acc = ~is_inv
    fp = int(np.sum((y_arr[is_acc] == 0) & (res.accepted_predictions[is_acc] == 1)))
    fn = int(np.sum((y_arr[is_acc] == 1) & (res.accepted_predictions[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    n = max(1, len(y_arr))

    fp_cost = (fp * cost_fp) / n
    fn_cost = (fn * cost_fn) / n
    inv_cost = (inv * cost_inv) / n
    return {
        "coverage": sel["coverage"],
        "investigation_rate": sel["investigation_rate"],
        "selective_accuracy": sel["selective_accuracy"],
        "fp_count": fp,
        "fn_count": fn,
        "inv_count": inv,
        "fp_cost": fp_cost,
        "fn_cost": fn_cost,
        "inv_cost": inv_cost,
        "total_cost": fp_cost + fn_cost + inv_cost,
    }


def main() -> None:
    out_dir = Path("results/def05_ece")
    fig_dir = Path("figures/def05_ece")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet("data/processed/train.parquet")
    cal_df = pd.read_parquet("data/processed/calibration.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")

    target_col = "target_label" if "target_label" in train_df.columns else "label"
    X_train, y_train = train_df.drop(columns=[target_col]), train_df[target_col]
    X_cal_full, y_cal_full = cal_df.drop(columns=[target_col]), cal_df[target_col]
    X_test_full, y_test_full = test_df.drop(columns=[target_col]), test_df[target_col]

    seeds = [42, 101, 202, 303, 404]
    mc_samples = 20

    prevalence_rows: List[Dict[str, Any]] = []
    sampling_rows: List[Dict[str, Any]] = []
    safe3wd_rows: List[Dict[str, Any]] = []
    reliability_rows: List[Dict[str, Any]] = []
    shift_separation_rows: List[Dict[str, Any]] = []

    prevalence_scenarios = [
        ("natural_0.25", 0.25, 0.25),
        ("low_0.01", 0.25, 0.01),
        ("low_0.05", 0.25, 0.05),
        ("low_0.10", 0.25, 0.10),
        ("high_0.50", 0.25, 0.50),
        ("shift_cal0.05_test0.25", 0.05, 0.25),
    ]

    for seed in seeds:
        logger.info(f"Running DEF-05-ECE for seed={seed}...")
        rng = np.random.default_rng(seed)

        clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=120)
        clf.fit(X_train, y_train)
        # Explicit class ordering verification
        classes = clf.classes_
        assert classes is not None and 1 in classes and 0 in classes, f"Unexpected classes_: {classes}"

        sdum = SamplingDistortionUncertaintyModel(n_mc_samples=mc_samples, random_state=seed)
        sdum.fit(X_train)
        propagator = UncertaintyPropagator(base_classifier=clf, sdum=sdum, n_mc_samples=mc_samples, attack_class=1)
        sim = PacketSamplingSimulator(seed=seed)

        # 1. Prevalence scenarios at fixed sampling rate p=0.10 (Bernoulli)
        for scen_name, cal_prev, test_prev in prevalence_scenarios:
            X_cal_s, y_cal_s = _resample_prevalence(X_cal_full, y_cal_full, cal_prev, 3000, rng)
            X_test_s, y_test_s = _resample_prevalence(X_test_full, y_test_full, test_prev, 4000, rng)

            X_cal_deg = _apply_sampling(sim, X_cal_s, "bernoulli", 0.10)
            X_test_deg = _apply_sampling(sim, X_test_s, "bernoulli", 0.10)

            rp_cal = propagator.propagate(X_cal_deg, sampling_rate=0.10)
            rp_test = propagator.propagate(X_test_deg, sampling_rate=0.10)

            # Fit calibrators strictly on calibration split
            methods = {
                "uncalibrated": (PrevalenceAwareProbabilityCalibrator("uncalibrated").fit(rp_cal.risk_mean, y_cal_s), None),
                "platt": (PrevalenceAwareProbabilityCalibrator("platt").fit(rp_cal.risk_mean, y_cal_s), None),
                "isotonic": (PrevalenceAwareProbabilityCalibrator("isotonic").fit(rp_cal.risk_mean, y_cal_s), None),
                "temperature": (PrevalenceAwareProbabilityCalibrator("temperature").fit(rp_cal.risk_mean, y_cal_s), None),
                "platt_prior_shift": (PrevalenceAwareProbabilityCalibrator("platt").fit(rp_cal.risk_mean, y_cal_s), test_prev),
            }

            for m_name, (cal_obj, tgt_prev) in methods.items():
                probs_cal_m = cal_obj.transform(rp_cal.risk_mean, target_prevalence=tgt_prev)
                probs_test_m = cal_obj.transform(rp_test.risk_mean, target_prevalence=tgt_prev)
                metrics = _evaluate_probs(y_test_s, probs_test_m)
                prevalence_rows.append({
                    "seed": seed,
                    "scenario": scen_name,
                    "cal_prevalence": cal_prev,
                    "test_prevalence": test_prev,
                    "method": m_name,
                    "classes_order": str(classes.tolist()),
                    **metrics,
                })

                # Record reliability bins for seed 42 on natural_0.25 and low_0.05
                if seed == 42 and scen_name in {"natural_0.25", "low_0.05"}:
                    for b in compute_reliability_diagram_data(y_test_s, probs_test_m, n_bins=10):
                        reliability_rows.append({
                            "scenario": scen_name,
                            "method": m_name,
                            **b,
                        })

                # SAFE-3WD impact (fit threshold calibrator strictly on calibration split)
                if m_name in {"uncalibrated", "platt", "isotonic", "platt_prior_shift"}:
                    rp_cal_m = _calibrate_risk_profile(rp_cal, cal_obj, target_prevalence=None)
                    rp_test_m = _calibrate_risk_profile(rp_test, cal_obj, target_prevalence=tgt_prev)
                    thresh_cal = CostSensitiveThresholdCalibrator(cost_fn=10.0, cost_fp=1.0, cost_inv=0.15, min_coverage=0.40, grid_steps=15)
                    thresh_cal.fit(rp_cal_m, y_cal_s)
                    s3_metrics = _evaluate_safe3wd_cost(rp_test_m, y_test_s, thresh_cal)
                    safe3wd_rows.append({
                        "seed": seed,
                        "scenario": scen_name,
                        "cal_prevalence": cal_prev,
                        "test_prevalence": test_prev,
                        "method": m_name,
                        **s3_metrics,
                    })

        # 2. Sampling rate & mechanism sweep (cal_prev=0.25, test_prev=0.05 realistic shift)
        X_cal_base, y_cal_base = _resample_prevalence(X_cal_full, y_cal_full, 0.25, 2500, rng)
        X_test_base, y_test_base = _resample_prevalence(X_test_full, y_test_full, 0.05, 3000, rng)
        rate_mech_grid = [
            ("bernoulli", 1.0),
            ("bernoulli", 0.20),
            ("bernoulli", 0.10),
            ("bernoulli", 0.05),
            ("bernoulli", 0.01),
            ("periodic", 0.10),
            ("asymmetric", 0.10),
            ("gilbert_elliott", 0.80),
        ]
        for mech, rate in rate_mech_grid:
            X_c_d = _apply_sampling(sim, X_cal_base, mech, rate)
            X_t_d = _apply_sampling(sim, X_test_base, mech, rate)
            rp_c = propagator.propagate(X_c_d, sampling_rate=rate)
            rp_t = propagator.propagate(X_t_d, sampling_rate=rate)

            for m_name, tgt_prev in [("uncalibrated", None), ("platt", None), ("isotonic", None), ("platt_prior_shift", 0.05)]:
                base_m = "platt" if m_name == "platt_prior_shift" else m_name
                cal_obj = PrevalenceAwareProbabilityCalibrator(base_m).fit(rp_c.risk_mean, y_cal_base)
                probs_t = cal_obj.transform(rp_t.risk_mean, target_prevalence=tgt_prev)
                sampling_rows.append({
                    "seed": seed,
                    "mechanism": mech,
                    "sampling_rate": rate,
                    "method": m_name,
                    **_evaluate_probs(y_test_base, probs_t),
                })

        # 3. Separating Pure Prior Shift vs Class-Conditional Shift
        # Case A: Pure prior shift (both cal & test at bernoulli p=0.20; prev 0.25 -> 0.05)
        # Case B: Class-conditional shift (cal at bernoulli p=0.20, test at bernoulli p=0.01; prev 0.25 -> 0.05)
        X_cal_p20 = _apply_sampling(sim, X_cal_base, "bernoulli", 0.20)
        rp_cal_p20 = propagator.propagate(X_cal_p20, sampling_rate=0.20)
        platt_p20 = PrevalenceAwareProbabilityCalibrator("platt").fit(rp_cal_p20.risk_mean, y_cal_base)

        for shift_type, test_rate in [("pure_prior_shift_p0.20_to_p0.20", 0.20), ("class_conditional_shift_p0.20_to_p0.01", 0.01)]:
            X_t_s = _apply_sampling(sim, X_test_base, "bernoulli", test_rate)
            # Note: deliberately evaluate with propagator using test_rate vs mismatched cal
            rp_t_s = propagator.propagate(X_t_s, sampling_rate=test_rate)
            p_uncal = rp_t_s.risk_mean
            p_platt = platt_p20.transform(rp_t_s.risk_mean, target_prevalence=None)
            p_prior = platt_p20.transform(rp_t_s.risk_mean, target_prevalence=0.05)
            for m_name, pr in [("uncalibrated", p_uncal), ("platt", p_platt), ("platt_prior_shift", p_prior)]:
                shift_separation_rows.append({
                    "seed": seed,
                    "shift_regime": shift_type,
                    "method": m_name,
                    **_evaluate_probs(y_test_base, pr),
                })

    # Save raw tables
    df_prev = pd.DataFrame(prevalence_rows)
    df_samp = pd.DataFrame(sampling_rows)
    df_s3 = pd.DataFrame(safe3wd_rows)
    df_rel = pd.DataFrame(reliability_rows)
    df_shift = pd.DataFrame(shift_separation_rows)

    df_prev.to_csv(out_dir / "prevalence_calibration_raw.csv", index=False)
    df_samp.to_csv(out_dir / "sampling_calibration_raw.csv", index=False)
    df_s3.to_csv(out_dir / "safe3wd_calibration_impact_raw.csv", index=False)
    df_rel.to_csv(out_dir / "reliability_diagrams.csv", index=False)
    df_shift.to_csv(out_dir / "prior_vs_conditional_shift_raw.csv", index=False)

    # Compute summary tables with 95% bootstrap CIs
    def _summarize(df: pd.DataFrame, group_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
        rows = []
        for keys, grp in df.groupby(group_cols):
            row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            row["n_seeds"] = len(grp)
            for col in metric_cols:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if len(vals) > 0:
                    mean_v, ci_l, ci_h = compute_bootstrap_ci(vals, n_bootstraps=1000, random_state=42)
                    row[f"{col}_mean"] = mean_v
                    row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    row[f"{col}_ci_low"] = ci_l
                    row[f"{col}_ci_high"] = ci_h
            rows.append(row)
        return pd.DataFrame(rows)

    _summarize(
        df_prev,
        ["scenario", "cal_prevalence", "test_prevalence", "method"],
        ["ece_15", "adaptive_ece_15", "brier_score", "log_loss", "pr_auc", "benign_mean_attack_prob", "attack_mean_attack_prob"],
    ).to_csv(out_dir / "prevalence_calibration_summary.csv", index=False)

    _summarize(
        df_samp,
        ["mechanism", "sampling_rate", "method"],
        ["ece_15", "adaptive_ece_15", "brier_score", "log_loss", "pr_auc"],
    ).to_csv(out_dir / "sampling_calibration_summary.csv", index=False)

    _summarize(
        df_s3,
        ["scenario", "method"],
        ["coverage", "investigation_rate", "selective_accuracy", "fp_cost", "fn_cost", "inv_cost", "total_cost"],
    ).to_csv(out_dir / "safe3wd_calibration_impact_summary.csv", index=False)

    _summarize(
        df_shift,
        ["shift_regime", "method"],
        ["ece_15", "adaptive_ece_15", "brier_score", "log_loss"],
    ).to_csv(out_dir / "prior_vs_conditional_shift_summary.csv", index=False)

    # Generate Reliability Diagram & Prevalence Comparison Figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, scen_name, title in zip(
        axes,
        ["natural_0.25", "low_0.05"],
        ["Natural Prevalence (25% Attack)", "Low Prevalence Shift (25% Cal -> 5% Test)"],
    ):
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
        sub = df_rel[df_rel["scenario"] == scen_name]
        for m_name, color in [("uncalibrated", "#d62728"), ("platt", "#1f77b4"), ("isotonic", "#2ca02c"), ("platt_prior_shift", "#9467bd")]:
            m_sub = sub[(sub["method"] == m_name) & (sub["bin_count"] > 0)]
            if not m_sub.empty:
                ax.plot(m_sub["bin_conf"], m_sub["bin_acc"], marker="o", lw=1.6, label=m_name, color=color)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Attack Fraction")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_reliability_diagrams_prevalence.png", dpi=150)
    plt.close(fig)

    # Figure 2: ECE vs Adaptive ECE across prevalences
    prev_sum = pd.read_csv(out_dir / "prevalence_calibration_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    scens = ["low_0.01", "low_0.05", "low_0.10", "natural_0.25", "high_0.50"]
    x = np.arange(len(scens))
    for ax, metric, ylabel in zip(axes, ["ece_15_mean", "adaptive_ece_15_mean"], ["ECE (15 Equal-Width Bins)", "Adaptive ECE (15 Equal-Mass Bins)"]):
        for m_name, color in [("uncalibrated", "#d62728"), ("platt", "#1f77b4"), ("isotonic", "#2ca02c"), ("platt_prior_shift", "#9467bd")]:
            vals = [prev_sum[(prev_sum["scenario"] == s) & (prev_sum["method"] == m_name)][metric].iloc[0] for s in scens]
            ax.plot(x, vals, marker="s", lw=1.8, label=m_name, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(["1%", "5%", "10%", "25%\n(Natural)", "50%"], fontsize=9)
        ax.set_xlabel("Test Attack Prevalence")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.suptitle("Calibration Error Across Attack Prevalences (Calibrated at 25%, Bernoulli p=0.10)", fontsize=11)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_ece_vs_prevalence.png", dpi=150)
    plt.close(fig)

    logger.info(f"DEF-05-ECE experiment complete. Results saved to {out_dir} and figures to {fig_dir}.")


if __name__ == "__main__":
    main()
