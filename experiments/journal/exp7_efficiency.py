"""
FlowGuard Journal Experiment 7: Computational Efficiency & Profiling
===================================================================

Micro-benchmarks inference latency, throughput, memory footprint, and scaling:
- Component-wise latency breakdown (microseconds per flow)
- Latency scaling as a function of Monte Carlo sample size M in [1, 5, 10, 20, 50, 100]
- Sustained throughput (flows / second) vs 10 Gbps router line-rate requirements
- Relative runtime comparisons against B1, B2, B3, B4
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import (
    DeterministicRescalingBaseline,
    ObliviousBaseline,
    SamplingAugmentedBaseline,
    TreeEnsembleUncertaintyBaseline,
)
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel
from experiments.journal.stat_tests import compute_bootstrap_ci

logger = logging.getLogger(__name__)


def run_exp7(
    data_dir: str = "data/processed",
    output_dir: str = "experiments/results_journal",
    test_subset: int = 2000,
    m_sweep: List[int] = None,
) -> Dict[str, Any]:
    if m_sweep is None:
        m_sweep = [1, 5, 10, 20, 50, 100]

    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    test_df = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

    target_col = "target_label" if "target_label" in train_df.columns else "label"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col]).iloc[:test_subset].copy()
    y_test = test_df[target_col].iloc[:test_subset].copy()

    n_eval = len(X_test)
    simulator = PacketSamplingSimulator(seed=42)
    X_deg = simulator.sample_random(X_test, sampling_rate=0.05)

    base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=100)
    base_clf.fit(X_train, y_train)

    b1 = ObliviousBaseline(base_model=base_clf)
    b2 = DeterministicRescalingBaseline(base_model=base_clf)
    b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=42)
    b3.fit(X_train, y_train)
    b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=42)
    b4.fit(X_train, y_train)

    # 1. Baseline Latencies
    baseline_records = []
    # Warmup
    _ = b1.predict_proba(X_deg.iloc[:100])

    t0 = time.perf_counter()
    _ = b1.predict_proba(X_deg)
    lat_b1 = (time.perf_counter() - t0) / n_eval * 1e6

    t0 = time.perf_counter()
    _ = b2.predict_proba(X_deg, sampling_rate=0.05)
    lat_b2 = (time.perf_counter() - t0) / n_eval * 1e6

    t0 = time.perf_counter()
    _ = b3.predict_proba(X_deg)
    lat_b3 = (time.perf_counter() - t0) / n_eval * 1e6

    t0 = time.perf_counter()
    _, _, _, _ = b4.predict_with_uncertainty(X_deg)
    lat_b4 = (time.perf_counter() - t0) / n_eval * 1e6

    baseline_records.extend([
        {"method": "B1: Oblivious", "latency_us": lat_b1, "throughput_fps": 1e6 / lat_b1},
        {"method": "B2: Rescaling", "latency_us": lat_b2, "throughput_fps": 1e6 / lat_b2},
        {"method": "B3: Augmented", "latency_us": lat_b3, "throughput_fps": 1e6 / lat_b3},
        {"method": "B4: Tree Ensemble", "latency_us": lat_b4, "throughput_fps": 1e6 / lat_b4},
    ])

    # 2. FlowGuard Latency Scaling over M
    m_records = []
    for m in m_sweep:
        sdum_m = SamplingDistortionUncertaintyModel(n_mc_samples=m, random_state=42)
        sdum_m.fit(X_train)
        prop_m = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_m, n_mc_samples=m)

        # Calibrated decision engine
        engine = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05, policy="quantile")

        # Warmup
        _ = prop_m.propagate(X_deg.iloc[:50], sampling_rate=0.05)

        # Timed evaluation (3 runs)
        run_lats = []
        for _ in range(3):
            gc.collect()
            t0 = time.perf_counter()
            risk_prof = prop_m.propagate(X_deg, sampling_rate=0.05)
            _ = engine.decide(risk_prof)
            dur = time.perf_counter() - t0
            run_lats.append((dur / n_eval) * 1e6)

        avg_lat = float(np.mean(run_lats))
        fps = float(1e6 / avg_lat)
        m_records.append({
            "mc_samples": m, "latency_us": avg_lat, "throughput_fps": fps,
            "meets_10gbps_requirement": fps >= 3000.0,
        })

    # 3. Component-Wise Profiling at M = 20
    sdum_20 = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=42)
    sdum_20.fit(X_train)

    t0 = time.perf_counter()
    reconstructed_ensemble = sdum_20.reconstruct_flow_ensemble(X_deg, sampling_rate=0.05, n_mc_samples=20)
    lat_sdum = (time.perf_counter() - t0) / n_eval * 1e6

    t0 = time.perf_counter()
    # Base model pass on reconstructed ensemble
    prob_matrix = np.empty((20, n_eval), dtype=np.float32)
    for s_idx in range(20):
        prob_matrix[s_idx] = base_clf.predict_proba(reconstructed_ensemble[s_idx])
    lat_trees = (time.perf_counter() - t0) / n_eval * 1e6

    t0 = time.perf_counter()
    engine = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05, policy="quantile")
    from flowguard.uncertainty.propagator import RiskProfile
    r_mean = np.mean(prob_matrix, axis=0)
    r_var = np.var(prob_matrix, axis=0, ddof=1)
    r_std = np.sqrt(np.maximum(0.0, r_var))
    r_min = np.min(prob_matrix, axis=0)
    r_max = np.max(prob_matrix, axis=0)
    r_prof = RiskProfile(
        risk_min=r_min,
        risk_max=r_max,
        risk_mean=r_mean,
        risk_variance=r_var,
        risk_std=r_std,
        risk_spread=r_max - r_min,
        risk_median=np.median(prob_matrix, axis=0),
        raw_risk_matrix=prob_matrix.T,
        risk_q_low=np.percentile(prob_matrix, 5, axis=0),
        risk_q_high=np.percentile(prob_matrix, 95, axis=0),
        risk_q05=np.percentile(prob_matrix, 5, axis=0),
        risk_q95=np.percentile(prob_matrix, 95, axis=0),
    )
    _ = engine.decide(r_prof)
    lat_safe3wd = (time.perf_counter() - t0) / n_eval * 1e6

    comp_records = [
        {"component": "1. SDUM Bayesian Reconstruction (Copula + NegBin)", "latency_us": lat_sdum, "pct_total": lat_sdum / (lat_sdum + lat_trees + lat_safe3wd) * 100},
        {"component": "2. LightGBM Ensemble Multi-Pass (20 passes)", "latency_us": lat_trees, "pct_total": lat_trees / (lat_sdum + lat_trees + lat_safe3wd) * 100},
        {"component": "3. SAFE-3WD Decision Evaluation", "latency_us": lat_safe3wd, "pct_total": lat_safe3wd / (lat_sdum + lat_trees + lat_safe3wd) * 100},
        {"component": "Total Pipeline", "latency_us": lat_sdum + lat_trees + lat_safe3wd, "pct_total": 100.0},
    ]

    df_base = pd.DataFrame(baseline_records)
    df_m = pd.DataFrame(m_records)
    df_comp = pd.DataFrame(comp_records)

    df_base.to_csv(os.path.join(output_dir, "exp7_baseline_runtimes.csv"), index=False)
    df_m.to_csv(os.path.join(output_dir, "exp7_m_scaling.csv"), index=False)
    df_comp.to_csv(os.path.join(output_dir, "exp7_component_breakdown.csv"), index=False)

    logger.info(f"[Exp 7] Completed. Saved profiling artifacts to {output_dir}")
    return {"baselines": df_base, "m_scaling": df_m, "components": df_comp}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    m_sweep = [1, 5, 20] if args.fast else [1, 5, 10, 20, 50, 100]
    n_eval = 500 if args.fast else 2000

    run_exp7(test_subset=n_eval, m_sweep=m_sweep)
