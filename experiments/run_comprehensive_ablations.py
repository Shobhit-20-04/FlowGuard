"""
Comprehensive 10-Component Ablation Study & Scalability Benchmark
=================================================================

Evaluates all 10 required ablation configurations under identical splits,
seeds [101, 202, 303, 404, 505], sampling rates (0.10, 0.01), and metrics,
plus CPU runtime / throughput / peak memory scaling across N in [500, 1000, 2500, 5000].
"""

import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.evaluation.metrics import (
    compute_adaptive_ece,
    compute_brier_score,
    compute_classification_metrics,
    compute_expected_calibration_error,
    compute_selective_metrics,
)
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import RiskProfile, UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

SEEDS = [101, 202, 303, 404, 505]
RATES = [0.10, 0.01]


def _cost(y: np.ndarray, decs: np.ndarray, acc: np.ndarray) -> float:
    is_inv = (decs == "INVESTIGATE") | (decs == 2)
    is_acc = ~is_inv
    fp = int(np.sum((y[is_acc] == 0) & (acc[is_acc] == 1)))
    fn = int(np.sum((y[is_acc] == 1) & (acc[is_acc] == 0)))
    inv = int(np.sum(is_inv))
    return float((10.0 * fn + 1.0 * fp + 0.15 * inv) / max(1, len(y)))


def _deterministic_rp(probs: np.ndarray) -> RiskProfile:
    p = np.asarray(probs, dtype=float)
    z = np.zeros_like(p)
    return RiskProfile(
        risk_min=p, risk_max=p, risk_mean=p, risk_variance=z, risk_std=z,
        risk_spread=z, risk_median=p, raw_risk_matrix=p.reshape(-1, 1),
        risk_q05=p, risk_q95=p, alpha_confidence=0.90, risk_q_low=p, risk_q_high=p,
    )


def main() -> None:
    out_dir = Path("results/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet("data/processed/train.parquet")
    cal_df = pd.read_parquet("data/processed/calibration.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")
    tcol = "target_label" if "target_label" in train_df.columns else "label"

    X_tr, y_tr = train_df.drop(columns=[tcol]), train_df[tcol].to_numpy(dtype=np.int32)
    X_ca, y_ca = cal_df.drop(columns=[tcol]), cal_df[tcol].to_numpy(dtype=np.int32)
    X_te, y_te = test_df.drop(columns=[tcol]), test_df[tcol].to_numpy(dtype=np.int32)

    rows: List[Dict[str, Any]] = []

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ca_idx = rng.choice(len(X_ca), size=1500, replace=False)
        te_idx = rng.choice(len(X_te), size=2000, replace=False)
        X_ca_s, y_ca_s = X_ca.iloc[ca_idx].reset_index(drop=True), y_ca[ca_idx]
        X_te_s, y_te_s = X_te.iloc[te_idx].reset_index(drop=True), y_te[te_idx]

        clf = BaseIntrusionClassifier("lightgbm", random_state=seed, n_estimators=100).fit(X_tr, y_tr)
        sim = PacketSamplingSimulator(seed=seed)

        sdum_full = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, byte_reconstruction_mode="conditional_hurdle").fit(X_tr)
        sdum_nocop = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=False, byte_reconstruction_mode="conditional_hurdle").fit(X_tr)
        sdum_gamma = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, byte_reconstruction_mode="legacy_compound_gamma").fit(X_tr)
        sdum_nobytes = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=seed, preserve_correlation=True, enable_compound_gamma=False).fit(X_tr)
        sdum_mc1 = SamplingDistortionUncertaintyModel(n_mc_samples=1, random_state=seed, preserve_correlation=True).fit(X_tr)

        for rate in RATES:
            X_c_d = sim.sample_random(X_ca_s, sampling_rate=rate)
            X_t_d = sim.sample_random(X_te_s, sampling_rate=rate)

            def _eval_cfg(name: str, rp_c: RiskProfile, rp_t: RiskProfile, use_safe3wd: bool = True, use_cost_cal: bool = True) -> None:
                t0 = time.perf_counter()
                if use_safe3wd:
                    if use_cost_cal:
                        tc = CostSensitiveThresholdCalibrator(10.0, 1.0, 0.15, 0.40, grid_steps=12).fit(rp_c, y_ca_s)
                        eng = SafeThreeWayDecisionEngine(tc.optimal_tau_safe_, tc.optimal_tau_attack_, tc.optimal_sigma_thresh_, policy="quantile")
                    else:
                        eng = SafeThreeWayDecisionEngine(0.20, 0.80, 0.05, policy="quantile")
                    res = eng.decide(rp_t)
                    decs, acc = res.decisions, res.accepted_predictions
                else:
                    preds = (rp_t.risk_mean >= 0.5).astype(np.int32)
                    decs = np.where(preds == 1, "ATTACK", "BENIGN")
                    acc = preds
                dt = time.perf_counter() - t0
                sel = compute_selective_metrics(y_te_s, decs, acc)
                cm = compute_classification_metrics(y_te_s, (rp_t.risk_mean >= 0.5).astype(np.int32), rp_t.risk_mean)
                rows.append({
                    "seed": seed, "sampling_rate": rate, "ablation": name,
                    "f1_score": cm["f1_score"], "pr_auc": cm["pr_auc"],
                    "ece_15": compute_expected_calibration_error(y_te_s, rp_t.risk_mean, n_bins=15),
                    "adaptive_ece_15": compute_adaptive_ece(y_te_s, rp_t.risk_mean, n_bins=15),
                    "brier_score": compute_brier_score(y_te_s, rp_t.risk_mean),
                    "coverage": sel["coverage"], "investigation_rate": sel["investigation_rate"],
                    "selective_accuracy": sel["selective_accuracy"], "selective_risk": sel["selective_risk"],
                    "operational_cost": _cost(y_te_s, decs, acc),
                    "decision_time_ms": dt * 1000.0,
                })

            p_full = UncertaintyPropagator(clf, sdum_full, n_mc_samples=20)
            rp_c_full, rp_t_full = p_full.propagate(X_c_d, rate), p_full.propagate(X_t_d, rate)
            _eval_cfg("1_Full_FlowGuard", rp_c_full, rp_t_full, True, True)
            _eval_cfg("9_Without_SAFE3WD", rp_c_full, rp_t_full, False, False)
            _eval_cfg("10_Without_Cost_Cal", rp_c_full, rp_t_full, True, False)

            # 2. Without SDUM
            rp_c_nosdum = _deterministic_rp(clf.predict_proba(X_c_d))
            rp_t_nosdum = _deterministic_rp(clf.predict_proba(X_t_d))
            _eval_cfg("2_Without_SDUM", rp_c_nosdum, rp_t_nosdum, True, True)

            # 3. Without Bayesian Packet-Count Reconstruction (1/p deterministic scaling on packet counts)
            X_c_b2 = X_c_d.copy()
            X_t_b2 = X_t_d.copy()
            for col in ["total_fwd_packets", "total_bwd_packets", "subflow_fwd_packets", "subflow_bwd_packets"]:
                if col in X_c_b2.columns:
                    X_c_b2[col] = X_c_b2[col] / rate
                    X_t_b2[col] = X_t_b2[col] / rate
            _eval_cfg("3_Without_Bayes_PktCount", _deterministic_rp(clf.predict_proba(X_c_b2)), _deterministic_rp(clf.predict_proba(X_t_b2)), True, True)

            # 4. Without Directional Reconstruction (pool fwd+bwd isotropically)
            X_c_nodir = X_c_d.copy()
            X_t_nodir = X_t_d.copy()
            if "total_fwd_packets" in X_c_nodir.columns and "total_bwd_packets" in X_c_nodir.columns:
                for df_x in (X_c_nodir, X_t_nodir):
                    tot = df_x["total_fwd_packets"] + df_x["total_bwd_packets"]
                    df_x["total_fwd_packets"] = np.ceil(tot / 2.0)
                    df_x["total_bwd_packets"] = np.floor(tot / 2.0)
            _eval_cfg("4_Without_Directional_Recon", p_full.propagate(X_c_nodir, rate), p_full.propagate(X_t_nodir, rate), True, True)

            # 5. Legacy Compound Gamma vs No Byte Model
            p_gam = UncertaintyPropagator(clf, sdum_gamma, n_mc_samples=20)
            _eval_cfg("5a_Legacy_Compound_Gamma", p_gam.propagate(X_c_d, rate), p_gam.propagate(X_t_d, rate), True, True)
            p_nob = UncertaintyPropagator(clf, sdum_nobytes, n_mc_samples=20)
            _eval_cfg("5b_Without_Byte_Model", p_nob.propagate(X_c_d, rate), p_nob.propagate(X_t_d, rate), True, True)

            # 6. Without Geometric IAT Reconstruction (revert IAT mean/std to raw sampled)
            X_c_noiat = X_c_d.copy()
            X_t_noiat = X_t_d.copy()
            for col in ["flow_iat_mean", "flow_iat_std"]:
                if col in X_c_noiat.columns:
                    X_c_noiat[col] = X_c_noiat[col] * rate
                    X_t_noiat[col] = X_t_noiat[col] * rate
            _eval_cfg("6_Without_Geometric_IAT", p_full.propagate(X_c_noiat, rate), p_full.propagate(X_t_noiat, rate), True, True)

            # 7. Without Gaussian Copula
            p_nc = UncertaintyPropagator(clf, sdum_nocop, n_mc_samples=20)
            _eval_cfg("7_Without_Gaussian_Copula", p_nc.propagate(X_c_d, rate), p_nc.propagate(X_t_d, rate), True, True)

            # 8. Without MC Uncertainty Propagation (M=1)
            p_m1 = UncertaintyPropagator(clf, sdum_mc1, n_mc_samples=1)
            _eval_cfg("8_Without_MC_Propagation_M1", p_m1.propagate(X_c_d, rate), p_m1.propagate(X_t_d, rate), True, True)

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(out_dir / "ablation_10components_raw.csv", index=False)
    df_sum = df_raw.groupby(["sampling_rate", "ablation"]).mean(numeric_only=True).reset_index()
    df_sum.to_csv(out_dir / "ablation_10components_summary.csv", index=False)

    # Scalability Benchmark
    scale_rows = []
    clf0 = BaseIntrusionClassifier("lightgbm", random_state=42, n_estimators=100).fit(X_tr, y_tr)
    sdum0 = SamplingDistortionUncertaintyModel(n_mc_samples=20, random_state=42).fit(X_tr)
    prop0 = UncertaintyPropagator(clf0, sdum0, n_mc_samples=20)
    sim0 = PacketSamplingSimulator(seed=42)
    for n_flows in [500, 1000, 2500, 5000]:
        X_sub = sim0.sample_random(X_te.iloc[:n_flows].reset_index(drop=True), sampling_rate=0.10)
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = prop0.propagate(X_sub, sampling_rate=0.10)
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        scale_rows.append({
            "n_flows": n_flows,
            "total_time_s": dt,
            "ms_per_flow": (dt * 1000.0) / n_flows,
            "throughput_flows_per_s": n_flows / max(dt, 1e-9),
            "peak_memory_mb": peak / (1024 * 1024),
        })
    pd.DataFrame(scale_rows).to_csv(out_dir / "scalability_benchmark.csv", index=False)
    print("Ablations and scalability benchmark complete.")


if __name__ == "__main__":
    main()
