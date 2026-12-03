"""
Part 5 & 6: Fast Monte Carlo Convergence (M = 10..1000, 3 seeds) & Publication Figures
on validated CSE-CIC-IDS2018 (Thursday-01-03-2018) Protocol A test split.
"""

import os
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flowguard.decision.safe_3wd import SafeThreeWayDecisionEngine
from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.sampling.simulator import PacketSamplingSimulator
from flowguard.uncertainty.propagator import UncertaintyPropagator
from flowguard.uncertainty.sdum import SamplingDistortionUncertaintyModel

DATA_DIR = Path("data/processed_real_2018")
OUT_DIR = Path("experiments/results_real_2018")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_parquet(DATA_DIR / "train.parquet")
test_df = pd.read_parquet(DATA_DIR / "test.parquet")
X_train = train_df.drop(columns=["target_label"])
y_train = train_df["target_label"]

rng = np.random.default_rng(42)
test_idx = rng.choice(len(test_df), size=200, replace=False)
X_mc = test_df.drop(columns=["target_label"]).iloc[test_idx].reset_index(drop=True)
y_mc = test_df["target_label"].values[test_idx]

base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=42, n_estimators=150)
base_clf.fit(X_train, y_train)

sim = PacketSamplingSimulator(seed=42)
X_mc_deg = sim.sample_random(X_mc, sampling_rate=0.05, drop_unobserved=False)
eng_mc = SafeThreeWayDecisionEngine(tau_safe=0.20, tau_attack=0.80, max_acceptable_variance=0.05, policy="quantile", alpha_confidence=0.90)

sdum_ref = SamplingDistortionUncertaintyModel(n_mc_samples=1000, random_state=42)
sdum_ref.fit(X_train)
prop_ref = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_ref, n_mc_samples=1000, alpha_confidence=0.90)
ref_prof = prop_ref.propagate(X_mc_deg, sampling_rate=0.05)
ref_dec = eng_mc.decide(ref_prof).numeric_decisions

sdum_m = SamplingDistortionUncertaintyModel(n_mc_samples=30, random_state=42)
sdum_m.fit(X_train)

mc_rows = []
for m_val in [10, 20, 30, 50, 100, 250, 500, 1000]:
    for s_val in [42, 123, 456]:
        sdum_m.n_mc_samples = m_val
        sdum_m.rng = np.random.default_rng(s_val)
        prop_m = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum_m, n_mc_samples=m_val, alpha_confidence=0.90)

        if s_val == 42:
            tracemalloc.start()
        t0 = time.perf_counter()
        prof_m = prop_m.propagate(X_mc_deg, sampling_rate=0.05)
        dec_m = eng_mc.decide(prof_m).numeric_decisions
        dt = time.perf_counter() - t0
        if s_val == 42:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = peak_bytes / (1024 * 1024)
        else:
            peak_mb = float("nan")

        ev_m = eng_mc.evaluate(prof_m, y_mc, cost_fn=10.0, cost_fp=1.0, cost_inv=0.15)
        mc_rows.append({
            "M": m_val,
            "seed": s_val,
            "mean_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_mean - ref_prof.risk_mean))),
            "var_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_variance - ref_prof.risk_variance))),
            "q95_mae_vs_ref": float(np.mean(np.abs(prof_m.risk_q95 - ref_prof.risk_q95))),
            "decision_agreement": float(np.mean(dec_m == ref_dec)),
            "coverage": ev_m["coverage"],
            "operational_cost": ev_m["normalized_cost_per_flow"],
            "latency_us": (dt / len(X_mc_deg)) * 1e6,
            "peak_memory_mb": peak_mb,
        })

mc_df = pd.DataFrame(mc_rows)
mc_df.to_csv(OUT_DIR / "mc_convergence_real_2018.csv", index=False)

# Generate all 4 figures from saved CSVs
rel_all_df = pd.read_csv(OUT_DIR / "calibration_reliability_bins.csv")
rc_df = pd.read_csv(OUT_DIR / "risk_coverage_sweep.csv")
triage_df = pd.read_csv(OUT_DIR / "secondary_triage_scenarios.csv")

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
for p_rate, mk in [(1.00, "o"), (0.10, "s"), (0.01, "^")]:
    sub_b = rel_all_df[(rel_all_df["sampling_rate"] == p_rate) & (rel_all_df["count"] > 0)]
    ax.plot(sub_b["mean_conf"], sub_b["empirical_acc"], marker=mk, label=f"Bernoulli p={p_rate:.2f}")
ax.set_xlabel("Mean Predicted Attack Probability")
ax.set_ylabel("Empirical Attack Fraction")
ax.set_title("Reliability Diagram | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | LightGBM + SDUM (M=30)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_reliability_calibration.png", dpi=200)
plt.close(fig)

fig, ax1 = plt.subplots(figsize=(6.5, 5))
for p_rate, ls in [(0.10, "-"), (0.01, "--")]:
    sub_rc = rc_df[rc_df["sampling_rate"] == p_rate].sort_values("coverage")
    ax1.plot(sub_rc["coverage"], sub_rc["accepted_accuracy"], linestyle=ls, marker="o", label=f"Accepted Acc (p={p_rate:.2f})")
    ax1.plot(sub_rc["coverage"], 1.0 - sub_rc["direct_fnr"], linestyle=ls, marker="x", alpha=0.75, label=f"1 - Direct FNR (p={p_rate:.2f})")
ax1.set_xlabel("Coverage (Fraction Accepted Without Deferral)")
ax1.set_ylabel("Rate")
ax1.set_title("Risk-Coverage Curves | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | Bernoulli Feature-Space | SAFE-3WD")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_risk_coverage_tradeoff.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
for tier_name in triage_df["triage_tier"].unique():
    sub_t = triage_df[triage_df["triage_tier"] == tier_name].sort_values("sampling_rate")
    ax.plot(sub_t["sampling_rate"], sub_t["post_triage_total_cost"], marker="o", label=tier_name)
ax.set_xscale("log")
ax.set_xlabel("Bernoulli Sampling Rate p (log scale)")
ax.set_ylabel("Assumed Post-Triage Cost per Flow")
ax.set_title("Secondary Triage Scenario Cost | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=5000) | Assumed Tier TPR/FPR/Cost")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_secondary_triage_cost.png", dpi=200)
plt.close(fig)

mc_sum = mc_df.groupby("M").agg(
    agree=("decision_agreement", "mean"),
    q95_mae=("q95_mae_vs_ref", "mean"),
    lat=("latency_us", "mean"),
).reset_index()
fig, ax1 = plt.subplots(figsize=(7, 5))
ax1.plot(mc_sum["M"], mc_sum["agree"], "b-o", label="Decision Agreement vs M=1000")
ax1.set_xscale("log")
ax1.set_xlabel("Monte Carlo Samples M (log scale)")
ax1.set_ylabel("Decision Agreement", color="b")
ax2 = ax1.twinx()
ax2.plot(mc_sum["M"], mc_sum["q95_mae"], "r--s", label="q95 MAE vs M=1000")
ax2.set_ylabel("q95 MAE", color="r")
ax1.set_title("Monte Carlo Convergence | CSE-CIC-IDS2018 (01-03-2018)\nProtocol A Test (n=200, p=0.05 Bernoulli, 3 seeds)")
ax1.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_mc_convergence_real2018.png", dpi=200)
plt.close(fig)

print("MC convergence and 4 figures complete.")
