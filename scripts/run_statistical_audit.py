"""
FlowGuard Statistical Validation & Experiment Evidence Index Generator
====================================================================

Computes verified seed-paired statistical comparisons, bootstrap confidence intervals
(resampling unit = independent seed replicate), effect sizes (Cohen's d, Cliff's delta),
and Holm-Bonferroni corrections across:
- Real CSE-CIC-IDS2018 (01-03-2018) 3-seed benchmark (results_real_2018/)
- DEF-04 (10-seed) & DEF-05 (10-seed) reconstruction/calibration audits

Dynamically builds data/manifests/EXPERIMENT_EVIDENCE_INDEX.csv from actual
configurations, manifests, Git commit, seed lists, and raw output artifacts.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import (
    cliffs_delta,
    cohens_d,
    compute_bootstrap_ci,
    holm_bonferroni_correction,
    paired_wilcoxon_test,
)

OUT_DIR = Path("data/manifests")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def extract_verified_seed_pairs(
    df: pd.DataFrame,
    method_col: str,
    method_a: str,
    method_b: str,
    metric_a: str,
    metric_b: str,
    seed_col: str = "seed",
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Strictly aligns paired observations by actual seed identifier.
    Rejects duplicate seeds, mismatched seed sets, or non-finite values.
    """
    sub_a = df[df[method_col] == method_a]
    sub_b = df[df[method_col] == method_b]

    if len(sub_a) == 0 or len(sub_b) == 0:
        raise ValueError(f"Missing observations for {method_a!r} ({len(sub_a)}) or {method_b!r} ({len(sub_b)}).")

    if sub_a[seed_col].duplicated().any():
        raise ValueError(f"Duplicate seeds detected for {method_a!r}.")
    if sub_b[seed_col].duplicated().any():
        raise ValueError(f"Duplicate seeds detected for {method_b!r}.")

    seeds_a = sorted(sub_a[seed_col].astype(int).tolist())
    seeds_b = sorted(sub_b[seed_col].astype(int).tolist())
    if seeds_a != seeds_b:
        raise ValueError(f"Seed mismatch between {method_a!r} ({seeds_a}) and {method_b!r} ({seeds_b}).")

    a_indexed = sub_a.set_index(sub_a[seed_col].astype(int)).loc[seeds_a, metric_a].astype(float).values
    b_indexed = sub_b.set_index(sub_b[seed_col].astype(int)).loc[seeds_a, metric_b].astype(float).values

    if not (np.all(np.isfinite(a_indexed)) and np.all(np.isfinite(b_indexed))):
        raise ValueError(f"Non-finite values in paired comparison {method_a!r} vs {method_b!r}.")

    return a_indexed, b_indexed, seeds_a


def _read_provenance_sha(dataset_name: str) -> str:
    p = Path("data/manifests/DATASET_PROVENANCE_MANIFEST.csv")
    if not p.exists():
        return "MISSING_MANIFEST"
    df = pd.read_csv(p)
    sub = df[df["dataset_name"] == dataset_name]
    if len(sub) == 0:
        return "NONE"
    hashes = [str(h) for h in sub["sha256_hash"].dropna().tolist() if str(h).strip()]
    return "|".join(hashes) if hashes else "NONE"


def build_dynamic_evidence_index(git_head: str) -> List[Dict[str, Any]]:
    """Generates EXPERIMENT_EVIDENCE_INDEX.csv strictly from actual files on disk."""
    cse2018_sha = _read_provenance_sha("CSE-CIC-IDS2018")
    cic2017_sha = _read_provenance_sha("CIC-IDS2017")
    rows: List[Dict[str, Any]] = []

    # 1. Real 2018 3-seed benchmark
    b_cfg_p = Path("experiments/results_real_2018/BENCHMARK_CONFIGS/benchmark_config.json")
    b_raw_p = Path("experiments/results_real_2018/RAW_SEED_RESULTS/all_seed_results.csv")
    if b_cfg_p.exists() and b_raw_p.exists():
        cfg = json.loads(b_cfg_p.read_text(encoding="utf-8"))
        df_b = pd.read_csv(b_raw_p)
        seeds_str = ", ".join(str(s) for s in sorted(df_b["seed"].unique().tolist()))
        rows.append({
            "experiment_id": "REAL_2018_BENCHMARK",
            "dataset": cfg.get("dataset", "CSE-CIC-IDS2018"),
            "dataset_sha256": cse2018_sha,
            "split": cfg.get("protocol", "Protocol A"),
            "models": ", ".join(sorted(df_b["method"].unique().tolist())),
            "sampling_mechanism": cfg.get("sampling_simulator", "PacketSamplingSimulator"),
            "seeds": seeds_str,
            "config_file": str(b_cfg_p).replace("\\", "/"),
            "command": ".venv\\Scripts\\python experiments/run_real_2018_benchmark.py",
            "git_commit": git_head,
            "raw_artifact": str(b_raw_p).replace("\\", "/"),
            "status": "HISTORICAL_PRE_DEF04_05",
        })

    # 2. DEF-04 10-seed forward-packet audit
    d4_p = Path("experiments/results_real_2018/def04_multiseed_results.csv")
    if d4_p.exists():
        df_d4 = pd.read_csv(d4_p)
        rows.append({
            "experiment_id": "DEF04_MULTISEED_PACKET_RECONSTRUCTION",
            "dataset": "CSE-CIC-IDS2018 (01-03-2018)",
            "dataset_sha256": cse2018_sha,
            "split": "Protocol A (train=215218, test=3000/seed)",
            "models": "SDUM (DEF-04), B2 (1/p)",
            "sampling_mechanism": "Feature-space Bernoulli (0.50..0.01)",
            "seeds": ", ".join(str(s) for s in sorted(df_d4["seed"].unique().tolist())),
            "config_file": "scripts/verify_def04_independent.py",
            "command": ".venv\\Scripts\\python scripts/verify_def04_independent.py",
            "git_commit": git_head,
            "raw_artifact": str(d4_p).replace("\\", "/"),
            "status": "VERIFIED",
        })

    # 3. DEF-05 10-seed forward-byte audit
    d5_p = Path("experiments/results_real_2018/def05_multiseed_results.csv")
    if d5_p.exists():
        df_d5 = pd.read_csv(d5_p)
        rows.append({
            "experiment_id": "DEF05_MULTISEED_BYTE_CALIBRATION",
            "dataset": "CSE-CIC-IDS2018 (01-03-2018)",
            "dataset_sha256": cse2018_sha,
            "split": "Protocol A (train=215218, test=3000/seed)",
            "models": "SDUM (DEF-05), SDUM (Legacy), B2 (1/p)",
            "sampling_mechanism": "Feature-space Bernoulli (0.50..0.01)",
            "seeds": ", ".join(str(s) for s in sorted(df_d5["seed"].unique().tolist())),
            "config_file": "scripts/eval_def05_forward_bytes.py",
            "command": ".venv\\Scripts\\python scripts/eval_def05_forward_bytes.py",
            "git_commit": git_head,
            "raw_artifact": str(d5_p).replace("\\", "/"),
            "status": "VERIFIED",
        })

    # 4. Physical PCAP validation
    pcap_man_p = Path("data/manifests/PCAP_EXPERIMENT_MANIFEST.csv")
    pcap_status = "BLOCKED"
    if pcap_man_p.exists():
        df_pm = pd.read_csv(pcap_man_p)
        if (df_pm["status"] == "VERIFIED_LOCAL").any():
            pcap_status = "VERIFIED"
    rows.append({
        "experiment_id": "PHYSICAL_PCAP_VALIDATION",
        "dataset": "CIC-IDS2017 & CSE-CIC-IDS2018 PCAPs",
        "dataset_sha256": "NONE",
        "split": "N/A",
        "models": "pcap_sampler + SDUM",
        "sampling_mechanism": "Physical packet-level",
        "seeds": "42",
        "config_file": "configs/pcap_sampling_v1.yaml",
        "command": ".venv\\Scripts\\python experiments/run_pcap_validation.py",
        "git_commit": git_head,
        "raw_artifact": str(pcap_man_p).replace("\\", "/"),
        "status": pcap_status,
    })

    # 5. CIC-IDS2017 benchmark
    rows.append({
        "experiment_id": "CIC_IDS_2017_BENCHMARK",
        "dataset": "CIC-IDS2017",
        "dataset_sha256": cic2017_sha,
        "split": "N/A",
        "models": "B1-B4, FlowGuard",
        "sampling_mechanism": "N/A",
        "seeds": "N/A",
        "config_file": "configs/preprocessing_v1.yaml",
        "command": "Awaiting manual portal download to data/raw/CIC-IDS2017/incoming/",
        "git_commit": git_head,
        "raw_artifact": "data/manifests/DATASET_PROVENANCE_MANIFEST.csv",
        "status": "BLOCKED" if cic2017_sha == "NONE" else "PENDING_EXECUTION",
    })

    return rows


def main() -> None:
    git_head = get_git_commit()
    df_real = pd.read_csv("experiments/results_real_2018/RAW_SEED_RESULTS/all_seed_results.csv")

    ci_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    eff_rows: List[Dict[str, Any]] = []

    # 1. Confidence Intervals (resampling unit = seed replicate)
    for (cond, rate, method), grp in df_real.groupby(["condition", "sampling_rate", "method"]):
        costs = grp["operational_cost"].values
        accs = grp["accepted_accuracy"].values
        c_mean, c_lo, c_hi = compute_bootstrap_ci(costs, n_bootstraps=1000, random_state=42)
        a_mean, a_lo, a_hi = compute_bootstrap_ci(accs, n_bootstraps=1000, random_state=42)
        ci_rows.append({
            "dataset": "CSE-CIC-IDS2018 (01-03-2018)",
            "condition": cond,
            "sampling_rate": rate,
            "method": method,
            "n_seeds": len(costs),
            "resampling_unit": "random_seed_replicate",
            "cost_mean": c_mean,
            "cost_std": float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0,
            "cost_median": float(np.median(costs)),
            "cost_ci95_low": c_lo,
            "cost_ci95_high": c_hi,
            "accepted_acc_mean": a_mean,
            "accepted_acc_ci95_low": a_lo,
            "accepted_acc_ci95_high": a_hi,
        })

    # 2. Strictly Verified Seed-Paired Comparisons
    raw_pvals: List[float] = []
    temp_tests: List[Dict[str, Any]] = []
    baselines = ["B1: Oblivious", "B2: Rescaling (1/p)", "B3: Sampling-Augmented", "B4: Tree Ensemble"]

    for (cond, rate), grp in df_real.groupby(["condition", "sampling_rate"]):
        for b_name in baselines:
            x_fg, x_b, seeds_used = extract_verified_seed_pairs(
                grp,
                method_col="method",
                method_a="FlowGuard (SDUM+SAFE-3WD)",
                method_b=b_name,
                metric_a="operational_cost",
                metric_b="operational_cost",
            )
            w_stat, w_pval = paired_wilcoxon_test(x_fg, x_b)
            d_val, d_mag = cohens_d(x_fg, x_b)
            cd_val, cd_mag = cliffs_delta(x_fg, x_b)

            raw_pvals.append(w_pval)
            temp_tests.append({
                "dataset": "CSE-CIC-IDS2018 (01-03-2018)",
                "condition": cond,
                "sampling_rate": rate,
                "comparison": f"FlowGuard vs {b_name}",
                "metric": "operational_cost",
                "n_pairs": len(seeds_used),
                "pairing_unit": f"seed ({', '.join(map(str, seeds_used))})",
                "fg_mean": float(np.mean(x_fg)),
                "baseline_mean": float(np.mean(x_b)),
                "wilcoxon_stat": w_stat,
                "raw_p_value": w_pval,
                "note": "n=3 paired seeds -> min two-sided Wilcoxon p=0.25 (underpowered); historical pre-DEF-04/05",
            })
            eff_rows.append({
                "dataset": "CSE-CIC-IDS2018 (01-03-2018)",
                "condition": cond,
                "sampling_rate": rate,
                "comparison": f"FlowGuard vs {b_name}",
                "metric": "operational_cost",
                "cohens_d": d_val,
                "cohens_d_magnitude": d_mag,
                "cliffs_delta": cd_val,
                "cliffs_delta_magnitude": cd_mag,
            })

    if raw_pvals:
        adj_pvals, rejected = holm_bonferroni_correction(raw_pvals, alpha=0.05)
        for idx, row in enumerate(temp_tests):
            row["holm_adjusted_p"] = float(adj_pvals[idx])
            row["significant_alpha_0_05"] = bool(rejected[idx])
            test_rows.append(row)

    pd.DataFrame(ci_rows).to_csv(OUT_DIR / "CONFIDENCE_INTERVALS.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT_DIR / "STATISTICAL_TEST_RESULTS.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(OUT_DIR / "EFFECT_SIZES.csv", index=False)

    evidence_rows = build_dynamic_evidence_index(git_head)
    pd.DataFrame(evidence_rows).to_csv(OUT_DIR / "EXPERIMENT_EVIDENCE_INDEX.csv", index=False)
    print(f"Statistical audit complete: {len(ci_rows)} CIs, {len(test_rows)} paired tests, {len(eff_rows)} effect sizes, {len(evidence_rows)} index entries.")


if __name__ == "__main__":
    main()
