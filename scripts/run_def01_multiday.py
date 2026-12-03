"""
Task 11 (DEF-01): Multi-Day and Cross-Dataset Validation Runner.
Evaluates FlowGuard vs B1, B2, B3, B4 across all locally verified CSE-CIC-IDS2018
capture days (within-day, train-A/test-B, multi-day leave-one-out) and audits
CIC-IDS2017 availability without fabricating missing data.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.journal.stat_tests import compute_bootstrap_ci, paired_wilcoxon_test, cliffs_delta
from flowguard.data.loader import FlowDataLoader
from flowguard.data.real_datasets import RealDatasetPipeline
from flowguard.decision.calibrator import CostSensitiveThresholdCalibrator
from flowguard.evaluation.metrics import compute_classification_metrics, compute_selective_metrics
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

CFG_PATH = Path("configs/experiments/def01/def01_config.yaml")
OUT_DIR = Path("results/def01")
FIG_DIR = Path("figures/def01")


def _cost(fp: int, fn: int, inv: int, n_tot: int, c_fn: float, c_fp: float, c_inv: float) -> float:
    return float((c_fn * fn + c_fp * fp + c_inv * inv) / max(1, n_tot))


def _evaluate_protocol(
    protocol_name: str,
    split_desc: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    raw_lbl_te: np.ndarray,
    cfg: Dict[str, Any],
    raw_rows: List[Dict[str, Any]],
    fam_rows: List[Dict[str, Any]],
) -> None:
    seeds = cfg["seeds"]
    rates = cfg["sampling_rates"]
    n_mc = int(cfg["n_mc_samples"])
    c_fn = float(cfg["cost_matrix"]["cost_fn"])
    c_fp = float(cfg["cost_matrix"]["cost_fp"])
    c_inv = float(cfg["cost_matrix"]["cost_inv"])
    max_te = int(cfg["max_test_eval"])
    max_cal = int(cfg["max_cal_per_day"])

    sdum = SamplingDistortionUncertaintyModel(n_mc_samples=n_mc, random_state=42).fit(X_tr)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        cal_idx = rng.choice(len(X_cal), size=min(max_cal, len(X_cal)), replace=False)
        te_idx = rng.choice(len(X_te), size=min(max_te, len(X_te)), replace=False)
        Xc, yc = X_cal.iloc[cal_idx].reset_index(drop=True), y_cal.iloc[cal_idx].values
        Xt, yt = X_te.iloc[te_idx].reset_index(drop=True), y_te.iloc[te_idx].values
        fam_t = raw_lbl_te[te_idx]

        base_clf = BaseIntrusionClassifier(model_type="lightgbm", random_state=seed, n_estimators=150).fit(X_tr, y_tr)
        b1 = ObliviousBaseline(base_model=base_clf)
        b2 = DeterministicRescalingBaseline(base_model=base_clf)
        b3 = SamplingAugmentedBaseline(model_type="lightgbm", random_state=seed).fit(X_tr, y_tr)
        b4 = TreeEnsembleUncertaintyBaseline(n_ensemble=5, model_type="lightgbm", random_state=seed).fit(X_tr, y_tr)
        prop = UncertaintyPropagator(base_classifier=base_clf, sdum=sdum, n_mc_samples=n_mc)

        for r_idx, p_rate in enumerate(rates):
            stream_seed = seed * 100 + r_idx
            Xc_deg = PacketSamplingSimulator(seed=stream_seed).sample_random(Xc, sampling_rate=p_rate, drop_unobserved=False)
            Xt_deg = PacketSamplingSimulator(seed=stream_seed + 50).sample_random(Xt, sampling_rate=p_rate, drop_unobserved=False)

            for m_name, probs in [
                ("B1: Oblivious", b1.predict_proba(Xt_deg)),
                ("B2: Rescaling (1/p)", b2.predict_proba(Xt_deg, sampling_rate=p_rate)),
                ("B3: Sampling-Augmented", b3.predict_proba(Xt_deg)),
            ]:
                preds = (probs >= 0.5).astype(int)
                cm = compute_classification_metrics(yt, preds, y_prob=probs)
                raw_rows.append({
                    "protocol": protocol_name, "split": split_desc, "seed": seed, "sampling_rate": p_rate,
                    "method": m_name, "n_test": len(yt), "attack_prevalence": float(np.mean(yt == 1)),
                    "accuracy": cm["accuracy"], "precision": cm["precision"], "recall": cm["recall"],
                    "f1_score": cm["f1_score"], "roc_auc": cm["roc_auc"], "pr_auc": cm["pr_auc"],
                    "fpr": cm["false_positive_rate"], "coverage": 1.0, "investigation_rate": 0.0,
                    "selective_risk": 1.0 - cm["accuracy"],
                    "operational_cost": _cost(cm["false_positives"], cm["false_negatives"], 0, len(yt), c_fn, c_fp, c_inv),
                })

            p_b4, _, dec_b4, acc_b4 = b4.predict_with_uncertainty(Xt_deg)
            sel_b4 = compute_selective_metrics(yt, dec_b4, acc_b4)
            cm_b4 = compute_classification_metrics(yt, (p_b4 >= 0.5).astype(int), y_prob=p_b4)
            fp_b4 = int(np.sum((yt == 0) & (acc_b4 == 1)))
            fn_b4 = int(np.sum((yt == 1) & (acc_b4 == 0)))
            inv_b4 = int(np.sum(acc_b4 == -1))
            raw_rows.append({
                "protocol": protocol_name, "split": split_desc, "seed": seed, "sampling_rate": p_rate,
                "method": "B4: Tree Ensemble", "n_test": len(yt), "attack_prevalence": float(np.mean(yt == 1)),
                "accuracy": cm_b4["accuracy"], "precision": cm_b4["precision"], "recall": cm_b4["recall"],
                "f1_score": cm_b4["f1_score"], "roc_auc": cm_b4["roc_auc"], "pr_auc": cm_b4["pr_auc"],
                "fpr": cm_b4["false_positive_rate"], "coverage": sel_b4["coverage"], "investigation_rate": sel_b4["investigation_rate"],
                "selective_risk": sel_b4["selective_risk"],
                "operational_cost": _cost(fp_b4, fn_b4, inv_b4, len(yt), c_fn, c_fp, c_inv),
            })

            cal_prof = prop.propagate(Xc_deg, sampling_rate=p_rate, random_state=stream_seed + 1)
            calibrator = CostSensitiveThresholdCalibrator(
                cost_fn=c_fn, cost_fp=c_fp, cost_inv=c_inv, min_coverage=0.10, grid_steps=15
            ).fit(cal_prof, yc)
            eng = calibrator.create_calibrated_engine()
            te_prof = prop.propagate(Xt_deg, sampling_rate=p_rate, random_state=stream_seed + 2)
            dec = eng.decide(te_prof)
            ev = eng.evaluate(te_prof, yt, cost_fn=c_fn, cost_fp=c_fp, cost_inv=c_inv)
            cm_fg = compute_classification_metrics(yt, (te_prof.risk_mean >= 0.5).astype(int), y_prob=te_prof.risk_mean)
            raw_rows.append({
                "protocol": protocol_name, "split": split_desc, "seed": seed, "sampling_rate": p_rate,
                "method": "FlowGuard (SDUM+SAFE-3WD)", "n_test": len(yt), "attack_prevalence": float(np.mean(yt == 1)),
                "accuracy": cm_fg["accuracy"], "precision": cm_fg["precision"], "recall": cm_fg["recall"],
                "f1_score": cm_fg["f1_score"], "roc_auc": cm_fg["roc_auc"], "pr_auc": cm_fg["pr_auc"],
                "fpr": ev["direct_fpr"], "coverage": ev["coverage"], "investigation_rate": ev["investigation_rate"],
                "selective_risk": ev["selective_risk"], "operational_cost": ev["normalized_cost_per_flow"],
            })

            # Attack-family breakdown at seed == seeds[0]
            if seed == seeds[0]:
                for fam in sorted(np.unique(fam_t)):
                    fm = fam_t == fam
                    n_f = int(fm.sum())
                    is_ben = fam.strip().lower() == "benign"
                    fg_inv_r = float(np.mean(dec.numeric_decisions[fm] == 2))
                    fg_acc_m = dec.accepted_predictions[fm] != -1
                    fg_sel_acc = float(np.mean(dec.accepted_predictions[fm][fg_acc_m] == yt[fm][fg_acc_m])) if fg_acc_m.any() else float("nan")
                    b3_preds = (b3.predict_proba(Xt_deg.iloc[fm]) >= 0.5).astype(int)
                    b3_acc = float(np.mean(b3_preds == yt[fm]))
                    fam_rows.append({
                        "protocol": protocol_name, "split": split_desc, "sampling_rate": p_rate,
                        "attack_family": fam, "is_benign": is_ben, "n_flows": n_f,
                        "b3_forced_acc": b3_acc, "fg_inv_rate": fg_inv_r, "fg_coverage": 1.0 - fg_inv_r,
                        "fg_selective_acc": fg_sel_acc,
                    })


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    pipe = RealDatasetPipeline(raw_data_dir="data/raw")
    st_2018 = pipe.verify_dataset_availability("cse-cic-ids2018")
    st_2017 = pipe.verify_dataset_availability("cic-ids-2017")

    # Cross-dataset status
    pd.DataFrame([
        {
            "dataset": "CSE-CIC-IDS2018", "available": st_2018["available"],
            "files_found": st_2018["total_files_found"], "expected_files": st_2018["expected_count"],
            "status": "PARTIAL_MULTI_DAY_AVAILABLE" if st_2018["total_files_found"] >= 2 else "SINGLE_DAY_ONLY",
        },
        {
            "dataset": "CIC-IDS2017", "available": st_2017["available"],
            "files_found": st_2017["total_files_found"], "expected_files": st_2017["expected_count"],
            "status": "BLOCKED_NO_LOCAL_CSVS" if not st_2017["available"] else "AVAILABLE",
        },
    ]).to_csv(OUT_DIR / "def01_cross_dataset_status.csv", index=False)

    # Load & chronologically split each available 2018 CSV (capped to keep runtime reasonable while preserving chronological order)
    day_data: Dict[str, Dict[str, Any]] = {}
    audit_rows: List[Dict[str, Any]] = []
    max_tr = int(cfg["max_train_per_day"])

    for fpath in sorted(st_2018["found_files"]):
        p = Path(fpath)
        day_id = p.name.split("_TrafficForML")[0]
        print(f"Loading {p.name}...")
        # Keep drop_identifiers=False so timestamp is preserved for chronological splitting;
        # FlowDataPreprocessor drops identifier columns strictly after splitting.
        df_raw = pipe.load_and_standardize_csv(str(p), drop_identifiers=False, preserve_raw_label=True)
        loader = FlowDataLoader(processed_dir=str(OUT_DIR / f"tmp_{day_id}"), split_strategy="chronological", random_seed=42)
        raw_lbl_col = df_raw["raw_label"].values
        df_for_split = df_raw.drop(columns=["raw_label"]).copy()
        df_for_split["_raw_lbl_idx"] = np.arange(len(df_for_split))

        (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = loader.process_and_partition(df_for_split, save_to_disk=False)
        te_raw_idx = X_te["_raw_lbl_idx"].astype(int).values
        X_tr = X_tr.drop(columns=["_raw_lbl_idx"])
        X_cal = X_cal.drop(columns=["_raw_lbl_idx"])
        X_te = X_te.drop(columns=["_raw_lbl_idx"])
        raw_lbl_te = raw_lbl_col[te_raw_idx]
        df_te_raw = df_for_split.iloc[te_raw_idx].drop(columns=["_raw_lbl_idx"]).reset_index(drop=True)

        if len(X_tr) > max_tr:
            rng_tr = np.random.default_rng(42)
            tr_keep = np.sort(rng_tr.choice(len(X_tr), size=max_tr, replace=False))
            X_tr = X_tr.iloc[tr_keep].reset_index(drop=True)
            y_tr = y_tr.iloc[tr_keep].reset_index(drop=True)

        day_data[day_id] = {
            "X_tr": X_tr, "y_tr": y_tr, "X_cal": X_cal, "y_cal": y_cal,
            "X_te": X_te, "y_te": y_te, "raw_lbl_te": raw_lbl_te,
            "df_te_raw": df_te_raw, "preprocessor": loader.preprocessor,
            "df_tr_raw": df_for_split.iloc[:0],  # placeholder not needed
            "raw_lbl_all": df_raw["raw_label"].value_counts().to_dict(),
        }
        audit_rows.append({
            "day_id": day_id, "filename": p.name, "total_rows": len(df_raw),
            "n_features": X_tr.shape[1], "split_strategy": loader.split_strategy_used_,
            "quarantined_rows": loader.quarantined_count_,
            "train_rows": len(X_tr), "cal_rows": len(X_cal), "test_rows": len(X_te),
            "test_attack_prevalence": float(np.mean(y_te == 1)),
            "label_counts": str(df_raw["raw_label"].value_counts().to_dict()),
        })

    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "def01_dataset_audit.csv", index=False)

    raw_rows: List[Dict[str, Any]] = []
    fam_rows: List[Dict[str, Any]] = []
    days = sorted(day_data.keys())

    # 1. Within-day evaluations
    for d in days:
        print(f"[Protocol 1: Within-Day] {d}")
        dd = day_data[d]
        _evaluate_protocol("within_day", d, dd["X_tr"], dd["y_tr"], dd["X_cal"], dd["y_cal"], dd["X_te"], dd["y_te"], dd["raw_lbl_te"], cfg, raw_rows, fam_rows)

    # 2. Train on Day A, Test on Day B (using 01-03-2018 as Day A if present)
    anchor = next((d for d in days if "01-03-2018" in d), days[0])
    for d_b in days:
        if d_b == anchor:
            continue
        print(f"[Protocol 2: Cross-Day] Train={anchor} -> Test={d_b}")
        da, db = day_data[anchor], day_data[d_b]
        cols = da["X_tr"].columns.tolist()
        # Transform held-out day's raw test rows using anchor's training-fitted preprocessor
        X_te_b, y_te_b = da["preprocessor"].transform(db["df_te_raw"], label_mode="binary")
        X_te_b = X_te_b[cols].reset_index(drop=True)
        _evaluate_protocol(
            "train_A_test_B", f"{anchor} -> {d_b}",
            da["X_tr"], da["y_tr"], da["X_cal"], da["y_cal"],
            X_te_b, y_te_b.reset_index(drop=True), db["raw_lbl_te"], cfg, raw_rows, fam_rows
        )

    # 3. Multi-day training & held-out day testing
    if len(days) >= 3:
        for held in days:
            train_days = [d for d in days if d != held]
            # Use common intersection of active features across training days
            common_cols = sorted(set.intersection(*(set(day_data[d]["X_tr"].columns) for d in train_days)))
            X_tr_m = pd.concat([day_data[d]["X_tr"][common_cols] for d in train_days], ignore_index=True)
            y_tr_m = pd.concat([day_data[d]["y_tr"] for d in train_days], ignore_index=True)
            X_cal_m = pd.concat([day_data[d]["X_cal"][common_cols] for d in train_days], ignore_index=True)
            y_cal_m = pd.concat([day_data[d]["y_cal"] for d in train_days], ignore_index=True)
            if len(X_tr_m) > int(cfg["max_train_per_day"]) * 2:
                rng_m = np.random.default_rng(42)
                keep = rng_m.choice(len(X_tr_m), size=int(cfg["max_train_per_day"]) * 2, replace=False)
                X_tr_m = X_tr_m.iloc[keep].reset_index(drop=True)
                y_tr_m = y_tr_m.iloc[keep].reset_index(drop=True)
            X_te_h, y_te_h = day_data[train_days[0]]["preprocessor"].transform(day_data[held]["df_te_raw"], label_mode="binary")
            for c in common_cols:
                if c not in X_te_h.columns:
                    X_te_h[c] = 0.0
            X_te_h = X_te_h[common_cols].reset_index(drop=True)
            print(f"[Protocol 3: Multi-Day LODO] Train={'+'.join(train_days)} -> Test={held}")
            _evaluate_protocol(
                "multi_day_lodo", f"held_out={held}",
                X_tr_m, y_tr_m, X_cal_m, y_cal_m,
                X_te_h, y_te_h.reset_index(drop=True), day_data[held]["raw_lbl_te"],
                cfg, raw_rows, fam_rows
            )

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(OUT_DIR / "def01_multiday_raw_results.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(OUT_DIR / "def01_attack_family_breakdown.csv", index=False)

    # Summary
    sum_rows = []
    for (prot, sp, rate, meth), grp in df_raw.groupby(["protocol", "split", "sampling_rate", "method"]):
        cm, clo, chi = compute_bootstrap_ci(grp["operational_cost"].values, n_bootstraps=500, random_state=42)
        sum_rows.append({
            "protocol": prot, "split": sp, "sampling_rate": rate, "method": meth, "n_seeds": len(grp),
            "acc_mean": grp["accuracy"].mean(), "f1_mean": grp["f1_score"].mean(),
            "roc_auc_mean": grp["roc_auc"].mean(), "pr_auc_mean": grp["pr_auc"].mean(),
            "coverage_mean": grp["coverage"].mean(), "inv_rate_mean": grp["investigation_rate"].mean(),
            "sel_risk_mean": grp["selective_risk"].mean(),
            "cost_mean": cm, "cost_ci95_lo": clo, "cost_ci95_hi": chi,
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "def01_multiday_summary.csv", index=False)

    # Figures
    sub_p01 = df_sum[df_sum["sampling_rate"] == 0.01]
    if len(sub_p01) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        splits = sorted(sub_p01["split"].unique())
        x = np.arange(len(splits))
        w = 0.25
        for idx, (meth, col) in enumerate([("B1: Oblivious", "#d62728"), ("B3: Sampling-Augmented", "#9467bd"), ("FlowGuard (SDUM+SAFE-3WD)", "#1f77b4")]):
            vals_c = [float(sub_p01[(sub_p01["split"] == s) & (sub_p01["method"] == meth)]["cost_mean"].mean()) for s in splits]
            vals_f = [float(sub_p01[(sub_p01["split"] == s) & (sub_p01["method"] == meth)]["f1_mean"].mean()) for s in splits]
            axes[0].bar(x + (idx - 1) * w, vals_c, width=w, label=meth, color=col)
            axes[1].bar(x + (idx - 1) * w, vals_f, width=w, label=meth, color=col)
        axes[0].set_xticks(x); axes[0].set_xticklabels(splits, rotation=25, ha="right", fontsize=8)
        axes[0].set_ylabel("Operational Cost / Flow"); axes[0].set_title("Multi-Day Operational Cost (p=0.01)")
        axes[0].legend(fontsize=7); axes[0].grid(axis="y", alpha=0.3)
        axes[1].set_xticks(x); axes[1].set_xticklabels(splits, rotation=25, ha="right", fontsize=8)
        axes[1].set_ylabel("Forced-Binary F1"); axes[1].set_title("Multi-Day F1 Score (p=0.01)")
        axes[1].legend(fontsize=7); axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "def01_multiday_cost_and_f1.png", dpi=180)
        plt.close()

    print("DEF-01 multi-day evaluation complete.")


if __name__ == "__main__":
    main()
