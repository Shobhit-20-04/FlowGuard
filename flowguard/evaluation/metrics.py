"""
FlowGuard Evaluation Metrics & Calibration Library
===================================================

Computes standard intrusion detection metrics (DR, FPR, FNR, F1),
calibration metrics (ECE, Brier Score), and three-way selective decision metrics.
"""

from typing import Dict, List, Optional, Tuple, Union
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Computes the Expected Calibration Error (ECE):
    Partitions probability range [0, 1] into n_bins equal-width bins,
    measuring the weighted average discrepancy between empirical accuracy and model confidence.
    """
    y_true = np.asarray(y_true).astype(np.int32)
    y_prob = np.asarray(y_prob).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        # Handle inclusive right edge on last bin
        if i == n_bins - 1:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)

        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            ece += (bin_size / n_total) * np.abs(bin_acc - bin_conf)

    return float(ece)

def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Mean squared error between predicted probability and true binary label.
    """
    y_true = np.asarray(y_true).astype(np.float64)
    y_prob = np.asarray(y_prob).astype(np.float64)
    return float(np.mean((y_prob - y_true) ** 2))

def compute_classification_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    y_prob: Optional[Union[pd.Series, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Computes complete suite of standard and NIDS-critical evaluation metrics:
    - Detection Rate (Recall / Sensitivity)
    - False Negative Rate (FNR = 1 - DR)
    - False Positive Rate (FPR)
    - Precision, Accuracy, F1-Score
    - ROC-AUC, PR-AUC, ECE, Brier Score
    """
    y_t = np.asarray(y_true).astype(np.int32)
    y_p = np.asarray(y_pred).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()

    acc = accuracy_score(y_t, y_p)
    prec = precision_score(y_t, y_p, zero_division=0)
    rec = recall_score(y_t, y_p, zero_division=0) # Detection Rate
    f1 = f1_score(y_t, y_p, zero_division=0)

    # NIDS specific rates
    detection_rate = rec
    fnr = float(fn / max(1, (tp + fn)))
    fpr = float(fp / max(1, (fp + tn)))

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "detection_rate": float(detection_rate),
        "f1_score": float(f1),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "total_samples": int(len(y_t)),
    }

    if y_prob is not None:
        y_pr = np.asarray(y_prob).astype(np.float64)
        if len(np.unique(y_t)) > 1:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_t, y_pr))
            except Exception as e:
                logger.warning(f"ROC-AUC computation failed: {e}")
                metrics["roc_auc"] = float("nan")

            try:
                prec_c, rec_c, _ = precision_recall_curve(y_t, y_pr)
                metrics["pr_auc"] = float(auc(rec_c, prec_c))
            except Exception as e:
                logger.warning(f"PR-AUC computation failed: {e}")
                metrics["pr_auc"] = float("nan")
        else:
            logger.warning("Only one class present in y_true. ROC-AUC and PR-AUC are undefined.")
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")

        metrics["brier_score"] = compute_brier_score(y_t, y_pr)
        metrics["expected_calibration_error"] = compute_expected_calibration_error(y_t, y_pr)

    return metrics

def compute_selective_metrics(
    y_true: np.ndarray,
    decisions: np.ndarray,
    accepted_predictions: np.ndarray,
) -> Dict[str, float]:
    """
    Computes metrics for a three-way decision system:
    - Coverage (C): Proportion of flows accepted without deep investigation.
    - Investigation Rate (I): Proportion of flows routed to Region 3 (Investigate).
    - Selective Accuracy: Accuracy on accepted decisions.
    - Selective Risk: 1 - Selective Accuracy.
    """
    y_true = np.asarray(y_true)
    decisions = np.asarray(decisions)
    accepted_predictions = np.asarray(accepted_predictions)

    # Validate decision labels
    valid_labels = {"BENIGN", "ATTACK", "INVESTIGATE", 0, 1, 2}
    unique_decs = set(np.unique(decisions))
    if not unique_decs.issubset(valid_labels):
        invalid = unique_decs - valid_labels
        raise ValueError(f"Invalid decision labels encountered in selective metrics: {invalid}")

    n_total = len(y_true)
    is_investigate = (decisions == "INVESTIGATE") | (decisions == 2)
    is_accepted = ~is_investigate

    n_accepted = np.sum(is_accepted)
    n_investigate = np.sum(is_investigate)

    coverage = float(n_accepted / max(1, n_total))
    investigation_rate = float(n_investigate / max(1, n_total))

    if n_accepted > 0:
        y_acc = y_true[is_accepted]
        pred_acc = accepted_predictions[is_accepted]
        sel_acc = float(np.mean(y_acc == pred_acc))
        sel_risk = 1.0 - sel_acc
        tp = int(np.sum((y_acc == 1) & (pred_acc == 1)))
        fp = int(np.sum((y_acc == 0) & (pred_acc == 1)))
        fn = int(np.sum((y_acc == 1) & (pred_acc == 0)))
        tn = int(np.sum((y_acc == 0) & (pred_acc == 0)))
        prec = float(tp / max(1, tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / max(1, tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / max(1e-9, prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        sel_acc = 0.0
        sel_risk = 0.0
        prec = 0.0
        rec = 0.0
        f1 = 0.0

    return {
        "coverage": coverage,
        "investigation_rate": investigation_rate,
        "selective_accuracy": sel_acc,
        "selective_risk": sel_risk,
        "selective_precision": prec,
        "selective_recall": rec,
        "selective_f1_score": f1,
        "accepted_count": int(n_accepted),
        "investigated_count": int(n_investigate),
        "total_samples": int(n_total),
    }


def compute_adaptive_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Computes Adaptive (equal-mass / quantile-binned) Expected Calibration Error.
    Avoids equal-width bin collapse under severe class imbalance.
    """
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    n_total = len(y_t)
    if n_total == 0:
        return 0.0

    order = np.argsort(y_p, kind="mergesort")
    y_t_sorted = y_t[order]
    y_p_sorted = y_p[order]

    bins = np.array_split(np.arange(n_total), min(n_bins, n_total))
    aece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        bin_acc = float(np.mean(y_t_sorted[idx]))
        bin_conf = float(np.mean(y_p_sorted[idx]))
        aece += (len(idx) / n_total) * abs(bin_acc - bin_conf)
    return float(aece)


def compute_log_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Computes binary cross-entropy (log loss) with safe probability clipping."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), eps, 1.0 - eps)
    return float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))


def compute_class_conditional_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """
    Evaluates calibration separately on negative (benign, y=0) and positive (attack, y=1) subsets,
    reporting class-wise mean confidence, class-wise calibration error, and overall prevalence.
    """
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)

    neg_mask = y_t == 0
    pos_mask = y_t == 1

    neg_mean_prob = float(np.mean(y_p[neg_mask])) if np.any(neg_mask) else float("nan")
    pos_mean_prob = float(np.mean(y_p[pos_mask])) if np.any(pos_mask) else float("nan")
    # For y=0, ideal P(Attack|X) -> 0; for y=1, ideal P(Attack|X) -> 1
    neg_mae = neg_mean_prob if np.any(neg_mask) else float("nan")
    pos_mae = float(1.0 - pos_mean_prob) if np.any(pos_mask) else float("nan")

    # Class-wise ECE: for class c, compare E[1{y=c} | bin] vs mean confidence in class c
    # Using equal-width ECE on benign (target=0) and attack (target=1) predictions separately
    ece_neg = compute_expected_calibration_error(y_t[neg_mask], y_p[neg_mask], n_bins=n_bins) if np.any(neg_mask) else float("nan")
    ece_pos = compute_expected_calibration_error(y_t[pos_mask], y_p[pos_mask], n_bins=n_bins) if np.any(pos_mask) else float("nan")

    return {
        "attack_prevalence": float(np.mean(y_t)) if len(y_t) > 0 else float("nan"),
        "mean_predicted_prob": float(np.mean(y_p)) if len(y_p) > 0 else float("nan"),
        "benign_mean_attack_prob": neg_mean_prob,
        "attack_mean_attack_prob": pos_mean_prob,
        "benign_prob_error": neg_mae,
        "attack_prob_error": pos_mae,
        "class_conditional_ece_benign": ece_neg,
        "class_conditional_ece_attack": ece_pos,
    }


def compute_reliability_diagram_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, float]]:
    """Returns per-bin reliability statistics (bin_low, bin_high, bin_count, bin_acc, bin_conf, gap)."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, float]] = []
    for i in range(n_bins):
        low, high = float(boundaries[i]), float(boundaries[i + 1])
        mask = (y_p >= low) & (y_p <= high) if i == n_bins - 1 else (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        if count > 0:
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(y_p[mask]))
            rows.append({
                "bin_idx": i,
                "bin_low": low,
                "bin_high": high,
                "bin_count": count,
                "bin_acc": acc,
                "bin_conf": conf,
                "gap": abs(acc - conf),
            })
        else:
            rows.append({
                "bin_idx": i,
                "bin_low": low,
                "bin_high": high,
                "bin_count": 0,
                "bin_acc": float("nan"),
                "bin_conf": (low + high) / 2.0,
                "gap": float("nan"),
            })
    return rows


def compute_calibration_slope_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Fits logistic recalibration model logit(P(Y=1)) = a + b * logit(p_hat)
    to report Calibration Intercept (calibration-in-the-large, ideal=0.0)
    and Calibration Slope (ideal=1.0).
    """
    from scipy.special import logit as _logit
    from sklearn.linear_model import LogisticRegression

    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), eps, 1.0 - eps)
    if len(y_t) == 0 or len(np.unique(y_t)) < 2:
        return {"calibration_intercept": float("nan"), "calibration_slope": float("nan")}
    logits = _logit(y_p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logits, y_t)
    return {
        "calibration_intercept": float(lr.intercept_[0]),
        "calibration_slope": float(lr.coef_[0][0]),
    }


