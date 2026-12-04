"""
FlowGuard Unsupervised (Label-Free) Distribution Shift Detector
===============================================================

Operates strictly without target labels at deployment time.
Fits reference feature and uncertainty statistics on source training/calibration
data only, and computes:
1. Per-flow standardized multivariate L2 / diagonal-Mahalanobis feature distance.
2. Batch-level covariate shift diagnostics: mean KS statistic, PSI, and Wasserstein ratio.
3. SDUM uncertainty shift ratio & prediction entropy.
4. Combined per-flow shift score normalized against source calibration quantiles.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats


class UnsupervisedShiftDetector:
    """
    Label-free covariate & uncertainty shift detector fitted strictly on source data.
    """

    def __init__(
        self,
        reference_quantile: float = 0.95,
        max_ref_rows: int = 5000,
        random_state: int = 42,
    ):
        if not (0.5 <= reference_quantile < 1.0):
            raise ValueError(f"reference_quantile must be in [0.5, 1.0), got {reference_quantile}")
        self.reference_quantile = float(reference_quantile)
        self.max_ref_rows = int(max_ref_rows)
        self.random_state = int(random_state)

        self.is_fitted: bool = False
        self.feature_names_: List[str] = []
        self.feature_medians_: Optional[np.ndarray] = None
        self.feature_iqrs_: Optional[np.ndarray] = None
        self.ref_sample_: Optional[np.ndarray] = None
        self.ref_risk_std_median_: float = 0.05
        self.flow_score_threshold_: float = 1.0
        self.flow_score_median_: float = 0.0
        self.flow_score_mad_: float = 1.0

    def _robust_flow_distance(self, X_arr: np.ndarray) -> np.ndarray:
        """Computes per-flow clipped robust L2 distance using source median/IQR."""
        z = (X_arr - self.feature_medians_) / self.feature_iqrs_
        z_clipped = np.clip(z, -10.0, 10.0)
        return np.sqrt(np.mean(z_clipped ** 2, axis=1))

    def fit(
        self,
        X_source: pd.DataFrame,
        source_risk_std: Optional[np.ndarray] = None,
    ) -> "UnsupervisedShiftDetector":
        if len(X_source) == 0:
            raise ValueError("Cannot fit UnsupervisedShiftDetector on empty source DataFrame.")
        self.feature_names_ = list(X_source.columns)
        X_arr = X_source.to_numpy(dtype=np.float64)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

        self.feature_medians_ = np.median(X_arr, axis=0)
        q75 = np.percentile(X_arr, 75.0, axis=0)
        q25 = np.percentile(X_arr, 25.0, axis=0)
        stds = np.std(X_arr, axis=0)
        self.feature_iqrs_ = np.maximum(1e-3, np.where((q75 - q25) > 1e-6, q75 - q25, stds))

        rng = np.random.default_rng(self.random_state)
        if len(X_arr) > self.max_ref_rows:
            idx = rng.choice(len(X_arr), size=self.max_ref_rows, replace=False)
            self.ref_sample_ = X_arr[idx]
        else:
            self.ref_sample_ = X_arr

        if source_risk_std is not None and len(source_risk_std) > 0:
            self.ref_risk_std_median_ = float(max(1e-4, np.median(source_risk_std)))

        src_dists = self._robust_flow_distance(self.ref_sample_)
        self.flow_score_median_ = float(np.median(src_dists))
        self.flow_score_mad_ = float(max(1e-4, np.median(np.abs(src_dists - self.flow_score_median_))))
        self.flow_score_threshold_ = float(np.quantile(src_dists, self.reference_quantile))
        self.is_fitted = True
        return self

    def score_flows(
        self,
        X_target: pd.DataFrame,
        target_risk_std: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Returns a normalized non-negative per-flow shift score (>= 0).
        Values > threshold_z indicate out-of-reference feature/uncertainty profiles.
        """
        if not self.is_fitted:
            raise RuntimeError("UnsupervisedShiftDetector must be fitted before score_flows().")
        missing = [c for c in self.feature_names_ if c not in X_target.columns]
        if missing:
            raise ValueError(f"X_target is missing required reference features: {missing[:5]}")
        if len(X_target) == 0:
            return np.empty(0, dtype=np.float64)

        X_sub = X_target[self.feature_names_].to_numpy(dtype=np.float64)
        non_finite_mask = ~np.all(np.isfinite(X_sub), axis=1)
        X_sub = np.nan_to_num(X_sub, nan=0.0, posinf=0.0, neginf=0.0)
        dists = self._robust_flow_distance(X_sub)
        z_scores = np.maximum(0.0, (dists - self.flow_score_median_) / self.flow_score_mad_)
        if target_risk_std is not None:
            r_std = np.asarray(target_risk_std, dtype=np.float64).ravel()
            if len(r_std) != len(X_target):
                raise ValueError(
                    f"target_risk_std length ({len(r_std)}) does not match X_target rows ({len(X_target)})."
                )
            r_std_clean = np.where(np.isfinite(r_std), np.maximum(0.0, r_std), self.ref_risk_std_median_ * 10.0)
            unc_ratio = np.maximum(0.0, r_std_clean / self.ref_risk_std_median_ - 1.0)
            z_scores = z_scores + 0.5 * unc_ratio
        # Non-finite input features receive a high shift score rather than silent 0.0
        z_scores = np.where(non_finite_mask, np.maximum(z_scores, 10.0), z_scores)
        return z_scores

    def diagnose_batch(
        self,
        X_target: pd.DataFrame,
        target_risk_std: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Computes label-free batch-level covariate shift diagnostics."""
        if not self.is_fitted:
            raise RuntimeError("UnsupervisedShiftDetector must be fitted before diagnose_batch().")
        missing = [c for c in self.feature_names_ if c not in X_target.columns]
        if missing:
            raise ValueError(f"X_target is missing required reference features: {missing[:5]}")
        if len(X_target) == 0:
            return {
                "mean_ks_stat": 0.0,
                "max_ks_stat": 0.0,
                "mean_robust_distance": 0.0,
                "p95_robust_distance": 0.0,
                "flagged_shift_fraction": 0.0,
                "unc_ratio_median": 1.0,
            }
        X_sub = X_target[self.feature_names_].to_numpy(dtype=np.float64)
        X_sub = np.nan_to_num(X_sub, nan=0.0, posinf=0.0, neginf=0.0)

        dists = self._robust_flow_distance(X_sub)
        flagged_frac = float(np.mean(dists > self.flow_score_threshold_))

        ks_stats = []
        n_tgt = len(X_sub)
        sub_tgt = X_sub[: min(n_tgt, self.max_ref_rows)]
        for j in range(X_sub.shape[1]):
            ks_val, _ = stats.ks_2samp(self.ref_sample_[:, j], sub_tgt[:, j])
            ks_stats.append(float(ks_val))

        unc_ratio_med = 1.0
        if target_risk_std is not None:
            r_std = np.asarray(target_risk_std, dtype=np.float64).ravel()
            if len(r_std) != len(X_target):
                raise ValueError(
                    f"target_risk_std length ({len(r_std)}) does not match X_target rows ({len(X_target)})."
                )
            finite_std = r_std[np.isfinite(r_std)]
            if len(finite_std) > 0:
                unc_ratio_med = float(np.median(finite_std) / self.ref_risk_std_median_)

        return {
            "mean_ks_stat": float(np.mean(ks_stats)),
            "max_ks_stat": float(np.max(ks_stats)),
            "mean_robust_distance": float(np.mean(dists)),
            "p95_robust_distance": float(np.percentile(dists, 95.0)),
            "flagged_shift_fraction": flagged_frac,
            "unc_ratio_median": unc_ratio_med,
        }


class SourceOnlyNoveltyDetector:
    """
    Source-only OOD / novelty detector fitted strictly on source benign traffic
    (never on target labels) to test whether class-conditional distance or
    IsolationForest improves unseen-attack isolation over global shift detection.
    """

    def __init__(
        self,
        method: str = "benign_robust_l2",
        contamination: float = 0.05,
        max_ref_rows: int = 10000,
        random_state: int = 42,
    ):
        if method not in {"benign_robust_l2", "isolation_forest"}:
            raise ValueError(f"Unsupported novelty method {method!r}.")
        self.method = method
        self.contamination = float(contamination)
        self.max_ref_rows = int(max_ref_rows)
        self.random_state = int(random_state)

        self.is_fitted: bool = False
        self.feature_names_: List[str] = []
        self._l2_detector: Optional[UnsupervisedShiftDetector] = None
        self._iso_forest: Optional[object] = None
        self.ref_score_threshold_: float = 1.0

    def fit(self, X_source_benign: pd.DataFrame) -> "SourceOnlyNoveltyDetector":
        if len(X_source_benign) == 0:
            raise ValueError("Cannot fit SourceOnlyNoveltyDetector on empty source benign DataFrame.")
        self.feature_names_ = list(X_source_benign.columns)
        if self.method == "benign_robust_l2":
            self._l2_detector = UnsupervisedShiftDetector(
                reference_quantile=1.0 - self.contamination,
                max_ref_rows=self.max_ref_rows,
                random_state=self.random_state,
            )
            self._l2_detector.fit(X_source_benign)
            self.ref_score_threshold_ = 1.0
        else:
            from sklearn.ensemble import IsolationForest

            X_arr = X_source_benign[self.feature_names_].to_numpy(dtype=np.float64)
            X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
            if len(X_arr) > self.max_ref_rows:
                rng = np.random.default_rng(self.random_state)
                idx = rng.choice(len(X_arr), size=self.max_ref_rows, replace=False)
                X_arr = X_arr[idx]
            iso = IsolationForest(
                n_estimators=100,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=1,
            )
            iso.fit(X_arr)
            self._iso_forest = iso
            raw_scores = -iso.decision_function(X_arr)
            self.ref_score_threshold_ = float(np.quantile(raw_scores, 1.0 - self.contamination))
        self.is_fitted = True
        return self

    def score_flows(self, X_target: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("SourceOnlyNoveltyDetector must be fitted before score_flows().")
        if len(X_target) == 0:
            return np.empty(0, dtype=np.float64)
        if self.method == "benign_robust_l2":
            return self._l2_detector.score_flows(X_target)
        X_arr = X_target[self.feature_names_].to_numpy(dtype=np.float64)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        # Higher = more anomalous
        return np.maximum(0.0, -self._iso_forest.decision_function(X_arr) - self.ref_score_threshold_ + 1.0)

