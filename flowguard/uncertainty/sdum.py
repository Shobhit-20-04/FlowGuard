r"""
FlowGuard Sampling Distortion & Uncertainty Model (SDUM)
========================================================

Mathematically inverts the packet sampling and decimation process to reconstruct
an ensemble of S plausible true flows {X_hat^(1), ..., X_hat^(S)} per observed flow.

Mathematical Foundations & Posterior Derivations:
-------------------------------------------------
Given true flow packet count N and binomial sampling probability p in (0, 1]:
  K | N ~ Binomial(N, p)
  P(K = k | N = k + u) = binom(k + u, k) * p^k * (1 - p)^u, where U = N - k >= 0.

By Bayes' theorem, the posterior of unobserved packets U given observed k packets is:
1. Under scale-invariant / Haldane prior P(N) \propto 1 / N (default, prior="scale_invariant"):
   P(U = u | k, p) \propto binom(k + u, k) * p^k * (1 - p)^u * (1 / (k + u))
                  = (1 / k) * binom(u + k - 1, u) * p^k * (1 - p)^u
   Normalizing over u >= 0:
     \sum_{u=0}^\infty binom(u + k - 1, u) * (1 - p)^u = p^(-k)
   Hence:
     P(U = u | k, p) = binom(u + k - 1, u) * p^k * (1 - p)^u  ==>  U ~ NegBin(k, p)
   Posterior moments:
     E[U | k, p] = k * (1 - p) / p
     E[N | k, p] = k + E[U] = k / p
     Var(N | k, p) = Var(U | k, p) = k * (1 - p) / (p^2)

2. Under improper uniform prior P(N) \propto 1 (prior="uniform"):
   P(U = u | k, p) \propto binom(k + u, k) * (1 - p)^u = binom(u + (k + 1) - 1, u) * (1 - p)^u
   Normalizing over u >= 0:
     \sum_{u=0}^\infty binom(k + u, k) * (1 - p)^u = p^(-(k + 1))
   Hence:
     P(U = u | k, p) = binom(u + (k + 1) - 1, u) * p^(k + 1) * (1 - p)^u  ==>  U ~ NegBin(k + 1, p)
   Posterior moments:
     E[U | k, p] = (k + 1) * (1 - p) / p
     E[N | k, p] = k + E[U] = k / p + (1 - p) / p
     Var(N | k, p) = Var(U | k, p) = (k + 1) * (1 - p) / (p^2)

Both priors are fully supported and mathematically validated.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.special as special

logger = logging.getLogger(__name__)

from flowguard.sampling.distortion_math import (
    binomial_count_moments,
    inverted_count_posterior_moments,
    invert_sampled_iat_moments,
    sampled_iat_moments,
    validate_sampling_rate,
)

# Canonical additive volume features (strictly volume/header counts, never window sizes)
ADDITIVE_BYTE_FEATURES = {
    "total_fwd_bytes",
    "total_bwd_bytes",
    "subflow_fwd_bytes",
    "subflow_bwd_bytes",
    "fwd_header_len",
    "bwd_header_len",
}


class SamplingDistortionUncertaintyModel:
    """
    Sampling Distortion & Uncertainty Model (SDUM).

    Given an observed degraded flow record X_tilde under packet sampling rate p,
    SDUM samples from the analytical posterior distribution P(X | X_tilde, p, Sigma)
    to generate S plausible pristine flow realizations.
    """
    def __init__(
        self,
        n_mc_samples: int = 30,
        random_state: int = 42,
        preserve_correlation: bool = True,
        probe_prior: float = 0.40,
        prior: str = "scale_invariant",
        enable_compound_gamma: bool = True,
        byte_reconstruction_mode: str = "conditional_hurdle",
    ):
        if prior not in ["scale_invariant", "uniform"]:
            raise ValueError(f"Unknown prior '{prior}'. Must be 'scale_invariant' or 'uniform'.")
        if byte_reconstruction_mode not in ["conditional_hurdle", "legacy_compound_gamma"]:
            raise ValueError(
                f"Unknown byte_reconstruction_mode '{byte_reconstruction_mode}'. "
                "Must be 'conditional_hurdle' or 'legacy_compound_gamma'."
            )

        self.n_mc_samples = n_mc_samples
        self.random_state = random_state
        self.preserve_correlation = preserve_correlation
        self.probe_prior = probe_prior
        self.prior = prior
        self.enable_compound_gamma = bool(enable_compound_gamma)
        self.byte_reconstruction_mode = byte_reconstruction_mode
        self.rng = np.random.default_rng(random_state)

        # Learned empirical priors and correlation structures
        self.is_fitted: bool = False
        self.feature_names_: List[str] = []
        self.empirical_medians_: Dict[str, float] = {}
        self.empirical_stds_: Dict[str, float] = {}
        self.corr_cholesky_: Optional[np.ndarray] = None
        self.tracked_corr_cols_: List[str] = []

        # Empirical Bayes latent regime parameters
        self.empirical_probe_prior_: float = float(probe_prior)
        self.empirical_two_way_bwd_counts_: Optional[np.ndarray] = None
        self.empirical_fwd_counts_: Optional[np.ndarray] = None
        self.empirical_bwd_ratio_median_: float = 0.50
        self.empirical_bwd_ratio_std_: float = 0.15

        # Compound Gamma parameters for packet payload lengths (shape alpha, scale beta)
        self.fwd_pkt_gamma_shape_: float = 2.0
        self.fwd_pkt_gamma_scale_: float = 100.0
        self.bwd_pkt_gamma_shape_: float = 2.0
        self.bwd_pkt_gamma_scale_: float = 200.0

        # Copula fallback and status tracking
        self.copula_fallback_used_: bool = False
        self.copula_status_: str = "not_fitted"
        self.copula_regularized_corr_: Optional[np.ndarray] = None

        # Sparse-flow finite-support and tail attributes
        self.max_support_bwd_: Optional[int] = None
        self.posterior_tail_mass_at_boundary_: Optional[float] = None

        # DEF-05 Conditional Hurdle + Empirical Packet-Payload tables
        self.fwd_byte_table_: Optional[Dict[Tuple[Optional[int], Optional[int]], Tuple[float, np.ndarray]]] = None
        self.bwd_byte_table_: Optional[Dict[Tuple[Optional[int], Optional[int]], Tuple[float, np.ndarray]]] = None

    def fit(self, X_pristine: pd.DataFrame) -> "SamplingDistortionUncertaintyModel":
        """
        Learns empirical flow priors, packet length distributions, and correlation structure
        from pristine complete network flows.
        """
        self.feature_names_ = X_pristine.columns.tolist()

        # Compute empirical baseline statistics
        for col in self.feature_names_:
            vals = X_pristine[col].values
            self.empirical_medians_[col] = float(np.nanmedian(vals))
            self.empirical_stds_[col] = float(np.nanstd(vals) + 1e-6)

        # Fit Empirical Bayes forward packet count prior strictly from training data
        if "total_fwd_packets" in X_pristine.columns:
            fwd_all = X_pristine["total_fwd_packets"].values
            fwd_valid = fwd_all[np.isfinite(fwd_all) & (fwd_all >= 1)]
            if len(fwd_valid) == 0:
                raise ValueError("Training data contains no valid forward packet counts (>= 1) for empirical prior.")
            self.empirical_fwd_counts_ = np.round(fwd_valid).astype(np.int64)
        else:
            self.empirical_fwd_counts_ = None

        # Fit Empirical Bayes latent regime parameters from training data
        if "total_bwd_packets" in X_pristine.columns:
            bwd_vals = X_pristine["total_bwd_packets"].values
            fwd_vals = (
                X_pristine["total_fwd_packets"].values
                if "total_fwd_packets" in X_pristine.columns
                else np.ones_like(bwd_vals)
            )
            # Empirical unidirectional flow prior P(N_bwd = 0) across training traffic.
            # Note: Includes both benign unidirectional flows (e.g., one-way UDP/DNS) and scans/probes.
            unidir_mask = (bwd_vals == 0)
            self.empirical_probe_prior_ = float(np.mean(unidir_mask))

            # Bidirectional flows: fit backward-to-forward packet ratio and preserve positive counts
            bidir_mask = (bwd_vals > 0)
            if bidir_mask.any():
                self.empirical_two_way_bwd_counts_ = bwd_vals[bidir_mask].astype(np.float64)
                fwd_positive = fwd_vals[bidir_mask]
                ratios = bwd_vals[bidir_mask] / np.maximum(1.0, fwd_positive)
                self.empirical_bwd_ratio_median_ = float(np.median(ratios))
                self.empirical_bwd_ratio_std_ = float(np.std(ratios) + 1e-4)
            else:
                self.empirical_two_way_bwd_counts_ = np.array([5.0])
                self.empirical_bwd_ratio_median_ = 0.50
                self.empirical_bwd_ratio_std_ = 0.15
        else:
            self.empirical_probe_prior_ = float(self.probe_prior)
            self.empirical_two_way_bwd_counts_ = np.array([5.0])
            self.empirical_bwd_ratio_median_ = 0.50
            self.empirical_bwd_ratio_std_ = 0.15

        # Fit Compound Gamma parameters for packet length distributions
        # Mean = shape * scale, Var = shape * scale^2  ==> scale = Var / Mean, shape = Mean / scale
        if "total_fwd_bytes" in X_pristine.columns and "total_fwd_packets" in X_pristine.columns:
            pkts = np.maximum(1.0, X_pristine["total_fwd_packets"].values)
            lens = np.maximum(20.0, X_pristine["total_fwd_bytes"].values / pkts)
            mu_l = float(np.nanmean(lens))
            var_l = float(np.nanvar(lens) + 1.0)
            self.fwd_pkt_gamma_scale_ = max(1.0, var_l / max(1.0, mu_l))
            self.fwd_pkt_gamma_shape_ = max(0.5, mu_l / self.fwd_pkt_gamma_scale_)

        if "total_bwd_bytes" in X_pristine.columns and "total_bwd_packets" in X_pristine.columns:
            bwd_mask = X_pristine["total_bwd_packets"].values > 0
            if bwd_mask.any():
                pkts_b = np.maximum(1.0, X_pristine["total_bwd_packets"].values[bwd_mask])
                lens_b = np.maximum(20.0, X_pristine["total_bwd_bytes"].values[bwd_mask] / pkts_b)
                mu_b = float(np.nanmean(lens_b))
                var_b = float(np.nanvar(lens_b) + 1.0)
                self.bwd_pkt_gamma_scale_ = max(1.0, var_b / max(1.0, mu_b))
                self.bwd_pkt_gamma_shape_ = max(0.5, mu_b / self.bwd_pkt_gamma_scale_)

        # Fit DEF-05 Conditional Hurdle + Empirical Packet-Payload tables strictly on training data
        proto_train = X_pristine["protocol"].values if "protocol" in X_pristine.columns else None
        if "total_fwd_bytes" in X_pristine.columns and "total_fwd_packets" in X_pristine.columns:
            self.fwd_byte_table_ = self._fit_conditional_byte_table(
                X_pristine["total_fwd_packets"].values,
                X_pristine["total_fwd_bytes"].values,
                proto_train,
            )
        else:
            self.fwd_byte_table_ = None

        if "total_bwd_bytes" in X_pristine.columns and "total_bwd_packets" in X_pristine.columns:
            self.bwd_byte_table_ = self._fit_conditional_byte_table(
                X_pristine["total_bwd_packets"].values,
                X_pristine["total_bwd_bytes"].values,
                proto_train,
            )
        else:
            self.bwd_byte_table_ = None

        # Correlation preservation across core volume and temporal features
        # Focus on features whose marginal inversion uses the Gaussian Copula uniform variates
        candidate_cols = [
            "total_fwd_packets",
            "total_bwd_packets",
            "total_fwd_bytes",
            "total_bwd_bytes",
        ]
        self.tracked_corr_cols_ = [c for c in candidate_cols if c in self.feature_names_]

        if self.preserve_correlation and len(self.tracked_corr_cols_) > 1:
            sub_df = X_pristine[self.tracked_corr_cols_].fillna(0.0)
            n_p = len(sub_df)

            # Semiparametric Latent Gaussian Copula Estimation:
            # Map empirical sample marginals to standard normal scores Z = Phi^{-1}((rank - 0.5) / n).
            # This captures monotone rank dependence invariant to heavy-tailed non-linear distortions.
            p_cols = len(self.tracked_corr_cols_)
            z_scores = np.zeros((n_p, p_cols), dtype=np.float64)
            for j, c_name in enumerate(self.tracked_corr_cols_):
                vals_c = sub_df[c_name].values
                std_c = np.std(vals_c)
                if std_c < 1e-12:
                    z_scores[:, j] = 0.0
                else:
                    ranks_c = stats.rankdata(vals_c)
                    u_ranks_c = np.clip((ranks_c - 0.5) / n_p, 1e-5, 1.0 - 1e-5)
                    z_scores[:, j] = np.sqrt(2.0) * special.erfinv(2.0 * u_ranks_c - 1.0)

            stds = np.std(z_scores, axis=0)
            is_const = stds < 1e-12
            raw_corr = np.eye(p_cols)
            act_idx = np.where(~is_const)[0]
            if len(act_idx) > 1:
                sub_corr = np.corrcoef(z_scores[:, act_idx], rowvar=False)
                for i_s, i_a in enumerate(act_idx):
                    for j_s, j_a in enumerate(act_idx):
                        raw_corr[i_a, j_a] = sub_corr[i_s, j_s]

            # Symmetrize
            sym_corr = 0.5 * (raw_corr + raw_corr.T)
            # Eigenvalue clipping for strict positive definiteness
            eigenvals, eigenvecs = np.linalg.eigh(sym_corr)
            eigenvals = np.maximum(eigenvals, 1e-4)
            proj_corr = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T

            # Rescale back to exact unit diagonal correlation matrix
            d_inv = 1.0 / np.sqrt(np.maximum(1e-8, np.diag(proj_corr)))
            R_unit = proj_corr * np.outer(d_inv, d_inv)
            R_unit = 0.5 * (R_unit + R_unit.T)
            np.fill_diagonal(R_unit, 1.0)

            self.copula_regularized_corr_ = R_unit
            try:
                self.corr_cholesky_ = np.linalg.cholesky(R_unit)
                self.copula_fallback_used_ = False
                self.copula_status_ = "regularized_cholesky"
            except np.linalg.LinAlgError:
                logger.warning(
                    "Gaussian Copula Cholesky decomposition failed; falling back to identity matrix. "
                    "Cross-feature dependence preservation is degraded or unavailable."
                )
                self.corr_cholesky_ = np.eye(len(self.tracked_corr_cols_))
                self.copula_fallback_used_ = True
                self.copula_status_ = "identity_fallback_degraded"
        else:
            self.corr_cholesky_ = None
            self.copula_fallback_used_ = False
            self.copula_status_ = "disabled"

        self.is_fitted = True
        return self

    @staticmethod
    def _compute_empirical_binomial_posterior_cdf(
        unique_counts: np.ndarray,
        prior_pmf: np.ndarray,
        k: int,
        p: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes exact finite-support Empirical Bayes posterior PMF and CDF:
          P(N = n | K = k, p) proportional to P(N = n) * Binom(n, k) * p^k * (1 - p)^(n - k)
        for n in unique_counts with n >= max(1, k), using log-sum-exp stabilization.
        """
        min_n = max(1, int(k))
        valid_mask = unique_counts >= min_n
        if not valid_mask.any():
            raise ValueError(
                f"Empirical prior support (max={int(unique_counts.max()) if len(unique_counts) else 0}) "
                f"contains no values >= {min_n} for observed count k={k}."
            )

        support = unique_counts[valid_mask].astype(np.int64)
        prior_sub = prior_pmf[valid_mask].astype(np.float64)

        if p >= 1.0:
            # At p=1.0, N == k deterministically
            pmf = np.zeros(len(support), dtype=np.float64)
            pmf[0] = 1.0
            return support, np.cumsum(pmf)

        log_p = np.log(max(1e-12, p))
        log_1mp = np.log(max(1e-12, 1.0 - p))
        k_int = int(k)
        log_binom = (
            special.gammaln(support + 1.0)
            - special.gammaln(k_int + 1.0)
            - special.gammaln(support - k_int + 1.0)
        )
        log_lik = log_binom + k_int * log_p + (support - k_int) * log_1mp
        log_unnorm = np.log(np.maximum(1e-300, prior_sub)) + log_lik
        log_unnorm -= np.max(log_unnorm)
        weights = np.exp(log_unnorm)
        total_w = float(np.sum(weights))
        if total_w <= 0.0 or not np.isfinite(total_w):
            raise RuntimeError(f"Posterior normalization failed for k={k}, p={p}.")
        post_pmf = weights / total_w
        post_cdf = np.cumsum(post_pmf)
        post_cdf[-1] = 1.0
        return support, post_cdf

    @staticmethod
    def _packet_count_bins(n_arr: np.ndarray) -> np.ndarray:
        """Maps positive integer packet counts to 9 training-derived size regimes."""
        n = np.asarray(n_arr, dtype=np.int64)
        return np.select(
            [
                n <= 1,
                n == 2,
                n == 3,
                (n >= 4) & (n <= 5),
                (n >= 6) & (n <= 10),
                (n >= 11) & (n <= 25),
                (n >= 26) & (n <= 50),
                (n >= 51) & (n <= 200),
            ],
            [0, 1, 2, 3, 4, 5, 6, 7],
            default=8,
        )

    @classmethod
    def _fit_conditional_byte_table(
        cls,
        n_vals: np.ndarray,
        b_vals: np.ndarray,
        proto_vals: Optional[np.ndarray] = None,
        min_cell_count: int = 20,
        max_quantiles: int = 2000,
    ) -> Dict[Tuple[Optional[int], Optional[int]], Tuple[float, np.ndarray]]:
        """
        Fits a training-only Conditional Hurdle + Empirical Packet-Payload lookup table.
        Keys are (protocol_or_None, pkt_bin_or_None) -> (pi_zero, sorted_pos_payload_per_pkt).
        """
        n_arr = np.asarray(n_vals, dtype=np.float64)
        b_arr = np.asarray(b_vals, dtype=np.float64)
        valid = np.isfinite(n_arr) & np.isfinite(b_arr) & (n_arr >= 1.0) & (b_arr >= 0.0)
        if not valid.any():
            return {(None, None): (0.0, np.array([0.0], dtype=np.float64))}

        n_v = np.maximum(1, np.round(n_arr[valid])).astype(np.int64)
        b_v = b_arr[valid]
        bins = cls._packet_count_bins(n_v)

        pr_v: Optional[np.ndarray] = None
        if proto_vals is not None:
            p_raw = np.asarray(proto_vals, dtype=np.float64)[valid]
            p_finite = np.where(np.isfinite(p_raw), p_raw, -1.0)
            pr_v = np.round(p_finite).astype(np.int64)

        def _summarize(mask: np.ndarray) -> Tuple[float, np.ndarray]:
            bm = b_v[mask]
            nm = n_v[mask]
            pi0 = float(np.mean(bm == 0.0))
            pos = bm > 0.0
            if pos.any():
                lpp = np.sort(bm[pos] / nm[pos])
                if len(lpp) > max_quantiles:
                    q_idx = np.linspace(0, len(lpp) - 1, max_quantiles, dtype=np.int64)
                    lpp = lpp[q_idx]
            else:
                lpp = np.array([0.0], dtype=np.float64)
            return pi0, lpp

        table: Dict[Tuple[Optional[int], Optional[int]], Tuple[float, np.ndarray]] = {}
        all_mask = np.ones(len(n_v), dtype=bool)
        table[(None, None)] = _summarize(all_mask)

        for b_id in range(9):
            bm = bins == b_id
            if int(bm.sum()) >= min_cell_count:
                table[(None, b_id)] = _summarize(bm)

        if pr_v is not None:
            for pv in np.unique(pr_v):
                pm = pr_v == pv
                if int(pm.sum()) >= min_cell_count:
                    table[(int(pv), None)] = _summarize(pm)
                    for b_id in range(9):
                        cm = pm & (bins == b_id)
                        if int(cm.sum()) >= min_cell_count:
                            table[(int(pv), b_id)] = _summarize(cm)

        return table

    @classmethod
    def _sample_conditional_bytes(
        cls,
        k_obs: np.ndarray,
        obs_bytes: np.ndarray,
        n_hat: np.ndarray,
        proto_obs: Optional[np.ndarray],
        byte_table: Optional[Dict[Tuple[Optional[int], Optional[int]], Tuple[float, np.ndarray]]],
        u_uniform: np.ndarray,
    ) -> np.ndarray:
        """
        Reconstructs total payload bytes jointly with reconstructed packet count n_hat:
        - k_obs > 0 and obs_bytes > 0: scales per-flow observed payload/pkt by n_hat.
        - k_obs > 0 and obs_bytes <= 0: preserves zero-payload observation (0.0).
        - k_obs <= 0 and n_hat > 0: draws from Conditional Hurdle + Empirical Packet-Payload table.
        """
        n_rows = len(n_hat)
        out = np.zeros(n_rows, dtype=np.float64)
        k_int = np.asarray(k_obs, dtype=np.int64)
        b_obs = np.maximum(0.0, np.where(np.isfinite(obs_bytes), obs_bytes, 0.0))
        n_pos = n_hat > 0

        # Case 1: Observed packets with positive payload -> condition directly on observed payload/pkt
        m_pos = n_pos & (k_int > 0) & (b_obs > 0.0)
        if m_pos.any():
            out[m_pos] = n_hat[m_pos] * (b_obs[m_pos] / k_int[m_pos])

        # Case 2: Observed packets with zero payload -> out remains 0.0
        # Case 3: Unobserved packets (k_obs == 0) with n_hat > 0 -> Hurdle + conditional empirical payload
        m_unobs = n_pos & (k_int <= 0)
        if m_unobs.any() and byte_table:
            idx_unobs = np.where(m_unobs)[0]
            bins_u = cls._packet_count_bins(n_hat[idx_unobs])
            if proto_obs is not None:
                pr_raw = np.asarray(proto_obs, dtype=np.float64)[idx_unobs]
                pr_u = np.round(np.where(np.isfinite(pr_raw), pr_raw, -1.0)).astype(np.int64)
            else:
                pr_u = np.full(len(idx_unobs), -1, dtype=np.int64)

            u_u = np.clip(u_uniform[idx_unobs], 0.0, 1.0 - 1e-12)
            # Group by unique (proto, bin) pairs for fast vectorized lookup
            pairs = np.column_stack([pr_u, bins_u])
            uniq_pairs, inv = np.unique(pairs, axis=0, return_inverse=True)
            for p_idx, (pv, bv) in enumerate(uniq_pairs):
                pv_i, bv_i = int(pv), int(bv)
                cell = (
                    byte_table.get((pv_i, bv_i))
                    or byte_table.get((None, bv_i))
                    or byte_table.get((pv_i, None))
                    or byte_table[(None, None)]
                )
                pi0, lpp = cell
                local_m = inv == p_idx
                g_idx = idx_unobs[local_m]
                u_loc = u_u[local_m]
                pos_m = u_loc >= pi0
                if pos_m.any():
                    u_scaled = (u_loc[pos_m] - pi0) / max(1e-12, 1.0 - pi0)
                    l_idx = np.minimum(len(lpp) - 1, (u_scaled * len(lpp)).astype(np.int64))
                    out[g_idx[pos_m]] = n_hat[g_idx[pos_m]] * lpp[l_idx]

        return np.maximum(0.0, out)

    def reconstruct_flow_ensemble(
        self,
        X_sampled: pd.DataFrame,
        sampling_rate: float,
        n_mc_samples: Optional[int] = None,
    ) -> List[pd.DataFrame]:
        """
        Generates S plausible true flow realizations for each observed flow record.

        Parameters
        ----------
        X_sampled : pd.DataFrame
            Decimated/sampled network flow DataFrame of shape (N, D).
        sampling_rate : float
            Packet sampling probability p in (0, 1].
        n_mc_samples : Optional[int]
            Number of Monte Carlo realizations S (defaults to self.n_mc_samples).

        Returns
        -------
        List[pd.DataFrame]
            List of S reconstructed DataFrames, each of shape (N, D).
        """
        if not self.is_fitted:
            raise RuntimeError("SDUM must be fitted on pristine traffic before reconstruction!")

        p = validate_sampling_rate(sampling_rate, name="sampling_rate")
        S = n_mc_samples if n_mc_samples is not None else self.n_mc_samples
        n_rows = len(X_sampled)

        # If complete traffic (p = 1.0), true flow is known exactly with 0 variance
        if p >= 1.0:
            return [X_sampled.copy() for _ in range(S)]

        fwd_col = "total_fwd_packets" if "total_fwd_packets" in X_sampled.columns else None
        bwd_col = "total_bwd_packets" if "total_bwd_packets" in X_sampled.columns else None

        k_fwd = X_sampled[fwd_col].values.astype(np.int64) if fwd_col else np.ones(n_rows, dtype=np.int64)
        k_bwd = X_sampled[bwd_col].values.astype(np.int64) if bwd_col else np.zeros(n_rows, dtype=np.int64)
        k_tot = k_fwd + k_bwd

        sparse_mask = k_tot <= 2
        multi_mask = ~sparse_mask

        # Parameter r for Negative Binomial draws based on chosen prior
        # scale_invariant: r = k; uniform: r = k + 1
        r_offset = 1 if self.prior == "uniform" else 0

        corr_col_idx = {c: i for i, c in enumerate(self.tracked_corr_cols_)} if self.tracked_corr_cols_ else {}
        use_copula = (
            self.preserve_correlation
            and self.corr_cholesky_ is not None
            and len(self.tracked_corr_cols_) > 1
        )

        # Precompute Empirical Bayes Posterior PMF and CDF for sampling rate p
        # P(N = n | k = 0, H_1, p) proportional to P(N = n | H_1) * (1 - p)^n
        # Normalized by E[(1 - p)^N | H_1] = sum_n P(N = n | H_1) * (1 - p)^n
        if self.empirical_two_way_bwd_counts_ is not None and len(self.empirical_two_way_bwd_counts_) > 0:
            unique_bwd, prior_counts = np.unique(self.empirical_two_way_bwd_counts_, return_counts=True)
            prior_pmf = prior_counts / float(len(self.empirical_two_way_bwd_counts_))
            unnorm_weights = prior_pmf * ((1.0 - p) ** unique_bwd)
            e_prob_zero_twoway = float(np.sum(unnorm_weights))
            post_pmf_bwd = unnorm_weights / max(1e-12, e_prob_zero_twoway)
            post_cdf_bwd = np.cumsum(post_pmf_bwd)
            post_cdf_bwd[-1] = 1.0

            # Record upper support boundary and boundary posterior tail mass
            self.max_support_bwd_ = int(unique_bwd[-1])
            self.posterior_tail_mass_at_boundary_ = float(post_pmf_bwd[-1])
            if self.posterior_tail_mass_at_boundary_ > 1e-3:
                logger.debug(
                    f"Sparse-flow posterior tail mass at upper boundary N={self.max_support_bwd_} is "
                    f"{self.posterior_tail_mass_at_boundary_:.5f} (p={p:.3f})."
                )
        else:
            unique_bwd = np.array([1, 2, 3, 5, 10], dtype=np.int64)
            mu_b = max(1.0, self.empirical_bwd_ratio_median_ * self.empirical_medians_.get("total_fwd_packets", 5.0))
            q_geom = 1.0 / mu_b
            e_prob_zero_twoway = float((q_geom * (1.0 - p)) / max(1e-6, 1.0 - (1.0 - q_geom) * (1.0 - p)))
            post_cdf_bwd = None
            self.max_support_bwd_ = 10
            self.posterior_tail_mass_at_boundary_ = 0.0

        e_prob_zero_twoway = float(np.clip(e_prob_zero_twoway, 1e-8, 1.0))
        pi_p = float(np.clip(self.empirical_probe_prior_, 1e-4, 1.0 - 1e-4))
        posterior_probe_prob = (pi_p * 1.0) / (pi_p * 1.0 + (1.0 - pi_p) * e_prob_zero_twoway)
        posterior_probe_prob = float(np.clip(posterior_probe_prob, 0.001, 0.999))

        # Precompute Empirical Bayes Forward Posterior CDFs for sparse k_fwd in {0, 1, 2}
        fwd_post_cdfs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if self.prior != "uniform" and fwd_col is not None:
            if self.empirical_fwd_counts_ is None or len(self.empirical_fwd_counts_) == 0:
                raise RuntimeError("Empirical forward packet support is missing; refit SDUM on training data with total_fwd_packets.")
            unique_fwd, fwd_counts = np.unique(self.empirical_fwd_counts_, return_counts=True)
            prior_pmf_fwd = fwd_counts / float(len(self.empirical_fwd_counts_))
            sparse_fwd_needed = set(np.unique(k_fwd[sparse_mask]).tolist()) if sparse_mask.any() else set()
            if multi_mask.any() and (k_fwd[multi_mask] == 0).any():
                sparse_fwd_needed.add(0)
            for k_val in sparse_fwd_needed:
                k_int = max(0, int(k_val))
                if k_int <= 2:
                    if unique_fwd[-1] < max(1, k_int):
                        # Observed k exceeds max training support; preserve observed k deterministically
                        fwd_post_cdfs[k_int] = (np.array([max(1, k_int)], dtype=np.int64), np.array([1.0], dtype=np.float64))
                    else:
                        fwd_post_cdfs[k_int] = self._compute_empirical_binomial_posterior_cdf(
                            unique_fwd, prior_pmf_fwd, k=k_int, p=p
                        )

        reconstructed_dfs: List[pd.DataFrame] = []

        # Vectorized draws for S realizations
        for s in range(S):
            df_s = X_sampled.astype(np.float64)

            # Latent hypothesis for flows with 0 observed backward packets:
            # Z = 1: Flow is a unidirectional probe / scan (true N_bwd = 0)
            # Z = 0: Flow is a two-way session with packets unobserved due to decimation (true N_bwd >= 1)
            z_sparse = np.zeros(n_rows, dtype=bool)
            bwd_zero_all = (k_bwd == 0)
            if bwd_zero_all.any():
                z_sparse[bwd_zero_all] = self.rng.binomial(
                    1, posterior_probe_prob, size=int(bwd_zero_all.sum())
                ).astype(bool)

            # Generate correlated uniform variates via Gaussian Copula if enabled
            if use_copula:
                z_std = self.rng.standard_normal(size=(n_rows, len(self.tracked_corr_cols_)))
                z_corr = z_std @ self.corr_cholesky_.T
                u_corr = np.clip(0.5 * (1.0 + special.erf(z_corr / np.sqrt(2.0))), 1e-4, 1.0 - 1e-4)
            else:
                u_corr = None

            # 1. Packet Count Reconstruction
            n_hat_fwd = np.zeros(n_rows, dtype=np.int64)
            n_hat_bwd = np.zeros(n_rows, dtype=np.int64)
            u_fwd = np.zeros(n_rows, dtype=np.int64)
            u_bwd = np.zeros(n_rows, dtype=np.int64)

            # Multi-packet flows: Negative Binomial draws for unobserved packets U
            if multi_mask.any():
                fwd_n_param = np.maximum(1, k_fwd[multi_mask] + r_offset)
                if use_copula and "total_fwd_packets" in corr_col_idx:
                    idx_c = corr_col_idx["total_fwd_packets"]
                    u_sub = u_corr[multi_mask, idx_c]
                    missed_fwd = stats.nbinom.ppf(u_sub, n=fwd_n_param, p=p).astype(np.int64)
                else:
                    missed_fwd = self.rng.negative_binomial(n=fwd_n_param, p=p)
                u_fwd[multi_mask] = missed_fwd
                n_hat_fwd[multi_mask] = k_fwd[multi_mask] + missed_fwd

                # Condition k_fwd == 0 in multi_mask on Empirical Bayes k=0 posterior
                fwd_zero_m = (k_fwd[multi_mask] == 0)
                if fwd_zero_m.any() and self.prior != "uniform" and 0 in fwd_post_cdfs:
                    idx_fz = np.where(multi_mask)[0][fwd_zero_m]
                    sup_0, cdf_0 = fwd_post_cdfs[0]
                    if use_copula and "total_fwd_packets" in corr_col_idx:
                        u_fz = u_corr[idx_fz, corr_col_idx["total_fwd_packets"]]
                    else:
                        u_fz = self.rng.uniform(size=len(idx_fz))
                    n_hat_fwd[idx_fz] = sup_0[np.clip(np.searchsorted(cdf_0, u_fz), 0, len(sup_0) - 1)]
                    u_fwd[idx_fz] = n_hat_fwd[idx_fz]

                bwd_nonzero = (k_bwd[multi_mask] > 0)
                if bwd_nonzero.any():
                    idx_bwd = np.where(multi_mask)[0][bwd_nonzero]
                    bwd_n_param = np.maximum(1, k_bwd[idx_bwd] + r_offset)
                    if use_copula and "total_bwd_packets" in corr_col_idx:
                        idx_cb = corr_col_idx["total_bwd_packets"]
                        u_sub_b = u_corr[idx_bwd, idx_cb]
                        missed_bwd = stats.nbinom.ppf(u_sub_b, n=bwd_n_param, p=p).astype(np.int64)
                    else:
                        missed_bwd = self.rng.negative_binomial(n=bwd_n_param, p=p)
                    u_bwd[idx_bwd] = missed_bwd
                    n_hat_bwd[idx_bwd] = k_bwd[idx_bwd] + missed_bwd

                # Directional zero-observation handling:
                # When k_bwd == 0 in multi-packet flows, the flow is two-way if z_sparse == False.
                # Its conditional support MUST satisfy N_bwd >= 1.
                bwd_zero = (k_bwd[multi_mask] == 0)
                if bwd_zero.any():
                    idx_bwd_z_all = np.where(multi_mask)[0][bwd_zero]
                    # Filter for two-way flows (z_sparse == False)
                    is_twoway = ~z_sparse[idx_bwd_z_all]
                    if is_twoway.any():
                        idx_bwd_z = idx_bwd_z_all[is_twoway]
                        n_z = len(idx_bwd_z)
                        if post_cdf_bwd is not None and self.prior != "uniform":
                            # Exact Empirical Bayes posterior draw:
                            # P(N = n | k = 0, H_1, p) proportional to P(N = n | H_1) * (1 - p)^n
                            if use_copula and "total_bwd_packets" in corr_col_idx:
                                idx_cb = corr_col_idx["total_bwd_packets"]
                                u_sub_b = u_corr[idx_bwd_z, idx_cb]
                            else:
                                u_sub_b = self.rng.uniform(size=n_z)
                            samp_indices = np.searchsorted(post_cdf_bwd, u_sub_b)
                            n_draws = unique_bwd[np.clip(samp_indices, 0, len(unique_bwd) - 1)]
                            n_hat_bwd[idx_bwd_z] = np.maximum(1, n_draws)
                            u_bwd[idx_bwd_z] = n_hat_bwd[idx_bwd_z]
                        else:
                            # Uniform positive-integer prior: N = 1 + NegBin(1, p)
                            if use_copula and "total_bwd_packets" in corr_col_idx:
                                idx_cb = corr_col_idx["total_bwd_packets"]
                                missed_bwd_z = stats.nbinom.ppf(u_corr[idx_bwd_z, idx_cb], n=1, p=p).astype(np.int64)
                            else:
                                missed_bwd_z = self.rng.negative_binomial(n=1, p=p, size=n_z)
                            n_hat_bwd[idx_bwd_z] = np.maximum(1, 1 + missed_bwd_z)
                            u_bwd[idx_bwd_z] = n_hat_bwd[idx_bwd_z]

            # Sparse flows: Empirical Bayes Mixture draws
            if sparse_mask.any():
                # Case A: Probe hypothesis (Z = 1) -> small true count (preserved or +0-1 packets)
                probe_indices = sparse_mask & z_sparse
                if probe_indices.any():
                    n_hat_fwd[probe_indices] = np.maximum(1, k_fwd[probe_indices])
                    n_hat_bwd[probe_indices] = k_bwd[probe_indices]
                    u_fwd[probe_indices] = n_hat_fwd[probe_indices] - k_fwd[probe_indices]
                    u_bwd[probe_indices] = 0

                # Case B: Decimated session hypothesis (Z = 0)
                session_indices = sparse_mask & (~z_sparse)
                if session_indices.any():
                    n_sess = int(session_indices.sum())
                    if self.prior != "uniform" and fwd_post_cdfs:
                        # Exact Empirical Bayes forward posterior sampling conditioned on k_fwd in {0, 1, 2}
                        sess_idx_arr = np.where(session_indices)[0]
                        k_sess = np.maximum(0, k_fwd[sess_idx_arr])
                        for k_val in np.unique(k_sess):
                            k_int = int(k_val)
                            k_mask_local = (k_sess == k_int)
                            idx_k = sess_idx_arr[k_mask_local]
                            if k_int in fwd_post_cdfs:
                                sup_k, cdf_k = fwd_post_cdfs[k_int]
                                if use_copula and "total_fwd_packets" in corr_col_idx:
                                    u_sub_f = u_corr[idx_k, corr_col_idx["total_fwd_packets"]]
                                else:
                                    u_sub_f = self.rng.uniform(size=len(idx_k))
                                s_idx = np.searchsorted(cdf_k, u_sub_f)
                                n_hat_fwd[idx_k] = sup_k[np.clip(s_idx, 0, len(sup_k) - 1)]
                            else:
                                n_hat_fwd[idx_k] = np.maximum(1, k_int)
                    else:
                        sess_n_param = 1 + r_offset
                        if use_copula and "total_fwd_packets" in corr_col_idx:
                            idx_c = corr_col_idx["total_fwd_packets"]
                            missed_fwd_sess = stats.nbinom.ppf(
                                u_corr[session_indices, idx_c], n=sess_n_param, p=p
                            ).astype(np.int64)
                        else:
                            missed_fwd_sess = self.rng.negative_binomial(
                                n=sess_n_param, p=p, size=n_sess
                            )
                        n_hat_fwd[session_indices] = np.maximum(
                            2, np.maximum(1, k_fwd[session_indices]) + missed_fwd_sess
                        )
                    u_fwd[session_indices] = np.maximum(0, n_hat_fwd[session_indices] - k_fwd[session_indices])

                    # Backward packet reconstruction under Z = 0
                    if post_cdf_bwd is not None and self.prior != "uniform":
                        # Exact Empirical Bayes posterior sampling
                        if use_copula and "total_bwd_packets" in corr_col_idx:
                            idx_cb = corr_col_idx["total_bwd_packets"]
                            u_sub_b = u_corr[session_indices, idx_cb]
                        else:
                            u_sub_b = self.rng.uniform(size=n_sess)
                        samp_indices = np.searchsorted(post_cdf_bwd, u_sub_b)
                        n_hat_bwd[session_indices] = np.maximum(
                            1, unique_bwd[np.clip(samp_indices, 0, len(unique_bwd) - 1)]
                        )
                    else:
                        # Empirical Bayes backward packet ratio or uniform prior
                        bwd_ratio_draw = np.clip(
                            self.rng.normal(
                                loc=self.empirical_bwd_ratio_median_,
                                scale=self.empirical_bwd_ratio_std_,
                                size=n_sess,
                            ),
                            0.05,
                            3.0,
                        )
                        n_hat_bwd[session_indices] = np.maximum(
                            1, (n_hat_fwd[session_indices] * bwd_ratio_draw).astype(np.int64)
                        )
                    u_bwd[session_indices] = np.maximum(
                        0, n_hat_bwd[session_indices] - k_bwd[session_indices]
                    )

            if fwd_col:
                df_s[fwd_col] = n_hat_fwd
            if bwd_col:
                df_s[bwd_col] = n_hat_bwd

            n_hat_tot = n_hat_fwd + n_hat_bwd

            # 2. Volume Reconstruction (Conditional Hurdle vs Legacy Compound Gamma)
            delta_bytes_fwd = np.zeros(n_rows, dtype=np.float64)
            delta_bytes_bwd = np.zeros(n_rows, dtype=np.float64)

            if self.byte_reconstruction_mode == "conditional_hurdle":
                proto_obs = X_sampled["protocol"].values if "protocol" in X_sampled.columns else None
                if "total_fwd_bytes" in df_s.columns:
                    obs_fwd_b = np.maximum(0.0, X_sampled["total_fwd_bytes"].values)
                    # Draw conditional byte-per-packet variate independently given n_hat_fwd
                    # to avoid double-counting the N-B correlation already encoded in n_hat_fwd * (B/N).
                    u_cf = self.rng.uniform(size=n_rows)
                    recon_fwd_b = self._sample_conditional_bytes(
                        k_obs=k_fwd,
                        obs_bytes=obs_fwd_b,
                        n_hat=n_hat_fwd,
                        proto_obs=proto_obs,
                        byte_table=self.fwd_byte_table_,
                        u_uniform=u_cf,
                    )
                    delta_bytes_fwd = np.maximum(0.0, recon_fwd_b - obs_fwd_b)

                if "total_bwd_bytes" in df_s.columns:
                    obs_bwd_b = np.maximum(0.0, X_sampled["total_bwd_bytes"].values)
                    u_cb = self.rng.uniform(size=n_rows)
                    recon_bwd_b = self._sample_conditional_bytes(
                        k_obs=k_bwd,
                        obs_bytes=obs_bwd_b,
                        n_hat=n_hat_bwd,
                        proto_obs=proto_obs,
                        byte_table=self.bwd_byte_table_,
                        u_uniform=u_cb,
                    )
                    delta_bytes_bwd = np.maximum(0.0, recon_bwd_b - obs_bwd_b)
            else:
                # Legacy DEF-04 Compound Gamma vs Deterministic Ablation
                u_fwd_pos = u_fwd > 0
                if u_fwd_pos.any():
                    if self.enable_compound_gamma:
                        shapes_fwd = np.maximum(0.1, u_fwd[u_fwd_pos] * self.fwd_pkt_gamma_shape_)
                        if use_copula and "total_fwd_bytes" in corr_col_idx:
                            idx_cf = corr_col_idx["total_fwd_bytes"]
                            delta_bytes_fwd[u_fwd_pos] = stats.gamma.ppf(
                                u_corr[u_fwd_pos, idx_cf],
                                a=shapes_fwd,
                                scale=self.fwd_pkt_gamma_scale_,
                            )
                        else:
                            delta_bytes_fwd[u_fwd_pos] = self.rng.gamma(
                                shape=shapes_fwd,
                                scale=self.fwd_pkt_gamma_scale_,
                            )
                    else:
                        obs_fwd_b = df_s["total_fwd_bytes"].values[u_fwd_pos] if "total_fwd_bytes" in df_s.columns else 0.0
                        mean_len_fwd = obs_fwd_b / np.maximum(1, k_fwd[u_fwd_pos])
                        delta_bytes_fwd[u_fwd_pos] = u_fwd[u_fwd_pos] * mean_len_fwd

                u_bwd_pos = u_bwd > 0
                if u_bwd_pos.any():
                    if self.enable_compound_gamma:
                        shapes_bwd = np.maximum(0.1, u_bwd[u_bwd_pos] * self.bwd_pkt_gamma_shape_)
                        if use_copula and "total_bwd_bytes" in corr_col_idx:
                            idx_cb = corr_col_idx["total_bwd_bytes"]
                            delta_bytes_bwd[u_bwd_pos] = stats.gamma.ppf(
                                u_corr[u_bwd_pos, idx_cb],
                                a=shapes_bwd,
                                scale=self.bwd_pkt_gamma_scale_,
                            )
                        else:
                            delta_bytes_bwd[u_bwd_pos] = self.rng.gamma(
                                shape=shapes_bwd,
                                scale=self.bwd_pkt_gamma_scale_,
                            )
                    else:
                        obs_bwd_b = df_s["total_bwd_bytes"].values[u_bwd_pos] if "total_bwd_bytes" in df_s.columns else 0.0
                        mean_len_bwd = obs_bwd_b / np.maximum(1, k_bwd[u_bwd_pos])
                        delta_bytes_bwd[u_bwd_pos] = u_bwd[u_bwd_pos] * mean_len_bwd

            # Apply volume updates strictly to additive volume features (excluding window sizes)
            for col in df_s.columns:
                col_l = col.lower()
                # STRICT check: Never scale TCP initial window sizes (init_win_bytes_fwd/bwd)
                if "init_win" in col_l or "win_bytes" in col_l:
                    continue

                if "header_len" in col_l:
                    if "fwd" in col_l:
                        df_s[col] = np.maximum(20.0, n_hat_fwd * 20.0)
                    elif "bwd" in col_l:
                        df_s[col] = np.maximum(0.0, n_hat_bwd * 20.0)
                elif col in ADDITIVE_BYTE_FEATURES or ("subflow" in col_l and "bytes" in col_l):
                    if "fwd" in col_l:
                        df_s[col] = np.maximum(0.0, df_s[col].values + delta_bytes_fwd)
                    elif "bwd" in col_l:
                        df_s[col] = np.maximum(0.0, df_s[col].values + delta_bytes_bwd)

            # 3. Flow Duration Reconstruction
            if "flow_duration" in df_s.columns:
                obs_dur = X_sampled["flow_duration"].values
                multi_pkt_obs = k_tot > 1
                single_pkt_obs = ~multi_pkt_obs

                if multi_pkt_obs.any():
                    dur_scale = (n_hat_tot[multi_pkt_obs] - 1.0) / np.maximum(1.0, k_tot[multi_pkt_obs] - 1.0)
                    jitter = np.exp(self.rng.normal(0.0, 0.15, size=int(multi_pkt_obs.sum())))
                    df_s.loc[multi_pkt_obs, "flow_duration"] = np.maximum(
                        10.0, obs_dur[multi_pkt_obs] * dur_scale * jitter
                    )

                if single_pkt_obs.any():
                    # For probes: short duration
                    probe_single = single_pkt_obs & z_sparse
                    if probe_single.any():
                        df_s.loc[probe_single, "flow_duration"] = self.rng.uniform(
                            100.0, 10_000.0, size=int(probe_single.sum())
                        )
                    # For decimated sessions: typical session duration
                    sess_single = single_pkt_obs & (~z_sparse)
                    if sess_single.any():
                        prior_median = self.empirical_medians_.get("flow_duration", 500_000.0)
                        df_s.loc[sess_single, "flow_duration"] = np.clip(
                            self.rng.lognormal(mean=np.log(max(100.0, prior_median)), sigma=1.0, size=int(sess_single.sum())),
                            50_000.0, 20_000_000.0,
                        )

            # 4. Temporal IAT Moments Inversion (Geometric Random Sum Inversion)
            # Note: iat_total is a cumulative duration sum (<= true duration), NOT a per-packet mean IAT,
            # so it is not multiplied by p. Only mean/min/max IAT scale by 1/p under Bernoulli sampling.
            for col in df_s.columns:
                col_l = col.lower()
                if "iat" in col_l:
                    if "iat_mean" in col_l or "iat_max" in col_l or "iat_min" in col_l:
                        df_s[col] = np.maximum(0.0, df_s[col].values * p)
                    elif "iat_total" in col_l:
                        multi_pkt_obs = k_tot > 1
                        if multi_pkt_obs.any():
                            df_s[col] = df_s[col].astype(np.float64)
                            dur_scale = (n_hat_tot[multi_pkt_obs] - 1.0) / np.maximum(1.0, k_tot[multi_pkt_obs] - 1.0)
                            df_s.loc[multi_pkt_obs, col] = np.maximum(0.0, df_s.loc[multi_pkt_obs, col].values * dur_scale)
                    elif "iat_std" in col_l:
                        # Full geometric-sum moment inversion:
                        # Var(tau) = max(eps, p * Var(tau_tilde) - p * (1 - p) * E[tau_tilde]^2)
                        iat_mean_col = None
                        for c_cand in df_s.columns:
                            if "iat" in c_cand.lower() and "mean" in c_cand.lower():
                                iat_mean_col = c_cand
                                break
                        if iat_mean_col:
                            mu_sampled = np.maximum(0.0, X_sampled[iat_mean_col].values)
                        else:
                            mu_sampled = np.maximum(0.0, df_s[col].values)
                        var_sampled = np.maximum(0.0, X_sampled[col].values ** 2)
                        dispersion = p * (1.0 - p) * (mu_sampled ** 2)
                        var_true = np.maximum(1e-6, p * var_sampled - dispersion)
                        df_s[col] = np.sqrt(var_true)

            # 5. Dynamic Rate Recalculation
            if "flow_duration" in df_s.columns:
                dur_sec = np.maximum(1e-4, df_s["flow_duration"].values / 1e6)
                if "flow_packets_per_s" in df_s.columns:
                    df_s["flow_packets_per_s"] = n_hat_tot / dur_sec
                if "flow_bytes_per_s" in df_s.columns:
                    fwd_b = df_s["total_fwd_bytes"].values if "total_fwd_bytes" in df_s.columns else 0.0
                    bwd_b = df_s["total_bwd_bytes"].values if "total_bwd_bytes" in df_s.columns else 0.0
                    df_s["flow_bytes_per_s"] = (fwd_b + bwd_b) / dur_sec

            # 6. Packet Length & Variance Plausible Imputation
            if "pkt_len_std" in df_s.columns:
                sess_mask = (~z_sparse) & (n_hat_tot > 2)
                if sess_mask.any():
                    df_s.loc[sess_mask, "pkt_len_std"] = self.empirical_medians_.get("pkt_len_std", 180.0)
            if "pkt_len_max" in df_s.columns:
                sess_mask = (~z_sparse) & (n_hat_tot > 2)
                if sess_mask.any():
                    df_s.loc[sess_mask, "pkt_len_max"] = 1460.0
                probe_mask = z_sparse & sparse_mask
                if probe_mask.any():
                    mean_val = df_s.loc[probe_mask, "fwd_pkt_len_mean"].values if "fwd_pkt_len_mean" in df_s.columns else 64.0
                    df_s.loc[probe_mask, "pkt_len_max"] = np.clip(mean_val, 40.0, 100.0)

            # 7. Physical Consistency and Non-Negativity Enforcement
            df_s = self._enforce_physical_constraints(
                df_s=df_s,
                n_hat_fwd=n_hat_fwd,
                n_hat_bwd=n_hat_bwd,
                n_hat_tot=n_hat_tot,
            )

            reconstructed_dfs.append(df_s)

        return reconstructed_dfs

    def _enforce_physical_constraints(
        self,
        df_s: pd.DataFrame,
        n_hat_fwd: np.ndarray,
        n_hat_bwd: np.ndarray,
        n_hat_tot: np.ndarray,
    ) -> pd.DataFrame:
        """
        Enforces physical laws of network traffic on reconstructed feature matrices:
        - Non-negative packet counts: n_fwd >= 1, n_bwd >= 0.
        - Minimum IP header bytes: bytes >= packets * 20.
        - Subflow consistency: subflow_packets == total_packets.
        - Rate consistency: packets/sec = total_packets / duration.
        - Non-negative durations and inter-arrival times.
        - All numeric features are finite (NaN/Inf clipped).
        """
        if "total_fwd_packets" in df_s.columns:
            df_s["total_fwd_packets"] = np.maximum(1, n_hat_fwd)
        if "total_bwd_packets" in df_s.columns:
            df_s["total_bwd_packets"] = np.maximum(0, n_hat_bwd)
        for col_sub in ("subflow_fwd_packets", "subflow_fwd_pkts"):
            if col_sub in df_s.columns:
                df_s[col_sub] = df_s["total_fwd_packets"]
        for col_sub in ("subflow_bwd_packets", "subflow_bwd_pkts"):
            if col_sub in df_s.columns:
                df_s[col_sub] = df_s["total_bwd_packets"]

        # Payload bytes (total_fwd_bytes / total_bwd_bytes) are non-negative (>= 0.0);
        # only legacy_compound_gamma mode applies the 20-byte IP-header floor for backward reproducibility.
        if self.byte_reconstruction_mode == "legacy_compound_gamma":
            if "total_fwd_bytes" in df_s.columns:
                df_s["total_fwd_bytes"] = np.maximum(df_s["total_fwd_bytes"].values, n_hat_fwd * 20.0)
            if "total_bwd_bytes" in df_s.columns:
                bwd_pos = n_hat_bwd > 0
                if bwd_pos.any():
                    df_s.loc[bwd_pos, "total_bwd_bytes"] = np.maximum(
                        df_s.loc[bwd_pos, "total_bwd_bytes"].values, n_hat_bwd[bwd_pos] * 20.0
                    )
        else:
            if "total_fwd_bytes" in df_s.columns:
                df_s["total_fwd_bytes"] = np.maximum(0.0, df_s["total_fwd_bytes"].values)
            if "total_bwd_bytes" in df_s.columns:
                df_s["total_bwd_bytes"] = np.maximum(0.0, df_s["total_bwd_bytes"].values)
        if "subflow_fwd_bytes" in df_s.columns and "total_fwd_bytes" in df_s.columns:
            df_s["subflow_fwd_bytes"] = df_s["total_fwd_bytes"]
        if "subflow_bwd_bytes" in df_s.columns and "total_bwd_bytes" in df_s.columns:
            df_s["subflow_bwd_bytes"] = df_s["total_bwd_bytes"]

        if "flow_duration" in df_s.columns:
            df_s["flow_duration"] = np.maximum(0.0, df_s["flow_duration"].values)

        # Enforce non-negativity across numeric features
        for col in df_s.select_dtypes(include=[np.number]).columns:
            df_s[col] = np.nan_to_num(
                df_s[col].values,
                nan=self.empirical_medians_.get(col, 0.0),
                posinf=1e12,
                neginf=0.0,
            )
            col_l = col.lower()
            if "flag" not in col_l and "win" not in col_l:
                df_s[col] = np.maximum(0.0, df_s[col].values)

        return df_s

