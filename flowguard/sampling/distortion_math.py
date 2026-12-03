"""
FlowGuard Theoretical Sampling Distortion Mathematics
======================================================

Mathematical formulations of feature degradation, moments, and variance
under packet decimation (sFlow/NetFlow) and Gilbert-Elliott burst packet loss.
"""

from typing import Dict, Tuple
import numpy as np


def _validate_nonneg_finite(value: float, name: str) -> float:
    """Validates that a scalar input is finite and non-negative."""
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float >= 0, got {value!r}") from exc
    if not np.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return v


def validate_sampling_rate(sampling_rate: float, name: str = "sampling_rate") -> float:
    """
    Validates that a packet sampling probability lies strictly in (0, 1].
    Rejects non-finite, zero, negative, or > 1.0 probabilities rather than silently clipping.
    """
    try:
        p = float(sampling_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in (0, 1], got {sampling_rate!r}") from exc
    if not np.isfinite(p) or p <= 0.0 or p > 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {sampling_rate!r}")
    return p


def binomial_count_moments(true_count: float, sampling_rate: float) -> Tuple[float, float]:
    """
    Computes theoretical expected value and variance of observed packet count
    under independent Bernoulli sampling with rate p in (0, 1]:
      E[K | N, p] = p * N
      Var(K | N, p) = N * p * (1 - p)
    """
    n_true = _validate_nonneg_finite(true_count, "true_count")
    p = validate_sampling_rate(sampling_rate, "sampling_rate")
    expected_k = p * n_true
    var_k = n_true * p * (1.0 - p)
    return float(expected_k), float(var_k)


def inverted_count_posterior_moments(
    observed_count: float,
    sampling_rate: float,
    prior: str = "scale_invariant",
) -> Tuple[float, float]:
    """
    Computes exact analytical posterior mean and variance of true packet count N >= 1
    given observed count k >= 0 under K | N ~ Binomial(N, p), p in (0, 1].

    Priors on N >= 1:
    - prior="scale_invariant" (Haldane prior P(N) proportional to 1/N):
      - For k >= 1: U = N - k ~ NegBin(k, p), so
        E[N | k, p] = k / p,  Var(N | k, p) = k * (1 - p) / p^2.
      - For k = 0 (p < 1): P(N = n | 0, p) proportional to (1 - p)^n / n (Logarithmic series),
        E[N | 0, p] = (1 - p) / (-p * ln(p)),
        Var(N | 0, p) = (1 - p) / (-p^2 * ln(p)) - E[N | 0, p]^2.
    - prior="uniform" (Improper uniform prior P(N) proportional to 1):
      - For k >= 1: U = N - k ~ NegBin(k + 1, p), so
        E[N | k, p] = (k + 1 - p) / p,  Var(N | k, p) = (k + 1) * (1 - p) / p^2.
      - For k = 0 (p < 1): P(N = n | 0, p) = p * (1 - p)^(n - 1) (Shifted Geometric on N >= 1),
        E[N | 0, p] = 1 / p,  Var(N | 0, p) = (1 - p) / p^2.

    Note: For sparse observations k in {0, 1, 2}, SDUM uses the finite-support
    Empirical Bayes posterior fitted on training flows rather than these improper-prior moments.
    """
    if prior not in ("scale_invariant", "uniform"):
        raise ValueError(f"Unknown prior {prior!r}. Must be 'scale_invariant' or 'uniform'.")

    k = _validate_nonneg_finite(observed_count, "observed_count")
    p = validate_sampling_rate(sampling_rate, "sampling_rate")

    if k == 0.0:
        if p >= 1.0:
            raise ValueError("Observed count k=0 is impossible at sampling_rate=1.0 for N >= 1.")
        if prior == "uniform":
            expected_n = 1.0 / p
            var_n = (1.0 - p) / (p ** 2)
            return float(expected_n), float(var_n)
        # Haldane prior at k=0: Logarithmic series distribution on N >= 1
        neg_log_p = -np.log(p)
        expected_n = (1.0 - p) / (p * neg_log_p)
        second_moment = (1.0 - p) / ((p ** 2) * neg_log_p)
        var_n = max(0.0, second_moment - expected_n ** 2)
        return float(expected_n), float(var_n)

    if prior == "uniform":
        expected_n = (k + 1.0 - p) / p
        var_n = ((k + 1.0) * (1.0 - p)) / (p ** 2)
    else:
        expected_n = k / p
        var_n = (k * (1.0 - p)) / (p ** 2)
    return float(expected_n), float(var_n)


def sampled_iat_moments(
    mean_true_iat: float, std_true_iat: float, sampling_rate: float
) -> Tuple[float, float]:
    """
    Computes the theoretical mean and variance of sampled Inter-Arrival Times (IAT).
    Under i.i.d. Bernoulli sampling with probability p in (0, 1], the observed IAT tau_tilde
    is the random sum of M ~ Geometric(p) true intervals:
      E[tau_tilde] = E[tau] / p
      Var(tau_tilde) = Var(tau) / p + ((1 - p) / p^2) * (E[tau])^2
    """
    mu_tau = _validate_nonneg_finite(mean_true_iat, "mean_true_iat")
    std_tau = _validate_nonneg_finite(std_true_iat, "std_true_iat")
    p = validate_sampling_rate(sampling_rate, "sampling_rate")

    var_tau = std_tau ** 2
    expected_sampled_iat = mu_tau / p
    var_sampled_iat = (var_tau / p) + (((1.0 - p) / (p ** 2)) * (mu_tau ** 2))
    return float(expected_sampled_iat), float(max(0.0, var_sampled_iat))


def invert_sampled_iat_moments(
    mean_sampled_iat: float,
    std_sampled_iat: float,
    sampling_rate: float,
    min_std: float = 1e-4,
) -> Tuple[float, float]:
    """
    Inverts the geometric-sum variance and mean formulas to estimate the original
    pristine inter-arrival time (IAT) mean and standard deviation:
      E[tau] = p * E[tau_tilde]
      Var(tau) = max(min_std^2, p * Var(tau_tilde) - p * (1 - p) * (E[tau_tilde])^2)
      std[tau] = sqrt(Var(tau))
    At p = 1.0, returns (mean_sampled_iat, std_sampled_iat) identically.
    """
    mu_sampled = _validate_nonneg_finite(mean_sampled_iat, "mean_sampled_iat")
    std_sampled = _validate_nonneg_finite(std_sampled_iat, "std_sampled_iat")
    p = validate_sampling_rate(sampling_rate, "sampling_rate")
    min_s = _validate_nonneg_finite(min_std, "min_std")

    if p >= 1.0:
        return float(mu_sampled), float(std_sampled)

    var_sampled = std_sampled ** 2
    mu_true = p * mu_sampled
    dispersion_term = p * (1.0 - p) * (mu_sampled ** 2)
    var_true = max(min_s ** 2, p * var_sampled - dispersion_term)
    std_true = float(np.sqrt(var_true))

    return float(mu_true), std_true


def gilbert_elliott_parameters(loss_rate: float, burst_length: float) -> Dict[str, float]:
    """
    Derives exact 2-state Good/Bad Gilbert-Elliott Markov chain transition probabilities
    from target stationary loss probability rho in [0, 1) and expected bad-state
    burst duration b >= 1:
      Good (G): packet loss probability = 0
      Bad  (B): packet loss probability = 1
      p_BG = 1 / b
      p_GB = rho * p_BG / (1 - rho) = rho / (b * (1 - rho))

    Feasibility condition for p_GB <= 1:
      rho <= b / (1 + b).
    Raises ValueError for invalid, non-finite, or infeasible (loss_rate, burst_length) pairs
    rather than silently clipping transition probabilities.
    """
    try:
        rho = float(loss_rate)
        b = float(burst_length)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"loss_rate and burst_length must be finite floats, got ({loss_rate!r}, {burst_length!r})"
        ) from exc

    if not np.isfinite(rho) or rho < 0.0 or rho >= 1.0:
        raise ValueError(f"loss_rate must be finite and in [0, 1), got {loss_rate!r}")
    if not np.isfinite(b) or b < 1.0:
        raise ValueError(f"burst_length must be finite and >= 1.0, got {burst_length!r}")

    p_bg = 1.0 / b
    if rho == 0.0:
        p_gb = 0.0
    else:
        max_feasible_rho = b / (1.0 + b)
        if rho > max_feasible_rho + 1e-12:
            raise ValueError(
                f"Infeasible Gilbert-Elliott parameters: loss_rate={rho} exceeds maximum "
                f"feasible stationary loss b/(1+b)={max_feasible_rho:.6f} for burst_length={b} "
                f"(would require p_GB > 1)."
            )
        p_gb = min(1.0, (rho * p_bg) / (1.0 - rho))

    denom = p_gb + p_bg
    pi_g = p_bg / denom
    pi_b = p_gb / denom

    return {
        "p_GB": float(p_gb),
        "p_BG": float(p_bg),
        "pi_Good": float(pi_g),
        "pi_Bad": float(pi_b),
        "effective_loss_rate": float(pi_b),
        "mean_burst_length": float(b),
    }
