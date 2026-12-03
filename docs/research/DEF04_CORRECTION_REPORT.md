# FlowGuard — DEF-04 Mathematical Correction Report: Sparse Forward-Packet Reconstruction

**Date:** `2026-12-02`  
**Affected Module:** [sdum.py](file:///D:/FlowGuard/flowguard/uncertainty/sdum.py) (`fit`, `_compute_empirical_binomial_posterior_cdf`, `reconstruct_flow_ensemble`)  
**Regression Tests:** [test_def04_sparse_forward_posterior.py](file:///D:/FlowGuard/tests/test_def04_sparse_forward_posterior.py)  
**Evaluation Script:** [eval_def04_real2018.py](file:///D:/FlowGuard/scripts/eval_def04_real2018.py)  
**Raw Comparison CSV:** [def04_before_after_reconstruction.csv](file:///D:/FlowGuard/experiments/results_real_2018/def04_before_after_reconstruction.csv)

---

## 1. Root Cause
In the sparse-flow regime (`k_tot <= 2`) under the decimated-session hypothesis ($Z = 0$), `SamplingDistortionUncertaintyModel.reconstruct_flow_ensemble()` previously drew unobserved forward packets from an unconditional `NegBin(1, p)` distribution (mean `(1-p)/p = 99` at `p = 0.01`). On real `CSE-CIC-IDS2018 (01-03-2018)` traffic—where true flows average `4.67` forward packets—this produced `total_fwd_packets` MAE = `80.33` (vs. `7.76` for B2) and `total_fwd_bytes` MAE = `4,401.87`.

## 2. Mathematical Derivation
Given finite-support empirical training prior $P(N_{\text{fwd}} = n)$ over $\mathcal{S}_f \subset \mathbb{Z}_{\ge 1}$ (fitted strictly on `train` in `fit()`) and Binomial observation model $K_f \mid N_f = n \sim \text{Binomial}(n, p)$:
$$P(N_f = n \mid K_f = k, p) = \frac{P(N_f = n) \binom{n}{k} p^k (1 - p)^{n - k} \mathbb{I}(n \ge \max(1, k))}{\sum_{m \in \mathcal{S}_f, m \ge \max(1, k)} P(N_f = m) \binom{m}{k} p^k (1 - p)^{m - k}}$$
Implemented via `gammaln` + log-sum-exp stabilization in `_compute_empirical_binomial_posterior_cdf()` and inverse-CDF `np.searchsorted()` sampling for $k \in \{0, 1, 2\}$ (both in `sparse_mask & (~z_sparse)` and for `k_fwd == 0` in `multi_mask`). Empty training support raises `ValueError`/`RuntimeError` instead of silently falling back to `NegBin(1, p)`.

## 3. Real CSE-CIC-IDS2018 (`01-03-2018`) Before/After Metrics (`n=5,000`, Seed `42`)

| Rate ($p$) | Feature | Previous SDUM MAE | **Corrected SDUM MAE** | B2 (`1/p`) MAE | Sparse (`k<=2`) New vs B2 MAE | 90% CI Cov |
|:---:|:---|---:|---:|---:|---:|---:|
| `0.10` | `total_fwd_packets` | `6.495` | **`3.203`** | `4.236` | `2.317` vs `3.456` | `91.58%` |
| `0.05` | `total_fwd_packets` | `13.683` | **`3.705`** | `5.611` | `3.001` vs `4.983` | `91.92%` |
| `0.01` | `total_fwd_packets` | `80.332` | **`4.252`** (**18.9x** better) | `8.254` | **`4.083`** vs `8.114` | `91.96%` |
| `0.01` | `total_fwd_bytes` | `4,401.87` | **`407.41`** (**10.8x** better) | `609.42` | **`395.70`** vs `600.31` | `49.56%` |
| `0.01` | `total_bwd_packets` | `4.057` | **`4.001`** | `6.284` | `3.934` vs `6.226` | `91.96%` |

## 4. Leakage Verification & Remaining Risks
- **Leakage:** `empirical_fwd_counts_` is fitted exclusively on `X_pristine` inside `fit()`; calibration and test splits are never inspected.
- **Remaining Risks:** Because the empirical prior is finite-support ($\max \mathcal{S}_f$), any deployment flow whose true $N_f$ exceeds $\max N_{f,\text{train}}$ cannot be drawn above $\max \mathcal{S}_f$ when $k_f \le 2$. Additionally, `total_bwd_bytes` RMSE remains sensitive to rare large-packet backward outliers.
