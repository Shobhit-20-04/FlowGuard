# FlowGuard — Task 1: Mathematical Correctness Audit & Correction

**Date:** `2026-12-03`  
**Audited & Corrected Module:** [distortion_math.py](file:///D:/FlowGuard/flowguard/sampling/distortion_math.py)  
**Cross-Checked Callers:** [simulator.py](file:///D:/FlowGuard/flowguard/sampling/simulator.py), [pcap_sampler.py](file:///D:/FlowGuard/flowguard/sampling/pcap_sampler.py), [sdum.py](file:///D:/FlowGuard/flowguard/uncertainty/sdum.py)  
**Dedicated Audit Tests:** [test_distortion_math_audit.py](file:///D:/FlowGuard/tests/test_distortion_math_audit.py)

---

## 1. Original Issues Identified
1. **Inconsistent `sampling_rate` validation:** `validate_sampling_rate()` rejected `p <= 0`, `p > 1`, and non-finite values, while `binomial_count_moments()`, `inverted_count_posterior_moments()`, `sampled_iat_moments()`, and `invert_sampled_iat_moments()` bypassed it (`max(1e-5, float(p))` or `np.clip(p, 1e-5, 1.0)`), silently accepting `p <= 0`, `p > 1`, `NaN`, and `Inf`.
2. **`inverted_count_posterior_moments()` invalid at $k = 0$:** Returned $\mathbb{E}[N \mid 0, p] = 0$ and $\text{Var}(N \mid 0, p) = 0$, falsely claiming a zero observation implies $N = 0$ with zero uncertainty, and lacked `prior="uniform"` support.
3. **`gilbert_elliott_parameters()` silent clipping:** Clipped `loss_rate` to `[1e-4, 0.95]`, `burst_length` to `>= 1.0`, and `p_GB` to `[1e-5, 0.99]`, silently returning a mismatched stationary loss rate when $\rho > \frac{b}{1+b}$ (e.g., $\rho=0.80, b=2.0$ clipped $p_{GB}=0.99 \implies \pi_{\text{Bad}} = 0.6644 \neq 0.80$).
4. **`invert_sampled_iat_moments()` bias at $p = 1.0$:** Applied `min_std` floor even when `p == 1.0` and `std_sampled_iat == 0.0`.

---

## 2. Mathematical Derivations & Corrected Implementations

### A. Inverse Packet-Count Posterior (`inverted_count_posterior_moments`)
For $N \ge 1$ and $K \mid N=n \sim \text{Binomial}(n, p)$, $p \in (0, 1]$:
- **Haldane / Scale-Invariant Prior ($P(N) \propto 1/N$):**
  - $k \ge 1$: $U = N - k \sim \text{NegBin}(k, p) \implies \mathbb{E}[N \mid k, p] = \frac{k}{p}$, $\text{Var}(N \mid k, p) = \frac{k(1-p)}{p^2}$.
  - $k = 0, p \in (0, 1)$: $P(N=n \mid 0, p) \propto \frac{(1-p)^n}{n}$ (Logarithmic series distribution on $N \ge 1$, normalizing constant $-\ln p$):
    $$\mathbb{E}[N \mid 0, p] = \frac{1 - p}{-p \ln p}, \quad \text{Var}(N \mid 0, p) = \frac{1 - p}{-p^2 \ln p} - \left(\frac{1 - p}{-p \ln p}\right)^2$$
  - $k = 0, p = 1.0$: impossible for $N \ge 1$ -> raises `ValueError`.
- **Uniform Prior ($P(N) \propto 1$ on $N \ge 1$):**
  - $k \ge 1$: $U \sim \text{NegBin}(k+1, p) \implies \mathbb{E}[N \mid k, p] = \frac{k + 1 - p}{p}$, $\text{Var}(N \mid k, p) = \frac{(k+1)(1-p)}{p^2}$.
  - $k = 0, p \in (0, 1)$: $P(N=n \mid 0, p) = p(1-p)^{n-1}$ (Shifted Geometric on $N \ge 1$) $\implies \mathbb{E}[N \mid 0, p] = \frac{1}{p}$, $\text{Var}(N \mid 0, p) = \frac{1-p}{p^2}$.
- **SDUM Consistency:** Documented that for $k \in \{0, 1, 2\}$, SDUM uses the finite-support Empirical Bayes posterior fitted on training flows rather than these improper-prior analytical moments.

### B. Gilbert–Elliott Parameters (`gilbert_elliott_parameters`)
For Good ($0$ loss) / Bad ($1$ loss) 2-state Markov chain with target stationary loss $\rho \in [0, 1)$ and expected bad burst duration $b \ge 1$:
$$p_{BG} = \frac{1}{b}, \quad p_{GB} = \frac{\rho \, p_{BG}}{1 - \rho} = \frac{\rho}{b(1 - \rho)}$$
Feasibility requires $p_{GB} \le 1 \iff \rho \le \frac{b}{1 + b}$. Infeasible or invalid/non-finite inputs now raise `ValueError` rather than silently clipping, guaranteeing $\pi_{\text{Bad}} = \rho$ to machine precision (`< 1e-12`).

### C. Consistent Input Validation & IAT Inversion
- All moment functions now validate `sampling_rate` via `validate_sampling_rate()` (`(0, 1]`, finite) and all counts/IATs via `_validate_nonneg_finite()` (`>= 0`, finite).
- `invert_sampled_iat_moments()` returns `(mean_sampled_iat, std_sampled_iat)` identically when `p == 1.0`.

---

## 3. Assumptions, Limitations & Remaining Concerns
- **Bernoulli IAT inversion:** Assumes i.i.d. Bernoulli packet selection (`M ~ Geometric(p)`); it is an approximation under periodic or bursty (Gilbert–Elliott) packet loss.
- **Boundary condition:** Under `prior="scale_invariant"` at `k=0`, `E[N|0,p]` grows as $\frac{1}{-p \ln p}$ as $p \to 0^+$, which is why SDUM's finite-support Empirical Bayes posterior is preferred on real traffic.

---

## 4. Test Cases & Verified Results
- **Targeted math & sampling suite:** `.venv\Scripts\python -m pytest tests/test_distortion_math_audit.py tests/test_sampling_and_classifier.py tests/test_corrected_foundations.py tests/test_advanced_audit_corrections.py -q -W error` -> **`69 passed in 13.85s`** (0 failures, 0 warnings).
- **Full repository test suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`144 passed in 20.27s`** (0 failures, 0 skipped, 0 warnings).
- **Numerical reference verification:** `k=0` analytical moments match direct 50,000-term numerical summation within `rtol=1e-6` (mean) and `rtol=1e-5` (variance); Gilbert–Elliott detailed balance and stationary loss match within `atol=1e-12`.
