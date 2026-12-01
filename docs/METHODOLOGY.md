# FlowGuard: Mathematical Methodology & Formal Foundations

## 1. Closed-Form Bayesian Packet-Count Inversion

Under Bernoulli packet sampling with validated probability $p \in (0, 1]$, the observed packet count $k$ of a flow with true size $N \ge 1$ follows a Binomial distribution:
$$P(k \mid N, p) = \binom{N}{k} p^k (1-p)^{N-k}$$

Conditioned on observing $k \ge 1$ packets, the unobserved packet deficit $U = N - k$ is inverted via Bayes' theorem:

- **Scale-Invariant (Haldane) Prior ($P(N) \propto 1/N$):** Improper discrete prior reflecting scale invariance across heavy-tailed Internet flows:
  $$U \mid k, p \sim \text{NegBin}(r = k, p), \quad \mathbb{E}[N \mid k, p] = \frac{k}{p}, \quad \text{Var}(N \mid k, p) = \frac{k(1-p)}{p^2}$$
- **Improper Uniform Prior ($P(N) \propto 1$):**
  $$U \mid k, p \sim \text{NegBin}(r = k + 1, p), \quad \mathbb{E}[N \mid k, p] = \frac{k + 1 - p}{p}, \quad \text{Var}(N \mid k, p) = \frac{(k+1)(1-p)}{p^2}$$
- **Boundary Condition ($p = 1.0$):**
  $$\text{Var}(U \mid k, 1.0) = 0 \implies P(U = 0) = 1.0$$

## 2. Sparse-Flow Directional Mixture ($k_{\text{bwd}} = 0$)

When zero backward packets are observed ($k_{\text{bwd}} = 0$), the flow may be either a genuinely unidirectional flow ($H_0: N_{\text{bwd}} = 0$, which includes both benign one-way UDP/DNS traffic and malicious scans) or a decimated two-way session ($H_1: N_{\text{bwd}} \ge 1$). Under empirical prior $\pi_p = P(H_0)$:
$$P(N = n \mid k = 0, H_1, p) = \frac{P(N = n \mid H_1) (1 - p)^n}{\sum_{m \ge 1} P(N = m \mid H_1) (1 - p)^m}$$

## 3. Compound Gamma Flow Volume Reconstruction

Assuming packet payload lengths follow $L_i \sim \text{Gamma}(\alpha, \beta)$, the unobserved byte volume compounds over $U$:
$$\Delta V \mid U \sim \text{Gamma}(U \cdot \alpha, \beta), \quad V_{\text{rec}} = V_{\text{obs}} + \Delta V$$
*Strict Scoping:* Applied strictly to additive byte-volume features (`total_fwd_bytes`, `total_bwd_bytes`, `subflow_fwd_bytes`, `subflow_bwd_bytes`). Non-additive header/negotiation fields (TCP initial window sizes `init_win_bytes_fwd/bwd`) are explicitly excluded from scaling.

## 4. Semiparametric Latent Gaussian Copula

Cross-feature monotonic dependence is preserved via normal scores $Z_j = \Phi^{-1}((\text{rank}(X_j) - 0.5) / N)$. The correlation matrix is symmetrized, regularized via spectral eigenvalue clipping ($\lambda_i \ge 10^{-4}$), rescaled to unit diagonal, and factored via Cholesky decomposition.

## 5. Geometric Random-Sum Temporal Inversion

Under Bernoulli sampling, inter-arrival times between sampled packets are random sums of $M \sim \text{Geometric}(p)$ true intervals. Moments are inverted via Wald's identity and the law of total variance:
$$\mathbb{E}[\tau_{\text{orig}}] = p \cdot \mathbb{E}[\tau_{\text{sampled}}]$$
$$\text{Var}(\tau_{\text{orig}}) = \max\left(\epsilon, p \cdot \text{Var}(\tau_{\text{sampled}}) - p (1 - p) (\mathbb{E}[\tau_{\text{sampled}}])^2\right)$$
*Note:* Cumulative `iat_total` behaves as a flow-duration sum rather than a per-packet mean IAT and is scaled consistently with multi-packet duration rather than multiplied by $p$.

## 6. Input-Reconstruction Uncertainty Propagation

For each sampled flow $\tilde{X}$, SDUM generates $M$ Monte Carlo posterior draws $\{X^{(1)}, \dots, X^{(M)}\}$. Evaluating them through a **fixed** trained classifier $f_\theta$ yields risk scores $\{R^{(1)}, \dots, R^{(M)}\}$:
- **Mean Risk:** $\bar{R} = \frac{1}{M} \sum_{s=1}^M R^{(s)}$
- **Input-Reconstruction Risk Variance:** $\sigma_R^2 = \text{Var}(R^{(s)})$ (quantifies sampling-induced feature uncertainty propagated through $f_\theta$, distinct from model parameter/epistemic uncertainty)
- **Central Credible Interval ($\alpha = 0.90$):** $[R_{q_{0.05}}, R_{q_{0.95}}]$

## 7. SAFE-3WD Cost-Sensitive Selective Decisions

Flows are partitioned into three mutually disjoint operational actions:
1. **Accept Benign ($\Omega_A$):** $R_{q_{0.95}} < \tau_{\text{safe}} \;\land\; \sigma_R^2 \le \sigma_{\max}^2$
2. **Immediate Block ($\Omega_D$):** $R_{q_{0.05}} > \tau_{\text{attack}} \;\land\; \sigma_R^2 \le \sigma_{\max}^2$
3. **Investigate / Defer ($\Omega_R$):** Complement of $(\Omega_A \cup \Omega_D)$

### Continuous Expected Cost Accounting
Secondary inspection efficacy ($\text{TPR}_{\text{sec}}, \text{FPR}_{\text{sec}} \in [0, 1]$) is modeled as a scenario assumption strictly separated from direct model detection:
$$\mathbb{E}[\text{FN}_{\text{residual}}] = (1 - \text{TPR}_{\text{sec}}) \cdot N_{\text{inv}}^{\text{attack}}, \quad \mathbb{E}[\text{FP}_{\text{secondary}}] = \text{FPR}_{\text{sec}} \cdot N_{\text{inv}}^{\text{benign}}$$
$$\mathcal{C}_{\text{total}} = \frac{1}{N} \left[ C_{\text{FN}} (\text{FN}_{\text{direct}} + \mathbb{E}[\text{FN}_{\text{residual}}]) + C_{\text{FP}} (\text{FP}_{\text{direct}} + \mathbb{E}[\text{FP}_{\text{secondary}}]) + C_{\text{INV}} N_{\text{inv}} \right]$$
