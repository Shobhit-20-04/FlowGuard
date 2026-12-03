# FlowGuard: Technical Novelty & Research Contribution Audit

**Date:** `2026-12-03`  
**Scope:** Structured technical comparison against peer-reviewed literature across packet sampling, flow reconstruction, sampling-aware IDS, Bayesian reconstruction, uncertainty-aware IDS, selective three-way decisions, cost-sensitive classification, distribution shift, and probability calibration.

---

## 1. Literature Positioning

| Research Area | Representative Existing Literature | What Existing Work Solves | Remaining Technical Gap |
|---|---|---|---|
| **Packet Sampling & Flow Inversion** | Duffield et al. (2003, *SIGCOMM*), Hohn & Veitch (2006, *IEEE/ACM ToN*), Tune & Veitch (2008, *IMC*), Ribeiro et al. (2006) | Unbiased point estimation ($1/p$) and flow-size distribution estimation across large traffic aggregates | Point estimates (`B2`) collapse per-flow variance & tail uncertainty needed by downstream ML classifiers; lacks conditional hurdle L4 byte inversion |
| **Sampling-Aware ML-NIDS** | Silva et al. (2015), *SparseIDS* (2020), *Investigating the Effect of Traffic Sampling on ML-IDS* (2021) | Retraining/augmenting classifiers on sampled flows (`B3`) or adaptive RL sampling policies | Retrained classifiers (`B3`) depend on knowing deployment sampling rate/attack family at train time and fail under unseen attack families (`train_A_test_B` DEF-01) |
| **Uncertainty-Aware NIDS & Conformal / Selective IDS** | *Enhancing Trustworthiness in ML-NIDS with UQ* (2023/2024), *FIRCE* (2026), *Robust Conformal IDS* (2026), *AE-3WD* (2022) | Epistemic/aleatoric UQ (ensembles `B4`, conformal sets, three-way decisions) on **complete** flows | Does not model **input-feature distortion uncertainty** induced by packet loss/decimation prior to classification |
| **Probability Calibration & Prior Shift** | Platt (1999), Zadrozny & Elkan (2002), Saerens et al. (2002, *Neural Computation*), Guo et al. (2017, *ICML*) | Post-hoc calibration and Bayes prior-odds adjustment under pure prior shift | Uncalibrated MC propagation degrades SAFE-3WD decisions; prior-odds correction alone fails when sampling-rate shift alters $P(X_{\text{obs}} \mid Y)$ |

---

## 2. Granular Audit of FlowGuard Claims

1. **Mathematical Contributions (Supported):**
   - Exact Haldane ($\pi(N) \propto 1/N$) and Uniform ($\pi(N) \propto 1$) Negative Binomial posteriors for $k \ge 1$ plus finite-support Empirical Bayes Binomial posterior for sparse counts $k \in \{0, 1, 2\}$ (`sdum.py`, `distortion_math.py`, DEF-04).
   - Conditional hurdle + empirical payload-per-packet reconstruction conditioned on `(protocol, packet_count_bin)` removing the invalid 20-byte IP header floor on L4 payload bytes (DEF-05).
   - Exact Wald/geometric random-sum IAT moment inversion + spectral-clipped Latent Gaussian Copula.
2. **Experimental Contributions (Supported with Bounded Scope):**
   - **Unseen Attack Families / Cross-Day Shift (DEF-01):** On `CSE-CIC-IDS2018` (`train_A_test_B` & `multi_day_lodo`), `B1`–`B3` miss nearly all unseen `DoS` attacks (`0.0000` F1, `5.65–8.73` cost/flow), whereas FlowGuard routes `88.5%–99.98%` to `INVESTIGATE` (`0.1500–1.2859` cost/flow).
   - **Prevalence-Aware Calibration (DEF-05-ECE):** `FlowGuard+Platt` cuts `bernoulli p=0.20` operational cost by `-78.6%` (`0.3951 -> 0.0846`) and `p=0.10` by `-34.8%` (`0.2404 -> 0.1568`).
3. **Engineering Combinations (Honest Classification):**
   - Combining Monte Carlo input-reconstruction propagation with a finite-grid cost-sensitive SAFE-3WD quantile heuristic (`SafeThreeWayDecisionEngine`) is a principled **engineering synthesis** rather than a Bayes-optimal closed-form theorem (and `B3` still wins when test sampling & attack families match training).
4. **Remaining Validation Needed for Maximum Impact:**
   - Cross-dataset transfer (`CSE-CIC-IDS2018 <-> CIC-IDS2017`) and physical `.pcap` packet-sequence validation (beyond feature-space simulation).
