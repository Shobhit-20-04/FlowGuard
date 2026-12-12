# FlowGuard: Uncertainty-Aware Network Intrusion Detection Under Packet Sampling Distortion

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-SAFE--3WD-success.svg)](docs/ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/Tests-186%20Passed-brightgreen.svg)](tests/)
[![CLI](https://img.shields.io/badge/CLI-flowguard-blue.svg)](flowguard/cli.py)

**FlowGuard** is an open-source, reproducible research framework for **Sampling-Aware Network Intrusion Detection Systems (NIDS)** under packet decimation (e.g., 1-in-10 to 1-in-100 sampling rates) and burst packet loss.

Conventional ML-NIDS models suffer severe performance degradation when deployed on sampled network flows: feature distortion corrupts volume, timing, and directional symmetry, causing high false-positive rates or missed attacks. FlowGuard addresses this by combining **Sampling Distortion and Uncertainty Modeling (SDUM)** with a cost-sensitive **Three-Way Decision Policy (SAFE-3WD)**.

---

## Key Contributions & Scientific Scope

- **Closed-Form & Empirical Bayes Packet-Count Inversion:** Inverts unobserved packet counts under Haldane ($\pi(N) \propto 1/N$) and uniform ($\pi(N) \propto 1$) priors via Negative Binomial posteriors for $k \ge 3$, and uses a training-fitted finite-support Empirical Bayes Binomial posterior for sparse forward counts $k \in \{0, 1, 2\}$ (`flowguard/uncertainty/sdum.py`, DEF-04).
- **Sparse-Flow Directional Mixture:** Models zero-backward-packet observations ($k_{\text{bwd}} = 0$) via an Empirical Bayes mixture over unidirectional traffic priors and two-way posterior PMFs.
- **Conditional Hurdle + Empirical Payload Volume Reconstruction:** Models zero-payload control flows ($\pi_0$) and positive payload-per-packet distributions conditioned on `(protocol, packet_count_bin)` strictly from training data, removing the invalid 20-byte IP-header floor on L4 payload bytes (DEF-05; legacy Compound Gamma preserved via `byte_reconstruction_mode="legacy_compound_gamma"`).
- **Geometric Random-Sum IAT Inversion & Gaussian Copula:** Recovers inter-arrival time moments via Wald's identity (exact under i.i.d. Bernoulli sampling) and preserves rank dependence via a spectral-clipped latent Gaussian copula.
- **Input-Reconstruction Uncertainty Propagation:** Evaluates $M$ Monte Carlo flow realizations through a fixed base classifier $f_\theta$ to quantify **sampling-induced input reconstruction uncertainty** and empirical Monte Carlo prediction intervals (distinct from model epistemic uncertainty and calibrated aleatoric probability uncertainty).
- **SAFE-3WD Cost-Sensitive Selective Heuristic:** Partitions flows into `BENIGN` (accept), `ATTACK` (block), and `INVESTIGATE` (defer) via a finite-grid, cost-calibrated quantile/moment interval heuristic (`flowguard/decision/safe_3wd.py`).
- **DEF-06 Two-Stage Safety-Override & Explicit `OVERFLOW` (`flowguard/decision/safety_override_safe_3wd.py`):** Evaluates Stage-A safety (`BENIGN`/`ATTACK`/`INVESTIGATE`) independently of investigation capacity $B \in [0, 1]$. When Stage-A investigation demand exceeds $\lfloor B \cdot N \rfloor$, Stage B retains highest-priority flows (e.g., `safety_hierarchy`) and assigns excess flows to explicit **`OVERFLOW`** (`numeric_decision=3`, `accepted_prediction=-1`). **`OVERFLOW` is an unresolved capacity-exceeded state — NOT a successful investigation and never silently converted into `BENIGN`.**

---

## Validation Status & Honest Scope

| Validation Dimension | Status | Details |
|:---|:---|:---|
| **Synthetic Benchmark Validation** | **[VERIFIED]** | 50,000 multi-modal synthetic flows (`data/processed/`): 32,500 train, 7,500 calibration, 10,000 test (`target_label`). Unified 10-seed replication in `results/publication_final/`. |
| **Feature-Space vs. Physical PCAP Sampling** | **[VERIFIED]** | `PacketSamplingSimulator` (`flowguard/sampling/simulator.py`) is a **feature-space approximation** on aggregated flow records; physical packet-level sampling (`flowguard/sampling/pcap_sampler.py`) was validated on 6 real `USTC-TFC2016` `.pcap` captures (`results/def02/`, `results/def03/`). |
| **CSE-CIC-IDS2018 Multi-Day (DEF-01)** | **[4-DAY VERIFIED]** | 4 real capture days (`16-02-2018`, `21-02-2018`, `28-02-2018`, `01-03-2018`) validated chronologically & cross-day (`results/def01/def01_multiday_summary.csv`). |
| **Cross-Dataset Generalization (DEF-04 / DEF-05 / DEF-06)** | **[VERIFIED WITH LIMITATIONS]** | Capture-disjoint `CIC-IDS2017 <-> CSE-CIC-IDS2018` evaluation with Beta calibration, `UnsupervisedShiftDetector`, and `SafetyOverrideSafe3WD` (`results/def04/`, `results/def05/`, `results/def06/`). |
| **DEF-07 Final Metric & Accounting Audit** | **[VERIFIED]** | Complete 4-state confusion accounting (`BENIGN`, `ATTACK`, `INVESTIGATE`, `OVERFLOW`) and cost decomposition verified across all `results/def06/` tables (`docs/research/audits/DEF07_FINAL_INDEPENDENT_VALIDATION_AND_RELEASE_REPORT.md`). |
| **Automated Test Suite** | **[VERIFIED]** | **`186 passed`** across 29 test modules under `pytest tests -q -W error` (Python 3.11.9). |

### Known Scientific & Operational Limitations
- **Direct Attack Blocking in Cross-Dataset Capacity Runs:** In the DEF-06 cross-dataset capacity experiments (`ExpA: 2017->2018` and `ExpB: 2018->2017` at $p=0.05$), `SafetyOverrideSafe3WD` produced **`attack_count = 0`** (`direct_attack_recall = 0.0`, `false_positive_rate = 0.0`) because target Beta-calibrated risk scores remained below `tau_attack` (`max = 0.6832 < 0.725` in `ExpA`; `max = 0.1203 < 0.65` in `ExpB`). Thus, **direct cross-dataset `ATTACK` blocking was not demonstrated** in those experiments; attack handling relied on `INVESTIGATE` deferral, and excess demand became unresolved `OVERFLOW`.
- **Unseen-Attack Novelty Limitation:** Source-only flow-level novelty detectors (`UnsupervisedShiftDetector` and `SourceOnlyNoveltyDetector`: `global_robust_l2`, `benign_robust_l2`, `isolation_forest`) detect global dataset covariate shift (`2017 <-> 2018`) but **do not isolate unseen DoS/DDoS categories** (`AUROC < 0.03` on held-out `16-02` DoS and `21-02` DDoS in `CSE-CIC-IDS2018`) because held-out attack flows lie inside the benign feature support.
- **What Remains Unverified:** (1) Representation/sequence-level OOD detection for unseen attacks, (2) online target-prevalence estimation under severe `25%–50%` label shift without an oracle prior, and (3) direct end-to-end physical PCAP evaluation of `SafetyOverrideSafe3WD` on `USTC-TFC2016`.

---

## Verified Experimental Highlights (Synthetic Benchmark)

1. **Feature Reconstruction (`experiments/results_journal/reconstruction_quality_benchmark.csv`):**
   At $p = 0.01$ sampling, SDUM achieves a normalized MAE of **0.7111** compared to **6.8524** for naive $1/p$ deterministic rescaling (**9.64x** error reduction).
2. **Mandatory Selective Comparison at $p = 0.01$ (`experiments/results_journal/safe3wd_mandatory_comparison_summary.csv`):**
   - **Oblivious Binary (B1):** Coverage = `1.0000`, Selective Acc = `0.3236`, Cost/Flow = `0.6764`
   - **Selective Without SDUM:** Coverage = `0.9257`, Selective Acc = `0.3472`, Cost/Flow = `0.6154`
   - **SDUM Without Selective:** Coverage = `1.0000`, Selective Acc = `0.7472`, Cost/Flow = `2.5184`
   - **Full FlowGuard (SDUM + SAFE-3WD):** Coverage = `0.1576`, **Selective Acc = `0.9739`**, Direct FNR = `0.0164`, Investigation Rate = **`0.8424`**, **Cost/Flow = `0.1677`** (**4.03x** cost reduction vs. B1).
   > **Operational Reality:** Preserving 97.39% accepted accuracy under 99% packet loss requires deferring **84.24%** of flows to `INVESTIGATE`. In production, this must route to automated secondary telemetry (e.g., targeted PCAP capture or EDR), not manual analyst queues.
   > **Comparison to B3 (Sampling-Augmented Retraining):** When $p_{\text{deploy}} = p_{\text{train}}$ is static and known, B3 can achieve lower cost because it learns the exact static distortion. FlowGuard's advantage is dynamic adaptation under **unseen or shifting sampling rates** without retraining.
3. **Monte Carlo Convergence (`experiments/results_journal/mc_convergence_sweep.csv`):**
   Multi-seed sweep ($M \in \{10, 20, 30, 50, 100, 250, 500, 1000\}$) shows decision agreement vs. $M=1000$ reaches **99.87%** at $M=20$ and **100.00%** at $M \ge 30$ (`cost = 0.1718`, `latency = 674.3 us/flow` in Python).

---

## Installation & Quickstart

### Prerequisites
- Python 3.10 or 3.11

```bash
git clone https://github.com/Shobhit-20-04/FlowGuard.git
cd FlowGuard

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### Running Tests
```bash
pytest tests -v -W error
```

### Unified Command-Line Interface (`argparse`)
```bash
# Inspect all subcommands
python -m flowguard.cli --help

# Prepare synthetic benchmark splits (explicit opt-in)
python -m flowguard.cli data prepare --synthetic --samples 50000 --seed 42

# Validate processed splits and run leakage audit
python -m flowguard.cli data validate
python -m flowguard.cli data audit-leakage --data-dir data/processed -v

# Train, calibrate, evaluate, and benchmark
python -m flowguard.cli train --model lightgbm
python -m flowguard.cli calibrate --sampling-rate 0.10 --policy quantile
python -m flowguard.cli evaluate --sampling-rate 0.10 --subset 1000
python -m flowguard.cli benchmark
```

---

## Documentation

- [System Architecture](docs/ARCHITECTURE.md): Pipeline diagram and module taxonomy.
- [Mathematical Methodology](docs/METHODOLOGY.md): Closed-form derivations, uncertainty definitions, and SAFE-3WD cost model.
- [Reproducibility Guide](docs/REPRODUCIBILITY.md): Step-by-step commands for synthetic benchmarks, journal scripts, and real-data ingestion.
- [DEF-06 Safety-Override & Audit Report](docs/research/audits/DEF06_SAFETY_OVERRIDE_AND_AUDIT_REPORT.md): Two-stage safety override, capacity scenarios, cost sensitivity, and novelty audit.
- [DEF-07 Final Release Validation Report](docs/research/audits/DEF07_FINAL_INDEPENDENT_VALIDATION_AND_RELEASE_REPORT.md): Final independent metric audit, 4-state confusion accounting, and `CONDITIONAL PASS` release freeze.

---

## Project Structure

```text
FlowGuard/
├── flowguard/             # Core Python package
│   ├── cli.py             # Unified argparse CLI (data, train, calibrate, evaluate, reproduce, benchmark, ablation, report)
│   ├── data/              # Feature schema, preprocessor, leakage auditor, synthetic generator, real dataset adapters
│   ├── sampling/          # Feature-space sampling simulator, analytical math, and physical libpcap parser/exporter (`pcap_sampler.py`)
│   ├── uncertainty/       # SDUM Bayesian inversion, Gaussian copula, Monte Carlo propagator, and shift/novelty detectors (`shift_detector.py`)
│   ├── decision/          # SAFE-3WD, Beta/Platt calibrator, DomainShiftAwareSafe3WD (DEF-05), and SafetyOverrideSafe3WD (DEF-06/07)
│   ├── models/            # Base classifiers (LightGBM, XGBoost, RF), lifecycle bundles, diagnostics, baselines (B1-B4, MICE)
│   ├── evaluation/        # Cost-sensitive metrics, selective metrics, calibration stats (ECE, Adaptive ECE, slope/intercept)
│   └── utils/             # Experiment manifest generation
├── experiments/           # Core scripts (00-06), DEF-02..DEF-06 validation runners, and journal suite (experiments/journal/)
├── results/               # Verified experiment outputs (`def01/`–`def06/`, `publication_final/`)
├── tests/                 # 29 test modules (186 unit, integration, and scientific regression tests)
├── configs/               # System configuration (default_config.yaml)
├── docs/                  # Architecture, methodology, and reproducibility documentation
├── requirements.txt       # Core project dependencies
├── pyproject.toml         # Build and packaging configuration
└── README.md              # Project overview
```
