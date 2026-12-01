# FlowGuard: Uncertainty-Aware Network Intrusion Detection Under Packet Sampling Distortion

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-SAFE--3WD-success.svg)](docs/ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/Tests-84%20Passed-brightgreen.svg)](tests/)
[![CLI](https://img.shields.io/badge/CLI-flowguard-blue.svg)](flowguard/cli.py)

**FlowGuard** is an open-source, reproducible research framework for **Sampling-Aware Network Intrusion Detection Systems (NIDS)** under packet decimation (e.g., 1-in-10 to 1-in-100 sampling rates) and burst packet loss.

Conventional ML-NIDS models suffer severe performance degradation when deployed on sampled network flows: feature distortion corrupts volume, timing, and directional symmetry, causing high false-positive rates or missed attacks. FlowGuard addresses this by combining **Sampling Distortion and Uncertainty Modeling (SDUM)** with a cost-sensitive **Three-Way Decision Policy (SAFE-3WD)**.

---

## Key Contributions & Scientific Scope

- **Closed-Form Bayesian Packet-Count Inversion:** Inverts unobserved packet counts under scale-invariant Haldane ($\pi(N) \propto 1/N$) and uniform ($\pi(N) \propto 1$) priors via Negative Binomial posteriors (`flowguard/uncertainty/sdum.py`).
- **Sparse-Flow Directional Mixture:** Models zero-backward-packet observations ($k_{\text{bwd}} = 0$) via an Empirical Bayes mixture over unidirectional traffic priors and two-way posterior PMFs.
- **Compound Gamma Volume Reconstruction:** Reconstructs unobserved additive byte volumes while strictly excluding non-additive header/negotiation fields (such as TCP initial window sizes `init_win_bytes_fwd/bwd`).
- **Geometric Random-Sum IAT Inversion & Gaussian Copula:** Recovers inter-arrival time moments via Wald's identity and preserves rank dependence via a spectral-clipped latent Gaussian copula.
- **Input-Reconstruction Uncertainty Propagation:** Evaluates $M$ Monte Carlo flow realizations through a fixed base classifier $f_\theta$ to quantify **sampling-induced input reconstruction uncertainty** (distinct from model parameter/epistemic uncertainty).
- **SAFE-3WD Cost-Sensitive Selective Decisions:** Partitions flows into **Accept Benign**, **Immediate Attack**, and **Investigate**, deferring ambiguous decimated flows to secondary inspection.

---

## Validation Status & Honest Scope

| Validation Dimension | Status | Details |
|:---|:---|:---|
| **Synthetic Benchmark Validation** | **[VERIFIED]** | 50,000 multi-modal synthetic flows (`data/processed/`): 32,500 train, 7,500 calibration, 10,000 test (`target_label`). |
| **Sampling Simulation Scope** | **[VERIFIED]** | `PacketSamplingSimulator` is a **feature-space approximation** on aggregated flow records (supports Mode 1 `drop_unobserved=True` export-visible flows and Mode 2 `drop_unobserved=False` known population). Not raw PCAP packet-sequence sampling. |
| **Real Dataset Validation (CIC-IDS2017 / CSE-CIC-IDS2018)** | **[BLOCKED]** | Ingestion adapters exist and pass unit tests (`flowguard/data/real_datasets.py`), but `data/raw/` is empty. Real-world PCAP experiments are not yet executed. |
| **Automated Test Suite** | **[VERIFIED]** | **84 passed in 20.76s** under `pytest tests -v -W error` (Python 3.11.9). |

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

---

## Project Structure

```text
FlowGuard/
├── flowguard/             # Core Python package
│   ├── cli.py             # Unified argparse CLI (data, train, calibrate, evaluate, reproduce, benchmark, ablation, report)
│   ├── data/              # Feature schema, preprocessor, leakage auditor, synthetic generator, real dataset adapters
│   ├── sampling/          # Feature-space sampling & Gilbert-Elliott burst loss simulator + rate validation
│   ├── uncertainty/       # SDUM Bayesian inversion, Gaussian copula, and Monte Carlo risk propagator
│   ├── decision/          # SAFE-3WD 3-way decision engine & cost-sensitive threshold calibrator
│   ├── models/            # Base classifiers (LightGBM, XGBoost, RF), lifecycle bundles, diagnostics, baselines (B1-B4, MICE)
│   ├── evaluation/        # Cost-sensitive metrics, selective metrics, calibration stats
│   └── utils/             # Experiment manifest generation
├── experiments/           # Core scripts (00-06) and journal suite (experiments/journal/)
├── tests/                 # 14 test modules (84 unit, integration, and scientific regression tests)
├── configs/               # System configuration (default_config.yaml)
├── docs/                  # Architecture, methodology, and reproducibility documentation
├── requirements.txt       # Core project dependencies
├── pyproject.toml         # Build and packaging configuration
└── README.md              # Project overview
```
