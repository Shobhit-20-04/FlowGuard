# FlowGuard: System Architecture

FlowGuard is an uncertainty-aware network intrusion detection framework designed to operate under severe packet sampling (e.g., 1-in-10 to 1-in-100 sampling rates) and burst packet loss.

```text
                            FlowGuard Pipeline

  Aggregated Flow Records (or Raw PCAP CSVs via RealDatasetPipeline)
          │
          ▼
   [ Feature-Space Sampling Simulator ] ── (Random, Periodic, Burst, Asymmetric)
   Mode 1: drop_unobserved=True  (Export-visible NetFlow/IPFIX)
   Mode 2: drop_unobserved=False (Externally known flow population)
          │
          ▼
  ┌────────────────────────────────────────────────────────┐
  │ 1. Feature Preprocessing & Hygiene (flowguard.data)   │
  │    - Canonical 56-column feature schema                │
  │    - Training-only median/IQR fitting & inf clipping   │
  │    - Chronological & leakage audit verification        │
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 2. SDUM: Sampling Distortion Model (flowguard.uncertainty)│
  │    - Negative Binomial packet count inversion          │
  │    - Empirical Bayes sparse-flow directional mixture   │
  │    - Compound Gamma additive volume reconstruction     │
  │    - Geometric random-sum IAT moment inversion         │
  │    - Spectral-clipped latent Gaussian Copula           │
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 3. Monte Carlo Input-Uncertainty Propagation           │
  │    - M posterior flow draws per sampled record         │
  │    - Fixed base classifier inference (LightGBM/XGB/RF) │
  │    - Input-reconstruction risk profile: mean, var, CI  │
  └───────────────────────────┬────────────────────────────┘
                              │
                              ▼
  ┌────────────────────────────────────────────────────────┐
  │ 4. SAFE-3WD Decision Engine (flowguard.decision)       │
  │    - 3-Way Partition: Accept Benign, Attack, Investigate│
  │    - Cost-sensitive calibration on held-out split      │
  │    - Decoupled secondary-triage cost accounting        │
  └────────────────────────────────────────────────────────┘
```

## Module Taxonomy

- `flowguard.data`: Feature taxonomy schema (`schema.py`), training-only preprocessing (`preprocessor.py`), leakage auditor (`leakage_auditor.py`), synthetic flow generator (`synthetic.py`), and real dataset ingestion adapters (`real_datasets.py` for CIC-IDS2017 & CSE-CIC-IDS2018).
- `flowguard.sampling`: Feature-space approximation of packet sampling (`simulator.py` supporting random, periodic, Gilbert-Elliott burst loss, and asymmetric directional sampling) and analytical moment/validation utilities (`distortion_math.py`).
- `flowguard.uncertainty`: Sampling Distortion and Uncertainty Model (`sdum.py`) and Monte Carlo input-reconstruction risk propagation (`propagator.py`).
- `flowguard.decision`: SAFE-3WD decision engine (`safe_3wd.py`), cost-sensitive threshold calibrator & artifact serialization (`calibrator.py`).
- `flowguard.models`: Base classifiers (`base_classifier.py`), model artifact lifecycle bundles (`lifecycle.py`), fit diagnostics (`diagnostics.py`), and comparative baselines (`baselines.py`: B1 Oblivious, B2 Deterministic Rescaling, B3 Sampling-Augmented, B4 Tree Ensemble, and MICE).
- `flowguard.evaluation`: Cost-sensitive metrics, selective metrics, PR/ROC-AUC, Brier score, and ECE (`metrics.py`).
- `flowguard.utils`: Reproducibility manifests (`manifest.py`).
