# FlowGuard: Important-File Verification Report

**Date:** `2026-12-03`  
**Scope:** Detailed technical audit of core source code, research algorithms, dataset/config files, experiment scripts, and packaging/root files (excluding line-by-line audits of Markdown docs, historical archives, and test fixtures per Section 3.2).

---

## 1. Core Python Package (`flowguard/`)

| File Path | Category | Purpose | Actively Used | Verification Status | Issues / Actions |
|---|---|---|---|---|---|
| `flowguard/__init__.py` | Package Root | Package metadata & exports | Yes | **Verified** | None |
| `flowguard/cli.py` | CLI | Unified `argparse` CLI (`data`, `train`, `calibrate`, `evaluate`, `reproduce`, `benchmark`, `ablation`, `report`) | Yes | **Verified** | Exits `0`; prior pipe exit `1` was PowerShell `Select-Object` pipe closure |
| `flowguard/sampling/distortion_math.py` | Math / Sampling | Binomial moments, Haldane/Uniform NegBin & k=0 Log-Series posteriors, Wald IAT inversion, Gilbert–Elliott Markov chain validation | Yes | **Verified** | None; strict parameter validation (no silent clipping) |
| `flowguard/sampling/simulator.py` | Sampling | Feature-space Bernoulli, Periodic, Asymmetric, and Gilbert–Elliott samplers | Yes | **Verified** | Scope accurately documented as feature-space approximation |
| `flowguard/sampling/pcap_sampler.py` | Physical PCAP | libpcap LE/BE (us/ns) parser, 802.1Q VLAN, IPv4/TCP/UDP validation, explicit counters, timeout-aware bidirectional flow exporter | Yes | **Verified (Code)** | PCAPNG raises `ValueError`; real PCAP evaluation `BLOCKED` locally (`0` files) |
| `flowguard/uncertainty/sdum.py` | Reconstruction | SDUM: Empirical Bayes sparse forward posterior, conditional hurdle L4 byte model, Geometric IAT, Latent Gaussian Copula | Yes | **Verified** | None; `copula_status_` tracks Cholesky vs identity fallback |
| `flowguard/uncertainty/propagator.py` | UQ Propagation | Monte Carlo propagation of $S$ SDUM realizations through fixed $f_\theta$; explicit `classes_` check for 2D `predict_proba()` | Yes | **Verified** | Accurately frames input-reconstruction uncertainty |
| `flowguard/decision/safe_3wd.py` | Decision | SAFE-3WD quantile & moment interval-overlap + variance-gate heuristic (`BENIGN`, `ATTACK`, `INVESTIGATE`) | Yes | **Verified** | Accurately described as heuristic |
| `flowguard/decision/calibrator.py` | Calibration | `CostSensitiveThresholdCalibrator` + `CalibrationArtifact` schema/hash verification | Yes | **Verified** | Strict calibration-split fit; explicit fallback logging |
| `flowguard/decision/prob_calibrator.py` | Calibration | `PrevalenceAwareProbabilityCalibrator` (Platt, Isotonic, Temperature, Bayes prior-odds adjustment) | Yes | **Verified** | Strictly fitted on calibration split |
| `flowguard/models/base_classifier.py` | Classifier | LightGBM / XGBoost / RF wrapper | Yes | **Verified (Fixed in DEF-05-ECE)** | Fixed `predict_proba()` to inspect `classes_` instead of blindly indexing col `1` |
| `flowguard/models/baselines.py` | Baselines | `B1: Oblivious`, `B2: Rescaling (1/p)`, `B3: Sampling-Augmented`, `B4: Tree Ensemble` | Yes | **Verified** | None |
| `flowguard/models/lifecycle.py` | Lifecycle | `ModelArtifactBundle` serialization & schema hash checks | Yes | **Verified** | None |
| `flowguard/models/diagnostics.py` | Diagnostics | Model feature/diagnostic helpers | Yes | **Verified** | None |
| `flowguard/data/schema.py` | Schema | Canonical flow feature schema & label mapping | Yes | **Verified** | None |
| `flowguard/data/loader.py` | Data | Parquet/CSV split loader | Yes | **Verified** | None |
| `flowguard/data/preprocessor.py` | Data | Train-only fitting of medians/clipping bounds, Inf/NaN sanitization | Yes | **Verified** | None |
| `flowguard/data/real_datasets.py` | Data | Exact dataset availability validation, chronological splitting, quarantine logging | Yes | **Verified** | Rejects arbitrary CSVs; enforces expected filenames/columns |
| `flowguard/data/leakage_auditor.py` | Audit | Automated 8-check train/cal/test leakage diagnostic | Yes | **Verified** | None |
| `flowguard/data/synthetic.py` | Data | Multi-modal synthetic flow generator | Yes | **Verified** | None |
| `flowguard/evaluation/metrics.py` | Metrics | DR, FPR, FNR, F1, ROC-AUC, PR-AUC, ECE, Adaptive ECE, Log Loss, Brier, Class-Conditional, Selective Metrics | Yes | **Verified** | None |
| `flowguard/utils/manifest.py` | Provenance | SHA-256 hashing & provenance manifest builder | Yes | **Verified** | None |

---

## 2. Active Scripts, Experiment Runners & Packaging

| File Path | Category | Purpose | Verification Status | Notes |
|---|---|---|---|---|
| `scripts/acquire_datasets.py` | Acquisition | Resumable S3/HTTP download + SHA-256 manifest builder | **Verified** | Used for 4 `CSE-CIC-IDS2018` days |
| `scripts/run_def01_multiday.py` | Experiment | DEF-01 multi-day & cross-dataset runner | **Verified** | Outputs in `results/def01/` |
| `experiments/run_pcap_validation.py` | Experiment | DEF-02 PCAP pipeline runner | **Verified** | Writes honest `BLOCKED` outputs when `0` PCAPs |
| `experiments/run_def05_ece_calibration.py` | Experiment | DEF-05-ECE 5-seed prevalence & prior/conditional shift runner | **Verified** | Outputs in `results/def05_ece/` |
| `experiments/run_final_10seed_replication.py` | Experiment | Unified 10-seed replication (`SeedSequence` streams) | **Verified** | Outputs in `results/publication_final/` |
| `experiments/generate_final_publication_artifacts.py` | Tables/Figures | Deterministic stats (Wilcoxon, Holm-Bonferroni, Cliff's $\delta$, CIs), tables & figures | **Verified** | Outputs in `tables/publication_final/` & `figures/publication_final/` |
| `pyproject.toml` / `requirements.txt` | Packaging | Dependencies & `flowguard` CLI entrypoint | **Verified** | Clean; no unused heavy C++/GPU dependencies |
| `.gitignore` | Git Hygiene | Excludes raw datasets, PCAPs, Parquets, checkpoints, caches, secrets | **Verified (Fixed)** | Anchored `/research/` so `docs/research/audits/*.md` are tracked |
| `README.md` | Root Docs | Project overview, verified results, quickstart | **Verified** | Updated with 4-day DEF-01, DEF-05-ECE, and `164 passed` |

---

## 3. Unused / Root Archive Artifacts Observed
- Root-level `.zip` archives (`.zip`, `docs.zip`, `experiments.zip`, `tests.zip`) are untracked and ignored by `*.zip` in `.gitignore`; retained untouched on disk as user backups.
- No broken imports, no schema mismatches, and no duplicate `flowguard/` package roots exist.
