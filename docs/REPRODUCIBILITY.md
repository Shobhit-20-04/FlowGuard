# FlowGuard: Reproducibility & Benchmark Runbook

This guide provides exact instructions for reproducing tests, synthetic benchmarks, journal experiments, and real-dataset ingestion in FlowGuard.

## 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

## 2. Test Suite Verification

Run the complete **186-test** suite (29 test modules) with warnings treated as errors:
```bash
pytest tests -v -W error
```

## 3. Synthetic Benchmark Pipeline Execution

> **Note:** All current benchmark parquet files in `data/processed/` are generated synthetically (`50,000` flows: `32,500` train, `7,500` calibration, `10,000` test).

### Step 1: Prepare Synthetic Partitions & Audit Leakage
```bash
python -m flowguard.cli data prepare --synthetic --samples 50000 --seed 42
python -m flowguard.cli data audit-leakage --data-dir data/processed -v
```

### Step 2: Run Core Experiments (01 to 06)
```bash
python experiments/01_evaluate_oblivious.py
python experiments/02_evaluate_sdum_propagation.py
python experiments/03_calibrate_and_evaluate_safe_3wd.py
python experiments/04_run_comparative_benchmarks.py
python experiments/05_run_ablation_studies.py
python experiments/06_run_corrected_experiments.py
```

### Step 3: Run Journal Experiment Suite (`experiments/journal/`)
```bash
python experiments/journal/run_journal_experiments.py
```
Outputs raw and summary CSVs (including Wilcoxon signed-rank tests, Holm-Bonferroni corrections, and bootstrap confidence intervals) to `experiments/results_journal/`.

## 4. Real-World Dataset & Physical PCAP Validation (DEF-01 through DEF-07)

Real-world validation has been executed across `CSE-CIC-IDS2018` (4 capture days), `CIC-IDS2017` (8 captures), and `USTC-TFC2016` (6 physical `.pcap` captures) with outputs archived in `results/def01/` through `results/def06/` and audited in `docs/research/audits/DEF07_FINAL_INDEPENDENT_VALIDATION_AND_RELEASE_REPORT.md`. Raw CSV and PCAP files under `data/raw/` are excluded from Git.

To re-run real-data ingestion or cross-dataset validation locally:
1. Follow `docs/DATASET_ACQUISITION_INSTRUCTIONS.md` to place labeled CSVs/PCAPs under `data/raw/`.
2. Run `python experiments/run_def02_real_pcap_validation.py`, `python experiments/run_def04_cross_dataset_validation.py`, `python experiments/run_def05_domain_shift_audit.py`, and `python experiments/run_def06_safety_override_audit.py`.
