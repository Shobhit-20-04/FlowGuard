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

Run the complete **84-test** suite with warnings treated as errors:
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

## 4. Real-World Dataset Validation (Currently BLOCKED)

`data/raw/` is currently empty, so CIC-IDS2017 and CSE-CIC-IDS2018 experiments have **not** been executed. To run real-data validation:
1. Download the official labeled CSVs from UNB (`https://www.unb.ca/cic/datasets/ids-2017.html` or `ids-2018.html`) into `data/raw/`.
2. Run `RealDatasetPipeline` via `python -m flowguard.cli data prepare --input-dir data/raw --output-dir data/processed_real`.
3. Re-run `experiments/journal/run_journal_experiments.py` pointing to `data/processed_real`.
