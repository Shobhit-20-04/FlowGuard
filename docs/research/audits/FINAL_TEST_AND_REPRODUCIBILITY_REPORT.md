# FlowGuard: Final Test & Reproducibility Report

**Date:** `2026-12-03`  
**Environment:** Windows, Python `3.11.9` (`.venv\Scripts\python.exe`)

---

## 1. Automated Test Suite

- **Command:** `.venv\Scripts\python -m pytest tests -q -W error`
- **Result:** **`164 passed in 22.12s`** (`0` failures, `0` skipped, `0` warnings under `-W error`).
- **Defect Resolved During Phase 5:** Fixed `tests/test_task04_acquisition_and_provenance.py::test_existing_file_reports_local_hash_and_preserves_download_date` (line 75–76) to look up `Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv` by `original_archive_name` instead of assuming `cse_rows[0]` was the only local `CSE-CIC-IDS2018` file.

---

## 2. Packaging, Imports & CLI Verification

- **Module Imports:** `flowguard`, `flowguard.models.base_classifier`, `flowguard.decision.prob_calibrator`, `flowguard.sampling.pcap_sampler`, `flowguard.evaluation.metrics` — **PASS**.
- **CLI Entrypoint:** `.venv\Scripts\python -m flowguard.cli --help` — **PASS** (`data`, `train`, `calibrate`, `evaluate`, `reproduce`, `benchmark`, `ablation`, `report`).

---

## 3. Experiment & Publication Reproducibility Checks

| Pipeline | Command | Status | Output Location |
|---|---|---|---|
| **DEF-01 Multi-Day (`CSE-CIC-IDS2018`, 4 days)** | `.venv\Scripts\python scripts/run_def01_multiday.py` | **PASS** (CIC-IDS2017 `BLOCKED`) | `results/def01/` |
| **DEF-02 PCAP Validation** | `.venv\Scripts\python experiments/run_pcap_validation.py` | **BLOCKED** (`0` real PCAPs; fixture verified) | `results/def02/`, `data/manifests/PCAP_EXPERIMENT_MANIFEST.csv` |
| **DEF-05-ECE Calibration** | `.venv\Scripts\python experiments/run_def05_ece_calibration.py` | **PASS** (5 seeds) | `results/def05_ece/`, `figures/def05_ece/` |
| **Final 10-Seed Replication** | `.venv\Scripts\python experiments/run_final_10seed_replication.py` | **PASS** (10 seeds `[101..1010]`) | `results/publication_final/` |
| **Publication Tables & Figures** | `.venv\Scripts\python experiments/generate_final_publication_artifacts.py` | **PASS** (deterministically regenerated) | `tables/publication_final/`, `figures/publication_final/` |
