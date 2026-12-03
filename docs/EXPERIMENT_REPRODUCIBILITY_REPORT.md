# FlowGuard — Experiment Reproducibility Report

**Evidence Index:** [EXPERIMENT_EVIDENCE_INDEX.csv](file:///D:/FlowGuard/data/manifests/EXPERIMENT_EVIDENCE_INDEX.csv)  
**Environment:** Windows 11 AMD64, Python `3.11.9`, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `pyarrow 26.0.1`, `pytest 9.2.0`

---

## 1. Reproducible Execution Commands
| Experiment | Dataset | Config | Command | Status |
|:---|:---|:---|:---|:---|
| **Test Suite** | Unit + Integration + Regressions | `pyproject.toml` | `.venv\Scripts\python -m pytest tests -v -W error` | **VERIFIED** |
| **Raw Audit** | `CSE-CIC-IDS2018` (`01-03-2018`) | `scripts/audit_raw_datasets.py` | `.venv\Scripts\python scripts/audit_raw_datasets.py` | **VERIFIED** |
| **Real Benchmark** | `data/processed_real_2018/` | `benchmark_config.json` | `.venv\Scripts\python experiments/run_real_2018_benchmark.py` | **VERIFIED** |
| **Robustness & Calib** | `data/processed_real_2018/` | `configs/preprocessing_v1.yaml` | `.venv\Scripts\python experiments/run_real_2018_robustness_suite.py` | **VERIFIED** |
| **MC Convergence** | `data/processed_real_2018/` | `configs/default_config.yaml` | `.venv\Scripts\python experiments/run_mc_and_figures_2018.py` | **VERIFIED** |
| **Statistical Audit** | `results_real_2018/` | `stat_tests.py` | `.venv\Scripts\python scripts/run_statistical_audit.py` | **VERIFIED** |
| **Physical PCAP** | `data/raw/*/pcap/` | `configs/pcap_sampling_v1.yaml` | `.venv\Scripts\python experiments/run_pcap_validation.py` | **BLOCKED** |
| **CIC-IDS2017** | `data/raw/CIC-IDS2017/` | `configs/preprocessing_v1.yaml` | Awaiting manual download to `incoming/` | **BLOCKED** |
