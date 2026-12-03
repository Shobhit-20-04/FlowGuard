# FlowGuard: Final Reproducibility Checklist

| Check Item | Status | Verification Command / Artifact | Notes |
|---|---|---|---|
| **1. Python Environment & Dependencies** | **PASS** | `.venv\Scripts\python --version` | Python 3.11.9 |
| **2. Automated Test Suite (`tests/`)** | **163 PASS / 1 FAIL** | `.venv\Scripts\python -m pytest tests -q -W error` | 1 failure in `tests/test_task04_acquisition_and_provenance.py::test_existing_file_reports_local_hash_and_preserves_download_date` due to newly acquired `CSE-CIC-IDS2018` CSV sorting before `Thursday-01-03-2018`. |
| **3. Critical Audit Tests** | **73 PASS / 1 FAIL** | `.venv\Scripts\python -m pytest tests/test_distortion_math_audit.py tests/test_def04_sparse_forward_posterior.py tests/test_def05_forward_byte_calibration.py tests/test_def05_ece_calibration.py tests/test_pcap_sampler.py tests/test_task02_propagator_and_decision.py tests/test_task03_data_pipeline_audit.py tests/test_task04_acquisition_and_provenance.py tests/test_task05_statistical_audit.py -q -W error` | Same single Task 04 manifest ordering test failure. |
| **4. 10-Seed Replication Script** | **PASS** | `.venv\Scripts\python experiments/run_final_10seed_replication.py` | Deterministic `SeedSequence` streams across 10 seeds `[101..1010]`. |
| **5. Publication Table & Figure Regeneration** | **PASS** | `.venv\Scripts\python experiments/generate_final_publication_artifacts.py` | Deterministically regenerates `tables/publication_final/*` & `figures/publication_final/*`. |
| **6. DEF-05-ECE Prevalence Calibration** | **PASS** | `.venv\Scripts\python experiments/run_def05_ece_calibration.py` | Zero test leakage; outputs in `results/def05_ece/` & `figures/def05_ece/`. |
| **7. DEF-01 Multi-Day CSE-CIC-IDS2018** | **PASS (4 Days)** | `.venv\Scripts\python scripts/run_def01_multiday.py` | `CIC-IDS2017` cross-dataset `BLOCKED` (`0/8` CSVs). |
| **8. DEF-02 Physical PCAP Validation** | **BLOCKED** | `.venv\Scripts\python experiments/run_pcap_validation.py` | Writes honest `BLOCKED` manifests (`0` real PCAPs locally). |
| **9. Git Working Tree Clean & Committed** | **FAIL (Uncommitted)** | `git status -s` | Tasks 11–14 changes are uncommitted relative to `b743640`; commit before submission. |
