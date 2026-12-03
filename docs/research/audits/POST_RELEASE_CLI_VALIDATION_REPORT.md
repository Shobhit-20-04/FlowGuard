# Post-Release CLI Validation Report

**Date:** `2026-12-03`  
**Investigated Issue:** Earlier command `"check data/raw gitignore, imports, and CLI"` exited with code `1`.

---

## 1. Exact Command & Root Cause

- **Original Command:**
  ```powershell
  git status --short -uall data/raw/
  .venv\Scripts\python -c "import flowguard, flowguard.models.base_classifier, flowguard.decision.prob_calibrator, flowguard.sampling.pcap_sampler, flowguard.evaluation.metrics; print('Imports OK')"
  .venv\Scripts\python -m flowguard.cli --help | Select-Object -First 15
  ```
- **Root Cause:** Environment / shell pipeline behavior (`Select-Object -First 15` in PowerShell closes the upstream stdout pipe after 15 lines via `StopUpstreamCommandsException`, causing Python to exit non-zero on broken pipe / pipeline termination). It was **not** a bug in `flowguard.cli`.

---

## 2. Direct Re-Verification (Unpiped)

1. `.venv\Scripts\python -m flowguard.cli --help` -> **`CLI_HELP_EXIT=0`**
2. `.venv\Scripts\python -m flowguard.cli data validate --help` -> **`CLI_DATA_VALIDATE_EXIT=0`**
3. `.venv\Scripts\python -m flowguard.cli data validate --data-dir data/processed --leakage-check` -> **Exit `0`**:
   - `train.parquet`: `32,500` rows, `56` features, `8,125` attacks (`25.0%`), `0` NaNs/Infs `[PASSED]`
   - `calibration.parquet`: `7,500` rows, `56` features, `1,875` attacks (`25.0%`), `0` NaNs/Infs `[PASSED]`
   - `test.parquet`: `10,000` rows, `56` features, `2,500` attacks (`25.0%`), `0` NaNs/Infs `[PASSED]`
   - Leakage diagnostic: `6/8` checks passed (`WARNING` logged in `docs/research/DATA_LEAKAGE_AUDIT.md`).
4. Direct imports (`flowguard`, `base_classifier`, `prob_calibrator`, `pcap_sampler`, `metrics`) -> **`Imports OK` (exit `0`)**.
5. Regression coverage: CLI behavior is already tested in `tests/test_cli.py`; no source defect existed in `flowguard/cli.py`.
