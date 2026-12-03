# FlowGuard: Main (`master`) Branch Merge & Verification Report

**Date:** `2026-12-03`  
**Repository Root:** `D:\FlowGuard`  
**Remote:** `https://github.com/Shobhit-20-04/FlowGuard.git`

---

## 1. Branch Topology & Pre-Merge State

- **Default GitHub Branch:** `master` (`origin/HEAD -> origin/master`; no `main` branch existed on remote).
- **Pre-Merge `master` Commit:** `862d659` (`fix(cli): support target_label in data validate and ignore shareable folder`)
- **Pre-Merge Backup Tag:** `pre-merge-master-862d659`
- **Working Branch (Preserved):** `phase2-research-validation` at `c3c86b5` (`feat(cross-dataset): acquire CIC-IDS2017, run 2018<->2017 & 10-component ablations`)
- **Merge Base:** `862d659` (zero divergence between `master` and `phase2-research-validation`).

---

## 2. Source-Level Verification & Merge Checks

1. **Important-File Diff (`master..phase2-research-validation`):**
   - Verified 23 core modules under `flowguard/` (`+3,363 / -340` lines), `scripts/`, `experiments/`, `configs/`, `data/manifests/`, `results/`, `tables/`, `figures/`, and `tests/`.
   - Post-merge `git diff --stat phase2-research-validation..master` returned **empty** (100% file parity).
2. **Test Suite on `master`:**
   - `.venv\Scripts\python -m pytest tests -q -W error` -> **`164 passed in 56.39s`** (`0` failures, `0` warnings).
3. **CLI & Imports on `master`:**
   - `flowguard`, `base_classifier`, `prob_calibrator`, `pcap_sampler` -> `Master Imports OK`.
   - `.venv\Scripts\python -m flowguard.cli --help` -> `Master CLI Exit: 0`.
4. **Historical Branch Preservation:**
   - `phase2-research-validation` (`c3c86b5`) was **not deleted** and remains intact locally and on `origin`.
5. **Excluded Artifacts:**
   - Raw datasets (`data/raw/*/flow_csv/*`: 4 `CSE-CIC-IDS2018` + 8 `CIC-IDS2017` CSVs), processed `.parquet` splits, `.joblib` binaries, `.venv/`, `.pytest_cache/`, `__pycache__/`, and root backup `.zip` archives remain excluded by `.gitignore`.
