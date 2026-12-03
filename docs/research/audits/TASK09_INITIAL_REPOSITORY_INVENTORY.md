# FlowGuard — Task 9: Initial Repository Inventory (Phases 1 & 2)

**Date:** `2026-12-03`  
**Git Root:** `D:\FlowGuard` (`phase2-research-validation` @ `028edaef348d070d262cc3051b4e4997eb71511f`)  
**Nested `.git` Repositories:** `0` (`[]`)  
**Empty Directories:** `0` (`[]`)

---

## 1. Phase 2 Investigation: Outer `FlowGuard/` vs Inner `flowguard/`
- **Finding:** **Case A** — Outer `D:\FlowGuard` is the Git repository root (`pyproject.toml`, `README.md`, `tests/`, `experiments/`, `docs/`), and inner `D:\FlowGuard\flowguard\` is the **single canonical Python package** (`[tool.setuptools.packages.find] where = ["."], include = ["flowguard*"]`, `[project.scripts] flowguard = "flowguard.cli:main"`).
- **No Duplication:** There is no second copy of the package and no nested `.git` directory. Deleting `flowguard/` would destroy the entire library.
- **Minor Version Drift:** `pyproject.toml` declares `version = "0.2.0"` while `flowguard/__init__.py` declares `__version__ = "0.1.0"`.

---

## 2. Directory Inventory (Excluding `.git/` and `.venv/`)

| Directory | Total Files | Size (MB) | Tracked | Untracked | `__pycache__` / `.pyc` | Role |
|---|---:|---:|---:|---:|---:|---|
| `(root)` | 5 | 0.01 | 5 | 0 | 0 | `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `.gitignore` |
| `.pytest_cache` | 5 | 0.01 | 0 | 5 | 0 | Pytest cache (regenerable) |
| `artifacts` | 6 | 2.66 | 0 | 6 | 0 | Trained model binaries (`*.joblib`) |
| `configs` | 3 | 0.01 | 1 | 2 | 0 | `default_config.yaml`, `pcap_sampling_v1.yaml`, `preprocessing_v1.yaml` |
| `data` | 31 | 153.64 | 0 | 31 | 0 | `raw/` (102.85 MB), `processed*/` (48.03 MB), `manifests/` |
| `docs` | 184 | 2.14 | 3 | 181 | 0 | Architecture, methodology, audits, figures, historical reports |
| `experiments` | 121 | 7.26 | 19 | 102 | 2 | Core scripts, journal suite, `results*/` CSVs |
| `flowguard` | 56 | 0.69 | 27 | 29 | 28 | Canonical Python package (28 `.py` + 28 `.pyc`) |
| `paper` | 85 | 189.22 | 0 | 85 | 0 | External reference PDFs (`paper/pdfs/`) |
| `reports` | 15 | 2.29 | 0 | 15 | 0 | Generated HTML/MD summary reports |
| `scripts` | 10 | 0.12 | 0 | 10 | 2 | Acquisition, raw audit, DEF-04/05, Task 7 revalidation |
| `shareable` | 9 | 0.09 | 0 | 9 | 0 | Shareable summary artifacts |
| `tests` | 50 | 0.73 | 14 | 36 | 25 | 25 test modules + 25 `.pyc` cache files |
