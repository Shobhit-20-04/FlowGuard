# FlowGuard: Post-Release Scope Comparison & Final Action Plan

**Date:** `2026-12-03`

---

## Part 1 — Research Completion Scope Comparison (Requires Advisor Decision)

| Dimension | Scope A: Feature-Space Sampling & 4-Day Validation | Scope B: Extended Packet-Level & Cross-Dataset Validation |
|---|---|---|
| **Included Evidence** | Synthetic 10-seed benchmark, 4-day `CSE-CIC-IDS2018` (`3.04M` flows), cross-day/LODO, DEF-04, DEF-05, DEF-05-ECE, `FINAL_10_SEED` tables & figures | All of Scope A **plus** `CIC-IDS2017` cross-dataset (`8` CSVs) **plus** real `.pcap` packet-level sampling & full-capture ground-truth comparisons |
| **Scientific Contribution** | Complete theoretical + algorithmic contribution (SDUM, SAFE-3WD, prevalence-aware calibration) with multi-day real flow evidence | Adds physical packet-sequence validation (closing feature-space simulator assumption) and cross-benchmark generalization |
| **Evidence Strength** | Strong for feature-space distortion & unseen-attack deferral; **weak** on physical packet-to-flow causality & cross-dataset transfer | Strong across both algorithmic and packet-level systems dimensions |
| **Limitations** | `CIC-IDS2017` (`0/8`) and real `.pcap` (`0` files) remain unvalidated; must be disclosed in Threats to Validity | Resolves DEF-01 and DEF-02 blockers |
| **Data & Storage Required** | **0 GB additional** (already local) | `~1 GB` (`CIC-IDS2017` CSVs) + `36.75 GB` compressed (`~80–120 GB` extracted for 1 `CSE-CIC-IDS2018` PCAP archive) |
| **Reproducibility** | Immediately reproducible via committed commit | Reproducible once manual downloads are placed in `data/raw/` |
| **M.Tech Dissertation Suitability** | **Suitable** (with advisor approval & explicit scope boundaries) | **Stronger** (eliminates major external-validity questions) |
| **Journal Submission Suitability** | **Conference-ready / Conditional for Journal** (major revision risk if reviewers demand PCAPs or 2nd dataset) | **Target standard for peer-reviewed security journals** (e.g., IEEE TIFS / Computers & Security) |

---

## Part 2 — Prioritized Final Action Plan

| Priority | Task | Exact Action | Required Input / Dependency | Exact Script / File | Expected Output | Acceptance Criteria | Executor |
|---|---|---|---|---|---|---|---|
| **P0** | **Sync Audit Docs to GitHub** | Refine `.gitignore` to track `docs/research/audits/*.md` and push clean commit | None | `.gitignore`, `docs/research/audits/*.md` | Remote commit on `phase2-research-validation` | All audit reports visible on GitHub; `pytest` passes | **Antigravity (Phase 8)** |
| **P1** | **Advisor Scope Decision** | Review Scope A vs Scope B with M.Tech advisor | Advisor meeting | `FINAL_PUBLICATION_READINESS_STATUS.md`, `POST_RELEASE_FINAL_ACTION_PLAN.md` | Signed-off scope decision | Advisor approves Scope A or requests Scope B | **User + Advisor** |
| **P1** | **CIC-IDS2017 Download & Cross-Dataset Run** *(Scope B)* | Download `MachineLearningCVE.zip` from UNB, extract CSVs to `data/raw/CIC-IDS2017/incoming/`, run script | Manual UNB portal download (`~1 GB`) | `scripts/run_def01_multiday.py` | Populated `results/def01/def01_cross_dataset_status.csv` | Non-empty `2018 -> 2017` & `2017 -> 2018` metrics | **User Download** -> Antigravity Run |
| **P1** | **Real PCAP Download & DEF-02 Run** *(Scope B)* | Download `Friday-16-02-2018/pcap.zip` (`36.75 GB`) from S3, extract `.pcap` to `data/raw/CSE-CIC-IDS2018/pcap/`, run script | `36.75 GB` download + `~100 GB` disk | `experiments/run_pcap_validation.py` | Non-empty `results/def02/FLOW_MATCHING_AUDIT.csv` & `FLOW_RECONSTRUCTION_METRICS.csv` | Real packet-level vs full-capture ground-truth metrics | **User Download** -> Antigravity Run |
| **P1** | **Draft Full Manuscript in `paper/`** | Write complete 25-section paper using `MANUSCRIPT_COMPLETION_CHECKLIST.md`, `tables/publication_final/`, `figures/publication_final/` | Scope decision + writing | `paper/` | Complete `.tex` / `.docx` manuscript | All 25 sections populated with verified numbers only | **User (Manual)** |
| **P2** | **Remaining 6 CSE-CIC-IDS2018 Days** | Download remaining 6 CSVs (`~5.5 GB`) from S3 and rerun `run_def01_multiday.py` | `~5.5 GB` S3 download | `scripts/acquire_datasets.py`, `scripts/run_def01_multiday.py` | 10-day `def01_multiday_summary.csv` | All 10 days SHA-256 verified & evaluated | **User Download** -> Antigravity Run |
| **P3** | **Vectorized / C++ SDUM Speedup** | Optimize Monte Carlo sampling loop for inline/near-real-time throughput | None | `flowguard/uncertainty/sdum.py` | Faster `table5_runtime_and_throughput.csv` | Latency reduced below `100 us/flow` | Antigravity / Future |
