# FlowGuard: Manuscript Completion Checklist

**Date:** `2026-12-03`  
**Inspected Directory:** `D:\FlowGuard\paper\`

## Summary Finding
`paper/` currently contains **only reference PDFs (`paper/pdfs/*.pdf`) and literature tracking metadata (`paper/metadata/{download_summary.md, paper_tracking.csv, paper_tracking.xlsx}`)**. **No manuscript draft file (`.tex`, `.docx`, or `.md` paper)** exists in `paper/` yet. Outlines exist in `docs/research/MANUSCRIPT_OUTLINE.md` and `docs/research/publication_package/MANUSCRIPT_OUTLINE.md`, and technical drafts exist in `docs/METHODOLOGY.md` and `docs/ARCHITECTURE.md`, but they have not been assembled into a submission-ready manuscript.

| # | Section | Status in `paper/` | Supporting Evidence Available in Repo | Missing Content / Action Required |
|---:|---|---|---|---|
| 1 | **Title** | **Missing in `paper/`** | Drafted in `README.md` & `MANUSCRIPT_OUTLINE.md` | Finalize journal title in `paper/` |
| 2 | **Abstract** | **Missing in `paper/`** | `FINAL_RESEARCH_RESULTS_V2.md`, `FINAL_10_SEED_REPLICATION_REPORT.md` | Write 200–250 word abstract using verified 10-seed & 4-day numbers |
| 3 | **Keywords** | **Missing in `paper/`** | Domain keywords in `README.md` | Add 5–6 IEEE/journal keywords |
| 4 | **Introduction** | **Missing in `paper/`** | `README.md`, `MANUSCRIPT_OUTLINE.md` | Draft problem motivation, packet sampling distortion, contributions |
| 5 | **Problem Statement** | **Missing in `paper/`** | `docs/METHODOLOGY.md` | Formalize sampled-flow IDS degradation & operational risk objective |
| 6 | **Research Gap** | **Missing in `paper/`** | `docs/research/publication_audit/04_NOVELTY_MATRIX.md` | Synthesize gap between deterministic rescaling (B2), retraining (B3), and uncertainty-aware abstention |
| 7 | **Research Objectives** | **Missing in `paper/`** | `MANUSCRIPT_OUTLINE.md` | Enumerate 4–5 formal research objectives/RQs |
| 8 | **Related Work** | **Missing in `paper/`** (PDFs collected) | `paper/pdfs/*.pdf`, `paper/metadata/paper_tracking.csv` | Write structured literature review citing collected PDFs |
| 9 | **Mathematical Methodology** | **Missing in `paper/`** | `docs/METHODOLOGY.md`, `flowguard/sampling/distortion_math.py` | Port verified equations (Haldane/Uniform NegBin, Wald IAT, copula) |
| 10 | **SDUM Formulation** | **Missing in `paper/`** | `DEF04_CORRECTION_REPORT.md`, `DEF05_FORWARD_BYTE_CALIBRATION_REPORT.md` | Include Empirical Bayes sparse-packet & conditional hurdle byte models |
| 11 | **SAFE-3WD Formulation** | **Missing in `paper/`** | `flowguard/decision/safe_3wd.py`, `calibrator.py`, `prob_calibrator.py` | Include quantile/moment interval rules, cost objective, and Platt/prior-shift calibration |
| 12 | **Experimental Setup** | **Missing in `paper/`** | `configs/experiments/`, `experiments/run_final_10seed_replication.py` | Document hardware, Python 3.11.9, LightGBM, 10 seeds, `SeedSequence` |
| 13 | **Datasets & Preprocessing** | **Missing in `paper/`** | `DATASET_PROVENANCE_MANIFEST.csv`, `DEF01_MULTI_DAY_CROSS_DATASET_REPORT.md` | Document synthetic 50k splits + 4-day `CSE-CIC-IDS2018` (`3,041,320` flows) + chronological splits |
| 14 | **Sampling Mechanisms** | **Missing in `paper/`** | `flowguard/sampling/simulator.py`, `pcap_sampler.py` | Document Bernoulli, Periodic, Asymmetric, Gilbert–Elliott + feature-space scope |
| 15 | **Baselines** | **Missing in `paper/`** | `flowguard/models/baselines.py` | Describe `B1`–`B4` fairly |
| 16 | **Evaluation Metrics** | **Missing in `paper/`** | `flowguard/evaluation/metrics.py` | Define MAE/RMSE, F1, PR-AUC, ECE-15, Adaptive ECE-15, Log Loss, Selective Risk, Operational Cost |
| 17 | **Results** | **Missing in `paper/`** | `tables/publication_final/*.md`, `figures/publication_final/*.png`, `results/def01/`, `results/def05_ece/` | Embed Tables 1–5, Figures 1–3, DEF-01 4-day & DEF-05-ECE results |
| 18 | **Statistical Analysis** | **Missing in `paper/`** | `tables/publication_final/table4_paired_statistical_tests.csv` | Report seed-matched Wilcoxon, Holm-Bonferroni, Cliff's $\delta$, Cohen's $d$, 95% CIs |
| 19 | **Ablation Studies** | **Missing in `paper/`** | `experiments/results_journal/exp5_ablations_summary.csv`, `mc_convergence_sweep.csv` | Port SDUM-only vs SAFE-3WD-only vs Full FlowGuard + $M$ convergence |
| 20 | **Discussion** | **Missing in `paper/`** | `FINAL_10_SEED_REPLICATION_REPORT.md` | Discuss `B3` wins on static/seen distributions vs FlowGuard wins on unseen attacks/rates & deferral cost |
| 21 | **Limitations** | **Missing in `paper/`** | `DEF01`, `DEF02`, `DEF05_ECE` reports | Explicitly state `CIC-IDS2017` `0/8` & real PCAP `0` files, feature-space simulator scope, high `INVESTIGATE` rate |
| 22 | **Threats to Validity** | **Missing in `paper/`** | `FINAL_EXTERNAL_PUBLICATION_READINESS_AUDIT.md` | Internal, external, construct, and conclusion validity threats |
| 23 | **Conclusion** | **Missing in `paper/`** | `FINAL_PROJECT_STATUS_REPORT.md` | Summarize validated contributions & future PCAP/2017 validation |
| 24 | **References** | **Missing in `paper/`** | `paper/metadata/paper_tracking.csv` | Generate BibTeX `.bib` from verified citations only |
| 25 | **Reproducibility Statement** | **Missing in `paper/`** | `docs/REPRODUCIBILITY.md`, `EXPERIMENT_PROVENANCE_INDEX.csv` | Cite GitHub repo, commit hash, seeds, and exact commands |
