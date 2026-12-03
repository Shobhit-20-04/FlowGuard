# FlowGuard: Technical Journal-Suitability Assessment

**Date:** `2026-12-03`  
**Note:** Technical venue-readiness assessment only (no manuscript content).

---

| Candidate Venue | Official Scope Alignment | Technical Evidence Expectations | FlowGuard Readiness & Unmet Gaps |
|---|---|---|---|
| **IEEE Transactions on Network and Service Management (TNSM)** | Strong fit: network monitoring, sFlow/NetFlow telemetry, ML-based network security, operational triage | Real multi-day/cross-dataset flow telemetry, **physical PCAP/packet-level validation**, runtime/scalability analysis for collector pipelines | **Conditional / Needs DEF-02 PCAP + Cross-Dataset:** Strong on telemetry math & operational triage (`INVESTIGATE` routing), but TNSM reviewers routinely expect real PCAP packet-sampling validation (beyond feature-space approximation). |
| **Computers & Security (Elsevier)** | Strong fit: intrusion detection, robustness under adversarial/operational degradation, cost-sensitive security decisions | Multi-dataset IDS evaluation (`CSE-CIC-IDS2018` + `CIC-IDS2017`), class-imbalance / prevalence-shift calibration, honest baseline comparisons (`B1`–`B4`) | **Strong Fit Once CIC-IDS2017 Cross-Dataset Completes:** DEF-01 (4-day 2018 + 2017 cross-dataset) and DEF-05-ECE directly address *Computers & Security* reviewer expectations; PCAP gap must still be disclosed if omitted. |
| **Computer Networks (Elsevier)** | Good fit: traffic measurement, sampling distortion, flow reconstruction, ML-NIDS | Measurement-accurate sampling (Bernoulli, Periodic, Gilbert–Elliott), packet/byte/IAT reconstruction error, reproducible code & ablations | **Conditional / Needs DEF-02 PCAP:** Traffic-measurement focus makes physical PCAP ground-truth comparison highly desirable. |
| **IEEE Access** | Broad fit: engineering systems, reproducible ML-NIDS, applied Bayesian + 3WD pipelines | Sound math, reproducible 10-seed experiments, ablation studies, honest limitations | **Ready Once Cross-Dataset Completes (or Now with Explicit Scope):** Technically meets *IEEE Access* reproducibility and rigor standards once `CIC-IDS2017` / `DEF-02` scope is clearly bounded. |
