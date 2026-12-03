# FlowGuard: Final Project Status Report

**Date:** `2026-12-03`  
**Commit:** `6cf8283` (`phase2-research-validation`)

---

## 1. What FlowGuard Does & Implemented Components
FlowGuard is a **Sampling-Aware Network Intrusion Detection System (NIDS)** combining:
1. **SDUM (`flowguard/uncertainty/sdum.py`):** Closed-form Negative Binomial & Empirical Bayes sparse-packet inversion (DEF-04), conditional hurdle L4 payload reconstruction (DEF-05), Wald IAT inversion, and Gaussian copula dependence.
2. **Input-Reconstruction MC Propagation (`flowguard/uncertainty/propagator.py`):** Propagates $M$ Monte Carlo flow realizations through a base classifier with explicit `classes_` column verification (`flowguard/models/base_classifier.py`).
3. **Prevalence-Aware Calibration (`flowguard/decision/prob_calibrator.py`):** Leak-free Platt, Isotonic, Temperature, and Bayes prior-odds adjustment (DEF-05-ECE).
4. **SAFE-3WD Selective Decision Engine (`flowguard/decision/safe_3wd.py`):** Cost-calibrated three-way partitioning (`BENIGN`, `ATTACK`, `INVESTIGATE`).
5. **Physical PCAP Parser & Exporter (`flowguard/sampling/pcap_sampler.py`):** libpcap reader, 802.1Q VLAN, IPv4/TCP/UDP validation, explicit counters, and timeout-aware flow export.

## 2. Experimentally Verified vs Unverified
- **Verified:**
  - 10-seed unified synthetic replication (`results/publication_final/`): `FlowGuard+Platt` cuts operational cost vs `B1`/`B2`/`B4` at `p in {0.01, 0.05, 0.10, 0.20}` (`0.0846–0.2062`).
  - 4-day real `CSE-CIC-IDS2018` chronological & cross-day evaluation (`results/def01/`, `3,041,320` flows across `16-02`, `21-02`, `28-02`, `01-03`): FlowGuard cuts unseen-attack cost to `0.1500–1.2859` vs `5.65–8.73` for `B1`–`B3`.
  - 5-seed DEF-05-ECE prevalence shift calibration (`results/def05_ece/`).
  - 164 automated tests passing under `-W error`.
- **Unverified / Blocked:**
  - Remaining 6 `CSE-CIC-IDS2018` capture days (not downloaded).
  - `CIC-IDS2017` cross-dataset transfer (`0/8` CSVs locally).
  - Real `.pcap`/`.pcapng` packet-level validation (`0` real PCAPs locally; smallest S3 `pcap.zip` = `36.75 GB`).

## 3. Known Limitations & Remaining Tasks
- `B3` (Sampling-Augmented) outperforms FlowGuard on static/seen sampling distributions (`cost = 0.0006–0.0120` synthetic; `0.0873` vs `0.2250` on `21-02-2018` DDoS).
- Preserving `>94%` accepted accuracy at `p=0.01` requires `85%–91%` deferral to `INVESTIGATE` (viable only with automated secondary triage, not manual SOC review).
- Remaining work: manual dataset/PCAP acquisition (if required by target venue), manuscript drafting (`paper/`), and advisor sign-off.
