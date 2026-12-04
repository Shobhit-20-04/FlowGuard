# DEF-03: Independent Scientific Validity Audit & Selective Decision Optimization

**Date:** `2026-12-04`  
**Runner:** [run_def03_scientific_audit.py](file:///d:/FlowGuard/experiments/run_def03_scientific_audit.py)  
**Calibrator Added:** `CapacityConstrainedThresholdCalibrator` in [calibrator.py](file:///d:/FlowGuard/flowguard/decision/calibrator.py)

---

## 1. Metric Lineage & Ground-Truth Validity Audit (Phases 1–2)

- **Lineage Verified:** `Raw .pcap -> read_pcap_packets -> export_bidirectional_flows -> sample_packets -> export_bidirectional_flows -> SDUM (fitted on train only) -> UncertaintyPropagator -> SAFE-3WD -> Metrics`.
- **Critical Ground-Truth Finding (`results/def03/ground_truth_audit/ustc_tfc2016_ground_truth_audit.csv`):**
  - All `USTC-TFC2016` labels in DEF-02 (`label = 1 if "malware" in p.parent.name else 0`) are **capture-level weak supervision** (`independent_flow_labels = False`).
  - Each capture has a distinct IP/protocol signature (`BitTorrent.pcap`: `100%` TCP, `14,207` src IPs; `Tinba.pcap`: `100%` UDP, `3` src IPs; `Miuref.pcap`: `99.81%` TCP, `8` src IPs).
  - **Classification:** DEF-02 detection metrics on `USTC-TFC2016` are **weak-label / exploratory** and **must not** be presented as independently verified flow-level intrusion detection.

---

## 2. Data Leakage & Capture-Disjoint Generalization (Phases 3–4)

From `results/def03/grouped_validation/grouped_summary.csv` (3 Benign × 3 Malware captures):

| Experiment | Rate | `B1` ROC-AUC | `B3` ROC-AUC | `FG` ROC-AUC | `B3` Cost | `FG` Cost |
|---|---:|---:|---:|---:|---:|---:|
| `ExpA_14feat_WithinCapture` (weak-label, shared captures) | `0.01` | 0.8092 | 0.9036 | 0.5125 | 1.1021 | 0.1519 |
| `ExpB_11feat_LeakageCtrl_WithinCapture` (drops `protocol`, `fwd/bwd_header_len`) | `0.01` | 0.5189 | 0.6087 | 0.5063 | 0.8563 | 0.7950 |
| `ExpD_11feat_CaptureDisjoint_LOPO` (9 capture-disjoint pairs) | `0.05` | 0.5627 | 0.4806 | 0.5314 | 0.7532 | 1.3115 |
| `ExpD_11feat_CaptureDisjoint_LOPO` (9 capture-disjoint pairs) | `0.20` | 0.6824 | 0.6158 | 0.6581 | 0.7557 | 0.9174 |

- **Finding:** Removing just 3 capture-fingerprinting columns (`protocol`, `fwd_header_len`, `bwd_header_len`) collapses `B3` ROC-AUC at `p=0.01` from `0.9036` to `0.6087`, and under true capture-disjoint evaluation (`ExpD`, `p=0.05`), `B3` drops to `0.4806`.
- **Statistical Independence (Phase 4):** `5` sampling seeds on the same `6` captures are repeated sampling draws (`N_captures = 6`), not 5 independent network captures.

---

## 3. Selective Decision Operational Optimization (Phase 5)

Implemented `CapacityConstrainedThresholdCalibrator(max_investigation_rate=...)` fitted **strictly on calibration data** (`results/def03/selective_capacity/capacity_constrained_results.csv`, clean synthetic ground truth, 3 seeds):

| Rate | Method | Coverage | Inv Rate | Sel Risk | Cost / Flow | Budget Met? |
|---|---|---:|---:|---:|---:|---|
| `0.01` | `B1: Oblivious` | 1.0000 | 0.0000 | 0.6860 | 0.6860 | Yes |
| `0.01` | `B3: Sampling-Augmented` | 1.0000 | 0.0000 | 0.0007 | 0.0057 | Yes |
| `0.01` | `FlowGuard (Cap<=10%)` | 0.9253 | 0.0747 | 0.2407 | 2.2370 | **Yes** |
| `0.01` | `FlowGuard (Cap<=25%)` | 0.7640 | 0.2360 | 0.2418 | 1.8778 | **Yes** |
| `0.01` | `FlowGuard (Cap<=50%)` | 0.5363 | 0.4637 | 0.1896 | 1.0862 | **Yes** |
| `0.01` | `FlowGuard (Unconstrained)` | 0.1416 | 0.8584 | 0.0524 | **0.2032** | No (`min_cov=0.40` infeasible) |
| `0.05` | `FlowGuard (Cap<=50%)` | 0.5211 | 0.4789 | 0.1512 | **0.3956** | **Yes** (beats `B1/B2/B4` `0.4192`) |

- **Honest Operational Conclusion:** At `p=0.01` (99% packet loss), **no threshold satisfies both `inv_rate <= 25%` and low cost (`< 0.50`)** — forcing low investigation capacity forces risky borderline flows to be accepted, raising FN cost (`1.88–2.24`). At `p=0.05` with `50%` capacity, FlowGuard beats `B1`/`B2`/`B4` (`0.3956` vs `0.4192`).

---

## 4. Reconstruction Uncertainty Failures & Non-Identifiability (Phase 6)

From `results/def03/reconstruction_reliability/reconstruction_by_retained_packets.csv`:
- **Why `flow_iat_mean` fails (`1.59%–2.10%` coverage, `mean_width = 0.0000`):** At `k = 1` surviving packet, **zero inter-arrival intervals exist** (`flow_iat_mean_samp == 0.0`), so `flow_iat_mean` is **mathematically non-identifiable**. Falling back to the training empirical IAT prior `[q05_prior, q95_prior]` when `k <= 1` restores 90% coverage to **`88.43%`** (`p=0.01`), **`87.53%`** (`p=0.05`), and **`85.93%`** (`p=0.20`).
- `total_fwd_packets`: `95.56%–97.82%` coverage at `k=1` (`p=0.01, 0.05`).
- `total_fwd_bytes`: `62.30%–65.08%` at `k=1` and `81.02%–100.00%` at `k=2`.

---

## 5. Artifacts, Figures & Tests

- Figures: [fig1_def03_grouped_vs_within_capture.png](file:///d:/FlowGuard/results/def03/fig1_def03_grouped_vs_within_capture.png), [fig2_def03_cost_capacity_and_risk_coverage.png](file:///d:/FlowGuard/results/def03/fig2_def03_cost_capacity_and_risk_coverage.png)
- New Regression Tests: [test_def03_scientific_validity.py](file:///d:/FlowGuard/tests/test_def03_scientific_validity.py)
