# FlowGuard — Real-World Intrusion Detection Benchmark Report

**Dataset:** `CSE-CIC-IDS2018` (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`, Protocol A temporal splits in `data/processed_real_2018/`)  
**CIC-IDS2017 Status:** **BLOCKED** (`0` raw CSVs present in `data/raw/CIC-IDS2017/`)  
**Sampling Scope:** All sampling conditions use `PacketSamplingSimulator` (**feature-space approximation** on aggregated flow features, NOT raw PCAP packet-sequence sampling).  
**Script:** [run_real_2018_benchmark.py](file:///D:/FlowGuard/experiments/run_real_2018_benchmark.py)  
**Seeds:** `42, 123, 456` (`5,000` calibration flows + `5,000` test flows per seed; identical `train.parquet` `215,218` rows and `69` features across all models).

---

## 1. Fair Experimental Design & Cost Matrix
- **Shared Base Classifier:** `BaseIntrusionClassifier(model_type="lightgbm", n_estimators=150)` fitted on pristine `train.parquet` is shared by **B1 (Oblivious)**, **B2 (1/p Rescaling)**, and **FlowGuard (SDUM + SAFE-3WD)**.
- **B3 (Sampling-Augmented):** Trained on a uniform multi-rate mixture `[1.0, 0.50, 0.20, 0.10, 0.05, 0.02, 0.01]` of `train.parquet`.
- **B4 (Tree Ensemble):** `n_ensemble=5` LightGBM models with variance rejection threshold `0.05`.
- **Operational Cost Matrix:** `C_FN = 10.0`, `C_FP = 1.0`, `C_INV = 0.15`.
- **Secondary Triage Assumption (Strictly Separated):** `TPR_sec = 0.90`, `FPR_sec = 0.02` (scenario assumption, NOT observed FlowGuard detection).

---

## 2. Multi-Seed Baseline Comparison (`BASELINE_COMPARISON.csv`)

Selected conditions (3-seed mean ± std):

| Condition | Rate ($p$) | Method | Acc | F1 | Coverage | Inv Rate | Accepted Acc | Cost / Flow |
|:---|:---:|:---|---:|---:|---:|---:|---:|---:|
| **Bernoulli** | `1.00` | B1 / B2 | `0.9043` | `0.5882` | `1.0000` | `0.0000` | `0.9043` | `0.8955 ± 0.0053` |
| **Bernoulli** | `1.00` | B3 Augmented | `0.9039` | `0.5850` | `1.0000` | `0.0000` | `0.9039` | `0.9013 ± 0.0084` |
| **Bernoulli** | `1.00` | **FlowGuard** | `0.9043` | `0.5882` | `0.1241` | `0.8759` | **`0.9888`** | **`0.1334 ± 0.0006`** |
| **Bernoulli** | `0.10` | B1 Oblivious | `0.8357` | `0.0293` | `1.0000` | `0.0000` | `0.8357` | `1.5569 ± 0.0337` |
| **Bernoulli** | `0.10` | B2 Rescaling | `0.8691` | `0.3153` | `1.0000` | `0.0000` | `0.8691` | `1.2541 ± 0.2473` |
| **Bernoulli** | `0.10` | B3 Augmented | **`0.9037`** | **`0.5836`** | `1.0000` | `0.0000` | `0.9037` | `0.9033 ± 0.0084` |
| **Bernoulli** | `0.10` | **FlowGuard** | `0.9026` | `0.5688` | `0.0930` | `0.9070` | **`0.9813`** | **`0.1439 ± 0.0083`** |
| **Bernoulli** | `0.01` | B1 Oblivious | `0.8331` | `0.0439` | `1.0000` | `0.0000` | `0.8331` | `1.5397 ± 0.0693` |
| **Bernoulli** | `0.01` | B2 Rescaling | `0.8610` | `0.2151` | `1.0000` | `0.0000` | `0.8610` | `1.3504 ± 0.3233` |
| **Bernoulli** | `0.01` | B3 Augmented | **`0.9009`** | **`0.5799`** | `1.0000` | `0.0000` | `0.9009` | `0.8983 ± 0.0057` |
| **Bernoulli** | `0.01` | B4 Ensemble | `0.8253` | `0.0925` | `1.0000` | `0.0000` | `0.8253` | `1.5007 ± 0.0461` |
| **Bernoulli** | `0.01` | **FlowGuard** | `0.8993` | `0.5541` | `0.1267` | `0.8733` | **`0.9601`** | **`0.2064 ± 0.1165`** |
| **Unseen** | `0.005` | B3 Augmented | `0.8847` | **`0.5732`** | `1.0000` | `0.0000` | `0.8847` | `0.8341 ± 0.0508` |
| **Unseen** | `0.005` | **FlowGuard** | **`0.8971`** | `0.5497` | `0.0881` | `0.9119` | **`0.9714`** | **`0.1595 ± 0.0356`** |
| **Periodic M=20** | `0.05` | B3 Augmented | **`0.9039`** | **`0.5858`** | `1.0000` | `0.0000` | `0.9039` | `0.8989 ± 0.0076` |
| **Periodic M=20** | `0.05` | **FlowGuard** | `0.9021` | `0.5710` | `0.0805` | `0.9195` | **`0.9846`** | **`0.1391 ± 0.0016`** |
| **Asymmetric** | `0.10/0.01` | B3 Augmented | **`0.9041`** | **`0.5851`** | `1.0000` | `0.0000` | `0.9041` | `0.9017 ± 0.0089` |
| **Asymmetric** | `0.10/0.01` | **FlowGuard** | `0.9004` | `0.5521` | `0.0645` | `0.9355` | **`0.9649`** | **`0.1450 ± 0.0035`** |
| **Burst (0.15, b=5)** | `0.85` | B3 Augmented | `0.9039` | **`0.5848`** | `1.0000` | `0.0000` | `0.9039` | `0.9019 ± 0.0090` |
| **Burst (0.15, b=5)** | `0.85` | **FlowGuard** | `0.9039` | `0.5803` | `0.0933` | `0.9067` | **`0.9808`** | **`0.1378 ± 0.0004`** |

---

## 3. Honest Research Findings: When B3 Wins vs. When FlowGuard Wins

1. **Where FlowGuard Wins:**
   - **Operational Cost & Accepted Accuracy:** FlowGuard achieves the lowest operational cost across all 11 conditions (`0.1334` to `0.2064` vs. `0.8341` to `0.9033` for B3 and `0.8955` to `1.5699` for B1/B2/B4; at $p=0.01$, Cliff's $\delta = -1.00$ vs. B3 and B1). Accepted accuracy remains `96.01%–98.88%`.
   - **Unseen Extreme Rate ($p = 0.005$) Overall Accuracy:** FlowGuard's mean-risk accuracy (`0.8971`) exceeds B3 (`0.8847`), B1 (`0.8333`), B2 (`0.8621`), and B4 (`0.8318`).
2. **Where FlowGuard Loses / High Deferral Reality:**
   - **Forced Binary F1 & Coverage:** Because `Infilteration` attacks in CSE-CIC-IDS2018 overlap heavily with Benign traffic even at $p=1.00$ (`0.588` F1 ceiling), SAFE-3WD defers **`87.33%–93.55%`** of flows to `INVESTIGATE` (`coverage = 6.45%–12.67%`). Under forced binary classification (`coverage = 1.0`), **B3 outperforms FlowGuard on raw F1** across $p \in [0.005, 0.50]$ (`0.5799` vs `0.5541` at $p=0.01$).
   - **Sparse-Flow Forward Packet Reconstruction (`RECONSTRUCTION_METRICS.csv`):** On real CSE-CIC-IDS2018 (`01-03-2018`), flows are predominantly short (mean `total_fwd_packets ≈ 4.67`). At $p=0.01$, nearly all flows fall into `k_tot <= 2`, causing SDUM's `NegBin(1, 0.01)` session draw (mean `99` packets) to overestimate `total_fwd_packets` (`MAE = 80.33` vs `7.76` for B2), even though SDUM beats B2 on `total_bwd_packets` (`MAE = 4.06` vs `6.64`) and achieves `90.9%` 90% credible interval coverage.

---

## 4. Saved Deliverables (`experiments/results_real_2018/`)
- [BASELINE_COMPARISON.csv](file:///D:/FlowGuard/experiments/results_real_2018/BASELINE_COMPARISON.csv)
- [FLOWGUARD_METRICS.csv](file:///D:/FlowGuard/experiments/results_real_2018/FLOWGUARD_METRICS.csv)
- [RECONSTRUCTION_METRICS.csv](file:///D:/FlowGuard/experiments/results_real_2018/RECONSTRUCTION_METRICS.csv)
- [SELECTIVE_DECISION_METRICS.csv](file:///D:/FlowGuard/experiments/results_real_2018/SELECTIVE_DECISION_METRICS.csv)
- `CONFUSION_MATRICES/confusion_matrices_seed42.csv`
- `BENCHMARK_CONFIGS/benchmark_config.json`
- `RAW_SEED_RESULTS/all_seed_results.csv`, `RAW_SEED_RESULTS/flowguard_seed_results.csv`
