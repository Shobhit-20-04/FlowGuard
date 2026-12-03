# FlowGuard — Sampling Robustness & Distribution Shift Report

**Dataset:** `CSE-CIC-IDS2018` (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`, Protocol A temporal splits in `data/processed_real_2018/`)  
**Sampling Simulator:** `PacketSamplingSimulator` (feature-space approximation)  
**Source Data:** [BASELINE_COMPARISON.csv](file:///D:/FlowGuard/experiments/results_real_2018/BASELINE_COMPARISON.csv), [robustness_shift_eval.csv](file:///D:/FlowGuard/experiments/results_real_2018/robustness_shift_eval.csv)

---

## 1. Sampling Mechanism Robustness (3-Seed Mean)
FlowGuard (`SDUM M=30 + SAFE-3WD`) was evaluated across Bernoulli (`1.00..0.01`), unseen extreme Bernoulli (`0.005`), Periodic (`M=20`), Asymmetric (`0.10/0.01`), and Gilbert–Elliott Burst Loss (`loss=0.15, b=5`):
- **Operational Cost Stability:** Cost remains bounded between `0.1334` ($p=1.00$) and `0.2064` ($p=0.01$), compared to `0.8955–1.5699` for B1/B2/B4 and `0.8341–0.9033` for B3.
- **Accepted Accuracy:** Remains `96.01%–98.88%` across all 11 sampling conditions.
- **Limitation:** Maintaining `>96%` accepted accuracy under severe distortion requires deferring `87.33%–93.55%` of flows to `INVESTIGATE`.

## 2. Distribution Shift Evaluation (`robustness_shift_eval.csv`, $p=0.05$)
| Shift Axis | Slice | $N$ | Attack Rate | Coverage | Selective Acc | Direct FNR | Cost / Flow |
|:---|:---|---:|---:|---:|---:|---:|---:|
| **Temporal Window** | Calibration (Middle) | 5,000 | `56.94%` | `0.0526` | `0.6996` | `0.0267` | `0.2947` |
| **Temporal Window** | Test (Latest) | 5,000 | `16.20%` | `0.0816` | `0.9706` | `0.0136` | `0.1600` |
| **Protocol Slice** | TCP (`proto=6`) | 3,406 | `18.41%` | `0.1069` | `0.9753` | `0.0128` | `0.1578` |
| **Protocol Slice** | UDP (`proto=17`) | 1,462 | `11.97%` | `0.0130` | `0.9474` | `0.0057` | `0.1549` |
| **Protocol Slice** | Other (`proto=0`) | 132 | `6.06%` | `0.0455` | `1.0000` | `0.0000` | `0.1432` |

- **Temporal & Class-Balance Shift:** The attack rate shifts sharply from `56.94%` (Calibration) to `16.20%` (Test) within the single-day capture.
- **Cross-Dataset & Multi-Family Attack Shift:** **BLOCKED** for CIC-IDS2017 (0 raw CSVs local); `01-03-2018` contains a single attack family (`Infilteration`).
