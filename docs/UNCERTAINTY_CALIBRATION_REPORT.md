# FlowGuard — Uncertainty Quantification & Calibration Report

**Dataset:** `CSE-CIC-IDS2018` (`01-03-2018`, Protocol A Test, `n=5,000`, Seed `42`)  
**Source Data:** [uncertainty_calibration_summary.csv](file:///D:/FlowGuard/experiments/results_real_2018/uncertainty_calibration_summary.csv), [calibration_reliability_bins.csv](file:///D:/FlowGuard/experiments/results_real_2018/calibration_reliability_bins.csv)  
**Figure:** `experiments/results_real_2018/figures/fig1_reliability_calibration.png`

---

## 1. Explicit Uncertainty Decomposition
- **Input-Reconstruction Uncertainty (FlowGuard SDUM + Fixed LightGBM $f_\theta$):** `fg_mean_input_std` and `fg_mean_ci90_width` measure variance over $M=30$ reconstructed feature realizations passed through a fixed classifier. This is **not** model epistemic uncertainty.
- **Model Epistemic Uncertainty (B4 Tree Ensemble):** `b4_mean_epistemic_std` measures parameter/seed variance across 5 LightGBM models.

## 2. Calibration Metrics (15 Equal-Width Bins)
| Sampling Rate $p$ | FG ECE (15-bin) | FG Brier | FG Input Std | FG 90% CI Width | B4 ECE (15-bin) | B4 Brier | B4 Epistemic Std | Spearman(InputStd, Err) |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00` | `0.1212` | `0.0956` | `0.0000` | `0.0000` | `0.1241` | `0.0966` | `0.0038` | `0.0225` |
| `0.10` | `0.1622` | `0.1108` | `0.0390` | `0.1076` | `0.1194` | `0.1457` | `0.0212` | `0.0780` |
| `0.05` | `0.1625` | `0.1114` | `0.0500` | `0.1447` | `0.1149` | `0.1436` | `0.0203` | `0.0833` |
| `0.01` | `0.1384` | `0.1057` | `0.0657` | `0.1854` | `0.1149` | `0.1373` | `0.0162` | `0.0369` |

- **Key Finding:** FlowGuard's input-reconstruction uncertainty (`0.0000 -> 0.0657`) and 90% CI width (`0.0000 -> 0.1854`) widen monotonically as sampling intensifies, and FlowGuard achieves lower Brier score than B4 across all sampled rates (`0.1057–0.1114` vs `0.1373–0.1457`). However, 15-bin ECE (`0.121–0.162`) shows residual miscalibration under temporal shift.
