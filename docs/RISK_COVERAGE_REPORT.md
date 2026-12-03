# FlowGuard — Risk-Coverage & Selective Classification Report

**Dataset:** `CSE-CIC-IDS2018` (`01-03-2018`, Protocol A Test, `n=5,000`, Seed `42`)  
**Source Data:** [risk_coverage_sweep.csv](file:///D:/FlowGuard/experiments/results_real_2018/risk_coverage_sweep.csv)  
**Figure:** `experiments/results_real_2018/figures/fig2_risk_coverage_tradeoff.png`

---

## 1. Risk-Coverage Trade-off ($p = 0.10$ and $p = 0.01$)
| Rate $p$ | $\tau_{\text{safe}}$ / $\tau_{\text{attack}}$ | Coverage | Inv Rate | Accepted Acc | Selective Risk | Direct FNR | Cost / Flow |
|:---:|:---:|---:|---:|---:|---:|---:|---:|
| `0.10` | `0.05 / 0.95` | `0.0250` | `0.9750` | `1.0000` | `0.0000` | `0.0000` | `0.1463` |
| `0.10` | `0.20 / 0.80` | `0.0946` | `0.9054` | `0.9789` | `0.0211` | `0.0111` | `0.1540` |
| `0.10` | `0.30 / 0.70` | `0.4352` | `0.5648` | `0.9398` | `0.0602` | `0.1605` | `0.3449` |
| `0.10` | `0.40 / 0.60` | `0.8306` | `0.1694` | `0.9167` | `0.0833` | `0.4210` | `0.7084` |
| `0.01` | `0.10 / 0.90` | `0.0296` | `0.9704` | `1.0000` | `0.0000` | `0.0000` | `0.1456` |
| `0.01` | `0.20 / 0.80` | `0.0584` | `0.9416` | `0.9726` | `0.0274` | `0.0099` | `0.1572` |
| `0.01` | `0.30 / 0.70` | `0.3352` | `0.6648` | `0.9284` | `0.0716` | `0.1469` | `0.3379` |
| `0.01` | `0.40 / 0.60` | `0.7834` | `0.2166` | `0.9142` | `0.0858` | `0.4136` | `0.7027` |

## 2. Investigation of High Deferral Rates (`84.24%` Synthetic / `87.33%–94.16%` Real at $p=0.01$)
The high `INVESTIGATE` rate at $p=0.01$ is not a calibration bug—it is an information-theoretic consequence of 99% packet loss combined with stealthy `Infilteration` overlap. Relaxing thresholds to force `~33.5%` coverage raises `direct_fnr` from `0.99%` to `14.69%` and doubles operational cost (`0.157 -> 0.338`). Therefore, high-rate deferral is **only operationally realistic when routed to automated secondary telemetry**, not manual analyst queues.
