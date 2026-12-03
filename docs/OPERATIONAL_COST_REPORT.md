# FlowGuard — Operational Cost & Secondary Triage Report

**Dataset:** `CSE-CIC-IDS2018` (`01-03-2018`, Protocol A Test, `n=5,000`, Seed `42`)  
**Source Data:** [secondary_triage_scenarios.csv](file:///D:/FlowGuard/experiments/results_real_2018/secondary_triage_scenarios.csv)  
**Figure:** `experiments/results_real_2018/figures/fig3_secondary_triage_cost.png`

> **Important:** Secondary triage `TPR`, `FPR`, and per-flow inspection costs below are **scenario assumptions**, strictly separated from experimentally measured FlowGuard direct detection.

---

## 1. Secondary Triage Tier Comparison ($p = 0.01$, `inv_rate = 0.9418`)
| Triage Tier | Assumed TPR | Assumed FPR | Assumed $C_{\text{INV}}$ | Residual FN (Exp.) | Secondary FP (Exp.) | Post-Triage DR (Assumed) | Post-Triage Cost / Flow |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Automated PCAP Retrieval** | `0.95` | `0.010` | `0.10` | `39.50` | `39.19` | `0.9426` | **`0.1950`** |
| **Host EDR Queries** | `0.92` | `0.020` | `0.15` | `63.20` | `78.38` | `0.9133` | `0.2973` |
| **Secondary ML Classifier** | `0.85` | `0.050` | `0.05` | `118.50` | `195.95` | `0.8451` | `0.3373` |
| **Human SOC Analyst** | `0.98` | `0.005` | `2.00` | `15.80` | `19.60` | `0.9719` | **`1.9331`** |

## 2. Operational Feasibility Verdict
At `87%–94%` deferral under $p=0.01$, **Human SOC Analyst triage (`1.933/flow`) is operationally and economically infeasible** (exceeding even Oblivious B1's `1.540/flow` cost). FlowGuard is operationally viable at severe decimation **only** when `INVESTIGATE` flows feed automated secondary tiers (such as triggered PCAP ring-buffer retrieval or host EDR correlation, `0.195–0.297/flow`).
