# FlowGuard — Task 7: Real-Data Experiment Revalidation

**Date:** `2026-12-03`  
**Available Real Dataset:** `CSE-CIC-IDS2018` (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`, SHA-256 `b0534c5d7d8b41e03df71c6966c995d116a8ed28e61f377c8b14cdf5d28f4edf`, Protocol A splits in `data/processed_real_2018/`: `train=215,218`, `cal=49,670`, `test=66,212`).  
**Blocked Datasets:** `CSE-CIC-IDS2018` (9 remaining days missing), `CIC-IDS2017` (`0/8` CSVs local), and physical `.pcap` captures (`0` files local).

---

## 1. DEF-04 & DEF-05 Reconstruction Revalidation (`10` Seeds `101..1010`, `n=3,000`/seed)
- **DEF-04 (`scripts/verify_def04_independent.py`, [def04_multiseed_results.csv](file:///D:/FlowGuard/experiments/results_real_2018/def04_multiseed_results.csv)):**
  - `total_fwd_packets` MAE: `1.28 ± 0.02` ($p=0.50$) to `4.26 ± 0.10` ($p=0.01$) vs B2 `1.56 ± 0.02` to `8.07 ± 0.46` ($p_{\text{holm}} = 0.0234$, Cliff's $\delta = -1.00$ at all 6 rates); 90% PI coverage `91.5%–92.3%`, `0.0%` out-of-support truncation (`max_train_support = 1,857`).
- **DEF-05 (`scripts/eval_def05_forward_bytes.py`, [def05_multiseed_results.csv](file:///D:/FlowGuard/experiments/results_real_2018/def05_multiseed_results.csv)):**
  - `total_fwd_bytes` 90% PI coverage improved from `50.5%–56.7%` (Legacy) to **`87.4%–91.1%`** ($p_{\text{holm}} = 0.0117$ across all 6 rates); zero-payload coverage at $p=0.01$ rose from `0.0%` to **`100.0%`**; hurdle AUROC `0.995` ($p=0.50$) to `0.784` ($p=0.01$); posterior median MAE (`92.67–338.76`) beats both Legacy (`162.49–430.64`) and B2 (`96.26–612.51`) at all 6 rates ($p_{\text{holm}} = 0.0117$).

---

## 2. 10-Seed End-to-End Detection & Sampling Revalidation (`scripts/revalidate_real2018_e2e.py`)
**Outputs:** [task07_e2e_10seed_results.csv](file:///D:/FlowGuard/experiments/results_real_2018/task07_e2e_10seed_results.csv), [task07_e2e_summary.csv](file:///D:/FlowGuard/experiments/results_real_2018/task07_e2e_summary.csv)  
**Note:** All sampling conditions use `PacketSamplingSimulator` (feature-space approximation), **not** physical PCAP packet capture.

| Condition ($p$) | Method | Acc | F1 | ROC-AUC | PR-AUC | Brier | ECE | Cov | Inv Rate | Sel Risk | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bernoulli (1.00)` | B1 / B2 | `0.9066` | `0.6176` | `0.8071` | `0.6474` | `0.0952` | `0.1205` | `1.000` | `0.000` | `0.0934` | `0.8626` |
| `bernoulli (1.00)` | B3 | `0.9066` | `0.6169` | `0.8030` | `0.6449` | `0.0955` | `0.1211` | `1.000` | `0.000` | `0.0934` | `0.8644` |
| `bernoulli (1.00)` | **FlowGuard** | `0.9066` | `0.6176` | `0.8071` | `0.6474` | `0.0952` | `0.1205` | `0.1365` | `0.8635` | **`0.0218`** | **`0.1325`** |
| `bernoulli (0.01)` | B1 | `0.8250` | `0.0722` | `0.7466` | `0.3531` | `0.1381` | `0.1270` | `1.000` | `0.000` | `0.1750` | `1.5514` |
| `bernoulli (0.01)` | B2 | `0.8704` | `0.3208` | `0.7339` | `0.5359` | `0.1057` | **`0.0824`** | `1.000` | `0.000` | `0.1296` | `1.2501` |
| `bernoulli (0.01)` | **B3** | **`0.9046`** | **`0.6158`** | **`0.8029`** | **`0.6431`** | **`0.0970`** | `0.1260` | `1.000` | `0.000` | `0.0954` | `0.8550` |
| `bernoulli (0.01)` | B4 | `0.8147` | `0.1086` | `0.7412` | `0.3449` | `0.1329` | `0.1085` | `1.000` | `0.000` | `0.1853` | `1.5266` |
| `bernoulli (0.01)` | **FlowGuard** | `0.9039` | `0.5975` | `0.7642` | `0.6077` | `0.1148` | `0.1706` | `0.0910` | `0.9090` | **`0.0194`** | **`0.1381`** |
| `periodic_M20 (0.05)` | B3 vs FG | `0.9067` / `0.9047` | **`0.6171`** / `0.6076` | **`0.8046`** / `0.8034` | **`0.6456`** / `0.6432` | `0.0967` / `0.1022` | `0.1258` / `0.1415` | `1.000` / `0.0995` | `0.000` / `0.9005` | `0.0933` / **`0.0274`** | `0.8652` / **`0.1378`** |
| `asymmetric (0.055)` | B3 vs FG | `0.9065` / `0.9032` | **`0.6161`** / `0.5907` | **`0.8033`** / `0.7881` | **`0.6469`** / `0.6067` | `0.0949` / `0.1042` | `0.1194` / `0.1370` | `1.000` / `0.0669` | `0.000` / `0.9331` | `0.0935` / **`0.0472`** | `0.8666` / **`0.1430`** |
| `burst_loss (0.85)` | B3 vs FG | `0.9065` / `0.9033` | **`0.6167`** / `0.6122` | **`0.8028`** / `0.7982` | `0.6449` / **`0.6476`** | `0.0954` / `0.1001` | `0.1210` / `0.1350` | `1.000` / `0.1061` | `0.000` / `0.8939` | `0.0935` / **`0.0286`** | `0.8648` / **`0.1371`** |

- **Statistical Significance (10 seeds, Holm-Bonferroni):** FlowGuard's operational cost (`0.1325–0.1430`) is significantly lower than B3 (`0.8550–0.8687`) across **all 7 conditions** (**`p_holm = 0.0137`**, Cliff's $\delta = -1.00$).
- **Where Baselines Win:** B3 wins forced-binary **F1, ROC-AUC, PR-AUC, and Brier** under Bernoulli (`0.01–0.20`), Periodic, and Asymmetric sampling; B2 achieves the lowest raw **ECE** at $p=0.01$ (`0.0824` vs FlowGuard `0.1706`). FlowGuard achieves its cost and selective-risk advantage by deferring **`86.4%–93.3%`** of flows to investigation.

---

## 3. Reproducibility Commands
- `.venv\Scripts\python scripts/verify_def04_independent.py`
- `.venv\Scripts\python scripts/eval_def05_forward_bytes.py`
- `.venv\Scripts\python scripts/revalidate_real2018_e2e.py`
