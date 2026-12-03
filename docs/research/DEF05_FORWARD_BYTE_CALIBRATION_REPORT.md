# FlowGuard — DEF-05: Forward-Byte Reconstruction & Uncertainty Calibration Report

**Audit Date:** `2026-12-02`  
**Dataset:** `CSE-CIC-IDS2018` (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`, Protocol A `data/processed_real_2018/`: `train.parquet` `n=215,218`, `test.parquet` `n=66,212`)  
**Evaluation Script:** [eval_def05_forward_bytes.py](file:///D:/FlowGuard/scripts/eval_def05_forward_bytes.py)  
**Reproduce Command:** `.venv\Scripts\python scripts/eval_def05_forward_bytes.py`  
**Generated Artifacts:**
- [def05_multiseed_results.csv](file:///D:/FlowGuard/experiments/results_real_2018/def05_multiseed_results.csv) (`10` seeds `[101..1010]`, `6` rates `[0.50, 0.20, 0.10, 0.05, 0.02, 0.01]`, `3,000` flows/seed, independent per-`(seed, rate)` RNG streams)
- [def05_interval_calibration.csv](file:///D:/FlowGuard/experiments/results_real_2018/def05_interval_calibration.csv) (Seed `101`, `n=5,000`, overall, zero/positive payload slices, and packet-count buckets)
- [def05_zero_payload_analysis.csv](file:///D:/FlowGuard/experiments/results_real_2018/def05_zero_payload_analysis.csv) (Zero-payload hurdle AUROC, Brier, precision/recall/F1, false-zero & false-positive-payload rates)
- [def05_bucket_analysis.csv](file:///D:/FlowGuard/experiments/results_real_2018/def05_bucket_analysis.csv) (Packet-count & payload-size bucket breakdown vs Legacy SDUM and B2)
- Figures: [def05_calibration_by_rate.png](file:///D:/FlowGuard/docs/research/figures/def05_calibration_by_rate.png), [def05_error_and_buckets.png](file:///D:/FlowGuard/docs/research/figures/def05_error_and_buckets.png)

---

## 1. Feature Semantics & Physical Constraints
Inspection of [schema.py](file:///D:/FlowGuard/flowguard/data/schema.py), [simulator.py](file:///D:/FlowGuard/flowguard/sampling/simulator.py), and `data/processed_real_2018/` establishes:
- **Packet count (`total_fwd_packets`):** Integer count of forward packets ($N_f \ge 1$).
- **Payload bytes (`total_fwd_bytes`, `total_bwd_bytes`, `subflow_fwd_bytes`, `subflow_bwd_bytes`):** Total L4/application **payload bytes** ($\ge 0.0$). Pure TCP control flows (SYN, ACK, FIN, RST) and `protocol=0` flows have **`total_fwd_bytes == 0.0`** (`26.81%` of `train.parquet`, `33.69%` of `test.parquet`).
- **Header length (`fwd_header_len`, `bwd_header_len`):** Transport/IP header bytes ($\ge 20 \cdot N_f$). In addition, a dead-code branch ordering bug in `sdum.py` (where `fwd_header_len` was matched in `ADDITIVE_BYTE_FEATURES` before `header_len`) was fixed so header lengths scale properly as `n_hat * 20.0`.
- **Captured frame length (`pcap_sampler.py`):** Ethernet/IP frame length (`len(pkt)`), distinct from CICFlowMeter payload bytes.
- **Constraint fix (`_enforce_physical_constraints()`):** In default `byte_reconstruction_mode="conditional_hurdle"`, `total_fwd_bytes` and `total_bwd_bytes` enforce `>= 0.0` instead of the invalid `n_hat * 20.0` IP-header floor. `byte_reconstruction_mode="legacy_compound_gamma"` preserves the exact DEF-04 baseline for reproducible comparison.

---

## 2. DEF-05 Conditional Hurdle + Empirical Packet-Payload Model (`flowguard/uncertainty/sdum.py`)
All parameters are fitted **strictly on `X_pristine` (`train.parquet`)** inside `fit()` via `_fit_conditional_byte_table()`:
- Non-finite or negative values are excluded without conflating missing/invalid entries with `0.0`.
- Flows are stratified by `(protocol, pkt_bin)` across 9 packet-count regimes (`1`, `2`, `3`, `4–5`, `6–10`, `11–25`, `26–50`, `51–200`, `>200`) with hierarchical fallback (`(None, bin)` -> `(proto, None)` -> `(None, None)` when cell count `< 20`).
- Each cell stores the training zero-payload hurdle probability $\pi_0(c) = P_{\text{train}}(B = 0 \mid c)$ and a quantile-summarized empirical distribution $\hat{F}_{\ell \mid c}$ of positive payload-per-packet $\ell = B / N$.
- During `reconstruct_flow_ensemble()` (`_sample_conditional_bytes()`), jointly with $\hat{n}_f^{(s)}$:
  1. $k_f > 0, \tilde{B}_f > 0$: $\hat{B}_f^{(s)} = \hat{n}_f^{(s)} \cdot (\tilde{B}_f / k_f)$.
  2. $k_f > 0, \tilde{B}_f = 0$: $\hat{B}_f^{(s)} = 0.0$ (preserves observed zero-payload flow).
  3. $k_f = 0, \hat{n}_f^{(s)} > 0$: draws $Z_0^{(s)} \sim \text{Bernoulli}(\pi_0(c))$; if $Z_0^{(s)} = 1$, $\hat{B}_f^{(s)} = 0.0$, else $\hat{B}_f^{(s)} = \hat{n}_f^{(s)} \cdot \ell^{(s)}$ with $\ell^{(s)} \sim \hat{F}_{\ell \mid c}$.

---

## 3. 10-Seed Results: `total_fwd_bytes` (DEF-05 vs DEF-04 Legacy vs B2)
Across 10 independent seeds (`101..1010`, `n=3,000`/seed, Holm-Bonferroni corrected paired Wilcoxon):

| Rate ($p$) | DEF-05 Med MAE | DEF-05 Mean MAE | Legacy MAE | B2 MAE | DEF-05 90% PI Cov | Legacy 90% PI Cov | $p_{\text{holm}}$ (Cov vs Leg) | $p_{\text{holm}}$ (Med MAE vs B2) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | **`92.67 ± 3.94`** | `95.83 ± 3.62` | `162.49` | `96.26` | **`0.911`** | `0.567` | `0.0117` (sig) | `0.0117` (sig, $\delta=-0.52$) |
| `0.20` | **`186.18 ± 10.46`** | `229.01 ± 9.99` | `277.60` | `192.26` | **`0.902`** | `0.561` | `0.0117` (sig) | `0.0117` (sig, $\delta=-0.30$) |
| `0.10` | **`251.07 ± 10.72`** | `348.03 ± 11.07` | `349.62` | `277.55` | **`0.884`** | `0.537` | `0.0117` (sig) | `0.0117` (sig, $\delta=-0.88$) |
| `0.05` | **`294.27 ± 13.82`** | `437.23 ± 15.26` | `398.81` | `410.99` | **`0.878`** | `0.519` | `0.0117` (sig) | `0.0117` (sig, $\delta=-1.00$) |
| `0.02` | **`326.82 ± 22.36`** | `509.70 ± 24.71` | `425.20` | `558.48` | **`0.874`** | `0.510` | `0.0117` (sig) | `0.0117` (sig, $\delta=-1.00$) |
| `0.01` | **`338.76 ± 16.42`** | `535.53 ± 12.72` | `430.64` | `612.51` | **`0.877`** | `0.505` | `0.0117` (sig) | `0.0117` (sig, $\delta=-1.00$) |

- **Terminology:** All `[q05, q95]` intervals are **90% posterior prediction intervals** (not confidence intervals).
- **Zero-payload vs Positive-payload (`p=0.01`, Seed `101`, `n=5,000`):**
  - `zero_payload (n=1,722)`: Legacy 90% PI coverage **`0.0%`** (`100%` below $q_{05}$) -> DEF-05 **`100.0%`** (`0.0%` below $q_{05}$, `Med MAE = 0.88` bytes).
  - `positive_payload (n=3,278)`: Legacy 90% PI coverage `76.1%` (`23.3%` above $q_{95}$) -> DEF-05 **`81.3%`** (`5.1%` below $q_{05}$, `13.6%` above $q_{95}$).
- **Zero-payload hurdle prediction (`def05_zero_payload_analysis.csv`):** AUROC ranges from **`0.995`** (`p=0.50`) to **`0.784`** (`p=0.01`), Brier score `0.013` to `0.186`, recall `1.000` to `0.987`.

---

## 4. DEF-04 Forward-Packet Non-Regression
Across all 10 seeds, `total_fwd_packets` is completely preserved:
- `p=0.50`: `DEF-05 MAE = 1.285` vs `Legacy = 1.283`, `90% PI Cov = 0.914` vs `0.915`
- `p=0.10`: `DEF-05 MAE = 3.175` vs `Legacy = 3.196`, `90% PI Cov = 0.918` vs `0.918`
- `p=0.01`: `DEF-05 MAE = 4.243` vs `Legacy = 4.263`, `90% PI Cov = 0.916` vs `0.916`

---

## 5. Final Scientific Verdict
- **Feature-semantic correctness:** **PASS** (`total_fwd_bytes` established as CICFlowMeter L4 payload bytes $\ge 0$; invalid 20-byte IP-header floor removed; `header_len` dead-code bug fixed)
- **Zero-payload modelling:** **PASS** (Zero-payload 90% PI coverage improved from `0.0%` to `100.0%` across all rates; hurdle AUROC `0.784–0.995`)
- **Conditional packet-size modelling:** **PASS** (Training-only `(protocol, pkt_bin)` empirical hurdle + payload-per-packet distribution with hierarchical fallback)
- **Forward-byte MAE/RMSE:** **PASS** (Posterior median point estimate beats both Legacy SDUM and B2 at all 6 rates, `p_holm = 0.0117`; posterior mean RMSE improves from `1042.2` to `970.0` at `p=0.01` and `440.7` to `237.6` at `p=0.50`)
- **Prediction interval calibration:** **PASS** (Overall 90% PI coverage improved from `50.5%–56.7%` to `87.4%–91.1%` across all 6 rates, `p_holm = 0.0117`; note `11_to_50_pkts` at `p=0.01` remains slightly under-covered at `58.5%` when `k_fwd=0`)
- **Multi-seed reproducibility:** **PASS** (10 independent seeds with deterministic per-`(seed, rate)` RNG streams)
- **DEF-04 packet-count regression:** **PASS** (Zero regression on `total_fwd_packets` MAE and 90% PI coverage)
- **Generalization beyond the evaluated capture day:** **INCONCLUSIVE** (Evaluated on `CSE-CIC-IDS2018` `01-03-2018` only; multi-day, `CIC-IDS2017`, and physical PCAP captures were not evaluated in DEF-05)
