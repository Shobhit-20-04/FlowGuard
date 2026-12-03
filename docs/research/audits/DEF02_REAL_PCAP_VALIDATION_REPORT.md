# DEF-02: Real PCAP Packet-Level Validation Report

**Date:** `2026-12-03`  
**Status:** **COMPLETE (Validated on 6 Real `USTC-TFC2016` Captures — `443,701` Packets, `143,962` Flows); `CSE-CIC-IDS2018` (`36.75+ GB`) & `CIC-IDS2017` PCAPs remain `BLOCKED_EXTERNAL_INFRASTRUCTURE` locally.**  
**Runner:** [run_def02_real_pcap_validation.py](file:///d:/FlowGuard/experiments/run_def02_real_pcap_validation.py)  
**Reproduce Command:** `.venv\Scripts\python experiments/run_def02_real_pcap_validation.py --pcap-dir data/raw/USTC-TFC2016/pcap --output-dir results/def02`

---

## 1. Real PCAP Provenance & Storage-Aware Selection

- **Local Storage:** `151.77 GB` free on `D:`. `CSE-CIC-IDS2018` S3 `pcap.zip` archives (`38.5 GB–59.1 GB` each) were intentionally excluded locally.
- **Selected Real Dataset:** **USTC-TFC2016** (*Wang et al., ICOIN 2017*, `https://github.com/yungshenglu/USTC-TFC2016`), totaling `74.61 MB` across 6 diverse captures (`3` Benign + `3` Malware, excluded from Git via `.gitignore`):

| Capture | Label | Size (Bytes) | SHA-256 (Prefix) | Packets Read | Accepted (TCP / UDP) | Rejected (Non-IPv4 / Non-TCP-UDP / Malformed) | Out-of-Order | Exported Flows |
|---|---|---:|---|---:|---|---|---:|---:|
| `benign/BitTorrent.pcap` | Benign | 7,686,388 | `f4c4c59d460c6748` | 15,000 | 15,000 (`15000` / `0`) | `0` / `0` / `0` | 483 | 7,517 |
| `benign/Gmail.pcap` | Benign | 9,497,320 | `6b10fa77c165de6d` | 25,000 | 25,000 (`25000` / `0`) | `0` / `0` / `0` | 792 | 8,629 |
| `benign/MySQL.pcap` | Benign | 23,450,490 | `fa5eda45d90a9c58` | 200,000 | 200,000 (`186109` / `13891`) | `0` / `0` / `0` | 950 | 86,089 |
| `malware/Miuref.pcap` | Malware | 17,196,739 | `ec2476c9fb34a202` | 88,560 | 72,701 (`72565` / `136`) | `15,831` / `27` / `1` | 0 | 18,476 |
| `malware/Tinba.pcap` | Malware | 2,680,243 | `fd893402b392188a` | 22,000 | 20,388 (`0` / `20388`) | `125` / `1,486` / `1` | 0 | 10,785 |
| `malware/Zeus.pcap` | Malware | 14,094,482 | `d38e6cd7e9e063af` | 93,141 | 86,190 (`63614` / `22576`) | `6,943` / `8` / `0` | 27 | 12,466 |

- Independent raw binary libpcap frame-walk verified `exact_eof_match = True` on all 6 captures (`0` truncated trailing records, `0` duplicate packet signatures). Note: external tools (`tshark`/`scapy`/`dpkt`) were not installed locally, so this cross-check shares the libpcap framing specification.

---

## 2. Physical Packet-Level Sampling (`results/def02/sampling/pcap_sampling_metrics.csv`)

Across all 6 captures and 5 seeds (`[101, 202, 303, 404, 505]`):
- `bernoulli`: `0.01 -> 0.0099` achieved (`flow_survival_rate = 0.0319`), `0.05 -> 0.0501` (`0.1480`), `0.10 -> 0.1000` (`0.2700`), `0.20 -> 0.2000` (`0.4641`).
- `periodic (M=10)`: `0.1000` achieved (`0.3012` survival).
- `asymmetric (0.20/0.02)`: `0.1259` achieved (`0.3405` survival).
- `gilbert_elliott (loss=0.15, b=3.0)`: `0.8514` achieved (`0.1486` effective loss, `0.9585` survival).

---

## 3. SDUM Reconstruction vs `B2 (1/p)` (`results/def02/reconstruction/pcap_reconstruction_metrics.csv`)

At `bernoulli p=0.01` against original full-capture ground truth:
- `total_fwd_packets`: `SDUM_MC` **`MAE = 2.2716`** (`RMSE = 4.7066`, **`97.00%` empirical 90% interval coverage**) vs `B2_1_over_p` **`MAE = 98.2612`** (**43.3× lower error**).
- `total_fwd_bytes`: `SDUM_MC` **`MAE = 630.04`** (`RMSE = 1223.77`, `62.24%` coverage) vs `B2_1_over_p` **`MAE = 16,776.24`** (**26.6× lower error**).
- `total_bwd_packets`: `SDUM_MC` **`MAE = 0.8229`** (`78.48%` coverage) vs `B2_1_over_p` `2.3576`.
- `total_bwd_bytes`: `SDUM_MC` **`MAE = 96.97`** (`87.46%` coverage) vs `B2_1_over_p` `107.44`.
- **Known Limitation (`flow_iat_mean`):** Both `SDUM_MC` and `B2` fail when `k <= 1` packet survives in a flow (`flow_iat_mean_samp == 0.0`), yielding `MAE = 239,770.64 us` and `1.38%` empirical coverage.

---

## 4. End-to-End Real-PCAP Detection & SAFE-3WD (`results/def02/detection/pcap_detection_results.csv`)

Evaluated chronologically on real sampled packets (`C_FN=10.0, C_FP=1.0, C_INV=0.15`, 5 seeds):

| Rate | Method | F1 | PR-AUC | ECE-15 | Coverage | Inv Rate | Sel Risk | Cost / Flow |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | `B1: Oblivious` | 0.7447 | 0.7205 | 0.1531 | 1.0000 | 0.0000 | 0.1852 | 1.5271 |
| `0.01` | `B3: Sampling-Augmented` | **0.7926** | **0.9011** | 0.1667 | 1.0000 | 0.0000 | 0.1602 | 1.1862 |
| `0.01` | `FlowGuard (SDUM+SAFE-3WD)` | 0.5820 | 0.4299 | 0.2462 | 0.0102 | 0.9898 | 0.1180 | 0.1587 |
| `0.01` | `FlowGuard+Platt (Calibrated)` | 0.2526 | 0.4387 | **0.0677** | 0.0079 | 0.9921 | **0.1044** | **0.1570** |
| `0.05` | `B3: Sampling-Augmented` | **0.8191** | **0.9129** | 0.1774 | 1.0000 | 0.0000 | 0.1369 | 0.9888 |
| `0.05` | `FlowGuard (SDUM+SAFE-3WD)` | 0.5758 | 0.5119 | 0.2890 | 0.0620 | 0.9380 | **0.0849** | **0.1838** |
| `0.05` | `FlowGuard+Platt (Calibrated)` | 0.4821 | 0.5235 | **0.1191** | 0.0595 | 0.9405 | 0.0986 | 0.1949 |
| `0.20` | `B3: Sampling-Augmented` | **0.8611** | **0.9346** | 0.1940 | 1.0000 | 0.0000 | 0.0980 | 0.6089 |
| `0.20` | `FlowGuard (SDUM+SAFE-3WD)` | 0.5518 | 0.6541 | 0.3816 | 0.2294 | 0.7706 | 0.1045 | **0.2405** |
| `0.20` | `FlowGuard+Platt (Calibrated)` | 0.5475 | 0.6780 | **0.1832** | 0.2187 | 0.7813 | **0.0878** | 0.2734 |

- **Honest Trade-Off:** FlowGuard achieves the lowest `operational_cost` (`0.1570–0.2405`, `Cliff's delta = -1.0`, `p_raw = 0.0625` across `N=5` seeds) and `FlowGuard+Platt` cuts `ECE-15` by `52%–73%`, **but** requires `77.1%–99.2%` `INVESTIGATE` deferral, while `B3` dominates forced-binary `F1` (`0.7926–0.8611`) and `PR-AUC` (`0.9011–0.9346`).

---

## 5. Remote Reproduction Instructions (For Optional 36.75 GB `CSE-CIC-IDS2018` PCAPs)

To run the same pipeline on a remote Linux machine with `>= 150 GB` free disk:
```bash
aws s3 cp --no-sign-request "s3://cse-cic-ids2018/Original Network Traffic and Log data/Friday-16-02-2018/pcap.zip" /tmp/pcap.zip
unzip /tmp/pcap.zip -d /tmp/pcap_raw
python experiments/run_def02_real_pcap_validation.py --pcap-dir /tmp/pcap_raw --output-dir results/def02_remote
```

## 6. Automated Tests
- `tests/test_pcap_sampler.py`: **6 passed in 1.32s** (including empty captures, out-of-order timestamps, truncated records, IPv6, VLAN, ARP/fragment rejection, PCAPNG `ValueError`).
