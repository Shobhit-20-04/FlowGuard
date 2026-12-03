# FlowGuard — Physical PCAP Packet-Level Validation Report

**Validation Status:** **BLOCKED** (Zero real `.pcap`/`.pcapng` captures present locally)  
**Audit Date:** `2026-12-02`  
**Manifest:** [PCAP_EXPERIMENT_MANIFEST.csv](file:///D:/FlowGuard/data/manifests/PCAP_EXPERIMENT_MANIFEST.csv)  
**Reproduce Command:** `.venv\Scripts\python experiments/run_pcap_validation.py`

---

## 1. PCAP Availability Audit
| Directory | `.pcap` / `.pcapng` Files Found | Total Size | Status |
|:---|---:|---:|:---|
| `data/raw/CIC-IDS2017/pcap/` | `0` | `0` bytes | **BLOCKED** |
| `data/raw/CSE-CIC-IDS2018/pcap/` | `0` | `0` bytes | **BLOCKED** |

> **Scientific Honesty Notice:** CSV files (`Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`) are **not** substituted for packet-level PCAP validation. All sampling evaluations executed to date in `results_real_2018/` and `results_journal/` remain **feature-space approximations** (`PacketSamplingSimulator`).

---

## 2. Implemented & Unit-Tested Physical PCAP Infrastructure
While real PCAP validation is blocked on raw capture acquisition, the physical packet-sampling and flow-regeneration pipeline is implemented and verified on a synthetic binary libpcap unit-test fixture ([test_pcap_sampler.py](file:///D:/FlowGuard/tests/test_pcap_sampler.py), `2 passed in 1.19s`):
- **Pure-Python Libpcap Parser:** [pcap_sampler.py](file:///D:/FlowGuard/flowguard/sampling/pcap_sampler.py) (`read_pcap_packets`) — zero external dependencies (`scapy`/`dpkt`/`tshark` not installed), Windows-compatible, preserves original PCAPs untouched.
- **Packet-Level Samplers:** `sample_packets()` supporting Bernoulli, Periodic, Asymmetric directional, and Gilbert–Elliott burst loss.
- **Timeout-Aware Bidirectional Exporter:** `export_bidirectional_flows()` with `120s` active timeout and `15s` inactive timeout ([pcap_sampling_v1.yaml](file:///D:/FlowGuard/configs/pcap_sampling_v1.yaml)), explicitly modeling flow splitting caused by sampling-induced inter-packet gaps.

---

## 3. Blocked Outputs (`experiments/results_pcap/`)
- [FLOW_MATCHING_AUDIT.csv](file:///D:/FlowGuard/experiments/results_pcap/FLOW_MATCHING_AUDIT.csv) (`status=BLOCKED`)
- [PACKET_LEVEL_METRICS.csv](file:///D:/FlowGuard/experiments/results_pcap/PACKET_LEVEL_METRICS.csv) (`status=BLOCKED`)
- [FLOW_RECONSTRUCTION_METRICS.csv](file:///D:/FlowGuard/experiments/results_pcap/FLOW_RECONSTRUCTION_METRICS.csv) (`status=BLOCKED`)
