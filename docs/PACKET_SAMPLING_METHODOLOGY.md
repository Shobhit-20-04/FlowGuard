# FlowGuard — Physical Packet-Level Sampling & Flow Export Methodology

**Implementation:** [pcap_sampler.py](file:///D:/FlowGuard/flowguard/sampling/pcap_sampler.py)  
**Configuration:** [pcap_sampling_v1.yaml](file:///D:/FlowGuard/configs/pcap_sampling_v1.yaml)

---

## 1. Distinction: Physical Packet Sampling vs. Feature-Space Approximation
1. **Feature-Space Approximation (`PacketSamplingSimulator`):** Operates on pre-aggregated flow records (`total_fwd_packets`, `total_fwd_bytes`, `flow_iat_mean`). Cannot simulate router flow-cache eviction or flow splitting.
2. **Physical Packet-Level Sampling (`pcap_sampler.py`):** Operates directly on timestamped Ethernet/IPv4/TCP/UDP packets read from `.pcap` captures, then re-exports flows using a timeout-aware bidirectional exporter (`120s` active timeout, `15s` inactive timeout).

## 2. Packet-Level Sampling Mechanisms (`sample_packets`)
- **Bernoulli:** Independent per-packet retention with probability $p \in (0, 1]$ validated via `validate_sampling_rate()`.
- **Periodic:** Deterministic 1-in-$M$ packet retention with randomized initial phase $\phi \in \{0, \dots, M-1\}$.
- **Asymmetric Directional:** Applies separate probabilities $p_{\text{fwd}}$ and $p_{\text{bwd}}$ based on the canonical 5-tuple's initiating `(src_ip, src_port)`.
- **Gilbert–Elliott Burst Loss:** 2-state Markov chain (`Good`/`Bad`) parameterized by target loss rate $\rho$ and mean burst length $b$.

## 3. Flow Regeneration & Zero-Observation Separation
- **Mode 1 (Export-Visible Flows):** Only flows with $\ge 1$ retained packet appear in `export_bidirectional_flows()` output.
- **Mode 2 (Externally Known Population):** Unsampled original flows ($k=0$) are tracked solely by matching against the reference unsampled flow inventory (`flow_5tuple` + temporal overlap), accounting for split/merged/unmatched flows.
