# FlowGuard — Canonical Feature Schema

**Authoritative Definition:** [schema.py](file:///D:/FlowGuard/flowguard/data/schema.py)  
**Mappings:** [FEATURE_MAPPING_CIC2017.csv](file:///D:/FlowGuard/data/manifests/FEATURE_MAPPING_CIC2017.csv), [FEATURE_MAPPING_CSE_CIC2018.csv](file:///D:/FlowGuard/data/manifests/FEATURE_MAPPING_CSE_CIC2018.csv)

---

## 1. Feature Taxonomy & Sampling Behavior

FlowGuard partitions canonical features into three physical sampling groups plus dropped identifiers:

1. **Group A — Additive Counts & Byte Volumes (`GROUP_A_FEATURES`, `ADDITIVE_BYTE_FEATURES`):**
   - **Forward Packet Counts:** `total_fwd_packets`, `subflow_fwd_pkts`, `act_data_pkt_fwd`
   - **Backward Packet Counts:** `total_bwd_packets`, `subflow_bwd_pkts`
   - **Forward Bytes & Headers:** `total_fwd_bytes`, `subflow_fwd_bytes`, `fwd_header_len`
   - **Backward Bytes & Headers:** `total_bwd_bytes`, `subflow_bwd_bytes`, `bwd_header_len`
   - *Sampling Rule:* Scale proportionally with observed packet ratio $k/N$; reconstructed via Negative Binomial (counts) and Compound Gamma (bytes).

2. **Group B — Temporal & Inter-Arrival Time Statistics (`GROUP_B_FEATURES`):**
   - **Flow Duration:** `flow_duration` (microseconds)
   - **Flow IAT:** `flow_iat_mean`, `flow_iat_std`, `flow_iat_max`, `flow_iat_min`
   - **Forward & Backward IAT:** `fwd_iat_total`, `fwd_iat_mean`, `fwd_iat_std`, `fwd_iat_max`, `fwd_iat_min`, `bwd_iat_total`, `bwd_iat_mean`, `bwd_iat_std`, `bwd_iat_max`, `bwd_iat_min`
   - **Active / Idle Timers:** `active_mean`, `active_std`, `active_max`, `active_min`, `idle_mean`, `idle_std`, `idle_max`, `idle_min`
   - *Sampling Rule:* Mean/min/max IAT scale by $1/p$ and invert via $p$; cumulative `iat_total` and `flow_duration` scale with multi-packet span $(N-1)/(k-1)$.

3. **Group C — Protocol, Flags, Packet Lengths & TCP Windows (`GROUP_C_INTRINSIC`):**
   - **Packet Length Stats:** `fwd_pkt_len_{max,min,mean,std}`, `bwd_pkt_len_{max,min,mean,std}`, `pkt_len_{min,max,mean,std,var}`, `avg_packet_size`, `avg_fwd_segment_size`, `avg_bwd_segment_size`
   - **Rates:** `flow_bytes_per_s`, `flow_packets_per_s`, `fwd_packets_per_s`, `bwd_packets_per_s`
   - **Protocol & Flags:** `protocol`, `fin_flag_count`, `syn_flag_count`, `rst_flag_count`, `psh_flag_count`, `ack_flag_count`, `urg_flag_count`, `cwe_flag_count`, `ece_flag_count`, `down_up_ratio`
   - **TCP Window & Segment Controls (Non-Additive):** `init_win_bytes_fwd`, `init_win_bytes_bwd`, `min_seg_size_fwd`
   - *Sampling Rule:* `init_win_bytes_fwd/bwd` are **never** scaled by sampling ratios and preserve `-1` sentinels when no TCP window is observed.

4. **Dropped Leakage-Prone Identifiers (`IDENTIFIER_COLUMNS`):**
   `flow_id`, `source_ip`, `src_ip`, `destination_ip`, `dst_ip`, `source_port`, `src_port`, `destination_port`, `dst_port`, `timestamp`, `date`, `time`, `simillarhttp`.
