"""
FlowGuard Physical PCAP Packet-Level Sampler & Timeout-Aware Flow Exporter
==========================================================================

Zero-dependency pure-Python libpcap (.pcap) parser, packet-level sampler
(Bernoulli, Periodic, Asymmetric Directional, Gilbert-Elliott burst loss),
and bidirectional flow exporter with configurable active/inactive timeouts.

Supported:
- Standard libpcap (.pcap): little/big endian, microsecond (0xA1B2C3D4/0xD4C3B2A1)
  and nanosecond (0xA1B23C4D/0x4D3CB2A1) magic headers.
- Link-layer: Ethernet (linktype=1), including single 802.1Q VLAN tag (0x8100).
- Network/Transport: IPv4 (0x0800), TCP (proto=6) and UDP (proto=17).

Explicitly Rejected / Tracked (never converted into fake 0.0.0.0:0 flows):
- PCAPNG (0x0A0D0D0A): raises explicit ValueError.
- Non-IPv4 (ARP, IPv6, etc.), non-initial IPv4 fragments, non-TCP/UDP (ICMP, etc.),
  and malformed/truncated headers are counted in parser statistics and skipped.
"""

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from flowguard.sampling.distortion_math import (
    gilbert_elliott_parameters,
    validate_sampling_rate,
)

PCAP_GLOBAL_HDR_LEN = 24
PCAP_PKT_HDR_LEN = 16


@dataclass
class ParsedPacket:
    timestamp_us: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int
    length_bytes: int        # Captured/original frame length (orig_len)
    payload_bytes: int       # L4 payload bytes (CICFlowMeter-compatible)
    header_bytes: int        # IPv4 + L4 header bytes
    tcp_flags: int
    raw_header: bytes
    raw_payload: bytes


def sha256_pcap(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_pcap_packets(pcap_path: Path) -> Tuple[Dict[str, object], List[ParsedPacket]]:
    """
    Reads standard libpcap (.pcap) Ethernet/IPv4/TCP/UDP packets.
    Tracks explicit accepted/rejected/malformed counters and never emits fake 0.0.0.0:0 packets.
    """
    with open(pcap_path, "rb") as f:
        ghdr = f.read(PCAP_GLOBAL_HDR_LEN)
        if len(ghdr) < PCAP_GLOBAL_HDR_LEN:
            raise ValueError(f"Truncated PCAP global header in {pcap_path}")

        magic_le = struct.unpack("<I", ghdr[:4])[0]
        if magic_le == 0x0A0D0D0A:
            raise ValueError(
                f"PCAPNG format (0x0a0d0d0a) in {pcap_path} is not supported; convert to libpcap (.pcap)."
            )
        if magic_le == 0xA1B2C3D4:
            endian, ts_scale = "<", 1.0
        elif magic_le == 0xD4C3B2A1:
            endian, ts_scale = ">", 1.0
        elif magic_le == 0xA1B23C4D:
            endian, ts_scale = "<", 1e-3
        elif magic_le == 0x4D3CB2A1:
            endian, ts_scale = ">", 1e-3
        else:
            raise ValueError(f"Unsupported PCAP magic 0x{magic_le:08x} in {pcap_path}")

        ver_maj, ver_min, _, _, snaplen, linktype = struct.unpack(endian + "HHIIII", ghdr[4:])
        meta: Dict[str, object] = {
            "version": f"{ver_maj}.{ver_min}",
            "snaplen": snaplen,
            "linktype": linktype,
            "file_size_bytes": pcap_path.stat().st_size,
            "total_packets_read": 0,
            "accepted_packets": 0,
            "rejected_non_ethernet": 0,
            "rejected_non_ipv4": 0,
            "rejected_non_tcp_udp": 0,
            "fragmented_packets_skipped": 0,
            "malformed_packets": 0,
            "vlan_packets_parsed": 0,
            "truncated_trailing_records": 0,
        }

        packets: List[ParsedPacket] = []
        while True:
            phdr = f.read(PCAP_PKT_HDR_LEN)
            if not phdr:
                break
            if len(phdr) < PCAP_PKT_HDR_LEN:
                meta["truncated_trailing_records"] = int(meta["truncated_trailing_records"]) + 1
                break
            ts_sec, ts_sub, incl_len, orig_len = struct.unpack(endian + "IIII", phdr)
            payload = f.read(incl_len)
            if len(payload) < incl_len:
                meta["truncated_trailing_records"] = int(meta["truncated_trailing_records"]) + 1
                break

            meta["total_packets_read"] = int(meta["total_packets_read"]) + 1
            if linktype != 1:
                meta["rejected_non_ethernet"] = int(meta["rejected_non_ethernet"]) + 1
                continue
            if len(payload) < 14:
                meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                continue

            eth_type = struct.unpack("!H", payload[12:14])[0]
            ip_off = 14
            if eth_type == 0x8100:  # 802.1Q VLAN tag
                if len(payload) < 18:
                    meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                    continue
                eth_type = struct.unpack("!H", payload[16:18])[0]
                ip_off = 18
                meta["vlan_packets_parsed"] = int(meta["vlan_packets_parsed"]) + 1

            if eth_type != 0x0800:
                meta["rejected_non_ipv4"] = int(meta["rejected_non_ipv4"]) + 1
                continue
            if len(payload) < ip_off + 20:
                meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                continue

            ver_ihl = payload[ip_off]
            if (ver_ihl >> 4) != 4:
                meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                continue
            ihl = (ver_ihl & 0x0F) * 4
            if ihl < 20 or len(payload) < ip_off + ihl:
                meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                continue

            ip_total_len = struct.unpack("!H", payload[ip_off + 2: ip_off + 4])[0]
            flags_frag = struct.unpack("!H", payload[ip_off + 6: ip_off + 8])[0]
            if (flags_frag & 0x1FFF) != 0:
                meta["fragmented_packets_skipped"] = int(meta["fragmented_packets_skipped"]) + 1
                continue

            proto = payload[ip_off + 9]
            if proto not in (6, 17):
                meta["rejected_non_tcp_udp"] = int(meta["rejected_non_tcp_udp"]) + 1
                continue

            l4_off = ip_off + ihl
            min_l4 = 20 if proto == 6 else 8
            if len(payload) < l4_off + min_l4:
                meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                continue

            src_ip = ".".join(str(b) for b in payload[ip_off + 12: ip_off + 16])
            dst_ip = ".".join(str(b) for b in payload[ip_off + 16: ip_off + 20])
            sport, dport = struct.unpack("!HH", payload[l4_off: l4_off + 4])

            if proto == 6:
                tcp_doff = ((payload[l4_off + 12] >> 4) & 0x0F) * 4
                if tcp_doff < 20 or len(payload) < l4_off + tcp_doff:
                    meta["malformed_packets"] = int(meta["malformed_packets"]) + 1
                    continue
                l4_hdr_len = tcp_doff
                flags = payload[l4_off + 13]
            else:
                l4_hdr_len = 8
                flags = 0

            l4_payload_len = max(0, ip_total_len - ihl - l4_hdr_len)
            ts_us = ts_sec * 1e6 + ts_sub * ts_scale

            packets.append(
                ParsedPacket(
                    timestamp_us=ts_us,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=sport,
                    dst_port=dport,
                    protocol=proto,
                    length_bytes=orig_len,
                    payload_bytes=l4_payload_len,
                    header_bytes=ihl + l4_hdr_len,
                    tcp_flags=flags,
                    raw_header=phdr,
                    raw_payload=payload,
                )
            )
            meta["accepted_packets"] = int(meta["accepted_packets"]) + 1

    return meta, packets


def sample_packets(
    packets: List[ParsedPacket],
    mechanism: str,
    sampling_rate: float = 0.10,
    forward_rate: float = 0.10,
    backward_rate: float = 0.02,
    periodic_interval: int = 10,
    loss_rate: float = 0.10,
    burst_length: float = 5.0,
    seed: int = 42,
) -> List[ParsedPacket]:
    """Applies physical packet-level sampling to a sequence of ParsedPacket objects."""
    rng = np.random.default_rng(seed)
    n = len(packets)
    if n == 0:
        return []

    if mechanism == "bernoulli":
        p = validate_sampling_rate(sampling_rate, "sampling_rate")
        keep = rng.random(n) < p
        return [pkt for pkt, k in zip(packets, keep) if k]

    if mechanism == "periodic":
        m = max(1, int(periodic_interval))
        phase = int(rng.integers(0, m))
        return [pkt for idx, pkt in enumerate(packets) if (idx - phase) % m == 0]

    if mechanism == "asymmetric":
        p_f = validate_sampling_rate(forward_rate, "forward_rate")
        p_b = validate_sampling_rate(backward_rate, "backward_rate")
        seen_init: Dict[Tuple[str, str, int, int, int], Tuple[str, int]] = {}
        kept: List[ParsedPacket] = []
        for pkt in packets:
            canon_pair = tuple(sorted([(pkt.src_ip, pkt.src_port), (pkt.dst_ip, pkt.dst_port)]))
            key = (canon_pair[0][0], canon_pair[1][0], canon_pair[0][1], canon_pair[1][1], pkt.protocol)
            if key not in seen_init:
                seen_init[key] = (pkt.src_ip, pkt.src_port)
            is_fwd = (pkt.src_ip, pkt.src_port) == seen_init[key]
            p_eff = p_f if is_fwd else p_b
            if rng.random() < p_eff:
                kept.append(pkt)
        return kept

    if mechanism == "gilbert_elliott":
        params = gilbert_elliott_parameters(loss_rate=loss_rate, burst_length=burst_length)
        p_gb, p_bg, pi_b = params["p_GB"], params["p_BG"], params["pi_Bad"]
        state = 1 if rng.random() < pi_b else 0
        kept = []
        for pkt in packets:
            if state == 0:
                kept.append(pkt)
                state = 1 if rng.random() < p_gb else 0
            else:
                state = 0 if rng.random() < p_bg else 1
        return kept

    raise ValueError(f"Unknown packet sampling mechanism: {mechanism!r}")


def export_bidirectional_flows(
    packets: List[ParsedPacket],
    active_timeout_us: float = 120_000_000.0,
    inactive_timeout_us: float = 15_000_000.0,
) -> pd.DataFrame:
    """
    Timeout-aware bidirectional flow exporter (matches CICFlowMeter 120s active / 15s inactive).
    Direction is assigned by first-observed packet (src_ip, src_port) per flow instance.
    Exports L4 payload bytes (`total_fwd_bytes`, `total_bwd_bytes`) matching CICFlowMeter,
    alongside `total_fwd_frame_bytes` / `total_bwd_frame_bytes` and header lengths.
    """
    if not packets:
        return pd.DataFrame()

    active_flows: Dict[Tuple, Dict] = {}
    finished_flows: List[Dict] = []

    def _finalize(f: Dict) -> Dict:
        ts = np.array(f["timestamps"], dtype=np.float64)
        dur = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
        iats = np.diff(ts) if len(ts) > 1 else np.array([0.0])
        dur_sec = max(1e-6, dur / 1e6) if dur > 0 else 0.0
        n_fwd = len(f["fwd_payloads"])
        n_bwd = len(f["bwd_payloads"])
        b_fwd = float(sum(f["fwd_payloads"]))
        b_bwd = float(sum(f["bwd_payloads"]))
        return {
            "flow_5tuple": f["5tuple"],
            "flow_instance_id": f["instance_id"],
            "start_ts_us": float(ts[0]),
            "end_ts_us": float(ts[-1]),
            "protocol": f["protocol"],
            "flow_duration": dur,
            "total_fwd_packets": n_fwd,
            "total_bwd_packets": n_bwd,
            "total_fwd_bytes": b_fwd,
            "total_bwd_bytes": b_bwd,
            "total_fwd_frame_bytes": float(sum(f["fwd_frames"])),
            "total_bwd_frame_bytes": float(sum(f["bwd_frames"])),
            "fwd_header_len": float(sum(f["fwd_hdrs"])),
            "bwd_header_len": float(sum(f["bwd_hdrs"])),
            "flow_iat_mean": float(np.mean(iats)),
            "flow_iat_std": float(np.std(iats)) if len(iats) > 1 else 0.0,
            "flow_iat_min": float(np.min(iats)),
            "flow_iat_max": float(np.max(iats)),
            "flow_bytes_per_s": (b_fwd + b_bwd) / dur_sec if dur_sec > 0 else 0.0,
            "flow_packets_per_s": (n_fwd + n_bwd) / dur_sec if dur_sec > 0 else 0.0,
        }

    seq_counter = 0
    for pkt in sorted(packets, key=lambda p: p.timestamp_us):
        pair = tuple(sorted([(pkt.src_ip, pkt.src_port), (pkt.dst_ip, pkt.dst_port)]))
        key = (pair[0][0], pair[0][1], pair[1][0], pair[1][1], pkt.protocol)

        if key in active_flows:
            cur = active_flows[key]
            if (pkt.timestamp_us - cur["last_ts"] > inactive_timeout_us) or (
                pkt.timestamp_us - cur["start_ts"] > active_timeout_us
            ):
                finished_flows.append(_finalize(cur))
                del active_flows[key]

        if key not in active_flows:
            seq_counter += 1
            active_flows[key] = {
                "5tuple": f"{pair[0][0]}:{pair[0][1]}-{pair[1][0]}:{pair[1][1]}-P{pkt.protocol}",
                "instance_id": seq_counter,
                "protocol": pkt.protocol,
                "init_src": (pkt.src_ip, pkt.src_port),
                "start_ts": pkt.timestamp_us,
                "last_ts": pkt.timestamp_us,
                "timestamps": [pkt.timestamp_us],
                "fwd_payloads": [pkt.payload_bytes],
                "bwd_payloads": [],
                "fwd_frames": [pkt.length_bytes],
                "bwd_frames": [],
                "fwd_hdrs": [pkt.header_bytes],
                "bwd_hdrs": [],
            }
        else:
            cur = active_flows[key]
            cur["last_ts"] = pkt.timestamp_us
            cur["timestamps"].append(pkt.timestamp_us)
            if (pkt.src_ip, pkt.src_port) == cur["init_src"]:
                cur["fwd_payloads"].append(pkt.payload_bytes)
                cur["fwd_frames"].append(pkt.length_bytes)
                cur["fwd_hdrs"].append(pkt.header_bytes)
            else:
                cur["bwd_payloads"].append(pkt.payload_bytes)
                cur["bwd_frames"].append(pkt.length_bytes)
                cur["bwd_hdrs"].append(pkt.header_bytes)

    for cur in active_flows.values():
        finished_flows.append(_finalize(cur))

    return pd.DataFrame(finished_flows)
