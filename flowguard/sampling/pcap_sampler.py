"""
FlowGuard Physical PCAP Packet-Level Sampler & Timeout-Aware Flow Exporter
==========================================================================

Zero-dependency pure-Python libpcap (.pcap) parser, packet-level sampler
(Bernoulli, Periodic, Asymmetric Directional, Gilbert-Elliott burst loss),
and bidirectional flow exporter with configurable active/inactive timeouts.

Note: Does NOT alter original PCAP files. Supports Mode 1 (export-visible flows)
and Mode 2 (externally known original flow population matching).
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
    length_bytes: int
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
    """Reads standard libpcap (.pcap) Ethernet/IPv4/TCP/UDP packets."""
    with open(pcap_path, "rb") as f:
        ghdr = f.read(PCAP_GLOBAL_HDR_LEN)
        if len(ghdr) < PCAP_GLOBAL_HDR_LEN:
            raise ValueError(f"Truncated PCAP global header in {pcap_path}")

        magic_le = struct.unpack("<I", ghdr[:4])[0]
        if magic_le == 0xA1B2C3D4:
            endian = "<"
            ts_scale = 1.0
        elif magic_le == 0xD4C3B2A1:
            endian = ">"
            ts_scale = 1.0
        elif magic_le == 0xA1B23C4D:
            endian = "<"
            ts_scale = 1e-3
        else:
            raise ValueError(f"Unsupported PCAP magic 0x{magic_le:08x} in {pcap_path}")

        ver_maj, ver_min, _, _, snaplen, linktype = struct.unpack(endian + "HHIIII", ghdr[4:])
        meta = {
            "version": f"{ver_maj}.{ver_min}",
            "snaplen": snaplen,
            "linktype": linktype,
            "file_size_bytes": pcap_path.stat().st_size,
        }

        packets: List[ParsedPacket] = []
        while True:
            phdr = f.read(PCAP_PKT_HDR_LEN)
            if not phdr:
                break
            if len(phdr) < PCAP_PKT_HDR_LEN:
                break  # Truncated trailing packet header
            ts_sec, ts_sub, incl_len, orig_len = struct.unpack(endian + "IIII", phdr)
            payload = f.read(incl_len)
            if len(payload) < incl_len:
                break  # Truncated packet body

            ts_us = ts_sec * 1e6 + ts_sub * ts_scale
            # Parse Ethernet (14 bytes) + IPv4 (20+ bytes)
            src_ip, dst_ip, proto, sport, dport, flags = "0.0.0.0", "0.0.0.0", 0, 0, 0, 0
            if linktype == 1 and len(payload) >= 34:
                eth_type = struct.unpack("!H", payload[12:14])[0]
                if eth_type == 0x0800:  # IPv4
                    ip_off = 14
                    ihl = (payload[ip_off] & 0x0F) * 4
                    proto = payload[ip_off + 9]
                    src_ip = ".".join(str(b) for b in payload[ip_off + 12: ip_off + 16])
                    dst_ip = ".".join(str(b) for b in payload[ip_off + 16: ip_off + 20])
                    l4_off = ip_off + ihl
                    if proto in (6, 17) and len(payload) >= l4_off + 4:
                        sport, dport = struct.unpack("!HH", payload[l4_off: l4_off + 4])
                    if proto == 6 and len(payload) >= l4_off + 14:
                        flags = payload[l4_off + 13]

            packets.append(
                ParsedPacket(
                    timestamp_us=ts_us,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=sport,
                    dst_port=dport,
                    protocol=proto,
                    length_bytes=orig_len,
                    tcp_flags=flags,
                    raw_header=phdr,
                    raw_payload=payload,
                )
            )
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
    Explicitly models flow splitting caused by sampling-induced inter-packet gaps.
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
        n_fwd = len(f["fwd_lens"])
        n_bwd = len(f["bwd_lens"])
        b_fwd = float(sum(f["fwd_lens"]))
        b_bwd = float(sum(f["bwd_lens"]))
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
            "flow_iat_mean": float(np.mean(iats)),
            "flow_iat_std": float(np.std(iats)) if len(iats) > 1 else 0.0,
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
                "fwd_lens": [pkt.length_bytes],
                "bwd_lens": [],
            }
        else:
            cur = active_flows[key]
            cur["last_ts"] = pkt.timestamp_us
            cur["timestamps"].append(pkt.timestamp_us)
            if (pkt.src_ip, pkt.src_port) == cur["init_src"]:
                cur["fwd_lens"].append(pkt.length_bytes)
            else:
                cur["bwd_lens"].append(pkt.length_bytes)

    for cur in active_flows.values():
        finished_flows.append(_finalize(cur))

    return pd.DataFrame(finished_flows)
