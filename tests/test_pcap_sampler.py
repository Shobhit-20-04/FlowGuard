"""
Tests for Physical PCAP Packet-Level Sampler & Timeout-Aware Flow Exporter.
Uses a minimal binary libpcap (.pcap) fixture generated in tmp_path.
"""

import socket
import struct
from pathlib import Path

import pytest

from flowguard.sampling.pcap_sampler import (
    export_bidirectional_flows,
    read_pcap_packets,
    sample_packets,
)


def _build_eth_ipv4_tcp_packet(src_ip: str, dst_ip: str, sport: int, dport: int, payload_len: int = 20) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    total_len = 20 + 20 + payload_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total_len, 1, 0, 64, 6, 0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack("!HHIIHHHH", sport, dport, 1, 1, 0x5010, 8192, 0, 0)
    return eth + ip_hdr + tcp_hdr + (b"A" * payload_len)


def _write_test_pcap(path: Path, pkt_specs) -> None:
    ghdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    with open(path, "wb") as f:
        f.write(ghdr)
        for ts_sec, ts_usec, raw in pkt_specs:
            phdr = struct.pack("<IIII", ts_sec, ts_usec, len(raw), len(raw))
            f.write(phdr + raw)


def test_pcap_reader_and_physical_samplers(tmp_path):
    pcap_path = tmp_path / "fixture.pcap"
    specs = []
    # 20 forward + 10 backward packets over 5 seconds
    for i in range(20):
        specs.append((1000 + i // 4, (i % 4) * 200_000, _build_eth_ipv4_tcp_packet("10.0.0.1", "10.0.0.2", 50000, 80, 40)))
    for i in range(10):
        specs.append((1000 + i // 2, (i % 2) * 300_000, _build_eth_ipv4_tcp_packet("10.0.0.2", "10.0.0.1", 80, 50000, 80)))
    _write_test_pcap(pcap_path, specs)

    meta, pkts = read_pcap_packets(pcap_path)
    assert meta["linktype"] == 1
    assert len(pkts) == 30

    # Periodic 1-in-5 retains exactly 6 packets
    per = sample_packets(pkts, mechanism="periodic", periodic_interval=5, seed=42)
    assert len(per) == 6

    # Bernoulli, asymmetric, and Gilbert-Elliott execute deterministically
    b1 = sample_packets(pkts, mechanism="bernoulli", sampling_rate=0.5, seed=42)
    b2 = sample_packets(pkts, mechanism="bernoulli", sampling_rate=0.5, seed=42)
    assert len(b1) == len(b2) and 0 < len(b1) < 30

    asym = sample_packets(pkts, mechanism="asymmetric", forward_rate=1.0, backward_rate=0.0001, seed=42)
    assert len(asym) >= 20

    ge = sample_packets(pkts, mechanism="gilbert_elliott", loss_rate=0.2, burst_length=3.0, seed=42)
    assert 0 <= len(ge) <= 30


def test_exporter_inactive_timeout_flow_splitting(tmp_path):
    pcap_path = tmp_path / "split.pcap"
    # Two packets on same 5-tuple separated by 20 seconds (> 15s inactive timeout)
    raw = _build_eth_ipv4_tcp_packet("10.0.0.1", "10.0.0.2", 12345, 443, 20)
    _write_test_pcap(pcap_path, [(100, 0, raw), (120, 0, raw)])

    _, pkts = read_pcap_packets(pcap_path)
    df_flows = export_bidirectional_flows(pkts, inactive_timeout_us=15_000_000.0)
    assert len(df_flows) == 2
