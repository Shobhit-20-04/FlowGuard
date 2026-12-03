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
    # Verify L4 payload bytes vs frame bytes
    assert df_flows["total_fwd_bytes"].iloc[0] == 20
    assert df_flows["total_fwd_frame_bytes"].iloc[0] == 74
    assert df_flows["fwd_header_len"].iloc[0] == 40


def _build_vlan_ipv4_udp_packet(src_ip: str, dst_ip: str, sport: int, dport: int, payload_len: int = 16) -> bytes:
    eth_vlan = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x81\x00\x00\x64\x08\x00"
    total_len = 20 + 8 + payload_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total_len, 2, 0, 64, 17, 0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    udp_hdr = struct.pack("!HHHH", sport, dport, 8 + payload_len, 0)
    return eth_vlan + ip_hdr + udp_hdr + (b"U" * payload_len)


def _build_arp_packet() -> bytes:
    return b"\xff\xff\xff\xff\xff\xff\x66\x77\x88\x99\xaa\xbb\x08\x06" + (b"\x00" * 28)


def _build_ipv4_fragment_packet(src_ip: str, dst_ip: str) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 48, 3, 0x0001, 64, 6, 0,  # fragment offset != 0
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return eth + ip_hdr + (b"\x00" * 28)


def _build_icmp_packet(src_ip: str, dst_ip: str) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 28, 4, 0, 64, 1, 0,  # proto=1 (ICMP)
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    return eth + ip_hdr + (b"\x08\x00\x00\x00\x00\x01\x00\x01")


def test_unsupported_protocols_rejected_without_fake_flows(tmp_path):
    pcap_path = tmp_path / "mixed_protocols.pcap"
    specs = [
        (100, 0, _build_vlan_ipv4_udp_packet("10.1.0.1", "10.1.0.2", 5353, 53, 16)),
        (100, 1000, _build_arp_packet()),
        (100, 2000, _build_ipv4_fragment_packet("10.1.0.1", "10.1.0.2")),
        (100, 3000, _build_icmp_packet("10.1.0.1", "10.1.0.2")),
    ]
    _write_test_pcap(pcap_path, specs)

    meta, pkts = read_pcap_packets(pcap_path)
    assert meta["total_packets_read"] == 4
    assert meta["accepted_packets"] == 1
    assert meta["vlan_packets_parsed"] == 1
    assert meta["rejected_non_ipv4"] == 1
    assert meta["fragmented_packets_skipped"] == 1
    assert meta["rejected_non_tcp_udp"] == 1
    assert len(pkts) == 1
    assert pkts[0].protocol == 17
    assert pkts[0].payload_bytes == 16

    df_flows = export_bidirectional_flows(pkts)
    assert len(df_flows) == 1
    assert not df_flows["flow_5tuple"].str.contains("0.0.0.0").any()


def test_pcapng_rejected_explicitly(tmp_path):
    pcapng_path = tmp_path / "capture.pcapng"
    pcapng_path.write_bytes(struct.pack("<I", 0x0A0D0D0A) + (b"\x00" * 24))
    with pytest.raises(ValueError, match="PCAPNG"):
        read_pcap_packets(pcapng_path)


def test_evaluate_pcap_file_end_to_end_on_controlled_fixture(tmp_path):
    from experiments.run_pcap_validation import evaluate_pcap_file

    pcap_path = tmp_path / "multi_flow.pcap"
    specs = []
    # Flow 1: 12 fwd + 8 bwd TCP packets
    for i in range(12):
        specs.append((1000, i * 50_000, _build_eth_ipv4_tcp_packet("192.168.1.10", "192.168.1.20", 40001, 443, 50)))
    for i in range(8):
        specs.append((1000, i * 60_000 + 10_000, _build_eth_ipv4_tcp_packet("192.168.1.20", "192.168.1.10", 443, 40001, 100)))
    # Flow 2: 10 fwd UDP packets via VLAN
    for i in range(10):
        specs.append((1001, i * 40_000, _build_vlan_ipv4_udp_packet("192.168.1.11", "8.8.8.8", 55000, 53, 32)))
    _write_test_pcap(pcap_path, specs)

    res = evaluate_pcap_file(pcap_path, seed=42)
    assert set(res.keys()) == {"packet_metrics", "flow_matching", "reconstruction", "parser_meta"}
    assert len(res["packet_metrics"]) == 5
    assert len(res["flow_matching"]) == 5
    assert len(res["reconstruction"]) == 25
    assert res["parser_meta"]["accepted_packets"].iloc[0] == 30
    assert (res["flow_matching"]["original_flows"] == 2).all()


def test_empty_capture_and_out_of_order_and_truncated_and_ipv6(tmp_path):
    # 1. Empty capture (valid global header, 0 packets)
    empty_p = tmp_path / "empty.pcap"
    _write_test_pcap(empty_p, [])
    meta_e, pkts_e = read_pcap_packets(empty_p)
    assert meta_e["total_packets_read"] == 0
    assert len(pkts_e) == 0
    assert export_bidirectional_flows(pkts_e).empty

    # 2. Out-of-order packets sorted cleanly by timestamp_us -> non-negative flow_duration
    ooo_p = tmp_path / "ooo.pcap"
    pkt_raw = _build_eth_ipv4_tcp_packet("10.0.0.1", "10.0.0.2", 5000, 80, 10)
    _write_test_pcap(ooo_p, [(200, 0, pkt_raw), (100, 0, pkt_raw)])
    _, pkts_ooo = read_pcap_packets(ooo_p)
    df_ooo = export_bidirectional_flows(pkts_ooo, inactive_timeout_us=120_000_000.0)
    assert len(df_ooo) == 1
    assert df_ooo["flow_duration"].iloc[0] == 100_000_000.0

    # 3. IPv6 rejected cleanly + truncated trailing record tracked
    ipv6_eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x86\xdd" + (b"\x60" + b"\x00" * 39)
    trunc_p = tmp_path / "trunc_ipv6.pcap"
    _write_test_pcap(trunc_p, [(10, 0, ipv6_eth)])
    with open(trunc_p, "ab") as f:
        f.write(b"\x01\x02\x03\x04")  # partial packet header
    meta_t, pkts_t = read_pcap_packets(trunc_p)
    assert meta_t["rejected_non_ipv4"] == 1
    assert meta_t["truncated_trailing_records"] == 1
    assert len(pkts_t) == 0

    # 4. Non-Ethernet linktype rejected cleanly
    raw_link_p = tmp_path / "raw_link.pcap"
    ghdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 101)  # LINKTYPE_RAW=101
    phdr = struct.pack("<IIII", 1, 0, len(pkt_raw), len(pkt_raw))
    raw_link_p.write_bytes(ghdr + phdr + pkt_raw)
    meta_l, pkts_l = read_pcap_packets(raw_link_p)
    assert meta_l["rejected_non_ethernet"] == 1
    assert len(pkts_l) == 0


