"""
Regression tests for Task 4: Dataset Acquisition & Provenance Hardening.
"""

import io
from pathlib import Path

from scripts.acquire_datasets import (
    build_provenance_manifest,
    download_file_resumable,
    list_cse2018_s3_csvs,
)


class _FakeResp:
    def __init__(self, xml_bytes: bytes):
        self._buf = io.BytesIO(xml_bytes)

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_s3_listing_paginates_and_deduplicates():
    page1 = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>true</IsTruncated>
      <NextContinuationToken>tok_page_2</NextContinuationToken>
      <Contents><Key>Processed Traffic Data for ML Algorithms/day1.csv</Key><Size>200</Size><ETag>"e1"</ETag></Contents>
      <Contents><Key>Processed Traffic Data for ML Algorithms/ignore.txt</Key><Size>50</Size><ETag>"e0"</ETag></Contents>
    </ListBucketResult>"""

    page2 = b"""<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <IsTruncated>false</IsTruncated>
      <Contents><Key>Processed Traffic Data for ML Algorithms/day1.csv</Key><Size>200</Size><ETag>"e1"</ETag></Contents>
      <Contents><Key>Processed Traffic Data for ML Algorithms/day2.csv</Key><Size>100</Size><ETag>"e2"</ETag></Contents>
    </ListBucketResult>"""

    calls = []

    def fake_urlopen(url, timeout=30):
        calls.append(url)
        return _FakeResp(page2 if "continuation-token=tok_page_2" in url else page1)

    items = list_cse2018_s3_csvs(urlopen_fn=fake_urlopen)
    assert len(calls) == 2
    assert [it["filename"] for it in items] == ["day2.csv", "day1.csv"]


def test_existing_file_reports_local_hash_and_preserves_download_date(tmp_path):
    p = tmp_path / "sample.csv"
    p.write_text("col1,col2\n1,2\n", encoding="utf-8")
    res = download_file_resumable(
        {"filename": "sample.csv", "size_bytes": p.stat().st_size, "s3_uri": "s3://x", "https_url": "https://x"},
        tmp_path,
    )
    assert res["status"] == "ALREADY_EXISTS_SIZE_MATCHED_LOCAL_HASH"
    assert res["newly_downloaded"] is False
    assert len(res["local_sha256"]) == 64

    # Preserves existing download_date when rebuilding manifest
    manifest = tmp_path / "MANIFEST.csv"
    manifest.write_text(
        "dataset_name,official_source,download_date,original_archive_name,file_size_bytes,sha256_hash,extraction_location,license_citation,acquisition_status\n"
        "CSE-CIC-IDS2018,src,2026-12-01T17:54:34Z,Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv,107842858,abc,data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv,lic,VERIFIED_LOCAL_SHA256\n",
        encoding="utf-8",
    )
    rows = build_provenance_manifest(manifest_path=manifest)
    thu_rows = [
        r for r in rows
        if r["dataset_name"] == "CSE-CIC-IDS2018"
        and r["original_archive_name"] == "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv"
    ]
    assert len(thu_rows) == 1
    assert thu_rows[0]["download_date"] == "2026-12-01T17:54:34Z"
