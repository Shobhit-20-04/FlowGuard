"""
FlowGuard Real-World Dataset Ingestion & Schema Mapping Library
==============================================================

Provides schema mappers, automated column normalization, and validation loaders
for benchmark intrusion detection datasets:
1. CIC-IDS2017 (Canadian Institute for Cybersecurity, UNB)
2. CSE-CIC-IDS2018 (Communications Security Establishment & CIC)

Real Dataset Ingestion Architecture:
------------------------------------
In academic network intrusion detection research, raw PCAP and CSV files from
CIC-IDS2017/2018 feature column variations, leading/trailing whitespace, non-UTF8 encodings,
and inconsistent label naming (e.g. 'Web Attack  Brute Force').
This module maps all raw variants to the canonical FlowGuard 80-feature schema,
strips socket identifiers to prevent shortcut learning, and ensures leak-free processing.
"""

import glob
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from flowguard.data.loader import FlowDataLoader
from flowguard.data.schema import IDENTIFIER_COLUMNS, RAW_COLUMN_MAP

logger = logging.getLogger(__name__)

# Expected raw CSV filenames for CIC-IDS2017
CIC_IDS_2017_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# Expected raw CSV filenames for CSE-CIC-IDS2018 (Official AWS S3 & legacy names)
CSE_CIC_IDS_2018_FILES = [
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
]

# Known attack substrings (including CIC authentic spellings such as 'infilteration')
KNOWN_ATTACK_KEYWORDS = (
    "dos",
    "ddos",
    "portscan",
    "bot",
    "infilteration",
    "infiltration",
    "web attack",
    "brute force",
    "bruteforce",
    "ftp-patator",
    "ssh-patator",
    "heartbleed",
    "sql injection",
    "xss",
    "hoic",
    "loic",
    "hulk",
    "goldeneye",
    "slowloris",
    "slowhttptest",
    "attack",
)

# Canonical label normalization mapping
LABEL_NORMALIZATION: Dict[str, str] = {
    "benign": "BENIGN",
    "dos": "ATTACK",
    "ddos": "ATTACK",
    "portscan": "ATTACK",
    "bot": "ATTACK",
    "infilteration": "ATTACK",
    "web attack": "ATTACK",
    "brute force": "ATTACK",
    "ftp-patator": "ATTACK",
    "ssh-patator": "ATTACK",
    "heartbleed": "ATTACK",
}


def normalize_raw_column_name(col: str) -> str:
    """
    Cleans leading/trailing whitespace, punctuation, and converts to canonical mapping.
    """
    clean_col = col.strip()
    # Check direct canonical mapping
    if clean_col in RAW_COLUMN_MAP:
        return RAW_COLUMN_MAP[clean_col]

    # Handle case-insensitive match
    for k, v in RAW_COLUMN_MAP.items():
        if clean_col.lower() == k.lower():
            return v

    # Fallback to snake_case
    snake = clean_col.lower().replace(" ", "_").replace("/", "_per_").replace("-", "_")
    return snake


def normalize_attack_label(raw_label: str) -> str:
    """
    Maps known attack/benign string labels into standardized 'BENIGN' or 'ATTACK'.
    Never silently maps missing or unknown labels to BENIGN or ATTACK; returns 'UNKNOWN'
    for unrecognized values so callers can audit/quarantine them explicitly.
    """
    if raw_label is None or (isinstance(raw_label, float) and np.isnan(raw_label)):
        return "UNKNOWN"
    lbl_clean = str(raw_label).strip().lower()
    if not lbl_clean or lbl_clean in ("nan", "none", "null", "label", "unknown"):
        return "UNKNOWN"
    if lbl_clean == "benign":
        return "BENIGN"
    if any(kw in lbl_clean for kw in KNOWN_ATTACK_KEYWORDS):
        return "ATTACK"
    return "UNKNOWN"


class RealDatasetPipeline:
    """
    Ingestion, validation, and preprocessing pipeline for real benchmark datasets.
    """
    def __init__(self, raw_data_dir: str = "data/raw", processed_dir: str = "data/processed"):
        self.raw_data_dir = raw_data_dir
        self.processed_dir = processed_dir

    def verify_dataset_availability(self, dataset_name: str = "cic-ids-2017") -> Dict[str, Any]:
        """
        Inspects raw_data_dir for the presence of exact expected dataset CSVs.
        Never marks a dataset available merely because an unrelated or empty CSV exists.
        """
        is_2017 = dataset_name.lower() in ["cic-ids-2017", "cicids2017"]
        expected = CIC_IDS_2017_FILES if is_2017 else CSE_CIC_IDS_2018_FILES
        expected_set = set(expected)

        if not os.path.exists(self.raw_data_dir):
            return {
                "available": False,
                "is_complete": False,
                "is_partial": False,
                "found_files": [],
                "missing_files": list(expected),
                "empty_files": [],
                "duplicate_files": [],
                "unexpected_csvs": [],
                "total_files_found": 0,
                "expected_count": len(expected),
                "dataset_name": dataset_name,
                "message": f"Raw data directory '{self.raw_data_dir}' does not exist.",
            }

        all_csvs = sorted(glob.glob(os.path.join(self.raw_data_dir, "**", "*.csv"), recursive=True))
        by_basename: Dict[str, List[str]] = {}
        empty_files: List[str] = []
        unexpected_csvs: List[str] = []

        for p in all_csvs:
            bname = os.path.basename(p)
            if os.path.getsize(p) == 0:
                empty_files.append(p)
                continue
            if bname in expected_set:
                by_basename.setdefault(bname, []).append(p)
            else:
                unexpected_csvs.append(p)

        found: List[str] = []
        missing: List[str] = []
        duplicate_files: List[str] = []

        for fname in expected:
            matches = by_basename.get(fname, [])
            if matches:
                found.append(matches[0])
                if len(matches) > 1:
                    duplicate_files.extend(matches[1:])
            else:
                missing.append(fname)

        is_complete = (len(found) == len(expected)) and (len(missing) == 0)
        is_partial = 0 < len(found) < len(expected)

        return {
            "available": len(found) > 0,
            "is_complete": is_complete,
            "is_partial": is_partial,
            "found_files": found,
            "missing_files": missing,
            "empty_files": empty_files,
            "duplicate_files": duplicate_files,
            "unexpected_csvs": unexpected_csvs,
            "total_files_found": len(found),
            "expected_count": len(expected),
            "dataset_name": dataset_name,
            "instructions": (
                "Download official CSVs from the University of New Brunswick (UNB) dataset repository: "
                "https://www.unb.ca/cic/datasets/ids-2017.html or https://www.unb.ca/cic/datasets/ids-2018.html "
                f"and extract them into '{os.path.abspath(self.raw_data_dir)}'."
            ),
        }

    def load_and_standardize_csv(
        self,
        file_path: str,
        n_rows: Optional[int] = None,
        drop_identifiers: bool = True,
        preserve_raw_label: bool = False,
        drop_unknown_labels: bool = True,
    ) -> pd.DataFrame:
        """
        Loads a single raw CSV file, strips embedded repeated header rows, normalizes
        header names, optionally strips socket identifiers, and harmonizes binary labels.
        Does NOT impute missing/infinite values prior to train/calib/test splitting
        (replaces Inf/-Inf with NaN so FlowDataPreprocessor fits medians strictly on Train).
        """
        # Try UTF-8 first, fallback to latin-1 / cp1252
        try:
            df = pd.read_csv(file_path, nrows=n_rows, encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, nrows=n_rows, encoding="latin-1", low_memory=False)

        # Normalize column names
        rename_map = {col: normalize_raw_column_name(col) for col in df.columns}
        df = df.rename(columns=rename_map)

        # Strip embedded repeated header rows (observed in CSE-CIC-IDS2018 CSVs)
        if "label" in df.columns:
            hdr_mask = df["label"].astype(str).str.strip().str.lower() == "label"
            if hdr_mask.any():
                logger.info(f"Stripped {int(hdr_mask.sum())} embedded header row(s) from {file_path}")
                df = df[~hdr_mask].copy()

            if preserve_raw_label:
                df["raw_label"] = df["label"].astype(str).str.strip()

            df["label"] = df["label"].apply(normalize_attack_label)
            if drop_unknown_labels:
                unk_mask = df["label"] == "UNKNOWN"
                if unk_mask.any():
                    logger.warning(f"Dropped {int(unk_mask.sum())} UNKNOWN/missing label row(s) from {file_path}")
                    df = df[~unk_mask].copy()

        # Drop socket identifiers to prevent shortcut learning
        if drop_identifiers:
            cols_to_drop = [c for c in df.columns if c in IDENTIFIER_COLUMNS]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)

        # Convert numeric columns safely without pre-split median imputation
        # (Uses is_numeric_dtype to handle pandas 3.x StringDtype as well as object)
        skip_cols = {"label", "raw_label", "timestamp"}
        for col in df.columns:
            if col not in skip_cols and not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        numeric_cols = [c for c in df.columns if c not in skip_cols and pd.api.types.is_numeric_dtype(df[c])]
        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

        return df

    def prepare_temporal_split(
        self,
        df: pd.DataFrame,
        save_to_disk: bool = True,
        output_dir: Optional[str] = None,
    ) -> Tuple[
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
    ]:
        """
        Protocol A: Temporal Generalization.
        Partitions flows chronologically (earliest -> train, middle -> calibration, latest -> test)
        via FlowDataLoader(split_strategy='chronological') and fits preprocessing strictly on Train.
        """
        target_dir = output_dir or self.processed_dir
        loader = FlowDataLoader(
            processed_dir=target_dir,
            split_strategy="chronological",
            random_seed=42,
        )
        return loader.process_and_partition(df, label_mode="binary", save_to_disk=save_to_disk)

    def prepare_unseen_attack_split(
        self,
        df: pd.DataFrame,
        held_out_attacks: List[str],
        random_seed: int = 42,
        save_to_disk: bool = True,
        output_dir: Optional[str] = None,
    ) -> Tuple[
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
    ]:
        """
        Protocol B: Unseen Attack Generalization.
        Holds out explicitly identified attack families (via `raw_label`) into Test,
        while splitting remaining Benign + seen-attack flows into Train / Calibration / Test.
        """
        if "raw_label" not in df.columns:
            raise ValueError("prepare_unseen_attack_split requires 'raw_label' column (pass preserve_raw_label=True).")

        held_set = {a.strip().lower() for a in held_out_attacks}
        raw_lower = df["raw_label"].astype(str).str.strip().str.lower()
        held_mask = raw_lower.isin(held_set)

        if not held_mask.any():
            raise ValueError(f"None of the held-out attacks {held_out_attacks} were found in raw_label.")

        df_held_attacks = df[held_mask].drop(columns=["raw_label"]).copy()
        df_seen = df[~held_mask].drop(columns=["raw_label"]).copy()

        # Split seen flows into Train (75%), Calibration (15%), and Benign-Test (10%)
        loader = FlowDataLoader(
            processed_dir=output_dir or self.processed_dir,
            train_ratio=0.75,
            calibration_ratio=0.15,
            test_ratio=0.10,
            random_seed=random_seed,
            split_strategy="stratified",
        )
        (X_tr, y_tr), (X_cal, y_cal), (X_te_seen, y_te_seen) = loader.process_and_partition(
            df_seen, label_mode="binary", save_to_disk=False
        )
        # Keep only Benign from seen test split so Test attacks are strictly unseen families
        benign_mask = y_te_seen == 0
        X_te_benign = X_te_seen[benign_mask]
        y_te_benign = y_te_seen[benign_mask]

        # Transform held-out unseen attack flows using Train-fitted preprocessor ONLY
        X_held_raw = df_held_attacks.drop(columns=["label"])
        y_held = loader.preprocessor.standardize_labels(df_held_attacks["label"], mode="binary")
        X_held_proc, _ = loader.preprocessor.transform(X_held_raw)

        X_test = pd.concat([X_te_benign, X_held_proc], axis=0, ignore_index=True)
        y_test = pd.concat([y_te_benign, y_held], axis=0, ignore_index=True)

        if save_to_disk:
            out_path = Path(output_dir or self.processed_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            train_df = X_tr.copy()
            train_df["target_label"] = y_tr.values
            cal_df = X_cal.copy()
            cal_df["target_label"] = y_cal.values
            test_df = X_test.copy()
            test_df["target_label"] = y_test.values
            train_df.to_parquet(out_path / "train.parquet", index=False)
            cal_df.to_parquet(out_path / "calibration.parquet", index=False)
            test_df.to_parquet(out_path / "test.parquet", index=False)

        return (X_tr, y_tr), (X_cal, y_cal), (X_test, y_test)

    def create_processed_benchmark_splits(
        self,
        sample_size_per_file: int = 5000,
        random_seed: int = 42,
    ) -> Tuple[
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
        Tuple[pd.DataFrame, pd.Series],
    ]:
        """
        Creates standardized train/calibration/test parquet files from available raw CSVs.
        If no raw CSVs are found, raises FileNotFoundError with download instructions.
        """
        status = self.verify_dataset_availability()
        if not status["available"]:
            raise FileNotFoundError(
                f"No real dataset CSV files found in '{self.raw_data_dir}'.\n{status['instructions']}"
            )

        dfs = []
        for fpath in status["found_files"]:
            logger.info(f"Loading and standardizing: {fpath}")
            df_slice = self.load_and_standardize_csv(fpath, n_rows=sample_size_per_file * 2)
            if len(df_slice) > sample_size_per_file:
                df_slice = df_slice.sample(n=sample_size_per_file, random_state=random_seed)
            dfs.append(df_slice)

        combined_df = pd.concat(dfs, axis=0, ignore_index=True)
        loader = FlowDataLoader(processed_dir=self.processed_dir, random_seed=random_seed)
        return loader.process_and_partition(combined_df, label_mode="binary", save_to_disk=True)
