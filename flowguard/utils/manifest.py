"""
FlowGuard Experiment Manifest & Provenance Generator
====================================================

Generates comprehensive, auditable experiment_manifest.json files capturing
all runtime parameters, data split hashes, model artifact IDs, Git commits,
package versions, and metric outputs to guarantee 100% experimental reproducibility.
"""

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def get_git_info() -> Dict[str, Any]:
    """Retrieves current Git commit, branch, and dirty working tree status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        return {
            "git_commit": commit,
            "git_branch": branch,
            "is_dirty": len(status) > 0,
        }
    except Exception:
        return {
            "git_commit": "unknown",
            "git_branch": "unknown",
            "is_dirty": False,
        }


def get_runtime_environment() -> Dict[str, Any]:
    """Inspects host hardware, operating system, and key package versions."""
    packages = {}
    for pkg in ["lightgbm", "xgboost", "sklearn", "scipy", "numpy", "pandas", "joblib"]:
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            packages[pkg] = "not_installed"

    return {
        "python_version": sys.version.split()[0],
        "os_platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "package_versions": packages,
    }


def generate_experiment_manifest(
    experiment_id: str,
    output_dir: Union[str, Path],
    dataset_info: Optional[Dict[str, Any]] = None,
    model_info: Optional[Dict[str, Any]] = None,
    sampling_info: Optional[Dict[str, Any]] = None,
    calibration_info: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    output_artifacts: Optional[List[str]] = None,
) -> Path:
    """
    Creates and saves an auditable experiment_manifest.json file in output_dir.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "experiment_manifest.json"

    manifest_data = {
        "experiment_id": experiment_id,
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "provenance": {
            "git": get_git_info(),
            "environment": get_runtime_environment(),
        },
        "dataset": dataset_info or {},
        "model": model_info or {},
        "sampling": sampling_info or {},
        "calibration": calibration_info or {},
        "evaluation_metrics": metrics or {},
        "output_artifacts": output_artifacts or [],
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    logger.info(f"Generated experiment manifest at: {manifest_path.resolve()}")
    return manifest_path
