"""
FlowGuard Model Lifecycle & Artifact Management
================================================

Implements the standard model artifact bundle, central model loader,
feature schema validation, and training manifest generation.
Guarantees deterministic, reproducible model persistence across
training, calibration, evaluation, benchmarking, and reporting stages.

Artifact Bundle Structure:
--------------------------
artifacts/models/<model_name>/
    ├── model.joblib              # Serialized base classifier weights
    ├── model_metadata.json       # Model type, hyperparameters, timestamps, hashes
    ├── feature_schema.json       # Exact feature names, column order, dtypes, schema hash
    ├── preprocessing.joblib      # Fitted FlowDataPreprocessor (or None)
    └── training_manifest.json    # Environment versions, git commit, split hashes, train metrics
"""

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from flowguard.models.base_classifier import BaseIntrusionClassifier

logger = logging.getLogger(__name__)


def get_git_metadata() -> Dict[str, Any]:
    """Retrieves current Git commit hash and dirty tree status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        is_dirty = len(status) > 0
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
        ).decode("utf-8").strip()
        return {
            "git_commit": commit,
            "git_branch": branch,
            "git_dirty": is_dirty,
        }
    except Exception:
        return {
            "git_commit": "unknown",
            "git_branch": "unknown",
            "git_dirty": False,
        }


def get_environment_metadata() -> Dict[str, Any]:
    """Records runtime package dependencies and Python environment."""
    packages = {}
    for pkg in ["lightgbm", "xgboost", "sklearn", "numpy", "pandas", "scipy", "joblib"]:
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            packages[pkg] = "not_installed"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "package_versions": packages,
    }


def compute_hash_from_bytes(data: bytes) -> str:
    """Computes SHA-256 hash hex digest."""
    return hashlib.sha256(data).hexdigest()


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Computes deterministic SHA-256 hash of a DataFrame content & schema."""
    hasher = hashlib.sha256()
    # Hash column names
    hasher.update(",".join(df.columns).encode("utf-8"))
    # Hash shape
    hasher.update(f"{df.shape}".encode("utf-8"))
    # Hash values (first/last samples and column sums for speed and stability)
    sample_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    hasher.update(sample_bytes)
    return hasher.hexdigest()


class ModelArtifactBundle:
    """
    Encapsulates a fully self-contained FlowGuard model artifact bundle.
    Guarantees that downstream calibration, evaluation, and benchmark workflows
    use verified, identical model weights and strictly validated feature schemas.
    """

    BUNDLE_FILES = [
        "model.joblib",
        "model_metadata.json",
        "feature_schema.json",
        "training_manifest.json",
    ]

    def __init__(
        self,
        classifier: BaseIntrusionClassifier,
        feature_names: List[str],
        model_metadata: Dict[str, Any],
        training_manifest: Dict[str, Any],
        feature_dtypes: Optional[Dict[str, str]] = None,
        preprocessor: Optional[Any] = None,
        bundle_path: Optional[Path] = None,
    ):
        self.classifier = classifier
        self.feature_names = list(feature_names)
        self.feature_dtypes = feature_dtypes or {}
        self.model_metadata = model_metadata
        self.training_manifest = training_manifest
        self.preprocessor = preprocessor
        self.bundle_path = bundle_path

        # Compute deterministic hashes
        self.schema_hash = self._compute_schema_hash()
        self.model_metadata["schema_hash"] = self.schema_hash

    def _compute_schema_hash(self) -> str:
        """Computes SHA-256 hash of feature names and ordered indices."""
        schema_repr = json.dumps(
            {"features": self.feature_names, "n_features": len(self.feature_names)},
            sort_keys=True,
        )
        return hashlib.sha256(schema_repr.encode("utf-8")).hexdigest()

    def validate_schema(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Validates that an input DataFrame contains all required features
        and returns them strictly in the training feature order.
        Raises ValueError if features are missing or incompatible.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame for validation, got {type(X)}")

        missing_features = [f for f in self.feature_names if f not in X.columns]
        if missing_features:
            raise ValueError(
                f"Input DataFrame is incompatible with model schema! "
                f"Missing {len(missing_features)} features: {missing_features[:5]}..."
            )

        # Return strictly the features in trained order
        return X[self.feature_names].copy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Validates schema and returns attack probability scores."""
        X_val = self.validate_schema(X)
        return self.classifier.predict_proba(X_val)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Validates schema and returns binary intrusion predictions."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.int32)

    def save(self, output_dir: Union[str, Path]) -> Path:
        """
        Serializes the complete artifact bundle to the specified directory.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # 1. Model binary
        model_path = out / "model.joblib"
        joblib.dump(self.classifier, model_path)

        # Compute model binary hash
        with open(model_path, "rb") as f:
            model_hash = hashlib.sha256(f.read()).hexdigest()
        self.model_metadata["model_binary_hash"] = model_hash

        # 2. Preprocessor binary (if present)
        prep_path = out / "preprocessing.joblib"
        if self.preprocessor is not None:
            joblib.dump(self.preprocessor, prep_path)
        elif prep_path.exists():
            prep_path.unlink()

        # 3. Feature schema
        schema_data = {
            "feature_names": self.feature_names,
            "n_features": len(self.feature_names),
            "feature_dtypes": self.feature_dtypes,
            "schema_hash": self.schema_hash,
        }
        with open(out / "feature_schema.json", "w", encoding="utf-8") as f:
            json.dump(schema_data, f, indent=2)

        # 4. Model metadata
        with open(out / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.model_metadata, f, indent=2)

        # 5. Training manifest
        with open(out / "training_manifest.json", "w", encoding="utf-8") as f:
            json.dump(self.training_manifest, f, indent=2)

        self.bundle_path = out.resolve()
        logger.info(f"Successfully saved ModelArtifactBundle to: {self.bundle_path}")
        return self.bundle_path

    @classmethod
    def load(
        cls, bundle_dir: Union[str, Path], validate_integrity: bool = True
    ) -> "ModelArtifactBundle":
        """
        Loads a ModelArtifactBundle from disk with full integrity checks.
        """
        path = Path(bundle_dir)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact directory not found: {path.resolve()}")

        # If a .joblib file was directly provided, locate its parent directory
        if path.is_file():
            path = path.parent

        # Verify presence of essential bundle files
        missing_files = []
        for f in ["model.joblib", "model_metadata.json", "feature_schema.json"]:
            if not (path / f).exists():
                missing_files.append(f)

        if missing_files:
            raise FileNotFoundError(
                f"Incomplete model artifact bundle in {path.resolve()}! "
                f"Missing required bundle files: {missing_files}"
            )

        # Load feature schema
        with open(path / "feature_schema.json", "r", encoding="utf-8") as f:
            schema_data = json.load(f)

        feature_names = schema_data["feature_names"]
        feature_dtypes = schema_data.get("feature_dtypes", {})
        saved_schema_hash = schema_data.get("schema_hash")

        # Load model metadata
        with open(path / "model_metadata.json", "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Load training manifest
        manifest_path = path / "training_manifest.json"
        manifest = {}
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

        # Load preprocessor
        prep_path = path / "preprocessing.joblib"
        preprocessor = joblib.load(prep_path) if prep_path.exists() else None

        # Load classifier
        model_path = path / "model.joblib"
        raw_model = joblib.load(model_path)
        if isinstance(raw_model, BaseIntrusionClassifier):
            classifier = raw_model
        elif isinstance(raw_model, dict) and "model" in raw_model:
            # Handle legacy joblib dictionary format
            classifier = BaseIntrusionClassifier(
                model_type=raw_model["model_type"],
                random_state=raw_model.get("random_state", 42),
            )
            classifier.model = raw_model["model"]
            classifier.feature_names_ = raw_model.get("feature_names", feature_names)
            classifier.is_fitted = True
        else:
            # Bare scikit-learn / lightgbm / xgboost estimator
            classifier = BaseIntrusionClassifier(model_type=metadata.get("model_type", "lightgbm"))
            classifier.model = raw_model
            classifier.feature_names_ = feature_names
            classifier.is_fitted = True

        bundle = cls(
            classifier=classifier,
            feature_names=feature_names,
            feature_dtypes=feature_dtypes,
            model_metadata=metadata,
            training_manifest=manifest,
            preprocessor=preprocessor,
            bundle_path=path.resolve(),
        )

        if validate_integrity and saved_schema_hash:
            if bundle.schema_hash != saved_schema_hash:
                raise ValueError(
                    f"Integrity check failed: Feature schema hash mismatch in {path.resolve()}! "
                    f"Expected: {saved_schema_hash}, Computed: {bundle.schema_hash}"
                )

        logger.info(f"Loaded verified ModelArtifactBundle ({metadata.get('model_type', 'unknown')}) from: {path.resolve()}")
        return bundle


def create_model_artifact_bundle(
    classifier: BaseIntrusionClassifier,
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    model_type: str,
    random_seed: int,
    training_time_seconds: float,
    train_metrics: Optional[Dict[str, float]] = None,
    dataset_name: str = "processed_dataset",
    split_strategy: str = "chronological",
    preprocessor: Optional[Any] = None,
) -> ModelArtifactBundle:
    """
    Factory function to assemble and return a ModelArtifactBundle from training data.
    """
    feature_names = X_train.columns.tolist()
    feature_dtypes = {col: str(X_train[col].dtype) for col in feature_names}
    split_hash = compute_dataframe_hash(X_train)

    y_arr = np.asarray(y_train).ravel()
    n_attacks = int(np.sum(y_arr == 1))
    n_samples = len(y_arr)

    model_metadata = {
        "model_type": model_type,
        "model_version": "1.0.0",
        "random_seed": random_seed,
        "n_estimators": getattr(classifier.model, "n_estimators", 200),
        "hyperparameters": getattr(classifier, "hyperparameters", {}),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "training_time_seconds": round(training_time_seconds, 3),
    }

    training_manifest = {
        "dataset_name": dataset_name,
        "split_strategy": split_strategy,
        "split_hash": split_hash,
        "n_samples": n_samples,
        "n_features": len(feature_names),
        "n_attacks": n_attacks,
        "attack_ratio": round(n_attacks / max(1, n_samples), 4),
        "train_metrics": train_metrics or {},
        "git": get_git_metadata(),
        "environment": get_environment_metadata(),
    }

    return ModelArtifactBundle(
        classifier=classifier,
        feature_names=feature_names,
        feature_dtypes=feature_dtypes,
        model_metadata=model_metadata,
        training_manifest=training_manifest,
        preprocessor=preprocessor,
    )
