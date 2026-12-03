"""
FlowGuard Model Zoo & Baselines
===============================

Base classifiers (LightGBM, Random Forest, XGBoost) and comparative baselines:
- B1: Oblivious Model
- B2: Missing Feature Imputation
- B3: Multi-Rate Sampling-Augmented Training
- B4: Traditional Deep Uncertainty
- Lifecycle: ModelArtifactBundle, central loader, and schema validation
"""

from flowguard.models.base_classifier import BaseIntrusionClassifier
from flowguard.models.baselines import (
    DeepEnsembleUncertaintyBaseline,
    DeterministicRescalingBaseline,
    ImputationBaseline,
    MICEImputationBaseline,
    ObliviousBaseline,
    SamplingAugmentedBaseline,
    TreeEnsembleUncertaintyBaseline,
)
from flowguard.models.lifecycle import (
    ModelArtifactBundle,
    create_model_artifact_bundle,
)

__all__ = [
    "BaseIntrusionClassifier",
    "ObliviousBaseline",
    "ImputationBaseline",
    "DeterministicRescalingBaseline",
    "MICEImputationBaseline",
    "SamplingAugmentedBaseline",
    "DeepEnsembleUncertaintyBaseline",
    "TreeEnsembleUncertaintyBaseline",
    "ModelArtifactBundle",
    "create_model_artifact_bundle",
]
