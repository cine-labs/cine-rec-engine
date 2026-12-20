"""Layers: extension points a deployment enables by name (docs/rfc-layers.md).

A layer adds features, recall channels, Enrichers, Rerankers or embedding
spaces without touching the core. Nothing loads on its own — see
`registry` for the three ways to enable one.
"""

from .api import (
    API_VERSION,
    EmbeddingSpace,
    Enricher,
    Entity,
    FeatureProvider,
    FeatureSpec,
    Job,
    Layer,
    LayerBase,
    LayerContext,
    LayerError,
    Migration,
    PairInputs,
    PairwiseFeature,
    RecallChannel,
    Recalled,
    Reranker,
)
from .features import BoundProvider, FeatureSpace
from .remote import RemoteError, RemoteLayer
from .registry import (
    BoundLayer,
    LayerProblem,
    LayerRegistry,
    build_registry,
    register,
    reset_registered,
)
from .runtime import LayerRuntime, LayerValueError, json_safe

__all__ = [
    "API_VERSION",
    "BoundLayer",
    "EmbeddingSpace",
    "BoundProvider",
    "Enricher",
    "Entity",
    "FeatureProvider",
    "FeatureSpace",
    "FeatureSpec",
    "Job",
    "Layer",
    "LayerBase",
    "LayerContext",
    "LayerError",
    "LayerProblem",
    "LayerRegistry",
    "LayerRuntime",
    "LayerValueError",
    "Migration",
    "PairInputs",
    "PairwiseFeature",
    "RecallChannel",
    "Recalled",
    "RemoteError",
    "RemoteLayer",
    "Reranker",
    "build_registry",
    "json_safe",
    "register",
    "reset_registered",
]
