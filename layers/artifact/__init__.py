# Artifact Layer
# ==============
# Trace-direct claim extraction, ROSCOE reasoning metrics,
# code evaluation, and format compliance from MAS traces.

from layers.artifact.models import (
    ArtifactInteraction,
    SessionArtifactView,
    ArtifactLayerResult,
)
from layers.artifact.processing import ArtifactLayerParser
from layers.artifact.metrics import RoscoeFactScorer
from layers.artifact.roscoe import extract_claims_from_traces, compute_trace_metrics

__all__ = [
    "ArtifactInteraction",
    "SessionArtifactView",
    "ArtifactLayerResult",
    "ArtifactLayerParser",
    "RoscoeFactScorer",
    "extract_claims_from_traces",
    "compute_trace_metrics",
]
