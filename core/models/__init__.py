"""Shared model loaders for MASEF.

Houses :class:`ModelManager` (lazy-loading sentence/NLI/PVI/InfoGain models with
explicit VRAM lifecycle) so every layer can share the same instance via
:mod:`core.registry`.
"""

from core.models.model_manager import (
    DEFAULT_NLI_MODEL,
    DEFAULT_SENTENCE_MODEL,
    ModelManager,
    compute_safe_nli_batch,
    ensure_pvi_models,
    _force_free,
    _vram_report,
)

__all__ = [
    "DEFAULT_NLI_MODEL",
    "DEFAULT_SENTENCE_MODEL",
    "ModelManager",
    "compute_safe_nli_batch",
    "ensure_pvi_models",
    "_force_free",
    "_vram_report",
]