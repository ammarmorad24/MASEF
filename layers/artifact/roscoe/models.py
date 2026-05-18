"""
ROSCOE Model Manager — backwards-compatibility shim.

The implementation lives at :mod:`core.models.model_manager` so every layer can
share the same lazy-loading / VRAM-aware manager via :mod:`core.registry`.
This module is kept as a thin re-export so existing imports such as::

    from layers.artifact.roscoe.models import (
        ModelManager, DEFAULT_SENTENCE_MODEL, DEFAULT_NLI_MODEL,
        compute_safe_nli_batch, _force_free,
    )

keep working unchanged.
"""

from core.models.model_manager import (
    DEFAULT_NLI_MODEL,
    DEFAULT_SENTENCE_MODEL,
    PVI_MODELS_DIR,
    ModelManager,
    compute_safe_nli_batch,
    ensure_pvi_models,
    _find_model_dir,
    _force_free,
    _vram_report,
)

__all__ = [
    "DEFAULT_NLI_MODEL",
    "DEFAULT_SENTENCE_MODEL",
    "ModelManager",
    "PVI_MODELS_DIR",
    "compute_safe_nli_batch",
    "ensure_pvi_models",
    "_find_model_dir",
    "_force_free",
    "_vram_report",
]