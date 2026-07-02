"""Configuration for the Tools Failure Taxonomy (TFT) evaluation metric.

After the model-registry refactor TFT no longer owns its own LLM / embedder.
``TFTConfig`` is now just  skip flags + optional CLI overrides for
the judge LLM (kept so ``python -m layers.tools.metrics.tft --api-key ...``
keeps working). When the override fields are ``None`` the metric uses
:func:`core.registry.get_registry` for both the judge LLM (role ``"tft"``) and
the sentence embedder.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TFTConfig:
    """Per-run knobs for the TFT metric."""

    session_index: int = 0

    # Flag for offline / rule-only runs
    skip_llm: bool = False

    # Legacy CLI overrides — kept for backwards compatibility with the
    # ``python -m layers.tools.metrics.tft`` entry point. When any of these
    # is set the metric builds a one-off OpenAI client instead of using the
    # shared MASEF judge from the registry.
    judge_model: str | None = None
    judge_api_key: str | None = None
    judge_base_url: str | None = None

    # Optional embedding-model override (CLI compat). ``None`` → registry.
    embedding_model: str | None = None

    def __post_init__(self) -> None:
        if self.session_index < 0:
            raise ValueError(
                f"session_index must be >= 0, got {self.session_index}."
            )

    @property
    def has_legacy_judge_override(self) -> bool:
        """True if any judge-override CLI flag was supplied."""
        return bool(
            self.judge_model or self.judge_api_key or self.judge_base_url
        )