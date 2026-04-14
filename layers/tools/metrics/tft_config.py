"""Configuration for the Tools Failure Taxonomy (TFT) evaluation metric."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

KNOWN_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",
]

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SEMANTIC_SIMILARITY_THRESHOLD = 0.35
PARTIAL_RESULT_LENGTH_THRESHOLD = 80


@dataclass
class TFTConfig:
    api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    model: str = "nvidia/nemotron-3-super-120b-a12b:free"
    base_url: str = OPENROUTER_BASE_URL
    session_index: int = 0

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    semantic_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD
    partial_length_threshold: int = PARTIAL_RESULT_LENGTH_THRESHOLD

    skip_embedding: bool = False
    skip_llm: bool = False

    def __post_init__(self) -> None:
        if not self.skip_llm and not self.api_key:
            raise ValueError(
                "api_key is required for LLM-based failure detection. "
                "Pass it directly, set OPENROUTER_API_KEY, or set skip_llm=True "
                "to run rule-based and embedding checks only."
            )
        if not self.base_url:
            raise ValueError("base_url cannot be empty.")
        if self.session_index < 0:
            raise ValueError(
                f"session_index must be >= 0, got {self.session_index}."
            )
        if not (0.0 < self.semantic_threshold < 1.0):
            raise ValueError(
                f"semantic_threshold must be between 0 and 1, got {self.semantic_threshold}."
            )
