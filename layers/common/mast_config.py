"""Configuration for the MAST evaluation metric."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

KNOWN_MODELS = [
    "openai/o1-mini",
    "openai/o1",
    "openai/gpt-4o",
    "openai/gpt-4-turbo",
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3-opus",
    "anthropic/claude-3-haiku",
    "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.1-405b-instruct",
    "mistralai/mistral-large",
]


@dataclass
class MASTConfig:
    api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    model: str = "nvidia/nemotron-3-super-120b-a12b:free"
    base_url: str = OPENROUTER_BASE_URL
    session_index: int = 0

    def __post_init__(self):
        if not self.api_key:
            raise ValueError(
                "api_key is required. "
                "Pass it directly or set OPENROUTER_API_KEY (or OPENAI_API_KEY)."
            )
        if not self.base_url:
            raise ValueError("base_url cannot be empty.")
        if self.session_index < 0:
            raise ValueError(
                f"session_index must be >= 0, got {self.session_index}."
            )
