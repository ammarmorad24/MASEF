"""
Layers Configuration
====================
Centralized configuration for the layers evaluation module.
"""

import os

# OpenRouter API Configuration
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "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")
MODEL_NAME = os.environ.get("OPENROUTER_MODEL", "google/gemma-3-4b-it:free")

# Hallucination Detection Thresholds
SIMILARITY_THRESHOLD = 0.85  # Threshold for considering facts as duplicates (0-1)
GROUNDEDNESS_THRESHOLD = 0.7  # Threshold for considering a fact as grounded (0-1)

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Output Settings
DEFAULT_OUTPUT_DIR = "evaluation_output"
