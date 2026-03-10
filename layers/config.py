"""
Layers Configuration
====================
Centralized configuration for the layers evaluation module.
"""

import os

# Fact Extraction Mode: 'llm' (uses gpt-oss-120 via OpenRouter)
EXTRACTION_MODE = "llm"

# LLM model for fact extraction (OpenRouter model identifier)
# Override via environment variable FACT_LLM_MODEL if needed
FACT_LLM_MODEL = os.environ.get("FACT_LLM_MODEL", "openai/gpt-oss-120b")

# Hallucination Detection Thresholds
SIMILARITY_THRESHOLD = 0.85  # Threshold for considering facts as duplicates (0-1)
GROUNDEDNESS_THRESHOLD = 0.7  # Threshold for considering a fact as grounded (0-1)

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Knowledge Graph Settings
KG_ENABLED = True
KG_CONFIDENCE_THRESHOLD = 0.5   # Minimum triplet confidence to include
KG_CONTRADICTION_MODE = "semantic" # "strict", "relaxed", or "semantic" value matching

# Output Settings
DEFAULT_OUTPUT_DIR = "evaluation_output"
DEFAULT_RUNS_DIR = "evaluation_output/runs"
