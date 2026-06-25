"""
Layers Configuration
====================
Centralized configuration for the layers evaluation module.
"""

import os

from core.llm import DEFAULT_MODEL

# Fact Extraction Mode: 'llm' (uses Nemotron via OpenRouter)
EXTRACTION_MODE = "llm"

# LLM model for fact extraction. Defaults to the project-wide DEFAULT_MODEL.
# Override via environment variable FACT_LLM_MODEL if needed.
FACT_LLM_MODEL = os.environ.get("FACT_LLM_MODEL", DEFAULT_MODEL)

# Hallucination Detection Thresholds
SIMILARITY_THRESHOLD = 0.85  # Threshold for considering facts as duplicates (0-1)
GROUNDEDNESS_THRESHOLD = 0.7  # Threshold for considering a fact as grounded (0-1)

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Knowledge Graph Settings
KG_ENABLED = True
KG_CONFIDENCE_THRESHOLD = 0.5   # Minimum triplet confidence to include
KG_CONTRADICTION_MODE = "semantic" # "strict", "relaxed", or "semantic" value matching

# Code Evaluation Settings
CODE_EVAL_MODEL = os.environ.get("CODE_EVAL_MODEL", DEFAULT_MODEL)
CODE_EVAL_JUDGE_TEMPERATURE = 0.0
CODE_EVAL_TEST_TEMPERATURE = 0.2
CODE_EVAL_MAX_CODE_LENGTH = 5000
CODE_EVAL_TEST_TIMEOUT = 30  # seconds
CODE_EVAL_SUPPORTED_LANGUAGES = ['python', 'py', 'javascript', 'js', 'typescript', 'ts']

# Output Settings
DEFAULT_OUTPUT_DIR = "evaluation_output"

# Artifact Format Compliance
FORMAT_COMPLIANCE_STRICT = True

# ── Performance Layer Configuration ──
PERFORMANCE_METRICS = ["latency", "throughput", "resource_utilization", "cost_analysis", "scalability"]
LATENCY_HOTSPOT_SIGMA = 2.0        # Agents > mean + 2σ flagged as latency hotspots
RESOURCE_MONITOR_INTERVAL_MS = 500  # psutil sampling interval in milliseconds
ENABLE_RUNTIME_MONITORING = False   # Default off; enable via CLI flag
