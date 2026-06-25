"""
Layers Configuration  (legacy compat shim)
==========================================

This module used to be a flat list of hard-coded constants. It is now a
**backwards-compatibility shim** for code that still imports module-level
constants from ``layers.config`` (CLI argparse defaults, third-party
scripts, dashboards, …).

The actual source of truth is the pydantic :class:`core.config.MASEFConfig`,
loaded once at import time. Editing ``configs/default.yaml`` — or pointing
``$MASEF_CONFIG`` at another file, or using the ``--config`` CLI flag — is
the right way to change any of these values; new code should call
:func:`core.config.load_config` (or :func:`core.registry.get_registry`)
directly instead of reading from this module.
"""

from __future__ import annotations

import os

from core.config import load_config

# Load once. CLI overrides are applied later by ``config_from_args`` on the
# registry, but the module-level constants below are only used as default
# values, so a single eager load is fine.
_cfg = load_config()


# ── Fact Extraction ───────────────────────────────────────────────────────
EXTRACTION_MODE = _cfg.artifact.extraction_mode

# Legacy env-var pointer; the canonical fact-polish model lives on the
# ``fact_polish`` role override on the shared judge config.
FACT_LLM_MODEL = os.environ.get(
    "FACT_LLM_MODEL",
    _cfg.resolved_judge("fact_polish").model,
)


# ── Hallucination Detection Thresholds ────────────────────────────────────
SIMILARITY_THRESHOLD = _cfg.thresholds.similarity
GROUNDEDNESS_THRESHOLD = _cfg.thresholds.groundedness


# ── Embedding Model ───────────────────────────────────────────────────────
EMBEDDING_MODEL = _cfg.embedder.model


# ── Knowledge Graph ───────────────────────────────────────────────────────
KG_ENABLED = _cfg.artifact.kg_enabled
KG_CONFIDENCE_THRESHOLD = _cfg.thresholds.kg_confidence
KG_CONTRADICTION_MODE = _cfg.artifact.kg_contradiction_mode


# ── Code Evaluation ───────────────────────────────────────────────────────
CODE_EVAL_MODEL = os.environ.get(
    "CODE_EVAL_MODEL",
    _cfg.resolved_judge("code_judge").model,
)
CODE_EVAL_JUDGE_TEMPERATURE = _cfg.resolved_judge("code_judge").temperature
CODE_EVAL_TEST_TEMPERATURE = _cfg.resolved_judge("code_test").temperature
CODE_EVAL_MAX_CODE_LENGTH = _cfg.code_eval.max_code_length
CODE_EVAL_TEST_TIMEOUT = _cfg.code_eval.test_timeout_s
CODE_EVAL_SUPPORTED_LANGUAGES = list(_cfg.code_eval.supported_languages)


# ── Output ────────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR = _cfg.output.dir


# ── Artifact Format Compliance ────────────────────────────────────────────
FORMAT_COMPLIANCE_STRICT = _cfg.artifact.format_compliance_strict


# ── Performance Layer ─────────────────────────────────────────────────────
PERFORMANCE_METRICS = list(_cfg.performance.metrics)
LATENCY_HOTSPOT_SIGMA = _cfg.performance.latency_hotspot_sigma
RESOURCE_MONITOR_INTERVAL_MS = _cfg.performance.resource_monitor_interval_ms
ENABLE_RUNTIME_MONITORING = _cfg.performance.enable_runtime_monitoring