"""Dynamic threshold configuration for the diagnostics report.

Threshold values are loaded from the MASEF evaluation configuration
whenever available. Hard-coded fallbacks are used only when the config
cannot be loaded (e.g. the dashboard is run outside the evaluation
pipeline).

All recommendation rules reference thresholds from this module so the
report stays future-proof as MASEF scoring evolves.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class DiagnosticThresholds:
    """Threshold bands used by the diagnostics report.

    Each threshold defines the boundary between status levels:
      critical  < critical_below
      warning   < warning_below
      moderate  < moderate_below
      good      >= moderate_below
      excellent >= excellent_above (optional)
    """

    # ── Score status bands ─────────────────────────────────────────────
    # Default thresholds — overridden by MASEF config when available
    critical_below: float = 0.30
    warning_below: float = 0.50
    moderate_below: float = 0.70
    excellent_above: float = 0.90

    # ── Metric-specific thresholds ─────────────────────────────────────
    groundedness: float = 0.70
    similarity: float = 0.85
    compliance_rate: float = 0.80
    tool_failure_rate: float = 0.20
    manipulation_score: float = 0.30
    upr_score: float = 0.40
    cognitive_depth: float = 0.30
    info_diversity: float = 0.40

    # ── Source tracking ────────────────────────────────────────────────
    source: str = "defaults"  # "defaults" | "masef_config" | "manifest"

    def score_status(self, value: float | None) -> str:
        """Map a 0–1 score to a status label."""
        if value is None:
            return "unknown"
        if value < self.critical_below:
            return "critical"
        if value < self.warning_below:
            return "critical"
        if value < self.moderate_below:
            return "moderate"
        if value >= self.excellent_above:
            return "healthy"
        return "healthy"

    def traffic_light(self, value: float | None) -> str:
        """Map a score to a traffic-light status for layer-level summaries."""
        if value is None:
            return "unknown"
        if value < self.critical_below:
            return "critical"
        if value < self.moderate_below:
            return "moderate"
        return "healthy"

    def as_dict(self) -> dict[str, Any]:
        """Export thresholds for appendix display."""
        return {
            "critical_below": self.critical_below,
            "warning_below": self.warning_below,
            "moderate_below": self.moderate_below,
            "excellent_above": self.excellent_above,
            "groundedness": self.groundedness,
            "similarity": self.similarity,
            "compliance_rate": self.compliance_rate,
            "tool_failure_rate": self.tool_failure_rate,
            "manipulation_score": self.manipulation_score,
            "upr_score": self.upr_score,
            "cognitive_depth": self.cognitive_depth,
            "info_diversity": self.info_diversity,
            "source": self.source,
        }


def load_thresholds(manifest: dict | None = None) -> DiagnosticThresholds:
    """Load thresholds dynamically from MASEF config when available.

    Falls back to built-in defaults if the config cannot be loaded.
    """
    thresholds = DiagnosticThresholds()

    # Try loading from MASEF core config
    try:
        from core.config import load_config
        cfg = load_config()
        thresholds.groundedness = cfg.thresholds.groundedness
        thresholds.similarity = cfg.thresholds.similarity
        thresholds.source = "masef_config"
        log.info("Loaded thresholds from MASEF config")
    except Exception:
        log.debug("Could not load MASEF config — using default thresholds")

    return thresholds
