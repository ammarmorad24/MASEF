"""
MASEF Metrics — Agent Layer evaluation metrics.

Available metrics:
  - loop_detection : Structural reporter for cyclic handoff patterns
  - upr            : Unnecessary Path Ratio
"""

from .loop_detection import compute_session_loop_detection
from .upr import compute_session_upr, compute_upr
