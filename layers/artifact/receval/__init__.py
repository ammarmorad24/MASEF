# ⚠️  DEPRECATED — ReCEval is now integrated into ROSCOE
# ============================================================
# This standalone module is superseded by:
#   layers/artifact/roscoe/receval_bridge.py  (core PVI/InfoGain)
#   layers/artifact/roscoe/models.py          (model management)
#   layers/artifact/roscoe/mas.py             (pipeline integration)
#
# To run ReCEval metrics, use ROSCOE with receval_enabled=True:
#   scorer.score_fact_table_data(data, receval_enabled=True)
#
# This module is kept temporarily for validation/parity testing.
# It will be removed once the integrated version is confirmed correct.
# ============================================================

from layers.artifact.receval.receval_artifact_adapter import (
    run_adapter,
    build_all_trees,
    validate_all,
    resolve_run_paths,
)
from layers.artifact.receval.run_receval_artifact import (
    run_evaluation,
    ModelManager,
)

__all__ = [
    "run_adapter",
    "build_all_trees",
    "validate_all",
    "resolve_run_paths",
    "run_evaluation",
    "ModelManager",
]
