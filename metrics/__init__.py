"""
MASEF Metrics — Agent Layer evaluation metrics.

Available metrics:
  - loop_detection         : Structural reporter for cyclic handoff patterns
  - upr                    : Unnecessary Path Ratio
  - network_influence      : Centrality & topology analysis  (Colosseum-inspired)
  - coalition_detection    : Coalition risk scoring           (Colosseum-inspired)
  - plan_adherence         : Declared-vs-actual edge fidelity (Colosseum-inspired)
  - step_efficiency        : Optimal-vs-actual step overhead  (Colosseum-inspired)
  - message_manipulation   : Cross-layer fidelity scoring     (Colosseum-inspired)
"""

from .loop_detection         import compute_session_loop_detection
from .upr                    import compute_session_upr, compute_upr
from .network_influence      import compute_network_influence
from .coalition_detection    import compute_coalition_detection
from .plan_adherence         import compute_session_plan_adherence
from .step_efficiency        import compute_session_step_efficiency
from .message_manipulation   import compute_message_manipulation
