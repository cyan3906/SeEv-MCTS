"""v5.7.4 exports - Integration of v5.7.2 (B-type symbolic algebra) + v5.7.3 (Type C geometry pipeline).

v5.7.4 combines:
  - B-type handling: sympy support, self-verification, symbolic results
  - Type C geometry: condition list, modeling fork, back-substitution check
"""

from .mcts import QualityGuidedV56MCTS

__all__ = ["QualityGuidedV56MCTS"]
