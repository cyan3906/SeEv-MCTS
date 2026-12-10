"""v5.6 MCTS: v5.2 with sqrt-compressed gap calculation

Key improvements over v5.5:
1. Sqrt-compressed gap: gap = sqrt(top1 - top2) instead of gap = top1 - top2
2. Allows higher verified_boost_multiplier (1.10 vs 1.02) without over-exploration
3. Stricter code quality filtering (0.6 vs 0.4)

The sqrt compression:
- Amplifies small gaps (0.01 → 0.10): more sensitive to small differences
- Compresses large gaps (0.30 → 0.55): prevents over-weighting strong signals
- Natural smoothing without additional parameters
"""
import math

from prompt_methods.mctsv8_vpw_v5_2.mcts import QualityGuidedV52MCTS


class QualityGuidedV56MCTS(QualityGuidedV52MCTS):
    """v5.6: Quality-guided search with sqrt gap compression

    Inherits all v5.2 functionality except gap calculation.
    """

    def _compute_child_gap(self, node):
        """Compute sqrt-compressed gap between top-2 children scores.

        Large gap = model is confident about which child is better
        Small gap = model is uncertain

        v5.6 Change: Apply sqrt compression to prevent over-exploration
        when verified_boost is increased to 1.10.

        Returns:
            float in [0, 1]: sqrt(score_gap)
        """
        children = self.children.get(node, [])

        if len(children) < 2:
            return 0.0  # no gap yet; _uct treats this node with weight 1.0 anyway

        # Compute scores for all children
        scores = []
        for child in children:
            if self.N[child] > 0:
                # Use Q/N for visited children
                score = self.Q[child] / self.N[child]
            else:
                # Use initial reward for unvisited children
                score = getattr(child, 'reward', 0.0)
            scores.append(score)

        # Sort and compute top-2 gap
        scores.sort(reverse=True)
        raw_gap = scores[0] - scores[1]

        # 🔥 v5.6 Key change: sqrt compression
        # This prevents the gap from growing linearly with verified_boost
        gap = math.sqrt(raw_gap)

        # Clamp to [0, 1]
        return max(0.0, min(1.0, gap))


__all__ = ["QualityGuidedV56MCTS"]
