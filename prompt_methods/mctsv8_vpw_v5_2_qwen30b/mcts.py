"""Quality-Guided MCTS v5.2

Key improvements over v5.1:
1. Quality-weighted UCT: nodes with larger child score gaps receive higher exploration bonuses
2. Quality-driven diversity: force diversity when gap < low_threshold, suppress when gap > high_threshold
3. Optimized for low-rollout scenarios (2-6 rollouts)

The intuition:
- Large child gap = model is confident → explore deeper
- Small child gap = model is uncertain → trigger diversity search
"""
import math

from prompt_methods.mctsv8_vpw_v5_1.mcts import V51GapVPWMCTS


class QualityGuidedV52MCTS(V51GapVPWMCTS):
    """v5.2: Quality-guided search enhancement over v5.1

    Uses child score gaps as a "quality signal" to guide exploration:
    - High-quality nodes (large gap) get more exploration via weighted UCT
    - Low-quality nodes (small gap) trigger diversity search earlier
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Quality-guided search parameters (can be overridden by config)
        self.exploration_constant = math.sqrt(2)  # UCT constant c
        self.gap_high_threshold = 0.15  # High quality threshold
        self.gap_low_threshold = 0.05   # Uncertainty threshold
        self.quality_alpha = 2.0        # Quality weight exponent (for continuous mode)
        self.use_continuous_weight = True  # True=exp(α*gap), False=piecewise

    def _compute_child_gap(self, node):
        """Compute the gap between top-2 children scores (quality signal).

        Large gap = model is confident about which child is better
        Small gap = model is uncertain

        Returns:
            float in [0, 1]: the score gap, or node.reward if not enough children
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
        gap = scores[0] - scores[1]

        # Clamp to [0, 1]
        return max(0.0, min(1.0, gap))

    def _quality_weight_continuous(self, gap):
        """Continuous quality weight function: w(g) = exp(α * g)

        Examples with α=2:
        - gap=0.0 → w=1.0 (normal exploration)
        - gap=0.15 → w=1.35 (+35% exploration)
        - gap=0.25 → w=1.65 (+65% exploration)
        - gap=0.5 → w=2.72 (+172% exploration)
        """
        return math.exp(self.quality_alpha * gap)

    def _quality_weight_piecewise(self, gap):
        """Piecewise quality weight function (more interpretable).

        Returns:
            1.5 if gap > 0.15 (high quality: +50% exploration)
            1.0 if 0.05 <= gap <= 0.15 (normal)
            0.5 if gap < 0.05 (uncertainty: -50% exploration, prepare diversity)
        """
        if gap > self.gap_high_threshold:
            return 1.5
        elif gap > self.gap_low_threshold:
            return 1.0
        else:
            return 0.5

    def _uct(self, node, log_n_f):
        """Quality-weighted UCT. Overrides the base `_uct`, which is what `_uct_select` (and the
        forced-diversity pick in `_select_v41`) actually call.

            Score = Q/N + w_exp * sqrt(ln(parent.N) / N) * w(gap of node's own children)

        Unvisited nodes stay at +inf (same as the base class). A node with fewer than 2 children
        has no gap yet, so its weight is 1.0 (plain UCT)."""
        if self.N[node] == 0:
            return math.inf
        mean_value = self.Q[node] / self.N[node]
        weight = 1.0
        if len(self.children.get(node, [])) >= 2:
            gap = self._compute_child_gap(node)
            weight = (
                self._quality_weight_continuous(gap)
                if self.use_continuous_weight
                else self._quality_weight_piecewise(gap)
            )
        exploration = self.w_exp * math.sqrt(max(0.0, log_n_f) / self.N[node]) * weight
        return mean_value + exploration

    def _update_diversity_state(self, parent):
        """Diversity trigger = v5.1 trigger, plus one extra rule.

        Always runs the v5.1 logic first (keeps its gap bookkeeping and its score gate). Then:
          * extra rule: the parent has been visited before (N >= 1) and the top-2 gap between its
            *normal* children is < gap_low_threshold -> force diversity, even when the v5.1 gap-trend
            or score gate did not fire. N >= 1 is required because on a first visit tied rewards
            (e.g. 1.0 vs 1.0) would otherwise force diversity at every node.
        A large gap never forces diversity (v5.1 already needs gap <= 0.10)."""
        v51_forced = super()._update_diversity_state(parent)
        gap = self._normal_gap(parent)
        parent.v52_quality_gap = None if gap is None else round(gap, 6)

        extra = gap is not None and self.N[parent] >= 1 and gap < self.gap_low_threshold
        forced = bool(v51_forced or extra)
        if extra and not v51_forced:
            parent.diversity_reason = f"low_gap(gap={gap:.3f}, N={self.N[parent]})"
        elif v51_forced:
            parent.diversity_reason = "v5.1_conditions"
        else:
            parent.diversity_reason = None
        parent.v41_diversity_forced = forced
        return forced

    def _load_config_params(self, cfg):
        """Load quality-guided parameters from config if available."""
        pm = getattr(cfg, "prompt_method", None)
        if pm is None:
            return

        self.exploration_constant = getattr(pm, "exploration_constant", math.sqrt(2))
        self.gap_high_threshold = getattr(pm, "gap_high_threshold", 0.15)
        self.gap_low_threshold = getattr(pm, "gap_low_threshold", 0.05)
        self.quality_alpha = getattr(pm, "quality_alpha", 2.0)
        self.use_continuous_weight = getattr(pm, "use_continuous_weight", True)
