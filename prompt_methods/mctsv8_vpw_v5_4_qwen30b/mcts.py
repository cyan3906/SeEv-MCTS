"""Quality-Guided MCTS v5.4

Key improvements over v5.3:
1. BUG FIX: Properly handle dict-format rewards from score_candidates_batch_v5
2. Progressive diversity expansion: dynamically generate additional reserve nodes when needed
3. Inherits all v5.2 features (quality-weighted UCT, quality-driven diversity)

The intuition:
- Start with 2+1 (normal + reserve) to avoid creating too many N=0 nodes
- When a node's forced_selection_count >= 1, dynamically generate 1 more reserve
- New reserves are prioritized (sorted by reward) for immediate use
"""
import math

from prompt_methods.mctsv8_vpw_v5_1.mcts import V51GapVPWMCTS
from .generation import generate_diverse_candidates, score_candidates_batch_v5


class QualityGuidedV54MCTS(V51GapVPWMCTS):
    """v5.4: Progressive diversity expansion over v5.2 (bug fixed)

    Dynamically generates additional reserve nodes when diversity is exhausted:
    - When forced_selection_count >= threshold, generate 1 more diverse candidate
    - New reserves are added to reserve_pool and prioritized by reward
    - Inherits v5.2's quality-weighted UCT and quality-driven diversity
    - FIX: Properly handles dict-format rewards
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Quality-guided search parameters (can be overridden by config)
        self.exploration_constant = math.sqrt(2)  # UCT constant c
        self.gap_high_threshold = 0.15  # High quality threshold
        self.gap_low_threshold = 0.05   # Uncertainty threshold
        self.quality_alpha = 2.0        # Quality weight exponent (for continuous mode)
        self.use_continuous_weight = True  # True=exp(α*gap), False=piecewise

        # v5.3 Progressive diversity parameters
        self.dynamic_reserve_enabled = True  # Enable dynamic reserve generation
        self.dynamic_reserve_threshold = 2   # Generate when forced_selection_count >= this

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

    def _dynamic_generate_reserve(self, parent):
        """v5.4: Dynamically generate 1 additional diverse candidate when reserves are exhausted.

        This is called when forced_selection_count >= threshold and we need more diversity options.
        The new candidate is generated, scored, and added to parent.reserve_pool (sorted by reward).

        v5.4 FIX: Properly handles dict-format rewards from score_candidates_batch_v5.
        """
        if not self.dynamic_reserve_enabled:
            return

        print(f"[v5.4 Dynamic] Attempting to generate reserve for node {self._node_id(parent)}, forced_count={getattr(parent, 'v41_forced_selection_count', 0)}", flush=True)

        # Get existing normal children to ensure diversity
        try:
            existing_normal = [
                (child.sub_questions[-1] if child.sub_questions else "",
                 child.sub_answers[-1] if child.sub_answers else "")
                for child in self.children.get(parent, [])
                if getattr(child, "generation_source", "normal") == "normal"
            ]

            # Generate 1 new diverse candidate
            new_candidates = generate_diverse_candidates(
                parent.cfg,
                getattr(parent, "image_url", None),
                parent.model,
                parent.question,
                parent.sub_questions,
                parent.sub_answers,
                normal_candidates=existing_normal,
                depth=parent.depth,
                count=1
            )

            if not new_candidates:
                print(f"[v5.3 Dynamic] No candidates generated", flush=True)
                return

            # Score the new candidate
            rewards = score_candidates_batch_v5(
                parent.cfg,
                getattr(parent, "image_url", None),
                parent.model,
                parent.question,
                parent.sub_questions,
                parent.sub_answers,
                candidates=new_candidates
            )

            if not rewards:
                print(f"[v5.3 Dynamic] No rewards returned", flush=True)
                return

            # Create child node
            candidate = new_candidates[0]
            reward = rewards[0]

            # Handle different reward formats (FIX for v5.4)
            if isinstance(reward, dict):
                # Dict format: {'r0': 0.8, 'r1': 0.9} or similar
                r0 = reward.get('r0', reward.get('reward0', 0.5))
                r1 = reward.get('r1', reward.get('reward1', r0))  # Use r0 as fallback
            elif isinstance(reward, (list, tuple)) and len(reward) >= 2:
                # Tuple/list with 2+ elements: (r0, r1) or [r0, r1, ...]
                r0, r1 = float(reward[0]), float(reward[1])
            elif isinstance(reward, (list, tuple)) and len(reward) == 1:
                # Single-element tuple/list: (r0,) or [r0]
                r0 = r1 = float(reward[0])
            else:
                # Assume it's a single number
                r0 = r1 = float(reward)

            new_child = parent._child_node(
                parent.question,
                parent.sub_questions + [candidate[0]],
                parent.sub_answers + [candidate[1]],
                r0=r0,
                r1=r1,
                generation_source="divgen_dynamic"
            )

            # Add to reserve pool and re-sort by reward (priority to high-reward reserves)
            if not hasattr(parent, "reserve_pool"):
                parent.reserve_pool = []
            elif parent.reserve_pool is None:
                parent.reserve_pool = []

            parent.reserve_pool.append(new_child)
            parent.reserve_pool.sort(key=lambda child: getattr(child, 'reward', 0), reverse=True)

            # Track dynamic generation count
            if not hasattr(parent, "v53_dynamic_reserve_count"):
                parent.v53_dynamic_reserve_count = 0
            parent.v53_dynamic_reserve_count += 1

            print(f"[v5.4 Dynamic] Successfully generated reserve node, total dynamic reserves: {parent.v53_dynamic_reserve_count}", flush=True)

        except Exception as e:
            # Log the error but don't crash - search can continue with existing reserves
            print(f"[v5.4 Dynamic] ERROR generating reserve: {type(e).__name__}: {e}", flush=True)
            import traceback
            traceback.print_exc()

    def _select_v41(self, parent):
        """Override v5.1's _select_v41 to inject dynamic reserve generation.

        Before forcing diversity, check if we need to generate more reserves.
        """
        # v5.3: Check if we need to dynamically generate more reserves
        forced_count = getattr(parent, "v41_forced_selection_count", 0)
        reserve_pool = getattr(parent, "reserve_pool", [])
        reserve_pool_len = len(reserve_pool) if reserve_pool is not None else 0

        # Debug: Log the check every time
        if forced_count >= 1:  # Only log after first forced selection to reduce noise
            print(f"[v5.4 Check] Node {self._node_id(parent)}: forced_count={forced_count}, reserve_pool_len={reserve_pool_len}, enabled={self.dynamic_reserve_enabled}, threshold={self.dynamic_reserve_threshold}", flush=True)

        if (self.dynamic_reserve_enabled and
            forced_count >= self.dynamic_reserve_threshold and
            reserve_pool_len == 0):
            print(f"[v5.4 Trigger] Triggering dynamic generation for node {self._node_id(parent)}", flush=True)
            self._dynamic_generate_reserve(parent)

        # Continue with normal v5.1 selection logic
        return super()._select_v41(parent)

    def _load_config_params(self, cfg):
        """Load quality-guided and progressive diversity parameters from config if available."""
        pm = getattr(cfg, "prompt_method", None)
        if pm is None:
            return

        # v5.2 parameters
        self.exploration_constant = getattr(pm, "exploration_constant", math.sqrt(2))
        self.gap_high_threshold = getattr(pm, "gap_high_threshold", 0.15)
        self.gap_low_threshold = getattr(pm, "gap_low_threshold", 0.05)
        self.quality_alpha = getattr(pm, "quality_alpha", 2.0)
        self.use_continuous_weight = getattr(pm, "use_continuous_weight", True)

        # v5.3 parameters
        self.dynamic_reserve_enabled = getattr(pm, "dynamic_reserve_enabled", True)
        self.dynamic_reserve_threshold = getattr(pm, "dynamic_reserve_threshold", 2)
