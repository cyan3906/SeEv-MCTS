"""Quality-Guided MCTS v5.4.1

Key improvements over v5.4:
1. Quality-driven diversity control: diversity factor based on relative quality vs count-based limit
2. Two-phase strategy: early guarantee (N≤2) + quality-driven adjustment (N>2)
3. High-quality diversity paths continue; low-quality paths naturally decay
4. Inherits all v5.4 features (dynamic reserve, quality-weighted UCT)

The intuition:
- Phase 1 (N≤2): Give diversity nodes exploration bonus (1.5x) to guarantee early exploration
- Phase 2 (N>2): Adjust exploration based on relative quality (mean vs normal_mean)
  * Excellent quality (≥95%): factor=1.1 (continue encouraging)
  * Good quality (85-95%): factor=0.9-1.0 (normal)
  * Fair quality (70-85%): factor=0.7-0.9 (moderate decay)
  * Poor quality (<70%): factor=0.3-0.7 (strong decay)
"""
import math

from prompt_methods.mctsv8_vpw_v5_1.mcts import V51GapVPWMCTS
from .generation import generate_diverse_candidates, score_candidates_batch_v5


class QualityGuidedV541MCTS(V51GapVPWMCTS):
    """v5.4.1: Quality-driven diversity control over v5.4

    Key improvement: Replace count-based diversity limit with quality-driven adjustment
    - Early phase (N≤2): Guarantee exploration with bonus
    - Later phase (N>2): Adjust based on relative quality (divgen.mean vs normal.mean)
    - High-quality diversity paths maintain priority; low-quality paths decay naturally
    - Inherits all v5.4 features (dynamic reserve, quality-weighted UCT)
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

        # v5.4.1 Quality-driven diversity control parameters
        self.diversity_factor_enabled = True  # Enable quality-driven diversity factor
        self.diversity_guarantee_visits = 2   # First N visits get exploration bonus
        self.diversity_early_bonus = 1.5      # Bonus multiplier for early visits
        self.quality_excellent = 0.95         # Excellent quality threshold
        self.quality_good = 0.85              # Good quality threshold
        self.quality_fair = 0.70              # Fair quality threshold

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

    def _compute_diversity_factor(self, node):
        """v5.4.1: Compute quality-driven diversity factor.

        Two-phase strategy:
        1. Early phase (N≤guarantee_visits): Give exploration bonus to ensure diversity exploration
        2. Later phase (N>guarantee_visits): Adjust based on relative quality vs normal siblings

        Returns:
            float: Multiplier for exploration term (0.3 to 1.5)
        """
        if not self.diversity_factor_enabled:
            return 1.0

        # Only apply to divgen/reserve nodes
        gen_source = getattr(node, 'generation_source', 'normal')
        if gen_source not in ['divgen', 'reserve']:
            return 1.0

        # === Phase 1: Early guarantee (first N visits) ===
        visit_count = self.N.get(node, 0)
        if visit_count <= self.diversity_guarantee_visits:
            return self.diversity_early_bonus  # Default 1.5

        # === Phase 2: Quality-driven adjustment ===

        # Get siblings (same parent's children)
        parent = getattr(node, 'parent', None)
        if parent is None:
            return 1.0

        siblings = self.children.get(parent, [])

        # Calculate average quality of normal siblings
        normal_siblings = [n for n in siblings
                          if getattr(n, 'generation_source', 'normal') == 'normal'
                          and self.N.get(n, 0) > 0]

        if not normal_siblings:
            # No normal siblings visited yet, use moderate factor
            return 1.0

        avg_normal_mean = sum(self.Q.get(n, 0) / self.N.get(n, 1) for n in normal_siblings) / len(normal_siblings)

        # Calculate relative quality ratio
        node_mean = self.Q.get(node, 0) / max(self.N.get(node, 1), 1)
        relative_quality = node_mean / max(avg_normal_mean, 0.1)  # Avoid division by zero

        # Quality-based adjustment
        if relative_quality >= self.quality_excellent:  # ≥0.95
            return 1.1  # Excellent: slight bonus
        elif relative_quality >= self.quality_good:  # 0.85-0.95
            # Good: linear interpolation 0.9 to 1.0
            return 0.9 + 0.1 * (relative_quality - self.quality_good) / (self.quality_excellent - self.quality_good)
        elif relative_quality >= self.quality_fair:  # 0.70-0.85
            # Fair: linear interpolation 0.7 to 0.9
            return 0.7 + 0.2 * (relative_quality - self.quality_fair) / (self.quality_good - self.quality_fair)
        else:  # <0.70
            # Poor: strong decay with floor at 0.3
            return max(0.3, 0.7 * relative_quality / self.quality_fair)

    def _uct(self, node, log_n_f):
        """Quality-weighted UCT with quality-driven diversity control (v5.4.1).

            Score = Q/N + w_exp * sqrt(ln(parent.N) / N) * w_quality * w_diversity

        - w_quality: based on child gap (V5.4 existing)
        - w_diversity: based on relative quality and visit count (V5.4.1 new)
        """
        if self.N[node] == 0:
            return math.inf
        mean_value = self.Q[node] / self.N[node]

        # Quality weight (V5.4 existing)
        weight = 1.0
        if len(self.children.get(node, [])) >= 2:
            gap = self._compute_child_gap(node)
            weight = (
                self._quality_weight_continuous(gap)
                if self.use_continuous_weight
                else self._quality_weight_piecewise(gap)
            )

        # Diversity factor (V5.4.1 new)
        diversity_factor = self._compute_diversity_factor(node)

        # Combined exploration
        exploration = self.w_exp * math.sqrt(max(0.0, log_n_f) / self.N[node]) * weight * diversity_factor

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
