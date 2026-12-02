from prompt_methods.mctsv8_vpw_v5.mcts import AdaptiveGapVPWMCTS


class V51GapVPWMCTS(AdaptiveGapVPWMCTS):
    """v5 diversity forcing, but ALL conditions must hold:

        gap(top-1, top-2 normal children) <= diversity_gap_threshold            (v5)
        gap change since the last visit   <  diversity_gap_improvement_threshold (v5)
        best normal-child score           <  diversity_score_threshold (0.55)    (new)

    Score = the ranking score v5 already uses for the gap: Q/N for visited children, their reward otherwise.
    Child selection itself is unchanged (unvisited children first, in list order; then UCT)."""

    def _best_normal_score(self, parent):
        scores = [
            self._ranking_score(child)
            for child in self.children.get(parent, [])
            if getattr(child, "generation_source", "normal") == "normal"
        ]
        return max(scores) if scores else None

    def _update_diversity_state(self, parent):
        gap_forced = super()._update_diversity_state(parent)  # v5 conditions; also updates the gap bookkeeping
        best = self._best_normal_score(parent)
        parent.v51_best_normal_score = None if best is None else round(best, 12)
        threshold = self._cfg_value(parent, "diversity_score_threshold", 0.55)
        forced = bool(gap_forced and best is not None and best < threshold)
        parent.v41_diversity_forced = forced
        return forced
