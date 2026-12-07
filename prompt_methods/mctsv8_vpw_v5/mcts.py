import json
import math
from pathlib import Path

from prompt_methods.mctsv8_vpw_v3.mcts import StandardUCTVPWMCTS


class AdaptiveGapVPWMCTS(StandardUCTVPWMCTS):
    """Standard UCT with a sticky, per-parent diversity-forcing flag."""

    @staticmethod
    def _cfg_value(parent, name, default):
        prompt_cfg = getattr(getattr(parent, "cfg", None), "prompt_method", None)
        return getattr(prompt_cfg, name, default)

    def _ranking_score(self, node):
        return self.Q[node] / self.N[node] if self.N[node] else node.reward

    def _node_snapshot(self, node, log_n):
        snapshot = super()._node_snapshot(node, log_n)
        snapshot["code_execution"] = getattr(node, "code_execution", None)
        return snapshot

    def _write_rollout_trace(self, path, decisions):
        if not self.trace_jsonl_path or not self.trace_text_path:
            return
        record = {
            "rollout": self.trace_rollout_count,
            "path_node_ids": [self._node_id(node) for node in path],
            "path": [
                {
                    "node_id": self._node_id(node),
                    "depth": getattr(node, "depth", None),
                    "generation_source": getattr(node, "generation_source", None),
                    "sub_question": self._last(getattr(node, "sub_questions", [])),
                    "sub_answer": self._last(getattr(node, "sub_answers", [])),
                    "reward": getattr(node, "reward", None),
                    "code_execution": getattr(node, "code_execution", None),
                }
                for node in path
            ],
            "decisions": decisions,
            "post_backprop": [
                self._post_backprop_snapshot(node) for node in path
            ],
        }
        Path(self.trace_jsonl_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.trace_jsonl_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
        node_ids = record["path_node_ids"]
        selected_steps = [
            f"{decision['parent_node_id']} -> {decision['selected_node_id']}"
            for decision in decisions
        ]
        with open(self.trace_text_path, "a", encoding="utf-8") as handle:
            handle.write(f"rollout {self.trace_rollout_count}: {' -> '.join(node_ids)}\n")
            for step, node in zip(selected_steps, record["path"][1:]):
                handle.write(
                    f"  {step} | source={node['generation_source']} "
                    f"| question={node['sub_question']} | answer={node['sub_answer']}\n"
                )
            handle.flush()

    def _normal_gap(self, parent):
        normal = [
            child
            for child in self.children.get(parent, [])
            if getattr(child, "generation_source", "normal") == "normal"
        ]
        if len(normal) < 2:
            return None
        scores = sorted((self._ranking_score(child) for child in normal), reverse=True)
        return round(scores[0] - scores[1], 12)

    def _update_diversity_state(self, parent):
        gap = self._normal_gap(parent)
        previous = getattr(parent, "v41_last_normal_gap", None)
        delta = None if gap is None or previous is None else round(gap - previous, 12)
        forced = getattr(parent, "v41_diversity_forced", False)
        if gap is not None and previous is not None:
            gap_threshold = self._cfg_value(parent, "diversity_gap_threshold", 0.10)
            improvement_threshold = self._cfg_value(
                parent, "diversity_gap_improvement_threshold", 0.02
            )
            forced = gap <= gap_threshold and delta < improvement_threshold
        elif gap is not None:
            forced = False
        parent.v41_previous_normal_gap = previous
        parent.v41_normal_gap = gap
        parent.v41_gap_delta = delta
        parent.v41_diversity_forced = forced
        if gap is not None:
            parent.v41_last_normal_gap = gap
        if not hasattr(parent, "v41_forced_selection_count"):
            parent.v41_forced_selection_count = 0
        return forced

    def _force_open_reserve(self, parent):
        reserve_pool = getattr(parent, "reserve_pool", None)
        if not reserve_pool:
            return None
        opened = reserve_pool.pop(0)
        parent.children.append(opened)
        visible = self.children.get(parent)
        if visible is not None and visible is not parent.children:
            visible.append(opened)
        parent.reserve_opened_count += 1
        return opened

    def _select_v41(self, parent):
        forced = self._update_diversity_state(parent)
        opened = self._force_open_reserve(parent) if forced else self.maybe_open_reserve(parent)
        if forced:
            diverse = [
                child
                for child in self.children[parent]
                if str(getattr(child, "generation_source", "")).startswith("divgen")
            ]
            if diverse:
                log_n = math.log(self.N[parent]) if self.N[parent] else math.log(1)
                selected = max(diverse, key=lambda child: self._uct(child, log_n))
                parent.v41_forced_selection_count += 1
                return {
                    "selected": selected,
                    "opened": opened,
                    "forced_selection": True,
                }
        return {
            "selected": super()._uct_select(parent),
            "opened": opened,
            "forced_selection": False,
        }

    def select_child(self, parent):
        return self._select_v41(parent)["selected"]

    def _select_prior_with_trace(self, node):
        path = [node]
        decisions = []
        self._node_id(node)
        while not node.is_terminal:
            self._expand(node)
            self._assign_child_ids(node)
            if not self.children[node]:
                return path, decisions
            opened_before = getattr(node, "reserve_opened_count", 0)
            reserve_before = len(getattr(node, "reserve_pool", []))
            selection = self._select_v41(node)
            self._assign_child_ids(node)
            selected = selection["selected"]
            log_n = math.log(self.N[node]) if self.N[node] else math.log(1)
            decisions.append(
                {
                    "parent_node_id": self._node_id(node),
                    "parent_q": self.Q[node],
                    "parent_n": self.N[node],
                    "parent_mean": self.Q[node] / self.N[node] if self.N[node] else None,
                    "log_parent_n": log_n,
                    "normal_gap": getattr(node, "v41_normal_gap", None),
                    "previous_normal_gap": getattr(node, "v41_previous_normal_gap", None),
                    "gap_delta": getattr(node, "v41_gap_delta", None),
                    "diversity_forced": getattr(node, "v41_diversity_forced", False),
                    "forced_diversity_selection": selection["forced_selection"],
                    "forced_selection_count": getattr(node, "v41_forced_selection_count", 0),
                    "reserve_count_before": reserve_before,
                    "reserve_opened_this_decision": getattr(node, "reserve_opened_count", 0) > opened_before,
                    "opened_reserve_node_id": self._node_id(selection["opened"]) if selection["opened"] is not None else None,
                    "candidates": [self._node_snapshot(child, log_n) for child in self.children[node]],
                    "selected_node_id": self._node_id(selected),
                }
            )
            node = selected
            path.append(node)
        self._expand(node)
        return path, decisions
