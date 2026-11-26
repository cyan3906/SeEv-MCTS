import math
import json
from pathlib import Path

from prompt_methods.mctsv8_vpw.mcts import VPWMCTS


class StandardUCTVPWMCTS(VPWMCTS):
    """VPW search with mean-value backup and standard UCT selection."""

    def __init__(self, w_exp=1, discount=1, aggr_reward="mean"):
        super().__init__(
            w_exp=w_exp,
            discount=discount,
            aggr_reward=aggr_reward,
            aggr_child="mean",
        )
        self.trace_jsonl_path = None
        self.trace_text_path = None
        self.trace_rollout_count = 0
        self._trace_node_ids = {}

    def configure_trace(self, jsonl_path, text_path, reset=False):
        self.trace_jsonl_path = str(jsonl_path)
        self.trace_text_path = str(text_path)
        for path in (Path(self.trace_jsonl_path), Path(self.trace_text_path)):
            path.parent.mkdir(parents=True, exist_ok=True)
            if reset:
                path.write_text("", encoding="utf-8")
        if reset:
            self.trace_rollout_count = 0
            self._trace_node_ids = {}

    def _node_id(self, node):
        if node not in self._trace_node_ids:
            self._trace_node_ids[node] = (
                "0" if not self._trace_node_ids else f"orphan-{len(self._trace_node_ids)}"
            )
        return self._trace_node_ids[node]

    def _assign_child_ids(self, parent):
        parent_id = self._node_id(parent)
        for index, child in enumerate(self.children.get(parent, [])):
            self._trace_node_ids.setdefault(child, f"{parent_id}.{index}")

    @staticmethod
    def _last(items):
        return items[-1] if items else None

    def _node_snapshot(self, node, log_n):
        visits = self.N[node]
        mean = self.Q[node] / visits if visits else None
        if visits:
            exploration = self.w_exp * math.sqrt(
                max(0.0, log_n) / visits
            )
            uct = mean + exploration
        else:
            exploration = None
            uct = "inf"
        return {
            "node_id": self._node_id(node),
            "depth": getattr(node, "depth", None),
            "generation_source": getattr(node, "generation_source", None),
            "sub_question": self._last(getattr(node, "sub_questions", [])),
            "sub_answer": self._last(getattr(node, "sub_answers", [])),
            "original_reward": getattr(node, "reward", None),
            "q": self.Q[node],
            "n": visits,
            "mean": mean,
            "exploration": exploration,
            "uct": uct,
        }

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
            opened = self.maybe_open_reserve(node)
            self._assign_child_ids(node)
            log_n = math.log(self.N[node]) if self.N[node] else math.log(1)
            selected = self._uct_select(node)
            threshold_cfg = getattr(getattr(node, "cfg", None), "prompt_method", None)
            threshold = getattr(threshold_cfg, "reserve_activation_threshold", 0.8)
            decisions.append(
                {
                    "parent_node_id": self._node_id(node),
                    "parent_q": self.Q[node],
                    "parent_n": self.N[node],
                    "parent_mean": (
                        self.Q[node] / self.N[node] if self.N[node] else None
                    ),
                    "log_parent_n": log_n,
                    "activation_original_score": getattr(
                        node, "activation_original_score", None
                    ),
                    "activation_backprop_mean": getattr(
                        node, "latest_backprop_mean", None
                    ),
                    "activation_score": getattr(
                        node, "latest_activation_score", None
                    ),
                    "activation_threshold": threshold,
                    "reserve_count_before": reserve_before,
                    "reserve_opened_this_decision": (
                        getattr(node, "reserve_opened_count", 0) > opened_before
                    ),
                    "opened_reserve_node_id": (
                        self._node_id(opened) if opened is not None else None
                    ),
                    "candidates": [
                        self._node_snapshot(child, log_n)
                        for child in self.children[node]
                    ],
                    "selected_node_id": self._node_id(selected),
                }
            )
            node = selected
            path.append(node)
        self._expand(node)
        return path, decisions

    def _post_backprop_snapshot(self, node):
        visits = self.N[node]
        return {
            "node_id": self._node_id(node),
            "q": self.Q[node],
            "n": visits,
            "mean": self.Q[node] / visits if visits else None,
        }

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
                    "sub_question": self._last(
                        getattr(node, "sub_questions", [])
                    ),
                    "sub_answer": self._last(getattr(node, "sub_answers", [])),
                    "reward": getattr(node, "reward", None),
                }
                for node in path
            ],
            "decisions": decisions,
            "post_backprop": [
                self._post_backprop_snapshot(node) for node in path
            ],
        }
        with open(self.trace_jsonl_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
            handle.write("\n")
            handle.flush()

        node_ids = record["path_node_ids"]
        selected_steps = [
            f"{decision['parent_node_id']} -> {decision['selected_node_id']}"
            for decision in decisions
        ]
        with open(self.trace_text_path, "a", encoding="utf-8") as handle:
            handle.write(
                f"rollout {self.trace_rollout_count}: "
                f"{' -> '.join(node_ids)}\n"
            )
            for step, node in zip(selected_steps, record["path"][1:]):
                handle.write(
                    f"  {step} | source={node['generation_source']} "
                    f"| question={node['sub_question']} "
                    f"| answer={node['sub_answer']}\n"
                )
            handle.flush()

    def rollout(self, node):
        path, decisions = self._select_prior_with_trace(node)
        self._back_propagate(path)
        self.trace_rollout_count += 1
        self._write_rollout_trace(path, decisions)

    def _back_propagate(self, path, reward=0.0):
        coefficient = 0.0
        for node in reversed(path):
            reward = reward * self.discount + node.reward
            coefficient = coefficient * self.discount + 1.0
            backed_up_reward = (
                reward / coefficient
                if self.aggr_reward == "mean"
                else reward
            )
            self.Q[node] += backed_up_reward
            self.N[node] += 1

    def _uct(self, node, log_n_f):
        if self.N[node] == 0:
            return math.inf
        mean_value = self.Q[node] / self.N[node]
        exploration = self.w_exp * math.sqrt(
            max(0.0, log_n_f) / self.N[node]
        )
        return mean_value + exploration
