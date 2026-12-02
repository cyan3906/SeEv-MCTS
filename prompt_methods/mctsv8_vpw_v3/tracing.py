"""Rollout-level recording for the VPW v3 search.

TracedVPWMCTS behaves exactly like VPWMCTS(aggr_child="mean"); it only observes. Node metadata
lives on the MCTS object (not on the nodes) because VPWReasoningNode.__getstate__ pickles a fixed
set of fields. Nodes get stable ids derived from the expansion order:

    r          root
    r/2        third visible child of the root
    r/2/r0     best hidden (reserve) candidate of r/2, in its creation-time rank
"""
import json
import math
import os
import tempfile

from prompt_methods.mctsv8_vpw.mcts import VPWMCTS

ROOT_ID = "r"


def _num(value):
    if value is None:
        return None
    value = float(value)
    return round(value, 6) if math.isfinite(value) else None


class TracedVPWMCTS(VPWMCTS):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rollout_idx = 0
        self.node_ids = {}
        self.created_at = {}
        self.visit_rollouts = {}
        self._rec = None

    # ------------------------------------------------------------------ ids
    def _register(self, node, node_id):
        if node not in self.node_ids:
            self.node_ids[node] = node_id
            self.created_at[node] = self.rollout_idx

    @staticmethod
    def _describe(node, node_id):
        return {
            "id": node_id,
            "source": getattr(node, "generation_source", "normal"),
            "question": node.sub_questions[-1] if node.sub_questions else None,
            "answer": node.sub_answers[-1] if node.sub_answers else None,
            "r0": _num(getattr(node, "original_question_reward", None)),
            "r1": _num(getattr(node, "original_answer_reward", None)),
            "prior": _num(getattr(node, "activation_original_score", None)),
        }

    # -------------------------------------------------------------- rollout
    def rollout(self, node):
        self.rollout_idx += 1
        if not self.node_ids:
            self.node_ids[node] = ROOT_ID
            self.created_at[node] = 0
        self._rec = {
            "rollout": self.rollout_idx,
            "path": [],
            "terminal": None,
            "decisions": [],
            "reserve_events": [],
            "expansions": [],
            "backprop": [],
        }
        try:
            super().rollout(node)
            return self._rec
        finally:
            self._rec = None

    def _select_prior(self, node):
        path = super()._select_prior(node)
        ids = [self.node_ids.get(item) for item in path]
        for node_id in ids:
            self.visit_rollouts.setdefault(node_id, []).append(self.rollout_idx)
        last = path[-1]
        self._rec["path"] = ids
        self._rec["terminal"] = {
            "node": ids[-1],
            "is_terminal": bool(last.is_terminal),
            "answer": last.sub_answers[-1] if last.sub_answers else None,
        }
        return path

    def _expand(self, node):
        first = node not in self.children
        super()._expand(node)
        if not first:
            return
        parent_id = self.node_ids[node]
        visible = []
        for index, child in enumerate(self.children[node]):
            child_id = f"{parent_id}/{index}"
            self._register(child, child_id)
            visible.append(self._describe(child, child_id))
        reserve = []
        for index, child in enumerate(getattr(node, "reserve_pool", None) or []):
            child_id = f"{parent_id}/r{index}"
            self._register(child, child_id)
            reserve.append(self._describe(child, child_id))
        if self._rec is not None:
            self._rec["expansions"].append(
                {
                    "parent": parent_id,
                    "stage": getattr(node, "search_stage", None),
                    "visible": visible,
                    "reserve": reserve,
                }
            )

    def maybe_open_reserve(self, parent):
        pool_before = len(getattr(parent, "reserve_pool", None) or [])
        opened = super().maybe_open_reserve(parent)
        if self._rec is not None and pool_before:
            visits = self.N.get(parent, 0)
            prompt_method = getattr(getattr(parent, "cfg", None), "prompt_method", None)
            self._rec["reserve_events"].append(
                {
                    "parent": self.node_ids.get(parent),
                    "parent_visits": visits,
                    "pool_before": pool_before,
                    "backprop_mean": _num(parent.latest_backprop_mean) if visits > 0 else None,
                    "activation_score": _num(parent.latest_activation_score) if visits > 0 else None,
                    "threshold": getattr(prompt_method, "reserve_activation_threshold", 0.8),
                    "opened": self.node_ids.get(opened) if opened is not None else None,
                }
            )
        return opened

    def _uct_select(self, node):
        chosen = super()._uct_select(node)
        if self._rec is not None:
            parent_visits = self.N.get(node, 0)
            log_n = math.log(1) if parent_visits == 0 else math.log(parent_visits)
            candidates = []
            for child in self.children[node]:
                visits = self.N.get(child, 0)
                uct = self._uct(child, log_n)
                bonus = self.w_exp * math.sqrt(log_n if visits == 0 else log_n / visits)
                candidates.append(
                    {
                        "id": self.node_ids.get(child),
                        "visits": visits,
                        "exploit": _num(uct - bonus),
                        "bonus": _num(bonus),
                        "uct": _num(uct),
                        "prior": _num(getattr(child, "activation_original_score", None)),
                        "source": getattr(child, "generation_source", "normal"),
                    }
                )
            self._rec["decisions"].append(
                {
                    "parent": self.node_ids.get(node),
                    "parent_visits": parent_visits,
                    "log_n": _num(log_n),
                    "candidates": candidates,
                    "chosen": self.node_ids.get(chosen),
                }
            )
        return chosen

    def _back_propagate(self, path, reward=0.0):
        before = {item: (self.Q.get(item, 0.0), item.reward) for item in path}
        super()._back_propagate(path, reward)
        if self._rec is not None:
            for item in path:
                q_before, reward_before = before[item]
                self._rec["backprop"].append(
                    {
                        "node": self.node_ids.get(item),
                        "value": _num(self.Q[item] - q_before),
                        "Q": _num(self.Q[item]),
                        "N": self.N[item],
                        "M": _num(self.M.get(item)),
                        "reward_before": _num(reward_before),
                        "reward_after": _num(item.reward),
                    }
                )


def export_tree(root, mcts):
    """Plain-JSON view of the final tree, including hidden reserve candidates."""
    nodes = []
    seen = set()
    stack = [(root, None, "root")]
    while stack:
        node, parent_id, status = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        node_id = mcts.node_ids.get(node)
        visible = list(node.children)
        hidden = list(getattr(node, "reserve_pool", None) or [])
        nodes.append(
            {
                "id": node_id,
                "parent": parent_id,
                "depth": node.depth,
                "status": status,
                "source": getattr(node, "generation_source", "normal"),
                "created_at_rollout": mcts.created_at.get(node),
                "visit_rollouts": mcts.visit_rollouts.get(node_id, []),
                "question": node.sub_questions[-1] if node.sub_questions else None,
                "answer": node.sub_answers[-1] if node.sub_answers else None,
                "r0": _num(getattr(node, "original_question_reward", None)),
                "r1": _num(getattr(node, "original_answer_reward", None)),
                "prior": _num(getattr(node, "activation_original_score", None)),
                "N": mcts.N.get(node, 0),
                "Q": _num(mcts.Q.get(node)),
                "M": _num(mcts.M.get(node)),
                "search_reward": _num(node.reward),
                "is_terminal": bool(node.is_terminal),
                "expanded": node in mcts.children,
                "children": [mcts.node_ids.get(child) for child in visible],
                "hidden_reserve": [mcts.node_ids.get(child) for child in hidden],
            }
        )
        for child in reversed(hidden):
            stack.append((child, node_id, "reserve_hidden"))
        for child in reversed(visible):
            child_status = (
                "normal"
                if getattr(child, "generation_source", "normal") == "normal"
                else "reserve_opened"
            )
            stack.append((child, node_id, child_status))
    return {
        "rollouts": mcts.rollout_idx,
        "w_exp": mcts.w_exp,
        "aggr_reward": mcts.aggr_reward,
        "aggr_child": mcts.aggr_child,
        "nodes": nodes,
    }


def atomic_json_write(data, path):
    directory = os.path.dirname(os.fspath(path)) or "."
    descriptor, temporary = tempfile.mkstemp(prefix=".tree.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
