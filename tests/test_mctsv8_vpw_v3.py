import math
from types import SimpleNamespace

import pytest

import mllms.base_models as base_models
from prompt_methods.mctsv8_vpw.mcts import VPWMCTS


class Node:
    def __init__(self, reward):
        self.reward = reward


def make_mcts():
    return VPWMCTS(w_exp=1, aggr_reward="mean", aggr_child="mean")


def test_visited_node_uses_mean_not_max():
    node = Node(0.5)
    mcts = make_mcts()
    mcts.Q[node] = 1.2  # two visits: 0.9 and 0.3
    mcts.N[node] = 2
    mcts.M[node] = 0.9

    log_n = math.log(4)
    expected = 1.2 / 2 + 1 * math.sqrt(log_n / 2)

    assert mcts._uct(node, log_n) == pytest.approx(expected)


def test_unvisited_node_keeps_prior_first_play_value():
    node = Node(0.7)
    mcts = make_mcts()

    log_n = math.log(4)

    assert mcts._uct(node, log_n) == pytest.approx(0.7 + math.sqrt(log_n))


def test_mean_and_max_disagree_when_visits_differ():
    node = Node(0.5)
    mean_mcts = make_mcts()
    max_mcts = VPWMCTS(w_exp=1, aggr_reward="mean", aggr_child="max")
    for mcts in (mean_mcts, max_mcts):
        mcts.Q[node] = 1.2
        mcts.N[node] = 2
        mcts.M[node] = 0.9

    log_n = math.log(4)

    assert mean_mcts._uct(node, log_n) < max_mcts._uct(node, log_n)


def test_dispatch_routes_v3_and_leaves_vpw_unchanged(monkeypatch):
    monkeypatch.setattr(
        base_models, "mcts_forward_vpw_v3", lambda *a, **k: "v3", raising=False
    )
    monkeypatch.setattr(
        base_models, "mcts_forward_vpw", lambda *a, **k: "vpw", raising=False
    )

    def make_model(name):
        model = object.__new__(base_models.Model)
        model.prompt_cfg = SimpleNamespace(name=name)
        model.cfg = SimpleNamespace(prompt_method=model.prompt_cfg)
        model.model = object()
        model.embedding_model = None
        return model

    assert make_model("mctsv8_vpw_v3").get_response("q", "image") == "v3"
    assert make_model("mctsv8_vpw").get_response("q", "image") == "vpw"
