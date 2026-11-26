import math
import json
import pickle
from types import SimpleNamespace

import pytest

import prompt_methods.mctsv8_vpw_v3.chartqa_mcts as v3_chart
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode
from prompt_methods.mctsv8_vpw_v3.chartqa_mcts import mcts_forward_vpw_v3
from prompt_methods.mctsv8_vpw_v3.mcts import StandardUCTVPWMCTS


class SelectionNode:
    def __init__(self, reward, *, original=None, terminal=False):
        self._reward = reward
        self.activation_original_score = reward if original is None else original
        self.children = []
        self.reserve_pool = []
        self.reserve_opened_count = 0
        self.latest_backprop_mean = None
        self.latest_activation_score = None
        self._terminal = terminal

    @property
    def reward(self):
        return self._reward

    @property
    def is_terminal(self):
        return self._terminal

    @property
    def visited(self):
        return False

    def find_children(self):
        return self.children

    def set_reward(self, value):
        self._reward = value


def test_uct_uses_mean_value_instead_of_historical_maximum():
    parent = SelectionNode(0.0)
    lucky_low_mean = SelectionNode(0.1)
    stable_high_mean = SelectionNode(0.1)
    parent.children = [lucky_low_mean, stable_high_mean]

    mcts = StandardUCTVPWMCTS(w_exp=0)
    mcts.children[parent] = parent.children
    mcts.N[parent] = 4
    mcts.N[lucky_low_mean] = 2
    mcts.Q[lucky_low_mean] = 1.0
    mcts.M[lucky_low_mean] = 100.0
    mcts.N[stable_high_mean] = 2
    mcts.Q[stable_high_mean] = 1.4
    mcts.M[stable_high_mean] = 0.1

    assert mcts.select_child(parent) is stable_high_mean
    assert mcts._uct(lucky_low_mean, math.log(4)) == pytest.approx(0.5)
    assert mcts._uct(stable_high_mean, math.log(4)) == pytest.approx(0.7)


def test_uct_prioritizes_an_unvisited_visible_child():
    parent = SelectionNode(0.0)
    visited = SelectionNode(0.99)
    unvisited = SelectionNode(0.01)
    parent.children = [visited, unvisited]

    mcts = StandardUCTVPWMCTS(w_exp=1)
    mcts.children[parent] = parent.children
    mcts.N[parent] = 1
    mcts.N[visited] = 1
    mcts.Q[visited] = 0.99

    assert mcts.select_child(parent) is unvisited
    assert math.isinf(mcts._uct(unvisited, 0.0))


def test_backprop_accumulates_mean_returns_without_mutating_node_rewards():
    root = SelectionNode(0.2)
    child = SelectionNode(0.8, terminal=True)
    path = [root, child]
    mcts = StandardUCTVPWMCTS(discount=1, aggr_reward="mean")

    mcts._back_propagate(path)
    mcts._back_propagate(path)

    assert mcts.N[child] == 2
    assert mcts.Q[child] == pytest.approx(1.6)
    assert mcts.Q[child] / mcts.N[child] == pytest.approx(0.8)
    assert mcts.N[root] == 2
    assert mcts.Q[root] == pytest.approx(1.0)
    assert mcts.Q[root] / mcts.N[root] == pytest.approx(0.5)
    assert child.reward == pytest.approx(0.8)
    assert root.reward == pytest.approx(0.2)


def test_reserve_activation_still_uses_backpropagated_mean():
    parent = SelectionNode(0.1, original=1.0)
    visible = SelectionNode(0.4)
    reserve = SelectionNode(0.9)
    parent.children = [visible]
    parent.reserve_pool = [reserve]

    mcts = StandardUCTVPWMCTS()
    mcts.children[parent] = parent.children
    mcts.N[parent] = 2
    mcts.Q[parent] = 1.4

    assert mcts.maybe_open_reserve(parent) is reserve
    assert parent.latest_backprop_mean == pytest.approx(0.7)
    assert parent.latest_activation_score == pytest.approx(0.85)
    assert parent.children == [visible, reserve]


class TerminalReasoningNode(SelectionNode):
    def __init__(self, cfg):
        super().__init__(0.9, original=1.0, terminal=True)
        self.cfg = cfg
        self.depth = 1
        self.sub_questions = ["Now we can answer the main question"]
        self.sub_answers = ["The answer is A"]
        self.generation_source = "normal"


def make_cfg():
    return SimpleNamespace(
        prompt_method=SimpleNamespace(
            mcts_rollouts=1,
            reserve_activation_threshold=0.8,
        )
    )


def test_forward_uses_standard_uct_mcts_for_new_search(monkeypatch, tmp_path):
    cfg = make_cfg()
    monkeypatch.setattr(
        v3_chart,
        "VPWReasoningNode",
        lambda *args, **kwargs: TerminalReasoningNode(cfg),
    )

    result = mcts_forward_vpw_v3(
        "question",
        "/tmp/image.png",
        False,
        str(tmp_path / "sample.pkl"),
        model=object(),
        cfg=cfg,
    )

    assert isinstance(result["mcts"], StandardUCTVPWMCTS)
    assert result["response"] == "A"
    assert "vpw_tree_audit" in result["memory"]


def test_forward_restores_standard_uct_checkpoint(tmp_path):
    cfg = make_cfg()
    root = VPWReasoningNode(
        "main",
        ["Now we can answer the main question"],
        ["The answer is B"],
        1,
        r0=0.9,
        r1=0.9,
        cfg=cfg,
        model=object(),
        image_url="/tmp/image.png",
    )
    root._visited = True
    mcts = StandardUCTVPWMCTS()
    mcts.root = root
    mcts.children[root] = []
    mcts.N[root] = 1
    mcts.Q[root] = 0.9

    tree_path = tmp_path / "sample.pkl"
    (tmp_path / "samplemcts.pkl").write_bytes(pickle.dumps(mcts))

    result = mcts_forward_vpw_v3(
        "ignored",
        "/tmp/image.png",
        True,
        str(tree_path),
        model=None,
        cfg=None,
    )

    assert isinstance(result["mcts"], StandardUCTVPWMCTS)
    assert result["response"] == "B"


def test_rollout_trace_records_selection_scores_and_backprop(tmp_path):
    root = SelectionNode(0.2)
    root.depth = 1
    root.sub_questions = []
    root.sub_answers = []
    visited = SelectionNode(0.4, terminal=True)
    visited.depth = 2
    visited.sub_questions = ["visited question"]
    visited.sub_answers = ["visited answer"]
    visited.generation_source = "normal"
    unvisited = SelectionNode(0.8, terminal=True)
    unvisited.depth = 2
    unvisited.sub_questions = ["chosen question"]
    unvisited.sub_answers = ["chosen answer"]
    unvisited.generation_source = "divgen"
    root.children = [visited, unvisited]

    mcts = StandardUCTVPWMCTS(w_exp=1)
    mcts.root = root
    mcts.children[root] = root.children
    mcts.N[root] = 1
    mcts.Q[root] = 0.2
    mcts.N[visited] = 1
    mcts.Q[visited] = 0.4
    jsonl_path = tmp_path / "sample.trace.jsonl"
    text_path = tmp_path / "sample.trace.txt"
    mcts.configure_trace(jsonl_path, text_path, reset=True)

    mcts.rollout(root)

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["rollout"] == 1
    assert row["path_node_ids"] == ["0", "0.1"]
    assert row["decisions"][0]["selected_node_id"] == "0.1"
    candidates = row["decisions"][0]["candidates"]
    assert candidates[0]["node_id"] == "0.0"
    assert candidates[0]["mean"] == pytest.approx(0.4)
    assert candidates[1]["node_id"] == "0.1"
    assert candidates[1]["uct"] == "inf"
    assert row["post_backprop"][1]["n"] == 1
    assert row["post_backprop"][1]["mean"] == pytest.approx(0.8)
    text = text_path.read_text()
    assert "rollout 1" in text
    assert "0 -> 0.1" in text
    assert "chosen question" in text


def test_forward_creates_per_question_trace_files(monkeypatch, tmp_path):
    cfg = make_cfg()
    monkeypatch.setattr(
        v3_chart,
        "VPWReasoningNode",
        lambda *args, **kwargs: TerminalReasoningNode(cfg),
    )
    tree_path = tmp_path / "question-id.pkl"

    mcts_forward_vpw_v3(
        "question",
        None,
        False,
        str(tree_path),
        model=object(),
        cfg=cfg,
    )

    trace_rows = (tmp_path / "question-id.trace.jsonl").read_text().splitlines()
    assert len(trace_rows) == 1
    assert json.loads(trace_rows[0])["path_node_ids"] == ["0"]
    assert "rollout 1" in (tmp_path / "question-id.trace.txt").read_text()
