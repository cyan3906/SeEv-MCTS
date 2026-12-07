import json
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from prompt_methods.mctsv8 import chartqa_mcts
from prompt_methods.mctsv8.mcts import MCTS, MCTSNode


class TraceNode(MCTSNode):
    def __init__(self, name, depth, reward, children=()):
        self.name = name
        self.depth = depth
        self._reward = reward
        self._visited = False
        self._children = list(children)
        self.sub_questions = [] if depth == 1 else [f"question-{name}"]
        self.sub_answers = [] if depth == 1 else [f"answer-{name}"]

    def find_children(self):
        return self._children

    def find_one_child(self):
        return self._children[0]

    @property
    def is_terminal(self):
        return not self._children

    @property
    def reward(self):
        return self._reward

    @property
    def visited(self):
        return self._visited

    def set_reward(self, reward):
        self._reward = reward


def make_linear_tree():
    leaf = TraceNode("leaf", 3, 0.9)
    middle = TraceNode("middle", 2, 0.6, [leaf])
    return TraceNode("root", 1, 0.0, [middle])


def test_configured_trace_writes_one_complete_record_per_rollout(tmp_path):
    root = make_linear_tree()
    mcts = MCTS(aggr_reward="mean")
    jsonl_path = tmp_path / "sample.trace.jsonl"
    text_path = tmp_path / "sample.trace.txt"
    mcts.configure_trace(jsonl_path, text_path, reset=True)

    mcts.rollout(root)
    mcts.rollout(root)

    records = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert [record["rollout"] for record in records] == [1, 2]
    assert [record["path_node_ids"] for record in records] == [
        ["0", "0.0", "0.0.0"],
        ["0", "0.0", "0.0.0"],
    ]
    assert records[0]["path"][1] == {
        "node_id": "0.0",
        "depth": 2,
        "generation_source": None,
        "sub_question": "question-middle",
        "sub_answer": "answer-middle",
        "reward": 0.75,
    }
    assert records[0]["decisions"][0]["selected_node_id"] == "0.0"
    assert records[0]["decisions"][0]["candidates"][0]["n"] == 0
    assert records[0]["post_backprop"][-1]["n"] == 1
    assert records[1]["post_backprop"][-1]["n"] == 2
    assert text_path.read_text().splitlines()[0].startswith(
        "rollout 1: 0 -> 0.0 -> 0.0.0"
    )


def test_unconfigured_trace_does_not_write_files(tmp_path):
    mcts = MCTS(aggr_reward="mean")

    mcts.rollout(make_linear_tree())

    assert list(tmp_path.iterdir()) == []


def test_dead_end_rollout_writes_valid_single_node_record(tmp_path):
    root = TraceNode("root", 1, 0.0)
    mcts = MCTS(aggr_reward="mean")
    jsonl_path = tmp_path / "dead-end.trace.jsonl"
    mcts.configure_trace(
        jsonl_path, tmp_path / "dead-end.trace.txt", reset=True
    )

    mcts.rollout(root)

    record = json.loads(jsonl_path.read_text())
    assert record["path_node_ids"] == ["0"]
    assert record["decisions"] == []
    assert record["post_backprop"] == [
        {"node_id": "0", "q": 0.0, "n": 1, "mean": 0.0}
    ]


def test_trace_rejects_non_finite_numbers_instead_of_writing_invalid_json(
    tmp_path,
):
    root = TraceNode("root", 1, float("nan"))
    mcts = MCTS(aggr_reward="mean")
    jsonl_path = tmp_path / "invalid.trace.jsonl"
    mcts.configure_trace(
        jsonl_path, tmp_path / "invalid.trace.txt", reset=True
    )

    with pytest.raises(ValueError, match="Out of range float values"):
        mcts.rollout(root)

    assert jsonl_path.read_text() == ""


class TraceRecorder:
    def __init__(self):
        self.calls = []

    def configure_trace(self, jsonl_path, text_path, reset=False):
        self.calls.append((jsonl_path, text_path, reset))


def test_config_switch_enables_v55_compatible_per_question_paths(tmp_path):
    configure_rollout_trace = getattr(
        chartqa_mcts, "_configure_rollout_trace", None
    )
    assert configure_rollout_trace is not None
    recorder = TraceRecorder()
    cfg = SimpleNamespace(
        prompt_method=SimpleNamespace(save_rollout_trace=True)
    )
    tree_path = tmp_path / "tree_results" / "problem-7.pkl"

    configure_rollout_trace(recorder, cfg, tree_path)

    stem = tree_path.with_suffix("")
    assert recorder.calls == [
        (f"{stem}.trace.jsonl", f"{stem}.trace.txt", True)
    ]


def test_config_switch_disabled_does_not_configure_trace(tmp_path):
    configure_rollout_trace = getattr(
        chartqa_mcts, "_configure_rollout_trace", None
    )
    assert configure_rollout_trace is not None
    recorder = TraceRecorder()
    cfg = SimpleNamespace(
        prompt_method=SimpleNamespace(save_rollout_trace=False)
    )

    configure_rollout_trace(recorder, cfg, tmp_path / "problem.pkl")

    assert recorder.calls == []


def test_mctsv8a_trace_is_disabled_by_default():
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "prompt_method"
        / "mctsv8_a.yaml"
    )

    assert OmegaConf.load(config_path).save_rollout_trace is False
