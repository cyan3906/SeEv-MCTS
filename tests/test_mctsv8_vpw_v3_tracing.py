import json
import math
from types import SimpleNamespace

import pytest

import prompt_methods.mctsv8_vpw.chartqa_mcts as vpw_chart
from prompt_methods.mctsv8_vpw.chartqa_mcts import VPWReasoningNode
from prompt_methods.mctsv8_vpw_v3.chartqa_mcts import mcts_forward_vpw_v3
from prompt_methods.mctsv8_vpw_v3.tracing import TracedVPWMCTS, export_tree
from utils import token_usage


def make_cfg(rollouts=4):
    return SimpleNamespace(
        llm=SimpleNamespace(name="deepseek"),
        prompt_method=SimpleNamespace(
            decompose_question_num=3,
            mcts_rollouts=rollouts,
            reserve_activation_threshold=0.8,
            return_num=10,
        ),
    )


class FakeUsageModel:
    def __init__(self):
        self.state = {
            "requests": 0,
            "failed": 0,
            "retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "by_kind": {
                "generation": {"completion_tokens": 0},
                "reward": {"completion_tokens": 0},
            },
        }

    def usage_snapshot(self):
        return json.loads(json.dumps(self.state))


@pytest.fixture
def fake_search(monkeypatch):
    model = FakeUsageModel()

    def fake_normal(*args, width, depth, **kwargs):
        model.state["completion_tokens"] += 10 * width
        model.state["by_kind"]["generation"]["completion_tokens"] += 10 * width
        return [(f"q{depth}.{i}", f"The answer is {i}") for i in range(width)]

    def fake_diverse(*args, depth, **kwargs):
        return [(f"d{depth}.{i}", f"The answer is {i}") for i in range(3)]

    def fake_score(*args, candidates, **kwargs):
        model.state["completion_tokens"] += 1 * len(candidates)
        model.state["by_kind"]["reward"]["completion_tokens"] += len(candidates)
        return [
            {
                "sub_question_reward": 0.9 - 0.02 * index,
                "sub_answer_reward": 0.8,
                "base_sub_answer_reward": 0.8,
                "p3pro_applied": False,
            }
            for index in range(len(candidates))
        ]

    monkeypatch.setattr(vpw_chart, "generate_normal_candidates", fake_normal)
    monkeypatch.setattr(vpw_chart, "generate_diverse_candidates", fake_diverse)
    monkeypatch.setattr(vpw_chart, "score_candidates_batch", fake_score)
    return model


def run_rollouts(model, rollouts=4):
    cfg = make_cfg(rollouts)
    mcts = TracedVPWMCTS(w_exp=1, aggr_reward="mean", aggr_child="mean")
    root = VPWReasoningNode(
        "main", [], [], 1, cfg=cfg, model=model, image_url=None
    )
    mcts.root = root
    return mcts, root, [mcts.rollout(root) for _ in range(rollouts)]


def test_each_rollout_records_a_root_to_terminal_path(fake_search):
    mcts, root, records = run_rollouts(fake_search)

    for index, record in enumerate(records, start=1):
        assert record["rollout"] == index
        assert record["path"][0] == "r"
        assert record["terminal"]["node"] == record["path"][-1]
        assert record["terminal"]["is_terminal"] is True
        assert [d["chosen"] for d in record["decisions"]] == record["path"][1:]
        assert [b["node"] for b in record["backprop"]] == record["path"]


def test_first_rollout_expands_the_whole_path_and_hides_three_reserves(fake_search):
    mcts, root, records = run_rollouts(fake_search, rollouts=1)

    first = records[0]["expansions"][0]
    assert first["parent"] == "r"
    assert len(first["visible"]) == 5
    assert [item["id"] for item in first["reserve"]] == ["r/r0", "r/r1", "r/r2"]
    assert {item["source"] for item in first["reserve"]} == {"divgen"}
    # depth 1 is shallow (reserves), the deeper steps are not expanded with reserves
    assert all(not step["reserve"] for step in records[0]["expansions"][1:])


def test_uct_table_is_mean_based_and_internally_consistent(fake_search):
    mcts, root, records = run_rollouts(fake_search, rollouts=3)

    for record in records:
        for decision in record["decisions"]:
            by_id = {c["id"]: c for c in decision["candidates"]}
            for candidate in decision["candidates"]:
                assert candidate["uct"] == pytest.approx(
                    candidate["exploit"] + candidate["bonus"], abs=1e-5
                )
                if candidate["visits"] > 0:
                    expected_bonus = math.sqrt(decision["log_n"] / candidate["visits"])
                    assert candidate["bonus"] == pytest.approx(expected_bonus, abs=1e-5)
            best = max(decision["candidates"], key=lambda c: c["uct"])
            assert decision["chosen"] == best["id"]
            assert decision["chosen"] in by_id


def test_node_ids_are_unique_and_export_matches_visits(fake_search):
    mcts, root, records = run_rollouts(fake_search, rollouts=4)

    tree = export_tree(root, mcts)
    ids = [node["id"] for node in tree["nodes"]]
    assert len(ids) == len(set(ids))
    assert tree["rollouts"] == 4 and tree["aggr_child"] == "mean"

    by_id = {node["id"]: node for node in tree["nodes"]}
    # every node's N equals the number of rollouts that passed through it
    for node in tree["nodes"]:
        assert node["N"] == len(node["visit_rollouts"])
    assert by_id["r"]["visit_rollouts"] == [1, 2, 3, 4]
    assert by_id["r"]["created_at_rollout"] == 0
    # a node's creation rollout is not later than its first visit
    for node in tree["nodes"]:
        if node["visit_rollouts"]:
            assert node["created_at_rollout"] <= node["visit_rollouts"][0]
    statuses = {node["status"] for node in tree["nodes"]}
    assert "root" in statuses and "normal" in statuses
    assert {"reserve_hidden", "reserve_opened"} & statuses
    json.dumps(tree)  # strictly serialisable


def test_forward_writes_trace_and_tree_files_with_usage(fake_search, tmp_path):
    cfg = make_cfg(rollouts=3)
    tree_save_path = tmp_path / "p1.pkl"

    result = mcts_forward_vpw_v3(
        "main", None, False, str(tree_save_path), fake_search, cfg
    )

    lines = [
        json.loads(line)
        for line in (tmp_path / "p1.trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert lines[0]["type"] == "meta" and lines[0]["rollouts"] == 3
    rollouts = [line for line in lines if line["type"] == "rollout"]
    assert [item["rollout"] for item in rollouts] == [1, 2, 3]
    # per-rollout cost equals the fake model's total movement, split by call kind
    total = token_usage.add({}, rollouts[0]["usage"])
    for item in rollouts[1:]:
        token_usage.add(total, item["usage"])
    assert total["completion_tokens"] == fake_search.state["completion_tokens"] > 0
    assert (
        total["by_kind"]["generation"]["completion_tokens"]
        + total["by_kind"]["reward"]["completion_tokens"]
        == total["completion_tokens"]
    )
    assert (tmp_path / "p1.tree.json").exists()
    assert result["mcts"].rollout_idx == 3
    assert result["response"]
