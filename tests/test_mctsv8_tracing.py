import json
import pickle
import random

import pytest
from omegaconf import OmegaConf

import prompt_methods.mctsv8.chartqa_mcts as v8
from prompt_methods.mctsv8 import tracing
from prompt_methods.mctsv8.chartqa_mcts import mcts_forward_v8


class FakeModel:
    """Deterministic stand-in for DeepSeek_Model (generation + batched reward)."""

    def __init__(self, fail_reward_after=None):
        self.calls = {"generation": 0, "reward": 0}
        self.completion_tokens = 0
        self.fail_reward_after = fail_reward_after

    def usage_snapshot(self):
        return {"requests": sum(self.calls.values()), "completion_tokens": self.completion_tokens}

    def get_response(self, messages=None, json_format=None, n=1, continue_final_message=False, stop_token=None, **kw):
        self.calls["generation"] += n
        self.completion_tokens += 7 * n
        step = messages[-1]["content"].count("Sub-question") + 1 if messages else 1
        texts = []
        for i in range(n):
            if i == n - 1 and n > 1:
                texts.append("")  # unparsable candidate -> must be reported as dropped
            else:
                texts.append(f" What is step {step}.{i}?\nAnswer {step}: value {i}. The answer is {i}.")
        return {"response": texts}

    def get_reward_batch(self, messages_batch, n=1, node_depth=8, is_p3pro=False, is_p3=False):
        self.calls["reward"] += len(messages_batch)
        if self.fail_reward_after is not None and self.calls["reward"] > self.fail_reward_after:
            raise RuntimeError("boom")
        self.completion_tokens += len(messages_batch)
        # reward depends on the call count so that r0/r1 differ between nodes
        base = 0.3 + 0.05 * (self.calls["reward"] % 10)
        return [{"yes_prob": min(1.0, base + 0.01 * i), "no_prob": 0.0} for i in range(len(messages_batch))]


def make_cfg(rollouts=3):
    pm = OmegaConf.load("configs/prompt_method/mctsv8_a.yaml")
    pm.tree_width = 3
    pm.mcts_rollouts = rollouts
    pm.decompose_question_num = 3
    pm.return_num = 3
    return OmegaConf.create({"llm": {"name": "deepseek", "text_only": True}, "prompt_method": pm,
                             "reward_method": "self_consistency"})


def run_search(cfg, model, session=None):
    random.seed(0)
    if session is None:
        return mcts_forward_v8("Q?", None, False, None, model, cfg, embedding_model=None)
    with session.active():
        return mcts_forward_v8("Q?", None, False, None, model, cfg, embedding_model=None)


@pytest.fixture(autouse=True)
def installed():
    tracing.install(v8)
    yield
    tracing.uninstall()


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def test_tracing_does_not_change_the_search(tmp_path):
    cfg = make_cfg()
    plain_model = FakeModel()
    tracing.uninstall()
    plain = run_search(cfg, plain_model)
    tracing.install(v8)

    traced_model = FakeModel()
    session = tracing.TraceSession(tmp_path / "q1", {"id": "q1"}, usage_fn=traced_model.usage_snapshot)
    traced = run_search(cfg, traced_model, session)
    session.finalize(traced)

    assert traced["response"] == plain["response"]
    assert traced["memory"]["max_vote_terminal"]["sub_answers"] == plain["memory"]["max_vote_terminal"]["sub_answers"]
    assert traced_model.calls == plain_model.calls  # recording makes no extra model call


def test_files_and_content(tmp_path):
    cfg = make_cfg(rollouts=3)
    model = FakeModel()
    session = tracing.TraceSession(tmp_path / "q1", {"id": "q1", "question": "Q?"}, usage_fn=model.usage_snapshot)
    result = run_search(cfg, model, session)
    info = session.finalize(result)

    assert info["n_rollouts"] == 3 and info["error"] is None
    lines = read_jsonl(tmp_path / "q1.trace.jsonl")
    assert [x["type"] for x in lines] == ["meta", "rollout", "rollout", "rollout"]
    tree_json = json.load(open(tmp_path / "q1.tree.json", encoding="utf-8"))
    payload = pickle.load(open(tmp_path / "q1.tree.pkl", "rb"))
    assert payload["tree"] == tree_json["tree"]
    assert len(payload["rollouts"]) == 3

    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    assert info["n_nodes"] == len(nodes) and "r" in nodes
    # structure: every non-root node has a registered parent that lists it as a child
    for node in nodes.values():
        if node["id"] != "r":
            assert node["id"] in nodes[node["parent"]]["children"]
    # every id mentioned by a rollout exists in the tree
    for rollout in payload["rollouts"]:
        for node_id in rollout["selected_path"] + rollout["final_path"]:
            assert node_id in nodes
        assert rollout["usage"]["completion_tokens"] > 0  # per-rollout cost
        assert rollout["backprop"] and rollout["terminal"]["node"] in nodes
    # the first rollout starts at the root and the root is visited by all of them
    assert payload["rollouts"][0]["selected_path"] == ["r"]
    assert nodes["r"]["visit_rollouts"] == [1, 2, 3] and nodes["r"]["N"] == 3
    # original rewards survive back-propagation (set_reward overwrites node._r0 / node._r1)
    changed = [n for n in nodes.values() if n["id"] != "r" and n["search_reward"] is not None
               and (n["r0"] * n["r1"]) ** 0.5 != pytest.approx(n["search_reward"])]
    assert changed, "expected at least one node whose reward was raised by back-propagation"
    assert all(n["r0"] is not None and n["r1"] is not None for n in nodes.values() if n["id"] != "r")
    # unparsable candidate is reported, not silently lost
    expansions = [e for r in payload["rollouts"] for e in r["expansions"]]
    assert expansions and all(e["n_raw"] == 3 for e in expansions)
    assert all(e["n_raw"] == e["n_parsed"] + len(e["dropped"]) for e in expansions)
    assert any(e["dropped"] for e in expansions), "the empty candidate must show up as dropped"
    assert all(d["index"] == 2 for e in expansions for d in e["dropped"])
    assert all(len(e["rewards"]) == e["n_parsed"] and "sub_question_reward" in e["rewards"][0] for e in expansions)
    assert {e["phase"] for e in expansions} == {"expand", "simulate"}
    # final answer selection is kept
    final = payload["final"]
    assert final["response"] == result["response"] and final["vote_terminals"]
    assert final["max_mean_terminal"]["node"] in nodes


def test_failed_search_keeps_partial_trace(tmp_path):
    cfg = make_cfg(rollouts=4)
    model = FakeModel(fail_reward_after=8)
    session = tracing.TraceSession(tmp_path / "q2", {"id": "q2"}, usage_fn=model.usage_snapshot)
    with pytest.raises(RuntimeError):
        run_search(cfg, model, session)
    info = session.finalize(None, error="RuntimeError: boom")

    rollouts = [x for x in read_jsonl(tmp_path / "q2.trace.jsonl") if x["type"] == "rollout"]
    assert rollouts and rollouts[-1]["error"] == "RuntimeError: boom"  # the failing rollout is recorded too
    payload = pickle.load(open(tmp_path / "q2.tree.pkl", "rb"))
    assert payload["error"] == "RuntimeError: boom" and payload["tree"]["nodes"]
    assert info["n_nodes"] == len(payload["tree"]["nodes"])


def test_without_session_it_is_the_plain_mcts():
    cfg = make_cfg()
    result = run_search(cfg, FakeModel())  # patched classes, no session bound
    assert result["response"]
    tracing.uninstall()
    assert v8.MCTS.__name__ == "MCTS"
