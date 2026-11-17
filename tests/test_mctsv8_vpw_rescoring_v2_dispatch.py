from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir

import mllms.base_models as base_models


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def make_model(method_name):
    model = object.__new__(base_models.Model)
    model.prompt_cfg = SimpleNamespace(name=method_name)
    model.cfg = SimpleNamespace(prompt_method=model.prompt_cfg)
    model.model = object()
    model.embedding_model = None
    return model


def test_v2_hydra_config_matches_v1_search_policy():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        v2_cfg = compose(
            config_name="config",
            overrides=[
                "prompt_method=mctsv8_vpw_rescoring_v2",
                "llm=qwen25vl_7b",
            ],
        )
        v1_cfg = compose(
            config_name="config",
            overrides=[
                "prompt_method=mctsv8_vpw_rescoring",
                "llm=qwen25vl_7b",
            ],
        )

    assert v2_cfg.prompt_method.name == "mctsv8_vpw_rescoring_v2"
    for field in (
        "mcts_rollouts",
        "decompose_question_num",
        "shallow_progress_threshold",
        "deep_progress_threshold",
        "reserve_activation_threshold",
        "normal_tree_width",
        "reserve_tree_width",
        "deep_tree_width",
        "reward_prompt_batch_size",
        "attempt_num",
        "return_num",
    ):
        assert v2_cfg.prompt_method[field] == v1_cfg.prompt_method[field]


def test_v2_dispatch_calls_v2_forward(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring_v2",
        lambda *args, **kwargs: "rescoring-v2",
        raising=False,
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring",
        lambda *args, **kwargs: "rescoring-v1",
    )

    assert (
        make_model("mctsv8_vpw_rescoring_v2").get_response("q", "image")
        == "rescoring-v2"
    )


def test_v1_and_legacy_vpw_dispatch_remain_unchanged(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring_v2",
        lambda *args, **kwargs: "rescoring-v2",
        raising=False,
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring",
        lambda *args, **kwargs: "rescoring-v1",
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw",
        lambda *args, **kwargs: "legacy-vpw",
    )

    assert (
        make_model("mctsv8_vpw_rescoring").get_response("q", "image")
        == "rescoring-v1"
    )
    assert make_model("mctsv8_vpw").get_response("q", "image") == "legacy-vpw"

