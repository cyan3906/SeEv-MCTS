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


def test_rescoring_hydra_config_matches_vpw_search_policy():
    with initialize_config_dir(
        version_base=None, config_dir=str(CONFIG_DIR)
    ):
        rescoring_cfg = compose(
            config_name="config",
            overrides=[
                "prompt_method=mctsv8_vpw_rescoring",
                "llm=qwen25vl_7b",
            ],
        )
        legacy_cfg = compose(
            config_name="config",
            overrides=["prompt_method=mctsv8_vpw", "llm=qwen25vl_7b"],
        )

    assert rescoring_cfg.prompt_method.name == "mctsv8_vpw_rescoring"
    assert rescoring_cfg.prompt_method.return_num == 10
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
    ):
        assert rescoring_cfg.prompt_method[field] == legacy_cfg.prompt_method[field]


def test_rescoring_dispatch_calls_new_forward(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring",
        lambda *args, **kwargs: "rescoring",
        raising=False,
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_v8",
        lambda *args, **kwargs: "legacy-mctsv8",
    )

    assert (
        make_model("mctsv8_vpw_rescoring").get_response("q", "image")
        == "rescoring"
    )


def test_legacy_vpw_dispatch_remains_unchanged(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw",
        lambda *args, **kwargs: "legacy-vpw",
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_rescoring",
        lambda *args, **kwargs: "rescoring",
        raising=False,
    )

    assert make_model("mctsv8_vpw").get_response("q", "image") == "legacy-vpw"
