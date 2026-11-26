from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir

import mllms.base_models as base_models


CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def make_model(method_name):
    model = object.__new__(base_models.Model)
    model.prompt_cfg = SimpleNamespace(name=method_name)
    model.cfg = SimpleNamespace(prompt_method=model.prompt_cfg)
    model.model = object()
    model.embedding_model = None
    return model


def test_v3_dispatch_is_explicit_and_existing_methods_stay_unchanged(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_v3",
        lambda *args, **kwargs: "vpw-v3",
        raising=False,
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw",
        lambda *args, **kwargs: "vpw",
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_v8",
        lambda *args, **kwargs: "legacy",
    )

    assert make_model("mctsv8_vpw_v3").get_response("q", "image") == "vpw-v3"
    assert make_model("mctsv8_vpw").get_response("q", "image") == "vpw"
    assert make_model("mctsv8_a").get_response("q", "image") == "legacy"


def test_v3_hydra_config_preserves_the_vpw_policy():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name="config",
            overrides=["prompt_method=mctsv8_vpw_v3", "llm=qwen25vl_7b"],
        )

    assert cfg.prompt_method.name == "mctsv8_vpw_v3"
    assert cfg.prompt_method.shallow_progress_threshold == 0.375
    assert cfg.prompt_method.deep_progress_threshold == 0.75
    assert cfg.prompt_method.reserve_activation_threshold == 0.8
    assert cfg.prompt_method.normal_tree_width == 5
    assert cfg.prompt_method.reserve_tree_width == 3
    assert cfg.prompt_method.deep_tree_width == 3
    assert cfg.prompt_method.mcts_rollouts == 8
    assert cfg.prompt_method.reward_prompt_batch_size == 32
