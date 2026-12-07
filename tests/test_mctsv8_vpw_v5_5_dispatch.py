from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import MissingConfigException

import mllms.base_models as base_models


CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def make_model():
    model = object.__new__(base_models.Model)
    model.prompt_cfg = SimpleNamespace(name="mctsv8_vpw_v5_5")
    model.cfg = SimpleNamespace(prompt_method=model.prompt_cfg)
    model.model = object()
    model.embedding_model = None
    return model


def test_v55_dispatch_is_explicit(monkeypatch):
    monkeypatch.setattr(
        base_models,
        "mcts_forward_vpw_v5_5",
        lambda *args, **kwargs: "vpw-v5.5",
        raising=False,
    )
    monkeypatch.setattr(
        base_models,
        "mcts_forward_v8",
        lambda *args, **kwargs: "legacy",
    )

    assert make_model().get_response("q", None) == "vpw-v5.5"


def test_v55_hydra_config_is_selectable():
    try:
        with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
            cfg = compose(
                config_name="config",
                overrides=["prompt_method=mctsv8_vpw_v5_5", "llm=qwen25_7b"],
            )
    except MissingConfigException:
        pytest.fail("Hydra cannot select the V5.5 prompt-method config")

    assert cfg.prompt_method.name == "mctsv8_vpw_v5_5"
    assert cfg.prompt_method.mcts_rollouts == 2
    assert cfg.prompt_method.verified_boost_multiplier == 1.02
