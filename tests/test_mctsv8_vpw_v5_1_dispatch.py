from pathlib import Path


def test_v51_is_registered_in_model_dispatch():
    source = (
        Path(__file__).resolve().parents[1] / "mllms" / "base_models.py"
    ).read_text()
    assert (
        "from prompt_methods.mctsv8_vpw_v5_1.chartqa_mcts "
        "import mcts_forward_vpw_v5_1"
    ) in source
    assert 'self.prompt_cfg.name == "mctsv8_vpw_v5_1"' in source
    assert "return mcts_forward_vpw_v5_1(" in source


def test_v51_config_enforces_branch_widths():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "prompt_method"
        / "mctsv8_vpw_v5_1.yaml"
    )
    config = config_path.read_text()
    assert "name: mctsv8_vpw_v5_1" in config
    assert "normal_tree_width: 2" in config
    assert "reserve_tree_width: 1" in config
    assert "tree_width: 2" in config
