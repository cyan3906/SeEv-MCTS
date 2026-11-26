"""v4 reuses v3's standard-UCT search and replaces only reserve prompting."""

from prompt_methods.mctsv8_vpw import chartqa_mcts as _base
from prompt_methods.mctsv8_vpw_v3 import chartqa_mcts as _v3

from .generation import generate_diverse_candidates_v4


def mcts_forward_vpw_v4(
    query,
    img_path,
    is_pkl,
    tree_save_path,
    model,
    cfg=None,
    embedding_model=None,
):
    old_generator = _base.generate_diverse_candidates
    _base.generate_diverse_candidates = generate_diverse_candidates_v4
    try:
        return _v3.mcts_forward_vpw_v3(
            query,
            img_path,
            is_pkl,
            tree_save_path,
            model,
            cfg,
            embedding_model=embedding_model,
        )
    finally:
        _base.generate_diverse_candidates = old_generator
