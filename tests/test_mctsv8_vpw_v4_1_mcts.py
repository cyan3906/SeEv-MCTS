from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir

from prompt_methods.mctsv8_vpw_v4_1.mcts import AdaptiveGapVPWMCTS
from prompt_methods.mctsv8_vpw_v4_1.node import AdaptiveVPWReasoningNode


CONFIG_DIR = str(Path('/home/jncsnlp4/SSD2/ZJJ/VReST/configs'))


class Node:
    def __init__(self, reward, source='normal'):
        self._reward = reward
        self.generation_source = source
        self.children = []
        self.reserve_pool = []
        self.reserve_opened_count = 0
        self.cfg = SimpleNamespace(
            prompt_method=SimpleNamespace(
                diversity_gap_threshold=0.10,
                diversity_gap_improvement_threshold=0.02,
            )
        )

    @property
    def reward(self):
        return self._reward


def build_parent():
    parent = Node(0.0)
    first = Node(0.60)
    second = Node(0.55)
    reserve1 = Node(0.80, 'divgen')
    reserve2 = Node(0.70, 'divgen')
    parent.children = [first, second]
    parent.reserve_pool = [reserve1, reserve2]
    return parent, first, second, reserve1, reserve2


def test_second_stalled_gap_forces_a_diversity_child():
    parent, first, _, reserve1, _ = build_parent()
    mcts = AdaptiveGapVPWMCTS(w_exp=0)
    mcts.children[parent] = parent.children

    assert mcts.select_child(parent) is first
    assert parent.v41_diversity_forced is False
    assert parent.v41_last_normal_gap == 0.05

    assert mcts.select_child(parent) is reserve1
    assert parent.v41_diversity_forced is True
    assert parent.v41_gap_delta == 0.0
    assert parent.reserve_opened_count == 1
    assert parent.v41_forced_selection_count == 1


def test_forced_flag_stays_set_and_opens_next_reserve_while_gap_stalls():
    parent, _, _, reserve1, reserve2 = build_parent()
    mcts = AdaptiveGapVPWMCTS(w_exp=0)
    mcts.children[parent] = parent.children
    mcts.select_child(parent)
    assert mcts.select_child(parent) is reserve1

    selected = mcts.select_child(parent)
    assert selected in (reserve1, reserve2)
    assert reserve2 in mcts.children[parent]
    assert parent.v41_diversity_forced is True
    assert parent.v41_forced_selection_count == 2


def test_gap_improvement_clears_forced_flag_and_returns_to_standard_uct():
    parent, first, second, reserve1, _ = build_parent()
    mcts = AdaptiveGapVPWMCTS(w_exp=0)
    mcts.children[parent] = parent.children
    mcts.select_child(parent)
    mcts.select_child(parent)

    mcts.N[first] = 1
    mcts.Q[first] = 0.90
    mcts.N[second] = 1
    mcts.Q[second] = 0.60
    mcts.N[reserve1] = 1
    mcts.Q[reserve1] = 0.10

    assert mcts.select_child(parent) is first
    assert parent.v41_diversity_forced is False
    assert parent.v41_normal_gap == 0.30


def test_v41_config_exposes_gap_thresholds_without_changing_rollouts():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(
            config_name='config',
            overrides=['prompt_method=mctsv8_vpw_v4_1', 'llm=qwen25_7b'],
        )
    assert cfg.prompt_method.name == 'mctsv8_vpw_v4_1'
    assert cfg.prompt_method.diversity_gap_threshold == 0.10
    assert cfg.prompt_method.diversity_gap_improvement_threshold == 0.02
    assert cfg.prompt_method.mcts_rollouts == 8


def test_v41_node_checkpoint_preserves_sticky_gap_state():
    node = AdaptiveVPWReasoningNode(
        'question', [], [], 1, cfg=None, model=None, image_url=None
    )
    node.v41_last_normal_gap = 0.05
    node.v41_diversity_forced = True
    node.v41_forced_selection_count = 2
    state = node.__getstate__()
    assert state['v41_last_normal_gap'] == 0.05
    assert state['v41_diversity_forced'] is True
    assert state['v41_forced_selection_count'] == 2
