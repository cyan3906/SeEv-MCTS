
from types import SimpleNamespace
from prompt_methods.mctsv8_vpw_v5_1.mcts import AdaptiveGapVPWMCTS
from prompt_methods.mctsv8_vpw_v5_1.node import AdaptiveVPWReasoningNode

class N:
    def __init__(self,reward,source="normal"):
        self._reward=reward; self.generation_source=source
        self.children=[]; self.reserve_pool=[]; self.reserve_opened_count=0
        self.cfg=SimpleNamespace(prompt_method=SimpleNamespace(
            diversity_gap_threshold=0.10,
            diversity_gap_improvement_threshold=0.02,
            diversity_score_threshold=0.55,
            reserve_activation_threshold=0.8))
    @property
    def reward(self): return self._reward

def test_diversity_requires_gap_trigger_and_score_below_threshold():
    p=N(0.0); a=N(0.60); b=N(0.55); d=N(0.80,"divgen")
    p.children=[a,b]; p.reserve_pool=[d]
    m=AdaptiveGapVPWMCTS(w_exp=0); m.children[p]=p.children
    assert m.select_child(p) is a
    assert m.select_child(p) is not d
    assert p.v41_diversity_forced is False

def test_v51_forced_final_node_is_marked():
    node=AdaptiveVPWReasoningNode("q",[],[],8,cfg=None,model=None,image_url=None)
    child=node._child_node("q",["sub"],["answer"],0.5,0.5,"forced_final")
    assert child.generation_source == "forced_final"
    assert child.generation_mode == "forced_final"
