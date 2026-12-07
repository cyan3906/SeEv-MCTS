from prompt_methods.mctsv8_vpw_v5_1.policy import get_stage_policy
from prompt_methods.mctsv8_vpw_v5_1.prompts import V51_FINAL_PROMPT


def test_v51_nonterminal_policy_has_two_normal_and_one_reserve():
    for depth in (1, 3, 7):
        policy = get_stage_policy(depth, 8)
        assert policy.normal_width == 2
        assert policy.reserve_width == 1
        assert policy.stage != "terminal"


def test_v51_max_depth_policy_is_terminal_width_one():
    policy = get_stage_policy(8, 8)
    assert policy.stage == "terminal"
    assert policy.normal_width == 1
    assert policy.reserve_width == 0


def test_v51_final_prompt_forces_terminal_answer_marker():
    assert "Now we can answer the question:" in V51_FINAL_PROMPT
    assert "exactly one final answer" in V51_FINAL_PROMPT
