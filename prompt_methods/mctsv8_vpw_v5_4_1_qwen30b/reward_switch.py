"""Reward-prompt switch for v5.2 Qwen30B: judge with or without a written reason.

cfg.prompt_method.reward_with_reason (default True = original behaviour, shared prompts untouched):
  True  -> delegate to the shared scorer (sub-question judge prompt asks for "Yes/No, and a reason").
  False -> sub-question judge prompt asks for ONLY 'Yes' or 'No', the few-shot examples carry no reason,
           and "Is the new question useful?" is put on its own line.
The sub-answer judge prompt already says "Only output 'Yes' or 'No'", so it is used unchanged in both modes.

The shared prompt_methods/mctsv8 code is not modified, so other methods are unaffected.
"""
from prompt_methods.mctsv8.prompts import (
    new_subquestion_prefix,
    question_prefix,
    reward_prefix,
    subquestion_prefix,
)
from prompt_methods.mctsv8.utils_call import (
    build_reward_answer_messages,
    generate_message,
    reward_call_batch,
)
from prompt_methods.mctsv8_vpw_v5.generation import score_candidates_batch_v5 as _shared_score_candidates_batch_v5


REWARD_PROMPT_NO_REASON = """
Given a question and some sub-questions, determine whether the last sub-question is useful to answer the question. Only output 'Yes' or 'No'. Do not output anything else, and do not give a reason.

**Output Example:**

**Question:** Four years ago, Kody was only half as old as Mohamed. If Mohamed is currently twice as 30 years old, how old is Kody?
Sub-question 1: How old is Mohamed?
Sub-question 2: How old was Mohamed four years ago?
New Sub-question 3: How old was Kody four years ago?
Is the new question useful? Yes

**Question:** Traci and Harris are baking cakes together. Traci has brought flour from her own house and Harris has 400g of flour in his house. Each cake needs 100g of flour and Traci and Harris have created 9 cakes each. How much flour, in grams, did Traci bring from her own house?
New Sub-question 1: How many cakes did Traci bring from her own house?
Is the new question useful? No

**Question:** A quantity surveyor is figuring the construction costs for a couple that wishes to build a house. The costs are as follows: land costs $50 per square meter, bricks cost $100 per 1000 bricks and roof tiles cost $10 per roof tile. If the house they wish to build requires 2000 square meters, 10000 bricks, and 500 roof tiles, how much construction costs are required for this project?
Sub-question 1: How much does the land cost?
Sub-question 2: How much do the bricks cost?
New Sub-question 3: How much do the roof tiles cost?
Is the new question useful? Yes

**Question:** Wallace's water heater is twice the size of Catherine's water heater. If the capacity of Wallace's water heater is 40 gallons and it's 3/4 full, calculate the total number of gallons of water they both have if Catherine's water heater is also full with water to 3/4 of its capacity.
Sub-question 1: How much water is in Wallace's water heater?
New Sub-question 2: How much water do they have in total?
Is the new question useful? No


"""


def reward_with_reason(cfg):
    """True (default) = original prompts that ask for a reason; False = answer only 'Yes'/'No'."""
    return bool(getattr(cfg.prompt_method, "reward_with_reason", True))


def build_reward_subquestion_messages_no_reason(cfg, image_url, question, sub_questions, curr_sub_question):
    user_prompt = REWARD_PROMPT_NO_REASON + question_prefix.format(question=question) + "\n"
    for i, sub_question in enumerate(sub_questions):
        user_prompt += f"{subquestion_prefix.format(step=i + 1, subquestion=sub_question)}\n"
    user_prompt += f"{new_subquestion_prefix.format(step=len(sub_questions) + 1, subquestion=curr_sub_question)}\n"
    user_prompt += reward_prefix
    return generate_message(cfg, user_prompt, image_url, step=len(sub_questions) + 1)


def score_candidates_batch_v5(cfg, image_url, model, question, sub_questions, sub_answers, candidates):
    """Drop-in replacement for the shared scorer with the reward_with_reason switch."""
    if reward_with_reason(cfg):
        return _shared_score_candidates_batch_v5(
            cfg, image_url, model, question, sub_questions, sub_answers, candidates
        )
    if not candidates:
        return []

    pairs = [(q, a) for q, a, *_ in candidates]
    question_messages = [
        build_reward_subquestion_messages_no_reason(cfg, image_url, question, sub_questions, candidate_question)
        for candidate_question, _ in pairs
    ]
    answer_messages = [
        build_reward_answer_messages(
            cfg, image_url, question, sub_questions, sub_answers, candidate_question, candidate_answer
        )
        for candidate_question, candidate_answer in pairs
    ]
    rewards = reward_call_batch(
        cfg, question_messages + answer_messages, model, node_depth=len(sub_questions)
    )
    count = len(pairs)
    return [
        {
            "sub_question_reward": question_reward,
            "sub_answer_reward": answer_reward,
            "base_sub_answer_reward": answer_reward,
            "p3pro_applied": False,
        }
        for question_reward, answer_reward in zip(rewards[:count], rewards[count:])
    ]
