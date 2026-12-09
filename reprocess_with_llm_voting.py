#!/usr/bin/env python
"""
LLM-based voting: 让模型直接分析所有终端答案并投票选择最佳答案
避免基于规则的答案提取和投票问题
"""

import json
import sys
import requests
import time
from pathlib import Path
from collections import Counter

def create_voting_prompt(problem_id, question, terminal_answers):
    """构造让模型投票的prompt"""

    prompt = f"""You are analyzing multiple candidate answers for a math problem. Your task is to identify the correct final answer by reviewing all candidates.

Problem {problem_id}:
{question}

There are {len(terminal_answers)} candidate terminal answers below. Each may contain reasoning steps and a final answer.

"""

    for i, ans in enumerate(terminal_answers, 1):
        prompt += f"=" * 80 + "\n"
        prompt += f"Candidate {i}:\n"
        prompt += ans[:800] + ("..." if len(ans) > 800 else "") + "\n\n"

    prompt += "=" * 80 + "\n\n"

    prompt += """Your task:
1. Carefully read each candidate answer
2. Extract the final numerical answer from each candidate (ignore intermediate steps, type tags like [Type A], etc.)
3. Identify which final answer appears most frequently
4. Consider the quality of reasoning if there's a tie
5. Output ONLY the final numerical answer (a number, fraction, or expression)

CRITICAL: Your response must be ONLY the final answer, nothing else. No explanation, no reasoning, just the answer.

For example:
- If the answer is 393, output: 393
- If the answer is 252/25, output: 252/25
- If the answer is $2026^{20}$, output: 2026^20

Your answer:"""

    return prompt


def llm_vote_answer(problem_id, question, terminal_answers):
    """使用LLM对终端答案进行投票"""

    prompt = create_voting_prompt(problem_id, question, terminal_answers)

    # 简单的API调用（使用OpenRouter或类似服务）
    # 这里使用简单的本地模型调用
    try:
        # 导入模型
        sys.path.insert(0, str(Path(__file__).parent))
        from mllms.base_models import Model
        from omegaconf import OmegaConf

        # 创建配置
        cfg = OmegaConf.create({
            "llm": {
                "api_model": "xop3qwen30b",
                "temperature": 0.0,
                "max_output_len": 100,
                "timeout": 60,
                "retries": 3,
                "max_concurrency": 1,
                "call_method": "api"
            }
        })

        # 只在第一次调用时初始化模型
        if not hasattr(llm_vote_answer, 'model'):
            llm_vote_answer.model = Model(cfg.llm, None)

        messages = [{"role": "user", "content": prompt}]
        response = llm_vote_answer.model.get_response(
            messages=messages,
            n=1,
            temperature=0.0,
            continue_final_message=False
        )

        voted_answer = response.get("response", [""])[0].strip()
        return voted_answer

    except Exception as e:
        print(f"[ERROR] Problem {problem_id} voting failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def reprocess_results_with_llm_voting(input_jsonl, output_jsonl):
    """重新处理结果，使用LLM投票替代规则投票"""

    print("=" * 80)
    print("LLM-Based Voting Reprocessing")
    print("=" * 80)
    print()

    # 读取原始结果
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        results = [json.loads(line) for line in f]

    print(f"Loaded {len(results)} problems")
    print()

    # 重新处理每个问题
    new_results = []
    correct_count = 0
    changed_count = 0

    for i, r in enumerate(results, 1):
        problem_id = r['id']
        question = r['question']
        gold = str(r['gold'])
        old_pred = str(r['pred'])
        terminal_answers = r.get('terminal_answers', [])

        print(f"[{i}/{len(results)}] Problem {problem_id}")
        print(f"  Gold: {gold}")
        print(f"  Old pred: {old_pred}")

        # LLM投票
        new_pred = llm_vote_answer(problem_id, question, terminal_answers)

        if new_pred is None:
            # 投票失败，保留原结果
            new_pred = old_pred
            print(f"  New pred: {new_pred} (voting failed, kept old)")
        else:
            print(f"  New pred: {new_pred}")

        # 检查正确性
        is_correct = (str(new_pred).strip() == gold.strip())
        was_correct = (old_pred.strip() == gold.strip())

        if is_correct:
            correct_count += 1
            print(f"  → {'Still CORRECT' if was_correct else 'Now CORRECT!'}")
        else:
            if was_correct:
                print(f"  → Now WRONG (was correct)")
            else:
                print(f"  → Still wrong")

        if new_pred != old_pred:
            changed_count += 1

        # 保存新结果
        new_r = r.copy()
        new_r['pred'] = new_pred
        new_r['correct'] = is_correct
        new_r['old_pred'] = old_pred
        new_r['old_correct'] = was_correct
        new_r['voting_method'] = 'llm'

        new_results.append(new_r)
        print()

    # 保存结果
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for r in new_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # 统计
    old_correct = sum(1 for r in results if r['correct'])

    print("=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Old accuracy (rule-based): {old_correct}/{len(results)} = {old_correct/len(results)*100:.1f}%")
    print(f"New accuracy (LLM-based):  {correct_count}/{len(results)} = {correct_count/len(results)*100:.1f}%")
    print(f"Changed predictions: {changed_count}/{len(results)}")
    print(f"Improvement: {correct_count - old_correct:+d} problems")
    print()
    print(f"Results saved to: {output_jsonl}")


if __name__ == "__main__":
    input_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results.jsonl"
    output_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results_llm_vote.jsonl"

    reprocess_results_with_llm_voting(input_file, output_file)
