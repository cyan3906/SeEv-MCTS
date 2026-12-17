import time
import os
import json
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from .prompts import system_prompt
from prompt_methods.usage_utils import take_snapshot, usage_between
from prompt_methods.answer_utils import unpack_response, call_info, classify_failure, gold_metrics, answers_match

class Answer(BaseModel):
    reasoning: str
    answer: str

def generate_reasoning_path(query: str, img_path: str, model, temperature: float = 0.7) -> Dict[str, Any]:
    """生成一条推理路径和答案（修复版 - 参考 Best-of-N 成功实现）"""

    # 简化提示词，不要求 JSON 格式
    prompt = f"""Solve this problem step by step:

{query}

Think through it carefully and give your final numerical answer."""

    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        response = model.get_response(messages=messages, json_format=None, temperature=temperature)

        # 健壮的响应处理
        response_text, metas = unpack_response(response)
        info = call_info(metas)

        if not response_text:
            print(f"[WARNING] Empty response: {response}")
            return {
                "reasoning": "Empty response",
                "answer": "",
                "raw_response": str(response),
                "usage": info,
                "failure_reason": classify_failure(response_text, "", info),
            }

        # 从响应中提取答案（不依赖 JSON）
        # 尝试多种模式
        import re

        # 模式1: "The final answer is 123" 或 "答案是 123"
        patterns = [
            r'(?:final answer is|answer is|答案是)[：:\s]*(\d+)',
            r'\\boxed\{(\d+)\}',  # LaTeX boxed
            r'(?:therefore|thus|so)[,\s]+(?:the answer is\s+)?(\d+)',
            r'=\s*(\d+)\s*$',  # 结尾的 = 123
        ]

        answer = ""
        for pattern in patterns:
            match = re.search(pattern, response_text, re.IGNORECASE)
            if match:
                answer = match.group(1)
                break

        # 如果还是没找到，取最后一个数字
        if not answer:
            numbers = re.findall(r'\b\d+\b', response_text)
            if numbers:
                answer = numbers[-1]

        return {
            "reasoning": response_text[:500],  # 只保留前500字符作为推理过程
            "answer": answer.strip(),
            "raw_response": response_text,
            "usage": info,
            "failure_reason": classify_failure(response_text, answer.strip(), info),
        }

    except Exception as e:
        print(f"[ERROR] generate_reasoning_path failed: {e}")
        return {
            "reasoning": f"Error: {str(e)}",
            "answer": "",
            "raw_response": "",
            "usage": call_info([]),
            "failure_reason": "exception",
        }

def normalize_answer(answer: str) -> str:
    """
    标准化答案以便进行比较
    - 去除空格
    - 转换为小写
    - 去除标点符号（某些情况下）
    """
    if not answer:
        return ""

    # 去除首尾空格
    normalized = answer.strip()

    # 对于数学答案，尝试提取数字
    # 这里可以根据具体需求进行更复杂的标准化
    normalized = normalized.lower()

    # 去除常见的答案包装
    prefixes = ["the answer is", "answer:", "final answer:", "答案是", "答案："]
    for prefix in prefixes:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].strip()

    return normalized

def self_consistency_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.7, max_workers: int = 6,
                             gold: Optional[str] = None) -> Dict[str, Any]:
    """
    Self-Consistency 方法实现（支持并发）

    通过采样多条推理路径，然后通过多数投票选择最一致的答案

    Args:
        query: 问题文本
        img_path: 图片路径
        model: 语言模型
        n: 采样的推理路径数量
        temperature: 采样温度（建议 0.7-1.0 以获得多样性）
        max_workers: 最大并发数
        gold: 可选标准答案，仅用于事后统计 pass@N / selected_correct / gold 得票数，不参与投票

    Returns:
        包含最终答案和投票信息的字典
    """
    print(f"[Self-Consistency] Generating {n} reasoning paths with {max_workers} concurrent workers...")

    t_start = time.time()
    snap_start = take_snapshot(model)

    # 第一步：并发生成 N 条不同的推理路径
    reasoning_paths = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(generate_reasoning_path, query, img_path, model, temperature): i
            for i in range(n)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                path = future.result()
                reasoning_paths.append((idx, path))
                print(f"[Self-Consistency] Generated path {len(reasoning_paths)}/{n}")
            except Exception as e:
                print(f"[Self-Consistency] Error generating path {idx}: {e}")
                reasoning_paths.append((idx, {
                    "reasoning": f"Error: {str(e)}",
                    "answer": "",
                    "raw_response": ""
                }))

    # 按索引排序
    reasoning_paths.sort(key=lambda x: x[0])
    reasoning_paths = [p[1] for p in reasoning_paths]

    t_end = time.time()
    token_usage = usage_between(take_snapshot(model), snap_start)
    timing = {"total_seconds": t_end - t_start, "generation_seconds": t_end - t_start}
    if token_usage["available"]:
        print(f"[Self-Consistency] Tokens: prompt={token_usage['prompt_tokens']} "
              f"completion={token_usage['completion_tokens']} total={token_usage['total_tokens']}")

    failure_reasons = {}
    for p_ in reasoning_paths:
        fr = p_.get("failure_reason")
        if fr:
            failure_reasons[fr] = failure_reasons.get(fr, 0) + 1
    n_truncated = sum(1 for p_ in reasoning_paths if (p_.get("usage") or {}).get("truncated"))
    path_usage = [p_.get("usage") for p_ in reasoning_paths]  # 逐路径 token / finish_reason / 延迟

    # 第二步：收集所有答案
    valid_idx = [i for i, path in enumerate(reasoning_paths) if path["answer"]]
    answers = [reasoning_paths[i]["answer"] for i in valid_idx]

    if not answers:
        print("[Self-Consistency] No valid answers generated!")
        return {
            "response": "Error: No valid answers generated",
            "reasoning": "",
            "vote_counts": {},
            "all_paths": reasoning_paths,
            "total_paths": n,
            "n_valid_paths": 0,
            "n_failed_paths": n,
            "token_usage": token_usage,
            "timing": timing,
            "failure_reasons": failure_reasons,
            "n_truncated_paths": n_truncated,
            "path_usage": path_usage,
            **gold_metrics([p_["answer"] for p_ in reasoning_paths], "", gold),
        }

    # 第三步：标准化答案
    normalized_answers = [normalize_answer(ans) for ans in answers]

    # 第四步：多数投票
    vote_counts = Counter(normalized_answers)
    most_common_answer, vote_count = vote_counts.most_common(1)[0]

    # 找到第一个对应该答案的原始路径
    # 注意：normalized_answers 只包含有效路径，需映射回 reasoning_paths 的下标
    selected_path_idx = valid_idx[normalized_answers.index(most_common_answer)]
    selected_path = reasoning_paths[selected_path_idx]

    print(f"[Self-Consistency] Most common answer: '{most_common_answer}' ({vote_count}/{n} votes)")

    # 打印投票分布
    print(f"[Self-Consistency] Vote distribution:")
    for ans, count in vote_counts.most_common():
        print(f"  - '{ans}': {count} votes ({count/n*100:.1f}%)")

    # 平票检测：并列第一的答案个数（>1 表示结果取决于出现顺序）
    ranked = vote_counts.most_common()
    n_tied_top = sum(1 for _, c in ranked if c == vote_count)
    runner_up_votes = ranked[1][1] if len(ranked) > 1 else 0
    path_lengths = [len(p.get("raw_response", "")) for p in reasoning_paths]

    # 返回结果
    result = {
        "response": selected_path["answer"],  # 返回原始答案（未标准化）
        "reasoning": selected_path["reasoning"],
        "vote_counts": dict(vote_counts),
        "consistency_rate": vote_count / n,  # 一致性比例
        "total_paths": n,
        "winning_votes": vote_count,
        "all_paths": reasoning_paths,
        "all_answers": answers,
        "normalized_answers": normalized_answers,
        # --- 新增 ---
        "n_valid_paths": len(answers),            # 成功提取出答案的路径数
        "n_failed_paths": n - len(answers),       # 空响应 / 请求失败 / 未提取到答案
        "valid_consistency_rate": vote_count / len(answers),  # 只按有效路径计算的一致性
        "n_unique_answers": len(vote_counts),
        "n_tied_top": n_tied_top,
        "vote_margin": vote_count - runner_up_votes,
        "selected_path_index": selected_path_idx,
        "avg_response_chars": sum(path_lengths) / len(path_lengths) if path_lengths else 0,
        "token_usage": token_usage,
        "timing": timing,
        "failure_reasons": failure_reasons,
        "n_truncated_paths": n_truncated,
        "path_usage": path_usage,
    }
    if gold is not None:
        result.update(gold_metrics([p_["answer"] for p_ in reasoning_paths], selected_path["answer"], gold))
        # gold 在投票中的得票数（即使没赢也能看出差多少）
        result["gold_votes"] = sum(c for a_, c in vote_counts.items() if answers_match(a_, gold))

    return result

def self_consistency_cot_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.7) -> Dict[str, Any]:
    """
    Self-Consistency with Chain-of-Thought

    这是 Wang et al. 2023 论文中的完整方法：
    Self-Consistency Improves Chain of Thought Reasoning in Language Models

    实际上就是 self_consistency_forward 的别名，因为我们已经使用了 CoT
    """
    return self_consistency_forward(query, img_path, model, n, temperature)
