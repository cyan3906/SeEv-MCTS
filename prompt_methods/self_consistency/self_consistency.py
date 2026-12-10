import time
import os
import json
from pydantic import BaseModel
from typing import List, Dict, Any
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from .prompts import system_prompt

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
        response_text = None
        if isinstance(response, dict):
            if "response" in response:
                resp = response["response"]
                if isinstance(resp, list) and len(resp) > 0:
                    response_text = resp[0]
                elif isinstance(resp, str):
                    response_text = resp
            elif "content" in response:
                response_text = response["content"]
        elif isinstance(response, str):
            response_text = response

        if not response_text:
            print(f"[WARNING] Empty response: {response}")
            return {
                "reasoning": "Empty response",
                "answer": "",
                "raw_response": str(response)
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
            "raw_response": response_text
        }

    except Exception as e:
        print(f"[ERROR] generate_reasoning_path failed: {e}")
        return {
            "reasoning": f"Error: {str(e)}",
            "answer": "",
            "raw_response": ""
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

def self_consistency_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.7, max_workers: int = 6) -> Dict[str, Any]:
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

    Returns:
        包含最终答案和投票信息的字典
    """
    print(f"[Self-Consistency] Generating {n} reasoning paths with {max_workers} concurrent workers...")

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

    # 第二步：收集所有答案
    answers = [path["answer"] for path in reasoning_paths if path["answer"]]

    if not answers:
        print("[Self-Consistency] No valid answers generated!")
        return {
            "response": "Error: No valid answers generated",
            "reasoning": "",
            "vote_counts": {},
            "all_paths": reasoning_paths
        }

    # 第三步：标准化答案
    normalized_answers = [normalize_answer(ans) for ans in answers]

    # 第四步：多数投票
    vote_counts = Counter(normalized_answers)
    most_common_answer, vote_count = vote_counts.most_common(1)[0]

    # 找到第一个对应该答案的原始路径
    selected_path_idx = normalized_answers.index(most_common_answer)
    selected_path = reasoning_paths[selected_path_idx]

    print(f"[Self-Consistency] Most common answer: '{most_common_answer}' ({vote_count}/{n} votes)")

    # 打印投票分布
    print(f"[Self-Consistency] Vote distribution:")
    for ans, count in vote_counts.most_common():
        print(f"  - '{ans}': {count} votes ({count/n*100:.1f}%)")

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
        "normalized_answers": normalized_answers
    }

    return result

def self_consistency_cot_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.7) -> Dict[str, Any]:
    """
    Self-Consistency with Chain-of-Thought

    这是 Wang et al. 2023 论文中的完整方法：
    Self-Consistency Improves Chain of Thought Reasoning in Language Models

    实际上就是 self_consistency_forward 的别名，因为我们已经使用了 CoT
    """
    return self_consistency_forward(query, img_path, model, n, temperature)
