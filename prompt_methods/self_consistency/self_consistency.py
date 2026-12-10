import time
import os
import json
from pydantic import BaseModel
from typing import List, Dict, Any
from collections import Counter

from .prompts import system_prompt

class Answer(BaseModel):
    reasoning: str
    answer: str

def generate_reasoning_path(query: str, img_path: str, model, temperature: float = 0.7) -> Dict[str, Any]:
    """生成一条推理路径和答案"""
    image_url = img_path

    prompt = f"""
Please solve the following problem step by step and provide your final answer.

**Problem**:
{query}

**Instructions**:
1. Show your reasoning process clearly
2. Provide the final answer (just the answer itself, without extra explanation)

Please respond in JSON format:
{{
    "reasoning": "your step-by-step reasoning",
    "answer": "your final answer (number, expression, or short text)"
}}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": prompt,
        },
    ]

    # 如果有图片，添加图片内容
    if img_path and img_path.strip():
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": image_url,
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    try:
        response = model.get_response(messages=messages, json_format=None, temperature=temperature)
        response_text = response["response"][0] if isinstance(response["response"], list) else response["response"]

        if isinstance(response_text, str):
            response_data = json.loads(response_text)
        else:
            response_data = response_text

        return {
            "reasoning": response_data.get("reasoning", ""),
            "answer": response_data.get("answer", "").strip(),
            "raw_response": response_text
        }
    except Exception as e:
        print(f"Error generating reasoning path: {str(e)}")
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

def self_consistency_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.7) -> Dict[str, Any]:
    """
    Self-Consistency 方法实现

    通过采样多条推理路径，然后通过多数投票选择最一致的答案

    Args:
        query: 问题文本
        img_path: 图片路径
        model: 语言模型
        n: 采样的推理路径数量
        temperature: 采样温度（建议 0.7-1.0 以获得多样性）

    Returns:
        包含最终答案和投票信息的字典
    """
    print(f"[Self-Consistency] Generating {n} reasoning paths...")

    # 第一步：生成 N 条不同的推理路径
    reasoning_paths = []
    for i in range(n):
        print(f"[Self-Consistency] Generating path {i+1}/{n}...")
        path = generate_reasoning_path(query, img_path, model, temperature)
        reasoning_paths.append(path)
        time.sleep(0.5)  # 避免API限流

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
