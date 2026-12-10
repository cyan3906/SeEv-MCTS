import time
import os
import json
from pydantic import BaseModel
import base64
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from .prompts import system_prompt, verifier_prompt
from tools.color_print import *

class Answer(BaseModel):
    reasoning: str
    answer: str

class VerificationScore(BaseModel):
    reasoning: str
    score: float  # 0-1 之间的分数
    is_correct: bool

def generate_candidate(query: str, img_path: str, model, temperature: float = 0.8) -> Dict[str, Any]:
    """生成一个候选答案"""

    prompt = f"""Please solve the following problem step by step and provide your final answer.

**Problem**:
{query}

**Instructions**:
1. Show your reasoning process clearly
2. Provide the final answer (just the number)

Please respond in JSON format:
{{
    "reasoning": "your step-by-step reasoning",
    "answer": "your final answer"
}}
"""

    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        response = model.get_response(messages=messages, json_format=None, temperature=temperature)

        # 处理不同的响应格式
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
            return {
                "reasoning": "No response received",
                "answer": "",
                "raw_response": str(response)
            }

        # 尝试解析 JSON
        try:
            response_data = json.loads(response_text)
        except:
            # 如果不是 JSON，尝试提取答案
            return {
                "reasoning": response_text,
                "answer": response_text.strip(),
                "raw_response": response_text
            }

        return {
            "reasoning": response_data.get("reasoning", ""),
            "answer": str(response_data.get("answer", "")),
            "raw_response": response_text
        }
    except Exception as e:
        return {
            "reasoning": f"Error: {str(e)}",
            "answer": "",
            "raw_response": ""
        }

def verify_answer(query: str, img_path: str, candidate: Dict[str, Any], model) -> Dict[str, Any]:
    """使用模型作为验证器，对候选答案进行评分"""

    prompt = f"""You are a verifier. Evaluate the correctness of this solution.

**Problem**: {query}

**Proposed Solution**:
Reasoning: {candidate['reasoning'][:500]}...
Answer: {candidate['answer']}

**Instructions**:
1. Analyze if the reasoning is logical
2. Check if the final answer seems correct
3. Give a confidence score 0-1 (0=wrong, 1=correct)

Respond in JSON:
{{
    "reasoning": "your analysis",
    "score": 0.85,
    "is_correct": true
}}
"""

    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        response = model.get_response(messages=messages, json_format=None, temperature=0.3)

        # 处理不同的响应格式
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
            return {
                "reasoning": "No verification response",
                "score": 0.5,
                "is_correct": False
            }

        # 尝试解析 JSON
        try:
            response_data = json.loads(response_text)
            return {
                "reasoning": response_data.get("reasoning", ""),
                "score": float(response_data.get("score", 0.5)),
                "is_correct": response_data.get("is_correct", False)
            }
        except:
            # JSON 解析失败，给默认分数
            return {
                "reasoning": response_text[:200],
                "score": 0.5,
                "is_correct": False
            }

    except Exception as e:
        return {
            "reasoning": f"Verification error: {str(e)}",
            "score": 0.0,
            "is_correct": False
        }

def best_of_n_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.8, max_workers: int = 6) -> Dict[str, Any]:
    """
    Best-of-N 方法实现（支持并发）

    Args:
        query: 问题文本
        img_path: 图片路径
        model: 语言模型
        n: 生成候选答案的数量
        temperature: 采样温度
        max_workers: 最大并发数

    Returns:
        包含最佳答案和相关信息的字典
    """
    printgreen(f"[Best-of-N] Generating {n} candidate answers with {max_workers} concurrent workers...")

    # 第一步：并发生成 N 个候选答案
    candidates = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(generate_candidate, query, img_path, model, temperature): i
            for i in range(n)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                candidate = future.result()
                candidates.append((idx, candidate))
                printblue(f"[Best-of-N] Generated candidate {len(candidates)}/{n}")
            except Exception as e:
                print(f"[Best-of-N] Error generating candidate {idx}: {e}")
                candidates.append((idx, {
                    "reasoning": f"Error: {str(e)}",
                    "answer": "",
                    "raw_response": ""
                }))

    # 按索引排序，保持顺序
    candidates.sort(key=lambda x: x[0])
    candidates = [c[1] for c in candidates]

    # 第二步：并发验证每个候选答案
    printgreen(f"[Best-of-N] Verifying {n} candidates with {max_workers} concurrent workers...")
    scored_candidates = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(verify_answer, query, img_path, candidates[i], model): i
            for i in range(len(candidates))
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                verification = future.result()
                scored_candidates.append((idx, {
                    "candidate": candidates[idx],
                    "verification": verification,
                    "index": idx
                }))
                printblue(f"[Best-of-N] Verified candidate {len(scored_candidates)}/{n}")
            except Exception as e:
                print(f"[Best-of-N] Error verifying candidate {idx}: {e}")
                scored_candidates.append((idx, {
                    "candidate": candidates[idx],
                    "verification": {
                        "reasoning": f"Verification error: {str(e)}",
                        "score": 0.0,
                        "is_correct": False
                    },
                    "index": idx
                }))

    # 按索引排序
    scored_candidates.sort(key=lambda x: x[0])
    scored_candidates = [sc[1] for sc in scored_candidates]

    # 第三步：选择得分最高的答案
    best_candidate = max(scored_candidates, key=lambda x: x["verification"]["score"])

    printgreen(f"[Best-of-N] Best candidate: #{best_candidate['index']+1} with score {best_candidate['verification']['score']:.3f}")

    # 返回结果
    result = {
        "response": best_candidate["candidate"]["answer"],
        "reasoning": best_candidate["candidate"]["reasoning"],
        "best_score": best_candidate["verification"]["score"],
        "best_index": best_candidate["index"],
        "all_candidates": candidates,
        "all_scores": [sc["verification"]["score"] for sc in scored_candidates],
        "verification_details": best_candidate["verification"]
    }

    return result
