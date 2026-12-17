import time
import os
import json
from pydantic import BaseModel
import base64
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from collections import Counter

from .prompts import system_prompt, verifier_prompt
from prompt_methods.usage_utils import take_snapshot, usage_between, merge_usage, usage_from_calls
from prompt_methods.answer_utils import (
    unpack_response, call_info, parse_json_object, extract_final_answer, classify_failure, gold_metrics,
)
from tools.color_print import *

class Answer(BaseModel):
    reasoning: str
    answer: str

class VerificationScore(BaseModel):
    reasoning: str
    score: float  # 0-1 之间的分数
    is_correct: bool

def generate_candidate(query: str, img_path: str, model, temperature: float = 0.8) -> Dict[str, Any]:
    """生成一个候选答案。返回的 dict 额外带有 usage(逐次调用 token/finish_reason)、parse_mode、failure_reason。"""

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
        response_text, metas = unpack_response(response)
        info = call_info(metas)

        if not response_text:
            return {
                "reasoning": "No response received",
                "answer": "",
                "raw_response": str(response),
                "usage": info,
                "parse_mode": "none",
                "failure_reason": classify_failure(response_text, "", info),
            }

        data, parse_mode = parse_json_object(response_text)
        if data is not None and str(data.get("answer", "")).strip():
            reasoning = str(data.get("reasoning", ""))
            answer = str(data.get("answer", "")).strip()
        else:
            # JSON 不可用：整段文本当作推理，并从中抽取答案（而不是把整段文本当答案）
            reasoning = response_text
            answer = extract_final_answer(response_text)
            parse_mode = "raw_text" if data is None else parse_mode + "_no_answer"

        return {
            "reasoning": reasoning,
            "answer": answer,
            "raw_response": response_text,
            "usage": info,
            "parse_mode": parse_mode,
            "failure_reason": classify_failure(response_text, answer, info),
        }
    except Exception as e:
        return {
            "reasoning": f"Error: {str(e)}",
            "answer": "",
            "raw_response": "",
            "usage": call_info([]),
            "parse_mode": "none",
            "failure_reason": "exception",
        }

def verify_answer(query: str, img_path: str, candidate: Dict[str, Any], model,
                  verifier_max_chars: Optional[int] = 500) -> Dict[str, Any]:
    """使用模型作为验证器，对候选答案进行评分。

    verifier_max_chars: 验证器能看到的推理长度上限（默认 500，保持与旧结果一致；None = 全文）。
    """
    reasoning_text = candidate['reasoning']
    if verifier_max_chars is not None and len(reasoning_text) > verifier_max_chars:
        reasoning_text = reasoning_text[:verifier_max_chars] + "..."

    prompt = f"""You are a verifier. Evaluate the correctness of this solution.

**Problem**: {query}

**Proposed Solution**:
Reasoning: {reasoning_text}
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
        response_text, metas = unpack_response(response)
        info = call_info(metas)

        if not response_text:
            return {
                "reasoning": "No verification response",
                "score": 0.5,
                "is_correct": False,
                "usage": info,
                "parse_mode": "none",
                "default_score_used": True,   # 分数是兜底值，不是验证器真实给出的
            }

        data, parse_mode = parse_json_object(response_text)
        if data is not None and "score" in data:
            try:
                score = float(data["score"])
                return {
                    "reasoning": str(data.get("reasoning", "")),
                    "score": score,
                    "is_correct": data.get("is_correct", False),
                    "usage": info,
                    "parse_mode": parse_mode,
                    "default_score_used": False,
                }
            except (TypeError, ValueError):
                pass
        # JSON 解析失败，给默认分数
        return {
            "reasoning": response_text[:200],
            "score": 0.5,
            "is_correct": False,
            "usage": info,
            "parse_mode": "failed",
            "default_score_used": True,
        }

    except Exception as e:
        return {
            "reasoning": f"Verification error: {str(e)}",
            "score": 0.0,
            "is_correct": False,
            "usage": call_info([]),
            "parse_mode": "none",
            "default_score_used": True,
        }

def best_of_n_forward(query: str, img_path: str, model, n: int = 5, temperature: float = 0.8, max_workers: int = 6,
                      gold: Optional[str] = None, verifier_max_chars: Optional[int] = 500) -> Dict[str, Any]:
    """
    Best-of-N 方法实现（支持并发）

    Args:
        query: 问题文本
        img_path: 图片路径
        model: 语言模型
        n: 生成候选答案的数量
        temperature: 采样温度
        max_workers: 最大并发数
        gold: 可选标准答案，仅用于事后统计 pass@N / selected_correct，不参与选择
        verifier_max_chars: 验证器可见的推理长度上限（None=全文）

    Returns:
        包含最佳答案和相关信息的字典
    """
    printgreen(f"[Best-of-N] Generating {n} candidate answers with {max_workers} concurrent workers...")

    t_start = time.time()
    snap_start = take_snapshot(model)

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

    t_gen_end = time.time()
    snap_gen_end = take_snapshot(model)

    # 第二步：并发验证每个候选答案
    printgreen(f"[Best-of-N] Verifying {n} candidates with {max_workers} concurrent workers...")
    scored_candidates = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(verify_answer, query, img_path, candidates[i], model, verifier_max_chars): i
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
                        "is_correct": False,
                        "usage": call_info([]),
                        "parse_mode": "none",
                        "default_score_used": True,
                    },
                    "index": idx
                }))

    # 按索引排序
    scored_candidates.sort(key=lambda x: x[0])
    scored_candidates = [sc[1] for sc in scored_candidates]

    t_ver_end = time.time()
    snap_ver_end = take_snapshot(model)

    # 第三步：选择得分最高的答案
    best_candidate = max(scored_candidates, key=lambda x: x["verification"]["score"])

    printgreen(f"[Best-of-N] Best candidate: #{best_candidate['index']+1} with score {best_candidate['verification']['score']:.3f}")

    # ---- 统计信息 ----
    all_scores = [sc["verification"]["score"] for sc in scored_candidates]
    best_score = best_candidate["verification"]["score"]
    n_tied_best = sum(1 for s in all_scores if s == best_score)  # >1 说明验证器没有区分度，max() 取了第一个

    # 候选答案的分布（用来看 BoN 选出的答案是否也是多数答案）
    cand_answers = [c["answer"].strip() for c in candidates]
    valid_answers = [a for a in cand_answers if a]
    answer_counts = dict(Counter(valid_answers))
    n_valid = len(valid_answers)
    selected_answer = best_candidate["candidate"]["answer"].strip()
    majority_answer, majority_votes = (None, 0)
    if answer_counts:
        majority_answer, majority_votes = Counter(valid_answers).most_common(1)[0]

    # 验证器给每个答案的平均分，以及它自己判定为正确的候选数
    score_by_answer: Dict[str, List[float]] = {}
    for sc in scored_candidates:
        a = sc["candidate"]["answer"].strip()
        if a:
            score_by_answer.setdefault(a, []).append(sc["verification"]["score"])
    mean_score_by_answer = {a: sum(v) / len(v) for a, v in score_by_answer.items()}

    # 失败原因 / 截断 / 验证器兜底分统计
    failure_reasons = dict(Counter(c.get("failure_reason") for c in candidates if c.get("failure_reason")))
    n_truncated = sum(1 for c in candidates if (c.get("usage") or {}).get("truncated"))
    parse_modes = dict(Counter(c.get("parse_mode") for c in candidates))
    n_verifier_default = sum(1 for sc in scored_candidates if sc["verification"].get("default_score_used"))
    n_verifier_truncated = sum(1 for sc in scored_candidates if (sc["verification"].get("usage") or {}).get("truncated"))

    # token 统计：优先累加逐次调用的 usage（并发跑多道题、共用同一个 model 时依然准确）；
    # 模型不提供逐次 usage 时，退回到阶段快照相减（只在题目串行时准确）。
    gen_usage = usage_from_calls([c.get("usage") for c in candidates])
    ver_usage = usage_from_calls([sc["verification"].get("usage") for sc in scored_candidates])
    if gen_usage is None or ver_usage is None:
        gen_usage = usage_between(snap_gen_end, snap_start)
        ver_usage = usage_between(snap_ver_end, snap_gen_end)
    total_usage = merge_usage(gen_usage, ver_usage)
    if total_usage["available"]:
        printgreen(
            f"[Best-of-N] Tokens: prompt={total_usage['prompt_tokens']} "
            f"completion={total_usage['completion_tokens']} total={total_usage['total_tokens']} "
            f"(generation={gen_usage['total_tokens']}, verification={ver_usage['total_tokens']})"
        )

    # 返回结果
    result = {
        "response": best_candidate["candidate"]["answer"],
        "reasoning": best_candidate["candidate"]["reasoning"],
        "best_score": best_score,
        "best_index": best_candidate["index"],
        "all_candidates": candidates,
        "all_scores": all_scores,
        "verification_details": best_candidate["verification"],
        # --- 新增 ---
        "n": n,
        "n_valid_candidates": n_valid,            # 解析出非空答案的候选数
        "n_failed_candidates": len(candidates) - n_valid,
        "all_answers": cand_answers,
        "answer_counts": answer_counts,
        "mean_score_by_answer": mean_score_by_answer,
        "verifier_is_correct_flags": [sc["verification"].get("is_correct", False) for sc in scored_candidates],
        "n_tied_best": n_tied_best,
        "selected_is_majority": bool(selected_answer) and selected_answer == majority_answer,
        "majority_answer": majority_answer,
        "majority_votes": majority_votes,
        "failure_reasons": failure_reasons,
        "n_truncated_candidates": n_truncated,
        "candidate_parse_modes": parse_modes,
        "n_verifier_default_scores": n_verifier_default,
        "n_verifier_truncated": n_verifier_truncated,
        "verifier_max_chars": verifier_max_chars,
        "candidate_usage": [c.get("usage") for c in candidates],       # 逐候选 token / finish_reason / 延迟
        "verification_usage": [sc["verification"].get("usage") for sc in scored_candidates],
        "token_usage": {
            "total": total_usage,
            "generation": gen_usage,
            "verification": ver_usage,
        },
        "timing": {
            "total_seconds": t_ver_end - t_start,
            "generation_seconds": t_gen_end - t_start,
            "verification_seconds": t_ver_end - t_gen_end,
        },
    }

    result.update(gold_metrics(cand_answers, best_candidate["candidate"]["answer"], gold))
    return result
