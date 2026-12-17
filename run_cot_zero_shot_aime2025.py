#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Zero-Shot CoT 实验 - AIME2025

配置:
- 方法: Zero-Shot Chain-of-Thought (0样本CoT)
- 模型: Qwen30B
- 数据集: AIME2025
- 并行度: 6个题目同时处理
"""

import os
import sys
import json
import time
import re
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# 设置环境变量
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from mllms.qwen30b_model import Qwen30B_Model

# 线程安全的打印
print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)

# Zero-Shot CoT 系统提示
SYSTEM_PROMPT = """You are an expert AI assistant that explains your reasoning step by step. Generate the final answer according to your thought chain.

# Strict Output Format Requirements
1.  You must output **only a valid JSON object** that strictly matches the following structure:
    {
        "chain_of_thought": "Your step-by-step reasoning process, written in natural language, with clear logical connections between each step",
        "final_answer": "The concise, accurate final result of your reasoning"
    }
2.  Ensure the JSON is **syntax error-free** (no trailing commas, correct quotation marks, valid key names).
3.  The `chain_of_thought` field must detail your thinking: what you analyzed first, what rules you applied, how you deduced intermediate conclusions, and why you rejected other possible answers (if applicable).
4.  The `final_answer` field must be a **direct response** to the user's question, avoiding redundant explanations.

Let us think step by step and generate the final answer that complies with the above format strictly."""

def create_model():
    """创建Qwen30B模型"""
    class SimpleLLMConfig:
        def __init__(self):
            self.name = 'qwen30b'
            self.temperature = 0.7
            self.max_output_len = 2048
            self.top_p = 1.0
            self.max_concurrency = 6
            self.max_workers = 6
            self.timeout = 90
            self.retries = 10
            self.max_rps = 0
            self.rate_limit_retries = 8

    # 加载.env配置
    env_file = os.path.join(project_root, ".env")
    if os.path.exists(env_file):
        with open(env_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    if key == "QWEN30B_API_KEY":
                        os.environ["OPENAI_API_KEY"] = value
                    elif key == "QWEN30B_API_URL":
                        if '/chat/completions' in value:
                            base_url = value.replace('/chat/completions', '')
                        else:
                            base_url = value
                        os.environ["OPENAI_API_BASE"] = base_url

    return Qwen30B_Model(SimpleLLMConfig())

def extract_number(text):
    """从文本中提取数字答案"""
    if not text:
        return None

    text = str(text).strip()

    # 匹配数字模式: 123, 123.45, -123, -123.45
    pattern = r'-?\d+\.?\d*'
    matches = re.findall(pattern, text)

    if matches:
        try:
            return float(matches[-1])
        except:
            return None

    return None

def parse_model_response(response_text):
    """解析模型响应，提取推理过程和答案"""
    if not response_text:
        return None, None, None

    try:
        # 尝试找到JSON对象
        json_match = re.search(r'\{[^{}]*"chain_of_thought"[^{}]*"final_answer"[^{}]*\}',
                              response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            result = json.loads(json_str)
            cot = result.get('chain_of_thought', '')
            answer_text = result.get('final_answer', '')
            answer_num = extract_number(answer_text)
            return cot, answer_text, answer_num
    except json.JSONDecodeError:
        pass

    # 备选：整个响应作为答案
    answer_num = extract_number(response_text)
    return response_text, response_text, answer_num

def process_single_question(item, model, question_idx, total_questions):
    """处理单个问题"""
    # 为AIME2025数据生成ID（如果没有id字段）
    question_id = item.get('id', question_idx + 1)
    question = item['question']  # AIME2025使用'question'字段
    ground_truth_str = item['answer']  # AIME答案是字符串格式

    # 将答案字符串转为数字（去掉前导0和特殊符号）
    try:
        # 移除可能的度数符号或其他符号
        clean_answer = ground_truth_str.replace('°', '').replace('^\\circ', '').strip()
        ground_truth = int(clean_answer)
    except:
        try:
            ground_truth = float(ground_truth_str)
        except:
            ground_truth = None

    safe_print(f"\n[{question_idx+1}/{total_questions}] 开始处理题目 ID: {question_id}")

    start_time = time.time()

    try:
        # 构造消息
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]

        # 调用模型
        response = model.get_response(messages=messages, json_format=None)
        response_text = response.get("response", [""])[0] if isinstance(response.get("response"), list) else response.get("response", "")

        # 解析响应
        cot, answer_text, predicted = parse_model_response(response_text)

        # 检查正确性
        is_correct = False
        if predicted is not None and ground_truth is not None:
            is_correct = abs(predicted - ground_truth) < 1e-5

        elapsed = time.time() - start_time

        result = {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
            'predicted': predicted,
            'answer_text': answer_text,
            'chain_of_thought': cot,
            'correct': is_correct,
            'time_elapsed': elapsed,
            'raw_response': response_text
        }

        status = "✓ 正确" if is_correct else "✗ 错误"
        safe_print(f"[{question_idx+1}/{total_questions}] ID {question_id}: {status} | "
                  f"预测={predicted}, 真实={ground_truth} | 耗时={elapsed:.1f}s")

        return result

    except Exception as e:
        safe_print(f"[{question_idx+1}/{total_questions}] ID {question_id}: 错误 - {str(e)}")
        return {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'ground_truth_str': ground_truth_str,
            'predicted': None,
            'answer_text': None,
            'chain_of_thought': None,
            'correct': False,
            'error': str(e)
        }

def load_aime2025_data():
    """加载AIME2025数据 (JSONL格式)"""
    data_file = os.path.join(project_root, "data", "AIME2025", "aime2025_combined.jsonl")
    data = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def save_results(results, output_dir, correct, total_valid, total_questions):
    """保存结果"""
    os.makedirs(output_dir, exist_ok=True)

    results_file = os.path.join(output_dir, "results.json")

    accuracy = correct / total_valid if total_valid > 0 else 0

    output_data = {
        'experiment': 'Zero-Shot CoT',
        'model': 'qwen30b',
        'dataset': 'AIME2025',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_questions': total_questions,
        'valid_predictions': total_valid,
        'correct': correct,
        'accuracy': accuracy,
        'results': results
    }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # 保存摘要
    summary_file = os.path.join(output_dir, "summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Zero-Shot CoT Experiment on AIME2025\n")
        f.write("=" * 70 + "\n")
        f.write(f"Model: Qwen30B\n")
        f.write(f"Dataset: AIME2025\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Questions: {total_questions}\n")
        f.write(f"Valid Predictions: {total_valid}\n")
        f.write(f"Correct: {correct}\n")
        f.write(f"Accuracy: {100*accuracy:.2f}%\n")
        f.write("=" * 70 + "\n")

    return results_file

def main():
    """主函数"""
    print("=" * 70)
    print("Zero-Shot CoT 实验 - AIME2025")
    print("=" * 70)
    print("配置:")
    print("  - 模型: Qwen30B")
    print("  - 方法: Zero-Shot Chain-of-Thought")
    print("  - 并行度: 6个题目同时处理")
    print("  - 数据集: AIME2025 (30道题)")
    print("=" * 70)

    # 创建模型
    print("\n正在初始化模型...")
    model = create_model()
    print("✓ 模型初始化完成")

    # 加载数据
    print("\n正在加载数据...")
    data = load_aime2025_data()
    print(f"✓ 加载完成，共 {len(data)} 道题目")

    # 准备输出目录
    output_dir = os.path.join(project_root, "newoutputs", "cot", "aime2025", "qwen30b_zero_shot")
    print(f"\n输出目录: {output_dir}")

    # 并行处理
    print("\n开始处理题目...")
    print("=" * 70)

    results = []
    correct = 0
    total_valid = 0

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=6) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(process_single_question, item, model, i, len(data)): i
            for i, item in enumerate(data)
        }

        # 收集结果
        for future in as_completed(future_to_idx):
            result = future.result()
            results.append(result)

            if result.get('predicted') is not None:
                total_valid += 1
                if result.get('correct', False):
                    correct += 1

            # 显示当前进度
            completed = len(results)
            current_acc = (correct / total_valid * 100) if total_valid > 0 else 0
            safe_print(f"\n--- 进度: {completed}/{len(data)} | "
                      f"当前准确率: {correct}/{total_valid} = {current_acc:.2f}% ---")

            # 每5题保存一次中间结果
            if completed % 5 == 0:
                save_results(results, output_dir, correct, total_valid, len(data))

    # 按ID排序结果
    results.sort(key=lambda x: x['id'])

    # 保存最终结果
    total_time = time.time() - start_time
    results_file = save_results(results, output_dir, correct, total_valid, len(data))

    # 输出最终统计
    accuracy = correct / total_valid if total_valid > 0 else 0

    print("\n" + "=" * 70)
    print("实验完成！")
    print("=" * 70)
    print(f"总题数: {len(data)}")
    print(f"有效预测: {total_valid}")
    print(f"正确数: {correct}")
    print(f"准确率: {100*accuracy:.2f}%")
    print(f"总耗时: {total_time:.1f}秒")
    print(f"平均每题: {total_time/len(data):.1f}秒")
    print("=" * 70)
    print(f"\n结果已保存到: {results_file}")
    print("=" * 70)

if __name__ == "__main__":
    main()
