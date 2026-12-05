#!/usr/bin/env python3
"""
从日志文件分析 v5.4 运行结果（忽略 results.jsonl 中的旧数据）
只使用日志中的 [OK] 和 [X] 标记进行统计
"""

import re
import sys
from pathlib import Path

def parse_log_results(log_file):
    """从日志文件中提取结果"""
    results = []

    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            # 匹配格式: [OK] test_xxx: pred=..., gold=..., time
            # 或: [X] test_xxx: pred=..., gold=..., time
            match = re.match(r'\[(OK|X)\]\s+([^:]+):\s+pred=([^,]+),\s+gold=([^,]+),\s+([\d.]+)s', line)
            if match:
                status, problem_id, pred, gold, time = match.groups()
                results.append({
                    'id': problem_id,
                    'correct': status == 'OK',
                    'pred': pred,
                    'gold': gold,
                    'time': float(time)
                })

    return results


def analyze_results(model_name, results):
    """分析结果统计"""
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    incorrect = total - correct

    correct_problems = [r['id'] for r in results if r['correct']]
    incorrect_problems = [r['id'] for r in results if not r['correct']]

    avg_time = sum(r['time'] for r in results) / total if total > 0 else 0
    correct_avg_time = sum(r['time'] for r in results if r['correct']) / correct if correct > 0 else 0
    incorrect_avg_time = sum(r['time'] for r in results if not r['correct']) / incorrect if incorrect > 0 else 0

    return {
        'model': model_name,
        'total': total,
        'correct': correct,
        'incorrect': incorrect,
        'accuracy': correct / total * 100 if total > 0 else 0,
        'correct_problems': correct_problems,
        'incorrect_problems': incorrect_problems,
        'avg_time': avg_time,
        'correct_avg_time': correct_avg_time,
        'incorrect_avg_time': incorrect_avg_time
    }


def print_report(deepseek_stats, qwen_stats):
    """打印分析报告"""
    print("=" * 70)
    print("v5.4 实时运行结果分析（基于日志）")
    print("=" * 70)
    print()

    # DeepSeek
    ds = deepseek_stats
    print(f"DeepSeek:")
    print(f"  已完成: {ds['total']}/60 题")
    print(f"  正确: {ds['correct']} 题")
    print(f"  错误: {ds['incorrect']} 题")
    print(f"  准确率: {ds['accuracy']:.1f}%")
    print(f"  平均时间: {ds['avg_time']:.1f}s")
    print(f"    正确题目平均: {ds['correct_avg_time']:.1f}s")
    print(f"    错误题目平均: {ds['incorrect_avg_time']:.1f}s")

    if ds['correct'] > 0:
        print(f"\n  做对的题目 ({ds['correct']}个):")
        for i, pid in enumerate(ds['correct_problems'], 1):
            print(f"    {i}. {pid}")

    print()

    # Qwen30B
    qw = qwen_stats
    print(f"Qwen30B:")
    print(f"  已完成: {qw['total']}/60 题")
    print(f"  正确: {qw['correct']} 题")
    print(f"  错误: {qw['incorrect']} 题")
    print(f"  准确率: {qw['accuracy']:.1f}%")
    print(f"  平均时间: {qw['avg_time']:.1f}s")
    print(f"    正确题目平均: {qw['correct_avg_time']:.1f}s")
    print(f"    错误题目平均: {qw['incorrect_avg_time']:.1f}s")

    if qw['correct'] > 0:
        print(f"\n  做对的题目 ({qw['correct']}个):")
        for i, pid in enumerate(qw['correct_problems'], 1):
            print(f"    {i}. {pid}")

    print()
    print("=" * 70)

    # 对比分析
    print("对比分析:")
    print(f"  准确率: DeepSeek {ds['accuracy']:.1f}% vs Qwen30B {qw['accuracy']:.1f}%")

    if qw['accuracy'] > ds['accuracy']:
        diff = qw['accuracy'] - ds['accuracy']
        print(f"  Qwen30B 领先 {diff:.1f}%")
    elif ds['accuracy'] > qw['accuracy']:
        diff = ds['accuracy'] - qw['accuracy']
        print(f"  DeepSeek 领先 {diff:.1f}%")
    else:
        print(f"  准确率相同")

    # 两个模型都做对的题目
    common_correct = set(ds['correct_problems']) & set(qw['correct_problems'])
    if common_correct:
        print(f"\n  两个模型都做对的题目 ({len(common_correct)}个):")
        for pid in sorted(common_correct):
            print(f"    - {pid}")

    # 只有一个模型做对的题目
    only_ds = set(ds['correct_problems']) - set(qw['correct_problems'])
    only_qw = set(qw['correct_problems']) - set(ds['correct_problems'])

    if only_ds:
        print(f"\n  只有 DeepSeek 做对的题目 ({len(only_ds)}个):")
        for pid in sorted(only_ds):
            print(f"    - {pid}")

    if only_qw:
        print(f"\n  只有 Qwen30B 做对的题目 ({len(only_qw)}个):")
        for pid in sorted(only_qw):
            print(f"    - {pid}")

    print()
    print("=" * 70)

    # v5.2 对比
    print("与 v5.2 对比:")
    print(f"  v5.2 在这60题上: 0/60 = 0.0%")
    print(f"  v5.4 DeepSeek:   {ds['correct']}/{ds['total']} = {ds['accuracy']:.1f}%  (改进 +{ds['accuracy']:.1f}%)")
    print(f"  v5.4 Qwen30B:    {qw['correct']}/{qw['total']} = {qw['accuracy']:.1f}%  (改进 +{qw['accuracy']:.1f}%)")
    print()
    print("=" * 70)


def main():
    ROOT = Path(__file__).resolve().parent.parent

    # 日志文件路径
    deepseek_log = ROOT / "logs" / "v5_4_deepseek.log"
    qwen_log = ROOT / "logs" / "v5_4_qwen30b.log"

    if not deepseek_log.exists():
        print(f"错误: 找不到 DeepSeek 日志文件: {deepseek_log}")
        return

    if not qwen_log.exists():
        print(f"错误: 找不到 Qwen30B 日志文件: {qwen_log}")
        return

    # 解析日志
    print("正在分析日志...")
    deepseek_results = parse_log_results(deepseek_log)
    qwen_results = parse_log_results(qwen_log)

    # 统计分析
    deepseek_stats = analyze_results("DeepSeek", deepseek_results)
    qwen_stats = analyze_results("Qwen30B", qwen_results)

    # 打印报告
    print_report(deepseek_stats, qwen_stats)


if __name__ == "__main__":
    main()
