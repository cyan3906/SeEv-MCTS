#!/usr/bin/env python
"""
实验：mctsv8_vpw_v5_2 + Qwen3-30B Baseline
配置：T=0.7, rollouts=10, AIME 2026
"""

import subprocess
import sys
from datetime import datetime

print("=" * 70)
print("🚀 实验配置")
print("=" * 70)
print("方法:    mctsv8_vpw_v5_2")
print("模型:    Qwen3-30B (xop3qwen30b)")
print("温度:    0.7 (baseline)")
print("Rollouts: 10")
print("数据集:   AIME 2026 (30题)")
print("=" * 70)
print()

# 建议的输出目录名
suggestions = [
    "aime2026_vpw_v5_2_qwen30b_T0.7_r10",
    "aime2026_vpw52_qwen30b_baseline_r10",
    "aime2026_vpw_v5_2_qwen30b_baseline",
]

print("📁 建议的输出目录名：")
for i, name in enumerate(suggestions, 1):
    print(f"   {i}. {name}")
print()

# 让用户确认
print("⚠️  请确认：")
print("   1. 你想用哪个目录名？(1/2/3 或输入自定义名称)")
print("   2. Qwen3-30B 的配置是什么？(llm 参数)")
print()
print("💡 示例运行命令：")
print()
print("python inference.py \\")
print("    data=aime2026 \\")
print("    prompt_method=mctsv8_vpw_v5_2 \\")
print("    llm=??? \\  # ← 需要确认")
print("    llm.temperature=0.7 \\")
print("    prompt_method.mcts_rollouts=10 \\")
print("    mode=generate")
print()
print("=" * 70)
print("⏸️  等待用户确认配置...")
print("=" * 70)
