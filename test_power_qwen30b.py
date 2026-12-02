#!/usr/bin/env python
"""
在 Qwen30B + mctsv8_vpw_v5_2 上测试 Power Sampling
对比你已有的 20/30 结果
"""

import subprocess

print("🚀 Power Sampling 测试 (Qwen30B)")
print("=" * 60)
print("Baseline: 20/30 (66.7%) - 已有结果")
print("Target:   22-23/30 (73-77%) - Power Sampling 预期")
print("=" * 60)

# 测试 Power Sampling
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_2',
    'llm.temperature=0.35',  # ← Power Sampling (α=2)
    'mode=generate',
]

print(f"\n运行: {' '.join(cmd)}\n")
subprocess.run(cmd)

print("\n" + "="*60)
print("✅ 测试完成！")
print("查看结果: newoutputs/aime2026_vpw_v5_2_*/summary.json")
print("=" * 60)
