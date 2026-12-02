#!/usr/bin/env python
"""
Baseline 实验：mctsv8_vpw_v5_2 + Qwen3-30B + rollouts=10
输出目录：aime2026_vpw_v5_2_r10_qwen30b
"""

import subprocess
import sys

output_name = "aime2026_vpw_v5_2_r10_qwen30b"

print("=" * 80)
print("🚀 Baseline 实验")
print("=" * 80)
print()
print("配置：")
print("  方法:      mctsv8_vpw_v5_2")
print("  模型:      Qwen3-30B (xop3qwen30b)")
print("  温度:      0.7")
print("  Rollouts:  10")
print("  数据集:    AIME 2026 (30题)")
print(f"  输出目录:  newoutputs/{output_name}/")
print()
print("=" * 80)
print()

# 运行命令
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_2',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=10',
    'mode=generate',
]

print("▶️  运行命令:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print("🚀 开始运行...")
print("=" * 80)
print()

result = subprocess.run(cmd)

if result.returncode == 0:
    print()
    print("=" * 80)
    print("✅ 实验完成！")
    print()
    print(f"📊 结果保存在:")
    print(f"   D:\\New_AS_project_latest\\SeEv-MCTS-dev\\SeEv-MCTS-dev\\newoutputs\\{output_name}\\")
    print()
    print("📝 关键文件:")
    print("   - summary.json: 总体统计")
    print("   - results.jsonl: 每题详细结果")
    print("   - config.json: 实验配置")
    print("   - trees/: 每题的搜索树（如果保存）")
    print("=" * 80)
else:
    print()
    print("❌ 实验失败，返回码:", result.returncode)
    sys.exit(1)
