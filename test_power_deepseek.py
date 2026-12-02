#!/usr/bin/env python
"""
Power Sampling 快速测试 - 基于你的最佳 Baseline
Baseline: mctsv8_vpw_v5_2 + DeepSeek + T=0.7 → 20/30 (66.7%)
"""

import subprocess

print("🚀 Power Sampling 测试")
print("=" * 70)
print("Baseline: mctsv8_vpw_v5_2 + DeepSeek + T=0.7 → 20/30 (66.7%)")
print("Target:   mctsv8_vpw_v5_2 + DeepSeek + T=0.35 → ?/30 (预期 73-77%)")
print("=" * 70)
print()
print("⚠️  注意: 使用温度近似方法（T=0.35 ≈ α=2）")
print("    这是最简单的 Power Sampling，不需要 logprobs")
print()
print("=" * 70)

# 测试 Power Sampling
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_2',
    'llm=deepseek',
    'llm.temperature=0.35',  # ← Power Sampling (α=2)
    'mode=generate',
]

print(f"\n▶️  运行: {' '.join(cmd)}\n")
print("=" * 70)

subprocess.run(cmd)

print("\n" + "="*70)
print("✅ 测试完成！")
print()
print("📊 查看结果:")
print("   - Baseline: newoutputs/aime2026_vpw_v5_2_r6/summary.json")
print("   - Power:    newoutputs/aime2026_vpw_v5_2_*/summary.json (新生成)")
print()
print("💡 预期:")
print("   - 如果从 20/30 → 22-23/30，提升 2-3 题 → 方法有效！")
print("   - 如果提升明显，可以考虑:")
print("     1. 测试其他 α 值 (T=0.5, 0.4, 0.3)")
print("     2. 在 Qwen30B 上测试（支持 logprobs，更强的评分）")
print("=" * 70)
