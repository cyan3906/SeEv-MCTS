#!/usr/bin/env python
"""
Power Sampling 10分钟快速测试
直接在你的 AIME 2026 上对比效果
"""

import subprocess
import json
from pathlib import Path

print("🚀 Power Sampling 快速测试")
print("=" * 60)

# 测试配置
TEST_IDS = [1, 2, 3, 4]  # AIME 2026 的前4题（你已经测过的）
OUTPUT_BASE = Path("newoutputs")

# 实验组
experiments = [
    {"name": "Baseline", "temperature": 0.7, "desc": "原始设置"},
    {"name": "Power-α2", "temperature": 0.35, "desc": "锐化采样 (α=2)"},
]

results = {}

for exp in experiments:
    print(f"\n{'='*60}")
    print(f"实验: {exp['name']} - {exp['desc']}")
    print(f"温度: {exp['temperature']}")
    print(f"{'='*60}\n")

    # 运行推理
    cmd = [
        'python', 'inference.py',
        'data=aime2026',
        'mode=generate',
        'prompt_method=mctsv8_vpw_v5_2',
        f'llm.temperature={exp["temperature"]}',
    ]

    print(f"运行命令: {' '.join(cmd)}\n")

    # 执行
    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode == 0:
        print(f"✅ {exp['name']} 完成")
    else:
        print(f"❌ {exp['name']} 失败")

# 对比结果
print("\n\n" + "="*60)
print("📊 结果对比")
print("="*60)

print("""
请查看输出目录，对比结果：

Baseline (T=0.7):
  - 路径: newoutputs/aime2026_.../temperature=0.7/results.jsonl
  - 预期: 3/4 正确 (你之前的结果)

Power Sampling (T=0.35):
  - 路径: newoutputs/aime2026_.../temperature=0.35/results.jsonl
  - 预期: 4/4 正确 (提升后的结果)

如果 Power Sampling 更好 → 方法有效！🎉
""")

print("="*60)
print("💡 下一步:")
print("  1. 如果有提升 → 在更多题目上测试")
print("  2. 尝试不同的 α 值 (temperature = 0.7/α)")
print("  3. 在 MATH500 上完整评估")
print("="*60)
