#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在单个问题上测试 v5.7，快速诊断问题
"""
import subprocess
import sys

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

print("=" * 80)
print(">>> v5.7 单问题测试")
print("=" * 80)
print()
print("配置：")
print("  测试问题: 1 个")
print("  Rollouts: 4")
print("  Timeout:  30s (降低自 90s)")
print("  Retries:  3 (降低自 10)")
print()
print("目标：快速诊断 API 调用问题")
print("=" * 80)
print()

cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'data.max_samples=1',  # 只测试 1 个问题
    'prompt_method=mctsv8_vpw_v5_7',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'llm.timeout=30',
    'llm.retries=3',
    'prompt_method.mcts_rollouts=4',
    'mode=generate',
    'hydra.run.dir=newoutputs/v5_7_test_single',
]

print(">>> 运行命令:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print()

result = subprocess.run(cmd)
sys.exit(result.returncode)
