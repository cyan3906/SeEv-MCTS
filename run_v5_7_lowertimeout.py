#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run v5.7 with reduced timeout/retries to avoid long hangs
"""
import subprocess
import sys
import os

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

output_name = "aime2026_vpw_v5_7_qwen30b_r6_fast"

print("=" * 80)
print(">>> v5.7 Experiment (Adjusted Timeout)")
print("=" * 80)
print()
print("Configuration:")
print("  Method:    mctsv8_vpw_v5_7")
print("  Model:     Qwen3-30B")
print("  Timeout:   30s (降低自 90s)")
print("  Retries:   3 (降低自 10)")
print("  Rollouts:  6")
print("  Output:    newoutputs/%s/" % output_name)
print()
print("调整说明：")
print("  - 降低超时设置以快速发现API问题")
print("  - 失败时最多等待 30×3=90秒 而非 900秒")
print("=" * 80)
print()

cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_7',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'llm.timeout=30',
    'llm.retries=3',
    'prompt_method.mcts_rollouts=6',
    'mode=generate',
    'hydra.run.dir=newoutputs/%s' % output_name,
]

print(">>> Running command:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print()

result = subprocess.run(cmd)

if result.returncode == 0:
    print("\n" + "=" * 80)
    print(">>> 实验完成")
    print("=" * 80)
else:
    print("\n>>> 实验失败，退出码: %d" % result.returncode)
    sys.exit(1)
