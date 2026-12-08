#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
继续 v5.7 实验，rollouts 从 6 降为 4
输出目录：aime2026_vpw_v5_7_qwen30b_r6（继续使用原目录）
"""
import subprocess
import sys
import os

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

output_dir = "aime2026_vpw_v5_7_qwen30b_r6"

print("=" * 80)
print(">>> 继续 v5.7 实验")
print("=" * 80)
print()
print("配置：")
print("  方法:      mctsv8_vpw_v5_7")
print("  模型:      Qwen3-30B")
print("  Rollouts:  4 (从 6 降低)")
print("  输出目录:  newoutputs/%s/" % output_dir)
print()
print("已完成问题: 4/30 (问题 9, 13, 18, 30)")
print("待处理:     26 个问题")
print()
print("=" * 80)
print()

# 运行命令
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_7',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=4',  # 从 6 降低到 4
    'mode=generate',
    'hydra.run.dir=newoutputs/%s' % output_dir,
]

print(">>> 运行命令:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print(">>> 实验运行中...")
print("=" * 80)
print()

result = subprocess.run(cmd)

if result.returncode == 0:
    print()
    print("=" * 80)
    print(">>> 实验完成!")
    print("=" * 80)
    print()
    print("结果保存至:")
    print("   D:\\New_AS_project_latest\\SeEv-MCTS-dev\\SeEv-MCTS-dev\\newoutputs\\%s\\" % output_dir)
    print("=" * 80)
else:
    print()
    print(">>> 实验失败，退出码: %d" % result.returncode)
    sys.exit(1)
