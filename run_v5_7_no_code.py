#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行 v5.7，但禁用代码执行来避免卡顿
"""
import subprocess
import sys
import os

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

output_dir = "aime2026_vpw_v5_7_no_code_r4"

print("=" * 80)
print(">>> v5.7 实验（禁用代码执行）")
print("=" * 80)
print()
print("配置：")
print("  方法:      mctsv8_vpw_v5_7")
print("  模型:      xop3qwen30b")
print("  Rollouts:  4")
print("  代码执行:  禁用（避免卡顿）")
print("  输出:      newoutputs/%s/" % output_dir)
print()
print("说明：禁用代码执行后，v5.7 将以纯推理方式运行")
print("=" * 80)
print()

cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_7',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=4',
    'prompt_method.code_exec_enabled=False',  # 关键：禁用代码执行
    'mode=generate',
    'hydra.run.dir=newoutputs/%s' % output_dir,
]

print(">>> 运行命令:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print()

result = subprocess.run(cmd)

if result.returncode == 0:
    print()
    print("=" * 80)
    print(">>> 实验完成!")
    print("=" * 80)
else:
    print()
    print(">>> 实验失败，退出码: %d" % result.returncode)
    sys.exit(1)
