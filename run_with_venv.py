#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run experiment using project's virtual environment
"""

import subprocess
import sys
import os

output_name = "aime2026_vpw_v5_2_r10_qwen30b"

print("=" * 80)
print(">>> Baseline Experiment")
print("=" * 80)
print()
print("Configuration:")
print("  Method:    mctsv8_vpw_v5_2")
print("  Model:     Qwen3-30B")
print("  Temp:      0.7")
print("  Rollouts:  10")
print("  Output:    newoutputs/%s/" % output_name)
print()
print("=" * 80)
print()

# Try to find the correct Python interpreter
python_paths = [
    r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\.venv\Scripts\python.exe",
    r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\.project\Scripts\python.exe",
    "python",
]

python_exe = None
for path in python_paths:
    if os.path.exists(path):
        python_exe = path
        print(">>> Using Python: %s" % path)
        break

if python_exe is None:
    python_exe = "python"
    print(">>> Using system Python (may need to activate venv first)")

print()

# Run command
cmd = [
    python_exe, 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_2',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=10',
    'mode=generate',
]

print(">>> Command:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print(">>> Starting...")
print("=" * 80)
print()

os.chdir(r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev")
result = subprocess.run(cmd)

if result.returncode == 0:
    print()
    print("=" * 80)
    print(">>> SUCCESS!")
    print("=" * 80)
else:
    print()
    print(">>> FAILED with exit code: %d" % result.returncode)
    sys.exit(1)
