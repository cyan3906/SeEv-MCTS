#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run v5.7 on AIME2026 with Qwen3-30B, rollouts=6
Output: aime2026_vpw_v5_7_qwen30b_r6
"""

import subprocess
import sys
import os

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

output_name = "aime2026_vpw_v5_7_qwen30b_r6"

print("=" * 80)
print(">>> v5.7 Experiment Starting")
print("=" * 80)
print()
print("Configuration:")
print("  Method:    mctsv8_vpw_v5_7")
print("  Model:     Qwen3-30B (xop3qwen30b)")
print("  Temp:      0.7")
print("  Rollouts:  6")
print("  Dataset:   AIME 2026 (30 problems)")
print("  Output:    newoutputs/%s/" % output_name)
print()
print("Features:")
print("  - Enhanced code execution with improved prompts")
print("  - Result validation for code outputs")
print("  - 1.10x verified boost multiplier")
print("  - 0.6 code quality threshold")
print("=" * 80)
print()

# Run command
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_7',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=6',
    'mode=generate',
    'hydra.run.dir=newoutputs/aime2026_vpw_v5_7_qwen30b_r6',
]

print(">>> Running command:")
print("   " + " \\\n      ".join(cmd))
print()
print("=" * 80)
print(">>> Experiment running...")
print("=" * 80)
print()

result = subprocess.run(cmd)

if result.returncode == 0:
    print()
    print("=" * 80)
    print(">>> Experiment completed successfully!")
    print()
    print("Results saved to:")
    print("   D:\\New_AS_project_latest\\SeEv-MCTS-dev\\SeEv-MCTS-dev\\newoutputs\\%s\\" % output_name)
    print()
    print("Key files:")
    print("   - generation.json: Main results with all details")
    print("   - config.yaml: Experiment configuration")
    print("   - token_usage.json: Token usage statistics")
    print("   - tree_results/: Search trees for each problem")
    print("   - inference.log: Detailed execution log")
    print("=" * 80)
else:
    print()
    print(">>> Experiment failed with exit code: %d" % result.returncode)
    sys.exit(1)
