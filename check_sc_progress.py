#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检查 Self-Consistency 实验进度"""

import os
import sys
import json
from datetime import datetime

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def check_sc_progress():
    print("="*80)
    print("Self-Consistency Experiments Progress")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print()

    experiments = [
        ("SC@maj8", "newoutputs/aime2026_sc_maj8_qwen30b_concurrent6"),
        ("SC@maj16", "newoutputs/aime2026_sc_maj16_qwen30b_concurrent6"),
        ("SC@maj32", "newoutputs/aime2026_sc_maj32_qwen30b_concurrent6")
    ]

    for exp_name, output_dir in experiments:
        print(f"{exp_name}:")

        if not os.path.exists(output_dir):
            print(f"  Status: Not started yet\n")
            continue

        # 检查检查点
        checkpoints = []
        for i in range(5, 31, 5):
            checkpoint_file = os.path.join(output_dir, f"results_checkpoint_{i}.json")
            if os.path.exists(checkpoint_file):
                checkpoints.append((i, checkpoint_file))

        # 检查完成状态
        summary_file = os.path.join(output_dir, "summary.json")
        if os.path.exists(summary_file):
            with open(summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            print(f"  Status: ✓ COMPLETE")
            print(f"  Accuracy: {summary['accuracy']*100:.1f}% ({summary['correct']}/30)")
            print(f"  Avg Consistency: {summary.get('avg_consistency_rate', 0):.1%}")
            print(f"  Total Time: {summary['total_time_seconds']/60:.1f} min")
        elif checkpoints:
            latest_num, latest_file = checkpoints[-1]
            with open(latest_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            correct = sum(1 for r in results if r.get('is_correct', False))
            print(f"  Status: ⏳ IN PROGRESS")
            print(f"  Progress: {latest_num}/30 ({latest_num/30*100:.0f}%)")
            print(f"  Correct so far: {correct}/{latest_num} ({correct/latest_num*100:.1f}%)")
        else:
            print(f"  Status: ⏳ Starting...")

        print()

    print("="*80)

if __name__ == "__main__":
    check_sc_progress()
