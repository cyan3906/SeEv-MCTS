#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
监控 SC 实验进度（持续更新）
"""

import os
import sys
import json
import time
from datetime import datetime

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def monitor():
    experiments = [
        ("SC@maj8", "newoutputs/aime2026_sc_maj8_qwen30b_concurrent6"),
        ("SC@maj16", "newoutputs/aime2026_sc_maj16_qwen30b_concurrent6"),
        ("SC@maj32", "newoutputs/aime2026_sc_maj32_qwen30b_concurrent6")
    ]

    while True:
        os.system('cls' if os.name == 'nt' else 'clear')

        print("="*80)
        print(f"Self-Consistency Experiments Monitor - {datetime.now().strftime('%H:%M:%S')}")
        print("="*80)
        print()

        all_complete = True

        for exp_name, output_dir in experiments:
            print(f"{exp_name}:")

            if not os.path.exists(output_dir):
                print(f"  Status: Not started\n")
                all_complete = False
                continue

            # 检查检查点
            checkpoints = []
            for i in range(5, 31, 5):
                cp = os.path.join(output_dir, f"results_checkpoint_{i}.json")
                if os.path.exists(cp):
                    checkpoints.append(i)

            summary_file = os.path.join(output_dir, "summary.json")
            if os.path.exists(summary_file):
                with open(summary_file, 'r', encoding='utf-8') as f:
                    summary = json.load(f)
                print(f"  Status: ✓ COMPLETE")
                print(f"  Accuracy: {summary['accuracy']*100:.1f}%")
                print(f"  Time: {summary['total_time_seconds']/60:.1f} min")
            elif checkpoints:
                latest = checkpoints[-1]
                print(f"  Status: ⏳ IN PROGRESS")
                print(f"  Progress: {latest}/30 ({latest/30*100:.0f}%)")
                all_complete = False
            else:
                print(f"  Status: ⏳ Starting...")
                all_complete = False

            print()

        if all_complete:
            print("="*80)
            print("All experiments complete!")
            print("="*80)
            break

        print("Refreshing in 30 seconds... (Ctrl+C to exit)")
        try:
            time.sleep(30)
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
            break

if __name__ == "__main__":
    monitor()
