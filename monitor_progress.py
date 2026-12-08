#!/usr/bin/env python3
"""
监控 v5.5 实验进度
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime, timedelta

def find_output_dir():
    """查找最新的输出目录"""
    # 先查找 newoutputs
    base = Path("newoutputs")
    if base.exists():
        dirs = [d for d in base.rglob("generation.json") if d.is_file()]
        if dirs:
            return max(dirs, key=lambda d: d.stat().st_mtime).parent

    # 再查找 outputs (Hydra 默认)
    base = Path("outputs")
    if base.exists():
        dirs = [d for d in base.rglob("generation.json") if d.is_file()]
        if dirs:
            return max(dirs, key=lambda d: d.stat().st_mtime).parent

    return None

def check_progress():
    """检查进度"""
    output_dir = find_output_dir()

    if not output_dir:
        print("[INFO] Output directory not found yet. Experiment may still be initializing...")
        return

    print(f"="*70)
    print(f"v5.5 Experiment Progress Monitor")
    print(f"="*70)
    print(f"Output dir: {output_dir}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"-"*70)

    # 检查 generation.json
    gen_file = output_dir / "generation.json"
    if gen_file.exists():
        try:
            with open(gen_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            total = len(data)
            completed = sum(1 for v in data.values()
                          if isinstance(v, dict) and v.get('response') and
                          v['response'] != "Failed to generate response!")
            failed = sum(1 for v in data.values()
                        if isinstance(v, dict) and v.get('response') == "Failed to generate response!")

            progress = completed / 134 * 100 if completed > 0 else 0

            print(f"Progress: {completed}/134 problems ({progress:.1f}%)")
            print(f"Failed: {failed}")

            # 预估剩余时间
            if completed > 0:
                # 检查第一个和最后一个完成的时间
                timestamps = []
                for v in data.values():
                    if isinstance(v, dict) and v.get('time'):
                        timestamps.append(v['time'])

                if timestamps and completed > 1:
                    avg_time = sum(timestamps) / len(timestamps)
                    remaining = 134 - completed
                    est_seconds = remaining * avg_time
                    est_time = timedelta(seconds=int(est_seconds))

                    print(f"Avg time/problem: {avg_time:.1f}s")
                    print(f"Estimated remaining: {est_time}")
                    print(f"Estimated completion: {(datetime.now() + est_time).strftime('%H:%M:%S')}")

            # 显示最近完成的题目
            if completed > 0:
                print(f"\nRecent completions:")
                count = 0
                for k, v in data.items():
                    if isinstance(v, dict) and v.get('response') and v['response'] != "Failed to generate response!":
                        answer = v.get('response', 'N/A')[:50]
                        print(f"  {k}: {answer}...")
                        count += 1
                        if count >= 3:
                            break

        except Exception as e:
            print(f"[ERROR] Failed to read generation.json: {e}")
    else:
        print("[INFO] generation.json not created yet. Experiment starting...")

    # 检查 token 使用
    usage_file = output_dir / "token_usage.json"
    if usage_file.exists():
        try:
            with open(usage_file, 'r', encoding='utf-8') as f:
                usage = json.load(f)

            if 'total' in usage:
                total_tokens = usage['total'].get('total_tokens', 0)
                print(f"\nToken usage: {total_tokens:,} tokens")
        except:
            pass

    print(f"="*70)

def main():
    while True:
        check_progress()
        print(f"\n[Press Ctrl+C to exit, refreshing in 60 seconds...]\n")
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
            break

if __name__ == "__main__":
    # 单次检查模式
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        check_progress()
    else:
        # 持续监控模式
        main()
