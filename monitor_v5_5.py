#!/usr/bin/env python3
"""
监控 v5.5 实验进度 - 更新版
"""

import os
import json
import time
from pathlib import Path
from datetime import datetime, timedelta

def find_output_dir():
    """查找输出目录"""
    # 直接检查指定的目录
    target = Path("newoutputs/math500_level5_vpw_v5_5_qwen30b")
    if target.exists():
        return target

    # 备选：查找其他可能的目录
    for base in [Path("newoutputs"), Path("outputs")]:
        if not base.exists():
            continue

        # 查找包含 generation.json 的最新目录
        gen_files = list(base.rglob("generation.json"))
        if gen_files:
            return max(gen_files, key=lambda f: f.stat().st_mtime).parent

    return None

def check_progress():
    """检查进度"""
    output_dir = find_output_dir()

    if not output_dir:
        print("[INFO] Output directory not found. Experiment may still be initializing...")
        print("[CHECK] Looking for: newoutputs/math500_level5_vpw_v5_5_qwen30b/")
        return

    print(f"="*70)
    print(f"v5.5 Experiment Progress Monitor")
    print(f"="*70)
    print(f"Output: {output_dir}")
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

            print(f"Progress: {completed}/134 ({progress:.1f}%)")
            if failed > 0:
                print(f"Failed: {failed}")

            # 进度条
            bar_length = 50
            filled = int(bar_length * completed / 134)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"[{bar}]")

            # 预估剩余时间
            if completed > 1:
                times = [v.get('time', 0) for v in data.values()
                        if isinstance(v, dict) and v.get('time')]

                if times:
                    avg_time = sum(times) / len(times)
                    remaining = 134 - completed
                    est_seconds = remaining * avg_time
                    est_time = timedelta(seconds=int(est_seconds))

                    print(f"\nAvg time: {avg_time:.1f}s/problem")
                    print(f"Remaining: ~{est_time}")
                    eta = datetime.now() + est_time
                    print(f"ETA: {eta.strftime('%H:%M:%S')}")

            # Token 使用
            usage_file = output_dir / "token_usage.json"
            if usage_file.exists():
                try:
                    with open(usage_file, 'r', encoding='utf-8') as f:
                        usage = json.load(f)
                    if 'total' in usage:
                        total_tokens = usage['total'].get('total_tokens', 0)
                        print(f"\nTokens used: {total_tokens:,}")
                except:
                    pass

        except Exception as e:
            print(f"[ERROR] Failed to read generation.json: {e}")
    else:
        print("[INFO] generation.json not created yet. Starting...")

    print(f"="*70)

def main():
    """主循环"""
    print("\nv5.5 实验监控 (按 Ctrl+C 退出)")
    print("刷新间隔: 60 秒\n")

    while True:
        try:
            check_progress()
            time.sleep(60)
            print()  # 空行分隔
        except KeyboardInterrupt:
            print("\n\n监控已停止。")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
            time.sleep(10)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        check_progress()
    else:
        main()
