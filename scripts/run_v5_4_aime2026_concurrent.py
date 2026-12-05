#!/usr/bin/env python3
"""
并发运行 v5.4 在 AIME 2026 上测试
同时运行 DeepSeek 和 Qwen30B 两个模型
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("v5.4 on AIME 2026 - 并发测试")
print("=" * 70)
print()
print("数据集: AIME 2026 (30 题)")
print("模型: DeepSeek + Qwen30B")
print("Rollouts: 6")
print()

# Prepare commands
deepseek_cmd = [
    sys.executable,
    str(ROOT / "scripts" / "run_vpw_v5_aime2026.py"),
    "--method", "v5_4",
    "--dataset", "aime2026",
    "--rollouts", "6"
]

qwen_cmd = [
    sys.executable,
    str(ROOT / "scripts" / "run_vpw_v5_aime2026.py"),
    "--method", "v5_4_qwen30b",
    "--dataset", "aime2026",
    "--rollouts", "6"
]

# Start DeepSeek
print("[DeepSeek] 启动中...")
deepseek_log = LOGS_DIR / "aime2026_v5_4_deepseek.log"
with open(deepseek_log, 'w', encoding='utf-8') as f:
    deepseek_proc = subprocess.Popen(
        deepseek_cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT)
    )

print(f"[DeepSeek] 已启动 PID: {deepseek_proc.pid}")
print(f"[DeepSeek] 日志: {deepseek_log}")
print()

# Wait a bit to avoid race conditions
time.sleep(2)

# Start Qwen30B
print("[Qwen30B] 启动中...")
qwen_log = LOGS_DIR / "aime2026_v5_4_qwen30b.log"
with open(qwen_log, 'w', encoding='utf-8') as f:
    qwen_proc = subprocess.Popen(
        qwen_cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT)
    )

print(f"[Qwen30B] 已启动 PID: {qwen_proc.pid}")
print(f"[Qwen30B] 日志: {qwen_log}")
print()

# Save PIDs
(LOGS_DIR / "aime2026_v5_4_deepseek.pid").write_text(str(deepseek_proc.pid))
(LOGS_DIR / "aime2026_v5_4_qwen30b.pid").write_text(str(qwen_proc.pid))

print("=" * 70)
print("两个模型正在后台运行")
print("=" * 70)
print()
print("监控进度:")
print(f"  DeepSeek: tail -f {deepseek_log}")
print(f"  Qwen30B:  tail -f {qwen_log}")
print()
print("或在 Windows:")
print(f"  DeepSeek: Get-Content {deepseek_log} -Wait")
print(f"  Qwen30B:  Get-Content {qwen_log} -Wait")
print()
print("预计完成时间:")
print("  Qwen30B:  ~3 小时")
print("  DeepSeek: ~6.5 小时")
print()
print("结果输出目录:")
print(f"  DeepSeek: newoutputs/aime2026_vpw_v5_4/")
print(f"  Qwen30B:  newoutputs/aime2026_vpw_v5_4_qwen30b/")
print()

# Ask if user wants to wait
try:
    response = input("等待完成？(y/n) ").strip().lower()
except KeyboardInterrupt:
    print("\n\n停止等待...")
    print(f"进程仍在后台运行")
    print(f"DeepSeek PID: {deepseek_proc.pid}")
    print(f"Qwen30B PID: {qwen_proc.pid}")
    sys.exit(0)

if response == 'y':
    print("\n等待两个模型完成...")
    print("按 Ctrl+C 可停止等待（进程继续在后台运行）")
    print()

    try:
        # Wait for both
        deepseek_code = deepseek_proc.wait()
        print(f"[DeepSeek] 完成，退出码: {deepseek_code}")

        qwen_code = qwen_proc.wait()
        print(f"[Qwen30B] 完成，退出码: {qwen_code}")

        print()
        print("=" * 70)
        print("测试完成！")
        print("=" * 70)
        print()
        print("结果:")
        print(f"  DeepSeek: {ROOT / 'newoutputs' / 'aime2026_vpw_v5_4'}")
        print(f"  Qwen30B:  {ROOT / 'newoutputs' / 'aime2026_vpw_v5_4_qwen30b'}")
        print()

    except KeyboardInterrupt:
        print("\n\n停止等待")
        print(f"进程仍在后台运行")
        print(f"DeepSeek PID: {deepseek_proc.pid}")
        print(f"Qwen30B PID: {qwen_proc.pid}")
        print()
else:
    print(f"\n后台运行中")
    print(f"DeepSeek PID: {deepseek_proc.pid}")
    print(f"Qwen30B PID: {qwen_proc.pid}")
    print()
