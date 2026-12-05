"""
Concurrent v5.4 test on MATH500 Level 5 wrong 60 problems
Run both DeepSeek and Qwen30B in parallel
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("Starting v5.4 concurrent test on 60 wrong problems")
print("=" * 70)
print()
print("Models: DeepSeek + Qwen30B")
print("Rollouts: 6")
print("Workers: 4 per model")
print()

# Prepare commands
deepseek_cmd = [
    sys.executable,
    str(ROOT / "scripts" / "run_v5_4_math500_wrong.py"),
    "--model", "deepseek",
    "--rollouts", "6",
    "--workers", "4"
]

qwen_cmd = [
    sys.executable,
    str(ROOT / "scripts" / "run_v5_4_math500_wrong.py"),
    "--model", "qwen30b",
    "--rollouts", "6",
    "--workers", "4"
]

# Start DeepSeek
print("[DeepSeek] Starting...")
deepseek_log = LOGS_DIR / "v5_4_deepseek.log"
with open(deepseek_log, 'w', encoding='utf-8') as f:
    deepseek_proc = subprocess.Popen(
        deepseek_cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT)
    )

print(f"[DeepSeek] Started with PID: {deepseek_proc.pid}")
print(f"[DeepSeek] Log: {deepseek_log}")
print()

# Wait a bit to avoid race conditions
time.sleep(2)

# Start Qwen30B
print("[Qwen30B] Starting...")
qwen_log = LOGS_DIR / "v5_4_qwen30b.log"
with open(qwen_log, 'w', encoding='utf-8') as f:
    qwen_proc = subprocess.Popen(
        qwen_cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT)
    )

print(f"[Qwen30B] Started with PID: {qwen_proc.pid}")
print(f"[Qwen30B] Log: {qwen_log}")
print()

# Save PIDs
(LOGS_DIR / "v5_4_deepseek.pid").write_text(str(deepseek_proc.pid))
(LOGS_DIR / "v5_4_qwen30b.pid").write_text(str(qwen_proc.pid))

print("=" * 70)
print("Both models are running in the background")
print("=" * 70)
print()
print("Monitor progress:")
print(f"  DeepSeek: tail -f {deepseek_log}")
print(f"  Qwen30B:  tail -f {qwen_log}")
print()
print("Or on Windows:")
print(f"  DeepSeek: Get-Content {deepseek_log} -Wait")
print(f"  Qwen30B:  Get-Content {qwen_log} -Wait")
print()

# Ask if user wants to wait
try:
    response = input("Wait for completion? (y/n) ").strip().lower()
except KeyboardInterrupt:
    print("\n\nStopping both processes...")
    deepseek_proc.terminate()
    qwen_proc.terminate()
    sys.exit(0)

if response == 'y':
    print("\nWaiting for both models to complete...")
    print("Press Ctrl+C to stop waiting (processes will continue in background)")
    print()

    try:
        # Wait for both
        deepseek_code = deepseek_proc.wait()
        print(f"[DeepSeek] Completed with exit code: {deepseek_code}")

        qwen_code = qwen_proc.wait()
        print(f"[Qwen30B] Completed with exit code: {qwen_code}")

        print()
        print("=" * 70)
        print("Both models completed!")
        print("=" * 70)
        print()
        print("Results:")
        print(f"  DeepSeek: {ROOT / 'newoutputs' / 'math500_level5_vpw_v5_4_wrong60_deepseek'}")
        print(f"  Qwen30B:  {ROOT / 'newoutputs' / 'math500_level5_vpw_v5_4_wrong60_qwen30b'}")
        print()

    except KeyboardInterrupt:
        print("\n\nStopped waiting. Processes are still running in background.")
        print(f"DeepSeek PID: {deepseek_proc.pid}")
        print(f"Qwen30B PID: {qwen_proc.pid}")
        print()
else:
    print(f"\nRunning in background.")
    print(f"DeepSeek PID: {deepseek_proc.pid}")
    print(f"Qwen30B PID: {qwen_proc.pid}")
    print()
    print("Check progress in the log files or wait for completion.")
