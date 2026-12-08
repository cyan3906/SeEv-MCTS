#!/usr/bin/env python3
"""Monitor deepseek v5.5 evaluation progress."""
import json
import time
from pathlib import Path

output_dir = Path("newoutputs/math500_level5_vpw_v5_5_deepseek_r6")
results_file = output_dir / "results.jsonl"
total_problems = 134

print("=" * 70)
print("Monitoring deepseek v5.5 on MATH500 Level 5")
print("=" * 70)

last_count = 0
start_time = time.time()

while True:
    try:
        if not results_file.exists():
            print("Waiting for results file...")
            time.sleep(5)
            continue

        with open(results_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        count = len(lines)

        if count != last_count:
            correct = 0
            errors = 0
            total_seconds = 0

            for line in lines:
                try:
                    r = json.loads(line)
                    if r.get('correct'):
                        correct += 1
                    if r.get('error'):
                        errors += 1
                    total_seconds += r.get('seconds', 0)
                except:
                    pass

            avg_time = total_seconds / count if count > 0 else 0
            accuracy = correct / count * 100 if count > 0 else 0
            remaining = total_problems - count
            eta_seconds = remaining * avg_time / 16  # 16 concurrent workers
            eta_minutes = eta_seconds / 60

            elapsed = time.time() - start_time

            print(f"\n[{time.strftime('%H:%M:%S')}] Progress: {count}/{total_problems} ({count/total_problems*100:.1f}%)")
            print(f"  ✅ Correct: {correct} ({accuracy:.1f}%)")
            print(f"  ❌ Wrong: {count - correct - errors}")
            print(f"  ⚠️  Errors: {errors}")
            print(f"  ⏱️  Avg time: {avg_time:.1f}s")
            print(f"  🕐 Elapsed: {elapsed/60:.1f} min")
            print(f"  ⏳ ETA: {eta_minutes:.1f} min")

            if count > 0:
                # Show last result
                last_result = json.loads(lines[-1])
                status = "✅" if last_result.get('correct') else ("⚠️" if last_result.get('error') else "❌")
                print(f"  Last: {status} {last_result['id']} ({last_result.get('seconds', 0):.1f}s)")

            last_count = count

        if count >= total_problems:
            print("\n" + "=" * 70)
            print("🎉 Evaluation completed!")
            print("=" * 70)
            break

        time.sleep(10)

    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        break
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(5)
