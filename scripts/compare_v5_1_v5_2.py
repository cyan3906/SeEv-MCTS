#!/usr/bin/env python3
"""Compare v5.1 and v5.2 results on wrong problems.

Usage:
    python scripts/compare_v5_1_v5_2.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

V5_1_DIR = ROOT / "newoutputs" / "aime2026_vpw_v5_1"
V5_2_DIR = ROOT / "newoutputs" / "aime2026_vpw_v5_2_wrong_only"

WRONG_IDS = [10, 11, 12, 14, 15, 18, 21, 22, 23, 26, 27, 28, 29]


def load_results(results_file):
    """Load results from jsonl file."""
    results = {}
    if results_file.exists():
        with open(results_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    results[row['id']] = row
    return results


def main():
    print("=" * 70)
    print("v5.1 vs v5.2 对比分析 - 仅 v5.1 错误的 13 题")
    print("=" * 70)

    # Load results
    v5_1_results = load_results(V5_1_DIR / "results.jsonl")
    v5_2_results = load_results(V5_2_DIR / "results.jsonl")

    if not v5_2_results:
        print("\n❌ v5.2 结果未找到！请先运行 scripts/run_v5_2_wrong_only.py")
        return

    print(f"\nv5.2 已完成: {len(v5_2_results)}/{len(WRONG_IDS)} 题")
    print(f"v5.1 baseline: 0/{len(WRONG_IDS)} (这些题 v5.1 全错)")

    # Comparison table
    print("\n" + "=" * 70)
    print(f"{'ID':<4} {'Gold':<8} {'v5.1 Pred':<12} {'v5.2 Pred':<12} {'状态':<10}")
    print("=" * 70)

    fixed = []
    still_wrong = []
    new_errors = []

    for qid in WRONG_IDS:
        v5_1 = v5_1_results.get(qid, {})
        v5_2 = v5_2_results.get(qid, {})

        gold = v5_1.get('gold', 'N/A')
        v5_1_pred = v5_1.get('pred', 'ERROR' if v5_1.get('error') else 'N/A')
        v5_2_pred = v5_2.get('pred', 'ERROR' if v5_2.get('error') else '(未运行)')

        v5_1_correct = v5_1.get('correct', False)
        v5_2_correct = v5_2.get('correct', False)

        # Status
        if not v5_2:
            status = "⏳ 待运行"
        elif v5_2.get('error'):
            status = "❌ 错误"
            new_errors.append(qid)
        elif v5_2_correct:
            status = "✅ 修复"
            fixed.append(qid)
        else:
            status = "❌ 仍错"
            still_wrong.append(qid)

        print(f"{qid:<4} {str(gold):<8} {str(v5_1_pred):<12} {str(v5_2_pred):<12} {status:<10}")

    # Summary
    print("=" * 70)
    print("\n📊 对比总结:")
    print(f"  ✅ v5.2 修复: {len(fixed)}/{len(v5_2_results)} 题 ({100*len(fixed)/len(v5_2_results) if v5_2_results else 0:.1f}%)")
    print(f"  ❌ 仍然错误: {len(still_wrong)} 题")
    print(f"  ⚠️  新错误: {len(new_errors)} 题")

    if fixed:
        print(f"\n✅ 修复的题目: {fixed}")

    if still_wrong:
        print(f"❌ 仍然错误: {still_wrong}")

    if new_errors:
        print(f"⚠️  新错误: {new_errors}")

    # Improvement calculation
    improvement = len(fixed)
    baseline_wrong = len(WRONG_IDS)

    print("\n" + "=" * 70)
    print("🎯 改进效果:")
    print(f"  v5.1 错误数: {baseline_wrong}/{len(WRONG_IDS)}")
    print(f"  v5.2 错误数: {len(still_wrong) + len(new_errors)}/{len(v5_2_results)}")
    print(f"  净改进: +{improvement} 题")

    if len(v5_2_results) == len(WRONG_IDS):
        # All done, calculate full metrics
        total_aime = 30  # Total AIME 2026 problems
        v5_1_correct = 17  # v5.1 got 17 correct
        v5_2_total_correct = v5_1_correct + improvement

        print(f"\n📈 预计完整 AIME 2026 表现:")
        print(f"  v5.1: {v5_1_correct}/{total_aime} ({100*v5_1_correct/total_aime:.1f}%)")
        print(f"  v5.2: {v5_2_total_correct}/{total_aime} ({100*v5_2_total_correct/total_aime:.1f}%)")
        print(f"  提升: +{100*improvement/total_aime:.1f} 百分点")

    print("=" * 70)

    # Token usage comparison if available
    if v5_2_results:
        v5_2_summary_file = V5_2_DIR / "summary.json"
        if v5_2_summary_file.exists():
            with open(v5_2_summary_file, 'r', encoding='utf-8') as f:
                v5_2_summary = json.load(f)
            print(f"\n💡 v5.2 资源使用 (13 题):")
            print(f"  时间: {v5_2_summary.get('wall_seconds_this_run', 0):.1f}s")
            print(f"  Token: {v5_2_summary.get('prompt_tokens', 0) + v5_2_summary.get('completion_tokens', 0):,}")
            print(f"  请求数: {v5_2_summary.get('requests', 0)}")


if __name__ == "__main__":
    main()
