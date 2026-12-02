#!/usr/bin/env python
"""
Baseline 实验：mctsv8_vpw_v5_2 + Qwen3-30B + T=0.7 + rollouts=10
"""

import subprocess
import sys

print("=" * 80)
print("🚀 Baseline 实验配置")
print("=" * 80)
print()
print("配置参数：")
print("  方法:      mctsv8_vpw_v5_2")
print("  模型:      Qwen3-30B (xop3qwen30b)")
print("  温度:      0.7 (baseline)")
print("  Rollouts:  10")
print("  数据集:    AIME 2026 (30题)")
print()
print("=" * 80)
print()

# 建议的输出目录名
print("📁 建议的输出目录名（请选择）：")
print()
print("  1. aime2026_vpw_v5_2_qwen30b_T0.7_r10")
print("     → 完整参数，适合后续对比")
print()
print("  2. aime2026_vpw52_qwen30b_baseline_r10")
print("     → 简洁版，baseline 表示 T=0.7")
print()
print("  3. aime2026_vpw_v5_2_qwen30b_baseline")
print("     → 最简洁，后续可对比 _power 版本")
print()
print("  4. 自定义名称（你输入）")
print()

choice = input("请选择 (1/2/3/4): ").strip()

if choice == "1":
    output_name = "aime2026_vpw_v5_2_qwen30b_T0.7_r10"
elif choice == "2":
    output_name = "aime2026_vpw52_qwen30b_baseline_r10"
elif choice == "3":
    output_name = "aime2026_vpw_v5_2_qwen30b_baseline"
elif choice == "4":
    output_name = input("请输入自定义名称: ").strip()
else:
    print("无效选择，使用默认名称")
    output_name = "aime2026_vpw_v5_2_qwen30b_T0.7_r10"

print()
print(f"✅ 输出目录: D:\\New_AS_project_latest\\SeEv-MCTS-dev\\SeEv-MCTS-dev\\newoutputs\\{output_name}")
print()
print("=" * 80)
print()

# 运行命令
cmd = [
    'python', 'inference.py',
    'data=aime2026',
    'prompt_method=mctsv8_vpw_v5_2',
    'llm=qwen30b',
    'llm.temperature=0.7',
    'prompt_method.mcts_rollouts=10',
    'mode=generate',
]

print("▶️  运行命令:")
print("   " + " \\\n      ".join(cmd))
print()

confirm = input("确认运行？(y/n): ").strip().lower()

if confirm == 'y':
    print()
    print("=" * 80)
    print("🚀 开始运行实验...")
    print("=" * 80)
    print()

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print()
        print("=" * 80)
        print("✅ 实验完成！")
        print()
        print(f"📊 查看结果:")
        print(f"   D:\\New_AS_project_latest\\SeEv-MCTS-dev\\SeEv-MCTS-dev\\newoutputs\\{output_name}\\")
        print()
        print("📝 关键文件:")
        print("   - summary.json: 总体结果")
        print("   - results.jsonl: 每题详细结果")
        print("   - trees/: 每次 rollout 的树结构（如果保存）")
        print("=" * 80)
    else:
        print()
        print("❌ 实验失败，请检查错误信息")
        sys.exit(1)
else:
    print()
    print("⏸️  取消运行")
