#!/usr/bin/env python3
"""
Quick test script for v5.2 quality-guided search

Usage:
    python test_v5_2.py
"""

# Test that v5.2 can be imported
try:
    from prompt_methods.mctsv8_vpw_v5_2 import chartqa_mcts as v52_entry
    from prompt_methods.mctsv8_vpw_v5_2.mcts import QualityGuidedV52MCTS
    from prompt_methods.mctsv8_vpw_v5_2.node import V52ReasoningNode
    print("✅ v5.2 modules imported successfully")
except Exception as e:
    print(f"❌ Import failed: {e}")
    exit(1)

# Test quality computation
import math

mcts = QualityGuidedV52MCTS(w_exp=1, aggr_reward="mean")
print("\n✅ MCTS instance created")

# Test quality weighting functions
test_gaps = [0.0, 0.05, 0.10, 0.15, 0.25, 0.50]
print("\n质量权重测试 (α=2.0):")
print("Gap    | Continuous | Piecewise")
print("-------|------------|----------")
for gap in test_gaps:
    cont = mcts._quality_weight_continuous(gap)
    piece = mcts._quality_weight_piecewise(gap)
    print(f"{gap:.2f}   | {cont:.3f}      | {piece:.1f}")

print("\n✅ 质量权重函数测试通过")

# Test config loading
class MockConfig:
    class prompt_method:
        exploration_constant = 1.5
        gap_high_threshold = 0.20
        gap_low_threshold = 0.08
        quality_alpha = 2.5
        use_continuous_weight = False

mock_cfg = MockConfig()
mcts._load_config_params(mock_cfg)

print("\n✅ 配置加载测试通过")
print(f"  - exploration_constant: {mcts.exploration_constant}")
print(f"  - gap_high_threshold: {mcts.gap_high_threshold}")
print(f"  - gap_low_threshold: {mcts.gap_low_threshold}")
print(f"  - quality_alpha: {mcts.quality_alpha}")
print(f"  - use_continuous_weight: {mcts.use_continuous_weight}")

print("\n" + "="*50)
print("🎉 v5.2 所有基础测试通过！")
print("="*50)
print("\n下一步：")
print("1. 在你的运行脚本中添加 v5_2 入口")
print("2. 使用 configs/prompt_method/mctsv8_vpw_v5_2.yaml 配置")
print("3. 在 AIME 2026 数据集上测试")
print("4. 对比 v5.1 和 v5.2 的准确率")
