#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简化版测试脚本：测试 Self-Consistency 和 Best-of-N 是否能导入和基本运行
"""

import os
import sys

# 设置环境变量避免 OpenBLAS 内存问题
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# 设置 UTF-8 输出
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

print("=" * 80)
print("简化版测试：验证 Self-Consistency 和 Best-of-N 方法")
print("=" * 80)

# 测试 1: 导入模块
print("\n[测试 1] 尝试导入模块...")
try:
    from prompt_methods.self_consistency import self_consistency_forward
    print("✓ Self-Consistency 导入成功")
except Exception as e:
    print(f"✗ Self-Consistency 导入失败: {e}")
    sys.exit(1)

try:
    from prompt_methods.best_of_n import best_of_n_forward
    print("✓ Best-of-N 导入成功")
except Exception as e:
    print(f"✗ Best-of-N 导入失败: {e}")
    sys.exit(1)

# 测试 2: 检查方法签名
print("\n[测试 2] 检查方法签名...")
import inspect

sc_sig = inspect.signature(self_consistency_forward)
print(f"✓ self_consistency_forward 参数: {list(sc_sig.parameters.keys())}")

bon_sig = inspect.signature(best_of_n_forward)
print(f"✓ best_of_n_forward 参数: {list(bon_sig.parameters.keys())}")

# 测试 3: 创建模拟模型
print("\n[测试 3] 创建模拟模型...")

class MockModel:
    """模拟模型，用于测试方法的基本逻辑"""

    def __init__(self):
        self.call_count = 0

    def get_response(self, messages, json_format=None, temperature=0.7):
        self.call_count += 1

        # 返回一个简单的模拟响应
        response = {
            "reasoning": f"This is mock reasoning step {self.call_count}",
            "answer": str(42 + (self.call_count % 3))  # 返回 42, 43, 44 循环
        }

        import json
        return {"response": [json.dumps(response)]}

mock_model = MockModel()
print("✓ 模拟模型创建成功")

# 测试 4: 测试 Self-Consistency
print("\n[测试 4] 测试 Self-Consistency 基本运行...")
try:
    result = self_consistency_forward(
        query="What is 2+2?",
        img_path="",
        model=mock_model,
        n=3,
        temperature=0.7
    )

    print(f"✓ Self-Consistency 运行成功")
    print(f"  - 生成路径数: {result.get('total_paths', 0)}")
    print(f"  - 最终答案: {result.get('response', 'N/A')}")
    print(f"  - 一致性比例: {result.get('consistency_rate', 0):.2%}")
    print(f"  - 投票分布: {result.get('vote_counts', {})}")
    print(f"  - 模型调用次数: {mock_model.call_count}")

except Exception as e:
    print(f"✗ Self-Consistency 运行失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 重置调用计数
mock_model.call_count = 0

# 测试 5: 测试 Best-of-N
print("\n[测试 5] 测试 Best-of-N 基本运行...")
try:
    result = best_of_n_forward(
        query="What is 3+3?",
        img_path="",
        model=mock_model,
        n=3,
        temperature=0.8
    )

    print(f"✓ Best-of-N 运行成功")
    print(f"  - 候选答案数: {len(result.get('all_candidates', []))}")
    print(f"  - 最终答案: {result.get('response', 'N/A')}")
    print(f"  - 最高分数: {result.get('best_score', 0):.3f}")
    print(f"  - 所有分数: {result.get('all_scores', [])}")
    print(f"  - 模型调用次数: {mock_model.call_count}")

except Exception as e:
    print(f"✗ Best-of-N 运行失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 总结
print("\n" + "=" * 80)
print("✓ 所有测试通过！两个方法都可以正常导入和运行")
print("=" * 80)
print("\n下一步：")
print("1. 两个方法已经实现并可以工作")
print("2. 需要实际的模型来进行真实测试")
print("3. 可以参考 test_sc_bon_aime2026.py 进行完整测试")
print("4. 或集成到现有的 inference.py 系统中")
