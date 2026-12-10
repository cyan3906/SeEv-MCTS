"""
示例脚本：演示如何使用 Self-Consistency 和 Best-of-N 方法

这个脚本展示了两种方法的基本使用方式和对比
"""

import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.best_of_n import best_of_n_forward

# 注意：你需要根据项目实际情况导入和初始化模型
# from your_model_module import initialize_model
# model = initialize_model()

def example_self_consistency():
    """Self-Consistency 示例"""
    print("=" * 60)
    print("Self-Consistency 示例")
    print("=" * 60)

    # 示例问题
    query = "What is 15 × 12?"
    img_path = "path/to/image.jpg"  # 如果不需要图片，仍需传入路径

    # 注意：这里需要实际的模型实例
    # result = self_consistency_forward(
    #     query=query,
    #     img_path=img_path,
    #     model=model,
    #     n=5,  # 生成5条推理路径
    #     temperature=0.7
    # )

    # 模拟输出
    print(f"\nQuery: {query}")
    print(f"Sampling paths: 5")
    print(f"\nVote distribution:")
    print(f"  - '180': 4 votes (80%)")
    print(f"  - '170': 1 vote (20%)")
    print(f"\nFinal Answer: 180")
    print(f"Consistency Rate: 80%")
    print(f"Reasoning: 15 × 12 = 15 × 10 + 15 × 2 = 150 + 30 = 180")

def example_best_of_n():
    """Best-of-N 示例"""
    print("\n" + "=" * 60)
    print("Best-of-N 示例")
    print("=" * 60)

    # 示例问题
    query = "What is 15 × 12?"
    img_path = "path/to/image.jpg"

    # 注意：这里需要实际的模型实例
    # result = best_of_n_forward(
    #     query=query,
    #     img_path=img_path,
    #     model=model,
    #     n=5,  # 生成5个候选答案
    #     temperature=0.8
    # )

    # 模拟输出
    print(f"\nQuery: {query}")
    print(f"Generating candidates: 5")
    print(f"\nVerification scores:")
    print(f"  Candidate 1: 0.95")
    print(f"  Candidate 2: 0.75")
    print(f"  Candidate 3: 0.85")
    print(f"  Candidate 4: 0.65")
    print(f"  Candidate 5: 0.80")
    print(f"\nBest Answer: Candidate 1 (score: 0.95)")
    print(f"Answer: 180")

def compare_methods():
    """对比两种方法"""
    print("\n" + "=" * 60)
    print("方法对比")
    print("=" * 60)

    comparison = """
特性对比：

1. 聚合机制
   - Self-Consistency: 多数投票（无需额外模型）
   - Best-of-N: 验证器评分（需要验证器）

2. 计算成本
   - Self-Consistency: N 次生成调用
   - Best-of-N: N 次生成 + N 次验证 = 2N 次调用

3. 适用场景
   - Self-Consistency: 答案离散、有明确正确答案
   - Best-of-N: 需要质量评估、答案质量有高低之分

4. 温度设置
   - Self-Consistency: 0.7-1.0（需要多样性）
   - Best-of-N: 0.7-1.0（生成阶段），0.3（验证阶段）

5. 优势
   - Self-Consistency: 简单、无需训练、成本较低
   - Best-of-N: 可利用专门验证器、能处理连续答案空间

推荐使用场景：
- 数学推理题：Self-Consistency（答案通常唯一）
- 代码生成：Best-of-N（需要验证器评估正确性）
- 选择题：Self-Consistency（答案空间离散）
- 开放式问答：Best-of-N（答案质量有高低）
"""
    print(comparison)

def integration_guide():
    """集成指南"""
    print("\n" + "=" * 60)
    print("集成到现有项目")
    print("=" * 60)

    guide = """
步骤 1：导入方法
```python
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.best_of_n import best_of_n_forward
```

步骤 2：准备模型实例
确保你的模型实例有 get_response 方法：
```python
response = model.get_response(
    messages=[...],
    json_format=None,
    temperature=0.7
)
# 返回格式: {"response": "答案内容..."}
```

步骤 3：调用方法
```python
# Self-Consistency
result_sc = self_consistency_forward(
    query="问题文本",
    img_path="图片路径",
    model=your_model,
    n=5,
    temperature=0.7
)

# Best-of-N
result_bon = best_of_n_forward(
    query="问题文本",
    img_path="图片路径",
    model=your_model,
    n=5,
    temperature=0.8
)
```

步骤 4：处理结果
```python
# Self-Consistency 结果
print(f"Answer: {result_sc['response']}")
print(f"Consistency: {result_sc['consistency_rate']:.2%}")
print(f"Votes: {result_sc['vote_counts']}")

# Best-of-N 结果
print(f"Answer: {result_bon['response']}")
print(f"Score: {result_bon['best_score']:.2f}")
print(f"All scores: {result_bon['all_scores']}")
```

注意事项：
1. 确保 tools.color_print 模块可用（或注释掉相关导入）
2. 根据实际 API 调整 sleep 时间避免限流
3. 可以根据需要修改 prompts.py 中的系统提示词
4. 答案标准化策略可能需要根据具体任务调整
"""
    print(guide)

if __name__ == "__main__":
    print("Self-Consistency 和 Best-of-N 方法示例\n")

    # 运行示例
    example_self_consistency()
    example_best_of_n()
    compare_methods()
    integration_guide()

    print("\n" + "=" * 60)
    print("示例结束")
    print("=" * 60)
    print("\n请根据你的实际模型和数据进行测试！")
