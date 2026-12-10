# Best-of-N Implementation

## 方法简介

Best-of-N 是一种通过生成多个候选答案并选择最佳答案的方法。与 Self-Consistency 使用投票机制不同，Best-of-N 使用验证器模型对每个候选答案进行评分，然后选择得分最高的答案。

## 实现细节

### 核心思想
1. **生成阶段**：使用较高的温度参数（如 0.8）生成 N 个不同的候选答案
2. **验证阶段**：使用验证器模型对每个候选答案进行评分（0-1之间）
3. **选择阶段**：选择得分最高的答案作为最终输出

### 与论文的对应
- 论文：Cobbe et al., 2021 - "Training Verifiers to Solve Math Word Problems"
- 本实现：使用同一个推理模型作为验证器（简化版本）

## 使用方法

```python
from prompt_methods.best_of_n import best_of_n_forward

result = best_of_n_forward(
    query="What is 2+2*3?",
    img_path="path/to/image.jpg",
    model=model_instance,
    n=5,  # 生成5个候选答案
    temperature=0.8  # 采样温度
)

print(f"Best answer: {result['response']}")
print(f"Best score: {result['best_score']}")
print(f"All scores: {result['all_scores']}")
```

## 参数说明

- `query`: 问题文本
- `img_path`: 图片路径（如果是多模态问题）
- `model`: 模型实例
- `n`: 生成候选答案的数量（默认5）
- `temperature`: 生成时的采样温度（默认0.8，越高越多样化）

## 返回值

```python
{
    "response": "最佳答案",
    "reasoning": "最佳答案的推理过程",
    "best_score": 0.95,  # 最高分数
    "best_index": 2,  # 最佳答案的索引
    "all_candidates": [...],  # 所有候选答案
    "all_scores": [0.7, 0.8, 0.95, 0.6, 0.75],  # 所有分数
    "verification_details": {...}  # 验证详情
}
```

## 与 Self-Consistency 的区别

| 特性 | Best-of-N | Self-Consistency |
|------|-----------|------------------|
| 聚合方式 | 验证器评分 | 多数投票 |
| 需要额外模型 | 是（验证器） | 否 |
| 适用场景 | 需要质量评估 | 答案空间离散 |
| 计算成本 | 2N次调用 | N次调用 |

## 实现注意事项

1. **验证器选择**：当前实现使用推理模型本身作为验证器。在生产环境中，可以训练专门的验证器模型
2. **温度设置**：较高的温度（0.7-1.0）可以增加候选答案的多样性
3. **N的选择**：通常 N=5-10 是合理的权衡，更大的N会增加成本但可能提高质量
4. **API限流**：代码中加入了 sleep 以避免API限流

## 未来改进方向

1. 支持使用专门训练的验证器模型
2. 实现并行生成和验证以提高速度
3. 添加缓存机制避免重复计算
4. 支持更复杂的验证策略（如多轮验证）
