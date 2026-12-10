# Prompt Methods: Self-Consistency & Best-of-N

这个目录包含两种改进大语言模型推理的方法实现：**Self-Consistency** 和 **Best-of-N**。

## 📁 目录结构

```
prompt_methods/
├── self_consistency/          # Self-Consistency 实现
│   ├── __init__.py
│   ├── self_consistency.py    # 核心实现
│   ├── prompts.py            # 提示词模板
│   └── README.md             # 详细文档
│
├── best_of_n/                # Best-of-N 实现
│   ├── __init__.py
│   ├── best_of_n.py          # 核心实现
│   ├── prompts.py            # 提示词模板
│   └── README.md             # 详细文档
│
└── example_usage.py          # 使用示例
```

## 🎯 方法简介

### Self-Consistency (Wang et al., 2023)

**核心思想**：通过采样多条推理路径，然后使用多数投票选择最一致的答案。

```python
from prompt_methods.self_consistency import self_consistency_forward

result = self_consistency_forward(
    query="What is 2+2*3?",
    img_path="path/to/image.jpg",
    model=model,
    n=5,
    temperature=0.7
)
# 输出: answer="8", consistency_rate=0.8, vote_counts={"8": 4, "10": 1}
```

**优势**：
- ✅ 简单有效，无需额外训练
- ✅ 能边缘化单条推理中的错误
- ✅ 计算成本相对较低（N次调用）

**适用场景**：数学推理、选择题、答案离散的问题

### Best-of-N (Cobbe et al., 2021)

**核心思想**：生成N个候选答案，使用验证器对每个答案评分，选择得分最高的答案。

```python
from prompt_methods.best_of_n import best_of_n_forward

result = best_of_n_forward(
    query="What is 2+2*3?",
    img_path="path/to/image.jpg",
    model=model,
    n=5,
    temperature=0.8
)
# 输出: answer="8", best_score=0.95, all_scores=[0.95, 0.75, ...]
```

**优势**：
- ✅ 可利用专门训练的验证器
- ✅ 能处理连续答案空间
- ✅ 提供答案质量的量化评分

**适用场景**：代码生成、开放式问答、需要质量评估的任务

## 📊 方法对比

| 特性 | Self-Consistency | Best-of-N |
|------|------------------|-----------|
| **聚合方式** | 多数投票 | 验证器评分 |
| **额外模型** | ❌ 不需要 | ✅ 需要验证器 |
| **计算成本** | N 次调用 | 2N 次调用 |
| **答案类型** | 离散答案 | 离散或连续 |
| **实现复杂度** | 简单 | 中等 |
| **论文结果** | GSM8K: +11.5% | MATH: +10% |

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install pydantic
# 确保你的项目中有 tools.color_print 模块
```

### 2. 准备模型

确保你的模型实例实现了 `get_response` 方法：

```python
class YourModel:
    def get_response(self, messages, json_format=None, temperature=0.7):
        # 调用实际的 LLM API
        response = your_llm_api_call(messages, temperature=temperature)
        return {"response": response}
```

### 3. 使用方法

```python
# 导入
from prompt_methods.self_consistency import self_consistency_forward
from prompt_methods.best_of_n import best_of_n_forward

# 初始化模型
model = YourModel()

# 使用 Self-Consistency
sc_result = self_consistency_forward(
    query="问题文本",
    img_path="图片路径",
    model=model,
    n=5,
    temperature=0.7
)
print(f"SC Answer: {sc_result['response']}")
print(f"Consistency: {sc_result['consistency_rate']:.2%}")

# 使用 Best-of-N
bon_result = best_of_n_forward(
    query="问题文本",
    img_path="图片路径",
    model=model,
    n=5,
    temperature=0.8
)
print(f"BoN Answer: {bon_result['response']}")
print(f"Best Score: {bon_result['best_score']:.2f}")
```

## 📖 详细文档

- [Self-Consistency 详细文档](self_consistency/README.md)
- [Best-of-N 详细文档](best_of_n/README.md)
- [使用示例](example_usage.py)

## 🎯 选择建议

### 使用 Self-Consistency 当：
- ✅ 问题有明确的正确答案（如数学题）
- ✅ 答案空间离散且有限（如选择题）
- ✅ 预算有限（相比 Best-of-N 省一半成本）
- ✅ 不需要答案质量的细粒度评分

### 使用 Best-of-N 当：
- ✅ 需要对答案质量进行评估
- ✅ 有可用的验证器模型
- ✅ 答案空间连续或难以用投票聚合
- ✅ 追求最高质量的单一答案

### 实际建议：
1. **先试 Self-Consistency**：它更简单、成本更低
2. **如果以下情况，考虑 Best-of-N**：
   - Self-Consistency 的一致性率很低（<0.5）
   - 答案质量难以通过投票判断
   - 有专门训练的验证器可用

## 🔧 自定义和扩展

### 修改提示词

编辑各方法的 `prompts.py` 文件：

```python
# self_consistency/prompts.py
system_prompt = """你的自定义系统提示词"""

# best_of_n/prompts.py
system_prompt = """你的自定义系统提示词"""
verifier_prompt = """你的自定义验证器提示词"""
```

### 修改答案标准化

在 `self_consistency/self_consistency.py` 中修改 `normalize_answer` 函数：

```python
def normalize_answer(answer: str) -> str:
    # 添加你的自定义标准化逻辑
    # 例如：数学表达式标准化、单位转换等
    return normalized_answer
```

### 使用专门的验证器

在 `best_of_n/best_of_n.py` 中修改 `verify_answer` 函数，使用不同的验证器模型：

```python
def verify_answer(query, img_path, candidate, model, verifier_model=None):
    if verifier_model is None:
        verifier_model = model  # 使用相同模型
    
    # 使用专门的验证器
    response = verifier_model.get_response(...)
    return verification_result
```

## 📚 参考文献

### Self-Consistency
```bibtex
@article{wang2023selfconsistency,
  title={Self-Consistency Improves Chain of Thought Reasoning in Language Models},
  author={Wang, Xuezhi and Wei, Jason and Schuurmans, Dale and Le, Quoc and Chi, Ed and Narang, Sharan and Chowdhery, Aakanksha and Zhou, Denny},
  journal={arXiv preprint arXiv:2203.11171},
  year={2023}
}
```

### Best-of-N
```bibtex
@article{cobbe2021training,
  title={Training Verifiers to Solve Math Word Problems},
  author={Cobbe, Karl and Kosaraju, Vineet and Bavarian, Mohammad and Chen, Mark and Jun, Heewoo and Kaiser, Lukasz and Plappert, Matthias and Tworek, Jerry and Hilton, Jacob and Nakano, Reiichiro and Hesse, Christopher and Schulman, John},
  journal={arXiv preprint arXiv:2110.14168},
  year={2021}
}
```

## 🤝 贡献

如果你有改进建议或发现 bug，欢迎：
1. 修改代码并测试
2. 更新文档
3. 提交改进

## ⚠️ 注意事项

1. **API 限流**：代码中包含 0.5s 延迟，根据你的 API 限制调整
2. **成本控制**：Self-Consistency 和 Best-of-N 都会增加 API 调用次数
3. **温度参数**：较高温度能提高多样性，但可能产生低质量输出
4. **N 的选择**：通常 N=5-10 是性价比的平衡点

## 📊 性能参考

基于论文报告的性能提升：

| 数据集 | 基线 (Greedy) | Self-Consistency | 提升 |
|--------|---------------|------------------|------|
| GSM8K | 46.4% | 57.9% | +11.5% |
| SVAMP | 68.9% | 78.0% | +9.1% |
| ASDiv | 72.7% | 83.7% | +11.0% |

| 数据集 | 基线 | Best-of-N | 提升 |
|--------|------|-----------|------|
| MATH | 6.9% | 16.4% | +9.5% |
| GSM8K | 33.0% | 55.0% | +22.0% |

**注意**：实际性能取决于具体模型和任务。

---

**实现时间**: 2024年12月
**基于论文**: Wang et al. 2023 (Self-Consistency), Cobbe et al. 2021 (Best-of-N)
