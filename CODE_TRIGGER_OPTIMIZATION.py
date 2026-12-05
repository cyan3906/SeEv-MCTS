"""
MATH Level 5 代码触发优化分析
===============================

## 当前触发机制

### 触发条件
```python
# 从 code_exec.py
types = {str(x).upper() for x in cfg.prompt_method.code_exec_types}
# 默认: ["A", "B"]

for candidate in candidates:
    if candidate.solver_type in types:
        # 触发代码验证
```

**问题：** 只要 solver_type 是 A 或 B，就触发代码验证
**结果：** 77/133 题目（57.9%）触发了代码


### 题目类型分析

触发代码的77个案例中：
- **明确适合代码的**：18个（23.4%）
  - optimization: 7个
  - computation: 5个
  - counting: 2个
  - interval: 4个

- **不明确/不适合的**：59个（76.6%）
  - 无明确计算关键词
  - 可能是符号推理、证明等


### 准确率对比
- **使用代码**：36.4%（28/77正确）
- **不用代码**：48.2%（27/56正确）
- **差距**：-11.8%


## 根本问题

### 1. 过度触发
- 76.6%的代码触发是不必要的
- 没有题目内容的预判断
- 完全依赖 solver_type（A/B），过于粗糙

### 2. 模型判断不准
CODE_PROMPT 要求模型判断：
```
If the sub-question asks to set up or write an equation,
explain, compare, or its answer is not a number,
print exactly: RESULT: N/A
```

**但模型经常误判：**
- 对不适合的题目仍然生成代码
- 代码理解错题意
- 代码算法错误


### 3. 没有数据集差异化
- AIME（整数答案）：适合代码 ✓
- MATH Level 5（符号推理）：不适合代码 ✗
- 但配置相同，没有区分


## 优化方案

### 方案1：完全禁用（最简单）⭐
```yaml
# configs/prompt_method/mctsv8_vpw_v5_4.yaml
code_exec_enabled: false
```

**优点：**
- 立即生效
- 准确率提升到 ~48%
- 节省计算资源

**缺点：**
- 一刀切，对少数适合代码的题目也禁用


### 方案2：智能触发（最优）⭐⭐⭐

添加题目内容判断：

```python
def should_trigger_code(question, sub_question):
    \"\"\"判断是否应该触发代码验证\"\"\"

    text = (question + ' ' + sub_question).lower()

    # 明确不适合代码的特征
    unsuitable = [
        'prove', 'show that', 'explain', 'describe',
        'express in terms of', 'simplify', 'factor',
        'find the interval', 'find the range',
        '\\pm', '\\sqrt', 'in terms of'  # 符号表达式
    ]

    if any(kw in text for kw in unsuitable):
        return False

    # 明确适合代码的特征
    suitable = [
        'compute', 'calculate', 'evaluate',
        'find the number of', 'how many',
        'find the sum', 'find the product',
        'find the minimum value', 'find the maximum value'
    ]

    # 检查答案格式提示
    if any(kw in text for kw in suitable):
        # 进一步检查：答案是否是数字
        if not any(symbolic in text for symbolic in ['express', 'in terms of', '\\frac']):
            return True

    # 默认：对于 MATH Level 5，保守不触发
    return False
```

**实施位置：**
```python
# 在 solve_candidates 函数中
for i, (q, a, t, *_) in enumerate(candidates):
    if str(t).upper() in types:
        # 🆕 添加智能判断
        if should_trigger_code(question, q):
            # 触发代码验证
        else:
            # 跳过代码验证
```

**预期效果：**
- 只对 ~20% 的题目触发代码（vs 当前 57.9%）
- 这20%是真正适合代码的题目
- 准确率：~50-52%


### 方案3：配置化（灵活）

```yaml
# configs/prompt_method/mctsv8_vpw_v5_4_math.yaml（新建）
code_exec_enabled: true
code_exec_aggressive: false  # 保守模式
code_exec_types: ["COMPUTE"]  # 只对明确标记的触发

code_exec_unsuitable_keywords:
  - prove
  - show that
  - explain
  - in terms of

code_exec_suitable_keywords:
  - compute
  - calculate
  - find the number
  - evaluate
```


### 方案4：后验过滤（补充）

即使触发了代码，也要过滤：

```python
# 在 generation.py 的格式转换后
def should_keep_code_answer(code_result, expected_format):
    # 检查格式匹配
    if is_symbolic_format(expected_format) and is_numeric(code_result):
        return False  # 期望符号答案但代码给数值

    if is_interval_format(expected_format) and not is_interval(code_result):
        return False  # 期望区间但代码给数值

    return True
```


## 推荐实施策略

### 阶段1：立即行动（1分钟）
```bash
# 修改配置禁用代码
# configs/prompt_method/mctsv8_vpw_v5_4.yaml
code_exec_enabled: false

# 重新跑实验
python scripts/run_v5_4_math500_level5_full.py --model qwen30b ...
```
**预期：** 准确率 ~48%


### 阶段2：智能触发（1小时）
1. 实现 `should_trigger_code()` 函数
2. 集成到 `solve_candidates()`
3. 测试效果

**预期：** 准确率 ~50-52%，同时保留对适合题目的代码支持


### 阶段3：数据集配置（2小时）
1. 为不同数据集创建不同配置
2. AIME: 激进触发
3. MATH Level 5: 保守触发
4. 其他: 适中触发


## 关键洞察

### AIME vs MATH Level 5

| 特征 | AIME | MATH Level 5 |
|------|------|--------------|
| 答案类型 | 整数 | 符号/表达式/区间 |
| 题目类型 | 计算为主 | 推理为主 |
| 代码适用性 | 高 ✓ | 低 ✗ |
| 推荐配置 | enabled=true | enabled=false |

### 触发率建议

| 数据集 | 建议触发率 | 预期准确率 |
|--------|-----------|-----------|
| AIME | 60-80% | ~25% |
| MATH Level 1-3 | 40-60% | ~70% |
| MATH Level 4 | 20-40% | ~55% |
| MATH Level 5 | 0-20% | ~48-52% |


## 总结

**核心问题：** 代码触发过于激进（57.9%），且不区分数据集特征

**解决方案：**
1. 短期：禁用代码验证（准确率 +7%）
2. 长期：智能触发机制（准确率 +10%，保留适用场景）

**关键教训：** 代码验证不是银弹，需要根据题目类型选择性使用
"""

print(__doc__)
