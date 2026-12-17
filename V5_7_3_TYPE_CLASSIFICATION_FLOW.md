# V5.7.3 A/B/C 类型分类与处理流程

## 一、类型分类机制

### 1.1 类型标签的产生

在生成候选 sub-question 时,系统会在 prompt 中要求模型添加类型标签:

```
Prefix the new sub-question with exactly one type tag: [Type A], [Type B], or [Type C].
A=numeric/enumeration, B=symbolic algebra, C=geometry/proof/complex modeling.
```

**位置**: `prompt_methods/mctsv8_vpw_v5_7_3/generation.py:223-225`

### 1.2 类型标签的解析

**函数**: `_parse_candidate_response()` (继承自 `mctsv8_vpw_v5/generation.py:28-45`)

解析流程:
1. 查找 `Sub-question {depth}:` 和 `Answer {depth}:` 标记
2. 提取 sub-question 开头的 `[Type X]` 标签
3. 如果找到有效标签 (A/B/C),使用该标签
4. 如果没找到或无效,调用 **fallback 判断逻辑**

### 1.3 Fallback 类型判断

**函数**: `_fallback_type()` (mctsv8_vpw_v5/generation.py:19-25)

根据 sub-question 文本中的关键词判断:

```python
# Type C - 几何/证明/复杂建模
关键词: "triangle", "circle", "sphere", "angle", "diagram", "geometry", 
       "tangent", "perpendicular", "prove", "show that"

# Type B - 符号代数
关键词: "equation", "polynomial", "simplify", "factor", "root", "sqrt", 
       "matrix", "complex", "expression", "solve", "fraction"

# Type A - 数值/枚举 (默认)
其他所有情况
```

---

## 二、不同类型的处理流程

### 2.1 Type A & B: Python 代码求解

**配置** (`configs/prompt_method/mctsv8_vpw_v5_7_3.yaml`):
```yaml
code_exec_enabled: True
code_exec_types: [A, B]           # 只对 A 和 B 类型应用代码求解
code_exec_max_retries: 1          # 最多 1 次重试 (总共 2 次尝试)
code_exec_timeout: 20
```

**实现文件**: `prompt_methods/mctsv8_vpw_v5_7_3/code_exec.py`

#### 处理流程:

1. **生成代码**
   - 使用 CODE_PROMPT 要求模型写 Python 程序
   - 程序必须 DIRECTLY 计算 sub-question 的答案
   - 输出格式: `RESULT: <value>` 或 `RESULT: N/A`

2. **执行验证**
   - 在隔离环境中运行代码 (subprocess, 20秒超时)
   - 解析 RESULT 行
   - **交互式验证**: 让模型判断结果是否直接回答了 sub-question
   - 基础检查: 结果是否包含数值

3. **结果处理**
   - **结果与原答案一致** → 原候选标记为 `"verified"` (状态不变)
   - **结果与原答案不一致** → 创建新的 `"code"` 候选,**置于原候选前面**
   - **失败/超时** → 只保留原候选,标记失败原因

4. **候选排序**
   - Code-solved 答案放在最前面
   - UCT 会优先探索 Python 验证的分支

#### 重要改进 (v5.7):
- 增强的 prompt: 强调 "DIRECTLY answer the sub-question"
- 交互式验证: 模型判断结果是否真正回答了问题
- 智能重试: 失败时提供详细反馈
- 重试次数: 从 3 次减少到 1 次

---

### 2.2 Type C: 几何管道

**配置**:
```yaml
geom_pipeline_enabled: True
geom_max_alt_readings: 2          # 额外的条件列表读取
geom_approaches_per_reading: 3    # 每个 reading 的建模方法数
geom_backsub_retries: 1           # 构造程序重试次数
geom_max_verify: 6                # 并行验证的方法数量
geom_max_setup_children: 3        # 转换为候选分支的验证方法数
```

**实现文件**: `prompt_methods/mctsv8_vpw_v5_7_3/geometry.py`

#### 触发条件:

1. **主要判断**: 问题描述本身看起来是几何问题 (`looks_geometric`)
   - 关键词检测: "triangle", "circle", "sphere", "pentagon", "angle", "perpendicular", etc.
   - **位置**: geometry.py:106-117

2. **次要判断**: 模型自己的第一步候选被标记为 Type C
   - 注意: 模型更常在答案末尾写 `[Type X]` 而不是在 sub-question 前缀,所以这个判断较少触发

#### 三阶段流程:

**阶段 1: 条件列表 (Condition List)**
- Prompt: GIVENS_PROMPT
- 要求模型写出:
  - OBJECTS: 对象列表
  - GIVENS: 条件列表 (G1, G2, ...)
  - TARGET: 目标量和答案形式
  - AMBIGUITY: 配置是否有歧义

- 如果存在歧义,生成最多 2 个额外的 reading 来解决歧义

**阶段 2: 建模分支 (Modeling Fork)**
- Prompt: MODELING_PROMPT
- 为每个 reading 提出 3 种不同的建模方法:
  - 坐标几何 (coordinate geometry)
  - 三角/向量 (trigonometry/vectors)
  - 综合几何 (synthetic geometry/similar triangles/area ratios)

**阶段 3: 反向验证 (Back-substitution Check)**
- Prompt: BACKSUB_PROMPT
- 对最多 6 个方法并行执行验证:
  1. 写 Python 程序构造图形
  2. 检查每个 GIVEN 条件 (1e-6 相对误差)
  3. 计算目标量
  4. 输出: `CHECKS: passed/total`, `FAILED: ...`, `TARGET: value`

- **验证通过条件**: 所有 GIVEN 都满足且有 TARGET 值

#### 候选排序:

1. 多个独立方法的 target 一致 → 优先级最高 (投票机制)
2. 转换前 `geom_max_setup_children` (3个) 验证方法为候选
3. 候选类型: `"geom_verified"`, source: `"geom"`

---

## 三、统一流程总结

### 3.1 候选生成顺序 (`generate_normal_candidates`)

**位置**: `prompt_methods/mctsv8_vpw_v5_7_3/generation.py:272-341`

```
1. 生成模型候选
   ↓
2. solve_candidates (Type A/B 的 Python 求解)
   ↓
3. 几何设置候选 (Type C, 仅第一步)
   ↓  (几何候选添加在前面)
4. 格式转换 (Python 格式 → 数学格式)
   ↓
5. 代码质量过滤 (confidence >= 0.4)
   ↓
6. 返回候选列表
```

### 3.2 候选优先级

最终候选列表的顺序:

1. **几何验证候选** (仅第一步, Type C)
2. **代码求解候选** (Type A/B, 结果与原答案不同)
3. **原始候选** (所有类型, 可能标记为 verified)

### 3.3 评分加成

**位置**: `generation.py:106-143` (`score_candidates_batch_v5`)

```python
verified_boost_multiplier: 1.10  # v5.6 提升
code_quality_threshold: 0.6      # v5.6 提升
```

- `"verified"` 状态候选: reward × 1.10 (上限 1.0)
- `"geom_verified"` 状态候选: reward × 1.10 (上限 1.0)

### 3.4 Format Gate (v5.7.3)

**位置**: `prompt_methods/mctsv8_vpw_v5_7_3/format_gate.py`

在评分之后应用,检查格式和化简:
- 值是否化简 (sympy 判断)
- 是否是有限实数
- 终止步骤: 必须是 0-999 范围内的整数 (AIME)

失败的候选: `sub_answer_reward` 被限制为 0.1

---

## 四、潜在问题分析

### 4.1 问题: "应该是 A 结果落到了 B"

可能的原因:

#### 原因 1: 模型分类错误
- 模型自己输出了错误的 `[Type X]` 标签
- 例如: 一个简单的数值计算问题被模型标记为 `[Type B]`

#### 原因 2: Fallback 逻辑误判
- 如果模型没输出标签,fallback 根据关键词判断
- 关键词规则可能不准确:
  
  **示例**:
  ```
  Sub-question: "Solve the equation for n: 2^n = 1024"
  
  - 包含关键词 "equation", "solve" → Fallback 判断为 Type B
  - 实际上: 这是简单的数值计算,应该是 Type A
  ```

#### 原因 3: 关键词冲突
- 一个问题可能同时包含多个类型的关键词
- Fallback 顺序: C → B → A (默认)
- Type C 和 B 的关键词可能过于宽泛

### 4.2 验证方法

检查具体问题的分类:

1. 读取 trace 文件查看 `solver_type`
2. 检查 sub_question 是否有 `[Type X]` 标签
3. 对比问题内容和实际分类

### 4.3 建议改进

1. **优化 Fallback 逻辑**
   - 更精确的关键词匹配
   - 增加权重机制而不是硬判断
   - 考虑问题长度和复杂度

2. **增加分类验证**
   - 在 code_exec 前再次检查类型是否合理
   - 记录分类来源 (模型标签 vs fallback)

3. **配置灵活性**
   - 允许手动指定某些问题的类型
   - 添加 `code_exec_types: [A, B, C]` 选项,对所有类型都尝试代码求解

---

## 五、关键代码位置索引

| 功能 | 文件 | 函数/行号 |
|------|------|-----------|
| 类型标签提示 | generation.py | 223-225 |
| 类型标签解析 | v5/generation.py | _parse_candidate_response (28-45) |
| Fallback 判断 | v5/generation.py | _fallback_type (19-25) |
| Type A/B 处理 | code_exec.py | solve_candidates (202-326) |
| Type C 触发 | geometry.py | looks_geometric (115-117) |
| Type C 管道 | geometry.py | geometry_setup_candidates (258-286) |
| 候选生成流程 | generation.py | generate_normal_candidates (272-341) |
| 评分加成 | generation.py | score_candidates_batch_v5 (106-143) |
| Format Gate | format_gate.py | apply_gate (95-122) |

---

## 六、配置参数总览

```yaml
# Type A/B: Python 代码求解
code_exec_enabled: True
code_exec_types: [A, B]
code_exec_max_retries: 1
code_exec_timeout: 20
code_exec_workers: 8

# Type C: 几何管道
geom_pipeline_enabled: True
geom_max_alt_readings: 2
geom_approaches_per_reading: 3
geom_backsub_retries: 1
geom_max_verify: 6
geom_max_setup_children: 3
geom_max_tokens: 4096

# 评分加成
verified_boost_multiplier: 1.10
code_quality_threshold: 0.6

# Format Gate
format_gate_enabled: True
format_gate_penalty_score: 0.1
format_gate_terminal_integer: True
format_gate_answer_range: [0, 999]
```
