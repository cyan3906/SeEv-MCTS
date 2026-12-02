# LiteSearch 核心算法详解

## 🎯 核心思想

LiteSearch 的核心创新是**动态预算分配**：根据节点的价值（value）动态决定扩展多少个子节点，而不是像传统 MCTS 那样每次扩展固定数量。

---

## 📊 算法流程图

```
问题: "如果有 50 个苹果，卖掉 30%，还剩多少？"
                    │
                    ▼
┌─────────────────────────────────────────────────────────┐
│ 初始化阶段                                               │
├─────────────────────────────────────────────────────────┤
│ 1. 评估问题价值: question_value = 0.75                   │
│ 2. 生成贪心基线: greedy = "50 * 0.3 = 15, 50-15=35"    │
│                  greedy_value = 0.85                     │
│ 3. 计算根节点预算: budget = calculate_budget(0.75, 1)   │
│                  = 3 (需要 3 次采样达到 90% 成功率)      │
└─────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────┐
│ 第 1 轮迭代                                              │
├─────────────────────────────────────────────────────────┤
│ Root (value=0.75, budget=3)                             │
│   ├─ Step1 (temp=0): "卖掉的苹果数 = 50 × 0.3"         │
│   │   value=0.82, budget=2                              │
│   ├─ Step2 (temp=0.6): "首先计算 30% 是多少"           │
│   │   value=0.78, budget=3                              │
│   └─ Step3 (temp=0.6): "设剩余苹果为 x"                │
│       value=0.35, budget=8                              │
└─────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────┐
│ 第 2 轮迭代                                              │
├─────────────────────────────────────────────────────────┤
│ 选择最佳节点: Step1 (value=0.82 最高)                   │
│   ├─ Step1.1: "= 15 个苹果"                            │
│   │   value=0.88, budget=2                              │
│   └─ Step1.2: "也就是 15 个"                           │
│       value=0.86, budget=2                              │
└─────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────┐
│ 第 3 轮迭代                                              │
├─────────────────────────────────────────────────────────┤
│ 选择最佳节点: Step1.1 (value=0.88 最高)                 │
│   ├─ Step1.1.1: "剩余 = 50 - 15 = 35"                  │
│   │   value=0.92, is_leaf=True ✓                        │
│   └─ Step1.1.2: "所以还有 50-15 个"                    │
│       value=0.90, is_leaf=False                          │
└─────────────────────────────────────────────────────────┘
                    │
                    ▼
          搜索完成！返回最佳路径
  "卖掉的苹果数 = 50 × 0.3\n= 15 个苹果\n剩余 = 50 - 15 = 35"
          (value=0.92 > greedy_value=0.85)
```

---

## 🔑 核心算法组件

### 1. 动态预算计算 (calculate_budget)

**公式推导：**
```python
def calculate_budget(value, depth):
    # 目标：找最小的 C，使得至少有一次成功的概率 ≥ EXPECTED
    # P(至少一次成功) = 1 - P(全部失败)
    #                = 1 - (1 - value)^C
    # 要求：1 - (1 - value)^C > EXPECTED (通常 EXPECTED=0.9)
    
    C = 1
    while C < MAX_BUDGET:
        if 1 - (1 - value) ** C > EXPECTED:
            break
        C += 1
    
    # 深度归一化：深层节点减少预算
    budget = round(C / depth)
    
    # 限制范围：[2, MAX_BUDGET]
    return min(max(budget, 2), MAX_BUDGET)
```

**数学直觉：**
| value (单次正确率) | C (采样次数) | 1-(1-value)^C (最终成功率) |
|-------------------|-------------|---------------------------|
| 0.9 | 2 | 0.99 ✓ |
| 0.8 | 3 | 0.992 ✓ |
| 0.7 | 3 | 0.973 ✓ |
| 0.5 | 5 | 0.969 ✓ |
| 0.3 | 8 | 0.942 ✓ |
| 0.2 | 10+ | → MAX_BUDGET |

**关键洞察：**
- 高价值节点（value 高）→ 少采样（已经很好了，不浪费资源）
- 低价值节点（value 低）→ 多采样（给更多机会找到正确路径）
- 深层节点 → 预算缩减（`budget / depth`），避免指数爆炸

---

### 2. 节点选择策略 (select_best_node)

**伪代码：**
```python
def select_best_node():
    # 找出所有可扩展的节点
    available = [node for node in all_nodes 
                 if node.left_budget_size() > 0]  # 还有预算
    
    if not available:
        return None  # 搜索结束
    
    # 选择 value 最高的节点（纯贪心）
    best = max(available, key=lambda n: n.value)
    
    # 过滤条件
    if best.is_leaf or best.value < 0.01:
        return None
    
    return best
```

**与传统 MCTS (UCT) 的对比：**

**UCT 公式：**
```python
# AlphaGo, AlphaZero 使用的策略
score = value + C * sqrt(log(parent.visits) / node.visits)
#       ↑ exploitation    ↑ exploration
```

**LiteSearch 策略：**
```python
# 纯贪心，没有探索项
score = value  # 只看价值，不考虑访问次数
```

**权衡：**
- ✅ **优点**：简单高效，快速收敛到高价值路径
- ❌ **缺点**：可能陷入局部最优，过度依赖 Value Model 准确性

---

### 3. 主搜索循环

**完整流程（伪代码）：**
```python
# ========== 初始化阶段 ==========
for problem in dataset:
    # 1. 评估问题价值
    question_value = ValueModel(problem.question)
    
    # 2. 生成贪心基线（作为对比）
    greedy_answer = PolicyModel(problem.question, temp=0)
    greedy_value = ValueModel(problem.question + greedy_answer)
    
    # 3. 初始化搜索树
    tree = Tree(problem)
    root_budget = calculate_budget(question_value, depth=1)
    tree.init_root(value=question_value, budget=root_budget)

# ========== 迭代搜索阶段 ==========
for iteration in range(MAX_ITERATIONS):  # 通常 100 轮
    batch_nodes = []  # 收集所有待扩展的节点
    
    # 对每个问题选择最佳节点
    for tree in trees:
        node = tree.select_best_node()
        
        # 检查停止条件
        if tree.is_finished(MIN_VALUE=0.8):
            continue  # 已找到足够好的解
        
        if tree.leaf_count >= MAX_LEAF:
            continue  # 叶子节点太多，停止搜索
        
        if node is None:
            continue  # 无可扩展节点
        
        # 为这个节点准备 budget 次扩展
        for i in range(node.budget):
            batch_nodes.append({
                'node': node,
                'question': tree.question,
                'path': node.get_path(),  # 从根到当前节点的推理路径
                'temperature': 0 if i == 0 else 0.6  # 第一次贪心，其余采样
            })
    
    if not batch_nodes:
        break  # 所有树都完成了
    
    # ========== 批量调用模型 ==========
    # 重要：所有节点一起调用，提高并行效率
    questions = [item['question'] for item in batch_nodes]
    paths = [item['path'] for item in batch_nodes]
    temperatures = [item['temperature'] for item in batch_nodes]
    
    # Policy Model: 生成下一步推理
    next_steps = PolicyModel.generate_batch(questions, paths, temperatures)
    
    # Value Model: 评估新路径的价值
    new_paths = [path + "\n" + step for path, step in zip(paths, next_steps)]
    values = ValueModel.evaluate_batch(questions, new_paths)
    
    # ========== 扩展节点 ==========
    for item, next_step, value in zip(batch_nodes, next_steps, values):
        node = item['node']
        
        # 检查是否到达终止状态
        is_leaf = next_step.startswith("####")  # 数学题的答案标记
        
        # 计算子节点的预算
        child_depth = node.depth + 1
        child_budget = calculate_budget(value, child_depth)
        
        # 创建子节点
        child = node.add_child(
            content=next_step,
            value=value,
            budget=child_budget,
            is_leaf=is_leaf
        )
        
        # 后处理：过滤异常节点
        if child.content == node.content:  # 重复
            child.value = 0
        if len(child.content) > 1024:  # 过长
            child.value = 0

# ========== 返回最佳路径 ==========
for tree in trees:
    best_path, best_value = tree.get_best_path()
    
    # 如果搜索找到的解不如贪心基线，用贪心
    if best_value < tree.greedy_value:
        return tree.greedy_answer
    else:
        return best_path
```

---

## 🎨 关键设计细节

### 1. 温度控制策略
```python
# 每个节点的第一个子节点用 temp=0（贪心）
# 其余子节点用 temp=0.6（多样性）
for i in range(node.budget):
    temperature = 0 if i == 0 else 0.6
```

**原因：**
- 第一个子节点：探索最有可能的路径（exploitation）
- 其余子节点：增加多样性，避免局部最优（exploration）

### 2. 停止条件

**三重停止机制：**
```python
def is_finished(tree):
    # 条件1：找到足够好的解
    if tree.best_value > max(MIN_VALUE, greedy_value):
        return True
    
    # 条件2：叶子节点数量达到上限
    if tree.leaf_count >= END_LEAF_NUM:  # 默认 5
        return True
    
    # 条件3：迭代次数达到上限
    if iteration >= LIMIT:  # 默认 100
        return True
    
    return False
```

### 3. Greedy Baseline 融合

```python
# 在计算预算时，将 greedy_value 融入
value_adjusted = (value + greedy_value / depth) / (1 + 1 / depth)
```

**作用：**
- 防止过度探索偏离贪心解太远的路径
- 作为质量下界（如果搜索结果不如贪心，直接返回贪心）

---

## 📈 与其他方法的对比

### LiteSearch vs 标准 MCTS (AlphaGo)

| 维度 | MCTS (AlphaGo) | LiteSearch |
|------|---------------|-----------|
| **选择** | UCT（平衡探索/利用） | Greedy Best-First（纯利用） |
| **扩展** | 每次 1 个节点 | **动态预算**（2-10 个） |
| **评估** | Rollout 模拟 | **直接 Value Model** |
| **回传** | 向上回传平均值 | **不回传**（直接用 value） |
| **复杂度** | O(探索次数 × 模拟长度) | O(节点数) |
| **适用场景** | 完全信息博弈（围棋） | 推理生成（数学题） |

### LiteSearch vs Beam Search

| 维度 | Beam Search | LiteSearch |
|------|------------|-----------|
| **宽度** | 固定 k 个 | **动态**（根据 value） |
| **深度优先** | ❌ 层层推进 | ✅ 选最好的扩展 |
| **价值评估** | 通常只用 LM 概率 | **专门的 Value Model** |
| **多样性** | k 个候选 | 动态预算 + 温度采样 |

---

## 🔬 核心创新的数学原理

### 预算公式的概率解释

**问题：** 如果一条路径有 p 的概率是正确的，我需要采样多少次才能以 90% 的把握找到它？

**答案：**
```
P(至少一次成功) ≥ 0.9
1 - (1-p)^n ≥ 0.9
(1-p)^n ≤ 0.1
n ≥ log(0.1) / log(1-p)
```

**例子：**
- 如果 p=0.8：n ≥ 2.3 → 采样 3 次
- 如果 p=0.5：n ≥ 4.3 → 采样 5 次
- 如果 p=0.2：n ≥ 10.3 → 采样 10+ 次

**深度惩罚的作用：**
```python
budget = C / depth
```
- depth=1: budget=C （根节点充分探索）
- depth=3: budget=C/3 （深层节点减少探索）
- 防止树的宽度指数爆炸

---

## 💡 优缺点分析

### ✅ 优点

1. **自适应探索**
   - 高价值路径：少采样，节省资源
   - 低价值路径：多采样，给予机会

2. **高效并行**
   - 批量处理所有待扩展节点
   - GPU 友好的实现

3. **理论基础**
   - 预算公式基于概率论
   - 有明确的成功率保证

4. **可控性**
   - EXPECTED 参数控制探索强度
   - MAX_BUDGET 控制资源消耗

### ❌ 缺点

1. **依赖 Value Model 准确性**
   - 如果 Value Model 不准，整个搜索方向会错
   - 需要额外训练 Value Model（成本高）

2. **缺乏探索机制**
   - Greedy Best-First 容易局部最优
   - 没有像 UCT 那样的探索项

3. **冷启动问题**
   - 初始 question_value 如果评估错误，影响整个搜索

4. **深度惩罚可能过激**
   - 深层节点预算太少，可能错过正确路径

---

## 🚀 如何应用到多模态

**挑战：**
1. 需要训练**多模态 Value Model**
   - 输入：图像 + 问题 + 推理路径
   - 输出：路径正确的概率

2. Policy Model 换成多模态 LLM
   - Qwen2-VL, GPT-4V, Gemini 等

**好消息：VReST 已经实现了！**
- VReST 的 mctsv8_vpw 方法本质上就是 LiteSearch 的增强版
- 原生支持多模态（Qwen2-VL）
- 使用 LLM 自评估代替训练 Value Model

---

## 📝 总结

**LiteSearch 的核心公式：**
```
budget(value, depth) = min(max(⌈log(1-EXPECTED) / log(1-value) / depth⌉, 2), MAX_BUDGET)
```

**核心思想：**
- 让"看起来正确的路径"少探索
- 让"不太确定的路径"多探索
- 用概率论保证整体成功率

**适用场景：**
- 数学推理、代码生成等有明确正确答案的任务
- 可以训练或使用 Value Model 的场景
- 需要高效并行推理的场景

**不适用场景：**
- 开放式生成（没有明确对错）
- 无法评估 value 的任务
- 只能用一个模型的场景（LiteSearch 需要 Policy + Value 两个模型）
