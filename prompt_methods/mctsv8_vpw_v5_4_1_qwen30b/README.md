# VPW v5.4.1: Quality-Driven Diversity Control

## 概述

v5.4.1 是在 v5.4 基础上的**质量驱动多样性控制**版本，解决了 v5.4 中低质量多样性路径被过度探索的问题。

## 核心改进

### 问题背景

在 AMC23 实验中发现（v5.4 r8）：
- **低质量多样性路径被过度探索**：某些 divgen 节点 mean=0.82，但被访问 6 次（75% 资源）
- **高质量 normal 路径被忽视**：normal 节点 mean=1.0，但只被访问 1 次（12.5% 资源）
- **强制多样性机制 override UCT**：即使 UCT(normal)=2.34 > UCT(divgen)=1.42，仍选择 divgen
- **结果**：Pass@N 在 r=4 达到 82.1% 后停滞，r=8 只到 84.6%（+2.5%）

### v5.4.1 解决方案：质量驱动的多样性因子

**核心思想**：不用次数限制多样性，而是用**质量**来引导探索。

#### 两阶段策略

**阶段 1：早期保证（N ≤ 2）**
```
目标：确保多样性节点被充分探索
方法：给予 exploration bonus（1.5x）
效果：前 2 次访问，diversity_factor = 1.5
```

**阶段 2：质量驱动（N > 2）**
```
目标：基于相对质量动态调整
方法：计算 relative_quality = divgen.mean / avg_normal.mean
调整：
  - 优秀 (≥95%): factor=1.1  → 继续鼓励
  - 良好 (85-95%): factor=0.9-1.0  → 正常
  - 一般 (70-85%): factor=0.7-0.9  → 中度衰减
  - 差 (<70%): factor=0.3-0.7  → 强衰减
```

## 公式变化

### V5.4 公式
```
UCT = Q/N + c * √(ln(N_parent)/N) * w_quality
```

### V5.4.1 公式
```
UCT = Q/N + c * √(ln(N_parent)/N) * w_quality * w_diversity

其中：
  w_diversity = {
    1.5,              if N ≤ 2 (早期保证)
    f(relative_q),    if N > 2 (质量驱动)
  }
```

## 配置参数

```yaml
# v5.4.1 Quality-Driven Diversity Control
diversity_factor_enabled: True       # 启用质量驱动多样性因子
diversity_guarantee_visits: 2        # 前 N 次访问给予 bonus
diversity_early_bonus: 1.5           # 早期 bonus 倍数
quality_excellent: 0.95              # 优秀质量阈值
quality_good: 0.85                   # 良好质量阈值
quality_fair: 0.70                   # 一般质量阈值
```

## 预期效果

### 资源分配优化
```
V5.4 (r=8):
  High-quality normal (mean=1.0):  1 次访问 (12.5%)  ← 被忽视
  Low-quality divgen (mean=0.85):  6 次访问 (75%)   ← 过度探索

V5.4.1 (r=8):
  High-quality normal (mean=1.0):  3-4 次访问 (40%)  ← 正常探索
  Low-quality divgen (mean=0.85):  2-3 次访问 (30%)  ← 适度探索
  其他未访问节点:                   2-3 次访问 (30%)  ← 新发现
```

### 性能提升
```
Pass@N: 84.6% → 87-90% (更均衡探索)
最终准确率: 66.7% → 72-78% (更好的答案选择)
资源效率: 提升 20-30%
```

## 文件结构

```
prompt_methods/mctsv8_vpw_v5_4_1_qwen30b/
├── __init__.py          # 包说明
├── node.py              # V55ReasoningNode (同 v5.4)
├── mcts.py              # QualityGuidedV541MCTS (新增 diversity factor)
├── generation.py        # 候选生成 (同 v5.4)
├── chartqa_mcts.py      # 入口函数 (同 v5.4)
└── README.md            # 本文档

configs/prompt_method/
└── mctsv8_vpw_v5_4_1_qwen30b.yaml  # v5.4.1 配置文件
```

## 兼容性

- ✅ 完全兼容 v5.4 的配置参数
- ✅ 可以关闭 diversity factor（`diversity_factor_enabled: False`）退化为 v5.4
- ✅ 保留所有 v5.4 特性（动态 reserve、质量引导搜索）

## 设计哲学

**V5.4 的问题**：基于规则的强制多样性
- 次数驱动：forced_count >= threshold → 强制选择
- 外部 override：忽视 UCT 信号
- 一刀切：不区分质量高低

**V5.4.1 的解决方案**：质量驱动的自适应调整
- 质量驱动：relative_quality 决定 exploration 强度
- 内在机制：通过 UCT 公式统一表达
- 自适应：高质量继续，低质量自然衰减

---

**v5.4.1：让质量引导探索，而不是让规则强制选择！**
