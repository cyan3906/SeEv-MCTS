# VPW v5.3: Progressive Diversity Expansion

## 概述

v5.3 是在 v5.2 基础上的**渐进式多样性扩展**版本，解决了 v5.2 在 AIME 2026 上发现的多样性不足问题。

## 核心改进

### 问题背景

在 AIME 2026 实验中发现（v5.2 r10）：
- **93.3% 的题目**（28/30）的 `max_forced_selection_count > 1`
- 某些节点被访问 6-9 次，每次都要强制打开 reserve，但 **2+1 配置只有 1 个 reserve**
- reserve 用完后，搜索无法继续探索新的多样性方向

v5.2.1 尝试一次性扩展到 3+2，但导致：
- 73.2% 的节点从未被访问（N=0），浪费生成成本
- 准确率反而下降（7/30 vs v5.2 的 9/30）

### v5.3 解决方案：渐进式多样性扩展

**核心思想**：不要一开始就生成太多子节点，而是**按需动态生成**。

```
初始：2 normal + 1 reserve（避免 N=0 浪费）
      ↓
节点被访问多次，reserve 用完
      ↓
触发条件：forced_selection_count >= 2
      ↓
动态生成：+1 新 reserve（追加到 reserve_pool）
      ↓
新 reserve 按 reward 排序，优先使用高分的
```

**优点**：
1. 初始节点少，避免 N=0 浪费
2. 只在真正需要时生成，计算成本集中在热门节点
3. 新生成的 reserve 立即可用，优先级由 reward 决定

## 配置参数

### v5.2 兼容参数（保持不变）
```yaml
normal_tree_width: 2              # 初始普通候选节点数
reserve_tree_width: 1             # 初始多样性候选节点数
quality_guided_search: True       # 质量引导搜索
gap_low_threshold: 0.05           # 不确定性阈值
```

### v5.3 新增参数
```yaml
dynamic_reserve_enabled: True     # 启用动态 reserve 生成
dynamic_reserve_threshold: 2      # 触发阈值：forced_selection_count >= 2
```

## 使用方法

```bash
python scripts/run_vpw_v5_aime2026.py \
    --method v5_3_qwen30b \
    --rollouts 6 \
    --question-workers 6 \
    --reward-reason off
```

## 预期效果

基于 AIME 2026 数据集分析：

| 版本 | 配置 | 节点/题 | N=0 比例 | 多样性不足 | 准确率（r10）|
|-----|------|--------|---------|----------|------------|
| v5.2 | 2+1 | 83 | 55.8% | 93.3% | 9/30 |
| v5.2.1 | 3+2 | 175 | 73.2% | - | 7/30 |
| **v5.3** | **2+1→动态** | **~100** | **~60%** | **0%** | **目标 10-12/30** |

**改进预期**：
1. 解决 93% 题目的多样性不足问题
2. 避免 v5.2.1 的 N=0 浪费
3. 热门节点获得更多探索选项

## 技术细节

### 动态生成逻辑

```python
def _select_v41(parent):
    # 检查是否需要动态生成
    forced_count = parent.v41_forced_selection_count
    if forced_count >= 2 and len(parent.reserve_pool) == 0:
        # 生成 1 个新的 diverse 候选
        new_candidate = generate_diverse_candidates(...)
        reward = score_candidates_batch_v5(...)
        
        # 追加到 reserve_pool
        parent.reserve_pool.append(new_child)
        # 按 reward 排序，高分优先
        parent.reserve_pool.sort(key=lambda c: c.reward, reverse=True)
    
    # 继续正常的 diversity forcing
    return super()._select_v41(parent)
```

### 新增追踪字段

在树文件（`*.tree.json`）中可以看到：
```json
{
  "v53_dynamic_reserve_count": 2,  // 该节点动态生成了 2 个 reserve
  "generation_source": "divgen_dynamic"  // 标记动态生成的节点
}
```

## 文件结构

```
prompt_methods/mctsv8_vpw_v5_3_qwen30b/
├── __init__.py          # 包说明
├── node.py              # V52ReasoningNode (同 v5.2)
├── mcts.py              # QualityGuidedV53MCTS (新增动态生成)
├── generation.py        # 候选生成 (同 v5.2)
├── chartqa_mcts.py      # 入口函数
└── README.md            # 本文档

configs/prompt_method/
└── mctsv8_vpw_v5_3_qwen30b.yaml # v5.3 配置文件
```

## 兼容性

- ✅ 完全兼容 v5.2 的配置参数
- ✅ 可以关闭动态生成（`dynamic_reserve_enabled: False`）退化为 v5.2
- ✅ 树格式兼容（新增字段不影响旧代码）

---

**v5.3：按需扩展，避免浪费，解决多样性不足问题！**
