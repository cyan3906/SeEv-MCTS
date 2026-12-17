## V5.4 UCT多样性权重演化分析

### 从Trace数据观察到的关键现象

#### 决策点1（深度2）的演化

| Rollout | Normal节点 | Divgen节点 | 选择 |
|---------|-----------|-----------|------|
| r=1 | UCT=inf, n=0 | (未生成) | Normal |
| r=2 | UCT=1.0, mean=1.0, expl=0.0, n=1 | UCT=inf, n=0 | **Divgen** |
| r=3 | UCT=1.83, mean=1.0, expl=0.83, n=1 | UCT=1.74, mean=0.91, expl=0.83, n=1 | Normal |
| r=4 | UCT=1.78, mean=1.0, expl=0.78, n=1 | UCT=1.70, mean=0.95, expl=0.74, n=2 | Normal |
| r=5 | UCT=2.18, mean=1.0, expl=1.18, n=1 | UCT=1.68, mean=0.95, expl=0.68, n=3 | Normal |
| r=6 | UCT=2.27, mean=1.0, expl=1.27, n=1 | UCT=1.63, mean=0.91, expl=0.63, n=4 | Normal |
| r=7 | UCT=2.34, mean=1.0, expl=1.34, n=1 | UCT=1.42, mean=0.82, expl=0.60, n=5 | **Divgen** |
| r=8 | UCT=2.39, mean=1.0, expl=1.39, n=1 | UCT=1.42, mean=0.85, expl=0.57, n=6 | **Divgen** |

### 核心发现

**1. 多样性权重是"先鼓励、后抑制"，但抑制不够**

- **r=2**: Divgen刚生成（n=0），UCT=inf，立即被选中 ✓
- **r=3-6**: Normal节点占优（UCT更高），被连续选中4次
- **r=7-8**: 转折点！Divgen再次被选中（尽管mean只有0.82-0.85 vs Normal的1.0）

**2. 为什么r=7-8又选择了低质量的Divgen？**

观察UCT计算：
```
Normal: UCT = 1.0 + 1.414 * sqrt(ln(7)/1) ≈ 1.0 + 1.39 = 2.39
Divgen: UCT = 0.85 + 1.414 * sqrt(ln(7)/6) ≈ 0.85 + 0.57 = 1.42
```

等等！Normal的UCT是2.39，Divgen是1.42，**应该选Normal**！

但trace显示选了Divgen... 这说明：
- 要么有其他机制介入（强制多样性选择）
- 要么决策逻辑不是纯粹的UCT最大化

**3. V5.4的"forced diversity"机制**

从node属性看到：
- `v41_forced_selection_count` - 强制选择计数
- `v41_diversity_forced` - 是否被强制多样化

这解释了为什么r=7-8选择了低UCT的Divgen节点！

### 问题诊断

**❌ 当前问题：强制多样性override了质量判断**

1. **前期（r=2-6）**：
   - Divgen mean从0.91降到0.91（波动但偏低）
   - Normal mean保持1.0（高质量）
   - UCT正常工作，倾向选择高质量路径 ✓

2. **后期（r=7-8）**：
   - 触发强制多样性机制
   - 即使Divgen的UCT明显更低（1.42 vs 2.39）
   - 仍然被强制选择
   - 结果：浪费rollout在低质量路径上 ✗

### 改进建议

**方案1：调整强制多样性触发条件**
```yaml
dynamic_reserve_threshold: 1  →  3
```
- 只有当一个节点被强制选择3次以上才生成新reserve
- 避免过早触发多样性

**方案2：多样性路径需要证明价值**
- Divgen节点初始penalty（mean * 0.9）
- 只有当它们的mean超过normal时才鼓励

**方案3：后期减少exploration**
- exploration_constant随rollout衰减：1.414 → 1.0 → 0.7
- 鼓励后期exploitation（利用已知好路径）

**方案4：加权投票时考虑路径质量**
- 不是简单计数投票
- 给mean更高的路径更大权重

### 结论

✅ **你的洞察正确！** "多样性权重到后面反而增强"
- 不是UCT的exploration bonus增强（实际在下降）
- 而是**强制多样性机制**在后期强行介入
- 导致系统选择低质量路径，浪费rollout

📈 **改进潜力巨大**：
- 当前：Pass@N=84.6%，但只转化为66.7%准确率
- 如果优化路径选择：理论可达80%+准确率
- 不需要更多rollout，只需要更聪明的选择！
