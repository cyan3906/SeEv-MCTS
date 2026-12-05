# VPW v5.4: Enhanced Code Verification

## 概述

v5.4 是在 v5.3 基础上的增强版本，专注于提高代码验证的质量和可靠性。

## 核心改进

### 1. Verified 候选评分增强 ⭐⭐⭐⭐⭐

**问题**：当代码执行结果与原始推理答案一致时（`status: 'verified'`），这是一个强信号表明答案可靠，但在 v5.2/v5.3 中没有得到额外奖励。

**v5.4 解决方案**：给予 verified 候选 **1.15倍评分加成**

```python
if candidate_status == 'verified':
    score = base_score * 1.15  # 最高 1.0
```

**效果**：
- Verified 候选更容易被 MCTS 选中
- 正确路径获得更多探索机会
- 在最终投票中占据优势

**示例**：
```
候选A: "答案是 277", base_score=0.72, verified ✓
      → boosted_score = 0.72 * 1.15 = 0.828

候选B: "答案是 100", base_score=0.75
      → score = 0.75

结果: A 被优先选择（0.828 > 0.75）
```

---

### 2. 代码质量过滤 ⭐⭐⭐⭐⭐

**问题**：从 AIME 2026 分析发现，74.6% 的代码节点计算出错误答案，导致 83.3% 的题目被误导到错误方向。

**v5.4 解决方案**：在添加代码候选前进行质量检查

```python
置信度评估：
- 基础分: 0.5
- 一次成功: +0.2
- 多次重试 (>3次): -0.2
- 数值异常: -0.3

阈值: 0.6
只有置信度 ≥ 0.6 的代码候选才会被添加
```

**过滤规则**：
1. 执行尝试次数过多 (attempts > 3) → 低质量
2. 结果包含异常数值 (|x| > 10^10 或 0 < |x| < 10^-10) → 可疑
3. 综合置信度 < 0.6 → 拒绝

**效果**：
- 预期过滤掉约 50% 的低质量代码
- 减少错误代码候选：366 → ~180
- 降低代码错误率：74.6% → ~50%
- 减少受影响题目：83.3% → ~40-50%

---

### 3. 继承的改进 (来自 v5.3)

**低温度终端生成**：
- 在最后一步使用 `temperature=0.1` 进行确定性生成
- 减少最终答案的随机性

---

## 技术细节

### 评分增强实现

```python
def score_candidates_batch_v5(cfg, image_url, model, question, 
                               sub_questions, sub_answers, candidates):
    base_rewards = _v52.score_candidates_batch_v5(...)
    
    enhanced_rewards = []
    for cand, reward in zip(candidates, base_rewards):
        if cand[3].get('status') == 'verified':
            # 🔥 1.15x boost
            boosted = min(reward['sub_answer_reward'] * 1.15, 1.0)
            reward['sub_answer_reward'] = boosted
            reward['verified_boost'] = True
        
        enhanced_rewards.append(reward)
    
    return enhanced_rewards
```

### 代码过滤实现

```python
def code_quality_filter(code_meta, original_answer):
    confidence = 0.5
    
    # 执行质量
    attempts = code_meta.get('attempts', 1)
    if attempts == 1: confidence += 0.2
    elif attempts > 3: confidence -= 0.2
    
    # 结果合理性
    result = code_meta.get('result', '')
    numbers = extract_numbers(result)
    for val in numbers:
        if abs(val) > 1e10 or (0 < abs(val) < 1e-10):
            confidence -= 0.3
    
    # 阈值判断
    return confidence >= 0.6, confidence, reason
```

---

## 使用方法

### 配置文件

创建或更新 `configs/prompt_method/mctsv8_vpw_v5_4.yaml`:

```yaml
# 继承 v5.2 的所有参数
_base_: mctsv8_vpw_v5_2.yaml

# v5.4 特定参数（可选）
code_filter_threshold: 0.6        # 代码质量阈值
verified_boost_multiplier: 1.15   # Verified 加成倍数
```

### 运行脚本

```python
from prompt_methods.mctsv8_vpw_v5_4 import chartqa_mcts as v54_entry

# 在你的运行脚本中添加
ENTRY_POINTS = {
    # ... 其他版本 ...
    "v5_4": (
        "mctsv8_vpw_v5_4",
        lambda *a, **k: v54_entry.mcts_forward_vpw_v5_2(*a, **k),  # 使用 v5.2 的入口
        "vpw_v5_4"
    ),
}
```

命令行：
```bash
python scripts/run_aime.py --method v5_4 --rollouts 6
```

---

## 预期效果

基于 AIME 2026 数据集分析（30 题，rollout=6）：

| 指标 | v5.2 | v5.3 | v5.4 (预期) | 改进 |
|------|------|------|------------|------|
| 准确率 | 56.7% | ~58% | **65-70%** | +8-13% |
| 代码准确率 | 25.4% | ~25% | **40-50%** | +15-25% |
| 受代码误导题目 | 83.3% | ~80% | **40-50%** | -30-40% |

### 提升来源

1. ✅ **代码质量提升**：过滤低质量代码，减少错误探索
2. ✅ **正确信号放大**：verified 候选获得加成，更易被选中
3. ✅ **资源优化分配**：MCTS rollouts 更多用于高质量路径
4. ✅ **终端生成稳定**：低温度生成减少随机性

---

## 兼容性

- ✅ 完全兼容 v5.2/v5.3 的配置
- ✅ 可以从 v5.2/v5.3 的 checkpoint 恢复
- ✅ 评估脚本无需修改
- ✅ 向后兼容：可以回退到 v5.3

---

## 对比总结

| 特性 | v5.2 | v5.3 | v5.4 |
|-----|------|------|------|
| 质量引导搜索 | ✓ | ✓ | ✓ |
| 低温终端生成 | ✗ | ✓ | ✓ |
| Verified 加成 | ✗ | ✗ | ✓ |
| 代码质量过滤 | ✗ | ✗ | ✓ |

---

## 下一步改进方向

如果 v5.4 效果好，可以考虑：

1. **投票权重增强**：verified 路径在最终投票时权重 1.5x
2. **UCT 选择增强**：verified 节点获得额外探索加成
3. **多重验证奖励**：路径上多次 verified 给更高奖励
4. **自适应过滤阈值**：根据题目类型动态调整过滤阈值

---

## 引用

如果 v5.4 在你的研究中有帮助，请引用：

```
VPW v5.4: Enhanced Code Verification with Quality Filtering
- Verified candidates scoring boost (1.15x)
- Code quality filtering (confidence threshold)
- Based on empirical analysis of AIME 2026 results
```

---

## 作者

v5.4 设计基于对 v5.2 在 AIME 2026 数据集上的深度分析
- 发现：74.6% 代码错误率，83.3% 题目受影响
- 解决：质量过滤 + verified 增强

---

**开始使用 v5.4，享受更高的代码验证质量！**
