# v5.2 测试指南 - 运行 v5.1 错误题目

## 🎯 目标

在 v5.1 的 **13 个错误题目**上测试 v5.2 质量引导搜索的改进效果。

v5.1 错误题目: `[10, 11, 12, 14, 15, 18, 21, 22, 23, 26, 27, 28, 29]`

## 📁 相关文件

```
scripts/
├── run_v5_2_wrong_only.py      # 主测试脚本（仅运行 13 个错误题）
├── run_v5_2_test.bat          # Windows 一键启动脚本
└── compare_v5_1_v5_2.py       # 结果对比分析脚本

prompt_methods/mctsv8_vpw_v5_2/  # v5.2 实现
configs/prompt_method/mctsv8_vpw_v5_2.yaml  # v5.2 配置
```

## 🚀 运行方法

### 方法 1: Windows 批处理（推荐）

双击运行：
```
scripts\run_v5_2_test.bat
```

### 方法 2: 命令行

```bash
# 激活虚拟环境（如果有）
.venv\Scripts\activate

# 运行测试
python -u scripts/run_v5_2_wrong_only.py --rollouts 2
```

### 方法 3: 自定义参数

```bash
python scripts/run_v5_2_wrong_only.py \
    --rollouts 2 \
    --out newoutputs/aime2026_vpw_v5_2_custom \
    --max-concurrency 16
```

## 📊 查看结果

### 实时进度

运行过程中会实时显示：
```
[✓] ID 10: pred=156, gold=156, 234.5s  # 修复成功
[✗] ID 11: pred=500, gold=896, 189.3s  # 仍然错误
[ERROR] ID 18: RuntimeError: ...        # 出现错误
```

### 对比分析

测试完成后运行对比脚本：
```bash
python scripts/compare_v5_1_v5_2.py
```

输出示例：
```
=================================================================
v5.1 vs v5.2 对比分析 - 仅 v5.1 错误的 13 题
=================================================================

ID   Gold     v5.1 Pred    v5.2 Pred    状态
=================================================================
10   156      168          156          ✅ 修复
11   896      504          500          ❌ 仍错
...

📊 对比总结:
  ✅ v5.2 修复: 3/13 题 (23.1%)
  ❌ 仍然错误: 9 题
  ⚠️  新错误: 1 题

🎯 改进效果:
  v5.1 错误数: 13/13
  v5.2 错误数: 10/13
  净改进: +3 题
```

## 📈 预期效果

基于我们的分析，预期 v5.2 能修复：
- **保守估计**: 3 题 (23%)
- **乐观估计**: 5 题 (38%)

重点修复候选：
- **Problem 10** (pred=168, gold=156): 正确路径存在但探索不足 ✅ 高概率修复
- **Problem 21** (pred=41, gold=50): 类似投票问题
- **Problem 22** (pred=227, gold=754): 投票权重问题

## 🔍 结果文件

测试完成后，输出目录结构：
```
newoutputs/aime2026_vpw_v5_2_wrong_only/
├── config.json              # 运行配置
├── results.jsonl            # 详细结果（每题一行）
├── summary.json             # 汇总统计
└── trees/                   # 搜索树文件
    ├── 10.tree.json         # 节点详情（包含 v52_quality_gap）
    ├── 10.pkl
    ├── 10mcts.pkl
    └── ...
```

## 🔬 分析质量引导效果

### 查看质量分差

打开任意 `trees/<id>.tree.json`，查看新字段：
```json
{
  "id": "0.0",
  "v52_quality_gap": 0.25,           // 子节点分差（质量信号）
  "diversity_reason": "high_quality_explore(gap=0.25, N=1)",
  "v51_best_normal_score": 0.95,
  ...
}
```

### 验证质量引导行为

预期看到：
1. **高质量路径（gap > 0.15）** 获得更多访问
2. **低质量路径（gap < 0.05）** 触发多样性搜索
3. **访问分布** 更集中在高质量节点

### 对比 v5.1 树文件

```bash
# v5.1 树文件
newoutputs/aime2026_vpw_v5_1/trees/10.tree.json

# v5.2 树文件
newoutputs/aime2026_vpw_v5_2_wrong_only/trees/10.tree.json
```

对比重点：
- v5.2 是否给正确路径更多访问？
- diversity_reason 触发逻辑是否合理？
- 质量分差是否与节点质量相关？

## ⚙️ 调整参数

如果初始效果不理想，可以修改配置：

编辑 `configs/prompt_method/mctsv8_vpw_v5_2.yaml`:

```yaml
# 更激进的质量引导
quality_alpha: 2.5              # 增大 → 质量影响更强
gap_high_threshold: 0.12        # 降低 → 更多节点被认为是"高质量"

# 更保守的多样性触发
gap_low_threshold: 0.03         # 降低 → 更早触发多样性

# 使用分段权重（更可控）
use_continuous_weight: False    # True=连续, False=分段{1.5, 1.0, 0.5}
```

然后重新运行测试。

## 📝 测试清单

- [ ] 运行 v5.2 测试脚本
- [ ] 等待 13 题完成（预计 30-60 分钟）
- [ ] 运行对比分析脚本
- [ ] 记录修复的题目数量
- [ ] 分析树文件验证质量引导行为
- [ ] 对比 v5.1 和 v5.2 的节点访问模式
- [ ] （可选）调整参数重新测试

## 🐛 常见问题

### Q1: ImportError: No module named 'mctsv8_vpw_v5_2'
**解决**: 确保从项目根目录运行，且 v5.2 文件完整

### Q2: 运行很慢
**解决**: 正常，每题需要 2-5 分钟，13 题约 30-60 分钟

### Q3: 某题出现 ERROR
**解决**: 查看 results.jsonl 中的 traceback 字段，可能是网络或模型问题

### Q4: 想只测试某几题
**解决**: 编辑 `run_v5_2_wrong_only.py`，修改 `WRONG_IDS` 列表

## 📞 下一步

测试完成后：

1. **分享结果**: 运行 `python scripts/compare_v5_1_v5_2.py`
2. **分析失败案例**: 查看仍然错误的题目树文件
3. **参数调优**: 如果效果不理想，调整 v5.2 配置
4. **完整测试**: 在全部 30 题上测试 v5.2

---

**准备好了就开始测试吧！** 🚀
