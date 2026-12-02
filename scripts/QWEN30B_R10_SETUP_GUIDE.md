# Qwen30B v5.2 Rollout=10 实验配置指南

## 问题诊断总结

通过测试脚本 `test_qwen30b_r10.py` 发现了以下问题：

### 1. 配置文件缺失关键信息 [ERROR]

**问题**：`configs/llm/qwen30b.yaml` 缺少必需的配置项
- `model_id`: 模型标识符（如 "qwen-30b"）
- `api_key`: API 密钥或环境变量引用
- `base_url`: API 端点地址

**影响**：无法创建模型实例，实验无法运行

**解决方案**：在 `configs/llm/qwen30b.yaml` 中添加：

```yaml
# Qwen3-30B 配置文件（基于 DeepSeek 配置改编）
# 使用飞书 MaaS 网关访问 Qwen3-30B
name: qwen30b
text_only: true
call_method: api
temperature: 0.7
top_p: 0.95
max_output_len: 1288
reward_max_tokens: 16
max_workers: 16
timeout: 90
retries: 10
max_concurrency: 16
max_rps: 0

# 需要添加的配置项：
model_id: "qwen-30b"  # 或实际的模型 ID
api_key: "${QWEN_API_KEY}"  # 环境变量或直接填写
base_url: "https://your-api-endpoint.com/v1"  # 实际的 API 端点
```

### 2. 运行脚本缺少入口点 [ERROR]

**问题**：`scripts/run_vpw_v5_aime2026.py` 的 METHODS 字典没有 qwen30b 版本

**当前支持的方法**：
- v5
- v5_code
- v5_1
- v5_2 (标准版本，非 qwen30b)
- v5_3

**解决方案**：修改 `scripts/run_vpw_v5_aime2026.py`

在文件顶部添加导入：
```python
from prompt_methods.mctsv8_vpw_v5_2_qwen30b import chartqa_mcts as qwen30b_entry  # 添加这行
```

在 METHODS 字典中添加入口点（约第 43-50 行）：
```python
METHODS = {
    "v5": ("mctsv8_vpw_v5", lambda *a, **k: v5_entry.mcts_forward_vpw_v5(*a, **k), "aime2026_vpw_v5"),
    "v5_code": ("mctsv8_vpw_v5_code", lambda *a, **k: v5code_entry.mcts_forward_vpw_v5_code(*a, **k),
                "aime2026_vpw_v5_code"),
    "v5_1": ("mctsv8_vpw_v5_1", lambda *a, **k: v51_entry.mcts_forward_vpw_v5_1(*a, **k), "vpw_v5_1"),
    "v5_2": ("mctsv8_vpw_v5_2", lambda *a, **k: v52_entry.mcts_forward_vpw_v5_2(*a, **k), "vpw_v5_2"),
    "v5_3": ("mctsv8_vpw_v5_3", lambda *a, **k: v53_entry.mcts_forward_vpw_v5_3(*a, **k), "vpw_v5_3"),
    # 添加以下入口点：
    "v5_2_qwen30b": ("mctsv8_vpw_v5_2_qwen30b", 
                     lambda *a, **k: qwen30b_entry.mcts_forward_vpw_v5_2(*a, **k), 
                     "aime2026_vpw_v5_2_qwen30b"),
}
```

修改配置文件加载部分（约第 238 行），添加对 qwen30b 的支持：
```python
# 原代码：
pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / f"{PROMPT_METHOD}.yaml")

# 建议保持不变，因为 PROMPT_METHOD 会自动设置为 "mctsv8_vpw_v5_2_qwen30b"
```

### 3. v5.2 参数优化警告 [WARNING]

**问题**：v5.2 是针对 **rollout=2-6** 优化的，使用 rollout=10 超出了设计范围

**从 README.md 可知**：
- v5.2 的质量引导搜索专门针对低 rollout 场景优化
- 预期效果基于 rollout=2 的测试数据
- rollout=10 时，质量加权策略可能不再是最优

**rollout=10 的影响**：
- 每个问题约 50 次节点扩展（tree_width=5 × rollout=10）
- 树深度最多 8 层（decompose_question_num=8）
- API 调用量是 rollout=2 的 5 倍

**建议**：
1. **先用 rollout=2 验证配置**，确保基础功能正常
2. 然后逐步增加到 rollout=10
3. 可能需要调整以下参数（在 `configs/prompt_method/mctsv8_vpw_v5_2_qwen30b.yaml`）：
   - `exploration_constant`: 可能需要从 1.414 增加到 2.0+
   - `gap_high_threshold`: 可能需要调整阈值
   - `quality_alpha`: 质量权重指数可能需要降低

### 4. 计算成本显著增加 [INFO]

**rollout=2 (原配置)**：
- 节点扩展：~10 次/问题
- 适合快速实验

**rollout=10 (目标配置)**：
- 节点扩展：~50 次/问题
- 每次扩展包含：
  - 生成候选节点（2 normal + 1 diverse）
  - 评分（批量处理）
  - 子问题求解
- 预估 API 调用：150-200 次/问题
- 时间成本：约 5-10 分钟/问题（取决于 API 速度）

**建议**：
- 先用 `--n 1` 测试单个问题
- 确认成本可接受后再扩大规模
- 使用 `--question-workers 1` 避免并发导致的问题

## 完整执行步骤

### 步骤 1：配置 Qwen30B API

编辑 `configs/llm/qwen30b.yaml`，添加缺失的配置项。

### 步骤 2：修改运行脚本

按照上述说明修改 `scripts/run_vpw_v5_aime2026.py`。

### 步骤 3：验证基础配置

运行测试脚本：
```bash
python scripts/test_qwen30b_r10.py --rollouts 10 --n 1
```

确保没有 [ERROR] 级别的问题。

### 步骤 4：小规模测试 (rollout=2)

先用原始配置测试：
```bash
python scripts/run_vpw_v5_aime2026.py \
    --method v5_2_qwen30b \
    --rollouts 2 \
    --n 1 \
    --out newoutputs/aime2026_vpw_v5_2_qwen30b_r2_test
```

### 步骤 5：运行 rollout=10 实验

确认基础功能正常后：
```bash
python scripts/run_vpw_v5_aime2026.py \
    --method v5_2_qwen30b \
    --rollouts 10 \
    --n 1 \
    --out newoutputs/aime2026_vpw_v5_2_qwen30b_r10_test \
    --question-workers 1
```

### 步骤 6：监控和调试

检查输出目录：
- `results.jsonl`: 结果记录
- `trees/*.tree.json`: 树结构（包含 v5.2 质量信号）
- `trees/*.trace.txt`: 详细执行日志
- `config.json`: 运行配置

关注的指标：
- `v52_quality_gap`: 节点质量差距
- `diversity_reason`: 多样性触发原因
- API 调用次数和成本

## 预期行为差异

### rollout=2 (v5.2 设计目标)
- 快速探索，依赖质量引导
- 多样性触发较频繁
- 重点在前几层的正确决策

### rollout=10 (超出设计范围)
- 更深度的探索
- 质量信号更稳定（更多样本）
- 可能过度利用高质量路径
- UCT 探索项权重相对下降

## 潜在问题排查

### 问题 1：API 认证失败
**症状**：401/403 错误
**检查**：
- API key 是否正确
- 环境变量是否设置
- base_url 是否正确

### 问题 2：模型响应格式不匹配
**症状**：解析错误，candidates 为空
**原因**：Qwen30B 的输出格式与预期不符
**检查**：
- `prompt_methods/mctsv8_vpw_v5_2_qwen30b/prompts_qwen30b.py` 的提示词
- `parsing_qwen30b.py` 的解析逻辑
- 查看 `trees/*.trace.txt` 中的原始响应

### 问题 3：超时
**症状**：请求超时
**解决**：
- 增加 `timeout` (当前 90s)
- 减少 `max_concurrency`
- 检查网络连接

### 问题 4：内存不足
**症状**：Python 内存错误
**原因**：rollout=10 生成的树非常大
**解决**：
- 减少 `--question-workers`
- 一次处理更少的问题
- 增加系统内存

## 参数调优建议

如果 rollout=10 效果不理想，考虑调整：

**更激进的探索**（适合 rollout 充足时）：
```yaml
exploration_constant: 2.0  # 增加探索权重
gap_high_threshold: 0.20   # 提高高质量阈值
quality_alpha: 1.5         # 降低质量影响
```

**更保守的质量利用**（平衡探索和利用）：
```yaml
exploration_constant: 1.0  # 降低探索权重
gap_high_threshold: 0.12   # 降低高质量阈值
quality_alpha: 2.5         # 增加质量影响
```

## 总结

**主要阻塞问题**（必须解决）：
1. ✗ qwen30b.yaml 缺少 model_id, api_key, base_url
2. ✗ 运行脚本缺少 qwen30b 入口点

**次要问题**（建议关注）：
1. ⚠ v5.2 未针对 rollout=10 优化
2. ⚠ 计算成本显著增加
3. ⚠ 可能需要参数调优

**建议的实验流程**：
1. 修复配置文件 → 2. 修改运行脚本 → 3. 测试 rollout=2 → 4. 测试 rollout=10 → 5. 参数调优

---

测试脚本生成时间：2024
诊断工具：`scripts/test_qwen30b_r10.py`
