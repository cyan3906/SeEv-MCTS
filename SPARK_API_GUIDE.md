# Spark API 使用指南

## 已完成的配置

### 1. 环境变量配置
- ✅ `.env` - 包含真实 API 密钥（已被 `.gitignore` 忽略，不会提交到 Git）
- ✅ `.env.example` - 配置模板（不含真实密钥）

### 2. 模型配置
- ✅ `configs/ext_llm/spark.yaml` - Spark API 配置文件
- ✅ `mllms/base_models.py` - 已添加 `.env` 自动加载和模型注册

### 3. 测试脚本
- ✅ `test_spark_api.py` - API 连接测试脚本

---

## 验证配置

运行测试脚本验证 API 连接：

```bash
python test_spark_api.py
```

**预期输出：**
```
============================================================
Test 1: Environment Variables
============================================================
SPARK_API_KEY: ak-ee3ce80a1c35e90...
SPARK_API_URL: https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions
SPARK_MODEL: spark-x2.6

============================================================
Test 2: OpenAI Client Connection
============================================================
✓ OpenAI client created
  Base URL: https://maas-api.cn-huabei-1.xf-yun.com/v2

Sending test request...
✓ API call successful!
  Response: 4

============================================================
Test 3: Hydra Configuration
============================================================
✓ Config loaded from spark.yaml
  Model name: spark-x2.6
  Call method: api
  Base URL: https://maas-api.cn-huabei-1.xf-yun.com/v2
  API key resolved: ak-ee3ce80a1c35e90...

============================================================
✅ All tests passed! You can now use Spark API.
============================================================
```

---

## 使用 Spark API 运行推理

### 方案 1: 纯文本推理（MATH500）

如果你的任务不需要图像输入（如纯数学题），可以同时使用 Spark API 作为主模型和辅助模型：

```bash
# 1. 生成推理过程
python inference.py \
    data=math500 \
    mode=generate \
    prompt_method=mctsv8 \
    llm=qwen25_7b \
    ext_llm=spark

# 2. 提取答案
python inference.py \
    data=math500 \
    mode=extract \
    prompt_method=mctsv8 \
    ext_llm=spark \
    extract_field=max_mean_terminal \
    extract_method=yes_or_no

# 3. 计算准确率
python inference.py \
    data=math500 \
    mode=scoring \
    prompt_method=mctsv8 \
    ext_llm=spark \
    extract_field=max_mean_terminal \
    extract_method=yes_or_no
```

### 方案 2: 多模态推理（MathVista/CharXiv）

如果任务需要图像输入，你需要：
- 主模型（llm）：使用本地部署的视觉语言模型（如 Qwen2-VL）
- 辅助模型（ext_llm）：使用 Spark API 进行答案提取

```bash
# 先部署本地视觉模型（需要 GPU）
vllm serve --port 8000 Qwen/Qwen2-VL-7B-Instruct \
    --served-model-name Qwen2-VL-7B-Instruct \
    --gpu_memory_utilization 0.8 \
    --max_model_len 8192

# 然后运行推理（ext_llm 使用 Spark API）
python inference.py \
    data=mathvista \
    mode=generate \
    prompt_method=mctsv8 \
    llm=qwen2vl \
    ext_llm=spark
```

### 方案 3: 纯 API 模式（推荐）

**修改主模型配置也使用 API：**

创建 `configs/llm/qwen25_7b_api.yaml`:

```yaml
name: Qwen2.5-7B-Instruct
text_only: true
path: none
max_input_len: 8192
max_num_seqs: 32
max_output_len: 1288
temperature: 0.7
top_p: 0.95
repetition_penalty: 1.05
call_method: api
base_url: https://maas-api.cn-huabei-1.xf-yun.com/v2
api_key: ${oc.env:SPARK_API_KEY}
seed: 42
n: 10
```

然后运行：

```bash
python inference.py \
    data=math500 \
    mode=generate \
    prompt_method=mctsv8 \
    llm=qwen25_7b_api \
    ext_llm=spark
```

---

## LiteSearch 适配说明

### VReST vs LiteSearch 对比

你当前使用的 **VReST (mctsv8)** 方法已经实现了与 LiteSearch 非常相似的功能：

| 组件 | LiteSearch | VReST (mctsv8) |
|------|-----------|----------------|
| **搜索算法** | 动态预算 MCTS | Virtual Progressive Widening MCTS |
| **Policy Model** | 生成推理步骤 | ✅ 同样功能（通过 LLM 生成） |
| **Value Model** | 评估路径价值 | ✅ 同样功能（自评估 reward） |
| **动态预算** | 根据 value 分配子节点数 | ✅ 根据 reward 动态调整树宽度 |
| **多模态支持** | ❌ 原始只支持文本 | ✅ 原生支持视觉+文本 |

### 核心差异

**LiteSearch:**
```python
# 预算公式：找最小的 C 使得 1 - (1-value)^C > EXPECTED
budget = min(max(round(C / depth), 2), MAX_BUDGET)
```

**VReST (mctsv8_vpw):**
```python
# 根据节点深度和 reward 动态调整树宽度
if progress < shallow_progress_threshold:
    width = normal_tree_width  # 5
elif progress < deep_progress_threshold:
    width = reserve_tree_width  # 3
else:
    width = deep_tree_width  # 3
```

两者本质相同：**都是根据节点价值动态分配探索预算**。

### 使用建议

**你不需要重新实现 LiteSearch**，直接使用 VReST 的 mctsv8 方法即可：

1. **纯文本推理任务**：
   - 使用 `prompt_method=mctsv8` 
   - 主模型和辅助模型都用 Spark API
   - 效果与 LiteSearch 相当

2. **多模态推理任务**：
   - 使用 `prompt_method=mctsv8_vpw`
   - 主模型用本地视觉模型，辅助模型用 Spark API
   - VReST 原生支持图像，优于 LiteSearch

3. **调整搜索参数**（在 `configs/prompt_method/mctsv8_vpw.yaml`）：
   ```yaml
   tree_width: 5              # 类似 LiteSearch 的 MAX_BUDGET
   mcts_rollouts: 8           # MCTS 迭代次数
   reward_prompt_batch_size: 32  # 批量评估
   ```

---

## 故障排查

### 问题 1: API 调用失败

**错误信息：**
```
Error: HTTPStatusError: 401 Unauthorized
```

**解决方案：**
1. 检查 `.env` 文件中的 `SPARK_API_KEY` 是否正确
2. 确认 API key 是否过期
3. 检查 API URL 是否正确（注意是 `/v2` 不是 `/v1`）

### 问题 2: 模型名称不匹配

**错误信息：**
```
KeyError: 'spark-x2.6'
```

**解决方案：**
1. 确认 `mllms/base_models.py` 中已添加模型注册
2. 重新导入模块：`python -c "from mllms.base_models import model_name_map; print(model_name_map)"`

### 问题 3: 环境变量未加载

**错误信息：**
```
ValueError: Failed to get response after 2 attempts
```

**解决方案：**
1. 确认 `.env` 文件在项目根目录
2. 检查 `base_models.py` 中的 `_load_env_file()` 是否被调用
3. 手动设置环境变量：
   ```bash
   export SPARK_API_KEY=ak-ee3ce80a1c35e9058a6149c9420013b0
   python inference.py ...
   ```

---

## 性能优化

### 1. 批量推理

修改 `configs/prompt_method/mctsv8_vpw.yaml`:

```yaml
reward_prompt_batch_size: 64  # 增大批次大小（默认 32）
worker_num: 50                 # 增加并发数（在 config.yaml 中）
```

### 2. 减少搜索深度

```yaml
mcts_rollouts: 4              # 减少迭代次数（默认 8）
tree_width: 3                 # 减少树宽度（默认 5）
```

### 3. 使用缓存

```yaml
is_kv_cache: True             # 启用 KV cache（已默认开启）
```

---

## 下一步

1. **运行测试脚本**：
   ```bash
   python test_spark_api.py
   ```

2. **尝试小数据集**：
   ```bash
   # 修改 configs/data/math500.yaml 中的 max_samples: 10
   python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=spark
   ```

3. **监控输出**：
   - 结果保存在 `outputs/` 目录
   - 日志包含每个节点的 reward 分数

4. **参考论文实现**：
   - VReST 论文：https://arxiv.org/abs/2506.08691
   - LiteSearch 论文：https://arxiv.org/abs/2407.00320

---

## 技术支持

如果遇到问题，请检查：
1. `.env` 文件是否存在且格式正确
2. API key 是否有效
3. 网络连接是否正常
4. GPU 内存是否足够（如果使用本地模型）

**配置文件位置：**
- 环境变量: `.env`
- 模型配置: `configs/ext_llm/spark.yaml`
- 主配置: `configs/config.yaml`
- 搜索方法: `configs/prompt_method/mctsv8_vpw.yaml`
