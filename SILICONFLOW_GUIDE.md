# 硅基流动 (SiliconFlow) 配置完整指南

## ✅ 为什么选择硅基流动？

相比讯飞星火 API：
- ✅ **标准 OpenAI 格式** - 无需复杂配置
- ✅ **免费额度** - 新用户赠送免费 token
- ✅ **支持 Qwen2.5-7B-Instruct** - 与你需要的模型一致
- ✅ **配置简单** - 5 分钟即可开始使用

---

## 📋 完整操作步骤

### 步骤 1: 注册硅基流动账号 (2 分钟)

1. **访问官网**
   ```
   https://siliconflow.cn
   ```

2. **点击右上角 "登录/注册"**

3. **选择注册方式**
   - 手机号注册
   - 邮箱注册
   - GitHub 登录（推荐，最快）

4. **完成验证**
   - 手机号：输入验证码
   - 邮箱：点击邮件中的验证链接

### 步骤 2: 获取 API Key (1 分钟)

1. **登录后进入控制台**
   - 点击右上角头像
   - 选择 "控制台" 或直接访问 https://cloud.siliconflow.cn

2. **创建 API 密钥**
   - 左侧菜单点击 "API 密钥"
   - 点击 "创建新密钥" 按钮
   - 输入密钥名称（如：VReST-Test）
   - 点击 "创建"

3. **复制 API Key**
   - 密钥格式：`sk-xxxxxxxxxxxxxxxxxx`
   - ⚠️ **重要**：密钥只显示一次，请立即复制保存
   - 如果丢失，需要删除旧密钥并创建新的

### 步骤 3: 配置 API Key (1 分钟)

#### 方法 A: 添加到 .env 文件（推荐）

打开项目的 `.env` 文件并添加：

```bash
# 硅基流动 API 配置
SILICONFLOW_API_KEY=sk-你的API密钥
SILICONFLOW_API_URL=https://api.siliconflow.cn/v1/chat/completions
SILICONFLOW_MODEL=Qwen/Qwen2.5-7B-Instruct
```

**Windows 命令行操作：**
```cmd
cd D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev
echo SILICONFLOW_API_KEY=sk-你的API密钥 >> .env
echo SILICONFLOW_API_URL=https://api.siliconflow.cn/v1/chat/completions >> .env
echo SILICONFLOW_MODEL=Qwen/Qwen2.5-7B-Instruct >> .env
```

#### 方法 B: 设置环境变量（临时）

**Windows:**
```cmd
set SILICONFLOW_API_KEY=sk-你的API密钥
```

**Linux/Mac:**
```bash
export SILICONFLOW_API_KEY=sk-你的API密钥
```

### 步骤 4: 测试 API 连接 (1 分钟)

运行测试脚本：

```bash
cd D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev
python test_siliconflow.py
```

**预期输出：**
```
======================================================================
SiliconFlow API Test - Qwen2.5-7B-Instruct
======================================================================

[STEP 1] Loading SiliconFlow API key...
[OK] Loaded API key from .env

[Configuration]
  API Key: sk-xxxxxxxxxxxxxxxxxx...
  Base URL: https://api.siliconflow.cn/v1
  Model: Qwen/Qwen2.5-7B-Instruct

======================================================================
Test 1: Simple Math (25 * 4)
======================================================================
Sending request...
[SUCCESS] Status: 200
[Response] 100
[Usage] Prompt: 15, Completion: 2, Total: 17
[VERIFIED] Correct answer!

======================================================================
Test 2: Multi-step Reasoning
======================================================================
Sending request...
[SUCCESS] Response:

----------------------------------------------------------------------
Let me solve this step by step:
1. Total apples: 50
2. Percentage sold: 30%
3. Number sold: 50 × 0.30 = 15 apples
4. Apples left: 50 - 15 = 35 apples

Answer: 35 apples are left.
----------------------------------------------------------------------

======================================================================
[SUCCESS] All tests passed!
======================================================================
```

如果看到 `[SUCCESS]`，说明配置正确！

---

## 🚀 使用硅基流动运行 VReST

### 步骤 5: 创建配置文件

创建 `configs/ext_llm/siliconflow.yaml`:

```yaml
name: Qwen/Qwen2.5-7B-Instruct
path: none
n: 10
temperature: 0.7
top_p: 0.95
max_input_len: 4096
max_output_len: 713
call_method: api
base_url: https://api.siliconflow.cn/v1
api_key: ${oc.env:SILICONFLOW_API_KEY}
```

### 步骤 6: 运行推理

#### 纯文本推理（MATH500）

```bash
# 1. 生成推理
python inference.py \
    data=math500 \
    mode=generate \
    prompt_method=mctsv8 \
    ext_llm=siliconflow

# 2. 提取答案
python inference.py \
    data=math500 \
    mode=extract \
    prompt_method=mctsv8 \
    ext_llm=siliconflow \
    extract_field=max_mean_terminal \
    extract_method=yes_or_no

# 3. 计算准确率
python inference.py \
    data=math500 \
    mode=scoring \
    prompt_method=mctsv8 \
    ext_llm=siliconflow \
    extract_field=max_mean_terminal \
    extract_method=yes_or_no
```

#### 先测试小数据集

修改 `configs/data/math500.yaml`，设置 `max_samples: 10` 进行快速测试：

```yaml
name: math500
input_file: /home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json
max_samples: 10  # 只测试 10 个样本
```

---

## 💰 费用说明

### 免费额度
- 新用户注册赠送免费 token
- 足够进行开发测试

### 计费方式
- 按 token 数量计费
- Qwen2.5-7B-Instruct 价格较低
- 查看最新价格：https://siliconflow.cn/pricing

### 查看用量
- 控制台 -> 使用统计
- 实时查看 token 消耗

---

## 🔧 故障排查

### 问题 1: API Key 无效

**错误：**
```
[ERROR] HTTP 401: Unauthorized
```

**解决：**
1. 确认 API key 是否正确复制（包括 `sk-` 前缀）
2. 检查 key 是否已过期或被删除
3. 在控制台重新创建密钥

### 问题 2: 配置文件未生效

**错误：**
```
KeyError: 'Qwen/Qwen2.5-7B-Instruct'
```

**解决：**
1. 确认 `configs/ext_llm/siliconflow.yaml` 已创建
2. 检查文件名拼写是否正确
3. 运行命令时使用 `ext_llm=siliconflow`

### 问题 3: 模型名称错误

**错误：**
```
Model not found: Qwen/Qwen2.5-7B-Instruct
```

**解决：**
1. 访问 https://docs.siliconflow.cn/models 查看可用模型
2. 确认模型名称格式（注意大小写和斜杠）

---

## 📚 相关资源

- **官方文档**: https://docs.siliconflow.cn
- **API 参考**: https://docs.siliconflow.cn/api-reference
- **支持的模型**: https://docs.siliconflow.cn/models
- **价格说明**: https://siliconflow.cn/pricing
- **技术支持**: 控制台右下角客服按钮

---

## ✨ 下一步

完成 API 测试后：

1. **对比 LiteSearch**
   - VReST 的 mctsv8 已实现类似功能
   - 无需重新实现 LiteSearch

2. **调整搜索参数**
   - 修改 `configs/prompt_method/mctsv8_vpw.yaml`
   - 调整 `tree_width`, `mcts_rollouts` 等参数

3. **多模态推理**
   - 如需图像输入，结合本地 Qwen2-VL
   - 辅助模型用硅基流动 API

4. **性能优化**
   - 增大 `reward_prompt_batch_size`
   - 调整并发数 `worker_num`

---

**现在就去获取你的 API key，5 分钟后开始测试！** 🚀
