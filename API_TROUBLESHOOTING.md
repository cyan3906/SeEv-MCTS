# 讯飞星火 MaaS API 配置问题排查指南

## 问题现象

所有测试配置都返回错误：
```
HTTP 400: {"error":{"code":10404,"message":"no category route found"}}
```

## 问题分析

错误 **"no category route found"** 表明 API URL 路径不完整，可能缺少必要的路径参数。

## 需要从讯飞 MaaS 控制台获取的信息

请访问讯飞 MaaS 控制台并查找以下信息：

### 1. 完整的 API 端点 URL

**在控制台中查找：**
- 进入 "模型管理" 或 "API 调用" 页面
- 找到 Qwen2.5-7B-Instruct 模型
- 查看 "API 调用示例" 或 "接口文档"
- 复制**完整的请求 URL**

**可能的格式：**
```
# 格式1: 包含应用ID
https://maas-api.cn-huabei-1.xf-yun.com/v2/apps/{app_id}/chat/completions

# 格式2: 包含资源ID
https://maas-api.cn-huabei-1.xf-yun.com/v2/resources/{resource_id}/chat/completions

# 格式3: 包含category
https://maas-api.cn-huabei-1.xf-yun.com/v2/category/{category}/chat/completions

# 格式4: 包含模型部署ID
https://maas-api.cn-huabei-1.xf-yun.com/v2/deployments/{deployment_id}/chat/completions
```

### 2. 正确的模型名称

**在控制台中确认：**
- 模型的 API 调用名称可能与显示名称不同
- 可能的格式：
  ```
  Qwen2.5-7B-Instruct
  qwen2.5-7b-instruct
  qwen25-7b
  qwen-7b
  或其他自定义名称
  ```

### 3. 请求示例

**在控制台中查找 curl 示例，类似于：**
```bash
curl -X POST "https://maas-api.cn-huabei-1.xf-yun.com/v2/xxx/chat/completions" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "模型名称",
    "messages": [{"role": "user", "content": "你好"}]
  }'
```

## 操作步骤

### 步骤1: 登录讯飞 MaaS 控制台

访问：https://maas.xf-yun.com/ 或相关控制台地址

### 步骤2: 找到 Qwen2.5-7B-Instruct 模型

- 在模型列表中找到该模型
- 点击 "API 调用" 或 "查看详情"
- 查看完整的调用示例

### 步骤3: 截图或复制关键信息

需要复制的信息：
1. ✅ 完整的 API URL（包含所有路径参数）
2. ✅ 正确的模型名称（用于 "model" 字段）
3. ✅ 请求头要求（是否需要额外的 header）
4. ✅ 请求体格式（是否与 OpenAI 格式相同）

### 步骤4: 更新配置文件

获得正确信息后，更新以下文件：

**1. .env 文件：**
```bash
SPARK_API_KEY=ak-ee3ce80a1c35e9058a6149c9420013b0
SPARK_API_URL=<从控制台复制的完整URL>
SPARK_MODEL=<从控制台确认的模型名称>
```

**2. configs/ext_llm/spark.yaml：**
```yaml
name: <模型名称>
path: none
n: 10
temperature: 0.7
top_p: 0.95
max_input_len: 4096
max_output_len: 713
call_method: api
base_url: <URL去掉/chat/completions后的部分>
api_key: ${oc.env:SPARK_API_KEY}
```

### 步骤5: 重新测试

```bash
python diagnose_api.py
```

## 常见的讯飞 API 格式

### 格式1: 标准 MaaS 格式（需要资源 ID）
```
URL: https://maas-api.cn-huabei-1.xf-yun.com/v2/resources/{resource_id}/chat/completions
Model: 从控制台获取
```

### 格式2: WebSocket API（不是 REST API）
如果控制台显示的是 WebSocket 连接，则不能直接用 OpenAI 格式调用，需要：
- 使用讯飞提供的 SDK
- 或者寻找 REST API 选项

## 替代方案

### 方案A: 使用讯飞官方 SDK

如果 MaaS 平台不提供 OpenAI 兼容的 REST API，可以：
1. 安装讯飞官方 SDK
2. 修改 `mllms/base_models.py` 创建 `Spark_Model` 类
3. 使用讯飞 SDK 而非 OpenAI 客户端

### 方案B: 使用其他 OpenAI 兼容服务

可以使用其他提供 OpenAI 兼容 API 的服务：
- **硅基流动 (SiliconFlow)**
- **通义千问 (Qwen) 官方 API**
- **DeepSeek API**
- **OpenRouter**

这些服务都提供标准 OpenAI 格式的 API，配置会更简单。

### 方案C: 本地部署 vLLM

如果有 GPU 资源，可以本地部署：
```bash
# 安装 vLLM
pip install vllm

# 部署 Qwen2.5-7B-Instruct
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8001 \
  --served-model-name Qwen2.5-7B-Instruct

# 然后使用本地 API
# base_url: http://localhost:8001/v1
```

## 下一步

请提供以下任一信息：
1. **讯飞 MaaS 控制台的 API 调用示例截图**
2. **完整的 API URL（包含所有路径参数）**
3. **API 文档的链接或文字**

或者告诉我：
- 你是否可以访问讯飞 MaaS 控制台？
- 控制台中提供的是什么类型的 API（REST / WebSocket / 其他）？
- 是否有 curl 或 Python 调用示例？

有了这些信息，我就可以帮你配置正确的 API 调用。
