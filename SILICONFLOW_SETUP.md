# 硅基流动 API 注册和测试指南

## 步骤 1: 获取 API Key

### 访问硅基流动官网
https://siliconflow.cn

### 注册账号
1. 点击右上角"登录/注册"
2. 使用手机号或邮箱注册
3. 完成验证

### 获取 API Key
1. 登录后进入控制台
2. 点击左侧 "API 密钥"
3. 点击 "创建新密钥"
4. 复制生成的 API key（格式类似：sk-xxxxxxxxxxxxxx）

### 免费额度
- 新用户有免费额度
- Qwen2.5-7B-Instruct 可免费使用

## 步骤 2: 配置 API Key

将获取的 API key 填入下面的配置文件中。

## 步骤 3: 运行测试

```bash
cd D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev
python test_siliconflow.py
```

## 硅基流动支持的模型

- Qwen/Qwen2.5-7B-Instruct
- Qwen/Qwen2.5-14B-Instruct
- Qwen/Qwen2-VL-7B-Instruct
- deepseek-ai/DeepSeek-V2.5
- 更多模型查看：https://docs.siliconflow.cn/models

## API 文档

https://docs.siliconflow.cn/api-reference
