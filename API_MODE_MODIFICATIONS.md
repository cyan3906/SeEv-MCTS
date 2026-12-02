# 为支持 API 模式所做的修改总结

## 修改的文件

### 1. inference.py
- 注释掉 `import torch`（API 模式不需要）
- 注释掉 `from sentence_transformers import SentenceTransformer`

### 2. mllms/base_models.py
- 添加可选导入（try-except）：vllm, transformers, PIL, sentence_transformers
- 注释掉重复的导入（第 91-96 行）
- 导入 `Qwen30B_Model`
- 在 `model_name_map` 中添加 `"qwen30b": Qwen30B_Model`

### 3. mllms/qwen30b_model.py（新建）
- 完整复制 DeepSeek_Model 的 API 实现
- 修改环境变量前缀为 QWEN30B_*
- 纯 API 模式，无需 torch

### 4. utils/extract_answer.py
- 将 MathVista 导入改为 lazy import（函数内导入）

### 5. configs/llm/qwen30b.yaml（已存在）
- API 配置：call_method: api
- 连接到飞书 MaaS 网关

## 未解决的问题

代码库期望这些数据集目录存在：
- data/MathVista/
- data/CharXiv/
- data/MATH-V/

即使只测试 AIME（不需要这些数据集），模块级导入也会失败。

## 实验配置（已准备好）

```bash
python inference.py \
    data=aime2026 \
    prompt_method=mctsv8_vpw_v5_2 \
    llm=qwen30b \
    llm.temperature=0.7 \
    prompt_method.mcts_rollouts=10 \
    mode=generate
```

使用环境：`.project/Scripts/python.exe`（和 DeepSeek 一样）

## 建议

用你平时的方式运行实验。你之前成功运行过 v5_2_r6, v5_3, litesearch 等，说明你知道正确的方法。

所有配置都准备好了，只需要：
1. 激活正确的环境
2. 运行上面的命令
3. 或者用你习惯的方式
