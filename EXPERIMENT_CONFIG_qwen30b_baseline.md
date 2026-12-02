# Baseline 实验配置

## 实验参数

```
方法:      mctsv8_vpw_v5_2
模型:      Qwen3-30B (xop3qwen30b)
温度:      0.7
Rollouts:  10
数据集:    AIME 2026 (30题)
输出名称:  aime2026_vpw_v5_2_r10_qwen30b
```

## Hydra 命令

```bash
python inference.py \
    data=aime2026 \
    prompt_method=mctsv8_vpw_v5_2 \
    llm=qwen30b \
    llm.temperature=0.7 \
    prompt_method.mcts_rollouts=10 \
    mode=generate
```

## 配置文件

已创建：`configs/llm/qwen30b.yaml`

```yaml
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
```

## .env 配置

确认 .env 中有：
```
QWEN30B_API_KEY=ak-ee3ce80a1c35e9058a6149c9420013b0
QWEN30B_API_URL=https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions
QWEN30B_MODEL=xop3qwen30b
```

## 预期结果

- **运行时间**: 10-15 小时
- **输出位置**: newoutputs/ 下（Hydra 自动生成路径）
- **关键文件**: 
  - summary.json
  - results.jsonl
  - trees/ (rollout 数据)

## 完成后检查

1. 准确率（目标：建立 baseline）
2. 每次 rollout 是否保存到 trees/
3. 为下一步 Power Sampling (T=0.35) 做准备
