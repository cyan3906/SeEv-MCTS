# rStar + Qwen30B API 集成说明

## 概述

已成功将 rStar (ICLR 2025) 与 Qwen30B API 集成,实现了无需 GPU 和本地模型的运行方式。

## 修改内容

### 1. 新增文件
- `models/Qwen30B_API.py`: Qwen30B HTTP API 适配器,兼容 rStar 的 IO_System
- `scripts/run_gsm8k_qwen30b.sh`: Qwen30B 运行脚本
- `scripts/test_qwen30b.sh`: 完整测试脚本

### 2. 修改文件
- `models/IO_System.py`: 添加 `qwen30b` API 支持
- `common/arguments.py`: 
  - 添加 `qwen30b` 到允许的 API 列表
  - 对 API-only 模式跳过 GPU 检查
  - torch 导入改为可选(捕获所有异常,包括 OSError)
- `common/utils.py`: torch 和 numpy 导入改为可选
- `run_src/MCTS_for_reasoning.py`: wandb 导入改为可选
- `run_src/do_generate.py`: 添加 qwen30b API 加载分支

### 3. 核心改动
1. **去除 GPU 依赖**: API 模式下不再要求 GPU 和 torch
2. **环境变量加载**: Qwen30B_API 自动从 .env 读取配置
3. **并行请求**: 网关拒绝 `n>1`,因此用 ThreadPoolExecutor 并行发送多个请求
4. **stop token 限制**: 只取前 4 个 stop token (网关可能有限制)

## 使用方法

### 前置条件
```bash
# 已安装的依赖
pip install numpy openai requests fuzzywuzzy rapidfuzz python-Levenshtein colorama pyparsing sympy

# .env 中的配置(项目根目录)
QWEN30B_API_KEY=ak-xxx
QWEN30B_API_URL=https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions
QWEN30B_MODEL=xop3qwen30b
```

### 快速测试(单题)
```bash
cd prompt_methods/rStar
python run_src/do_generate.py \
    --dataset_name GSM8K \
    --test_json_filename test_all \
    --model_ckpt xop3qwen30b \
    --api qwen30b \
    --note test \
    --num_rollouts 2 \
    --start_idx 0 \
    --end_idx 1
```

### 完整运行(16 rollouts, 前 10 题)
```bash
cd prompt_methods/rStar
bash scripts/test_qwen30b.sh
```

### 标准运行(GSM8K 全集)
```bash
cd prompt_methods/rStar
bash scripts/run_gsm8k_qwen30b.sh
```

## 验证结果

### 测试输出(Question 0: Janet's ducks)
- **问题**: Janet 每天收 16 个蛋,吃 3 个,烤 4 个,剩余的以每个 $2 卖出,问每天赚多少?
- **正确答案**: 18
- **模型输出**: 所有 rollout 都正确推理并得出答案 18
- **API 调用**: 279 次 (2 rollouts)
- **耗时**: 61.23 秒

生成的推理示例:
```
Let's think step by step. Janet's ducks lay 16 eggs per day. 
She eats 3 eggs for breakfast and uses 4 eggs to bake muffins. 
So, the total number of eggs she uses is 3 + 4 = 7. 
The number of eggs remaining for sale is 16 - 7 = 9. 
She sells each egg for $2, so she makes 9 * 2 = 18 dollars per day. 
The answer is: 18.
```

### 输出文件位置
```
run_outputs/GSM8K/xop3qwen30b/<timestamp>---[note]/
├── answer_sheets/
│   ├── Question 0000 - Answer.json          # 主答案文件
│   ├── Question 0000 - Final Solutions.json  # 所有有效解(详细)
│   └── Question 0000 - Rollout Solutions.json # 每次 rollout 的解
├── args.json                                 # 运行参数
├── intermediate_result.txt                   # 中间统计
└── final_result.txt                          # 最终统计
```

## 评估

运行评估脚本:
```bash
python eval_src/do_eval.py \
    --dataset_name GSM8K \
    --exp_dir_path run_outputs/GSM8K/xop3qwen30b/<your_run_folder>
```

## API 成本估算

每题:
- 2 rollouts: ~279 calls, ~61s
- 16 rollouts (标准): 预计 ~2000-2500 calls, ~8-10 分钟

GSM8K 全集 (1319 题):
- 16 rollouts: 预计 260-330 万次调用, 7-10 天(单线程)
- 建议: 分批运行或增加 `--max_workers` 参数

## 已知问题

1. **主答案文件的 `model_answer` 字段为空**: 这是原始 rStar 代码的问题,完整答案在 `Final Solutions.json` 中
2. **token 计数为 0**: 未实现 token 统计(与原始 OpenAI API 路径一致)
3. **stop token 限制**: 只使用前 4 个,可能影响长文本截断

## 参数说明

关键参数:
- `--api qwen30b`: 使用 Qwen30B API
- `--model_ckpt xop3qwen30b`: 模型名称(需与 .env 中 QWEN30B_MODEL 匹配)
- `--num_rollouts 16`: MCTS rollout 次数(越大效果越好,但耗时和成本也越高)
- `--start_idx / --end_idx`: 题目范围(用于分批运行)
- `--temperature 0.8`: 采样温度(默认 0.8)
- `--max_tokens 1024`: 最大生成 token 数

## 技术细节

### MCTS 搜索流程
1. **Selection**: 选择最有潜力的节点
2. **Expansion**: 生成子节点(one-step thought / subquestion / rephrasing)
3. **Simulation**: 从子节点生成完整解答
4. **Backpropagation**: 更新节点价值

### API 调用类型
- Few-shot CoT 推理
- One-step thought 生成
- Subquestion 分解
- Subanswer 推理
- Rephrasing 改写

### 并发控制
- ThreadPoolExecutor: 最多 8 个并发线程(可在 Qwen30B_API.py 中调整 `max_threads`)
- 自动重试: 最多 5 次,指数退避

## 下一步

1. **运行完整评估**: 在更多题目上测试
2. **调优参数**: 尝试不同的 rollout 数、温度等
3. **对比实验**: 与其他方法(CoT, ToT 等)对比
4. **discriminator**: 运行 rStar discriminator 进行答案验证
5. **其他数据集**: 在 MATH, SVAMP 等数据集上测试

## 参考

- 论文: [Mutual Reasoning Makes Smaller LLMs Stronger Problem-Solvers](https://arxiv.org/abs/2408.06195)
- 代码: https://github.com/zhentingqi/rStar
- 录用: ICLR 2025
