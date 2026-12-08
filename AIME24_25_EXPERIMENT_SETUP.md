# AIME24_25 并发实验配置总结

## 📋 实验配置

### 数据集
- **名称**: AIME24_25
- **位置**: `data/AIME24_25/aime24_25.jsonl`
- **题目数量**: 60题
  - AIME 2024: 30题 (ID 60-89)
  - AIME 2025: 30题 (ID 100-129)

### 实验版本

#### V5.2 (mctsv8_vpw_v5_2)
- **特性**: Quality-guided search enhancement
- **描述**: 2 normal + 1 diverse candidate, quality-weighted UCT
- **代码执行**: 启用 (types: A, B)
- **默认 Rollouts**: 2

#### V5.5 (mctsv8_vpw_v5_5)
- **特性**: v5.4 with adjusted parameters
- **调整**: 
  - verified_boost_multiplier: 1.02 (更保守，从1.08降低)
  - code_quality_threshold: 0.4 (更宽松，从0.6降低)
- **代码执行**: 启用 (types: A, B)
- **默认 Rollouts**: 2

### 模型配置
- **模型**: Qwen3-30B (xop3qwen30b)
- **并发度**: 4 (max_concurrency=4, max_workers=4)
- **温度**: 0.7
- **超时**: 90秒
- **重试**: 10次

## 🚀 执行方式

### 并发执行命令
```bash
bash scripts/run_aime24_25_concurrent.sh
```

### 执行流程
1. V5.2 实验在后台启动
2. 等待3秒避免竞争条件
3. V5.5 实验在后台启动
4. 两个实验并发运行
5. 询问是否等待完成（可选择在后台继续运行）

## 📊 输出位置

### 日志文件
- V5.2: `logs/aime24_25_v5_2_qwen30b.log`
- V5.5: `logs/aime24_25_v5_5_qwen30b.log`

### 结果目录（Hydra自动创建带时间戳的目录）
- V5.2: `outputs/<timestamp>/aime24_25_mctsv8_vpw_v5_2_qwen30b/`
- V5.5: `outputs/<timestamp>/aime24_25_mctsv8_vpw_v5_5_qwen30b/`

### 结果文件
- `results.jsonl`: 每题详细结果（问题、答案、预测、正确性等）
- `config.yaml`: 完整的实验配置
- `summary.json`: 总体统计（如果生成）
- `trees/`: 搜索树详细信息（如果保存）

## 🔍 监控命令

### 实时查看日志
```bash
# V5.2
tail -f logs/aime24_25_v5_2_qwen30b.log

# V5.5
tail -f logs/aime24_25_v5_5_qwen30b.log
```

### 检查进程状态
```bash
# 使用保存的PID
ps -p $(cat logs/aime24_25_v5_2.pid) $(cat logs/aime24_25_v5_5.pid)
```

### 停止实验
```bash
# 使用保存的PID文件
kill $(cat logs/aime24_25_v5_2.pid) $(cat logs/aime24_25_v5_5.pid)
```

## ⚙️ 创建的文件

1. **数据文件**
   - `data/AIME24_25/aime24_25.jsonl` (60题合并文件)

2. **配置文件**
   - `configs/data/aime24_25.yaml` (数据集配置)

3. **脚本文件**
   - `scripts/create_aime24_25_jsonl.py` (JSONL生成脚本)
   - `scripts/run_aime24_25_concurrent.sh` (并发执行脚本)

## 📝 预期行为

- **并发度**: 每个实验使用4个并发连接
- **总并发**: 两个实验同时运行，系统总并发为8
- **运行时间**: 取决于API响应速度，每题预计需要多次MCTS rollout
- **资源使用**: 主要是网络IO，CPU使用较低（API调用模式）

## ✅ 准备就绪

所有文件已创建，可以执行：
```bash
bash scripts/run_aime24_25_concurrent.sh
```
