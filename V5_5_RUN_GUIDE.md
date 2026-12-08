# V5.5 MATH500 Level 5 实验运行说明

## 📋 实验配置

### 基本信息
- **方法**: V5.5 (mctsv8_vpw_v5_5_qwen30b)
- **模型**: qwen30b (xop3qwen30b)
- **数据集**: MATH500 Level 5 (134个问题)
- **Rollout**: 6
- **并发数**: 16个问题同时执行
- **输出目录**: `newoutputs/math500_level5_vpw_v5_5_qwen30b_r6/`

### V5.5 特性
相比v5.4的改进：
- **验证加成系数**: 1.02x (从1.08x降低，更保守)
- **代码质量阈值**: 0.4 (从0.6降低，更宽松)
- **支持增量rollout**: 可以先运行r=6，之后续跑到r=8

## 🚀 运行方式

### 方式1：使用批处理脚本（推荐）

```bash
# Windows
run_v5_5_qwen30b_r6.bat

# 或者双击该文件
```

### 方式2：直接运行Python脚本

```bash
python scripts/run_v5_5_math500_level5.py \
  --model qwen30b \
  --rollouts 6 \
  --workers 16 \
  --max-concurrency 16 \
  --max-rps 100 \
  --timeout 90 \
  --retries 10
```

### 方式3：自定义参数

```bash
python scripts/run_v5_5_math500_level5.py \
  --model qwen30b \
  --rollouts 6 \
  --workers 16 \
  --out "D:\custom_output_path" \
  --data "D:\custom_data.json"
```

## 📂 输出结构

运行完成后，输出目录包含：

```
newoutputs/math500_level5_vpw_v5_5_qwen30b_r6/
├── config.json              # 完整配置信息
├── results.jsonl            # 每个问题的详细结果（逐行JSON）
├── summary.json             # 总结统计（准确率、token使用等）
└── trees/                   # MCTS树结构
    ├── <id>.pkl             # 每个问题的根节点pickle文件（用于续跑）
    ├── <id>mcts.pkl         # MCTS对象pickle文件
    └── <id>.tree.json       # 树结构的JSON表示
```

### 输出文件说明

#### config.json
包含完整的实验配置：
- 方法名称和版本
- 模型参数
- 数据集信息
- Prompt方法参数

#### results.jsonl
每行一个JSON对象，包含：
- `id`: 问题ID
- `question`: 问题描述
- `gold`: 标准答案
- `pred`: 模型预测答案
- `correct`: 是否正确
- `seconds`: 耗时
- `prompt_tokens`: 输入token数
- `completion_tokens`: 输出token数
- `error`: 错误信息（如果有）

#### summary.json
总结统计：
```json
{
  "method": "mctsv8_vpw_v5_5_qwen30b",
  "model": "qwen30b",
  "dataset": "math500_level5",
  "rollouts": 6,
  "questions": 134,
  "correct": XX,
  "accuracy": 0.XXX,
  "wall_seconds_this_run": XXXX,
  "prompt_tokens": XXXXXX,
  "completion_tokens": XXXXX
}
```

## 🔄 续跑功能

### 场景1：中断后继续
如果运行中断，再次执行相同命令会自动跳过已完成的问题：

```bash
python scripts/run_v5_5_math500_level5.py --model qwen30b --rollouts 6 --workers 16
```

脚本会：
1. 读取已有的 `results.jsonl`
2. 跳过已成功完成的问题
3. 只处理剩余问题

### 场景2：增加rollout数量
先运行r=6，之后续跑到r=8：

**第一步：运行r=6**
```bash
python scripts/run_v5_5_math500_level5.py --model qwen30b --rollouts 6 --workers 16
```

**第二步：续跑到r=8**
```bash
python scripts/run_v5_5_math500_level5.py --model qwen30b --rollouts 8 --workers 16 \
  --out "newoutputs/math500_level5_vpw_v5_5_qwen30b_r6"
```

V5.5会：
1. 检测到pickle文件中已完成6次rollout
2. 只执行剩余的2次rollout
3. 输出提示：`[v5.5 Resume] Already completed: 6 rollouts, target: 8, executing: 2 more`

## ⚙️ 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | (必需) | 模型选择：qwen30b 或 deepseek |
| `--rollouts` | 6 | MCTS rollout次数 |
| `--workers` | 16 | 并发执行的问题数量 |
| `--max-concurrency` | 16 | API最大并发请求数 |
| `--max-rps` | 100 | 最大每秒请求数 |
| `--timeout` | 90 | 单个请求超时时间（秒）|
| `--retries` | 10 | 失败重试次数 |
| `--data` | data/math500_level5.json | 数据集路径 |
| `--out` | newoutputs/... | 输出目录 |
| `--skip-wrong60` | False | 跳过wrong60已解决的问题 |

## 🔍 监控进度

### 实时查看日志
脚本会在控制台输出：
```
[OK] 1: pred=42, gold=42, 45.2s
[X] 2: pred=100, gold=50, 38.1s
[ERROR] 3: pred=None, gold=25, 120.5s
Progress: 3/134 completed
```

### 查看中间结果
```bash
# Windows PowerShell
Get-Content newoutputs/math500_level5_vpw_v5_5_qwen30b_r6/results.jsonl -Tail 10

# Git Bash / Linux
tail -f newoutputs/math500_level5_vpw_v5_5_qwen30b_r6/results.jsonl
```

### 统计当前完成数
```bash
# 统计已完成的问题数
python -c "import json; lines = open('newoutputs/math500_level5_vpw_v5_5_qwen30b_r6/results.jsonl').readlines(); print(f'Completed: {len(lines)}/134')"
```

## 🛠️ 故障排查

### 问题1：导入错误
```
ImportError: cannot import name 'mcts_forward_vpw_v5_5'
```
**解决**: 确认 `prompt_methods/mctsv8_vpw_v5_5/chartqa_mcts.py` 存在且包含该函数

### 问题2：配置文件不存在
```
FileNotFoundError: configs/prompt_method/mctsv8_vpw_v5_5_qwen30b.yaml
```
**解决**: 确认配置文件存在，路径正确

### 问题3：API超时
```
TimeoutError: Request timeout after 90s
```
**解决**: 
- 增加 `--timeout` 参数值
- 减少 `--workers` 避免过载
- 检查网络连接

### 问题4：内存不足
```
MemoryError: Cannot allocate memory
```
**解决**: 减少 `--workers` 参数值

## 📊 预估运行时间

根据v5.4的经验：
- **单个问题平均耗时**: 30-60秒 (rollout=6)
- **16并发预估总时间**: 
  - 理想情况: (134 / 16) × 45s ≈ 6.3分钟
  - 实际情况: 10-15分钟 (考虑API延迟、重试等)

## 📝 注意事项

1. **API配额**: 确保qwen30b API有足够的配额
2. **网络稳定**: 长时间运行需要稳定的网络连接
3. **中断恢复**: 可以随时Ctrl+C中断，再次运行会自动续跑
4. **结果备份**: 重要实验建议备份整个输出目录
5. **并发控制**: 如果API频繁超时，降低 `--workers` 和 `--max-concurrency`

## 🎯 实验目标

1. ✅ 验证v5.5方法在MATH500 Level 5的性能
2. ✅ 对比v5.4的结果（参考目录：`newoutputs/math500_level5_vpw_v5_4_qwen30b`）
3. ✅ 收集完整的MCTS树结构用于分析
4. ✅ 测试续跑功能（可选：先r=6，后r=8）

## 📧 联系与支持

遇到问题请检查：
1. 配置文件是否正确
2. API密钥和URL是否有效
3. 数据集文件是否存在
4. Python环境和依赖是否完整

---

**创建时间**: 2024-12-05  
**版本**: v5.5  
**脚本**: run_v5_5_math500_level5.py  
