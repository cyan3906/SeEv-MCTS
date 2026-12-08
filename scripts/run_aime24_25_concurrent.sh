#!/bin/bash
# Concurrent test: V5.2 and V5.5 on AIME24_25 dataset with Qwen30B
# Both experiments run in parallel with concurrency=4

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR/.."

echo "========================================================================"
echo "🚀 AIME24_25 并发实验：V5.2 vs V5.5"
echo "========================================================================"
echo ""
echo "配置："
echo "  数据集:    AIME24_25 (60题: aime24_60-89 + aime25_0-29)"
echo "  模型:      Qwen30B"
echo "  版本:      V5.2 + V5.5"
echo "  并发度:    4 (每个实验)"
echo "  Rollouts:  6"
echo ""
echo "========================================================================"
echo ""

# Create logs directory
mkdir -p logs

# Start V5.2 in background
echo "[V5.2] 启动中..."
python inference.py \
    data=aime24_25 \
    prompt_method=mctsv8_vpw_v5_2 \
    llm=qwen30b \
    llm.max_concurrency=4 \
    llm.max_workers=4 \
    prompt_method.mcts_rollouts=6 \
    mode=generate \
    > logs/aime24_25_v5_2_qwen30b.log 2>&1 &

V52_PID=$!
echo "[V5.2] 已启动 PID: $V52_PID"
echo "[V5.2] 日志: logs/aime24_25_v5_2_qwen30b.log"
echo ""

# Wait a bit to avoid race conditions
sleep 3

# Start V5.5 in background
echo "[V5.5] 启动中..."
python inference.py \
    data=aime24_25 \
    prompt_method=mctsv8_vpw_v5_5 \
    llm=qwen30b \
    llm.max_concurrency=4 \
    llm.max_workers=4 \
    prompt_method.mcts_rollouts=6 \
    mode=generate \
    > logs/aime24_25_v5_5_qwen30b.log 2>&1 &

V55_PID=$!
echo "[V5.5] 已启动 PID: $V55_PID"
echo "[V5.5] 日志: logs/aime24_25_v5_5_qwen30b.log"
echo ""

echo "========================================================================"
echo "✅ 两个实验已在后台运行"
echo "========================================================================"
echo ""
echo "📊 监控进度："
echo "  V5.2: tail -f logs/aime24_25_v5_2_qwen30b.log"
echo "  V5.5: tail -f logs/aime24_25_v5_5_qwen30b.log"
echo ""
echo "🔍 检查状态："
echo "  ps -p $V52_PID $V55_PID"
echo ""
echo "🛑 停止实验："
echo "  kill $V52_PID $V55_PID"
echo ""

# Save PIDs to file for easy stopping
echo "$V52_PID" > logs/aime24_25_v5_2.pid
echo "$V55_PID" > logs/aime24_25_v5_5.pid

echo "💾 PIDs 已保存到 logs/aime24_25_v5_*.pid"
echo ""

# Optional: wait for both to complete
read -p "是否等待两个实验完成？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "⏳ 等待两个实验完成..."
    echo ""

    wait $V52_PID
    V52_EXIT=$?
    echo "[V5.2] 完成，退出码: $V52_EXIT"

    wait $V55_PID
    V55_EXIT=$?
    echo "[V5.5] 完成，退出码: $V55_EXIT"

    echo ""
    echo "========================================================================"
    echo "🎉 两个实验已完成！"
    echo "========================================================================"
    echo ""
    echo "📁 结果位置："
    echo "  V5.2: outputs/<timestamp>/aime24_25_mctsv8_vpw_v5_2_qwen30b/"
    echo "  V5.5: outputs/<timestamp>/aime24_25_mctsv8_vpw_v5_5_qwen30b/"
    echo ""
    echo "📊 查看结果："
    echo "  - results.jsonl: 每题详细结果"
    echo "  - summary.json: 总体统计（如果生成）"
    echo "  - config.yaml: 实验配置"
    echo ""
else
    echo "后台运行中。使用 'ps -p $V52_PID $V55_PID' 检查状态。"
    echo ""
    echo "停止命令："
    echo "  kill $V52_PID $V55_PID"
    echo ""
    echo "或使用保存的 PID 文件："
    echo "  kill \$(cat logs/aime24_25_v5_2.pid) \$(cat logs/aime24_25_v5_5.pid)"
fi
