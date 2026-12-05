#!/bin/bash
# Concurrent v5.4 test on MATH500 Level 5 wrong 60 problems
# Run both DeepSeek and Qwen30B in parallel

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR/.."

echo "========================================================================"
echo "Starting v5.4 concurrent test on 60 wrong problems"
echo "========================================================================"
echo ""
echo "Models: DeepSeek + Qwen30B"
echo "Rollouts: 6"
echo "Workers: 4 per model"
echo ""

# Start DeepSeek in background
echo "[DeepSeek] Starting..."
python scripts/run_v5_4_math500_wrong.py \
    --model deepseek \
    --rollouts 6 \
    --workers 4 \
    > logs/v5_4_deepseek.log 2>&1 &

DEEPSEEK_PID=$!
echo "[DeepSeek] Started with PID: $DEEPSEEK_PID"
echo "[DeepSeek] Log: logs/v5_4_deepseek.log"
echo ""

# Wait a bit to avoid race conditions
sleep 2

# Start Qwen30B in background
echo "[Qwen30B] Starting..."
python scripts/run_v5_4_math500_wrong.py \
    --model qwen30b \
    --rollouts 6 \
    --workers 4 \
    > logs/v5_4_qwen30b.log 2>&1 &

QWEN_PID=$!
echo "[Qwen30B] Started with PID: $QWEN_PID"
echo "[Qwen30B] Log: logs/v5_4_qwen30b.log"
echo ""

echo "========================================================================"
echo "Both models are running in the background"
echo "========================================================================"
echo ""
echo "Monitor progress:"
echo "  DeepSeek: tail -f logs/v5_4_deepseek.log"
echo "  Qwen30B:  tail -f logs/v5_4_qwen30b.log"
echo ""
echo "Check status:"
echo "  ps -p $DEEPSEEK_PID $QWEN_PID"
echo ""
echo "Stop both:"
echo "  kill $DEEPSEEK_PID $QWEN_PID"
echo ""

# Save PIDs to file for easy stopping
echo "$DEEPSEEK_PID" > logs/v5_4_deepseek.pid
echo "$QWEN_PID" > logs/v5_4_qwen30b.pid

echo "PIDs saved to logs/*.pid"
echo ""

# Optional: wait for both to complete
read -p "Wait for completion? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Waiting for both models to complete..."
    wait $DEEPSEEK_PID
    DEEPSEEK_EXIT=$?
    echo "[DeepSeek] Completed with exit code: $DEEPSEEK_EXIT"

    wait $QWEN_PID
    QWEN_EXIT=$?
    echo "[Qwen30B] Completed with exit code: $QWEN_EXIT"

    echo ""
    echo "========================================================================"
    echo "Both models completed!"
    echo "========================================================================"
    echo ""
    echo "Results:"
    echo "  DeepSeek: newoutputs/math500_level5_vpw_v5_4_wrong60_deepseek/"
    echo "  Qwen30B:  newoutputs/math500_level5_vpw_v5_4_wrong60_qwen30b/"
    echo ""
else
    echo "Running in background. Use 'ps -p $DEEPSEEK_PID $QWEN_PID' to check status."
fi
