#!/bin/bash
# 等待 SC@maj16 完成后自动启动 SC@maj32

echo "Waiting for SC@maj16 to complete..."

while true; do
    if [ -f "newoutputs/aime2026_sc_maj16_qwen30b_concurrent6/summary.json" ]; then
        echo "SC@maj16 completed!"
        echo "Starting SC@maj32..."
        python run_sc_verified.py 32 > sc_maj32_run.log 2>&1
        echo "SC@maj32 completed!"
        break
    fi
    sleep 30
done

echo "All SC experiments finished!"
python check_sc_progress.py
