#!/bin/bash
# 串行运行三个 SC 实验

echo "================================================================================"
echo "Starting Self-Consistency Experiments (Serial Execution)"
echo "================================================================================"
echo ""

# SC@maj8
echo ">> Experiment 1/3: SC@maj8"
python run_sc_verified.py 8 > sc_maj8_final.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ SC@maj8 completed"
else
    echo "✗ SC@maj8 failed"
fi
echo ""

# SC@maj16
echo ">> Experiment 2/3: SC@maj16"
python run_sc_verified.py 16 > sc_maj16_final.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ SC@maj16 completed"
else
    echo "✗ SC@maj16 failed"
fi
echo ""

# SC@maj32
echo ">> Experiment 3/3: SC@maj32"
python run_sc_verified.py 32 > sc_maj32_final.log 2>&1
if [ $? -eq 0 ]; then
    echo "✓ SC@maj32 completed"
else
    echo "✗ SC@maj32 failed"
fi
echo ""

echo "================================================================================"
echo "All SC experiments completed!"
echo "================================================================================"

# 显示结果
python check_sc_progress.py
