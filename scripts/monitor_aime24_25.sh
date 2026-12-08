#!/bin/bash
# 监控 AIME24_25 实验进度

echo "======================================================================"
echo "📊 AIME24_25 实验进度监控"
echo "======================================================================"
echo ""

# 检查进程状态
echo "🔍 进程状态："
ps aux | grep -E "1798|1800" | grep python | head -2 || echo "  进程已结束"
echo ""

# 检查 V5.2 进度
echo "📈 V5.2 进度："
V52_DIR="newoutputs/desc=agent框架/data=aime24_25/llm=qwen30b/prompt_method=mctsv8_vpw_v5_2"
if [ -d "$V52_DIR/tree_results" ]; then
    echo "  已处理题目: $(ls $V52_DIR/tree_results/*.trace.jsonl 2>/dev/null | wc -l) / 60"
    echo "  最新文件:"
    ls -lth $V52_DIR/tree_results/*.jsonl 2>/dev/null | head -3 | awk '{print "    " $9 " (" $5 ")"}'
fi
echo ""

# 检查 V5.5 进度
echo "📈 V5.5 进度："
V55_DIR="newoutputs/desc=agent框架/data=aime24_25/llm=qwen30b/prompt_method=mctsv8_vpw_v5_5"
if [ -d "$V55_DIR/tree_results" ]; then
    echo "  已处理题目: $(ls $V55_DIR/tree_results/*.trace.jsonl 2>/dev/null | wc -l) / 60"
    echo "  最新文件:"
    ls -lth $V55_DIR/tree_results/*.jsonl 2>/dev/null | head -3 | awk '{print "    " $9 " (" $5 ")"}'
fi
echo ""

# 检查日志
echo "📝 最新日志（V5.2）:"
tail -3 logs/aime24_25_v5_2_qwen30b.log 2>/dev/null | sed 's/^/  /'
echo ""

echo "📝 最新日志（V5.5）:"
tail -3 logs/aime24_25_v5_5_qwen30b.log 2>/dev/null | sed 's/^/  /'
echo ""

echo "======================================================================"
echo "💡 提示："
echo "  - 实时监控: tail -f logs/aime24_25_v5_2_qwen30b.log"
echo "  - 停止实验: kill 1798 1800"
echo "  - 重新运行此脚本: bash scripts/monitor_aime24_25.sh"
echo "======================================================================"
