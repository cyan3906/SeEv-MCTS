#!/bin/bash
# Run 5 shards in parallel, 6 questions each (questions 0-29)

set -e
cd "$(dirname "$0")/.."

OUTDIR="D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/aime2026_rstar_qwen30b_r8"
LOGDIR="../../logs"
CONCURRENCY=6

mkdir -p "$LOGDIR"
mkdir -p "$OUTDIR"

# 5 shards: [0,6), [6,12), [12,18), [18,24), [24,30)
for shard in 0 1 2 3 4; do
    start=$((shard * 6))
    end=$((start + 6))

    echo "Starting shard $shard: questions $start to $((end-1))"

    QWEN30B_MAX_CONCURRENCY=$CONCURRENCY PYTHONUNBUFFERED=1 python run_src/do_generate.py \
        --dataset_name MATH \
        --test_json_filename aime2026 \
        --model_ckpt xop3qwen30b \
        --api qwen30b \
        --temperature 0.7 \
        --num_rollouts 8 \
        --save_tree \
        --start_idx $start \
        --end_idx $end \
        --output_dir "$OUTDIR" \
        > "$LOGDIR/aime2026_rstar_qwen30b_r8_shard${shard}.log" 2>&1 &
done

echo "All 5 shards started in background"
echo "Logs: $LOGDIR/aime2026_rstar_qwen30b_r8_shard*.log"
echo "Output: $OUTDIR"
echo ""
echo "To monitor progress:"
echo "  tail -f $LOGDIR/aime2026_rstar_qwen30b_r8_shard*.log"
echo ""
echo "To wait for all shards:"
echo "  wait"
