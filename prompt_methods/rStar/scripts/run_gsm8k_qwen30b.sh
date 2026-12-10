#!/bin/bash
# Run rStar generator with Qwen30B API (from .env)

cd "$(dirname "$0")/.." || exit

python run_src/do_generate.py \
    --dataset_name GSM8K \
    --test_json_filename test_all \
    --model_ckpt xop3qwen30b \
    --api qwen30b \
    --note qwen30b_test \
    --num_rollouts 16 \
    --start_idx 0 \
    --end_idx 2
