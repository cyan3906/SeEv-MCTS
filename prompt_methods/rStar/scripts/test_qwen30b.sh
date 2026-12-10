#!/bin/bash
# rStar with Qwen30B API - Full Test Script
# Tests rStar on GSM8K dataset using Qwen30B from .env

set -e

cd "$(dirname "$0")/.." || exit

echo "=========================================="
echo "rStar + Qwen30B API Integration Test"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Dataset: GSM8K"
echo "  Model: xop3qwen30b (from .env)"
echo "  API: qwen30b"
echo "  Questions: 0-10 (first 10 questions)"
echo "  Rollouts: 16 (default)"
echo ""

python run_src/do_generate.py \
    --dataset_name GSM8K \
    --test_json_filename test_all \
    --model_ckpt xop3qwen30b \
    --api qwen30b \
    --note qwen30b_full_test \
    --num_rollouts 16 \
    --start_idx 0 \
    --end_idx 10 \
    --verbose

echo ""
echo "=========================================="
echo "Test completed! Check run_outputs/GSM8K/xop3qwen30b/ for results"
echo "=========================================="
