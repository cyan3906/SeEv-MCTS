#!/usr/bin/env python3
"""
Test script for v5.5 incremental rollout feature
Tests with qwen30B: first r=1, then r=3 (should only run 2 more)
"""

import os
import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def create_test_question():
    """Create a simple math problem for testing"""
    return {
        "id": "test_incremental_rollout",
        "problem": "If a rectangle has a length of 8 cm and a width of 5 cm, what is its area in square centimeters?",
        "answer": "40",
        "level": "Level 1",
        "type": "Geometry"
    }

def save_test_data(data, filepath):
    """Save test data to JSON file"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump([data], f, ensure_ascii=False, indent=2)
    print(f"[OK] Test data saved to: {filepath}")
    return filepath

def run_inference(rollout, is_resume=False):
    """Run inference with specified rollout count"""
    test_data_path = Path("data/test_v5_5_incremental.json")
    output_base = Path("test_outputs/v5_5_incremental")

    # Prepare command
    cmd_parts = [
        "python", "inference.py",
        "data=math500",  # Use math500 config as base
        f"data.input_file={test_data_path}",
        "llm=deepseek_v3",  # Change to qwen30b if you have the config
        "prompt_method=mctsv8_vpw_v5_5_qwen30b",
        f"prompt_method.mcts_rollouts={rollout}",
        f"desc=test_v5_5_r{rollout}",
        f"hydra.run.dir={output_base}",
        "mode=generate",
    ]

    cmd = " ".join(cmd_parts)

    print("\n" + "="*80)
    if is_resume:
        print(f"[RESUME] Resuming from previous run - Target rollouts: {rollout}")
    else:
        print(f"[NEW] Initial run - Rollouts: {rollout}")
    print("="*80)
    print(f"Command: {cmd}\n")

    return cmd

def main():
    print("[TEST] Testing v5.5 Incremental Rollout Feature")
    print("="*80)

    # Step 1: Create test data
    test_question = create_test_question()
    test_data_path = save_test_data(test_question, "data/test_v5_5_incremental.json")

    # Step 2: First run with rollout=1
    print("\n[STEP 1] Initial run with rollout=1")
    cmd1 = run_inference(rollout=1, is_resume=False)
    print("[INFO] To run this test:")
    print(f"   {cmd1}")

    # Step 3: Second run with rollout=3 (should only do 2 more)
    print("\n[STEP 2] Resume with rollout=3 (should execute 2 more rollouts)")
    cmd2 = run_inference(rollout=3, is_resume=True)
    print("[INFO] After the first run completes, run:")
    print(f"   {cmd2}")

    print("\n" + "="*80)
    print("[EXPECTED] Expected Output:")
    print("   Run 1: Executes 1 rollout")
    print("   Run 2: Should show '[v5.5 Resume] Already completed: 1 rollouts, target: 3, executing: 2 more'")
    print("="*80)

    print("\n[NOTE] You need to:")
    print("   1. Have qwen30B API configured (or change llm= to your model)")
    print("   2. Register v5.5 method in utils/generate.py")
    print("   3. Save the MCTS pickle file after first run")

    # Check if v5.5 method is registered
    print("\n[CHECK] Checking method registration...")
    try:
        base_models_path = Path("mllms/base_models.py")
        if base_models_path.exists():
            with open(base_models_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'v5_5' in content or 'mcts_forward_vpw_v5_5' in content:
                    print("   [OK] v5.5 is registered in base_models.py")
                else:
                    print("   [WARN] v5.5 may not be registered yet")
        else:
            print("   [ERROR] mllms/base_models.py not found")
    except Exception as e:
        print(f"   [WARN] Could not check: {e}")

if __name__ == "__main__":
    main()
