"""Test v5.7 on a single AIME2026 question to verify the enhanced code execution.

Usage:
    python test_v5_7.py

This will run question 1 from AIME2026 and show detailed code execution results.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from mllms.deepseek_model import DeepSeek_Model
from prompt_methods.mctsv8.chartqa_mcts import mcts_forward_v8

def load_question(question_id=1):
    """Load a single question from AIME2026 dataset."""
    data_path = ROOT / "data" / "AIME2026" / "aime2026.jsonl"
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            if record['id'] == question_id:
                return {
                    'id': record['id'],
                    'problem': record['problem'],
                    'gold': str(record['answer'])
                }
    raise ValueError(f"Question {question_id} not found")

def main():
    print("=" * 80)
    print("Testing v5.7 Enhanced Code Execution")
    print("=" * 80)

    # Load configuration
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "deepseek.yaml")
    llm_cfg.max_concurrency = 8
    llm_cfg.timeout = 30
    llm_cfg.retries = 4

    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw_v5_7.yaml")
    pm_cfg.mcts_rollouts = 6  # Use default value for proper testing

    cfg = OmegaConf.create({
        "llm": llm_cfg,
        "prompt_method": pm_cfg,
        "reward_method": "self_consistency"
    })

    print(f"\nConfiguration:")
    print(f"  - Prompt method: mctsv8_vpw_v5_7")
    print(f"  - Code exec max retries: {pm_cfg.code_exec_max_retries}")
    print(f"  - Verified boost multiplier: {pm_cfg.verified_boost_multiplier}")
    print(f"  - MCTS rollouts: {pm_cfg.mcts_rollouts}")

    # Load question
    question = load_question(1)
    print(f"\nTesting with Question {question['id']}:")
    print(f"Problem: {question['problem'][:200]}...")
    print(f"Gold answer: {question['gold']}")

    # Initialize model
    model = DeepSeek_Model(cfg.llm, cfg)

    print("\n" + "=" * 80)
    print("Running MCTS search...")
    print("=" * 80)

    # Run the search
    try:
        result = mcts_forward_v8(
            question['problem'],
            None,  # image_url
            False,  # is_kv_cache
            None,  # embedding_model
            model,
            cfg,
            embedding_model=None
        )

        print("\n" + "=" * 80)
        print("Results")
        print("=" * 80)

        predicted = result.get('response')
        print(f"Predicted answer: {predicted}")
        print(f"Gold answer: {question['gold']}")

        # Show answer extraction status
        print(f"Answer extraction status: {result.get('answer_extract_status')}")

        # Show terminal answers
        voted = result.get('memory', {}).get('max_vote_terminal', {})
        print(f"\nTerminal answers ({voted.get('valid_vote_count', 0)} valid votes):")
        for i, ans in enumerate(voted.get('sub_answers', [])[:5], 1):
            print(f"  {i}. {ans[:100]}...")

        # Try to extract last integer from result
        import re
        pred_nums = re.findall(r'-?\d+', str(predicted).replace(',', ''))
        pred_int = int(pred_nums[-1]) if pred_nums else None
        gold_int = int(question['gold'])

        correct = pred_int == gold_int
        print(f"\nCorrect: {correct}")
        if not correct:
            print(f"  Predicted: {pred_int}")
            print(f"  Expected: {gold_int}")

        # Show token usage
        usage = model.usage_snapshot()
        print(f"\nToken usage:")
        print(f"  Generation: {usage['by_kind']['generation']['prompt_tokens']} prompt + "
              f"{usage['by_kind']['generation']['completion_tokens']} completion")
        print(f"  Reward: {usage['by_kind']['reward']['prompt_tokens']} prompt + "
              f"{usage['by_kind']['reward']['completion_tokens']} completion")
        print(f"  Total requests: {usage['requests']}")

        return correct

    except Exception as e:
        print(f"\nError during search: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
