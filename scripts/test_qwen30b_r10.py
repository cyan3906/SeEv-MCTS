"""Test script for mctsv8_vpw_v5_2_qwen30b with rollout=10

Usage:
    python scripts/test_qwen30b_r10.py --n 1
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from prompt_methods.mctsv8_vpw_v5_2_qwen30b import chartqa_mcts as qwen30b_entry

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1, help="Number of questions to test")
    parser.add_argument("--rollouts", type=int, default=10, help="Number of MCTS rollouts")
    parser.add_argument("--dataset", default="aime2026", choices=["aime2026", "math500_level5"])
    args = parser.parse_args()

    # Load configurations
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    pm_cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw_v5_2_qwen30b.yaml")

    print("=" * 60)
    print(f"Configuration Check - Qwen30B v5.2 with rollout={args.rollouts}")
    print("=" * 60)
    print(f"\nLLM Config:")
    print(f"  Model: {llm_cfg.get('model_id', 'N/A')}")
    print(f"  API Key: {'SET' if llm_cfg.get('api_key') else 'NOT SET'}")
    print(f"  Base URL: {llm_cfg.get('base_url', 'N/A')}")

    print(f"\nPrompt Method Config:")
    print(f"  Name: {pm_cfg.name}")
    print(f"  Current rollouts: {pm_cfg.mcts_rollouts}")
    print(f"  Will override to: {args.rollouts}")
    print(f"  Tree width: {pm_cfg.tree_width}")
    print(f"  Normal width: {pm_cfg.normal_tree_width}")
    print(f"  Reserve width: {pm_cfg.reserve_tree_width}")
    print(f"  Quality guided: {pm_cfg.quality_guided_search}")

    print(f"\nQuality-Guided Parameters:")
    print(f"  Exploration constant: {pm_cfg.exploration_constant}")
    print(f"  Gap high threshold: {pm_cfg.gap_high_threshold}")
    print(f"  Gap low threshold: {pm_cfg.gap_low_threshold}")
    print(f"  Quality alpha: {pm_cfg.quality_alpha}")
    print(f"  Use continuous weight: {pm_cfg.use_continuous_weight}")

    print(f"\n" + "=" * 60)
    print("Potential Issues Analysis:")
    print("=" * 60)

    issues = []

    # Check 1: v5.2 is optimized for rollout 2-6
    if args.rollouts > 6:
        issues.append(f"[WARNING] v5.2 is optimized for rollout=2-6, you're using {args.rollouts}")
        issues.append("          The quality-guided parameters may need tuning for higher rollouts")

    # Check 2: API key
    if not llm_cfg.get('api_key'):
        issues.append("[ERROR] API key not set in qwen30b.yaml")

    # Check 3: Model availability
    if 'model_id' not in llm_cfg:
        issues.append("[ERROR] model_id not specified in qwen30b.yaml")

    # Check 4: Base URL
    if not llm_cfg.get('base_url'):
        issues.append("[ERROR] base_url not set in qwen30b.yaml")

    # Check 5: Import check
    try:
        from mllms.deepseek_model import DeepSeek_Model
        print("[OK] DeepSeek_Model importable (can be used for Qwen30B)")
    except ImportError as e:
        issues.append(f"[ERROR] Cannot import DeepSeek_Model: {e}")

    # Check 6: Rollout implications
    if args.rollouts == 10:
        issues.append(f"[INFO] With rollout=10:")
        issues.append(f"       - Each question will have ~{pm_cfg.tree_width * args.rollouts} node expansions")
        issues.append(f"       - Tree depth up to {pm_cfg.decompose_question_num}")
        issues.append(f"       - Significantly more API calls than rollout=2")

    if issues:
        print("\nIssues Found:")
        for issue in issues:
            print(issue)
    else:
        print("\n[OK] No critical issues detected")

    print(f"\n" + "=" * 60)
    print("Entry Point Check:")
    print("=" * 60)
    print(f"Function: {qwen30b_entry.mcts_forward_vpw_v5_2.__name__}")
    print(f"Module: {qwen30b_entry.__name__}")
    print("[OK] Entry point is accessible")

    print(f"\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    print(f"To run a full experiment with rollout={args.rollouts}:")
    print(f"1. Ensure API credentials are set in configs/llm/qwen30b.yaml")
    print(f"2. Add qwen30b entry to run_vpw_v5_aime2026.py METHODS dict:")
    print(f'   "v5_2_qwen30b": (')
    print(f'       "mctsv8_vpw_v5_2_qwen30b",')
    print(f'       lambda *a, **k: qwen30b_entry.mcts_forward_vpw_v5_2(*a, **k),')
    print(f'       "vpw_v5_2_qwen30b"')
    print(f'   ),')
    print(f"3. Run: python scripts/run_vpw_v5_aime2026.py --method v5_2_qwen30b --rollouts {args.rollouts} --n {args.n}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
