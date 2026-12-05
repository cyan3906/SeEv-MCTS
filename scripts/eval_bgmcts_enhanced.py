"""
Enhanced BG-MCTS evaluation with:
1. Top-K voting (majority vote from top-K highest scoring paths)
2. Answer coverage (whether correct answer exists in search tree)
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
BGMCTS_ROOT = ROOT / "prompt_methods/bg-mcts"
sys.path.insert(0, str(BGMCTS_ROOT / "src"))
sys.path.insert(0, str(BGMCTS_ROOT / "treesearch/src"))
sys.path.insert(0, str(BGMCTS_ROOT / "experiments/math"))


def extract_answer_from_text(text):
    """Extract numerical answer from text."""
    if text is None:
        return None

    # Try \boxed{}
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        answer_text = boxed_match.group(1)
    else:
        # Try [VERIFY] correct
        verify_match = re.search(r'\[VERIFY\]\s*correct.*?answer.*?is.*?(\d+)', text, re.IGNORECASE)
        if verify_match:
            answer_text = verify_match.group(1)
        else:
            # Try "answer is N"
            answer_match = re.search(r'(?:the\s+)?(?:final\s+)?answer\s+is\s+(\d+)', text, re.IGNORECASE)
            if answer_match:
                answer_text = answer_match.group(1)
            else:
                # Last resort: find any integer at the end
                numbers = re.findall(r'\b\d+\b', text)
                answer_text = numbers[-1] if numbers else None

    if answer_text:
        answer_text = re.sub(r'[^\d-]', '', str(answer_text))
        try:
            return int(answer_text)
        except (ValueError, TypeError):
            return None
    return None


def load_checkpoint(checkpoint_path):
    """Load checkpoint file."""
    try:
        with open(checkpoint_path, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return None


def get_all_answer_nodes_with_scores(tree):
    """Get all answer nodes sorted by score (highest first)."""
    if tree is None:
        return []

    try:
        all_nodes = tree.get_nodes() if hasattr(tree, 'get_nodes') else []
    except Exception:
        return []

    # Collect valid nodes with their answers
    answer_nodes = []
    for n in all_nodes:
        try:
            is_root = n.is_root() if hasattr(n, 'is_root') else (n.parent is None)
            if is_root or not hasattr(n, 'state') or n.state is None:
                continue

            # Extract answer from node
            if hasattr(n.state, 'generation_result'):
                gen_result = n.state.generation_result
                if hasattr(gen_result, 'generation'):
                    text = gen_result.generation
                    answer = extract_answer_from_text(text)
                    if answer is not None:
                        score = getattr(n, 'score', 0)
                        answer_nodes.append({
                            'node': n,
                            'answer': answer,
                            'score': score,
                            'text': text[:200]
                        })
        except Exception:
            continue

    # Sort by score (highest first)
    answer_nodes.sort(key=lambda x: x['score'], reverse=True)
    return answer_nodes


def evaluate_with_voting(checkpoint_path, gold_answer, top_k_values=[1, 3, 5, 10]):
    """
    Evaluate using different strategies:
    1. Top-1 (original method)
    2. Top-K voting for K in [3, 5, 10]
    3. Check if gold answer exists in tree
    """
    checkpoint = load_checkpoint(checkpoint_path)
    if checkpoint is None:
        return None

    tree = checkpoint.tree if hasattr(checkpoint, 'tree') else checkpoint
    answer_nodes = get_all_answer_nodes_with_scores(tree)

    if not answer_nodes:
        return {
            'status': 'no_answers',
            'total_answer_nodes': 0,
            'gold_in_tree': False,
            'top_k_results': {k: None for k in top_k_values}
        }

    # Extract all answers for analysis
    all_answers = [node['answer'] for node in answer_nodes]

    # Check if gold answer exists in tree
    gold_in_tree = gold_answer in all_answers
    gold_rank = all_answers.index(gold_answer) + 1 if gold_in_tree else -1

    # Top-K voting results
    top_k_results = {}
    for k in top_k_values:
        if k > len(answer_nodes):
            top_k_results[k] = {
                'available': False,
                'predicted': None,
                'correct': False,
                'vote_counts': None
            }
        else:
            # Get top-k answers
            top_k_answers = [node['answer'] for node in answer_nodes[:k]]
            # Majority vote
            vote_counts = Counter(top_k_answers)
            predicted = vote_counts.most_common(1)[0][0]
            correct = (predicted == gold_answer)

            top_k_results[k] = {
                'available': True,
                'predicted': predicted,
                'correct': correct,
                'vote_counts': dict(vote_counts),
                'top_k_scores': [node['score'] for node in answer_nodes[:k]]
            }

    return {
        'status': 'ok',
        'total_answer_nodes': len(answer_nodes),
        'gold_in_tree': gold_in_tree,
        'gold_rank': gold_rank,
        'top_k_results': top_k_results,
        'all_unique_answers': list(set(all_answers)),
        'answer_distribution': dict(Counter(all_answers))
    }


def main():
    parser = argparse.ArgumentParser(description='Enhanced BG-MCTS evaluation with voting')
    parser.add_argument('--input', required=True, help='Input directory with BG-MCTS results')
    parser.add_argument('--data', default=str(ROOT / "data/AIME2026/aime2026.jsonl"),
                        help='Ground truth data file')
    parser.add_argument('--top-k', nargs='+', type=int, default=[1, 3, 5, 10],
                        help='Top-K values for voting')

    args = parser.parse_args()
    input_path = Path(args.input)

    # Load ground truth
    with open(args.data, 'r', encoding='utf-8') as f:
        problems = [json.loads(line) for line in f if line.strip()]

    gold_answers = {}
    for prob in problems:
        task_id = prob.get('id') or prob.get('task_id')
        answer = prob.get('answer') or prob.get('gold')
        gold_answers[task_id] = int(answer) if answer else None

    print("=" * 100)
    print("BG-MCTS Enhanced Evaluation: Top-K Voting & Answer Coverage Analysis")
    print("=" * 100)

    results = []
    top_k_values = args.top_k

    for task_id, gold in gold_answers.items():
        problem_dir = input_path / f"aime26_{task_id}"
        checkpoint_latest = problem_dir / "checkpoints/checkpoint_latest.pkl"

        if not checkpoint_latest.exists():
            print(f"Task {task_id}: Checkpoint not found")
            continue

        eval_result = evaluate_with_voting(checkpoint_latest, gold, top_k_values)

        if eval_result is None or eval_result['status'] != 'ok':
            print(f"Task {task_id}: No valid answers")
            result_entry = {
                'task_id': task_id,
                'gold': gold,
                'status': 'error'
            }
            if eval_result:
                result_entry.update(eval_result)
            results.append(result_entry)
            continue

        # Print summary for this task
        top1_correct = eval_result['top_k_results'][1]['correct']
        status_symbol = "OK" if top1_correct else "X"

        print(f"Task {task_id:2d} [{status_symbol}]:")
        print(f"  Gold: {gold}, In tree: {eval_result['gold_in_tree']}", end="")
        if eval_result['gold_in_tree']:
            print(f" (rank #{eval_result['gold_rank']})")
        else:
            print()

        print(f"  Total answer nodes: {eval_result['total_answer_nodes']}")
        print(f"  Top-K predictions:")
        for k in top_k_values:
            if eval_result['top_k_results'][k]['available']:
                pred = eval_result['top_k_results'][k]['predicted']
                correct = eval_result['top_k_results'][k]['correct']
                symbol = "✓" if correct else "✗"
                print(f"    K={k:2d}: {pred:4d} {'[OK]' if correct else '[X]'}")
        print()

        results.append({
            'task_id': task_id,
            'gold': gold,
            'status': 'ok',
            **eval_result
        })

    # Aggregate statistics
    valid_results = [r for r in results if r['status'] == 'ok']
    total = len(valid_results)

    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS")
    print("=" * 100)

    # Top-K accuracy
    print(f"\n## Top-K Voting Accuracy (n={total}):")
    for k in top_k_values:
        correct_count = sum(1 for r in valid_results
                           if r['top_k_results'][k]['available']
                           and r['top_k_results'][k]['correct'])
        accuracy = correct_count / total if total > 0 else 0
        print(f"  Top-{k:2d}: {correct_count:2d}/{total} = {accuracy*100:5.1f}%")

    # Answer coverage
    gold_in_tree_count = sum(1 for r in valid_results if r['gold_in_tree'])
    coverage_rate = gold_in_tree_count / total if total > 0 else 0
    print(f"\n## Answer Coverage:")
    print(f"  Gold answer exists in tree: {gold_in_tree_count}/{total} = {coverage_rate*100:.1f}%")
    print(f"  Gold NOT in tree: {total - gold_in_tree_count}/{total}")

    # Analysis: when gold is in tree but not selected as top-1
    missed_opportunities = [r for r in valid_results
                           if r['gold_in_tree']
                           and not r['top_k_results'][1]['correct']]
    if missed_opportunities:
        print(f"\n## Missed Opportunities (gold in tree but not top-1): {len(missed_opportunities)} cases")
        for r in missed_opportunities[:5]:  # Show first 5
            print(f"  Task {r['task_id']}: Gold at rank #{r['gold_rank']}, " +
                  f"Top-1 predicted {r['top_k_results'][1]['predicted']}")

    # Save detailed results
    output_file = input_path / "evaluation_enhanced.json"
    summary = {
        'total_tasks': total,
        'top_k_accuracy': {
            k: sum(1 for r in valid_results
                  if r['top_k_results'][k]['available']
                  and r['top_k_results'][k]['correct'])
            for k in top_k_values
        },
        'answer_coverage': {
            'gold_in_tree': gold_in_tree_count,
            'coverage_rate': coverage_rate
        },
        'missed_opportunities': len(missed_opportunities),
        'results': results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n\nDetailed results saved to: {output_file}")


if __name__ == "__main__":
    main()
