"""
Evaluate BG-MCTS results by loading checkpoints and extracting answers.
According to BG-MCTS logic: select the path with highest score as final answer.

Usage:
    python scripts/eval_bgmcts_results.py --input DIR --data PATH
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Add paths for unpickling - following BG-MCTS setup in run_vllm.py
BGMCTS_ROOT = ROOT / "prompt_methods/bg-mcts"
sys.path.insert(0, str(BGMCTS_ROOT / "src"))
sys.path.insert(0, str(BGMCTS_ROOT / "treesearch/src"))
sys.path.insert(0, str(BGMCTS_ROOT / "experiments/math"))


def extract_answer_from_text(text):
    """Extract numerical answer from text. Looks for \\boxed{}, [VERIFY], or final number."""
    if text is None:
        return None

    # Try to find \boxed{...}
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        answer_text = boxed_match.group(1)
    else:
        # Try to find [VERIFY] correct with answer
        verify_match = re.search(r'\[VERIFY\]\s*correct.*?answer.*?is.*?(\d+)', text, re.IGNORECASE)
        if verify_match:
            answer_text = verify_match.group(1)
        else:
            # Try to find "The answer is N" or "final answer is N"
            answer_match = re.search(r'(?:the\s+)?(?:final\s+)?answer\s+is\s+(\d+)', text, re.IGNORECASE)
            if answer_match:
                answer_text = answer_match.group(1)
            else:
                # Last resort: find any integer at the end
                numbers = re.findall(r'\b\d+\b', text)
                answer_text = numbers[-1] if numbers else None

    if answer_text:
        # Clean up and convert to int
        answer_text = re.sub(r'[^\d-]', '', str(answer_text))
        try:
            return int(answer_text)
        except (ValueError, TypeError):
            return None
    return None


def load_checkpoint(checkpoint_path):
    """Load checkpoint file and return tree structure."""
    try:
        with open(checkpoint_path, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return None


def get_best_answer_node(tree, debug=False):
    """
    Get the node with highest score from the tree.
    According to BG-MCTS logic: select the path with highest score.
    """
    if tree is None:
        return None, "tree is None"

    # Get all non-root nodes
    try:
        all_nodes = tree.get_nodes() if hasattr(tree, 'get_nodes') else []
    except Exception as e:
        return None, f"Could not get nodes from tree: {e}"

    if debug:
        print(f"  Total nodes in tree: {len(all_nodes)}")

    # Filter out root nodes and nodes without state
    valid_nodes = []
    for n in all_nodes:
        try:
            # Check if it's not a root and has a state
            is_root = n.is_root() if hasattr(n, 'is_root') else (n.parent is None)
            has_state = hasattr(n, 'state') and n.state is not None
            if not is_root and has_state:
                valid_nodes.append(n)
        except Exception:
            continue

    if debug:
        print(f"  Valid non-root nodes with state: {len(valid_nodes)}")
        if valid_nodes and len(valid_nodes) > 0:
            sample = valid_nodes[0]
            print(f"  Sample node state type: {type(sample.state)}")
            print(f"  Sample node score: {getattr(sample, 'score', 'N/A')}")
            if hasattr(sample.state, 'generation_result'):
                gen_result = sample.state.generation_result
                print(f"  Has generation_result: True")
                if hasattr(gen_result, 'generation'):
                    print(f"  Generation text (first 200 chars): {str(gen_result.generation)[:200]}")

    if not valid_nodes:
        return None, f"no valid nodes (total nodes: {len(all_nodes)})"

    # Find node with highest score
    best_node = max(valid_nodes, key=lambda n: getattr(n, 'score', 0))
    return best_node, None


def extract_answer_from_checkpoint(problem_dir, debug=False):
    """Extract answer from BG-MCTS checkpoint in a problem directory."""
    checkpoint_dir = problem_dir / "checkpoints"

    if not checkpoint_dir.exists():
        return None, "checkpoint directory not found"

    # Try to load checkpoint_latest.pkl first
    checkpoint_latest = checkpoint_dir / "checkpoint_latest.pkl"
    if checkpoint_latest.exists():
        checkpoint = load_checkpoint(checkpoint_latest)
        if checkpoint is None:
            return None, "failed to load checkpoint"

        # Extract tree from BGMCTS_state
        tree = checkpoint.tree if hasattr(checkpoint, 'tree') else checkpoint

        best_node, error = get_best_answer_node(tree, debug=debug)
        if best_node is None:
            return None, error or "no answer nodes found"

        # Extract answer from the best node's state
        # NodeState has generation_result which contains the generation text
        if hasattr(best_node.state, 'generation_result'):
            gen_result = best_node.state.generation_result
            if hasattr(gen_result, 'generation'):
                text = gen_result.generation
                answer = extract_answer_from_text(text)
                if answer is None:
                    # Try the full reasoning chain by going back through parents
                    full_text = text
                    current = best_node
                    while current.parent is not None and not current.parent.is_root():
                        if hasattr(current.parent.state, 'generation_result'):
                            parent_gen = current.parent.state.generation_result.generation
                            full_text = parent_gen + " " + full_text
                        current = current.parent
                    answer = extract_answer_from_text(full_text)

                if answer is None:
                    return None, f"could not extract answer from text (score: {best_node.score:.3f})"
                return answer, None

        return None, "node state has no generation_result"

    return None, "checkpoint not found"


def evaluate_bgmcts(input_dir, data_path):
    """Evaluate all BG-MCTS results in the input directory."""
    input_path = Path(input_dir)

    # Load ground truth data
    with open(data_path, 'r', encoding='utf-8') as f:
        problems = [json.loads(line) for line in f if line.strip()]

    # Create mapping of task_id to gold answer
    gold_answers = {}
    for prob in problems:
        task_id = prob.get('id') or prob.get('task_id')
        answer = prob.get('answer') or prob.get('gold')
        gold_answers[task_id] = int(answer) if answer else None

    results = []
    total_cost = 0

    # Process each problem directory
    for idx, (task_id, gold) in enumerate(gold_answers.items()):
        problem_dir = input_path / f"aime26_{task_id}"

        if not problem_dir.exists():
            print(f"Warning: Directory {problem_dir} not found, skipping...")
            continue

        # Enable debug for first task only
        debug = (idx == 0)

        print(f"Processing task {task_id}...", end=' ')

        # Extract answer from checkpoint
        pred, error = extract_answer_from_checkpoint(problem_dir, debug=debug)

        # Read cost information if available
        cost_file = problem_dir / "cost_summary.json"
        node_count = 0
        cost = 0
        if cost_file.exists():
            try:
                with open(cost_file, 'r') as f:
                    cost_summary = json.load(f)
                    cost = cost_summary.get('total_cost', 0)
                    node_count = cost_summary.get('total_nodes', 0)
            except:
                pass

        total_cost += cost

        # Determine correctness
        correct = (pred == gold) if (pred is not None and gold is not None) else False

        result = {
            "task_id": f"aime26_{task_id}",
            "model_answer": pred,
            "ground_truth": str(gold) if gold is not None else None,
            "correct": correct,
            "status": "ok" if error is None else "error",
            "error": error,
            "total_cost": cost,
            "total_node": node_count
        }

        results.append(result)

        status = "OK" if correct else ("X" if pred is not None else "ERR")
        print(f"{status} pred={pred} gold={gold} {f'({error})' if error else ''}")

    # Calculate summary statistics
    total_tasks = len(results)
    correct_count = sum(1 for r in results if r["correct"])
    error_count = sum(1 for r in results if r["status"] == "error")
    incorrect_count = total_tasks - correct_count - error_count

    summary = {
        "total_tasks": total_tasks,
        "correct": correct_count,
        "incorrect": incorrect_count,
        "errors": error_count,
        "accuracy": correct_count / total_tasks if total_tasks > 0 else 0,
        "average_cost": total_cost / total_tasks if total_tasks > 0 else 0,
        "results": results
    }

    # Save results
    output_file = input_path / "evaluation_summary.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"Evaluation Summary:")
    print(f"  Total: {total_tasks}")
    print(f"  Correct: {correct_count} ({correct_count/total_tasks*100:.1f}%)")
    print(f"  Incorrect: {incorrect_count}")
    print(f"  Errors: {error_count}")
    print(f"  Average Cost: {total_cost/total_tasks:.1f}")
    print(f"\nResults saved to: {output_file}")

    return summary


def main():
    parser = argparse.ArgumentParser(description='Evaluate BG-MCTS results')
    parser.add_argument('--input', required=True, help='Input directory with BG-MCTS results')
    parser.add_argument('--data', default=str(ROOT / "data/AIME2026/aime2026.jsonl"),
                        help='Ground truth data file')

    args = parser.parse_args()

    evaluate_bgmcts(args.input, args.data)


if __name__ == "__main__":
    main()
