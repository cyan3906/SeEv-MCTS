"""
Evaluate BG-MCTS results with top-1 and top-10 voting accuracy.

Usage:
    python scripts/eval_bgmcts_top10_voting.py --input DIR --data_dir DIR
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

# Add paths for unpickling - following BG-MCTS setup
BGMCTS_ROOT = ROOT / "prompt_methods/bg-mcts"
sys.path.insert(0, str(BGMCTS_ROOT / "src"))
sys.path.insert(0, str(BGMCTS_ROOT / "treesearch/src"))
sys.path.insert(0, str(BGMCTS_ROOT / "experiments/math"))


def normalize_answer(answer_text):
    """Normalize answer text for comparison."""
    if answer_text is None:
        return None

    # Convert to string and lowercase
    text = str(answer_text).lower().strip()

    # Remove spaces
    text = text.replace(' ', '')

    # Remove LaTeX commands and formatting
    text = text.replace('\\', '')
    text = text.replace('{', '')
    text = text.replace('}', '')
    text = text.replace('[', '')
    text = text.replace(']', '')
    text = text.replace('$', '')
    text = text.replace('%', '')
    text = text.replace('!', '')

    # Remove common text markers
    text = text.replace('mbox', '')
    text = text.replace('text', '')
    text = text.replace('mathrm', '')
    text = text.replace('circ', '')

    return text


def extract_boxed_content(text):
    """Extract content from \\boxed{...} with proper brace matching."""
    if '\\boxed{' not in text:
        return None

    start_idx = text.find('\\boxed{')
    if start_idx == -1:
        return None

    # Start after '\boxed{'
    start_idx += len('\\boxed{')

    # Count braces to find matching closing brace
    brace_count = 1
    idx = start_idx

    while idx < len(text) and brace_count > 0:
        if text[idx] == '{':
            brace_count += 1
        elif text[idx] == '}':
            brace_count -= 1
        idx += 1

    if brace_count == 0:
        # Found matching brace
        return text[start_idx:idx-1]

    return None


def extract_answer_from_text(text):
    """Extract answer from text. Looks for \\boxed{} or other patterns."""
    if text is None:
        return None

    # Try to find \boxed{...} with proper brace matching
    boxed_content = extract_boxed_content(text)
    if boxed_content:
        return boxed_content

    # Try to find answer after "answer is" or similar patterns
    answer_patterns = [
        r'(?:the\s+)?(?:final\s+)?answer\s+is\s+([^\n\.]+)',
        r'\[VERIFY\]\s*correct.*?answer.*?is\s*([^\n\.]+)',
    ]

    for pattern in answer_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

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


def get_top_k_answer_nodes(tree, k=10, debug=False):
    """
    Get the top-k nodes with highest scores from the tree.
    Returns list of (node, score) tuples.
    """
    if tree is None:
        return [], "tree is None"

    # Get all non-root nodes
    try:
        all_nodes = tree.get_nodes() if hasattr(tree, 'get_nodes') else []
    except Exception as e:
        return [], f"Could not get nodes from tree: {e}"

    if debug:
        print(f"  Total nodes in tree: {len(all_nodes)}")

    # Filter out root nodes and nodes without state
    valid_nodes = []
    for n in all_nodes:
        try:
            is_root = n.is_root() if hasattr(n, 'is_root') else (n.parent is None)
            has_state = hasattr(n, 'state') and n.state is not None
            if not is_root and has_state:
                score = getattr(n, 'score', 0)
                valid_nodes.append((n, score))
        except Exception:
            continue

    if debug:
        print(f"  Valid non-root nodes with state: {len(valid_nodes)}")

    if not valid_nodes:
        return [], f"no valid nodes (total nodes: {len(all_nodes)})"

    # Sort by score descending and take top k
    valid_nodes.sort(key=lambda x: x[1], reverse=True)
    top_k = valid_nodes[:min(k, len(valid_nodes))]

    if debug:
        print(f"  Top {len(top_k)} nodes extracted, scores: {[f'{s:.3f}' for _, s in top_k[:5]]}")

    return top_k, None


def extract_answer_from_node(node):
    """Extract answer text from a node's state."""
    if hasattr(node.state, 'generation_result'):
        gen_result = node.state.generation_result
        if hasattr(gen_result, 'generation'):
            text = gen_result.generation
            answer = extract_answer_from_text(text)

            if answer is None:
                # Try building full reasoning chain
                full_text = text
                current = node
                while current.parent is not None and not current.parent.is_root():
                    if hasattr(current.parent.state, 'generation_result'):
                        parent_gen = current.parent.state.generation_result.generation
                        full_text = parent_gen + " " + full_text
                    current = current.parent
                answer = extract_answer_from_text(full_text)

            return answer
    return None


def extract_top_k_answers(problem_dir, k=10, debug=False):
    """Extract top-k answers from BG-MCTS checkpoint."""
    checkpoint_dir = problem_dir / "checkpoints"

    if not checkpoint_dir.exists():
        return [], "checkpoint directory not found"

    checkpoint_latest = checkpoint_dir / "checkpoint_latest.pkl"
    if not checkpoint_latest.exists():
        return [], "checkpoint not found"

    checkpoint = load_checkpoint(checkpoint_latest)
    if checkpoint is None:
        return [], "failed to load checkpoint"

    # Extract tree
    tree = checkpoint.tree if hasattr(checkpoint, 'tree') else checkpoint

    # Get top-k nodes
    top_k_nodes, error = get_top_k_answer_nodes(tree, k=k, debug=debug)
    if error:
        return [], error

    # Extract answers from each node
    answers_with_scores = []
    for node, score in top_k_nodes:
        answer = extract_answer_from_node(node)
        if answer is not None:
            answers_with_scores.append((answer, score))

    if debug:
        print(f"  Extracted {len(answers_with_scores)} answers from top-{k} nodes")
        if answers_with_scores:
            print(f"  Sample answers: {[normalize_answer(a) for a, _ in answers_with_scores[:3]]}")

    return answers_with_scores, None


def majority_vote(answers_with_scores):
    """
    Perform majority voting on answers.
    Returns (voted_answer, vote_count, total_votes)
    """
    if not answers_with_scores:
        return None, 0, 0

    # Normalize answers for voting
    normalized_answers = [(normalize_answer(ans), score) for ans, score in answers_with_scores]

    # Count votes (each answer gets 1 vote)
    answer_counts = Counter(ans for ans, _ in normalized_answers if ans is not None)

    if not answer_counts:
        return None, 0, 0

    # Get most common answer
    voted_answer, vote_count = answer_counts.most_common(1)[0]
    total_votes = len([a for a, _ in normalized_answers if a is not None])

    return voted_answer, vote_count, total_votes


def evaluate_bgmcts_with_voting(input_dir, data_dir, top_k=10):
    """Evaluate BG-MCTS results with top-1 and top-k voting."""
    input_path = Path(input_dir)
    data_path = Path(data_dir)

    # Load all ground truth files
    gold_answers = {}
    info_files = sorted(data_path.glob("*.json"))

    for info_file in info_files:
        with open(info_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            task_id = info_file.stem  # e.g., "hard12_1"
            gold_answers[task_id] = data.get('answer')

    print(f"Loaded {len(gold_answers)} ground truth answers")

    results = []
    top1_correct = 0
    top10_correct = 0
    total_problems = 0

    # Process each problem
    for idx, (task_id, gold) in enumerate(sorted(gold_answers.items())):
        problem_dir = input_path / task_id

        if not problem_dir.exists():
            print(f"Warning: Directory {problem_dir} not found, skipping...")
            continue

        total_problems += 1
        debug = (idx == 0)

        print(f"\nProcessing {task_id}...")

        # Extract top-k answers
        answers_with_scores, error = extract_top_k_answers(problem_dir, k=top_k, debug=debug)

        if error:
            print(f"  ERROR: {error}")
            result = {
                "task_id": task_id,
                "gold": gold,
                "top1_answer": None,
                "top1_correct": False,
                "top10_voted_answer": None,
                "top10_vote_count": 0,
                "top10_total_votes": 0,
                "top10_correct": False,
                "status": "error",
                "error": error
            }
            results.append(result)
            continue

        # Top-1 answer (highest score)
        top1_answer = None
        top1_score = 0
        if answers_with_scores:
            top1_answer, top1_score = answers_with_scores[0]

        # Top-10 voting
        voted_answer, vote_count, total_votes = majority_vote(answers_with_scores)

        # Normalize for comparison
        gold_normalized = normalize_answer(gold)
        top1_normalized = normalize_answer(top1_answer)
        voted_normalized = voted_answer  # Already normalized in majority_vote

        # Check correctness
        top1_correct_flag = (top1_normalized == gold_normalized) if top1_normalized and gold_normalized else False
        voted_correct_flag = (voted_normalized == gold_normalized) if voted_normalized and gold_normalized else False

        if top1_correct_flag:
            top1_correct += 1
        if voted_correct_flag:
            top10_correct += 1

        result = {
            "task_id": task_id,
            "gold": gold,
            "gold_normalized": gold_normalized,
            "top1_answer": top1_answer,
            "top1_answer_normalized": top1_normalized,
            "top1_score": top1_score,
            "top1_correct": top1_correct_flag,
            "top10_voted_answer": voted_normalized,
            "top10_vote_count": vote_count,
            "top10_total_votes": total_votes,
            "top10_correct": voted_correct_flag,
            "num_answers_extracted": len(answers_with_scores),
            "status": "ok"
        }
        results.append(result)

        print(f"  Gold: {gold_normalized}")
        print(f"  Top-1: {top1_normalized} (score: {top1_score:.3f}) {'OK' if top1_correct_flag else 'X'}")
        print(f"  Top-10 Vote: {voted_normalized} ({vote_count}/{total_votes} votes) {'OK' if voted_correct_flag else 'X'}")

    # Calculate statistics
    top1_accuracy = top1_correct / total_problems if total_problems > 0 else 0
    top10_accuracy = top10_correct / total_problems if total_problems > 0 else 0

    summary = {
        "total_problems": total_problems,
        "top1_correct": top1_correct,
        "top1_accuracy": top1_accuracy,
        "top10_correct": top10_correct,
        "top10_accuracy": top10_accuracy,
        "results": results
    }

    # Save results
    output_file = input_path / "evaluation_top10_voting.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"Evaluation Summary:")
    print(f"  Total Problems: {total_problems}")
    print(f"  Top-1 Accuracy: {top1_correct}/{total_problems} ({top1_accuracy*100:.2f}%)")
    print(f"  Top-10 Voting Accuracy: {top10_correct}/{total_problems} ({top10_accuracy*100:.2f}%)")
    print(f"\nResults saved to: {output_file}")
    print("=" * 80)

    return summary


def main():
    parser = argparse.ArgumentParser(description='Evaluate BG-MCTS with top-10 voting')
    parser.add_argument('--input', required=True,
                        help='Input directory with BG-MCTS results')
    parser.add_argument('--data_dir', required=True,
                        help='Directory with ground truth JSON files')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top answers to consider for voting (default: 10)')

    args = parser.parse_args()

    evaluate_bgmcts_with_voting(args.input, args.data_dir, args.top_k)


if __name__ == "__main__":
    main()
