"""
Visualize v5.5 search trees with correct answer nodes highlighted
Adapted from visualize_v5_2_trees.py for v5.5 structure
"""

import pickle
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import numpy as np
import re
import json

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Import v5.5 node classes to enable pickle loading
try:
    from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node
except ImportError as e:
    print(f"Warning: Could not import v5.5 node module: {e}")
    print("Attempting to continue anyway...")

# Configuration
FIGURE_WIDTH = 12
FIGURE_HEIGHT = 8
NODE_SIZE_DEFAULT = 50
NODE_SIZE_CORRECT = 200
NODE_SIZE_DIVERSITY = 120
ALPHA_DEFAULT = 0.6
ALPHA_CORRECT = 1.0
ALPHA_DIVERSITY = 0.8


def extract_answer_from_text(text):
    """Extract numerical answer from text."""
    if not isinstance(text, str):
        return None

    # Try \boxed{}
    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        answer_text = boxed_match.group(1)
    else:
        # Try "answer is N"
        answer_match = re.search(r'(?:answer|Answer)\s+is\s+(\d+)', text)
        if answer_match:
            answer_text = answer_match.group(1)
        else:
            # Last number in text
            numbers = re.findall(r'\b\d+\b', text)
            answer_text = numbers[-1] if numbers else None

    if answer_text:
        try:
            return int(re.sub(r'[^\d-]', '', answer_text))
        except:
            return None
    return None


def layout_tree_positions(root, gold_answer=None):
    """
    Calculate positions for tree nodes using a layered layout.
    Returns: nodes_by_level, pos_dict, correct_nodes, diversity_nodes
    """
    nodes_by_level = {}
    correct_nodes = set()
    diversity_nodes = set()

    def traverse(node, level=0):
        if level not in nodes_by_level:
            nodes_by_level[level] = []

        nodes_by_level[level].append(node)

        # Check if this node has correct answer
        if hasattr(node, 'sub_answers') and node.sub_answers:
            for ans in node.sub_answers:
                if isinstance(ans, str):
                    extracted = extract_answer_from_text(ans)
                    if extracted == gold_answer:
                        correct_nodes.add(id(node))
                        break

        # Check if this is a diversity node (v5.5 uses 'divgen')
        if hasattr(node, 'generation_source') and node.generation_source == 'divgen':
            diversity_nodes.add(id(node))

        # Recursively process children
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                traverse(child, level + 1)

    traverse(root)

    # Calculate positions
    pos_dict = {}
    max_level = max(nodes_by_level.keys()) if nodes_by_level else 0

    for level, nodes in nodes_by_level.items():
        y = max_level - level  # Invert: root at top
        num_nodes = len(nodes)

        for i, node in enumerate(nodes):
            # Distribute evenly across x-axis
            x = (i + 0.5) / num_nodes if num_nodes > 0 else 0.5
            pos_dict[id(node)] = (x, y)

    return nodes_by_level, pos_dict, correct_nodes, diversity_nodes


def visualize_v5_5_tree(tree_path, gold_answer, output_path, task_id):
    """Create visualization for v5.5 tree."""

    # Load tree
    try:
        with open(tree_path, 'rb') as f:
            root = pickle.load(f)
    except Exception as e:
        print(f"Error loading tree: {e}")
        return False

    # Layout tree
    nodes_by_level, pos_dict, correct_nodes, diversity_nodes = layout_tree_positions(root, gold_answer)

    total_nodes = sum(len(nodes) for nodes in nodes_by_level.values())
    correct_count = len(correct_nodes)
    diversity_count = len(diversity_nodes)

    print(f"Task {task_id}: {total_nodes} nodes, {correct_count} correct, {diversity_count} diversity")

    # Create figure
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    # Draw edges first (so they're behind nodes)
    edges = []
    for level, nodes in nodes_by_level.items():
        for node in nodes:
            if hasattr(node, 'children') and node.children:
                x1, y1 = pos_dict[id(node)]
                for child in node.children:
                    if id(child) in pos_dict:
                        x2, y2 = pos_dict[id(child)]
                        edges.append([(x1, y1), (x2, y2)])

    if edges:
        lc = LineCollection(edges, colors='gray', linewidths=0.5, alpha=0.3)
        ax.add_collection(lc)

    # Draw nodes
    for level, nodes in nodes_by_level.items():
        for node in nodes:
            node_id = id(node)
            if node_id not in pos_dict:
                continue

            x, y = pos_dict[node_id]

            is_correct = node_id in correct_nodes
            is_diversity = node_id in diversity_nodes

            # Style based on node type
            if is_correct:
                color = '#2E86AB'  # Dark blue for correct
                size = NODE_SIZE_CORRECT
                alpha = ALPHA_CORRECT
                marker = '*'  # Star for correct nodes
                edgecolor = '#FFD700'  # Gold edge
                linewidth = 2.5
                zorder = 10
            elif is_diversity:
                color = '#FF8C00'  # Orange for diversity
                size = NODE_SIZE_DIVERSITY
                alpha = ALPHA_DIVERSITY
                marker = '^'  # Triangle for diversity
                edgecolor = 'white'
                linewidth = 1.5
                zorder = 5
            else:
                # Normal node: color by level (gradient)
                level_ratio = level / max(nodes_by_level.keys()) if nodes_by_level else 0
                color = plt.cm.Blues(0.3 + 0.4 * level_ratio)
                size = NODE_SIZE_DEFAULT
                alpha = ALPHA_DEFAULT
                marker = 'o'
                edgecolor = 'white'
                linewidth = 0.5
                zorder = 3

            ax.scatter(x, y, s=size, c=[color], alpha=alpha,
                      marker=marker, edgecolors=edgecolor, linewidth=linewidth, zorder=zorder)

    # Formatting
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.5, max(nodes_by_level.keys()) + 0.5 if nodes_by_level else 0.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title and stats
    title = f'v5.5 Search Tree - Task {task_id}\n'
    title += f'Total: {total_nodes} nodes'
    if correct_count > 0:
        title += f', Correct: {correct_count} ({correct_count/total_nodes*100:.1f}%)'
    if diversity_count > 0:
        title += f', Diversity: {diversity_count} ({diversity_count/total_nodes*100:.1f}%)'

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='lightblue', edgecolor='white', label='Normal reasoning nodes'),
        plt.scatter([], [], s=NODE_SIZE_DIVERSITY, c='#FF8C00', marker='^',
                   edgecolors='white', linewidth=1.5, label='Diversity nodes (divgen)'),
        plt.scatter([], [], s=NODE_SIZE_CORRECT, c='#2E86AB', marker='*',
                   edgecolors='#FFD700', linewidth=2.5, label=f'Correct answer nodes (gold={gold_answer})')
    ]
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9, fontsize=10)

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  -> Saved to: {output_path}")
    plt.close()

    return True


def main():
    """Generate visualizations for v5.5 trees."""

    # Load ground truth answers
    aime_data_path = ROOT / "data/AIME2026/aime2026.jsonl"

    if not aime_data_path.exists():
        print(f"Error: Data file not found at {aime_data_path}")
        return

    with open(aime_data_path, 'r', encoding='utf-8') as f:
        problems = [json.loads(line) for line in f]

    gold_answers = {}
    for p in problems:
        task_id = p.get('id')
        answer = p.get('answer') or p.get('gold')
        if task_id and answer:
            try:
                gold_answers[task_id] = int(answer)
            except:
                pass

    # v5.5 output directories
    v5_5_dirs = [
        "aime2026_vpw_v5_5_deepseek_r6",
        "aime2026_vpw_v5_5_qwen30b_r6"
    ]

    output_dir = ROOT / "newoutputs/visualizations"
    output_dir.mkdir(exist_ok=True)

    # Interesting tasks to visualize (can be customized)
    interesting_tasks = list(range(1, 31))  # All 30 AIME tasks

    print("=" * 80)
    print("Generating v5.5 Tree Visualizations")
    print("=" * 80)

    for dir_name in v5_5_dirs:
        trees_dir = ROOT / "newoutputs" / dir_name / "trees"

        if not trees_dir.exists():
            print(f"\nSkipping {dir_name}: trees directory not found")
            continue

        print(f"\nProcessing: {dir_name}")
        print("-" * 80)

        success_count = 0
        for task_id in interesting_tasks:
            tree_file = trees_dir / f"{task_id}.pkl"

            if not tree_file.exists():
                continue

            gold = gold_answers.get(task_id)
            if gold is None:
                print(f"  Task {task_id}: No gold answer found")
                continue

            # Create output filename
            model_name = "deepseek" if "deepseek" in dir_name else "qwen30b"
            output_file = output_dir / f"v5_5_{model_name}_task{task_id}.png"

            print(f"  Task {task_id} (gold={gold})...", end=" ")
            if visualize_v5_5_tree(tree_file, gold, output_file, task_id):
                success_count += 1

        print(f"\n  Generated {success_count} visualizations for {dir_name}")

    print("\n" + "=" * 80)
    print(f"All visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
