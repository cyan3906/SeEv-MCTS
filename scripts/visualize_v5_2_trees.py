"""
Visualize v5.2 search tree with correct answer nodes highlighted
Similar to the BG-MCTS visualization but adapted for v5.2's structure
"""

import pickle
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import numpy as np
import re

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Configuration
FIGURE_WIDTH = 12
FIGURE_HEIGHT = 8
NODE_SIZE_DEFAULT = 50
NODE_SIZE_CORRECT = 200
ALPHA_DEFAULT = 0.6
ALPHA_CORRECT = 1.0


def extract_answer_from_text(text):
    """Extract numerical answer."""
    if not isinstance(text, str):
        return None

    boxed_match = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed_match:
        answer_text = boxed_match.group(1)
    else:
        answer_match = re.search(r'(?:answer|Answer)\s+is\s+(\d+)', text)
        if answer_match:
            answer_text = answer_match.group(1)
        else:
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
    Calculate positions for tree nodes using a layered layout
    Returns: nodes_by_level, pos_dict, correct_nodes
    """
    nodes_by_level = {}
    correct_nodes = set()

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

        # Recursively process children
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                traverse(child, level + 1)

    traverse(root)

    # Calculate positions
    pos_dict = {}
    max_level = max(nodes_by_level.keys())

    for level, nodes in nodes_by_level.items():
        y = max_level - level  # Invert: root at top
        num_nodes = len(nodes)

        for i, node in enumerate(nodes):
            # Distribute evenly across x-axis
            x = (i + 0.5) / num_nodes if num_nodes > 0 else 0.5
            pos_dict[id(node)] = (x, y)

    return nodes_by_level, pos_dict, correct_nodes


def visualize_v5_2_tree(tree_path, gold_answer, output_path, task_id):
    """Create visualization similar to BG-MCTS figure."""

    # Load tree
    try:
        with open(tree_path, 'rb') as f:
            root = pickle.load(f)
    except Exception as e:
        print(f"Error loading tree: {e}")
        return

    # Layout tree
    nodes_by_level, pos_dict, correct_nodes = layout_tree_positions(root, gold_answer)

    total_nodes = sum(len(nodes) for nodes in nodes_by_level.values())
    correct_count = len(correct_nodes)

    print(f"Task {task_id}: {total_nodes} nodes, {correct_count} with correct answer")

    # Create figure
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    # Draw edges first (so they're behind nodes)
    edges = []
    for level, nodes in nodes_by_level.items():
        for node in nodes:
            if hasattr(node, 'children') and node.children:
                x1, y1 = pos_dict[id(node)]
                for child in node.children:
                    x2, y2 = pos_dict[id(child)]
                    edges.append([(x1, y1), (x2, y2)])

    if edges:
        lc = LineCollection(edges, colors='gray', linewidths=0.5, alpha=0.3)
        ax.add_collection(lc)

    # Draw nodes
    for level, nodes in nodes_by_level.items():
        for node in nodes:
            x, y = pos_dict[id(node)]
            node_id = id(node)

            is_correct = node_id in correct_nodes

            # Style
            if is_correct:
                color = '#2E86AB'  # Dark blue for correct
                size = NODE_SIZE_CORRECT
                alpha = ALPHA_CORRECT
                marker = '*'  # Star for correct nodes
                edgecolor = '#FFD700'  # Gold edge
                linewidth = 2
            else:
                # Color by level (gradient)
                level_ratio = level / max(nodes_by_level.keys()) if nodes_by_level else 0
                color = plt.cm.Blues(0.3 + 0.4 * level_ratio)
                size = NODE_SIZE_DEFAULT
                alpha = ALPHA_DEFAULT
                marker = 'o'
                edgecolor = 'white'
                linewidth = 0.5

            ax.scatter(x, y, s=size, c=[color], alpha=alpha,
                      marker=marker, edgecolors=edgecolor, linewidth=linewidth, zorder=3)

    # Formatting
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.5, max(nodes_by_level.keys()) + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title and legend
    title = f'v5.2 Search Tree - Task {task_id}\n'
    title += f'Total nodes: {total_nodes}, Correct answer nodes: {correct_count}'
    if correct_count > 0:
        title += f' ({correct_count/total_nodes*100:.1f}%)'

    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='lightblue', edgecolor='white', label='Reasoning nodes'),
        plt.scatter([], [], s=NODE_SIZE_CORRECT, c='#2E86AB', marker='*',
                   edgecolors='#FFD700', linewidth=2, label=f'Correct answer (gold={gold_answer})')
    ]
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)

    # Save
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved to: {output_path}")
    plt.close()


def main():
    """Generate visualizations for selected tasks."""

    # Load ground truth
    with open(ROOT / "data/AIME2026/aime2026.jsonl", 'r', encoding='utf-8') as f:
        problems = [json.loads(line) for line in f]

    gold_answers = {p.get('id'): int(p.get('answer') or p.get('gold'))
                   for p in problems if p.get('answer') or p.get('gold')}

    trees_dir = ROOT / "newoutputs/aime2026_vpw_v5_2_r6_run2/trees"
    output_dir = ROOT / "newoutputs/visualizations"
    output_dir.mkdir(exist_ok=True)

    # Select interesting tasks to visualize
    # Based on our analysis: tasks where v5.2 succeeded uniquely
    interesting_tasks = [1, 4, 8, 21, 27, 28]  # Representative cases

    print("=" * 80)
    print("Generating v5.2 Tree Visualizations")
    print("=" * 80)

    for task_id in interesting_tasks:
        tree_file = trees_dir / f"{task_id}.pkl"
        if not tree_file.exists():
            print(f"Task {task_id}: Tree file not found")
            continue

        gold = gold_answers.get(task_id)
        if gold is None:
            print(f"Task {task_id}: No gold answer")
            continue

        output_file = output_dir / f"v5_2_tree_task{task_id}.png"

        print(f"\nProcessing Task {task_id} (gold answer: {gold})...")
        visualize_v5_2_tree(tree_file, gold, output_file, task_id)

    print("\n" + "=" * 80)
    print(f"All visualizations saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    import json
    main()
