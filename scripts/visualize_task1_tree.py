"""
Visualize v5.2 tree for Task 1 in the style of the reference BG-MCTS figure
- Normal nodes: light blue circles
- Diversity nodes: stars (high-value or exploration nodes)
- Correct answer nodes: dark blue (nodes containing gold answer 277)
"""

import pickle
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import re

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

TASK_ID = 1
GOLD_ANSWER = 277


def extract_answer_from_text(text):
    """Extract numerical answer."""
    if not isinstance(text, str):
        return None

    # Try \boxed{}
    boxed = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        answer_text = boxed.group(1)
    else:
        # Try "answer is N"
        answer_match = re.search(r'answer\s+is\s+(\d+)', text, re.IGNORECASE)
        if answer_match:
            answer_text = answer_match.group(1)
        else:
            # Last number
            numbers = re.findall(r'\b\d+\b', text)
            answer_text = numbers[-1] if numbers else None

    if answer_text:
        try:
            return int(re.sub(r'[^\d-]', '', answer_text))
        except:
            return None
    return None


def get_node_score(node):
    """Get node score/value."""
    if hasattr(node, '_r0'):
        return node._r0
    elif hasattr(node, 'latest_activation_score'):
        return node.latest_activation_score
    return 0.0


def is_diversity_node(node):
    """Check if node should be marked as diversity/exploration node."""
    # v5.2 uses 'divgen' (diversity generation) as generation_source for diversity nodes
    if hasattr(node, 'generation_source'):
        return node.generation_source == 'divgen'
    return False


def has_correct_answer(node):
    """Check if node contains correct answer."""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        for ans in node.sub_answers:
            if isinstance(ans, str):
                extracted = extract_answer_from_text(ans)
                if extracted == GOLD_ANSWER:
                    return True
    return False


def layout_tree_bfs(root):
    """
    Layout tree using BFS to match the reference figure style.
    Returns: positions dict, node_info dict
    """
    from collections import deque

    # BFS to assign levels
    levels = {}
    queue = deque([(root, 0)])
    max_level = 0

    while queue:
        node, level = queue.popleft()
        node_id = id(node)

        if node_id not in levels:
            levels[node_id] = level
            max_level = max(max_level, level)

            if hasattr(node, 'children') and node.children:
                for child in node.children:
                    queue.append((child, level + 1))

    # Group by level
    nodes_by_level = {}
    for node_id, level in levels.items():
        if level not in nodes_by_level:
            nodes_by_level[level] = []
        nodes_by_level[level].append(node_id)

    # Assign positions
    positions = {}
    node_map = {id(root): root}

    # Collect all nodes
    queue = deque([root])
    while queue:
        node = queue.popleft()
        node_map[id(node)] = node
        if hasattr(node, 'children') and node.children:
            queue.extend(node.children)

    # Layout each level
    for level in range(max_level + 1):
        node_ids = nodes_by_level.get(level, [])
        y = max_level - level  # Invert: root at top

        for i, node_id in enumerate(node_ids):
            # Spread across x-axis with some randomness for natural look
            x = (i + 0.5) / max(len(node_ids), 1)
            # Add slight jitter
            x += (np.random.rand() - 0.5) * 0.03
            positions[node_id] = (x, y + np.random.rand() * 0.2 - 0.1)

    # Node info
    node_info = {}
    for node_id, node in node_map.items():
        node_info[node_id] = {
            'is_diversity': is_diversity_node(node),
            'has_correct': has_correct_answer(node),
            'score': get_node_score(node),
            'children': [id(c) for c in node.children] if hasattr(node, 'children') and node.children else []
        }

    return positions, node_info, node_map


def visualize_task1_tree():
    """Generate the visualization for Task 1."""

    # Load tree
    tree_path = ROOT / f"newoutputs/aime2026_vpw_v5_2_r6_run2/trees/{TASK_ID}.pkl"

    print(f"Loading tree from: {tree_path}")

    try:
        with open(tree_path, 'rb') as f:
            root = pickle.load(f)
    except Exception as e:
        print(f"Error: {e}")
        print("\nTrying alternative approach...")
        return

    print("Tree loaded successfully!")

    # Layout
    positions, node_info, node_map = layout_tree_bfs(root)

    total_nodes = len(positions)
    diversity_count = sum(1 for info in node_info.values() if info['is_diversity'])
    correct_count = sum(1 for info in node_info.values() if info['has_correct'])

    print(f"Total nodes: {total_nodes}")
    print(f"Diversity nodes (stars): {diversity_count}")
    print(f"Nodes with correct answer: {correct_count}")

    # Create figure
    fig, ax = plt.subplots(figsize=(14, 10))

    # Draw edges
    for node_id, info in node_info.items():
        if node_id in positions:
            x1, y1 = positions[node_id]
            for child_id in info['children']:
                if child_id in positions:
                    x2, y2 = positions[child_id]
                    ax.plot([x1, x2], [y1, y2], 'gray', alpha=0.2, linewidth=0.5, zorder=1)

    # Draw nodes
    for node_id, info in node_info.items():
        if node_id not in positions:
            continue

        x, y = positions[node_id]
        is_diversity = info['is_diversity']
        has_correct = info['has_correct']

        # Determine style
        if has_correct:
            # Correct answer node: dark blue
            color = '#1E5F8F'  # Dark blue
            size = 180
            marker = '*' if is_diversity else 'o'
            edgecolor = '#FFD700'  # Gold edge
            linewidth = 2.5
            alpha = 1.0
            zorder = 10
        elif is_diversity:
            # Diversity node: star
            color = '#5B9BD5'  # Medium blue
            size = 150
            marker = '*'
            edgecolor = 'white'
            linewidth = 1
            alpha = 0.9
            zorder = 5
        else:
            # Normal node: light circle
            color = '#AED6F1'  # Light blue
            size = 60
            marker = 'o'
            edgecolor = 'white'
            linewidth = 0.5
            alpha = 0.7
            zorder = 3

        ax.scatter(x, y, s=size, c=color, marker=marker,
                  edgecolors=edgecolor, linewidth=linewidth,
                  alpha=alpha, zorder=zorder)

    # Formatting
    ax.set_xlim(-0.05, 1.05)
    max_y = max(pos[1] for pos in positions.values())
    ax.set_ylim(-0.5, max_y + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title
    title = f'v5.2 Search Tree - Task 1 (Gold Answer: {GOLD_ANSWER})\n'
    title += f'Total nodes: {total_nodes}, Diversity nodes: {diversity_count}, '
    title += f'Correct answer nodes: {correct_count}'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#AED6F1',
               markersize=8, label='Normal reasoning node', markeredgecolor='white'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#5B9BD5',
               markersize=12, label='Diversity/exploration node', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E5F8F',
               markersize=10, label=f'Contains correct answer ({GOLD_ANSWER})',
               markeredgecolor='#FFD700', markeredgewidth=2)
    ]
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.95, fontsize=10)

    # Save
    output_path = ROOT / f"newoutputs/visualizations/v5_2_task{TASK_ID}_tree.png"
    output_path.parent.mkdir(exist_ok=True, parents=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nSaved to: {output_path}")
    plt.close()

    return output_path


if __name__ == "__main__":
    visualize_task1_tree()
