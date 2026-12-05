"""
Export v5.2 tree to graph data structure for frontend visualization
Outputs JSON with nodes and edges that can be rendered with D3.js, ECharts, etc.
"""

import pickle
import sys
import json
import re
from pathlib import Path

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


def has_correct_answer(node, gold_answer):
    """Check if node contains correct answer."""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        for ans in node.sub_answers:
            if isinstance(ans, str):
                extracted = extract_answer_from_text(ans)
                if extracted == gold_answer:
                    return True
    return False


def tree_to_graph(root, gold_answer):
    """
    Convert tree to graph structure with nodes and edges.

    Returns:
        nodes: list of dicts with node properties
        edges: list of dicts with edge properties
    """
    nodes = []
    edges = []
    node_map = {}  # id(node) -> node_index

    def traverse(node, parent_idx=None, depth=0):
        node_id = id(node)

        if node_id in node_map:
            return node_map[node_id]

        node_idx = len(nodes)
        node_map[node_id] = node_idx

        # Extract node properties
        node_type = getattr(node, 'generation_source', 'normal')
        is_correct = has_correct_answer(node, gold_answer)
        is_terminal = getattr(node, 'is_terminal', False)

        # Score
        if hasattr(node, '_r0'):
            score = node._r0
        elif hasattr(node, 'latest_activation_score'):
            score = node.latest_activation_score
        else:
            score = 0.0

        # Get answer preview
        answer_preview = None
        has_answer_output = False
        if hasattr(node, 'sub_answers') and node.sub_answers:
            for ans in node.sub_answers:
                if isinstance(ans, str) and ans.strip():
                    # Extract first 100 chars
                    answer_preview = ans[:100] + ('...' if len(ans) > 100 else '')
                    has_answer_output = True
                    break

        num_children = len(node.children) if hasattr(node, 'children') and node.children else 0

        # Create node data
        node_data = {
            'id': node_idx,
            'name': f"Node {node_idx}",
            'type': node_type,  # 'normal', 'code', 'divgen'
            'depth': depth,
            'score': round(score, 3),
            'has_correct': is_correct,
            'is_terminal': is_terminal,  # Terminal nodes are "answer nodes"
            'num_children': num_children,
            'answer_preview': answer_preview
        }

        nodes.append(node_data)

        # Create edge from parent
        if parent_idx is not None:
            edges.append({
                'source': parent_idx,
                'target': node_idx
            })

        # Recursively process children
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                traverse(child, node_idx, depth + 1)

        return node_idx

    traverse(root)

    return nodes, edges


def export_to_json(task_id, gold_answer):
    """Export tree to JSON file."""

    tree_path = ROOT / f"newoutputs/aime2026_vpw_v5_2_r6_run2/trees/{task_id}.pkl"

    print(f"Loading tree from: {tree_path}")

    try:
        with open(tree_path, 'rb') as f:
            root = pickle.load(f)
    except Exception as e:
        print(f"Error: {e}")
        return

    print("Converting tree to graph structure...")
    nodes, edges = tree_to_graph(root, gold_answer)

    # Statistics
    type_counts = {}
    for node in nodes:
        node_type = node['type']
        type_counts[node_type] = type_counts.get(node_type, 0) + 1

    correct_count = sum(1 for n in nodes if n['has_correct'])

    print(f"\nTree statistics:")
    print(f"  Total nodes: {len(nodes)}")
    print(f"  Total edges: {len(edges)}")
    print(f"  Node types:")
    for ntype, count in sorted(type_counts.items()):
        print(f"    {ntype}: {count}")
    print(f"  Nodes with correct answer: {correct_count}")

    # Create output structure
    graph_data = {
        'task_id': task_id,
        'gold_answer': gold_answer,
        'statistics': {
            'total_nodes': len(nodes),
            'total_edges': len(edges),
            'type_counts': type_counts,
            'correct_count': correct_count
        },
        'nodes': nodes,
        'edges': edges
    }

    # Save to JSON
    output_path = ROOT / f"newoutputs/visualizations/task{task_id}_graph.json"
    output_path.parent.mkdir(exist_ok=True, parents=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    print(f"\nGraph data saved to: {output_path}")

    return graph_data, output_path


if __name__ == "__main__":
    graph_data, json_path = export_to_json(TASK_ID, GOLD_ANSWER)

    print("\n" + "=" * 80)
    print("Next steps:")
    print("  1. Use the JSON file with D3.js, ECharts, or Cytoscape.js")
    print("  2. Node styling guide:")
    print("     - type='normal': regular circle")
    print("     - type='code': circle with code icon")
    print("     - type='divgen': star shape (diversity node)")
    print("     - has_correct=true: darker color + gold border")
    print("=" * 80)
