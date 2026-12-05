"""
Verify tree structure - check if a node really has 4 children
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

tree_path = ROOT / "newoutputs/aime2026_vpw_v5_2_r6_run2/trees/1.pkl"

with open(tree_path, 'rb') as f:
    root = pickle.load(f)

print("Checking nodes with multiple children:")
print("=" * 80)

def check_children(node, node_id=0, depth=0):
    if not hasattr(node, 'children') or not node.children:
        return

    num_children = len(node.children)
    if num_children >= 3:
        print(f"\nNode at depth {depth} (id in tree: {node_id}):")
        print(f"  Number of children: {num_children}")
        print(f"  Generation source: {getattr(node, 'generation_source', 'N/A')}")
        print(f"  Is terminal: {getattr(node, 'is_terminal', 'N/A')}")

        # Check if children are really different objects
        child_ids = [id(c) for c in node.children]
        unique_children = len(set(child_ids))
        print(f"  Unique children objects: {unique_children}")

        if unique_children != num_children:
            print(f"  WARNING: Duplicate children detected!")

    for i, child in enumerate(node.children):
        check_children(child, f"{node_id}-{i}", depth+1)

check_children(root)

print("\n" + "=" * 80)
print("Checking if answers are properly extracted:")
print("=" * 80)

def check_answers(node, depth=0, max_depth=3):
    if depth > max_depth:
        return

    has_ans = hasattr(node, 'sub_answers') and node.sub_answers
    is_terminal = getattr(node, 'is_terminal', False)

    if has_ans or is_terminal:
        print(f"\nDepth {depth}:")
        print(f"  Is terminal: {is_terminal}")
        print(f"  Has sub_answers: {has_ans}")
        if has_ans:
            print(f"  Number of sub_answers: {len(node.sub_answers)}")
            print(f"  First answer preview: {str(node.sub_answers[0])[:100] if node.sub_answers else 'None'}")

    if hasattr(node, 'children') and node.children:
        for child in node.children:
            check_answers(child, depth+1, max_depth)

check_answers(root)
