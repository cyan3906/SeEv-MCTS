"""
Analyze which nodes actually generate answers vs inherit them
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

print("Analyzing answer accumulation pattern:")
print("=" * 80)

def analyze_node(node, parent_ans_count=0, depth=0):
    if depth > 4:  # Limit depth for readability
        return

    current_ans_count = len(node.sub_answers) if hasattr(node, 'sub_answers') and node.sub_answers else 0
    is_terminal = getattr(node, 'is_terminal', False)
    gen_source = getattr(node, 'generation_source', 'N/A')

    # Check if this node added new answers
    new_answers = current_ans_count - parent_ans_count

    print(f"{'  ' * depth}Depth {depth}: answers={current_ans_count} (parent had {parent_ans_count}, new={new_answers})")
    print(f"{'  ' * depth}  terminal={is_terminal}, source={gen_source}")

    if hasattr(node, 'children') and node.children:
        for i, child in enumerate(node.children[:2]):  # First 2 children
            print(f"{'  ' * depth}  -> Child {i}:")
            analyze_node(child, current_ans_count, depth + 1)

analyze_node(root)

print("\n" + "=" * 80)
print("Checking terminal nodes:")
print("=" * 80)

def find_terminals(node, path=""):
    if getattr(node, 'is_terminal', False):
        ans_count = len(node.sub_answers) if hasattr(node, 'sub_answers') and node.sub_answers else 0
        print(f"Terminal at {path}: {ans_count} answers")
        if node.sub_answers:
            print(f"  Last answer: {node.sub_answers[-1][:80]}")

    if hasattr(node, 'children') and node.children:
        for i, child in enumerate(node.children):
            find_terminals(child, f"{path}-{i}")

find_terminals(root)
