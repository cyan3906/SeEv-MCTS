"""
Check for ANSWER nodes (nodes with "now we can answer")
vs LEAF nodes (nodes without children)
"""

import pickle
import sys
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node

# Load tree
tree_path = ROOT / "newoutputs/aime2026_vpw_v5_5_deepseek_r6/trees/1.pkl"

with open(tree_path, 'rb') as f:
    root = pickle.load(f)

print("=" * 80)
print("ANALYZING ANSWER NODES vs LEAF NODES")
print("=" * 80)

# Collect all nodes
all_nodes = []

def collect_nodes(node):
    all_nodes.append(node)
    if hasattr(node, 'children') and node.children:
        for child in node.children:
            collect_nodes(child)

collect_nodes(root)

print(f"\nTotal nodes: {len(all_nodes)}")

# Check for answer indicators
def is_answer_node(node):
    """Check if node contains answer output (now we can answer, boxed, etc.)"""
    if not hasattr(node, 'sub_answers') or not node.sub_answers:
        return False

    for ans in node.sub_answers:
        if isinstance(ans, str):
            ans_lower = ans.lower()
            # Check for answer indicators
            if any(phrase in ans_lower for phrase in [
                'now we can answer',
                'therefore, the answer is',
                'the final answer is',
                'thus, the answer is',
                'so the answer is'
            ]):
                return True
            # Check for boxed answer
            if re.search(r'\\boxed\{[^}]+\}', ans):
                return True
    return False

def is_leaf_node(node):
    """Check if node has no children"""
    return not (hasattr(node, 'children') and node.children)

# Classify nodes
answer_nodes = []
leaf_nodes = []
answer_and_leaf = []
answer_not_leaf = []
leaf_not_answer = []
normal_nodes = []

for node in all_nodes:
    is_answer = is_answer_node(node)
    is_leaf = is_leaf_node(node)

    if is_answer:
        answer_nodes.append(node)
    if is_leaf:
        leaf_nodes.append(node)

    if is_answer and is_leaf:
        answer_and_leaf.append(node)
    elif is_answer and not is_leaf:
        answer_not_leaf.append(node)
    elif not is_answer and is_leaf:
        leaf_not_answer.append(node)
    else:
        normal_nodes.append(node)

print("\n" + "=" * 80)
print("CLASSIFICATION RESULTS:")
print("=" * 80)

print(f"\n1. Answer nodes (with 'now we can answer' or boxed): {len(answer_nodes)} ({len(answer_nodes)/len(all_nodes)*100:.1f}%)")
print(f"2. Leaf nodes (no children): {len(leaf_nodes)} ({len(leaf_nodes)/len(all_nodes)*100:.1f}%)")

print("\n" + "-" * 80)
print("CROSS-TABULATION:")
print("-" * 80)

print(f"\n  Answer nodes that ARE leaf nodes: {len(answer_and_leaf)}")
print(f"  Answer nodes that are NOT leaf nodes: {len(answer_not_leaf)}")
print(f"  Leaf nodes that are NOT answer nodes: {len(leaf_not_answer)}")
print(f"  Normal nodes (not answer, not leaf): {len(normal_nodes)}")

# Show samples
print("\n" + "=" * 80)
print("SAMPLE NODES:")
print("=" * 80)

print("\n--- Answer nodes that have children (answer_not_leaf) ---")
for i, node in enumerate(answer_not_leaf[:3]):
    gen_source = getattr(node, 'generation_source', 'unknown')
    num_children = len(node.children) if hasattr(node, 'children') else 0
    answer_preview = node.sub_answers[0][:100] if node.sub_answers else ""
    print(f"\n  Node {i+1}:")
    print(f"    Type: {gen_source}, Children: {num_children}")
    print(f"    Answer preview: {answer_preview}...")

print("\n--- Leaf nodes without answer (leaf_not_answer) ---")
for i, node in enumerate(leaf_not_answer[:3]):
    gen_source = getattr(node, 'generation_source', 'unknown')
    answer_preview = ""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        answer_preview = node.sub_answers[0][:100]
    print(f"\n  Node {i+1}:")
    print(f"    Type: {gen_source}")
    print(f"    Answer preview: {answer_preview}...")

# Check generation_source distribution
print("\n" + "=" * 80)
print("GENERATION_SOURCE for ANSWER NODES:")
print("=" * 80)

answer_sources = []
for node in answer_nodes:
    if hasattr(node, 'generation_source'):
        answer_sources.append(node.generation_source)

source_counts = Counter(answer_sources)
for source, count in source_counts.most_common():
    print(f"  {source}: {count} answer nodes")

print("\n" + "=" * 80)
print("CONCLUSION:")
print("=" * 80)
print(f"""
Your understanding is correct!

- ANSWER NODES (终端节点 - 输出答案的节点): {len(answer_nodes)} nodes
  These contain "now we can answer" or \\boxed{{}}

- LEAF NODES (叶子节点 - 没有子节点): {len(leaf_nodes)} nodes
  These have no children (structural property)

These are DIFFERENT concepts:
  - {len(answer_and_leaf)} nodes are BOTH answer nodes AND leaf nodes
  - {len(answer_not_leaf)} answer nodes still have children (探索继续)
  - {len(leaf_not_answer)} leaf nodes don't have answers yet (推理未完成)
""")
