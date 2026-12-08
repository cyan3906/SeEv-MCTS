"""
Deep inspection of v5.5 node types and attributes
Check all possible node types in the tree
"""

import pickle
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Import v5.5 node classes
from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node

# Load a sample tree
tree_path = ROOT / "newoutputs/aime2026_vpw_v5_5_deepseek_r6/trees/1.pkl"

print(f"Loading tree from: {tree_path}")
print("=" * 80)

with open(tree_path, 'rb') as f:
    root = pickle.load(f)

print("[OK] Tree loaded\n")

# Collect all nodes
all_nodes = []

def collect_nodes(node, depth=0):
    """Recursively collect all nodes."""
    all_nodes.append(node)
    if hasattr(node, 'children') and node.children:
        for child in node.children:
            collect_nodes(child, depth + 1)

collect_nodes(root)

print(f"Total nodes collected: {len(all_nodes)}\n")

# Analyze generation_source values
print("=" * 80)
print("1. GENERATION_SOURCE VALUES:")
print("=" * 80)

generation_sources = []
for node in all_nodes:
    if hasattr(node, 'generation_source'):
        generation_sources.append(node.generation_source)
    else:
        generation_sources.append(None)

source_counts = Counter(generation_sources)
for source, count in source_counts.most_common():
    print(f"  {source}: {count} nodes ({count/len(all_nodes)*100:.1f}%)")

# Check for code-related attributes
print("\n" + "=" * 80)
print("2. CODE-RELATED ATTRIBUTES:")
print("=" * 80)

code_check_values = []
for node in all_nodes:
    if hasattr(node, 'code_check'):
        code_check_values.append(node.code_check is not None)
    else:
        code_check_values.append(None)

code_count = sum(1 for v in code_check_values if v)
print(f"  Nodes with code_check != None: {code_count}")

# Sample nodes with code_check
print("\n  Sample nodes with code_check:")
for i, node in enumerate(all_nodes[:10]):
    if hasattr(node, 'code_check'):
        print(f"    Node {i}: generation_source={getattr(node, 'generation_source', 'N/A')}, code_check={node.code_check is not None}")

# Check terminal nodes
print("\n" + "=" * 80)
print("3. TERMINAL (LEAF) NODES:")
print("=" * 80)

terminal_count = sum(1 for n in all_nodes if not (hasattr(n, 'children') and n.children))
print(f"  Terminal nodes: {terminal_count} ({terminal_count/len(all_nodes)*100:.1f}%)")
print(f"  Non-terminal nodes: {len(all_nodes) - terminal_count} ({(len(all_nodes) - terminal_count)/len(all_nodes)*100:.1f}%)")

# Cross-tabulation: generation_source vs terminal
print("\n  Cross-tabulation (generation_source vs terminal):")
for source in source_counts.keys():
    if source is None:
        continue
    terminal_in_source = sum(1 for n in all_nodes
                            if hasattr(n, 'generation_source')
                            and n.generation_source == source
                            and not (hasattr(n, 'children') and n.children))
    non_terminal_in_source = sum(1 for n in all_nodes
                                if hasattr(n, 'generation_source')
                                and n.generation_source == source
                                and (hasattr(n, 'children') and n.children))
    print(f"    {source}: {terminal_in_source} terminal, {non_terminal_in_source} non-terminal")

# Check for other type-related attributes
print("\n" + "=" * 80)
print("4. OTHER TYPE-RELATED ATTRIBUTES:")
print("=" * 80)

type_attrs = ['node_type', 'type', 'is_code', 'is_diversity', 'verified']
for attr in type_attrs:
    count = sum(1 for n in all_nodes if hasattr(n, attr))
    if count > 0:
        print(f"  {attr}: {count} nodes have this attribute")
        # Sample values
        sample_node = next((n for n in all_nodes if hasattr(n, attr)), None)
        if sample_node:
            print(f"    Sample value: {getattr(sample_node, attr)}")

# Check sub_question_types
print("\n" + "=" * 80)
print("5. SUB_QUESTION_TYPES (might indicate code):")
print("=" * 80)

sub_q_types = []
for node in all_nodes:
    if hasattr(node, 'sub_question_types') and node.sub_question_types:
        sub_q_types.extend(node.sub_question_types)

if sub_q_types:
    type_counts = Counter(sub_q_types)
    print("  Sub-question types found:")
    for qtype, count in type_counts.most_common():
        print(f"    {qtype}: {count}")
else:
    print("  No sub_question_types found")

# Check all unique attribute names
print("\n" + "=" * 80)
print("6. ALL UNIQUE ATTRIBUTES ACROSS NODES:")
print("=" * 80)

all_attrs = set()
for node in all_nodes:
    all_attrs.update(attr for attr in dir(node) if not attr.startswith('_'))

print(f"  Total unique attributes: {len(all_attrs)}")
print("\n  Potentially type-related attributes:")
type_related = [attr for attr in sorted(all_attrs)
                if any(keyword in attr.lower()
                      for keyword in ['type', 'code', 'gen', 'source', 'diversity', 'verify'])]
for attr in type_related:
    print(f"    - {attr}")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)
