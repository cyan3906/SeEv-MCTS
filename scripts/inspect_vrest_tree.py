"""
Inspect vrest tree structure
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Try to import all possible node modules
node_modules = []
try:
    from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node
    node_modules.append('v5_5')
except:
    pass

try:
    from prompt_methods.mctsv8_vpw_v5_2 import node as v5_2_node
    node_modules.append('v5_2')
except:
    pass

print(f"Available node modules: {node_modules}")

# Load vrest tree
tree_path = ROOT / "newoutputs/aime2026_deepseek_vrest/trees/1.tree.pkl"

print(f"\nLoading tree from: {tree_path}")
print("=" * 80)

try:
    with open(tree_path, 'rb') as f:
        root = pickle.load(f)
    print("[OK] Tree loaded successfully!")
except Exception as e:
    print(f"[ERROR] Failed to load: {e}")
    sys.exit(1)

# Inspect root node
print("\n" + "=" * 80)
print("ROOT NODE TYPE:")
print("=" * 80)
print(f"  Class: {type(root)}")
print(f"  Module: {type(root).__module__}")
print(f"  Class name: {type(root).__name__}")

# Check key attributes
print("\n" + "=" * 80)
print("KEY ATTRIBUTES:")
print("=" * 80)

key_attrs = ['children', 'sub_answers', 'generation_source', 'visited',
             'reserve_pool', 'depth', 'is_terminal']

for attr in key_attrs:
    if hasattr(root, attr):
        val = getattr(root, attr)
        print(f"  [+] {attr}: {type(val).__name__}")
    else:
        print(f"  [-] {attr}: NOT FOUND")

# Count nodes
def count_nodes(node, depth=0, max_depth=10):
    if depth > max_depth:
        return 1
    count = 1
    if hasattr(node, 'children') and node.children:
        for child in node.children:
            count += count_nodes(child, depth + 1, max_depth)
    return count

total = count_nodes(root)
print(f"\n  Total nodes (up to depth 10): {total}")

# Check generation_source values
print("\n" + "=" * 80)
print("GENERATION_SOURCE VALUES:")
print("=" * 80)

all_nodes = []
def collect(node):
    all_nodes.append(node)
    if hasattr(node, 'children') and node.children:
        for child in node.children:
            collect(child)

collect(root)

from collections import Counter
sources = []
for node in all_nodes:
    if hasattr(node, 'generation_source'):
        sources.append(node.generation_source)

source_counts = Counter(sources)
for src, cnt in source_counts.most_common():
    print(f"  {src}: {cnt}")

print("\n" + "=" * 80)
print("CONCLUSION:")
print("=" * 80)
print(f"""
vrest uses: {type(root).__module__}
Node class: {type(root).__name__}
Total nodes: {len(all_nodes)}

This tree CAN be visualized using the v5.5 script
(or needs adaptation if it's a different node class)
""")
