"""
Inspect v5.5 tree structure to understand node attributes
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Load a sample v5.5 tree
tree_path = ROOT / "newoutputs/aime2026_vpw_v5_5_deepseek_r6/trees/1.pkl"

print(f"Loading tree from: {tree_path}")
print("=" * 80)

try:
    with open(tree_path, 'rb') as f:
        root = pickle.load(f)
    print("[OK] Tree loaded successfully!")
except Exception as e:
    print(f"[ERROR] Error loading tree: {e}")
    sys.exit(1)

# Inspect root node
print("\n" + "=" * 80)
print("ROOT NODE ATTRIBUTES:")
print("=" * 80)

for attr in sorted(dir(root)):
    if not attr.startswith('_'):
        try:
            value = getattr(root, attr)
            if not callable(value):
                print(f"  {attr}: {type(value).__name__} = {str(value)[:100]}")
        except:
            pass

# Count nodes
def count_nodes(node, depth=0, max_depth=10):
    """Count total nodes and collect attributes."""
    if depth > max_depth:
        return 1, set()

    count = 1
    all_attrs = set(dir(node))

    if hasattr(node, 'children') and node.children:
        for child in node.children:
            child_count, child_attrs = count_nodes(child, depth + 1, max_depth)
            count += child_count
            all_attrs.update(child_attrs)

    return count, all_attrs

total_nodes, all_attrs = count_nodes(root)

print("\n" + "=" * 80)
print(f"TREE STATISTICS:")
print("=" * 80)
print(f"  Total nodes (up to depth 10): {total_nodes}")

# Check for common attributes
print("\n" + "=" * 80)
print("KEY ATTRIBUTES CHECK:")
print("=" * 80)

key_attrs = [
    'children', 'sub_answers', 'generation_source',
    '_r0', 'latest_activation_score', 'depth',
    'is_correct', 'answer', 'value'
]

for attr in key_attrs:
    has_it = hasattr(root, attr)
    if has_it:
        try:
            val = getattr(root, attr)
            print(f"  [+] {attr}: {type(val).__name__}")
        except:
            print(f"  [+] {attr}: (exists but error reading)")
    else:
        print(f"  [-] {attr}: NOT FOUND")

# Sample children structure
if hasattr(root, 'children') and root.children:
    print("\n" + "=" * 80)
    print(f"SAMPLE CHILD NODES (first 3):")
    print("=" * 80)

    for i, child in enumerate(root.children[:3]):
        print(f"\nChild {i+1}:")
        for attr in ['sub_answers', 'generation_source', 'depth', '_r0']:
            if hasattr(child, attr):
                val = getattr(child, attr)
                print(f"  {attr}: {str(val)[:100]}")

print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)
