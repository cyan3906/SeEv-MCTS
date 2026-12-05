"""
Inspect v5.2 node attributes to better define diversity nodes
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

print("Root node attributes:")
print("-" * 80)
for attr in dir(root):
    if not attr.startswith('_'):
        try:
            value = getattr(root, attr)
            if not callable(value):
                print(f"{attr}: {type(value).__name__}")
                if attr in ['generation_source', 'depth', 'is_terminal']:
                    print(f"  -> {value}")
        except:
            pass

print("\n" + "=" * 80)
print("Sample of first few nodes:")
print("=" * 80)

nodes = [root]
visited = set()
for i, node in enumerate(nodes[:10]):
    if id(node) in visited:
        continue
    visited.add(id(node))

    print(f"\nNode {i}:")
    print(f"  Depth: {getattr(node, 'depth', 'N/A')}")
    print(f"  Children: {len(node.children) if hasattr(node, 'children') and node.children else 0}")
    print(f"  Terminal: {getattr(node, 'is_terminal', 'N/A')}")
    print(f"  Generation source: {getattr(node, 'generation_source', 'N/A')}")

    if hasattr(node, '_r0'):
        print(f"  Score (_r0): {node._r0:.3f}")
    if hasattr(node, '_r1'):
        print(f"  Score (_r1): {node._r1:.3f}")
    if hasattr(node, 'latest_activation_score'):
        print(f"  Activation score: {node.latest_activation_score:.3f}")

    if hasattr(node, 'children') and node.children:
        nodes.extend(node.children)

print("\n" + "=" * 80)
print("Generation source distribution:")
print("=" * 80)

from collections import Counter
sources = []

def collect_sources(node):
    if hasattr(node, 'generation_source'):
        sources.append(node.generation_source)
    if hasattr(node, 'children') and node.children:
        for child in node.children:
            collect_sources(child)

collect_sources(root)
source_counts = Counter(sources)

for source, count in source_counts.most_common():
    print(f"  {source}: {count}")
