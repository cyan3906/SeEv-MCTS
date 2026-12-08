"""
Inspect vrest tree dict structure
"""

import pickle
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load vrest tree (it's a dict, not a node object)
tree_path = ROOT / "newoutputs/aime2026_deepseek_vrest/trees/1.tree.pkl"

print("=" * 80)
print("VREST TREE STRUCTURE ANALYSIS")
print("=" * 80)

with open(tree_path, 'rb') as f:
    tree_dict = pickle.load(f)

print(f"\nLoaded from: {tree_path}")
print(f"Type: {type(tree_dict)}")

# Show top-level keys
print("\n" + "=" * 80)
print("TOP-LEVEL KEYS:")
print("=" * 80)

for key in tree_dict.keys():
    value = tree_dict[key]
    print(f"  {key}: {type(value).__name__}")

    # Show sample value for small items
    if isinstance(value, (str, int, float, bool)):
        print(f"    -> {value}")
    elif isinstance(value, list):
        print(f"    -> list with {len(value)} items")
        if value and len(value) > 0:
            print(f"       First item type: {type(value[0]).__name__}")
    elif isinstance(value, dict):
        print(f"    -> dict with keys: {list(value.keys())[:5]}")

# If there's a 'nodes' key, inspect it
if 'nodes' in tree_dict:
    print("\n" + "=" * 80)
    print("NODES STRUCTURE:")
    print("=" * 80)

    nodes = tree_dict['nodes']
    print(f"Total nodes: {len(nodes)}")

    if nodes:
        print("\nFirst node structure:")
        first_node = nodes[0] if isinstance(nodes, list) else list(nodes.values())[0]

        if isinstance(first_node, dict):
            for k, v in first_node.items():
                print(f"  {k}: {type(v).__name__}")
                if isinstance(v, (str, int, float, bool)):
                    print(f"    -> {v}")

# If there's an 'edges' key, inspect it
if 'edges' in tree_dict:
    print("\n" + "=" * 80)
    print("EDGES STRUCTURE:")
    print("=" * 80)

    edges = tree_dict['edges']
    print(f"Total edges: {len(edges)}")

    if edges and len(edges) > 0:
        print("\nFirst edge:")
        print(f"  {edges[0]}")

# Try to save as JSON for inspection
try:
    json_path = ROOT / "newoutputs/vrest_tree_sample.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(tree_dict, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Saved tree structure to: {json_path}")
    print("  You can open this file to see the full structure")
except Exception as e:
    print(f"\n✗ Could not save as JSON: {e}")

print("\n" + "=" * 80)
print("CONCLUSION:")
print("=" * 80)
print("""
vrest stores trees as DICT/JSON format, not as Python objects.
This requires a DIFFERENT parsing approach.

Need to:
1. Parse the dict structure
2. Extract nodes and edges
3. Convert to visualization format
""")
