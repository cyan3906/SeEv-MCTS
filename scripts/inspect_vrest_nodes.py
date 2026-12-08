"""
Deep inspection of vrest tree nodes structure
"""

import pickle
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load vrest tree
tree_path = ROOT / "newoutputs/aime2026_deepseek_vrest/trees/1.tree.pkl"

print("=" * 80)
print("VREST NODES STRUCTURE")
print("=" * 80)

with open(tree_path, 'rb') as f:
    tree_dict = pickle.load(f)

print(f"\nLoaded: {tree_path}")

# Navigate to nodes
if 'tree' in tree_dict and 'nodes' in tree_dict['tree']:
    nodes = tree_dict['tree']['nodes']

    print(f"\nNodes type: {type(nodes).__name__}")

    if isinstance(nodes, dict):
        print(f"Total nodes: {len(nodes)}")

        # Sample first node
        node_ids = list(nodes.keys())
        print(f"\nSample node IDs: {node_ids[:5]}")

        if node_ids:
            first_id = node_ids[0]
            first_node = nodes[first_id]

            print(f"\n--- Node '{first_id}' structure ---")
            if isinstance(first_node, dict):
                for key, value in first_node.items():
                    value_type = type(value).__name__
                    if isinstance(value, (str, int, float, bool)):
                        print(f"  {key}: {value_type} = {value}")
                    elif isinstance(value, list):
                        print(f"  {key}: {value_type} (length: {len(value)})")
                        if value:
                            print(f"    First item: {value[0] if len(str(value[0])) < 50 else str(value[0])[:50]+'...'}")
                    elif isinstance(value, dict):
                        print(f"  {key}: {value_type} (keys: {list(value.keys())[:3]})")
                    else:
                        print(f"  {key}: {value_type}")

            # Check for children/edges
            print("\n--- Checking tree structure ---")
            if 'children' in first_node:
                print(f"  Node has 'children': {first_node['children']}")
            if 'parent' in first_node:
                print(f"  Node has 'parent': {first_node['parent']}")

    elif isinstance(nodes, list):
        print(f"Total nodes: {len(nodes)}")
        if nodes:
            print(f"\nFirst node structure:")
            first_node = nodes[0]
            for key, value in first_node.items():
                print(f"  {key}: {type(value).__name__}")

# Check rollouts
print("\n" + "=" * 80)
print("ROLLOUTS STRUCTURE")
print("=" * 80)

if 'rollouts' in tree_dict:
    rollouts = tree_dict['rollouts']
    print(f"Total rollouts: {len(rollouts)}")

    if rollouts:
        print(f"\nFirst rollout structure:")
        first_rollout = rollouts[0]
        for key, value in first_rollout.items():
            value_type = type(value).__name__
            if isinstance(value, (str, int, float, bool)):
                print(f"  {key}: {value_type} = {value}")
            elif isinstance(value, list):
                print(f"  {key}: {value_type} (length: {len(value)})")
            else:
                print(f"  {key}: {value_type}")

# Check meta
print("\n" + "=" * 80)
print("META INFORMATION")
print("=" * 80)

if 'meta' in tree_dict:
    meta = tree_dict['meta']
    print(f"Gold answer: {meta.get('gold', 'N/A')}")
    print(f"Question ID: {meta.get('id', 'N/A')}")

# Save structure to file
output_file = ROOT / "newoutputs/vrest_structure.txt"
with open(output_file, 'w', encoding='utf-8') as f:
    f.write("VREST Tree Structure\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Top-level keys: {list(tree_dict.keys())}\n\n")

    if 'tree' in tree_dict and 'nodes' in tree_dict['tree']:
        nodes = tree_dict['tree']['nodes']
        f.write(f"Total nodes: {len(nodes)}\n\n")

        if nodes:
            first_id = list(nodes.keys())[0]
            first_node = nodes[first_id]
            f.write(f"Sample node structure (ID: {first_id}):\n")
            f.write(json.dumps(first_node, indent=2, ensure_ascii=False))

print(f"\n[OK] Structure saved to: {output_file}")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
print("""
vrest uses dict-based tree format.
Key locations:
  - tree_dict['tree']['nodes'] = dict of all nodes
  - tree_dict['meta']['gold'] = gold answer
  - Each node is a dict with structure to be determined

Can create visualization from this dict structure.
""")
