"""
Check for hidden/unvisited nodes in v5.5 tree
- Nodes in reserve_pool (generated but not opened)
- Nodes with visited=False
- Compare node count in different traversal methods
"""

import pickle
import sys
from pathlib import Path
from collections import deque

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node

# Load tree
tree_path = ROOT / "newoutputs/aime2026_vpw_v5_5_deepseek_r6/trees/1.pkl"

print("=" * 80)
print("CHECKING FOR HIDDEN/UNVISITED NODES")
print("=" * 80)

with open(tree_path, 'rb') as f:
    root = pickle.load(f)

print(f"\nTree loaded from: {tree_path}")

# Method 1: BFS traversal via children (what we currently use)
def bfs_via_children(root):
    """Traverse tree using children links only."""
    visited = set()
    queue = deque([root])
    nodes = []

    while queue:
        node = queue.popleft()
        node_id = id(node)

        if node_id in visited:
            continue

        visited.add(node_id)
        nodes.append(node)

        if hasattr(node, 'children') and node.children:
            for child in node.children:
                if id(child) not in visited:
                    queue.append(child)

    return nodes

# Method 2: Check for nodes in reserve_pool
def find_reserve_nodes(root):
    """Find all nodes in reserve pools."""
    visited_main = set()
    queue = deque([root])
    reserve_nodes = []

    while queue:
        node = queue.popleft()
        node_id = id(node)

        if node_id in visited_main:
            continue

        visited_main.add(node_id)

        # Check reserve_pool
        if hasattr(node, 'reserve_pool') and node.reserve_pool:
            for reserve_node in node.reserve_pool:
                reserve_id = id(reserve_node)
                if reserve_id not in visited_main:
                    reserve_nodes.append(reserve_node)
                    visited_main.add(reserve_id)

        # Continue with children
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                if id(child) not in visited_main:
                    queue.append(child)

    return reserve_nodes

# Method 3: Check visited attribute
def check_visited_attribute(nodes):
    """Check how many nodes have visited=False."""
    unvisited = []
    for node in nodes:
        if hasattr(node, 'visited') and not node.visited:
            unvisited.append(node)
    return unvisited

# Execute checks
print("\n" + "=" * 80)
print("METHOD 1: BFS via children (current visualization method)")
print("=" * 80)

visible_nodes = bfs_via_children(root)
print(f"Visible nodes (via children): {len(visible_nodes)}")

print("\n" + "=" * 80)
print("METHOD 2: Check reserve_pool")
print("=" * 80)

reserve_nodes = find_reserve_nodes(root)
print(f"Nodes in reserve_pool: {len(reserve_nodes)}")

if reserve_nodes:
    print("\nSample reserve pool nodes:")
    for i, node in enumerate(reserve_nodes[:5]):
        gen_source = getattr(node, 'generation_source', 'unknown')
        has_answers = hasattr(node, 'sub_answers') and bool(node.sub_answers)
        print(f"  Reserve node {i+1}: type={gen_source}, has_answers={has_answers}")

print("\n" + "=" * 80)
print("METHOD 3: Check visited attribute")
print("=" * 80)

unvisited_nodes = check_visited_attribute(visible_nodes)
print(f"Unvisited nodes (visited=False): {len(unvisited_nodes)}")

if unvisited_nodes:
    print("\nSample unvisited nodes:")
    for i, node in enumerate(unvisited_nodes[:5]):
        gen_source = getattr(node, 'generation_source', 'unknown')
        has_children = hasattr(node, 'children') and bool(node.children)
        print(f"  Unvisited node {i+1}: type={gen_source}, has_children={has_children}")

# Check reserve pool statistics
print("\n" + "=" * 80)
print("RESERVE POOL STATISTICS")
print("=" * 80)

reserve_counts = []
reserve_opened_counts = []

for node in visible_nodes:
    if hasattr(node, 'reserve_pool'):
        reserve_counts.append(len(node.reserve_pool))
    if hasattr(node, 'reserve_opened_count'):
        reserve_opened_counts.append(node.reserve_opened_count)

print(f"Nodes with non-empty reserve_pool: {sum(1 for c in reserve_counts if c > 0)}")
print(f"Total nodes in all reserve pools: {sum(reserve_counts)}")
if reserve_opened_counts:
    print(f"Average reserve_opened_count: {sum(reserve_opened_counts)/len(reserve_opened_counts):.2f}")

# Summary
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

total_found = len(visible_nodes) + len(reserve_nodes)
print(f"""
Current visualization shows: {len(visible_nodes)} nodes
Hidden in reserve pools:     {len(reserve_nodes)} nodes
Unvisited (visited=False):   {len(unvisited_nodes)} nodes
---
Total nodes in tree:         {total_found} nodes
""")

if len(reserve_nodes) > 0:
    print("⚠️  WARNING: There ARE hidden nodes in reserve pools!")
    print("   These nodes are generated but not yet opened/expanded.")
    print("   Current visualization does NOT show these nodes.")
else:
    print("✓ No hidden nodes found. All generated nodes are visible.")

if len(unvisited_nodes) > 0:
    print(f"\n⚠️  WARNING: {len(unvisited_nodes)} nodes have visited=False")
    print("   But they are still in the tree structure (children links).")
else:
    print("\n✓ All visible nodes have visited=True")

print("\n" + "=" * 80)
