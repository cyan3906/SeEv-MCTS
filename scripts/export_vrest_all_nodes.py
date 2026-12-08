"""
Export all 206 vrest nodes to detailed report
"""

import pickle
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load vrest tree
tree_path = ROOT / "newoutputs/aime2026_deepseek_vrest/trees/1.tree.pkl"

print("=" * 80)
print("EXPORTING ALL VREST NODES - Task 1")
print("=" * 80)

with open(tree_path, 'rb') as f:
    tree_dict = pickle.load(f)

nodes_list = tree_dict['tree']['nodes']
gold_answer = tree_dict['meta']['gold']

print(f"\nTotal nodes: {len(nodes_list)}")
print(f"Gold answer: {gold_answer}")

# Create detailed report
output_file = ROOT / "newoutputs/vrest_task1_all_nodes.json"

# Export as JSON for easy inspection
export_data = {
    'meta': {
        'task_id': 1,
        'gold_answer': gold_answer,
        'total_nodes': len(nodes_list),
        'question': tree_dict['meta']['question']
    },
    'nodes': []
}

for i, node in enumerate(nodes_list):
    node_info = {
        'index': i,
        'id': node['id'],
        'parent': node['parent'],
        'depth': node['depth'],
        'is_terminal': node['is_terminal'],
        'expanded': node['expanded'],
        'children_count': len(node.get('children', [])),
        'visit_count': node.get('N', 0),
        'Q_value': node.get('Q', 0.0),
        'r0': node.get('r0', 0.0),
        'r1': node.get('r1', 0.0),
        'created_phase': node.get('created_phase'),
        'created_at_rollout': node.get('created_at_rollout'),
        'has_question': node.get('question') is not None,
        'has_answer': node.get('answer') is not None,
        'question_preview': str(node.get('question', ''))[:200] if node.get('question') else None,
        'answer_preview': str(node.get('answer', ''))[:200] if node.get('answer') else None,
        'children_ids': node.get('children', [])
    }
    export_data['nodes'].append(node_info)

# Save JSON
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(export_data, f, indent=2, ensure_ascii=False)

print(f"\n[OK] Saved detailed JSON to: {output_file}")

# Create summary report
summary_file = ROOT / "newoutputs/vrest_task1_summary.txt"

with open(summary_file, 'w', encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("VREST Task 1 - All 206 Nodes Summary\n")
    f.write("=" * 80 + "\n\n")

    f.write(f"Gold Answer: {gold_answer}\n")
    f.write(f"Total Nodes: {len(nodes_list)}\n\n")

    # Statistics
    terminal_nodes = [n for n in nodes_list if n.get('is_terminal')]
    expanded_nodes = [n for n in nodes_list if n.get('expanded')]
    answer_nodes = [n for n in nodes_list if n.get('answer') is not None]

    f.write(f"Terminal nodes: {len(terminal_nodes)}\n")
    f.write(f"Expanded nodes: {len(expanded_nodes)}\n")
    f.write(f"Nodes with answers: {len(answer_nodes)}\n\n")

    # Depth distribution
    from collections import Counter
    depths = [n['depth'] for n in nodes_list]
    depth_counts = Counter(depths)

    f.write("Depth distribution:\n")
    for depth in sorted(depth_counts.keys()):
        f.write(f"  Depth {depth}: {depth_counts[depth]} nodes\n")

    f.write("\n" + "=" * 80 + "\n")
    f.write("SAMPLE NODES WITH ANSWERS (first 10)\n")
    f.write("=" * 80 + "\n\n")

    for i, node in enumerate(answer_nodes[:10]):
        f.write(f"\n--- Node {i+1} (ID: {node['id']}) ---\n")
        f.write(f"Depth: {node['depth']}\n")
        f.write(f"Terminal: {node.get('is_terminal')}\n")
        f.write(f"Answer: {str(node.get('answer', ''))[:300]}\n")

    f.write("\n" + "=" * 80 + "\n")
    f.write("ALL NODES LIST\n")
    f.write("=" * 80 + "\n\n")

    for i, node in enumerate(nodes_list):
        q_val = node.get('Q', 0.0)
        q_val = q_val if q_val is not None else 0.0
        f.write(f"{i:3d}. ID={node['id']:<10s} | Depth={node['depth']:2d} | ")
        f.write(f"Terminal={str(node.get('is_terminal')):<5s} | ")
        f.write(f"Expanded={str(node.get('expanded')):<5s} | ")
        f.write(f"Children={len(node.get('children', [])):2d} | ")
        f.write(f"Visits={node.get('N', 0):3d} | ")
        f.write(f"Q={q_val:6.3f} | ")
        f.write(f"Answer={'Yes' if node.get('answer') else 'No':<3s}\n")

print(f"[OK] Saved summary to: {summary_file}")

# Create CSV for easier analysis
csv_file = ROOT / "newoutputs/vrest_task1_nodes.csv"

import csv
with open(csv_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow([
        'Index', 'ID', 'Parent', 'Depth', 'Terminal', 'Expanded',
        'Children_Count', 'Visit_Count', 'Q_Value', 'Has_Answer',
        'Created_Phase', 'Created_Rollout'
    ])

    for i, node in enumerate(nodes_list):
        q_val = node.get('Q')
        q_val = q_val if q_val is not None else 0.0
        writer.writerow([
            i,
            node['id'],
            node['parent'] or 'ROOT',
            node['depth'],
            node.get('is_terminal', False),
            node.get('expanded', False),
            len(node.get('children', [])),
            node.get('N', 0),
            f"{q_val:.3f}",
            'Yes' if node.get('answer') else 'No',
            node.get('created_phase', ''),
            node.get('created_at_rollout', '')
        ])

print(f"[OK] Saved CSV to: {csv_file}")

print("\n" + "=" * 80)
print("EXPORT COMPLETE")
print("=" * 80)
print(f"""
Generated files:
  1. {output_file.name} - Full JSON with all node details
  2. {summary_file.name} - Text summary with statistics
  3. {csv_file.name} - CSV for Excel/analysis

All 206 nodes have been exported!
""")
