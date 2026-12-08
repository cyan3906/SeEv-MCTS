"""
Generate HTML visualization for vrest trees
vrest stores trees as dict/list format, not Python objects
"""

import pickle
import sys
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def extract_answer_from_text(text):
    """Extract numerical answer from text."""
    if not isinstance(text, str):
        return None

    # Try \boxed{}
    boxed = re.search(r'\\boxed\{([^}]+)\}', text)
    if boxed:
        answer_text = boxed.group(1)
    else:
        # Try "answer is N"
        answer_match = re.search(r'answer\s+is\s+(\d+)', text, re.IGNORECASE)
        if answer_match:
            answer_text = answer_match.group(1)
        else:
            # Last number
            numbers = re.findall(r'\b\d+\b', text)
            answer_text = numbers[-1] if numbers else None

    if answer_text:
        try:
            return int(re.sub(r'[^\d-]', '', answer_text))
        except:
            return None
    return None


def parse_vrest_tree(tree_path, gold_answer):
    """Parse vrest tree dict to visualization format."""

    # Load tree
    with open(tree_path, 'rb') as f:
        tree_dict = pickle.load(f)

    # Extract nodes
    nodes_list = tree_dict['tree']['nodes']

    # Build node lookup
    nodes_by_id = {node['id']: node for node in nodes_list}

    # Find root (node with parent=None)
    root_node = next((node for node in nodes_list if node['parent'] is None), None)
    if not root_node:
        raise ValueError("No root node found!")

    # Convert to visualization format
    vis_nodes = []
    vis_edges = []
    node_id_map = {}  # vrest_id -> vis_id

    # BFS traversal
    from collections import deque
    queue = deque([root_node])
    vis_id = 0

    type_counts = {}
    answer_count = 0
    correct_count = 0

    while queue:
        node = queue.popleft()
        vrest_id = node['id']

        if vrest_id in node_id_map:
            continue

        node_id_map[vrest_id] = vis_id

        # Determine node type (from created_phase or other attributes)
        node_type = node.get('created_phase', 'unknown')
        type_counts[node_type] = type_counts.get(node_type, 0) + 1

        # Check if it's an answer node (has answer or is_terminal)
        is_answer = node.get('is_terminal', False) and node.get('answer') is not None
        if is_answer:
            answer_count += 1

        # Check if contains correct answer
        has_correct = False
        answer_text = node.get('answer')
        if answer_text:
            extracted = extract_answer_from_text(answer_text)
            if extracted == gold_answer:
                has_correct = True
                correct_count += 1

        # Get answer preview
        answer_preview = None
        if answer_text:
            answer_preview = answer_text[:100]

        # Add node
        vis_nodes.append({
            'id': vis_id,
            'name': f'Node {vis_id}',
            'vrest_id': vrest_id,
            'type': node_type,
            'depth': node.get('depth', 0),
            'score': node.get('Q', 0.0),
            'visit_count': node.get('N', 0),
            'has_correct': has_correct,
            'is_terminal': node.get('is_terminal', False),
            'is_answer': is_answer,
            'expanded': node.get('expanded', False),
            'num_children': len(node.get('children', [])),
            'answer_preview': answer_preview
        })

        # Add children to queue and create edges
        for child_id in node.get('children', []):
            if child_id in nodes_by_id and child_id not in node_id_map:
                child_node = nodes_by_id[child_id]
                queue.append(child_node)
                # Edge will be added when child is processed

        # Add edge from parent
        if node['parent'] is not None and node['parent'] in node_id_map:
            parent_vis_id = node_id_map[node['parent']]
            vis_edges.append({
                'source': parent_vis_id,
                'target': vis_id
            })

        vis_id += 1

    statistics = {
        'total_nodes': len(vis_nodes),
        'total_edges': len(vis_edges),
        'type_counts': type_counts,
        'correct_count': correct_count,
        'answer_count': answer_count,
        'terminal_count': sum(1 for n in vis_nodes if n['is_terminal']),
        'expanded_count': sum(1 for n in vis_nodes if n['expanded'])
    }

    return vis_nodes, vis_edges, statistics


def generate_html(task_id, gold_answer, nodes, edges, statistics, output_path):
    """Generate HTML file with ECharts visualization."""

    graph_data = {
        'task_id': task_id,
        'model': 'vrest',
        'gold_answer': gold_answer,
        'statistics': statistics,
        'nodes': nodes,
        'edges': edges
    }

    html_template = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>vrest Search Tree - Task {task_id}</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        body {{
            margin: 0;
            padding: 20px;
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1800px;
            margin: 0 auto;
            background: white;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border-radius: 8px;
        }}
        h1 {{
            text-align: center;
            color: #333;
            margin-bottom: 10px;
        }}
        .stats {{
            text-align: center;
            color: #666;
            margin-bottom: 20px;
            font-size: 14px;
        }}
        .legend {{
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
        }}
        .legend-shape {{
            width: 16px;
            height: 16px;
        }}
        #chart {{
            width: 100%;
            height: 1200px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>vrest Search Tree Visualization - Task {task_id}</h1>
        <div class="stats" id="stats">Loading...</div>

        <div class="legend">
            <div class="legend-item">
                <div class="legend-shape" style="background: #2E86AB; border: 2px solid #FFD700; border-radius: 50%;"></div>
                <span>Contains correct answer ({gold_answer})</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #AAAAAA; border: 3px solid #00FF00; border-radius: 50%;"></div>
                <span>Answer node (is_terminal + has answer)</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #CCCCCC; border: 1px solid white; border-radius: 50%;"></div>
                <span>Terminal node</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #DDDDDD; border: 1px solid white;"></div>
                <span>Expanded node</span>
            </div>
        </div>

        <div id="chart"></div>
    </div>

    <script>
        const graphData = {graph_data_json};

        function renderTree(graphData) {{
            const stats = graphData.statistics;

            document.getElementById('stats').innerHTML = `
                <strong>Total nodes: ${{stats.total_nodes}}</strong> |
                Terminal: ${{stats.terminal_count || 0}} |
                Expanded: ${{stats.expanded_count || 0}} |
                <strong style="color: #00AA00;">Answer nodes: ${{stats.answer_count || 0}}</strong> |
                Contains correct: ${{stats.correct_count || 0}}
            `;

            const nodeMap = {{}};
            graphData.nodes.forEach(node => {{
                nodeMap[node.id] = {{
                    name: node.name,
                    value: node.score,
                    visit_count: node.visit_count,
                    type: node.type,
                    has_correct: node.has_correct,
                    is_terminal: node.is_terminal,
                    is_answer: node.is_answer,
                    expanded: node.expanded,
                    depth: node.depth,
                    answer_preview: node.answer_preview,
                    children: []
                }};
            }});

            graphData.edges.forEach(edge => {{
                const parent = nodeMap[edge.source];
                const child = nodeMap[edge.target];
                if (parent && child) {{
                    parent.children.push(child);
                }}
            }});

            const treeData = nodeMap[0];
            const chart = echarts.init(document.getElementById('chart'));

            const option = {{
                tooltip: {{
                    trigger: 'item',
                    formatter: function(params) {{
                        const data = params.data;
                        let html = '<div style="padding: 8px;">';
                        html += `<div style="margin: 4px 0;"><strong>${{data.name}}</strong></div>`;
                        html += `<div style="margin: 4px 0;">Type: <strong>${{data.type}}</strong></div>`;
                        html += `<div style="margin: 4px 0;">Depth: ${{data.depth}} | Visits: ${{data.visit_count}}</div>`;
                        html += `<div style="margin: 4px 0;">Q-value: ${{data.value.toFixed(3)}}</div>`;
                        html += `<div style="margin: 4px 0;">Terminal: ${{data.is_terminal ? 'Yes' : 'No'}} | Expanded: ${{data.expanded ? 'Yes' : 'No'}}</div>`;
                        html += `<div style="margin: 4px 0;">Answer node: <strong style="color: ${{data.is_answer ? '#00FF00' : '#999'}};">${{data.is_answer ? 'YES' : 'No'}}</strong></div>`;
                        if (data.has_correct) {{
                            html += `<div style="margin: 4px 0; color: #2E86AB; font-weight: bold;">Contains correct answer ({gold_answer})</div>`;
                        }}
                        if (data.answer_preview) {{
                            html += `<div style="margin-top: 8px; font-size: 10px; max-width: 300px; color: #666;">${{data.answer_preview}}</div>`;
                        }}
                        html += '</div>';
                        return html;
                    }}
                }},
                series: [{{
                    type: 'tree',
                    data: [treeData],
                    orient: 'TB',
                    top: '3%',
                    left: '3%',
                    bottom: '3%',
                    right: '3%',
                    initialTreeDepth: 3,
                    symbolSize: function(value, params) {{
                        if (params.data.has_correct) return 20;
                        if (params.data.is_answer) return 18;
                        if (params.data.is_terminal) return 14;
                        return 10;
                    }},
                    symbol: 'circle',
                    label: {{
                        show: true,
                        position: 'bottom',
                        fontSize: 8,
                        formatter: function(params) {{
                            const data = params.data;
                            let label = data.name;
                            if (data.is_answer) label = 'A ' + label;
                            if (data.has_correct) label += ' T';
                            return label;
                        }},
                        color: function(params) {{
                            if (params.data.is_answer) return '#00AA00';
                            if (params.data.has_correct) return '#0066CC';
                            return '#666';
                        }},
                        fontWeight: function(params) {{
                            if (params.data.is_answer || params.data.has_correct) return 'bold';
                            return 'normal';
                        }}
                    }},
                    leaves: {{
                        label: {{ show: true }}
                    }},
                    emphasis: {{
                        focus: 'descendant',
                        label: {{ show: true, fontSize: 10, fontWeight: 'bold' }}
                    }},
                    expandAndCollapse: true,
                    animationDuration: 550,
                    itemStyle: {{
                        color: function(params) {{
                            const data = params.data;
                            if (data.has_correct) return '#2E86AB';
                            if (data.is_terminal && !data.expanded) return '#AAAAAA';
                            if (data.expanded) return '#DDDDDD';
                            return '#EEEEEE';
                        }},
                        borderColor: function(params) {{
                            const data = params.data;
                            if (data.is_answer) return '#00FF00';
                            if (data.has_correct) return '#FFD700';
                            return 'white';
                        }},
                        borderWidth: function(params) {{
                            const data = params.data;
                            if (data.is_answer) return 3;
                            if (data.has_correct) return 2;
                            return 1;
                        }}
                    }},
                    lineStyle: {{ color: '#999', width: 1 }}
                }}]
            }};

            chart.setOption(option);
            window.addEventListener('resize', function() {{ chart.resize(); }});
        }}

        renderTree(graphData);
    </script>
</body>
</html>'''

    html_content = html_template.format(
        task_id=task_id,
        gold_answer=gold_answer,
        graph_data_json=json.dumps(graph_data, ensure_ascii=False)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"  -> Saved: {output_path}")


def main():
    """Generate vrest HTML visualization for Task 1."""

    task_id = 1
    tree_path = ROOT / f"newoutputs/aime2026_deepseek_vrest/trees/{task_id}.tree.pkl"

    if not tree_path.exists():
        print(f"Error: Tree file not found at {tree_path}")
        return

    # Load gold answer from tree
    with open(tree_path, 'rb') as f:
        tree_dict = pickle.load(f)
    gold_answer = tree_dict['meta']['gold']

    print("=" * 80)
    print(f"Generating vrest HTML Visualization - Task {task_id}")
    print("=" * 80)
    print(f"\nGold answer: {gold_answer}")
    print(f"Loading tree from: {tree_path}")

    # Parse tree
    nodes, edges, statistics = parse_vrest_tree(tree_path, gold_answer)

    print(f"\nParsed tree:")
    print(f"  Total nodes: {statistics['total_nodes']}")
    print(f"  Total edges: {statistics['total_edges']}")
    print(f"  Answer nodes: {statistics['answer_count']}")
    print(f"  Correct nodes: {statistics['correct_count']}")
    print(f"  Terminal nodes: {statistics['terminal_count']}")
    print(f"  Expanded nodes: {statistics['expanded_count']}")

    # Generate HTML
    output_path = ROOT / f"newoutputs/visualizations/vrest_task{task_id}_tree.html"
    generate_html(task_id, gold_answer, nodes, edges, statistics, output_path)

    print("\n" + "=" * 80)
    print("HTML visualization generated successfully!")
    print(f"Open in browser: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
