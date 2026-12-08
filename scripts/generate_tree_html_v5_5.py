"""
Generate interactive HTML tree visualization for v5.5 tasks
Usage:
    python generate_tree_html_v5_5.py <task_id> [model]
    python generate_tree_html_v5_5.py all [model]

Examples:
    python generate_tree_html_v5_5.py 1 deepseek
    python generate_tree_html_v5_5.py 1 qwen30b
    python generate_tree_html_v5_5.py all deepseek
"""

import pickle
import sys
import json
import re
from pathlib import Path
from collections import deque

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "prompt_methods"))

# Import v5.5 node classes to enable pickle loading
try:
    from prompt_methods.mctsv8_vpw_v5_5 import node as v5_5_node
except ImportError as e:
    print(f"Warning: Could not import v5.5 node module: {e}")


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


def get_node_type(node):
    """Determine node type (normal, code, divgen)."""
    if hasattr(node, 'generation_source'):
        return node.generation_source
    return 'normal'


def is_terminal_node(node):
    """Check if node is a terminal node (leaf node - no children)."""
    return not (hasattr(node, 'children') and node.children)


def is_answer_node(node):
    """Check if node is an answer node (outputs final answer)."""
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


def has_correct_answer(node, gold_answer):
    """Check if node contains the correct answer."""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        for ans in node.sub_answers:
            if isinstance(ans, str):
                extracted = extract_answer_from_text(ans)
                if extracted == gold_answer:
                    return True
    return False


def get_answer_preview(node):
    """Get a preview of the node's answer."""
    if hasattr(node, 'sub_answers') and node.sub_answers:
        answer = node.sub_answers[0] if node.sub_answers else ""
        if isinstance(answer, str):
            # Truncate to first 100 chars
            preview = answer[:100].replace('\n', ' ')
            if len(answer) > 100:
                preview += "..."
            return preview
    return None


def parse_tree_to_graph(root, gold_answer):
    """Parse tree structure to graph data for visualization."""
    nodes = []
    edges = []
    node_map = {}

    # BFS traversal
    queue = deque([(root, 0, 0)])  # (node, node_id, depth)
    node_counter = 0

    type_counts = {'normal': 0, 'code': 0, 'divgen': 0}
    correct_count = 0
    answer_count = 0  # Count answer nodes

    while queue:
        node, node_id, depth = queue.popleft()

        if id(node) in node_map:
            continue

        node_map[id(node)] = node_id

        # Get node info
        node_type = get_node_type(node)
        is_terminal = is_terminal_node(node)  # Leaf node (no children)
        is_answer = is_answer_node(node)  # Answer node (outputs final answer)
        has_correct = has_correct_answer(node, gold_answer)
        answer_preview = get_answer_preview(node)
        num_children = len(node.children) if hasattr(node, 'children') and node.children else 0

        # Get score
        score = 0.0
        if hasattr(node, '_r0'):
            score = float(node._r0)
        elif hasattr(node, 'latest_activation_score'):
            score = float(node.latest_activation_score)

        # Update counts
        type_counts[node_type] = type_counts.get(node_type, 0) + 1
        if has_correct:
            correct_count += 1
        if is_answer:
            answer_count += 1

        # Add node
        nodes.append({
            'id': node_id,
            'name': f'Node {node_id}',
            'type': node_type,
            'depth': depth,
            'score': score,
            'has_correct': has_correct,
            'is_terminal': is_terminal,  # Leaf node (structural)
            'is_answer': is_answer,  # Answer node (semantic)
            'num_children': num_children,
            'answer_preview': answer_preview
        })

        # Add children
        if hasattr(node, 'children') and node.children:
            for child in node.children:
                if id(child) not in node_map:
                    node_counter += 1
                    queue.append((child, node_counter, depth + 1))
                    edges.append({
                        'source': node_id,
                        'target': node_counter
                    })

    statistics = {
        'total_nodes': len(nodes),
        'total_edges': len(edges),
        'type_counts': type_counts,
        'correct_count': correct_count,
        'answer_count': answer_count,  # Number of answer nodes
        'leaf_count': sum(1 for n in nodes if n['is_terminal'])  # Number of leaf nodes
    }

    return nodes, edges, statistics


def generate_html(task_id, model_name, gold_answer, nodes, edges, statistics, output_path):
    """Generate HTML file with ECharts visualization."""

    graph_data = {
        'task_id': task_id,
        'model': model_name,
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
    <title>v5.5 Search Tree - Task {task_id} ({model_name})</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        body {{
            margin: 0;
            padding: 20px;
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #f5f5f5;
        }}
        .container {{
            max-width: 1600px;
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
            gap: 30px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .legend-shape {{
            width: 20px;
            height: 20px;
        }}
        .legend-star {{
            clip-path: polygon(50% 0%, 61% 35%, 98% 35%, 68% 57%, 79% 91%, 50% 70%, 21% 91%, 32% 57%, 2% 35%, 39% 35%);
        }}
        #chart {{
            width: 100%;
            height: 1000px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>v5.5 Search Tree Visualization - Task {task_id} ({model_name})</h1>
        <div class="stats" id="stats">Loading...</div>

        <div class="legend">
            <div class="legend-item">
                <div class="legend-shape" style="background: #DDDDDD; border: 1px solid white; border-radius: 0;"></div>
                <span>Normal reasoning</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #999999; width: 0; height: 0; border-left: 10px solid transparent; border-right: 10px solid transparent; border-bottom: 17px solid #999999; border-radius: 0;"></div>
                <span>Code generation</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape legend-star" style="background: #FF8C00;"></div>
                <span>Diversity node (divgen)</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #2E86AB; border: 2px solid #FFD700; border-radius: 50%;"></div>
                <span>Contains correct answer ({gold_answer})</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #AAAAAA; border: 3px solid #00FF00; border-radius: 50%;"></div>
                <span>Answer node (outputs final answer)</span>
            </div>
            <div class="legend-item">
                <div class="legend-shape" style="background: #CCCCCC; border: 1px solid white; border-radius: 50%;"></div>
                <span>Leaf node (no children)</span>
            </div>
        </div>

        <div id="chart"></div>
    </div>

    <script>
        // Embedded graph data
        const graphData = {graph_data_json};

        // Render tree
        renderTree(graphData);

        function renderTree(graphData) {{
            // Update stats
            const stats = graphData.statistics;
            const correctNodes = graphData.nodes.filter(n => n.has_correct).length;

            document.getElementById('stats').innerHTML = `
                Total nodes: ${{stats.total_nodes}} |
                Normal: ${{stats.type_counts.normal || 0}} |
                Code: ${{stats.type_counts.code || 0}} |
                Diversity: ${{stats.type_counts.divgen || 0}} |
                <strong>Answer nodes: ${{stats.answer_count || 0}}</strong> |
                Leaf nodes: ${{stats.leaf_count || 0}} |
                Contains correct answer: ${{correctNodes}}
            `;

            // Convert to ECharts tree format
            const nodeMap = {{}};
            graphData.nodes.forEach(node => {{
                nodeMap[node.id] = {{
                    name: node.name,
                    value: node.score,
                    type: node.type,
                    has_correct: node.has_correct,
                    is_terminal: node.is_terminal,  // Leaf node
                    is_answer: node.is_answer,  // Answer node
                    depth: node.depth,
                    answer_preview: node.answer_preview,
                    num_children: node.num_children,
                    children: []
                }};
            }});

            // Build tree structure
            graphData.edges.forEach(edge => {{
                const parent = nodeMap[edge.source];
                const child = nodeMap[edge.target];
                if (parent && child) {{
                    parent.children.push(child);
                }}
            }});

            const treeData = nodeMap[0];

            // Initialize ECharts
            const chart = echarts.init(document.getElementById('chart'));

            const option = {{
                tooltip: {{
                    trigger: 'item',
                    formatter: function(params) {{
                        const data = params.data;
                        let html = '<div style="padding: 8px;">';
                        html += `<div style="margin: 4px 0;"><strong>${{data.name}}</strong></div>`;
                        html += `<div style="margin: 4px 0;">Type: <strong>${{data.type}}</strong></div>`;
                        html += `<div style="margin: 4px 0;">Depth: ${{data.depth}}</div>`;
                        html += `<div style="margin: 4px 0;">Score: ${{data.value.toFixed(3)}}</div>`;
                        html += `<div style="margin: 4px 0;">Leaf node: ${{data.is_terminal ? 'Yes' : 'No'}}</div>`;
                        html += `<div style="margin: 4px 0;">Answer node: <strong style="color: ${{data.is_answer ? '#00FF00' : '#999'}};">${{data.is_answer ? 'YES' : 'No'}}</strong></div>`;
                        if (data.has_correct) {{
                            html += `<div style="margin: 4px 0; color: #2E86AB; font-weight: bold;">✓ Contains correct answer ({gold_answer})</div>`;
                        }}
                        if (data.answer_preview) {{
                            html += `<div style="margin-top: 8px; font-size: 11px; max-width: 300px; color: #666;">${{data.answer_preview}}</div>`;
                        }}
                        html += '</div>';
                        return html;
                    }}
                }},
                series: [{{
                    type: 'tree',
                    data: [treeData],
                    orient: 'TB',
                    top: '5%',
                    left: '5%',
                    bottom: '5%',
                    right: '5%',
                    initialTreeDepth: -1,
                    symbolSize: function(value, params) {{
                        // Larger size for correct answers
                        if (params.data.has_correct) {{
                            return 24;
                        }}
                        // Slightly larger for diversity nodes
                        if (params.data.type === 'divgen') {{
                            return 20;
                        }}
                        // Medium for terminal and code nodes
                        if (params.data.is_terminal || params.data.type === 'code') {{
                            return 16;
                        }}
                        // Smaller for normal reasoning nodes
                        return 14;
                    }},
                    symbol: function(value, params) {{
                        const data = params.data;

                        // Terminal nodes: circle (highest priority)
                        if (data.is_terminal) {{
                            return 'circle';
                        }}

                        // Diversity nodes: star
                        if (data.type === 'divgen') {{
                            return 'path://M150 0 L180 90 L270 90 L195 150 L225 240 L150 180 L75 240 L105 150 L30 90 L120 90 Z';
                        }}

                        // Code generation nodes: triangle
                        if (data.type === 'code') {{
                            return 'triangle';
                        }}

                        // Normal nodes: rectangle (square)
                        if (data.type === 'normal') {{
                            return 'rect';
                        }}

                        // Default: circle
                        return 'circle';
                    }},
                    label: {{
                        show: true,
                        position: 'bottom',
                        verticalAlign: 'top',
                        align: 'center',
                        fontSize: 9,
                        formatter: function(params) {{
                            const data = params.data;
                            let label = data.name;

                            // Add markers for special nodes
                            if (data.is_answer) {{
                                label = '✓ ' + label;  // Answer node marker
                            }}
                            if (data.has_correct) {{
                                label += ' 🎯';  // Correct answer marker
                            }}

                            return label;
                        }},
                        color: function(params) {{
                            const data = params.data;
                            if (data.is_answer) {{
                                return '#00AA00';  // Green for answer nodes
                            }}
                            if (data.has_correct) {{
                                return '#0066CC';  // Blue for correct nodes
                            }}
                            return '#666';
                        }},
                        fontWeight: function(params) {{
                            const data = params.data;
                            if (data.is_answer || data.has_correct) {{
                                return 'bold';
                            }}
                            return 'normal';
                        }}
                    }},
                    leaves: {{
                        label: {{
                            show: true,
                            formatter: function(params) {{
                                const data = params.data;
                                let label = data.name;

                                if (data.is_answer) {{
                                    label = '✓ ' + label;
                                }}
                                if (data.has_correct) {{
                                    label += ' 🎯';
                                }}

                                return label;
                            }}
                        }}
                    }},
                    emphasis: {{
                        focus: 'descendant',
                        label: {{
                            show: true,
                            fontSize: 11,
                            fontWeight: 'bold'
                        }}
                    }},
                    expandAndCollapse: true,
                    animationDuration: 550,
                    animationDurationUpdate: 750,
                    itemStyle: {{
                        color: function(params) {{
                            const data = params.data;

                            // Correct answer nodes: dark blue
                            if (data.has_correct) {{
                                return '#2E86AB';
                            }}

                            // Leaf nodes (no correct answer): medium gray
                            if (data.is_terminal && !data.is_answer) {{
                                return '#AAAAAA';
                            }}

                            // Code generation nodes: medium-dark gray
                            if (data.type === 'code') {{
                                return '#999999';
                            }}

                            // Diversity nodes: orange
                            if (data.type === 'divgen') {{
                                return '#FF8C00';
                            }}

                            // Normal reasoning nodes: light gray
                            return '#DDDDDD';
                        }},
                        borderColor: function(params) {{
                            const data = params.data;

                            // Green border for answer nodes (highest priority)
                            if (data.is_answer) {{
                                return '#00FF00';
                            }}

                            // Gold border for correct answer nodes
                            if (data.has_correct) {{
                                return '#FFD700';
                            }}

                            return 'white';
                        }},
                        borderWidth: function(params) {{
                            const data = params.data;

                            // Thicker border for answer nodes
                            if (data.is_answer) {{
                                return 3;
                            }}

                            // Thick border for correct answer nodes
                            if (data.has_correct) {{
                                return 2;
                            }}

                            return 1;
                        }}
                    }},
                    lineStyle: {{
                        color: '#999',
                        width: 1.5
                    }}
                }}]
            }};

            chart.setOption(option);

            // Resize handler
            window.addEventListener('resize', function() {{
                chart.resize();
            }});
        }}
    </script>
</body>
</html>'''

    html_content = html_template.format(
        task_id=task_id,
        model_name=model_name,
        gold_answer=gold_answer,
        graph_data_json=json.dumps(graph_data, ensure_ascii=False)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"  -> Saved: {output_path}")


def load_gold_answer(task_id):
    """Load gold answer for the given task."""
    aime_data_path = ROOT / "data/AIME2026/aime2026.jsonl"

    if not aime_data_path.exists():
        print(f"Warning: AIME data file not found at {aime_data_path}")
        return None

    with open(aime_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            problem = json.loads(line)
            if problem.get('id') == task_id:
                answer = problem.get('answer') or problem.get('gold')
                if answer:
                    try:
                        return int(answer)
                    except:
                        return answer

    return None


def process_task(task_id, model_name):
    """Process a single task."""
    # Load gold answer
    gold_answer = load_gold_answer(task_id)
    if gold_answer is None:
        print(f"  Warning: Could not load gold answer for task {task_id}")
        gold_answer = "Unknown"

    # Determine tree path based on model
    if model_name == "deepseek":
        tree_path = ROOT / f"newoutputs/aime2026_vpw_v5_5_deepseek_r6/trees/{task_id}.pkl"
    elif model_name == "qwen30b":
        tree_path = ROOT / f"newoutputs/aime2026_vpw_v5_5_qwen30b_r6/trees/{task_id}.pkl"
    else:
        print(f"  Error: Unknown model '{model_name}'. Use 'deepseek' or 'qwen30b'")
        return False

    if not tree_path.exists():
        print(f"  Error: Tree file not found at {tree_path}")
        return False

    # Load tree
    try:
        with open(tree_path, 'rb') as f:
            root = pickle.load(f)
    except Exception as e:
        print(f"  Error loading tree: {e}")
        return False

    # Parse tree to graph
    nodes, edges, statistics = parse_tree_to_graph(root, gold_answer if isinstance(gold_answer, int) else None)

    # Generate HTML
    output_path = ROOT / f"newoutputs/visualizations/v5_5_{model_name}_task{task_id}_tree.html"
    generate_html(task_id, model_name, gold_answer, nodes, edges, statistics, output_path)

    return True


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python generate_tree_html_v5_5.py <task_id> [model]")
        print("  python generate_tree_html_v5_5.py all [model]")
        print("\nExamples:")
        print("  python generate_tree_html_v5_5.py 1 deepseek")
        print("  python generate_tree_html_v5_5.py 1 qwen30b")
        print("  python generate_tree_html_v5_5.py all deepseek")
        sys.exit(1)

    task_arg = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "deepseek"

    if model_name not in ["deepseek", "qwen30b"]:
        print(f"Error: Invalid model '{model_name}'. Use 'deepseek' or 'qwen30b'")
        sys.exit(1)

    print("=" * 80)
    print(f"Generating v5.5 HTML Visualizations ({model_name})")
    print("=" * 80)

    if task_arg.lower() == "all":
        # Process all tasks
        success_count = 0
        for task_id in range(1, 31):
            print(f"\nTask {task_id} (gold={load_gold_answer(task_id)})...")
            if process_task(task_id, model_name):
                success_count += 1

        print("\n" + "=" * 80)
        print(f"Generated {success_count} HTML visualizations")
        print("=" * 80)
    else:
        # Process single task
        try:
            task_id = int(task_arg)
        except ValueError:
            print(f"Error: task_id must be an integer or 'all', got '{task_arg}'")
            sys.exit(1)

        print(f"\nTask {task_id} (gold={load_gold_answer(task_id)})...")
        if process_task(task_id, model_name):
            print("\n" + "=" * 80)
            print("HTML visualization generated successfully!")
            output_path = ROOT / f"newoutputs/visualizations/v5_5_{model_name}_task{task_id}_tree.html"
            print(f"Open in browser: {output_path}")
            print("=" * 80)
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
