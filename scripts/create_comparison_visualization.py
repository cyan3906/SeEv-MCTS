"""
Create comparison visualization of v5.2 vs BG-MCTS
Focus on answer coverage and selection success rate
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np

# Data from our analysis
data = {
    'v5_2': {
        'coverage': 86.7,  # 26/30
        'accuracy': 73.3,  # 22/30
        'selection_success': 84.6,  # 22/26
        'name': 'v5.2 (Ours)',
        'color_main': '#2E86AB',
        'color_correct': '#FFD700'
    },
    'bgmcts': {
        'coverage': 73.3,  # 22/30
        'accuracy': 16.7,  # 5/30
        'selection_success': 22.8,  # 5/22
        'name': 'BG-MCTS',
        'color_main': '#A23B72',
        'color_correct': '#90EE90'
    }
}


def create_comparison_figure():
    """Create a comprehensive comparison figure."""

    fig = plt.figure(figsize=(16, 10))

    # Create subplots
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    ax1 = fig.add_subplot(gs[0, :])  # Top: comparison bars
    ax2 = fig.add_subplot(gs[1, 0])  # Bottom left: v5.2
    ax3 = fig.add_subplot(gs[1, 1])  # Bottom right: BG-MCTS

    # ============ Top: Comparison bars ============
    metrics = ['Answer Coverage\n(Found correct answer)',
               'Final Accuracy\n(Selected correct answer)',
               'Selection Success\n(Correct when found)']

    v5_2_values = [data['v5_2']['coverage'], data['v5_2']['accuracy'], data['v5_2']['selection_success']]
    bgmcts_values = [data['bgmcts']['coverage'], data['bgmcts']['accuracy'], data['bgmcts']['selection_success']]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax1.bar(x - width/2, v5_2_values, width, label='v5.2 (Ours)',
                    color=data['v5_2']['color_main'], alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax1.bar(x + width/2, bgmcts_values, width, label='BG-MCTS',
                    color=data['bgmcts']['color_main'], alpha=0.8, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax1.set_ylabel('Percentage (%)', fontsize=13, fontweight='bold')
    ax1.set_title('Performance Comparison: v5.2 vs BG-MCTS on AIME 2026',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=12)
    ax1.legend(fontsize=12, loc='upper right', framealpha=0.95)
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.axhline(y=50, color='gray', linestyle=':', alpha=0.5)

    # ============ Bottom Left: v5.2 Sankey-style ============
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis('off')

    # Title
    ax2.text(5, 9.5, 'v5.2: High Coverage + High Selection',
            ha='center', fontsize=13, fontweight='bold')

    # Stage 1: Search (30 problems)
    rect1 = FancyBboxPatch((1, 7), 2, 1.5, boxstyle="round,pad=0.1",
                          facecolor='lightgray', edgecolor='black', linewidth=2)
    ax2.add_patch(rect1)
    ax2.text(2, 7.75, '30\nProblems', ha='center', va='center', fontsize=11, fontweight='bold')

    # Arrow 1
    arrow1 = FancyArrowPatch((3, 7.75), (4.5, 7.75), arrowstyle='->',
                            mutation_scale=30, linewidth=3, color=data['v5_2']['color_main'])
    ax2.add_patch(arrow1)
    ax2.text(3.75, 8.3, '86.7%', ha='center', fontsize=10, fontweight='bold',
            color=data['v5_2']['color_main'])

    # Stage 2: Coverage (26 found)
    rect2 = FancyBboxPatch((4.5, 7), 2, 1.5, boxstyle="round,pad=0.1",
                          facecolor=data['v5_2']['color_main'], alpha=0.3,
                          edgecolor='black', linewidth=2)
    ax2.add_patch(rect2)
    ax2.text(5.5, 7.75, '26\nFound', ha='center', va='center', fontsize=11, fontweight='bold')

    # Arrow 2
    arrow2 = FancyArrowPatch((6.5, 7.75), (7.5, 7.75), arrowstyle='->',
                            mutation_scale=30, linewidth=3, color=data['v5_2']['color_correct'])
    ax2.add_patch(arrow2)
    ax2.text(7, 8.3, '84.6%', ha='center', fontsize=10, fontweight='bold',
            color='darkgreen')

    # Stage 3: Final (22 correct)
    rect3 = FancyBboxPatch((7.5, 7), 1.5, 1.5, boxstyle="round,pad=0.1",
                          facecolor=data['v5_2']['color_correct'], alpha=0.6,
                          edgecolor='black', linewidth=2)
    ax2.add_patch(rect3)
    ax2.text(8.25, 7.75, '22\nCorrect', ha='center', va='center', fontsize=11, fontweight='bold')

    # Missed paths
    # 4 never found
    arrow_miss1 = FancyArrowPatch((3, 7.2), (4.5, 5.5), arrowstyle='->',
                                 mutation_scale=20, linewidth=2, color='red', linestyle='--', alpha=0.5)
    ax2.add_patch(arrow_miss1)
    ax2.text(3.5, 6, '13.3%\n4 missed', ha='center', fontsize=9, color='red')

    # 4 found but not selected
    arrow_miss2 = FancyArrowPatch((6.5, 7.2), (7.5, 5.5), arrowstyle='->',
                                 mutation_scale=20, linewidth=2, color='orange', linestyle='--', alpha=0.5)
    ax2.add_patch(arrow_miss2)
    ax2.text(6.8, 6, '15.4%\n4 wrong', ha='center', fontsize=9, color='orange')

    # Summary box
    summary_box = FancyBboxPatch((1, 4.5), 8, 1.2, boxstyle="round,pad=0.1",
                                facecolor='lightyellow', edgecolor='black', linewidth=1)
    ax2.add_patch(summary_box)
    ax2.text(5, 5.3, 'Key: Strong search (86.7%) + Accurate selection (84.6%)',
            ha='center', va='center', fontsize=10, fontweight='bold')
    ax2.text(5, 4.8, 'Result: 73.3% final accuracy',
            ha='center', va='center', fontsize=10, style='italic')

    # ============ Bottom Right: BG-MCTS Sankey-style ============
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis('off')

    # Title
    ax3.text(5, 9.5, 'BG-MCTS: Good Coverage but Poor Selection',
            ha='center', fontsize=13, fontweight='bold')

    # Stage 1: Search (30 problems)
    rect1 = FancyBboxPatch((1, 7), 2, 1.5, boxstyle="round,pad=0.1",
                          facecolor='lightgray', edgecolor='black', linewidth=2)
    ax3.add_patch(rect1)
    ax3.text(2, 7.75, '30\nProblems', ha='center', va='center', fontsize=11, fontweight='bold')

    # Arrow 1
    arrow1 = FancyArrowPatch((3, 7.75), (4.5, 7.75), arrowstyle='->',
                            mutation_scale=30, linewidth=3, color=data['bgmcts']['color_main'])
    ax3.add_patch(arrow1)
    ax3.text(3.75, 8.3, '73.3%', ha='center', fontsize=10, fontweight='bold',
            color=data['bgmcts']['color_main'])

    # Stage 2: Coverage (22 found)
    rect2 = FancyBboxPatch((4.5, 7), 2, 1.5, boxstyle="round,pad=0.1",
                          facecolor=data['bgmcts']['color_main'], alpha=0.3,
                          edgecolor='black', linewidth=2)
    ax3.add_patch(rect2)
    ax3.text(5.5, 7.75, '22\nFound', ha='center', va='center', fontsize=11, fontweight='bold')

    # Arrow 2 (much thinner - only 22.8% success)
    arrow2 = FancyArrowPatch((6.5, 7.75), (7.5, 7.75), arrowstyle='->',
                            mutation_scale=30, linewidth=3, color='red', alpha=0.7)
    ax3.add_patch(arrow2)
    ax3.text(7, 8.3, '22.8%', ha='center', fontsize=10, fontweight='bold',
            color='red')

    # Stage 3: Final (5 correct)
    rect3 = FancyBboxPatch((7.5, 7), 1.5, 1.5, boxstyle="round,pad=0.1",
                          facecolor=data['bgmcts']['color_correct'], alpha=0.6,
                          edgecolor='black', linewidth=2)
    ax3.add_patch(rect3)
    ax3.text(8.25, 7.75, '5\nCorrect', ha='center', va='center', fontsize=11, fontweight='bold')

    # Missed paths
    # 8 never found
    arrow_miss1 = FancyArrowPatch((3, 7.2), (4.5, 5.5), arrowstyle='->',
                                 mutation_scale=20, linewidth=2, color='red', linestyle='--', alpha=0.5)
    ax3.add_patch(arrow_miss1)
    ax3.text(3.5, 6, '26.7%\n8 missed', ha='center', fontsize=9, color='red')

    # 17 found but not selected (!)
    arrow_miss2 = FancyArrowPatch((6.5, 7.2), (7.5, 5.5), arrowstyle='->',
                                 mutation_scale=20, linewidth=3, color='darkred', linestyle='--', alpha=0.7)
    ax3.add_patch(arrow_miss2)
    ax3.text(6.8, 6, '77.2%\n17 WRONG!', ha='center', fontsize=9, color='darkred', fontweight='bold')

    # Summary box
    summary_box = FancyBboxPatch((1, 4.5), 8, 1.2, boxstyle="round,pad=0.1",
                                facecolor='#FFE5E5', edgecolor='black', linewidth=1)
    ax3.add_patch(summary_box)
    ax3.text(5, 5.3, 'Problem: Search finds answers (73.3%) but selection FAILS (22.8%)',
            ha='center', va='center', fontsize=10, fontweight='bold', color='darkred')
    ax3.text(5, 4.8, 'Result: Only 16.7% final accuracy',
            ha='center', va='center', fontsize=10, style='italic')

    plt.suptitle('Answer Coverage vs Selection Success: Why v5.2 Outperforms BG-MCTS',
                fontsize=18, fontweight='bold', y=0.98)

    return fig


# Generate figure
fig = create_comparison_figure()
output_path = "D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev/newoutputs/visualizations/comparison_v5_2_vs_bgmcts.png"

import os
os.makedirs(os.path.dirname(output_path), exist_ok=True)

plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved comparison figure to: {output_path}")
plt.close()

print("\nVisualization complete!")
print("=" * 80)
print("Key insights visualized:")
print("  1. Top: Bar chart comparing coverage, accuracy, and selection success")
print("  2. Bottom-left: v5.2's strong performance (86.7% → 84.6% → 73.3%)")
print("  3. Bottom-right: BG-MCTS's selection failure (73.3% → 22.8% → 16.7%)")
print("=" * 80)
