"""VPW v5.3: Progressive diversity expansion over v5.2
- Dynamically generates additional reserve nodes when forced_selection_count >= 2
- Starts with 2+1 (normal + reserve) to avoid N=0 waste
- Inherits v5.2's quality-weighted UCT and quality-driven diversity
- Optimized for low-rollout scenarios (2-6 rollouts)
"""
