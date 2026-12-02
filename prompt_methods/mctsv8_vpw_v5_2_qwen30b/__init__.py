"""VPW v5.2: Quality-guided search enhancement over v5.1
- Quality-weighted UCT: nodes with larger child score gaps get more exploration
- Quality-driven diversity: force diversity when gap < threshold, suppress when gap > threshold
- Optimized for low-rollout scenarios (2-6 rollouts)
"""
