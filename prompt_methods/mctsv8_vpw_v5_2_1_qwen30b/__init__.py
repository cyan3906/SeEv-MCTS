"""VPW v5.2.1: Quality-guided search with wider expansion (3+2)
- Quality-weighted UCT: nodes with larger child score gaps get more exploration
- Quality-driven diversity: force diversity when gap < threshold, suppress when gap > threshold
- Wider initial expansion: 3 normal + 2 diverse candidates (vs v5.2's 2+1)
- Optimized for low-rollout scenarios (2-6 rollouts)
"""
