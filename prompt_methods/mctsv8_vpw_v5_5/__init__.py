"""VPW v5.5: Enhanced v5.4 with adjusted parameters for better performance.

Changes from v5.4:
1. Verified candidates scoring boost: *1.02 multiplier (reduced from 1.08)
2. Code quality filtering threshold: 0.4 (reduced from 0.6, more lenient)
3. Inherited from v5.4: format conversion, verified boost, code quality filtering
4. Inherited from v5.3: low-temperature terminal generation (temp=0.1)

v5.5 = v5.4 + adjusted parameters (more lenient code filtering + conservative boost)

Rationale:
- Lower boost (1.02 vs 1.08): More conservative reward enhancement to avoid over-favoring verified candidates
- Lower threshold (0.4 vs 0.6): More lenient code filtering to retain more candidates for exploration
"""

__version__ = "5.5.0"
__description__ = "v5.4 + Adjusted Parameters (Boost=1.02x, Filter=0.4)"
