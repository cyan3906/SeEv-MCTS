V5_DIVERSITY_ROLES = (
    "Use a different algebraic or symbolic derivation.",
    "Use enumeration, a numerical sanity check, or a boundary case.",
    "Use a geometric, invariant, counting, or concrete-example viewpoint.",
)

V5_DIVERSITY_PROMPT = """Generate exactly one new sub-question and answer for the main problem.

Main problem:
{question}

Reasoning history:
{history}

Already generated candidates:
{normal_candidates}

Required angle:
{role}

Prefix the sub-question with exactly one type tag: [Type A], [Type B], or [Type C].
A = numeric calculation/enumeration, B = symbolic algebra, C = geometry/proof/complex modeling.

Output exactly:
Sub-question {depth}: [Type A/B/C] <new sub-question>
Answer {depth}: <answer>
"""
