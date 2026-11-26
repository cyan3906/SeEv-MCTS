V4_DIVERSITY_ROLES = (
    "Solve from a genuinely different angle: direct algebra or symbolic transformation.",
    "Solve independently by reversing the derivation, checking a boundary case, or using a numerical sanity check.",
    "Use a different mathematical representation such as an invariant, counting argument, geometry, or a concrete example.",
)

V4_DIVERSITY_PROMPT = """Generate exactly one new sub-question and its answer as an independent solution attempt.

Main problem:
{question}

Reasoning history:
{history}

Already generated candidates:
{normal_candidates}

Required solution angle:
{role}

This is a search branch, not a request to paraphrase. Choose a concrete sub-question that advances the original problem from the required angle. Do not repeat, lightly reword, or merely restate any item in the history or candidates. Show the key calculation or verification in the answer, and explicitly check that it is consistent with the original problem. If an existing candidate appears wrong, identify the possible error and give the corrected result.

Output exactly:
Sub-question {depth}: <new sub-question>
Answer {depth}: <answer>
"""
