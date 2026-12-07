V5_DIVERSITY_ROLES = (
    "Use a different algebraic or symbolic derivation.",
    "Use enumeration, a numerical sanity check, or a boundary case.",
    "Use a geometric, invariant, counting, or concrete-example viewpoint.",
)

V5_PLAN_PROMPT = """Decompose the main problem one step at a time.
Generate exactly one new sub-question and exactly one answer per request.
Use this exact format and nothing else:
Sub-question {depth}: [Type A/B/C] <one sub-question>
Answer {depth}: <one complete answer ending with The answer is ...>

Types: A=numeric calculation/enumeration, B=symbolic algebra, C=geometry/proof/modeling.
If the original problem can now be answered, the sub-question MUST begin with:
Now we can answer the question:
Do not generate multiple sub-questions, explanations outside the two required lines,
or omit the Answer line.
"""

V5_DIVERSITY_PROMPT = """Generate exactly one new sub-question and exactly one answer for the main problem.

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

Output exactly these two lines:
Sub-question {depth}: [Type A/B/C] <new sub-question>
Answer {depth}: <one complete answer>
Do not output any other sub-question or answer.
"""
