V51_DIVERSITY_ROLE = (
    "Use a materially different solution angle from the normal candidates. "
    "For geometry or proof problems prefer an invariant, transformation, "
    "synthetic construction, or independent coordinate model."
)

V51_DIVERSITY_PROMPT = """Generate exactly one new sub-question and exactly one answer for the main problem.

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

V51_FINAL_PROMPT = """You are at the maximum search depth.
Use the original problem and the verified reasoning history to answer the original problem now.
Do not generate another sub-question or continue decomposing the problem.
Provide a concise derivation, but do not write the phrase "answer is" anywhere in the derivation.
At the very end, output exactly one final line in this format:
The answer is: <single final answer>
Do not provide multiple candidate answers and do not write any text after the final line.
The terminal sub-question must begin with: Now we can answer the question:
"""

V51_FINAL_ASSISTANT = (
    "Sub-question {depth}: Now we can answer the question: {question}\n"
    "Answer {depth}:"
)
