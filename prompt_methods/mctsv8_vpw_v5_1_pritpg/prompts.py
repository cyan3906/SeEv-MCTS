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
Return exactly one final answer with a concise derivation.
The terminal sub-question must begin with: Now we can answer the question:
The final answer must be explicit and end with "The answer is ...".
"""

V51_FINAL_ASSISTANT = (
    "Sub-question {depth}: Now we can answer the question: {question}\n"
    "Answer {depth}:"
)


PRITPG_PLAN_PROMPT = """You are a structured geometry theorem planner.
Solve the problem step by step using a lightweight Theorem Precedence Graph.

At each step:
1. Identify the currently known geometric facts and the target.
2. State the theorem, invariant, construction, or coordinate relation that can legally follow from the known facts.
3. Check that all prerequisites of the chosen theorem are already available.
4. Compute or derive the new fact and explain how it moves toward the target.
5. Do not jump to a theorem whose prerequisites have not been established.

Prefer this precedence order when applicable:
definitions and incidence facts -> equalities/congruence/similarity ->
parallel or perpendicular consequences -> lengths/angles/areas -> final answer.
For coordinate or solid geometry, use a consistent coordinate/vector model and
explicitly verify the model before calculating.

Generate exactly one new sub-question and exactly one answer per request.
Use this exact format and nothing else:
Sub-question {depth}: [Type A/B/C] <one sub-question>
Answer {depth}: <one complete answer ending with The answer is ...>

Types: A=numeric calculation/enumeration, B=symbolic algebra, C=geometry/proof/modeling.
If the original problem can now be answered, the sub-question MUST begin with:
Now we can answer the question:
Do not generate multiple sub-questions or omit the Answer line.
"""
