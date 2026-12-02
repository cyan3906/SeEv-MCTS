"""Prompt templates for value-guided Tree of Thoughts."""

SYSTEM_PROMPT = (
    "You are a careful multimodal reasoning assistant. "
    "Follow the requested output format exactly."
)

THOUGHT_GENERATION_PROMPT = """Solve the original question by extending the partial reasoning path with exactly one useful next thought.

Original question:
{question}

Partial reasoning path:
{history}

Return exactly two lines and no extra commentary:
Sub-question: <one focused sub-question that advances the solution>
Temporary answer: <a concise answer justified by the image, question, and prior thoughts>
"""

PATH_VALUE_PROMPT = """Evaluate whether this partial reasoning path is correct, relevant to the original question, grounded in the image, and likely to reach the right final answer.

Original question:
{question}

Partial reasoning path:
{history}

Return exactly one line using a numeric score from 0 to 10:
Score: <number>
"""

FINAL_ANSWER_PROMPT = """Answer the original question using the partial reasoning path below. Check the image and the reasoning before deciding.

Original question:
{question}

Partial reasoning path:
{history}

Give concise final reasoning, then end with exactly one explicit marker:
The answer is <final answer>
"""

FINAL_VALUE_PROMPT = """Evaluate this complete candidate solution for correctness, consistency with the image, and support from the reasoning path.

Original question:
{question}

Partial reasoning path:
{history}

Candidate solution:
{candidate}

Return exactly one line using a numeric score from 0 to 10:
Score: <number>
"""
