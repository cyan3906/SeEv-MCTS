"""改进版代码生成 Prompt - 增加思考步骤和自我验证"""

CODE_PROMPT_V2 = """You are solving ONE step of a solution with Python.

Main problem:
{question}

Previous steps:
{history}

Sub-question to compute:
{sub_question}

**Instructions:**
1. First, think step-by-step about what the sub-question is asking
2. Identify what values you need to compute
3. Write a Python program that COMPUTES the answer (do not guess or hardcode)
4. Add verification: check if the result makes sense given the problem constraints

**Example:**
If sub-question is "Find the value of x where x^2 = 9 and x > 0":
```python
from math import sqrt
x = sqrt(9)  # Compute from scratch
# Verify: x^2 should equal 9
assert abs(x**2 - 9) < 1e-9, "Verification failed"
# Verify: x should be positive
assert x > 0, "x should be positive"
print(f"RESULT: x={x}")
```

**Your task:**
Write a Python 3 program (standard library only: math, fractions, itertools, functools, decimal):
- Use exact arithmetic (Fraction) for rational numbers
- Must finish within 10 seconds
- Include verification checks (assert statements)
- Print exactly one line: RESULT: <name1>=<value1>; <name2>=<value2>; ...
- If sub-question is not numeric/computational, print: RESULT: N/A

Return exactly one ```python code block.
"""

RETRY_PROMPT_V2 = """The program failed: {error}

**Debug checklist:**
1. Did you compute the values or hardcode them?
2. Are you using the correct formulas?
3. Did you handle edge cases (division by zero, negative sqrt, etc.)?
4. Does the result make sense given the problem constraints?

Fix the program and return the complete corrected version in one ```python code block.
Remember: RESULT: ... on one line.
"""
