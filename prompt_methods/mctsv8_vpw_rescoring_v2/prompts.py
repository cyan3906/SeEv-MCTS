JOINT_RESCORING_PROMPT = """Evaluate all candidate reasoning steps together using the original problem and the complete reasoning history.

For every candidate, judge four items independently:
- relevance: Does the candidate question-answer pair address information that matters for solving the original problem?
- non_redundancy: Does it add a materially new reasoning step or result instead of repeating or paraphrasing the history?
- progress: Given the complete history, does it correctly and meaningfully advance the solution toward the final answer?
- answer_correctness: Does the candidate answer correctly answer its candidate sub-question given the original problem and complete history?

Then rank every candidate from best to worst. The ranking must contain every candidate_id exactly once. A candidate may depend on answers already established in the history; that dependency is not a reason to reject it.

Output exactly one JSON object and no explanation:
{"evaluations":[{"candidate_id":0,"relevance":"Yes|No","non_redundancy":"Yes|No","progress":"Yes|No","answer_correctness":"Yes|No"}],"ranking":[0]}

"""

