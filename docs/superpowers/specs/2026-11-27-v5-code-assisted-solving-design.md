# v5 Code-Assisted A/B Solving

## Intent

Extend `mctsv8_vpw_v5` so A (numeric/enumeration) and B (symbolic/algebraic)
sub-questions first receive a Python/SymPy solution attempt. The executed
result becomes the sub-answer used by VPW scoring; failed attempts fall back
to the existing Qwen answer. C (geometry/proof/modeling) remains text-first.

## Constraints

- Preserve existing v5 A/B/C routing and MCTS behavior.
- Record generated code, stdout, stderr, status, and execution time in tree traces.
- Use a bounded subprocess with a timeout and no network environment.
- Never replace a failed code attempt with an empty answer.
- Keep the feature opt-in through the v5 prompt-method configuration.

## Approach

Use a focused code-execution helper called from v5 candidate generation. The
helper asks Qwen for a strict Python block with a `FINAL_ANSWER=` line, validates
the block, executes it in a bounded subprocess, and returns structured metadata.
The candidate answer is replaced only when execution succeeds; otherwise the
original text answer is retained and metadata records the fallback.

## Non-goals

- No code execution for C candidates.
- No unrestricted shell, network, or file-system tool.
- No changes to v4.1 or older methods.
