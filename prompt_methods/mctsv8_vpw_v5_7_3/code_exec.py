"""Python-solved sub-answers for v5.7 (A/B sub-questions) with improved prompts.

v5.7 improvements over v5.6:
  - Enhanced CODE_PROMPT: Emphasizes that code must DIRECTLY answer the sub-question
  - Result validation: Checks if execution result actually answers the sub-question
  - Smart retry: If result doesn't answer the question, provides specific feedback for retry
  - Max retries: 1 (total 2 attempts), then falls back to original answer

For each normal candidate whose solver type is in cfg.prompt_method.code_exec_types (default A, B):
  1. the model writes a Python program that computes the sub-question (the candidate's own answer is not
     shown); the program is run in a subprocess;
  2. if it cannot produce a result (no code block / runtime error / timeout / no RESULT line) OR if the result
     doesn't answer the sub-question, the error/reason is fed back to the model and it retries once;
  3. result found and validates:
       * all computed numbers already appear in the original answer -> original is marked "verified", nothing added;
       * otherwise a NEW candidate (same sub-question, answer = executed result, source "code") is added and
         placed BEFORE the originals, so it is the default branch explored first. The original answer is never
         replaced or removed;
  4. still no result after the retries, or the sub-question is not numeric (N/A) -> only the original is kept.
"""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

CODE_PROMPT = """You are solving ONE step of a solution with Python.

Main problem:
{question}

Previous steps:
{history}

Sub-question to compute (answer ONLY this sub-question, using the main problem and the previous steps; do not solve later steps or the whole problem, unless the sub-question starts with "Now we can answer the question"):
{sub_question}

Write a Python 3 program (standard library only: math, fractions, itertools, functools, decimal) that COMPUTES the answer to the sub-question. Use exact arithmetic (Fraction) where possible.
Rules:
- Compute it; do not guess and do not hardcode a remembered answer. It must finish within 10 seconds.
- Print exactly one line: RESULT: <name1>=<value1>; <name2>=<value2>; ...  with the final numeric value(s) the sub-question asks for (fractions as a/b; omit the name if there is none).
- The RESULT must be the final value the sub-question asks for (e.g. "What is m + n?" -> the value of m + n), not an intermediate quantity.
- If the sub-question asks to set up or write an equation, explain, compare, or its answer is not a number, print exactly: RESULT: N/A
Return exactly one ```python code block and nothing else."""

RETRY_PROMPT = """The program did not produce a usable result: {error}
Fix it and return the complete corrected program in one ```python code block. Remember to print exactly one line starting with "RESULT:"."""

RETRY_PROMPT_DETAILED = """The program did not answer the sub-question correctly.

Sub-question: {sub_question}
Your result was: {actual_result}
Problem: {reason}

Your program must DIRECTLY compute what the sub-question asks for, not just intermediate values.
Fix your program and return the complete corrected program in one ```python code block."""

# v5.7.1: Interactive verification prompt - let model judge if result answers the sub-question
VERIFY_PROMPT = """You wrote code to answer this sub-question:

Sub-question: {sub_question}

Your code produced this output:
{result}

Does this output DIRECTLY and COMPLETELY answer what the sub-question asks for?

Critical checks:
- If sub-question asks "Find m+n", output should be the sum (e.g., "277"), NOT "m=252, n=25" or "252/25"
- If sub-question asks "How many", output should be a single count, not a list or intermediate calculation
- If sub-question asks "What is X", output should be X's value, not related variables

Reply with ONLY one word: YES or NO"""

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/-?\d+)?")


def _format_history(sub_questions, sub_answers):
    if not sub_questions:
        return "(none)"
    return "\n".join(
        f"Sub-question {i}: {q}\nAnswer {i}: {sub_answers[i - 1]}" for i, q in enumerate(sub_questions, start=1)
    )


def extract_numbers(text):
    """All numbers in `text` as Fractions (\\frac{a}{b}, a/b, decimals, integers; thousands commas removed)."""
    text = text or ""
    text = re.sub(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(-?\d+)\s*\}", r"\1/\2", text)
    text = text.replace("\\$", "")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    out = []
    for token in _NUM.findall(text):
        try:
            if "/" in token:
                a, b = token.split("/")
                if Fraction(b) == 0:
                    continue
                out.append(Fraction(a) / Fraction(b))
            else:
                out.append(Fraction(token))
        except (ValueError, ZeroDivisionError):
            continue
    return out


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return blocks[-1] if blocks else None


def run_program(code, timeout):
    """Run `code` in an isolated interpreter inside an empty temp dir. Returns (stdout, error)."""
    with tempfile.TemporaryDirectory() as workdir:
        script = Path(workdir) / "check.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)], cwd=workdir, capture_output=True, text=True,
                timeout=timeout, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return "", "the program timed out"
        if proc.returncode != 0:
            return proc.stdout[-500:], "runtime error: " + proc.stderr.strip()[-300:]
        return proc.stdout[-2000:], None


def parse_result(stdout):
    for line in reversed((stdout or "").strip().splitlines()):
        if line.strip().upper().startswith("RESULT:"):
            return line.split(":", 1)[1].strip()
    return None


_ASSIGN = re.compile(r"^\s*[A-Za-z_][A-Za-z_0-9 ]*=(?!=)\s*")
_ASKS_NUMBER = ("how many", "calculate", "compute")


def strip_single_name(result_text):
    """'total_ways=4076' -> '4076'. Multi-value results ('m=1; n=2') are returned unchanged."""
    text = (result_text or "").strip()
    if ";" in text or text.count("=") != 1:
        return text
    match = _ASSIGN.match(text)
    return text[match.end():].strip() if match else text


def check_result_answers_subquestion(sub_question, result_text):
    """v5.7: lenient check of the executed result. Returns (is_valid, reason).

    Invalid (-> one retry, then fall back to the model's original answer) only when
      * the result is N/A although the sub-question clearly asks for a number ("how many", "calculate", "compute"), or
      * the result contains no number at all.
    """
    text = (result_text or "").strip()
    if not text or text.upper() == "N/A":
        if any(phrase in (sub_question or "").lower() for phrase in _ASKS_NUMBER):
            return False, "the sub-question asks for a number, but the result is N/A"
        return True, ""
    if not extract_numbers(text):
        return False, f"the result contains no number: {text}"
    return True, ""


def agrees(answer, result_text):
    """True if every computed number already appears in the original answer."""
    stated = set(extract_numbers(answer))
    return all(value in stated for value in extract_numbers(result_text))


def verify_result_with_model(model, sub_question, result):
    """v5.7.1: Interactive verification - let model judge if result answers the sub-question.

    Returns (is_valid, reason).
    """
    verify_messages = [{
        "role": "user",
        "content": VERIFY_PROMPT.format(sub_question=sub_question, result=result)
    }]

    try:
        response = model.get_response(messages=verify_messages, n=1, temperature=0.0, continue_final_message=False)
        reply = response.get("response", [""])[0].strip().upper() if isinstance(response, dict) else ""

        if "YES" in reply:
            return True, "model_verified"
        else:
            # Model says NO or unclear response
            return False, f"model says result doesn't directly answer sub-question (reply: {reply[:100]})"
    except Exception as e:
        # Verification call failed - conservatively pass to avoid breaking the pipeline
        return True, f"verification_call_failed: {type(e).__name__}"


def _cfg(cfg, name, default):
    return getattr(cfg.prompt_method, name, default)


def solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth):
    """candidates: [(sub_question, sub_answer, solver_type)] ->
    originals first (unchanged answers, with a 4th meta element) followed by added code candidates."""
    if not _cfg(cfg, "code_exec_enabled", True) or not candidates:
        return [(q, a, t, {"status": "off"}) for q, a, t, *_ in candidates]
    types = {str(x).upper() for x in _cfg(cfg, "code_exec_types", ["A", "B"])}
    timeout = float(_cfg(cfg, "code_exec_timeout", 20))
    max_retries = int(_cfg(cfg, "code_exec_max_retries", 1))  # v5.7: changed from 3 to 1
    workers = int(_cfg(cfg, "code_exec_workers", 8))
    history = _format_history(sub_questions, sub_answers)

    state = {}  # candidate index -> dict(messages, attempts, outcome, ...)
    for i, (q, a, t, *_) in enumerate(candidates):
        if str(t).upper() in types:
            state[i] = {
                "messages": [{"role": "user", "content": CODE_PROMPT.format(
                    question=question, history=history, sub_question=q)}],
                "sub_question": q,  # v5.7: store sub_question for validation
                "attempts": 0, "outcome": None, "result": None, "code": None, "error": None,
            }

    def execute(item):
        i, response = item
        code = extract_code(response)
        if code is None:
            return i, None, None, "no ```python code block was returned"
        stdout, error = run_program(code, timeout)
        if error:
            return i, code, None, error
        result = parse_result(stdout)
        if result is None:
            return i, code, None, "no line starting with RESULT: was printed"
        return i, code, result, None

    for _ in range(max_retries + 1):
        active = [i for i, s in state.items() if s["outcome"] is None]
        if not active:
            break
        try:
            groups = model.get_response_batch([state[i]["messages"] for i in active], n=1,
                                              continue_final_message=False)
        except Exception as exc:  # a failed LLM call must never break the search
            for i in active:
                state[i]["outcome"], state[i]["error"] = "failed", f"llm_error: {type(exc).__name__}"
            break
        items = [(i, (group[0] if group else "")) for i, group in zip(active, groups)]
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(execute, items))
        responses = dict(items)
        for i, code, result, error in results:
            s = state[i]
            s["attempts"] += 1
            s["code"] = code or s["code"]
            if error is None:
                # v5.7.1: Interactive verification first - ask model if result answers sub-question
                sub_q = s.get("sub_question", "")
                result = strip_single_name(result)

                # Let model judge if result directly answers the sub-question
                model_ok, model_reason = verify_result_with_model(model, sub_q, result)

                if not model_ok:
                    # Model says result doesn't answer the sub-question - retry with feedback
                    s["error"] = model_reason
                    s["messages"] = s["messages"] + [
                        {"role": "assistant", "content": responses[i] or "(empty)"},
                        {"role": "user", "content": RETRY_PROMPT_DETAILED.format(
                            sub_question=sub_q,
                            actual_result=result,
                            reason=model_reason
                        )},
                    ]
                else:
                    # Model verified (or verification call failed - conservative pass)
                    # Continue with basic validation checks
                    is_valid, validation_reason = check_result_answers_subquestion(sub_q, result)

                    if is_valid:
                        s["result"] = result
                        numeric = bool(extract_numbers(result)) and result.strip().upper() != "N/A"
                        s["outcome"] = "ok" if numeric else "na"
                    else:
                        # Basic check failed, treat as error and retry with detailed prompt
                        s["error"] = validation_reason
                        s["messages"] = s["messages"] + [
                            {"role": "assistant", "content": responses[i] or "(empty)"},
                            {"role": "user", "content": RETRY_PROMPT_DETAILED.format(
                                sub_question=sub_q,
                                actual_result=result,
                                reason=validation_reason
                            )},
                        ]
            else:
                # Runtime error or other execution error, use standard retry prompt
                s["error"] = error
                s["messages"] = s["messages"] + [
                    {"role": "assistant", "content": responses[i] or "(empty)"},
                    {"role": "user", "content": RETRY_PROMPT.format(error=error)},
                ]
    for s in state.values():
        if s["outcome"] is None:
            s["outcome"] = "failed"

    originals, added = [], []
    for i, (q, a, t, *_) in enumerate(candidates):
        s = state.get(i)
        if s is None:
            originals.append((q, a, t, {"status": "skipped_type"}))
        elif s["outcome"] == "ok" and agrees(a, s["result"]):
            originals.append((q, a, t, {"status": "verified", "result": s["result"], "attempts": s["attempts"]}))
        elif s["outcome"] == "ok":
            originals.append((q, a, t, {"status": "code_differs", "result": s["result"], "attempts": s["attempts"]}))
            code_answer = f"Computed with Python: {s['result']}. The answer is {s['result']}."
            added.append((q, code_answer, t, {
                "status": "code_answer", "source": "code", "result": s["result"], "attempts": s["attempts"],
                "original_answer": a, "code": (s["code"] or "")[:1500],
            }))
        elif s["outcome"] == "na":
            originals.append((q, a, t, {"status": "na", "attempts": s["attempts"]}))
        else:
            originals.append((q, a, t, {"status": "code_failed", "attempts": s["attempts"],
                                        "reason": (s["error"] or "")[:200]}))
    # Code-solved answers go FIRST: v5's UCT scores every unvisited child as +inf and `max` keeps the first one,
    # so each node explores its Python-solved answer before the model-written original (the default path).
    return added + originals
