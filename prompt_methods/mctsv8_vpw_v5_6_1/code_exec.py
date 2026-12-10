"""Python-solved sub-answers for v5.6.1 (A/B sub-questions, with dedicated B-type handling).

Same pipeline as v5.6 (prompt_methods.mctsv8_vpw_v5_code.code_exec). A-type behaviour is unchanged.
v5.6.1 changes for B-type (symbolic algebra / equations / functions / sequences) sub-questions:
  1. B uses its own prompt: sympy is allowed, and expressions / equations are printed instead of N/A.
  2. The B program must verify its own result by numeric substitution and print "CHECK: PASS" or
     "CHECK: FAIL <reason>". A FAIL is fed back and retried like a runtime error.
  3. A B result of N/A for a non-verbal sub-question is retried once with an explicit "print the expression" hint.
  4. Retries are configurable per type: cfg.prompt_method.code_exec_max_retries_by_type (e.g. {A: 3, B: 4}),
     falling back to code_exec_max_retries.
  5. A symbolic B result without digits counts as a valid result ("ok"), not "na".
Everything else (originals kept, code answers placed BEFORE the originals) is as in v5.6.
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
- If the sub-question asks to set up or write an equation, explain, compare, or its answer is not a number, print exactly: RESULT: N/A
Return exactly one ```python code block and nothing else."""

RETRY_PROMPT = """The program did not produce a usable result: {error}
Fix it and return the complete corrected program in one ```python code block. Remember to print exactly one line starting with "RESULT:"."""

B_CODE_PROMPT = """You are solving ONE step of a solution with Python. This step is symbolic algebra (equations, functions, sequences, polynomials, inequalities, expressions).

Main problem:
{question}

Previous steps:
{history}

Sub-question to compute (answer ONLY this sub-question, using the main problem and the previous steps; do not solve later steps or the whole problem, unless the sub-question starts with "Now we can answer the question"):
{sub_question}

Write a Python 3 program that COMPUTES the answer. You may use sympy (import sympy as sp) in addition to math, fractions, itertools, functools, decimal. Prefer exact arithmetic (sympy Rational / Fraction / sp.sqrt), not floats.
Rules:
- Compute it; do not guess and do not hardcode a remembered answer. It must finish within 10 seconds.
- Print exactly one line: RESULT: <value>. A number is printed as a number (fractions as a/b, radicals as sqrt(n)); several values as RESULT: name1=value1; name2=value2. If the answer is an expression, function, or equation, print it in plain Python/sympy syntax (e.g. RESULT: x**2 - 3*x + 2, or RESULT: y = 2*x + 1) instead of N/A.
- Then print exactly one line: CHECK: PASS or CHECK: FAIL <reason>. Decide it by substituting your result back: solutions into the original equation(s) or inequality, an expression at 2-3 numeric test values against a direct computation, sequence terms against the recurrence.
- Print RESULT: N/A only if the sub-question is purely verbal (explain, justify, describe).
Return exactly one ```python code block and nothing else."""

B_NA_RETRY_PROMPT = """Your program printed RESULT: N/A, but this is an algebra step and it almost always has a computable result (a value, an expression, a function, or an equation).
Rewrite the program with sympy so that it prints the result in plain Python/sympy syntax on the line "RESULT: ...", followed by "CHECK: PASS" or "CHECK: FAIL <reason>" from a numeric substitution check.
Return the complete program in one ```python code block."""

B_CHECK_RETRY_PROMPT = """Your own substitution check failed: {error}
Either the result or the check is wrong. Re-derive the result carefully, fix the program, and keep the check.
Return the complete corrected program in one ```python code block. Print exactly one RESULT: line and one CHECK: line."""

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/-?\d+)?")
_NA_VERBAL = ("explain", "justify", "describe", "why ", "prove")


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


def _last_line(stdout, tag):
    for line in reversed((stdout or "").strip().splitlines()):
        if line.strip().upper().startswith(tag):
            return line.split(":", 1)[1].strip()
    return None


def parse_result(stdout):
    return _last_line(stdout, "RESULT:")


def parse_check(stdout):
    """'PASS' / 'FAIL <reason>' text of the last CHECK: line, or None."""
    return _last_line(stdout, "CHECK:")


def agrees(answer, result_text):
    """True if every computed number already appears in the original answer."""
    stated = set(extract_numbers(answer))
    return all(value in stated for value in extract_numbers(result_text))


def _cfg(cfg, name, default):
    return getattr(cfg.prompt_method, name, default)


def _retries_for(cfg, solver_type):
    """Retries after the first attempt for one solver type (code_exec_max_retries_by_type overrides the default)."""
    default = int(_cfg(cfg, "code_exec_max_retries", 3))
    by_type = _cfg(cfg, "code_exec_max_retries_by_type", None)
    if not by_type:
        return default
    for key in (solver_type, str(solver_type).upper()):
        try:
            if key in by_type:
                return int(by_type[key])
        except TypeError:
            break
    return default


def _is_b(solver_type):
    return str(solver_type).upper() == "B"


def solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth):
    """candidates: [(sub_question, sub_answer, solver_type)] ->
    code-solved candidates first, then originals (unchanged answers, with a 4th meta element)."""
    if not _cfg(cfg, "code_exec_enabled", True) or not candidates:
        return [(q, a, t, {"status": "off"}) for q, a, t, *_ in candidates]
    types = {str(x).upper() for x in _cfg(cfg, "code_exec_types", ["A", "B"])}
    timeout = float(_cfg(cfg, "code_exec_timeout", 20))
    workers = int(_cfg(cfg, "code_exec_workers", 8))
    history = _format_history(sub_questions, sub_answers)

    state = {}  # candidate index -> dict(messages, attempts, max_retries, outcome, ...)
    for i, (q, a, t, *_) in enumerate(candidates):
        if str(t).upper() in types:
            template = B_CODE_PROMPT if _is_b(t) else CODE_PROMPT
            state[i] = {
                "messages": [{"role": "user", "content": template.format(
                    question=question, history=history, sub_question=q)}],
                "is_b": _is_b(t), "sub_question": q, "max_retries": _retries_for(cfg, t),
                "attempts": 0, "outcome": None, "result": None, "code": None, "error": None,
                "check": None, "na_retried": False,
            }

    def execute(item):
        i, response = item
        code = extract_code(response)
        if code is None:
            return i, None, None, None, "no ```python code block was returned"
        stdout, error = run_program(code, timeout)
        if error:
            return i, code, None, None, error
        result = parse_result(stdout)
        if result is None:
            return i, code, None, None, "no line starting with RESULT: was printed"
        return i, code, result, parse_check(stdout), None

    def retry_with(s, response, text):
        s["messages"] = s["messages"] + [
            {"role": "assistant", "content": response or "(empty)"},
            {"role": "user", "content": text},
        ]

    max_rounds = max([s["max_retries"] for s in state.values()] + [0]) + 1
    for round_no in range(max_rounds):
        # a candidate may use round `round_no` only while round_no <= its own retry budget
        active = [i for i, s in state.items() if s["outcome"] is None and round_no <= s["max_retries"]]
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
        for i, code, result, check, error in results:
            s = state[i]
            s["attempts"] += 1
            s["code"] = code or s["code"]
            last_round = round_no >= s["max_retries"]
            if error is not None:
                s["error"] = error
                retry_with(s, responses[i], RETRY_PROMPT.format(error=error))
                continue

            is_na = result.strip().upper() == "N/A"
            if s["is_b"]:
                verbal = any(w in s["sub_question"].lower() for w in _NA_VERBAL)
                if is_na and not verbal and not s["na_retried"] and not last_round:
                    s["na_retried"] = True
                    s["error"] = "B result was N/A"
                    retry_with(s, responses[i], B_NA_RETRY_PROMPT)
                    continue
                if check and check.upper().startswith("FAIL") and not last_round:
                    s["error"] = "self-check failed: " + check[:200]
                    retry_with(s, responses[i], B_CHECK_RETRY_PROMPT.format(error=check[:300]))
                    continue
                s["check"] = check

            s["result"] = result
            if is_na:
                s["outcome"] = "na"
            elif s["is_b"] and check and check.upper().startswith("FAIL"):
                s["outcome"] = "failed"  # last attempt and its own check still fails: do not trust it
                s["error"] = "self-check failed: " + check[:200]
            else:
                # B: symbolic results without digits are valid; A: needs at least one number
                s["outcome"] = "ok" if (s["is_b"] or extract_numbers(result)) else "na"
    for s in state.values():
        if s["outcome"] is None:
            s["outcome"] = "failed"

    originals, added = [], []
    for i, (q, a, t, *_) in enumerate(candidates):
        s = state.get(i)
        if s is None:
            originals.append((q, a, t, {"status": "skipped_type"}))
        elif s["outcome"] == "ok" and agrees(a, s["result"]) and (extract_numbers(s["result"]) or s["result"] in a):
            originals.append((q, a, t, {"status": "verified", "result": s["result"], "attempts": s["attempts"],
                                        "check": s["check"]}))
        elif s["outcome"] == "ok":
            originals.append((q, a, t, {"status": "code_differs", "result": s["result"], "attempts": s["attempts"]}))
            code_answer = f"Computed with Python: {s['result']}. The answer is {s['result']}."
            added.append((q, code_answer, t, {
                "status": "code_answer", "source": "code", "result": s["result"], "attempts": s["attempts"],
                "original_answer": a, "code": (s["code"] or "")[:1500], "check": s["check"],
            }))
        elif s["outcome"] == "na":
            originals.append((q, a, t, {"status": "na", "attempts": s["attempts"]}))
        else:
            originals.append((q, a, t, {"status": "code_failed", "attempts": s["attempts"],
                                        "reason": (s["error"] or "")[:200]}))
    # Code-solved answers go FIRST: v5's UCT scores every unvisited child as +inf and `max` keeps the first one,
    # so each node explores its Python-solved answer before the model-written original (the default path).
    return added + originals
