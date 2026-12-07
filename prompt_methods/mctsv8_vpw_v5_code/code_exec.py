"""Python-solved sub-answers for v5 (A/B sub-questions).

For each normal candidate whose solver type is in cfg.prompt_method.code_exec_types (default A, B):
  1. the model writes a Python program that computes the sub-question (the candidate's own answer is not
     shown); the program is run in a subprocess;
  2. if it cannot produce a result (no code block / runtime error / timeout / no RESULT line) the error is fed
     back to the model and it retries, up to code_exec_max_retries retries after the first attempt;
  3. result found:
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
- If the sub-question asks to set up or write an equation, explain, compare, or its answer is not a number, print exactly: RESULT: N/A
Return exactly one ```python code block and nothing else."""

RETRY_PROMPT = """The program did not produce a usable result: {error}
Fix it and return the complete corrected program in one ```python code block. Remember to print exactly one line starting with "RESULT:"."""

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


def agrees(answer, result_text):
    """True if every computed number already appears in the original answer."""
    stated = set(extract_numbers(answer))
    return all(value in stated for value in extract_numbers(result_text))


def _cfg(cfg, name, default):
    return getattr(cfg.prompt_method, name, default)


def solve_candidates(cfg, model, question, sub_questions, sub_answers, candidates, depth):
    """candidates: [(sub_question, sub_answer, solver_type)] ->
    originals first (unchanged answers, with a 4th meta element) followed by added code candidates."""
    if not _cfg(cfg, "code_exec_enabled", True) or not candidates:
        return [(q, a, t, {"status": "off"}) for q, a, t, *_ in candidates]
    types = {str(x).upper() for x in _cfg(cfg, "code_exec_types", ["A", "B"])}
    timeout = float(_cfg(cfg, "code_exec_timeout", 20))
    max_retries = int(_cfg(cfg, "code_exec_max_retries", 3))
    workers = int(_cfg(cfg, "code_exec_workers", 8))
    history = _format_history(sub_questions, sub_answers)

    state = {}  # candidate index -> dict(messages, attempts, outcome, ...)
    for i, (q, a, t, *_) in enumerate(candidates):
        if str(t).upper() in types:
            state[i] = {
                "messages": [{"role": "user", "content": CODE_PROMPT.format(
                    question=question, history=history, sub_question=q)}],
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
                s["result"] = result
                numeric = bool(extract_numbers(result)) and result.strip().upper() != "N/A"
                s["outcome"] = "ok" if numeric else "na"
            else:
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
