"""Deterministic simplification worker for the v5.7.3 format gate.

Run as `python -I format_gate_worker.py` (see format_gate.py). Reads a JSON list of answer-value strings
from stdin and prints a JSON list with one analysis dict per string. sympy does all the work, so the
verdict never depends on a model's opinion of its own answer. Each value runs in its own thread with a
time limit, and the process exits with os._exit so a hung simplify() cannot block the caller.
"""
import json
import math
import os
import re
import sys
import threading

import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, implicit_multiplication_application, parse_expr, standard_transformations

_FUNCS = {"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log, "exp": sp.exp,
          "atan": sp.atan, "asin": sp.asin, "acos": sp.acos, "sinh": sp.sinh, "cosh": sp.cosh,
          "tanh": sp.tanh, "Abs": sp.Abs, "pi": sp.pi, "I": sp.I}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_TRANSCENDENTAL = (sp.sin, sp.cos, sp.tan, sp.log, sp.exp, sp.atan, sp.asin, sp.acos, sp.sinh, sp.cosh, sp.tanh)
_LATEX_FUNCS = {"sin": "sin", "cos": "cos", "tan": "tan", "ln": "log", "log": "log", "exp": "exp",
                "arctan": "atan", "arcsin": "asin", "arccos": "acos"}
_SAFE = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]*$")


def _group(text, start):
    """text[start] == '{': returns (inner, index after the matching '}')."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def to_py(text):
    """LaTeX-ish or Python-ish value -> a python expression string for sympy."""
    s = (text or "").strip().strip("$").strip()
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|,|!|;|quad|displaystyle)", "", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = s.replace("^\\circ", "").replace("°", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\div", "/").replace("\\pi", "pi").replace("\\approx", "=")
    for _ in range(30):  # \frac / \sqrt, innermost-first is not required: each pass rewrites the leftmost
        m = re.search(r"\\(frac|sqrt)", s)
        if not m:
            break
        i = m.end()
        if m.group(1) == "frac":
            a, i = _group(s, i)
            b, i = _group(s, i)
            s = s[:m.start()] + f"(({a})/({b}))" + s[i:]
        else:
            root = None
            if i < len(s) and s[i] == "[":
                j = s.index("]", i)
                root, i = s[i + 1:j], j + 1
            a, i = _group(s, i)
            repl = f"(({a})**(1/({root})))" if root else f"sqrt({a})"
            s = s[:m.start()] + repl + s[i:]
    s = re.sub(r"\\([A-Za-z]+)", lambda m: _LATEX_FUNCS.get(m.group(1), "\\" + m.group(1)), s)
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def _checked_py(text):
    """The python expression for `text`, or ValueError. parse_expr evaluates its input, so only plain
    arithmetic is let through: no attribute access, no dunder names, only known functions and
    single-letter variables."""
    py = to_py(text)
    if not py or not _SAFE.match(py) or "__" in py or re.search(r"[A-Za-z_0-9)\]]\s*\.\s*[A-Za-z_]", py):
        raise ValueError("not a plain math expression")
    for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", py):
        if token not in _FUNCS and len(token) != 1:
            raise ValueError("not a plain math expression")
    return py


def _parse(text):
    return parse_expr(_checked_py(text), local_dict=dict(_FUNCS), transformations=_TRANSFORMS)


def _parse_raw(text):
    """Same expression with the operators left unevaluated, so the written form can be inspected
    (sqrt(8) and 58/72 are only visible as such before sympy folds them)."""
    funcs = dict(_FUNCS)
    funcs["sqrt"] = lambda a, **kw: sp.Pow(a, sp.S.Half, evaluate=False)
    return parse_expr(_checked_py(text), local_dict=funcs, transformations=_TRANSFORMS, evaluate=False)


def _mul_parts(node):
    """Integer numerators and denominators of a product chain, e.g. 8*sqrt(3)/3 -> ([8], [3])."""
    num, den = [], []
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, sp.Mul):
            stack.extend(cur.args)
        elif cur.is_Integer:
            num.append(abs(int(cur)))
        elif isinstance(cur, sp.Pow) and cur.exp == -1 and cur.base.is_Integer:
            den.append(abs(int(cur.base)))
        elif isinstance(cur, sp.Pow) and cur.exp == -1:
            den.append(None)  # a non-integer denominator, inspected separately
    return num, den


def _written_form_problem(text):
    """A reason string when the written form is plainly not in simplest form, else None."""
    try:
        raw = _parse_raw(text)
    except Exception:
        return None
    for node in sp.preorder_traversal(raw):
        if isinstance(node, sp.Pow) and node.exp == sp.S.Half and node.base.is_Integer and int(node.base) > 3:
            if any(e >= 2 for e in sp.factorint(int(node.base)).values()):
                return f"radical sqrt({node.base}) has a square factor"
        if isinstance(node, sp.Pow) and node.exp == -1:
            if any(isinstance(sub, sp.Pow) and sub.exp == sp.S.Half for sub in sp.preorder_traversal(node.base)):
                return "a radical is left in the denominator"
        if isinstance(node, sp.Mul):
            num, den = _mul_parts(node)
            if num and den and all(d is not None for d in den):
                if any(math.gcd(n, d) > 1 for n in num for d in den):
                    return "the fraction is not in lowest terms"
    return None


def _has_transcendental(expr):
    return any(expr.has(f) for f in _TRANSCENDENTAL)


def analyze(text):
    out = {"value": text, "parsed": False, "kind": "unparsed", "simplified": None, "canonical": None,
           "real": None, "integer": None, "number": None}
    try:
        expr = _parse(text)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
        return out
    out["parsed"] = True
    problem = _written_form_problem(text)
    if problem:
        out["reason"] = problem
    if expr.free_symbols:
        out["kind"] = "symbolic"
        simp = sp.simplify(expr)
        out["simplified"] = sp.count_ops(simp) >= sp.count_ops(expr) and not (_has_transcendental(expr) and not _has_transcendental(simp))
        out["canonical"] = str(simp)
        return out
    out["kind"] = "number"
    simp = sp.simplify(expr)
    radical = sp.radsimp(simp)
    best = radical if sp.count_ops(radical) <= sp.count_ops(simp) else simp
    if _has_transcendental(best):
        # cos(I*log(a)) simplifies only to cosh(log(a)); rewriting through exp reaches the algebraic number.
        try:
            alt = sp.radsimp(sp.simplify(best.rewrite(sp.exp)))
            if not _has_transcendental(alt) and not alt.has(sp.I) and sp.count_ops(alt) <= sp.count_ops(best):
                best = alt
        except Exception:
            pass
    out["canonical"] = str(best)
    # Not simplified: the expression is strictly larger than its simplification, or it still carries
    # trig/log/exp atoms that the simplification removed (cos(I*log(a)) -> a rational).
    out["simplified"] = not (sp.count_ops(best) < sp.count_ops(expr)
                             or (_has_transcendental(expr) and not _has_transcendental(best)))
    try:
        value = complex(sp.N(best, 30))
    except Exception:
        return out
    out["real"] = abs(value.imag) < 1e-9 * max(1.0, abs(value.real))
    if out["real"] and math.isfinite(value.real):
        out["number"] = value.real
        out["integer"] = bool(best.is_integer) or abs(value.real - round(value.real)) < 1e-9
    return out


def _run_one(text, limit, results, index):
    box = {}
    thread = threading.Thread(target=lambda: box.update(analyze(text)), daemon=True)
    thread.start()
    thread.join(limit)
    results[index] = dict(box) if box else {"value": text, "parsed": False, "kind": "timeout", "simplified": None}


def main():
    values = json.loads(sys.stdin.read() or "[]")
    results = [None] * len(values)
    for i, value in enumerate(values):
        _run_one(str(value), 8.0, results, i)
    sys.stdout.write(json.dumps(results))
    sys.stdout.flush()
    os._exit(0)  # a stuck simplify() thread must not keep the process alive


if __name__ == "__main__":
    main()
