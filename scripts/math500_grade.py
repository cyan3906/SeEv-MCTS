"""MATH500 grading following MATH500_EVALUATION_METHODS.md, without the rStar checkers (not available here).

  metamath_correct : re-implementation of metamath_utils.is_equiv (Hendrycks strip_string + exact string match)
  latex_correct    : APPROXIMATION of rStar's latex_answer_check: normalised-string match, then numeric / sympy
                     equivalence (relative tolerance 1e-3) after a small LaTeX -> Python conversion
  union_correct    : latex_correct or metamath_correct   (the project's main metric)

Both graders receive identical, delimiter-stripped inputs. `latex_correct` is NOT the original checker, so its
numbers can differ from results graded with rStar.
"""
import re

FAILED = {"", "Failed to generate response!"}


# ----------------------------------------------------------------------------- common preprocessing
def clean_math_delimiters(text):
    s = (text or "").strip()
    pairs = [("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")]
    changed = True
    while changed:
        changed = False
        for left, right in pairs:
            if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
                s = s[len(left): len(s) - len(right)].strip()
                changed = True
    return s


# ----------------------------------------------------------------------------- metamath is_equiv
def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + substr[2:]
                else:
                    new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a, b = int(a), int(b)
        assert string == f"{a}/{b}"
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except Exception:
        return string


def _remove_right_units(string):
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if len(split) > 0 and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def strip_string(string):
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    try:
        string = _remove_right_units(string)
    except AssertionError:
        pass
    string = string.replace("\\%", "").replace("\%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


def is_equiv(a, b):
    try:
        return strip_string(a) == strip_string(b)
    except Exception:
        return a == b


# ----------------------------------------------------------------------------- approximate latex checker
def _match_brace(s, i):
    depth = 0
    for k in range(i, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _arg(s, j):
    """Argument starting at s[j] ({...} group or one character) -> (text, next_index)."""
    while j < len(s) and s[j] == " ":
        j += 1
    if j >= len(s):
        return "", j
    if s[j] == "{":
        k = _match_brace(s, j)
        if k < 0:
            return s[j + 1:], len(s)
        return s[j + 1:k], k + 1
    return s[j], j + 1


def _latex_to_py(s):
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:text|mbox|textbf)\{[^{}]*\}", "", s)
    for _ in range(20):
        i = s.find("\\frac")
        if i < 0:
            break
        a, j = _arg(s, i + 5)
        b, j = _arg(s, j)
        s = s[:i] + "((" + a + ")/(" + b + "))" + s[j:]
    for _ in range(20):
        i = s.find("\\sqrt")
        if i < 0:
            break
        j = i + 5
        n = None
        if j < len(s) and s[j] == "[":
            k = s.find("]", j)
            n, j = s[j + 1:k], k + 1
        a, j = _arg(s, j)
        s = s[:i] + (f"(({a})**(1/({n})))" if n else f"sqrt({a})") + s[j:]
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("\\infty", "oo")
    s = s.replace("{", "(").replace("}", ")").replace("^", "**").replace("\\", "")
    return s.strip()


def _to_value(text):
    """LaTeX answer -> sympy expression, or None if it cannot be converted safely."""
    import sympy
    from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                            standard_transformations)

    s = _latex_to_py(text)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)  # "x = 5" -> "5"
    s = s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s) else s
    if not s or re.search(r"\*\*\s*\(?\s*\d{4,}", s) or len(s) > 200:
        return None
    try:
        return parse_expr(s, transformations=standard_transformations + (implicit_multiplication_application,
                                                                         convert_xor), evaluate=True)
    except Exception:
        return None


def _numeric_or_symbolic_equal(a, b):
    import sympy

    va, vb = _to_value(a), _to_value(b)
    if va is None or vb is None:
        return False
    try:
        diff = sympy.simplify(va - vb)
        if diff == 0:
            return True
        if not diff.free_symbols:
            fa, fb = float(va), float(vb)
            return abs(fa - fb) <= 1e-3 * max(1.0, abs(fb))
    except Exception:
        return False
    return False


def _split_top(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    return parts


def latex_equiv_approx(pred, target):
    """Approximation of latex_answer_check(pred, target)."""
    def pre(x):  # "\$32,\!348" / "28,800" -> "32348" / "28800" (thousands separators, currency)
        x = x.replace("\\!", "").replace("\\,", "").replace("\\$", "").replace("$", "").strip()
        return x.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", x) else x

    pred, target = pre(pred), pre(target)
    norm = lambda x: re.sub(r"\s+", "", x.replace("\\boxed", "")).strip("{}").lower()
    if norm(pred) == norm(target):
        return True
    p_parts, t_parts = _split_top(pred), _split_top(target)
    if len(p_parts) > 1 or len(t_parts) > 1:
        if len(p_parts) != len(t_parts):
            return False
        used = set()
        for p in p_parts:  # unordered match of the elements
            hit = next((i for i, t in enumerate(t_parts)
                        if i not in used and (norm(p) == norm(t) or _numeric_or_symbolic_equal(p, t))), None)
            if hit is None:
                return False
            used.add(hit)
        return True
    return _numeric_or_symbolic_equal(pred, target)


# ----------------------------------------------------------------------------- public API
def grade(prediction_raw, target_raw):
    prediction, target = clean_math_delimiters(prediction_raw), clean_math_delimiters(target_raw)
    failed = prediction in FAILED
    out = {"prediction": prediction, "target": target, "failed": failed,
           "latex_correct": False, "metamath_correct": False, "latex_grader_error": None, "metamath_grader_error": None}
    if not failed:
        try:
            out["latex_correct"] = bool(latex_equiv_approx(prediction, target))
        except Exception as exc:
            out["latex_grader_error"] = repr(exc)
        try:
            out["metamath_correct"] = bool(is_equiv(prediction, target))
        except Exception as exc:
            out["metamath_grader_error"] = repr(exc)
    out["union_correct"] = out["latex_correct"] or out["metamath_correct"]
    return out
