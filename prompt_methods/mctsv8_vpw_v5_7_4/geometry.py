"""v5.7.3 geometry pipeline for Type C (geometry / spatial) problems.

Triggered once per problem, on the first expansion of the root, and only when one of the model's own
sub-questions is tagged [Type C]. The result is cached on the root node so every rollout shares it.
Three stages:

  1. Condition list. The model writes a structured GIVENS list (objects, relations, target, answer
     form, configuration ambiguity). If the list is flagged AMBIGUOUS, up to two alternative
     readings are generated.
  2. Modeling fork. For each reading, the model proposes distinct modeling approaches (coordinate,
     trig/vector, synthetic). Each approach becomes a "model-setup" candidate prepended to the
     normal candidates, so MCTS branches on the modeling choice.
  3. Back-substitution check. The model writes a Python program that constructs the figure from the
     chosen approach and checks every given numerically (sympy allowed, numeric fallback otherwise).
     A construction that satisfies all givens and produces the target quantity is marked
     geom_verified; one that contradicts the givens is dropped rather than offered as a branch.

Failures at any stage degrade to the plain v5.7.1 behavior for that problem.
"""
import re

from .code_exec import extract_code, parse_result, run_program

GIVENS_PROMPT = """You are preparing to solve a geometry or spatial problem. Do NOT solve it. First write a
structured list of everything the problem states, so later steps cannot misread the conditions.

Problem:
{question}

Return exactly these sections and nothing else:

OBJECTS: one per line, "- <name>: <what it is>"
GIVENS: one per line, "- G<k>: <relation or measurement, with its exact value>"
TARGET: the single quantity the problem asks for, and the required answer form (e.g. "integer m+n", "0-999")
AMBIGUITY: write "NONE" if the configuration is fully determined, otherwise one sentence naming the ambiguity (e.g. "point D could lie inside or outside the triangle")"""

ALT_GIVENS_PROMPT = """The geometry problem below has more than one valid reading of its configuration.

Problem:
{question}

Reading already written:
{givens}

Write ONE different, equally valid reading of the configuration (change only what the ambiguity allows; keep every explicit given). Use the same OBJECTS / GIVENS / TARGET / AMBIGUITY format, and set AMBIGUITY to "NONE"."""

MODELING_PROMPT = """Propose {n} genuinely different ways to model this geometry problem. Do NOT compute the answer.

Problem:
{question}

Conditions (this reading):
{givens}

For each approach return one block:
APPROACH <k>: <name, e.g. coordinate geometry / trigonometry / vectors / similar triangles / area ratios>
SETUP: <what to place where, which coordinates or which relations, in 2-4 lines>
COMPUTES: <the quantity this setup produces>

The approaches must differ in method, not just in wording."""

BACKSUB_PROMPT = """Write a Python 3 program that CONSTRUCTS the figure described below and checks it against every given.

Problem:
{question}

Conditions:
{givens}

Modeling approach to implement:
{approach}

Rules:
- Allowed imports: math, fractions, itertools, decimal, and sympy if it is installed. If sympy is not installed, use high-precision floats (decimal, 50+ digits).
- Assign a concrete numeric value to every object the conditions mention (coordinates or lengths).
- After building the figure, check EVERY given G<k>. A check passes only if the constructed value matches the stated value within 1e-6 relative tolerance.
- Do not assume the answer; derive the target from the construction.
- Print exactly these lines, in order:
    CHECKS: <passed>/<total>
    FAILED: <comma-separated G<k> ids that failed, or NONE>
    TARGET: <the computed target quantity, as an exact value such as a fraction, radical, or integer>
- If you cannot encode the construction, print exactly: CHECKS: 0/0
Return exactly one ```python code block and nothing else."""

BACKSUB_RETRY_PROMPT = """The construction program failed: {error}
Fix it and return the complete corrected program in one ```python code block. It must still print the CHECKS, FAILED, and TARGET lines."""

_APPROACH = re.compile(r"APPROACH\s*\d*\s*:\s*(.*?)(?=APPROACH\s*\d*\s*:|\Z)", re.S)
_CHECKS = re.compile(r"CHECKS:\s*(\d+)\s*/\s*(\d+)")
_FAILED = re.compile(r"FAILED:\s*(.*)")
_TARGET = re.compile(r"TARGET:\s*(.*)")


def _ask(model, prompt, temperature=0.0):
    try:
        response = model.get_response(
            messages=[{"role": "user", "content": prompt}], n=1, temperature=temperature,
            continue_final_message=False,
        )
    except Exception:
        return ""
    if isinstance(response, dict):
        replies = response.get("response", [])
        return replies[0] if replies else ""
    return ""


def _valid_givens(text):
    upper = (text or "").upper()
    return "OBJECTS:" in upper and "GIVENS:" in upper and "TARGET:" in upper


def build_givens(model, question, max_alts=2):
    """Returns a list of condition-list readings. Empty if the model cannot produce one."""
    primary = _ask(model, GIVENS_PROMPT.format(question=question))
    if not _valid_givens(primary):
        return []
    readings = [primary.strip()]
    if "AMBIGUITY:" in primary.upper() and not re.search(r"AMBIGUITY:\s*NONE\b", primary, re.I):
        for _ in range(max_alts):
            alt = _ask(model, ALT_GIVENS_PROMPT.format(question=question, givens=readings[-1]), temperature=0.7)
            # An alternative only counts if it resolves the ambiguity; otherwise the model just
            # repeated the original reading and it would double the modeling work for nothing.
            if _valid_givens(alt) and re.search(r"AMBIGUITY:\s*NONE\b", alt, re.I):
                readings.append(alt.strip())
    return readings


def build_approaches(model, question, givens, n=3):
    """Returns a list of (name, setup_text) modeling approaches for one reading."""
    text = _ask(model, MODELING_PROMPT.format(n=n, question=question, givens=givens), temperature=0.7)
    approaches = []
    for block in _APPROACH.findall(text or ""):
        head, _, rest = block.partition("\n")
        name = head.strip() or "approach"
        if rest.strip():
            approaches.append((name, f"{name}\n{rest.strip()}"))
    return approaches[:n]


def _parse_backsub(stdout):
    text = stdout or ""
    checks = _CHECKS.search(text)
    if not checks:
        return None
    passed, total = int(checks.group(1)), int(checks.group(2))
    failed = _FAILED.search(text)
    target = _TARGET.search(text)
    return {
        "passed": passed,
        "total": total,
        "failed": (failed.group(1).strip() if failed else ""),
        "target": (target.group(1).strip() if target else ""),
    }


def verify_approach(cfg, model, question, givens, approach_text, timeout, max_retries):
    """Run the construction program. Returns a dict with ok=True only when every given passes."""
    messages = [{"role": "user", "content": BACKSUB_PROMPT.format(
        question=question, givens=givens, approach=approach_text)}]
    last_error = None
    for _ in range(max_retries + 1):
        reply = ""
        try:
            response = model.get_response(messages=messages, n=1, temperature=0.0, continue_final_message=False)
            if isinstance(response, dict):
                replies = response.get("response", [])
                reply = replies[0] if replies else ""
        except Exception as exc:
            return {"ok": False, "error": f"llm_error: {type(exc).__name__}"}
        code = extract_code(reply)
        if code is None:
            last_error = "no ```python code block was returned"
        else:
            stdout, error = run_program(code, timeout)
            parsed = _parse_backsub(stdout) if error is None else None
            if error:
                last_error = error
            elif parsed is None:
                last_error = "no CHECKS line printed"
            elif parsed["total"] > 0 and parsed["passed"] == parsed["total"] and parsed["target"]:
                return {"ok": True, "target": parsed["target"], "checks": parsed, "code": code[:1500]}
            else:
                last_error = f"construction failed givens {parsed['passed']}/{parsed['total']} (failed: {parsed['failed'] or 'n/a'})"
        messages = messages + [
            {"role": "assistant", "content": reply or "(empty)"},
            {"role": "user", "content": BACKSUB_RETRY_PROMPT.format(error=last_error)},
        ]
    return {"ok": False, "error": last_error}


def geometry_setup_candidates(cfg, model, question, root):
    """Candidates that open the search with a verified modeling setup. Cached on `root`."""
    cached = getattr(root, "v573_geometry", None)
    if cached is None:
        readings = build_givens(model, question, max_alts=int(getattr(cfg.prompt_method, "geom_max_alt_readings", 2)))
        approaches = []
        per_reading = int(getattr(cfg.prompt_method, "geom_approaches_per_reading", 3))
        for reading in readings:
            for name, text in build_approaches(model, question, reading, n=per_reading):
                approaches.append({"reading": reading, "name": name, "text": text, "verified": None})
        cached = {"readings": readings, "approaches": approaches}
        root.v573_geometry = cached

    if not cached["approaches"]:
        return []

    timeout = float(getattr(cfg.prompt_method, "code_exec_timeout", 20))
    max_retries = int(getattr(cfg.prompt_method, "geom_backsub_retries", 1))
    pending = [a for a in cached["approaches"] if a["verified"] is None]
    # One construction check per expansion keeps the added latency bounded; the rest are checked
    # on later expansions and reused from the cache.
    if pending:
        pending[0]["verified"] = verify_approach(
            cfg, model, question, pending[0]["reading"], pending[0]["text"], timeout, max_retries)

    candidates = []
    for approach in cached["approaches"]:
        result = approach["verified"]
        # Unchecked approaches and constructions that contradict the givens are not offered as
        # branches; a wrong configuration should not get a search path of its own.
        if not result or not result.get("ok"):
            continue
        answer = (
            f"Model setup ({approach['name']}), verified by construction in Python: "
            f"all stated conditions hold and the target evaluates to {result['target']}. "
            f"The answer is {result['target']}."
        )
        meta = {"status": "geom_verified", "source": "geom", "result": result["target"],
                "checks": result["checks"], "code": result["code"], "approach": approach["name"]}
        sub_question = (
            f"Set up the problem using {approach['name']}, under these conditions: "
            f"{approach['reading']}"
        )
        candidates.append((sub_question, answer, "C", meta))
    return candidates
