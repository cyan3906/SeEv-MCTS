"""v5.7.3 geometry pipeline for Type C (geometry / spatial) problems.

Runs once per problem, on the first expansion of the root, and the result is cached on that root
node. The root is passed in explicitly by the caller: nothing is kept on the shared model object,
because several problems run in parallel against one model.

Trigger: the problem statement itself looks geometric (see `looks_geometric`), or one of the model's
own first-step candidates is tagged Type C. The statement check is the primary one: the model writes
its [Type X] tag at the end of the answer far more often than as a sub-question prefix, so the tag
is rarely parsed.

Stages:
  1. Condition list. The model writes a structured GIVENS list (objects, relations, target, answer
     form, configuration ambiguity). If the list is flagged ambiguous, up to two alternative
     readings that resolve the ambiguity are generated.
  2. Modeling fork. For each reading, the model proposes distinct modeling approaches (coordinate,
     trig/vector, synthetic).
  3. Back-substitution check. For up to `geom_max_verify` approaches, in parallel, the model writes a
     Python program that constructs the figure and checks every given. An approach whose construction
     satisfies all givens and yields the target is "verified". Verified approaches whose targets
     agree are ordered first (agreement between independent modeling methods is the evidence), and
     at most `geom_max_setup_children` of them become candidate branches. Failed constructions are
     dropped rather than offered as branches.

Failures at any stage degrade to the plain v5.7.1 behavior for that problem.
"""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .code_exec import extract_code, run_program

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
- Keep the program SHORT (under 60 lines). Do NOT derive equations in comments or prose: put the computation in code and let Python solve it (sympy solve / nsolve, or direct formulas).
- Allowed imports: math, fractions, itertools, decimal, and sympy if it is installed. If sympy is not installed, use high-precision floats.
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
Fix it and return the complete corrected program in one ```python code block. Keep it short, and it must still print the CHECKS, FAILED, and TARGET lines."""

_APPROACH = re.compile(r"APPROACH\s*\d*\s*:\s*(.*?)(?=APPROACH\s*\d*\s*:|\Z)", re.S)
_CHECKS = re.compile(r"CHECKS:\s*(\d+)\s*/\s*(\d+)")
_FAILED = re.compile(r"FAILED:\s*(.*)")
_TARGET = re.compile(r"TARGET:\s*(.*)")
_AMBIGUITY_NONE = re.compile(r"AMBIGUITY:\s*NONE\b", re.I)

# Words that mark a problem as geometric or spatial. Deliberately no bare "square" / "plane" /
# "point": "perfect square", "plane" in a counting problem and "point" in algebra are common.
_GEOM_WORDS = (
    "triangle", "circle", "sphere", "hemisphere", "tetrahedron", "pentagon", "hexagon", "polygon",
    "quadrilateral", "parabola", "ellipse", "hyperbola", "cylinder", "cone", "pyramid", "prism",
    "cube", "disk", "incenter", "circumcenter", "circumcircle", "centroid", "tangent", "perpendicular",
    "rectangle", "trapezoid", "rhombus", "parallelogram", "\\angle", "\\triangle", "inradius",
    "circumradius", "diagonal", "bisect", "angle", "rotat",
)


def looks_geometric(question):
    text = (question or "").lower()
    return any(word in text for word in _GEOM_WORDS)


def _ask(model, prompt, temperature=0.0, max_tokens=None):
    kwargs = {"max_tokens": int(max_tokens)} if max_tokens else {}
    try:
        response = model.get_response(
            messages=[{"role": "user", "content": prompt}], n=1, temperature=temperature,
            continue_final_message=False, **kwargs,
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


def build_givens(model, question, max_alts=2, max_tokens=None):
    """Returns a list of condition-list readings. Empty if the model cannot produce one."""
    primary = _ask(model, GIVENS_PROMPT.format(question=question), max_tokens=max_tokens)
    if not _valid_givens(primary):
        return []
    readings = [primary.strip()]
    if "AMBIGUITY:" in primary.upper() and not _AMBIGUITY_NONE.search(primary):
        for _ in range(max_alts):
            alt = _ask(model, ALT_GIVENS_PROMPT.format(question=question, givens=readings[-1]),
                       temperature=0.7, max_tokens=max_tokens)
            # An alternative only counts if it resolves the ambiguity; otherwise the model just
            # repeated the original reading and it would double the modeling work for nothing.
            if _valid_givens(alt) and _AMBIGUITY_NONE.search(alt):
                readings.append(alt.strip())
    return readings


def build_approaches(model, question, givens, n=3, max_tokens=None):
    """Returns a list of (name, setup_text) modeling approaches for one reading."""
    text = _ask(model, MODELING_PROMPT.format(n=n, question=question, givens=givens),
                temperature=0.7, max_tokens=max_tokens)
    approaches = []
    for block in _APPROACH.findall(text or ""):
        head, _, rest = block.partition("\n")
        name = head.strip().strip("*").strip() or "approach"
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


def verify_approach(model, question, givens, approach_text, timeout, max_retries, max_tokens=None):
    """Run the construction program. Returns a dict with ok=True only when every given passes."""
    messages = [{"role": "user", "content": BACKSUB_PROMPT.format(
        question=question, givens=givens, approach=approach_text)}]
    kwargs = {"max_tokens": int(max_tokens)} if max_tokens else {}
    last_error = None
    for _ in range(max_retries + 1):
        reply = ""
        try:
            response = model.get_response(messages=messages, n=1, temperature=0.0,
                                          continue_final_message=False, **kwargs)
            if isinstance(response, dict):
                replies = response.get("response", [])
                reply = replies[0] if replies else ""
        except Exception as exc:
            return {"ok": False, "error": f"llm_error: {type(exc).__name__}"}
        code = extract_code(reply)
        if code is None:
            last_error = "no ```python code block was returned" + (
                " (reply has an unterminated code fence: truncated)" if reply.count("```") == 1 else "")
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
                last_error = (f"construction failed givens {parsed['passed']}/{parsed['total']} "
                              f"(failed: {parsed['failed'] or 'n/a'})")
        messages = messages + [
            {"role": "assistant", "content": reply or "(empty)"},
            {"role": "user", "content": BACKSUB_RETRY_PROMPT.format(error=last_error)},
        ]
    return {"ok": False, "error": last_error}


def _pm(cfg, name, default):
    return getattr(cfg.prompt_method, name, default)


def _build_cache(cfg, model, question):
    max_tokens = int(_pm(cfg, "geom_max_tokens", 4096))
    readings = build_givens(model, question, max_alts=int(_pm(cfg, "geom_max_alt_readings", 2)),
                            max_tokens=max_tokens)
    per_reading = int(_pm(cfg, "geom_approaches_per_reading", 3))
    approaches = []
    for reading in readings:
        for name, text in build_approaches(model, question, reading, n=per_reading, max_tokens=max_tokens):
            approaches.append({"reading": reading, "name": name, "text": text, "verified": None})

    # Verify up to geom_max_verify approaches in parallel. The root is only expanded once per tree,
    # so this is the only chance to verify them.
    cap = int(_pm(cfg, "geom_max_verify", 6))
    timeout = float(_pm(cfg, "code_exec_timeout", 20))
    retries = int(_pm(cfg, "geom_backsub_retries", 1))
    chosen = approaches[:cap]
    for approach in approaches[cap:]:
        approach["verified"] = {"ok": False, "error": "not_checked (over geom_max_verify)"}
    if chosen:
        with ThreadPoolExecutor(max_workers=len(chosen)) as pool:
            results = list(pool.map(
                lambda a: verify_approach(model, question, a["reading"], a["text"], timeout, retries,
                                          max_tokens=max_tokens),
                chosen))
        for approach, result in zip(chosen, results):
            approach["verified"] = result
    return {"readings": readings, "approaches": approaches}


def geometry_setup_candidates(cfg, model, question, root):
    """Candidates that open the search with a verified modeling setup. Cached on `root`."""
    cached = getattr(root, "v573_geometry", None)
    if cached is None:
        cached = _build_cache(cfg, model, question)
        root.v573_geometry = cached

    verified = [a for a in cached["approaches"] if a["verified"] and a["verified"].get("ok")]
    # Targets that several independent modeling approaches agree on come first.
    votes = Counter(a["verified"]["target"] for a in verified)
    verified.sort(key=lambda a: -votes[a["verified"]["target"]])

    candidates = []
    for approach in verified[:int(_pm(cfg, "geom_max_setup_children", 3))]:
        result = approach["verified"]
        answer = (
            f"Model setup ({approach['name']}), verified by construction in Python: "
            f"all stated conditions hold and the target evaluates to {result['target']}. "
            f"The answer is {result['target']}."
        )
        meta = {"status": "geom_verified", "source": "geom", "result": result["target"],
                "checks": result["checks"], "code": result["code"], "approach": approach["name"],
                "agreeing_approaches": votes[result["target"]]}
        sub_question = (
            f"Set up the problem using {approach['name']}, under these conditions: "
            f"{approach['reading']}"
        )
        candidates.append((sub_question, answer, "C", meta))
    return candidates
