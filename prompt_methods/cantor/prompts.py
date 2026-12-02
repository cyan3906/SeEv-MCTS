"""Capability catalog and prompts for the Cantor reasoning workflow."""


EXPERTS = {
    "visual_text": {
        "title": "VisualTextExpert",
        "description": (
            "Extract text, formulas, labels, answer choices, and mathematical "
            "symbols from the image without solving the problem."
        ),
        "always_run": False,
    },
    "diagram": {
        "title": "DiagramExpert",
        "description": (
            "Convert geometry, coordinate, and scientific diagrams into explicit "
            "objects, labels, measurements, and spatial relations."
        ),
        "always_run": False,
    },
    "chart": {
        "title": "ChartExpert",
        "description": (
            "Read chart axes, units, legends, series, values, trends, extrema, "
            "intersections, and uncertainty from scientific or mathematical plots."
        ),
        "always_run": False,
    },
    "geometry": {
        "title": "GeometryExpert",
        "description": (
            "Solve plane, solid, coordinate, transformation, angle, area, and "
            "length problems from grounded diagram facts."
        ),
        "always_run": False,
    },
    "algebra_function": {
        "title": "AlgebraFunctionExpert",
        "description": (
            "Solve algebra, equations, inequalities, functions, sequences, and "
            "precalculus problems with symbolic derivations."
        ),
        "always_run": False,
    },
    "discrete_math": {
        "title": "DiscreteMathExpert",
        "description": (
            "Solve number theory, combinatorics, probability, logic, and counting "
            "problems with explicit case and constraint checks."
        ),
        "always_run": False,
    },
    "visual_pattern": {
        "title": "VisualPatternExpert",
        "description": (
            "Analyze visual sequences, IQ figures, puzzles, transformations, and "
            "spatial patterns."
        ),
        "always_run": False,
    },
    "verifier": {
        "title": "VerifierExpert",
        "description": (
            "Check visual grounding, mathematical validity, arithmetic, assumptions, "
            "and final-answer formatting after synthesis."
        ),
        "always_run": True,
    },
}

EXECUTION_EXPERTS = tuple(
    name for name, spec in EXPERTS.items() if not spec["always_run"]
)


def expert_catalog_text():
    return "\n".join(
        f"- {name} ({EXPERTS[name]['title']}): {EXPERTS[name]['description']}"
        for name in EXECUTION_EXPERTS
    )


PLANNER_PROMPT = """STAGE: PLAN
Analyze the question and optional image, then select the smallest sufficient set
of experts. Route by problem content only; never infer or use a dataset name.
The verifier is reserved for a later mandatory check and is not selectable here.

Available experts:
{catalog}

Question:
{question}

Return one JSON object only:
{{"analysis":"brief problem classification and plan","tasks":[
  {{"expert":"one available expert key","task":"specific evidence or derivation to produce"}}
]}}
"""


EXPERT_PROMPT = """STAGE: EXPERT
Act only as {title} ({expert_key}).
Capability: {description}

Question:
{question}

Planner analysis:
{analysis}

Assigned task:
{task}

Ground every visual claim in the supplied image when present. Do not invent
unreadable values. Return one JSON object only:
{{"observations":["fact"],"derivation":"concise work", "candidate_answer":null,
  "assumptions":["assumption"],"uncertainties":["uncertainty"]}}
"""


SYNTHESIS_PROMPT = """STAGE: SYNTHESIZE
Combine the independent expert results into one draft solution. Resolve apparent
disagreement by preferring explicit visual evidence and checkable mathematics.

Question:
{question}

Expert results:
{expert_results}

Return one JSON object only:
{{"reasoning":"concise integrated derivation","final_answer":"answer in the exact format requested by the question"}}
"""


VERIFICATION_PROMPT = """STAGE: VERIFY
Act as VerifierExpert. Check the draft against the question, image, and expert
evidence. Check visual grounding, mathematical logic, arithmetic, assumptions,
units, option selection, and final-answer formatting.

Question:
{question}

Expert results:
{expert_results}

Draft:
{draft}

Return one JSON object only:
{{"status":"pass or revise","issues":["specific issue"],"checked_answer":"best answer after checking"}}
"""


FINAL_FUSION_PROMPT = """STAGE: FINAL FUSION
Produce the final solution by fusing the expert evidence, draft, and verifier
check. Correct every verifier issue. Even when status is pass, independently
confirm that the final answer follows the requested format.

Question:
{question}

Expert results:
{expert_results}

Draft:
{draft}

Verifier check:
{verification}

Return one JSON object only:
{{"reasoning":"final concise derivation","final_answer":"answer in the exact format requested by the question"}}
"""

