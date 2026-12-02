import importlib
from types import SimpleNamespace


cantor = importlib.import_module("prompt_methods.cantor.cantor")


class ModelShape:
    def __init__(self, name, *, text_only=False):
        self.llm_cfg = SimpleNamespace(name=name, text_only=text_only)


class ScriptedModel(ModelShape):
    def __init__(self, outputs, *, name="Qwen2.5-VL-7B-Instruct", text_only=False):
        super().__init__(name, text_only=text_only)
        self.outputs = list(outputs)
        self.calls = []

    def get_response(self, messages=None, json_format=None):
        self.calls.append(messages)
        return {"response": [self.outputs.pop(0)]}


def test_catalog_defines_seven_routable_experts_and_one_verifier():
    prompts = importlib.import_module("prompt_methods.cantor.prompts")
    EXPERTS = prompts.EXPERTS
    EXECUTION_EXPERTS = prompts.EXECUTION_EXPERTS
    assert set(EXPERTS) == {
        "visual_text",
        "diagram",
        "chart",
        "geometry",
        "algebra_function",
        "discrete_math",
        "visual_pattern",
        "verifier",
    }
    assert set(EXECUTION_EXPERTS) == set(EXPERTS) - {"verifier"}
    assert EXPERTS["verifier"]["always_run"] is True
    assert all(EXPERTS[name]["always_run"] is False for name in EXECUTION_EXPERTS)


def test_qwen25vl_messages_use_image_url_content():
    messages = cantor.build_messages(
        ModelShape("Qwen2.5-VL-7B-Instruct"),
        "inspect and solve",
        "/tmp/problem.png",
    )

    assert messages[1] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": "/tmp/problem.png"},
            {"type": "text", "text": "inspect and solve"},
        ],
    }


def test_qwen3vl_messages_use_image_content():
    messages = cantor.build_messages(
        ModelShape("Qwen3-VL-8B-Instruct"),
        "inspect and solve",
        "/tmp/problem.png",
    )

    assert messages[1]["content"][0] == {
        "type": "image",
        "image": "/tmp/problem.png",
    }


def test_text_only_messages_do_not_include_image_content():
    messages = cantor.build_messages(
        ModelShape("Qwen2.5-7B-Instruct", text_only=True),
        "solve the text problem",
        None,
    )

    assert messages[1] == {"role": "user", "content": "solve the text problem"}


def test_parse_json_object_accepts_fenced_json_with_surrounding_prose():
    parsed = cantor.parse_json_object(
        'Planner output:\n```json\n{"analysis":"chart","tasks":[]}\n```\nDone.'
    )

    assert parsed == {"analysis": "chart", "tasks": []}


def test_plan_filters_unknown_duplicate_and_reserved_verifier_tasks():
    plan = cantor.parse_plan(
        """
        {
          "analysis": "Read the graph and solve the equation.",
          "tasks": [
            {"expert": "chart", "task": "Extract both curves."},
            {"expert": "chart", "task": "Duplicate chart request."},
            {"expert": "verifier", "task": "Check early."},
            {"expert": "unknown", "task": "Do anything."},
            {"expert": "algebra_function", "task": "Solve the intersection."}
          ]
        }
        """,
        has_image=True,
    )

    assert plan == {
        "analysis": "Read the graph and solve the equation.",
        "tasks": [
            {"expert": "chart", "task": "Extract both curves."},
            {
                "expert": "algebra_function",
                "task": "Solve the intersection.",
            },
        ],
        "used_fallback": False,
    }


def test_malformed_text_plan_falls_back_to_math_experts_only():
    plan = cantor.parse_plan("not json", has_image=False)

    assert [task["expert"] for task in plan["tasks"]] == [
        "geometry",
        "algebra_function",
        "discrete_math",
    ]
    assert plan["used_fallback"] is True


def test_text_only_plan_discards_visual_experts_selected_by_the_model():
    plan = cantor.parse_plan(
        """{"analysis":"Text equation","tasks":[
        {"expert":"chart","task":"Inspect a nonexistent plot."},
        {"expert":"algebra_function","task":"Solve the equation."}]}""",
        has_image=False,
    )

    assert plan["tasks"] == [
        {"expert": "algebra_function", "task": "Solve the equation."}
    ]


def test_cantor_executes_only_selected_experts_then_checks_and_fuses():
    model = ScriptedModel(
        [
            """{"analysis":"A plotted equation problem.","tasks":[
            {"expert":"chart","task":"Read the plotted intersection."},
            {"expert":"algebra_function","task":"Solve the equation."}]}""",
            '{"observations":["intersection at x=2"],"derivation":"read plot",'
            '"candidate_answer":"B","assumptions":[],"uncertainties":[]}',
            '{"observations":[],"derivation":"substitution gives 2",'
            '"candidate_answer":"B","assumptions":[],"uncertainties":[]}',
            '{"reasoning":"Both sources give x=2.","final_answer":"B"}',
            '{"status":"pass","issues":[],"checked_answer":"B"}',
            '{"reasoning":"The visual and algebraic evidence agree.",'
            '"final_answer":"B"}',
        ]
    )

    result = cantor.cantor_forward("Which option is the intersection?", "/tmp/p.png", model)

    assert result["response"] == "B"
    assert result["cantor_trace"]["selected_experts"] == [
        "chart",
        "algebra_function",
    ]
    assert result["cantor_trace"]["verification"]["status"] == "pass"
    assert len(result["cantor_trace"]["expert_results"]) == 2
    assert len(model.calls) == 6
    assert "STAGE: PLAN" in model.calls[0][1]["content"][1]["text"]
    assert "STAGE: FINAL FUSION" in model.calls[-1][1]["content"][1]["text"]


def test_verifier_correction_is_applied_by_exactly_one_final_fusion_call():
    model = ScriptedModel(
        [
            '{"analysis":"Number theory.","tasks":[{"expert":"discrete_math",'
            '"task":"Check divisibility."}]}',
            '{"observations":[],"derivation":"incorrect draft derivation",'
            '"candidate_answer":"8","assumptions":[],"uncertainties":[]}',
            '{"reasoning":"The candidate is 8.","final_answer":"8"}',
            '{"status":"revise","issues":["8 is not divisible by 3"],'
            '"checked_answer":"9"}',
            '{"reasoning":"The divisibility check corrects the draft.",'
            '"final_answer":"9"}',
        ],
        name="Qwen2.5-7B-Instruct",
        text_only=True,
    )

    result = cantor.cantor_forward("Find the requested multiple of 3.", None, model)

    assert result["response"] == "9"
    assert result["cantor_trace"]["draft"]["final_answer"] == "8"
    assert result["cantor_trace"]["verification"]["status"] == "revise"
    assert len(model.calls) == 5
    assert all(isinstance(call[1]["content"], str) for call in model.calls)


def test_vrest_model_dispatches_cantor_through_the_registered_method():
    import mllms.base_models as base_models

    scripted = ScriptedModel(
        [
            '{"analysis":"Algebra.","tasks":[{"expert":"algebra_function",'
            '"task":"Solve the equation."}]}',
            '{"observations":[],"derivation":"x=4",'
            '"candidate_answer":"4","assumptions":[],"uncertainties":[]}',
            '{"reasoning":"Solving gives x=4.","final_answer":"4"}',
            '{"status":"pass","issues":[],"checked_answer":"4"}',
            '{"reasoning":"The checked solution is x=4.","final_answer":"4"}',
        ],
        name="Qwen2.5-7B-Instruct",
        text_only=True,
    )
    wrapper = object.__new__(base_models.Model)
    wrapper.prompt_cfg = SimpleNamespace(name="cantor")
    wrapper.model = scripted

    result = wrapper.get_response("Solve x + 1 = 5.", None)

    assert result["response"] == "4"
    assert result["cantor_trace"]["selected_experts"] == ["algebra_function"]


