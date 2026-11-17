from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir

import mllms.base_models as base_models

from prompt_methods.tot.utils_call import (
    build_messages,
    evaluate_reasoning_paths,
    extract_explicit_answer,
    generate_thought_candidates,
    parse_thought,
    parse_value,
)
from prompt_methods.tot.tot import SearchState, Thought, tot_forward, validate_search_config


CONFIG_DIR = "/home/jncsnlp4/SSD2/ZJJ/VReST/configs"


def make_cfg(
    *,
    model_name="Qwen2.5-VL-7B-Instruct",
    tree_width=3,
    beam_width=2,
    max_depth=4,
    value_samples=1,
    final_answer_count=3,
):
    return SimpleNamespace(
        llm=SimpleNamespace(name=model_name, text_only=False),
        prompt_method=SimpleNamespace(
            tree_width=tree_width,
            beam_width=beam_width,
            max_depth=max_depth,
            value_samples=value_samples,
            final_answer_count=final_answer_count,
            attempt_num=3,
        ),
    )


class FakeBatchModel:
    def __init__(self, outputs_by_call):
        self.outputs_by_call = list(outputs_by_call)
        self.calls = []

    def get_response_batch(self, messages_batch, **kwargs):
        self.calls.append((messages_batch, kwargs))
        return self.outputs_by_call.pop(0)


def test_qwen25vl_messages_use_image_url_content():
    messages = build_messages(
        make_cfg(),
        prompt="Solve this problem",
        image_url="/tmp/example.png",
    )

    assert messages[0]["role"] == "system"
    assert messages[1] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": "/tmp/example.png"},
            {"type": "text", "text": "Solve this problem"},
        ],
    }


def test_qwen3vl_messages_use_image_content():
    messages = build_messages(
        make_cfg(model_name="Qwen3-VL-8B-Instruct"),
        prompt="Solve this problem",
        image_url="/tmp/example.png",
    )

    assert messages[1] == {
        "role": "user",
        "content": [
            {"type": "image", "image": "/tmp/example.png"},
            {"type": "text", "text": "Solve this problem"},
        ],
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Sub-question: What is the plotted maximum?\n"
            "Temporary answer: The maximum appears to be 8.",
            ("What is the plotted maximum?", "The maximum appears to be 8."),
        ),
        (
            "Sub-question 2: What unit is used?\nAnswer 2: The unit is percent.",
            ("What unit is used?", "The unit is percent."),
        ),
        ("Sub-question: Missing the answer", None),
    ],
)
def test_parse_thought_requires_a_question_and_temporary_answer(raw, expected):
    assert parse_thought(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Score: 7.5", 7.5),
        ("Reasoning is excellent.\nSCORE: 12", 10.0),
        ("Score: -3", 0.0),
        ("No numeric value here", 0.0),
    ],
)
def test_parse_value_clamps_scores_and_has_a_deterministic_fallback(raw, expected):
    assert parse_value(raw) == expected


def test_extract_explicit_answer_is_case_insensitive():
    assert extract_explicit_answer("Reasoning. THE FINAL ANSWER IS: C.") == "C"
    assert extract_explicit_answer("Reasoning without a marker") is None


def test_thought_generation_batches_all_beam_states_once():
    model = FakeBatchModel(
        [
            [
                [
                    "Sub-question: q1?\nTemporary answer: a1",
                    "malformed",
                    "Sub-question: q2?\nTemporary answer: a2",
                ],
                [
                    "Sub-question: q3?\nTemporary answer: a3",
                    "Sub-question: q3?\nTemporary answer: a3",
                    "Sub-question: q4?\nTemporary answer: a4",
                ],
            ]
        ]
    )

    result = generate_thought_candidates(
        make_cfg(),
        image_url="/tmp/example.png",
        model=model,
        question="main problem",
        histories=[[], [("earlier question", "earlier answer")]],
    )

    assert result == [
        [("q1?", "a1"), ("q2?", "a2")],
        [("q3?", "a3"), ("q4?", "a4")],
    ]
    assert len(model.calls) == 1
    messages_batch, kwargs = model.calls[0]
    assert len(messages_batch) == 2
    assert kwargs == {"n": 3, "continue_final_message": False}


def test_reasoning_evaluation_batches_paths_and_averages_value_samples():
    model = FakeBatchModel(
        [
            [
                ["Score: 8", "Score: 6"],
                ["not parseable", "Score: 12"],
            ]
        ]
    )

    scores = evaluate_reasoning_paths(
        make_cfg(value_samples=2),
        image_url="/tmp/example.png",
        model=model,
        question="main problem",
        histories=[[("q1", "a1")], [("q2", "a2")]],
    )

    assert scores == [7.0, 5.0]
    assert len(model.calls) == 1
    messages_batch, kwargs = model.calls[0]
    assert len(messages_batch) == 2
    assert kwargs == {"n": 2, "continue_final_message": False}


def build_four_layer_search_script():
    outputs = []
    beam_size = 1
    for depth in range(1, 5):
        generation_groups = []
        score_groups = []
        for parent in range(beam_size):
            generation_groups.append(
                [
                    (
                        f"Sub-question: d{depth}-p{parent}-c{choice}?\n"
                        f"Temporary answer: d{depth}-p{parent}-c{choice}"
                    )
                    for choice in range(3)
                ]
            )
            if parent == 0:
                scores = [7, 6, 5] if beam_size == 2 else [9, 8, 1]
            else:
                scores = [10, 4, 3]
            score_groups.extend([[f"Score: {score}"] for score in scores])
        outputs.extend([generation_groups, score_groups])
        beam_size = 2

    outputs.append(
        [
            [
                "First complete solution. The answer is 41.",
                "A response without the required marker.",
                "Best complete solution. The answer is 42.",
            ],
            [
                "Another solution. The answer is 17.",
                "Another solution. The answer is 43.",
                "Still no explicit marker.",
            ],
        ]
    )
    outputs.append([["Score: 2"], ["Score: 9"], ["Score: 1"], ["Score: 3"]])
    return outputs


def test_beam_search_prunes_each_layer_and_scores_final_answers_separately():
    model = FakeBatchModel(build_four_layer_search_script())

    result = tot_forward(
        make_cfg(max_depth=4),
        question="main problem",
        image_url="/tmp/example.png",
        model=model,
    )

    assert result["response"] == "42"
    assert result["answer_extract_status"] == "ok"
    assert len(result["tot_trace"]["layers"]) == 4
    assert all(len(layer["selected"]) == 2 for layer in result["tot_trace"]["layers"])
    assert [
        state["thoughts"][-1]["temporary_answer"]
        for state in result["tot_trace"]["layers"][1]["selected"]
    ] == ["d2-p1-c0", "d2-p0-c0"]
    assert len(result["tot_trace"]["final_candidates"]) == 4
    assert len(model.calls) == 10


def test_tied_path_scores_keep_generation_order():
    model = FakeBatchModel(
        [
            [
                [
                    "Sub-question: first?\nTemporary answer: first",
                    "Sub-question: second?\nTemporary answer: second",
                    "Sub-question: third?\nTemporary answer: third",
                ]
            ],
            [["Score: 5"], ["Score: 5"], ["Score: 5"]],
            [
                ["The answer is A."],
                ["The answer is B."],
            ],
            [["Score: 9"], ["Score: 8"]],
        ]
    )

    result = tot_forward(
        make_cfg(max_depth=1, final_answer_count=1),
        "main problem",
        "/tmp/example.png",
        model,
    )

    selected = result["tot_trace"]["layers"][0]["selected"]
    assert [state["thoughts"][0]["temporary_answer"] for state in selected] == [
        "first",
        "second",
    ]


def test_duplicate_thoughts_across_parents_use_one_beam_slot():
    model = FakeBatchModel(
        [
            [
                [
                    "Sub-question: first?\nTemporary answer: first",
                    "Sub-question: second?\nTemporary answer: second",
                    "malformed",
                ]
            ],
            [["Score: 9"], ["Score: 8"]],
            [
                [
                    "Sub-question: shared?\nTemporary answer: shared",
                    "Sub-question: unique-one?\nTemporary answer: unique-one",
                    "malformed",
                ],
                [
                    "Sub-question: shared?\nTemporary answer: shared",
                    "Sub-question: unique-two?\nTemporary answer: unique-two",
                    "malformed",
                ],
            ],
            [["Score: 10"], ["Score: 8"], ["Score: 9"]],
            [
                ["The answer is A."],
                ["The answer is B."],
            ],
            [["Score: 9"], ["Score: 8"]],
        ]
    )

    result = tot_forward(
        make_cfg(max_depth=2, final_answer_count=1),
        "main problem",
        "/tmp/example.png",
        model,
    )

    second_layer = result["tot_trace"]["layers"][1]
    assert second_layer["generated_count"] == 3
    assert [
        state["thoughts"][-1]["temporary_answer"] for state in second_layer["selected"]
    ] == ["shared", "unique-two"]


def test_empty_generation_layer_finalizes_the_previous_beam():
    model = FakeBatchModel(
        [
            [["malformed", "still malformed", ""]],
            [["The answer is 7.", "missing marker", "The answer is 8."]],
            [["Score: 9"], ["Score: 2"]],
        ]
    )

    result = tot_forward(
        make_cfg(),
        "main problem",
        "/tmp/example.png",
        model,
    )

    assert result["response"] == "7"
    assert result["tot_trace"]["stopped_early"] is True
    assert result["tot_trace"]["layers"][0]["generated_count"] == 0


def test_final_candidates_without_explicit_markers_are_excluded():
    model = FakeBatchModel(
        [
            [["malformed", "malformed", "malformed"]],
            [["answer 7", "probably 8", "unknown"]],
        ]
    )

    result = tot_forward(
        make_cfg(),
        "main problem",
        "/tmp/example.png",
        model,
    )

    assert result["response"] == ""
    assert result["answer_extract_status"] == "parse_failed"
    assert result["tot_trace"]["final_candidates"] == []
    assert len(model.calls) == 2


def test_invalid_search_configuration_fails_before_model_calls():
    model = FakeBatchModel([])

    with pytest.raises(ValueError, match="tree_width must be positive"):
        tot_forward(
            make_cfg(tree_width=0),
            "main problem",
            "/tmp/example.png",
            model,
        )

    assert model.calls == []


def test_search_records_are_immutable_value_objects():
    thought = Thought("sub-question", "temporary answer")
    state = SearchState(thoughts=(thought,), score=8.0)

    assert state.depth == 1
    with pytest.raises(Exception):
        thought.sub_question = "changed"


def test_validate_search_config_rejects_every_nonpositive_search_parameter():
    for field in (
        "tree_width",
        "beam_width",
        "max_depth",
        "value_samples",
        "final_answer_count",
    ):
        cfg = make_cfg()
        setattr(cfg.prompt_method, field, 0)
        with pytest.raises(ValueError, match=f"{field} must be positive"):
            validate_search_config(cfg)


def test_hydra_composes_tot_with_beam_search_defaults():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = compose(config_name="config", overrides=["prompt_method=tot"])

    assert cfg.prompt_method.name == "tot"
    assert cfg.prompt_method.is_kv_cache is True
    assert cfg.prompt_method.tree_width == 3
    assert cfg.prompt_method.beam_width == 2
    assert cfg.prompt_method.max_depth == 4
    assert cfg.prompt_method.value_samples == 1
    assert cfg.prompt_method.final_answer_count == 3


def test_model_dispatcher_preserves_the_tot_forward_contract(monkeypatch):
    cfg = make_cfg()
    wrapper = object.__new__(base_models.Model)
    wrapper.cfg = cfg
    wrapper.prompt_cfg = SimpleNamespace(name="tot")
    wrapper.model = object()
    wrapper.embedding_model = None
    captured = {}

    def fake_tot_forward(received_cfg, question, image_url, model):
        captured.update(
            cfg=received_cfg,
            question=question,
            image_url=image_url,
            model=model,
        )
        return {"response": "selected"}

    monkeypatch.setattr(base_models, "tot_forward", fake_tot_forward)

    result = wrapper.get_response("main problem", "/tmp/example.png")

    assert result == {"response": "selected"}
    assert captured == {
        "cfg": cfg,
        "question": "main problem",
        "image_url": "/tmp/example.png",
        "model": wrapper.model,
    }
