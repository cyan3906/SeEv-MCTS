from prompt_methods.mctsv8.utils_call import (
    extract_explicit_answer,
    select_explicit_answer_vote,
)


def test_extracts_code_execution_answer():
    result = extract_explicit_answer("[PYTHON_EXECUTED]\n11*sqrt(2)")

    assert result["answer_extract_status"] == "ok"
    assert result["extracted_answer"] == "11*sqrt(2)"
    assert result["matches"] == ["11*sqrt(2)"]


def test_code_execution_answer_can_be_voted():
    result = select_explicit_answer_vote(
        ["[PYTHON_EXECUTED]\n720", "[PYTHON_EXECUTED]\n720"]
    )

    assert result["answer_extract_status"] == "ok"
    assert result["response"] == "720"
    assert result["valid_vote_count"] == 2


def test_existing_answer_is_format_is_unchanged():
    result = extract_explicit_answer("The answer is \\(\\sqrt{5}\\).")

    assert result["answer_extract_status"] == "ok"
    assert result["extracted_answer"] == "\\(\\sqrt{5}\\)"
