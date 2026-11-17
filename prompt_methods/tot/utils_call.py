"""Model boundaries and parsers for beam-search Tree of Thoughts."""

import re

from .prompts import (
    FINAL_ANSWER_PROMPT,
    FINAL_VALUE_PROMPT,
    PATH_VALUE_PROMPT,
    SYSTEM_PROMPT,
    THOUGHT_GENERATION_PROMPT,
)


def build_messages(cfg, prompt, image_url):
    """Build the native multimodal chat shape used by the configured model."""
    model_name = getattr(cfg.llm, "name", "")
    text_only = bool(getattr(cfg.llm, "text_only", False)) or not image_url

    if text_only:
        user_content = prompt
    elif model_name.startswith("Qwen3-VL-"):
        user_content = [
            {"type": "image", "image": image_url},
            {"type": "text", "text": prompt},
        ]
    elif model_name.startswith(("Qwen2-VL-", "Qwen2.5-VL-")):
        user_content = [
            {"type": "image_url", "image_url": image_url},
            {"type": "text", "text": prompt},
        ]
    else:
        raise ValueError(f"Unsupported ToT model: {model_name}")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_thought(text):
    """Parse one sub-question and temporary answer from a model response."""
    if not isinstance(text, str):
        return None
    match = re.match(
        r"^\s*Sub-question(?:\s+\d+)?\s*:\s*(?P<question>[^\n]+)\s*\n"
        r"\s*(?:Temporary answer|Answer)(?:\s+\d+)?\s*:\s*(?P<answer>.+?)\s*$",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    question = match.group("question").strip()
    answer = match.group("answer").strip()
    if not question or not answer:
        return None
    return question, answer


def parse_value(text):
    """Return a score in [0, 10], using zero for malformed evaluations."""
    if not isinstance(text, str):
        return 0.0
    match = re.search(r"\bscore\s*:\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if not match:
        return 0.0
    return max(0.0, min(10.0, float(match.group(1))))


def extract_explicit_answer(text):
    """Extract a final answer only when the required marker is present."""
    if not isinstance(text, str):
        return None
    matches = re.findall(
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        return None
    answer = matches[-1].strip().strip(".,;: \t\r\n")
    return answer or None


def history_text(history):
    if not history:
        return "(no previous thoughts)"
    return "\n".join(
        f"Thought {index}:\nSub-question: {sub_question}\nTemporary answer: {sub_answer}"
        for index, (sub_question, sub_answer) in enumerate(history, start=1)
    )


def _batch_call(cfg, model, messages_batch, n):
    attempts = int(getattr(cfg.prompt_method, "attempt_num", 1))
    last_error = None
    for _ in range(max(1, attempts)):
        try:
            outputs = model.get_response_batch(
                messages_batch,
                n=n,
                continue_final_message=False,
            )
            if len(outputs) != len(messages_batch):
                raise ValueError(
                    "ToT batch output count does not match the submitted prompt count"
                )
            return outputs
        except Exception as error:
            last_error = error
    raise RuntimeError("ToT batched model call exhausted retries") from last_error


def generate_thought_candidates(cfg, image_url, model, question, histories):
    messages_batch = [
        build_messages(
            cfg,
            THOUGHT_GENERATION_PROMPT.format(
                question=question,
                history=history_text(history),
            ),
            image_url,
        )
        for history in histories
    ]
    if not messages_batch:
        return []

    outputs = _batch_call(
        cfg,
        model,
        messages_batch,
        n=int(cfg.prompt_method.tree_width),
    )
    candidates_by_parent = []
    for group in outputs:
        candidates = []
        seen = set()
        for raw_candidate in group:
            candidate = parse_thought(raw_candidate)
            if candidate is None:
                continue
            key = tuple(" ".join(value.split()).casefold() for value in candidate)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
        candidates_by_parent.append(candidates)
    return candidates_by_parent


def evaluate_reasoning_paths(cfg, image_url, model, question, histories):
    messages_batch = [
        build_messages(
            cfg,
            PATH_VALUE_PROMPT.format(
                question=question,
                history=history_text(history),
            ),
            image_url,
        )
        for history in histories
    ]
    return _evaluate_messages(cfg, model, messages_batch)


def generate_final_candidates(cfg, image_url, model, question, histories):
    messages_batch = [
        build_messages(
            cfg,
            FINAL_ANSWER_PROMPT.format(
                question=question,
                history=history_text(history),
            ),
            image_url,
        )
        for history in histories
    ]
    if not messages_batch:
        return []
    return _batch_call(
        cfg,
        model,
        messages_batch,
        n=int(cfg.prompt_method.final_answer_count),
    )


def evaluate_final_answers(cfg, image_url, model, question, solutions):
    messages_batch = [
        build_messages(
            cfg,
            FINAL_VALUE_PROMPT.format(
                question=question,
                history=history_text(history),
                candidate=candidate,
            ),
            image_url,
        )
        for history, candidate in solutions
    ]
    return _evaluate_messages(cfg, model, messages_batch)


def _evaluate_messages(cfg, model, messages_batch):
    if not messages_batch:
        return []
    value_samples = int(cfg.prompt_method.value_samples)
    outputs = _batch_call(cfg, model, messages_batch, n=value_samples)
    return [
        sum(parse_value(sample) for sample in group) / len(group) if group else 0.0
        for group in outputs
    ]
